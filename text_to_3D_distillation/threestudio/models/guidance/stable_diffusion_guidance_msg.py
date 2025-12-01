"""Mean-shift targets and latent-space distillation loss."""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline

import threestudio
from threestudio.utils.base import BaseObject
from threestudio.utils.misc import C


def schedule(step):
    if step < 2000:
        return (300 - 215 * step / 1999, 0.92 - 0.14 * step / 1999)
    if step < 5000:
        return (85 - 10 * (step - 2000) / 2999, 0.78 - 0.18 * (step - 2000) / 2999)
    bandwidth = max(1e-150, 75 * math.exp(-0.4 * (step - 4999)))
    fraction = 0.6 - 0.55 * (step - 5000) / 4999 if step < 10000 else 0.02
    return (bandwidth, fraction)


def kernel_mix(noisy, center, delta_t, bandwidth):
    exponent = -delta_t / bandwidth**2
    return math.exp(exponent) * noisy - math.expm1(exponent) * center


@threestudio.register("stable-diffusion-guidance-msg")
class StableDiffusionGuidance(BaseObject):
    @dataclass
    class Config(BaseObject.Config):
        pretrained_model_name_or_path: str = "LanguageMachines/stable-diffusion-2-1-base"
        revision: str | None = None
        cache_dir: str | None = None
        local_files_only: bool = False
        half_precision_weights: bool = True
        guidance_scale: float = 100.0
        late_guidance_scale: float = 7.5
        full_denoising_start: int = 5000
        ddim_n_steps: int = 20
        grad_clip: Any = None
        view_dependent_prompting: bool = True
        weighting_strategy: str = "msg"
        min_step_percent: float = 0.02
        max_step_percent: float = 0.98
        t_anneal: bool = True
        image_size: int = 512

    def configure(self):
        self.weights_dtype = torch.float16 if self.cfg.half_precision_weights else torch.float32
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.cfg.pretrained_model_name_or_path,
            revision=self.cfg.revision,
            cache_dir=self.cfg.cache_dir,
            local_files_only=self.cfg.local_files_only,
            torch_dtype=self.weights_dtype,
            use_safetensors=True,
            tokenizer=None,
            text_encoder=None,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.vae = self.pipe.vae.to(dtype=torch.float32).eval().requires_grad_(False)
        self.unet = self.pipe.unet.eval().requires_grad_(False)
        self.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.scheduler.set_timesteps(self.cfg.ddim_n_steps, device=self.device)
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("MSD guidance requires an epsilon-prediction SD checkpoint")
        self.delta_t = int(self.scheduler.timesteps[0] - self.scheduler.timesteps[1])
        self.update_step(0, 0)

    def initialize_bandwidth(self, num_steps):
        self.update_step(0, 0)

    def update_step(self, epoch, global_step, on_load_weights=False):
        (self.bandwidth, fraction) = schedule(global_step)
        self.min_step = int(1000 * (fraction if self.cfg.t_anneal else self.cfg.min_step_percent))
        self.max_step = int(1000 * (fraction if self.cfg.t_anneal else self.cfg.max_step_percent))
        self.full_denoising = global_step >= self.cfg.full_denoising_start
        self.guidance_scale = (
            self.cfg.late_guidance_scale if self.full_denoising else self.cfg.guidance_scale
        )
        self.grad_clip = (
            C(self.cfg.grad_clip, epoch, global_step) if self.cfg.grad_clip is not None else None
        )

    def encode_images(self, images):
        posterior = self.vae.encode(images.float() * 2 - 1).latent_dist
        return posterior.sample() * self.vae.config.scaling_factor

    @torch.no_grad()
    def decode_latents(self, latents):
        image = self.vae.decode(latents.float() / self.vae.config.scaling_factor).sample
        return (image * 0.5 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def predict(self, latents, timestep, embeddings, guided=True):
        inputs = torch.cat((latents, latents)) if guided else latents
        if not guided:
            embeddings = embeddings[: latents.shape[0]]
        prediction = self.unet(
            inputs.to(self.weights_dtype),
            timestep,
            encoder_hidden_states=embeddings.to(self.weights_dtype),
        ).sample.float()
        if not guided:
            return prediction
        (conditional, unconditional) = prediction.chunk(2)
        return conditional + self.guidance_scale * (conditional - unconditional)

    @torch.no_grad()
    def invert(self, latents, times, embeddings):
        value = latents.detach().clone()
        alphas = self.scheduler.alphas_cumprod.to(value.device)
        stride = self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps
        for time in reversed(times):
            prediction = self.predict(value, time, embeddings, guided=False)
            previous = time - stride
            alpha = (
                alphas[previous]
                if previous >= 0
                else self.scheduler.final_alpha_cumprod.to(value.device)
            )
            alpha_next = alphas[time]
            clean = (value - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
            value = alpha_next.sqrt() * clean + (1 - alpha_next).sqrt() * prediction
        return value

    @torch.no_grad()
    def denoise(self, latents, timestep, embeddings):
        time_tensor = torch.tensor([timestep], device=latents.device)
        noisy = self.scheduler.add_noise(latents, torch.randn_like(latents), time_tensor)
        if not self.full_denoising:
            prediction = self.predict(noisy, timestep, embeddings)
            return self.scheduler.step(prediction, timestep, noisy).pred_original_sample
        times = self.scheduler.timesteps[self.scheduler.timesteps <= timestep].tolist()
        inverted = self.invert(latents, times, embeddings)
        value = kernel_mix(noisy, inverted, self.delta_t, self.bandwidth)
        for time in times:
            prediction = self.predict(value, time, embeddings)
            value = self.scheduler.step(prediction, time, value).prev_sample
        return value

    @torch.autocast("cuda", enabled=False)
    def __call__(
        self,
        rgb,
        prompt_utils,
        elevation,
        azimuth,
        camera_distances,
        rgb_as_latents=False,
        return_images=False,
        **kwargs,
    ):
        images = F.interpolate(
            rgb.permute(0, 3, 1, 2).float(),
            (self.cfg.image_size, self.cfg.image_size),
            mode="bilinear",
            align_corners=False,
        )
        latents = self.encode_images(images)
        embeddings = prompt_utils.get_text_embeddings(
            elevation, azimuth, camera_distances, self.cfg.view_dependent_prompting
        )
        times = torch.randint(
            self.min_step, self.max_step + 1, (len(latents),), device=latents.device
        )
        (conditional, unconditional) = embeddings.chunk(2)
        targets = []
        for index, time in enumerate(times.tolist()):
            text = torch.cat((conditional[index : index + 1], unconditional[index : index + 1]))
            targets.append(self.denoise(latents[index : index + 1].detach(), time, text))
        target = torch.cat(targets)
        gradient = torch.nan_to_num(latents.detach() - target)
        if self.grad_clip is not None:
            gradient = gradient.clamp(-self.grad_clip, self.grad_clip)
        target = (latents - gradient).detach()
        output = {
            "loss_sds": 0.5 * F.mse_loss(latents, target, reduction="sum") / len(latents),
            "grad_norm": gradient.norm(),
            "bandwidth": self.bandwidth,
            "min_step": self.min_step,
            "max_step": self.max_step,
        }
        if return_images:
            output["z_0"] = self.decode_latents(target).permute(0, 2, 3, 1)
        return output
