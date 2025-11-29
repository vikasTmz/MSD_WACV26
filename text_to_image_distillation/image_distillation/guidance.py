"""The active 2D guidance path, extracted from the original Threestudio integration."""

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from .config import RunConfig
from .schedules import kernel_mix, msd_state


def classifier_free_guidance(conditional, unconditional, scale: float):
    """Preserve the source convention: scale=7.5 equals standard CFG scale=8.5."""
    return conditional + scale * (conditional - unconditional)


class StableDiffusionGuidance:
    def __init__(self, config: RunConfig):
        self.device = torch.device(config.device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is unavailable; install a CUDA PyTorch build or use --device cpu"
                )
            if self.device.index is not None and self.device.index >= torch.cuda.device_count():
                raise ValueError(f"{config.device} is not a visible CUDA device")
        self.dtype = torch.float16 if config.precision == "float16" else torch.float32
        self.pipe = StableDiffusionPipeline.from_pretrained(
            config.model,
            revision=config.revision,
            cache_dir=config.cache_dir,
            local_files_only=config.local_files_only,
            torch_dtype=self.dtype,
            use_safetensors=True,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        for module in (self.pipe.vae, self.pipe.unet, self.pipe.text_encoder):
            module.eval().requires_grad_(False)
        # VAE runs in float32 even with --precision float16; this avoids decoder overflow.
        self.pipe.vae.to(dtype=torch.float32)
        self.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.scheduler.set_timesteps(config.ddim_steps, device=self.device)
        if self.scheduler.config.num_train_timesteps != 1000:
            raise ValueError("this experiment's schedules require a 1000-timestep SD 1.x/2.x model")
        self.delta_t = float((self.scheduler.timesteps[0] - self.scheduler.timesteps[1]).item())
        self.vae_scale = self.pipe.vae_scale_factor
        self.latent_channels = self.pipe.unet.config.in_channels
        self.embeddings = None

    @torch.no_grad()
    def set_prompt(self, prompt: str, negative_prompt: str) -> None:
        # Conditional first, unconditional second, matching the original prompt processor.
        tokens = self.pipe.tokenizer(
            [prompt, negative_prompt],
            padding="max_length",
            truncation=True,
            max_length=self.pipe.tokenizer.model_max_length,
            return_tensors="pt",
        )
        kwargs = {}
        if getattr(self.pipe.text_encoder.config, "use_attention_mask", False):
            kwargs["attention_mask"] = tokens.attention_mask.to(self.device)
        self.embeddings = self.pipe.text_encoder(tokens.input_ids.to(self.device), **kwargs)[0]

    def encode(self, image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        posterior = self.pipe.vae.encode(image.float() * 2 - 1).latent_dist
        return posterior.sample(generator=generator) * self.pipe.vae.config.scaling_factor

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        decoded = self.pipe.vae.decode(latents.float() / self.pipe.vae.config.scaling_factor).sample
        return (decoded * 0.5 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def predict(self, latents: torch.Tensor, timestep: int, scale: float) -> torch.Tensor:
        model_input = torch.cat([latents, latents]).to(self.dtype)
        prediction = self.pipe.unet(
            model_input, timestep, encoder_hidden_states=self.embeddings.to(self.dtype)
        ).sample.float()
        conditional, unconditional = prediction.chunk(2)
        return classifier_free_guidance(conditional, unconditional, scale)

    @torch.no_grad()
    def target(
        self,
        image: torch.Tensor,
        latents: torch.Tensor | None,
        step: int,
        config: RunConfig,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, dict]:
        """Compute a detached RGB target; optimize() applies the source image-MSE loss."""
        center = self.encode(image, generator) if latents is None else latents.detach()
        state = msd_state(step, config.full_denoising_start)
        timestep = (
            state.timestep
            if config.method == "msd"
            else int(torch.randint(20, 980, (), device=self.device, generator=generator).item())
        )
        noise = torch.randn(
            center.shape, device=self.device, dtype=center.dtype, generator=generator
        )
        noisy = self.scheduler.add_noise(
            center, noise, torch.tensor([timestep], device=self.device)
        )
        if config.method == "msd":
            noisy = kernel_mix(noisy, center, self.delta_t, state.bandwidth)
        if config.method == "msd" and state.full_denoising:
            # Preserve the source's DDIM grid and high-noise-only kernel correction.
            for time in self.scheduler.timesteps[self.scheduler.timesteps <= timestep].tolist():
                prediction = self.predict(noisy, time, config.guidance_scale)
                noisy = self.scheduler.step(prediction, time, noisy).prev_sample
                if time > 400:
                    noisy = kernel_mix(noisy, center, self.delta_t, state.bandwidth)
            clean = noisy
        else:
            prediction = self.predict(noisy, timestep, config.guidance_scale)
            clean = self.scheduler.step(prediction, timestep, noisy).pred_original_sample
        return self.decode(clean), {
            "timestep": timestep,
            "bandwidth": state.bandwidth if config.method == "msd" else None,
            "full_denoising": config.method == "msd" and state.full_denoising,
        }
