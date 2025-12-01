"""CLIP embeddings for side, front, back, and overhead views."""

from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, CLIPTextModel

import threestudio
from threestudio.utils.base import BaseObject


@dataclass
class PromptProcessorOutput:
    embeddings: torch.Tensor
    front_threshold: float
    back_threshold: float
    overhead_threshold: float

    def get_text_embeddings(self, elevation, azimuth, camera_distances, view_dependent=True):
        indices = torch.zeros_like(elevation, dtype=torch.long)
        if view_dependent:
            angle = (azimuth + 180) % 360 - 180
            indices[:] = 1
            indices[angle.abs() < self.front_threshold] = 2
            indices[angle.abs() > 180 - self.back_threshold] = 3
            indices[elevation > self.overhead_threshold] = 4
        conditional = self.embeddings[indices]
        unconditional = self.embeddings[5:6].expand(len(indices), -1, -1)
        return torch.cat((conditional, unconditional))


@threestudio.register("stable-diffusion-prompt-processor")
class StableDiffusionPromptProcessor(BaseObject):
    @dataclass
    class Config(BaseObject.Config):
        pretrained_model_name_or_path: str = "LanguageMachines/stable-diffusion-2-1-base"
        revision: str | None = None
        cache_dir: str | None = None
        local_files_only: bool = False
        prompt: str = ""
        negative_prompt: str = ""
        prompt_front: str | None = None
        prompt_side: str | None = None
        prompt_back: str | None = None
        prompt_overhead: str | None = None
        front_threshold: float = 45.0
        back_threshold: float = 45.0
        overhead_threshold: float = 60.0
        use_perp_neg: bool = False

    @torch.no_grad()
    def configure(self):
        if self.cfg.use_perp_neg:
            raise ValueError("use_perp_neg must be false for MSD guidance")
        kwargs = dict(
            revision=self.cfg.revision,
            cache_dir=self.cfg.cache_dir,
            local_files_only=self.cfg.local_files_only,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.pretrained_model_name_or_path, subfolder="tokenizer", **kwargs
        )
        encoder = (
            CLIPTextModel.from_pretrained(
                self.cfg.pretrained_model_name_or_path,
                subfolder="text_encoder",
                use_safetensors=True,
                **kwargs,
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        prompts = [self.cfg.prompt]
        for direction in ("side", "front", "back", "overhead"):
            prompts.append(
                getattr(self.cfg, f"prompt_{direction}") or f"{self.cfg.prompt}, {direction} view"
            )
        prompts.append(self.cfg.negative_prompt)
        tokens = tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        )
        embeddings = encoder(tokens.input_ids.to(self.device))[0].detach()
        self.output = PromptProcessorOutput(
            embeddings,
            self.cfg.front_threshold,
            self.cfg.back_threshold,
            self.cfg.overhead_threshold,
        )
        del encoder

    def __call__(self):
        return self.output
