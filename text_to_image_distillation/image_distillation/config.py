"""Validated run settings. This module does not import the model dependencies."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_MODEL = "LanguageMachines/stable-diffusion-2-1-base"
DEFAULT_REVISION = "2579f99c90b5a3019fc115ee9566d5ec4f17fccf"
DEFAULT_OUTPUT_ROOT = "/data/vikas/msd_outputs/text_to_image_distillation"


@dataclass(frozen=True)
class RunConfig:
    prompt: str = ""
    negative_prompt: str = ""
    method: str = "msd"
    model: str = DEFAULT_MODEL
    revision: str | None = None
    device: str = "cuda:0"
    precision: str = "float32"
    steps: int = 400
    seed: int = 42
    guidance_scale: float = 7.5
    gradient_samples: int = 1
    lr: float = 0.05
    optimizer: str = "adam"
    lr_schedule: str = "cosine"
    warmup_steps: int | None = None
    late_lr: float | None = 0.01
    late_lr_start: int = 300
    ddim_steps: int = 20
    full_denoising_start: int = 180
    representation: str = "rgb"
    width: int = 512
    height: int = 512
    init_image: str | None = None
    save_every: int = 50
    output_dir: str = ""
    cache_dir: str = DEFAULT_OUTPUT_ROOT + "/model-cache"
    local_files_only: bool = False
    gif: bool = False

    def validate(self) -> None:
        for field in ("steps", "gradient_samples", "ddim_steps", "save_every", "width", "height"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("seed", "full_denoising_start", "late_lr_start"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.seed >= 2**32:
            raise ValueError("seed must be smaller than 2**32")
        if self.warmup_steps is not None and (
            type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= self.steps
        ):
            raise ValueError("warmup_steps must be between 0 and steps")
        if self.width % 8 or self.height % 8 or min(self.width, self.height) < 64:
            raise ValueError("width and height must be multiples of 8 and at least 64")
        if not 2 <= self.ddim_steps <= 1000:
            raise ValueError("ddim_steps must be between 2 and 1000")
        for field in ("lr", "guidance_scale"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{field} must be a number")
            if not math.isfinite(value) or value < 0 or (field == "lr" and value == 0):
                raise ValueError(f"invalid {field}: {value}")
        if self.late_lr is not None and (
            isinstance(self.late_lr, bool)
            or not isinstance(self.late_lr, (float, int))
            or not math.isfinite(self.late_lr)
            or self.late_lr <= 0
        ):
            raise ValueError("late_lr must be a positive number or null")
        choices = {
            "method": ("msd", "sds"),
            "precision": ("float32", "float16"),
            "representation": ("rgb", "latent"),
            "optimizer": ("adam", "sgd"),
            "lr_schedule": ("cosine", "constant"),
        }
        for field, allowed in choices.items():
            if getattr(self, field) not in allowed:
                raise ValueError(f"{field} must be one of {allowed}")
        for field in ("prompt", "model", "device", "output_dir", "cache_dir"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError(f"{field} must be a nonempty string")
        if not isinstance(self.negative_prompt, str):
            raise ValueError("negative_prompt must be a string")
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValueError("revision must be a nonempty string or null")
        for field in ("local_files_only", "gif"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be true or false")
        if self.init_image is not None and not Path(self.init_image).is_file():
            raise ValueError(f"initial image does not exist: {self.init_image}")
        if self.device != "cpu" and not (
            self.device == "cuda" or self.device.startswith("cuda:") and self.device[5:].isdigit()
        ):
            raise ValueError("device must be cpu, cuda, or cuda:N")
        if self.device == "cpu" and self.precision == "float16":
            raise ValueError("use float32 on CPU")

    def to_dict(self) -> dict:
        return asdict(self)
