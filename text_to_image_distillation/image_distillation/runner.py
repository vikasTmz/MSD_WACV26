"""One image per run; multiple guidance samples are averaged within each update."""

import csv
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm.auto import trange

from .config import RunConfig
from .outputs import save_gif, save_progress, to_image, write_json
from .schedules import learning_rate


def initialize(config: RunConfig, guidance, generator: torch.Generator) -> torch.Tensor:
    image = None
    if config.init_image:
        with Image.open(config.init_image) as source:
            source = ImageOps.exif_transpose(source).convert("RGB")
            source = source.resize((config.width, config.height), Image.Resampling.LANCZOS)
            array = np.asarray(source, dtype=np.float32).copy() / 255
        image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(guidance.device)
    if config.representation == "rgb":
        shape = (1, 3, config.height, config.width)
    else:
        if image is not None:
            with torch.no_grad():
                return guidance.encode(image, generator)
        shape = (
            1,
            guidance.latent_channels,
            config.height // guidance.vae_scale,
            config.width // guidance.vae_scale,
        )
    if image is not None:
        return image
    # Preserve the source's Gaussian initialization and unclamped optimization variable.
    return torch.randn(shape, device=guidance.device, dtype=torch.float32, generator=generator)


def optimize(config: RunConfig, guidance) -> Path:
    config.validate()
    directory = Path(config.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    progress_directory = directory / "progress"
    progress_directory.mkdir()
    write_json(directory / "config.json", config.to_dict())
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if guidance.device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generator = torch.Generator(device=guidance.device).manual_seed(config.seed)
    guidance.set_prompt(config.prompt, config.negative_prompt)
    parameter = torch.nn.Parameter(initialize(config, guidance, generator))
    optimizer_class = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    optimizer = optimizer_class([parameter], lr=config.lr)

    def render():
        return parameter if config.representation == "rgb" else guidance.decode(parameter)

    with torch.no_grad():
        to_image(render()).save(directory / "initial.png")
    started = time.monotonic()
    completed = 0
    status = "failed"
    last_target = None
    try:
        with (directory / "metrics.csv").open("w", newline="") as metrics:
            writer = csv.DictWriter(
                metrics,
                fieldnames=(
                    "step",
                    "loss",
                    "gradient_norm",
                    "lr",
                    "timestep",
                    "bandwidth",
                    "full_denoising",
                    "elapsed_seconds",
                ),
            )
            writer.writeheader()
            bar = trange(config.steps, desc=config.method.upper(), unit="step")
            for step in bar:
                lr = learning_rate(step, config)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                image = render()
                latent = parameter if config.representation == "latent" else None
                loss_value = 0.0
                target_sum = torch.zeros_like(image)
                time_sum = 0.0
                for sample in range(config.gradient_samples):
                    target, info = guidance.target(image.detach(), latent, step, config, generator)
                    if not torch.isfinite(target).all():
                        raise FloatingPointError(f"nonfinite denoised target at update {step + 1}")
                    # The active source path uses RGB reconstruction MSE, even for SDS.
                    loss = 0.5 * F.mse_loss(image, target.detach()) / config.gradient_samples
                    loss.backward(retain_graph=sample + 1 < config.gradient_samples)
                    loss_value += loss.detach().item()
                    target_sum.add_(target.detach() / config.gradient_samples)
                    time_sum += info["timestep"] / config.gradient_samples
                grad_norm = parameter.grad.norm().item()
                if not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"nonfinite optimizer gradient at update {step + 1}")
                optimizer.step()
                if not torch.isfinite(parameter).all():
                    raise FloatingPointError(f"nonfinite optimized image at update {step + 1}")
                completed = step + 1
                last_target = target_sum
                writer.writerow(
                    dict(
                        step=completed,
                        loss=loss_value,
                        gradient_norm=grad_norm,
                        lr=lr,
                        timestep=time_sum,
                        bandwidth=info["bandwidth"],
                        full_denoising=info["full_denoising"],
                        elapsed_seconds=time.monotonic() - started,
                    )
                )
                metrics.flush()
                bar.set_postfix(loss=f"{loss_value:.5f}", refresh=False)
                if (
                    completed % config.save_every == 0
                    or completed == config.steps
                    or completed == 1
                ):
                    with torch.no_grad():
                        save_progress(progress_directory, completed, render(), last_target)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        # Preserve a usable result and the exact optimized tensor on failure or interruption.
        with torch.no_grad():
            to_image(render()).save(
                directory / ("final.png" if status == "completed" else "partial.png")
            )
        torch.save(
            {
                "parameter": parameter.detach().cpu(),
                "completed_steps": completed,
                "representation": config.representation,
            },
            directory / "optimized.pt",
        )
        write_json(
            directory / "summary.json",
            {
                "status": status,
                "completed_steps": completed,
                "elapsed_seconds": time.monotonic() - started,
                "device": str(guidance.device),
                "versions": {
                    name: version(name) for name in ("torch", "diffusers", "transformers", "numpy")
                },
            },
        )
    if config.gif:
        save_gif(directory)
    return directory
