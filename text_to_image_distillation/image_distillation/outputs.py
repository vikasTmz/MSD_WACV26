"""Small image and metadata writers; no OpenCV or external video encoder needed."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def to_image(tensor) -> Image.Image:
    array = tensor.detach()[0].float().cpu().permute(1, 2, 0).clamp(0, 1).numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


def save_progress(directory: Path, step: int, current, target) -> None:
    images = [to_image(current), to_image(target)]
    width, height = images[0].size
    panel = Image.new("RGB", (width * 2, height + 28), "white")
    draw = ImageDraw.Draw(panel)
    for column, (picture, label) in enumerate(zip(images, ("Optimized image", "Denoised target"))):
        panel.paste(picture, (column * width, 28))
        draw.text((column * width + 8, 8), f"{label} | step {step}", fill="black")
    panel.save(directory / f"step_{step:06d}.png")


def save_gif(directory: Path) -> None:
    frames = []
    for path in sorted((directory / "progress").glob("step_*.png")):
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    if frames:
        frames[0].save(
            directory / "progress.gif",
            save_all=True,
            append_images=frames[1:],
            duration=400,
            loop=0,
        )
    for frame in frames:
        frame.close()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
