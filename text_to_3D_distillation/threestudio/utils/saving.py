"""Render panels and turntable videos."""

import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


class SaverMixin:
    def set_save_dir(self, directory):
        self._save_dir = Path(directory)
        self._save_dir.mkdir(parents=True, exist_ok=True)

    def save_image_grid(self, filename, entries, **kwargs):
        images = []
        for entry in entries:
            value = entry["img"].detach().float().cpu().numpy()
            if entry.get("kwargs", {}).get("data_format") == "CHW":
                value = value.transpose(1, 2, 0)
            if value.ndim == 2:
                value = np.repeat(value[..., None], 3, axis=-1)
            images.append(Image.fromarray((np.clip(value, 0, 1) * 255).round().astype(np.uint8)))
        height = images[0].height
        images = [
            picture.resize((round(picture.width * height / picture.height), height))
            for picture in images
        ]
        panel = Image.new("RGB", (sum((picture.width for picture in images)), height))
        offset = 0
        for picture in images:
            panel.paste(picture, (offset, 0))
            offset += picture.width
        path = self._save_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.save(path)

    def save_img_sequence(self, filename, directory, pattern, fps=30, **kwargs):
        expression = re.compile(pattern)
        frames = sorted(
            (p for p in (self._save_dir / directory).iterdir() if expression.fullmatch(p.name)),
            key=lambda p: int(expression.fullmatch(p.name).group(1)),
        )
        if not frames:
            return
        with imageio.get_writer(self._save_dir / f"{filename}.mp4", fps=fps) as writer:
            for path in frames:
                writer.append_data(imageio.imread(path))
