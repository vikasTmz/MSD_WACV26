"""Spatial bounds shared by implicit geometry models."""

from dataclasses import dataclass

import torch

from threestudio.utils.base import BaseModule
from threestudio.utils.ops import scale_tensor


def contract_to_unisphere(points, bbox, unbounded=False):
    points = scale_tensor(points, bbox, (0, 1))
    if unbounded:
        points = points * 2 - 1
        magnitude = points.norm(dim=-1, keepdim=True)
        points = torch.where(
            magnitude > 1,
            (2 - 1 / magnitude.clamp_min(1)) * points / magnitude.clamp_min(1),
            points,
        )
        points = points / 4 + 0.5
    return points


class BaseGeometry(BaseModule):
    pass


class BaseImplicitGeometry(BaseGeometry):
    @dataclass
    class Config(BaseModule.Config):
        radius: float = 1.0

    def configure(self):
        self.register_buffer("bbox", torch.tensor([[-self.cfg.radius] * 3, [self.cfg.radius] * 3]))
        self.unbounded = False
