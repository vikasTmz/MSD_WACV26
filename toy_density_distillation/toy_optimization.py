"""Shared optimization loop for ideal and learned score models."""

from dataclasses import dataclass

import torch
from tqdm.auto import trange

from probabilistic_distillation import estimate_gradient
from toy_datasets import make_grid


@dataclass
class ExperimentConfig:
    dataset: str = "fractal"
    samples: int = 128
    resolution: int = 48
    landscape_resolution: int = 64
    iterations: int = 150
    learning_rate: float = 0.08
    optimizer: str = "adam"
    bandwidth: float = 0.316
    bandwidth_min: float = 0.03
    steps: int = 20
    batch_size: int = 4096
    inversion: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.dataset not in {"fractal", "spiral", "pinwheel"}:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        for name in ("samples", "iterations", "steps", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if min(self.resolution, self.landscape_resolution) < 2:
            raise ValueError("Grid resolutions must be at least 2")
        if self.learning_rate <= 0 or not 0 < self.bandwidth_min <= self.bandwidth:
            raise ValueError("Require lr > 0 and 0 < bandwidth_min <= bandwidth")
        if self.optimizer not in {"adam", "vgd"}:
            raise ValueError("optimizer must be adam or vgd")

    def bandwidth_at(self, iteration):
        fraction = iteration / max(self.iterations - 1, 1)
        return self.bandwidth + fraction * (self.bandwidth_min - self.bandwidth)


def gradient_field(field, method, config, device):
    """The displayed landscape is the field at the initial optimization state."""
    torch.manual_seed(config.seed)
    grid = make_grid(config.dataset, config.landscape_resolution, device)
    estimate = estimate_gradient(
        grid,
        field,
        method,
        samples=config.samples,
        bandwidth=config.bandwidth,
        steps=config.steps,
        batch_size=config.batch_size,
        inversion=config.inversion,
    )
    return grid, estimate


def optimize(field, method, config, device, progress=True):
    torch.manual_seed(config.seed)
    points = torch.nn.Parameter(make_grid(config.dataset, config.resolution, device))
    optimizer_cls = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    optimizer = optimizer_cls([points], lr=config.learning_rate)
    history = []
    for iteration in trange(config.iterations, desc=method, disable=not progress):
        fraction = iteration / max(config.iterations - 1, 1)
        sigma_max = 0.95 - fraction * 0.89 if method == "SDI" else 0.95
        estimate = estimate_gradient(
            points.detach(),
            field,
            method,
            samples=config.samples,
            bandwidth=config.bandwidth_at(iteration),
            steps=config.steps,
            batch_size=config.batch_size,
            sigma_max=sigma_max,
            inversion=config.inversion,
        )
        optimizer.zero_grad(set_to_none=True)
        points.grad = estimate.mean
        optimizer.step()
        if not torch.isfinite(points).all():
            raise FloatingPointError(f"{method} diverged at iteration {iteration}")
        history.append(float(estimate.mean.norm(dim=-1).mean()))
    return points.detach(), history
