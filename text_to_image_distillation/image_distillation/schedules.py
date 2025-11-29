"""The experiment's bandwidth/noise schedule and optimizer learning-rate schedule."""

import math
from dataclasses import dataclass

from .config import RunConfig


@dataclass(frozen=True)
class MSDState:
    bandwidth: float
    timestep: int
    full_denoising: bool


def msd_state(step: int, full_denoising_start: int = 180) -> MSDState:
    """Return settings for a zero-based optimization step (the original 400-step schedule)."""
    if step < 0:
        raise ValueError("step must be nonnegative")
    if step < 180:
        bandwidth = 300 + (85 - 300) * step / 179
        noise_fraction = 0.92 + (0.78 - 0.92) * step / 179
    elif step < 300:
        bandwidth = 85 + (75 - 85) * (step - 180) / 119
        noise_fraction = 0.78 + (0.6 - 0.78) * (step - 180) / 119
    else:
        # A floor avoids division by zero for runs longer than the original 400 steps.
        bandwidth = max(1e-150, 75 * math.exp(-0.4 * (step - 299)))
        noise_fraction = 0.6
    return MSDState(bandwidth, int(1000 * noise_fraction), step >= full_denoising_start)


def kernel_mix(sample, center, delta_t: float, bandwidth: float):
    """Exact exponential pull toward the current latent image (MSD, Eq. 15)."""
    if bandwidth <= 0 or delta_t < 0:
        raise ValueError("bandwidth must be positive and delta_t must be nonnegative")
    exponent = -delta_t / bandwidth**2
    return math.exp(exponent) * sample - math.expm1(exponent) * center


def learning_rate(step: int, config: RunConfig) -> float:
    if config.late_lr is not None and step >= config.late_lr_start:
        return config.late_lr
    if config.lr_schedule == "constant":
        return config.lr
    warmup = config.warmup_steps
    if warmup is None:
        warmup = min(100, config.steps // 4)
    if step < warmup:
        return config.lr * (step + 1) / warmup
    # Keep the original decay horizon: 1.5 times the optimization length.
    progress = (step - warmup) / max(1, int(1.5 * config.steps) - warmup)
    return config.lr * max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
