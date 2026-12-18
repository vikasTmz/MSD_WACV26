"""Ambient adaptation of toy_density_distillation/{probabilistic_distillation,toy_optimization}.py."""
import math
from dataclasses import dataclass

import torch

from denoisers import empirical

METHODS = ("msd", "sdi", "vsd", "sds")


@dataclass(frozen=True)
class Options:
    side: int = 24
    iterations: int = 150
    samples: int = 8
    steps: int = 20
    lr: float = .08
    bandwidth: float = .10
    minimum: float = .03
    low: float = .05
    high: float = .95
    seed: int = 42

    def __post_init__(self):
        if self.samples < 1 or self.steps < 1:
            raise ValueError("Samples and steps must be positive")
        if not 0 < self.minimum <= self.bandwidth:
            raise ValueError("Require 0 < minimum <= bandwidth")

    def bandwidth_at(self, fraction):
        return self.bandwidth + fraction*(self.minimum-self.bandwidth)


def initial_grid(plane, side):
    axis = torch.linspace(-1, 1.5, side)
    return torch.cartesian_prod(axis, axis) @ plane.T


def estimate(model, method, points, fraction, config, gen):
    """Descent gradients. (z - D(z, s))/s is the predicted additive noise."""
    lo, hi = config.low, config.high
    if method == "sdi":
        hi += fraction*(.06-hi)
        dt = (hi-lo)/config.steps
        z = points
        for j in range(config.steps):
            s = lo + j*dt
            z = z + (dt/s)*(z-model.clean(z, s))
        return (points-model.clean(z, hi))/hi

    x = points.repeat_interleave(config.samples, dim=0)
    if method == "msd":
        z = hi*torch.randn(x.shape, generator=gen)
        dt = (lo-hi)/config.steps
        bandwidth = config.bandwidth_at(fraction)
        contraction = math.exp(dt/bandwidth**2)
        for j in range(config.steps):
            s = hi+j*dt
            proposal = z + (dt/s)*(z-model.clean(z, s))
            z = x + (proposal-x)*contraction
            # After contraction all draws for each particle can be bitwise
            # identical. The remaining deterministic steps then need one copy.
            if len(z) > len(points) and j in (2, 5, 9, 14):
                grouped = z.view(len(points), config.samples, -1)
                if torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
                    x, z = points, grouped[:, 0].contiguous()
        if len(z) == len(points):
            return points-z
        gradients = x-z
    else:
        s = lo+(hi-lo)*torch.rand(len(x), 1, generator=gen)
        z = x+s*torch.randn(x.shape, generator=gen)
        if method == "vsd":
            baseline = empirical(z, s, points)
        elif method == "sds":
            baseline = x
        else:
            raise ValueError(method)
        # Bound the denoiser's temporary activations at high draw counts.
        clean = torch.cat([model.clean(y, sigma)
                           for y, sigma in zip(z.split(4096), s.split(4096))])
        gradients = (baseline-clean)/s
    return gradients.view(len(points), config.samples, -1).mean(1)


@torch.no_grad()
def optimize(model, plane, method, config):
    # Coordinatewise Adam is not rotation equivariant. Keep even oracle runs
    # in the full D-space, projecting back only to save display coordinates.
    points = initial_grid(plane, config.side)
    gen = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.Adam([points], lr=config.lr)
    track = [points @ plane]
    for i in range(config.iterations):
        fraction = i/max(1, config.iterations-1)
        points.grad = estimate(model, method, points, fraction, config, gen)
        optimizer.step()
        if not points.isfinite().all():
            raise FloatingPointError(f"{method} diverged at iteration {i}")
        track.append(points @ plane)
    return torch.stack(track)
