"""Analytic Gaussian mixtures for the fractal, spiral, and pinwheel datasets.

Fractal construction and mixture implementation adapted from NVIDIA's EDM2
toy example (Karras et al., 2024): https://github.com/NVlabs/edm2.
"""

import math
from functools import lru_cache

import numpy as np
import torch


class GaussianMixture(torch.nn.Module):
    """A mixture with exact density, Gaussian-smoothed score, and sampling."""

    def __init__(self, phi, mu, Sigma):
        super().__init__()
        weights = torch.as_tensor(np.asarray(phi), dtype=torch.float32)
        self.register_buffer("phi", weights / weights.sum())
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu), dtype=torch.float32))
        self.register_buffer("Sigma", torch.as_tensor(np.asarray(Sigma), dtype=torch.float32))
        eigenvalues, eigenvectors = torch.linalg.eigh(self.Sigma)
        self.register_buffer("eigenvalues", eigenvalues)
        self.register_buffer("eigenvectors", eigenvectors)

    def _terms(self, x, sigma):
        variance = self.eigenvalues + sigma[:, None, None].square()
        delta = self.mu - x[:, None, :]
        local = torch.einsum("bci,cij->bcj", delta, self.eigenvectors)
        log_weights = self.phi.log() - 0.5 * (
            (local.square() / variance).sum(-1)
            + variance.log().sum(-1)
            + x.shape[-1] * math.log(2 * math.pi)
        )
        component_scores = torch.einsum("bcj,cij->bci", local / variance, self.eigenvectors)
        return log_weights, component_scores

    def _evaluate(self, x, sigma, score, max_batch_size):
        shape = x.shape
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        sigma = sigma.broadcast_to(shape[:-1]).reshape(-1)
        output = []
        for points, noise in zip(
            x.reshape(-1, shape[-1]).split(max_batch_size), sigma.split(max_batch_size)
        ):
            log_weights, scores = self._terms(points, noise)
            if score:
                value = (log_weights.softmax(-1)[..., None] * scores).sum(1)
            else:
                value = log_weights.logsumexp(-1)
            output.append(value)
        return torch.cat(output).reshape(shape if score else shape[:-1])

    def logp(self, x, sigma=0, max_batch_size=2048):
        """Stable log density, including far outside the data manifold."""
        return self._evaluate(x, sigma, False, max_batch_size)

    def pdf(self, x, sigma=0, max_batch_size=2048):
        return self.logp(x, sigma, max_batch_size).exp()

    def score(self, x, sigma=0, max_batch_size=2048):
        return self._evaluate(x, sigma, True, max_batch_size)

    def sample(self, shape, sigma=0, generator=None):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        count = math.prod(shape)
        indices = torch.multinomial(self.phi, count, replacement=True, generator=generator)
        noise = torch.as_tensor(sigma, device=self.mu.device).broadcast_to(shape).reshape(-1)
        variance = self.eigenvalues[indices] + noise[:, None].square()
        normal = torch.randn(count, self.mu.shape[-1], device=self.mu.device, generator=generator)
        samples = torch.einsum("bij,bj->bi", self.eigenvectors[indices], variance.sqrt() * normal)
        return (samples + self.mu[indices]).reshape(*shape, self.mu.shape[-1])


def _segment(components, cls, position, direction, length, thickness, size, weight, scale):
    covariance = (
        np.outer(direction, direction) + (np.eye(2) - np.outer(direction, direction)) * thickness**2
    ) * np.outer(size, size)
    for fraction in np.linspace(0.07, 0.93, 8):
        mean = (position + direction * length * fraction) * scale
        components.append((cls, weight, mean, covariance))


def _mixture(components, classes, device):
    selected = [c for c in components if c[0] in classes]
    if not selected:
        raise ValueError(f"No components for classes {classes!r}")
    _, weights, means, covariances = zip(*selected)
    return GaussianMixture(weights, means, covariances).to(device)


@lru_cache(None)
def fractal(classes="A", device="cpu", seed=2):
    """Two branching trees: class A above the origin, class B below."""
    rng = np.random.RandomState(seed)
    scale = np.array([1.3136, 1.3844])
    components = []

    def branch(cls, depth, position, angle):
        if depth == 5:
            return
        direction = np.array([np.cos(angle), np.sin(angle)])
        length = 0.292 * 0.8**depth * (rng.randn() * 0.2 + 1)
        _segment(
            components,
            cls,
            position,
            direction,
            length,
            0.2 * 0.8**depth / length,
            scale * length * 0.06,
            length * 0.5**depth,
            scale,
        )
        for sign in (1, -1):
            branch(
                cls,
                depth + 1,
                position + direction * length,
                angle + sign * 0.7**depth * (rng.randn() * 0.2 + 1),
            )

    for cls, angle in (("A", np.pi / 2), ("B", 3 * np.pi / 2)):
        branch(cls, 0, np.array([0.0030, 0.0325]), angle)
    return _mixture(components, classes, device)


@lru_cache(None)
def spiral(classes="A", device="cpu"):
    """An unlabeled spiral with density decreasing toward the outer end."""
    scale = np.array([1.3136, 1.3844])
    position = np.array([0.08, -0.2])
    angle, radius, length = 0.0, 0.05, 0.05
    components = []
    for depth in range(80):
        direction = np.array([np.cos(angle), np.sin(angle)])
        _segment(
            components,
            "A",
            position,
            direction,
            length,
            3,
            scale * length * 0.07,
            length * 0.97**depth,
            scale,
        )
        angle += length / np.sqrt(0.05**2 + radius**2)
        radius = 0.2 + 0.05 * angle
        position = position + direction * length
    return _mixture(components, classes, device)


@lru_cache(None)
def pinwheel(classes="A", device="cpu"):
    """Five curved arms, each with a nonuniform density along its length."""
    scale = np.array([1.3136, 1.3844])
    origin = np.array([0.06, -0.04])
    factors = [10, 6, 4, 2, 1, 0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 25]
    components = []
    for arm in range(1, 6):
        angle = 2 * arm * np.pi / 5
        # Preserve the original arm placement without mutating a default argument.
        origin = origin + 0.1 * np.array([np.cos(angle), np.sin(angle)])
        position = origin.copy()
        for factor in factors:
            direction = np.array([np.cos(angle), np.sin(angle)])
            length = 1.2 * 0.04
            _segment(
                components,
                "A",
                position,
                direction,
                length,
                5,
                scale * length * 0.07,
                1.2 * length * np.exp(-0.3 * factor),
                scale,
            )
            angle -= 0.04 * 5
            position = position + direction * length
    return _mixture(components, classes, device)


DATASETS = {"fractal": fractal, "spiral": spiral, "pinwheel": pinwheel}


def bounds(dataset):
    return (-1.0, 1.5) if dataset == "fractal" else (-1.2, 1.2)


def make_grid(dataset, resolution, device="cpu"):
    axis = torch.linspace(*bounds(dataset), resolution, device=device)
    xx, yy = torch.meshgrid(axis, axis, indexing="xy")
    return torch.stack((xx.flatten(), yy.flatten()), dim=-1)
