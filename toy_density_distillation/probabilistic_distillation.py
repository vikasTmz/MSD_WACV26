"""Score distillation estimators and diffusion solvers.

All denoisers use the EDM additive-noise convention:
z = x + sigma * epsilon, D(z, sigma) = z + sigma**2 * score(z, sigma).
Returned vectors are descent gradients, so an optimizer subtracts them.
"""

from dataclasses import dataclass

import torch

from toy_models import IdealDenoiser


class ScoreField:
    """Optional CFG/autoguidance around any object exposing score(x, sigma).

    guidance=1 uses the main model. A secondary unconditional model gives CFG;
    an earlier/weaker class-conditional model gives autoguidance. Evaluation
    counts include both models and are measured per query point.
    """

    def __init__(
        self, model, guidance_model=None, guidance=1.0, batch_size=4096, guidance_interval=None
    ):
        self.model = model
        self.guidance_model = guidance_model
        self.guidance = guidance
        self.batch_size = batch_size
        self.guidance_interval = guidance_interval
        self.evaluations = 0

    @torch.no_grad()
    def score(self, x, sigma):
        noise = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).broadcast_to(x.shape[:-1])
        result = []
        for points, levels in zip(x.split(self.batch_size), noise.split(self.batch_size)):
            score = self.model.score(points, levels)
            self.evaluations += len(points)
            if self.guidance_model is not None and self.guidance != 1:
                mask = torch.ones_like(levels, dtype=torch.bool)
                if self.guidance_interval is not None:
                    low, high = self.guidance_interval
                    mask = (levels > low) & (levels <= high)
                if mask.any():
                    secondary = self.guidance_model.score(points[mask], levels[mask])
                    self.evaluations += int(mask.sum())
                    score[mask] = secondary.lerp(score[mask], self.guidance)
            result.append(score)
        return torch.cat(result)

    def denoise(self, x, sigma):
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        return x + sigma.square().unsqueeze(-1) * self.score(x, sigma)


@dataclass
class GradientEstimate:
    mean: torch.Tensor
    samples: torch.Tensor
    evaluations: int


@torch.no_grad()
def diffusion_sample(field, count, device, steps=32, sigma_min=0.002, sigma_max=5.0):
    """Deterministic EDM/Heun sampler used as the paper's DDIM baseline."""
    ramp = torch.linspace(0, 1, steps, device=device)
    sigmas = (sigma_max ** (1 / 7) + ramp * (sigma_min ** (1 / 7) - sigma_max ** (1 / 7))) ** 7
    sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
    x = torch.randn(count, 2, device=device) * sigma_max
    for current, following in zip(sigmas[:-1], sigmas[1:]):
        derivative = -current * field.score(x, current)
        proposal = x + (following - current) * derivative
        if following > 0:
            derivative_next = -following * field.score(proposal, following)
            proposal = x + (following - current) * (derivative + derivative_next) / 2
        x = proposal
    return x


@torch.no_grad()
def invert(field, x, sigma_max, steps, sigma_min=0.05):
    """Deterministic probability-flow inversion; retain the trajectory for MSD."""
    levels = torch.linspace(sigma_min, sigma_max, steps + 1, device=x.device)
    states = [x.clone()]
    for current, following in zip(levels[:-1], levels[1:]):
        derivative = -current * field.score(states[-1], current)
        states.append(states[-1] + (following - current) * derivative)
    return levels, states


@torch.no_grad()
def msd_samples(field, x, bandwidth, steps=20, inversion=False, sigma_max=0.95, sigma_min=0.05):
    """Product-score sampling with the exponential kernel update (Eq. 15)."""
    if inversion:
        levels, states = invert(field, x, sigma_max, steps, sigma_min)
        levels, states = levels.flip(0), states[::-1]
        dt = levels[0] - levels[1]
        contraction = torch.exp(-dt / bandwidth**2)
        current = states[0] + (sigma_max * torch.randn_like(x) - states[0]) * contraction
    else:
        levels = torch.linspace(sigma_max, sigma_min, steps + 1, device=x.device)
        current = sigma_max * torch.randn_like(x)
        states = None
    for index, (sigma, following) in enumerate(zip(levels[:-1], levels[1:])):
        dt = following - sigma
        current = current - dt * sigma * field.score(current, sigma)
        # Integrate the stiff attraction term analytically, after the score step.
        center = x if states is None else states[index + 1]
        if states is None or 0.1 < sigma <= 0.6:
            current = center + (current - center) * torch.exp(dt / bandwidth**2)
    return x - current


@torch.no_grad()
def estimate_gradient(
    points,
    field,
    method,
    *,
    samples=128,
    bandwidth=0.316,
    steps=20,
    batch_size=4096,
    sigma_min=0.05,
    sigma_max=0.95,
    inversion=False,
    reference=None,
):
    """Estimate one vector per point, with bounded query batches.

    VSD uses the current particles as an empirical variational denoiser; it does
    not train a second network. Both scores see the same noisy query.
    SDI is deterministic and is evaluated only once per point.
    """
    if method not in {"SDS", "VSD", "SDI", "MSD"}:
        raise ValueError(f"Unknown method: {method}")
    before = field.evaluations
    variational = None
    if method == "VSD":
        variational = IdealDenoiser(
            points if reference is None else reference, batch_size=min(batch_size, 512)
        )
    point_batch = max(1, batch_size // samples)
    means, individual = [], []
    for group in points.split(point_batch):
        if method == "SDI":
            _, trajectory = invert(field, group, sigma_max, steps, sigma_min)
            noisy = trajectory[-1]
            noise = (noisy - group) / sigma_max
            gradient = -sigma_max * field.score(noisy, sigma_max) - noise
            estimates = gradient[:, None, :].expand(-1, samples, -1)
        else:
            x = group.repeat_interleave(samples, dim=0)
            if method == "MSD":
                gradient = msd_samples(field, x, bandwidth, steps, inversion, sigma_max, sigma_min)
            else:
                sigma = torch.rand(len(x), device=x.device) * (sigma_max - sigma_min) + sigma_min
                noise = torch.randn_like(x)
                noisy = x + sigma[:, None] * noise
                predicted = -sigma[:, None] * field.score(noisy, sigma)
                if variational is None:
                    gradient = predicted - noise
                else:
                    gradient = predicted + sigma[:, None] * variational.score(noisy, sigma)
                    # Empirical variational-score evaluations also count toward cost.
                    field.evaluations += len(x)
            estimates = gradient.reshape(len(group), samples, 2)
        if not torch.isfinite(estimates).all():
            raise FloatingPointError(f"{method} produced non-finite gradients")
        means.append(estimates.mean(1))
        individual.append(estimates.cpu())
    return GradientEstimate(torch.cat(means), torch.cat(individual), field.evaluations - before)
