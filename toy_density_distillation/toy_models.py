"""Empirical ideal denoiser and the EDM2 scalar log-density network."""

import copy
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import trange

from toy_datasets import DATASETS


class IdealDenoiser:
    """Equation 16: Gaussian-weighted mean of a fixed set of data samples.

    Only a query batch by reference-sample distance matrix is materialized.
    The softmax prevents underflow far from the data or at small noise levels.
    """

    def __init__(self, samples, batch_size=512):
        self.samples = samples.detach()
        self.batch_size = batch_size

    @torch.no_grad()
    def denoise(self, x, sigma):
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        sigma = sigma.broadcast_to(x.shape[:-1]).reshape(-1)
        if torch.any(sigma <= 0):
            raise ValueError("The ideal denoiser requires sigma > 0")
        result = []
        for points, noise in zip(
            x.reshape(-1, 2).split(self.batch_size), sigma.split(self.batch_size)
        ):
            distances = torch.cdist(points, self.samples).square()
            weights = (-distances / (2 * noise[:, None].square())).softmax(-1)
            result.append(weights @ self.samples)
        return torch.cat(result).reshape_as(x)

    def score(self, x, sigma):
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype)
        return (self.denoise(x, sigma) - x) / sigma.square().unsqueeze(-1)


def normalize(x, dim=None, eps=1e-4):
    """Magnitude-preserving weight normalization from EDM2."""
    if dim is None:
        dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)


class MPSiLU(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.silu(x) / 0.596


class MPLinear(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_dim, in_dim))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize(self.weight))
        weight = normalize(self.weight) / np.sqrt(self.weight[0].numel())
        return x @ weight.t()


class ToyModel(torch.nn.Module):
    """Learn log p(x; sigma), then differentiate with respect to x for the score.

    Architecture and score-matching training adapted from NVIDIA's EDM2 toy
    example. The scalar output is an unnormalized log density.
    """

    def __init__(self, in_dim=2, num_layers=4, hidden_dim=64, sigma_data=0.5):
        super().__init__()
        self.config = dict(
            in_dim=in_dim, num_layers=num_layers, hidden_dim=hidden_dim, sigma_data=sigma_data
        )
        self.sigma_data = sigma_data
        layers = [MPLinear(in_dim + 2, hidden_dim)]
        for _ in range(num_layers):
            layers.extend([MPSiLU(), MPLinear(hidden_dim, hidden_dim)])
        self.layers = torch.nn.Sequential(*layers)
        self.gain = torch.nn.Parameter(torch.zeros([]))

    def forward(self, x, sigma):
        sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device)
        sigma = sigma.broadcast_to(x.shape[:-1]).unsqueeze(-1).clamp_min(1e-6)
        x = x / (self.sigma_data**2 + sigma**2).sqrt()
        features = self.layers(torch.cat([x, sigma.log() / 4, torch.ones_like(sigma)], -1))
        return features.square().mean(-1) * self.gain / sigma.squeeze(-1) - 0.5 * x.square().sum(-1)

    def logp(self, x, sigma):
        return self(x, sigma)

    def score(self, x, sigma, graph=False):
        # Sampling runs under no_grad, but this network needs an input derivative.
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            score = torch.autograd.grad(self(x, sigma).sum(), x, create_graph=graph)[0]
        return score if graph else score.detach()


def save_model(model, path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(dict(config=model.config, state_dict=state, **metadata), path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ToyModel(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().requires_grad_(False)


def train_model(
    dataset,
    outdir,
    *,
    classes="A",
    iterations=4096,
    batch_size=4096,
    num_layers=4,
    hidden_dim=64,
    device="cuda",
    seed=0,
    progress=True,
):
    """Fit exact mixture scores; save EMA weights every 256 steps and at the end."""
    torch.manual_seed(seed)
    ground_truth = DATASETS[dataset](classes, device)
    model = ToyModel(num_layers=num_layers, hidden_dim=hidden_dim).to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.99))
    # EDM2 power-function EMA, relative standard deviation 0.010.
    exponent = np.roots([1, 7, 16 - 0.010**-2, 12 - 0.010**-2]).real.max()
    iterator = trange(iterations, desc=f"Train {dataset}/{classes}", disable=not progress)
    for step in iterator:
        optimizer.param_groups[0]["lr"] = 1e-2 / np.sqrt(max(step / 512, 1))
        optimizer.zero_grad(set_to_none=True)
        sigma = (torch.randn(batch_size, device=device) * 1.5 - 2.3).exp()
        with torch.no_grad():
            samples = ground_truth.sample(batch_size, sigma)
            target = ground_truth.score(samples, sigma)
        prediction = model.score(samples, sigma, graph=True)
        loss = (sigma.square() * (prediction - target).square().mean(-1)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        loss.backward()
        optimizer.step()
        beta = (1 - 1 / (step + 1)) ** (exponent + 1)
        with torch.no_grad():
            for parameter, average in zip(model.parameters(), ema.parameters()):
                average.lerp_(parameter, 1 - beta)
        if (step + 1) % 256 == 0 or step + 1 == iterations:
            path = Path(outdir) / f"iter{step + 1:04d}.pt"
            save_model(ema, path, dataset=dataset, classes=classes, iterations=step + 1, seed=seed)
            iterator.set_postfix(loss=f"{loss.item():.4f}")
    return ema
