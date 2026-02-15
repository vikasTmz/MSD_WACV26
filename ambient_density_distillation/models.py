"""Fractal data, noise paths and direct-prediction networks. CPU, float32."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
GEOMETRY = ROOT / "web/fractal.js"
DIMS = (2, 8, 16, 64, 256, 512)
FORMS = ("flow", "vp")
PREDICTIONS = ("x", "eps", "v")


def digest(*items):
    h = hashlib.sha256()
    for item in items:
        data = item.read_bytes() if isinstance(item, Path) else str(item).encode()
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()[:20]


def atomic_save(path, write):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as out:
            write(out)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def projection(d):
    # Haar 2-frame. Independent of the training and evaluation generators.
    generator = torch.Generator().manual_seed(1024 + d)
    q, r = torch.linalg.qr(torch.randn(d, 2, generator=generator, dtype=torch.double))
    return (q * r.diag().sign()).float()


class Fractal:
    """Class A, using the same fixed 31 branches as the browser's reference."""
    def __init__(self):
        source = GEOMETRY.read_text().split("const trees =", 1)[1].strip().rstrip(";")
        branches = torch.tensor(json.loads(source)["A"])
        f = torch.linspace(.07, .93, 8)
        self.mu = (branches[:, None, :2] + f[None, :, None]*branches[:, None, 2:4]).flatten(0, 1)
        self.weights = branches[:, 4].repeat_interleave(8)
        self.weights /= self.weights.sum()
        a, b, c = branches[:, 5:].repeat_interleave(8, 0).T
        self.L = torch.stack([a, torch.zeros_like(a), b, c], 1).view(-1, 2, 2)

    def sample(self, n, gen):
        i = torch.multinomial(self.weights, n, True, generator=gen)
        noise = torch.randn(n, 2, 1, generator=gen)
        return self.mu[i] + (self.L[i] @ noise).squeeze(-1)


def schedule(form, t):
    """Time goes from noise to data. VP uses the conventional angular v target."""
    if form == "flow":
        return t, 1-t
    angle = (1-t)*(math.pi/2)
    if isinstance(t, torch.Tensor):
        return angle.cos(), angle.sin()
    return math.cos(angle), math.sin(angle)


def velocity(form, x, eps, a, b):
    return x - eps if form == "flow" else a*eps - b*x


def decode(form, pred, z, output, a, b):
    """Reconstruct (clean, noise) at an interior time."""
    if pred == "x":
        return output, (z-a*output)/b
    if pred == "eps":
        return (z-b*output)/a, output
    if form == "flow":
        return z+b*output, z-a*output
    return a*z-b*output, b*z+a*output


class Predictor(nn.Module):
    """Five affine layers. Neither the plane nor projected coordinates are inputs."""
    def __init__(self, d, width):
        super().__init__()
        layers = [nn.Linear(d+9, width), nn.ReLU()]
        for _ in range(3):
            layers.extend([nn.Linear(width, width), nn.ReLU()])
        self.net = nn.Sequential(*layers, nn.Linear(width, d))
        self.register_buffer("freq", torch.tensor([1., 2., 4., 8.])*math.pi)

    def forward(self, z, t):
        if not isinstance(t, torch.Tensor):
            t = z.new_full((len(z), 1), t)
        phase = t*self.freq
        return self.net(torch.cat((z, t, phase.cos(), phase.sin()), dim=1))


def model_id(form, d, pred, steps, width, batch, seed):
    return digest(Path(__file__), ROOT/"train.py", GEOMETRY, form, d, pred,
                  steps, width, batch, seed, torch.__version__)


def model_path(form, d, pred, *config):
    return CACHE/"models"/f"{form}-{d}-{pred}-{model_id(form,d,pred,*config)}.pt"
