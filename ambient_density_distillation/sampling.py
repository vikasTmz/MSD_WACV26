"""Deterministic DDIM and second-order Heun integration on either noise path."""
import math

import torch

from models import schedule, velocity


def initial_noise(plane, count, seed):
    # Match the projected initial noise across all dimensions. Complete it with
    # independent standard normal noise on the orthogonal complement.
    g = torch.Generator().manual_seed(seed)
    projected = torch.randn(count, 2, generator=g)
    full = torch.randn(count, plane.shape[0], generator=g)
    return projected @ plane.T + full - (full @ plane) @ plane.T


@torch.no_grad()
def sample(model, plane, form, solver, count, steps, seed):
    # Avoid the singular eps-to-x conversion at pure noise, and never query at
    # clean time. All methods start from the same Gaussian at t=.01.
    z = initial_noise(plane, count, seed)
    track = [z @ plane]
    dt = .99/steps

    def denoise(state, t):
        a, b = schedule(form, t)
        if hasattr(model, "predict"):
            return model.predict(state, t)
        x = model.clean(state/a, b/a)
        return x, (state-a*x)/b

    def drift(t, x, eps):
        v = velocity(form, x, eps, *schedule(form, t))
        return v if form == "flow" else -math.pi/2*v

    for i in range(steps):
        t = .01+i*dt
        following = .01+(i+1)*dt if i+1 < steps else 1.
        x, eps = denoise(z, t)
        if solver == "ddim":
            a, b = schedule(form, following)
            z = a*x+b*eps
        elif solver == "heun":
            k = drift(t, x, eps)
            proposal = z+dt*k
            if i+1 < steps:
                k2 = drift(following, *denoise(proposal, following))
                proposal = z + (.5*dt)*(k+k2)
            z = proposal
        else:
            raise ValueError(solver)
        track.append(z @ plane)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{form}/{solver} non-finite sample")
    return torch.stack(track)
