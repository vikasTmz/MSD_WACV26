"""Train or resume one time-conditioned MLP per (formulation, D, target)."""
import argparse
import copy
import itertools
import math
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from models import (DIMS, FORMS, PREDICTIONS, Fractal, Predictor, atomic_save,
                    model_path, projection, schedule, velocity)

DEFAULT = (6000, 256, 256, 42)  # steps, width, batch, seed

# Each pair is (mean, standard deviation) in logit time. t=1 is clean.
BROAD = (0.5, 1.0)
LOW_NOISE = (2.8, 0.75)
TIME_BOUNDS = (0.01, 0.99)


def sample_timesteps(batch, gen):
    """Stratify every batch so thin branches get low-noise supervision.

    Draw the same number of Gaussian variates as the original schedule so
    training points and noise stay paired when comparing the two schedules.
    """
    logits = torch.randn(batch, 1, generator=gen)
    split = batch // 2
    for part, (mean, std) in ((logits[:split], LOW_NOISE), (logits[split:], BROAD)):
        part.mul_(std).add_(mean)
    return logits.sigmoid().clamp(*TIME_BOUNDS)


def train(job):
    form, d, pred, config = job
    steps, width, batch, seed = config
    path = model_path(form, d, pred, *config)
    if path.exists():
        return
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+1)
    data, plane = Fractal(), projection(d)
    net = Predictor(d, width)
    average = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=.001, foreach=True)
    begin = 0
    partial = path.with_suffix(".resume.pt")
    if partial.exists():
        state = torch.load(partial, weights_only=True)
        begin = state["step"]
        net.load_state_dict(state["net"])
        average.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["rng"])

    for i in range(begin, steps):
        x = data.sample(batch, gen) @ plane.T
        eps = torch.randn(x.shape, generator=gen)
        t = sample_timesteps(batch, gen)
        a, b = schedule(form, t)
        z = a*x + b*eps
        output = net(z, t)
        # Same velocity-space loss for all three network outputs. These weights
        # follow by substituting z = a*x + b*eps into the velocity residual.
        if pred == "v":
            error = output - velocity(form, x, eps, a, b)
        elif pred == "x":
            error = (output-x)/b
        else:
            error = (output-eps)/a
        loss = error.square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        ramp = min(1., (i+1)/100)
        opt.param_groups[0]["lr"] = .001*ramp*(.55+.45*math.cos(math.pi*i/steps))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(net.parameters()),
                                 max(.008, 1/(i+1)))
        if (i+1) % 1000 == 0 and i+1 < steps:
            atomic_save(partial, lambda out: torch.save(dict(
                step=i+1, net=net.state_dict(), ema=average.state_dict(),
                rng=gen.get_state(), opt=opt.state_dict()), out))
    if not torch.isfinite(loss):
        raise FloatingPointError(job)
    atomic_save(path, lambda out: torch.save(average.state_dict(), out))
    partial.unlink(missing_ok=True)
    print(f"trained {form}/{d}/{pred} in {time.monotonic()-start:.1f}s", flush=True)


def train_all(config=DEFAULT, workers=4):
    jobs = [(f,d,p,config) for d,f,p in itertools.product(DIMS, FORMS, PREDICTIONS)
            if not model_path(f,d,p,*config).exists()]
    print(f"{len(jobs)} models to train, {36-len(jobs)} cached", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(train, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    train_all(workers=parser.parse_args().workers)
