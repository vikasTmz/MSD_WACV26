"""Paired D=2 sensitivity check using the demo's trajectory cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import sys
from dataclasses import replace

import numpy as np
import torch

from experiments import Run, canonical, compute
from models import Fractal

# Linear schedules including the previous demo, two fixed controls and
# different starting widths / terminal values.
SCHEDULES = (
    (.316, .03), (.316, .08), (.20, .08), (.16, .08), (.14, .03),
    (.14, .08), (.12, .08), (.10, .08), (.10, .10), (.08, .08),
    (.10, .03), (.12, .06), (.12, .10), (.14, .10), (.16, .10),
    (.09, .03), (.08, .03), (.07, .03), (.09, .05), (.10, .05),
    (.12, .03), (.12, .04), (.11, .03), (.10, .04), (.09, .04),
    (.08, .04), (.08, .05), (.07, .05), (.11, .04), (.11, .05),
)


def evaluate(case):
    kind, method, cfg = case
    torch.set_num_threads(1)
    job = canonical(kind, "vp", 2, "eps", method)
    run = Run(optimization=cfg, sds_samples=cfg.samples)
    path = job.path(run)
    if not path.exists():
        with redirect_stdout(sys.stderr):
            compute(job, run, path)
    track = np.load(path)
    z = track[-1]
    mu = Fractal().mu.numpy()
    trunk_x = mu[0, 0]
    distances = np.linalg.norm(z[:, None, :] - mu, axis=2)
    near = distances.min(axis=1) <= .05
    branches = near & (np.abs(z[:, 0]-trunk_x) > .10)
    interval = f"{cfg.bandwidth:5.3f} {cfg.minimum:.2f}" if method == "msd" else "    -    -"
    return (f"{kind:10} {method} {cfg.samples:4} {interval} "
            f"{z[:, 0].std():.4f} {near.mean():6.1%} {branches.mean():6.1%} "
            f"{(distances.min(axis=0) <= .05).mean():6.1%} "
            f"{np.linalg.norm(z - track[-11],axis=1).mean():.4f}")


def study_cases(run, paired, samples):
    base = run.optimization
    if paired:
        # Cross budget with starting bandwidth, then check nearby alternatives.
        for n in (4, run.sds_samples):
            yield "sds", replace(base, samples=n)
        for n in (4, base.samples):
            for start, end in ((.316, .03), (base.bandwidth, base.minimum)):
                yield "msd", replace(base, samples=n, bandwidth=start, minimum=end)
        schedules = ((.10, .03), (.10, .04), (.10, .05), (.12, .03))
    else:
        schedules = SCHEDULES
    for n in samples or [base.samples]:
        for start, end in schedules:
            yield "msd", replace(base, samples=n, bandwidth=start, minimum=end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, help="Grid side length (8 for sweep, 24 for paired)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kind", choices=["learned", "analytical", "ideal"], nargs="+",
                        default=["learned", "analytical"])
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples", type=int, nargs="+", help="MSD draw counts for the sweep")
    mode.add_argument("--paired", action="store_true",
                      help="Compare previous and current settings and nearby schedules")
    args = parser.parse_args()
    side = args.side if args.side is not None else (24 if args.paired else 8)
    if side < 2:
        parser.error("Choose a grid side of at least 2")
    # Preserve the original 20-step sampler used for the bandwidth comparison.
    run = Run(optimization=replace(Run().optimization, side=side, seed=args.seed,
                                   steps=20, low=.05))
    cases = [(kind, method, cfg) for kind in args.kind
             for method, cfg in study_cases(run, args.paired, args.samples)]
    print("denoiser   alg   MC start  end   x-SD   near  sides  cover  drift")
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(evaluate, cases):
            print(row, flush=True)
