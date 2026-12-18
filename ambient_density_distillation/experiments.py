"""Compute only missing trajectories. Each path is keyed independently of the UI."""
import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

import distillation
import sampling
from denoisers import Learned, Oracle
from models import (CACHE, DIMS, FORMS, GEOMETRY, PREDICTIONS, ROOT, atomic_save,
                    digest, model_path, projection)
from train import DEFAULT, train_all

SOLVERS = ("heun", "ddim")
KINDS = ("learned", "analytical", "ideal")


@dataclass(frozen=True)
class Run:
    training: tuple = DEFAULT
    # MSD uses a finer noise grid. Other methods retain their original settings.
    optimization: distillation.Options = distillation.Options(
        samples=8, bandwidth=.11, minimum=.03, steps=40, low=.002)
    baseline_steps: int = 20
    baseline_low: float = .05
    sds_samples: int = 64
    vsd_samples: int = 16
    count: int = 1600
    steps: int = 50
    references: int = 10000
    seed: int = 42

    def options_for(self, method):
        if method == "msd":
            return self.optimization
        # Keep MSD-only schedule settings out of unrelated cache keys.
        draws = {"sdi": 1, "sds": self.sds_samples, "vsd": self.vsd_samples}
        return replace(self.optimization, samples=draws[method], bandwidth=1., minimum=1.,
                       steps=self.baseline_steps, low=self.baseline_low)


@dataclass(frozen=True)
class Job:
    kind: str
    form: str
    d: int
    pred: str
    method: str

    @property
    def name(self):
        return f"{self.kind}-{self.form}-{self.d}-{self.pred}-{self.method}"

    def path(self, run):
        source = [ROOT/"models.py", GEOMETRY, ROOT/"denoisers.py", torch.__version__]
        if self.kind == "learned":
            source += [model_path(self.form, self.d, self.pred, *run.training)]
        elif self.kind == "ideal":
            source += [run.references, run.seed]
        if self.method in SOLVERS:
            source += [ROOT/"sampling.py", run.count, run.steps, run.seed+1]
        else:
            source += [ROOT/"distillation.py", run.options_for(self.method)]
        return CACHE/"tracks"/f"{self.name}-{digest(*source)}.npy"


def canonical(kind, form, d, pred, method):
    if kind == "learned":
        return Job(kind, form, d, pred, method)
    # Both oracles give x directly. For sampling the projected ODE is closed.
    # For optimization both formulations query the same EDM denoiser.
    if method in SOLVERS:
        return Job(kind, form, 2, "x", method)
    return Job(kind, "flow", d, "x", method)


def combinations():
    return itertools.product(KINDS, FORMS, DIMS, PREDICTIONS, SOLVERS+distillation.METHODS)


def jobs():
    return list(dict.fromkeys(canonical(*combo) for combo in combinations()))


def compute(job, run, path):
    torch.set_num_threads(1)
    start = time.monotonic()
    plane = projection(job.d)
    if job.kind == "learned":
        model = Learned(job.form, job.d, job.pred, run.training)
    else:
        model = Oracle(job.kind, plane, run.seed, run.references)
    if job.method in SOLVERS:
        result = sampling.sample(model, plane, job.form, job.method,
                                 run.count, run.steps, run.seed+1)
    else:
        result = distillation.optimize(model, plane, job.method, run.options_for(job.method))
    if not torch.isfinite(result).all():
        raise FloatingPointError(job.name)
    atomic_save(path, lambda out: np.save(out, result.numpy(), allow_pickle=False))
    print(f"{job.name} {time.monotonic()-start:.1f}s", flush=True)


def run_all(run, workers, selected, methods=SOLVERS+distillation.METHODS):
    wanted = [job for job in jobs() if job.kind in selected and job.method in methods]
    pending = [(j, j.path(run)) for j in wanted]
    pending = [(j, p) for j,p in pending if not p.is_file()]
    pending.sort(key=lambda pair: (pair[0].method=="msd",pair[0].kind=="ideal",pair[0].d),
                 reverse=True)
    print(f"{len(pending)} tracks to compute, {len(wanted)-len(pending)} cached", flush=True)
    if pending:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(compute, j, run, p) for j,p in pending]
            for f in as_completed(futures):
                f.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kind", choices=KINDS, nargs="+", default=KINDS)
    parser.add_argument("--method", choices=SOLVERS+distillation.METHODS, nargs="+",
                        default=SOLVERS+distillation.METHODS)
    args = parser.parse_args()
    run = Run()
    if "learned" in args.kind:
        train_all(run.training, args.workers)
    run_all(run, args.workers, args.kind, args.method)
