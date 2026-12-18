"""Reconstruct the initial distillation loss on the displayed two-dimensional plane."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from denoisers import Learned, Oracle, empirical
from distillation import METHODS, estimate, initial_grid
from experiments import KINDS, Run, jobs
from models import CACHE, ROOT, atomic_save, digest, projection

SIDE = 80
BOUNDS = (-1., 1.5)


def loss_grid(field, spacing):
    """Least-squares fit of edge differences to trapezoidal loss gradients.

    Rows march along y, columns along x. The normal equations have the
    grid graph Laplacian, diagonalized by a separable orthonormal DCT-II.
    The DC mode is arbitrary. Set the minimum loss to zero.
    """
    n = field.shape[0]
    if field.shape != (n, n, 2) or n < 2:
        raise ValueError("Expected a square grid of two-component gradients")
    gx, gy = np.asarray(field, dtype=np.float64).transpose(2, 0, 1)
    dx = .5 * spacing * (gx[:, 1:] + gx[:, :-1])
    dy = .5 * spacing * (gy[1:] + gy[:-1])
    rhs = np.zeros_like(gx)
    rhs[:, 1:] += dx
    rhs[:, :-1] -= dx
    rhs[1:] += dy
    rhs[:-1] -= dy
    k = np.arange(n)
    basis = np.cos(np.pi/n * np.outer(k, k+.5)) * np.sqrt(2/n)
    basis[0] /= np.sqrt(2)
    eigen = 4*np.sin(np.pi*k/(2*n))**2
    denom = eigen[:, None] + eigen[None, :]
    denom[0, 0] = 1.
    coeff = (basis @ rhs @ basis.T) / denom
    coeff[0, 0] = 0.
    loss = basis.T @ coeff @ basis
    return loss - loss.min()


def path_for(job, run):
    # job.path includes the teacher weights, geometry, estimator and method settings.
    key = digest(ROOT/"landscapes.py", job.path(run).name, SIDE, BOUNDS)
    return CACHE/"landscapes"/f"{job.name}-{key}.npz"


def initial_gradient(model, method, query, plane, cfg, generator):
    if method != "vsd":
        return estimate(model, method, query, 0., cfg, generator)
    # Keep the VSD reference fixed at all starting particles, independent
    # of the resolution or chunk size used to query the loss surface.
    reference = initial_grid(plane, cfg.side)
    x = query.repeat_interleave(cfg.samples, dim=0)
    sigma = cfg.low + (cfg.high-cfg.low)*torch.rand(len(x), 1, generator=generator)
    z = x + sigma*torch.randn(x.shape, generator=generator)
    grad = (empirical(z, sigma, reference) - model.clean(z, sigma))/sigma
    return grad.view(len(query), cfg.samples, -1).mean(1)


@torch.no_grad()
def compute_grid(job, run, path):
    torch.set_num_threads(1)
    cfg = run.options_for(job.method)
    plane = projection(job.d)
    model = (Learned(job.form, job.d, job.pred, run.training) if job.kind == "learned"
             else Oracle(job.kind, plane, run.seed, run.references))
    axis = torch.linspace(*BOUNDS, SIDE)
    query = torch.cartesian_prod(axis, axis).flip(1) @ plane.T
    gen = torch.Generator().manual_seed(cfg.seed)
    chunks = query.split(max(1, 4096//cfg.samples))
    field = torch.cat([initial_gradient(model, job.method, q, plane, cfg, gen) @ plane
                       for q in chunks]).reshape(SIDE, SIDE, 2).numpy()
    loss = loss_grid(field, (BOUNDS[1]-BOUNDS[0])/(SIDE-1))
    if not np.isfinite(loss).all():
        raise FloatingPointError(job.name)
    atomic_save(path, lambda out: np.savez_compressed(out, gradient=field, loss=loss))
    return job.name


def generate(run, workers, kinds=KINDS, methods=METHODS):
    wanted = [j for j in jobs() if j.kind in kinds and j.method in methods]
    paths = [(j, path_for(j, run)) for j in wanted]
    pending = [(j, p) for j, p in paths if not p.exists()]
    pending.sort(key=lambda item: (item[0].kind == "ideal", item[0].d), reverse=True)
    print(f"{len(pending)} landscapes to compute, {len(paths)-len(pending)} cached", flush=True)
    if pending:
        with ProcessPoolExecutor(workers) as pool:
            tasks = [pool.submit(compute_grid, j, run, p) for j, p in pending]
            for task in tasks:
                print(task.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kind", choices=KINDS, nargs="+", default=KINDS)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    args = parser.parse_args()
    generate(Run(), args.workers, args.kind, args.method)
