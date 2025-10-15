"""Headless plotting and least-squares reconstruction of gradient potentials."""

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

from toy_datasets import DATASETS, bounds, make_grid


def landscape(gradient, dataset, resolution):
    """Fit a scalar potential whose finite differences match the ascent field.

    A least-squares fit also handles nonconservative fields. Fixing f[0,0]=0
    removes the arbitrary additive constant; the displayed potential is not a
    normalized probability density.
    """
    field = np.asarray(gradient).reshape(resolution, resolution, 2)
    spacing = (bounds(dataset)[1] - bounds(dataset)[0]) / (resolution - 1)
    indices = np.arange(resolution**2).reshape(resolution, resolution)
    start = np.concatenate([indices[:, :-1].ravel(), indices[:-1, :].ravel()])
    end = np.concatenate([indices[:, 1:].ravel(), indices[1:, :].ravel()])
    rhs = np.concatenate(
        [
            ((field[:, :-1, 0] + field[:, 1:, 0]) / 2).ravel(),
            ((field[:-1, :, 1] + field[1:, :, 1]) / 2).ravel(),
            [0.0],
        ]
    )
    rows = np.arange(len(start))
    matrix = sparse.coo_matrix(
        (
            np.concatenate([-np.ones(len(start)) / spacing, np.ones(len(start)) / spacing, [1.0]]),
            (np.concatenate([rows, rows, [len(start)]]), np.concatenate([start, end, [0]])),
        ),
        shape=(len(start) + 1, resolution**2),
    ).tocsr()
    potential = lsqr(matrix, rhs, atol=1e-8, btol=1e-8)[0]
    return potential.reshape(resolution, resolution)


@lru_cache(None)
def _density(dataset, classes="A", resolution=240):
    grid = make_grid(dataset, resolution)
    values = DATASETS[dataset](classes).pdf(grid).numpy().reshape(resolution, resolution)
    return values


def _style(ax, dataset):
    low, high = bounds(dataset)
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _ground_truth(ax, dataset):
    density = np.log1p(_density(dataset))
    ax.imshow(
        density,
        origin="lower",
        extent=(*bounds(dataset), *bounds(dataset)),
        cmap="inferno",
        interpolation="bilinear",
    )
    _style(ax, dataset)


def _points(ax, points, dataset):
    ax.set_facecolor(plt.get_cmap("inferno")(0))
    ax.scatter(
        points[:, 0], points[:, 1], s=1.5, c="#f8ab56", alpha=0.65, linewidths=0, rasterized=True
    )
    _style(ax, dataset)


def _potential(ax, values, dataset, overlay=False):
    axis = np.linspace(*bounds(dataset), len(values))
    span = np.ptp(values)
    values = (values - values.min()) / max(span, 1e-12)
    levels = np.linspace(0.82 if overlay else 0, 1, 14 if overlay else 40)
    ax.contourf(
        axis,
        axis,
        values,
        levels=levels,
        cmap="Blues" if overlay else "inferno",
        alpha=0.55 if overlay else 1,
    )
    ax.contour(
        axis,
        axis,
        values,
        levels=levels[::2],
        colors="black" if overlay else "white",
        alpha=0.12,
        linewidths=0.35,
    )
    _style(ax, dataset)


def _fractal_outline(ax):
    axis = np.linspace(*bounds("fractal"), 240)
    for cls, color in (("B", "#d9d9d9"), ("A", "#e7ae77")):
        density = _density("fractal", cls)
        ax.contourf(axis, axis, density, levels=[0.1, density.max() + 1], colors=[color], alpha=0.8)
    _style(ax, "fractal")


def _save(fig, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(destination.with_suffix(f".{suffix}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_experiment(result, dataset, method, destination):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
    _ground_truth(axes[0], dataset)
    _points(axes[1], result["ddim"], dataset)
    _points(axes[2], result["points"], dataset)
    _potential(axes[3], result["potential"], dataset)
    for ax, title in zip(axes, ("Ground truth", "DDIM", method, f"{method} potential")):
        ax.set_title(title, fontsize=11)
    _save(fig, destination)


def figure1(results, destination):
    """Fractal: ground truth, DDIM, SDS and MSD, without guidance."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), constrained_layout=True)
    for ax in axes:
        _fractal_outline(ax)
    truth = results["SDS"]["truth"]
    for ax, points in ((axes[0], truth), (axes[1], results["SDS"]["ddim"])):
        ax.scatter(*points.T, s=1, c="black", alpha=0.25, linewidths=0, rasterized=True)
    for ax, method in zip(axes[2:], ("SDS", "MSD")):
        _potential(ax, results[method]["potential"], "fractal", overlay=True)
        ax.scatter(
            *results[method]["points"].T, s=2, c="black", alpha=0.4, linewidths=0, rasterized=True
        )
    for ax, title in zip(axes, ("Ground truth", "DDIM", "SDS", "MSD")):
        ax.set_title(title)
    _save(fig, destination)


def figure3(results, destination):
    """Pinwheel and spiral, with ideal and learned denoisers, for all methods."""
    methods = ("SDS", "VSD", "SDI", "MSD")
    fig, axes = plt.subplots(4, 9, figsize=(18, 8), constrained_layout=True)
    for row, (dataset, denoiser) in enumerate(
        (("pinwheel", "ideal"), ("pinwheel", "learned"), ("spiral", "ideal"), ("spiral", "learned"))
    ):
        _ground_truth(axes[row, 0], dataset)
        axes[row, 0].set_ylabel(f"{dataset.capitalize()}\n{denoiser}", fontsize=11)
        for column, method in enumerate(methods):
            result = results[(dataset, denoiser, method)]
            _points(axes[row, 2 * column + 1], result["points"], dataset)
            _potential(axes[row, 2 * column + 2], result["potential"], dataset)
        if row == 0:
            axes[row, 0].set_title("Ground truth", fontsize=10)
            for column, method in enumerate(methods):
                axes[row, 2 * column + 1].set_title(f"{method} samples", fontsize=10)
                axes[row, 2 * column + 2].set_title("Potential", fontsize=10)
    _save(fig, destination)
