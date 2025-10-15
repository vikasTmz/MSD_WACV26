"""NLL, generative precision/recall, MMD, and gradient-estimator efficiency."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def precision_recall(real, generated, neighborhood=3, batch_size=512):
    """Improved precision/recall (Kynkäänniemi et al., NeurIPS 2019)."""
    if min(len(real), len(generated)) <= neighborhood:
        raise ValueError("Precision/recall needs more samples than neighbors")
    real_radii = cKDTree(real).query(real, k=neighborhood + 1)[0][:, -1]
    generated_radii = cKDTree(generated).query(generated, k=neighborhood + 1)[0][:, -1]
    precision, recall = 0, np.zeros(len(real), dtype=bool)
    for begin in range(0, len(generated), batch_size):
        batch = generated[begin : begin + batch_size]
        distances = cdist(batch, real)
        precision += (distances <= real_radii).any(axis=1).sum()
        recall |= (distances <= generated_radii[begin : begin + len(batch), None]).any(axis=0)
    return float(precision / len(generated)), float(recall.mean())


def mmd_rbf(real, generated, gamma=1.0, batch_size=512):
    """Biased MMD squared, with k(x,y) = exp(-gamma * ||x-y||^2)."""

    def kernel_mean(x, y):
        total = 0.0
        for begin in range(0, len(x), batch_size):
            distances = cdist(x[begin : begin + batch_size], y, metric="sqeuclidean")
            total += np.exp(-gamma * distances).sum()
        return total / (len(x) * len(y))

    return max(
        0.0,
        kernel_mean(real, real)
        + kernel_mean(generated, generated)
        - 2 * kernel_mean(real, generated),
    )


@torch.no_grad()
def compute_metrics(distribution, points, seed=123):
    """Return metrics without discarding failed or low-probability samples."""
    if not torch.isfinite(points).all():
        raise ValueError("Cannot evaluate non-finite samples")
    generator = torch.Generator(device=points.device).manual_seed(seed)
    real = distribution.sample(len(points), generator=generator).cpu().numpy()
    generated = points.cpu().numpy()
    precision, recall = precision_recall(real, generated)
    return {
        "nll": float(-distribution.logp(points).mean()),
        "mmd_rbf_x1e4": mmd_rbf(real, generated) * 1e4,
        "precision": precision,
        "recall": recall,
    }


def efficiency(estimate):
    """Natural log of squared mean / (variance of MC mean * score-query cost).

    The same MC samples estimate both mean and variance. This is a relative
    variance measure, not an estimate of bias against the true density score.
    Deterministic estimates have no finite efficiency; JSON uses null.
    """
    gradients = estimate.samples.double().numpy()
    count = gradients.shape[1]
    if count < 2:
        return {"log_efficiency": None, "efficiency_status": "needs >= 2 MC samples"}
    means = gradients.mean(axis=1)
    variance = gradients.var(axis=1, ddof=1).sum(axis=-1) / count
    signal = np.square(means).sum(axis=-1)
    active = signal > 1e-14
    if not active.any():
        return {"log_efficiency": None, "efficiency_status": "zero gradient"}
    if np.all(variance[active] <= 1e-24):
        return {"log_efficiency": None, "efficiency_status": "deterministic"}
    valid = active & (variance > 1e-24)
    cost = estimate.evaluations / len(gradients)
    value = np.log(signal[valid] / (variance[valid] * cost)).mean()
    return {"log_efficiency": float(value), "efficiency_status": "estimated"}
