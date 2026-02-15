"""Adapters to the additive-noise (EDM) convention used by the MSD toy code."""
import math

import torch

from models import Fractal, Predictor, decode, model_path, schedule


class Learned:
    def __init__(self, form, d, pred, config):
        self.form, self.pred = form, pred
        self.model = Predictor(d, config[1])
        path = model_path(form, d, pred, *config)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval().requires_grad_(False)

    def predict(self, z, t):
        a, b = schedule(self.form, t)
        return decode(self.form, self.pred, z, self.model(z, t), a, b)

    def clean(self, y, sigma):
        # y=x+sigma*eps -> z=a*y where sigma=b/a.
        if self.form == "flow":
            t = 1/(1+sigma)
        else:
            angle = sigma.atan() if torch.is_tensor(sigma) else math.atan(sigma)
            t = 1-2*angle/math.pi
        a, _ = schedule(self.form, t)
        return self.predict(y*a, t)[0]


def empirical(y, sigma, reference):
    """Exact empirical posterior, also used for the current VSD particles."""
    # Drop query-only terms before softmax. Block to bound temporary storage.
    bias = -.5*reference.square().sum(1)
    block = max(1, 2_000_000//len(reference))
    means = []
    for start in range(0, len(y), block):
        s = sigma[start:start+block] if torch.is_tensor(sigma) and sigma.ndim else sigma
        logits = torch.addmm(bias, y[start:start+block], reference.T)
        means.append(logits.div_(s**2).softmax(1) @ reference)
    return torch.cat(means)


class Oracle:
    """Off-plane likelihood is common to all components and cancels exactly."""
    def __init__(self, kind, plane, seed, references):
        self.plane = plane
        data = Fractal()
        self.reference = None
        if kind == "ideal":
            self.reference = data.sample(references, torch.Generator().manual_seed(seed))
        elif kind == "analytical":
            self.mu = data.mu
            self.logw = data.weights.log()
            self.cov = data.L @ data.L.mT
        else:
            raise ValueError(kind)

    def planar(self, y, sigma):
        if self.reference is not None:
            return empirical(y, sigma, self.reference)
        # Component scores (Sigma_i + sigma^2 I)^-1 (mu_i - y).
        var = sigma**2
        a = self.cov[:, 0, 0] + var
        b = self.cov[:, 0, 1]
        c = self.cov[:, 1, 1] + var
        det = a*c-b*b
        dx = self.mu[:, 0] - y[:, :1]
        dy = self.mu[:, 1] - y[:, 1:]
        sx, sy = (c*dx-b*dy)/det, (a*dy-b*dx)/det
        weights = (self.logw - .5*(dx*sx+dy*sy+det.log())).softmax(1)
        score = torch.stack([(weights*sx).sum(1), (weights*sy).sum(1)], 1)
        return y + var*score

    def clean(self, y, sigma):
        return self.planar(y @ self.plane, sigma) @ self.plane.T
