"""Numerical and integration checks, including comparisons to the original MSD code."""
import base64
import dataclasses
import json
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np
import torch

from denoisers import Oracle, empirical
from distillation import METHODS, Options, estimate, optimize
from experiments import FORMS, PREDICTIONS, SOLVERS, Run, canonical, combinations, jobs
from export import WEB, encode
from models import ROOT, Fractal, decode, projection, schedule, velocity
from sampling import initial_noise, sample


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(37)
        self.plane = projection(16)

    def test_projection(self):
        p = self.plane
        torch.testing.assert_close(p.T @ p, torch.eye(2))
        z = initial_noise(p, 64, 43) @ p
        q = projection(512)
        torch.testing.assert_close(initial_noise(q, 64, 43) @ q, z)

    def test_parameterizations_and_loss(self):
        x, eps = torch.randn(2, 12, 16)
        t = torch.linspace(.01, .99, len(x))[:, None]
        for form in FORMS:
            a, b = schedule(form, t)
            z = a*x + b*eps
            v = velocity(form, x, eps, a, b)
            for pred, target, denominator in zip(PREDICTIONS, (x, eps, v), (b, a, 1)):
                torch.testing.assert_close(decode(form, pred, z, target, a, b),
                                           (x, eps), atol=2e-5, rtol=2e-5)
                out = target + .12
                xx, ee = decode(form, pred, z, out, a, b)
                error = velocity(form, xx, ee, a, b)-v
                torch.testing.assert_close(error.abs(), ((out-target)/denominator).abs())

    def test_ideal_full_space(self):
        p = self.plane
        y = torch.randn(11, 16)
        s = torch.linspace(.2, .95, len(y))[:, None]
        model = Oracle("ideal", p, 9, 64)
        data = model.reference @ p.T
        expected = (-torch.cdist(y.double(), data.double()).square()/(2*s.double()**2)).softmax(1) @ data.double()
        torch.testing.assert_close(model.clean(y, s), expected.float())
        torch.testing.assert_close(empirical(y, s, data), expected.float())

    def test_exact_score_vs_original(self):
        original = ROOT.parent/"toy_density_distillation"
        if not original.exists():
            self.skipTest("Original MSD directory unavailable")
        sys.path.insert(0, str(original))
        try:
            from toy_datasets import fractal
        finally:
            sys.path.pop(0)
        model = Oracle("analytical", self.plane, 42, 0)
        target = fractal()
        torch.testing.assert_close(target.mu, Fractal().mu)
        y = torch.randn(32, 2)
        s = torch.linspace(.05, .95, len(y))
        reference = y + s[:, None]**2 * target.score(y, s)
        torch.testing.assert_close(model.planar(y, s[:, None]), reference, atol=2e-5, rtol=2e-5)

    def test_distillation_vs_original(self):
        original = ROOT.parent/"toy_density_distillation"
        if not original.exists():
            self.skipTest("Original MSD directory unavailable")
        sys.path.insert(0, str(original))
        try:
            from probabilistic_distillation import ScoreField, estimate_gradient
            from toy_models import IdealDenoiser
        finally:
            sys.path.pop(0)
        oracle = Oracle("ideal", torch.eye(2), 42, 120)
        x = torch.randn(10, 2)*.25
        cfg = Options(samples=4)
        for method in METHODS:
            torch.manual_seed(51)
            expected = estimate_gradient(x, ScoreField(IdealDenoiser(oracle.reference)), method.upper(),
                                         samples=cfg.samples, steps=cfg.steps).mean
            actual = estimate(oracle, method, x, 0., cfg, torch.Generator().manual_seed(51))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)

    def test_oracle_reuse(self):
        for form in FORMS:
            for kind in ("analytical", "ideal"):
                for solver in SOLVERS:
                    results = []
                    for d in (2,16):
                        p = projection(d)
                        model = Oracle(kind, p, 42, 100)
                        results.append(sample(model, p, form, solver, 32, 12, 43))
                    torch.testing.assert_close(*results, atol=2e-5, rtol=2e-5)
        self.assertEqual(len(jobs()), 272)
        self.assertEqual(len(list(combinations())), 648)

    def test_cache_dependencies(self):
        run = Run()
        sampled = canonical("ideal", "flow", 16, "eps", "ddim")
        optimized = canonical("ideal", "flow", 16, "eps", "sds")
        variant = dataclasses.replace(run, count=200)
        self.assertNotEqual(sampled.path(run), sampled.path(variant))
        self.assertEqual(optimized.path(run), optimized.path(variant))
        self.assertNotEqual(optimized.path(run), optimized.path(dataclasses.replace(run, references=64)))

    def test_optimizer_and_codec(self):
        model = Oracle("analytical", self.plane, 42, 0)
        for method in METHODS:
            cfg = Options(side=4, iterations=5, steps=3, samples=2)
            x = optimize(model, self.plane, method, cfg).numpy()
            self.assertEqual(x.shape, (6,16,2))
            scale, data = encode(x)
            buf = zlib.decompress(base64.b64decode(data))
            q = np.frombuffer(buf, dtype=np.uint8).reshape(2,-1).T.copy().view("<i2").reshape(x.shape)
            decoded = np.sinh(q.cumsum(axis=0, dtype=np.int16)/scale)
            np.testing.assert_allclose(x, decoded, atol=1e-4, rtol=1e-4)


@unittest.skipUnless((WEB/"manifest.js").exists(), "Demo data not exported")
class BundleTests(unittest.TestCase):
    def test_deployed_tracks(self):
        info = json.loads((WEB/"manifest.js").read_text().split(" = ",1)[1].rstrip(";\n"))
        self.assertEqual(set(info["lookup"].values()), set(info["tracks"]))
        self.assertEqual(len(info["lookup"]), 648)
        for job in jobs():
            src = (WEB/(job.name+".js")).read_text()
            name, rev, n, k, scale, data = json.loads(src[len("receiveTrack("):-3])
            self.assertEqual((name,rev), (job.name,info["tracks"][job.name]))
            self.assertEqual(len(zlib.decompress(base64.b64decode(data))), n*k*4)


if __name__ == "__main__":
    unittest.main()
