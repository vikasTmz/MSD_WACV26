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
from distillation import METHODS, Options, estimate, initial_grid, optimize
from landscapes import BOUNDS, SIDE, initial_gradient, loss_grid
from experiments import FORMS, PREDICTIONS, SOLVERS, Run, canonical, combinations, jobs
from export import WEB, encode
from models import ROOT, Fractal, decode, projection, schedule, velocity
from references import offline_data
from sampling import initial_noise, sample
from train import BROAD, LOW_NOISE, TIME_BOUNDS, sample_timesteps


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(37)
        self.plane = projection(16)

    def test_training_times(self):
        # Changing the distribution must not change the next data/noise draw.
        gen = torch.Generator().manual_seed(37)
        baseline = torch.Generator().manual_seed(37)
        for n in (256, 255):
            t = sample_timesteps(n, gen)
            self.assertEqual(t.shape, (n, 1))
            self.assertTrue(((t >= .01) & (t <= .99)).all())
            torch.randn(n, 1, generator=baseline)
            self.assertTrue(torch.equal(gen.get_state(), baseline.get_state()))

        t = sample_timesteps(32768, gen)
        # Preserve broad coverage while supplying enough near-clean points.
        self.assertAlmostEqual(float((t > .9).float().mean()), .417, delta=.015)
        self.assertAlmostEqual(float((t < .5).float().mean()), .154, delta=.015)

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
        cfg = Options(samples=4, bandwidth=.316)
        for method in METHODS:
            torch.manual_seed(51)
            expected = estimate_gradient(x, ScoreField(IdealDenoiser(oracle.reference)), method.upper(),
                                         samples=cfg.samples, steps=cfg.steps).mean
            actual = estimate(oracle, method, x, 0., cfg, torch.Generator().manual_seed(51))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)

    def test_contracted_msd_draws(self):
        # Independent unmerged reference for the narrow bandwidth case.
        x = torch.randn(20, 16)
        cfg = Run().options_for("msd")
        oracle = Oracle("analytical", self.plane, 42, 0)
        for fraction in (0., .3, 1.):
            generator = torch.Generator().manual_seed(83)
            centers = x.repeat_interleave(cfg.samples, dim=0)
            z = cfg.high * torch.randn(centers.shape, generator=generator)
            dt = (cfg.low-cfg.high)/cfg.steps
            ratio = float(np.exp(dt/cfg.bandwidth_at(fraction)**2))
            for j in range(cfg.steps):
                sigma = cfg.high+j*dt
                z = z + (dt/sigma)*(z-oracle.clean(z, sigma))
                z = centers + (z-centers)*ratio
            expected = (centers-z).reshape(len(x), cfg.samples, -1).mean(1)
            actual = estimate(oracle, "msd", x, fraction, cfg,
                              torch.Generator().manual_seed(83))
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)

    def test_method_settings(self):
        run = Run()
        cfg = run.optimization
        self.assertEqual([run.options_for(m).samples for m in ("sds", "vsd", "msd")],
                         [64, 16, 8])
        self.assertAlmostEqual(cfg.bandwidth_at(0), cfg.bandwidth)
        self.assertAlmostEqual(cfg.bandwidth_at(.5), (cfg.bandwidth+cfg.minimum)/2)
        self.assertAlmostEqual(cfg.bandwidth_at(1), cfg.minimum)
        for kwargs in (dict(samples=0), dict(minimum=0), dict(bandwidth=.01)):
            with self.assertRaises(ValueError):
                Options(**kwargs)
        old = dataclasses.replace(run, optimization=dataclasses.replace(cfg, bandwidth=.316))
        more_sds = dataclasses.replace(run, sds_samples=128)
        for method in METHODS:
            job = canonical("analytical", "vp", 2, "eps", method)
            self.assertEqual(job.path(run) != job.path(old), method == "msd")
            self.assertEqual(job.path(run) != job.path(more_sds), method == "sds")

    def test_msd_noise_grid(self):
        run = Run()
        cfg = run.options_for("msd")
        self.assertEqual((cfg.steps, cfg.low, cfg.high), (40, .002, .95))
        self.assertEqual((cfg.bandwidth, cfg.minimum, cfg.lr, cfg.iterations), (.11, .03, .08, 150))
        previous = dataclasses.replace(run, optimization=dataclasses.replace(
            cfg, steps=20, low=.05))
        for method in METHODS:
            job = canonical("analytical", "vp", 2, "eps", method)
            self.assertEqual(job.path(previous) != job.path(run), method == "msd")
            if method != "msd":
                baseline = run.options_for(method)
                self.assertEqual((baseline.steps, baseline.low), (20, .05))

    def test_loss_reconstruction(self):
        # A rotated quadratic detects sign, spacing, and x/y transposition errors.
        axis = np.linspace(-1, 1.5, 17)
        x, y = np.meshgrid(axis, axis)
        loss = 2*x**2 + y**2 + .6*x*y - x + .3*y
        field = np.stack([4*x+.6*y-1, 2*y+.6*x+.3], axis=-1)
        np.testing.assert_allclose(loss_grid(field, axis[1]-axis[0]), loss-loss.min(),
                                   atol=1e-12)

    def test_initial_landscape_gradients(self):
        plane = self.plane
        oracle = Oracle("analytical", plane, 42, 0)
        for method in METHODS:
            cfg = dataclasses.replace(Run().options_for(method), side=4)
            points = initial_grid(plane, cfg.side)
            expected = estimate(oracle, method, points, 0., cfg, torch.Generator().manual_seed(42))
            actual = initial_gradient(oracle, method, points, plane, cfg,
                                      torch.Generator().manual_seed(42))
            torch.testing.assert_close(actual, expected)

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
    def test_offline_references(self):
        self.assertEqual((WEB/"references.js").read_text(encoding="utf-8"), offline_data(),
                         "Run python3 references.py after editing web/reference.bib")

    def test_deployed_landscapes(self):
        info = json.loads((WEB/"manifest.js").read_text().split(" = ",1)[1].rstrip(";\n"))
        self.assertEqual(info["landscapes"]["side"], SIDE)
        self.assertEqual(tuple(info["landscapes"]["bounds"]), BOUNDS)
        grids = json.loads((WEB/"landscapes.js").read_text().split(" = ",1)[1].rstrip(";\n"))
        self.assertEqual(set(grids), {j.name for j in jobs() if j.method in METHODS})
        for data in grids.values():
            loss = np.frombuffer(base64.b64decode(data), dtype="<u2")
            self.assertEqual(loss.size, SIDE**2)
            self.assertEqual((loss.min(), loss.max()), (0, 65535))

    def test_deployed_tracks(self):
        info = json.loads((WEB/"manifest.js").read_text().split(" = ",1)[1].rstrip(";\n"))
        run = Run()
        self.assertEqual(info["run"]["optimization"], dataclasses.asdict(run.optimization))
        for key in ("sds_samples", "vsd_samples", "baseline_steps", "baseline_low"):
            self.assertEqual(info["run"][key], getattr(run, key))
        schedule = info["training_time"]
        self.assertEqual(tuple(schedule["bounds"]), TIME_BOUNDS)
        self.assertEqual([(c["mean"], c["std"]) for c in schedule["components"]],
                         [BROAD, LOW_NOISE])
        self.assertEqual(set(info["lookup"].values()), set(info["tracks"]))
        self.assertEqual(len(info["lookup"]), 648)
        for job in jobs():
            src = (WEB/(job.name+".js")).read_text()
            name, rev, n, k, scale, data = json.loads(src[len("receiveTrack("):-3])
            self.assertEqual((name,rev), (job.name,info["tracks"][job.name]))
            self.assertEqual(len(zlib.decompress(base64.b64decode(data))), n*k*4)


if __name__ == "__main__":
    unittest.main()
