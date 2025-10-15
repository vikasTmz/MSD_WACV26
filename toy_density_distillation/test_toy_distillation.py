"""Numerical regression tests; run with python -m unittest -v."""

import copy
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from probabilistic_distillation import ScoreField, estimate_gradient
from toy_datasets import DATASETS, GaussianMixture, make_grid
from toy_metrics import compute_metrics, efficiency, mmd_rbf, precision_recall
from toy_models import IdealDenoiser, ToyModel, load_model, train_model
from toy_optimization import ExperimentConfig, optimize
from toy_plots import landscape


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(7)
        self.gaussian = GaussianMixture([1.0], [[0.0, 0.0]], [np.eye(2) * 0.04])

    def test_exact_mixture_score_matches_log_density_derivative(self):
        points = torch.tensor([[0.2, -0.5], [2.0, -3.0]], dtype=torch.float64, requires_grad=True)
        distribution = copy.deepcopy(DATASETS["fractal"]()).double()
        gradient = torch.autograd.grad(distribution.logp(points, sigma=0.15).sum(), points)[0]
        torch.testing.assert_close(
            distribution.score(points.detach(), 0.15), gradient, atol=1e-10, rtol=1e-10
        )
        self.assertTrue(
            torch.isfinite(
                distribution.logp(torch.tensor([[100.0, 100.0]], dtype=torch.float64))
            ).all()
        )

    def test_dataset_reconstruction_does_not_mutate_geometry(self):
        for constructor in DATASETS.values():
            constructor.cache_clear()
            first = constructor().mu.clone()
            constructor.cache_clear()
            torch.testing.assert_close(first, constructor().mu, rtol=0, atol=0)
        self.assertEqual(len(DATASETS["fractal"]().phi), 248)
        self.assertEqual(len(DATASETS["spiral"]().phi), 640)
        self.assertEqual(len(DATASETS["pinwheel"]().phi), 640)

    def test_ideal_denoiser_matches_direct_kernel_average(self):
        references = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.5]])
        points = torch.randn(7, 2)
        sigma = torch.linspace(0.1, 0.8, 7)
        weights = torch.exp(
            -((points[:, None] - references) ** 2).sum(-1) / (2 * sigma[:, None] ** 2)
        )
        expected = (weights @ references) / weights.sum(-1, keepdim=True)
        actual = IdealDenoiser(references, batch_size=2).denoise(points, sigma)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_guidance_and_batching(self):
        secondary = GaussianMixture([1], [[0.2, -0.3]], [np.eye(2) * 0.08])
        points, sigma = torch.randn(11, 2), torch.full((11,), 0.4)
        field = ScoreField(self.gaussian, secondary, guidance=3, batch_size=3)
        expected = secondary.score(points, sigma).lerp(self.gaussian.score(points, sigma), 3)
        torch.testing.assert_close(field.score(points, sigma), expected)
        self.assertEqual(field.evaluations, 22)

    def test_score_model_can_sample_under_no_grad(self):
        network = ToyModel(hidden_dim=8, num_layers=1).eval()
        with torch.no_grad():
            score = network.score(torch.randn(5, 2), torch.full((5,), 0.3))
        self.assertEqual(score.shape, (5, 2))
        self.assertTrue(torch.isfinite(score).all())

    def test_vsd_cancels_when_target_and_variational_distribution_match(self):
        points = torch.randn(9, 2)
        estimate = estimate_gradient(
            points,
            ScoreField(IdealDenoiser(points)),
            "VSD",
            reference=points,
            samples=8,
            batch_size=32,
        )
        torch.testing.assert_close(estimate.mean, torch.zeros_like(points), atol=1e-6, rtol=0)

    def test_msd_moves_toward_gaussian_mode(self):
        points = torch.tensor([[0.8, 0.3]])
        estimate = estimate_gradient(
            points, ScoreField(self.gaussian), "MSD", samples=512, bandwidth=0.316, batch_size=512
        )
        self.assertLess(float((points - estimate.mean).norm()), float(points.norm()))

    def test_sdi_is_deterministic_and_reports_it(self):
        points = torch.tensor([[0.8, 0.3], [0.4, -0.2]])
        estimate = estimate_gradient(points, ScoreField(self.gaussian), "SDI", samples=8)
        self.assertTrue(torch.equal(estimate.samples[:, 0], estimate.samples[:, -1]))
        self.assertEqual(efficiency(estimate)["efficiency_status"], "deterministic")

    def test_linear_bandwidth_schedule_and_sgd_optimization(self):
        config = ExperimentConfig(
            iterations=12, resolution=3, samples=32, optimizer="vgd", learning_rate=0.5
        )
        self.assertAlmostEqual(config.bandwidth_at(0), 0.316)
        self.assertAlmostEqual(config.bandwidth_at(11), 0.03)
        before = make_grid("fractal", 3).norm(dim=-1).mean()
        points, history = optimize(ScoreField(self.gaussian), "MSD", config, "cpu", progress=False)
        self.assertLess(float(points.norm(dim=-1).mean()), float(before))
        self.assertEqual(len(history), 12)

    def test_landscape_recovers_quadratic_potential(self):
        points = make_grid("spiral", 16).numpy()
        actual = landscape(-2 * points, "spiral", 16)
        expected = -np.square(points).sum(-1).reshape(16, 16)
        np.testing.assert_allclose(actual - actual[0, 0], expected - expected[0, 0], atol=2e-6)

    def test_metrics_identity_and_outliers(self):
        samples = self.gaussian.sample(32)
        array = samples.numpy()
        self.assertEqual(precision_recall(array, array), (1.0, 1.0))
        self.assertAlmostEqual(mmd_rbf(array, array), 0)
        ordinary = compute_metrics(self.gaussian, samples)
        outliers = samples.clone()
        outliers[0] = 100
        self.assertGreater(compute_metrics(self.gaussian, outliers)["nll"], ordinary["nll"] + 100)

    def test_training_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TOY_TEST_OUTPUT_DIR")) as temporary:
            network = train_model(
                "fractal",
                temporary,
                iterations=2,
                batch_size=16,
                num_layers=1,
                hidden_dim=8,
                device="cpu",
                progress=False,
            )
            restored = load_model(Path(temporary) / "iter0002.pt")
            points = torch.randn(4, 2)
            torch.testing.assert_close(network.score(points, 0.2), restored.score(points, 0.2))


if __name__ == "__main__":
    unittest.main()
