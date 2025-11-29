"""CPU regression checks; no model downloads or GPU required."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler
from PIL import Image

from image_distillation.cli import parse_runs
from image_distillation.config import RunConfig
from image_distillation.guidance import (
    StableDiffusionGuidance,
    classifier_free_guidance,
)
from image_distillation.prompts import PROMPTS
from image_distillation.runner import initialize, optimize
from image_distillation.schedules import kernel_mix, learning_rate, msd_state


class ConfigurationTests(unittest.TestCase):
    def test_prompt_selection_and_cli_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.json"
            path.write_text(json.dumps({"steps": 400, "prompt": "old prompt"}))
            (run,) = parse_runs(["--config", str(path), "--prompt-id", "2", "--steps", "3"])
            self.assertEqual(run.prompt, PROMPTS[2])
            self.assertEqual(run.steps, 3)
            self.assertEqual(run.lr, 0.05)
        runs = parse_runs(["--all-prompts"])
        self.assertEqual([run.prompt for run in runs], list(PROMPTS))
        self.assertEqual(len({run.output_dir for run in runs}), len(PROMPTS))
        (run,) = parse_runs(["--prompt-id", "2", "--no-late-lr"])
        self.assertIsNone(run.late_lr)

    def test_invalid_values_fail_before_loading_model(self):
        for flags in (
            ["--steps", "0"],
            ["--gradient-samples", "0"],
            ["--lr", "nan"],
            ["--width", "511"],
            ["--device", "cuda:no"],
            ["--prompt-id", "9"],
        ):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_runs(["--prompt", "test", *flags])
                self.assertEqual(error.exception.code, 2)

    def test_unknown_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            path.write_text('{"max_iters": 400}')
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_runs(["--config", str(path), "--prompt", "test"])

    def test_model_override_does_not_inherit_another_models_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.json"
            path.write_text(json.dumps({"model": "old/model", "revision": "old-commit"}))
            (run,) = parse_runs(["--config", str(path), "--model", "new/model", "--prompt", "test"])
            self.assertIsNone(run.revision)


class NumericalTests(unittest.TestCase):
    def test_bandwidth_matches_original_numpy_schedule(self):
        reference = np.concatenate(
            (
                np.linspace(300, 85, 180),
                np.linspace(85, 75, 120),
                [75 * math.exp(-0.4 * (i - 299)) for i in range(300, 400)],
            )
        )
        np.testing.assert_allclose([msd_state(i).bandwidth for i in range(400)], reference)
        self.assertEqual(msd_state(0).timestep, 920)
        self.assertFalse(msd_state(179).full_denoising)
        self.assertTrue(msd_state(180).full_denoising)
        self.assertEqual(msd_state(399).timestep, 600)
        self.assertGreater(msd_state(10000).bandwidth, 0)

    def test_kernel_limits_and_cfg_convention(self):
        sample, center = torch.tensor([2.0]), torch.tensor([6.0])
        expected = math.exp(-0.5) * 2 + (1 - math.exp(-0.5)) * 6
        self.assertAlmostEqual(kernel_mix(sample, center, 50, 10).item(), expected, places=6)
        torch.testing.assert_close(kernel_mix(sample, center, 50, 1e-12), center)
        torch.testing.assert_close(kernel_mix(sample, center, 0, 10), sample)
        self.assertEqual(classifier_free_guidance(sample, center, 7.5).item(), -28)

    def test_learning_rate_warmup_and_explicit_final_stage(self):
        config = RunConfig()
        self.assertGreater(learning_rate(0, config), 0)
        self.assertAlmostEqual(learning_rate(99, config), 0.05)
        self.assertAlmostEqual(
            learning_rate(300, replace(config, late_lr=None)),
            0.05 * (1 + math.cos(0.4 * math.pi)) / 2,
        )
        self.assertEqual(learning_rate(300, config), 0.01)
        self.assertEqual(learning_rate(399, config), 0.01)
        self.assertEqual(learning_rate(0, replace(config, steps=1)), 0.05)

    def test_denoising_branches_and_target_detachment(self):
        guidance = StableDiffusionGuidance.__new__(StableDiffusionGuidance)
        guidance.device = torch.device("cpu")
        guidance.scheduler = DDIMScheduler(clip_sample=False)
        guidance.scheduler.set_timesteps(20)
        guidance.delta_t = 50
        guidance.encode = lambda image, generator: image
        guidance.decode = lambda latents: latents
        calls = []

        def predict(latents, timestep, scale):
            calls.append(timestep)
            return torch.ones_like(latents) * 0.1

        guidance.predict = predict
        image = torch.ones(1, 3, 8, 8, requires_grad=True) * 0.25
        config = RunConfig()
        for step in (0, 180, 399):
            calls.clear()
            generator = torch.Generator().manual_seed(7)
            actual, info = guidance.target(image, None, step, config, generator)
            state = msd_state(step)
            noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(7))
            alpha = guidance.scheduler.alphas_cumprod[state.timestep]
            z = alpha.sqrt() * image.detach() + (1 - alpha).sqrt() * noise
            coefficient = math.exp(-50 / state.bandwidth**2)
            z = coefficient * z + (1 - coefficient) * image.detach()
            if step == 0:
                expected = (z - (1 - alpha).sqrt() * 0.1) / alpha.sqrt()
                self.assertEqual(calls, [920])
            else:
                times = guidance.scheduler.timesteps[guidance.scheduler.timesteps <= state.timestep]
                self.assertEqual(calls, times.tolist())
                for t in times:
                    z = guidance.scheduler.step(torch.full_like(z, 0.1), int(t), z).prev_sample
                    if t > 400:
                        z = coefficient * z + (1 - coefficient) * image.detach()
                expected = z
            torch.testing.assert_close(actual, expected)
            self.assertFalse(actual.requires_grad)
            self.assertEqual(info["timestep"], state.timestep)


class ConstantGuidance:
    device = torch.device("cpu")
    latent_channels = 3
    vae_scale = 1

    def set_prompt(self, prompt, negative_prompt):
        pass

    def decode(self, value):
        return value.sigmoid()

    def target(self, image, latents, step, config, generator):
        return torch.zeros_like(image), {"timestep": 1, "bandwidth": 1.0, "full_denoising": False}


class RunnerTests(unittest.TestCase):
    def test_seed_controls_initialization(self):
        config = RunConfig(width=64, height=64)
        first = initialize(config, ConstantGuidance(), torch.Generator().manual_seed(7))
        repeated = initialize(config, ConstantGuidance(), torch.Generator().manual_seed(7))
        different = initialize(config, ConstantGuidance(), torch.Generator().manual_seed(8))
        self.assertTrue(torch.equal(first, repeated))
        self.assertFalse(torch.equal(first, different))

    def test_exact_updates_averaging_reproducibility_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input.png"
            Image.new("RGBA", (80, 72), (128, 128, 128, 0)).save(source)
            base = RunConfig(
                prompt="test",
                steps=3,
                width=64,
                height=64,
                optimizer="sgd",
                lr=100,
                lr_schedule="constant",
                init_image=str(source),
                gif=True,
            )
            parameters = []
            for samples in (1, 3):
                config = replace(
                    base,
                    output_dir=str(Path(temporary) / f"run{samples}"),
                    gradient_samples=samples,
                )
                result = optimize(config, ConstantGuidance())
                state = torch.load(result / "optimized.pt", weights_only=True)
                parameters.append(state["parameter"])
                expected = (128 / 255) * (1 - 100 / (3 * 64 * 64)) ** 3
                torch.testing.assert_close(
                    state["parameter"], torch.full_like(state["parameter"], expected)
                )
                self.assertEqual(state["completed_steps"], 3)
                with (result / "metrics.csv").open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 3)
                self.assertTrue((result / "final.png").is_file())
                self.assertTrue((result / "progress.gif").is_file())
                self.assertTrue((result / "progress/step_000003.png").is_file())
                with self.assertRaises(FileExistsError):
                    optimize(config, ConstantGuidance())
            torch.testing.assert_close(*parameters)
            # Latent optimization must keep the decoder differentiable across multiple samples.
            result = optimize(
                replace(
                    base,
                    representation="latent",
                    init_image=None,
                    gif=False,
                    gradient_samples=2,
                    output_dir=str(Path(temporary) / "latent"),
                ),
                ConstantGuidance(),
            )
            self.assertEqual(
                json.loads((result / "summary.json").read_text())["status"], "completed"
            )

    def test_failure_is_reported_and_partial_result_saved(self):
        guidance = ConstantGuidance()
        guidance.target = lambda *args: (_ for _ in ()).throw(RuntimeError("test failure"))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "failed"
            config = RunConfig(
                prompt="test", width=64, height=64, steps=1, output_dir=str(directory)
            )
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                optimize(config, guidance)
            self.assertEqual(
                json.loads((directory / "summary.json").read_text())["status"], "failed"
            )
            self.assertTrue((directory / "partial.png").exists())
            self.assertFalse((directory / "final.png").exists())


if __name__ == "__main__":
    # Set TMPDIR to keep test artifacts in a chosen output area.
    unittest.main()
