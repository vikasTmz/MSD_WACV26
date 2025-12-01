"""CPU checks for configuration, camera geometry, guidance, and regularization."""

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf

from msd3d.cli import DEFAULT_CONFIG, resolve_config
from threestudio.data.uncond import RandomCameraDataModuleConfig, RandomCameraDataset
from threestudio.models.guidance.stable_diffusion_guidance_msg import (
    StableDiffusionGuidance,
    kernel_mix,
    schedule,
)
from threestudio.models.prompt_processors.stable_diffusion_prompt_processor import (
    PromptProcessorOutput,
)
from threestudio.systems.dreamfusionmsg import regularization_losses
from threestudio.utils.misc import C


class ConfigurationTests(unittest.TestCase):
    def test_original_and_short_commands_agree(self):
        short = resolve_config(["--prompt", "A DSLR photo of a Tulip", "--gpu", "0"])
        original = resolve_config(
            [
                "--config",
                str(DEFAULT_CONFIG),
                "--train",
                "--gpu",
                "0",
                "system.prompt_processor.prompt=A DSLR photo of a Tulip",
            ]
        )
        for field in ("system", "data", "trainer", "seed"):
            self.assertEqual(short[field], original[field])
        self.assertEqual(short.trainer.max_steps, 6700)
        self.assertEqual(short.system.guidance.guidance_scale, 100)
        self.assertEqual(short.system.guidance.full_denoising_start, 5000)

    def test_named_arguments_override_nested_settings(self):
        cfg = resolve_config(
            [
                "--prompt",
                "flower",
                "--steps",
                "3",
                "--resolution",
                "32",
                "trainer.max_steps=10",
                "system.prompt_processor.prompt=tree",
            ]
        )
        self.assertEqual(cfg.trainer.max_steps, 3)
        self.assertEqual(cfg.system.prompt_processor.prompt, "flower")
        self.assertEqual((cfg.data.width, cfg.data.height), (32, 32))

    def test_invalid_configuration_fails_early(self):
        for args in (
            [],
            ["--prompt", "x", "--steps", "0"],
            ["--test"],
            ["--prompt", "x", "--gpu", "-1"],
            ["--prompt", "x", "data.batch_size=0"],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                resolve_config(args)
            self.assertEqual(error.exception.code, 2)

    def test_dry_run_creates_no_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(
                    resolve_config(["--prompt", "flower", "--dry-run", "--output-dir", str(target)])
                )
            self.assertFalse(target.exists())

    def test_resume_loads_saved_settings_into_a_new_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "checkpoints").mkdir()
            checkpoint = root / "checkpoints/last.ckpt"
            checkpoint.touch()
            cfg = OmegaConf.load(DEFAULT_CONFIG)
            cfg.system.prompt_processor.prompt = "saved prompt"
            cfg.data.width = 64
            cfg.output_dir = str(root)
            OmegaConf.save(cfg, root / "config.yaml")
            result = resolve_config(["--resume", str(checkpoint), "--steps", "9000"])
            self.assertEqual(result.system.prompt_processor.prompt, "saved prompt")
            self.assertEqual(result.data.width, 64)
            self.assertEqual(result.trainer.max_steps, 9000)
            self.assertNotEqual(result.output_dir, str(root))

    def test_model_override_updates_both_components_of_a_saved_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "saved.yaml"
            cfg = OmegaConf.load(DEFAULT_CONFIG)
            cfg.system.prompt_processor.prompt = "flower"
            OmegaConf.resolve(cfg)
            OmegaConf.save(cfg, path)
            updated = resolve_config(
                [
                    "--config",
                    str(path),
                    "--model",
                    "another/model",
                    "--cache-dir",
                    str(Path(temporary) / "cache"),
                ]
            )
            for component in (updated.system.guidance, updated.system.prompt_processor):
                self.assertEqual(component.pretrained_model_name_or_path, "another/model")
                self.assertIsNone(component.revision)
                self.assertEqual(component.cache_dir, str(Path(temporary) / "cache"))


class GuidanceTests(unittest.TestCase):
    def test_schedule_matches_numpy_reference_and_stays_finite(self):
        bandwidths = np.concatenate((np.linspace(300, 85, 2000), np.linspace(85, 75, 3000)))
        fractions = np.concatenate(
            (
                np.linspace(0.92, 0.78, 2000),
                np.linspace(0.78, 0.6, 3000),
                np.linspace(0.6, 0.05, 5000),
            )
        )
        np.testing.assert_allclose([schedule(i)[0] for i in range(5000)], bandwidths)
        np.testing.assert_allclose([schedule(i)[1] for i in range(10000)], fractions)
        for step in (5000, 6699, 9000, 15000):
            bandwidth, fraction = schedule(step)
            self.assertGreater(bandwidth, 0)
            self.assertTrue(math.isfinite(bandwidth))
            self.assertGreater(fraction, 0)
        center = torch.tensor([2.0])
        torch.testing.assert_close(
            kernel_mix(torch.tensor([0.0]), center, 50, schedule(6699)[0]), center
        )

    def test_directional_prompt_selection_and_order(self):
        embeddings = torch.arange(6).reshape(6, 1, 1).float()
        prompts = PromptProcessorOutput(embeddings, 45, 45, 60)
        elevation = torch.tensor([0, 0, 0, 70])
        azimuth = torch.tensor([90, 0, 180, 0])
        output = prompts.get_text_embeddings(elevation, azimuth, torch.ones(4))
        self.assertEqual(output.flatten().tolist(), [1, 2, 3, 4, 5, 5, 5, 5])
        output = prompts.get_text_embeddings(elevation, azimuth, torch.ones(4), False)
        self.assertEqual(output.flatten().tolist(), [0, 0, 0, 0, 5, 5, 5, 5])

    def test_stage_switch_and_inversion_roundtrip(self):
        guidance = StableDiffusionGuidance.__new__(StableDiffusionGuidance)
        guidance.cfg = SimpleNamespace(
            t_anneal=True,
            min_step_percent=0.02,
            max_step_percent=0.98,
            full_denoising_start=5000,
            guidance_scale=100,
            late_guidance_scale=7.5,
            grad_clip=None,
        )
        guidance.update_step(0, 4999)
        self.assertFalse(guidance.full_denoising)
        self.assertEqual(guidance.guidance_scale, 100)
        guidance.update_step(0, 6699)
        self.assertTrue(guidance.full_denoising)
        self.assertEqual(guidance.guidance_scale, 7.5)
        guidance.scheduler = DDIMScheduler(
            clip_sample=False, set_alpha_to_one=False, steps_offset=1
        )
        guidance.scheduler.set_timesteps(20)
        guidance.delta_t = 50
        calls = []

        def predict(latents, timestep, embeddings, guided=True):
            calls.append(guided)
            return torch.zeros_like(latents)

        guidance.predict = predict
        latents = torch.randn(1, 4, 8, 8)
        result = guidance.denoise(latents, 600, torch.zeros(2, 1, 1))
        torch.testing.assert_close(result, latents)
        self.assertIn(False, calls)
        self.assertIn(True, calls)
        self.assertFalse(result.requires_grad)

    def test_regularizer_weight_schedule(self):
        value = OmegaConf.create([0, 0.15, 0.0, 3000])
        self.assertEqual(C(value, 0, 0), 0.15)
        self.assertAlmostEqual(C(value, 0, 1500), 0.075)
        self.assertEqual(C(value, 0, 3000), 0)


class GeometryTests(unittest.TestCase):
    def test_camera_rays_and_view_angles(self):
        config = RandomCameraDataModuleConfig(eval_width=16, eval_height=16, n_test_views=4)
        dataset = RandomCameraDataset(config, "test")
        batch = dataset.collate([dataset[0]])
        self.assertEqual(batch["rays_o"].shape, (1, 16, 16, 3))
        torch.testing.assert_close(batch["rays_d"].norm(dim=-1), torch.ones(1, 16, 16))
        self.assertEqual(float(batch["azimuth"][0]), 0)
        self.assertEqual(float(batch["elevation"][0]), 15)

    def test_empty_opacity_has_finite_losses_and_gradients(self):
        opacity = torch.zeros(1, 8, 8, 1, requires_grad=True)
        out = {
            "weights": torch.zeros(1, 1),
            "normal": torch.zeros(1, 3),
            "t_dirs": torch.zeros(1, 3),
            "opacity": opacity,
            "z_variance": opacity * 0,
            "comp_normal": torch.zeros(1, 8, 8, 3),
        }
        losses = regularization_losses(out, 8)
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(opacity.grad).all())


if __name__ == "__main__":
    unittest.main()
