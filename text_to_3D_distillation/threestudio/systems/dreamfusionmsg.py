"""MSD training with orientation, opacity, depth, and normal regularization."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import threestudio
from threestudio.systems.base import BaseLift3DSystem
from threestudio.utils.ops import binary_cross_entropy, dot


def regularization_losses(out, convexity_resolution):
    orientation = (
        out["weights"].detach() * dot(out["normal"], out["t_dirs"]).clamp_min(0).square()
    ).sum()
    orientation = orientation / (out["opacity"] > 0).sum().clamp_min(1)
    opacity = out["opacity"].clamp(0.001, 1 - 0.001)
    occupied = out["opacity"] > 0.5
    variance = (out["z_variance"] * occupied).sum() / occupied.sum().clamp_min(1)
    normals = F.interpolate(
        out["comp_normal"].permute(0, 3, 1, 2),
        (convexity_resolution, convexity_resolution),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    horizontal = torch.cross(normals[:, :, :-1], normals[:, :, 1:], dim=-1)[..., 2]
    vertical = torch.cross(normals[:, 1:], normals[:, :-1], dim=-1)[..., 2]
    return {
        "orient": orientation,
        "sparsity": (out["opacity"].square() + 0.01).sqrt().mean(),
        "opaque": binary_cross_entropy(opacity, opacity),
        "z_variance": variance,
        "convex": -(horizontal.mean() + vertical.mean()),
    }


@threestudio.register("dreamfusionmsg-system")
class DreamFusion(BaseLift3DSystem):
    @dataclass
    class Config(BaseLift3DSystem.Config):
        convexity_res: int = 8

    def forward(self, batch):
        return self.renderer(**batch)

    def training_step(self, batch, batch_idx):
        out = self(batch)
        guided = self.guidance(out["comp_rgb"], self.prompt_processor(), **batch)
        loss = guided["loss_sds"] * self.C(self.cfg.loss.lambda_sds)
        for name, value in guided.items():
            self.log(f"train/{name}", value, batch_size=len(out["comp_rgb"]))
        for name, value in regularization_losses(out, self.cfg.convexity_res).items():
            loss = loss + value * self.C(self.cfg.loss[f"lambda_{name}"])
            self.log(f"train/loss_{name}", value, batch_size=len(out["comp_rgb"]))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {self.true_global_step}")
        self.log("train/loss", loss, prog_bar=True, batch_size=len(out["comp_rgb"]))
        return loss

    def on_before_optimizer_step(self, optimizer):
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and (not torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError(f"Nonfinite gradient at step {self.true_global_step}")

    def render_panel(self, out):
        return [
            {"type": "rgb", "img": out["comp_rgb"][0]},
            {"type": "rgb", "img": out["comp_normal"][0]},
            {"type": "grayscale", "img": out["opacity"][0, :, :, 0]},
        ]

    def validation_step(self, batch, batch_idx):
        out = self(batch)
        guided = self.guidance(
            out["comp_rgb"], self.prompt_processor(), return_images=True, **batch
        )
        panels = self.render_panel(out) + [{"type": "rgb", "img": guided["z_0"][0]}]
        self.save_image_grid(
            f"validation/step_{self.true_global_step:06d}_{int(batch['index'][0]):03d}.png", panels
        )

    def test_step(self, batch, batch_idx):
        out = self(batch)
        self.save_image_grid(f"turntable/{int(batch['index'][0]):03d}.png", self.render_panel(out))

    def on_test_epoch_end(self):
        self.save_img_sequence("turntable", "turntable", "(\\d+)\\.png", fps=30)
