"""Lightning lifecycle and checkpoint state for 3D optimization."""

import random
from dataclasses import dataclass, field

import numpy as np
import pytorch_lightning as pl
import torch

import threestudio
from threestudio.utils.config import parse_structured
from threestudio.utils.misc import C
from threestudio.utils.saving import SaverMixin


class BaseLift3DSystem(pl.LightningModule, SaverMixin):
    @dataclass
    class Config:
        geometry_type: str = "implicit-volume"
        geometry: dict = field(default_factory=dict)
        material_type: str = "diffuse-with-point-light-material"
        material: dict = field(default_factory=dict)
        background_type: str = "neural-environment-map-background"
        background: dict = field(default_factory=dict)
        renderer_type: str = "nerf-volume-renderer"
        renderer: dict = field(default_factory=dict)
        prompt_processor_type: str = "stable-diffusion-prompt-processor"
        prompt_processor: dict = field(default_factory=dict)
        guidance_type: str = "stable-diffusion-guidance-msg"
        guidance: dict = field(default_factory=dict)
        loss: dict = field(default_factory=dict)
        optimizer: dict = field(default_factory=dict)

    def __init__(self, cfg, resumed=False):
        super().__init__()
        self.cfg = parse_structured(self.Config, cfg)
        self._eval_step = None
        self._rng_state = None
        self.geometry = threestudio.find(self.cfg.geometry_type)(self.cfg.geometry)
        self.material = threestudio.find(self.cfg.material_type)(self.cfg.material)
        self.background = threestudio.find(self.cfg.background_type)(self.cfg.background)
        self.renderer = threestudio.find(self.cfg.renderer_type)(
            self.cfg.renderer,
            geometry=self.geometry,
            material=self.material,
            background=self.background,
        )

    @property
    def true_global_step(self):
        return self.global_step if self._eval_step is None else self._eval_step

    def set_resume_status(self, epoch, global_step):
        self._eval_step = global_step

    def C(self, value):
        return C(value, self.current_epoch, self.true_global_step)

    def configure_optimizers(self):
        config = self.cfg.optimizer
        groups = []
        for name, options in config.params.items():
            groups.append({"params": getattr(self, name).parameters(), "name": name, **options})
        return getattr(torch.optim, config.name)(groups, **config.args)

    def prepare_guidance(self):
        if not hasattr(self, "guidance"):
            self.prompt_processor = threestudio.find(self.cfg.prompt_processor_type)(
                self.cfg.prompt_processor
            )
            self.guidance = threestudio.find(self.cfg.guidance_type)(self.cfg.guidance)

    def on_fit_start(self):
        self.prepare_guidance()

    def on_validation_start(self):
        self.prepare_guidance()

    def update_components(self, dataset):
        if hasattr(dataset, "update_step"):
            dataset.update_step(self.current_epoch, self.true_global_step)
        for component in (self.geometry, self.material, self.background, self.renderer):
            component.do_update_step(self.current_epoch, self.true_global_step)
        if hasattr(self, "guidance"):
            self.guidance.update_step(self.current_epoch, self.true_global_step)

    def on_train_batch_start(self, batch, batch_idx):
        self.update_components(self.trainer.train_dataloader.dataset)

    def on_validation_batch_start(self, batch, batch_idx, dataloader_idx=0):
        self.update_components(self.trainer.val_dataloaders.dataset)

    def on_test_batch_start(self, batch, batch_idx, dataloader_idx=0):
        self.update_components(self.trainer.test_dataloaders.dataset)

    def on_save_checkpoint(self, checkpoint):
        numpy_state = np.random.get_state()
        checkpoint["random_state"] = {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        }

    def on_load_checkpoint(self, checkpoint):
        self._rng_state = checkpoint.get("random_state")

    def on_train_start(self):
        if self._rng_state is not None:
            state = self._rng_state
            random.setstate(state["python"])
            torch.set_rng_state(state["torch"].cpu())
            torch.cuda.set_rng_state(state["cuda"].cpu(), self.device)
            numpy_state = state["numpy"]
            np.random.set_state(
                (numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
            )
            self._rng_state = None
