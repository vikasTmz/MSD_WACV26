"""Training, validation, and checkpoint-backed turntable rendering."""

import json
import logging
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

import threestudio


class InterruptCheckpoint(Callback):
    def on_exception(self, trainer, module, exception):
        if isinstance(exception, KeyboardInterrupt):
            trainer.save_checkpoint(Path(trainer.default_root_dir) / "checkpoints/interrupted.ckpt")


def run(config):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not torch.cuda.is_available() or config.gpu >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {config.gpu} is unavailable")
    torch.cuda.set_device(config.gpu)
    pl.seed_everything(config.seed, workers=True)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, output / "config.yaml")
    datamodule = threestudio.find(config.data_type)(config.data)
    system = threestudio.find(config.system_type)(config.system, resumed=bool(config.resume))
    system.set_save_dir(output / "renders")
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints",
        filename="step-{step:06d}",
        auto_insert_metric_name=False,
        **config.checkpoint,
    )
    trainer_kwargs = OmegaConf.to_container(config.trainer, resolve=True)
    trainer_kwargs["val_check_interval"] = min(
        trainer_kwargs["val_check_interval"], trainer_kwargs["max_steps"]
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[config.gpu],
        default_root_dir=str(output),
        inference_mode=False,
        enable_model_summary=False,
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="step"), InterruptCheckpoint()],
        logger=[
            CSVLogger(output, name="metrics", version=""),
            TensorBoardLogger(output, name="tensorboard", version=""),
        ],
        **trainer_kwargs,
    )
    started = time.monotonic()
    status = "failed"
    try:
        if config.mode == "train":
            trainer.fit(system, datamodule=datamodule, ckpt_path=config.resume)
            trainer.save_checkpoint(output / "checkpoints/last.ckpt")
            if config.test_after_fit:
                trainer.test(system, datamodule=datamodule)
        else:
            state = torch.load(config.resume, map_location="cpu", weights_only=False)
            system.set_resume_status(state.get("epoch", 0), state["global_step"])
            del state
            evaluate = trainer.validate if config.mode == "validate" else trainer.test
            evaluate(system, datamodule=datamodule, ckpt_path=config.resume)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "mode": config.mode,
                    "completed_steps": system.true_global_step,
                    "elapsed_seconds": time.monotonic() - started,
                    "gpu": config.gpu,
                },
                indent=2,
            )
            + "\n"
        )
    print(f"Results: {output}")
