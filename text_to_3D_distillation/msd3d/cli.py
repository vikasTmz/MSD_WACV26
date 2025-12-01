"""Command-line options and YAML configuration."""

import argparse
import os
import re
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/msg-sd.yaml"
DEFAULT_MODEL = "LanguageMachines/stable-diffusion-2-1-base"
DEFAULT_REVISION = "2579f99c90b5a3019fc115ee9566d5ec4f17fccf"


def build_parser():
    parser = argparse.ArgumentParser(description="Train a text-to-3D radiance field with MSD.")
    parser.add_argument("--config", type=Path, help="YAML settings (default: configs/msg-sd.yaml)")
    parser.add_argument("--prompt", help="text prompt")
    parser.add_argument("--gpu", type=int, default=0, help="visible CUDA device index (default: 0)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_const", const="train", dest="mode")
    modes.add_argument("--validate", action="store_const", const="validate", dest="mode")
    modes.add_argument("--test", action="store_const", const="test", dest="mode")
    parser.set_defaults(mode="train")
    parser.add_argument(
        "--resume",
        "--checkpoint",
        dest="checkpoint",
        type=Path,
        help="checkpoint to resume or render",
    )
    parser.add_argument("--steps", type=int, help="total optimization steps (default: 6700)")
    parser.add_argument("--seed", type=int, help="random seed (default: 316)")
    parser.add_argument("--resolution", type=int, help="square training render size (default: 512)")
    parser.add_argument(
        "--eval-resolution", type=int, help="square evaluation render size (default: 512)"
    )
    parser.add_argument("--test-views", type=int, help="turntable frame count (default: 120)")
    parser.add_argument(
        "--precision",
        choices=("16-mixed", "32-true"),
        help="training precision (default: 16-mixed)",
    )
    parser.add_argument(
        "--validation-every", type=int, help="validate every N training steps (default: 50)"
    )
    parser.add_argument("--checkpoint-every", type=int, help="checkpoint interval (default: 3000)")
    parser.add_argument("--output-root", type=Path, help="parent directory for runs and caches")
    parser.add_argument("--output-dir", type=Path, help="exact new run directory")
    parser.add_argument("--model", help="SD checkpoint directory or Hugging Face model ID")
    parser.add_argument("--revision", help="model revision or commit")
    parser.add_argument("--cache-dir", type=Path, help="model cache directory")
    parser.add_argument(
        "--local-files-only", action="store_true", default=None, help="disable model downloads"
    )
    parser.add_argument("--no-test", action="store_true", help="skip the turntable after training")
    parser.add_argument(
        "--dry-run", action="store_true", help="print resolved configuration and exit"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="nested YAML overrides")
    return parser


def resolve_config(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.mode != "train" and args.checkpoint is None:
        parser.error("--test and --validate require --checkpoint")
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {args.checkpoint}")
    config_path = args.config
    if config_path is None and args.checkpoint:
        config_path = args.checkpoint.parent.parent / "config.yaml"
    config_path = config_path or DEFAULT_CONFIG
    try:
        cfg = OmegaConf.load(config_path)
        if any("=" not in value or value.startswith("--") for value in args.overrides):
            raise ValueError("extra arguments must use KEY=VALUE")
        previous_model = cfg.model
        override_keys = {value.split("=", 1)[0] for value in args.overrides}
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
        replacements = {
            "system.prompt_processor.prompt": args.prompt,
            "seed": args.seed,
            "trainer.max_steps": args.steps,
            "trainer.precision": args.precision,
            "trainer.val_check_interval": args.validation_every,
            "checkpoint.every_n_train_steps": args.checkpoint_every,
            "data.n_test_views": args.test_views,
            "model": args.model,
            "model_revision": args.revision,
            "local_files_only": args.local_files_only,
        }
        selected_model = args.model or cfg.model
        if (
            selected_model != previous_model
            and args.revision is None
            and "model_revision" not in override_keys
        ):
            cfg.model_revision = DEFAULT_REVISION if selected_model == DEFAULT_MODEL else None
        for key, value in replacements.items():
            if value is not None:
                OmegaConf.update(cfg, key, value)
        for field in ("output_root", "cache_dir"):
            value = getattr(args, field)
            cfg[field] = str(
                Path(value if value is not None else cfg[field]).expanduser().resolve()
            )
        if args.resolution is not None:
            cfg.data.width = cfg.data.height = args.resolution
        if args.eval_resolution is not None:
            cfg.data.eval_width = cfg.data.eval_height = args.eval_resolution
        if args.no_test:
            cfg.test_after_fit = False
        bindings = {
            "pretrained_model_name_or_path": ("model", args.model),
            "revision": ("model_revision", args.revision),
            "cache_dir": ("cache_dir", args.cache_dir),
            "local_files_only": ("local_files_only", args.local_files_only),
        }
        for field, (root_key, argument) in bindings.items():
            changed = argument is not None or root_key in override_keys
            changed = changed or (field == "revision" and selected_model != previous_model)
            if changed:
                for component in ("guidance", "prompt_processor"):
                    OmegaConf.update(cfg, f"system.{component}.{field}", cfg[root_key])
        OmegaConf.resolve(cfg)
        prompt = cfg.system.prompt_processor.prompt
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("provide --prompt TEXT or system.prompt_processor.prompt=TEXT")
        for key in (
            "trainer.max_steps",
            "trainer.val_check_interval",
            "checkpoint.every_n_train_steps",
            "data.width",
            "data.height",
            "data.eval_width",
            "data.eval_height",
            "data.n_test_views",
            "data.n_val_views",
            "data.batch_size",
        ):
            value = OmegaConf.select(cfg, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if cfg.data.eval_batch_size != 1:
            raise ValueError("data.eval_batch_size must be 1")
        if type(cfg.seed) is not int or not 0 <= cfg.seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32 - 1")
        if cfg.trainer.precision not in ("16-mixed", "32-true"):
            raise ValueError("trainer.precision must be 16-mixed or 32-true")
        if cfg.system.guidance.image_size < 64 or cfg.system.guidance.image_size % 8:
            raise ValueError("system.guidance.image_size must be a multiple of 8 and at least 64")
        if not 2 <= cfg.system.guidance.ddim_n_steps <= 1000:
            raise ValueError("system.guidance.ddim_n_steps must be between 2 and 1000")
        if cfg.system.convexity_res < 2:
            raise ValueError("system.convexity_res must be at least 2")
        slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:60] or "prompt"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output_dir or Path(cfg.output_root) / f"{slug}-seed{cfg.seed}-{stamp}"
        cfg.output_dir = str(output.expanduser().resolve())
        cfg.resume = str(args.checkpoint) if args.checkpoint else None
        cfg.mode = args.mode
        cfg.gpu = args.gpu
        cfg.config_file = str(Path(config_path).resolve())
    except (OSError, ValueError, TypeError, OmegaConfBaseException) as error:
        parser.error(str(error))
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg))
        return None
    if Path(cfg.output_dir).exists():
        parser.error(f"output directory already exists: {cfg.output_dir}")
    return cfg


def main(argv=None):
    config = resolve_config(argv)
    if config is None:
        return
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(Path(config.output_root) / "extensions"))
    from .runtime import run

    run(config)
