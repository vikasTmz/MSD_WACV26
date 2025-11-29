"""Command-line interface and optional flat JSON configuration."""

import argparse
import json
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path

from .config import DEFAULT_MODEL, DEFAULT_OUTPUT_ROOT, DEFAULT_REVISION, RunConfig
from .prompts import PROMPTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimize an RGB image with mean-shift distillation and Stable Diffusion 2.1.",
        epilog="Example: python image_fusion.py --prompt-id 2 --device cuda:2 --seed 0",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--config", type=Path, help="optional flat JSON settings; CLI values override it"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--prompt", help="text to optimize an image for")
    selection.add_argument(
        "--prompt-id", type=int, choices=range(len(PROMPTS)), help="zero-based preset ID"
    )
    selection.add_argument(
        "--all-prompts", action="store_true", help="run all nine presets in order"
    )
    parser.add_argument("--list-prompts", action="store_true", help="print preset IDs and exit")
    parser.add_argument(
        "--dry-run", action="store_true", help="print resolved settings without loading models"
    )
    parser.add_argument("--negative-prompt", help="negative text (default: empty)")
    parser.add_argument("--method", choices=("msd", "sds"), help="guidance method (default: msd)")
    parser.add_argument("--device", help="cpu or cuda:N (default: cuda:0)")
    parser.add_argument("--seed", type=int, help="random seed (default: 42)")
    parser.add_argument("--steps", type=int, help="number of optimizer updates (default: 400)")
    parser.add_argument("--lr", type=float, help="peak learning rate (default: 0.05)")
    parser.add_argument("--optimizer", choices=("adam", "sgd"), help="optimizer (default: adam)")
    parser.add_argument(
        "--lr-schedule", choices=("cosine", "constant"), help="LR schedule (default: cosine)"
    )
    parser.add_argument(
        "--warmup-steps", type=int, help="cosine warmup (default: min(100, steps // 4))"
    )
    parser.add_argument("--late-lr", type=float, help="final-stage learning rate (default: 0.01)")
    parser.add_argument(
        "--late-lr-start", type=int, help="start final LR at this zero-based step (default: 300)"
    )
    parser.add_argument(
        "--no-late-lr",
        action="store_const",
        const=None,
        dest="late_lr",
        help="use the chosen LR schedule throughout, without the source's final-stage override",
    )
    parser.add_argument(
        "--guidance-scale", type=float, help="source conditional-based CFG scale (default: 7.5)"
    )
    parser.add_argument(
        "--gradient-samples", type=int, help="estimates averaged per update (default: 1)"
    )
    parser.add_argument("--ddim-steps", type=int, help="DDIM trajectory length (default: 20)")
    parser.add_argument(
        "--full-denoising-start",
        type=int,
        help="switch MSD to full DDIM at this zero-based step (default: 180)",
    )
    parser.add_argument(
        "--representation", choices=("rgb", "latent"), help="optimized tensor (default: rgb)"
    )
    parser.add_argument("--width", type=int, help="image width, multiple of 8 (default: 512)")
    parser.add_argument("--height", type=int, help="image height, multiple of 8 (default: 512)")
    parser.add_argument("--init-image", help="initialize from an image, resized to width/height")
    parser.add_argument(
        "--model", help=f"Diffusers model directory or Hub ID (default: {DEFAULT_MODEL})"
    )
    parser.add_argument("--revision", help="model commit or revision (default model is pinned)")
    parser.add_argument(
        "--precision", choices=("float32", "float16"), help="model precision (default: float32)"
    )
    parser.add_argument("--cache-dir", help="model cache (default: OUTPUT_ROOT/model-cache)")
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, help="disable model downloads"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=f"parent for new run directories (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument("--output-dir", help="exact new run directory; must not exist")
    parser.add_argument(
        "--save-every", type=int, help="save progress every N updates (default: 50)"
    )
    parser.add_argument(
        "--gif", action=argparse.BooleanOptionalAction, help="also save a progress GIF"
    )
    return parser


def parse_runs(argv=None) -> list[RunConfig]:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    if args.pop("list_prompts", False):
        for index, prompt in enumerate(PROMPTS):
            print(f"{index}: {prompt}")
        return []
    config_path = args.pop("config", None)
    settings = {}
    if config_path is not None:
        try:
            settings = json.loads(config_path.read_text())
        except (OSError, ValueError) as error:
            parser.error(f"cannot read config: {error}")
        if not isinstance(settings, dict):
            parser.error("config must be a JSON object")
        unknown = set(settings) - {field.name for field in fields(RunConfig)}
        if unknown:
            parser.error(f"unknown config keys: {', '.join(sorted(unknown))}; see configs/msd.json")
    dry_run = args.pop("dry_run", False)
    all_prompts = args.pop("all_prompts", False)
    prompt_id = args.pop("prompt_id", None)
    output_root = args.pop("output_root", Path(DEFAULT_OUTPUT_ROOT)).expanduser().resolve()
    if (
        "model" in args
        and args["model"] != settings.get("model", DEFAULT_MODEL)
        and "revision" not in args
    ):
        # A saved checkpoint revision belongs to its model, not to a CLI replacement.
        settings.pop("revision", None)
    settings.update(args)
    if all_prompts and "output_dir" in settings:
        parser.error("use --output-root with --all-prompts, so every prompt has its own directory")
    if prompt_id is not None:
        settings["prompt"] = PROMPTS[prompt_id]
    if not all_prompts and not settings.get("prompt"):
        parser.error("choose --prompt, --prompt-id, or --all-prompts (see --list-prompts)")
    settings.setdefault("cache_dir", str(output_root / "model-cache"))
    if settings.get("model", DEFAULT_MODEL) == DEFAULT_MODEL and not settings.get("revision"):
        settings["revision"] = DEFAULT_REVISION
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config = RunConfig(**settings)
    selections = list(enumerate(PROMPTS)) if all_prompts else [(prompt_id, config.prompt)]
    runs = []
    for index, prompt in selections:
        label = f"p{index:02d}" if index is not None else "custom"
        directory = config.output_dir or str(
            output_root / f"{config.method}-{label}-seed{config.seed}-{stamp}"
        )
        try:
            run = replace(
                config, prompt=prompt, output_dir=str(Path(directory).expanduser().resolve())
            )
            run.validate()
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        runs.append(run)
    if dry_run:
        print(json.dumps([run.to_dict() for run in runs], indent=2))
        return []
    for run in runs:
        if Path(run.output_dir).exists():
            parser.error(
                f"output directory already exists: {run.output_dir}; choose a new directory"
            )
    return runs


def main(argv=None) -> None:
    runs = parse_runs(argv)
    if not runs:
        return
    # Keep --help, --list-prompts and --dry-run usable before installing PyTorch.
    from .guidance import StableDiffusionGuidance
    from .runner import optimize

    guidance = StableDiffusionGuidance(runs[0])
    for config in runs:
        print(f"Prompt: {config.prompt}\nOutput: {config.output_dir}", flush=True)
        optimize(config, guidance)
