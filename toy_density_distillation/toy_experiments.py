"""Train toy score models and reproduce the density-distillation experiments."""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from probabilistic_distillation import ScoreField, diffusion_sample
from toy_datasets import DATASETS
from toy_metrics import compute_metrics, efficiency
from toy_models import IdealDenoiser, load_model, train_model
from toy_optimization import ExperimentConfig, gradient_field, optimize
from toy_plots import figure1, figure3, landscape, plot_experiment

METHODS = ("SDS", "VSD", "SDI", "MSD")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def add_runtime_options(parser):
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=4, help="CPU worker threads")


def add_experiment_options(parser):
    parser.add_argument("--samples", type=positive_int, help="Monte Carlo samples per point (128)")
    parser.add_argument(
        "--resolution", type=positive_int, help="Optimization grid side length (48)"
    )
    parser.add_argument(
        "--landscape-resolution", type=positive_int, help="Potential grid side length (64)"
    )
    parser.add_argument(
        "--iters", dest="iterations", type=positive_int, help="Optimization iterations (150)"
    )
    parser.add_argument("--lr", dest="learning_rate", type=float, help="Learning rate (0.08)")
    parser.add_argument("--optimizer", choices=("adam", "vgd"), default="adam")
    parser.add_argument("--bandwidth", type=float, default=0.316)
    parser.add_argument("--bandwidth-min", type=float, default=0.03)
    parser.add_argument("--steps", type=positive_int, default=20, help="MSD/SDI integration steps")
    parser.add_argument(
        "--batch-size",
        "--mem_limit",
        dest="batch_size",
        type=positive_int,
        default=4096,
        help="Maximum score-query batch; ideal denoiser also chunks internally",
    )
    parser.add_argument(
        "--ideal", type=positive_int, help="Reference samples for ideal denoiser (10000)"
    )
    parser.add_argument("--inversion", type=boolean, nargs="?", const=True, default=False)
    parser.add_argument("--metrics", type=boolean, nargs="?", const=True, default=True)
    parser.add_argument("--quiet", action="store_true", help="Hide iteration progress bars")
    add_runtime_options(parser)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a score model")
    train.add_argument("--outdir", type=Path, required=True)
    train.add_argument("--dataset", choices=DATASETS, default="fractal")
    train.add_argument("--iters", type=positive_int, default=4096)
    train.add_argument("--batch-size", type=positive_int, default=2048)
    train.add_argument("--layers", type=positive_int, default=4)
    train.add_argument("--dim", type=positive_int, default=64)
    train.add_argument(
        "--cfg",
        type=boolean,
        nargs="?",
        const=True,
        default=False,
        help="Also train the fractal AB model for 512 steps",
    )
    add_runtime_options(train)

    for name in ("ideal", "learned"):
        command = commands.add_parser(name, help=f"Run one method with the {name} denoiser")
        command.add_argument("--dataset", choices=DATASETS, default="fractal")
        command.add_argument("--method", choices=METHODS, default="MSD")
        command.add_argument("--save", type=Path, required=True, help="Output directory")
        if name == "learned":
            command.add_argument("--net", type=Path, required=True)
            command.add_argument("--gnet", type=Path)
            command.add_argument("--guidance", type=float, default=4.0)
        add_experiment_options(command)

    reproduce = commands.add_parser(
        "reproduce", help="Train/reuse models, render Figures 1/3, export tables"
    )
    reproduce.add_argument("--outdir", type=Path, required=True)
    reproduce.add_argument(
        "--models", type=Path, help="Existing model directory; default OUTDIR/models"
    )
    reproduce.add_argument(
        "--train-iters", type=positive_int, help="Training iterations (4096; quick: 512)"
    )
    reproduce.add_argument("--quick", action="store_true", help="Small end-to-end run")
    reproduce.add_argument(
        "--resume", action="store_true", help="Reuse results with matching code/config/models"
    )
    reproduce.add_argument(
        "--guidance-comparisons",
        action="store_true",
        help="Also run fractal CFG and autoguidance rows for Table 1",
    )
    add_experiment_options(reproduce)
    return root


def configuration(args, dataset):
    options = {
        field.name: getattr(args, field.name)
        for field in fields(ExperimentConfig)
        if hasattr(args, field.name) and getattr(args, field.name) is not None
    }
    if getattr(args, "quick", False):
        for name, value in dict(
            samples=16, resolution=24, landscape_resolution=32, iterations=60
        ).items():
            options.setdefault(name, value)
    options["dataset"] = dataset
    return ExperimentConfig(**options)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@lru_cache(maxsize=1)
def source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if not path.name.startswith("test_"):
            digest.update(path.read_bytes())
    return digest.hexdigest()


def model_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_experiment(
    field,
    method,
    config,
    device,
    destination,
    *,
    label,
    metadata,
    metrics=True,
    progress=True,
    resume=False,
    baseline=None,
):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    signature = dict(
        config=asdict(config),
        method=method,
        denoiser=label,
        model=metadata,
        metrics=metrics,
        source_sha256=source_digest(),
    )
    report_path, arrays_path = destination / "metrics.json", destination / "samples.npz"
    if resume and report_path.exists() and arrays_path.exists():
        report = json.loads(report_path.read_text())
        if report["signature"] == signature:
            with np.load(arrays_path) as saved:
                result = dict(saved)
            print(f"Reuse {config.dataset}/{label}/{method}", flush=True)
            return result, report
    print(f"Run {config.dataset}/{label}/{method}", flush=True)
    started = time.perf_counter()
    distribution = DATASETS[config.dataset]("A", device)
    _, estimate = gradient_field(field, method, config, device)
    potential = landscape(-estimate.mean.cpu().numpy(), config.dataset, config.landscape_resolution)
    estimator_metrics = efficiency(estimate)
    points, history = optimize(field, method, config, device, progress=progress)
    torch.manual_seed(config.seed + 1)
    ddim = diffusion_sample(field, config.resolution**2, device) if baseline is None else baseline
    generator = torch.Generator(device=device).manual_seed(config.seed + 2)
    truth = distribution.sample(config.resolution**2, generator=generator)
    result = dict(
        points=points.cpu().numpy(),
        ddim=ddim.cpu().numpy(),
        truth=truth.cpu().numpy(),
        potential=potential,
        gradient=-estimate.mean.cpu().numpy(),
        gradient_norm=np.asarray(history),
    )
    report = dict(
        signature=signature,
        method=method,
        dataset=config.dataset,
        denoiser=label,
        **estimator_metrics,
        score_evaluations=estimate.evaluations,
        gradient_samples=config.samples,
    )
    if metrics:
        report.update(compute_metrics(distribution, points, seed=config.seed + 3))
        report["ddim_metrics"] = compute_metrics(distribution, ddim, seed=config.seed + 3)
    report["elapsed_seconds"] = time.perf_counter() - started
    np.savez_compressed(arrays_path, **result)
    write_json(report_path, report)
    plot_experiment(result, config.dataset, method, destination / "comparison")
    print(
        f"  finished in {report['elapsed_seconds']:.1f}s"
        + (f", NLL={report['nll']:.3f}, precision={report['precision']:.3f}" if metrics else ""),
        flush=True,
    )
    return result, report


def export_tables(reports, outdir):
    columns = ["dataset", "denoiser", "method", "nll", "mmd_rbf_x1e4", "precision", "recall"]
    rows = []
    seen = set()
    for report in reports:
        if "nll" not in report:
            continue
        key = report["dataset"], report["denoiser"]
        if key not in seen:
            rows.append(
                dict(dataset=key[0], denoiser=key[1], method="DDIM", **report["ddim_metrics"])
            )
            seen.add(key)
        rows.append({column: report[column] for column in columns})
    for filename, selected in (
        ("table1.csv", [row for row in rows if row["dataset"] == "fractal"]),
        ("table2.csv", [row for row in rows if row["dataset"] != "fractal"]),
        ("table3.csv", reports),
    ):
        keys = (
            columns
            if filename != "table3.csv"
            else [
                "dataset",
                "denoiser",
                "method",
                "log_efficiency",
                "efficiency_status",
                "score_evaluations",
                "gradient_samples",
            ]
        )
        with (outdir / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(selected)


def reproduce(args):
    # Validate numerical settings before starting a training job.
    configuration(args, "fractal")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    model_root = args.models or outdir / "models"
    training_iterations = args.train_iters or (512 if args.quick else 4096)
    reference_samples = args.ideal or (512 if args.quick else 10000)
    results, reports = {}, []
    for dataset in DATASETS:
        model_dir = model_root / dataset / "A" if dataset == "fractal" else model_root / dataset
        checkpoint = model_dir / f"iter{training_iterations:04d}.pt"
        if not checkpoint.exists():
            train_model(
                dataset,
                model_dir,
                iterations=training_iterations,
                batch_size=2048,
                device=args.device,
                seed=args.seed,
                progress=not args.quiet,
            )
        model = load_model(checkpoint, args.device)
        modes = [("ideal", None), ("learned", None)]
        if dataset == "fractal" and args.guidance_comparisons:
            unconditional = model_root / dataset / "AB" / "iter0512.pt"
            if not unconditional.exists():
                train_model(
                    dataset,
                    unconditional.parent,
                    classes="AB",
                    iterations=512,
                    batch_size=2048,
                    device=args.device,
                    seed=args.seed,
                    progress=not args.quiet,
                )
            weak = model_dir / "iter0256.pt"
            if not weak.exists():
                train_model(
                    dataset,
                    model_dir,
                    iterations=256,
                    batch_size=2048,
                    device=args.device,
                    seed=args.seed,
                    progress=not args.quiet,
                )
            modes.extend([("cfg", unconditional), ("autoguidance", weak)])
        config = configuration(args, dataset)
        for label, guidance_checkpoint in modes:
            torch.manual_seed(args.seed)
            if label == "ideal":
                samples = DATASETS[dataset]("A", args.device).sample(reference_samples)
                denoiser = IdealDenoiser(samples, batch_size=min(args.batch_size, 512))
                metadata = dict(reference_samples=reference_samples, seed=args.seed)
            else:
                denoiser = model
                metadata = dict(
                    checkpoint=str(checkpoint.resolve()), sha256=model_digest(checkpoint)
                )
            secondary = (
                load_model(guidance_checkpoint, args.device) if guidance_checkpoint else None
            )
            if guidance_checkpoint:
                metadata.update(
                    guidance_checkpoint=str(guidance_checkpoint.resolve()),
                    guidance_sha256=model_digest(guidance_checkpoint),
                    guidance=4.0,
                )
            field = ScoreField(
                denoiser, secondary, guidance=4.0 if secondary else 1.0, batch_size=args.batch_size
            )
            torch.manual_seed(args.seed + 1)
            baseline = diffusion_sample(field, config.resolution**2, args.device)
            for method in METHODS:
                result, report = run_experiment(
                    field,
                    method,
                    config,
                    args.device,
                    outdir / dataset / label / method,
                    label=label,
                    metadata=metadata,
                    metrics=args.metrics,
                    progress=not args.quiet,
                    resume=args.resume,
                    baseline=baseline,
                )
                results[dataset, label, method] = result
                reports.append(report)
                export_tables(reports, outdir)
    figure1(
        {method: results["fractal", "learned", method] for method in ("SDS", "MSD")},
        outdir / "figure1",
    )
    figure3(results, outdir / "figure3")
    write_json(
        outdir / "run.json",
        dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            torch_version=str(torch.__version__),
            source_sha256=source_digest(),
        ),
    )
    print(f"Figures and tables: {outdir.resolve()}", flush=True)


def main():
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; use --device cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.command == "train":
        if args.iters < 1 or args.batch_size < 1:
            raise SystemExit("--iters and --batch-size must be positive")
        if args.cfg and args.dataset != "fractal":
            raise SystemExit("--cfg applies only to the fractal dataset")
        outdir = args.outdir / "A" if args.dataset == "fractal" else args.outdir
        train_model(
            args.dataset,
            outdir,
            iterations=args.iters,
            batch_size=args.batch_size,
            num_layers=args.layers,
            hidden_dim=args.dim,
            device=args.device,
            seed=args.seed,
        )
        if args.cfg:
            train_model(
                "fractal",
                args.outdir / "AB",
                classes="AB",
                iterations=512,
                batch_size=args.batch_size,
                num_layers=args.layers,
                hidden_dim=args.dim,
                device=args.device,
                seed=args.seed,
            )
    elif args.command == "reproduce":
        reproduce(args)
    else:
        config = configuration(args, args.dataset)
        if args.command == "ideal":
            count = args.ideal or 10000
            samples = DATASETS[args.dataset]("A", args.device).sample(count)
            model = IdealDenoiser(samples, batch_size=min(args.batch_size, 512))
            secondary = None
            metadata = dict(reference_samples=count, seed=args.seed)
        else:
            model = load_model(args.net, args.device)
            secondary = load_model(args.gnet, args.device) if args.gnet else None
            if secondary is not None and args.dataset != "fractal":
                raise SystemExit("Guidance comparisons are defined only for the fractal dataset")
            metadata = dict(checkpoint=str(args.net.resolve()), sha256=model_digest(args.net))
            if args.gnet:
                metadata.update(
                    guidance_checkpoint=str(args.gnet.resolve()),
                    guidance_sha256=model_digest(args.gnet),
                    guidance=args.guidance,
                )
        field = ScoreField(
            model,
            secondary,
            guidance=args.guidance if secondary else 1.0,
            batch_size=args.batch_size,
        )
        _, report = run_experiment(
            field,
            args.method,
            config,
            args.device,
            args.save,
            label=args.command,
            metadata=metadata,
            metrics=args.metrics,
            progress=not args.quiet,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "signature"}, indent=2))


if __name__ == "__main__":
    main()
