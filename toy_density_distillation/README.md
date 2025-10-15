# Toy density distillation

Code for the fractal, spiral, and pinwheel experiments in
[Mean-Shift Distillation for Diffusion Mode Seeking](https://arxiv.org/abs/2502.15989):
Figures 1 and 3, and Tables 1–3.

## Install

Python 3.10+; CUDA is optional. Run commands from this directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a particular CUDA version, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) first.

## Reproduce

```bash
# Small end-to-end run: trains all models and renders both figures.
python toy_experiments.py reproduce --outdir outputs/demo --quick

# Larger run, including fractal CFG and autoguidance comparisons.
python toy_experiments.py reproduce --outdir outputs/full --guidance-comparisons
```

Outputs include `figure1.{png,pdf}`, `figure3.{png,pdf}`,
`table{1,2,3}.csv`, model checkpoints, and per-method plots, samples,
gradients, settings, and metrics. Add `--resume` to reuse matching results,
`--models PATH` to reuse trained models, or `--device cpu` / `--device cuda:1`
to select a device. Plotting needs no display.

The default run uses 4,096 training steps, 150 Adam steps, 128 Monte Carlo
samples, and 10,000 reference samples for the ideal denoiser. `--quick`
reduces these to 512, 60, 16, and 512. Use `--samples 1000` for the paper's
Monte Carlo count; lower `--batch-size` to reduce memory use.

## Individual experiments

```bash
python toy_experiments.py train --dataset spiral --outdir outputs/models/spiral
python toy_experiments.py learned --dataset spiral --method MSD \
    --net outputs/models/spiral/iter4096.pt --save outputs/spiral
python toy_experiments.py ideal --dataset pinwheel --method SDS \
    --save outputs/pinwheel
```

Methods: `SDS`, `VSD`, `SDI`, `MSD`. Each subcommand has `--help`.
Fractal training writes `A/iter4096.pt`; `--cfg` also trains
`AB/iter0512.pt`. Pass the latter as `--gnet` with `--guidance 4`
for CFG, or an earlier A checkpoint for autoguidance. New checkpoints contain
state dictionaries (`.pt`); old pickled models need retraining.

## Code and numerical conventions

- `toy_datasets.py`: Gaussian mixtures, exact densities and scores.
- `toy_models.py`: empirical ideal denoiser, learned score model, training.
- `probabilistic_distillation.py`: estimators, inversion, product sampling.
- `toy_optimization.py`: shared optimization loop and bandwidth schedule.
- `toy_plots.py`: least-squares potential reconstruction and figures.
- `toy_metrics.py`: NLL, precision/recall, RBF MMD, estimator efficiency.
- `toy_experiments.py`: CLI and experiment orchestration.

This cleaned implementation targets qualitative reproduction, not identical
table entries. It retains the dataset geometry and network architecture, but
fixes inconsistent ideal/learned paths, uses additive noise consistently,
standard Adam, and actual linear bandwidth decay. VSD estimates its variational
score from the current particles and now evaluates both scores at the same noisy
point; this changes its results. The DDIM-labeled baseline uses the original
EDM/Heun solver, now initialized from Gaussian noise.

Potentials describe the initial gradient field; MSD/SDI schedules and VSD's
particle distribution change during optimization. MMD is RBF MMD² multiplied
by 10,000. Efficiency is the natural log of squared mean gradient divided by
estimated variance of the Monte Carlo mean and score-query cost. Deterministic
SDI has no finite efficiency and is marked accordingly.

```bash
python -m unittest -v
```

## Related work and attribution

- Poole et al., [DreamFusion / SDS](https://arxiv.org/abs/2209.14988), ICLR 2023.
- Wang et al., [ProlificDreamer / VSD](https://arxiv.org/abs/2305.16213), NeurIPS 2023.
- Lukoianov et al., [Score Distillation via Reparametrized DDIM / SDI](https://arxiv.org/abs/2405.15891), NeurIPS 2024.
- Song et al., [DDIM](https://arxiv.org/abs/2010.02502), ICLR 2021; Karras et al., [EDM](https://arxiv.org/abs/2206.00364), NeurIPS 2022.
- Karras et al., [EDM2](https://arxiv.org/abs/2312.02696), CVPR 2024, and [Autoguidance](https://arxiv.org/abs/2406.02507), NeurIPS 2024.
  The fractal, network, and training setup derive from [NVIDIA's EDM2 code](https://github.com/NVlabs/edm2); credit NVIDIA CORPORATION & AFFILIATES (2024).
- Kynkäänniemi et al., [Improved Precision and Recall](https://arxiv.org/abs/1904.06991), NeurIPS 2019.

Original metric helpers were adapted from [torch-fidelity](https://github.com/toshas/torch-fidelity)
(Anton Obukhov, 2020) and [transferlearning](https://github.com/jindongwang/transferlearning)
(Jindong Wang, 2018).
