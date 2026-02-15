# Visualizing score distillation in higher dimensions

Open [web/index.html](web/index.html) in a current browser. The page works offline and on static hosts, including a subdirectory on GitHub Pages. It only needs the contents of `web/`. The plots replay projected coordinates at every integration or optimization step. No training, GPU or Python installation is needed to view them.

## Rebuild the demo

Run these commands in `ambient_density_distillation/` with Python 3.11–3.13. The implementation uses CPU PyTorch. On a Mac, `VECLIB_MAXIMUM_THREADS=1` can help avoid nested parallelism.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments.py --workers 4
python export.py
python -m unittest -v
```

- `train.py --workers 4` trains just the networks. The experiment driver also does this automatically for missing models.
- `experiments.py --kind analytical ideal` runs only the oracle experiments. Use `--kind learned` for the learned models. A complete export requires all three.
- `export.py` encodes the cached projections for the browser. It checks that all inputs exist before updating the page data.
- `test_experiments.py` checks the projection, equations, cache keys and codec. Two regression tests use the sibling MSD implementation if present. The bundle check runs when the manifest exists.

### Cache and deployment

The environment and intermediate files are ignored by Git. Keep the browser files, including `web/data/`, in version control.

| Path | Contents |
| --- | --- |
| `.cache/models/` | EMA model weights and periodic resumable training checkpoints |
| `.cache/tracks/` | Float32 arrays of shape (steps + 1, particles, 2), including the initial state |
| `web/data/manifest.js` | Experiment settings, lookup from UI choices to unique tracks and content revisions |
| `web/data/*.js` | Compressed display copies, loaded on demand |

Rerun the same commands to resume. Training saves optimizer state, model, EMA and random state every 1,000 updates. Each completed trajectory is cached separately and written atomically. An interrupted trajectory restarts from its first frame. Keys include relevant source files, geometry, numerical settings, PyTorch version and, for learned runs, the weights. UI edits never invalidate the numerical cache. Different settings can coexist under `.cache/`.

Coordinates use signed 16-bit quantization in asinh space, frame differences and lossless DEFLATE compression. This keeps large excursions representable. The unquantized cache is the source for numerical work. The browser decodes tracks once and retains a bounded set of recent ones. The script wrappers support direct local opening without a server.

## Experiment design

The two references are [Mean-Shift Distillation, §§3–4 and Appendix B](https://arxiv.org/pdf/2502.15989) and [JiT, §3.3](https://arxiv.org/pdf/2511.13720). This is an extension on the class A fractal, not a reproduction of either paper's numerical tables.

- The data follow the original MSD class A mixture (248 components, geometry seed 2), adapted from NVIDIA's [EDM2 toy example](https://github.com/NVlabs/edm2). The browser and Python read the same branch geometry in `web/fractal.js`. Python draws fresh training points and the browser draws an independent ground-truth sample.
- Each ambient dimension (2, 8, 16, 64, 256, 512) has a fixed random orthonormal two-frame P. Clean points are embedded as x = P u. Noise is isotropic in the entire ambient space. The MLP only sees noisy ambient coordinates and time. The plots display Pᵀz. Projected agreement alone cannot establish that samples lie near the plane.
- With time t increasing from noise to data, z = a x + b ε. Flow matching uses a = t, b = 1 − t and v = x − ε. VP uses θ = (1 − t)π/2, a = cos θ, b = sin θ, v = a ε − b x. Its integration drift is −πv/2.
- Each of the 36 direct-prediction MLPs has five linear layers, width 256, ReLU and time features. All train with velocity squared error within their formulation. The x and ε residuals receive weights 1/b² and 1/a² respectively. Time is logit-normal, clipped to [0.01, 0.99]. Training uses Adam, batch 256, 6,000 updates, a learning-rate ramp then cosine decay and EMA. The fixed seed is 42. These are demo settings.
- The **analytical** denoiser evaluates the exact smoothed mixture score and converts it to the posterior mean. The **ideal** denoiser uses Gaussian weights over 10,000 fixed samples. The off-plane likelihood cancels in both posterior means. Converting either mean into the three prediction targets and back yields the same result. Their projected sampling dynamics are closed in the plane, so each oracle has one sampling track per formulation and solver, shared across D and prediction. The orthogonal component of the initial noise is independent, and the projected noise is paired across dimensions.
- **Sampling** uses 1,600 particles and 50 deterministic updates. Both solvers initialize with the same Gaussian noise at t = 0.01 to avoid division by zero for ε prediction. DDIM recombines predicted data and noise at the next time. Heun uses a predictor and corrector, with an Euler step at the clean endpoint.
- **Distillation** adapts [the original MSD estimators](../toy_density_distillation/probabilistic_distillation.py). Each network is queried in additive-noise coordinates y = x + σ ε by solving b/a = σ and feeding z = a y. Consequently the same oracle distillation track can be shared across both formulations. Coordinatewise Adam is rotation dependent, so oracle optimization runs separately in each D.
- All four methods optimize the same on-plane 24 × 24 grid over [−1, 1.5]² for 150 Adam steps at 0.08. SDS, VSD and MSD use four Monte Carlo draws per particle per update to bound demo compute. VSD uses an empirical denoiser over current particles. SDI uses deterministic 20-step inversion with an annealed terminal noise level. MSD uses 20 steps per draw, exponential kernel attraction without inversion and a bandwidth decaying from 0.316 to 0.03. The sampling reference uses the selected prediction type and 50 Heun steps. The slider synchronizes fractions of the two schedules.
- A single seed, the reduced Monte Carlo budget, and finite training limit the conclusions one can draw. The default viewport centers on the target for comparison. Use **Fit all points** to see outliers at a common scale across visible methods. This changes the scale as playback advances.

The full set of 648 algorithm selections resolves to 272 distinct trajectories. The grid reuses the Heun sampling data for the distillation baseline. Linked hover pairs the same initialization index across the three samplers or the four optimizers. Ground truth and the Heun reference in the optimization view have independent particle identities.

### Reading these runs

With the defaults here, MSD concentrates near the trunk even with the analytical denoiser. In a separate 6 × 6 check at D = 2, increasing the number of draws from 4 to 128 left this concentration essentially unchanged. To repeat this sensitivity check, run the following in the activated environment.

```sh
python - <<'PY'
import torch
from denoisers import Oracle
from distillation import Options, optimize
from models import projection

torch.set_num_threads(1)
p = projection(2)
oracle = Oracle("analytical", p, 42, 0)
for draws in (4, 128):
    result = optimize(oracle, p, "msd", Options(side=6, samples=draws))
    print(draws, result[-1].mean(0), result[-1].std(0, correction=0))
PY
```

The fixed Adam configuration, non-inverted sampler and bandwidth schedule are relevant when interpreting the results. The original paper's ideal-denoiser experiment used a different optimization schedule. At high D some learned ε predictions also lead to samples entirely outside the default view. Use the enlarged plot and its fit control to inspect them independently of the other methods.
