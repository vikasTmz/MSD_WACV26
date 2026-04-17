# Visualizing score distillation in higher dimensions

Open [web/index.html](web/index.html) in a current browser. The page works offline and on static hosts, including a subdirectory on GitHub Pages. It only needs the contents of `web/`. The plots replay projected coordinates at every integration or optimization step. No training, GPU or Python installation is needed to view them.

Click or hover over an info icon or an underlined plot title for an explanation. Press Escape to close it. Edit the explanations in `web/help.js`. They use the current controls and the run settings in the exported manifest.

## References and citations

Edit [web/reference.bib](web/reference.bib) to add papers. The hosted page reads it directly and numbers references in file order. Cite a paper in `web/index.html` with `<a data-cite="msd"></a>`, replacing `msd` with the BibTeX key. The page fills in the number and links it to `#ref-msd`. Distillation plot headings use `createCitation(method.key)` with the keys `sds`, `vsd`, `sdi`, and `msd`.

Use UTF-8 text, literal field values and authors separated by `and`. The reader accepts braced or quoted text and numbers. It displays `shortbooktitle`, `booktitle` or `journal`, and links the title to `url` or `doi`. It does not expand TeX macros.

After editing the bibliography, run `python3 references.py` in this directory to update `web/data/references.js` for offline use. The normal `export.py` command also updates this copy. Include both files in version control.

## Rebuild the demo

Run these commands in `ambient_density_distillation/` with Python 3.11–3.13. The implementation uses CPU PyTorch. On a Mac, `VECLIB_MAXIMUM_THREADS=1` can help avoid nested parallelism.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments.py --workers 4
python landscapes.py --workers 4
python export.py
python -m unittest -v
```

- `train.py --workers 4` trains just the networks. The experiment driver also does this automatically for missing models.
- `experiments.py --kind analytical ideal` runs only the oracle experiments. Use `--kind learned` for the learned models. A complete export requires all three.
- `experiments.py --method msd` runs just MSD. Multiple methods can be combined, for example `--method sds vsd`.
- `landscapes.py` computes the four initial loss fields for every denoiser, formulation, prediction and dimension. The optional `--kind` and `--method` flags restrict the calculation.
- `export.py` encodes the cached projections for the browser. It checks that all inputs exist before updating the page data.
- `test_experiments.py` checks the projection, equations, cache keys and codec. Two regression tests use the sibling MSD implementation if present. The bundle check runs when the manifest exists.

### Cache and deployment

The environment and intermediate files are ignored by Git. Keep the browser files, including `web/data/`, in version control.

| Path | Contents |
| --- | --- |
| `.cache/models/` | EMA model weights and periodic resumable training checkpoints |
| `.cache/tracks/` | Float32 arrays of shape (steps + 1, particles, 2), including the initial state |
| `.cache/landscapes/` | Projected two-component gradients and reconstructed losses in individual NumPy archives |
| `web/data/landscapes.js` | Relative 16-bit loss grids, loaded when the overlay is first requested |
| `web/data/manifest.js` | Experiment settings, lookup from UI choices to unique tracks and content revisions |
| `web/data/*.js` | Compressed display copies, loaded on demand |

Rerun the same commands to resume. Training saves optimizer state, model, EMA and random state every 1,000 updates. Each completed trajectory is cached separately and written atomically. An interrupted trajectory restarts from its first frame. Keys include relevant source files, geometry, numerical settings, PyTorch version and, for learned runs, the weights. UI edits never invalidate the numerical cache. Different settings can coexist under `.cache/`.

Coordinates use signed 16-bit quantization in asinh space, frame differences and lossless DEFLATE compression. This keeps large excursions representable. The unquantized cache is the source for numerical work. The browser decodes tracks once and retains a bounded set of recent ones. The script wrappers support direct local opening without a server.

## Experiment design

The two references are [Mean-Shift Distillation, §§3–4 and Appendix B](https://arxiv.org/pdf/2502.15989) and [JiT, §3.3](https://arxiv.org/pdf/2511.13720). This is an extension on the class A fractal, not a reproduction of either paper's numerical tables.

- The data follow the original MSD class A mixture (248 components, geometry seed 2), adapted from NVIDIA's [EDM2 toy example](https://github.com/NVlabs/edm2). The browser and Python read the same branch geometry in `web/fractal.js`. Python draws fresh training points and the browser draws an independent ground-truth sample.
- Each ambient dimension (2, 8, 16, 64, 256, 512) has a fixed random orthonormal two-frame P. Clean points are embedded as x = P u. Noise is isotropic in the entire ambient space. The MLP only sees noisy ambient coordinates and time. The plots display Pᵀz. Projected agreement alone cannot establish that samples lie near the plane.
- With time t increasing from noise to data, z = a x + b ε. Flow matching uses a = t, b = 1 − t and v = x − ε. VP uses θ = (1 − t)π/2, a = cos θ, b = sin θ, v = a ε − b x. Its integration drift is −πv/2.
- Each of the 36 direct-prediction MLPs has five linear layers, width 256, ReLU and time features. All train with velocity squared error within their formulation. The x and ε residuals receive weights 1/b² and 1/a² respectively. Training uses Adam, batch 256, 6,000 updates, a learning-rate ramp then cosine decay and EMA. The fixed seed is 42. These are demo settings.
- Every training batch splits evenly between two logit-normal time distributions. The broad group uses logit mean 0.5 and standard deviation 1.0. The low-noise group uses mean 2.8 and standard deviation 0.75. Both apply the sigmoid and clip time to [0.01, 0.99]. About 42% of draws have t > 0.9, compared with 1.4% under the original standard-normal logits. This gives the network more examples where the thin branches are visible. All prediction types and dimensions share this training distribution. The 50-step sampling grid is unchanged.
- The **analytical** denoiser evaluates the exact smoothed mixture score and converts it to the posterior mean. The **ideal** denoiser uses Gaussian weights over 10,000 fixed samples. The off-plane likelihood cancels in both posterior means. Converting either mean into the three prediction targets and back yields the same result. Their projected sampling dynamics are closed in the plane, so each oracle has one sampling track per formulation and solver, shared across D and prediction. The orthogonal component of the initial noise is independent, and the projected noise is paired across dimensions.
- **Sampling** uses 1,600 particles and 50 deterministic updates. Both solvers initialize with the same Gaussian noise at t = 0.01 to avoid division by zero for ε prediction. DDIM recombines predicted data and noise at the next time. Heun uses a predictor and corrector, with an Euler step at the clean endpoint.
- **Distillation** adapts [the original MSD estimators](../toy_density_distillation/probabilistic_distillation.py). Each network is queried in additive-noise coordinates y = x + σ ε by solving b/a = σ and feeding z = a y. Consequently the same oracle distillation track can be shared across both formulations. Coordinatewise Adam is rotation dependent, so oracle optimization runs separately in each D.
- All four methods optimize the same on-plane 24 × 24 grid over [−1, 1.5]² for 150 Adam steps at 0.08. Each update uses 64 Monte Carlo draws per particle for SDS, 16 for VSD and 8 for MSD. These are method-specific budgets, so the comparison does not hold compute cost constant. VSD uses an empirical denoiser over current particles. SDI uses deterministic 20-step inversion with an annealed terminal noise level. MSD uses 40 inner steps per draw from σ = 0.95 to 0.002, exponential kernel attraction without inversion and a bandwidth decaying linearly from 0.11 to 0.03. When every draw for each particle has become identical in float32, the remaining deterministic inner steps run on one copy per particle. The sampling reference uses the selected prediction type and 50 Heun steps. The slider synchronizes fractions of the two schedules.
- A single seed, the reduced Monte Carlo budget, and finite training limit the conclusions one can draw. The default viewport centers on the target for comparison. Use **Fit all points** to see outliers at a common scale across visible methods. This changes the scale as playback advances.

The full set of 648 algorithm selections resolves to 272 distinct trajectories. The grid reuses the Heun sampling data for the distillation baseline. Linked hover pairs the same initialization index across the three samplers or the four optimizers. Ground truth and the Heun reference in the optimization view have independent particle identities.

### Loss landscape

Enable **Loss landscape** under Distillation or in an enlarged optimizer plot. Darker blue indicates lower relative loss within one plot. Ground truth and Heun have no optimization field. The overlay stays fixed at the initial state while the particles move. VSD depends on the particle distribution, and the SDI and MSD schedules change over time.

Following [the original Figure 1 reconstruction](../toy_density_distillation/toy_plots.py), the demo evaluates the initial gradients on an 80 × 80 grid spanning [−1, 1.5]². Each query is embedded in the selected ambient space. The gradient before Adam is projected back to the plane. VSD uses the same 576 initial particles for every query. We fit a scalar loss whose edge differences best match those gradients in least squares, using a cosine transform to solve the grid equations. This also handles vector fields that have no exact scalar potential. The displayed loss is the negative of the original ascent potential up to an additive constant.

Each panel uses its own loss range. The default bands cover the lowest 18% of that range, spaced more closely near the minimum. A panel whose minimum lies outside the usual viewport uses the full range. The display grids are quantized separately from the cached floating-point values.

### MSD noise schedule

The demo uses the same MSD schedule for every model and dimension. With 40 equal steps the final denoiser query is at σ = 0.0257 before the update to 0.002. The previous 20-step schedule ended at 0.05 with its last query at 0.095. SDS, VSD and SDI retain their original lower noise bound of 0.05.

At D = 2 the share of Gaussian centers within 0.05 of a final particle increased from 37.5% to 80.2% for the ideal denoiser and from 38.3% to 79.0% for the analytical score. The selection favors branch coverage. Both runs had higher Gaussian-kernel MMD² (γ = 1) against the exact mixture, so their relative sample frequencies still differ from the target.

### Monte Carlo and bandwidth study

The original sensitivity study below retains the 20-step MSD sampler and σ minimum of 0.05 for reproducibility. The first command checks 30 linear or fixed bandwidth schedules on an 8 × 8 grid. The second uses the full 24 × 24 grid, pairs the former and current draw counts and bandwidths, and checks four nearby schedules. Both use D = 2, the learned VP ε-predictor and the analytical score. They reuse the same cache as the demo and leave `web/` untouched.

```sh
python bandwidth_study.py
python bandwidth_study.py --paired
```

The table reports the horizontal standard deviation of final particles (`x-SD`) and three geometric checks. `near` is the share of endpoints within 0.05 of any of the 248 Gaussian centers. `sides` counts the share of all endpoints that are also more than 0.10 horizontally from the trunk axis. `cover` is the share of Gaussian centers within 0.05 of an endpoint. `drift` measures mean endpoint displacement over the last ten steps. These diagnostic thresholds are specific to the scale of this fractal.

| Learned VP ε, D = 2 | Draws | Bandwidth | Horizontal SD | Near | Sides | Cover |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| SDS | 4 | — | 0.0594 | 81.6% | 7.8% | 12.5% |
| SDS | 64 | — | 0.0207 | 96.7% | 0.0% | 4.4% |
| MSD | 4 | 0.316 → 0.03 | 0.0033 | 100% | 0.0% | 2.8% |
| MSD | 8 | 0.316 → 0.03 | 0.0033 | 100% | 0.0% | 2.8% |
| MSD | 8 | 0.11 → 0.03 | 0.1108 | 95.7% | 22.9% | 32.7% |

The higher SDS budget tightened the cluster near the first fork. MSD changed little with more draws at either bandwidth. The selected bandwidth balances branch coverage and proximity to the tree in the paired D = 2 runs. Starting at 0.10 instead of 0.11 increased learned-model coverage to 34.7% but reduced proximity to 91.8%. With the analytical score, the selected schedule raised coverage from 6.5% to 38.3%. Many outer tips remain empty.

MSD contracts each inner proposal toward the current particle by a factor exp(−Δσ / λ²). The step size Δσ is 0.045 in this study and 0.0237 in the current demo. Both schedules can yield zero updates at float32 precision near λ = 0.03. A stationary endpoint alone does not establish convergence to a mode. The schedule was selected at D = 2 and applied unchanged at larger dimensions. The ideal denoiser uses the same Adam optimizer as the other models here. At high D some learned predictions can leave the default view. Use **Fit all points** to inspect them.
