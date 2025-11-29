# Text-to-image distillation

## Install

Run these commands from this directory with Python 3.10+. They install the CUDA
12.4 build of PyTorch; choose another [build](https://pytorch.org/get-started/previous-versions/)
if needed for your driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Run

Run preset 2 on GPU 2 (`--prompt-id` is zero-based):

```bash
python image_fusion.py --prompt-id 2 --device cuda:2 --seed 0
```

Defaults: 400 updates at 512×512, MSD, Adam, learning rate 0.05, cosine scheduling,
and guidance scale 7.5. The learning rate becomes 0.01 at iteration 300.

Use a custom prompt and output directory:

```bash
python image_fusion.py --prompt "A watercolor painting of a sparrow" \
  --device cuda:2 --output-dir /data/vikas/msd_outputs/sparrow
```

```bash
# List presets or run all nine.
python image_fusion.py --list-prompts
python image_fusion.py --all-prompts --device cuda:2 --seed 0

# Preview settings from a JSON config; remove --dry-run to run.
python image_fusion.py --config configs/msd.json --prompt-id 2 --device cuda:2 --dry-run

# Show all options.
python image_fusion.py --help
```

Edit [configs/msd.json](configs/msd.json) to change settings. CLI arguments override
JSON values.

| Option | Usage |
| --- | --- |
| `--steps 400 --lr 0.05 --guidance-scale 7.5` | Set update count, learning rate, and guidance scale |
| `--gradient-samples 2` | Average two guidance estimates per image update |
| `--late-lr 0.01 --late-lr-start 300` | Set the final-stage learning rate; `--no-late-lr` disables it |
| `--init-image image.png` | Initialize from an image |
| `--representation latent` | Optimize latents instead of RGB pixels |
| `--method sds` | Run the SDS baseline |
| `--precision float16` | Use half precision for the UNet and text encoder |
| `--gif` | Save an animated progress preview |

The default model downloads automatically to the model cache. To use local
Diffusers weights, pass `--model /path/to/model --local-files-only`. To select a
Hub checkpoint, pass `--model OWNER/MODEL --revision COMMIT`.

## Outputs

Runs and cached weights are saved under
`/data/vikas/msd_outputs/text_to_image_distillation/`. Use `--output-root` to change
this parent directory, or `--output-dir` to select an exact new run directory.
The selected run directory must not already exist.

Open `final.png` for the result and `progress/` for intermediate images. Settings
are in `config.json`, per-step metrics in `metrics.csv`, and run status in
`summary.json`. `optimized.pt` contains the optimized tensor and completed step
count. With `--gif`, open `progress.gif` for the animation.

## Checks

```bash
TMPDIR=/data/vikas/msd_outputs python -B -m unittest discover -s tests -v
python image_fusion.py --prompt-id 2 --device cuda:2 --steps 2 \
  --full-denoising-start 0 --save-every 1
```
