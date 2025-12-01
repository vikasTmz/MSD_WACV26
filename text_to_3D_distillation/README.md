# Text-to-3D distillation

## Install

Use Python 3.10+, an NVIDIA GPU, a CUDA toolkit containing `nvcc`, and a C++17
compiler. Run these commands from this directory. Set `CUDA_HOME` to your toolkit
installation and select a [PyTorch build](https://pytorch.org/get-started/previous-versions/)
compatible with your driver.

```bash
python -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r requirements-cuda.txt
```

## Train

```bash
python launch.py --prompt "A DSLR photo of a Tulip" --gpu 0
```

Defaults are in [configs/msg-sd.yaml](configs/msg-sd.yaml): 6,700 training steps,
512×512 renders, seed 316, and a 120-frame turntable after training.
`--gpu` selects an index among the GPUs visible to the process.

The YAML command is also supported:

```bash
python launch.py --config configs/msg-sd.yaml --train --gpu 0 \
  system.prompt_processor.prompt="A DSLR photo of a Tulip"
```

Change settings with named options or nested `KEY=VALUE` arguments. Named options
take precedence. Add `--dry-run` to print the resolved configuration.

```bash
python launch.py --prompt "A DSLR photo of a Tulip" --gpu 0 \
  --steps 6700 --resolution 256 --eval-resolution 512 \
  --output-dir /data/vikas/msd_outputs/tulip \
  system.optimizer.params.geometry.lr=0.01
python launch.py --help
```

Use `--validation-every N` and `--checkpoint-every N` to set save intervals,
`--test-views N` to set the turntable length, or `--no-test` to skip it.
Use `--precision 32-true` for full-precision training.

Model weights download automatically. Use `--cache-dir PATH` to select the cache,
`--model /path/to/diffusers-model --local-files-only` for local weights, or
`--model OWNER/MODEL --revision COMMIT` to select a Hub checkpoint.

## Resume and render

Checkpoint commands load the saved run's `config.yaml` unless `--config` is supplied.
`--steps` is the total number of training steps, including completed steps.

```bash
python launch.py --resume /path/to/run/checkpoints/last.ckpt --steps 9000 --gpu 0
python launch.py --test --checkpoint /path/to/run/checkpoints/last.ckpt --gpu 0
python launch.py --validate --checkpoint /path/to/run/checkpoints/last.ckpt --gpu 0
```

## Outputs

Runs and caches are saved under `/data/vikas/msd_outputs/text_to_3D_distillation/`.
Use `--output-root PATH` to change this parent directory or `--output-dir PATH` to
select an exact new run directory. The run directory must not already exist.

- `config.yaml`: resolved settings.
- `checkpoints/last.ckpt`: model, optimizer, and training state.
- `renders/validation/`: RGB, normal, opacity, and diffusion-target panels.
- `renders/turntable.mp4`: rendered turntable, with frames in `renders/turntable/`.
- `metrics/metrics.csv`, `tensorboard/`: losses and learning rates.
- `summary.json`: completion status and step count.

## Checks

```bash
TMPDIR=/data/vikas/msd_outputs python -B -m unittest discover -s tests -v
python launch.py --prompt "A DSLR photo of a Tulip" --gpu 0 \
  --steps 3 --resolution 32 --eval-resolution 64 --test-views 4 \
  --validation-every 2 --checkpoint-every 2 system.renderer.num_samples_per_ray=64
```
