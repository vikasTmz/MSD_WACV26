<div align="center">

<h1>Mean-Shift Distillation for Diffusion Mode Seeking</h1>

<i>WACV 2026</i>

**[Vikas Thamizharasan]()<sup>1,2</sup>**, **[Nikitas Chatzis]()<sup>3</sup>**,
**[Iliyan Georgiev]()<sup>2</sup>**, **[Matthew Fisher]()<sup>2</sup>**,
**[Evangelos Kalogerakis]()<sup>4</sup>**, **[Difan Liu]()<sup>2</sup>**,
**[Nanxuan Zhao]()<sup>2</sup>**, **[Michal Lukáč]()<sup>2</sup>**

<sup>1</sup>University of Massachusetts Amherst <sup>2</sup>Adobe Research <sup>3</sup>NTUA <sup>4</sup>TU Crete


[![arXiv](https://img.shields.io/badge/arXiv-2604.11792-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2502.15989)
[![Project Page](https://img.shields.io/badge/Project_Page-vikastmz.github.io/MSD/-111111.svg)](https://vikastmz.github.io/MSD/)

</div>

---

## Experiments

- **[Toy density distillation](toy_density_distillation/)**: Fractal, spiral, and pinwheel experiments for Figures 1 and 3 and Tables 1–3. See the [README](toy_density_distillation/README.md) for installation and usage.
- **[Text-to-image distillation](text_to_image_distillation/)**: Image optimization with MSD and SDS guidance using Stable Diffusion 2.1. Includes prompt presets, experiment settings, and tests. See the [README](text_to_image_distillation/README.md) for installation and usage.
- **[Text-to-3D distillation](text_to_3D_distillation/)**: Radiance-field optimization from text prompts with MSD and Stable Diffusion 2.1, including checkpoint resume and turntable rendering. See the [README](text_to_3D_distillation/README.md) for installation and usage.

## Citation

```bibtex
@inproceedings{Thamizharasan_2026_WACV,
  author    = {Thamizharasan, Vikas and Chatzis, Nikitas and Georgiev, Iliyan and
               Fisher, Matthew and Kalogerakis, Evangelos and Liu, Difan and
               Zhao, Nanxuan and Luk{\'a}{\v{c}}, Michal},
  title     = {Mean-Shift Distillation for Diffusion Mode Seeking},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  month     = {March},
  year      = {2026},
  pages     = {6537--6546},
  url       = {https://arxiv.org/abs/2502.15989}
}
```
