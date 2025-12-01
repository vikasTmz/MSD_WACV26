"""Component registry for text-to-3D training."""

import importlib
import logging

_REGISTRY = {}
_MODULES = {
    "random-camera-datamodule": "data.uncond",
    "implicit-volume": "models.geometry.implicit_volume",
    "diffuse-with-point-light-material": "models.materials.diffuse_with_point_light_material",
    "neural-environment-map-background": "models.background.neural_environment_map_background",
    "nerf-volume-renderer": "models.renderers.nerf_volume_renderer",
    "stable-diffusion-prompt-processor": "models.prompt_processors.stable_diffusion_prompt_processor",
    "stable-diffusion-guidance-msg": "models.guidance.stable_diffusion_guidance_msg",
    "dreamfusionmsg-system": "systems.dreamfusionmsg",
}
_logger = logging.getLogger("msd3d")
(info, debug, warn) = (_logger.info, _logger.debug, _logger.warning)


def register(name):

    def decorator(cls):
        if name in _REGISTRY:
            raise ValueError(f"Component already registered: {name}")
        _REGISTRY[name] = cls
        return cls

    return decorator


def find(name):
    if name not in _REGISTRY:
        if name not in _MODULES:
            raise ValueError(f"Unknown component: {name}")
        importlib.import_module(f"threestudio.{_MODULES[name]}")
    return _REGISTRY[name]
