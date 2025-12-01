import gc
import math
import re
from typing import Any, Tuple

import tinycudann as tcnn
import torch

from threestudio.utils.config import config_to_primitive


def get_rank():
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def get_device():
    return torch.device("cuda", get_rank()) if torch.cuda.is_available() else torch.device("cpu")


def load_module_weights(
    path, module_name=None, ignore_modules=None, map_location=None
) -> Tuple[dict, int, int]:
    if module_name is not None and ignore_modules is not None:
        raise ValueError("module_name and ignore_modules cannot be both set")
    if map_location is None:
        map_location = get_device()
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = ckpt["state_dict"]
    state_dict_to_load = state_dict
    if ignore_modules is not None:
        state_dict_to_load = {}
        for k, v in state_dict.items():
            ignore = any([k.startswith(ignore_module + ".") for ignore_module in ignore_modules])
            if ignore:
                continue
            state_dict_to_load[k] = v
    if module_name is not None:
        state_dict_to_load = {}
        for k, v in state_dict.items():
            m = re.match(f"^{module_name}\\.(.*)$", k)
            if m is None:
                continue
            state_dict_to_load[m.group(1)] = v
    return (state_dict_to_load, ckpt["epoch"], ckpt["global_step"])


def C(value: Any, epoch: int, global_step: int, interpolation="linear") -> float:
    if isinstance(value, int) or isinstance(value, float):
        pass
    else:
        value = config_to_primitive(value)
        if not isinstance(value, list):
            raise TypeError("Scalar specification only supports list, got", type(value))
        if len(value) == 3:
            value = [0] + value
        if len(value) >= 6:
            select_i = 3
            for i in range(3, len(value) - 2, 2):
                if global_step >= value[i]:
                    select_i = i + 2
            if select_i != 3:
                (start_value, start_step) = (value[select_i - 3], value[select_i - 2])
            else:
                (start_step, start_value) = value[:2]
            (end_value, end_step) = (value[select_i - 1], value[select_i])
            value = [start_step, start_value, end_value, end_step]
        assert len(value) == 4
        (start_step, start_value, end_value, end_step) = value
        if isinstance(end_step, int):
            current_step = global_step
        elif isinstance(end_step, float):
            current_step = epoch
        t = max(min(1.0, (current_step - start_step) / (end_step - start_step)), 0.0)
        if interpolation == "linear":
            value = start_value + (end_value - start_value) * t
        elif interpolation == "exp":
            value = math.exp(math.log(start_value) * (1 - t) + math.log(end_value) * t)
        else:
            raise ValueError(
                f"Unknown interpolation method: {interpolation}, only support linear and exp"
            )
    return value


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    tcnn.free_temporary_memory()
