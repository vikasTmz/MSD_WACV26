"""Dataclass configuration helpers."""

from omegaconf import DictConfig, ListConfig, OmegaConf


def config_to_primitive(config, resolve=True):
    if isinstance(config, (DictConfig, ListConfig)):
        return OmegaConf.to_container(config, resolve=resolve)
    return config


def parse_structured(schema, config=None):
    return OmegaConf.merge(OmegaConf.structured(schema), config or {})
