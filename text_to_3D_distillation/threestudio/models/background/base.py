from dataclasses import dataclass

from torch import Tensor

from threestudio.utils.base import BaseModule


class BaseBackground(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        pass

    cfg: Config

    def configure(self):
        pass

    def forward(self, dirs: Tensor) -> Tensor:
        raise NotImplementedError
