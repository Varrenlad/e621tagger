import torch
from torch import Tensor
from torch.nn import Module, Parameter

__all__ = ("LinearHead",)


class LinearHead(Module):
    def __init__(self, n_classes: int, input_dim: int) -> None:
        super().__init__()
        self.weight = Parameter(torch.empty(n_classes, input_dim))

    def forward(self, x: Tensor) -> Tensor:
        return torch.linalg.vecdot(x, self.weight).sigmoid()
