from torch import Tensor
from torch.nn import Linear, Module
from torch.nn.functional import softplus

__all__ = ("SpGLU",)


class SpGLU(Module):
    """Softplus-gated linear unit with the value and gate projections fused in one Linear."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.lin = Linear(in_features, out_features * 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x, gate = self.lin(x).chunk(2, dim=-1)
        return softplus(x) * gate
