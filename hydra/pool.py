import torch
from einops import rearrange
from torch import Tensor
from torch.nn import LayerNorm, Linear, Module, ModuleList, Parameter, RMSNorm
from torch.nn.functional import scaled_dot_product_attention

from .glu import SpGLU

__all__ = ("HydraPool",)


class _FeedForward(Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = LayerNorm(input_dim, elementwise_affine=False)
        self.proj_in = SpGLU(input_dim, hidden_dim)
        self.proj_out = Linear(hidden_dim, input_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj_out(self.proj_in(self.norm(x)))


class _MidBlock(Module):
    def __init__(self, attn_dim: int, head_dim: int, ff_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = Linear(attn_dim, attn_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=1e-5, elementwise_affine=False)
        self.o_proj = Linear(attn_dim, attn_dim, bias=False)
        self.ff = _FeedForward(attn_dim, ff_dim)

    def forward(self, x: Tensor, k: Tensor, v: Tensor) -> Tensor:
        q = self.q_norm(rearrange(self.q_proj(x), "... s (h e) -> ... h s e", e=self.head_dim))
        attn = scaled_dot_product_attention(q, k, v)
        x = x + self.o_proj(rearrange(attn, "... h s e -> ... s (h e)"))
        return x + self.ff(x)


class HydraPool(Module):
    """Attention pooling with one learned query token per tag."""

    def __init__(
        self,
        n_classes: int,
        attn_dim: int,
        head_dim: int,
        *,
        input_dim: int,
        ff_dim: int,
        mid_blocks: int,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q = Parameter(torch.empty(attn_dim // head_dim, n_classes, head_dim))
        self.kv = Linear(input_dim, attn_dim * 2, bias=False)
        self.qk_norm = RMSNorm(head_dim, eps=1e-5, elementwise_affine=False)
        self.ff = _FeedForward(attn_dim, ff_dim)
        self.mid_blocks = ModuleList(_MidBlock(attn_dim, head_dim, ff_dim) for _ in range(mid_blocks))

    def forward_first_block(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q = self.q.expand(*x.shape[:-2], -1, -1, -1)
        k, v = rearrange(self.kv(x), "... s (n h e) -> n ... h s e", n=2, e=self.head_dim).unbind(0)
        k = self.qk_norm(k)

        out = scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "... h s e -> ... s (h e)")
        return out + self.ff(out), k, v

    def forward_mid_blocks(self, x: Tensor, k: Tensor, v: Tensor) -> Tensor:
        for block in self.mid_blocks:
            x = block(x, k, v)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_mid_blocks(*self.forward_first_block(x))
