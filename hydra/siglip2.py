import torch
from einops import rearrange
from torch import Tensor
from torch.nn import Identity, LayerNorm, Linear, Module, ModuleList, Parameter
from torch.nn.functional import gelu, interpolate, scaled_dot_product_attention

__all__ = ("NaFlexVit",)


class NaFlexEmbeds(Module):
    def __init__(self) -> None:
        super().__init__()
        self.pos_embed = Parameter(torch.empty(1, 16, 16, 1152))
        self.proj = Linear(768, 1152)

    def _get_pos_embed(self, grid: tuple[int, int]) -> Tensor:
        if grid == (16, 16):
            return rearrange(self.pos_embed, "1 h w c -> (h w) c")
        pos_embed = rearrange(self.pos_embed, "1 h w c -> 1 c h w")
        pos_embed = interpolate(pos_embed, grid, mode="bilinear", antialias=True)
        return rearrange(pos_embed, "1 c h w -> (h w) c")

    def forward(self, patches: Tensor, grid: tuple[int, int]) -> Tensor:
        return self.proj(patches) + self._get_pos_embed(grid)


class NaFlexAttn(Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = Linear(1152, 3456)
        self.proj = Linear(1152, 1152)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = rearrange(self.qkv(x), "... s (n h e) -> n ... h s e", n=3, h=16).unbind(0)
        x = scaled_dot_product_attention(q, k, v)
        return self.proj(rearrange(x, "... h s e -> ... s (h e)"))


class NaFlexMlp(Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = Linear(1152, 4304)
        self.fc2 = Linear(4304, 1152)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(gelu(self.fc1(x), approximate="tanh"))


class NaFlexBlock(Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = NaFlexAttn()
        self.mlp = NaFlexMlp()
        self.norm1 = LayerNorm(1152)
        self.norm2 = LayerNorm(1152)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class NaFlexVit(Module):
    """SigLIP 2 so400m backbone for one unpadded image: every patch is valid, so no attention mask."""

    def __init__(self) -> None:
        super().__init__()
        self.embeds = NaFlexEmbeds()
        self.blocks = ModuleList(NaFlexBlock() for _ in range(27))
        self.norm = LayerNorm(1152)
        self.attn_pool: Module = Identity()
        self.head: Module = Identity()

    def forward_features(self, patches: Tensor, grid: tuple[int, int]) -> Tensor:
        x = self.embeds(patches, grid)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward_head(self, features: Tensor) -> Tensor:
        return self.head(self.attn_pool(features))

    def forward(self, patches: Tensor, grid: tuple[int, int]) -> Tensor:
        return self.forward_head(self.forward_features(patches, grid))
