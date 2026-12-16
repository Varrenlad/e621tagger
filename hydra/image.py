from collections.abc import Callable
from functools import cache

import numpy as np
import torch
from einops import rearrange
from pyvips import Image
from pyvips.enums import Intent, Kernel
from torch import Tensor

__all__ = ("Size", "open_srgb", "patchify")

# (height, width)
Size = tuple[int, int]


@cache
def _linear_resize_luts() -> tuple[Image, Image]:
    c8 = np.arange(256, dtype=np.float64)
    to_linear_arr = np.where(
        c8 <= 10,
        (c8 * 257.0) / 12.92,
        (((c8 + 14.025) / 269.025) ** 2.4) * 65535.0,
    )
    c16 = np.arange(65536, dtype=np.float64)
    to_srgb_arr = np.where(
        c16 <= 205,
        c16 * (12.92 / 257.0),
        ((c16 / 65535.0) ** (1.0 / 2.4) * 269.025) - 14.025,
    )
    return (
        Image.new_from_array(np.rint(to_linear_arr).astype(np.uint16)),
        Image.new_from_array(np.rint(to_srgb_arr).astype(np.uint8)),
    )


def open_srgb(
    img: Image,
    *,
    target_size: Callable[[Size], Size],
    background: int,
    kernel: Kernel,
    linear: bool,
) -> Tensor:
    """Convert to 8-bit sRGB, flatten alpha, resize to target_size(upright size) and return HWC pixels."""
    orientation = img.get("orientation") if img.get_typeof("orientation") else 1
    rotated = 5 <= orientation <= 8

    size: Size = (img.width, img.height) if rotated else (img.height, img.width)
    resize = target_size(size)
    if resize == size:
        resize = None
    else:
        size = resize
        if rotated:
            resize = (resize[1], resize[0])

    img = img.icc_transform(
        "srgb",
        embedded=True,
        intent=Intent.RELATIVE,
        black_point_compensation=True,
        depth=8,
    )

    if img.hasalpha():
        img = img.flatten(background=background)

    if resize is not None:
        luts = _linear_resize_luts() if linear else None
        if luts is not None:
            img = img.maplut(luts[0])
        img = img.resize(
            resize[1] / img.width,
            vscale=resize[0] / img.height,
            kernel=kernel,
            gap=3.0,
        )
        if luts is not None:
            img = img.maplut(luts[1])

    img = img.autorot()
    if (img.height, img.width) != size:
        raise RuntimeError(f"Expected resized image {size}, got {(img.height, img.width)}")
    return torch.from_numpy(np.asarray(img))


def patchify(img: Tensor, patch_size: int) -> Tensor:
    """Split HWC pixels into a (1, patches, patch_size * patch_size * C) sequence in row-major order."""
    return rearrange(img, "(h p1) (w p2) c -> 1 (h w) (p1 p2 c)", p1=patch_size, p2=patch_size)
