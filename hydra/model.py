from math import ceil

import torch
from pyvips import Image
from pyvips.enums import Kernel
from safetensors import safe_open
from torch import Tensor

from .head import LinearHead
from .image import Size, open_srgb, patchify
from .label import Label
from .pool import HydraPool
from .siglip2 import NaFlexVit

__all__ = ("Hydra", "ImageConfig", "get_image_size_for_seq", "load_model")

SUPPORTED_ARCH = "naflexvit_so400m_patch16_siglip+rr_hydra2"
PATCH_SIZE = 16


class ImageConfig:
    """Preprocessing settings from the checkpoint's metadata."""

    def __init__(self, metadata: dict[str, str]) -> None:
        match metadata.get("classifier.background", "black"):
            case "black":
                self.background = 0
            case "grey":
                self.background = 127
            case "white":
                self.background = 255
            case _:
                raise ValueError("Unrecognized classifier.background metadata.")

        match metadata.get("classifier.resize", "lanczos"):
            case "lanczos":
                self.resize_kernel = Kernel.LANCZOS3
                self.resize_linear = False
            case "mks2013-linear":
                self.resize_kernel = Kernel.MKS2013
                self.resize_linear = True
            case _:
                raise ValueError("Unrecognized classifier.resize metadata.")

        self.max_seqlen = 1024


class Hydra(NaFlexVit):
    def __init__(
        self,
        n_classes: int,
        *,
        name: str = "",
        labels: list[Label] | None = None,
        image_config: ImageConfig | None = None,
        attn_pool: HydraPool | None = None,
        head: LinearHead | None = None,
    ) -> None:
        super().__init__()
        self.attn_pool: HydraPool = attn_pool or HydraPool(
            n_classes, 2048, 64, input_dim=1152, ff_dim=5120, mid_blocks=1
        )
        self.head: LinearHead = head or LinearHead(n_classes, 2048)
        self.name = name
        self.labels: list[Label] = labels or []
        self.image_config = image_config or ImageConfig({})
        self.screen_tags = 0

    def forward_head(self, features: Tensor) -> Tensor:
        if not self.screen_tags or self.screen_tags >= self.head.weight.shape[0]:
            return self.head(self.attn_pool(features))

        # Tag tokens never attend to each other, so running the mid-blocks on only the
        # top screen_tags after the first block preserves their scores (within ~0.01 in int8).
        x, k, v = self.attn_pool.forward_first_block(features)
        head_weight = self.head.weight
        keep = torch.linalg.vecdot(x, head_weight)[0].topk(self.screen_tags).indices
        x = self.attn_pool.forward_mid_blocks(x[:, keep], k, v)
        out = torch.zeros(x.shape[0], head_weight.shape[0])
        out[:, keep] = torch.linalg.vecdot(x, head_weight[keep]).sigmoid()
        return out

    def predict(self, img: Image) -> Tensor:
        """Return each label's probability for one image."""
        config = self.image_config
        pixels = open_srgb(
            img,
            target_size=lambda size: get_image_size_for_seq(size, config.max_seqlen),
            background=config.background,
            kernel=config.resize_kernel,
            linear=config.resize_linear,
        )
        grid = (pixels.shape[0] // PATCH_SIZE, pixels.shape[1] // PATCH_SIZE)
        patches = patchify(pixels, PATCH_SIZE).float() / 127.5 - 1.0
        return self.forward(patches, grid)[0]


def get_image_size_for_seq(image_size: Size, max_seq_len: int, eps: float = 1e-5) -> Size:
    """Largest patch-aligned size, no bigger than the image, whose patch count fits max_seq_len."""
    h, w = image_size
    max_py = max(h // PATCH_SIZE, 1)
    max_px = max(w // PATCH_SIZE, 1)

    if (max_py * max_px) <= max_seq_len:
        return max_py * PATCH_SIZE, max_px * PATCH_SIZE

    def patchify_size(ratio: float) -> Size:
        return (
            min(ceil((h * ratio) / PATCH_SIZE), max_py),
            min(ceil((w * ratio) / PATCH_SIZE), max_px),
        )

    py, px = patchify_size(eps)
    if (py * px) > max_seq_len:
        raise ValueError(f"Image of size {w}x{h} is too large.")

    ratio, max_ratio = eps, 1.0
    while (max_ratio - ratio) >= eps:
        mid = (ratio + max_ratio) / 2.0
        mpy, mpx = patchify_size(mid)
        seq_len = mpy * mpx
        if seq_len > max_seq_len:
            max_ratio = mid
            continue
        ratio = mid
        py, px = mpy, mpx
        if seq_len == max_seq_len:
            break

    return py * PATCH_SIZE, px * PATCH_SIZE


def load_model(path: str) -> Hydra:
    """Load a Hydra checkpoint in FP32 for CPU inference."""
    state_dict: dict[str, Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        for key in file.keys():
            # Skip validation tensor so we neither keep it in RAM nor pin the mmap'd file.
            if key == "validation":
                continue
            mapped_key = f"{key[:-7]}.lin.weight" if key.endswith(".proj_in.weight") else key
            state_dict[mapped_key] = file.get_tensor(key)

    arch = metadata["modelspec.architecture"]
    if arch != SUPPORTED_ARCH:
        raise ValueError(f"Unrecognized model architecture: {arch}")

    # Each row is "label category [implied tags...]".
    labels = [Label(*row.split(" ")[:2]) for row in metadata["classifier.labels"].split("\n")]
    image_config = ImageConfig(metadata)

    # Build on the meta device so no memory or time goes into random weights the checkpoint replaces.
    with torch.device("meta"):
        model = Hydra(
            len(labels),
            name=metadata["modelspec.title"],
            labels=labels,
            image_config=image_config,
        )
    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict

    # The checkpoint is BF16; FP32 copies also drop the references into the memory-mapped file.
    return model.float().eval().requires_grad_(False)
