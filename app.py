import ctypes
import gc
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import pyvips
import torch
from flask import Flask, request
from werkzeug.exceptions import InternalServerError, RequestEntityTooLarge

from hydra import Hydra, load_model

SUBCATEGORY_DISPLAY_NAMES = {
    "accessory": "Accessories, Items, Clothing",
    "action": "Actions, Positions, State",
    "color": "Body Color",
    "body_feature": "Body Features",
    "effect": "Effects, Fluids",
    "fetish": "Fetishes, Specifics, Interactions",
    "demographic": "Genders, Demographics",
    "setting": "Locations, Backgrounds, Setting",
    "pose": "Poses, Scenarios, Situations",
    "style": "Style, Perspective",
    "text": "Text, Symbols, UI, Vocalization",
    "other": "Other",
}

DEFAULT_TOP_K = 200
MAX_TOP_K = 300
# Keep in sync with client_max_body_size in deploy/nginx-predict-local.conf and MAX_UPLOAD_BYTES in src/lib/api.ts.
MAX_UPLOAD_MB = 8
# Keep in sync with MAX_UPLOAD_PIXELS in src/lib/image-upload.ts.
DEFAULT_MAX_IMAGE_PIXELS = 1024 * 1024
# libvips loaders for the formats the frontend uploads; every other loader is blocked.
ALLOWED_LOADERS = ("VipsForeignLoadJpeg", "VipsForeignLoadPng", "VipsForeignLoadWebp", "VipsForeignLoadNsgif")
BLOCKED_TAGS = frozenset({"mature"})

logger = logging.getLogger(__name__)


def _parse_bool(value: str) -> bool:
    return value.strip().lower() == "true"


@dataclass(frozen=True)
class Config:
    model_path: str = "models/hydra-3.5.safetensors"
    max_seq_len: int = 1024
    int8_head: bool = False
    head_screen_tags: int = 0
    idle_unload_minutes: float = 0.0
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    omp_num_threads: int | None = None

    def __post_init__(self) -> None:
        if not 64 <= self.max_seq_len <= 2048:
            raise ValueError("MAX_SEQ_LEN must be between 64 and 2048")
        if self.head_screen_tags and self.head_screen_tags < MAX_TOP_K:
            raise ValueError(f"HEAD_SCREEN_TAGS must be 0 or at least {MAX_TOP_K}")
        if not math.isfinite(self.idle_unload_minutes) or self.idle_unload_minutes < 0:
            raise ValueError("IDLE_UNLOAD_MINUTES must be 0 or positive")
        if self.max_image_pixels < 0:
            raise ValueError("MAX_IMAGE_PIXELS must be 0 or positive")
        if self.omp_num_threads is not None and self.omp_num_threads < 0:
            raise ValueError("OMP_NUM_THREADS must be 0 or positive")

    @classmethod
    def from_env(cls) -> "Config":
        """Read each field from the upper-cased environment variable; unset or empty keeps the default."""
        parsers = {
            "model_path": str,
            "max_seq_len": int,
            "int8_head": _parse_bool,
            "head_screen_tags": int,
            "idle_unload_minutes": float,
            "max_image_pixels": int,
            "omp_num_threads": int,
        }
        return cls(
            **{name: parse(value) for name, parse in parsers.items() if (value := os.getenv(name.upper()))}
        )


def _trim_heap() -> None:
    """Return freed heap pages to the OS (glibc)."""
    ctypes.CDLL("libc.so.6").malloc_trim(0)


@cache
def _configure_pyvips() -> None:
    """Block all libvips loaders outside ALLOWED_LOADERS and disable decoded-image caching."""
    pyvips.operation_block_set("VipsForeignLoad", True)
    for loader in ALLOWED_LOADERS:
        pyvips.operation_block_set(loader, False)
    pyvips.cache_set_max(0)
    # pyvips forwards libvips' per-resize chatter at INFO.
    logging.getLogger("pyvips").setLevel(logging.WARNING)


def load_serving_model(config: Config) -> Hydra:
    model = load_model(config.model_path)
    model.image_config.max_seqlen = config.max_seq_len
    model.screen_tags = config.head_screen_tags

    if config.int8_head:
        # torch.ao dynamic quantization is deprecated; move to torchao if a future torch drops it.
        from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

        torch.backends.quantized.engine = "onednn"
        quantize_dynamic(
            model.attn_pool,
            {torch.nn.Linear: per_channel_dynamic_qconfig},
            dtype=torch.qint8,
            inplace=True,
        )
        logger.info("Quantized tag head to int8 (%s engine)", torch.backends.quantized.engine)

    _trim_heap()
    return model


class ModelManager:
    """Loads the model on first use and, with IDLE_UNLOAD_MINUTES, frees it again when idle."""

    def __init__(self, config: Config, loader: Callable[[Config], Hydra] = load_serving_model) -> None:
        self.config = config
        self._loader = loader
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._unloader_thread: threading.Thread | None = None
        self._model: Hydra | None = None
        self._blocked_indices: list[int] = []
        self._last_used = time.monotonic()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_ready(self) -> bool:
        return self._model is not None or (
            os.path.isfile(self.config.model_path) and os.access(self.config.model_path, os.R_OK)
        )

    def _ensure_loaded(self) -> Hydra:
        self._last_used = time.monotonic()
        if self._model is None:
            started = time.monotonic()
            self._model = self._loader(self.config)
            self._blocked_indices = [
                i for i, label in enumerate(self._model.labels) if label.label in BLOCKED_TAGS
            ]
            logger.info(
                "Loaded model %s (%d tags) in %.0fms",
                self._model.name,
                len(self._model.labels),
                (time.monotonic() - started) * 1000,
            )
        return self._model

    def unload_if_idle(self) -> bool:
        with self._lock:
            idle_seconds = time.monotonic() - self._last_used
            if self._model is None or idle_seconds < self.config.idle_unload_minutes * 60:
                return False
            self._model = None
            self._blocked_indices = []
            gc.collect()
            _trim_heap()
            logger.info("Unloaded model after %g idle minutes", self.config.idle_unload_minutes)
            return True

    def start_idle_unloader(self) -> None:
        if self._unloader_thread is not None and self._unloader_thread.is_alive():
            return
        self._stop_event.clear()
        # Check four times per idle period, at least once a minute.
        interval = min(60.0, self.config.idle_unload_minutes * 15.0)

        def _loop() -> None:
            while not self._stop_event.wait(interval):
                self.unload_if_idle()

        self._unloader_thread = threading.Thread(target=_loop, name="idle-unload", daemon=True)
        self._unloader_thread.start()

    def stop_idle_unloader(self) -> None:
        self._stop_event.set()
        if self._unloader_thread is not None:
            self._unloader_thread.join(timeout=5.0)
            self._unloader_thread = None

    def predict(self, image: pyvips.Image, top_k: int) -> list[dict]:
        with self._lock:
            model = self._ensure_loaded()
            with torch.inference_mode():
                probs = model.predict(image)
            labels = model.labels
            blocked_indices = self._blocked_indices

        if blocked_indices:
            probs = probs.clone()
            probs[blocked_indices] = -1.0
        k = min(top_k, len(probs) - len(blocked_indices))
        if k <= 0:
            return []

        values, indices = probs.topk(k)
        return [
            {
                "tag": labels[index].label,
                "prob": prob,
                "category": SUBCATEGORY_DISPLAY_NAMES.get(labels[index].subcategory) or labels[index].category.title(),
            }
            for prob, index in zip(values.tolist(), indices.tolist())
        ]


def _parse_top_k(raw: str | None) -> int:
    try:
        return max(1, min(MAX_TOP_K, int(raw)))
    except (TypeError, ValueError):
        return DEFAULT_TOP_K


def _error(message: str, status: int):
    return {"error": message}, status


def create_app(
    config: Config | None = None,
    *,
    model_loader: Callable[[Config], Hydra] = load_serving_model,
) -> Flask:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    cfg = config or Config.from_env()

    if cfg.omp_num_threads:
        # PyTorch caps OMP_NUM_THREADS at its physical-core count, so apply it explicitly.
        torch.set_num_threads(cfg.omp_num_threads)

    _configure_pyvips()

    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    manager = ModelManager(cfg, loader=model_loader)
    if cfg.idle_unload_minutes:
        manager.start_idle_unloader()
    flask_app.extensions["model_manager"] = manager

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        return _error(f"File too large. Maximum size is {MAX_UPLOAD_MB} MB.", 413)

    @flask_app.errorhandler(InternalServerError)
    def handle_internal_error(_err):
        return _error("Internal server error", 500)

    @flask_app.get("/health")
    def health():
        if not manager.is_ready:
            return {"status": "unhealthy", "model_loaded": False, "error": "Model file not found"}, 503
        return {"status": "healthy", "model_loaded": manager.is_loaded}

    @flask_app.post("/predict")
    def predict():
        file = request.files.get("image")
        if file is None:
            return _error("No image provided", 400)

        try:
            # Reads only the header; pixels are decoded during prediction.
            image = pyvips.Image.new_from_buffer(file.read(), "")
        except pyvips.Error:
            return _error("Unsupported or corrupted image. Upload a JPEG, PNG, WebP, or GIF.", 400)

        pixels = image.width * image.height
        if cfg.max_image_pixels and pixels > cfg.max_image_pixels:
            return _error(
                f"Image is {image.width}x{image.height} pixels; "
                f"resize it to at most {cfg.max_image_pixels:,} pixels before uploading.",
                413,
            )

        try:
            tags = manager.predict(image, _parse_top_k(request.form.get("top_k")))
        except pyvips.Error:
            return _error("Invalid or corrupted image file", 400)
        except ValueError as err:
            return _error(str(err), 413)
        return {"success": True, "tags": tags}

    return flask_app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
