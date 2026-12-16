import io
import os
import tempfile
import unittest
from unittest import mock

import pyvips
import torch

import app as backend_app
from hydra.head import LinearHead
from hydra.image import open_srgb, patchify
from hydra.label import Label
from hydra.model import PATCH_SIZE, Hydra, get_image_size_for_seq
from hydra.pool import HydraPool


def _encode(suffix: str, width: int = 32, height: int = 32) -> bytes:
    return (pyvips.Image.black(width, height, bands=3) + [120, 60, 200]).cast("uchar").write_to_buffer(suffix)


class _FakeModel:
    name = "fake-hydra"

    def __init__(self, probs: list[float], labels: list[Label]) -> None:
        self.labels = labels
        self._probs = torch.tensor(probs)

    def predict(self, image: pyvips.Image) -> torch.Tensor:
        image.avg()  # decode, as the real model does
        return self._probs


class BackendTests(unittest.TestCase):
    def _dummy_model_path(self) -> str:
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.close()
        self.addCleanup(lambda: os.path.exists(tmp.name) and os.unlink(tmp.name))
        return tmp.name

    def _build_app(self, **cfg_overrides):
        labels = [
            Label("fox", "species"),
            Label("mature", "general"),
            Label("blue_fur", "general"),
            Label("explicit", "meta"),
            Label("digital_drawing", "meta"),
        ]
        probs = [0.92, 0.99, 0.75, 0.12, 0.05]
        load_calls = []

        def loader(_cfg):
            load_calls.append(1)
            return _FakeModel(probs, labels)

        cfg_overrides.setdefault("model_path", self._dummy_model_path())
        flask_app = backend_app.create_app(backend_app.Config(**cfg_overrides), model_loader=loader)
        self.addCleanup(flask_app.extensions["model_manager"].stop_idle_unloader)
        return flask_app, load_calls

    @staticmethod
    def _post(client, data: bytes, filename: str = "a.png", mime: str = "image/png", **kwargs):
        return client.post("/predict", data={"image": (io.BytesIO(data), filename, mime)}, **kwargs)

    def test_config_validation(self):
        for bad in (
            {"max_seq_len": 16},
            {"head_screen_tags": 100},
            {"idle_unload_minutes": -1},
            {"idle_unload_minutes": float("nan")},
            {"idle_unload_minutes": float("inf")},
            {"max_image_pixels": -5},
            {"omp_num_threads": -1},
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                backend_app.Config(**bad)

    def test_config_from_env(self):
        env = {
            "MAX_SEQ_LEN": "512",
            "INT8_HEAD": "TRUE",
            "OMP_NUM_THREADS": "",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = backend_app.Config.from_env()
        self.assertEqual(cfg.max_seq_len, 512)
        self.assertTrue(cfg.int8_head)
        self.assertIsNone(cfg.omp_num_threads)
        self.assertEqual(cfg.max_image_pixels, 1024 * 1024)
        self.assertEqual(cfg.model_path, backend_app.Config().model_path)

    def test_image_pipeline(self):
        img = pyvips.Image.new_from_buffer(_encode(".png", 40, 24), "")
        pixels = open_srgb(
            img,
            target_size=lambda size: get_image_size_for_seq(size, 1024),
            background=255,
            kernel=pyvips.enums.Kernel.MKS2013,
            linear=True,
        )
        self.assertEqual(tuple(pixels.shape), (16, 32, 3))
        self.assertEqual(tuple(patchify(pixels, PATCH_SIZE).shape), (1, 2, 16 * 16 * 3))
        self.assertEqual(get_image_size_for_seq((4000, 1000), 64), (256, 64))

    def test_health_and_lazy_load(self):
        flask_app, load_calls = self._build_app()
        client = flask_app.test_client()

        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json(), {"status": "healthy", "model_loaded": False})
        self.assertEqual(len(load_calls), 0)

        self.assertEqual(self._post(client, _encode(".png")).status_code, 200)
        self.assertEqual(len(load_calls), 1)
        self.assertTrue(client.get("/health").get_json()["model_loaded"])

    def test_health_unhealthy_when_model_file_missing(self):
        flask_app, _ = self._build_app(model_path="/nonexistent/hydra-3.5.safetensors")
        resp = flask_app.test_client().get("/health")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.get_json()["status"], "unhealthy")
        self.assertFalse(resp.get_json()["model_loaded"])

    def test_predict_probabilities_categories_and_blocked_tag(self):
        flask_app, _ = self._build_app()
        # Request top_k=3: "mature" (0.99) is masked before topk so we still get 3 tags.
        resp = flask_app.test_client().post(
            "/predict",
            data={"image": (io.BytesIO(_encode(".png")), "sample.png", "image/png"), "top_k": "3"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(set(body), {"success", "tags"})
        self.assertTrue(body["success"])

        tags = {t["tag"]: t for t in body["tags"]}
        self.assertNotIn("mature", tags)
        self.assertEqual(list(tags), ["fox", "blue_fur", "explicit"])
        self.assertAlmostEqual(tags["explicit"]["prob"], 0.12, places=4)
        self.assertEqual(tags["blue_fur"]["category"], "Body Color")
        self.assertEqual(tags["fox"]["category"], "Species")
        self.assertEqual(tags["explicit"]["category"], "Meta")

    def test_top_k_parsing(self):
        self.assertEqual(backend_app._parse_top_k(None), backend_app.DEFAULT_TOP_K)
        self.assertEqual(backend_app._parse_top_k("abc"), backend_app.DEFAULT_TOP_K)
        self.assertEqual(backend_app._parse_top_k("0"), 1)
        self.assertEqual(backend_app._parse_top_k("5000"), backend_app.MAX_TOP_K)

    def test_accepted_formats(self):
        flask_app, _ = self._build_app()
        client = flask_app.test_client()
        for suffix in (".png", ".jpg", ".webp", ".gif"):
            with self.subTest(suffix):
                # The filename and declared type don't matter; libvips sniffs the content.
                self.assertEqual(
                    self._post(client, _encode(suffix), "upload.bin", "application/octet-stream").status_code, 200
                )

    def test_validation_errors_and_max_pixels(self):
        flask_app, _ = self._build_app(max_image_pixels=500)
        client = flask_app.test_client()

        self.assertEqual(client.post("/predict").status_code, 400)
        self.assertEqual(self._post(client, b"hello", "note.txt", "text/plain").status_code, 400)
        self.assertEqual(self._post(client, b"not-a-png").status_code, 400)
        # Valid header, missing pixel data.
        self.assertEqual(self._post(client, _encode(".png", 16, 16)[:60]).status_code, 400)
        # Formats outside the allowlist, even when libvips could read them.
        self.assertEqual(self._post(client, _encode(".tif", 16, 16), "a.tif", "image/tiff").status_code, 400)
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>'
        self.assertEqual(self._post(client, svg, "a.svg", "image/svg+xml").status_code, 400)

        resp = self._post(client, _encode(".png", 32, 32))  # 1024 > 500 pixels
        self.assertEqual(resp.status_code, 413)
        self.assertIn("pixels", resp.get_json()["error"])

    def test_value_error_during_predict_returns_413(self):
        class _TooLargeModel(_FakeModel):
            def predict(self, image: pyvips.Image) -> torch.Tensor:
                raise ValueError("Image of size 999999x1 is too large.")

        flask_app = backend_app.create_app(
            backend_app.Config(model_path=self._dummy_model_path()),
            model_loader=lambda _cfg: _TooLargeModel([0.5], [Label("fox", "species")]),
        )
        resp = self._post(flask_app.test_client(), _encode(".png"))
        self.assertEqual(resp.status_code, 413)
        self.assertIn("too large", resp.get_json()["error"])

    def test_idle_unload_and_reload(self):
        now = [1000.0]
        with mock.patch("app.time.monotonic", side_effect=lambda: now[0]):
            flask_app, load_calls = self._build_app(idle_unload_minutes=1.0)
            client = flask_app.test_client()
            manager = flask_app.extensions["model_manager"]

            self._post(client, _encode(".png"))
            self.assertTrue(manager.is_loaded)
            self.assertFalse(manager.unload_if_idle())

            now[0] += 120.0
            self.assertTrue(manager.unload_if_idle())
            self.assertFalse(manager.is_loaded)

            self._post(client, _encode(".png"))
            self.assertTrue(manager.is_loaded)
            self.assertEqual(len(load_calls), 2)

            manager.stop_idle_unloader()
            self.assertIsNone(manager._unloader_thread)

    def test_hydra_pool_screening_and_int8_head(self):
        torch.manual_seed(0)
        n_classes, attn_dim, head_dim, input_dim, ff_dim = 16, 32, 8, 16, 48
        pool = HydraPool(n_classes, attn_dim, head_dim, input_dim=input_dim, ff_dim=ff_dim, mid_blocks=1)
        head = LinearHead(n_classes, attn_dim)
        for param in [*pool.parameters(), *head.parameters()]:
            torch.nn.init.normal_(param, std=0.2)

        with torch.device("meta"):
            model = Hydra(n_classes, attn_pool=pool, head=head)
        features = torch.randn(1, 5, input_dim)

        with torch.inference_mode():
            full_probs = model.forward_head(features)
            model.screen_tags = 6
            screened_probs = model.forward_head(features)
            # screen_tags >= n_classes should fall back cleanly to the full head.
            model.screen_tags = 100
            clamped_probs = model.forward_head(features)

        # Kept tags must match unscreened probabilities in FP32.
        kept = screened_probs[0] > 0
        self.assertEqual(int(kept.sum()), 6)
        self.assertTrue(torch.allclose(full_probs[0, kept], screened_probs[0, kept], atol=1e-5))
        self.assertTrue(torch.allclose(full_probs, clamped_probs, atol=1e-6))

        # Exercise load_serving_model's int8 quantization path on the small head.
        cfg = backend_app.Config(int8_head=True, head_screen_tags=300)
        with mock.patch("app.load_model", return_value=model):
            quantized = backend_app.load_serving_model(cfg)
        with torch.inference_mode():
            q_probs = quantized.forward_head(features)
        self.assertEqual(tuple(q_probs.shape), (1, n_classes))


if __name__ == "__main__":
    unittest.main()
