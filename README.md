# Hydra tagger backend

A Flask API that tags one image at a time with the [Hydra 3.5](https://huggingface.co/RedRocket/Hydra) e621 tagger. It runs in a single process on the CPU.

Its only client is the [tagger-front](..) Preact app (`../src/lib/api.ts`, `../src/lib/image-upload.ts`). In production, the browser posts to `/predict` on the frontend's own origin, and Nginx forwards the request to this backend on loopback (`../deploy/nginx-predict-local.conf`). systemd runs it with one gunicorn worker (`../deploy/tagger-hydra.service`).

Relative links to `..` only work inside a tagger-front checkout, where this repository is the `backend` submodule.

- Install steps, recommended settings, and the measured trade-off of each setting: [Local Hydra on CPU](../README.md#local-hydra-on-cpu) and [Serving predictions from a local Hydra backend](../README.md#serving-predictions-from-a-local-hydra-backend) in the frontend README.
- Measurements: [Hydra 3.5 CPU performance](../docs/hydra-cpu-performance.md).
- Internals and design constraints: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Layout

| Path | Contents |
| --- | --- |
| `app.py` | Flask app factory `create_app()`, `Config`, `ModelManager`, and routes |
| `hydra/` | Model code: SigLIP 2 backbone, Hydra tag head, image preprocessing, labels |
| `hydra/_subcat.py` | Generated map from general tags to display subcategories. Don't edit it by hand. |
| `test_app.py` | Unit tests. They use a fake model, so they don't need the weights. |
| `Dockerfile`, `.dockerignore` | CPU container image |
| `pyproject.toml` | Python project metadata and dependencies |

## API

### `POST /predict`

The request is `multipart/form-data` with these fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `image` | yes | Image file. libvips detects the format from the content, so the filename and declared content type are ignored. Only JPEG, PNG, WebP, and GIF are decoded. Only the first frame of an animated image is tagged, because libvips opens only the first page by default. |
| `top_k` | no | Number of highest-scoring tags to return. The value is clamped to 1–300. A missing or non-integer value means 200. |

A successful request returns `200`:

```json
{
  "success": true,
  "tags": [
    {"tag": "safe", "prob": 0.9696, "category": "Meta"},
    {"tag": "not_furry", "prob": 0.9154, "category": "Style, Perspective"}
  ]
}
```

- `tags` is sorted by `prob`, highest first. `prob` is the sigmoid score in [0, 1].
- `category` is a display name. For a general tag that has a subcategory, it is one of the subcategory names in `SUBCATEGORY_DISPLAY_NAMES` (`app.py:21`), such as `Body Color`. For any other tag, it is the e621 category in title case: `General`, `Species`, `Character`, `Copyright`, `Lore`, or `Meta`.
- The tag `mature` is never returned. It is masked out before top-k selection, so a response holds `top_k` tags (up to the number of non-blocked labels).
- The response has no `auto_meta` field. The frontend computes resolution and aspect-ratio tags from the original file itself.

Every error has the body `{"error": "<message>"}`:

| Status | Message | Cause |
| --- | --- | --- |
| 400 | `No image provided` | The request has no `image` file field. |
| 400 | `Unsupported or corrupted image. Upload a JPEG, PNG, WebP, or GIF.` | libvips can't read the header, or the format isn't one of the four allowed loaders (TIFF, SVG, HEIF, and so on). |
| 400 | `Invalid or corrupted image file` | The header was read, but decoding the pixels failed. libvips decodes PNG, JPEG, and GIF leniently, so many truncated files of those types still decode partially and get tagged. |
| 413 | `File too large. Maximum size is 8 MB.` | The request body is over 8 MiB (`MAX_CONTENT_LENGTH`, matching Nginx's `client_max_body_size 8m`). |
| 413 | `Image is {W}x{H} pixels; resize it to at most {N} pixels before uploading.` | `MAX_IMAGE_PIXELS` is set and width × height exceeds it. `{N}` is formatted with thousands separators. |
| 500 | `Internal server error` | Any unhandled exception, including a failure to load the model (for example, a corrupted `MODEL_PATH`). |

Requests that don't reach a route, such as `404` for an unknown path or `405` for `GET /predict`, get Flask's default HTML error pages.

Rate limiting (20/minute) and the `Origin` allowlist check are enforced by Nginx (`../deploy/nginx-predict-local.conf`), not Flask.

### `GET /health`

```json
{"status": "healthy", "model_loaded": false}
```

Returns `200` when the model is loaded in memory or `MODEL_PATH` is a readable file on disk, and `503` (`{"status": "unhealthy", "model_loaded": false, "error": "Model file not found"}`) otherwise. `model_loaded` is `true` while the model is in memory, and `false` before the first prediction or after an idle unload.

## Configuration

`Config.from_env()` (`app.py:77`) reads each field from its upper-case environment variable. An unset or empty variable keeps the default. A value that doesn't parse (for example `MAX_SEQ_LEN=abc`) raises the `int()`/`float()` `ValueError`. A value that breaks a rule raises `ValueError` with the message shown. Both happen when the app is created, so gunicorn fails to boot.

| Variable | Default | Parsing and validation |
| --- | --- | --- |
| `MODEL_PATH` | `models/hydra-3.5.safetensors` (relative to the working directory) | String. Not checked until the model is first loaded. |
| `MAX_SEQ_LEN` | `1024` | Integer. Must be 64–2048 (`MAX_SEQ_LEN must be between 64 and 2048`). This is the maximum number of 16×16 patches, not pixels. |
| `INT8_HEAD` | `false` | True only if the trimmed value is `true` in any case. Any other value, including `1` and `yes`, means false. Quantizes the tag head to int8. |
| `HEAD_SCREEN_TAGS` | `0` (off) | Integer. Must be 0 or at least 300 (`HEAD_SCREEN_TAGS must be 0 or at least 300`). Values at or above the model's label count fall back to the full head. |
| `IDLE_UNLOAD_MINUTES` | `0` (off) | Finite float. Must not be negative (`IDLE_UNLOAD_MINUTES must be 0 or positive`). |
| `MAX_IMAGE_PIXELS` | `1048576` (1 MP) | Integer. Must not be negative (`MAX_IMAGE_PIXELS must be 0 or positive`). `0` disables the limit. |
| `OMP_NUM_THREADS` | unset | Integer. Must not be negative (`OMP_NUM_THREADS must be 0 or positive`). If non-zero, passed to `torch.set_num_threads`. |

Fixed values in `app.py` that aren't configurable: upload size 8 MiB, `top_k` default 200 and maximum 300, and the blocked tag `mature`.

The recommended values are `MAX_SEQ_LEN=1024 INT8_HEAD=true HEAD_SCREEN_TAGS=2000 MAX_IMAGE_PIXELS=1048576 IDLE_UNLOAD_MINUTES=30`. For what each one costs, see the [frontend README](../README.md#local-hydra-on-cpu). `Config` doesn't read `MKL_NUM_THREADS`. The frontend README suggests setting it together with `OMP_NUM_THREADS`.

## Running

Python 3.12 with the CPU build of PyTorch. The frontend README's [install script](../README.md#local-hydra-on-cpu) creates the venv and downloads and verifies the weights (pinned revision and SHA-256).

### gunicorn

`app:create_app()` is a factory. Run it with exactly one worker (see [why](docs/ARCHITECTURE.md#design-constraints)):

```sh
MODEL_PATH=/path/to/hydra-3.5.safetensors INT8_HEAD=true HEAD_SCREEN_TAGS=2000 \
    gunicorn --chdir /path/to/backend --bind 127.0.0.1:5000 --workers 1 --timeout 120 'app:create_app()'
```

The model loads on the first `/predict`, not at startup. The 120-second timeout covers a reload after an idle unload plus inference. `python app.py` starts Flask's development server on `127.0.0.1:5000` with the same configuration.

### Docker

The commands below follow from the Dockerfile but weren't run while this README was written. The build needs BuildKit (`RUN --mount=type=cache`), and the weights must be in the build context at `models/hydra-3.5.safetensors`. `models/` is git-ignored, so put the file there yourself.

```sh
mkdir -p models && cp /path/to/hydra-3.5.safetensors models/
docker build -t tagger-hydra .
docker run --rm -p 127.0.0.1:5000:5000 -e INT8_HEAD=true -e HEAD_SCREEN_TAGS=2000 tagger-hydra
```

The image is based on `python:3.12-slim` and installs dependencies from `pyproject.toml` with the PyTorch CPU wheel index as an extra index. The model is copied into the image, and the app runs as the unprivileged user `app`. gunicorn binds `0.0.0.0:5000` inside the container with one worker and a 120-second timeout. `HEALTHCHECK` polls `/health` every 30 seconds. The image sets no environment variables, so every default in the table above applies. Set `USE_PROXY=true` if a proxy sits in front of it.

## Tests

```sh
python -m unittest test_app
```

Run this from the `backend` directory with a venv that has `pyproject.toml` dependencies installed. The tests replace the model with a fake, so they need neither the weights nor much memory. They cover config validation and env parsing, the image preprocessing and grid size, lazy loading and `/health`, response shape and categories, `top_k` clamping, the format allowlist, the error statuses, the origin check, the rate limit, idle unload and reload, and the equivalence of screening and `LinearGLU` on a small random head.
