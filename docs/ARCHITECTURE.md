# Architecture

The backend has two parts. `app.py` handles HTTP, configuration, and the model's lifecycle. `hydra/` is a minimal, inference-only implementation of the Hydra 3.5 model and its preprocessing. For the API contract and configuration table, see the [README](../README.md). For measurements, see `../../docs/hydra-cpu-performance.md` in the tagger-front checkout.

## Startup

`create_app(config=None, *, model_loader=load_serving_model)` is the gunicorn factory. Tests pass a `Config` and a fake loader. The factory:

1. Configures logging if not already configured, and builds `Config` from the environment. Validation errors stop the boot.
2. Calls `torch.set_num_threads(OMP_NUM_THREADS)` if that variable is set. The code comment explains why: PyTorch caps the environment variable at the number of physical cores.
3. Configures libvips once (`_configure_pyvips()`). Every `VipsForeignLoad` operation is blocked except the JPEG, PNG, WebP, and GIF (`Nsgif`) loaders in `ALLOWED_LOADERS`, and the operation cache is set to 0, so decoded images aren't kept between requests.
4. Sets `MAX_CONTENT_LENGTH` to 8 MiB (matching Nginx and the frontend).
5. Creates a `ModelManager`, stored in `app.extensions["model_manager"]`. If `IDLE_UNLOAD_MINUTES` is non-zero, it starts the stoppable idle-unload thread.

The model isn't loaded at this point.

## Request flow for `POST /predict`

Nginx handles rate limiting (`20r/m`) and `Origin` checks before forwarding to Flask.

1. **Body.** `request.files.get("image")` parses the multipart body. A body over 8 MiB raises `RequestEntityTooLarge` (413). The file is read into memory with `file.read()`.
2. **Header-only open.** `pyvips.Image.new_from_buffer(data, "")` sniffs the format and reads only the header. Pixels are decoded later, on demand. A blocked or unknown format, or an unreadable header, raises `pyvips.Error` (400). For animated files, libvips opens only the first page.
3. **Pixel limit.** If `MAX_IMAGE_PIXELS` is set (default 1,048,576), `width * height` from the header is compared against it (413), before any pixel is decoded.
4. **`ModelManager.predict`** takes the lock and runs these steps while holding it:
   - `_ensure_loaded()` updates `_last_used` and, if no model is in memory, calls the loader (lazy load) and records the indices of `BLOCKED_TAGS`. A loader exception propagates as a 500, and the next request tries again.
   - `model.predict(image)` runs under `torch.inference_mode()`. This is where libvips actually decodes. A decode failure here raises `pyvips.Error` (400); a `ValueError` from oversized dimensions returns 413.
5. **After the lock is released:** blocked tag indices are masked out before `probs.topk(...)`, so the response holds up to `top_k` non-blocked tags. Each label gets its display category, `SUBCATEGORY_DISPLAY_NAMES[label.subcategory]` or else `label.category.title()`.

The lock serialises load, inference, and unload. Under gunicorn's sync worker, one request runs at a time anyway. The lock matters for the idle-unload thread and for the threaded Flask dev server.

### Idle unload

`start_idle_unloader()` runs a daemon thread that sleeps `min(60, IDLE_UNLOAD_MINUTES * 15)` seconds, which is four checks per idle period and at least one a minute, and then calls `unload_if_idle()`. That method takes the same lock, so it never unloads in the middle of an inference. It drops the model only if `IDLE_UNLOAD_MINUTES` have passed since the last `_ensure_loaded()`. It then runs `gc.collect()` and glibc `malloc_trim(0)` so the freed memory goes back to the OS. The next request reloads the model.

## Model pipeline (`hydra/`)

### Loading (`hydra/model.py:120`, `app.py:100`)

`load_model(path)`:

- Opens the safetensors file with `safe_open(..., device="cpu")`. It keeps every tensor except `validation`, so that tensor is neither held in RAM nor pins the memory-mapped file.
- Requires `modelspec.architecture == "naflexvit_so400m_patch16_siglip+rr_hydra2"`.
- Builds `labels` from `classifier.labels`. That field has one row per tag, `label category [implied...]`. Only the first two fields are kept, so implied tags are ignored.
- Builds the model on the `meta` device, so no memory or time goes into random initial weights. The model is `Hydra()`: the backbone, a `HydraPool(n_labels, 2048, 64, input_dim=1152, ff_dim=5120, mid_blocks=1)`, and a `LinearHead(n_labels, 2048)`. The checkpoint tensors are attached with `load_state_dict(strict=True, assign=True)`.
- Converts with `.float()`. The checkpoint is stored in BF16, so this creates FP32 copies and drops the references into the mmap. The model is then set to eval mode with gradients off.
- Reads `ImageConfig(metadata)`. `classifier.background` (`black`/`grey`/`white` → 0/127/255, default black) sets the colour that alpha is flattened onto. `classifier.resize` (`lanczos` → LANCZOS3, or `mks2013-linear` → MKS2013 in linear light; default lanczos) sets the resize kernel. Any other value raises `ValueError`. Hydra 3.5 specifies `white` and `mks2013-linear`.

`load_serving_model(config)` wraps this. It sets `image_config.max_seqlen = MAX_SEQ_LEN` and `model.screen_tags = HEAD_SCREEN_TAGS`, optionally quantizes the head (see [int8 head](#int8-head)), and calls `malloc_trim`.

### Preprocessing (`hydra/image.py`, `hydra/model.py:70`)

`Hydra.predict(img)` calls `open_srgb` with the target size `get_image_size_for_seq(size, max_seqlen)`:

1. **Orientation.** It reads the EXIF `orientation`. For values 5–8 it swaps width and height, so the target size is computed for the upright image. The resize is applied before rotation with the dimensions swapped back, and `autorot()` runs last.
2. **Colour.** `icc_transform("srgb", embedded=True, intent=relative, black_point_compensation=True, depth=8)` converts the image to 8-bit sRGB, using the embedded profile if there is one. Greyscale, 16-bit greyscale, palette, and CMYK inputs all came out as 3-band uchar, plus alpha if the input had it.
3. **Alpha.** If alpha is present, the image is flattened onto `ImageConfig.background`.
4. **Resize, if the size changes.** With `mks2013-linear`, an 8→16-bit LUT maps sRGB to linear light, the image is resized with MKS2013 (`gap=3.0`), and a 16→8-bit LUT maps it back to sRGB. The two LUTs are built once and cached. Horizontal and vertical scales are set separately, so the result fills the patch grid exactly.
5. **Output.** An HWC `uint8` tensor, which must match the target size (`assert`).

`get_image_size_for_seq((h, w), max_seq_len)` (`hydra/model.py:85`) returns the largest size that is a multiple of 16 on each side, at most the image's whole-patch count per axis, and at most `max_seq_len` patches. If the image already fits, it is floored to whole patches. Otherwise a binary search on a common scale ratio finds the largest grid that fits. Each axis has at least one patch, so a side under 16 px is upscaled to 16. Some results:

| Input (h × w) | `max_seq_len` | Model input |
| --- | ---: | --- |
| 1024 × 1024 | 1024 | 512 × 512 |
| 1024 × 1024 | 512 | 352 × 352 |
| 1080 × 1920 | 1024 | 384 × 672 |
| 2000 × 1000 | 1024 | 704 × 352 |
| 10 × 10 | 1024 | 16 × 16 |

`patchify` rearranges the pixels into a `(1, h/16 * w/16, 768)` sequence in row-major order. The values are scaled to `[-1, 1]` with `x / 127.5 - 1`.

### Backbone (`hydra/siglip2.py`)

`NaFlexVit` is the SigLIP 2 so400m/16 encoder: a patch projection `Linear(768, 1152)`, then 27 pre-norm blocks (16-head SDPA self-attention, and an MLP of width 4304 with tanh-GELU), then a final LayerNorm. The learned position embedding is a 16×16 grid. It is used directly for a 16×16 patch grid and otherwise resized with bilinear, antialiased interpolation.

There is no attention mask and no padding. The server processes one image at a time, and its sequence is exactly its patch grid, so every token is valid. `../../docs/hydra-cpu-performance.md` records that removing the all-true mask didn't change speed. The motive is presumably simpler code, not speed (inferred).

### Tag head (`hydra/pool.py`, `hydra/head.py`, `hydra/glu.py`)

- `HydraPool` holds one learned query per tag: `q` has shape `(32 heads, n_labels, 64)`.
- **First block** (`forward_first_block`): image tokens are projected to K and V (`kv`, 1152 → 2×2048), and K is RMS-normalized. Tag queries cross-attend to the image tokens. A feed-forward layer with a residual follows: LayerNorm, then `SpGLU` (softplus-gated, value and gate in one fused weight), then a linear layer. The block returns the tag tokens plus K and V for reuse.
- **Mid-block** (`_MidBlock`, one of them): it projects the tag tokens to new queries and RMS-normalizes them, attends again to the same K and V, and adds output-projection and feed-forward residuals.
- **`LinearHead`**: `sigmoid(vecdot(tag_token, weight[tag]))`. Each tag token is scored only against its own weight row.

Tag tokens never attend to one another, and every operation after the cross-attention works per tag. That property makes screening exact in FP32.

### `HEAD_SCREEN_TAGS` screening (`hydra/model.py:56`)

When `screen_tags` is non-zero, `Hydra.forward_head`:

1. runs the first block on all tags,
2. scores every tag token against its head row (logits, without sigmoid),
3. keeps the top `screen_tags` tags and runs the mid-block on only those,
4. returns a vector with sigmoid scores for the kept tags and 0 everywhere else.

`test_app.py` checks that kept tags match the unscreened scores to within 1e-5 in FP32. With the int8 head, the activation scales depend on which tags are present, so kept scores can shift slightly (see the performance doc). `Config` requires the value to be either 0 or at least `MAX_TOP_K` (300), so a screened-out zero can never take a place in the top-k response.

### int8 head

With `INT8_HEAD=true`, `load_serving_model`:

1. sets `torch.backends.quantized.engine = "onednn"`,
2. runs `torch.ao.quantization.quantize_dynamic(model.attn_pool, {nn.Linear: per_channel_dynamic_qconfig}, dtype=qint8, inplace=True)`.

Because `SpGLU` stores its projection directly in an `nn.Linear` (with checkpoint `.proj_in.weight` keys remapped to `.proj_in.lin.weight` on load), dynamic quantization covers it without runtime module swapping. Only the `nn.Linear` layers inside `attn_pool` become int8: `kv`, the GLU and output projections, and the mid-block's Q and O projections. Attention, the norms, `LinearHead`, and the whole backbone stay FP32. The performance doc has the measurements behind this choice: whole-model int8 lost recall, and oneDNN was faster than x86/fbgemm. `torch.ao` dynamic quantization is deprecated.

### Labels and categories (`hydra/label.py`, `hydra/_subcat.py`)

`Label` stores `label`, `category`, and `subcategory`. Only `general` tags get a subcategory. The lookup tries `_SUBCATEGORY_MAP` first. `_subcat.py` is a generated map of about 6,300 general tags to one of 12 subcategory keys. If the tag isn't in the map, a tag with a colour prefix (`COLOR_PREFIXES`, minus `COLOR_EXCEPTIONS`) gets `color`. `app.py` maps the 12 keys to display names. A tag without a subcategory falls back to its title-cased e621 category.

## Design constraints

- **One worker.** Each gunicorn worker would load its own copy of the model. The rate limiter uses `memory://`, so each worker would also enforce its own 20/minute, which multiplies the effective limit. The model lock and the idle-unload thread are also per process. Use `--workers 1`, as the systemd unit and the Dockerfile do. Scale by running more threads (`OMP_NUM_THREADS`), not more processes.
- **CPU only.** Nothing selects a device. Tensors are created on CPU, the Dockerfile installs from the PyTorch CPU wheel index, and the frontend's install script pins `torch==2.15.0+cpu`. Process-wide settings (libvips blocklist and cache, `torch.set_num_threads`, the quantized engine) assume this app owns the process.
- **FP32 backbone from BF16 weights.** The checkpoint is BF16. The CPUs it was measured on have no BF16 matmul support (AVX2, no AVX-512 BF16 or AMX, per the performance doc), so the model is converted to FP32. This is FP32 inference over BF16-precision weights. The conversion also drops the references into the memory-mapped checkpoint.
- **No CORS.** The browser reaches `/predict` on the frontend's own origin through Nginx, so no CORS headers are needed, and none are sent (`test_disallowed_origin` checks this). A multipart POST is a CORS "simple request", which other sites could send without a preflight. The `Origin` allowlist exists to stop that: other sites may not spend this server's CPU (comment at `app.py:252`). Nginx keeps the `Origin` header for this reason.
- **Uploads aren't retained.** The upload is read into a byte string and decoded from memory. The app writes nothing to disk itself, and the libvips cache is off. Werkzeug's multipart parser buffers file parts larger than 500 KB in an anonymous `SpooledTemporaryFile`. Above that size, the part is written to an unnamed temporary file in the system temp directory, which is deleted when it is closed at the end of the request.
- **No `auto_meta`.** Hydra predicts only tag scores. The frontend uploads a resized copy, then adds resolution and aspect-ratio tags from the original file itself (`getImageDimensionTags` in `../../src/lib/image-metadata.ts`). Tags computed here would describe the wrong size. The frontend README states the behaviour. That this is the reason is inferred.
- **Format allowlist.** The comment at `app.py:39` says the allowed loaders match the formats the frontend uploads. Blocking every other libvips loader also keeps less-used decoders (TIFF, SVG, HEIF, PDF, and others) away from untrusted input. That second point is inferred, not stated in the code.
- **Blocked `mature` tag.** It is filtered from responses. The code gives no reason.
