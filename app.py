import os
import tempfile
import logging
import time
import gc
import threading
import re
from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template, send_from_directory, make_response, g
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import torch
from PIL import Image
from ua_parser import parse

from hydra.model import load_model as hydra_load_model
from hydra import image as hydra_image

TAG_CATEGORIES = {
    "general": "General",
    "artist": "Artist",
    "contributor": "Contributor",
    "copyright": "Copyright",
    "character": "Character",
    "species": "Species",
    "invalid": "Invalid",
    "meta": "Meta",
    "lore": "Lore",
}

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


APP_VERSION = os.getenv('APP_VERSION', 'test')
LOG_LEVEL = logging.DEBUG if APP_VERSION.startswith('test-') else logging.INFO
logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("pyvips").setLevel(logging.WARNING)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024

if os.getenv('USE_PROXY', 'false').lower() == 'true':
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["500 per hour"],
    storage_uri="memory://",
)

MODEL_PATH = os.getenv('MODEL_PATH', 'models/hydra-3.5.safetensors')
DEVICE = os.getenv('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
MAX_SEQ_LEN = int(os.getenv('MAX_SEQ_LEN', '1024'))
if not 64 <= MAX_SEQ_LEN <= 2048:
    raise ValueError('MAX_SEQ_LEN must be between 64 and 2048')
INT8_HEAD = os.getenv('INT8_HEAD', 'false').lower() == 'true'
if INT8_HEAD and DEVICE != 'cpu':
    raise ValueError('INT8_HEAD requires DEVICE=cpu')
# PyTorch caps OMP_NUM_THREADS at its physical-core estimate (14 under WSL on a 28-thread CPU).
if os.getenv('OMP_NUM_THREADS'):
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
PATCH_SIZE = 16
DEFAULT_TOP_K = 200
ALLOWED_TOP_K = {50, 75, 100, 150, 200, 300}
HEAD_SCREEN_TAGS = int(os.getenv('HEAD_SCREEN_TAGS', '0'))
if HEAD_SCREEN_TAGS and HEAD_SCREEN_TAGS < max(ALLOWED_TOP_K):
    raise ValueError(f'HEAD_SCREEN_TAGS must be 0 or at least {max(ALLOWED_TOP_K)}')
# Unload the model after this many minutes without a /predict request; it reloads on the next one. 0 keeps it loaded.
IDLE_UNLOAD_MINUTES = float(os.getenv('IDLE_UNLOAD_MINUTES', '0'))
if IDLE_UNLOAD_MINUTES < 0:
    raise ValueError('IDLE_UNLOAD_MINUTES must be 0 or positive')
# Reject uploads larger than this many pixels before decoding them. 0 disables the check.
MAX_IMAGE_PIXELS = int(os.getenv('MAX_IMAGE_PIXELS', '0'))
if MAX_IMAGE_PIXELS < 0:
    raise ValueError('MAX_IMAGE_PIXELS must be 0 or positive')

SAVE_UPLOADS = os.getenv('SAVE_UPLOADS', 'false').lower() == 'true'
UPLOAD_DIR = os.getenv('UPLOAD_DIR', '/app/uploads')
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff'}
ALLOWED_MIME_TYPES = {'image/jpeg', 'image/png', 'image/gif', 'image/webp', 'image/bmp', 'image/tiff'}

BLOCKED_TAGS = {'mature'}

def secure_log(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ')
    s = re.sub(r'[\x00-\x1f\x7f\u0080-\u009f\u200b\u202e\u2066-\u2069]', '', s)
    return s.strip()

def status_emoji(status_code):
    if 200 <= status_code < 300:
        return "🟢"
    elif 300 <= status_code < 400:
        return "🟡"
    else:
        return "🔴"

def get_country_flag(accept_lang):
    if not accept_lang:
        return ""
    first_lang = accept_lang.split(',')[0].strip()
    if '-' in first_lang:
        country_code = first_lang.split('-')[1].upper()
        if len(country_code) == 2 and country_code.isalpha():
            return chr(ord(country_code[0]) - ord('A') + 0x1F1E6) + chr(ord(country_code[1]) - ord('A') + 0x1F1E6)
    return ""

def get_ip_identifier(ip: str | None) -> str:
    colors = ['⬛️', '🟫', '🟪', '🟦', '🟩', '⬜', '🟨', '🟧', '🟥']
    if not ip:
        return ""
    ip = secure_log(ip)
    try:
        octets = [int(b) for b in ip.split('.')]
        h = sum(octets) + octets[-1]
        return f"{colors[h % len(colors)]} {ip}"
    except Exception:
        return f"⬜ {ip}"

def parse_user_agent(ua_str):
    try:
        parsed = parse(ua_str)
        ua = parsed.user_agent
        os_info = parsed.os
        device = parsed.device

        device_family = device.family.lower() if device and device.family else ''

        if device_family in ('spider', 'bot', 'crawler'):
            device_type = 'bot'
        elif device_family == 'smartphone':
            device_type = 'mobile'
        elif device_family == 'tablet':
            device_type = 'tablet'
        elif 'mobile' in ua_str.lower():
            device_type = 'mobile'
        elif device_family and device_family != 'other':
            device_type = 'desktop'
        else:
            device_type = 'desktop'

        parts = []
        if ua and ua.family and ua.family != 'Other':
            ua_str_short = ua.family
            if ua.major:
                ua_str_short += f"/{ua.major}"
            parts.append(ua_str_short)
        if os_info and os_info.family and os_info.family != 'Other':
            os_str = os_info.family
            if os_info.major:
                os_str += f"/{os_info.major}"
            parts.append(os_str)

        if parts:
            short = ' '.join(parts)
        else:
            short = ua_str[:80]
            if len(ua_str) > 80:
                short += '…'
        return device_type, short
    except Exception:
        return 'desktop', ua_str[:80] + ('…' if len(ua_str) > 80 else '')

@app.before_request
def log_request_start():
    g.start_time = time.time()

@app.after_request
def log_request_end(response):
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['Permissions-Policy'] = 'geolocation=(), microphone=(), camera=()'
    response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data: blob:; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' https://e621.net; object-src 'none'; base-uri 'self';"
    
    origin = request.headers.get('Origin', '')
    if origin == 'https://tagger.vareniye.dev':
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Access-Control-Allow-Methods'] = 'POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        response.headers['Access-Control-Max-Age'] = '3600'

    if hasattr(g, 'start_time'):
        duration = (time.time() - g.start_time) * 1000
        status = response.status_code
        method = secure_log(request.method)
        path = secure_log(request.path)
        emoji_status = status_emoji(status)
        ip = secure_log(request.remote_addr)
        ip_id = get_ip_identifier(ip)

        if path == '/':
            raw_ua = secure_log(request.headers.get('User-Agent', 'Unknown'))
            accept_lang = secure_log(request.headers.get('Accept-Language', ''))
            referer = secure_log(request.headers.get('Referer', ''))
            if 'service-worker.js' in referer:
                return response
            flag = get_country_flag(accept_lang)
            flag_part = f" {flag}" if flag else ""
            device_type, ua_short = parse_user_agent(raw_ua)
            device_emoji = {
                'desktop': '💻',
                'mobile': '📱',
                'tablet': '📱',
                'bot': '🤖',
                'other': '❓'
            }.get(device_type, '❓')
            logger.info(
                "👤 %s %s %s %s %s %s %d %s %.1fms",
                ip_id, method, path, flag_part, device_emoji, ua_short,
                status, emoji_status, duration
            )
            return response

        if path == '/health' and status == 200:
            if LOG_LEVEL == logging.DEBUG:
                logger.debug("🔄 %s %s %s %d %s %.1fms", ip_id, method, path, status, emoji_status, duration)
        elif path == '/predict':
            logger.info("📤 %s %s %s %d %s %.1fms", ip_id, method, path, status, emoji_status, duration)
        elif LOG_LEVEL == logging.DEBUG:
            logger.debug("📄 %s %s %s %d %s %.1fms", ip_id, method, path, status, emoji_status, duration)
        elif status >= 400:
            logger.warning("⚠️ %s %s %s %d %s %.1fms", ip_id, method, path, status, emoji_status, duration)

    return response

if SAVE_UPLOADS:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    logger.info("📁 Upload saving enabled, directory: %s", UPLOAD_DIR)

startup_time = time.time()
logger.info("🚀 e621tagger version: %s", APP_VERSION)
logger.info("⚙️ Loading model on %s...", DEVICE)

def trim_heap():
    try:
        import ctypes
        # Return freed heap to the OS (glibc only).
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass

def load_serving_model():
    loaded = hydra_load_model(MODEL_PATH)
    loaded.image_config.max_seqlen = MAX_SEQ_LEN

    if DEVICE == 'cpu':
        loaded = loaded.float()
        logger.info("🔧 Converted model to float32 for CPU inference")
        if INT8_HEAD:
            # shortcut: torch.ao dynamic quantization is deprecated; move to torchao if a future torch drops it.
            from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic
            from hydra.glu import GLU

            class _LinearGLU(torch.nn.Module):
                # quantize_dynamic only replaces nn.Linear, so expose the fused GLU projection as one.
                def __init__(self, glu):
                    super().__init__()
                    self.lin = torch.nn.Linear(glu.weight.shape[1], glu.weight.shape[0], bias=False)
                    self.lin.weight = glu.weight
                    self.act = glu._activation

                def forward(self, x):
                    x, gate = self.lin(x).chunk(2, dim=-1)
                    return self.act(x) * gate

            for name, module in list(loaded.attn_pool.named_modules()):
                if isinstance(module, GLU):
                    parent, _, child = name.rpartition('.')
                    setattr(loaded.attn_pool.get_submodule(parent), child, _LinearGLU(module))
            # oneDNN ran this head faster than x86/fbgemm on both CPUs tested: 30% on an AVX-VNNI Core i7, 14% on an AVX2-only EPYC Rome.
            torch.backends.quantized.engine = 'onednn'
            loaded.attn_pool = quantize_dynamic(loaded.attn_pool, {torch.nn.Linear: per_channel_dynamic_qconfig}, dtype=torch.qint8, inplace=True)
            logger.info("🔧 Quantized the tag head to int8 (%s engine)", torch.backends.quantized.engine)
    else:
        loaded = loaded.to(dtype=torch.bfloat16, device=DEVICE)

    loaded.requires_grad_(False)
    loaded.eval()

    # Each label's validation row is a view into the memory-mapped checkpoint, which keeps the ~1 GiB file mapped.
    for label in loaded.labels:
        if label.validation is not None:
            label.validation = label.validation.clone()
    trim_heap()

    if HEAD_SCREEN_TAGS:
        if HEAD_SCREEN_TAGS >= len(loaded.labels):
            raise ValueError(f'HEAD_SCREEN_TAGS must be below the model\'s {len(loaded.labels)} tags')
        pool, head_weight = loaded.attn_pool, loaded.head.weight

        def screened_head(features, valid):
            # Tag tokens never attend to each other, so in FP32 the mid-block gives the same scores for any subset.
            # With the int8 head, dynamic activation scales shift kept-tag scores by up to about 0.01.
            # Only the top HEAD_SCREEN_TAGS after the first block run it; the rest score 0.
            mask = loaded._attn_mask(valid)
            x, k, v = pool._forward_attn(features, mask)
            x = x + pool.ff(x)
            # shortcut: indexes image 0 only; /predict always sends one image per forward.
            keep = torch.linalg.vecdot(x, head_weight)[0].topk(HEAD_SCREEN_TAGS).indices
            x = x[:, keep]
            for block in pool.mid_blocks:
                x = block(x, k, v, mask)
            out = torch.zeros(1, head_weight.shape[0], device=x.device)
            out[:, keep] = torch.linalg.vecdot(x, head_weight[keep]).float().sigmoid()
            return out

        loaded.forward_head = screened_head
        logger.info("🔧 Running the tag head's second block on the top %d tags", HEAD_SCREEN_TAGS)

    return loaded

model = load_serving_model()
MODEL_NAME = model.name
tag_list = [label.label for label in model.labels]
logger.info("✅ Model loaded, %d tags", len(tag_list))

elapsed = (time.time() - startup_time) * 1000
logger.info("⏱️ Worker ready in %.0fms", elapsed)

# Serializes inference with idle unloading, so the model can't be dropped mid-request.
model_lock = threading.Lock()
last_used = time.monotonic()

def ensure_model_loaded():
    """Call with model_lock held; reloads the model if it was unloaded while idle."""
    global model, last_used
    last_used = time.monotonic()
    if model is None:
        started = time.time()
        model = load_serving_model()
        logger.info("⚙️ Reloaded the model after idle unload in %.0fms", (time.time() - started) * 1000)

def unload_when_idle():
    global model
    while True:
        time.sleep(min(60, IDLE_UNLOAD_MINUTES * 15))
        with model_lock:
            if model is not None and time.monotonic() - last_used >= IDLE_UNLOAD_MINUTES * 60:
                model = None
                gc.collect()
                trim_heap()
                logger.info("💤 Unloaded the model after %g idle minutes", IDLE_UNLOAD_MINUTES)

if IDLE_UNLOAD_MINUTES:
    threading.Thread(target=unload_when_idle, name='idle-unload', daemon=True).start()

def is_valid_image(file):
    try:
        file.seek(0)
        img = Image.open(file)
        img.verify()
        file.seek(0)
        return True
    except Exception:
        return False

def is_allowed_file(filename, content_type):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS and content_type in ALLOWED_MIME_TYPES

def detect_meta_tags_for_image_path(image_path: str):
    tags = set()
    if not image_path:
        return tags
    try:
        with Image.open(image_path) as im:
            w, h = im.size
            fmt = getattr(im, 'format', None)
            if fmt == 'GIF':
                try:
                    if getattr(im, 'n_frames', 1) > 1:
                        tags.add('animated')
                except Exception:
                    pass
            if w <= 250 and h <= 250:
                tags.add('thumbnail')
            if w <= 500 and h <= 500:
                tags.add('low_res')
            if w >= 1600 or h >= 1200:
                tags.add('hi_res')
            if w >= 3200 or h >= 2400:
                tags.add('absurd_res')
            if (w == 3840 and h == 2160) or (w == 2160 and h == 3840) or (w == 4096 and h == 2160) or (w == 2160 and h == 4096):
                tags.add('4k')
            if w >= 10000 and h >= 10000:
                tags.add('superabsurd_res')
            if w > 0 and h > 0:
                ratio = w / h
                if ratio >= 4 or ratio <= 0.25:
                    tags.add('long_image')
                if ratio <= 0.25:
                    tags.add('tall_image')
                ratios = [
                    ('1:1', 1, 1),
                    ('2:1', 2, 1), ('1:2', 1, 2),
                    ('3:1', 3, 1), ('1:3', 1, 3),
                    ('3:2', 3, 2), ('2:3', 2, 3),
                    ('4:3', 4, 3), ('3:4', 3, 4),
                    ('5:3', 5, 3), ('3:5', 3, 5),
                    ('5:4', 5, 4), ('4:5', 4, 5),
                    ('6:5', 6, 5), ('5:6', 5, 6),
                    ('7:4', 7, 4), ('4:7', 4, 7),
                    ('7:3', 7, 3), ('3:7', 3, 7),
                    ('16:10', 16, 10), ('10:16', 10, 16),
                    ('11:8', 11, 8), ('8:11', 8, 11),
                    ('14:9', 14, 9), ('9:14', 9, 14),
                    ('16:9', 16, 9), ('9:16', 9, 16),
                    ('21:9', 21, 9), ('9:21', 9, 21),
                ]
                for tagname, a, b in ratios:
                    if w * b == h * a:
                        tags.add(tagname)
                if (w * 9 == h * 16) or (w * 10 == h * 16):
                    tags.add('widescreen')
    except Exception:
        pass
    return tags

def save_upload(file, original_filename):
    if not SAVE_UPLOADS:
        return None
    safe_name = secure_filename(original_filename)
    if not safe_name:
        safe_name = f"image_{int(time.time())}.jpg"
    date_prefix = datetime.now().strftime("%Y-%m-%d")
    final_name = f"{date_prefix}_{safe_name}"
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    save_path = os.path.join(UPLOAD_DIR, final_name)
    if not os.path.abspath(save_path).startswith(os.path.abspath(UPLOAD_DIR)):
        logger.error("🔒 Path traversal attempt: %s", save_path)
        return None
    file.seek(0)
    file.save(save_path)
    logger.info("📁 Uploaded file saved to %s", save_path)
    return save_path

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    logger.warning("⚠️ File too large (max 20MB)")
    return jsonify({'error': 'File too large. Maximum size is 20MB.'}), 413

@app.route('/')
def index():
    return render_template('index.html', APP_VERSION=APP_VERSION)

@app.route('/favicon.ico')
def favicon():
    response = make_response(send_from_directory('static', 'favicon.ico'))
    response.headers['Cache-Control'] = 'public, max-age=86400'
    return response

@app.route('/static/<path:filename>')
def static_files(filename):
    response = make_response(send_from_directory('static', filename))
    response.headers['Cache-Control'] = 'public, max-age=86400'
    return response

@app.route('/service-worker.js')
def service_worker():
    response = make_response(render_template('service-worker.js', APP_VERSION=APP_VERSION))
    response.headers['Content-Type'] = 'application/javascript'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/health')
def health():
    try:
        if not tag_list:
            logger.warning("⚠️ Health check: model not loaded (version %s)", APP_VERSION)
            return jsonify({'status': 'unhealthy', 'reason': 'model not loaded'}), 503
        if LOG_LEVEL == logging.DEBUG:
            logger.debug("✅ Health check ok (%d tags, version %s)", len(tag_list), APP_VERSION)
        return jsonify({
            'status': 'healthy',
            'model': MODEL_NAME,
            # False only while unloaded after IDLE_UNLOAD_MINUTES; the next /predict reloads it.
            'model_loaded': model is not None,
            'tags_count': len(tag_list),
            'version': APP_VERSION
        }), 200
    except Exception as e:
        logger.exception("💥 Health check failed (version %s)", APP_VERSION)
        return jsonify({'status': 'unhealthy', 'reason': 'internal error'}), 503

@app.route('/predict', methods=['POST', 'OPTIONS'])
@limiter.limit("20 per minute")
def predict():
    if request.method == 'OPTIONS':
        return make_response('', 204)

    origin = request.headers.get('Origin', '')
    if origin:
        host = request.headers.get('Host', '')
        allowed_origins = {
            'https://' + host, 'http://' + host,
            'https://tagger.vareniye.dev',
            'https://tagger.fenrir784.app',
            'https://www.tagger.fenrir784.app',
        } if host else {
            'https://tagger.vareniye.dev',
            'https://tagger.fenrir784.app',
            'https://www.tagger.fenrir784.app',
        }
        if origin not in allowed_origins:
            logger.warning("⚠️ CSRF: rejected origin %s", secure_log(origin))
            return jsonify({'error': 'Forbidden'}), 403

    ip = secure_log(request.remote_addr)
    ip_id = get_ip_identifier(ip)

    if 'image' not in request.files:
        logger.warning("⚠️ %s: request without image file", ip_id)
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    if file.filename == '':
        logger.warning("⚠️ %s: empty filename", ip_id)
        return jsonify({'error': 'Empty filename'}), 400

    filename = secure_log(file.filename)
    content_type = file.content_type or ''
    content_type = secure_log(content_type)

    if not is_allowed_file(filename, content_type):
        logger.warning("⚠️ %s: rejected file (type: %s) '%s'", ip_id, content_type, filename)
        return jsonify({'error': 'File type not allowed'}), 400

    if not is_valid_image(file):
        logger.warning("⚠️ %s: rejected invalid image '%s'", ip_id, filename)
        return jsonify({'error': 'Invalid or corrupted image file'}), 400

    if MAX_IMAGE_PIXELS:
        with Image.open(file) as image_header:
            width, height = image_header.size
        file.seek(0)
        if width * height > MAX_IMAGE_PIXELS:
            logger.warning("⚠️ %s: rejected %dx%d image '%s'", ip_id, width, height, filename)
            return jsonify({'error': f'Image is {width}x{height} pixels; resize it to at most {MAX_IMAGE_PIXELS:,} pixels before uploading.'}), 413

    logger.info("📥 %s: uploading file '%s'", ip_id, filename)

    top_k_str = request.form.get('top_k', str(DEFAULT_TOP_K))
    try:
        top_k = int(top_k_str)
    except ValueError:
        top_k = DEFAULT_TOP_K
    if top_k not in ALLOWED_TOP_K:
        top_k = DEFAULT_TOP_K

    saved_path = None
    temp_path = None
    model_lock.acquire()
    try:
        ensure_model_loaded()
        if SAVE_UPLOADS:
            saved_path = save_upload(file, filename)
            if saved_path is None:
                raise Exception("Failed to save uploaded file")
            image_path = saved_path
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                file.seek(0)
                file.save(tmp.name)
                temp_path = tmp.name
            image_path = temp_path

        img_tensor = model.load_image(image_path)
        h = img_tensor.shape[0] // PATCH_SIZE
        w = img_tensor.shape[1] // PATCH_SIZE

        patches = hydra_image.patchify(img_tensor, PATCH_SIZE)
        sizes = torch.tensor([[h, w]], dtype=torch.int32)

        patches = model.from_srgb(patches)
        patches = patches.to(device=DEVICE)
        sizes = sizes.to(device=DEVICE)

        with torch.no_grad():
            logits = model.forward(patches, sizes)

        probs = torch.sigmoid(logits[0].float()).cpu()
        values, indices = probs.topk(top_k)

        tags_with_probs = []
        for idx, val in zip(indices, values):
            label = model.labels[int(idx.item())]
            if label.label in BLOCKED_TAGS:
                continue
            prob = val.item()
            if label.subcategory and label.subcategory in SUBCATEGORY_DISPLAY_NAMES:
                category_name = SUBCATEGORY_DISPLAY_NAMES[label.subcategory]
            else:
                category_name = TAG_CATEGORIES.get(label.category, label.category.title())
            tags_with_probs.append({
                'tag': label.label,
                'prob': prob,
                'category': category_name
            })

        auto_tags = set()
        try:
            if image_path:
                auto_tags = detect_meta_tags_for_image_path(image_path)
        except Exception:
            auto_tags = set()

        current_year = str(datetime.now().year)
        auto_tags.add(current_year)

        logger.info("✅ %s: file '%s' processed, top %d tags (auto %d)", ip_id, filename, len(tags_with_probs), len(auto_tags))
        return jsonify({
            'success': True,
            'tags': tags_with_probs,
            'auto_meta': sorted(list(auto_tags))
        })
    except Exception as e:
        logger.error("❌ %s: error processing file '%s': %s", ip_id, filename, str(e))
        return jsonify({'error': 'Internal server error'}), 500
    finally:
        model_lock.release()
        if temp_path is not None:
            os.unlink(temp_path)

@app.route('/robots.txt')
def robots():
    content = """User-agent: *
Disallow: /predict
Disallow: /health
Disallow: /service-worker.js

Sitemap: https://www.tagger.fenrir784.app/sitemap.xml
"""
    return make_response(content, 200, {'Content-Type': 'text/plain'})

@app.route('/sitemap.xml')
def sitemap():
    lastmod = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://www.tagger.fenrir784.app/</loc>
    <lastmod>{lastmod}</lastmod>
    <changefreq>daily</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>"""
    return make_response(content, 200, {'Content-Type': 'application/xml'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
