# -*- coding: utf-8 -*-
"""Zero-shot object detection for auto-annotation.

Detects objects from free-text class prompts using Grounding DINO, the
same zero-shot detection model used by VisioFirm's pre-annotation
feature (reference/VisioFirm/visiofirm/utils/VFPreAnnotator.py).

The heavy dependencies (torch, transformers, PIL) are imported lazily
so the application still starts when they are not installed and the
pure prompt/phrase helpers below remain unit-testable without them.

Unlike VisioFirm, which loads Grounding DINO through the official
``groundingdino`` package (requires compiling C++ ops), this module
loads the same model weights through HuggingFace ``transformers``
(``IDEA-Research/grounding-dino-tiny`` / ``-base``), which installs
with plain pip and also runs on CPU.
"""

import importlib
import importlib.util
import inspect
import math
import os
import shutil
import sys
import threading
from collections import OrderedDict
from pathlib import Path

# Grounding DINO weights are downloaded into the normal HuggingFace cache.
GROUNDING_DINO_MODELS = {
    'tiny': 'IDEA-Research/grounding-dino-tiny',
    'base': 'IDEA-Research/grounding-dino-base',
}

# Ultralytics publishes these migrated YOLO-World weights in its official
# assets release. They are cached outside the user's dataset directory.
YOLO_WORLD_MODELS = {
    'yolov8s-world': 'yolov8s-world.pt',
    'yolov8s-worldv2': 'yolov8s-worldv2.pt',
    'yolov8m-world': 'yolov8m-world.pt',
    'yolov8m-worldv2': 'yolov8m-worldv2.pt',
    'yolov8l-world': 'yolov8l-world.pt',
    'yolov8l-worldv2': 'yolov8l-worldv2.pt',
    'yolov8x-world': 'yolov8x-world.pt',
    'yolov8x-worldv2': 'yolov8x-worldv2.pt',
}
YOLO_WORLD_RELEASE = 'v8.4.0'
ZERO_SHOT_MODEL_ORDER = (
    'tiny', 'base',
    'yolov8s-world', 'yolov8s-worldv2',
    'yolov8m-world', 'yolov8m-worldv2',
    'yolov8l-world', 'yolov8l-worldv2',
    'yolov8x-world', 'yolov8x-worldv2',
)
ZERO_SHOT_MODELS = dict(GROUNDING_DINO_MODELS)
ZERO_SHOT_MODELS.update(YOLO_WORLD_MODELS)
DEFAULT_MODEL = 'tiny'

# VisioFirm defaults to box_threshold=0.2 / text_threshold=0.3. HF
# examples use 0.4 / 0.3. Something in between keeps the proposal list
# reasonably clean while not hiding borderline objects; the user can
# tune both thresholds in the panel.
DEFAULT_BOX_THRESHOLD = 0.35
DEFAULT_TEXT_THRESHOLD = 0.25
DEFAULT_YOLO_WORLD_IOU_THRESHOLD = 0.70

# VisioFirm sends at most 10 prompts per caption ("a cat . a dog .").
CAPTION_BATCH_SIZE = 10

_GROUNDING_REQUIRED_PACKAGES = ('torch', 'transformers', 'PIL')
_YOLO_WORLD_REQUIRED_PACKAGES = ('torch', 'ultralytics', 'clip')

_INSTALL_HINT = (
    'Auto annotation needs the optional zero-shot detection '
    'dependencies. Install them with:\n'
    '    python -m pip install torch "transformers==4.41.2" pillow'
)
_YOLO_WORLD_INSTALL_HINT = (
    'YOLO-World annotation needs the optional Ultralytics and CLIP runtimes. '
    'Install it with:\n'
    '    python -m pip install "ultralytics>=8.3.185,<9" '
    '"clip @ git+https://github.com/ultralytics/CLIP.git@'
    '7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"'
)

_MODEL_CACHE_LIMIT = 2
_MODEL_CACHE = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()


class ZeroShotDetectorError(Exception):
    """User-facing detection failure (missing deps, bad input, ...)."""


def _normalize_device(device):
    """Return the supported explicit inference device name.

    Auto-annotation defaults to CPU for predictable behavior.  GPU use must be
    an explicit ``cuda`` choice so a machine with CUDA does not silently change
    performance or memory usage between runs.
    """
    if not isinstance(device, str):
        raise ZeroShotDetectorError(
            'Inference device must be "cpu" or "cuda".')
    normalized = device.strip().lower()
    if normalized not in ('cpu', 'cuda'):
        raise ZeroShotDetectorError(
            'Unknown inference device "{}". Choose CPU or CUDA.'.format(
                device))
    return normalized


def _store_cached_model(cache_key, cached):
    """Store one model in the bounded LRU cache.

    A model may only remain resident on one device. Dropping references is
    enough for Python/PyTorch to reclaim an unused model; deliberately avoid
    process-wide CUDA cache clearing because another inference may be active.
    The caller must hold ``_MODEL_CACHE_LOCK``.
    """
    model_key, _device = cache_key
    stale_keys = [
        key for key in _MODEL_CACHE
        if key[0] == model_key and key != cache_key
    ]
    for stale_key in stale_keys:
        evicted = _MODEL_CACHE.pop(stale_key)
        del evicted

    # YOLO-World checkpoints range from small to very large. Keeping two
    # different World models resident can exhaust RAM/VRAM merely because the
    # user compared model sizes, so retain at most one World checkpoint while
    # still allowing one Grounding DINO model alongside it.
    if cached.get('backend') == 'yolo_world':
        world_keys = [
            key for key, value in _MODEL_CACHE.items()
            if key != cache_key and value.get('backend') == 'yolo_world'
        ]
        for world_key in world_keys:
            evicted = _MODEL_CACHE.pop(world_key)
            del evicted

    _MODEL_CACHE[cache_key] = cached
    _MODEL_CACHE.move_to_end(cache_key)
    while len(_MODEL_CACHE) > _MODEL_CACHE_LIMIT:
        _old_key, evicted = _MODEL_CACHE.popitem(last=False)
        del evicted


def is_yolo_world_model(model_key):
    """Return whether ``model_key`` selects an Ultralytics World model."""
    return model_key in YOLO_WORLD_MODELS


def missing_dependencies(model_key=None):
    """Return missing packages for one zero-shot backend.

    The no-argument form remains the Grounding DINO compatibility check used
    by older callers and tests.
    """
    packages = (_YOLO_WORLD_REQUIRED_PACKAGES
                if is_yolo_world_model(model_key)
                else _GROUNDING_REQUIRED_PACKAGES)
    missing = []
    for package in packages:
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    return missing


def _disable_ultralytics_autoinstall():
    """Prevent detector inference from modifying the running environment."""
    os.environ['YOLO_AUTOINSTALL'] = 'False'
    # Ultralytics snapshots this setting into module globals at import time.
    # Update already-imported copies as well as the environment variable so a
    # Custom YOLO run before YOLO-World cannot leave auto-install enabled.
    for module_name in ('ultralytics.utils', 'ultralytics.utils.checks'):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, 'AUTOINSTALL'):
            module.AUTOINSTALL = False


def _yolo_world_cache_dir():
    """Return the managed cache directory for downloaded World weights."""
    override = os.environ.get('LABELIMGX_MODEL_CACHE', '').strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA', '').strip()
        if not base:
            base = os.path.join(os.path.expanduser('~'), 'AppData', 'Local')
        return os.path.join(base, 'labelimgx', 'models', 'yolo-world')
    if sys.platform == 'darwin':
        return os.path.join(
            os.path.expanduser('~'), 'Library', 'Caches', 'labelimgx',
            'models', 'yolo-world')
    base = os.environ.get('XDG_CACHE_HOME', '').strip()
    if not base:
        base = os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'labelimgx', 'models', 'yolo-world')


def _configure_yolo_world_cache():
    """Route Ultralytics text weights into the managed labelimgx cache."""
    cache_root = Path(_yolo_world_cache_dir())
    # ``ultralytics.nn.text_model`` snapshots WEIGHTS_DIR when first imported,
    # then appends ``clip``. Configure both the source constant and an already
    # imported text module so launch order cannot redirect CLIP into cwd.
    for module_name in ('ultralytics.utils', 'ultralytics.nn.text_model'):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, 'WEIGHTS_DIR'):
            module.WEIGHTS_DIR = cache_root
    return os.path.join(str(cache_root), 'clip')


def _yolo_world_weight_path(filename):
    """Return a safe absolute cache path for one official weight file."""
    if (not isinstance(filename, str) or
            os.path.basename(filename) != filename or
            os.path.splitext(filename)[1].lower() != '.pt'):
        raise ZeroShotDetectorError(
            'Invalid YOLO-World weight filename: {}'.format(filename))
    return os.path.abspath(os.path.join(_yolo_world_cache_dir(), filename))


def _requires_pytorch_deformable_attention():
    """Return whether Grounding DINO must avoid its optional C++ kernel.

    Transformers 4.41 attempts to compile the deformable-attention CUDA
    extension whenever CUDA and ninja are available. On Windows that probe
    is guaranteed to fail when the MSVC ``cl.exe`` compiler is not on PATH,
    producing a long warning for every attention layer before falling back.
    """
    return os.name == 'nt' and shutil.which('cl') is None


def _load_pretrained_detection_model(auto_config_class, auto_model_class,
                                     model_id, modeling_module=None):
    """Load Grounding DINO without probing an unusable custom kernel."""
    config = auto_config_class.from_pretrained(model_id)
    use_pytorch_fallback = _requires_pytorch_deformable_attention()
    original_ninja_check = None

    if use_pytorch_fallback:
        # Select Transformers' built-in torch.grid_sample implementation
        # instead of repeatedly trying a missing extension during inference.
        config.disable_custom_kernels = True
        if modeling_module is None:
            try:
                from transformers.models.grounding_dino import \
                    modeling_grounding_dino as modeling_module
            except ImportError:
                modeling_module = None
        if (modeling_module is not None and
                hasattr(modeling_module, 'is_ninja_available')):
            original_ninja_check = modeling_module.is_ninja_available
            # Transformers 4.41 does not consult disable_custom_kernels in
            # the layer constructor, so prevent only its compile-time probe.
            modeling_module.is_ninja_available = lambda: False

    try:
        return auto_model_class.from_pretrained(model_id, config=config)
    finally:
        if original_ninja_check is not None:
            modeling_module.is_ninja_available = original_ninja_check


def parse_classes(classes):
    """Normalize a class list (or comma/semicolon separated string).

    Mirrors VisioFirm's ``ImageProcessor._parse_classes``: strips
    "picture of" / "photo of" prefixes and drops empty entries.
    Returns ``(clean_classes, prompts)`` where each prompt is the
    class name prefixed with "a"/"an" as Grounding DINO expects.
    """
    if isinstance(classes, str):
        raw_classes = classes.replace(';', ',').split(',')
    else:
        raw_classes = list(classes)
    clean_classes = []
    for raw_class in raw_classes:
        if not isinstance(raw_class, str):
            continue
        name = raw_class.strip()
        for prefix in ('picture of', 'photo of'):
            if name.lower().startswith(prefix):
                name = name[len(prefix):].strip()
        for article in ('an ', 'a '):
            if name.lower().startswith(article):
                name = name[len(article):].strip()
                break
        if name:
            clean_classes.append(name)
    prompts = [
        '{} {}'.format(
            'an' if name[0].lower() in 'aeiou' else 'a', name)
        for name in clean_classes
    ]
    return clean_classes, prompts


def build_captions(prompts, batch_size=CAPTION_BATCH_SIZE):
    """Group prompts into Grounding DINO captions.

    VisioFirm batches up to 10 prompts per caption and joins them with
    " . " plus a trailing " .", e.g. ``"a cat . a dog ."``.
    """
    batch_size = max(1, int(batch_size))
    captions = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        captions.append(' . '.join(batch) + ' .')
    return captions


def _strip_article(phrase):
    """Lower-case a detected phrase and remove any leading article."""
    text = phrase.strip().lower()
    for article in ('a ', 'an '):
        if text.startswith(article):
            text = text[len(article):].strip()
    for word in ('photo', 'picture'):
        if text == word:
            return ''
    text = text.replace('photo ', '').replace('picture ', '').strip()
    return text


def match_class(phrase, clean_classes):
    """Match a detected phrase back to one of the known class names.

    Follows VisioFirm's phrase cleaning: phrases like "a person" are
    reduced to "person" and compared (case-insensitively, by substring
    both ways) against the known classes. Returns the matched class
    name, or None when the phrase does not correspond to any class.
    """
    stripped = _strip_article(phrase)
    if not stripped or stripped in ('a', 'an'):
        return None
    normalized = [(name, _strip_article(name)) for name in clean_classes]
    exact_matches = [name for name, value in normalized if value == stripped]
    if exact_matches:
        return exact_matches[0]
    substring_matches = [
        (name, value) for name, value in normalized
        if value and (stripped in value or value in stripped)
    ]
    if not substring_matches:
        return None
    longest_length = max(len(value) for _name, value in substring_matches)
    longest = [
        name for name, value in substring_matches
        if len(value) == longest_length
    ]
    return longest[0] if len(longest) == 1 else None


def _resolve_yolo_world_weight(filename):
    """Download one official weight into the managed cache when necessary."""
    weight_path = _yolo_world_weight_path(filename)
    if os.path.isfile(weight_path):
        return weight_path
    cache_dir = os.path.dirname(weight_path)
    try:
        if not os.path.isdir(cache_dir):
            os.makedirs(cache_dir)
    except OSError as error:
        if not os.path.isdir(cache_dir):
            raise ZeroShotDetectorError(
                'Could not create the YOLO-World model cache {}: {}'.format(
                    cache_dir, error))
    try:
        downloads = importlib.import_module('ultralytics.utils.downloads')
        attempt_download = getattr(downloads, 'attempt_download_asset')
        resolved = attempt_download(
            weight_path, release=YOLO_WORLD_RELEASE)
    except Exception as error:
        raise ZeroShotDetectorError(
            'Failed to download YOLO-World weight "{}" from the official '
            'Ultralytics assets release {}: {}. Check the network or place '
            'the file manually at {}.'.format(
                filename, YOLO_WORLD_RELEASE, error, weight_path))
    resolved = os.path.abspath(os.path.expanduser(str(resolved)))
    if not os.path.isfile(resolved):
        raise ZeroShotDetectorError(
            'Ultralytics did not produce the expected YOLO-World weight: '
            '{}'.format(weight_path))
    return resolved


def _load_yolo_world_model(model_key, filename, device):
    """Load and cache an official Ultralytics YOLO-World checkpoint."""
    cache_key = (model_key, device)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(cache_key)
            return cached
        missing = missing_dependencies(model_key)
        if missing:
            raise ZeroShotDetectorError(
                'Missing Python package(s): {}. {}'.format(
                    ', '.join(missing), _YOLO_WORLD_INSTALL_HINT))
        try:
            torch = importlib.import_module('torch')
        except Exception as error:
            raise ZeroShotDetectorError(
                'Failed to import PyTorch for YOLO-World ({}). {}'.format(
                    error, _YOLO_WORLD_INSTALL_HINT))
        if device == 'cuda' and not torch.cuda.is_available():
            raise ZeroShotDetectorError(
                'GPU inference was selected, but PyTorch cannot access a '
                'CUDA GPU. Select CPU or install matching CUDA torch and '
                'torchvision builds, then restart labelimgx.')
        try:
            clip_runtime = importlib.import_module('clip')
        except Exception as error:
            raise ZeroShotDetectorError(
                'The Ultralytics CLIP runtime could not be imported ({}). '
                '{}'.format(error, _YOLO_WORLD_INSTALL_HINT))
        if (not callable(getattr(clip_runtime, 'load', None)) or
                not callable(getattr(clip_runtime, 'tokenize', None))):
            raise ZeroShotDetectorError(
                'The installed "clip" module is not the Ultralytics CLIP '
                'runtime required by YOLO-World. {}'.format(
                    _YOLO_WORLD_INSTALL_HINT))
        _disable_ultralytics_autoinstall()
        try:
            ultralytics = importlib.import_module('ultralytics')
        except Exception as error:
            raise ZeroShotDetectorError(
                'Failed to import the Ultralytics YOLO-World runtime ({}). '
                '{}'.format(error, _YOLO_WORLD_INSTALL_HINT))
        _disable_ultralytics_autoinstall()
        _configure_yolo_world_cache()
        yolo_world_class = getattr(ultralytics, 'YOLOWorld', None)
        if yolo_world_class is None:
            raise ZeroShotDetectorError(
                'The installed Ultralytics package does not provide '
                'YOLOWorld. '
                'Upgrade it with: python -m pip install '
                '"ultralytics>=8.3.185,<9"')
        weight_path = _resolve_yolo_world_weight(filename)
        try:
            # ``YOLO`` loads ordinary detection models but does not expose
            # ``set_classes``. The dedicated ``YOLOWorld`` wrapper is required
            # for arbitrary text vocabularies.
            model = yolo_world_class(weight_path)
        except Exception as error:
            raise ZeroShotDetectorError(
                'Could not load YOLO-World model {}: {}'.format(
                    weight_path, error))
        if not callable(getattr(model, 'set_classes', None)):
            raise ZeroShotDetectorError(
                'The installed Ultralytics runtime cannot set YOLO-World '
                'text prompts. Upgrade to "ultralytics>=8.3.185,<9".')
        cached = {
            'backend': 'yolo_world',
            'model': model,
            'model_id': filename,
            'model_path': weight_path,
            'device': device,
            'torch': torch,
            'runtime_version': str(
                getattr(ultralytics, '__version__', 'unknown')),
            'classes': None,
            'inference_lock': threading.Lock(),
        }
        _store_cached_model(cache_key, cached)
        return cached


def _load_model(model_key, device='cpu'):
    """Load and cache one Grounding DINO or YOLO-World model.

    Heavy imports happen here so importing this module stays cheap.
    """
    device = _normalize_device(device)
    model_id = ZERO_SHOT_MODELS.get(model_key)
    if model_id is None:
        raise ZeroShotDetectorError(
            'Unknown model "{}". Choose from: {}'.format(
                model_key, ', '.join(sorted(ZERO_SHOT_MODELS))))
    if is_yolo_world_model(model_key):
        return _load_yolo_world_model(model_key, model_id, device)
    cache_key = (model_key, device)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(cache_key)
            return cached
        missing = missing_dependencies(model_key)
        if missing:
            raise ZeroShotDetectorError(
                'Missing Python package(s): {}. {}'.format(
                    ', '.join(missing), _INSTALL_HINT))
        try:
            import torch
            from transformers import (
                AutoConfig, AutoModelForZeroShotObjectDetection,
                AutoProcessor)
        except ImportError as error:
            raise ZeroShotDetectorError(
                'Failed to import detection dependencies ({}). {}'.format(
                    error, _INSTALL_HINT))
        if device == 'cuda' and not torch.cuda.is_available():
            raise ZeroShotDetectorError(
                'CUDA inference was selected, but PyTorch cannot access a '
                'CUDA GPU. Select CPU or install a CUDA-enabled PyTorch build '
                'that matches the NVIDIA driver, then restart labelimgx.')
        try:
            processor = AutoProcessor.from_pretrained(model_id)
            model = _load_pretrained_detection_model(
                AutoConfig, AutoModelForZeroShotObjectDetection, model_id)
        except Exception as error:
            raise ZeroShotDetectorError(
                'Failed to load model "{}" ({}). Check your network '
                'connection; users in mainland China can set '
                'HF_ENDPOINT=https://hf-mirror.com before starting '
                'the app to download weights from a mirror.'.format(
                    model_id, error))
        torch_device = torch.device(device)
        try:
            model = model.to(torch_device)
            model.eval()
        except Exception as error:
            raise ZeroShotDetectorError(
                'Could not initialize the zero-shot model on {}: {}'.format(
                    device.upper(), error))
        cached = {
            'backend': 'grounding_dino',
            'processor': processor,
            'model': model,
            'device': torch_device,
            'torch': torch,
        }
        _store_cached_model(cache_key, cached)
        return cached


def _post_process(processor, outputs, inputs, box_threshold,
                  text_threshold, target_size):
    """Run the processor's post-processing across transformers versions.

    Newer transformers (>= 4.42) require ``input_ids`` as the second
    argument and name the box threshold ``box_threshold``; older
    versions take no ``input_ids`` and call it ``threshold``.
    """
    parameters = inspect.signature(
        processor.post_process_grounded_object_detection).parameters
    accepts_input_ids = 'input_ids' in parameters
    kwargs = {
        'text_threshold': text_threshold,
        'target_sizes': [target_size],
    }
    if 'box_threshold' in parameters:
        kwargs['box_threshold'] = box_threshold
    else:
        kwargs['threshold'] = box_threshold
    if accepts_input_ids:
        return processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **kwargs)
    return processor.post_process_grounded_object_detection(
        outputs, **kwargs)


def _run_batch(cached, image, caption, box_threshold, text_threshold):
    """Run one caption batch; return raw (boxes, scores, phrases)."""
    torch = cached['torch']
    processor = cached['processor']
    model = cached['model']
    device = cached['device']
    inputs = processor(
        images=image, text=caption, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_size = image.size[::-1]  # (height, width)
    results = _post_process(
        processor, outputs, inputs, box_threshold, text_threshold,
        target_size)
    if not results:
        return [], [], []
    result = results[0]
    boxes = result['boxes'].detach().cpu().tolist()
    scores = result['scores'].detach().cpu().tolist()
    phrases = result.get('text_labels')
    if phrases is None:
        phrases = result.get('labels', [])
    phrases = list(phrases)
    return boxes, scores, phrases


def _to_list(value):
    """Convert a tensor-like Ultralytics result value into Python data."""
    if value is None:
        return None
    for method_name in ('detach', 'cpu'):
        method = getattr(value, method_name, None)
        if callable(method):
            value = method()
    tolist = getattr(value, 'tolist', None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, tuple):
        value = list(value)
    return value


def _rows(value):
    value = _to_list(value)
    if value is None:
        return []
    if not isinstance(value, list):
        return [value]
    if value and not isinstance(value[0], (list, tuple)):
        return [value]
    return [list(row) for row in value]


def _scalars(value):
    value = _to_list(value)
    if value is None:
        return []
    if not isinstance(value, list):
        return [value]
    return [
        item[0] if isinstance(item, (list, tuple)) and len(item) == 1
        else item
        for item in value
    ]


def _run_yolo_world(cached, image_path, clean_classes, box_threshold,
                    iou_threshold, image_size):
    """Run one YOLO-World prediction with the requested text vocabulary."""
    model = cached['model']
    vocabulary = tuple(clean_classes)
    inference_lock = cached.get('inference_lock')
    if inference_lock is None:
        inference_lock = threading.Lock()
        cached['inference_lock'] = inference_lock
    kwargs = {
        'source': os.path.abspath(image_path),
        'conf': float(box_threshold),
        'iou': float(iou_threshold),
        'verbose': False,
        'device': ('cuda:0' if cached['device'] == 'cuda' else 'cpu'),
    }
    try:
        # set_classes mutates model.names and its cached text embeddings. Keep
        # the vocabulary change and prediction atomic in case a single-image
        # and batch worker ever overlap.
        with inference_lock:
            if cached.get('classes') != vocabulary:
                model.set_classes(list(vocabulary))
                cached['classes'] = vocabulary
            results = list(model.predict(**kwargs) or [])
    except Exception as error:
        error_text = str(error)
        if 'checksum' in error_text.lower():
            raise ZeroShotDetectorError(
                'The downloaded CLIP vocabulary weight failed its checksum. '
                'Retry after checking the network; Ultralytics will replace '
                'the incomplete file in {}.'.format(
                    _configure_yolo_world_cache()))
        if 'torchvision::nms' in error_text and 'CUDA' in error_text:
            raise ZeroShotDetectorError(
                'YOLO-World cannot run CUDA NMS because torch and '
                'torchvision were installed for different backends. Install '
                'matching CUDA builds, then restart labelimgx.')
        if cached.get('classes') != vocabulary:
            detail = 'could not encode the requested classes'
        else:
            detail = 'inference failed for {}'.format(image_path)
        raise ZeroShotDetectorError(
            'YOLO-World {}: {}'.format(detail, error))

    image_width, image_height = image_size
    detections = []
    for result in results:
        boxes = getattr(result, 'boxes', None)
        if boxes is None:
            continue
        box_rows = _rows(getattr(boxes, 'xyxy', None))
        scores = _scalars(getattr(boxes, 'conf', None))
        class_ids = _scalars(getattr(boxes, 'cls', None))
        if not (len(box_rows) == len(scores) == len(class_ids)):
            raise ZeroShotDetectorError(
                'Ultralytics returned inconsistent YOLO-World box, score '
                'and class counts.')
        for row, raw_score, raw_class_id in zip(
                box_rows, scores, class_ids):
            if len(row) < 4:
                continue
            try:
                coordinates = [float(value) for value in row[:4]]
                score = float(raw_score)
                class_number = float(raw_class_id)
            except (TypeError, ValueError):
                continue
            if (not all(math.isfinite(value) for value in coordinates) or
                    not math.isfinite(score) or
                    not math.isfinite(class_number) or
                    not class_number.is_integer()):
                continue
            class_id = int(class_number)
            if class_id < 0 or class_id >= len(clean_classes):
                raise ZeroShotDetectorError(
                    'YOLO-World returned unknown prompt class id {}.'.format(
                        class_id))
            x1, y1, x2, y2 = coordinates
            x1 = max(0.0, min(x1, image_width))
            y1 = max(0.0, min(y1, image_height))
            x2 = max(0.0, min(x2, image_width))
            y2 = max(0.0, min(y2, image_height))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            detections.append({
                'label': clean_classes[class_id],
                'score': max(0.0, min(score, 1.0)),
                'box': [x1, y1, x2, y2],
            })
    detections.sort(key=lambda item: item['score'], reverse=True)
    return detections


def detect_objects(image_path, classes, box_threshold=DEFAULT_BOX_THRESHOLD,
                   text_threshold=DEFAULT_TEXT_THRESHOLD,
                   model=DEFAULT_MODEL, device='cpu',
                   iou_threshold=DEFAULT_YOLO_WORLD_IOU_THRESHOLD):
    """Detect objects with Grounding DINO or Ultralytics YOLO-World.

    Returns a list of detections sorted by score (best first):
    ``[{'label': <class>, 'score': <float>, 'box': [x1, y1, x2, y2]}]``
    with box coordinates in absolute pixels of the source image. Only
    phrases that match one of the requested classes are returned;
    everything else (hallucinated phrases) is discarded, matching
    VisioFirm's behavior.
    """
    if not image_path or not os.path.exists(image_path):
        raise ZeroShotDetectorError(
            'Image file does not exist: {}'.format(image_path))
    clean_classes, prompts = parse_classes(classes)
    if not clean_classes:
        raise ZeroShotDetectorError(
            'No class prompts given. Enter at least one class name to '
            'search for, e.g. "person, car".')

    cached = _load_model(model, device=device)
    try:
        from PIL import Image
    except ImportError as error:
        raise ZeroShotDetectorError(
            'Missing Python package "PIL" ({}). {}'.format(
                error, _INSTALL_HINT))
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as error:
        raise ZeroShotDetectorError(
            'Failed to open image {}: {}'.format(image_path, error))
    image_width, image_height = image.size

    if cached.get('backend') == 'yolo_world':
        close_image = getattr(image, 'close', None)
        if callable(close_image):
            close_image()
        return _run_yolo_world(
            cached, image_path, clean_classes, box_threshold,
            iou_threshold, (image_width, image_height))

    detections = []
    for caption in build_captions(prompts):
        boxes, scores, phrases = _run_batch(
            cached, image, caption, box_threshold, text_threshold)
        for box, score, phrase in zip(boxes, scores, phrases):
            matched = match_class(phrase, clean_classes)
            if matched is None:
                continue
            x1, y1, x2, y2 = box
            # Clamp to the image and drop degenerate boxes.
            x1 = max(0.0, min(x1, image_width))
            y1 = max(0.0, min(y1, image_height))
            x2 = max(0.0, min(x2, image_width))
            y2 = max(0.0, min(y2, image_height))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            detections.append({
                'label': matched,
                'score': float(score),
                'box': [x1, y1, x2, y2],
            })
    detections.sort(key=lambda item: item['score'], reverse=True)
    return detections
