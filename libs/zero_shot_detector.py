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

import importlib.util
import inspect
import os
import shutil
import threading
from collections import OrderedDict

# Model weights on the HuggingFace hub. The first run downloads them
# into the local HF cache (~/.cache/huggingface by default).
ZERO_SHOT_MODELS = {
    'tiny': 'IDEA-Research/grounding-dino-tiny',
    'base': 'IDEA-Research/grounding-dino-base',
}
DEFAULT_MODEL = 'tiny'

# VisioFirm defaults to box_threshold=0.2 / text_threshold=0.3. HF
# examples use 0.4 / 0.3. Something in between keeps the proposal list
# reasonably clean while not hiding borderline objects; the user can
# tune both thresholds in the panel.
DEFAULT_BOX_THRESHOLD = 0.35
DEFAULT_TEXT_THRESHOLD = 0.25

# VisioFirm sends at most 10 prompts per caption ("a cat . a dog .").
CAPTION_BATCH_SIZE = 10

_REQUIRED_PACKAGES = ('torch', 'transformers', 'PIL')

_INSTALL_HINT = (
    'Auto annotation needs the optional zero-shot detection '
    'dependencies. Install them with:\n'
    '    python -m pip install torch "transformers==4.41.2" pillow'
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

    _MODEL_CACHE[cache_key] = cached
    _MODEL_CACHE.move_to_end(cache_key)
    while len(_MODEL_CACHE) > _MODEL_CACHE_LIMIT:
        _old_key, evicted = _MODEL_CACHE.popitem(last=False)
        del evicted


def missing_dependencies():
    """Return the list of required third-party packages not installed."""
    missing = []
    for package in _REQUIRED_PACKAGES:
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    return missing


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


def _load_model(model_key, device='cpu'):
    """Load (and cache) the Grounding DINO model and processor.

    Heavy imports happen here so importing this module stays cheap.
    """
    device = _normalize_device(device)
    model_id = ZERO_SHOT_MODELS.get(model_key)
    if model_id is None:
        raise ZeroShotDetectorError(
            'Unknown model "{}". Choose from: {}'.format(
                model_key, ', '.join(sorted(ZERO_SHOT_MODELS))))
    cache_key = (model_key, device)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(cache_key)
            return cached
        missing = missing_dependencies()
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


def detect_objects(image_path, classes, box_threshold=DEFAULT_BOX_THRESHOLD,
                   text_threshold=DEFAULT_TEXT_THRESHOLD,
                   model=DEFAULT_MODEL, device='cpu'):
    """Detect objects on one image with Grounding DINO.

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
