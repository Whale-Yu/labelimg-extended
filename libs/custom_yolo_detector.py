# -*- coding: utf-8 -*-
"""Ultralytics YOLO backend for trusted, local ``.pt`` checkpoints.

The dependency is deliberately imported only when a model is loaded.  This
keeps the normal LabelImg startup path independent from Ultralytics, Torch and
their optional native extensions.

PyTorch checkpoints may execute Python code while being deserialized.  This
module therefore accepts local ``.pt`` files only; callers must still ensure
that the selected checkpoint comes from a trusted source.
"""

import importlib
import math
import os
import re
import threading
from collections import OrderedDict


DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.70
DEFAULT_DEVICE = 'cpu'

_MODEL_CACHE_LIMIT = 2
_MODEL_CACHE = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()


class CustomYoloDetectorError(Exception):
    """User-facing custom-YOLO failure."""


def _canonical_model_path(model_path):
    if not isinstance(model_path, str) or not model_path.strip():
        raise CustomYoloDetectorError(
            'Choose a trusted local Ultralytics YOLO .pt model.')
    path = os.path.abspath(os.path.expanduser(model_path.strip()))
    if not os.path.isfile(path):
        raise CustomYoloDetectorError(
            'Custom YOLO model file does not exist: {}'.format(path))
    if os.path.splitext(path)[1].lower() != '.pt':
        raise CustomYoloDetectorError(
            'Custom YOLO currently supports trusted local .pt models only: '
            '{}'.format(path))
    return path


def _file_fingerprint(model_path):
    path = _canonical_model_path(model_path)
    try:
        stat = os.stat(path)
    except OSError as error:
        raise CustomYoloDetectorError(
            'Cannot inspect custom YOLO model {}: {}'.format(path, error))
    modified_ns = getattr(
        stat, 'st_mtime_ns', int(round(stat.st_mtime * 1000000000)))
    return (os.path.normcase(path), int(stat.st_size), int(modified_ns))


def _validate_threshold(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise CustomYoloDetectorError(
            '{} must be a number between 0 and 1.'.format(name))
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise CustomYoloDetectorError(
            '{} must be between 0 and 1.'.format(name))
    return value


def _normalise_device(value):
    value = str(value or DEFAULT_DEVICE).strip().lower()
    if value in ('cuda', 'cuda:0', 'gpu'):
        return 'cuda'
    if value == 'cpu':
        return 'cpu'
    raise CustomYoloDetectorError(
        'Inference device must be "cpu" or "cuda".')


def _as_mapping(value):
    if isinstance(value, dict):
        return value
    data = getattr(value, '__dict__', None)
    return data if isinstance(data, dict) else None


def _metadata_mappings(model):
    """Yield likely checkpoint/training metadata dictionaries in priority order."""
    seen = set()
    owners = (
        ('model', model),
        ('model.model', getattr(model, 'model', None)),
    )
    # Prefer the checkpoint's own training arguments over runtime overrides.
    # A runtime default such as 640 must not mask a checkpoint imgsz of 320.
    for owner_name, owner in owners:
        if owner is None:
            continue
        checkpoint = _as_mapping(getattr(owner, 'ckpt', None))
        if checkpoint is not None:
            train_args = _as_mapping(checkpoint.get('train_args'))
            if train_args is not None and id(train_args) not in seen:
                seen.add(id(train_args))
                yield owner_name + '.ckpt.train_args', train_args
    for owner_name, owner in owners:
        if owner is None:
            continue
        for attribute in ('train_args', 'args', 'overrides'):
            mapping = _as_mapping(getattr(owner, attribute, None))
            if mapping is not None and id(mapping) not in seen:
                seen.add(id(mapping))
                yield owner_name + '.' + attribute, mapping


def _to_list(value):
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


def _positive_integer(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0 or not number.is_integer():
        return None
    return int(number)


def _normalise_imgsz(value):
    """Return an Ultralytics-compatible int/tuple, or None for bad metadata."""
    value = _to_list(value)
    if isinstance(value, str):
        parts = [part for part in re.split(r'[,xX\s]+', value.strip(' []()'))
                 if part]
        value = parts if len(parts) > 1 else (parts[0] if parts else None)
    if isinstance(value, list):
        if len(value) == 1:
            return _positive_integer(value[0])
        if len(value) == 2:
            height = _positive_integer(value[0])
            width = _positive_integer(value[1])
            if height is not None and width is not None:
                return (height, width)
        return None
    return _positive_integer(value)


def _extract_imgsz(model):
    for source, mapping in _metadata_mappings(model):
        if 'imgsz' not in mapping:
            continue
        imgsz = _normalise_imgsz(mapping.get('imgsz'))
        if imgsz is not None:
            return imgsz, source + '.imgsz'
    return None, None


def _flatten_numbers(value):
    value = _to_list(value)
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_flatten_numbers(item))
        return result
    return [value]


def _extract_stride(model):
    for owner in (model, getattr(model, 'model', None)):
        if owner is None:
            continue
        stride = getattr(owner, 'stride', None)
        if stride is None:
            continue
        values = [
            _positive_integer(value) for value in _flatten_numbers(stride)
        ]
        values = [value for value in values if value is not None]
        if values:
            return max(values)
    return None


def _normalise_names(value):
    value = _to_list(value)
    if isinstance(value, dict):
        names = {}
        for key, label in value.items():
            if isinstance(key, bool):
                raise CustomYoloDetectorError(
                    'Custom YOLO class IDs must be non-negative integers.')
            try:
                class_id = int(key)
            except (TypeError, ValueError):
                raise CustomYoloDetectorError(
                    'Custom YOLO class IDs must be non-negative integers.')
            try:
                numeric_key = float(key)
            except (TypeError, ValueError):
                numeric_key = float(class_id)
            if (class_id < 0 or not math.isfinite(numeric_key) or
                    not numeric_key.is_integer()):
                raise CustomYoloDetectorError(
                    'Custom YOLO class IDs must be non-negative integers.')
            if class_id in names:
                raise CustomYoloDetectorError(
                    'Custom YOLO class IDs are duplicated after normalization.')
            text = '' if label is None else str(label).strip()
            if not text:
                raise CustomYoloDetectorError(
                    'Custom YOLO class names cannot be empty.')
            names[class_id] = text
        if names and sorted(names) != list(range(len(names))):
            raise CustomYoloDetectorError(
                'Custom YOLO class IDs must be continuous starting at 0.')
        if len(set(names.values())) != len(names):
            raise CustomYoloDetectorError(
                'Custom YOLO class names must be unique.')
        return names
    if isinstance(value, list):
        names = {}
        for index, label in enumerate(value):
            text = '' if label is None else str(label).strip()
            if not text:
                raise CustomYoloDetectorError(
                    'Custom YOLO class names cannot be empty.')
            names[index] = text
        if len(set(names.values())) != len(names):
            raise CustomYoloDetectorError(
                'Custom YOLO class names must be unique.')
        return names
    return {}


def _extract_names(model):
    for owner in (model, getattr(model, 'model', None)):
        if owner is None:
            continue
        names = _normalise_names(getattr(owner, 'names', None))
        if names:
            return names
    return {}


def _extract_task(model):
    for owner in (model, getattr(model, 'model', None)):
        if owner is None:
            continue
        task = getattr(owner, 'task', None)
        if task:
            return str(task).strip().lower()
    for _source, mapping in _metadata_mappings(model):
        task = mapping.get('task')
        if task:
            return str(task).strip().lower()
    return None


def _extract_checkpoint_version(model):
    for owner in (model, getattr(model, 'model', None)):
        if owner is None:
            continue
        checkpoint = _as_mapping(getattr(owner, 'ckpt', None))
        if checkpoint is None:
            continue
        version = checkpoint.get('version')
        if version is not None and str(version).strip():
            return str(version).strip()
        train_args = _as_mapping(checkpoint.get('train_args'))
        if train_args is not None:
            version = train_args.get('version')
            if version is not None and str(version).strip():
                return str(version).strip()
    return None


def _import_ultralytics():
    try:
        module = importlib.import_module('ultralytics')
    except ImportError as error:
        raise CustomYoloDetectorError(
            'Custom YOLO annotation needs the optional "ultralytics" '
            'package. Install it in the active LabelImg environment with: '
            'python -m pip install ultralytics ({})'.format(error))
    except Exception as error:
        raise CustomYoloDetectorError(
            'The ultralytics runtime could not be imported ({}). Check that '
            'its Torch build and native dependencies match the active '
            'LabelImg environment.'.format(error))
    yolo_class = getattr(module, 'YOLO', None)
    if yolo_class is None:
        raise CustomYoloDetectorError(
            'The installed ultralytics package does not provide YOLO. '
            'Reinstall or upgrade ultralytics.')
    return module, yolo_class


def _load_cached_payload(model_path, device=DEFAULT_DEVICE):
    path = _canonical_model_path(model_path)
    device = _normalise_device(device)
    file_fingerprint = _file_fingerprint(path)
    fingerprint = file_fingerprint + (device,)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(fingerprint)
        if cached is not None:
            _MODEL_CACHE.move_to_end(fingerprint)
            return cached

        module, yolo_class = _import_ultralytics()
        if device == 'cuda':
            try:
                torch = importlib.import_module('torch')
            except (ImportError, OSError) as error:
                raise CustomYoloDetectorError(
                    'GPU inference needs a working CUDA-enabled torch '
                    'installation: {}'.format(error))
            if not torch.cuda.is_available():
                raise CustomYoloDetectorError(
                    'GPU inference was selected, but torch reports that CUDA '
                    'is unavailable. Select CPU or configure matching CUDA '
                    'torch and torchvision builds, then restart labelimgx.')
        try:
            model = yolo_class(path)
        except Exception as error:
            raise CustomYoloDetectorError(
                'Could not load custom YOLO model {}: {}'.format(path, error))

        # A local file can be replaced while it is being loaded.  Refuse to
        # cache an object whose fingerprint no longer identifies its bytes.
        if _file_fingerprint(path) != file_fingerprint:
            raise CustomYoloDetectorError(
                'Custom YOLO model changed while it was being loaded: '
                '{}'.format(path))

        task = _extract_task(model)
        if task != 'detect':
            if task:
                detail = 'task is "{}"'.format(task)
            else:
                detail = 'its task could not be verified'
            raise CustomYoloDetectorError(
                'Custom YOLO currently supports object-detection checkpoints '
                'only; {}.'.format(detail))

        names = _extract_names(model)
        if not names:
            raise CustomYoloDetectorError(
                'The custom YOLO checkpoint has no readable class names.')
        imgsz, imgsz_source = _extract_imgsz(model)
        runtime_version = str(getattr(module, '__version__', u'unknown'))
        payload = {
            'model': model,
            'model_path': path,
            'fingerprint': fingerprint,
            'task': task,
            'names': names,
            'stride': _extract_stride(model),
            'imgsz': imgsz,
            'imgsz_source': imgsz_source,
            'runtime_version': runtime_version,
            'checkpoint_version': _extract_checkpoint_version(model),
            # Backward-compatible alias.  This always describes the installed
            # Ultralytics runtime, never the checkpoint that produced weights.
            'version': runtime_version,
            'device': device,
        }

        # A replaced checkpoint or a device switch must not leave another
        # complete copy of the same model resident in RAM/VRAM.  The app runs
        # one annotation job at a time, so retaining both CPU and CUDA copies
        # only increases the chance of an out-of-memory failure.
        stale_keys = [
            key for key in _MODEL_CACHE
            if key[0] == fingerprint[0] and key != fingerprint
        ]
        for key in stale_keys:
            del _MODEL_CACHE[key]
        _MODEL_CACHE[fingerprint] = payload
        _MODEL_CACHE.move_to_end(fingerprint)
        while len(_MODEL_CACHE) > _MODEL_CACHE_LIMIT:
            _MODEL_CACHE.popitem(last=False)
        return payload


def _clear_model_cache():
    """Clear cached models (primarily useful for tests and controlled reloads)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def _cached_payload_for_any_device(model_path):
    """Return current metadata/model cache for ``model_path``, if present.

    Model inspection is device-independent.  Reusing an already loaded CUDA
    payload prevents the configuration dialog from loading a second CPU copy
    merely to display task, class, stride and image-size metadata.
    """
    path = _canonical_model_path(model_path)
    file_fingerprint = _file_fingerprint(path)
    with _MODEL_CACHE_LOCK:
        for key in reversed(list(_MODEL_CACHE)):
            if key[:3] == file_fingerprint:
                payload = _MODEL_CACHE[key]
                _MODEL_CACHE.move_to_end(key)
                return payload
    return None


def _result_image_size(result):
    shape = _to_list(getattr(result, 'orig_shape', None))
    if isinstance(shape, list) and len(shape) >= 2:
        height = _positive_integer(shape[0])
        width = _positive_integer(shape[1])
        if height is not None and width is not None:
            return width, height
    original = getattr(result, 'orig_img', None)
    shape = _to_list(getattr(original, 'shape', None))
    if isinstance(shape, list) and len(shape) >= 2:
        height = _positive_integer(shape[0])
        width = _positive_integer(shape[1])
        if height is not None and width is not None:
            return width, height
    return None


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
    result = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 1:
            result.append(item[0])
        else:
            result.append(item)
    return result


class CustomYoloDetector(object):
    """One custom-YOLO configuration backed by a fingerprinted model cache."""

    def __init__(self, model_path,
                 confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                 iou_threshold=DEFAULT_IOU_THRESHOLD,
                 device=DEFAULT_DEVICE):
        self.model_path = _canonical_model_path(model_path)
        self.confidence_threshold = _validate_threshold(
            confidence_threshold, 'Confidence threshold')
        self.iou_threshold = _validate_threshold(
            iou_threshold, 'IoU threshold')
        self.device = _normalise_device(device)
        self._payload = None

    def load(self):
        self._payload = _load_cached_payload(self.model_path, self.device)
        return self

    @property
    def metadata(self):
        payload = self._payload or _load_cached_payload(
            self.model_path, self.device)
        imgsz = payload['imgsz']
        if isinstance(imgsz, tuple):
            imgsz = list(imgsz)
        return {
            'model_path': payload['model_path'],
            'task': payload['task'],
            'classes': [
                payload['names'][class_id]
                for class_id in sorted(payload['names'])
            ],
            'class_map': dict(payload['names']),
            'stride': payload['stride'],
            'imgsz': imgsz,
            'imgsz_source': payload['imgsz_source'],
            'runtime_version': payload['runtime_version'],
            'checkpoint_version': payload['checkpoint_version'],
            'version': payload['version'],
            'device': payload['device'],
        }

    @property
    def class_names(self):
        return list(self.metadata['classes'])

    @property
    def task(self):
        return self.metadata['task']

    @property
    def stride(self):
        return self.metadata['stride']

    @property
    def imgsz(self):
        return self.metadata['imgsz']

    def detect(self, image_path):
        if not isinstance(image_path, str) or not os.path.isfile(image_path):
            raise CustomYoloDetectorError(
                'Image file does not exist: {}'.format(image_path))
        payload = self._payload or _load_cached_payload(
            self.model_path, self.device)
        self._payload = payload
        kwargs = {
            'source': os.path.abspath(image_path),
            'conf': self.confidence_threshold,
            'iou': self.iou_threshold,
            'verbose': False,
            'device': ('cuda:0' if self.device == 'cuda' else 'cpu'),
        }
        # Native PyTorch YOLO checkpoints are normally dynamic-input models.
        # Use training metadata when the checkpoint actually provides it;
        # otherwise omit imgsz and let the installed Ultralytics version choose
        # its documented inference default.  The filename is never parsed.
        if payload['imgsz'] is not None:
            kwargs['imgsz'] = payload['imgsz']
        try:
            results = payload['model'].predict(**kwargs)
        except Exception as error:
            error_text = str(error)
            if ('torchvision::nms' in error_text and
                    'CUDA' in error_text):
                raise CustomYoloDetectorError(
                    'Custom YOLO cannot run CUDA NMS because torch and '
                    'torchvision were installed for different backends. '
                    'Install the matching CUDA torchvision build for the '
                    'active torch version, then restart labelimgx.')
            raise CustomYoloDetectorError(
                'Custom YOLO inference failed for {}: {}'.format(
                    image_path, error))

        detections = []
        for result in list(results or []):
            boxes = getattr(result, 'boxes', None)
            if boxes is None:
                continue
            box_rows = _rows(getattr(boxes, 'xyxy', None))
            scores = _scalars(getattr(boxes, 'conf', None))
            class_ids = _scalars(getattr(boxes, 'cls', None))
            if not (len(box_rows) == len(scores) == len(class_ids)):
                raise CustomYoloDetectorError(
                    'Ultralytics returned inconsistent box, score and class '
                    'counts.')
            result_names = _normalise_names(getattr(result, 'names', None))
            if result_names and result_names != payload['names']:
                raise CustomYoloDetectorError(
                    'Ultralytics changed the model class mapping during '
                    'inference; refusing to write ambiguous class IDs.')
            names = payload['names']
            image_size = _result_image_size(result)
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
                label = names.get(class_id)
                if not label:
                    raise CustomYoloDetectorError(
                        'Ultralytics returned unknown class id {}.'.format(
                            class_id))
                x1, y1, x2, y2 = coordinates
                if image_size is not None:
                    width, height = image_size
                    x1 = max(0.0, min(x1, width))
                    y1 = max(0.0, min(y1, height))
                    x2 = max(0.0, min(x2, width))
                    y2 = max(0.0, min(y2, height))
                if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                    continue
                detections.append({
                    'label': label,
                    'score': max(0.0, min(score, 1.0)),
                    'box': [x1, y1, x2, y2],
                })
        detections.sort(key=lambda item: item['score'], reverse=True)
        return detections


def _load_model(model_path,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                iou_threshold=DEFAULT_IOU_THRESHOLD,
                device=DEFAULT_DEVICE):
    """Return a loaded detector while reusing the fingerprinted model cache."""
    return CustomYoloDetector(
        model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device).load()


def inspect_custom_yolo_model(model_path):
    """Load a trusted checkpoint and return UI-friendly model metadata."""
    payload = _cached_payload_for_any_device(model_path)
    if payload is None:
        return _load_model(model_path).metadata
    detector = CustomYoloDetector(
        model_path, device=payload.get('device', DEFAULT_DEVICE))
    detector._payload = payload
    return detector.metadata


def detect_objects(image_path, model_path,
                   confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                   iou_threshold=DEFAULT_IOU_THRESHOLD,
                   device=DEFAULT_DEVICE):
    """Return LabelImg's common ``label/score/box`` detection records."""
    detector = _load_model(
        model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device)
    return detector.detect(image_path)
