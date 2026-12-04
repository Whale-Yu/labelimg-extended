import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import TestCase
from unittest import mock

import libs.zero_shot_detector as zero_shot_detector


class _FakeTensor:
    """Minimal stand-in for a torch tensor in _run_batch."""

    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


class _FakeResult(dict):
    pass


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeTorch:
    @staticmethod
    def no_grad():
        return _NoGrad()


class _FakeInputs(dict):
    def __init__(self):
        super(_FakeInputs, self).__init__()
        self.input_ids = None

    def to(self, _device):
        return self


class _FakeProcessor:
    def __init__(self, batches):
        # batches: list of (caption, dict with boxes/scores/labels) in
        # the order the captions are sent.
        self._batches = list(batches)
        self.calls = []

    def __call__(self, images=None, text=None, return_tensors=None):
        self.calls.append(text)
        return _FakeInputs()

    def post_process_grounded_object_detection(
            self, outputs, input_ids, box_threshold=0.4,
            text_threshold=0.3, target_sizes=None):
        # Modern transformers signature (with input_ids + box_threshold).
        caption = self.calls[-1]
        for expected_caption, result in self._batches:
            if caption == expected_caption:
                processed = {
                    'boxes': _FakeTensor(result['boxes']),
                    'scores': _FakeTensor(result['scores']),
                }
                if 'labels' in result:
                    processed['labels'] = list(result['labels'])
                if 'text_labels' in result:
                    processed['text_labels'] = list(result['text_labels'])
                return [_FakeResult(processed)]
        return []


class _FakeYoloBoxes:
    def __init__(self, boxes, scores, class_ids):
        self.xyxy = _FakeTensor(boxes)
        self.conf = _FakeTensor(scores)
        self.cls = _FakeTensor(class_ids)


class _FakeYoloResult:
    def __init__(self, boxes, scores, class_ids, names=None):
        self.boxes = _FakeYoloBoxes(boxes, scores, class_ids)
        self.names = names or {}


class _FakeYoloWorldModel:
    def __init__(self, results=None, error=None):
        self.results = list(results or [])
        self.error = error
        self.class_calls = []
        self.predict_calls = []
        self.device_calls = []

    def to(self, device):
        self.device_calls.append(device)
        return self

    def set_classes(self, classes):
        self.class_calls.append(list(classes))

    def predict(self, **kwargs):
        self.predict_calls.append(dict(kwargs))
        if self.error is not None:
            raise self.error
        return list(self.results)


def _install_fake_detector(test_case, batches):
    """Stub _load_model and PIL so detect_objects runs without torch."""

    class _FakeImage:
        size = (640, 480)

        def convert(self, _mode):
            return self

    class _FakePilModule:
        class Image:
            @staticmethod
            def open(_path):
                return _FakeImage()

    processor = _FakeProcessor(batches)
    cached = {
        'processor': processor,
        'model': lambda **_kwargs: object(),
        'device': 'cpu',
        'torch': _FakeTorch(),
    }
    test_case._original_load_model = zero_shot_detector._load_model
    test_case._original_pil = sys.modules.get('PIL')
    test_case._fake_load_calls = []

    def fake_load(_key, device='cpu'):
        test_case._fake_load_calls.append((_key, device))
        return cached

    zero_shot_detector._load_model = fake_load
    sys.modules['PIL'] = _FakePilModule
    test_case.addCleanup(test_case._restore_real_detector)
    return processor


def _install_fake_world_detector(test_case, results=None, error=None):
    """Stub _load_model and PIL for YOLO-World detect_objects tests."""

    class _FakeImage:
        size = (640, 480)

        def convert(self, _mode):
            return self

    class _FakePilModule:
        class Image:
            @staticmethod
            def open(_path):
                return _FakeImage()

    model = _FakeYoloWorldModel(results=results, error=error)
    test_case._original_load_model = zero_shot_detector._load_model
    test_case._original_pil = sys.modules.get('PIL')
    test_case._fake_load_calls = []
    cached = {
        'backend': 'yolo_world',
        'model': model,
        'device': 'cpu',
        'torch': _FakeTorch(),
    }

    def fake_load(key, device='cpu'):
        test_case._fake_load_calls.append((key, device))
        cached['device'] = device
        return cached

    zero_shot_detector._load_model = fake_load
    sys.modules['PIL'] = _FakePilModule
    test_case.addCleanup(test_case._restore_real_detector)
    return model


class TestParseClasses(TestCase):

    def test_splits_commas_and_semicolons_and_strips_prefixes(self):
        clean, prompts = zero_shot_detector.parse_classes(
            'person, picture of a car ; photo of dog ,,')
        self.assertEqual(clean, ['person', 'car', 'dog'])
        self.assertEqual(prompts, ['a person', 'a car', 'a dog'])

    def test_accepts_lists_and_drops_empty_entries(self):
        clean, prompts = zero_shot_detector.parse_classes(
            ['', 'apple', '  ', 'elephant'])
        self.assertEqual(clean, ['apple', 'elephant'])
        self.assertEqual(prompts, ['an apple', 'an elephant'])

    def test_empty_input_gives_no_prompts(self):
        clean, prompts = zero_shot_detector.parse_classes(' , ; ')
        self.assertEqual(clean, [])
        self.assertEqual(prompts, [])


class TestBuildCaptions(TestCase):

    def test_joins_with_article_separator_and_trailing_dot(self):
        captions = zero_shot_detector.build_captions(['a person', 'a dog'])
        self.assertEqual(captions, ['a person . a dog .'])

    def test_batches_every_ten_prompts(self):
        prompts = ['a thing {}'.format(i) for i in range(25)]
        captions = zero_shot_detector.build_captions(prompts)
        self.assertEqual(len(captions), 3)
        self.assertEqual(len(captions[0].split(' . ')), 10)
        self.assertEqual(len(captions[1].split(' . ')), 10)
        self.assertEqual(len(captions[2].split(' . ')), 5)
        self.assertTrue(captions[0].endswith(' .'))


class TestMatchClass(TestCase):

    def test_strips_articles_and_matches_case_insensitively(self):
        self.assertEqual(
            zero_shot_detector.match_class('a Person', ['person']), 'person')
        self.assertEqual(
            zero_shot_detector.match_class('An ELEPHANT', ['elephant']),
            'elephant')

    def test_matches_by_substring(self):
        self.assertEqual(
            zero_shot_detector.match_class('red car', ['car']), 'car')
        self.assertEqual(
            zero_shot_detector.match_class('car', ['red car']), 'red car')

    def test_prefers_exact_then_longest_match_independent_of_order(self):
        self.assertEqual(
            zero_shot_detector.match_class(
                'red car', ['car', 'red car']), 'red car')
        self.assertEqual(
            zero_shot_detector.match_class(
                'bright red car', ['car', 'red car']), 'red car')
        self.assertEqual(
            zero_shot_detector.match_class(
                'bright red car', ['red car', 'car']), 'red car')

    def test_rejects_unknown_or_meaningless_phrases(self):
        classes = ['person', 'car']
        self.assertIsNone(zero_shot_detector.match_class('a', classes))
        self.assertIsNone(zero_shot_detector.match_class('photo', classes))
        self.assertIsNone(zero_shot_detector.match_class('rocket', classes))
        self.assertIsNone(zero_shot_detector.match_class('', classes))


class TestMissingDependencies(TestCase):

    def test_returns_a_list_of_names(self):
        missing = zero_shot_detector.missing_dependencies()
        self.assertIsInstance(missing, list)
        for name in missing:
            self.assertIsInstance(name, str)


class TestYoloWorldRegistryAndPaths(TestCase):

    EXPECTED_MODELS = {
        'yolov8s-world': 'yolov8s-world.pt',
        'yolov8s-worldv2': 'yolov8s-worldv2.pt',
        'yolov8m-world': 'yolov8m-world.pt',
        'yolov8m-worldv2': 'yolov8m-worldv2.pt',
        'yolov8l-world': 'yolov8l-world.pt',
        'yolov8l-worldv2': 'yolov8l-worldv2.pt',
        'yolov8x-world': 'yolov8x-world.pt',
        'yolov8x-worldv2': 'yolov8x-worldv2.pt',
    }

    def test_registers_all_eight_official_world_weights(self):
        self.assertEqual(
            zero_shot_detector.YOLO_WORLD_MODELS, self.EXPECTED_MODELS)
        for model_key, weight_name in self.EXPECTED_MODELS.items():
            self.assertEqual(
                zero_shot_detector.ZERO_SHOT_MODELS[model_key], weight_name)

    def test_world_cache_override_is_absolute_and_never_uses_cwd(self):
        with tempfile.TemporaryDirectory() as cache_root, \
                tempfile.TemporaryDirectory() as working_directory, \
                mock.patch.dict(
                    os.environ,
                    {'LABELIMGX_MODEL_CACHE': cache_root}, clear=False), \
                mock.patch.object(
                    zero_shot_detector.os, 'getcwd',
                    return_value=working_directory):
            cache_dir = zero_shot_detector._yolo_world_cache_dir()
            weight_path = zero_shot_detector._yolo_world_weight_path(
                'yolov8s-world.pt')

        self.assertTrue(os.path.isabs(cache_dir))
        self.assertEqual(
            os.path.commonpath([cache_root, cache_dir]), cache_root)
        self.assertEqual(os.path.dirname(weight_path), cache_dir)
        self.assertEqual(os.path.basename(weight_path), 'yolov8s-world.pt')
        self.assertNotEqual(
            os.path.commonpath([working_directory, weight_path]),
            working_directory)

    def test_world_download_targets_managed_cache_and_pins_release(self):
        calls = []

        def attempt_download_asset(path, release=None):
            calls.append((path, release))
            with open(path, 'wb') as stream:
                stream.write(b'fake world checkpoint')
            return path

        downloads = types.SimpleNamespace(
            attempt_download_asset=attempt_download_asset)
        with tempfile.TemporaryDirectory() as cache_dir, \
                mock.patch.object(
                    zero_shot_detector, '_yolo_world_cache_dir',
                    return_value=cache_dir), \
                mock.patch.object(
                    zero_shot_detector.importlib, 'import_module',
                    return_value=downloads):
            resolved = zero_shot_detector._resolve_yolo_world_weight(
                'yolov8x-worldv2.pt')

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], resolved)
        self.assertEqual(calls[0][1], 'v8.4.0')
        self.assertTrue(os.path.isabs(resolved))
        self.assertEqual(os.path.basename(resolved), 'yolov8x-worldv2.pt')

    def test_world_weight_path_rejects_traversal_and_non_pt_files(self):
        for unsafe_name in ('../model.pt', 'nested/model.pt', 'model.onnx'):
            with self.subTest(unsafe_name=unsafe_name):
                with self.assertRaises(
                        zero_shot_detector.ZeroShotDetectorError):
                    zero_shot_detector._yolo_world_weight_path(unsafe_name)

    def test_ultralytics_runtime_auto_install_is_disabled(self):
        utils_module = types.ModuleType('ultralytics.utils')
        checks_module = types.ModuleType('ultralytics.utils.checks')
        utils_module.AUTOINSTALL = True
        checks_module.AUTOINSTALL = True
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.dict(
                sys.modules, {
                    'ultralytics.utils': utils_module,
                    'ultralytics.utils.checks': checks_module,
                }):
            zero_shot_detector._disable_ultralytics_autoinstall()
            self.assertEqual(os.environ['YOLO_AUTOINSTALL'], 'False')
            self.assertFalse(utils_module.AUTOINSTALL)
            self.assertFalse(checks_module.AUTOINSTALL)

    def test_clip_weights_use_the_managed_model_cache(self):
        utils_module = types.ModuleType('ultralytics.utils')
        text_module = types.ModuleType('ultralytics.nn.text_model')
        utils_module.WEIGHTS_DIR = Path('weights')
        text_module.WEIGHTS_DIR = Path('weights')
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.object(
                zero_shot_detector, '_yolo_world_cache_dir',
                return_value=cache_dir), mock.patch.dict(sys.modules, {
                    'ultralytics.utils': utils_module,
                    'ultralytics.nn.text_model': text_module,
                }):
            clip_dir = zero_shot_detector._configure_yolo_world_cache()

        self.assertEqual(utils_module.WEIGHTS_DIR, Path(cache_dir))
        self.assertEqual(text_module.WEIGHTS_DIR, Path(cache_dir))
        self.assertEqual(clip_dir, os.path.join(cache_dir, 'clip'))


class TestModelLoading(TestCase):

    def setUp(self):
        zero_shot_detector._MODEL_CACHE.clear()

    def tearDown(self):
        zero_shot_detector._MODEL_CACHE.clear()

    @staticmethod
    def _fake_runtime(cuda_available=True):
        torch_module = types.ModuleType('torch')

        class FakeCuda:
            @staticmethod
            def is_available():
                return cuda_available

        torch_module.cuda = FakeCuda()
        torch_module.device = lambda name: 'torch-device:' + name

        transformers_module = types.ModuleType('transformers')

        class FakeProcessor:
            calls = []

            @classmethod
            def from_pretrained(cls, model_id):
                cls.calls.append(model_id)
                return object()

        class FakeConfig:
            pass

        class FakeAutoModel:
            pass

        transformers_module.AutoProcessor = FakeProcessor
        transformers_module.AutoConfig = FakeConfig
        transformers_module.AutoModelForZeroShotObjectDetection = FakeAutoModel

        class LoadedModel:
            def __init__(self):
                self.devices = []
                self.evaluated = False

            def to(self, device):
                self.devices.append(device)
                return self

            def eval(self):
                self.evaluated = True

        loaded_models = []

        def load_model(*_args, **_kwargs):
            model = LoadedModel()
            loaded_models.append(model)
            return model

        return (torch_module, transformers_module, FakeProcessor,
                loaded_models, load_model)

    @staticmethod
    def _fake_world_runtime(cuda_available=True, load_error=None):
        torch_module = types.ModuleType('torch')

        class FakeCuda:
            @staticmethod
            def is_available():
                return cuda_available

        torch_module.cuda = FakeCuda()
        torch_module.device = lambda name: 'torch-device:' + name

        ultralytics_module = types.ModuleType('ultralytics')
        load_calls = []
        loaded_models = []

        def load_yolo(weight_path):
            load_calls.append(weight_path)
            if load_error is not None:
                raise load_error
            model = _FakeYoloWorldModel()
            loaded_models.append(model)
            return model

        ultralytics_module.YOLOWorld = load_yolo
        clip_module = types.ModuleType('clip')
        clip_module.load = lambda *_args, **_kwargs: (object(), object())
        clip_module.tokenize = lambda *_args, **_kwargs: object()
        return (torch_module, ultralytics_module, clip_module, load_calls,
                loaded_models)

    def test_default_device_is_cpu_and_switch_evicts_other_device(self):
        (torch_module, transformers_module, _processor, loaded_models,
         load_model) = self._fake_runtime(cuda_available=True)
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module, 'transformers': transformers_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_load_pretrained_detection_model',
                    side_effect=load_model):
            cpu_first = zero_shot_detector._load_model('tiny')
            cpu_second = zero_shot_detector._load_model('tiny', 'cpu')
            cuda_model = zero_shot_detector._load_model('tiny', 'cuda')
            self.assertEqual(
                list(zero_shot_detector._MODEL_CACHE),
                [('tiny', 'cuda')])
            cpu_after_switch = zero_shot_detector._load_model('tiny', 'cpu')

        self.assertIs(cpu_first, cpu_second)
        self.assertIsNot(cpu_first, cuda_model)
        self.assertIsNot(cpu_first, cpu_after_switch)
        self.assertEqual(cpu_first['device'], 'torch-device:cpu')
        self.assertEqual(cuda_model['device'], 'torch-device:cuda')
        self.assertEqual(cpu_after_switch['device'], 'torch-device:cpu')
        self.assertEqual(len(loaded_models), 3)
        self.assertEqual(
            list(zero_shot_detector._MODEL_CACHE), [('tiny', 'cpu')])

    def test_cache_is_lru_and_never_exceeds_capacity(self):
        (torch_module, transformers_module, _processor, loaded_models,
         load_model) = self._fake_runtime(cuda_available=True)
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module, 'transformers': transformers_module}), \
                mock.patch.dict(
                    zero_shot_detector.ZERO_SHOT_MODELS,
                    {'medium': 'example/grounding-dino-medium'}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_load_pretrained_detection_model',
                    side_effect=load_model):
            zero_shot_detector._load_model('tiny')
            zero_shot_detector._load_model('base')
            zero_shot_detector._load_model('tiny')  # Refresh its LRU age.
            zero_shot_detector._load_model('medium')

        self.assertEqual(
            list(zero_shot_detector._MODEL_CACHE),
            [('tiny', 'cpu'), ('medium', 'cpu')])
        self.assertLessEqual(
            len(zero_shot_detector._MODEL_CACHE),
            zero_shot_detector._MODEL_CACHE_LIMIT)
        self.assertEqual(len(loaded_models), 3)

    def test_cuda_unavailable_is_clear_and_does_not_download_weights(self):
        (torch_module, transformers_module, processor, _loaded_models,
         load_model) = self._fake_runtime(cuda_available=False)
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module, 'transformers': transformers_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_load_pretrained_detection_model',
                    side_effect=load_model):
            with self.assertRaises(
                    zero_shot_detector.ZeroShotDetectorError) as raised:
                zero_shot_detector._load_model('tiny', 'cuda')

        self.assertIn('cannot access a CUDA GPU', str(raised.exception))
        self.assertEqual(processor.calls, [])
        self.assertEqual(zero_shot_detector._MODEL_CACHE, {})

    def test_world_loader_uses_dedicated_weight_path_and_cache(self):
        (torch_module, ultralytics_module, clip_module, load_calls,
         loaded_models) = self._fake_world_runtime(cuda_available=True)
        weight_path = os.path.abspath(os.path.join(
            'dedicated-cache', 'yolo-world', 'yolov8s-world.pt'))
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module,
                 'ultralytics': ultralytics_module,
                 'clip': clip_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_resolve_yolo_world_weight',
                    return_value=weight_path):
            cpu_first = zero_shot_detector._load_model('yolov8s-world')
            cpu_second = zero_shot_detector._load_model(
                'yolov8s-world', 'cpu')
            cuda_model = zero_shot_detector._load_model(
                'yolov8s-world', 'cuda')

        self.assertIs(cpu_first, cpu_second)
        self.assertIsNot(cpu_first, cuda_model)
        self.assertEqual(load_calls, [weight_path, weight_path])
        self.assertEqual(len(loaded_models), 2)
        self.assertEqual(
            list(zero_shot_detector._MODEL_CACHE),
            [('yolov8s-world', 'cuda')])
        self.assertEqual(cpu_first['device'], 'cpu')
        self.assertEqual(cuda_model['device'], 'cuda')

    def test_world_cache_keeps_only_the_most_recent_world_checkpoint(self):
        (torch_module, ultralytics_module, clip_module, load_calls,
         _loaded_models) = self._fake_world_runtime(cuda_available=True)

        def resolved_weight(filename):
            return os.path.abspath(os.path.join('managed-cache', filename))

        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module,
                 'ultralytics': ultralytics_module,
                 'clip': clip_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_resolve_yolo_world_weight',
                    side_effect=resolved_weight):
            zero_shot_detector._load_model('yolov8s-world')
            zero_shot_detector._load_model('yolov8m-worldv2')

        self.assertEqual(len(load_calls), 2)
        self.assertEqual(
            list(zero_shot_detector._MODEL_CACHE),
            [('yolov8m-worldv2', 'cpu')])

    def test_world_cuda_unavailable_fails_before_loading_weights(self):
        (torch_module, ultralytics_module, clip_module, load_calls,
         _loaded_models) = self._fake_world_runtime(cuda_available=False)
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module,
                 'ultralytics': ultralytics_module,
                 'clip': clip_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_resolve_yolo_world_weight') \
                as weight_path:
            with self.assertRaises(
                    zero_shot_detector.ZeroShotDetectorError) as raised:
                zero_shot_detector._load_model(
                    'yolov8s-worldv2', 'cuda')

        self.assertIn('cannot access a CUDA GPU', str(raised.exception))
        weight_path.assert_not_called()
        self.assertEqual(load_calls, [])
        self.assertEqual(zero_shot_detector._MODEL_CACHE, {})

    def test_world_load_failure_names_model_and_preserves_cause(self):
        (torch_module, ultralytics_module, clip_module, _load_calls,
         _loaded_models) = self._fake_world_runtime(
             load_error=RuntimeError('download failed'))
        weight_path = os.path.abspath(os.path.join(
            'dedicated-cache', 'yolo-world', 'yolov8m-worldv2.pt'))
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module,
                 'ultralytics': ultralytics_module,
                 'clip': clip_module}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_resolve_yolo_world_weight',
                    return_value=weight_path):
            with self.assertRaises(
                    zero_shot_detector.ZeroShotDetectorError) as raised:
                zero_shot_detector._load_model('yolov8m-worldv2')

        message = str(raised.exception)
        self.assertIn('yolov8m-worldv2.pt', message)
        self.assertIn('download failed', message)
        self.assertEqual(zero_shot_detector._MODEL_CACHE, {})

    def test_world_rejects_wrong_clip_module_before_loading_weights(self):
        (torch_module, ultralytics_module, _clip_module, load_calls,
         _loaded_models) = self._fake_world_runtime(cuda_available=True)
        wrong_clip = types.ModuleType('clip')
        with mock.patch.dict(
                sys.modules,
                {'torch': torch_module,
                 'ultralytics': ultralytics_module,
                 'clip': wrong_clip}), \
                mock.patch.object(
                    zero_shot_detector, 'missing_dependencies',
                    return_value=[]), \
                mock.patch.object(
                    zero_shot_detector, '_resolve_yolo_world_weight') \
                as weight_path:
            with self.assertRaises(
                    zero_shot_detector.ZeroShotDetectorError) as raised:
                zero_shot_detector._load_model('yolov8s-worldv2')

        self.assertIn(
            'not the Ultralytics CLIP runtime', str(raised.exception))
        weight_path.assert_not_called()
        self.assertEqual(load_calls, [])

    def test_rejects_unknown_device_before_loading_dependencies(self):
        with mock.patch.object(
                zero_shot_detector, 'missing_dependencies') as missing:
            with self.assertRaises(
                    zero_shot_detector.ZeroShotDetectorError) as raised:
                zero_shot_detector._load_model('tiny', 'auto')
        self.assertIn('Choose CPU or CUDA', str(raised.exception))
        missing.assert_not_called()

    def test_application_import_does_not_load_ai_dependencies(self):
        script = (
            "import sys; import labelImg; "
            "assert 'torch' not in sys.modules; "
            "assert 'transformers' not in sys.modules")
        result = subprocess.run(
            [sys.executable, '-c', script],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('Error checking compiler version', result.stderr)
        self.assertNotIn(
            'Could not load the custom kernel', result.stderr)

    def test_windows_without_msvc_uses_pytorch_fallback(self):
        with mock.patch.object(zero_shot_detector.os, 'name', 'nt'), \
                mock.patch.object(
                    zero_shot_detector.shutil, 'which', return_value=None):
            self.assertTrue(
                zero_shot_detector._requires_pytorch_deformable_attention())

    def test_non_windows_keeps_transformers_default(self):
        with mock.patch.object(zero_shot_detector.os, 'name', 'posix'):
            self.assertFalse(
                zero_shot_detector._requires_pytorch_deformable_attention())

    def test_fallback_skips_kernel_probe_and_restores_transformers(self):
        observations = {}

        class FakeConfig:
            disable_custom_kernels = False

        class FakeAutoConfig:
            @staticmethod
            def from_pretrained(model_id):
                observations['config_model_id'] = model_id
                return FakeConfig()

        class FakeModelingModule:
            @staticmethod
            def is_ninja_available():
                return True

        original_ninja_check = FakeModelingModule.is_ninja_available

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(model_id, config=None):
                observations['model_id'] = model_id
                observations['fallback_enabled'] = \
                    config.disable_custom_kernels
                observations['ninja_during_load'] = \
                    FakeModelingModule.is_ninja_available()
                return 'model'

        with mock.patch.object(
                zero_shot_detector,
                '_requires_pytorch_deformable_attention',
                return_value=True):
            model = zero_shot_detector._load_pretrained_detection_model(
                FakeAutoConfig, FakeAutoModel, 'tiny-model',
                FakeModelingModule)

        self.assertEqual(model, 'model')
        self.assertEqual(observations['config_model_id'], 'tiny-model')
        self.assertEqual(observations['model_id'], 'tiny-model')
        self.assertTrue(observations['fallback_enabled'])
        self.assertFalse(observations['ninja_during_load'])
        self.assertIs(
            FakeModelingModule.is_ninja_available, original_ninja_check)

    def test_fallback_restores_transformers_after_load_failure(self):
        class FakeConfig:
            disable_custom_kernels = False

        class FakeAutoConfig:
            @staticmethod
            def from_pretrained(_model_id):
                return FakeConfig()

        class FakeModelingModule:
            @staticmethod
            def is_ninja_available():
                return True

        original_ninja_check = FakeModelingModule.is_ninja_available

        class FailingAutoModel:
            @staticmethod
            def from_pretrained(_model_id, config=None):
                raise RuntimeError('load failed')

        with mock.patch.object(
                zero_shot_detector,
                '_requires_pytorch_deformable_attention',
                return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'load failed'):
                zero_shot_detector._load_pretrained_detection_model(
                    FakeAutoConfig, FailingAutoModel, 'tiny-model',
                    FakeModelingModule)

        self.assertIs(
            FakeModelingModule.is_ninja_available, original_ninja_check)


class TestDetectObjects(TestCase):

    def _restore_real_detector(self):
        zero_shot_detector._load_model = self._original_load_model
        if self._original_pil is None:
            sys.modules.pop('PIL', None)
        else:
            sys.modules['PIL'] = self._original_pil

    def test_merges_batches_maps_labels_and_sorts_by_score(self):
        # 11 classes -> captions of 10 prompts + 1 prompt, proving the
        # results of both batches are merged and mapped back to classes.
        classes = ['person', 'dog'] + ['c{}'.format(i) for i in range(3, 12)]
        caption_1 = \
            'a person . a dog . a c3 . a c4 . a c5 . a c6 . a c7 . ' \
            'a c8 . a c9 . a c10 .'
        caption_2 = 'a c11 .'
        _install_fake_detector(self, [
            (caption_1, {
                'boxes': [[10, 10, 100, 100], [20, 20, 80, 90]],
                'scores': [0.50, 0.90],
                'labels': ['a person', 'a dog'],
            }),
            (caption_2, {
                'boxes': [[200, 5, 300, 60]],
                'scores': [0.70],
                'labels': ['a person'],
            }),
        ])

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        detections = zero_shot_detector.detect_objects(image_path, classes)

        self.assertEqual(
            [d['label'] for d in detections], ['dog', 'person', 'person'])
        self.assertEqual(
            [d['score'] for d in detections], [0.90, 0.70, 0.50])
        self.assertEqual(
            detections[0]['box'], [20.0, 20.0, 80.0, 90.0])

    def test_filters_unknown_phrases_and_clamps_boxes(self):
        _install_fake_detector(self, [(
            'a person .',
            {
                'boxes': [[-10, -5, 700, 490], [0, 0, 0.5, 40],
                          [1, 1, 40, 40]],
                'scores': [0.80, 0.60, 0.55],
                'text_labels': ['a person', 'a rocket', 'person'],
            },
        )])

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        detections = zero_shot_detector.detect_objects(
            image_path, ['person'])

        # "rocket" is not a known class; the 0.5px-wide box is degenerate;
        # the out-of-bounds box is clamped to the 640x480 fake image.
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]['label'], 'person')
        self.assertEqual(detections[0]['box'], [0.0, 0.0, 640.0, 480.0])

    def test_prefers_modern_text_labels_over_legacy_labels(self):
        _install_fake_detector(self, [(
            'a person .',
            {
                'boxes': [[1, 1, 40, 40]],
                'scores': [0.80],
                'labels': [123],
                'text_labels': ['a person'],
            },
        )])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        detections = zero_shot_detector.detect_objects(
            image_path, ['person'])

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]['label'], 'person')

    def test_forwards_explicit_device_to_model_loader(self):
        _install_fake_detector(self, [(
            'a person .',
            {
                'boxes': [[1, 1, 40, 40]],
                'scores': [0.80],
                'text_labels': ['a person'],
            },
        )])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        zero_shot_detector.detect_objects(
            image_path, ['person'], device='cuda')

        self.assertEqual(self._fake_load_calls, [('tiny', 'cuda')])

    def test_world_sets_classes_forwards_thresholds_and_maps_results(self):
        result = _FakeYoloResult(
            boxes=[
                [10, 10, 100, 100],
                [-10, -5, 700, 490],
                [20, 20, 20.5, 60],
            ],
            scores=[0.91, 0.72, 0.60],
            class_ids=[0, 1, 0],
            names={0: 'wrong-name', 1: 'also-wrong'})
        model = _install_fake_world_detector(self, [result])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        detections = zero_shot_detector.detect_objects(
            image_path,
            ['photo of Drone', 'red car'],
            box_threshold=0.42,
            text_threshold=0.18,
            iou_threshold=0.61,
            model='yolov8s-worldv2',
            device='cuda')

        self.assertEqual(model.class_calls, [['Drone', 'red car']])
        self.assertEqual(len(model.predict_calls), 1)
        predict_call = model.predict_calls[0]
        self.assertEqual(predict_call['source'], image_path)
        self.assertEqual(predict_call['conf'], 0.42)
        self.assertEqual(predict_call['iou'], 0.61)
        self.assertEqual(predict_call['device'], 'cuda:0')
        self.assertFalse(predict_call['verbose'])
        self.assertNotIn('text_threshold', predict_call)
        self.assertEqual(
            self._fake_load_calls, [('yolov8s-worldv2', 'cuda')])
        self.assertEqual(
            [item['label'] for item in detections], ['Drone', 'red car'])
        self.assertEqual(
            [item['score'] for item in detections], [0.91, 0.72])
        self.assertEqual(
            detections[1]['box'], [0.0, 0.0, 640.0, 480.0])

    def test_world_default_iou_is_point_seven(self):
        model = _install_fake_world_detector(self, [
            _FakeYoloResult(
                boxes=[[1, 1, 40, 40]], scores=[0.8], class_ids=[0])
        ])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        zero_shot_detector.detect_objects(
            image_path, ['person'], model='yolov8x-world')

        self.assertEqual(model.predict_calls[0]['iou'], 0.70)

    def test_world_reuses_prompt_embeddings_until_classes_change(self):
        model = _install_fake_world_detector(self, [
            _FakeYoloResult(
                boxes=[[1, 1, 40, 40]], scores=[0.8], class_ids=[0])
        ])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        zero_shot_detector.detect_objects(
            image_path, ['person'], model='yolov8s-worldv2')
        zero_shot_detector.detect_objects(
            image_path, ['person'], model='yolov8s-worldv2')
        zero_shot_detector.detect_objects(
            image_path, ['vehicle'], model='yolov8s-worldv2')

        self.assertEqual(model.class_calls, [['person'], ['vehicle']])
        self.assertEqual(len(model.predict_calls), 3)

    def test_world_predict_failure_is_wrapped_for_the_user(self):
        _install_fake_world_detector(
            self,
            error=RuntimeError(
                "Could not run 'torchvision::nms' on the CUDA backend"))
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        with self.assertRaises(
                zero_shot_detector.ZeroShotDetectorError) as raised:
            zero_shot_detector.detect_objects(
                image_path, ['person'], model='yolov8l-world',
                device='cuda')

        message = str(raised.exception)
        self.assertIn('CUDA NMS', message)
        self.assertIn('torchvision', message)
        self.assertIn('matching CUDA builds', message)

    def test_world_rejects_class_ids_outside_requested_vocabulary(self):
        _install_fake_world_detector(self, [
            _FakeYoloResult(
                boxes=[[1, 1, 40, 40]], scores=[0.8], class_ids=[7])
        ])
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
            image_path = temp.name
        self.addCleanup(os.remove, image_path)

        with self.assertRaises(
                zero_shot_detector.ZeroShotDetectorError) as raised:
            zero_shot_detector.detect_objects(
                image_path, ['person'], model='yolov8l-worldv2')

        self.assertIn('unknown prompt class id 7', str(raised.exception))

    def test_rejects_missing_image_and_empty_classes(self):
        with self.assertRaises(zero_shot_detector.ZeroShotDetectorError):
            zero_shot_detector.detect_objects(
                os.path.join('no', 'such', 'file.png'), ['person'])
        with self.assertRaises(zero_shot_detector.ZeroShotDetectorError):
            zero_shot_detector.detect_objects('whatever.png', ['  '])
