import os
import subprocess
import sys
import tempfile
import types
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

    def test_rejects_missing_image_and_empty_classes(self):
        with self.assertRaises(zero_shot_detector.ZeroShotDetectorError):
            zero_shot_detector.detect_objects(
                os.path.join('no', 'such', 'file.png'), ['person'])
        with self.assertRaises(zero_shot_detector.ZeroShotDetectorError):
            zero_shot_detector.detect_objects('whatever.png', ['  '])
