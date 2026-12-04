import os
import sys
import tempfile
import types
from unittest import TestCase, mock

from libs import custom_yolo_detector
from libs.custom_yolo_detector import (
    CustomYoloDetector, CustomYoloDetectorError, detect_objects,
    inspect_custom_yolo_model)


class FakeTensor(object):

    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class FakeBoxes(object):

    def __init__(self, xyxy, confidence, classes):
        self.xyxy = FakeTensor(xyxy)
        self.conf = FakeTensor(confidence)
        self.cls = FakeTensor(classes)


class FakeResult(object):

    def __init__(self, boxes, names=None, orig_shape=(80, 100)):
        self.boxes = boxes
        self.names = names
        self.orig_shape = orig_shape


def fake_ultralytics_module(results=None, task='detect', names=None,
                             train_imgsz=(320, 320), stride=(8, 16, 32),
                             checkpoint_version='8.4.107',
                             runtime_override_imgsz=None,
                             predict_error=None):
    names = {0: 'drone', 1: 'bird'} if names is None else names
    calls = []

    class UnderlyingModel(object):
        pass

    class FakeYOLO(object):

        def __init__(self, model_path):
            calls.append(('load', model_path))
            self.task = task
            self.names = names
            self.overrides = {'task': task}
            if runtime_override_imgsz is not None:
                self.overrides['imgsz'] = runtime_override_imgsz
            self.model = UnderlyingModel()
            self.model.task = task
            self.model.names = names
            self.model.stride = FakeTensor(list(stride))
            train_args = {'task': task}
            if train_imgsz is not None:
                train_args['imgsz'] = train_imgsz
            self.model.ckpt = {
                'train_args': train_args,
                'version': checkpoint_version,
            }

        def predict(self, **kwargs):
            calls.append(('predict', kwargs))
            if predict_error is not None:
                raise predict_error
            return list(results or [])

    module = types.ModuleType('ultralytics')
    module.__version__ = '8.test'
    module.YOLO = FakeYOLO
    module.calls = calls
    return module


class TestCustomYoloDetector(TestCase):

    def setUp(self):
        custom_yolo_detector._clear_model_cache()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.model_path = os.path.join(
            self.temporary_directory.name, u'yolo11n-320×320.pt')
        self.image_path = os.path.join(
            self.temporary_directory.name, u'样例.png')
        with open(self.model_path, 'wb') as stream:
            stream.write(b'trusted-test-checkpoint')
        with open(self.image_path, 'wb') as stream:
            stream.write(b'fake-image-bytes')

    def tearDown(self):
        custom_yolo_detector._clear_model_cache()

    def _patch_ultralytics(self, module):
        return mock.patch.dict(sys.modules, {'ultralytics': module})

    def test_import_is_lazy_and_missing_dependency_is_actionable(self):
        original = custom_yolo_detector.importlib.import_module

        def missing(name):
            if name == 'ultralytics':
                raise ImportError('not installed')
            return original(name)

        with mock.patch.object(
                custom_yolo_detector.importlib, 'import_module',
                side_effect=missing):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                inspect_custom_yolo_model(self.model_path)
        self.assertIn('pip install ultralytics', str(raised.exception))

    def test_broken_native_runtime_is_reported_as_dependency_error(self):
        with mock.patch.object(
                custom_yolo_detector.importlib, 'import_module',
                side_effect=OSError('missing torch DLL')):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                inspect_custom_yolo_model(self.model_path)
        self.assertIn('Torch build', str(raised.exception))
        self.assertIn('missing torch DLL', str(raised.exception))

    def test_inspection_reads_task_names_stride_imgsz_and_version(self):
        module = fake_ultralytics_module()
        with self._patch_ultralytics(module):
            metadata = inspect_custom_yolo_model(self.model_path)

        self.assertEqual(metadata['task'], 'detect')
        self.assertEqual(metadata['classes'], ['drone', 'bird'])
        self.assertEqual(metadata['class_map'], {0: 'drone', 1: 'bird'})
        self.assertEqual(metadata['stride'], 32)
        self.assertEqual(metadata['imgsz'], [320, 320])
        self.assertIn('train_args.imgsz', metadata['imgsz_source'])
        self.assertEqual(metadata['runtime_version'], '8.test')
        self.assertEqual(metadata['checkpoint_version'], '8.4.107')
        # ``version`` remains a compatibility alias for runtime_version.
        self.assertEqual(metadata['version'], '8.test')

    def test_metadata_imgsz_is_explicit_but_filename_is_never_parsed(self):
        boxes = FakeBoxes([[10, 12, 60, 50]], [0.87], [0])
        module = fake_ultralytics_module(
            [FakeResult(boxes, names={0: 'drone', 1: 'bird'})],
            train_imgsz=512)
        with self._patch_ultralytics(module):
            detections = detect_objects(
                self.image_path, self.model_path,
                confidence_threshold=0.31, iou_threshold=0.70)

        predict_kwargs = [
            call[1] for call in module.calls if call[0] == 'predict'
        ][0]
        self.assertEqual(predict_kwargs['imgsz'], 512)
        self.assertEqual(predict_kwargs['conf'], 0.31)
        self.assertEqual(predict_kwargs['iou'], 0.70)
        self.assertEqual(predict_kwargs['device'], 'cpu')
        self.assertFalse(predict_kwargs['verbose'])
        self.assertEqual(detections[0]['label'], 'drone')

    def test_checkpoint_imgsz_wins_over_runtime_default(self):
        module = fake_ultralytics_module(
            train_imgsz=320, runtime_override_imgsz=640)
        with self._patch_ultralytics(module):
            detector = CustomYoloDetector(self.model_path).load()
            self.assertEqual(detector.imgsz, 320)
            detector.detect(self.image_path)
        predict_kwargs = [
            call[1] for call in module.calls if call[0] == 'predict'
        ][0]
        self.assertEqual(predict_kwargs['imgsz'], 320)

    def test_missing_imgsz_metadata_lets_ultralytics_choose_default(self):
        module = fake_ultralytics_module(train_imgsz=None)
        with self._patch_ultralytics(module):
            detector = CustomYoloDetector(self.model_path).load()
            self.assertIsNone(detector.imgsz)
            detector.detect(self.image_path)

        predict_kwargs = [
            call[1] for call in module.calls if call[0] == 'predict'
        ][0]
        self.assertNotIn('imgsz', predict_kwargs)

    def test_detection_normalises_clamps_filters_and_sorts_records(self):
        boxes = FakeBoxes(
            [[90, 70, 120, 100], [10, 12, 60, 50],
             [5, 5, 5.5, 20], [float('nan'), 1, 4, 5]],
            [0.42, 0.87, 0.99, 0.8],
            [1, 0, 0, 0])
        result = FakeResult(boxes, names={0: 'drone', 1: 'bird'})
        module = fake_ultralytics_module([result])
        with self._patch_ultralytics(module):
            detections = detect_objects(self.image_path, self.model_path)

        self.assertEqual([item['label'] for item in detections],
                         ['drone', 'bird'])
        self.assertEqual(detections[0], {
            'label': 'drone',
            'score': 0.87,
            'box': [10.0, 12.0, 60.0, 50.0],
        })
        self.assertEqual(detections[1]['box'], [90.0, 70.0, 100, 80])

    def test_only_detect_models_are_accepted(self):
        module = fake_ultralytics_module(task='segment')
        with self._patch_ultralytics(module):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                inspect_custom_yolo_model(self.model_path)
        self.assertIn('object-detection', str(raised.exception))
        self.assertIn('segment', str(raised.exception))

    def test_ambiguous_class_mappings_are_rejected(self):
        invalid_names = (
            {0: 'drone', 2: 'bird'},
            {0: 'drone', 1: ' '},
            {0: 'drone', 1: 'drone'},
        )
        for names in invalid_names:
            custom_yolo_detector._clear_model_cache()
            module = fake_ultralytics_module(names=names)
            with self._patch_ultralytics(module):
                with self.assertRaises(CustomYoloDetectorError):
                    inspect_custom_yolo_model(self.model_path)

    def test_cache_uses_path_size_and_mtime_fingerprint(self):
        module = fake_ultralytics_module()
        with self._patch_ultralytics(module):
            first = inspect_custom_yolo_model(self.model_path)
            second = inspect_custom_yolo_model(self.model_path)
            self.assertEqual(first, second)
            self.assertEqual(
                len([call for call in module.calls if call[0] == 'load']), 1)

            with open(self.model_path, 'ab') as stream:
                stream.write(b'-replacement')
            inspect_custom_yolo_model(self.model_path)

        self.assertEqual(
            len([call for call in module.calls if call[0] == 'load']), 2)
        self.assertEqual(len(custom_yolo_detector._MODEL_CACHE), 1)

    def test_cache_keeps_only_two_most_recent_model_files(self):
        model_paths = [self.model_path]
        for index in (2, 3):
            path = os.path.join(
                self.temporary_directory.name, 'model-{}.pt'.format(index))
            with open(path, 'wb') as stream:
                stream.write(b'trusted-model-' + str(index).encode('ascii'))
            model_paths.append(path)

        module = fake_ultralytics_module()
        with self._patch_ultralytics(module):
            for path in model_paths:
                inspect_custom_yolo_model(path)

        cached_paths = [key[0] for key in custom_yolo_detector._MODEL_CACHE]
        self.assertEqual(len(cached_paths), 2)
        self.assertNotIn(os.path.normcase(model_paths[0]), cached_paths)
        self.assertIn(os.path.normcase(model_paths[1]), cached_paths)
        self.assertIn(os.path.normcase(model_paths[2]), cached_paths)

    def test_device_switch_evicts_duplicate_and_inspection_reuses_it(self):
        module = fake_ultralytics_module()
        available_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True))
        with self._patch_ultralytics(module), \
                mock.patch.dict(sys.modules, {'torch': available_torch}):
            cpu_info = inspect_custom_yolo_model(self.model_path)
            self.assertEqual(cpu_info['device'], 'cpu')

            cuda_detector = CustomYoloDetector(
                self.model_path, device='cuda').load()
            self.assertEqual(cuda_detector.metadata['device'], 'cuda')
            self.assertEqual(len(custom_yolo_detector._MODEL_CACHE), 1)
            cached_key = next(iter(custom_yolo_detector._MODEL_CACHE))
            self.assertEqual(cached_key[-1], 'cuda')

            # Metadata inspection must reuse the active CUDA payload instead
            # of loading and retaining another CPU model.
            inspected_again = inspect_custom_yolo_model(self.model_path)

        self.assertEqual(inspected_again['device'], 'cuda')
        self.assertEqual(
            len([call for call in module.calls if call[0] == 'load']), 2)
        self.assertEqual(len(custom_yolo_detector._MODEL_CACHE), 1)

    def test_cuda_nms_backend_mismatch_has_actionable_error(self):
        module = fake_ultralytics_module(
            predict_error=NotImplementedError(
                "Could not run 'torchvision::nms' with arguments from the "
                "'CUDA' backend."))
        with self._patch_ultralytics(module):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                detect_objects(self.image_path, self.model_path)

        message = str(raised.exception)
        self.assertIn('different backends', message)
        self.assertIn('matching CUDA torchvision', message)

    def test_cuda_device_is_explicit_and_requires_available_runtime(self):
        module = fake_ultralytics_module()
        unavailable_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False))
        with self._patch_ultralytics(module), \
                mock.patch.dict(sys.modules, {'torch': unavailable_torch}):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                CustomYoloDetector(
                    self.model_path, device='cuda').load()
        self.assertIn('CUDA is unavailable', str(raised.exception))

        custom_yolo_detector._clear_model_cache()
        available_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True))
        with self._patch_ultralytics(module), \
                mock.patch.dict(sys.modules, {'torch': available_torch}):
            detector = CustomYoloDetector(
                self.model_path, device='cuda').load()
            detector.detect(self.image_path)
        predict_kwargs = [
            call[1] for call in module.calls if call[0] == 'predict'
        ][0]
        self.assertEqual(predict_kwargs['device'], 'cuda:0')
        self.assertEqual(detector.metadata['device'], 'cuda')

    def test_invalid_path_extension_and_thresholds_fail_before_import(self):
        with self.assertRaises(CustomYoloDetectorError):
            CustomYoloDetector(os.path.join(
                self.temporary_directory.name, 'missing.pt'))

        wrong_extension = os.path.join(
            self.temporary_directory.name, 'model.onnx')
        with open(wrong_extension, 'wb') as stream:
            stream.write(b'onnx')
        with self.assertRaises(CustomYoloDetectorError):
            CustomYoloDetector(wrong_extension)
        with self.assertRaises(CustomYoloDetectorError):
            CustomYoloDetector(self.model_path, confidence_threshold=1.1)
        with self.assertRaises(CustomYoloDetectorError):
            CustomYoloDetector(self.model_path, iou_threshold=float('nan'))
        with self.assertRaises(CustomYoloDetectorError):
            CustomYoloDetector(self.model_path, device='mps')

    def test_inconsistent_ultralytics_results_raise_clear_error(self):
        result = FakeResult(FakeBoxes(
            [[1, 1, 10, 10], [2, 2, 12, 12]], [0.8], [0, 1]))
        module = fake_ultralytics_module([result])
        with self._patch_ultralytics(module):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                detect_objects(self.image_path, self.model_path)
        self.assertIn('inconsistent', str(raised.exception))

    def test_changed_result_class_mapping_is_rejected(self):
        result = FakeResult(
            FakeBoxes([[1, 1, 10, 10]], [0.8], [0]),
            names={0: 'renamed', 1: 'bird'})
        module = fake_ultralytics_module([result])
        with self._patch_ultralytics(module):
            with self.assertRaises(CustomYoloDetectorError) as raised:
                detect_objects(self.image_path, self.model_path)
        self.assertIn('changed the model class mapping', str(raised.exception))
