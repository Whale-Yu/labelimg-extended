import sys
import types
from unittest import TestCase, mock

from libs import compute_device


def hardware(detected=False, name='', driver_cuda=''):
    return {
        'detected': detected,
        'names': [name] if name else [],
        'driver_version': '600.00' if detected else '',
        'driver_cuda_version': driver_cuda,
        'error': '',
    }


class FakeCuda(object):

    def __init__(self, available, name='Test GPU'):
        self.available = available
        self.name = name

    def is_available(self):
        return self.available

    def get_device_name(self, _index):
        return self.name


def fake_torch(cuda_ready=False, cuda_version=None,
               torch_version=None):
    module = types.SimpleNamespace()
    module.__version__ = torch_version or (
        '2.14.1+cu130' if cuda_version else '2.14.1+cpu')
    module.version = types.SimpleNamespace(cuda=cuda_version)
    module.cuda = FakeCuda(cuda_ready)
    module.tensor = lambda value, device=None: (value, device)
    return module


class TestComputeDevice(TestCase):

    def _detect(self, torch_module=None, hardware_info=None,
                nms_result=(True, '0.test+cu130', '')):
        hardware_info = hardware_info or hardware(False)

        def importer(name):
            if name == 'torch' and torch_module is not None:
                return torch_module
            raise ImportError('{} unavailable'.format(name))

        with mock.patch.object(
                compute_device, '_detect_nvidia_hardware',
                return_value=hardware_info), \
                mock.patch.object(
                    compute_device.importlib, 'import_module',
                    side_effect=importer), \
                mock.patch.object(
                    compute_device, '_probe_torchvision_cuda_nms',
                    return_value=nms_result):
            return compute_device.detect_compute_environment()

    def test_default_is_cpu_and_missing_gpu_is_not_setup_ready(self):
        info = self._detect()
        self.assertEqual(info['default_device'], 'cpu')
        self.assertTrue(info['cpu_ready'])
        self.assertFalse(info['cuda_ready'])
        self.assertFalse(info['nvidia_gpu_detected'])
        self.assertFalse(info['setup_available'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(info), '')

    def test_nvidia_hardware_is_not_confused_with_cuda_runtime(self):
        info = self._detect(
            fake_torch(cuda_ready=False, cuda_version=None),
            hardware(True, 'RTX Test', '12.8'))
        self.assertTrue(info['nvidia_gpu_detected'])
        self.assertFalse(info['cuda_ready'])
        self.assertFalse(compute_device.is_gpu_ready(info, 'zero_shot'))
        self.assertIn('no CUDA runtime', info['status'])
        command = compute_device.build_gpu_setup_command(
            info, 'custom_yolo')
        # torch 2.14.1 has no cu128 wheel; the driver can run its official
        # cu126 pair, so the helper must select and pin that exact pair.
        self.assertIn('/cu126', command)
        self.assertIn('--force-reinstall', command)
        self.assertIn('torch==2.14.1+cu126', command)
        self.assertIn('torchvision==0.29.1+cu126', command)
        self.assertIn('ultralytics>=8.3.185,<9', command)
        self.assertIn('"{}"'.format(sys.executable), command)

    def test_cpu_torch_is_pinned_when_converting_to_cuda(self):
        info = self._detect(
            fake_torch(
                cuda_ready=False, cuda_version=None,
                torch_version='2.14.1+cpu'),
            hardware(True, 'RTX Test', '13.0'))
        command = compute_device.build_gpu_setup_command(
            info, compute_device.MODE_ZERO_SHOT)
        self.assertIn('--upgrade --force-reinstall', command)
        self.assertIn('torch==2.14.1+cu130', command)
        self.assertIn('torchvision==0.29.1+cu130', command)
        self.assertIn('/cu130', command)

    def test_unknown_cpu_torch_release_uses_official_selector(self):
        info = self._detect(
            fake_torch(
                cuda_ready=False, cuda_version=None,
                torch_version='9.9.9+cpu'),
            hardware(True, 'RTX Test', '13.0'))
        self.assertFalse(info['setup_available'])
        self.assertFalse(info['custom_yolo_setup_available'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(
                info, compute_device.MODE_ZERO_SHOT), '')
        self.assertIn('official PyTorch selector', info['setup_note'])

    def test_cpu_torch_without_driver_compatible_channel_is_not_guessed(self):
        info = self._detect(
            fake_torch(
                cuda_ready=False, cuda_version=None,
                torch_version='2.14.1+cpu'),
            hardware(True, 'RTX Test', '12.4'))
        self.assertFalse(info['setup_available'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(info), '')

    def test_missing_torch_uses_channel_resolver_with_force_reinstall(self):
        info = self._detect(
            torch_module=None,
            hardware_info=hardware(True, 'RTX Test', '13.0'))
        command = compute_device.build_gpu_setup_command(
            info, compute_device.MODE_CUSTOM_YOLO)
        self.assertIn('--upgrade --force-reinstall torch torchvision',
                      command)
        self.assertIn('/cu130', command)
        self.assertNotIn('torch==', command)

    def test_cuda_ready_with_cuda_nms_supports_both_backends(self):
        info = self._detect(
            fake_torch(cuda_ready=True, cuda_version='13.0'),
            hardware(True, 'RTX Test', '13.0'))
        self.assertTrue(compute_device.is_gpu_ready(info, 'zero_shot'))
        self.assertTrue(compute_device.is_gpu_ready(info, 'custom_yolo'))
        self.assertTrue(compute_device.is_gpu_ready(info, 'yolo_world'))
        self.assertEqual(info['gpu_name'], 'Test GPU')
        self.assertIn('GPU ready', info['status'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(info, 'custom_yolo'), '')

    def test_cuda_torch_with_cpu_torchvision_needs_custom_repair_only(self):
        info = self._detect(
            fake_torch(cuda_ready=True, cuda_version='13.0'),
            hardware(True, 'RTX Test', '13.0'),
            nms_result=(False, '0.29.2+cpu', 'CUDA NMS unavailable'))
        self.assertTrue(compute_device.is_gpu_ready(info, 'zero_shot'))
        self.assertFalse(compute_device.is_gpu_ready(info, 'custom_yolo'))
        self.assertFalse(compute_device.is_gpu_ready(info, 'yolo_world'))
        self.assertEqual(
            compute_device.build_gpu_setup_command(info, 'zero_shot'), '')
        command = compute_device.build_gpu_setup_command(
            info, 'custom_yolo')
        self.assertIn(
            '--force-reinstall --no-deps torchvision==0.29.1+cu130',
            command)
        self.assertNotIn('torchvision==0.29.2', command)
        self.assertNotIn('torch torchvision', command)
        self.assertIn('cu130', command)
        self.assertFalse(info['setup_available'])
        self.assertFalse(info['zero_shot_setup_available'])
        self.assertTrue(info['custom_yolo_setup_available'])
        self.assertTrue(info['yolo_world_setup_available'])
        world_command = compute_device.build_gpu_setup_command(
            info, compute_device.MODE_YOLO_WORLD)
        self.assertIn('ultralytics>=8.3.185,<9', world_command)
        self.assertIn('ultralytics/CLIP.git@', world_command)

    def test_unknown_torch_release_never_guesses_torchvision(self):
        info = self._detect(
            fake_torch(
                cuda_ready=True, cuda_version='13.0',
                torch_version='9.9.9+cu130'),
            hardware(True, 'RTX Test', '13.0'),
            nms_result=(False, '', 'operator torchvision::nms missing'))
        self.assertTrue(info['cuda_ready'])
        self.assertFalse(info['custom_yolo_setup_available'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(
                info, compute_device.MODE_CUSTOM_YOLO), '')
        self.assertIn('official PyTorch selector', info['setup_note'])

    def test_cuda_enabled_torch_that_cannot_access_gpu_points_to_driver(self):
        info = self._detect(
            fake_torch(cuda_ready=False, cuda_version='12.8'),
            hardware(True, 'RTX Test', '12.8'))
        self.assertFalse(info['setup_available'])
        self.assertFalse(info['custom_yolo_setup_available'])
        self.assertIn('Check the driver', info['status'])
        self.assertEqual(
            compute_device.build_gpu_setup_command(
                info, compute_device.MODE_ZERO_SHOT), '')
        self.assertEqual(
            compute_device.build_gpu_setup_command(
                info, compute_device.MODE_CUSTOM_YOLO), '')

    def test_unknown_cuda_version_uses_guide_instead_of_guessing(self):
        info = self._detect(
            fake_torch(cuda_ready=False, cuda_version=None),
            hardware(True, 'RTX Test', ''))
        self.assertEqual(
            compute_device.build_gpu_setup_command(info, 'custom_yolo'), '')
        self.assertEqual(
            info['guide_url'], compute_device.PYTORCH_INSTALL_GUIDE_URL)

    def test_newer_driver_selects_known_compatible_wheel_channel(self):
        info = self._detect(
            fake_torch(cuda_ready=False, cuda_version=None),
            hardware(True, 'RTX Test', '13.1'))
        command = compute_device.build_gpu_setup_command(
            info, 'custom_yolo')
        self.assertIn('/cu130', command)
        self.assertNotIn('/cu131', command)

    def test_nvidia_smi_output_is_parsed(self):
        outputs = [
            'RTX A, 600.00\nRTX B, 600.00\n',
            '| NVIDIA-SMI | CUDA Version: 13.0 |\n',
        ]
        with mock.patch.object(
                compute_device.shutil, 'which', return_value='nvidia-smi'), \
                mock.patch.object(
                    compute_device, '_run_command', side_effect=outputs):
            info = compute_device._detect_nvidia_hardware()
        self.assertTrue(info['detected'])
        self.assertEqual(info['names'], ['RTX A', 'RTX B'])
        self.assertEqual(info['driver_version'], '600.00')
        self.assertEqual(info['driver_cuda_version'], '13.0')

    def test_nvidia_smi_decode_failure_degrades_to_not_detected(self):
        decode_error = UnicodeDecodeError(
            'cp936', b'\xff', 0, 1, 'invalid byte')
        with mock.patch.object(
                compute_device.shutil, 'which', return_value='nvidia-smi'), \
                mock.patch.object(
                    compute_device, '_run_command',
                    side_effect=decode_error):
            info = compute_device._detect_nvidia_hardware()
        self.assertFalse(info['detected'])
        self.assertIn('invalid byte', info['error'])

    def test_torchvision_runtime_error_is_reported_not_raised(self):
        with mock.patch.object(
                compute_device.importlib, 'import_module',
                side_effect=RuntimeError(
                    'operator torchvision::nms does not exist')):
            ready, version, error = \
                compute_device._probe_torchvision_cuda_nms(object())
        self.assertFalse(ready)
        self.assertEqual(version, '')
        self.assertIn('torchvision::nms', error)

    def test_availability_fields_match_generated_commands(self):
        info = self._detect(
            fake_torch(cuda_ready=False, cuda_version=None),
            hardware(True, 'RTX Test', '12.8'))
        fields = {
            compute_device.MODE_ZERO_SHOT:
                'zero_shot_setup_available',
            compute_device.MODE_CUSTOM_YOLO:
                'custom_yolo_setup_available',
            compute_device.MODE_YOLO_WORLD:
                'yolo_world_setup_available',
        }
        for mode, field in fields.items():
            command = compute_device.build_gpu_setup_command(info, mode)
            self.assertEqual(bool(command), info[field])
            self.assertEqual(
                bool(command),
                compute_device.gpu_setup_available(info, mode))
        self.assertEqual(
            info['setup_available'],
            info['zero_shot_setup_available'])

