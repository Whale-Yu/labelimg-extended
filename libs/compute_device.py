# -*- coding: utf-8 -*-
"""Read-only CPU/CUDA capability checks for auto annotation.

The module deliberately never installs or upgrades packages.  Replacing torch
or torchvision while LabelImg is using their loaded DLLs can corrupt the
active environment, so callers may only copy the generated command and run it
after closing the application.
"""

import importlib
import os
import re
import shutil
import subprocess
import sys


DEVICE_CPU = 'cpu'
DEVICE_CUDA = 'cuda'
MODE_ZERO_SHOT = 'zero_shot'
MODE_CUSTOM_YOLO = 'custom_yolo'
MODE_YOLO_WORLD = 'yolo_world'
PYTORCH_INSTALL_GUIDE_URL = 'https://pytorch.org/get-started/locally/'
# Known PyTorch wheel channels, newest first.  A driver can run wheels built
# for an older CUDA runtime, so driver 13.1 safely selects cu130 instead of
# inventing a possibly nonexistent cu131 channel.
_KNOWN_CUDA_WHEEL_VERSIONS = (
    (13, 2), (13, 0), (12, 9), (12, 8), (12, 6), (12, 4),
    (12, 1), (11, 8))

# Exact pairs published by PyTorch.  Do not replace this with arithmetic: the
# 2.0 patch releases alone demonstrate that torchvision patch versions do not
# always mirror torch patch versions.  Unknown releases must fall back to the
# official selector rather than installing an incompatible "latest" wheel.
_TORCHVISION_COMPATIBILITY = {
    '2.0.0': '0.15.1',
    '2.0.1': '0.15.2',
    '2.1.0': '0.16.0',
    '2.1.1': '0.16.1',
    '2.1.2': '0.16.2',
    '2.2.0': '0.17.0',
    '2.2.1': '0.17.1',
    '2.2.2': '0.17.2',
    '2.3.0': '0.18.0',
    '2.3.1': '0.18.1',
    '2.4.0': '0.19.0',
    '2.4.1': '0.19.1',
    '2.5.0': '0.20.0',
    '2.5.1': '0.20.1',
    '2.6.0': '0.21.0',
    '2.7.0': '0.22.0',
    '2.7.1': '0.22.1',
    '2.8.0': '0.23.0',
    '2.9.0': '0.24.0',
    '2.9.1': '0.24.1',
    '2.10.0': '0.25.0',
    '2.11.0': '0.26.0',
    '2.12.0': '0.27.0',
    '2.12.1': '0.27.1',
    '2.13.0': '0.28.0',
    '2.14.0': '0.29.0',
    '2.14.1': '0.29.1',
}

# CUDA wheel channels listed by the official Previous PyTorch Versions page.
# This matrix is intentionally explicit: driver compatibility alone does not
# prove that a release exists in a given channel (for example, torch 2.14.1
# has cu126/cu130/cu132 wheels, but no cu128 wheel).
_TORCH_CUDA_WHEEL_CHANNELS = {
    '2.0.0': ('cu118',),
    '2.0.1': ('cu118',),
    '2.1.0': ('cu118', 'cu121'),
    '2.1.1': ('cu118', 'cu121'),
    '2.1.2': ('cu118', 'cu121'),
    '2.2.0': ('cu118', 'cu121'),
    '2.2.1': ('cu118', 'cu121'),
    '2.2.2': ('cu118', 'cu121'),
    '2.3.0': ('cu118', 'cu121'),
    '2.3.1': ('cu118', 'cu121'),
    '2.4.0': ('cu118', 'cu121', 'cu124'),
    '2.4.1': ('cu118', 'cu121', 'cu124'),
    '2.5.0': ('cu118', 'cu121', 'cu124'),
    '2.5.1': ('cu118', 'cu121', 'cu124'),
    '2.6.0': ('cu118', 'cu124', 'cu126'),
    '2.7.0': ('cu118', 'cu126', 'cu128'),
    '2.7.1': ('cu118', 'cu126', 'cu128'),
    '2.8.0': ('cu126', 'cu128', 'cu129'),
    '2.9.0': ('cu126', 'cu128', 'cu130'),
    '2.9.1': ('cu126', 'cu128', 'cu130'),
    '2.10.0': ('cu126', 'cu128', 'cu130'),
    '2.11.0': ('cu126', 'cu128', 'cu130'),
    '2.12.0': ('cu126', 'cu130', 'cu132'),
    '2.12.1': ('cu126', 'cu130', 'cu132'),
    '2.13.0': ('cu126', 'cu130', 'cu132'),
    '2.14.0': ('cu126', 'cu130', 'cu132'),
    '2.14.1': ('cu126', 'cu130', 'cu132'),
}


def _text(value):
    return '' if value is None else str(value).strip()


def _run_command(arguments, timeout=4):
    """Run a short hardware query without opening a console window."""
    kwargs = {
        'stderr': subprocess.STDOUT,
        'timeout': timeout,
        'universal_newlines': True,
    }
    create_no_window = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    if create_no_window:
        kwargs['creationflags'] = create_no_window
    return subprocess.check_output(arguments, **kwargs)


def _detect_nvidia_hardware():
    executable = shutil.which('nvidia-smi')
    if not executable:
        return {
            'detected': False,
            'names': [],
            'driver_version': '',
            'driver_cuda_version': '',
            'error': '',
        }
    try:
        query = _run_command([
            executable, '--query-gpu=name,driver_version',
            '--format=csv,noheader,nounits'])
        names = []
        driver_version = ''
        for line in query.splitlines():
            parts = [part.strip() for part in line.split(',', 1)]
            if parts and parts[0]:
                names.append(parts[0])
            if len(parts) > 1 and parts[1] and not driver_version:
                driver_version = parts[1]
        banner = _run_command([executable])
        match = re.search(
            r'CUDA\s+Version\s*:\s*([0-9]+(?:\.[0-9]+)?)', banner,
            re.IGNORECASE)
        return {
            'detected': bool(names),
            'names': names,
            'driver_version': driver_version,
            'driver_cuda_version': match.group(1) if match else '',
            'error': '',
        }
    # Locale decoding, malformed driver output and vendor command failures
    # must degrade to CPU availability instead of breaking the config dialog.
    except Exception as error:
        return {
            'detected': False,
            'names': [],
            'driver_version': '',
            'driver_cuda_version': '',
            'error': _text(error),
        }


def _probe_torchvision_cuda_nms(torch_module):
    """Return whether Custom YOLO's CUDA NMS operator is executable."""
    try:
        torchvision = importlib.import_module('torchvision')
    # Binary-incompatible torchvision builds commonly raise RuntimeError here
    # (for example, "operator torchvision::nms does not exist").  Detection
    # must report that condition, never abort construction of the main window.
    except Exception as error:
        return False, '', _text(error)
    version = _text(getattr(torchvision, '__version__', ''))
    try:
        boxes = torch_module.tensor(
            [[0.0, 0.0, 2.0, 2.0]], device='cuda')
        scores = torch_module.tensor([0.9], device='cuda')
        torchvision.ops.nms(boxes, scores, 0.5)
    except Exception as error:
        return False, version, _text(error)
    return True, version, ''


def detect_compute_environment():
    """Return UI-friendly CPU, NVIDIA hardware and PyTorch CUDA status.

    ``cuda_ready`` means torch can execute CUDA.  Custom YOLO additionally
    requires ``custom_yolo_cuda_ready``, which verifies torchvision's CUDA NMS
    operator.  Merely finding an NVIDIA adapter never marks the runtime ready.
    """
    hardware = _detect_nvidia_hardware()
    result = {
        'default_device': DEVICE_CPU,
        'cpu_ready': True,
        'torch_installed': False,
        'torch_version': '',
        'torch_cuda_version': '',
        'cuda_ready': False,
        'custom_yolo_cuda_ready': False,
        'torchvision_version': '',
        'torchvision_error': '',
        'nvidia_gpu_detected': bool(hardware['detected']),
        'gpu_names': list(hardware['names']),
        'gpu_name': hardware['names'][0] if hardware['names'] else '',
        'driver_version': hardware['driver_version'],
        'driver_cuda_version': hardware['driver_cuda_version'],
        'hardware_error': hardware['error'],
        'torch_error': '',
        'status': '',
        'setup_available': False,
        'zero_shot_setup_available': False,
        'custom_yolo_setup_available': False,
        'yolo_world_setup_available': False,
        'setup_available_by_mode': {
            MODE_ZERO_SHOT: False,
            MODE_CUSTOM_YOLO: False,
            MODE_YOLO_WORLD: False,
        },
        'setup_note': (
            'Close labelimgx before running the copied command. Verify the '
            'suggested CUDA wheel index with the official PyTorch selector.'),
        'guide_url': PYTORCH_INSTALL_GUIDE_URL,
    }
    try:
        torch_module = importlib.import_module('torch')
    except Exception as error:
        result['torch_error'] = _text(error)
        if result['nvidia_gpu_detected']:
            result['status'] = (
                'NVIDIA GPU detected, but PyTorch CUDA is not installed.')
        else:
            result['status'] = (
                'PyTorch is not installed and no NVIDIA GPU was detected.')
        return _with_setup_availability(result)

    result['torch_installed'] = True
    result['torch_version'] = _text(getattr(torch_module, '__version__', ''))
    version_object = getattr(torch_module, 'version', None)
    result['torch_cuda_version'] = _text(
        getattr(version_object, 'cuda', '') if version_object else '')
    try:
        result['cuda_ready'] = bool(torch_module.cuda.is_available())
    except Exception as error:
        result['torch_error'] = _text(error)
        result['cuda_ready'] = False

    if result['cuda_ready']:
        try:
            runtime_name = _text(torch_module.cuda.get_device_name(0))
        except Exception:
            runtime_name = ''
        if runtime_name:
            result['gpu_name'] = runtime_name
            if runtime_name not in result['gpu_names']:
                result['gpu_names'].insert(0, runtime_name)
        result['nvidia_gpu_detected'] = True
        nms_ready, vision_version, vision_error = \
            _probe_torchvision_cuda_nms(torch_module)
        result['custom_yolo_cuda_ready'] = nms_ready
        result['torchvision_version'] = vision_version
        result['torchvision_error'] = vision_error
        if nms_ready:
            result['status'] = 'GPU ready: {}.'.format(
                result['gpu_name'] or 'CUDA device')
        else:
            result['status'] = (
                'GPU detected; PyTorch CUDA is ready, but torchvision CUDA '
                'NMS is not ready.')
    elif result['nvidia_gpu_detected']:
        if result['torch_cuda_version']:
            result['status'] = (
                'CUDA-enabled PyTorch is installed, but it cannot access the '
                'detected NVIDIA GPU. Check the driver before reinstalling.')
        else:
            result['status'] = (
                'NVIDIA GPU detected, but the installed PyTorch build has no '
                'CUDA runtime.')
    else:
        result['status'] = (
            'No CUDA-capable NVIDIA GPU detected; use CPU inference.')
    return _with_setup_availability(result)


def is_gpu_ready(environment, mode=MODE_ZERO_SHOT):
    """Return whether ``mode`` can safely run on the configured CUDA device."""
    if mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD):
        return bool(environment.get('custom_yolo_cuda_ready'))
    return bool(environment.get('cuda_ready'))


def _torch_release(torch_version):
    match = re.match(r'^\s*([0-9]+\.[0-9]+\.[0-9]+)',
                     _text(torch_version))
    return match.group(1) if match else ''


def _cuda_version_tuple(version):
    match = re.match(r'^([0-9]+)(?:\.([0-9]+))?', version)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    if major <= 0 or minor < 0:
        return None
    return major, minor


def _cuda_tag(version):
    return 'cu{}{}'.format(version[0], version[1])


def _cuda_wheel_tag(environment):
    torch_cuda_version = _text(environment.get('torch_cuda_version'))
    release = _torch_release(environment.get('torch_version'))
    if torch_cuda_version:
        version = _cuda_version_tuple(torch_cuda_version)
        if version not in _KNOWN_CUDA_WHEEL_VERSIONS:
            return ''
        tag = _cuda_tag(version)
        if tag not in _TORCH_CUDA_WHEEL_CHANNELS.get(release, ()):
            return ''
        return tag

    driver_version = _cuda_version_tuple(
        _text(environment.get('driver_cuda_version')))
    if not driver_version:
        return ''
    if environment.get('torch_installed') or release:
        channels = _TORCH_CUDA_WHEEL_CHANNELS.get(release, ())
        compatible = [
            (version, _cuda_tag(version))
            for version in _KNOWN_CUDA_WHEEL_VERSIONS
            if version <= driver_version and _cuda_tag(version) in channels
        ]
    else:
        compatible = [
            (version, _cuda_tag(version))
            for version in _KNOWN_CUDA_WHEEL_VERSIONS
            if version <= driver_version
        ]
    return compatible[0][1] if compatible else ''


def _compatible_torchvision_version(torch_version):
    """Return an exact published torchvision pair, never a guessed pair."""
    return _TORCHVISION_COMPATIBILITY.get(
        _torch_release(torch_version), '')


def gpu_setup_available(environment, mode=MODE_ZERO_SHOT):
    """Return whether a safe copy-only command can be generated for mode."""
    mode = (mode if mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD)
            else MODE_ZERO_SHOT)
    if is_gpu_ready(environment, mode):
        return False
    if not environment.get('nvidia_gpu_detected'):
        return False
    cuda_tag = _cuda_wheel_tag(environment)
    if not cuda_tag:
        return False
    if environment.get('cuda_ready'):
        # Zero-shot is already ready in this branch.  A broken torchvision NMS
        # may be repaired only when its exact torch-compatible release is
        # known; installing the latest torchvision is unsafe.
        return bool(
            mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD) and
            _compatible_torchvision_version(
                environment.get('torch_version')))
    # A CUDA-enabled torch that cannot see the GPU normally indicates a driver
    # or runtime fault.  Reinstalling packages is not a safe automatic remedy.
    if _text(environment.get('torch_cuda_version')):
        return False
    if environment.get('torch_installed'):
        return bool(_compatible_torchvision_version(
            environment.get('torch_version')))
    return True


def _with_setup_availability(environment):
    """Attach per-backend availability fields to a detection result."""
    by_mode = {
        MODE_ZERO_SHOT: gpu_setup_available(environment, MODE_ZERO_SHOT),
        MODE_CUSTOM_YOLO: gpu_setup_available(
            environment, MODE_CUSTOM_YOLO),
        MODE_YOLO_WORLD: gpu_setup_available(
            environment, MODE_YOLO_WORLD),
    }
    environment['setup_available_by_mode'] = by_mode
    environment['zero_shot_setup_available'] = by_mode[MODE_ZERO_SHOT]
    environment['custom_yolo_setup_available'] = by_mode[MODE_CUSTOM_YOLO]
    environment['yolo_world_setup_available'] = by_mode[MODE_YOLO_WORLD]
    # Backward-compatible field follows the default build command mode.
    environment['setup_available'] = by_mode[MODE_ZERO_SHOT]
    if (environment.get('cuda_ready') and
            not environment.get('custom_yolo_cuda_ready') and
            not by_mode[MODE_CUSTOM_YOLO]):
        environment['setup_note'] = (
            'No verified torchvision pair is known for this torch build. '
            'Use the official PyTorch selector; do not install the latest '
            'torchvision into the running environment.')
    elif (environment.get('nvidia_gpu_detected') and
            environment.get('torch_installed') and
            not environment.get('cuda_ready') and
            not _text(environment.get('torch_cuda_version')) and
            not by_mode[MODE_ZERO_SHOT]):
        environment['setup_note'] = (
            'No verified CUDA wheel pair and channel is known for this '
            'CPU-only torch build. Use the official PyTorch selector.')
    return environment


def _python_command(arguments):
    executable = '"{}"'.format(sys.executable.replace('"', '\\"'))
    return '{} {}'.format(executable, ' '.join(arguments))


def build_gpu_setup_command(environment, mode=MODE_ZERO_SHOT):
    """Return copy-only setup commands; never executes them.

    An empty string means either GPU is already ready, NVIDIA hardware was not
    found, or a CUDA wheel index could not be inferred safely.  Callers should
    then offer ``guide_url`` instead of guessing.
    """
    mode = (mode if mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD)
            else MODE_ZERO_SHOT)
    if not gpu_setup_available(environment, mode):
        return ''
    cuda_tag = _cuda_wheel_tag(environment)
    if not cuda_tag:
        return ''
    index_url = 'https://download.pytorch.org/whl/{}'.format(cuda_tag)
    commands = []
    if environment.get('cuda_ready'):
        # CUDA torch already works; repair only torchvision without allowing
        # pip to replace the currently loaded torch build.
        vision_version = _compatible_torchvision_version(
            environment.get('torch_version'))
        vision_requirement = 'torchvision=={}+{}'.format(
            vision_version, cuda_tag)
        commands.append(_python_command([
            '-m', 'pip', 'install', '--upgrade', '--force-reinstall',
            '--no-deps', vision_requirement, '--index-url', index_url]))
    else:
        packages = ['torch', 'torchvision']
        if environment.get('torch_installed'):
            torch_version = _torch_release(environment.get('torch_version'))
            vision_version = _compatible_torchvision_version(
                environment.get('torch_version'))
            packages = [
                'torch=={}+{}'.format(torch_version, cuda_tag),
                'torchvision=={}+{}'.format(vision_version, cuda_tag),
            ]
        commands.append(_python_command([
            '-m', 'pip', 'install', '--upgrade', '--force-reinstall'] +
            packages + ['--index-url', index_url]))
    if mode == MODE_CUSTOM_YOLO:
        commands.append(_python_command([
            '-m', 'pip', 'install', '"ultralytics>=8.3.185,<9"']))
    elif mode == MODE_YOLO_WORLD:
        commands.append(_python_command([
            '-m', 'pip', 'install', '"ultralytics>=8.3.185,<9"',
            '"clip @ git+https://github.com/ultralytics/CLIP.git@'
            '7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"']))
    else:
        commands.append(_python_command([
            '-m', 'pip', 'install', '"transformers==4.41.2"', 'pillow']))
    return os.linesep.join(commands)

