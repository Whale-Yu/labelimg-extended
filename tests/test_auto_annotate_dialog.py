import os
import tempfile
import threading
import time
from unittest import TestCase, mock

from PyQt5.QtCore import QEventLoop, QPoint, QTimer, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QDialog, QWidget

from libs.auto_annotate_panel import (
    BATCH_RESULT, DEVICE_CPU, DEVICE_CUDA, DISABLE_RESULT,
    MODE_CUSTOM_YOLO, MODE_YOLO_WORLD, MODE_ZERO_SHOT,
    AutoAnnotateConfigDialog,
    BatchAnnotateProgressDialog)


class TestAutoAnnotateConfigDialog(TestCase):

    app = None

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.compute_environment_patch = mock.patch(
            'libs.auto_annotate_panel.detect_compute_environment',
            return_value={
                'cuda_ready': False,
                'custom_yolo_cuda_ready': False,
                'nvidia_gpu_detected': False,
            })
        self.detect_compute_environment = \
            self.compute_environment_patch.start()
        self.dialog = AutoAnnotateConfigDialog()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.model_path = os.path.join(self.temp_dir.name, 'custom.pt')
        with open(self.model_path, 'wb') as stream:
            stream.write(b'test checkpoint placeholder')

    def tearDown(self):
        self.dialog.shutdown_compute_environment_worker()
        self.app.processEvents()
        self.dialog.close()
        self.temp_dir.cleanup()
        self.compute_environment_patch.stop()

    def wait_for_compute_environment(self, timeout_ms=3000):
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while self.dialog._compute_environment_thread is not None:
            if time.monotonic() >= deadline:
                self.fail('Timed out waiting for GPU environment check')
            loop = QEventLoop()
            QTimer.singleShot(10, loop.quit)
            loop.exec_()
        self.app.processEvents()

    @staticmethod
    def valid_model_info(names=None):
        return {
            'task': 'detect',
            'names': names if names is not None else {
                0: 'drone', 1: 'bird'},
            'stride': 32,
            'imgsz': 320,
            'checkpoint_version': '8.3.1',
        }

    def test_layout_has_exclusive_modes_and_stacked_fields(self):
        self.assertEqual(
            self.dialog.windowTitle(),
            'AI Pre-annotator Configuration')
        self.assertTrue(self.dialog.zero_shot_button.isChecked())
        self.assertTrue(self.dialog.zero_shot_button.isEnabled())
        self.assertTrue(self.dialog.custom_model_button.isEnabled())
        self.assertEqual(self.dialog.current_mode(), MODE_ZERO_SHOT)
        self.assertEqual(
            self.dialog.mode_stack.currentWidget(),
            self.dialog.zero_shot_page)

        self.dialog.custom_model_button.click()

        self.assertFalse(self.dialog.zero_shot_button.isChecked())
        self.assertTrue(self.dialog.custom_model_button.isChecked())
        self.assertEqual(self.dialog.current_mode(), MODE_CUSTOM_YOLO)
        self.assertEqual(
            self.dialog.mode_stack.currentWidget(),
            self.dialog.custom_model_page)
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertFalse(self.dialog.batch_button.isEnabled())

    def _use_large_dialog_font(self):
        font = QFont(self.dialog.font())
        font.setPointSize(max(14, font.pointSize()))
        self.dialog.setFont(font)
        for widget in self.dialog.findChildren(QWidget):
            widget.setFont(font)

    def _show_dialog_at(self, width, height):
        self.dialog.show()
        self.app.processEvents()
        self.dialog.resize(width, height)
        self.app.processEvents()
        self.app.processEvents()

    def assert_wrapped_label_fits(self, label):
        required_height = label.heightForWidth(label.width())
        self.assertGreater(required_height, 0)
        self.assertGreaterEqual(
            label.height() + 2, required_height,
            '{} is {}px high but needs {}px for its wrapped text'.format(
                label.objectName() or label.__class__.__name__,
                label.height(), required_height))

    def test_custom_model_error_is_not_clipped_at_large_font(self):
        self._use_large_dialog_font()
        self.dialog.custom_model_button.click()
        message = (
            'Select a trusted local Ultralytics YOLO .pt model. This '
            'deliberately long explanation must remain fully readable '
            'without being covered by the confidence threshold row.')
        self.dialog._show_custom_model_error(message)
        self._show_dialog_at(560, 600)

        error_label = self.dialog.custom_model_error_label
        self.assertTrue(error_label.isVisible())
        self.assertEqual(error_label.toolTip(), message)
        self.assert_wrapped_label_fits(error_label)
        error_bottom = error_label.mapTo(
            self.dialog, QPoint(0, error_label.height())).y()
        confidence_top = self.dialog.confidence_threshold_spin.mapTo(
            self.dialog, QPoint(0, 0)).y()
        self.assertLessEqual(error_bottom, confidence_top)
        self.assertEqual(
            self.dialog.mode_scroll_area.horizontalScrollBar().maximum(), 0)

    def test_custom_model_summary_is_not_clipped_at_large_font(self):
        self._use_large_dialog_font()
        self.dialog.custom_model_button.click()
        self.dialog.custom_model_summary_label.setText(
            'YOLO detect · 80 classes · stride 32 · checkpoint 8.4.107 · '
            'Input Auto (model metadata: 320 × 320) · exact-name mapping')
        self.dialog._clear_custom_model_error()
        self._show_dialog_at(560, 600)

        self.assert_wrapped_label_fits(
            self.dialog.custom_model_summary_label)

    def test_long_model_path_and_gpu_name_remain_accessible(self):
        long_path = os.path.join(
            self.temp_dir.name,
            'very-long-project-name-' * 5,
            'trained-custom-detector.pt')
        self.dialog.set_custom_model_path(long_path, validate=False)
        normalized_path = os.path.abspath(long_path)
        self.assertEqual(self.dialog.custom_model_path_edit.text(),
                         normalized_path)
        self.assertEqual(self.dialog.custom_model_path_edit.toolTip(),
                         normalized_path)

        self._use_large_dialog_font()
        self.dialog._compute_environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': True,
            'nvidia_gpu_detected': True,
            'gpu_name': (
                'NVIDIA GeForce RTX 5060 Laptop GPU with a very long '
                'vendor-specific adapter suffix'),
        }
        self.dialog._update_device_controls()
        self._show_dialog_at(560, 600)

        self.assertIn(
            'RTX 5060', self.dialog.device_status_label.text())
        self.assert_wrapped_label_fits(
            self.dialog.device_status_label)

    def test_footer_actions_remain_visible_in_short_dialog(self):
        self._use_large_dialog_font()
        self.dialog.custom_model_button.click()
        self.dialog._show_custom_model_error(
            'A long model diagnostic must scroll inside the configuration '
            'area while the footer actions remain available. ' * 3)
        self._show_dialog_at(560, 420)

        self.assertGreater(
            self.dialog.mode_scroll_area.verticalScrollBar().maximum(), 0)
        for button in (self.dialog.cancel_button,
                       self.dialog.batch_button,
                       self.dialog.apply_button):
            button_bottom = button.mapTo(
                self.dialog, QPoint(0, button.height())).y()
            self.assertLessEqual(button_bottom, self.dialog.height())

    def test_wrapped_label_height_is_stable_across_layout_passes(self):
        self._use_large_dialog_font()
        self.dialog.custom_model_button.click()
        self.dialog._show_custom_model_error('Long diagnostic. ' * 20)
        self._show_dialog_at(560, 600)

        error_label = self.dialog.custom_model_error_label
        long_height = error_label.minimumHeight()
        stack_height = self.dialog.mode_stack.height()
        for _index in range(25):
            self.dialog._update_wrapped_label_heights()
        self.assertEqual(error_label.minimumHeight(), long_height)
        self.assertEqual(self.dialog.mode_stack.height(), stack_height)

        self.dialog._show_custom_model_error('Short error.')
        self.app.processEvents()
        self.app.processEvents()
        self.assertLess(error_label.minimumHeight(), long_height)

    def test_constructor_defers_compute_environment_detection(self):
        self.detect_compute_environment.assert_not_called()
        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)
        self.assertIn(
            'checked when this dialog opens',
            self.dialog.device_status_label.text())

        self.dialog.prepare({}, False, ['person'])
        self.assertIn(
            'Checking GPU environment',
            self.dialog.device_status_label.text())
        self.wait_for_compute_environment()

        self.detect_compute_environment.assert_called_once_with()

    def test_repeated_prepare_reuses_compute_environment(self):
        self.dialog.prepare({}, False, ['person'])
        self.dialog.prepare({}, False, ['person'])
        self.wait_for_compute_environment()

        self.detect_compute_environment.assert_called_once_with()

    def test_device_refresh_button_forces_a_new_detection(self):
        self.dialog.prepare({}, False, ['person'])
        self.wait_for_compute_environment()

        self.dialog.device_refresh_button.clicked.emit(False)
        self.assertIn(
            'Checking GPU environment',
            self.dialog.device_status_label.text())
        self.wait_for_compute_environment()

        self.assertEqual(self.detect_compute_environment.call_count, 2)

    def test_prepare_shows_checking_state_while_probe_runs(self):
        started = threading.Event()
        release = threading.Event()

        def slow_detection():
            started.set()
            release.wait(2)
            return {
                'cuda_ready': False,
                'custom_yolo_cuda_ready': False,
                'nvidia_gpu_detected': False,
            }

        self.detect_compute_environment.side_effect = slow_detection
        self.dialog.prepare({}, False, ['person'])

        self.assertTrue(started.wait(1))
        self.assertIn(
            'Checking GPU environment',
            self.dialog.device_status_label.text())
        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)
        cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
        self.assertFalse(
            self.dialog.device_combo.model().item(cuda_index).isEnabled())
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertFalse(self.dialog.batch_button.isEnabled())

        release.set()
        self.wait_for_compute_environment()

        self.assertTrue(self.dialog.apply_button.isEnabled())

    def test_saved_cuda_is_restored_after_async_detection(self):
        environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': True,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
        }
        self.detect_compute_environment.return_value = environment
        self.dialog.prepare({
            'classes': ['person'],
            'device': DEVICE_CUDA,
        }, False, [])

        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)
        self.wait_for_compute_environment()

        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CUDA)

    def test_refresh_restores_current_cuda_after_ready_result(self):
        environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': True,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
        }
        self.detect_compute_environment.return_value = environment
        self.dialog.prepare({}, False, ['person'])
        self.wait_for_compute_environment()
        cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
        self.dialog.device_combo.setCurrentIndex(cuda_index)

        self.dialog.device_refresh_button.clicked.emit(False)

        self.assertEqual(
            self.dialog._pending_device_restore, DEVICE_CUDA)
        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)
        self.wait_for_compute_environment()
        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CUDA)

    def test_repeated_refresh_queues_only_one_follow_up_probe(self):
        started = threading.Event()
        release = threading.Event()

        def slow_detection():
            call_number = self.detect_compute_environment.call_count
            if call_number == 1:
                started.set()
                release.wait(2)
            return {
                'cuda_ready': False,
                'custom_yolo_cuda_ready': False,
                'nvidia_gpu_detected': False,
            }

        self.detect_compute_environment.side_effect = slow_detection
        self.dialog.refresh_compute_environment(force=True)
        self.assertTrue(started.wait(1))

        self.dialog.refresh_compute_environment(force=True)
        self.dialog.refresh_compute_environment(force=True)
        release.set()
        self.wait_for_compute_environment()

        self.assertEqual(self.detect_compute_environment.call_count, 2)

    def test_close_during_probe_clears_late_device_restore(self):
        started = threading.Event()
        release = threading.Event()

        def slow_detection():
            started.set()
            release.wait(2)
            return {
                'cuda_ready': True,
                'custom_yolo_cuda_ready': True,
                'nvidia_gpu_detected': True,
            }

        self.detect_compute_environment.side_effect = slow_detection
        self.dialog.prepare({
            'classes': ['person'],
            'device': DEVICE_CUDA,
        }, False, [])
        self.assertTrue(started.wait(1))
        self.dialog.reject()

        release.set()
        self.wait_for_compute_environment()

        self.assertIsNone(self.dialog._pending_device_restore)
        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)

    def test_shutdown_waits_for_running_probe_without_thread_warning(self):
        started = threading.Event()
        release = threading.Event()

        def slow_detection():
            started.set()
            release.wait(2)
            return {
                'cuda_ready': False,
                'custom_yolo_cuda_ready': False,
                'nvidia_gpu_detected': False,
            }

        self.detect_compute_environment.side_effect = slow_detection
        self.dialog.refresh_compute_environment(force=True)
        self.assertTrue(started.wait(1))
        release_timer = threading.Timer(0.05, release.set)
        release_timer.start()

        self.dialog.shutdown_compute_environment_worker()
        release_timer.join()
        self.app.processEvents()

        thread = self.dialog._compute_environment_thread
        self.assertTrue(thread is None or not thread.isRunning())

    def test_user_device_choice_cancels_late_cuda_restore(self):
        started = threading.Event()
        release = threading.Event()

        def slow_detection():
            started.set()
            release.wait(2)
            return {
                'cuda_ready': True,
                'custom_yolo_cuda_ready': True,
                'nvidia_gpu_detected': True,
                'gpu_name': 'NVIDIA Test GPU',
            }

        self.detect_compute_environment.side_effect = slow_detection
        self.dialog.prepare({
            'classes': ['person'],
            'device': DEVICE_CUDA,
        }, False, [])
        self.assertTrue(started.wait(1))

        cpu_index = self.dialog.device_combo.findData(DEVICE_CPU)
        self.dialog.device_combo.activated.emit(cpu_index)
        release.set()
        self.wait_for_compute_environment()

        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)

    def test_prepare_uses_fallback_classes_and_default_values(self):
        self.dialog.prepare({}, False, ['person', 'car'])
        self.wait_for_compute_environment()

        self.assertTrue(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.classes_edit.text(), 'person, car')
        params = self.dialog.get_params()
        self.assertEqual(params['classes'], ['person', 'car'])
        self.assertEqual(params['model'], 'tiny')
        self.assertEqual(params['mode'], MODE_ZERO_SHOT)
        self.assertEqual(params['custom_model_path'], '')
        self.assertEqual(params['confidence_threshold'], 0.25)
        self.assertEqual(params['iou_threshold'], 0.70)
        self.assertEqual(params['device'], DEVICE_CPU)
        self.assertNotIn('imgsz', params)

    def test_prepare_restores_params_and_shows_disable_when_configured(self):
        expected = {
            'mode': MODE_ZERO_SHOT,
            'classes': ['drone', 'bird'],
            'model': 'base',
            'box_threshold': 0.4,
            'text_threshold': 0.3,
            'custom_model_path': '',
            'confidence_threshold': 0.25,
            'iou_threshold': 0.70,
            'device': DEVICE_CPU,
        }
        self.dialog.prepare(expected, True, ['fallback'])
        self.wait_for_compute_environment()

        self.assertFalse(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.get_params(), expected)

    def test_zero_shot_model_list_includes_all_yolo_world_variants(self):
        model_keys = [
            self.dialog.model_combo.itemData(index)
            for index in range(self.dialog.model_combo.count())
        ]
        self.assertEqual(model_keys, [
            'tiny', 'base',
            'yolov8s-world', 'yolov8s-worldv2',
            'yolov8m-world', 'yolov8m-worldv2',
            'yolov8l-world', 'yolov8l-worldv2',
            'yolov8x-world', 'yolov8x-worldv2',
        ])

    def test_yolo_world_uses_confidence_and_iou_controls(self):
        self.assertTrue(self.dialog.text_threshold_spin.isEnabled())
        self.assertFalse(self.dialog.world_iou_threshold_spin.isEnabled())
        world_index = self.dialog.model_combo.findData('yolov8s-worldv2')
        self.dialog.model_combo.setCurrentIndex(world_index)
        self.dialog.classes_edit.setText('drone, bird')
        self.dialog.box_threshold_spin.setValue(0.40)
        self.dialog.world_iou_threshold_spin.setValue(0.55)

        self.assertEqual(
            self.dialog.box_threshold_label.text(), 'Confidence threshold')
        self.assertFalse(self.dialog.text_threshold_spin.isEnabled())
        self.assertTrue(self.dialog.world_iou_threshold_spin.isEnabled())
        params = self.dialog.get_params()
        self.assertEqual(params['model'], 'yolov8s-worldv2')
        self.assertEqual(params['box_threshold'], 0.40)
        self.assertEqual(params['iou_threshold'], 0.55)

        self.dialog.model_combo.setCurrentIndex(
            self.dialog.model_combo.findData('tiny'))
        self.assertEqual(self.dialog.box_threshold_label.text(), 'Box threshold')
        self.assertTrue(self.dialog.text_threshold_spin.isEnabled())
        self.assertFalse(self.dialog.world_iou_threshold_spin.isEnabled())

    def test_custom_model_is_inspected_immediately_and_supplies_classes(self):
        with mock.patch(
                'libs.auto_annotate_panel.inspect_custom_yolo_model',
                return_value=self.valid_model_info()) as inspect_model:
            self.dialog.custom_model_button.click()
            self.dialog.set_custom_model_path(self.model_path)

        inspect_model.assert_called_once_with(os.path.abspath(self.model_path))
        self.assertTrue(self.dialog.apply_button.isEnabled())
        self.assertTrue(self.dialog.batch_button.isEnabled())
        self.assertTrue(self.dialog.custom_model_classes_edit.isReadOnly())
        self.assertEqual(
            self.dialog.custom_model_classes_edit.text(), 'drone, bird')
        self.assertIn(
            'YOLO detect', self.dialog.custom_model_summary_label.text())
        self.assertIn(
            'Input Auto', self.dialog.custom_model_summary_label.text())
        self.assertIn(
            '320 × 320', self.dialog.custom_model_summary_label.text())
        self.assertIn(
            'checkpoint 8.3.1',
            self.dialog.custom_model_summary_label.text())
        params = self.dialog.get_params()
        self.assertEqual(params['mode'], MODE_CUSTOM_YOLO)
        self.assertEqual(params['classes'], ['drone', 'bird'])
        self.assertEqual(
            params['custom_model_path'], os.path.abspath(self.model_path))
        self.assertEqual(params['confidence_threshold'], 0.25)
        self.assertEqual(params['iou_threshold'], 0.70)
        self.assertNotIn('imgsz', params)
        self.assertFalse(hasattr(self.dialog, 'imgsz_spin'))

    def test_gpu_is_optional_and_cpu_remains_the_default(self):
        environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': True,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
        }

        def ready(info, mode):
            key = ('custom_yolo_cuda_ready'
                   if mode == MODE_CUSTOM_YOLO else 'cuda_ready')
            return bool(info.get(key))

        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    side_effect=ready):
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()

            cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
            self.assertTrue(
                self.dialog.device_combo.model().item(
                    cuda_index).isEnabled())
            self.assertEqual(
                self.dialog.device_combo.currentData(), DEVICE_CPU)
            self.assertIn(
                'NVIDIA Test GPU', self.dialog.device_status_label.text())

            self.dialog.device_combo.setCurrentIndex(cuda_index)
            self.assertEqual(
                self.dialog.get_params()['device'], DEVICE_CUDA)

            self.dialog.prepare({
                'classes': ['person'],
                'device': DEVICE_CUDA,
            }, False, [])
            self.assertEqual(
                self.dialog.get_params()['device'], DEVICE_CUDA)

    def test_unready_gpu_is_disabled_and_setup_command_is_only_copied(self):
        environment = {
            'cuda_ready': False,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
            'status': 'Installed PyTorch build has no CUDA runtime.',
        }
        setup_command = 'python -m pip install torch --index-url test'
        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    return_value=False), mock.patch(
                        'libs.auto_annotate_panel.build_gpu_setup_command',
                        return_value=setup_command):
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()
            self.dialog.prepare({
                'classes': ['person'],
                'device': DEVICE_CUDA,
            }, False, [])

            cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
            self.assertFalse(
                self.dialog.device_combo.model().item(
                    cuda_index).isEnabled())
            self.assertEqual(
                self.dialog.get_params()['device'], DEVICE_CPU)
            self.assertFalse(self.dialog.gpu_setup_button.isHidden())
            self.assertIn(
                'Installed PyTorch build has no CUDA runtime',
                self.dialog.device_status_label.text())

            self.assertEqual(
                self.dialog._gpu_setup_command, setup_command)
            self.dialog.copy_gpu_setup_command()
            self.assertEqual(
                QApplication.clipboard().text(), setup_command)
            self.assertIn(
                'Close labelimgx', self.dialog.device_status_label.text())

    def test_custom_yolo_requires_its_cuda_nms_support(self):
        environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
            'status': (
                'PyTorch CUDA is ready, but torchvision CUDA NMS is not.'),
        }

        def ready(info, mode):
            return bool(info.get(
                'custom_yolo_cuda_ready'
                if mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD)
                else 'cuda_ready'))

        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    side_effect=ready), mock.patch(
                        'libs.auto_annotate_panel.build_gpu_setup_command',
                        return_value='repair torchvision'):
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()
            cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
            self.dialog.device_combo.setCurrentIndex(cuda_index)
            self.assertEqual(
                self.dialog.device_combo.currentData(), DEVICE_CUDA)

            self.dialog.custom_model_button.click()

        self.assertEqual(
            self.dialog.device_combo.currentData(), DEVICE_CPU)
        self.assertFalse(
            self.dialog.device_combo.model().item(cuda_index).isEnabled())
        self.assertIn(
            'torchvision CUDA NMS',
            self.dialog.device_status_label.text())

    def test_yolo_world_requires_cuda_nms_support(self):
        environment = {
            'cuda_ready': True,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': True,
            'gpu_name': 'NVIDIA Test GPU',
            'status': (
                'PyTorch CUDA is ready, but torchvision CUDA NMS is not.'),
        }

        def ready(info, mode):
            return bool(info.get(
                'custom_yolo_cuda_ready'
                if mode in (MODE_CUSTOM_YOLO, MODE_YOLO_WORLD)
                else 'cuda_ready'))

        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    side_effect=ready), mock.patch(
                        'libs.auto_annotate_panel.build_gpu_setup_command',
                        return_value='repair torchvision') as build_command:
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()
            cuda_index = self.dialog.device_combo.findData(DEVICE_CUDA)
            self.assertTrue(
                self.dialog.device_combo.model().item(cuda_index).isEnabled())
            self.dialog.device_combo.setCurrentIndex(cuda_index)

            world_index = self.dialog.model_combo.findData(
                'yolov8s-worldv2')
            self.dialog.model_combo.setCurrentIndex(world_index)

        self.assertEqual(self.dialog.device_combo.currentData(), DEVICE_CPU)
        self.assertFalse(
            self.dialog.device_combo.model().item(cuda_index).isEnabled())
        build_command.assert_called_with(environment, MODE_YOLO_WORLD)

    def test_no_gpu_hardware_keeps_setup_action_hidden(self):
        environment = {
            'cuda_ready': False,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': False,
            'guide_url': 'https://pytorch.org/get-started/locally/',
        }
        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    return_value=False), mock.patch(
                        'libs.auto_annotate_panel.build_gpu_setup_command') \
                as build_command:
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()

        build_command.assert_not_called()
        self.assertTrue(self.dialog.gpu_setup_button.isHidden())
        self.assertIn(
            'No NVIDIA GPU detected',
            self.dialog.device_status_label.text())
        self.assertIn(
            'PyTorch guide', self.dialog.device_status_label.text())

    def test_detected_gpu_without_safe_command_links_official_guide(self):
        environment = {
            'cuda_ready': False,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': True,
            'status': 'NVIDIA driver details could not be determined.',
            'guide_url': 'https://pytorch.org/get-started/locally/',
        }
        with mock.patch(
                'libs.auto_annotate_panel.detect_compute_environment',
                return_value=environment), mock.patch(
                    'libs.auto_annotate_panel.is_gpu_ready',
                    return_value=False), mock.patch(
                        'libs.auto_annotate_panel.build_gpu_setup_command',
                        return_value=''):
            self.dialog.refresh_compute_environment()
            self.wait_for_compute_environment()

        self.assertTrue(self.dialog.gpu_setup_button.isHidden())
        self.assertIn(
            'NVIDIA driver details could not be determined',
            self.dialog.device_status_label.text())
        self.assertIn(
            'PyTorch guide', self.dialog.device_status_label.text())

    def test_custom_model_accepts_classes_metadata_key(self):
        info = self.valid_model_info()
        info.pop('names')
        info['classes'] = ['vehicle', 'pedestrian']
        with mock.patch(
                'libs.auto_annotate_panel.inspect_custom_yolo_model',
                return_value=info):
            self.dialog.custom_model_button.click()
            self.dialog.set_custom_model_path(self.model_path)

        self.assertEqual(
            self.dialog.get_params()['classes'],
            ['vehicle', 'pedestrian'])

    def test_browse_selects_only_pt_and_runs_inspection(self):
        with mock.patch(
                'libs.auto_annotate_panel.QFileDialog.getOpenFileName',
                return_value=(self.model_path, 'Ultralytics YOLO weights')), \
                mock.patch(
                    'libs.auto_annotate_panel.inspect_custom_yolo_model',
                    return_value=self.valid_model_info()) as inspect_model:
            self.dialog.custom_model_button.click()
            self.dialog.custom_model_browse_button.click()

        inspect_model.assert_called_once_with(os.path.abspath(self.model_path))
        self.assertEqual(
            self.dialog.custom_model_path_edit.text(),
            os.path.abspath(self.model_path))

    def test_prepare_restores_valid_custom_model_and_thresholds(self):
        params = {
            'mode': MODE_CUSTOM_YOLO,
            'classes': [],
            'model': 'tiny',
            'box_threshold': 0.35,
            'text_threshold': 0.25,
            'custom_model_path': self.model_path,
            'confidence_threshold': 0.31,
            'iou_threshold': 0.66,
        }
        with mock.patch(
                'libs.auto_annotate_panel.inspect_custom_yolo_model',
                return_value=self.valid_model_info()):
            self.dialog.prepare(params, True, ['fallback'])
        self.wait_for_compute_environment()

        restored = self.dialog.get_params()
        self.assertEqual(restored['mode'], MODE_CUSTOM_YOLO)
        self.assertEqual(restored['classes'], ['drone', 'bird'])
        self.assertEqual(restored['confidence_threshold'], 0.31)
        self.assertEqual(restored['iou_threshold'], 0.66)
        self.assertFalse(self.dialog.disable_button.isHidden())

    def test_invalid_custom_models_prohibit_apply_and_batch(self):
        cases = (
            ({'task': 'segment', 'names': ['drone']},
             None, 'Only YOLO detection models'),
            ({'task': 'detect', 'names': []},
             None, 'no class names'),
            ({'task': 'detect', 'names': ['drone', 'Drone']},
             None, 'duplicate class names'),
            (None, RuntimeError('ultralytics is not installed'),
             'ultralytics is not installed'),
        )
        self.dialog.custom_model_button.click()
        for info, error, expected_message in cases:
            with self.subTest(expected_message=expected_message):
                patcher = mock.patch(
                    'libs.auto_annotate_panel.inspect_custom_yolo_model')
                with patcher as inspect_model:
                    if error is not None:
                        inspect_model.side_effect = error
                    else:
                        inspect_model.return_value = info
                    self.dialog.set_custom_model_path(self.model_path)

                self.assertFalse(self.dialog.apply_button.isEnabled())
                self.assertFalse(self.dialog.batch_button.isEnabled())
                self.assertIn(
                    expected_message,
                    self.dialog.custom_model_error_label.text())
                self.assertEqual(self.dialog.get_params()['classes'], [])

    def test_wrong_extension_is_rejected_without_inspection(self):
        wrong_path = os.path.join(self.temp_dir.name, 'custom.onnx')
        with open(wrong_path, 'wb') as stream:
            stream.write(b'not a pt file')
        with mock.patch(
                'libs.auto_annotate_panel.inspect_custom_yolo_model') \
                as inspect_model:
            self.dialog.custom_model_button.click()
            self.dialog.set_custom_model_path(wrong_path)

        inspect_model.assert_not_called()
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertFalse(self.dialog.batch_button.isEnabled())
        self.assertIn(
            '.pt model files', self.dialog.custom_model_error_label.text())

    def test_batch_context_and_model_validation_are_both_respected(self):
        self.dialog.batch_button.setEnabled(False)
        with mock.patch(
                'libs.auto_annotate_panel.inspect_custom_yolo_model',
                return_value=self.valid_model_info()):
            self.dialog.custom_model_button.click()
            self.dialog.set_custom_model_path(self.model_path)
        self.assertFalse(self.dialog.batch_button.isEnabled())

        self.dialog.batch_button.setEnabled(True)
        self.assertTrue(self.dialog.batch_button.isEnabled())

    def test_empty_classes_shows_inline_error_without_closing(self):
        self.dialog.prepare({}, False, [])
        self.wait_for_compute_environment()
        self.dialog.show()
        self.dialog.apply_button.click()
        self.app.processEvents()

        self.assertTrue(self.dialog.isVisible())
        self.assertEqual(
            self.dialog.classes_error_label.text(),
            'Enter at least one class.')
        self.assertEqual(self.dialog.result(), QDialog.Rejected)

        self.dialog.classes_edit.setText('person')
        self.assertEqual(self.dialog.classes_error_label.text(), '')
        self.dialog.apply_button.click()
        self.assertEqual(self.dialog.result(), QDialog.Accepted)

    def test_cancel_and_disable_have_distinct_results(self):
        self.dialog.prepare({'classes': ['person']}, True, [])
        self.wait_for_compute_environment()
        self.dialog.show()
        self.dialog.cancel_button.click()
        self.assertEqual(self.dialog.result(), QDialog.Rejected)

        self.dialog.prepare({'classes': ['person']}, True, [])
        self.wait_for_compute_environment()
        self.dialog.show()
        self.dialog.disable_button.click()
        self.assertEqual(self.dialog.result(), DISABLE_RESULT)
        self.assertEqual(
            AutoAnnotateConfigDialog.DISABLE_RESULT, DISABLE_RESULT)

    def test_batch_annotate_validates_classes_and_has_distinct_result(self):
        self.dialog.prepare({}, False, [])
        self.wait_for_compute_environment()
        self.dialog.show()
        self.dialog.batch_button.click()
        self.app.processEvents()

        self.assertTrue(self.dialog.isVisible())
        self.assertEqual(
            self.dialog.classes_error_label.text(),
            'Enter at least one class.')
        self.assertEqual(self.dialog.result(), QDialog.Rejected)

        self.dialog.classes_edit.setText('person')
        self.dialog.batch_button.click()
        self.assertEqual(self.dialog.result(), BATCH_RESULT)
        self.assertEqual(
            AutoAnnotateConfigDialog.BATCH_RESULT, BATCH_RESULT)


class TestBatchAnnotateProgressDialog(TestCase):

    app = None

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = BatchAnnotateProgressDialog()

    def tearDown(self):
        self.dialog.finish()
        self.dialog.close()

    def test_begin_is_application_modal_and_reports_progress(self):
        self.dialog.begin(5)
        self.app.processEvents()

        self.assertTrue(self.dialog.isModal())
        self.assertEqual(
            self.dialog.windowModality(), Qt.ApplicationModal)
        self.assertTrue(self.dialog.running)
        self.assertEqual(self.dialog.progress_bar.minimum(), 0)
        self.assertEqual(self.dialog.progress_bar.maximum(), 5)
        self.assertEqual(self.dialog.progress_bar.value(), 0)

        self.dialog.set_progress(2, 5, 'folder/sample.jpg', 3)
        self.assertEqual(self.dialog.progress_bar.value(), 2)
        self.assertEqual(self.dialog.summary_label.text(), '2 of 5 images')
        self.assertEqual(
            self.dialog.current_label.text(), 'sample.jpg — 3 box(es)')

    def test_cancel_emits_once_and_dialog_stays_open_until_finish(self):
        requests = []
        self.dialog.cancel_requested.connect(lambda: requests.append(True))
        self.dialog.begin(3)
        self.app.processEvents()

        self.dialog.cancel_button.click()
        self.app.processEvents()
        self.assertEqual(requests, [True])
        self.assertTrue(self.dialog.cancellation_requested)
        self.assertFalse(self.dialog.cancel_button.isEnabled())
        self.assertEqual(self.dialog.cancel_button.text(), 'Cancelling…')
        cancelling_text = self.dialog.current_label.text()
        self.dialog.set_progress(1, 3, 'folder/sample.jpg', 2)
        self.dialog.set_status('This must not replace cancellation status')
        self.assertEqual(self.dialog.current_label.text(), cancelling_text)

        self.dialog.close()
        self.dialog.reject()
        self.app.processEvents()
        self.assertTrue(self.dialog.isVisible())
        self.assertTrue(self.dialog.running)

        self.dialog.finish()
        self.app.processEvents()
        self.assertFalse(self.dialog.running)
        self.assertFalse(self.dialog.isVisible())

    def test_failed_image_uses_concise_status(self):
        self.dialog.begin(2)
        self.dialog.set_progress(1, 2, 'folder/bad.png', -1)
        self.assertEqual(self.dialog.current_label.text(), 'bad.png — failed')

    def test_progress_dialog_can_be_reused_for_another_batch(self):
        self.dialog.begin(2)
        self.dialog.set_progress(2, 2, 'done.png', 1)
        self.dialog.finish()

        self.dialog.begin(4)
        self.app.processEvents()

        self.assertTrue(self.dialog.running)
        self.assertTrue(self.dialog.isVisible())
        self.assertEqual(self.dialog.progress_bar.maximum(), 4)
        self.assertEqual(self.dialog.progress_bar.value(), 0)

    def test_terminal_state_disables_cancel_without_closing(self):
        requests = []
        self.dialog.cancel_requested.connect(lambda: requests.append(True))
        self.dialog.begin(2)

        self.dialog.mark_finishing()
        self.dialog.cancel_button.click()
        self.app.processEvents()

        self.assertTrue(self.dialog.finishing)
        self.assertFalse(self.dialog.cancel_button.isEnabled())
        self.assertTrue(self.dialog.isVisible())
        self.assertEqual(requests, [])
