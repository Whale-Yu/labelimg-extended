import os
import tempfile
from unittest import TestCase, mock

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QDialog

from libs.auto_annotate_panel import (
    BATCH_RESULT, DISABLE_RESULT, MODE_CUSTOM_YOLO, MODE_ZERO_SHOT,
    AutoAnnotateConfigDialog, BatchAnnotateProgressDialog)


class TestAutoAnnotateConfigDialog(TestCase):

    app = None

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = AutoAnnotateConfigDialog()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.model_path = os.path.join(self.temp_dir.name, 'custom.pt')
        with open(self.model_path, 'wb') as stream:
            stream.write(b'test checkpoint placeholder')

    def tearDown(self):
        self.dialog.close()
        self.temp_dir.cleanup()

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

    def test_prepare_uses_fallback_classes_and_default_values(self):
        self.dialog.prepare({}, False, ['person', 'car'])

        self.assertTrue(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.classes_edit.text(), 'person, car')
        params = self.dialog.get_params()
        self.assertEqual(params['classes'], ['person', 'car'])
        self.assertEqual(params['model'], 'tiny')
        self.assertEqual(params['mode'], MODE_ZERO_SHOT)
        self.assertEqual(params['custom_model_path'], '')
        self.assertEqual(params['confidence_threshold'], 0.25)
        self.assertEqual(params['iou_threshold'], 0.70)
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
        }
        self.dialog.prepare(expected, True, ['fallback'])

        self.assertFalse(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.get_params(), expected)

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
        self.dialog.show()
        self.dialog.cancel_button.click()
        self.assertEqual(self.dialog.result(), QDialog.Rejected)

        self.dialog.prepare({'classes': ['person']}, True, [])
        self.dialog.show()
        self.dialog.disable_button.click()
        self.assertEqual(self.dialog.result(), DISABLE_RESULT)
        self.assertEqual(
            AutoAnnotateConfigDialog.DISABLE_RESULT, DISABLE_RESULT)

    def test_batch_annotate_validates_classes_and_has_distinct_result(self):
        self.dialog.prepare({}, False, [])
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
