from unittest import TestCase

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QDialog

from libs.auto_annotate_panel import (
    BATCH_RESULT, DISABLE_RESULT, AutoAnnotateConfigDialog,
    BatchAnnotateProgressDialog)


class TestAutoAnnotateConfigDialog(TestCase):

    app = None

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = AutoAnnotateConfigDialog()

    def tearDown(self):
        self.dialog.close()

    def test_layout_has_selected_zero_shot_and_disabled_custom_mode(self):
        self.assertEqual(
            self.dialog.windowTitle(),
            'AI Pre-annotator Configuration')
        self.assertTrue(self.dialog.zero_shot_button.isChecked())
        self.assertTrue(self.dialog.zero_shot_button.isEnabled())
        self.assertFalse(self.dialog.custom_model_button.isEnabled())
        self.assertEqual(
            self.dialog.custom_model_button.toolTip(), 'Coming soon')

    def test_prepare_uses_fallback_classes_and_default_values(self):
        self.dialog.prepare({}, False, ['person', 'car'])

        self.assertTrue(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.classes_edit.text(), 'person, car')
        params = self.dialog.get_params()
        self.assertEqual(params['classes'], ['person', 'car'])
        self.assertEqual(params['model'], 'tiny')

    def test_prepare_restores_params_and_shows_disable_when_configured(self):
        expected = {
            'classes': ['drone', 'bird'],
            'model': 'base',
            'box_threshold': 0.4,
            'text_threshold': 0.3,
        }
        self.dialog.prepare(expected, True, ['fallback'])

        self.assertFalse(self.dialog.disable_button.isHidden())
        self.assertEqual(self.dialog.get_params(), expected)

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
