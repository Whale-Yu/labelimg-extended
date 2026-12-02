from unittest import TestCase

from PyQt5.QtWidgets import QApplication, QDialog

from libs.auto_annotate_panel import (
    DISABLE_RESULT, AutoAnnotateConfigDialog)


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
