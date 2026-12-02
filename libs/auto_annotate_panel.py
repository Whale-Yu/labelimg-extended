# -*- coding: utf-8 -*-
"""Dialogs for zero-shot pre-annotation configuration and batch progress."""

import os

try:
    from PyQt5.QtCore import Qt, pyqtSignal
    from PyQt5.QtWidgets import (
        QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout,
        QLabel, QLineEdit, QProgressBar, QPushButton, QVBoxLayout)
except ImportError:
    from PyQt4.QtCore import Qt, pyqtSignal
    from PyQt4.QtGui import (
        QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout,
        QLabel, QLineEdit, QProgressBar, QPushButton, QVBoxLayout)

from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_MODEL, DEFAULT_TEXT_THRESHOLD,
    ZERO_SHOT_MODELS)


DISABLE_RESULT = 2
BATCH_RESULT = 3

_MODEL_LABELS = {
    'tiny': 'Grounding DINO tiny (fast, default)',
    'base': 'Grounding DINO base (more accurate)',
}


def _classes_from_text(text):
    normalized = text.replace(u'；', u',').replace(u';', u',').replace(
        u'，', u',')
    return [part.strip() for part in normalized.split(',') if part.strip()]


class AutoAnnotateConfigDialog(QDialog):
    """Configure AI pre-annotation without starting an inference job."""

    DISABLE_RESULT = DISABLE_RESULT
    BATCH_RESULT = BATCH_RESULT

    def __init__(self, parent=None):
        super(AutoAnnotateConfigDialog, self).__init__(parent)
        self.setWindowTitle(u'AI Pre-annotator Configuration')
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setStyleSheet(
            u'QDialog { background-color: #f3f6fb; }'
            u'QLabel#dialogTitle { color: #263b52; font-size: 20px; '
            u'font-weight: bold; }'
            u'QLabel#sectionLabel { color: #34495e; font-weight: bold; }'
            u'QLineEdit, QComboBox, QDoubleSpinBox { background: white; '
            u'border: 1px solid #cbd5e1; border-radius: 4px; padding: 5px; }'
            u'QPushButton#selectedMode { background-color: #6c63d9; '
            u'color: white; border: 1px solid #5b52ca; border-radius: 5px; '
            u'padding: 8px; font-weight: bold; }'
            u'QPushButton#customMode { padding: 8px; }'
            u'QPushButton#applyButton { background-color: #6c63d9; '
            u'color: white; border: none; border-radius: 4px; padding: 7px 18px; '
            u'font-weight: bold; }'
            u'QPushButton#batchButton { color: #5b52ca; '
            u'border: 1px solid #6c63d9; border-radius: 4px; '
            u'padding: 6px 14px; font-weight: bold; }'
            u'QPushButton#disableButton { color: #475569; }'
            u'QLabel#errorLabel { color: #b42318; }')

        title_label = QLabel(u'AI Pre-annotator Configuration')
        title_label.setObjectName(u'dialogTitle')

        mode_label = QLabel(u'Annotation Mode')
        mode_label.setObjectName(u'sectionLabel')
        self.zero_shot_button = QPushButton(u'Zero-shot Detection')
        self.zero_shot_button.setObjectName(u'selectedMode')
        self.zero_shot_button.setCheckable(True)
        self.zero_shot_button.setChecked(True)
        self.zero_shot_button.clicked.connect(
            lambda _checked=False: self.zero_shot_button.setChecked(True))
        self.custom_model_button = QPushButton(u'Custom Model')
        self.custom_model_button.setObjectName(u'customMode')
        self.custom_model_button.setEnabled(False)
        self.custom_model_button.setToolTip(u'Coming soon')
        self.custom_model_hint = QLabel(u'Coming soon')
        self.custom_model_hint.setStyleSheet(u'color: #7b8794;')

        zero_mode_layout = QVBoxLayout()
        zero_mode_layout.setContentsMargins(0, 0, 0, 0)
        zero_mode_layout.addWidget(self.zero_shot_button)
        zero_mode_layout.addWidget(QLabel(u''))
        custom_mode_layout = QVBoxLayout()
        custom_mode_layout.setContentsMargins(0, 0, 0, 0)
        custom_mode_layout.addWidget(self.custom_model_button)
        custom_mode_layout.addWidget(self.custom_model_hint)
        mode_layout = QHBoxLayout()
        mode_layout.addLayout(zero_mode_layout, 1)
        mode_layout.addLayout(custom_mode_layout, 1)

        self.classes_edit = QLineEdit()
        self.classes_edit.setPlaceholderText(u'person, car, dog')
        self.classes_edit.setToolTip(
            u'Comma-separated class names to detect')
        self.classes_error_label = QLabel()
        self.classes_error_label.setObjectName(u'errorLabel')
        self.classes_error_label.setVisible(False)
        self.classes_edit.textChanged.connect(self._clear_classes_error)

        self.model_combo = QComboBox()
        for model_key in sorted(ZERO_SHOT_MODELS):
            self.model_combo.addItem(
                _MODEL_LABELS.get(model_key, model_key), model_key)

        self.box_threshold_spin = QDoubleSpinBox()
        self.box_threshold_spin.setRange(0.05, 0.95)
        self.box_threshold_spin.setSingleStep(0.05)
        self.box_threshold_spin.setDecimals(2)
        self.box_threshold_spin.setValue(DEFAULT_BOX_THRESHOLD)

        self.text_threshold_spin = QDoubleSpinBox()
        self.text_threshold_spin.setRange(0.05, 0.95)
        self.text_threshold_spin.setSingleStep(0.05)
        self.text_threshold_spin.setDecimals(2)
        self.text_threshold_spin.setValue(DEFAULT_TEXT_THRESHOLD)

        fields_layout = QFormLayout()
        fields_layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        fields_layout.addRow(u'Classes', self.classes_edit)
        fields_layout.addRow(u'', self.classes_error_label)
        fields_layout.addRow(u'Open-vocabulary model', self.model_combo)
        fields_layout.addRow(u'Box threshold', self.box_threshold_spin)
        fields_layout.addRow(u'Text threshold', self.text_threshold_spin)

        self.disable_button = QPushButton(u'Disable')
        self.disable_button.setObjectName(u'disableButton')
        self.disable_button.setToolTip(
            u'Disable future runs; pending annotations are kept')
        self.cancel_button = QPushButton(u'Cancel')
        self.batch_button = QPushButton(u'Batch Annotate')
        self.batch_button.setObjectName(u'batchButton')
        self.batch_button.setToolTip(
            u'Apply these settings and annotate every unlabeled image. '
            u'Existing annotations are not overwritten')
        self.apply_button = QPushButton(u'Apply')
        self.apply_button.setObjectName(u'applyButton')
        self.apply_button.setDefault(True)
        self.disable_button.clicked.connect(
            lambda: self.done(DISABLE_RESULT))
        self.cancel_button.clicked.connect(self.reject)
        self.batch_button.clicked.connect(self._batch)
        self.apply_button.clicked.connect(self._apply)

        buttons_layout = QHBoxLayout()
        buttons_layout.addWidget(self.disable_button)
        buttons_layout.addStretch(1)
        buttons_layout.addWidget(self.cancel_button)
        buttons_layout.addWidget(self.batch_button)
        buttons_layout.addWidget(self.apply_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        layout.addWidget(title_label)
        layout.addWidget(mode_label)
        layout.addLayout(mode_layout)
        layout.addLayout(fields_layout)
        layout.addSpacing(6)
        layout.addLayout(buttons_layout)

    @staticmethod
    def _normalise_classes(value):
        if isinstance(value, str):
            return _classes_from_text(value)
        if isinstance(value, (list, tuple)):
            return [
                str(item).strip() for item in value
                if str(item).strip()
            ]
        return []

    def prepare(self, params, configured, fallback_classes):
        """Populate the dialog for one use without applying any changes."""
        params = params if isinstance(params, dict) else {}
        classes = self._normalise_classes(params.get('classes'))
        if not classes:
            classes = self._normalise_classes(fallback_classes)
        self.classes_edit.setText(u', '.join(classes))

        model = params.get('model', DEFAULT_MODEL)
        model_index = self.model_combo.findData(model)
        if model_index < 0:
            model_index = self.model_combo.findData(DEFAULT_MODEL)
        if model_index >= 0:
            self.model_combo.setCurrentIndex(model_index)

        try:
            box_threshold = float(params.get(
                'box_threshold', DEFAULT_BOX_THRESHOLD))
        except (TypeError, ValueError):
            box_threshold = DEFAULT_BOX_THRESHOLD
        try:
            text_threshold = float(params.get(
                'text_threshold', DEFAULT_TEXT_THRESHOLD))
        except (TypeError, ValueError):
            text_threshold = DEFAULT_TEXT_THRESHOLD
        self.box_threshold_spin.setValue(box_threshold)
        self.text_threshold_spin.setValue(text_threshold)

        self.disable_button.setVisible(bool(configured))
        self.zero_shot_button.setChecked(True)
        self._clear_classes_error()
        self.setResult(QDialog.Rejected)

    def get_params(self):
        return {
            'classes': _classes_from_text(self.classes_edit.text()),
            'model': self.model_combo.currentData(),
            'box_threshold': self.box_threshold_spin.value(),
            'text_threshold': self.text_threshold_spin.value(),
        }

    def _clear_classes_error(self, _text=None):
        self.classes_error_label.clear()
        self.classes_error_label.setVisible(False)

    def _validate_classes(self):
        if not _classes_from_text(self.classes_edit.text()):
            self.classes_error_label.setText(u'Enter at least one class.')
            self.classes_error_label.setVisible(True)
            self.classes_edit.setFocus()
            return False
        return True

    def _apply(self):
        if not self._validate_classes():
            return
        self.accept()

    def _batch(self):
        if not self._validate_classes():
            return
        self.done(BATCH_RESULT)


class BatchAnnotateProgressDialog(QDialog):
    """Application-modal progress for a batch that owns the dataset UI."""

    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        super(BatchAnnotateProgressDialog, self).__init__(parent)
        self._running = False
        self._cancel_requested = False
        self._finishing = False
        self.setWindowTitle(u'Batch Annotate')
        self.setWindowModality(Qt.ApplicationModal)
        self.setModal(True)
        self.setMinimumWidth(460)

        title = QLabel(u'Batch annotation in progress')
        title.setStyleSheet(
            u'font-size: 16px; font-weight: bold; color: #263b52;')
        self.summary_label = QLabel(u'0 of 0 images')
        self.summary_label.setStyleSheet(u'color: #475569;')
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.current_label = QLabel(u'Preparing batch…')
        self.current_label.setWordWrap(True)
        self.current_label.setStyleSheet(u'color: #475569;')
        self.cancel_button = QPushButton(u'Cancel Batch')
        self.cancel_button.clicked.connect(self.request_cancel)

        button_layout = QHBoxLayout()
        button_layout.addStretch(1)
        button_layout.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.current_label)
        layout.addLayout(button_layout)

    @property
    def running(self):
        return self._running

    @property
    def cancellation_requested(self):
        return self._cancel_requested

    @property
    def finishing(self):
        return self._finishing

    def begin(self, total):
        """Reset and show the modal progress window for ``total`` images."""
        total = max(0, int(total))
        self._running = True
        self._cancel_requested = False
        self._finishing = False
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(u'%v / {}'.format(total))
        self.summary_label.setText(u'0 of {} images'.format(total))
        self.current_label.setText(u'Preparing batch…')
        self.cancel_button.setText(u'Cancel Batch')
        self.cancel_button.setEnabled(True)
        self.show()
        self.raise_()

    def set_progress(self, completed, total, image_path, box_count):
        total = max(0, int(total))
        completed = max(0, min(int(completed), total))
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(completed)
        self.progress_bar.setFormat(u'%v / {}'.format(total))
        self.summary_label.setText(
            u'{} of {} images'.format(completed, total))
        if self._cancel_requested:
            return
        filename = os.path.basename(image_path) if image_path else u''
        if box_count < 0:
            detail = u'{} — failed'.format(filename)
        else:
            detail = u'{} — {} box(es)'.format(filename, box_count)
        self.current_label.setText(detail)

    def set_status(self, text):
        if self._cancel_requested:
            return
        self.current_label.setText(text)

    def request_cancel(self):
        if (not self._running or self._cancel_requested or
                self._finishing):
            return
        self._cancel_requested = True
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText(u'Cancelling…')
        self.current_label.setText(
            u'Cancelling after the current image…')
        self.cancel_requested.emit()

    def mark_finishing(self):
        """Keep the window modal while terminal handlers finalize the UI."""
        if not self._running or self._finishing:
            return
        self._finishing = True
        self.cancel_button.setEnabled(False)
        if not self._cancel_requested:
            self.current_label.setText(u'Finishing batch…')

    def finish(self):
        """Close only after the worker thread has actually stopped."""
        self._running = False
        self._finishing = False
        self.cancel_button.setEnabled(False)
        self.accept()

    def reject(self):
        if self._running:
            return
        super(BatchAnnotateProgressDialog, self).reject()

    def closeEvent(self, event):
        if self._running:
            event.ignore()
            return
        super(BatchAnnotateProgressDialog, self).closeEvent(event)
