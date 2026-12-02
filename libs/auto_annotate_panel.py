# -*- coding: utf-8 -*-
"""Dock panel for editable zero-shot annotation and image review."""

try:
    from PyQt5.QtCore import pyqtSignal
    from PyQt5.QtWidgets import (
        QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QVBoxLayout, QWidget)
except ImportError:
    from PyQt4.QtCore import pyqtSignal
    from PyQt4.QtGui import (
        QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QVBoxLayout, QWidget)

from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_TEXT_THRESHOLD, ZERO_SHOT_MODELS)

_MODEL_LABELS = {
    'tiny': 'Grounding DINO tiny (fast, default)',
    'base': 'Grounding DINO base (more accurate)',
}


def _classes_from_text(text):
    normalized = text.replace(u'；', u',').replace(u';', u',').replace(
        u'，', u',')
    return [part.strip() for part in normalized.split(',') if part.strip()]


class AutoAnnotatePanel(QWidget):
    """Configure detection and approve the edited image as a whole."""

    run_requested = pyqtSignal(dict)
    batch_requested = pyqtSignal(dict)
    cancel_requested = pyqtSignal()
    review_requested = pyqtSignal()
    review_next_requested = pyqtSignal()

    def __init__(self, parent=None):
        super(AutoAnnotatePanel, self).__init__(parent)
        self._running = False
        self._review_pending = False

        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText(
            u'person, car, dog  (comma separated / 逗号分隔类名)')
        prompt_layout = QHBoxLayout()
        prompt_layout.addWidget(QLabel(u'Classes / 类名'))
        prompt_layout.addWidget(self.prompt_edit, 1)

        self.model_combo = QComboBox()
        for model_key in sorted(ZERO_SHOT_MODELS):
            self.model_combo.addItem(
                _MODEL_LABELS.get(model_key, model_key), model_key)
        self.box_threshold_spin = QDoubleSpinBox()
        self.box_threshold_spin.setRange(0.05, 0.95)
        self.box_threshold_spin.setSingleStep(0.05)
        self.box_threshold_spin.setDecimals(2)
        self.box_threshold_spin.setValue(DEFAULT_BOX_THRESHOLD)
        self.box_threshold_spin.setToolTip(
            u'Minimum box confidence / 框置信度阈值 (lower = more boxes)')
        self.text_threshold_spin = QDoubleSpinBox()
        self.text_threshold_spin.setRange(0.05, 0.95)
        self.text_threshold_spin.setSingleStep(0.05)
        self.text_threshold_spin.setDecimals(2)
        self.text_threshold_spin.setValue(DEFAULT_TEXT_THRESHOLD)
        self.text_threshold_spin.setToolTip(
            u'Minimum text match / 文本匹配阈值')
        params_layout = QHBoxLayout()
        params_layout.addWidget(self.model_combo, 1)
        params_layout.addWidget(QLabel(u'Box'))
        params_layout.addWidget(self.box_threshold_spin)
        params_layout.addWidget(QLabel(u'Text'))
        params_layout.addWidget(self.text_threshold_spin)

        self.run_button = QPushButton(u'Run Detection / 运行检测')
        self.batch_button = QPushButton(
            u'Batch Unannotated / 批量标注未标注图片')
        self.batch_button.setToolTip(
            u'Run on every unannotated image in the current file list. '
            u'Results are saved as AI Pending and must be reviewed.')
        self.cancel_button = QPushButton(u'Cancel / 取消')
        self.cancel_button.setEnabled(False)
        run_layout = QHBoxLayout()
        run_layout.addWidget(self.run_button, 1)
        run_layout.addWidget(self.batch_button, 1)
        run_layout.addWidget(self.cancel_button)

        self.status_label = QLabel(u'Open an image, then run detection.')
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet('color: #616161;')

        self.workflow_hint = QLabel(
            u'Dashed boxes are editable AI-pending annotations. Move, resize, '
            u'delete or add boxes, then approve the whole image. / 虚线框可直接'
            u'调整、删除或补标，完成后审核整张图片。')
        self.workflow_hint.setWordWrap(True)
        self.workflow_hint.setStyleSheet(
            u'padding: 5px; color: #7f3f00; background-color: #fff8e1;')

        self.review_button = QPushButton(
            u'Approve Image / 审核通过')
        self.review_next_button = QPushButton(
            u'Approve + Next / 审核并下一张')
        self.review_button.setToolTip(
            u'Save current edits and mark the whole image as reviewed.')
        self.review_button.setEnabled(False)
        self.review_next_button.setEnabled(False)
        review_layout = QHBoxLayout()
        review_layout.addWidget(self.review_button, 1)
        review_layout.addWidget(self.review_next_button, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(prompt_layout)
        layout.addLayout(params_layout)
        layout.addLayout(run_layout)
        layout.addWidget(self.status_label)
        layout.addWidget(self.workflow_hint)
        layout.addLayout(review_layout)
        layout.addStretch(1)

        self.run_button.clicked.connect(self._emit_run)
        self.batch_button.clicked.connect(self._emit_batch)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.review_button.clicked.connect(self.review_requested.emit)
        self.review_next_button.clicked.connect(
            self.review_next_requested.emit)

    def _emit_run(self):
        classes = _classes_from_text(self.prompt_edit.text())
        self.run_requested.emit({
            'classes': classes,
            'model': self.model_combo.currentData(),
            'box_threshold': self.box_threshold_spin.value(),
            'text_threshold': self.text_threshold_spin.value(),
        })

    def _emit_batch(self):
        self.batch_requested.emit(self.get_params())

    def get_params(self):
        return {
            'classes': _classes_from_text(self.prompt_edit.text()),
            'model': self.model_combo.currentData(),
            'box_threshold': self.box_threshold_spin.value(),
            'text_threshold': self.text_threshold_spin.value(),
        }

    def set_prompts(self, classes):
        """Prefill the classes field (e.g. from the label history)."""
        self.prompt_edit.setText(u', '.join(classes))

    def set_running(self, running):
        """Prevent review while inference is still changing the image."""
        self._running = bool(running)
        self.run_button.setEnabled(not running)
        self.batch_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.review_button.setEnabled(
            self._review_pending and not self._running)
        self.review_next_button.setEnabled(
            self._review_pending and not self._running)

    def set_review_pending(self, pending):
        self._review_pending = bool(pending)
        self.review_button.setEnabled(
            self._review_pending and not self._running)
        self.review_next_button.setEnabled(
            self._review_pending and not self._running)

    def set_status(self, text, state='neutral'):
        colors = {
            'neutral': '#616161',
            'success': '#1b5e20',
            'warning': '#e65100',
            'error': '#b71c1c',
        }
        self.status_label.setStyleSheet(
            'color: {}; font-weight: {};'.format(
                colors.get(state, colors['neutral']),
                'bold' if state != 'neutral' else 'normal'))
        self.status_label.setText(text)

    def clear(self):
        """Compatibility hook; editable annotations live on the canvas."""
        return None
