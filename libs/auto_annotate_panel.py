# -*- coding: utf-8 -*-
"""Dock panel for the auto-annotation approval workflow.

Runs zero-shot detection for the current image and lists the detected
boxes as proposals. Every proposal defaults to checked; the user
approves the checked ones (they become real annotations) or discards
them. Nothing is written to the label files until the user explicitly
clicks "Approve Checked".
"""

try:
    from PyQt5.QtCore import Qt, pyqtSignal
    from PyQt5.QtWidgets import (
        QAbstractItemView, QComboBox, QDoubleSpinBox, QHBoxLayout,
        QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
        QTableWidgetItem, QVBoxLayout, QWidget)
except ImportError:
    from PyQt4.QtCore import Qt, pyqtSignal
    from PyQt4.QtGui import (
        QAbstractItemView, QComboBox, QDoubleSpinBox, QHBoxLayout,
        QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
        QTableWidgetItem, QVBoxLayout, QWidget)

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
    """Configure + run detection, review the proposals, approve."""

    run_requested = pyqtSignal(dict)
    batch_requested = pyqtSignal(dict)
    cancel_requested = pyqtSignal()
    approve_requested = pyqtSignal(list)
    approve_next_requested = pyqtSignal(list)
    discard_requested = pyqtSignal()
    review_requested = pyqtSignal()
    review_next_requested = pyqtSignal()
    proposal_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super(AutoAnnotatePanel, self).__init__(parent)
        self._updating = False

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
            u'Minimum box confidence / 框置信度阈值 (lower = more proposals)')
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

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [u'Approve / 采纳', u'Class / 类名', u'Score / 置信度',
             u'Box (x, y, w, h) / 位置'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        if hasattr(header, 'setSectionResizeMode'):
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.Stretch)
            header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        else:
            header.setResizeMode(0, QHeaderView.ResizeToContents)
            header.setResizeMode(1, QHeaderView.Stretch)
            header.setResizeMode(2, QHeaderView.ResizeToContents)
            header.setResizeMode(3, QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(120)

        self.approve_button = QPushButton(u'Approve Checked / 采纳勾选')
        self.approve_next_button = QPushButton(
            u'Approve + Save + Next / 采纳保存并下一张')
        self.discard_button = QPushButton(u'Discard All / 全部丢弃')
        self.review_button = QPushButton(
            u'Confirm Image Reviewed / 确认本图已审核')
        self.review_next_button = QPushButton(
            u'Confirm + Next / 确认审核并下一张')
        self.review_button.setToolTip(
            u'After checking and editing every box, mark this AI result as '
            u'a reviewed annotation.')
        self.approve_button.setEnabled(False)
        self.approve_next_button.setEnabled(False)
        self.discard_button.setEnabled(False)
        self.review_button.setEnabled(False)
        self.review_next_button.setEnabled(False)
        action_layout = QHBoxLayout()
        action_layout.addWidget(self.approve_button, 1)
        action_layout.addWidget(self.approve_next_button, 1)
        action_layout.addWidget(self.discard_button, 1)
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
        layout.addWidget(self.table, 1)
        layout.addLayout(action_layout)
        layout.addLayout(review_layout)

        self.run_button.clicked.connect(self._emit_run)
        self.batch_button.clicked.connect(self._emit_batch)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.approve_button.clicked.connect(self._emit_approve)
        self.approve_next_button.clicked.connect(self._emit_approve_next)
        self.discard_button.clicked.connect(self.discard_requested.emit)
        self.review_button.clicked.connect(self.review_requested.emit)
        self.review_next_button.clicked.connect(
            self.review_next_requested.emit)
        self.table.itemSelectionChanged.connect(
            self._on_selection_changed)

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

    def _emit_approve(self):
        self.approve_requested.emit(self.checked_indices())

    def _emit_approve_next(self):
        self.approve_next_requested.emit(self.checked_indices())

    def _on_selection_changed(self):
        if self._updating:
            return
        row = self.table.currentRow()
        if 0 <= row < self.table.rowCount():
            self.proposal_selected.emit(row)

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
        """Toggle Run/Cancel only; approval buttons follow set_proposals."""
        self.run_button.setEnabled(not running)
        self.batch_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)

    def set_review_pending(self, pending):
        self.review_button.setEnabled(bool(pending))
        self.review_next_button.setEnabled(bool(pending))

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

    def set_proposals(self, records, checked_rows=None):
        """Show one table row per proposal record (all checked).

        ``records`` is the main window's ordered proposal list, so row
        indices here match indices there.
        ``checked_rows`` can preserve an explicit review state; when it is
        omitted, new detections default to checked.
        """
        checked_rows = (set(range(len(records))) if checked_rows is None
                        else set(checked_rows))
        self._updating = True
        try:
            self.table.setRowCount(len(records))
            for row, record in enumerate(records):
                check_item = QTableWidgetItem()
                check_item.setFlags(
                    Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                check_item.setCheckState(
                    Qt.Checked if row in checked_rows else Qt.Unchecked)
                check_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, 0, check_item)
                self.table.setItem(row, 1, QTableWidgetItem(record['label']))
                score_item = QTableWidgetItem(
                    u'{:.2f}'.format(record['score']))
                score_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, 2, score_item)
                x1, y1, x2, y2 = record['box']
                box_item = QTableWidgetItem(
                    u'{:.0f}, {:.0f}, {:.0f} × {:.0f}'.format(
                        x1, y1, x2 - x1, y2 - y1))
                box_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, 3, box_item)
        finally:
            self._updating = False
        self.table.setEnabled(bool(records))
        self.approve_button.setEnabled(bool(records))
        self.approve_next_button.setEnabled(bool(records))
        self.discard_button.setEnabled(bool(records))

    def checked_indices(self):
        """Row indices whose Approve checkbox is ticked."""
        checked = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                checked.append(row)
        return checked

    def clear(self):
        self._updating = True
        try:
            self.table.setRowCount(0)
        finally:
            self._updating = False
        self.table.setEnabled(False)
        self.approve_button.setEnabled(False)
        self.approve_next_button.setEnabled(False)
        self.discard_button.setEnabled(False)
        self.proposal_selected.emit(-1)
