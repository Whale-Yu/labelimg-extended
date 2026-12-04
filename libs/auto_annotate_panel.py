# -*- coding: utf-8 -*-
"""Dialogs for AI pre-annotation configuration and batch progress."""

import os

try:
    from PyQt5.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
    from PyQt5.QtWidgets import (
        QApplication, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox,
        QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
        QProgressBar, QPushButton, QScrollArea, QSizePolicy,
        QStackedWidget, QVBoxLayout, QWidget)
except ImportError:
    from PyQt4.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
    from PyQt4.QtGui import (
        QApplication, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox,
        QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
        QProgressBar, QPushButton, QScrollArea, QSizePolicy,
        QStackedWidget, QVBoxLayout, QWidget)

from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_MODEL, DEFAULT_TEXT_THRESHOLD,
    DEFAULT_YOLO_WORLD_IOU_THRESHOLD, ZERO_SHOT_MODEL_ORDER,
    ZERO_SHOT_MODELS, is_yolo_world_model)
from libs.ustr import ustr

try:
    from libs.custom_yolo_detector import inspect_custom_yolo_model
except ImportError:
    # Keep the dialog importable while the optional detector dependency (or
    # its module during a source upgrade) is unavailable.  The deferred
    # import produces the real, user-facing error only when Custom YOLO is
    # selected.
    def inspect_custom_yolo_model(model_path):
        from libs.custom_yolo_detector import inspect_custom_yolo_model as \
            inspector
        return inspector(model_path)

try:
    from libs.compute_device import (
        build_gpu_setup_command, detect_compute_environment,
        is_gpu_ready)
except ImportError:
    # Keep the dialog usable during source upgrades where this helper has not
    # been installed yet.  This fallback deliberately exposes CPU only.
    def detect_compute_environment():
        return {
            'cuda_ready': False,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': False,
            'gpu_name': u'',
            'guide_url': u'',
            'status': u'GPU check unavailable; CPU will be used.',
        }

    def is_gpu_ready(_info, _mode):
        return False

    def build_gpu_setup_command(_info, _mode):
        return u''


DISABLE_RESULT = 2
BATCH_RESULT = 3

MODE_ZERO_SHOT = 'zero_shot'
MODE_CUSTOM_YOLO = 'custom_yolo'
MODE_YOLO_WORLD = 'yolo_world'
DEVICE_CPU = 'cpu'
DEVICE_CUDA = 'cuda'
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.70

_MODEL_LABELS = {
    'tiny': 'Grounding DINO tiny (fast, default)',
    'base': 'Grounding DINO base (more accurate)',
    'yolov8s-world': 'YOLOv8s-World (small)',
    'yolov8s-worldv2': 'YOLOv8s-WorldV2 (small)',
    'yolov8m-world': 'YOLOv8m-World (medium)',
    'yolov8m-worldv2': 'YOLOv8m-WorldV2 (medium)',
    'yolov8l-world': 'YOLOv8l-World (large)',
    'yolov8l-worldv2': 'YOLOv8l-WorldV2 (large)',
    'yolov8x-world': 'YOLOv8x-World (extra large)',
    'yolov8x-worldv2': 'YOLOv8x-WorldV2 (extra large)',
}

try:
    _TEXT_TYPE = unicode
except NameError:
    _TEXT_TYPE = str


def _as_text(value):
    """Return a real text value; ``ustr`` preserves non-strings on Py3."""
    if value is None:
        return u''
    value = ustr(value)
    if isinstance(value, _TEXT_TYPE):
        return value
    return u'{}'.format(value)


class _ConfigurationAwareButton(QPushButton):
    """Combine caller-controlled availability with form validation.

    ``MainWindow`` controls whether Batch Annotate is available for the
    current dataset by calling ``setEnabled`` directly.  The dialog also has
    to keep it disabled while a Custom YOLO model is invalid.  Tracking both
    conditions avoids one caller accidentally overriding the other.
    """

    def __init__(self, *args, **kwargs):
        self._context_enabled = True
        self._configuration_enabled = True
        super(_ConfigurationAwareButton, self).__init__(*args, **kwargs)

    def setEnabled(self, enabled):
        self._context_enabled = bool(enabled)
        QPushButton.setEnabled(
            self, self._context_enabled and self._configuration_enabled)

    def set_configuration_enabled(self, enabled):
        self._configuration_enabled = bool(enabled)
        QPushButton.setEnabled(
            self, self._context_enabled and self._configuration_enabled)


class _ComputeEnvironmentWorker(QObject):
    """Run the read-only hardware/runtime probe outside the GUI thread."""

    finished = pyqtSignal(object)

    @pyqtSlot()
    def run(self):
        try:
            environment = detect_compute_environment()
        except Exception:
            environment = {
                'status': u'GPU check failed; CPU will be used.',
            }
        if not isinstance(environment, dict):
            environment = {
                'status': u'GPU check failed; CPU will be used.',
            }
        self.finished.emit(environment)


def _ordered_model_names(value):
    """Return model class names in class-id order without hiding blanks."""
    if isinstance(value, dict):
        def key_order(item):
            try:
                return 0, int(item[0])
            except (TypeError, ValueError):
                return 1, _as_text(item[0])
        values = [item[1] for item in sorted(value.items(), key=key_order)]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return []
    return [_as_text(item).strip() if item is not None else u''
            for item in values]


def _metadata_text(value):
    """Format compact scalar/list metadata returned by model inspection."""
    if value is None:
        return u''
    if hasattr(value, 'tolist'):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        values = [_as_text(item) for item in value]
        if len(values) == 2:
            return u'{}×{}'.format(values[0], values[1])
        return u'×'.join(values)
    return _as_text(value)


def _image_size_text(value):
    """Format one YOLO image-size value as a square or H × W pair."""
    if value is None:
        return u''
    if hasattr(value, 'tolist'):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        values = [_as_text(item) for item in value]
        if len(values) == 1:
            return u'{0} × {0}'.format(values[0])
        if len(values) == 2:
            return u'{} × {}'.format(values[0], values[1])
        return u' × '.join(values)
    text = _as_text(value)
    return u'{0} × {0}'.format(text) if text else u''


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
        self._custom_model_valid = False
        self._custom_model_validated_path = u''
        self._custom_model_classes = []
        self._custom_model_info = None
        self._compute_environment = None
        self._compute_environment_thread = None
        self._compute_environment_worker = None
        self._compute_check_running = False
        self._compute_refresh_pending = False
        self._pending_device_restore = None
        self._gpu_setup_command = u''
        self._wrapped_height_update_pending = False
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
            u'QPushButton#modeButton { padding: 8px; }'
            u'QPushButton#modeButton:checked { background-color: #6c63d9; '
            u'color: white; border: 1px solid #5b52ca; border-radius: 5px; '
            u'font-weight: bold; }'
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
        self.zero_shot_button.setObjectName(u'modeButton')
        self.zero_shot_button.setCheckable(True)
        self.zero_shot_button.setChecked(True)
        self.zero_shot_button.clicked.connect(
            lambda _checked=False: self._set_mode_from_ui(MODE_ZERO_SHOT))
        self.custom_model_button = QPushButton(u'Custom YOLO Model')
        self.custom_model_button.setObjectName(u'modeButton')
        self.custom_model_button.setCheckable(True)
        self.custom_model_button.setToolTip(
            u'Use a trusted Ultralytics YOLO detection .pt model')
        self.custom_model_button.clicked.connect(
            lambda _checked=False: self._set_mode_from_ui(
                MODE_CUSTOM_YOLO))
        self.mode_button_group = QButtonGroup(self)
        self.mode_button_group.setExclusive(True)
        self.mode_button_group.addButton(self.zero_shot_button)
        self.mode_button_group.addButton(self.custom_model_button)

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(self.zero_shot_button, 1)
        mode_layout.addWidget(self.custom_model_button, 1)

        self.classes_edit = QLineEdit()
        self.classes_edit.setPlaceholderText(u'person, car, dog')
        self.classes_edit.setToolTip(
            u'Comma-separated class names to detect')
        self.classes_error_label = QLabel()
        self.classes_error_label.setObjectName(u'errorLabel')
        self.classes_error_label.setVisible(False)
        self.classes_edit.textChanged.connect(self._clear_classes_error)

        self.model_combo = QComboBox()
        for model_key in ZERO_SHOT_MODEL_ORDER:
            if model_key not in ZERO_SHOT_MODELS:
                continue
            self.model_combo.addItem(
                _MODEL_LABELS.get(model_key, model_key), model_key)
        self.model_combo.setMaxVisibleItems(len(ZERO_SHOT_MODEL_ORDER))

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

        self.world_iou_threshold_spin = QDoubleSpinBox()
        self.world_iou_threshold_spin.setRange(0.05, 0.95)
        self.world_iou_threshold_spin.setSingleStep(0.05)
        self.world_iou_threshold_spin.setDecimals(2)
        self.world_iou_threshold_spin.setValue(
            DEFAULT_YOLO_WORLD_IOU_THRESHOLD)
        self.world_iou_threshold_spin.setToolTip(
            u'Non-maximum suppression IoU threshold for YOLO-World models')

        zero_fields_layout = QFormLayout()
        zero_fields_layout.setContentsMargins(0, 0, 0, 0)
        zero_fields_layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        zero_fields_layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        zero_fields_layout.addRow(u'Classes', self.classes_edit)
        zero_fields_layout.addRow(self.classes_error_label)
        zero_fields_layout.addRow(
            u'Open-vocabulary model', self.model_combo)
        zero_fields_layout.addRow(
            u'Box threshold', self.box_threshold_spin)
        zero_fields_layout.addRow(
            u'Text threshold', self.text_threshold_spin)
        zero_fields_layout.addRow(
            u'YOLO-World IoU', self.world_iou_threshold_spin)
        self.box_threshold_label = zero_fields_layout.labelForField(
            self.box_threshold_spin)
        self.text_threshold_label = zero_fields_layout.labelForField(
            self.text_threshold_spin)
        self.world_iou_threshold_label = zero_fields_layout.labelForField(
            self.world_iou_threshold_spin)
        self.model_combo.currentIndexChanged.connect(
            self._zero_shot_model_changed)
        self.zero_shot_page = QWidget()
        self.zero_shot_page.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.zero_shot_page.setLayout(zero_fields_layout)

        self.custom_model_path_edit = QLineEdit()
        self.custom_model_path_edit.setReadOnly(True)
        self.custom_model_path_edit.setPlaceholderText(
            u'Select an Ultralytics YOLO detection .pt model')
        self.custom_model_browse_button = QPushButton(u'Browse…')
        self.custom_model_browse_button.setToolTip(
            u'Select a trusted .pt model file')
        self.custom_model_browse_button.clicked.connect(
            self._browse_custom_model)
        path_container = QWidget()
        path_layout = QHBoxLayout(path_container)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.setSpacing(6)
        path_layout.addWidget(self.custom_model_path_edit, 1)
        path_layout.addWidget(self.custom_model_browse_button)

        self.custom_model_trust_label = QLabel(
            u'Only load trusted .pt model files.')
        self.custom_model_trust_label.setWordWrap(True)
        self.custom_model_trust_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.custom_model_trust_label.setStyleSheet(u'color: #7b8794;')
        self.custom_model_summary_label = QLabel(u'No model selected.')
        self.custom_model_summary_label.setWordWrap(True)
        self.custom_model_summary_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.custom_model_summary_label.setStyleSheet(u'color: #475569;')
        self.custom_model_error_label = QLabel()
        self.custom_model_error_label.setObjectName(u'errorLabel')
        self.custom_model_error_label.setWordWrap(True)
        self.custom_model_error_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.custom_model_error_label.setVisible(False)

        self.confidence_threshold_spin = QDoubleSpinBox()
        self.confidence_threshold_spin.setRange(0.01, 1.00)
        self.confidence_threshold_spin.setSingleStep(0.01)
        self.confidence_threshold_spin.setDecimals(2)
        self.confidence_threshold_spin.setValue(
            DEFAULT_CONFIDENCE_THRESHOLD)

        self.iou_threshold_spin = QDoubleSpinBox()
        self.iou_threshold_spin.setRange(0.01, 1.00)
        self.iou_threshold_spin.setSingleStep(0.01)
        self.iou_threshold_spin.setDecimals(2)
        self.iou_threshold_spin.setValue(DEFAULT_IOU_THRESHOLD)

        self.custom_model_classes_edit = QLineEdit()
        self.custom_model_classes_edit.setReadOnly(True)
        self.custom_model_classes_edit.setPlaceholderText(
            u'Loaded from the selected model')

        custom_fields_layout = QFormLayout()
        custom_fields_layout.setContentsMargins(0, 0, 0, 0)
        custom_fields_layout.setLabelAlignment(
            Qt.AlignLeft | Qt.AlignVCenter)
        custom_fields_layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        custom_fields_layout.addRow(u'Model file', path_container)
        custom_fields_layout.addRow(self.custom_model_trust_label)
        custom_fields_layout.addRow(
            u'Model summary', self.custom_model_summary_label)
        custom_fields_layout.addRow(self.custom_model_error_label)
        custom_fields_layout.addRow(
            u'Confidence threshold', self.confidence_threshold_spin)
        custom_fields_layout.addRow(
            u'IoU threshold', self.iou_threshold_spin)
        custom_fields_layout.addRow(
            u'Model classes', self.custom_model_classes_edit)
        self.custom_model_page = QWidget()
        self.custom_model_page.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.custom_model_page.setLayout(custom_fields_layout)

        self.mode_stack = QStackedWidget()
        self.mode_stack.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.mode_stack.addWidget(self.zero_shot_page)
        self.mode_stack.addWidget(self.custom_model_page)
        self.mode_scroll_area = QScrollArea()
        self.mode_scroll_area.setObjectName(u'autoAnnotateModeScroll')
        self.mode_scroll_area.setFrameShape(QFrame.NoFrame)
        self.mode_scroll_area.setWidgetResizable(True)
        self.mode_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff)
        self.mode_scroll_area.setMinimumHeight(120)
        self.mode_scroll_area.setWidget(self.mode_stack)

        self.device_combo = QComboBox()
        self.device_combo.addItem(u'CPU (default)', DEVICE_CPU)
        self.device_combo.addItem(u'GPU (CUDA)', DEVICE_CUDA)
        self.device_combo.activated.connect(
            self._device_selected_by_user)
        self.device_status_label = QLabel()
        self.device_status_label.setWordWrap(True)
        self.device_status_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.device_status_label.setOpenExternalLinks(True)
        self.device_status_label.setStyleSheet(u'color: #64748b;')
        self.gpu_setup_button = QPushButton(u'Copy GPU Setup Command')
        self.gpu_setup_button.setToolTip(
            u'Copy the setup command; labelimgx will not run it')
        self.gpu_setup_button.setVisible(False)
        self.gpu_setup_button.clicked.connect(
            self.copy_gpu_setup_command)
        self.device_refresh_button = QPushButton(u'Refresh')
        self.device_refresh_button.setToolTip(
            u'Recheck GPU and CUDA availability')
        self.device_refresh_button.clicked.connect(
            lambda _checked=False: self.refresh_compute_environment(
                force=True))

        device_container = QWidget()
        device_layout = QHBoxLayout(device_container)
        device_layout.setContentsMargins(0, 0, 0, 0)
        device_layout.setSpacing(6)
        device_layout.addWidget(self.device_combo, 1)
        device_layout.addWidget(self.device_refresh_button)
        device_layout.addWidget(self.gpu_setup_button)
        device_fields_layout = QFormLayout()
        device_fields_layout.setContentsMargins(0, 0, 0, 0)
        device_fields_layout.setLabelAlignment(
            Qt.AlignLeft | Qt.AlignVCenter)
        device_fields_layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        device_fields_layout.addRow(u'Inference device', device_container)
        device_fields_layout.addRow(self.device_status_label)

        self.disable_button = QPushButton(u'Disable')
        self.disable_button.setObjectName(u'disableButton')
        self.disable_button.setToolTip(
            u'Disable future runs; pending annotations are kept')
        self.cancel_button = QPushButton(u'Cancel')
        self.batch_button = _ConfigurationAwareButton(u'Batch Annotate')
        self.batch_button.setObjectName(u'batchButton')
        self.batch_button.setToolTip(
            u'Apply these settings and annotate every unlabeled image. '
            u'Existing annotations are not overwritten')
        self.apply_button = QPushButton(u'Apply')
        self.apply_button.setObjectName(u'applyButton')
        self.apply_button.setDefault(True)
        self.disable_button.clicked.connect(self._disable)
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
        layout.addWidget(self.mode_scroll_area, 1)
        layout.addLayout(device_fields_layout)
        layout.addSpacing(6)
        layout.addLayout(buttons_layout)
        self._zero_shot_model_changed()
        self._set_mode(MODE_ZERO_SHOT, validate_custom=False)
        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(
                self.shutdown_compute_environment_worker)

    @staticmethod
    def _normalise_classes(value):
        if isinstance(value, str):
            return _classes_from_text(value)
        if isinstance(value, (list, tuple)):
            return [
                _as_text(item).strip() for item in value
                if _as_text(item).strip()
            ]
        return []

    def current_mode(self):
        if self.custom_model_button.isChecked():
            return MODE_CUSTOM_YOLO
        return MODE_ZERO_SHOT

    def current_zero_shot_model(self):
        model = self.model_combo.currentData()
        return _as_text(model).strip() or DEFAULT_MODEL

    def _device_backend_mode(self):
        """Return the dependency level needed by the selected backend."""
        if self.current_mode() == MODE_CUSTOM_YOLO:
            return MODE_CUSTOM_YOLO
        if is_yolo_world_model(self.current_zero_shot_model()):
            # Both Ultralytics backends require working torchvision NMS for
            # CUDA, unlike Grounding DINO which only requires torch CUDA.
            return MODE_YOLO_WORLD
        return MODE_ZERO_SHOT

    def _zero_shot_model_changed(self, _index=None):
        world_model = is_yolo_world_model(
            self.current_zero_shot_model())
        self.box_threshold_label.setText(
            u'Confidence threshold' if world_model else u'Box threshold')
        self.text_threshold_label.setEnabled(not world_model)
        self.text_threshold_spin.setEnabled(not world_model)
        self.world_iou_threshold_label.setEnabled(world_model)
        self.world_iou_threshold_spin.setEnabled(world_model)
        if world_model:
            self.model_combo.setToolTip(
                u'YOLO-World uses the requested classes as text prompts. '
                u'The first run downloads official Ultralytics weights to '
                u'the labelimgx model cache.')
            self.text_threshold_spin.setToolTip(
                u'Text threshold applies only to Grounding DINO.')
        else:
            self.model_combo.setToolTip(
                u'Grounding DINO uses box and text thresholds.')
            self.text_threshold_spin.setToolTip(
                u'Grounding DINO text matching threshold')
        if hasattr(self, 'device_combo'):
            self._update_device_controls()
        self._schedule_wrapped_label_heights()

    def _gpu_ready_for_current_mode(self):
        environment = (self._compute_environment
                       if isinstance(self._compute_environment, dict)
                       else {})
        try:
            return bool(is_gpu_ready(
                environment, self._device_backend_mode()))
        except Exception:
            if self._device_backend_mode() in (
                    MODE_CUSTOM_YOLO, MODE_YOLO_WORLD):
                return bool(environment.get(
                    'custom_yolo_cuda_ready', False))
            return bool(environment.get('cuda_ready', False))

    def _set_device_option_enabled(self, device, enabled):
        index = self.device_combo.findData(device)
        if index < 0:
            return
        item_getter = getattr(self.device_combo.model(), 'item', None)
        if item_getter is not None:
            item = item_getter(index)
            if item is not None:
                item.setEnabled(bool(enabled))

    def _set_selected_device(self, device):
        device = DEVICE_CUDA if device == DEVICE_CUDA else DEVICE_CPU
        if device == DEVICE_CUDA and not self._gpu_ready_for_current_mode():
            device = DEVICE_CPU
        index = self.device_combo.findData(device)
        if index >= 0:
            self.device_combo.setCurrentIndex(index)

    def _schedule_wrapped_label_heights(self):
        """Coalesce height-for-width fixes after Qt has assigned widths."""
        if self._wrapped_height_update_pending:
            return
        self._wrapped_height_update_pending = True
        QTimer.singleShot(0, self._update_wrapped_label_heights)

    def _update_wrapped_label_heights(self):
        """Prevent word-wrapped labels being clipped inside QStackedWidget.

        QStackedWidget/QFormLayout can retain a label's ideal-width height
        after the dialog is narrowed by DPI or screen constraints.  Explicitly
        applying each label's height-for-current-width keeps following rows
        below all visible text; the surrounding scroll area handles screens
        that cannot fit the resulting page.
        """
        self._wrapped_height_update_pending = False
        labels = (
            self.custom_model_trust_label,
            self.custom_model_summary_label,
            self.custom_model_error_label,
            self.device_status_label,
        )
        changed = False
        for label in labels:
            if not label.isVisible():
                continue
            width = max(1, label.width())
            previous_minimum = label.minimumHeight()
            # QLabel.heightForWidth() includes its current minimum height.
            # Measure from the natural baseline so repeated layout passes do
            # not add the safety padding over and over.
            label.setMinimumHeight(0)
            required_height = label.heightForWidth(width)
            if required_height < 0:
                required_height = label.sizeHint().height()
            required_height = max(
                label.fontMetrics().lineSpacing(), required_height + 2)
            label.setMinimumHeight(required_height)
            if previous_minimum != required_height:
                changed = True

        current_page = self.mode_stack.currentWidget()
        stack_height_changed = False
        if current_page is not None:
            page_height = max(
                current_page.sizeHint().height(),
                current_page.minimumSizeHint().height())
            page_width = max(
                1, self.mode_scroll_area.viewport().width())
            if current_page.hasHeightForWidth():
                page_height = max(
                    page_height,
                    current_page.heightForWidth(page_width))
            target_height = max(
                self.mode_scroll_area.viewport().height(), page_height)
            if (self.mode_stack.minimumHeight() != target_height or
                    self.mode_stack.maximumHeight() != target_height):
                self.mode_stack.setMinimumHeight(target_height)
                self.mode_stack.setMaximumHeight(target_height)
                stack_height_changed = True

        if changed or stack_height_changed:
            self.zero_shot_page.updateGeometry()
            self.custom_model_page.updateGeometry()
            self.mode_stack.updateGeometry()
            self.mode_scroll_area.widget().updateGeometry()
            if self.layout() is not None:
                self.layout().activate()
        if stack_height_changed:
            # A newly visible vertical scrollbar narrows wrapped labels.
            # Recalculate once more after Qt has assigned the final viewport.
            self._schedule_wrapped_label_heights()

    def showEvent(self, event):
        super(AutoAnnotateConfigDialog, self).showEvent(event)
        desktop = QApplication.desktop()
        available = desktop.availableGeometry(self)
        width = min(760, max(560, int(available.width() * 0.92)))
        height = min(680, max(520, int(available.height() * 0.80)))
        height = min(height, max(420, int(available.height() * 0.92)))
        self.resize(width, height)
        self._schedule_wrapped_label_heights()

    def resizeEvent(self, event):
        super(AutoAnnotateConfigDialog, self).resizeEvent(event)
        if hasattr(self, 'custom_model_summary_label'):
            self._schedule_wrapped_label_heights()

    def refresh_compute_environment(self, force=False,
                                    requested_device=None):
        """Start a cached or forced device probe without blocking the GUI."""
        if requested_device is not None:
            requested_device = (DEVICE_CUDA
                                if requested_device == DEVICE_CUDA
                                else DEVICE_CPU)
        if isinstance(self._compute_environment, dict) and not force:
            self._update_device_controls()
            if requested_device is not None:
                self._set_selected_device(requested_device)
            return

        thread = self._compute_environment_thread
        if thread is not None:
            if requested_device is not None:
                self._pending_device_restore = requested_device
            if force:
                self._compute_refresh_pending = True
            return

        if requested_device is None:
            requested_device = self.device_combo.currentData()
        self._pending_device_restore = (
            DEVICE_CUDA if requested_device == DEVICE_CUDA else DEVICE_CPU)
        self._compute_check_running = True
        self.device_refresh_button.setEnabled(False)
        self._update_device_controls()
        self._update_configuration_buttons()

        application = QApplication.instance()
        thread = QThread(application)
        worker = _ComputeEnvironmentWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._compute_environment_detected)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._compute_environment_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._compute_environment_thread = thread
        self._compute_environment_worker = worker
        thread.start()

    def _compute_environment_detected(self, environment):
        self._compute_environment = environment
        self._compute_check_running = False
        requested_device = self._pending_device_restore
        self._pending_device_restore = None
        self._update_device_controls()
        if requested_device is not None:
            self._set_selected_device(requested_device)
        self._update_configuration_buttons()

    def _compute_environment_thread_finished(self):
        self._compute_environment_worker = None
        self._compute_environment_thread = None
        self.device_refresh_button.setEnabled(True)
        if self._compute_refresh_pending:
            self._compute_refresh_pending = False
            self.refresh_compute_environment(force=True)

    def shutdown_compute_environment_worker(self):
        """Wait for an in-flight probe before QApplication is destroyed."""
        self._compute_refresh_pending = False
        thread = self._compute_environment_thread
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()

    def _update_device_controls(self):
        if self._compute_check_running:
            self._set_device_option_enabled(DEVICE_CUDA, False)
            self._set_selected_device(DEVICE_CPU)
            self._gpu_setup_command = u''
            self.gpu_setup_button.setVisible(False)
            self.device_status_label.setText(
                u'Checking GPU environment…')
            self._schedule_wrapped_label_heights()
            return

        if not isinstance(self._compute_environment, dict):
            self._set_device_option_enabled(DEVICE_CUDA, False)
            self._set_selected_device(DEVICE_CPU)
            self._gpu_setup_command = u''
            self.gpu_setup_button.setVisible(False)
            self.device_status_label.setText(
                u'GPU availability is checked when this dialog opens.')
            self._schedule_wrapped_label_heights()
            return

        gpu_ready = self._gpu_ready_for_current_mode()
        self._set_device_option_enabled(DEVICE_CUDA, gpu_ready)
        if (self.device_combo.currentData() == DEVICE_CUDA and
                not gpu_ready):
            self._set_selected_device(DEVICE_CPU)

        nvidia_detected = bool(self._compute_environment.get(
            'nvidia_gpu_detected', False))
        gpu_name = _as_text(
            self._compute_environment.get('gpu_name', u'')).strip()
        self._gpu_setup_command = u''
        if nvidia_detected and not gpu_ready:
            try:
                self._gpu_setup_command = _as_text(
                    build_gpu_setup_command(
                        self._compute_environment,
                        self._device_backend_mode())).strip()
            except Exception:
                self._gpu_setup_command = u''

        if gpu_ready:
            self.device_status_label.setText(
                u'GPU ready{}.'.format(
                    u': {}'.format(gpu_name) if gpu_name else u''))
        else:
            status = _as_text(
                self._compute_environment.get('status', u'')).strip()
            if not status:
                status = (u'GPU detected; CUDA support is not ready.'
                          if nvidia_detected else
                          u'No NVIDIA GPU detected; CPU will be used.')
            guide_url = _as_text(
                self._compute_environment.get('guide_url', u'')).strip()
            if guide_url and (not nvidia_detected or
                              not self._gpu_setup_command):
                status += u' <a href="{}">PyTorch guide</a>'.format(
                    guide_url)
            self.device_status_label.setText(status)

        self.gpu_setup_button.setVisible(bool(self._gpu_setup_command))
        self._schedule_wrapped_label_heights()

    def copy_gpu_setup_command(self, _checked=False):
        """Copy setup instructions; never mutate the live environment."""
        if not self._gpu_setup_command:
            return
        QApplication.clipboard().setText(self._gpu_setup_command)
        self.device_status_label.setText(
            u'GPU setup command copied. Close labelimgx before running it.')
        self._schedule_wrapped_label_heights()

    def _device_selected_by_user(self, _value=None):
        self._pending_device_restore = None

    def _set_mode_from_ui(self, mode):
        self._pending_device_restore = None
        self._set_mode(mode)

    def _set_mode(self, mode, validate_custom=True):
        custom_mode = mode == MODE_CUSTOM_YOLO
        self.zero_shot_button.setChecked(not custom_mode)
        self.custom_model_button.setChecked(custom_mode)
        self.mode_stack.setCurrentWidget(
            self.custom_model_page if custom_mode else self.zero_shot_page)
        if (custom_mode and validate_custom and
                self.custom_model_path_edit.text() and
                self._custom_model_validated_path !=
                os.path.abspath(_as_text(
                    self.custom_model_path_edit.text()))):
            self._inspect_custom_model()
        elif custom_mode and not self.custom_model_path_edit.text():
            self._show_custom_model_error(
                u'Select a trusted Ultralytics YOLO .pt model.')
        self._update_configuration_buttons()
        self._update_device_controls()
        self._schedule_wrapped_label_heights()

    def _update_configuration_buttons(self):
        valid = (self.current_mode() == MODE_ZERO_SHOT or
                 self._custom_model_valid)
        actions_enabled = valid and not self._compute_check_running
        self.apply_button.setEnabled(actions_enabled)
        self.batch_button.set_configuration_enabled(actions_enabled)

    def _browse_custom_model(self, _checked=False):
        current_path = _as_text(self.custom_model_path_edit.text())
        start_path = (os.path.dirname(current_path)
                      if current_path else os.getcwd())
        selected = QFileDialog.getOpenFileName(
            self, u'Select Custom YOLO Model', start_path,
            u'Ultralytics YOLO weights (*.pt)')
        if isinstance(selected, (tuple, list)):
            selected = selected[0] if selected else u''
        selected = _as_text(selected)
        if selected:
            self.set_custom_model_path(selected)

    def set_custom_model_path(self, model_path, validate=True):
        """Set a selected model path and immediately inspect it by default."""
        model_path = _as_text(model_path).strip()
        if model_path:
            model_path = os.path.abspath(model_path)
        self.custom_model_path_edit.setText(model_path)
        self.custom_model_path_edit.setToolTip(model_path)
        self._custom_model_valid = False
        self._custom_model_validated_path = u''
        self._custom_model_classes = []
        self._custom_model_info = None
        self.custom_model_classes_edit.clear()
        self.custom_model_classes_edit.setToolTip(u'')
        if validate:
            self._inspect_custom_model()
        else:
            self.custom_model_summary_label.setText(
                u'No model selected.' if not model_path else
                u'Model validation pending.')
            self._clear_custom_model_error()
            self._update_configuration_buttons()

    def _clear_custom_model_error(self):
        self.custom_model_error_label.clear()
        self.custom_model_error_label.setToolTip(u'')
        self.custom_model_error_label.setVisible(False)
        self._schedule_wrapped_label_heights()

    def _show_custom_model_error(self, message):
        self._custom_model_valid = False
        self._custom_model_validated_path = u''
        self._custom_model_classes = []
        self._custom_model_info = None
        self.custom_model_classes_edit.clear()
        self.custom_model_classes_edit.setToolTip(u'')
        self.custom_model_summary_label.setText(u'Model unavailable.')
        message = _as_text(message)
        self.custom_model_error_label.setText(message)
        self.custom_model_error_label.setToolTip(message)
        self.custom_model_error_label.setVisible(True)
        self._update_configuration_buttons()
        self._schedule_wrapped_label_heights()

    def _inspect_custom_model(self):
        model_path = _as_text(self.custom_model_path_edit.text()).strip()
        if not model_path:
            self._show_custom_model_error(
                u'Select a trusted Ultralytics YOLO .pt model.')
            return False
        model_path = os.path.abspath(model_path)
        if os.path.splitext(model_path)[1].lower() != '.pt':
            self._show_custom_model_error(
                u'Only Ultralytics YOLO .pt model files are supported.')
            return False
        if not os.path.isfile(model_path):
            self._show_custom_model_error(u'Model file does not exist.')
            return False

        self.custom_model_summary_label.setText(u'Inspecting model…')
        self._clear_custom_model_error()
        try:
            info = inspect_custom_yolo_model(model_path)
        except Exception as error:
            message = _as_text(error).strip() or u'Could not load the model.'
            self._show_custom_model_error(message)
            return False
        if not isinstance(info, dict):
            self._show_custom_model_error(
                u'The model inspector returned invalid metadata.')
            return False

        task = _as_text(info.get('task', u'')).strip().lower()
        if task != 'detect':
            self._show_custom_model_error(
                u'Only YOLO detection models are supported (found: {}).'
                .format(task or u'unknown'))
            return False

        raw_names = info.get('classes')
        if raw_names is None:
            raw_names = info.get('names')
        class_names = _ordered_model_names(raw_names)
        if not class_names:
            self._show_custom_model_error(
                u'The model contains no class names.')
            return False
        if any(not name for name in class_names):
            self._show_custom_model_error(
                u'The model contains an empty class name.')
            return False
        lowered_names = [name.lower() for name in class_names]
        duplicate_names = []
        for index, name in enumerate(class_names):
            if (lowered_names.index(lowered_names[index]) != index and
                    name not in duplicate_names):
                duplicate_names.append(name)
        if duplicate_names:
            self._show_custom_model_error(
                u'The model contains duplicate class names: {}.'
                .format(u', '.join(duplicate_names)))
            return False

        summary_parts = [
            u'YOLO detect',
            u'{} class(es)'.format(len(class_names)),
        ]
        stride_text = _metadata_text(info.get('stride'))
        if stride_text:
            summary_parts.append(u'stride {}'.format(stride_text))
        checkpoint_version = _as_text(
            info.get('checkpoint_version', u'') or u'').strip()
        if checkpoint_version:
            summary_parts.append(
                u'checkpoint {}'.format(checkpoint_version))
        training_size = info.get('training_imgsz')
        if training_size is None:
            training_size = info.get('imgsz')
        if training_size is None:
            training_size = info.get('input_size')
        size_text = _image_size_text(training_size)
        if size_text:
            summary_parts.append(
                u'Input Auto (model metadata: {})'.format(size_text))
        else:
            summary_parts.append(u'Input Auto')

        classes_text = u', '.join(class_names)
        self.custom_model_summary_label.setText(u' · '.join(summary_parts))
        self.custom_model_classes_edit.setText(classes_text)
        self.custom_model_classes_edit.setToolTip(
            classes_text +
            u'\nModel classes are matched to classes.txt by exact name.')
        self._custom_model_valid = True
        self._custom_model_validated_path = model_path
        self._custom_model_classes = class_names
        self._custom_model_info = dict(info)
        self._clear_custom_model_error()
        self._update_configuration_buttons()
        self._schedule_wrapped_label_heights()
        return True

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

        try:
            confidence_threshold = float(params.get(
                'confidence_threshold', DEFAULT_CONFIDENCE_THRESHOLD))
        except (TypeError, ValueError):
            confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD
        try:
            iou_threshold = float(params.get(
                'iou_threshold', DEFAULT_IOU_THRESHOLD))
        except (TypeError, ValueError):
            iou_threshold = DEFAULT_IOU_THRESHOLD
        self.confidence_threshold_spin.setValue(confidence_threshold)
        self.iou_threshold_spin.setValue(iou_threshold)
        self.world_iou_threshold_spin.setValue(iou_threshold)

        custom_model_path = _as_text(params.get(
            'custom_model_path', u'')).strip()
        self.set_custom_model_path(custom_model_path, validate=False)

        self.disable_button.setVisible(bool(configured))
        mode = params.get('mode', MODE_ZERO_SHOT)
        if mode not in (MODE_ZERO_SHOT, MODE_CUSTOM_YOLO):
            mode = MODE_ZERO_SHOT
        self._set_mode(mode, validate_custom=True)
        self.refresh_compute_environment(
            requested_device=params.get('device', DEVICE_CPU))
        self._clear_classes_error()
        self.setResult(QDialog.Rejected)

    def get_params(self):
        mode = self.current_mode()
        world_model = (
            mode == MODE_ZERO_SHOT and
            is_yolo_world_model(self.current_zero_shot_model()))
        classes = (_classes_from_text(self.classes_edit.text())
                   if mode == MODE_ZERO_SHOT else
                   list(self._custom_model_classes))
        return {
            'mode': mode,
            'classes': classes,
            'model': self.model_combo.currentData(),
            'box_threshold': self.box_threshold_spin.value(),
            'text_threshold': self.text_threshold_spin.value(),
            'custom_model_path': _as_text(
                self.custom_model_path_edit.text()),
            'confidence_threshold': self.confidence_threshold_spin.value(),
            'iou_threshold': (
                self.world_iou_threshold_spin.value() if world_model else
                self.iou_threshold_spin.value()),
            'device': self.device_combo.currentData(),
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

    def _validate_active_configuration(self):
        if self.current_mode() == MODE_ZERO_SHOT:
            return self._validate_classes()
        model_path = _as_text(self.custom_model_path_edit.text()).strip()
        if (not self._custom_model_valid or
                self._custom_model_validated_path !=
                os.path.abspath(model_path)):
            return self._inspect_custom_model()
        return True

    def _apply(self):
        if not self._validate_active_configuration():
            return
        self._pending_device_restore = None
        self.accept()

    def _batch(self):
        if not self._validate_active_configuration():
            return
        self._pending_device_restore = None
        self.done(BATCH_RESULT)

    def _disable(self, _checked=False):
        self._pending_device_restore = None
        self.done(DISABLE_RESULT)

    def reject(self):
        self._pending_device_restore = None
        self._compute_refresh_pending = False
        super(AutoAnnotateConfigDialog, self).reject()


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
