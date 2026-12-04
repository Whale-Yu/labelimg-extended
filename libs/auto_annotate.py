# -*- coding: utf-8 -*-
"""Background workers and editable-shape builders for auto-annotation.

Runs the zero-shot detector on the current image inside a QThread
(following the DatasetAnalysisWorker pattern in
libs/dataset_analysis_page.py) and converts detections into editable ``Shape``
objects for the image-level review workflow.

Single-image detections are converted to dashed ``Shape`` objects and inserted
into the normal canvas model by the main window, so users can move, resize,
delete and supplement them before approving the image as a whole.
"""

import os
import tempfile

try:
    from PyQt5.QtCore import QObject, QPointF, pyqtSignal, pyqtSlot
    from PyQt5.QtGui import QColor
except ImportError:
    from PyQt4.QtCore import QObject, QPointF, pyqtSignal, pyqtSlot
    from PyQt4.QtGui import QColor

from libs.shape import Shape
from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_TEXT_THRESHOLD, ZeroShotDetectorError,
    _load_model, detect_objects, is_yolo_world_model)
from libs.custom_yolo_detector import (
    DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_IOU_THRESHOLD,
    CustomYoloDetectorError, _load_model as _load_custom_yolo_model)
from libs.annotation_review import mark_pending, pending_annotation_path

# Pending AI boxes intentionally use one color independent of their class.
# This makes provenance visible while class color remains available for every
# human-created box in the same image.
AI_BOX_LINE_COLOR = QColor(156, 39, 176, 230)
AI_BOX_FILL_COLOR = QColor(156, 39, 176, 60)
# Backwards-compatible names for code/tests that still call these proposals.
PROPOSAL_LINE_COLOR = AI_BOX_LINE_COLOR
PROPOSAL_FILL_COLOR = AI_BOX_FILL_COLOR


class AutoAnnotateWorker(QObject):
    """Detect objects for one image; emits detections for approval."""

    status = pyqtSignal(str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, image_path, classes,
                 box_threshold=DEFAULT_BOX_THRESHOLD,
                 text_threshold=DEFAULT_TEXT_THRESHOLD,
                 model='tiny', mode='zero_shot', custom_model_path='',
                 confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                 iou_threshold=DEFAULT_IOU_THRESHOLD, device='cpu'):
        super(AutoAnnotateWorker, self).__init__()
        self.image_path = image_path
        self.classes = list(classes or [])
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.model = model
        self.mode = mode
        self.custom_model_path = custom_model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    @pyqtSlot()
    def run(self):
        try:
            if self._cancel_requested:
                self.cancelled.emit()
                return
            # Load the model first so the UI can show a meaningful status
            # while weights initialize (or download for zero-shot mode).
            if self.mode == 'custom_yolo':
                self.status.emit(u'Loading custom YOLO model…')
                detector = _load_custom_yolo_model(
                    self.custom_model_path,
                    confidence_threshold=self.confidence_threshold,
                    iou_threshold=self.iou_threshold,
                    device=self.device)
            else:
                self.status.emit(
                    u'Loading YOLO-World model '
                    u'(first run downloads weights)…'
                    if is_yolo_world_model(self.model) else
                    u'Loading Grounding DINO model '
                    u'(first run downloads weights)…')
                _load_model(self.model, device=self.device)
                detector = None
            if self._cancel_requested:
                self.cancelled.emit()
                return
            self.status.emit(u'Detecting objects…')
            if detector is not None:
                detections = detector.detect(self.image_path)
            else:
                detections = detect_objects(
                    self.image_path, self.classes,
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    model=self.model,
                    device=self.device,
                    iou_threshold=self.iou_threshold)
            if self._cancel_requested:
                self.cancelled.emit()
                return
        except (ZeroShotDetectorError, CustomYoloDetectorError) as error:
            self.failed.emit(str(error))
        except Exception as error:
            backend = (u'Custom YOLO' if self.mode == 'custom_yolo'
                       else u'Zero-shot')
            self.failed.emit(u'{} detection failed: {}'.format(
                backend, error))
        else:
            self.finished.emit(detections)


class BatchAutoAnnotateWorker(QObject):
    """Detect and persist provisional YOLO labels for multiple images."""

    status = pyqtSignal(str)
    progress = pyqtSignal(int, int, str, int)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal(object)

    def __init__(self, tasks, classes, class_list=None,
                 box_threshold=DEFAULT_BOX_THRESHOLD,
                 text_threshold=DEFAULT_TEXT_THRESHOLD,
                 model='tiny', mode='zero_shot', custom_model_path='',
                 confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                 iou_threshold=DEFAULT_IOU_THRESHOLD, device='cpu'):
        super(BatchAutoAnnotateWorker, self).__init__()
        self.tasks = list(tasks)
        # ``classes`` are the prompts to detect. ``class_list`` is the stable
        # YOLO id mapping and may also contain classes not requested in this
        # run; keeping them separate avoids detecting every historical class.
        self.classes = list(classes or [])
        self.class_list = list(
            class_list if class_list is not None else (classes or []))
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.model = model
        self.mode = mode
        self.custom_model_path = custom_model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    @staticmethod
    def _write_yolo(annotation_path, detections, classes, image_size,
                    source='batch-auto-annotate'):
        width, height = image_size
        label_dir = os.path.dirname(os.path.abspath(annotation_path))
        if not os.path.isdir(label_dir):
            os.makedirs(label_dir)

        lines = []
        for detection in detections:
            label = detection['label']
            if label not in classes:
                raise ValueError(
                    'Detector returned class {!r} outside the validated '
                    'class mapping.'.format(label))
            class_index = classes.index(label)
            x1, y1, x2, y2 = detection['box']
            x_center = ((x1 + x2) / 2.0) / width
            y_center = ((y1 + y2) / 2.0) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            lines.append(
                '{} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
                    class_index, x_center, y_center, box_width, box_height))

        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix='.labelimgx-label-', suffix='.tmp', dir=label_dir)
        try:
            with os.fdopen(file_descriptor, 'w', encoding='utf-8') as stream:
                stream.writelines(lines)
            mark_pending(annotation_path, {
                'source': source,
                'boxes': len(detections),
                'ai_shape_indices': list(range(len(detections))),
            })
            os.replace(temporary_path, pending_annotation_path(annotation_path))
        except Exception:
            try:
                os.remove(temporary_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _write_classes(label_dirs, classes):
        for label_dir in label_dirs:
            if not os.path.isdir(label_dir):
                os.makedirs(label_dir)
            classes_path = os.path.join(label_dir, 'classes.txt')
            with open(classes_path, 'w', encoding='utf-8') as stream:
                for class_name in classes:
                    stream.write(class_name + '\n')

    @pyqtSlot()
    def run(self):
        result = {'completed': [], 'failed': []}
        total = len(self.tasks)
        detector = None
        try:
            if self.mode == 'custom_yolo':
                self.status.emit(
                    u'Loading custom YOLO model for batch annotation…')
                detector = _load_custom_yolo_model(
                    self.custom_model_path,
                    confidence_threshold=self.confidence_threshold,
                    iou_threshold=self.iou_threshold,
                    device=self.device)
                self.classes = list(detector.class_names)
                if not self.classes:
                    raise CustomYoloDetectorError(
                        'The custom YOLO model has no readable classes.')
            else:
                self.status.emit(
                    u'Loading YOLO-World model for batch annotation…'
                    if is_yolo_world_model(self.model) else
                    u'Loading Grounding DINO model for batch annotation…')
                _load_model(self.model, device=self.device)
            from PIL import Image
        except (ZeroShotDetectorError, CustomYoloDetectorError) as error:
            self.failed.emit(str(error))
            return
        except Exception as error:
            self.failed.emit(u'Batch auto annotation failed: {}'.format(error))
            return

        classes = list(self.class_list)
        # Model IDs are never written directly.  Merge the model's complete
        # native name mapping before the first label so every emitted YOLO ID
        # is already valid in classes.txt.
        for class_name in self.classes:
            if class_name not in classes:
                classes.append(class_name)
        label_dirs = {
            os.path.dirname(os.path.abspath(task['annotation_path']))
            for task in self.tasks
        }
        result['classes'] = classes
        try:
            # Write the complete class mapping before any label. This keeps
            # partially completed or cancelled batches readable.
            self._write_classes(label_dirs, classes)
        except Exception as error:
            self.failed.emit(
                u'Could not update classes.txt before batch annotation: '
                u'{}'.format(error))
            return
        for index, task in enumerate(self.tasks, 1):
            if self._cancel_requested:
                result['cancelled'] = True
                self.cancelled.emit(result)
                return
            image_path = task['image_path']
            annotation_path = task['annotation_path']
            self.status.emit(
                u'Batch {}/{}: {}'.format(index, total,
                                           os.path.basename(image_path)))
            try:
                if detector is not None:
                    detections = detector.detect(image_path)
                else:
                    detections = detect_objects(
                        image_path, self.classes,
                        box_threshold=self.box_threshold,
                        text_threshold=self.text_threshold,
                        model=self.model,
                        device=self.device,
                        iou_threshold=self.iou_threshold)
                with Image.open(image_path) as image:
                    image_size = image.size
                self._write_yolo(
                    annotation_path, detections, classes, image_size,
                    source=('batch-custom-yolo' if detector is not None
                            else 'batch-auto-annotate'))
                result['completed'].append({
                    'image_path': image_path,
                    'annotation_path': annotation_path,
                    'boxes': len(detections),
                })
                self.progress.emit(
                    index, total, image_path, len(detections))
            except Exception as error:
                result['failed'].append({
                    'image_path': image_path,
                    'error': str(error),
                })
                self.progress.emit(index, total, image_path, -1)

        self.finished.emit(result)


def build_proposal_records(detections):
    """Convert detections into editable shape records.

    Each record is ``{'shape': Shape, 'label', 'score', 'box'}``.
    The shape displays ``"<class> <score>"`` and keeps the clean class
    name in the record so promotion (approval) can restore it.
    """
    records = []
    for detection in detections:
        label = detection['label']
        score = detection['score']
        x1, y1, x2, y2 = detection['box']
        shape = Shape(label=u'{} {:.2f}'.format(label, score))
        for point in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
            shape.add_point(QPointF(*point))
        shape.close()
        shape.line_color = QColor(PROPOSAL_LINE_COLOR)
        shape.fill_color = QColor(PROPOSAL_FILL_COLOR)
        shape.paint_label = True
        shape.dashed = True
        shape.auto_generated = True
        records.append({
            'shape': shape,
            'label': label,
            'score': score,
            'box': [x1, y1, x2, y2],
        })
    return records
