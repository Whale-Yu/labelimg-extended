# -*- coding: utf-8 -*-
"""Background worker and proposal builders for auto-annotation.

Runs the zero-shot detector on the current image inside a QThread
(following the DatasetAnalysisWorker pattern in
libs/dataset_analysis_page.py) and converts detections into proposal
``Shape`` objects for the manual approval workflow.

Proposals are plain ``Shape`` objects held OUTSIDE ``canvas.shapes``:
they are painted by the canvas as dashed amber boxes and are never
saved to disk until the user explicitly approves them.
"""

try:
    from PyQt5.QtCore import QObject, QPointF, pyqtSignal, pyqtSlot
    from PyQt5.QtGui import QColor
except ImportError:
    from PyQt4.QtCore import QObject, QPointF, pyqtSignal, pyqtSlot
    from PyQt4.QtGui import QColor

from libs.shape import Shape
from libs.zero_shot_detector import (
    DEFAULT_BOX_THRESHOLD, DEFAULT_TEXT_THRESHOLD, ZeroShotDetectorError,
    _load_model, detect_objects)

# Amber outline so proposals are clearly distinct from approved boxes.
PROPOSAL_LINE_COLOR = QColor(255, 152, 0, 220)
# Translucent amber fill for the proposal highlighted from the panel.
PROPOSAL_FILL_COLOR = QColor(255, 152, 0, 60)


class AutoAnnotateWorker(QObject):
    """Detect objects for one image; emits detections for approval."""

    status = pyqtSignal(str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, image_path, classes,
                 box_threshold=DEFAULT_BOX_THRESHOLD,
                 text_threshold=DEFAULT_TEXT_THRESHOLD,
                 model='tiny'):
        super(AutoAnnotateWorker, self).__init__()
        self.image_path = image_path
        self.classes = list(classes)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.model = model
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    @pyqtSlot()
    def run(self):
        try:
            if self._cancel_requested:
                self.cancelled.emit()
                return
            # Load the model first so the panel can show a meaningful
            # "loading model" status while weights download/initialize.
            self.status.emit(
                u'Loading zero-shot model (first run downloads weights)…')
            _load_model(self.model)
            if self._cancel_requested:
                self.cancelled.emit()
                return
            self.status.emit(u'Detecting objects…')
            detections = detect_objects(
                self.image_path, self.classes,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                model=self.model)
            if self._cancel_requested:
                self.cancelled.emit()
                return
        except ZeroShotDetectorError as error:
            self.failed.emit(str(error))
        except Exception as error:
            self.failed.emit(u'Zero-shot detection failed: {}'.format(error))
        else:
            self.finished.emit(detections)


def build_proposal_records(detections):
    """Convert detections into proposal records for the approval flow.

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
        records.append({
            'shape': shape,
            'label': label,
            'score': score,
            'box': [x1, y1, x2, y2],
        })
    return records
