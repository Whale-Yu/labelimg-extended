import os
import tempfile
import threading
from unittest import TestCase, mock

from PyQt5 import sip
from PyQt5.QtCore import QEventLoop, QPointF, Qt, QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QMessageBox

from labelImg import MainWindow
from libs.constants import FORMAT_YOLO

import libs.auto_annotate as auto_annotate
from libs.auto_annotate import (
    AI_BOX_FILL_COLOR, AI_BOX_LINE_COLOR, AutoAnnotateWorker,
    BatchAutoAnnotateWorker, build_proposal_records)
from libs.annotation_review import (
    STATE_FILENAME, is_pending, load_review_state, mark_pending,
    mark_reviewed, pending_annotation_path, pending_details,
    remove_pending_record)
from libs.shape import Shape
from libs.utils import generate_color_by_text
from libs.zero_shot_detector import ZeroShotDetectorError


DETECTIONS = [
    {'label': 'person', 'score': 0.87, 'box': [10, 12, 60, 50]},
    {'label': 'dog', 'score': 0.42, 'box': [30, 20, 70, 60]},
]


class TestBuildProposalRecords(TestCase):

    def test_shapes_have_four_corners_and_proposal_styling(self):
        records = build_proposal_records(DETECTIONS)
        self.assertEqual(len(records), 2)

        person = records[0]
        self.assertEqual(person['label'], 'person')
        self.assertEqual(person['score'], 0.87)
        self.assertEqual(person['box'], [10, 12, 60, 50])

        shape = person['shape']
        self.assertTrue(shape.is_closed())
        self.assertEqual(shape.dashed, True)
        self.assertTrue(shape.auto_generated)
        self.assertEqual(shape.paint_label, True)
        self.assertIn('person', shape.label)
        self.assertIn('0.87', shape.label)
        points = shape.points
        self.assertEqual(len(points), 4)
        self.assertEqual(
            [(p.x(), p.y()) for p in points],
            [(10.0, 12.0), (60.0, 12.0), (60.0, 50.0), (10.0, 50.0)])

        self.assertEqual(AI_BOX_LINE_COLOR, shape.line_color)
        self.assertEqual(AI_BOX_FILL_COLOR, shape.fill_color)
        copied = shape.copy()
        self.assertTrue(copied.auto_generated)
        self.assertTrue(copied.dashed)


class TestAutoAnnotateWorker(TestCase):

    def _make_worker(self, classes=('person', 'dog')):
        return AutoAnnotateWorker(
            'image.jpg', list(classes),
            box_threshold=0.35, text_threshold=0.25, model='tiny')

    def test_run_emits_finished_with_detections(self):
        worker = self._make_worker()
        events = []
        worker.status.connect(lambda text: events.append(('status', text)))
        worker.finished.connect(
            lambda detections: events.append(('finished', list(detections))))
        worker.failed.connect(
            lambda message: events.append(('failed', message)))
        worker.cancelled.connect(lambda: events.append(('cancelled',)))

        original = auto_annotate.detect_objects
        auto_annotate.detect_objects = lambda *args, **kwargs: DETECTIONS
        self.addCleanup(
            lambda: setattr(auto_annotate, 'detect_objects', original))
        original_load = auto_annotate._load_model
        auto_annotate._load_model = lambda model, device='cpu': None
        self.addCleanup(
            lambda: setattr(auto_annotate, '_load_model', original_load))

        worker.run()
        self.assertEqual([event[0] for event in events],
                         ['status', 'status', 'finished'])
        self.assertEqual(events[-1][1], DETECTIONS)

    def test_run_emits_failed_on_detector_error(self):
        worker = self._make_worker()
        failures = []
        worker.failed.connect(failures.append)

        original = auto_annotate.detect_objects

        def raise_error(*args, **kwargs):
            raise ZeroShotDetectorError('no deps')

        auto_annotate.detect_objects = raise_error
        self.addCleanup(
            lambda: setattr(auto_annotate, 'detect_objects', original))
        original_load = auto_annotate._load_model
        auto_annotate._load_model = lambda model, device='cpu': None
        self.addCleanup(
            lambda: setattr(auto_annotate, '_load_model', original_load))

        worker.run()
        self.assertEqual(failures, ['no deps'])

    def test_cancel_before_run_emits_cancelled(self):
        worker = self._make_worker()
        cancelled = []
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.cancel()
        worker.run()
        self.assertEqual(cancelled, [True])

    def test_custom_yolo_routes_thresholds_to_loaded_detector(self):
        detector = mock.Mock()
        detector.detect.return_value = [DETECTIONS[0]]
        worker = AutoAnnotateWorker(
            'image.jpg', [], mode='custom_yolo',
            custom_model_path='trusted.pt',
            confidence_threshold=0.37, iou_threshold=0.61)
        finished = []
        failures = []
        worker.finished.connect(finished.append)
        worker.failed.connect(failures.append)

        with mock.patch(
                'libs.auto_annotate._load_custom_yolo_model',
                return_value=detector) as load_model:
            worker.run()

        load_model.assert_called_once_with(
            'trusted.pt', confidence_threshold=0.37, iou_threshold=0.61,
            device='cpu')
        detector.detect.assert_called_once_with('image.jpg')
        self.assertEqual(finished, [[DETECTIONS[0]]])
        self.assertEqual(failures, [])

    def test_yolo_world_routes_prompts_thresholds_and_device(self):
        worker = AutoAnnotateWorker(
            'image.jpg', ['drone', 'bird'], model='yolov8s-worldv2',
            box_threshold=0.41, text_threshold=0.22,
            iou_threshold=0.58, device='cuda')
        statuses = []
        finished = []
        worker.status.connect(statuses.append)
        worker.finished.connect(finished.append)

        with mock.patch(
                'libs.auto_annotate._load_model',
                return_value=None) as load_model, mock.patch(
                    'libs.auto_annotate.detect_objects',
                    return_value=[DETECTIONS[0]]) as detect:
            worker.run()

        load_model.assert_called_once_with(
            'yolov8s-worldv2', device='cuda')
        detect.assert_called_once_with(
            'image.jpg', ['drone', 'bird'], box_threshold=0.41,
            text_threshold=0.22, model='yolov8s-worldv2', device='cuda',
            iou_threshold=0.58)
        self.assertIn('YOLO-World', statuses[0])
        self.assertEqual(finished, [[DETECTIONS[0]]])


class TestBatchAutoAnnotateWorker(TestCase):

    def test_remove_last_pending_record_removes_empty_sidecar(self):
        with tempfile.TemporaryDirectory() as root_dir:
            annotation_path = os.path.join(root_dir, 'sample.txt')
            mark_pending(annotation_path, {'boxes': 1})
            state_path = os.path.join(root_dir, STATE_FILENAME)
            self.assertTrue(os.path.isfile(state_path))

            self.assertTrue(remove_pending_record(annotation_path))

            self.assertFalse(os.path.exists(state_path))
            self.assertFalse(remove_pending_record(annotation_path))

    def test_pending_extension_survives_corrupt_optional_sidecar(self):
        with tempfile.TemporaryDirectory() as root_dir:
            annotation_path = os.path.join(root_dir, 'sample.txt')
            with open(pending_annotation_path(annotation_path), 'w') as stream:
                stream.write('')
            with open(os.path.join(root_dir, STATE_FILENAME), 'w') as stream:
                stream.write('{not-json')
            self.assertTrue(is_pending(annotation_path))
            self.assertTrue(mark_reviewed(annotation_path))
            self.assertTrue(os.path.isfile(annotation_path))
            self.assertFalse(is_pending(annotation_path))

    def test_writes_provisional_yolo_labels_and_review_sidecar(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'sample.png')
            annotation_path = os.path.join(root_dir, 'labels', 'sample.txt')
            image = QImage(100, 80, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            worker = BatchAutoAnnotateWorker(
                [{'image_path': image_path,
                  'annotation_path': annotation_path}],
                ['person'], class_list=['existing', 'person'])
            finished = []
            worker.finished.connect(finished.append)

            with mock.patch('libs.auto_annotate.detect_objects',
                            return_value=[DETECTIONS[0]]) as detector, \
                    mock.patch('libs.auto_annotate._load_model',
                               return_value=None):
                worker.run()

            self.assertEqual(len(finished), 1)
            self.assertEqual(len(finished[0]['completed']), 1)
            self.assertTrue(is_pending(annotation_path))
            self.assertFalse(os.path.exists(annotation_path))
            self.assertEqual(detector.call_args.args[1], ['person'])
            with open(pending_annotation_path(annotation_path)) as stream:
                rows = stream.read().splitlines()
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0].startswith('1 0.350000 0.387500 '))
            with open(os.path.join(root_dir, 'labels', 'classes.txt')) as stream:
                self.assertEqual(stream.read(), 'existing\nperson\n')
            state = load_review_state(os.path.dirname(annotation_path))
            self.assertEqual(state['pending']['sample.txt']['boxes'], 1)
            self.assertEqual(
                state['pending']['sample.txt']['ai_shape_indices'], [0])

    def test_malformed_per_image_metadata_is_ignored(self):
        with tempfile.TemporaryDirectory() as root_dir:
            annotation_path = os.path.join(root_dir, 'sample.txt')
            with open(os.path.join(root_dir, STATE_FILENAME), 'w') as stream:
                stream.write(
                    '{"version": 1, "pending": {"sample.txt": "bad"}}')
            self.assertEqual(pending_details(annotation_path), {})
            # Unexpected caller metadata is also non-fatal and normalized.
            mark_pending(annotation_path, details='not-a-dict')
            self.assertEqual(
                set(pending_details(annotation_path)), {'updated_at'})

    def test_empty_detection_is_pending_not_confirmed_negative(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'empty.png')
            annotation_path = os.path.join(root_dir, 'empty.txt')
            image = QImage(20, 10, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            worker = BatchAutoAnnotateWorker(
                [{'image_path': image_path,
                  'annotation_path': annotation_path}], ['target'])
            with mock.patch('libs.auto_annotate.detect_objects',
                            return_value=[]), \
                    mock.patch('libs.auto_annotate._load_model',
                               return_value=None):
                worker.run()
            self.assertFalse(os.path.exists(annotation_path))
            self.assertEqual(
                os.path.getsize(pending_annotation_path(annotation_path)), 0)
            self.assertTrue(is_pending(annotation_path))

    def test_custom_yolo_merges_native_classes_before_first_label(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'custom.png')
            annotation_path = os.path.join(
                root_dir, 'labels', 'custom.txt')
            image = QImage(100, 80, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))

            detector = mock.Mock()
            detector.class_names = ['Fixed_Wing_UAV']
            detector.detect.return_value = [{
                'label': 'Fixed_Wing_UAV',
                'score': 0.91,
                'box': [10, 12, 60, 50],
            }]
            worker = BatchAutoAnnotateWorker(
                [{'image_path': image_path,
                  'annotation_path': annotation_path}],
                [], class_list=['existing'], mode='custom_yolo',
                custom_model_path='trusted.pt',
                confidence_threshold=0.31, iou_threshold=0.64)
            finished = []
            worker.finished.connect(finished.append)

            with mock.patch(
                    'libs.auto_annotate._load_custom_yolo_model',
                    return_value=detector) as load_model:
                worker.run()

            load_model.assert_called_once_with(
                'trusted.pt', confidence_threshold=0.31,
                iou_threshold=0.64, device='cpu')
            detector.detect.assert_called_once_with(image_path)
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0]['failed'], [])
            self.assertEqual(
                finished[0]['classes'], ['existing', 'Fixed_Wing_UAV'])
            with open(os.path.join(
                    root_dir, 'labels', 'classes.txt')) as stream:
                self.assertEqual(
                    stream.read(), 'existing\nFixed_Wing_UAV\n')
            with open(pending_annotation_path(annotation_path)) as stream:
                self.assertTrue(stream.read().startswith(
                    '1 0.350000 0.387500 '))
            self.assertEqual(
                pending_details(annotation_path)['source'],
                'batch-custom-yolo')

    def test_custom_yolo_rejects_output_outside_native_class_mapping(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'unknown.png')
            annotation_path = os.path.join(
                root_dir, 'labels', 'unknown.txt')
            image = QImage(40, 30, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))

            detector = mock.Mock()
            detector.class_names = ['Fixed_Wing_UAV']
            detector.detect.return_value = [{
                'label': 'unexpected',
                'score': 0.8,
                'box': [2, 3, 20, 18],
            }]
            worker = BatchAutoAnnotateWorker(
                [{'image_path': image_path,
                  'annotation_path': annotation_path}],
                [], mode='custom_yolo', custom_model_path='trusted.pt')
            finished = []
            worker.finished.connect(finished.append)

            with mock.patch(
                    'libs.auto_annotate._load_custom_yolo_model',
                    return_value=detector):
                worker.run()

            self.assertEqual(len(finished), 1)
            self.assertEqual(len(finished[0]['failed']), 1)
            self.assertIn(
                'outside the validated class mapping',
                finished[0]['failed'][0]['error'])
            self.assertFalse(os.path.exists(
                pending_annotation_path(annotation_path)))
            with open(os.path.join(
                    root_dir, 'labels', 'classes.txt')) as stream:
                self.assertEqual(stream.read(), 'Fixed_Wing_UAV\n')


class TestMainWindowAutoAnnotateFlow(TestCase):
    """End-to-end approval flow with the real MainWindow (headless).

    One QApplication is shared by every test in this class: creating a
    second QApplication while worker threads run is undefined behavior
    in Qt and intermittently crashes the interpreter on Windows.
    """

    app = None

    def setUp(self):
        if TestMainWindowAutoAnnotateFlow.app is None:
            TestMainWindowAutoAnnotateFlow.app = (
                QApplication.instance() or QApplication([]))
        self.app = TestMainWindowAutoAnnotateFlow.app
        self.settings_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.settings_dir.cleanup)
        self.addCleanup(self._close_window)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.win = MainWindow(
            None,
            os.path.join(repo_root, 'data', 'predefined_classes.txt'))
        self.win.settings.path = os.path.join(
            self.settings_dir.name, '.labelImgSettings.pkl')

        self.root_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.root_dir.cleanup)
        self.image_dir = os.path.join(self.root_dir.name, 'images')
        self.label_dir = os.path.join(self.root_dir.name, 'labels')
        os.mkdir(self.image_dir)
        os.mkdir(self.label_dir)
        with open(os.path.join(self.label_dir, 'classes.txt'), 'w') as stream:
            stream.write('target\n')
        self.image_path = os.path.join(self.image_dir, 'a.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(self.image_path))

        self.win.default_save_dir = self.label_dir
        self.win.set_format(FORMAT_YOLO)
        self.assertTrue(self.win.load_file(self.image_path))
        # Mirror what a YOLO load does to the label vocabulary so the
        # saved classes.txt is deterministic in the assertions below.
        self.win.label_hist[:] = ['target']
        self.auto_params = {
            'device': 'cpu',
            'classes': ['person', 'dog'],
            'model': 'tiny',
            'box_threshold': 0.35,
            'text_threshold': 0.25,
        }
        self.assertTrue(
            self.win.apply_auto_annotate_config(self.auto_params))

    def _close_window(self):
        self.win.auto_annotate_dialog.shutdown_compute_environment_worker()
        self.win.set_clean()
        self.win.close()

    def _run_detection_and_wait(self, detections=DETECTIONS):
        """Click Run with stubbed model loading; wait for the worker."""
        with mock.patch('libs.auto_annotate.detect_objects',
                        return_value=detections), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.win.auto_run_button.click()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

    def _add_manual_shape(self, label='target'):
        shape = Shape(label=label)
        for point in ((5, 5), (20, 5), (20, 18), (5, 18)):
            shape.add_point(QPointF(*point))
        shape.close()
        self.win.apply_shape_review_style(shape)
        self.win.canvas.add_shape(shape)
        self.win.add_label(shape)
        self.win.set_dirty()
        return shape

    def _custom_params(self):
        model_path = os.path.join(self.root_dir.name, 'trusted.pt')
        with open(model_path, 'wb') as stream:
            stream.write(b'trusted-test-checkpoint')
        return {
            'mode': 'custom_yolo',
            'device': 'cpu',
            'classes': ['Fixed_Wing_UAV'],
            'model': 'tiny',
            'box_threshold': 0.35,
            'text_threshold': 0.25,
            'custom_model_path': model_path,
            'confidence_threshold': 0.33,
            'iou_threshold': 0.62,
        }

    def test_main_window_applies_and_routes_custom_yolo_single_config(self):
        params = self._custom_params()
        self.assertTrue(self.win.apply_auto_annotate_config(params))
        self.assertEqual(self.win.auto_annotate_params, params)

        detector = mock.Mock()
        detector.detect.return_value = [{
            'label': 'Fixed_Wing_UAV',
            'score': 0.92,
            'box': [10, 12, 60, 50],
        }]
        constructor_calls = []

        def create_worker(*args, **kwargs):
            constructor_calls.append((args, kwargs))
            return AutoAnnotateWorker(*args, **kwargs)

        with mock.patch(
                'labelImg.AutoAnnotateWorker', side_effect=create_worker), \
                mock.patch(
                    'libs.auto_annotate._load_custom_yolo_model',
                    return_value=detector):
            self.win.auto_run_button.click()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

        self.assertEqual(len(constructor_calls), 1)
        args, kwargs = constructor_calls[0]
        self.assertEqual(args, (self.image_path, ['Fixed_Wing_UAV']))
        self.assertEqual(kwargs['mode'], 'custom_yolo')
        self.assertEqual(kwargs['custom_model_path'],
                         params['custom_model_path'])
        self.assertEqual(kwargs['confidence_threshold'], 0.33)
        self.assertEqual(kwargs['iou_threshold'], 0.62)
        detector.detect.assert_called_once_with(self.image_path)
        self.assertEqual(
            [shape.label for shape in self.win.canvas.shapes],
            ['Fixed_Wing_UAV'])

    def test_main_window_accepts_yolo_world_configuration(self):
        params = dict(self.auto_params)
        params.update({
            'model': 'yolov8x-worldv2',
            'iou_threshold': 0.58,
            'device': 'cuda',
        })

        self.assertTrue(self.win.apply_auto_annotate_config(params))
        self.assertEqual(
            self.win.auto_annotate_params['model'], 'yolov8x-worldv2')
        self.assertEqual(self.win.auto_annotate_params['iou_threshold'], 0.58)
        self.assertEqual(self.win.auto_annotate_params['device'], 'cuda')

    def test_main_window_routes_custom_yolo_batch_config(self):
        params = self._custom_params()
        params['device'] = 'cuda'
        self.assertTrue(self.win.apply_auto_annotate_config(params))
        self.win.m_img_list = [self.image_path]

        detector = mock.Mock()
        detector.class_names = ['Fixed_Wing_UAV']
        detector.detect.return_value = [{
            'label': 'Fixed_Wing_UAV',
            'score': 0.89,
            'box': [8, 9, 40, 35],
        }]
        constructor_calls = []

        def create_worker(*args, **kwargs):
            constructor_calls.append((args, kwargs))
            return BatchAutoAnnotateWorker(*args, **kwargs)

        with mock.patch(
                'labelImg.QMessageBox.question',
                return_value=QMessageBox.Yes), \
                mock.patch(
                    'labelImg.BatchAutoAnnotateWorker',
                    side_effect=create_worker), \
                mock.patch(
                    'libs.auto_annotate._load_custom_yolo_model',
                    return_value=detector):
            self.win.run_configured_batch_auto_annotate()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

        self.assertEqual(len(constructor_calls), 1)
        _args, kwargs = constructor_calls[0]
        self.assertEqual(kwargs['mode'], 'custom_yolo')
        self.assertEqual(kwargs['custom_model_path'],
                         params['custom_model_path'])
        self.assertEqual(kwargs['confidence_threshold'], 0.33)
        self.assertEqual(kwargs['iou_threshold'], 0.62)
        self.assertEqual(kwargs['device'], 'cuda')
        self.assertTrue(is_pending(os.path.join(self.label_dir, 'a.txt')))

    def test_detection_becomes_editable_pending_then_image_is_approved(self):
        self._run_detection_and_wait()

        label_path = os.path.join(self.label_dir, 'a.txt')
        self.assertEqual(self.win.canvas.proposals, [])
        self.assertFalse(hasattr(self.win, 'auto_annotate_dock'))
        self.assertFalse(hasattr(self.win, 'auto_batch_button'))
        self.assertEqual(
            [self.win.auto_run_button.text(),
             self.win.auto_clear_ai_button.text(),
             self.win.auto_approve_next_button.text()],
            ['Annotate Current Image', 'Clear AI Annotations',
             'Approve & Next'])
        self.assertFalse(self.win.dirty)
        self.assertEqual(len(self.win.canvas.shapes), 2)
        self.assertEqual(self.win.canvas.shapes[0].label, 'person')
        self.assertTrue(all(
            shape.dashed for shape in self.win.canvas.shapes))
        self.assertTrue(all(
            shape.auto_generated for shape in self.win.canvas.shapes))
        self.assertTrue(all(
            shape.line_color == AI_BOX_LINE_COLOR
            for shape in self.win.canvas.shapes))
        self.assertTrue(is_pending(label_path))
        self.assertFalse(os.path.exists(label_path))
        self.assertFalse(self.win.actions.save.isEnabled())
        self.assertTrue(self.win.actions.saveAs.isEnabled())
        self.assertFalse(self.win.auto_run_button.isEnabled())
        self.assertTrue(self.win.auto_approve_next_button.isEnabled())

        # AI boxes are normal canvas shapes: resize one and delete the false
        # positive, then save the edited pending annotation.
        shape = self.win.canvas.shapes[0]
        shape.points[0].setX(15)
        self.win.canvas.selected_shape = shape
        self.win.shape_moved()
        false_positive = self.win.canvas.shapes[1]
        self.win.canvas.selected_shape = false_positive
        self.win.delete_selected_shape()
        manual_shape = self._add_manual_shape()
        self.assertFalse(manual_shape.auto_generated)
        self.assertFalse(manual_shape.dashed)
        self.assertEqual(
            manual_shape.line_color, generate_color_by_text('target'))
        self.assertTrue(self.win.dirty)
        self.win.save_file()
        with open(pending_annotation_path(label_path)) as stream:
            rows = [line for line in stream.read().splitlines() if line]
        self.assertEqual(len(rows), 2)
        self.assertTrue(self.win.canvas.shapes[0].dashed)
        self.assertFalse(self.win.canvas.shapes[1].dashed)
        self.assertEqual(
            pending_details(label_path)['ai_shape_indices'], [0])

        # A complete reload reconstructs provenance from sidecar metadata.
        self.assertTrue(self.win.load_file(self.image_path))
        self.assertEqual(
            [shape.auto_generated for shape in self.win.canvas.shapes],
            [True, False])
        self.assertEqual(
            [shape.dashed for shape in self.win.canvas.shapes],
            [True, False])
        self.assertEqual(
            self.win.canvas.shapes[0].line_color, AI_BOX_LINE_COLOR)
        self.assertEqual(
            self.win.canvas.shapes[1].line_color,
            generate_color_by_text('target'))

        self.win.auto_approve_next_button.click()
        self.assertFalse(is_pending(label_path))
        self.assertTrue(os.path.isfile(label_path))
        self.assertTrue(all(
            not shape.auto_generated for shape in self.win.canvas.shapes))
        self.assertTrue(all(
            not shape.dashed for shape in self.win.canvas.shapes))
        self.assertEqual(
            self.win.canvas.shapes[0].line_color,
            generate_color_by_text('person'))
        self.assertEqual(self.win.file_path, self.image_path)

    def test_single_detection_preserves_disk_class_id_order(self):
        classes_path = os.path.join(self.label_dir, 'classes.txt')
        with open(classes_path, 'w') as stream:
            stream.write('zebra\ntarget\n')
        # An unannotated image does not pass through YoloReader, so this
        # deliberately simulates stale predefined classes in memory.
        self.win.label_hist[:] = ['wrong-order']

        self._run_detection_and_wait()

        with open(classes_path) as stream:
            self.assertEqual(
                stream.read().splitlines(),
                ['zebra', 'target', 'person', 'dog'])
        label_path = os.path.join(self.label_dir, 'a.txt')
        with open(pending_annotation_path(label_path)) as stream:
            class_ids = [
                int(line.split()[0]) for line in stream if line.strip()
            ]
        self.assertEqual(class_ids, [2, 3])

    def test_single_detection_refuses_unknown_existing_class_mapping(self):
        os.remove(os.path.join(self.label_dir, 'classes.txt'))
        with open(os.path.join(self.label_dir, 'existing.txt'), 'w') as stream:
            stream.write('4 0.5 0.5 0.2 0.2\n')

        params = dict(self.auto_params)
        params['classes'] = ['person']
        self.win.run_auto_annotate(params)

        self.assertIsNone(self.win.auto_annotate_thread)
        self.assertIn(
            'classes.txt', self.win.statusBar().currentMessage())
        self.assertFalse(os.path.exists(os.path.join(
            self.label_dir, 'a.txt.labelimgx-pending')))

    def test_batch_ui_lock_blocks_manual_writes_and_navigation(self):
        original_canvas_state = self.win.canvas.isEnabled()
        original_file_dock_state = self.win.file_dock.isEnabled()
        original_create_state = self.win.actions.create.isEnabled()
        self.win.batch_auto_annotate_running = True
        self.win.set_batch_annotation_ui_locked(True)
        try:
            self.assertFalse(self.win.canvas.isEnabled())
            self.assertFalse(self.win.file_dock.isEnabled())
            self.assertFalse(self.win.actions.create.isEnabled())
            self.assertFalse(self.win.actions.openDir.isEnabled())
            self.assertFalse(self.win.actions.changeSaveDir.isEnabled())
            self.assertFalse(self.win.actions.openNext.isEnabled())
            self.assertTrue(self.win.tools.isEnabled())
            self.assertTrue(self.win.actions.autoAnnotate.isEnabled())
            with mock.patch.object(self.win, '_save_file') as save_file:
                self.win.save_file()
                save_file.assert_not_called()
            current_path = self.win.file_path
            self.win.open_next_image()
            self.assertEqual(self.win.file_path, current_path)
        finally:
            self.win.batch_auto_annotate_running = False
            self.win.set_batch_annotation_ui_locked(False)

        self.assertEqual(
            self.win.canvas.isEnabled(), original_canvas_state)
        self.assertEqual(
            self.win.file_dock.isEnabled(), original_file_dock_state)
        self.assertEqual(
            self.win.actions.create.isEnabled(), original_create_state)

    def test_running_job_blocks_format_save_dir_and_analysis_changes(self):
        thread = mock.Mock()
        thread.isRunning.return_value = True
        self.win.auto_annotate_thread = thread
        self.win.auto_annotate_running = True
        original_format = self.win.label_file_format
        original_save_dir = self.win.default_save_dir
        try:
            self.win.change_format()
            self.assertEqual(self.win.label_file_format, original_format)

            with mock.patch(
                    'labelImg.QFileDialog.getExistingDirectory') as chooser:
                self.win.change_save_dir_dialog()
                chooser.assert_not_called()
                self.win.open_dir_dialog()
                chooser.assert_not_called()
            self.assertEqual(self.win.default_save_dir, original_save_dir)

            other_dir = os.path.join(self.root_dir.name, 'other-images')
            os.mkdir(other_dir)
            original_image_dir = self.win.dir_name
            self.win.import_dir_images(other_dir)
            self.assertEqual(self.win.dir_name, original_image_dir)

            self.win.show_dataset_analysis_page()
            self.assertFalse(self.win.analysis_mode)
            self.assertIn(
                'Cancel AI annotation',
                self.win.statusBar().currentMessage())
        finally:
            self.win.auto_annotate_thread = None
            self.win.auto_annotate_running = False
            self.win.update_auto_annotate_controls()

    def test_empty_detection_is_editable_pending_negative_candidate(self):
        self._run_detection_and_wait([])
        label_path = os.path.join(self.label_dir, 'a.txt')
        self.assertEqual(self.win.canvas.proposals, [])
        self.assertEqual(len(self.win.canvas.shapes), 0)
        self.assertFalse(self.win.dirty)
        self.assertTrue(is_pending(label_path))
        self.assertEqual(
            os.path.getsize(pending_annotation_path(label_path)), 0)
        self.assertIn('no detections', self.win.annotation_status_label.text())
        self.assertFalse(self.win.canvas.no_object_status)

        self.win.auto_approve_next_button.click()
        self.assertTrue(os.path.isfile(label_path))
        self.assertEqual(os.path.getsize(label_path), 0)
        self.assertTrue(self.win.canvas.no_object_status)

    def test_clear_ai_only_returns_image_to_unannotated(self):
        self._run_detection_and_wait([DETECTIONS[0]])
        label_path = os.path.join(self.label_dir, 'a.txt')
        self.assertTrue(is_pending(label_path))
        self.assertTrue(self.win.auto_clear_ai_button.isEnabled())

        self.win.auto_clear_ai_button.click()

        self.assertFalse(is_pending(label_path))
        self.assertFalse(os.path.exists(label_path))
        self.assertEqual(self.win.canvas.shapes, [])
        self.assertIn('Unlabeled', self.win.annotation_status_label.text())
        self.assertFalse(self.win.auto_approve_next_button.isEnabled())
        self.assertFalse(self.win.auto_clear_ai_button.isEnabled())
        self.assertEqual(
            self.win.annotation_state_for_image(self.image_path),
            'unannotated')

    def test_clear_ai_keeps_manual_boxes_as_reviewed_annotation(self):
        self._run_detection_and_wait([DETECTIONS[0]])
        self._add_manual_shape('target')
        label_path = os.path.join(self.label_dir, 'a.txt')
        self.win.save_file()
        self.assertFalse(self.win.dirty)

        self.win.auto_clear_ai_button.click()

        self.assertFalse(is_pending(label_path))
        self.assertTrue(os.path.isfile(label_path))
        self.assertEqual(
            [shape.label for shape in self.win.canvas.shapes], ['target'])
        self.assertTrue(all(
            not shape.auto_generated and not shape.dashed
            for shape in self.win.canvas.shapes))
        self.assertFalse(self.win.auto_approve_next_button.isEnabled())
        self.assertEqual(
            self.win.annotation_state_for_image(self.image_path),
            'annotated')
        with open(label_path) as stream:
            rows = [line for line in stream.read().splitlines() if line]
        self.assertEqual(len(rows), 1)

    def test_clear_ai_restores_existing_reviewed_annotation(self):
        label_path = os.path.join(self.label_dir, 'a.txt')
        original = '0 0.5 0.5 0.2 0.2\n'
        with open(label_path, 'w') as stream:
            stream.write(original)
        self.assertTrue(self.win.load_file(self.image_path))
        self._run_detection_and_wait([DETECTIONS[0]])
        self.assertTrue(is_pending(label_path))

        self.win.auto_clear_ai_button.click()

        self.assertFalse(is_pending(label_path))
        with open(label_path) as stream:
            self.assertEqual(stream.read(), original)
        self.assertEqual(
            [shape.label for shape in self.win.canvas.shapes], ['target'])
        self.assertTrue(all(
            not shape.auto_generated and not shape.dashed
            for shape in self.win.canvas.shapes))

    def test_rerunning_ai_keeps_last_reviewed_file_until_approval(self):
        label_path = os.path.join(self.label_dir, 'a.txt')
        original = '0 0.5 0.5 0.2 0.2\n'
        with open(label_path, 'w') as stream:
            stream.write(original)
        self.assertTrue(self.win.load_file(self.image_path))
        self.assertEqual(len(self.win.canvas.shapes), 1)

        self._run_detection_and_wait([DETECTIONS[0]])
        with open(label_path) as stream:
            self.assertEqual(stream.read(), original)
        self.assertTrue(is_pending(label_path))
        self.assertEqual(len(self.win.canvas.shapes), 2)
        self.assertEqual(
            [shape.auto_generated for shape in self.win.canvas.shapes],
            [False, True])
        self.assertEqual(
            [shape.dashed for shape in self.win.canvas.shapes],
            [False, True])
        self.assertEqual(
            self.win.canvas.shapes[0].line_color,
            generate_color_by_text('target'))
        self.assertEqual(
            self.win.canvas.shapes[1].line_color, AI_BOX_LINE_COLOR)

        self.win.auto_approve_next_button.click()
        with open(label_path) as stream:
            self.assertEqual(len(stream.read().splitlines()), 2)
        self.assertFalse(is_pending(label_path))
        self.assertTrue(all(
            not shape.auto_generated and not shape.dashed
            for shape in self.win.canvas.shapes))

    def test_approve_next_saves_review_and_advances(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))
        self.win.import_dir_images(self.image_dir)
        self._run_detection_and_wait([DETECTIONS[0]])
        self.win.auto_approve_next_button.click()
        self.assertTrue(os.path.isfile(os.path.join(self.label_dir, 'a.txt')))
        self.assertEqual(self.win.file_path, second_path)

    def test_batch_creates_pending_filter_and_review_next_workflow(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))
        self.win.import_dir_images(self.image_dir)
        # Disk classes are authoritative even if the in-memory history is
        # stale because the first image had no label to load.
        self.win.label_hist[:] = ['stale-memory-class']
        params = dict(self.auto_params)
        params['classes'] = ['person']
        self.assertTrue(self.win.apply_auto_annotate_config(params))

        with mock.patch('labelImg.QMessageBox.question',
                        return_value=QMessageBox.Yes), \
                mock.patch('libs.auto_annotate.detect_objects',
                           return_value=[DETECTIONS[0]]), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.win.run_configured_batch_auto_annotate()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

        first_label = os.path.join(self.label_dir, 'a.txt')
        second_label = os.path.join(self.label_dir, 'b.txt')
        self.assertTrue(is_pending(first_label))
        self.assertTrue(is_pending(second_label))
        with open(os.path.join(self.label_dir, 'classes.txt')) as stream:
            self.assertEqual(stream.read(), 'target\nperson\n')
        self.assertEqual(
            [self.win.file_list_widget.item(row).checkState()
             for row in range(2)],
            [Qt.PartiallyChecked, Qt.PartiallyChecked])

        pending_index = self.win.file_filter_combo.findData('ai_pending')
        self.win.file_filter_combo.setCurrentIndex(pending_index)
        self.assertEqual(self.win.file_count_label.text(), 'AI Pending 1/2')
        self.assertTrue(all(
            shape.dashed for shape in self.win.canvas.shapes))
        self.assertTrue(self.win.auto_approve_next_button.isEnabled())
        self.win.auto_approve_next_button.click()
        self.assertFalse(is_pending(first_label))
        self.assertTrue(os.path.isfile(first_label))
        self.assertEqual(self.win.file_path, second_path)
        self.assertEqual(self.win.file_count_label.text(), 'AI Pending 1/1')
        self.assertTrue(all(
            shape.dashed for shape in self.win.canvas.shapes))
        self.win.auto_approve_next_button.click()
        self.assertFalse(is_pending(second_label))
        self.assertTrue(os.path.isfile(second_label))
        self.assertTrue(all(
            not shape.dashed for shape in self.win.canvas.shapes))
        self.assertEqual(self.win.file_count_label.text(), 'AI Pending 0/0')

    def test_batch_progress_is_modal_until_worker_really_finishes(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))
        self.win.import_dir_images(self.image_dir)

        inference_started = threading.Event()
        release_inference = threading.Event()

        def blocking_detection(*_args, **_kwargs):
            inference_started.set()
            release_inference.wait(3)
            return [DETECTIONS[0]]

        with mock.patch('labelImg.QMessageBox.question',
                        return_value=QMessageBox.Yes), \
                mock.patch('libs.auto_annotate.detect_objects',
                           side_effect=blocking_detection), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.win.run_configured_batch_auto_annotate()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            self.assertTrue(inference_started.wait(1))
            self.app.processEvents()

            progress = self.win.batch_progress_dialog
            self.assertTrue(progress.isVisible())
            self.assertTrue(progress.isModal())
            self.assertIs(QApplication.activeModalWidget(), progress)
            self.assertEqual(progress.current_label.text(), 'a.png')
            self.assertFalse(self.win.canvas.isEnabled())
            progress.close()
            progress.reject()
            self.app.processEvents()
            self.assertTrue(progress.isVisible())

            close_event = mock.Mock()
            with mock.patch('labelImg.QMessageBox.information') as information:
                self.win.closeEvent(close_event)
                information.assert_not_called()
            close_event.ignore.assert_called_once_with()
            self.assertTrue(self.win.auto_annotate_cancel_requested)
            self.assertTrue(progress.cancellation_requested)
            self.assertTrue(progress.isVisible())

            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            release_inference.set()
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()
            self.app.processEvents()

        self.assertFalse(progress.isVisible())
        self.assertFalse(progress.running)
        self.assertTrue(self.win.canvas.isEnabled())

    def test_batch_constructor_failure_does_not_lock_the_interface(self):
        self.win.m_img_list = [self.image_path]
        with mock.patch('labelImg.QMessageBox.question',
                        return_value=QMessageBox.Yes), \
                mock.patch('labelImg.BatchAutoAnnotateWorker',
                           side_effect=RuntimeError('cannot create worker')):
            self.win.run_configured_batch_auto_annotate()

        self.assertIsNone(self.win.auto_annotate_thread)
        self.assertIsNone(self.win.auto_annotate_worker)
        self.assertFalse(self.win.batch_auto_annotate_running)
        self.assertFalse(self.win.batch_progress_dialog.isVisible())
        self.assertTrue(self.win.canvas.isEnabled())
        self.assertIn(
            'Could not start batch annotation',
            self.win.statusBar().currentMessage())

    def test_switching_image_reloads_editable_pending_boxes(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))

        self._run_detection_and_wait()
        self.assertEqual(len(self.win.canvas.shapes), 2)

        self.assertTrue(self.win.load_file(second_path))
        self.assertEqual(len(self.win.canvas.shapes), 0)
        self.assertTrue(self.win.load_file(self.image_path))
        self.assertEqual(len(self.win.canvas.shapes), 2)
        self.assertTrue(all(
            shape.dashed for shape in self.win.canvas.shapes))

    def test_legacy_single_pending_infers_appended_ai_boxes(self):
        label_path = os.path.join(self.label_dir, 'a.txt')
        with open(pending_annotation_path(label_path), 'w') as stream:
            stream.write('0 0.2 0.2 0.1 0.1\n')
            stream.write('0 0.7 0.7 0.1 0.1\n')
        # post16 sidecars did not yet contain per-shape indices.  Single-run
        # detections were appended after already reviewed/manual shapes.
        mark_pending(label_path, {
            'source': 'single-auto-annotate',
            'boxes': 2,
            'detected_boxes': 1,
        })

        self.assertTrue(self.win.load_file(self.image_path))
        self.assertEqual(
            [shape.auto_generated for shape in self.win.canvas.shapes],
            [False, True])
        self.assertEqual(
            [shape.dashed for shape in self.win.canvas.shapes],
            [False, True])
        self.assertEqual(
            self.win.canvas.shapes[1].line_color, AI_BOX_LINE_COLOR)

        # The next pending save upgrades the old sidecar representation.
        self.win.set_dirty()
        self.win.save_file()
        self.assertEqual(
            pending_details(label_path)['ai_shape_indices'], [1])

    def test_approving_clears_no_object_marker(self):
        self.win.actions.noObject.trigger()
        negative_path = os.path.join(self.label_dir, 'a.txt')
        self.assertTrue(os.path.isfile(negative_path))
        self.assertTrue(self.win.is_negative_image)

        self._run_detection_and_wait()
        # The last reviewed negative stays on disk as a rollback-safe version
        # until the new AI-assisted edit is approved.
        self.assertTrue(os.path.exists(negative_path))
        self.assertEqual(os.path.getsize(negative_path), 0)
        self.assertFalse(self.win.is_negative_image)
        self.assertFalse(self.win.canvas.no_object_status)
        self.assertEqual(len(self.win.canvas.shapes), 2)
        self.assertTrue(is_pending(negative_path))
        self.win.auto_approve_next_button.click()
        self.assertTrue(os.path.isfile(negative_path))
        self.assertGreater(os.path.getsize(negative_path), 0)
        self.assertFalse(any(
            shape.dashed for shape in self.win.canvas.shapes))

    def test_missing_dependencies_shows_install_hint(self):
        from libs.zero_shot_detector import ZeroShotDetectorError as _Error

        def raise_missing(*args, **kwargs):
            raise _Error(
                'Missing Python package(s): torch. python -m pip install '
                'torch "transformers==4.41.2" pillow')

        with mock.patch('libs.auto_annotate._load_model') as load_model:
            load_model.side_effect = raise_missing
            loop = QEventLoop()
            self.win.auto_run_button.click()
            thread = self.win.auto_annotate_thread
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

        self.assertIn('pip install', self.win.statusBar().currentMessage())
        self.assertEqual(len(self.win.canvas.proposals), 0)
        self.assertEqual(len(self.win.canvas.shapes), 0)
        self.assertFalse(self.win.dirty)

    def test_dialog_accepts_ascii_and_chinese_semicolon_separators(self):
        dialog = self.win.auto_annotate_dialog
        dialog.prepare({}, False, [])
        dialog.classes_edit.setText(u'person; car；dog，bus')
        self.assertEqual(
            dialog.get_params()['classes'],
            ['person', 'car', 'dog', 'bus'])

    def test_batch_dialog_result_applies_settings_and_starts_batch(self):
        self.win.m_img_list = [self.image_path]
        dialog = self.win.auto_annotate_dialog
        # This test covers MainWindow result routing, not the asynchronous
        # hardware probe.  Seed a completed CPU-only check so the mocked
        # exec_ cannot return before the real dialog would enable its actions.
        dialog._compute_environment = {
            'cuda_ready': False,
            'custom_yolo_cuda_ready': False,
            'nvidia_gpu_detected': False,
        }
        with mock.patch.object(
                dialog, 'exec_', return_value=dialog.BATCH_RESULT), \
                mock.patch.object(
                    self.win, 'run_configured_batch_auto_annotate') as start:
            self.win.show_auto_annotate_dialog()

        self.assertTrue(self.win.auto_annotate_configured)
        self.assertTrue(dialog.batch_button.isEnabled())
        start.assert_called_once_with()

    def test_clicking_active_icon_requests_worker_cancellation(self):
        worker = mock.Mock()
        thread = mock.Mock()
        thread.isRunning.return_value = True
        self.win.auto_annotate_worker = worker
        self.win.auto_annotate_thread = thread
        self.win.auto_annotate_running = True
        try:
            self.win.show_auto_annotate_dialog()

            worker.cancel.assert_called_once_with()
            self.assertTrue(self.win.auto_annotate_cancel_requested)
            self.assertFalse(self.win.actions.autoAnnotate.isEnabled())
            self.assertIn(
                'Cancelling',
                self.win.statusBar().currentMessage())
        finally:
            self.win.auto_annotate_worker = None
            self.win.auto_annotate_thread = None
            self.win.auto_annotate_running = False
            self.win.auto_annotate_cancel_requested = False
            self.win.update_auto_annotate_controls()

    def test_cancel_after_worker_deletion_is_ignored_safely(self):
        worker = mock.Mock()
        worker.cancel.side_effect = RuntimeError(
            'wrapped C/C++ object has been deleted')
        self.win.auto_annotate_worker = worker
        self.win.auto_annotate_terminal_received = False
        try:
            self.win.cancel_auto_annotate()

            self.assertTrue(self.win.auto_annotate_terminal_received)
            self.assertFalse(self.win.auto_annotate_cancel_requested)
        finally:
            self.win.auto_annotate_worker = None
            self.win.auto_annotate_terminal_received = False

    def test_shutdown_requests_cancel_without_terminating_thread(self):
        worker = mock.Mock()
        thread = mock.Mock()
        thread.isRunning.return_value = True
        self.win.auto_annotate_worker = worker
        self.win.auto_annotate_thread = thread
        try:
            self.assertFalse(self.win.shutdown_auto_annotate())
            worker.cancel.assert_called_once_with()
            thread.terminate.assert_not_called()
        finally:
            self.win.auto_annotate_worker = None
            self.win.auto_annotate_thread = None
            self.win.auto_annotate_cancel_requested = False
            self.win.auto_annotate_terminal_received = False

    def test_worker_is_deleted_when_single_detection_thread_finishes(self):
        with mock.patch('libs.auto_annotate.detect_objects',
                        return_value=[DETECTIONS[0]]), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.win.auto_run_button.click()
            worker = self.win.auto_annotate_worker
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(worker)
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()
            self.app.processEvents()

        self.assertTrue(sip.isdeleted(worker))
        self.assertIsNone(self.win.auto_annotate_worker)
        self.assertIsNone(self.win.auto_annotate_thread)

    def test_single_detection_recomputes_save_state_after_dirty_input(self):
        self._add_manual_shape()
        self.assertTrue(self.win.actions.save.isEnabled())

        self._run_detection_and_wait([DETECTIONS[0]])

        self.assertFalse(self.win.dirty)
        self.assertFalse(self.win.actions.save.isEnabled())
        self.assertTrue(self.win.actions.saveAs.isEnabled())
