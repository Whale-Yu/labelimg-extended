import os
import tempfile
from unittest import TestCase, mock

from PyQt5.QtCore import QEventLoop, Qt, QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QMessageBox

from labelImg import MainWindow
from libs.constants import FORMAT_YOLO

import libs.auto_annotate as auto_annotate
from libs.auto_annotate import (
    AutoAnnotateWorker, BatchAutoAnnotateWorker, build_proposal_records)
from libs.annotation_review import (
    STATE_FILENAME, is_pending, load_review_state, mark_reviewed,
    pending_annotation_path)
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
        self.assertEqual(shape.paint_label, True)
        self.assertIn('person', shape.label)
        self.assertIn('0.87', shape.label)
        points = shape.points
        self.assertEqual(len(points), 4)
        self.assertEqual(
            [(p.x(), p.y()) for p in points],
            [(10.0, 12.0), (60.0, 12.0), (60.0, 50.0), (10.0, 50.0)])

        self.assertEqual(auto_annotate.PROPOSAL_FILL_COLOR,
                         shape.fill_color)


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
        auto_annotate._load_model = lambda model: None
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
        auto_annotate._load_model = lambda model: None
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


class TestBatchAutoAnnotateWorker(TestCase):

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
        self.panel = self.win.auto_annotate_panel

    def _close_window(self):
        self.win.set_clean()
        self.win.close()

    def _run_detection_and_wait(self, detections=DETECTIONS):
        """Click Run with stubbed model loading; wait for the worker."""
        with mock.patch('libs.auto_annotate.detect_objects',
                        return_value=detections), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.panel.prompt_edit.setText('person, dog')
            self.panel.run_button.click()
            thread = self.win.auto_annotate_thread
            self.assertIsNotNone(thread)
            loop = QEventLoop()
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

    def test_approved_only_rows_become_saved_annotations(self):
        self._run_detection_and_wait()

        # Two proposals on the canvas and in the panel, all checked.
        self.assertEqual(len(self.win.canvas.proposals), 2)
        self.assertEqual(self.panel.table.rowCount(), 2)
        self.assertFalse(self.win.dirty)
        self.assertEqual(len(self.win.canvas.shapes), 0)

        # Untick the dog row, approve the rest.
        self.panel.table.item(1, 0).setCheckState(Qt.Unchecked)
        self.panel.approve_button.click()

        self.assertEqual(len(self.win.canvas.shapes), 1)
        self.assertEqual(self.win.canvas.shapes[0].label, 'person')
        self.assertFalse(self.win.canvas.shapes[0].dashed)
        # The unticked dog stays pending for further review.
        self.assertEqual(len(self.win.canvas.proposals), 1)
        self.assertIn('dog', self.win.canvas.proposals[0].label)
        self.assertEqual(self.panel.table.rowCount(), 1)
        self.assertEqual(
            self.panel.table.item(0, 0).checkState(), Qt.Unchecked)
        self.assertTrue(self.win.dirty)
        self.assertTrue(any(
            'person' in self.win.label_list.item(row).text()
            for row in range(self.win.label_list.count())))
        self.assertIn('person', self.win.label_hist)

        # Saving writes only the approved box.
        self.win.save_file()
        label_path = os.path.join(self.label_dir, 'a.txt')
        with open(label_path) as stream:
            rows = [line for line in stream.read().splitlines() if line]
        self.assertEqual(len(rows), 1)
        person_index = self.win.label_hist.index('person')
        self.assertTrue(rows[0].startswith('{} '.format(person_index)))
        with open(os.path.join(self.label_dir, 'classes.txt')) as stream:
            classes_content = stream.read()
        self.assertIn('target', classes_content)
        self.assertIn('person', classes_content)
        self.assertNotIn('dog', classes_content)

    def test_discard_all_keeps_image_untouched(self):
        self._run_detection_and_wait()
        self.assertTrue(self.panel.table.rowCount() == 2)

        self.panel.discard_button.click()

        self.assertEqual(self.win.canvas.proposals, [])
        self.assertEqual(self.panel.table.rowCount(), 0)
        self.assertEqual(len(self.win.canvas.shapes), 0)
        self.assertFalse(self.win.dirty)
        self.assertFalse(os.path.exists(
            os.path.join(self.label_dir, 'a.txt')))

    def test_approve_save_next_keeps_plain_approve_non_navigating(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))
        self.win.import_dir_images(self.image_dir)
        first_path = self.win.file_path

        self._run_detection_and_wait([DETECTIONS[0]])
        self.panel.approve_button.click()
        self.assertEqual(self.win.file_path, first_path)
        self.assertTrue(self.win.dirty)
        self.win.set_clean()
        self.win.load_file(first_path)

        self._run_detection_and_wait([DETECTIONS[0]])
        self.panel.approve_next_button.click()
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
        self.panel.prompt_edit.setText('person')

        with mock.patch('labelImg.QMessageBox.question',
                        return_value=QMessageBox.Yes), \
                mock.patch('libs.auto_annotate.detect_objects',
                           return_value=[DETECTIONS[0]]), \
                mock.patch('libs.auto_annotate._load_model',
                           return_value=None):
            self.panel.batch_button.click()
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
        self.assertTrue(self.panel.review_next_button.isEnabled())
        self.panel.review_next_button.click()
        self.assertFalse(is_pending(first_label))
        self.assertTrue(os.path.isfile(first_label))
        self.assertEqual(self.win.file_path, second_path)
        self.assertEqual(self.win.file_count_label.text(), 'AI Pending 1/1')
        self.panel.review_button.click()
        self.assertFalse(is_pending(second_label))
        self.assertTrue(os.path.isfile(second_label))
        self.assertEqual(self.win.file_count_label.text(), 'AI Pending 0/0')

    def test_switching_image_drops_pending_proposals(self):
        second_path = os.path.join(self.image_dir, 'b.png')
        image = QImage(100, 80, QImage.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(second_path))

        self._run_detection_and_wait()
        self.assertEqual(len(self.win.canvas.proposals), 2)

        self.assertTrue(self.win.load_file(second_path))

        self.assertEqual(self.win.canvas.proposals, [])
        self.assertEqual(self.win.auto_proposals, [])
        self.assertEqual(self.panel.table.rowCount(), 0)

    def test_approving_clears_no_object_marker(self):
        self.win.actions.noObject.trigger()
        negative_path = os.path.join(self.label_dir, 'a.txt')
        self.assertTrue(os.path.isfile(negative_path))
        self.assertTrue(self.win.is_negative_image)

        self._run_detection_and_wait()
        self.panel.approve_button.click()

        self.assertFalse(os.path.exists(negative_path))
        self.assertFalse(self.win.is_negative_image)
        self.assertFalse(self.win.canvas.no_object_status)
        self.assertEqual(len(self.win.canvas.shapes), 2)

    def test_missing_dependencies_shows_install_hint(self):
        from libs.zero_shot_detector import ZeroShotDetectorError as _Error

        def raise_missing(*args, **kwargs):
            raise _Error(
                'Missing Python package(s): torch. python -m pip install '
                'torch "transformers==4.41.2" pillow')

        with mock.patch('libs.auto_annotate._load_model') as load_model:
            load_model.side_effect = raise_missing
            loop = QEventLoop()
            self.panel.prompt_edit.setText('person')
            self.panel.run_button.click()
            thread = self.win.auto_annotate_thread
            thread.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

        self.assertIn('pip install', self.panel.status_label.text())
        self.assertEqual(self.panel.table.rowCount(), 0)
        self.assertEqual(len(self.win.canvas.proposals), 0)
        self.assertFalse(self.win.dirty)

    def test_panel_accepts_ascii_and_chinese_semicolon_separators(self):
        self.panel.prompt_edit.setText(u'person; car；dog，bus')
        self.assertEqual(
            self.panel.get_params()['classes'],
            ['person', 'car', 'dog', 'bus'])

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
