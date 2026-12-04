
import os
import tempfile
from unittest import TestCase, mock

from PyQt5.QtCore import QEvent, QEventLoop, QPointF, QTimer, Qt
from PyQt5.QtGui import QImage, QMouseEvent
from PyQt5.QtWidgets import QDialog, QHeaderView, QMessageBox, QToolButton

from labelImg import get_main_app
from libs.annotation_review import (
    load_review_state, mark_pending, pending_annotation_path,
    pending_details)
from libs.constants import FORMAT_YOLO
from libs.shape import Shape


class TestMainWindow(TestCase):

    app = None
    win = None

    def setUp(self):
        self.settings_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.settings_dir.cleanup)
        self.app, self.win = get_main_app()
        self.win.settings.path = os.path.join(
            self.settings_dir.name, '.labelImgSettings.pkl')

    def tearDown(self):
        self.win.close()
        # Note: no app.quit() here - get_main_app() now reuses one shared
        # QApplication, and a stray quit() leaves a stale exit flag that
        # makes later QEventLoop.exec_() calls return immediately.

    def test_noop(self):
        pass

    def test_fractional_zoom_and_scroll_values_are_normalized_to_int(self):
        with tempfile.TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, 'zoom.png')
            image = QImage(320, 240, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            self.assertTrue(self.win.load_file(image_path))

            self.win.set_zoom(123.6)
            self.assertEqual(self.win.zoom_widget.value(), 124)

            # A half wheel step used to pass a float into
            # QSpinBox.setValue().
            self.win.zoom_request(60)
            self.assertEqual(self.win.zoom_widget.value(), 129)

            # High-resolution scroll deltas exercise the same strict PyQt5
            # type requirement on QScrollBar.setValue().
            self.win.scroll_request(20, Qt.Vertical)
            self.assertIsInstance(
                self.win.scroll_bars[Qt.Vertical].value(), int)

    def test_label_list_geometry_updates_when_shape_moves(self):
        shape = Shape(label='target')
        for x, y in ((10, 20), (110, 20), (110, 70), (10, 70)):
            shape.add_point(QPointF(x, y))
        shape.close()

        self.win.add_label(shape)
        item = self.win.label_list.item(0)
        self.assertEqual(
            item.text(), 'target  [x:10 y:20 w:100 h:50 area:5000]')

        self.win.canvas.selected_shape = shape
        shape.points = [point + QPointF(5, 7) for point in shape.points]
        self.win.canvas.shapeMoved.emit()

        self.assertEqual(
            item.text(), 'target  [x:15 y:27 w:100 h:50 area:5000]')
        combo_labels = [
            self.win.combo_box.cb.itemText(index)
            for index in range(self.win.combo_box.cb.count())
        ]
        self.assertIn('target', combo_labels)
        self.win.set_clean()

    def test_edge_drag_updates_geometry_and_preserves_ai_provenance(self):
        with tempfile.TemporaryDirectory() as image_dir:
            image_path = os.path.join(image_dir, 'resize.png')
            image = QImage(200, 150, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            self.assertTrue(self.win.load_file(image_path))

            shape = Shape(label='target')
            for point in ((20, 30), (120, 30), (120, 90), (20, 90)):
                shape.add_point(QPointF(*point))
            shape.close()
            shape.auto_generated = True
            shape.dashed = True
            self.win.canvas.load_shapes([shape])
            self.win.add_label(shape)
            self.win.set_clean()

            moved = []
            self.win.canvas.shapeMoved.connect(lambda: moved.append(True))

            def mouse_event(event_type, image_pos, button, buttons):
                widget_pos = (
                    (image_pos + self.win.canvas.offset_to_center()) *
                    self.win.canvas.scale)
                return QMouseEvent(
                    event_type, widget_pos, button, buttons, Qt.NoModifier)

            # Hover the right edge and complete the real event sequence.
            hover_event = mouse_event(
                QEvent.MouseMove, QPointF(120, 60),
                Qt.NoButton, Qt.NoButton)
            self.win.canvas.mouseMoveEvent(hover_event)
            self.assertIs(self.win.canvas.h_shape, shape)
            self.assertEqual(self.win.canvas.h_edge, 1)
            self.assertEqual(
                self.win.canvas.current_cursor(), Qt.SizeHorCursor)
            self.assertEqual(moved, [])

            press_event = mouse_event(
                QEvent.MouseButtonPress, QPointF(120, 60),
                Qt.LeftButton, Qt.LeftButton)
            self.win.canvas.mousePressEvent(press_event)
            self.assertIs(self.win.canvas.selected_shape, shape)
            self.assertEqual(moved, [])

            image_pos = QPointF(150, 60)
            drag_event = mouse_event(
                QEvent.MouseMove, image_pos, Qt.NoButton, Qt.LeftButton)
            expected_x = (
                self.win.canvas.transform_pos(drag_event.pos()).x() +
                self.win.canvas.edge_drag_offset)
            self.win.canvas.mouseMoveEvent(drag_event)

            release_event = mouse_event(
                QEvent.MouseButtonRelease, image_pos,
                Qt.LeftButton, Qt.NoButton)
            self.win.canvas.mouseReleaseEvent(release_event)
            self.assertEqual(
                self.win.canvas.current_cursor(), Qt.SizeHorCursor)
            self.assertEqual(len(moved), 1)

            was_dirty = self.win.dirty
            self.win.set_clean()

            self.assertAlmostEqual(shape[1].x(), expected_x)
            self.assertAlmostEqual(shape[2].x(), expected_x)
            saved_width = int(expected_x) - 20
            self.assertEqual(
                self.win.label_list.item(0).text(),
                'target  [x:20 y:30 w:{} h:60 area:{}]'.format(
                    saved_width, saved_width * 60))
            self.assertTrue(was_dirty)
            self.assertTrue(shape.auto_generated)
            self.assertTrue(shape.dashed)

            leave_event = mouse_event(
                QEvent.MouseMove, QPointF(180, 130),
                Qt.NoButton, Qt.NoButton)
            self.win.canvas.mouseMoveEvent(leave_event)
            self.assertIsNone(self.win.canvas.h_shape)
            self.assertIsNone(self.win.canvas.h_edge)
            self.assertEqual(
                self.win.canvas.current_cursor(), Qt.ArrowCursor)
            self.assertEqual(len(moved), 1)

    def test_orphan_selection_delete_is_safe_and_does_not_mark_dirty(self):
        valid_shape = Shape(label='valid')
        for point in ((10, 10), (60, 10), (60, 50), (10, 50)):
            valid_shape.add_point(QPointF(*point))
        valid_shape.close()
        self.win.canvas.load_shapes([valid_shape])
        self.win.add_label(valid_shape)

        orphan = Shape(label='orphan')
        for point in ((70, 10), (110, 10), (110, 40), (70, 40)):
            orphan.add_point(QPointF(*point))
        orphan.close()
        orphan.selected = True
        self.win.canvas.selected_shape = orphan
        self.win.actions.delete.setEnabled(True)
        self.win.set_clean()

        self.win.delete_selected_shape()

        self.assertFalse(self.win.dirty)
        self.assertEqual(self.win.canvas.shapes, [valid_shape])
        self.assertEqual(self.win.label_list.count(), 1)
        self.assertIn(valid_shape, self.win.shapes_to_items)
        self.assertIsNone(self.win.canvas.selected_shape)
        self.assertFalse(self.win.actions.delete.isEnabled())

    def test_switching_to_empty_image_clears_selection_before_delete(self):
        with tempfile.TemporaryDirectory() as image_dir:
            first_path = os.path.join(image_dir, 'first.png')
            second_path = os.path.join(image_dir, 'second.png')
            for image_path in (first_path, second_path):
                image = QImage(120, 80, QImage.Format_RGB32)
                image.fill(0)
                self.assertTrue(image.save(image_path))

            self.assertTrue(self.win.load_file(first_path))
            shape = Shape(label='target')
            for point in ((10, 10), (60, 10), (60, 50), (10, 50)):
                shape.add_point(QPointF(*point))
            shape.close()
            self.win.canvas.load_shapes([shape])
            self.win.add_label(shape)
            self.assertTrue(self.win.canvas.select_shape(shape))
            self.assertTrue(self.win.actions.delete.isEnabled())

            self.assertTrue(self.win.load_file(second_path))

            self.assertIsNone(self.win.canvas.selected_shape)
            self.assertEqual(self.win.canvas.shapes, [])
            self.assertFalse(self.win.actions.delete.isEnabled())
            self.win.set_clean()
            self.win.delete_selected_shape()
            self.assertFalse(self.win.dirty)

    def test_no_object_marker_persists_and_does_not_rewrite_classes(self):
        with tempfile.TemporaryDirectory() as output_dir:
            image_path = os.path.join(output_dir, 'negative.png')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))

            self.win.default_save_dir = output_dir
            self.win.set_format(FORMAT_YOLO)
            self.assertTrue(self.win.load_file(image_path))

            action = self.win.actions.noObject
            self.assertEqual(action.shortcut().toString(), 'Space')
            self.assertIn('Shortcut: Space', action.toolTip())
            self.assertTrue(any(
                button.defaultAction() is action
                for button in self.win.tools.findChildren(QToolButton)))
            space_actions = [
                button.defaultAction()
                for button in self.win.tools.findChildren(QToolButton)
                if button.defaultAction() is not None
                and button.defaultAction().shortcut().toString() == 'Space'
            ]
            self.assertEqual(space_actions, [action])
            self.assertFalse(hasattr(self.win, 'no_object_button'))
            self.assertFalse(self.win.canvas.no_object_status)
            self.assertIn('Unlabeled', self.win.annotation_status_label.text())

            action.trigger()
            label_path = os.path.join(output_dir, 'negative.txt')
            self.assertTrue(os.path.isfile(label_path))
            self.assertEqual(os.path.getsize(label_path), 0)
            self.assertFalse(os.path.exists(
                os.path.join(output_dir, 'classes.txt')))
            self.assertTrue(action.isChecked())
            self.assertTrue(self.win.canvas.no_object_status)
            self.assertIn(
                'Confirmed no object', self.win.annotation_status_label.text())

            self.assertTrue(self.win.load_file(image_path))
            self.assertTrue(action.isChecked())
            self.assertIn(
                'Confirmed no object', self.win.annotation_status_label.text())

            action.trigger()
            self.assertFalse(os.path.exists(label_path))
            self.assertFalse(action.isChecked())
            self.assertFalse(self.win.canvas.no_object_status)
            self.assertIn('Unlabeled', self.win.annotation_status_label.text())
            self.win.set_clean()

    def test_delete_image_action_is_below_delete_rectbox(self):
        toolbar_actions = [
            button.defaultAction()
            for button in self.win.tools.findChildren(QToolButton)
            if button.defaultAction() is not None
        ]
        delete_box_index = toolbar_actions.index(self.win.actions.delete)
        self.assertIs(
            toolbar_actions[delete_box_index + 1],
            self.win.actions.deleteImg)
        self.assertEqual(self.win.actions.deleteImg.text(), 'Delete Image')
        self.assertEqual(
            self.win.actions.deleteImg.shortcut().toString(),
            'Ctrl+Shift+D')
        self.assertIn(
            'associated label files',
            self.win.actions.deleteImg.toolTip())
        self.assertFalse(self.win.actions.deleteImg.isEnabled())

        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'sample.png')
            label_path = os.path.join(root_dir, 'sample.txt')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(label_path, 'w'):
                pass

            self.win.set_format(FORMAT_YOLO)
            self.assertTrue(self.win.load_file(image_path))
            self.assertTrue(self.win.actions.deleteImg.isEnabled())
            dialog, checkbox = self.win.build_delete_image_confirmation(
                image_path,
                self.win.associated_annotation_paths(image_path))
            self.assertTrue(checkbox.isChecked())
            self.assertTrue(checkbox.isEnabled())
            self.assertIn('cannot be undone', dialog.informativeText())
            dialog.deleteLater()
            self.win.set_clean()

    def test_delete_image_cancel_keeps_image_label_and_ui(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_path = os.path.join(image_dir, 'a.png')
            label_path = os.path.join(label_dir, 'a.txt')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(label_path, 'w') as stream:
                stream.write('0 0.5 0.5 0.5 0.5\n')

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)

            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(False, True)) as confirm:
                self.assertFalse(self.win.delete_image())

            confirm.assert_called_once()
            self.assertTrue(os.path.isfile(image_path))
            self.assertTrue(os.path.isfile(label_path))
            self.assertEqual(self.win.file_path, image_path)
            self.assertEqual(self.win.file_list_widget.count(), 1)
            self.win.set_clean()

    def test_delete_image_removes_yolo_pending_state_and_selects_next(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            first_image = os.path.join(image_dir, 'a.png')
            second_image = os.path.join(image_dir, 'b.png')
            for image_path in (first_image, second_image):
                image = QImage(32, 24, QImage.Format_RGB32)
                image.fill(0)
                self.assertTrue(image.save(image_path))

            classes_path = os.path.join(label_dir, 'classes.txt')
            first_label = os.path.join(label_dir, 'a.txt')
            second_label = os.path.join(label_dir, 'b.txt')
            with open(classes_path, 'w') as stream:
                stream.write('target\n')
            with open(first_label, 'w') as stream:
                stream.write('0 0.5 0.5 0.5 0.5\n')
            with open(pending_annotation_path(first_label), 'w') as stream:
                stream.write('0 0.5 0.5 0.4 0.4\n')
            with open(pending_annotation_path(second_label), 'w') as stream:
                stream.write('0 0.5 0.5 0.3 0.3\n')
            mark_pending(first_label, {'boxes': 1})
            mark_pending(second_label, {'boxes': 1})

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            self.assertEqual(self.win.file_path, first_image)

            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(True, True)):
                self.assertTrue(self.win.delete_image())

            self.assertFalse(os.path.exists(first_image))
            self.assertFalse(os.path.exists(first_label))
            self.assertFalse(os.path.exists(
                pending_annotation_path(first_label)))
            self.assertTrue(os.path.isfile(classes_path))
            self.assertEqual(pending_details(first_label), {})
            self.assertEqual(pending_details(second_label)['boxes'], 1)
            self.assertEqual(
                set(load_review_state(label_dir)['pending']), {'b.txt'})
            self.assertEqual(self.win.m_img_list, [second_image])
            self.assertEqual(self.win.file_path, second_image)
            self.assertEqual(self.win.file_list_widget.count(), 1)
            self.assertEqual(self.win.file_count_label.text(), 'All 1/1')
            self.win.set_clean()

    def test_delete_image_failure_keeps_label_and_list(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_path = os.path.join(image_dir, 'a.png')
            label_path = os.path.join(label_dir, 'a.txt')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(label_path, 'w') as stream:
                stream.write('0 0.5 0.5 0.5 0.5\n')

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(True, True)), \
                    mock.patch('labelImg.os.remove',
                               side_effect=OSError('access denied')), \
                    mock.patch.object(QMessageBox, 'critical') as critical:
                self.assertFalse(self.win.delete_image())

            critical.assert_called_once()
            self.assertTrue(os.path.isfile(image_path))
            self.assertTrue(os.path.isfile(label_path))
            self.assertEqual(self.win.file_path, image_path)
            self.assertEqual(self.win.file_list_widget.count(), 1)
            self.win.set_clean()

    def test_delete_only_image_can_keep_label_and_clears_canvas(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_path = os.path.join(image_dir, 'only.png')
            label_path = os.path.join(label_dir, 'only.txt')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(label_path, 'w'):
                pass

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(True, False)):
                self.assertTrue(self.win.delete_image())

            self.assertFalse(os.path.exists(image_path))
            self.assertTrue(os.path.isfile(label_path))
            self.assertIsNone(self.win.file_path)
            self.assertEqual(self.win.m_img_list, [])
            self.assertEqual(self.win.file_list_widget.count(), 0)
            self.assertEqual(self.win.file_count_label.text(), 'All 0/0')
            self.assertFalse(self.win.canvas.isEnabled())
            self.assertFalse(self.win.actions.deleteImg.isEnabled())
            self.win.set_clean()

    def test_label_delete_failure_still_removes_image_and_warns(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_path = os.path.join(image_dir, 'a.png')
            label_path = os.path.join(label_dir, 'a.txt')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(label_path, 'w'):
                pass

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            real_remove = os.remove

            def remove_with_label_failure(path):
                if os.path.normcase(path) == os.path.normcase(label_path):
                    raise OSError('label locked')
                return real_remove(path)

            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(True, True)), \
                    mock.patch('labelImg.os.remove',
                               side_effect=remove_with_label_failure), \
                    mock.patch.object(QMessageBox, 'warning') as warning:
                self.assertTrue(self.win.delete_image())

            warning.assert_called_once()
            self.assertFalse(os.path.exists(image_path))
            self.assertTrue(os.path.isfile(label_path))
            self.assertIsNone(self.win.file_path)
            self.assertEqual(self.win.file_list_widget.count(), 0)
            self.win.set_clean()

    def test_pending_delete_failure_preserves_review_metadata(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_path = os.path.join(image_dir, 'a.png')
            label_path = os.path.join(label_dir, 'a.txt')
            pending_path = pending_annotation_path(label_path)
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(pending_path, 'w') as stream:
                stream.write('0 0.5 0.5 0.5 0.5\n')
            mark_pending(label_path, {'boxes': 1})

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            real_remove = os.remove

            def remove_with_pending_failure(path):
                if os.path.normcase(path) == os.path.normcase(pending_path):
                    raise OSError('pending label locked')
                return real_remove(path)

            with mock.patch.object(
                    self.win, 'confirm_delete_image',
                    return_value=(True, True)), \
                    mock.patch('labelImg.os.remove',
                               side_effect=remove_with_pending_failure), \
                    mock.patch.object(QMessageBox, 'warning') as warning:
                self.assertTrue(self.win.delete_image())

            warning.assert_called_once()
            self.assertFalse(os.path.exists(image_path))
            self.assertTrue(os.path.isfile(pending_path))
            self.assertEqual(pending_details(label_path)['boxes'], 1)
            self.win.set_clean()

    def test_shared_label_path_disables_synchronized_deletion(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            png_path = os.path.join(image_dir, 'same.png')
            jpg_path = os.path.join(image_dir, 'same.jpg')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(png_path))
            self.assertTrue(image.save(jpg_path))
            label_path = os.path.join(label_dir, 'same.txt')
            with open(label_path, 'w'):
                pass

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            shared = self.win.images_sharing_annotation_path(
                self.win.file_path)
            self.assertEqual(len(shared), 1)
            dialog, checkbox = self.win.build_delete_image_confirmation(
                self.win.file_path,
                self.win.associated_annotation_paths(self.win.file_path),
                shared)
            self.assertFalse(checkbox.isChecked())
            self.assertFalse(checkbox.isEnabled())
            self.assertIn('shared', dialog.informativeText().lower())
            dialog.deleteLater()
            self.win.set_clean()

    def test_file_list_annotation_summary_filter_and_navigation(self):
        with tempfile.TemporaryDirectory() as image_dir, \
                tempfile.TemporaryDirectory() as label_dir:
            image_paths = []
            for name in ('a.png', 'b.png', 'c.png'):
                image_path = os.path.join(image_dir, name)
                image = QImage(32, 24, QImage.Format_RGB32)
                image.fill(0)
                self.assertTrue(image.save(image_path))
                image_paths.append(image_path)

            with open(os.path.join(label_dir, 'classes.txt'), 'w') as stream:
                stream.write('target\n')
            with open(os.path.join(label_dir, 'a.txt'), 'w') as stream:
                stream.write('0 0.5 0.5 0.5 0.5\n')
            with open(os.path.join(label_dir, 'b.txt'), 'w'):
                pass

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)

            self.assertEqual(self.win.file_list_widget.count(), 3)
            self.assertFalse(hasattr(self.win.actions, 'manageClasses'))
            self.assertEqual(
                self.win.class_manager_panel.manager.classes, ['target'])
            self.assertEqual(
                self.win.class_manager_panel.manager.counts, [1])
            self.assertEqual(self.win.file_count_label.text(), 'All 1/3')
            self.assertEqual(
                [self.win.file_list_widget.item(row).checkState()
                 for row in range(3)],
                [Qt.Checked, Qt.Checked, Qt.Unchecked])
            for row in range(3):
                self.assertFalse(
                    self.win.file_list_widget.item(row).flags()
                    & Qt.ItemIsUserCheckable)

            annotated_index = self.win.file_filter_combo.findData('annotated')
            self.win.set_dirty()
            with mock.patch.object(
                    self.win, 'may_continue', return_value=False):
                self.win.file_filter_combo.setCurrentIndex(annotated_index)
            self.assertEqual(self.win.current_file_filter(), 'all')
            self.win.set_clean()

            self.win.file_filter_combo.setCurrentIndex(annotated_index)
            self.assertEqual(self.win.file_path, image_paths[0])
            self.assertEqual(
                self.win.file_count_label.text(), 'Annotated 1/2')
            self.assertEqual(
                [self.win.file_list_widget.item(row).isHidden()
                 for row in range(3)],
                [False, False, True])
            self.win.open_next_image()
            self.assertEqual(self.win.file_path, image_paths[1])
            self.assertEqual(
                self.win.file_list_widget.currentItem().text(), image_paths[1])
            self.assertEqual(
                self.win.file_count_label.text(), 'Annotated 2/2')

            unannotated_index = self.win.file_filter_combo.findData('unannotated')
            self.win.file_filter_combo.setCurrentIndex(unannotated_index)
            self.assertEqual(self.win.file_path, image_paths[2])
            self.assertEqual(
                self.win.file_count_label.text(), 'Unannotated 1/1')
            self.assertEqual(
                [self.win.file_list_widget.item(row).isHidden()
                 for row in range(3)],
                [True, True, False])

            self.win.open_next_image()
            self.assertEqual(self.win.file_path, image_paths[2])

            self.win.actions.noObject.trigger()
            self.assertEqual(
                self.win.file_count_label.text(), 'Unannotated 0/0')
            self.assertEqual(
                self.win.file_list_widget.item(2).checkState(), Qt.Checked)
            self.assertTrue(os.path.isfile(os.path.join(label_dir, 'c.txt')))
            self.assertEqual(os.path.getsize(os.path.join(label_dir, 'c.txt')), 0)

            all_index = self.win.file_filter_combo.findData('all')
            self.win.file_filter_combo.setCurrentIndex(all_index)
            self.assertEqual(self.win.file_path, image_paths[0])
            self.assertEqual(self.win.file_count_label.text(), 'All 1/3')
            self.assertFalse(any(
                self.win.file_list_widget.item(row).isHidden()
                for row in range(3)))
            self.win.set_clean()

    def test_dataset_analysis_is_a_page_between_view_and_help(self):
        menu_titles = [
            action.text().replace('&', '')
            for action in self.win.menuBar().actions()
        ]
        view_index = menu_titles.index('View')
        analysis_index = menu_titles.index('Analysis')
        help_index = menu_titles.index('Help')
        self.assertLess(view_index, analysis_index)
        self.assertLess(analysis_index, help_index)
        self.assertEqual(
            self.win.actions.datasetAnalysis.shortcut().toString(),
            'Ctrl+Shift+I')

        self.win.set_format(FORMAT_YOLO)
        self.win.show_dataset_analysis_page()
        self.assertTrue(self.win.analysis_mode)
        self.assertIs(
            self.win.central_stack.currentWidget(), self.win.analysis_page)
        self.assertTrue(self.win.auto_annotate_bar.isHidden())
        self.win.show_annotation_page()
        self.assertFalse(self.win.analysis_mode)
        self.assertIs(
            self.win.central_stack.currentWidget(), self.win.scroll_area)
        self.assertFalse(self.win.auto_annotate_bar.isHidden())

    def test_auto_annotate_is_a_separate_bottom_toolbar_action(self):
        auto_annotate = self.win.actions.autoAnnotate
        analysis_actions = [
            action for action in self.win.menus.analysis.actions()
            if not action.isSeparator()
        ]

        self.assertEqual(
            analysis_actions, [self.win.actions.datasetAnalysis])
        self.assertNotIn(auto_annotate, analysis_actions)
        self.assertEqual(
            auto_annotate.shortcut().toString(), 'Ctrl+Shift+Z')
        self.assertFalse(auto_annotate.icon().isNull())
        self.assertFalse(hasattr(self.win, 'auto_annotate_dock'))
        self.assertEqual(
            [self.win.auto_run_button.text(),
             self.win.auto_approve_next_button.text()],
            ['Annotate Current Image', 'Approve & Next'])

        neutral_icon = auto_annotate.icon().pixmap(32, 32).toImage()
        with mock.patch.object(
                self.win.auto_annotate_dialog, 'exec_',
                return_value=QDialog.Rejected) as open_dialog:
            auto_annotate.trigger()
            open_dialog.assert_called_once_with()
        self.assertFalse(self.win.auto_annotate_configured)

        self.assertTrue(self.win.apply_auto_annotate_config({
            'classes': ['person'],
            'model': 'tiny',
            'box_threshold': 0.35,
            'text_threshold': 0.25,
        }))
        self.assertNotEqual(
            auto_annotate.icon().pixmap(32, 32).toImage(), neutral_icon)
        self.assertIn('disable', auto_annotate.toolTip().lower())
        self.win.disable_auto_annotate_config()
        self.assertEqual(
            auto_annotate.icon().pixmap(32, 32).toImage(), neutral_icon)

        for toolbar_actions in (
                self.win.actions.beginner, self.win.actions.advanced):
            self.assertIs(toolbar_actions[-1], auto_annotate)
            self.assertIsNone(toolbar_actions[-2])

    def test_dataset_analysis_page_runs_in_worker_thread(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_path = os.path.join(root_dir, 'sample.png')
            image = QImage(80, 40, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(os.path.join(root_dir, 'sample.txt'), 'w') as stream:
                stream.write('0 0.5 0.5 0.25 0.5\n')

            page = self.win.analysis_page
            page.set_context(
                [image_path], root_dir, ['target'], auto_start=False)
            loop = QEventLoop()
            page.analysis_finished.connect(loop.quit)
            page.start_analysis()
            QTimer.singleShot(3000, loop.quit)
            loop.exec_()

            self.assertIsNotNone(page.last_result)
            self.assertEqual(page.last_result['summary']['images'], 1)
            self.assertEqual(page.last_result['summary']['boxes'], 1)
            self.assertEqual(page.summary_table.item(0, 1).text(), '1')

    def test_inline_class_manager_adds_and_shows_empty_class(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_dir = os.path.join(root_dir, 'images')
            label_dir = os.path.join(root_dir, 'labels')
            os.mkdir(image_dir)
            os.mkdir(label_dir)
            image_path = os.path.join(image_dir, 'a.png')
            image = QImage(32, 24, QImage.Format_RGB32)
            image.fill(0)
            self.assertTrue(image.save(image_path))
            with open(os.path.join(label_dir, 'classes.txt'), 'w') as stream:
                stream.write('A\n')
            with open(os.path.join(label_dir, 'a.txt'), 'w'):
                pass

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            panel = self.win.class_manager_panel
            self.assertTrue(panel.message_label.isHidden())
            self.assertEqual(
                panel.table.horizontalHeader().sectionResizeMode(1),
                QHeaderView.Stretch)

            panel.show_add_editor()
            panel.add_name_edit.setText('B')
            panel.save_add_button.click()

            self.assertEqual(panel.manager.classes, ['A', 'B'])
            self.assertEqual(panel.manager.counts, [0, 0])
            self.assertEqual(panel.table.item(1, 2).text(), '0 (empty)')
            self.assertTrue(os.path.isdir(
                label_dir + '.labelimg_class_backups'))
            self.win.set_clean()

    def test_inline_class_manager_uses_two_step_confirmation(self):
        with tempfile.TemporaryDirectory() as root_dir:
            image_dir = os.path.join(root_dir, 'images')
            label_dir = os.path.join(root_dir, 'labels')
            os.mkdir(image_dir)
            os.mkdir(label_dir)
            for name in ('a.png', 'b.png'):
                image = QImage(32, 24, QImage.Format_RGB32)
                image.fill(0)
                self.assertTrue(image.save(os.path.join(image_dir, name)))

            classes_path = os.path.join(label_dir, 'classes.txt')
            first_label_path = os.path.join(label_dir, 'a.txt')
            second_label_path = os.path.join(label_dir, 'b.txt')
            with open(classes_path, 'w') as stream:
                stream.write('A\nB\n')
            with open(first_label_path, 'w') as stream:
                stream.write('0 0.5 0.5 0.2 0.2\n')
            with open(second_label_path, 'w') as stream:
                stream.write('1 0.5 0.5 0.2 0.2\n')

            self.win.default_save_dir = label_dir
            self.win.set_format(FORMAT_YOLO)
            self.win.import_dir_images(image_dir)
            panel = self.win.class_manager_panel
            self.assertEqual(self.win.class_dock.windowTitle(), 'Classes Manage')
            self.assertIs(self.win.class_dock.widget(), panel)
            self.assertEqual(panel.manager.counts, [1, 1])
            more_button = panel.table.cellWidget(0, 3)
            self.assertEqual(more_button.text(), '...')
            with mock.patch(
                    'libs.yolo_class_manager_panel.QMenu.exec_',
                    return_value=None) as menu_exec:
                more_button.click()
                menu_exec.assert_called_once()

            panel.request_transfer(0, 1)
            with open(first_label_path) as stream:
                self.assertTrue(stream.read().startswith('0 '))
            self.assertEqual(panel.pending_action, ('transfer', 0, 1))
            self.assertFalse(panel.confirm_widget.isHidden())

            panel.confirm_button.click()
            self.assertEqual(panel.manager.counts, [0, 2])
            with open(first_label_path) as stream:
                self.assertTrue(stream.read().startswith('1 '))

            panel.request_delete(0)
            with open(classes_path) as stream:
                self.assertEqual(stream.read(), 'A\nB\n')
            self.assertEqual(panel.pending_action, ('delete', 0))

            panel.confirm_button.click()
            self.assertEqual(panel.manager.classes, ['B'])
            self.assertEqual(panel.manager.counts, [2])
            with open(first_label_path) as stream:
                self.assertTrue(stream.read().startswith('0 '))
            with open(second_label_path) as stream:
                self.assertTrue(stream.read().startswith('0 '))
            self.assertTrue(os.path.isdir(
                label_dir + '.labelimg_class_backups'))
            self.win.set_clean()
