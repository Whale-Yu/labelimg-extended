import unittest

from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QColor, QImage, QMouseEvent, QPixmap
from PyQt5.QtWidgets import QApplication

from libs.canvas import (Canvas, CURSOR_SIZE_BACK_DIAGONAL,
                         CURSOR_SIZE_FORWARD_DIAGONAL,
                         CURSOR_SIZE_HORIZONTAL, CURSOR_SIZE_VERTICAL)
from libs.shape import Shape


class TestCanvasStrictQtPainting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.canvas = Canvas()
        pixmap = QPixmap(120, 80)
        pixmap.fill()
        self.canvas.load_pixmap(pixmap)
        self.canvas.resize(120, 80)
        self.canvas.set_editing(False)

    def tearDown(self):
        self.canvas.close()

    def render_canvas(self):
        target = QImage(120, 80, QImage.Format_ARGB32)
        target.fill(0)
        self.canvas.render(target)
        return target

    def test_fractional_crosshair_uses_floating_point_line_overload(self):
        self.canvas.prev_point = QPointF(33.5, 27.25)
        rendered = self.render_canvas()
        self.assertFalse(rendered.isNull())

    def test_fractional_drawing_rectangle_uses_qrectf_overload(self):
        current = Shape()
        current.add_point(QPointF(10.25, 12.5))
        self.canvas.current = current
        self.canvas.line = Shape()
        self.canvas.line.add_point(QPointF(10.25, 12.5))
        self.canvas.line.add_point(QPointF(75.75, 60.125))
        self.canvas.prev_point = QPointF(75.75, 60.125)

        rendered = self.render_canvas()
        self.assertFalse(rendered.isNull())

    def test_fractional_scroll_signal_preserves_pan_delta(self):
        received = []
        self.canvas.scrollRequest.connect(
            lambda delta, orientation: received.append(
                (delta, orientation)))

        self.canvas.scrollRequest.emit(1.25, Qt.Horizontal)

        self.assertEqual(len(received), 1)
        self.assertAlmostEqual(received[0][0], 1.25)
        self.assertEqual(received[0][1], Qt.Horizontal)

    def test_ai_dash_pattern_is_sparse_and_scale_stable(self):
        shape = Shape(label='AI Pending')
        shape.dashed = True
        original_scale = Shape.scale
        try:
            for scale in (0.5, 1.0, 2.0, 3.0):
                Shape.scale = scale
                pen = shape.line_pen(QColor(157, 78, 221))
                pattern = pen.dashPattern()
                screen_pen_width = pen.widthF() * scale
                self.assertEqual(pen.style(), Qt.CustomDashLine)
                self.assertEqual(pen.capStyle(), Qt.FlatCap)
                self.assertAlmostEqual(
                    pattern[0] * screen_pen_width,
                    Shape.DASH_LENGTH_PX)
                self.assertAlmostEqual(
                    pattern[1] * screen_pen_width,
                    Shape.DASH_GAP_PX)
        finally:
            Shape.scale = original_scale

        shape.dashed = False
        self.assertEqual(
            shape.line_pen(QColor(0, 255, 0)).style(), Qt.SolidLine)


class TestCanvasRectangleResize(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.canvas = Canvas()
        pixmap = QPixmap(200, 150)
        pixmap.fill()
        self.canvas.load_pixmap(pixmap)
        self.canvas.resize(200, 150)
        self.canvas.set_editing(True)
        self.shape = self.make_rectangle(20, 30, 120, 90)
        self.canvas.shapes = [self.shape]
        self.canvas.h_shape = self.shape

    def tearDown(self):
        self.canvas.close()

    @staticmethod
    def make_rectangle(left, top, right, bottom):
        shape = Shape(label='target')
        for point in ((left, top), (right, top),
                      (right, bottom), (left, bottom)):
            shape.add_point(QPointF(*point))
        shape.close()
        return shape

    def point_tuples(self):
        return [(point.x(), point.y()) for point in self.shape.points]

    def test_nearest_vertex_chooses_closest_corner_for_small_boxes(self):
        small = self.make_rectangle(10, 10, 18, 18)
        self.assertEqual(small.nearest_vertex(QPointF(17, 17), 11), 2)

    def test_hit_testing_uses_constant_screen_tolerance(self):
        point = QPointF(70, 36)
        self.canvas.scale = 1.0
        self.assertEqual(
            self.canvas.hit_test_resize_handle(self.shape, point),
            ('edge', 0))
        self.canvas.scale = 2.0
        self.assertIsNone(
            self.canvas.hit_test_resize_handle(self.shape, point))

    def test_corner_hit_takes_priority_over_edge(self):
        self.assertEqual(
            self.canvas.hit_test_resize_handle(
                self.shape, QPointF(20, 30)),
            ('vertex', 0))

    def test_corner_resize_moves_both_axes_without_forcing_a_square(self):
        self.canvas.h_vertex = 0
        # Draw Squares applies to creation, not editing an existing box.
        self.canvas.draw_square = True
        self.assertTrue(self.canvas.bounded_move_vertex(QPointF(5, 25)))
        self.assertEqual(
            self.point_tuples(),
            [(5, 25), (120, 25), (120, 90), (5, 90)])

    def test_corner_cannot_cross_its_opposite_corner(self):
        self.canvas.h_vertex = 0
        self.assertTrue(self.canvas.bounded_move_vertex(QPointF(180, 140)))
        self.assertEqual(
            self.point_tuples(),
            [(119, 89), (120, 89), (120, 90), (119, 90)])

    def test_edge_can_be_selected_from_just_outside_the_rectangle(self):
        point = QPointF(125, 60)
        self.assertFalse(self.shape.contains_point(point))
        self.assertEqual(
            self.canvas.hit_test_resize_handle(self.shape, point),
            ('edge', 1))
        self.canvas.h_edge = 1
        selected = self.canvas.select_shape_point(point)
        self.assertEqual(selected, 1)
        self.assertIs(self.canvas.selected_shape, self.shape)

    def test_edge_drag_preserves_pointer_offset(self):
        selected = self.canvas.select_shape_point(QPointF(125, 60))
        self.assertEqual(selected, 1)
        self.assertEqual(self.canvas.edge_drag_offset, -5)
        self.assertTrue(self.canvas.bounded_move_edge(QPointF(126, 60)))
        self.assertEqual(self.shape[1].x(), 121)
        self.assertEqual(self.shape[2].x(), 121)

    def test_each_edge_moves_only_its_own_axis(self):
        cases = (
            (0, QPointF(999, 10),
             [(20, 10), (120, 10), (120, 90), (20, 90)]),
            (1, QPointF(150, 999),
             [(20, 30), (150, 30), (150, 90), (20, 90)]),
            (2, QPointF(999, 110),
             [(20, 30), (120, 30), (120, 110), (20, 110)]),
            (3, QPointF(5, 999),
             [(5, 30), (120, 30), (120, 90), (5, 90)]),
        )
        for edge, target, expected in cases:
            self.shape = self.make_rectangle(20, 30, 120, 90)
            self.canvas.h_shape = self.shape
            self.canvas.h_edge = edge
            self.assertTrue(self.canvas.bounded_move_edge(target))
            self.assertEqual(self.point_tuples(), expected)

    def test_edge_is_clamped_to_canvas_and_cannot_cross_opposite_edge(self):
        self.canvas.h_edge = 3
        self.assertTrue(self.canvas.bounded_move_edge(QPointF(-50, 60)))
        self.assertEqual(self.shape[0].x(), 0)
        self.assertEqual(self.shape[3].x(), 0)

        self.assertTrue(self.canvas.bounded_move_edge(QPointF(180, 60)))
        self.assertEqual(self.shape[0].x(), 119)
        self.assertEqual(self.shape[3].x(), 119)
        self.assertEqual(self.shape[1].x() - self.shape[0].x(), 1)

    def test_resize_cursors_follow_physical_corner_and_edge(self):
        self.assertEqual(
            self.canvas.vertex_resize_cursor(self.shape, 0),
            CURSOR_SIZE_FORWARD_DIAGONAL)
        self.assertEqual(
            self.canvas.vertex_resize_cursor(self.shape, 1),
            CURSOR_SIZE_BACK_DIAGONAL)
        self.assertEqual(
            self.canvas.vertex_resize_cursor(self.shape, 2),
            CURSOR_SIZE_FORWARD_DIAGONAL)
        self.assertEqual(
            self.canvas.vertex_resize_cursor(self.shape, 3),
            CURSOR_SIZE_BACK_DIAGONAL)
        self.assertEqual(
            self.canvas.edge_resize_cursor(self.shape, 0),
            CURSOR_SIZE_VERTICAL)
        self.assertEqual(
            self.canvas.edge_resize_cursor(self.shape, 1),
            CURSOR_SIZE_HORIZONTAL)

        reversed_shape = Shape(label='reversed')
        for point in ((120, 30), (120, 90), (20, 90), (20, 30)):
            reversed_shape.add_point(QPointF(*point))
        reversed_shape.close()
        self.assertEqual(
            self.canvas.vertex_resize_cursor(reversed_shape, 0),
            CURSOR_SIZE_BACK_DIAGONAL)
        self.assertEqual(
            self.canvas.vertex_resize_cursor(reversed_shape, 1),
            CURSOR_SIZE_FORWARD_DIAGONAL)

    def test_non_rectangular_shape_has_no_edge_handle(self):
        shape = Shape(label='polygon')
        for point in ((10, 10), (80, 20), (70, 70), (15, 60)):
            shape.add_point(QPointF(*point))
        shape.close()
        self.assertIsNone(shape.nearest_edge(QPointF(45, 15), 20))

    def test_delete_clears_resize_handle_and_cannot_reselect_orphan(self):
        self.canvas.h_edge = 1
        self.canvas.select_shape(self.shape)
        deleted = self.canvas.delete_selected()
        self.assertIs(deleted, self.shape)
        self.assertIsNone(self.canvas.h_shape)
        self.assertIsNone(self.canvas.h_edge)
        self.assertIsNone(self.canvas.h_vertex)
        self.assertIsNone(self.canvas.select_shape_point(QPointF(120, 60)))
        self.assertIsNone(self.canvas.selected_shape)

    def test_delete_with_orphan_selection_is_idempotent(self):
        orphan = self.make_rectangle(130, 20, 180, 70)
        orphan.selected = True
        self.canvas.selected_shape = orphan
        self.canvas.h_shape = orphan
        self.canvas.h_edge = 1
        selection_events = []
        self.canvas.selectionChanged.connect(selection_events.append)

        self.assertIsNone(self.canvas.delete_selected())
        self.assertEqual(self.canvas.shapes, [self.shape])
        self.assertIsNone(self.canvas.selected_shape)
        self.assertFalse(orphan.selected)
        self.assertIsNone(self.canvas.h_shape)
        self.assertIsNone(self.canvas.h_edge)
        self.assertEqual(selection_events, [False])

        self.assertIsNone(self.canvas.delete_selected())
        self.assertEqual(selection_events, [False])

    def test_replacing_canvas_content_clears_old_selection(self):
        self.canvas.select_shape(self.shape)
        self.canvas.selected_shape_copy = self.shape.copy()
        self.canvas.visible[self.shape] = False
        replacement = self.make_rectangle(5, 5, 40, 40)

        self.canvas.load_shapes([replacement])

        self.assertIsNone(self.canvas.selected_shape)
        self.assertFalse(self.shape.selected)
        self.assertIsNone(self.canvas.selected_shape_copy)
        self.assertEqual(self.canvas.shapes, [replacement])
        self.assertEqual(self.canvas.visible, {})
        self.assertIsNone(self.canvas.delete_selected())
        self.assertEqual(self.canvas.shapes, [replacement])

    def test_reset_state_clears_shapes_and_selection(self):
        self.canvas.select_shape(self.shape)
        self.canvas.selected_shape_copy = self.shape.copy()
        self.canvas.reset_state()

        self.assertIsNone(self.canvas.selected_shape)
        self.assertIsNone(self.canvas.selected_shape_copy)
        self.assertEqual(self.canvas.shapes, [])
        self.assertEqual(self.canvas.visible, {})
        self.assertIsNone(self.canvas.current)

    def test_release_far_from_a_clamped_edge_clears_resize_cursor(self):
        self.canvas.h_edge = 3
        self.canvas.select_shape(self.shape)
        self.assertTrue(self.canvas.bounded_move_edge(QPointF(180, 60)))
        event = QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(180, 60),
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        self.canvas.mouseReleaseEvent(event)
        self.assertIsNone(self.canvas.h_shape)
        self.assertIsNone(self.canvas.h_edge)
        self.assertEqual(self.canvas.current_cursor(), Qt.ArrowCursor)


if __name__ == '__main__':
    unittest.main()
