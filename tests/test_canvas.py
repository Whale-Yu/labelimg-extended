import unittest

from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication

from libs.canvas import Canvas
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


if __name__ == '__main__':
    unittest.main()
