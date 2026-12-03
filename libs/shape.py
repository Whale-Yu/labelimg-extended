#!/usr/bin/python
# -*- coding: utf-8 -*-


try:
    from PyQt5.QtGui import *
    from PyQt5.QtCore import *
except ImportError:
    from PyQt4.QtGui import *
    from PyQt4.QtCore import *

from libs.utils import distance
import sys

DEFAULT_LINE_COLOR = QColor(0, 255, 0, 128)
DEFAULT_FILL_COLOR = QColor(255, 0, 0, 128)
DEFAULT_SELECT_LINE_COLOR = QColor(255, 255, 255)
DEFAULT_SELECT_FILL_COLOR = QColor(0, 128, 255, 155)
DEFAULT_VERTEX_FILL_COLOR = QColor(0, 255, 0, 255)
DEFAULT_HVERTEX_FILL_COLOR = QColor(255, 0, 0)


class Shape(object):
    P_SQUARE, P_ROUND = range(2)

    MOVE_VERTEX, NEAR_VERTEX = range(2)

    # AI-pending boxes should remain unmistakably dashed at every zoom level.
    # These values are target screen-pixel lengths, not painter coordinates.
    DASH_LENGTH_PX = 14.0
    DASH_GAP_PX = 10.0

    # The following class variables influence the drawing
    # of _all_ shape objects.
    line_color = DEFAULT_LINE_COLOR
    fill_color = DEFAULT_FILL_COLOR
    select_line_color = DEFAULT_SELECT_LINE_COLOR
    select_fill_color = DEFAULT_SELECT_FILL_COLOR
    vertex_fill_color = DEFAULT_VERTEX_FILL_COLOR
    h_vertex_fill_color = DEFAULT_HVERTEX_FILL_COLOR
    point_type = P_ROUND
    point_size = 8
    scale = 1.0
    label_font_size = 8

    def __init__(self, label=None, line_color=None, difficult=False, paint_label=False):
        self.label = label
        self.points = []
        self.fill = False
        self.selected = False
        self.difficult = difficult
        self.paint_label = paint_label
        # Unreviewed AI-assisted annotations draw dashed outlines so they
        # stay visually distinct from reviewed boxes.
        self.dashed = False
        # Runtime provenance for pending YOLO annotations.  It is persisted in
        # the review sidecar rather than altering the standard YOLO row.
        self.auto_generated = False

        self._highlight_index = None
        self._highlight_mode = self.NEAR_VERTEX
        self._highlight_settings = {
            self.NEAR_VERTEX: (4, self.P_ROUND),
            self.MOVE_VERTEX: (1.5, self.P_SQUARE),
        }

        self._closed = False

        if line_color is not None:
            # Override the class line_color attribute
            # with an object attribute. Currently this
            # is used for drawing the pending line a different color.
            self.line_color = line_color

    def close(self):
        self._closed = True

    def reach_max_points(self):
        if len(self.points) >= 4:
            return True
        return False

    def add_point(self, point):
        if not self.reach_max_points():
            self.points.append(point)

    def pop_point(self):
        if self.points:
            return self.points.pop()
        return None

    def is_closed(self):
        return self._closed

    def set_open(self):
        self._closed = False

    def line_pen(self, color):
        """Build a line pen whose AI dash rhythm is stable on screen."""
        pen = QPen(color)
        # Try using integer sizes for smoother drawing(?)
        pen.setWidth(max(1, int(round(2.0 / self.scale))))
        if self.dashed:
            scale = abs(self.scale) if self.scale else 1.0
            screen_pen_width = max(1e-6, pen.widthF() * scale)
            pen.setStyle(Qt.CustomDashLine)
            pen.setDashPattern([
                self.DASH_LENGTH_PX / screen_pen_width,
                self.DASH_GAP_PX / screen_pen_width,
            ])
            # Square caps visually shorten the gaps; flat caps preserve the
            # deliberately open spacing between AI segments.
            pen.setCapStyle(Qt.FlatCap)
        return pen

    def paint(self, painter):
        if self.points:
            color = self.select_line_color if self.selected else self.line_color
            pen = self.line_pen(color)
            painter.setPen(pen)

            line_path = QPainterPath()
            vertex_path = QPainterPath()

            line_path.moveTo(self.points[0])
            # Uncommenting the following line will draw 2 paths
            # for the 1st vertex, and make it non-filled, which
            # may be desirable.
            # self.drawVertex(vertex_path, 0)

            for i, p in enumerate(self.points):
                line_path.lineTo(p)
                self.draw_vertex(vertex_path, i)
            if self.is_closed():
                line_path.lineTo(self.points[0])

            painter.drawPath(line_path)
            painter.drawPath(vertex_path)
            painter.fillPath(vertex_path, self.vertex_fill_color)

            # Draw text at the top-left
            if self.paint_label:
                min_x = sys.maxsize
                min_y = sys.maxsize
                min_y_label = int(1.25 * self.label_font_size)
                for point in self.points:
                    min_x = min(min_x, point.x())
                    min_y = min(min_y, point.y())
                if min_x != sys.maxsize and min_y != sys.maxsize:
                    font = QFont()
                    font.setPointSize(self.label_font_size)
                    font.setBold(True)
                    painter.setFont(font)
                    if self.label is None:
                        self.label = ""
                    if min_y < min_y_label:
                        min_y += min_y_label
                    # Points can be fractional (loaded labels, proposals);
                    # the int overloads of drawText require whole numbers.
                    painter.drawText(int(min_x), int(min_y), self.label)

            if self.fill:
                color = self.select_fill_color if self.selected else self.fill_color
                painter.fillPath(line_path, color)

    def draw_vertex(self, path, i):
        d = self.point_size / self.scale
        shape = self.point_type
        point = self.points[i]
        if i == self._highlight_index:
            size, shape = self._highlight_settings[self._highlight_mode]
            d *= size
        if self._highlight_index is not None:
            self.vertex_fill_color = self.h_vertex_fill_color
        else:
            self.vertex_fill_color = Shape.vertex_fill_color
        if shape == self.P_SQUARE:
            path.addRect(point.x() - d / 2, point.y() - d / 2, d, d)
        elif shape == self.P_ROUND:
            path.addEllipse(point, d / 2.0, d / 2.0)
        else:
            assert False, "unsupported vertex shape"

    def nearest_vertex(self, point, epsilon):
        nearest_index = None
        nearest_distance = None
        for i, p in enumerate(self.points):
            current_distance = distance(p - point)
            if (current_distance <= epsilon and
                    (nearest_distance is None or
                     current_distance < nearest_distance)):
                nearest_index = i
                nearest_distance = current_distance
        return nearest_index

    @staticmethod
    def _segment_orientation(point1, point2, tolerance=1e-6):
        delta_x = abs(point2.x() - point1.x())
        delta_y = abs(point2.y() - point1.y())
        if delta_y <= tolerance and delta_x > tolerance:
            return 'horizontal'
        if delta_x <= tolerance and delta_y > tolerance:
            return 'vertical'
        return None

    def is_axis_aligned_rectangle(self, tolerance=1e-6):
        """Return whether this shape is a non-degenerate editable rectangle."""
        if not self.is_closed() or len(self.points) != 4:
            return False

        orientations = []
        for index, point in enumerate(self.points):
            next_point = self.points[(index + 1) % 4]
            orientation = self._segment_orientation(
                point, next_point, tolerance)
            if orientation is None:
                return False
            orientations.append(orientation)

        return (orientations[0] == orientations[2] and
                orientations[1] == orientations[3] and
                orientations[0] != orientations[1] and
                self.bounding_rect().width() > tolerance and
                self.bounding_rect().height() > tolerance)

    def edge_orientation(self, index):
        """Return ``horizontal``/``vertical`` for one rectangle edge."""
        if not self.is_axis_aligned_rectangle():
            return None
        point1 = self.points[index]
        point2 = self.points[(index + 1) % 4]
        return self._segment_orientation(point1, point2)

    def nearest_edge(self, point, epsilon):
        """Return the nearest finite rectangle edge within ``epsilon``."""
        if not self.is_axis_aligned_rectangle():
            return None

        nearest_index = None
        nearest_distance = None
        for index, point1 in enumerate(self.points):
            point2 = self.points[(index + 1) % 4]
            delta_x = point2.x() - point1.x()
            delta_y = point2.y() - point1.y()
            length_squared = delta_x * delta_x + delta_y * delta_y
            if length_squared <= 0:
                continue

            projection = (((point.x() - point1.x()) * delta_x +
                           (point.y() - point1.y()) * delta_y) /
                          length_squared)
            projection = min(1.0, max(0.0, projection))
            nearest_point = QPointF(
                point1.x() + projection * delta_x,
                point1.y() + projection * delta_y)
            current_distance = distance(nearest_point - point)
            if (current_distance <= epsilon and
                    (nearest_distance is None or
                     current_distance < nearest_distance)):
                nearest_index = index
                nearest_distance = current_distance
        return nearest_index

    def contains_point(self, point):
        return self.make_path().contains(point)

    def make_path(self):
        path = QPainterPath(self.points[0])
        for p in self.points[1:]:
            path.lineTo(p)
        return path

    def bounding_rect(self):
        return self.make_path().boundingRect()

    def move_by(self, offset):
        self.points = [p + offset for p in self.points]

    def move_vertex_by(self, i, offset):
        self.points[i] = self.points[i] + offset

    def highlight_vertex(self, i, action):
        self._highlight_index = i
        self._highlight_mode = action

    def highlight_clear(self):
        self._highlight_index = None

    def copy(self):
        shape = Shape("%s" % self.label)
        shape.points = [p for p in self.points]
        shape.fill = self.fill
        shape.selected = self.selected
        shape._closed = self._closed
        if self.line_color != Shape.line_color:
            shape.line_color = self.line_color
        if self.fill_color != Shape.fill_color:
            shape.fill_color = self.fill_color
        shape.difficult = self.difficult
        shape.dashed = self.dashed
        shape.auto_generated = self.auto_generated
        shape.paint_label = self.paint_label
        return shape

    def __len__(self):
        return len(self.points)

    def __getitem__(self, key):
        return self.points[key]

    def __setitem__(self, key, value):
        self.points[key] = value
