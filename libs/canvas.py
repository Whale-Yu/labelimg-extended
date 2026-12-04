
try:
    from PyQt5.QtGui import *
    from PyQt5.QtCore import *
    from PyQt5.QtWidgets import *
except ImportError:
    from PyQt4.QtGui import *
    from PyQt4.QtCore import *

# from PyQt4.QtOpenGL import *

from libs.shape import Shape
from libs.utils import distance

CURSOR_DEFAULT = Qt.ArrowCursor
CURSOR_POINT = Qt.PointingHandCursor
CURSOR_DRAW = Qt.CrossCursor
CURSOR_MOVE = Qt.ClosedHandCursor
CURSOR_GRAB = Qt.OpenHandCursor
CURSOR_SIZE_VERTICAL = Qt.SizeVerCursor
CURSOR_SIZE_HORIZONTAL = Qt.SizeHorCursor
CURSOR_SIZE_BACK_DIAGONAL = Qt.SizeBDiagCursor
CURSOR_SIZE_FORWARD_DIAGONAL = Qt.SizeFDiagCursor

# class Canvas(QGLWidget):


class Canvas(QWidget):
    zoomRequest = pyqtSignal(int)
    # Canvas coordinates are QPointF values after zoom transforms. Keep the
    # delta floating-point until MainWindow.scroll_request performs the final
    # rounded QScrollBar.setValue() conversion.
    scrollRequest = pyqtSignal(float, int)
    newShape = pyqtSignal()
    selectionChanged = pyqtSignal(bool)
    shapeMoved = pyqtSignal()
    drawingPolygon = pyqtSignal(bool)

    CREATE, EDIT = list(range(2))

    epsilon = 11.0
    minimum_box_size = 1.0

    def __init__(self, *args, **kwargs):
        super(Canvas, self).__init__(*args, **kwargs)
        # Initialise local state.
        self.mode = self.EDIT
        self.shapes = []
        self.current = None
        self.selected_shape = None  # save the selected shape here
        self.selected_shape_copy = None
        self.drawing_line_color = QColor(0, 0, 255)
        self.drawing_rect_color = QColor(0, 0, 255)
        self.line = Shape(line_color=self.drawing_line_color)
        self.prev_point = QPointF()
        self.offsets = QPointF(), QPointF()
        self.scale = 1.0
        self.label_font_size = 8
        self.pixmap = QPixmap()
        self.visible = {}
        self._hide_background = False
        self.hide_background = False
        self.h_shape = None
        self.h_vertex = None
        self.h_edge = None
        self.edge_drag_offset = 0.0
        self._painter = QPainter()
        self._cursor = CURSOR_DEFAULT
        # Menus:
        self.menus = (QMenu(), QMenu())
        # Set widget options.
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.WheelFocus)
        self.verified = False
        self.draw_square = False
        self.no_object_status = False
        # Auto-annotation proposals: painted as dashed amber boxes but
        # deliberately kept OUT of self.shapes so they are never saved.
        self.proposals = []
        self.highlighted_proposal = None

        # initialisation for panning
        self.pan_initial_pos = QPoint()

    def set_drawing_color(self, qcolor):
        self.drawing_line_color = qcolor
        self.drawing_rect_color = qcolor

    def set_no_object_status(self, enabled):
        enabled = bool(enabled)
        if self.no_object_status != enabled:
            self.no_object_status = enabled
            self.update()

    def set_proposals(self, shapes):
        """Replace the auto-annotation proposals shown on the canvas."""
        self.proposals = list(shapes)
        self.highlighted_proposal = None
        self.repaint()

    def clear_proposals(self):
        if self.proposals or self.highlighted_proposal is not None:
            self.proposals = []
            self.highlighted_proposal = None
            self.repaint()

    def set_highlighted_proposal(self, shape):
        """Highlight one proposal (e.g. from the approval panel list)."""
        if self.highlighted_proposal is not shape:
            self.highlighted_proposal = shape
            self.repaint()

    def add_shape(self, shape):
        """Append one approved shape (used by auto-annotate promotion)."""
        self.shapes.append(shape)
        self.repaint()

    def enterEvent(self, ev):
        self.override_cursor(self._cursor)

    def leaveEvent(self, ev):
        self.restore_cursor()

    def focusOutEvent(self, ev):
        self.restore_cursor()

    def isVisible(self, shape):
        return self.visible.get(shape, True)

    def drawing(self):
        return self.mode == self.CREATE

    def editing(self):
        return self.mode == self.EDIT

    def set_editing(self, value=True):
        self.mode = self.EDIT if value else self.CREATE
        if not value:  # Create
            self.un_highlight()
            self.de_select_shape()
        self.prev_point = QPointF()
        self.repaint()

    def un_highlight(self):
        if self.h_shape:
            self.h_shape.highlight_clear()
        self.h_vertex = self.h_edge = self.h_shape = None
        self.edge_drag_offset = 0.0
        self._cursor = CURSOR_DEFAULT
        if self.current_cursor() is not None:
            QApplication.changeOverrideCursor(CURSOR_DEFAULT)

    def selected_vertex(self):
        return self.h_vertex is not None

    def selected_edge(self):
        return self.h_edge is not None

    def hit_test_resize_handle(self, shape, point):
        """Return the nearest resize handle, with corners taking priority."""
        scale = abs(self.scale) if self.scale else 1.0
        tolerance = self.epsilon / scale
        vertex = shape.nearest_vertex(point, tolerance)
        if vertex is not None:
            return 'vertex', vertex
        edge = shape.nearest_edge(point, tolerance)
        if edge is not None:
            return 'edge', edge
        return None

    @staticmethod
    def vertex_resize_cursor(shape, index):
        """Choose a diagonal cursor from the vertex's physical position."""
        point = shape[index]
        center = shape.bounding_rect().center()
        same_diagonal = ((point.x() <= center.x()) ==
                         (point.y() <= center.y()))
        if same_diagonal:
            return CURSOR_SIZE_FORWARD_DIAGONAL
        return CURSOR_SIZE_BACK_DIAGONAL

    @staticmethod
    def edge_resize_cursor(shape, index):
        orientation = shape.edge_orientation(index)
        if orientation == 'horizontal':
            return CURSOR_SIZE_VERTICAL
        if orientation == 'vertical':
            return CURSOR_SIZE_HORIZONTAL
        return CURSOR_DEFAULT

    def mouseMoveEvent(self, ev):
        """Update line with last point and current coordinates."""
        pos = self.transform_pos(ev.pos())

        # Update coordinates in status bar if image is opened
        window = self.parent().window()
        if window.file_path is not None:
            self.parent().window().label_coordinates.setText(
                'X: %d; Y: %d' % (pos.x(), pos.y()))

        # Polygon drawing.
        if self.drawing():
            self.override_cursor(CURSOR_DRAW)
            if self.current:
                # Display annotation width and height while drawing
                current_width = abs(self.current[0].x() - pos.x())
                current_height = abs(self.current[0].y() - pos.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))

                color = self.drawing_line_color
                if self.out_of_pixmap(pos):
                    # Don't allow the user to draw outside the pixmap.
                    # Clip the coordinates to 0 or max,
                    # if they are outside the range [0, max]
                    size = self.pixmap.size()
                    clipped_x = min(max(0, pos.x()), size.width())
                    clipped_y = min(max(0, pos.y()), size.height())
                    pos = QPointF(clipped_x, clipped_y)
                elif len(self.current) > 1 and self.close_enough(pos, self.current[0]):
                    # Attract line to starting point and colorise to alert the
                    # user:
                    pos = self.current[0]
                    color = self.current.line_color
                    self.override_cursor(CURSOR_POINT)
                    self.current.highlight_vertex(0, Shape.NEAR_VERTEX)

                if self.draw_square:
                    init_pos = self.current[0]
                    min_x = init_pos.x()
                    min_y = init_pos.y()
                    min_size = min(abs(pos.x() - min_x), abs(pos.y() - min_y))
                    direction_x = -1 if pos.x() - min_x < 0 else 1
                    direction_y = -1 if pos.y() - min_y < 0 else 1
                    self.line[1] = QPointF(min_x + direction_x * min_size, min_y + direction_y * min_size)
                else:
                    self.line[1] = pos

                self.line.line_color = color
                self.prev_point = QPointF()
                self.current.highlight_clear()
            else:
                self.prev_point = pos
            self.repaint()
            return

        # Polygon copy moving.
        if Qt.RightButton & ev.buttons():
            if self.selected_shape_copy and self.prev_point:
                self.override_cursor(CURSOR_MOVE)
                self.bounded_move_shape(self.selected_shape_copy, pos)
                self.repaint()
            elif self.selected_shape:
                self.selected_shape_copy = self.selected_shape.copy()
                self.repaint()
            return

        # Shape/vertex/edge moving.
        if Qt.LeftButton & ev.buttons():
            if self.selected_vertex():
                if self.bounded_move_vertex(pos):
                    self.shapeMoved.emit()
                self.repaint()

                # Display annotation width and height while moving vertex
                point1 = self.h_shape[1]
                point3 = self.h_shape[3]
                current_width = abs(point1.x() - point3.x())
                current_height = abs(point1.y() - point3.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))
            elif self.selected_edge():
                if self.bounded_move_edge(pos):
                    self.shapeMoved.emit()
                self.repaint()

                # Display annotation width and height while moving an edge.
                point1 = self.h_shape[1]
                point3 = self.h_shape[3]
                current_width = abs(point1.x() - point3.x())
                current_height = abs(point1.y() - point3.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))
            elif self.selected_shape and self.prev_point:
                self.override_cursor(CURSOR_MOVE)
                self.bounded_move_shape(self.selected_shape, pos)
                self.shapeMoved.emit()
                self.repaint()

                # Display annotation width and height while moving shape
                point1 = self.selected_shape[1]
                point3 = self.selected_shape[3]
                current_width = abs(point1.x() - point3.x())
                current_height = abs(point1.y() - point3.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))
            else:
                # pan
                delta_x = pos.x() - self.pan_initial_pos.x()
                delta_y = pos.y() - self.pan_initial_pos.y()
                self.scrollRequest.emit(delta_x, Qt.Horizontal)
                self.scrollRequest.emit(delta_y, Qt.Vertical)
                self.update()
            return

        # Just hovering over the canvas, 3 possibilities:
        # - Highlight shapes
        # - Highlight vertex
        # - Select a rectangle edge resize handle
        # Update shape/vertex fill and tooltip value accordingly.
        self.setToolTip("Image")
        for shape in reversed([s for s in self.shapes if self.isVisible(s)]):
            # Corners take priority over edges, and edges over moving the box.
            handle = self.hit_test_resize_handle(shape, pos)
            if handle is not None and handle[0] == 'vertex':
                index = handle[1]
                if self.selected_vertex():
                    self.h_shape.highlight_clear()
                self.h_vertex, self.h_edge, self.h_shape = index, None, shape
                shape.highlight_vertex(index, shape.MOVE_VERTEX)
                self.override_cursor(self.vertex_resize_cursor(shape, index))
                self.setToolTip("Click & drag to resize from this corner")
                self.setStatusTip(self.toolTip())
                self.update()
                break
            elif handle is not None and handle[0] == 'edge':
                index = handle[1]
                if self.selected_vertex():
                    self.h_shape.highlight_clear()
                self.h_vertex, self.h_edge, self.h_shape = None, index, shape
                self.override_cursor(self.edge_resize_cursor(shape, index))
                self.setToolTip("Click & drag to resize this edge")
                self.setStatusTip(self.toolTip())
                self.update()
                break
            elif shape.contains_point(pos):
                if self.selected_vertex():
                    self.h_shape.highlight_clear()
                self.h_vertex, self.h_edge, self.h_shape = None, None, shape
                self.setToolTip(
                    "Click & drag to move shape '%s'" % shape.label)
                self.setStatusTip(self.toolTip())
                self.override_cursor(CURSOR_GRAB)
                self.update()

                # Display annotation width and height while hovering inside
                point1 = self.h_shape[1]
                point3 = self.h_shape[3]
                current_width = abs(point1.x() - point3.x())
                current_height = abs(point1.y() - point3.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))
                break
        else:  # Nothing found, clear highlights, reset state.
            if self.h_shape:
                self.h_shape.highlight_clear()
                self.update()
            self.h_vertex, self.h_edge, self.h_shape = None, None, None
            self.override_cursor(CURSOR_DEFAULT)

    def mousePressEvent(self, ev):
        pos = self.transform_pos(ev.pos())

        if ev.button() == Qt.LeftButton:
            if self.drawing():
                self.handle_drawing(pos)
            else:
                selection = self.select_shape_point(pos)
                self.prev_point = pos

                if selection is None:
                    # pan
                    QApplication.setOverrideCursor(QCursor(Qt.OpenHandCursor))
                    self.pan_initial_pos = pos

        elif ev.button() == Qt.RightButton and self.editing():
            self.select_shape_point(pos)
            self.prev_point = pos
        self.update()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.RightButton:
            menu = self.menus[bool(self.selected_shape_copy)]
            self.restore_cursor()
            if not menu.exec_(self.mapToGlobal(ev.pos()))\
               and self.selected_shape_copy:
                # Cancel the move by deleting the shadow copy.
                self.selected_shape_copy = None
                self.repaint()
        elif ev.button() == Qt.LeftButton and self.selected_shape:
            pos = self.transform_pos(ev.pos())
            shape = self.selected_shape
            handle = None
            if shape in self.shapes and self.isVisible(shape):
                handle = self.hit_test_resize_handle(shape, pos)

            if self.selected_vertex() and self.h_shape:
                self.h_shape.highlight_clear()
            self.h_vertex = self.h_edge = self.h_shape = None

            if handle is not None and handle[0] == 'vertex':
                self.h_vertex, self.h_shape = handle[1], shape
                shape.highlight_vertex(self.h_vertex, shape.MOVE_VERTEX)
                self.override_cursor(
                    self.vertex_resize_cursor(shape, self.h_vertex))
            elif handle is not None and handle[0] == 'edge':
                self.h_edge, self.h_shape = handle[1], shape
                self.override_cursor(
                    self.edge_resize_cursor(shape, self.h_edge))
            elif shape in self.shapes and shape.contains_point(pos):
                self.h_shape = shape
                self.override_cursor(CURSOR_GRAB)
            else:
                self.un_highlight()
                self.override_cursor(CURSOR_DEFAULT)
            self.update()
        elif ev.button() == Qt.LeftButton:
            pos = self.transform_pos(ev.pos())
            if self.drawing():
                self.handle_drawing(pos)
            else:
                # pan
                QApplication.restoreOverrideCursor()

    def end_move(self, copy=False):
        assert self.selected_shape and self.selected_shape_copy
        shape = self.selected_shape_copy
        # del shape.fill_color
        # del shape.line_color
        if copy:
            self.shapes.append(shape)
            self.selected_shape.selected = False
            self.selected_shape = shape
            self.repaint()
        else:
            self.selected_shape.points = [p for p in shape.points]
        self.selected_shape_copy = None

    def hide_background_shapes(self, value):
        self.hide_background = value
        if self.selected_shape:
            # Only hide other shapes if there is a current selection.
            # Otherwise the user will not be able to select a shape.
            self.set_hiding(True)
            self.repaint()

    def handle_drawing(self, pos):
        if self.current and self.current.reach_max_points() is False:
            init_pos = self.current[0]
            min_x = init_pos.x()
            min_y = init_pos.y()
            target_pos = self.line[1]
            max_x = target_pos.x()
            max_y = target_pos.y()
            self.current.add_point(QPointF(max_x, min_y))
            self.current.add_point(target_pos)
            self.current.add_point(QPointF(min_x, max_y))
            self.finalise()
        elif not self.out_of_pixmap(pos):
            self.current = Shape()
            self.current.add_point(pos)
            self.line.points = [pos, pos]
            self.set_hiding()
            self.drawingPolygon.emit(True)
            self.update()

    def set_hiding(self, enable=True):
        self._hide_background = self.hide_background if enable else False

    def can_close_shape(self):
        return self.drawing() and self.current and len(self.current) > 2

    def mouseDoubleClickEvent(self, ev):
        # We need at least 4 points here, since the mousePress handler
        # adds an extra one before this handler is called.
        if self.can_close_shape() and len(self.current) > 3:
            self.current.pop_point()
            self.finalise()

    def select_shape(self, shape):
        if shape not in self.shapes:
            self.de_select_shape()
            return False
        self.de_select_shape()
        shape.selected = True
        self.selected_shape = shape
        self.set_hiding()
        self.selectionChanged.emit(True)
        self.update()
        return True

    def select_shape_point(self, point):
        """Select the topmost resize handle or shape at ``point``."""
        self.de_select_shape()
        self.un_highlight()

        for shape in reversed(self.shapes):
            if not self.isVisible(shape):
                continue

            handle = self.hit_test_resize_handle(shape, point)
            if handle is not None and handle[0] == 'vertex':
                index = handle[1]
                self.h_vertex, self.h_shape = index, shape
                shape.highlight_vertex(index, shape.MOVE_VERTEX)
                self.override_cursor(self.vertex_resize_cursor(shape, index))
                self.select_shape(shape)
                return index
            if handle is not None and handle[0] == 'edge':
                edge = handle[1]
                self.h_edge, self.h_shape = edge, shape
                orientation = shape.edge_orientation(edge)
                if orientation == 'horizontal':
                    self.edge_drag_offset = shape[edge].y() - point.y()
                else:
                    self.edge_drag_offset = shape[edge].x() - point.x()
                self.override_cursor(self.edge_resize_cursor(shape, edge))
                self.select_shape(shape)
                return edge
            if shape.contains_point(point):
                self.h_shape = shape
                self.override_cursor(CURSOR_GRAB)
                self.select_shape(shape)
                self.calculate_offsets(shape, point)
                return self.selected_shape
        return None

    def calculate_offsets(self, shape, point):
        rect = shape.bounding_rect()
        x1 = rect.x() - point.x()
        y1 = rect.y() - point.y()
        x2 = (rect.x() + rect.width()) - point.x()
        y2 = (rect.y() + rect.height()) - point.y()
        self.offsets = QPointF(x1, y1), QPointF(x2, y2)

    def snap_point_to_canvas(self, x, y):
        """
        Moves a point x,y to within the boundaries of the canvas.
        :return: (x,y,snapped) where snapped is True if x or y were changed, False if not.
        """
        if x < 0 or x > self.pixmap.width() or y < 0 or y > self.pixmap.height():
            x = max(x, 0)
            y = max(y, 0)
            x = min(x, self.pixmap.width())
            y = min(y, self.pixmap.height())
            return x, y, True

        return x, y, False

    def bounded_move_vertex(self, pos):
        index, shape = self.h_vertex, self.h_shape
        point = shape[index]
        if self.out_of_pixmap(pos):
            size = self.pixmap.size()
            clipped_x = min(max(0, pos.x()), size.width())
            clipped_y = min(max(0, pos.y()), size.height())
            pos = QPointF(clipped_x, clipped_y)

        # Square mode constrains creation only. During editing a corner always
        # controls width and height independently, while staying on its side
        # of the fixed opposite corner.
        opposite_point_index = (index + 2) % 4
        opposite_point = shape[opposite_point_index]
        direction_x = -1 if point.x() < opposite_point.x() else 1
        direction_y = -1 if point.y() < opposite_point.y() else 1
        target_x = self._constrain_edge_coordinate(
            pos.x(), opposite_point.x(), direction_x,
            self.pixmap.width(), self.minimum_box_size)
        target_y = self._constrain_edge_coordinate(
            pos.y(), opposite_point.y(), direction_y,
            self.pixmap.height(), self.minimum_box_size)
        shift_pos = QPointF(target_x - point.x(), target_y - point.y())
        if not shift_pos:
            return False

        shape.move_vertex_by(index, shift_pos)

        left_index = (index + 1) % 4
        right_index = (index + 3) % 4
        left_shift = None
        right_shift = None
        if index % 2 == 0:
            right_shift = QPointF(shift_pos.x(), 0)
            left_shift = QPointF(0, shift_pos.y())
        else:
            left_shift = QPointF(shift_pos.x(), 0)
            right_shift = QPointF(0, shift_pos.y())
        shape.move_vertex_by(right_index, right_shift)
        shape.move_vertex_by(left_index, left_shift)
        return bool(shift_pos)

    @staticmethod
    def _constrain_edge_coordinate(value, opposite, direction, maximum,
                                   minimum_size):
        value = min(maximum, max(0.0, value))
        if direction < 0:
            maximum_value = max(0.0, opposite - minimum_size)
            return min(value, maximum_value)
        minimum_value = min(maximum, opposite + minimum_size)
        return max(value, minimum_value)

    def bounded_move_edge(self, pos):
        """Move one rectangle edge along its normal while keeping its mate."""
        edge, shape = self.h_edge, self.h_shape
        if edge is None or shape is None:
            return False

        orientation = shape.edge_orientation(edge)
        if orientation is None:
            return False

        first_index = edge
        second_index = (edge + 1) % 4
        opposite_index = (edge + 2) % 4
        first_point = shape[first_index]
        second_point = shape[second_index]
        opposite_point = shape[opposite_index]

        if orientation == 'horizontal':
            current = first_point.y()
            opposite = opposite_point.y()
            direction = -1 if current < opposite else 1
            value = self._constrain_edge_coordinate(
                pos.y() + self.edge_drag_offset,
                opposite, direction, self.pixmap.height(),
                self.minimum_box_size)
            if abs(value - current) <= 1e-9:
                return False
            shape[first_index] = QPointF(first_point.x(), value)
            shape[second_index] = QPointF(second_point.x(), value)
        else:
            current = first_point.x()
            opposite = opposite_point.x()
            direction = -1 if current < opposite else 1
            value = self._constrain_edge_coordinate(
                pos.x() + self.edge_drag_offset,
                opposite, direction, self.pixmap.width(),
                self.minimum_box_size)
            if abs(value - current) <= 1e-9:
                return False
            shape[first_index] = QPointF(value, first_point.y())
            shape[second_index] = QPointF(value, second_point.y())
        return True

    def bounded_move_shape(self, shape, pos):
        if self.out_of_pixmap(pos):
            return False  # No need to move
        o1 = pos + self.offsets[0]
        if self.out_of_pixmap(o1):
            pos -= QPointF(min(0, o1.x()), min(0, o1.y()))
        o2 = pos + self.offsets[1]
        if self.out_of_pixmap(o2):
            pos += QPointF(min(0, self.pixmap.width() - o2.x()),
                           min(0, self.pixmap.height() - o2.y()))
        # The next line tracks the new position of the cursor
        # relative to the shape, but also results in making it
        # a bit "shaky" when nearing the border and allows it to
        # go outside of the shape's area for some reason. XXX
        # self.calculateOffsets(self.selectedShape, pos)
        dp = pos - self.prev_point
        if dp:
            shape.move_by(dp)
            self.prev_point = pos
            return True
        return False

    def de_select_shape(self):
        if self.selected_shape is not None:
            self.selected_shape.selected = False
            self.selected_shape = None
            self.set_hiding(False)
            self.selectionChanged.emit(False)
            self.update()

    def delete_selected(self):
        shape = self.selected_shape
        if shape is None:
            return None

        if self.h_shape is shape:
            self.un_highlight()
        # Always clear the selection first.  The selected object can be stale
        # after an image/annotation replacement, and must not survive another
        # Delete key press even when no shape is removed.
        self.de_select_shape()
        if shape not in self.shapes:
            return None

        self.shapes.remove(shape)
        self.visible.pop(shape, None)
        self.update()
        return shape

    def copy_selected_shape(self):
        if self.selected_shape:
            shape = self.selected_shape.copy()
            self.de_select_shape()
            self.shapes.append(shape)
            shape.selected = True
            self.selected_shape = shape
            self.bounded_shift_shape(shape)
            return shape

    def bounded_shift_shape(self, shape):
        # Try to move in one direction, and if it fails in another.
        # Give up if both fail.
        point = shape[0]
        offset = QPointF(2.0, 2.0)
        self.calculate_offsets(shape, point)
        self.prev_point = point
        if not self.bounded_move_shape(shape, point - offset):
            self.bounded_move_shape(shape, point + offset)

    def paintEvent(self, event):
        if not self.pixmap:
            return super(Canvas, self).paintEvent(event)

        p = self._painter
        p.begin(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.HighQualityAntialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        p.scale(self.scale, self.scale)
        p.translate(self.offset_to_center())

        p.drawPixmap(0, 0, self.pixmap)
        Shape.scale = self.scale
        Shape.label_font_size = self.label_font_size
        for shape in self.shapes:
            if (shape.selected or not self._hide_background) and self.isVisible(shape):
                shape.fill = shape.selected or shape == self.h_shape
                shape.paint(p)
        if self.current:
            self.current.paint(p)
            self.line.paint(p)
        if self.selected_shape_copy:
            self.selected_shape_copy.paint(p)

        # Auto-annotation proposals (dashed boxes, drawn above the
        # approved shapes; highlighted one gets a translucent fill).
        for proposal in self.proposals:
            proposal.fill = proposal is self.highlighted_proposal
            proposal.paint(p)

        # Paint rect
        if self.current is not None and len(self.line) == 2:
            left_top = self.line[0]
            right_bottom = self.line[1]
            p.setPen(self.drawing_rect_color)
            brush = QBrush(Qt.BDiagPattern)
            p.setBrush(brush)
            # QPointF coordinates are floats. Passing four float arguments
            # makes strict PyQt5 try the integer drawRect overload and raises
            # TypeError; an explicit QRectF selects the floating-point API.
            p.drawRect(QRectF(left_top, right_bottom).normalized())

        if self.drawing() and not self.prev_point.isNull() and not self.out_of_pixmap(self.prev_point):
            p.setPen(QColor(0, 0, 0))
            # The four-coordinate overload accepts integers only on strict
            # PyQt5 builds. QLineF preserves sub-pixel cursor coordinates and
            # unambiguously selects the floating-point overload.
            p.drawLine(QLineF(
                self.prev_point.x(), 0.0,
                self.prev_point.x(), float(self.pixmap.height())))
            p.drawLine(QLineF(
                0.0, self.prev_point.y(),
                float(self.pixmap.width()), self.prev_point.y()))

        self.setAutoFillBackground(True)
        if self.verified:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(184, 239, 38, 128))
            self.setPalette(pal)
        else:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(232, 232, 232, 255))
            self.setPalette(pal)

        if self.no_object_status:
            p.save()
            p.resetTransform()

            offset = self.offset_to_center()
            image_rect = QRectF(
                offset.x() * self.scale,
                offset.y() * self.scale,
                self.pixmap.width() * self.scale,
                self.pixmap.height() * self.scale)

            border_pen = QPen(QColor(46, 125, 50, 220), 4)
            p.setPen(border_pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(image_rect.adjusted(2, 2, -2, -2))

            status_text = u'\u2713  NO OBJECT\n\u5df2\u786e\u8ba4\u65e0\u76ee\u6807'
            status_font = QFont()
            status_font.setBold(True)
            status_font.setPointSize(13)
            p.setFont(status_font)
            metrics = QFontMetrics(status_font)
            measure_text = getattr(metrics, 'horizontalAdvance', metrics.width)
            text_lines = status_text.split(u'\n')
            text_width = max(measure_text(line) for line in text_lines)
            text_height = metrics.lineSpacing() * len(text_lines)
            badge_width = min(text_width + 44, max(1, image_rect.width() - 20))
            badge_height = min(text_height + 28, max(1, image_rect.height() - 20))
            badge_rect = QRectF(0, 0, badge_width, badge_height)
            badge_rect.moveCenter(image_rect.center())

            p.setPen(QPen(QColor(255, 255, 255, 235), 1))
            p.setBrush(QColor(27, 94, 32, 205))
            p.drawRoundedRect(badge_rect, 10, 10)
            p.setPen(QColor(255, 255, 255))
            p.drawText(badge_rect, Qt.AlignCenter, status_text)
            p.restore()

        p.end()

    def transform_pos(self, point):
        """Convert from widget-logical coordinates to painter-logical coordinates."""
        return point / self.scale - self.offset_to_center()

    def offset_to_center(self):
        s = self.scale
        area = super(Canvas, self).size()
        w, h = self.pixmap.width() * s, self.pixmap.height() * s
        aw, ah = area.width(), area.height()
        x = (aw - w) / (2 * s) if aw > w else 0
        y = (ah - h) / (2 * s) if ah > h else 0
        return QPointF(x, y)

    def out_of_pixmap(self, p):
        w, h = self.pixmap.width(), self.pixmap.height()
        return not (0 <= p.x() <= w and 0 <= p.y() <= h)

    def finalise(self):
        assert self.current
        if self.current.points[0] == self.current.points[-1]:
            self.current = None
            self.drawingPolygon.emit(False)
            self.update()
            return

        self.current.close()
        self.shapes.append(self.current)
        self.current = None
        self.set_hiding(False)
        self.newShape.emit()
        self.update()

    def close_enough(self, p1, p2):
        # d = distance(p1 - p2)
        # m = (p1-p2).manhattanLength()
        # print "d %.2f, m %d, %.2f" % (d, m, d - m)
        return distance(p1 - p2) < self.epsilon

    # These two, along with a call to adjustSize are required for the
    # scroll area.
    def sizeHint(self):
        return self.minimumSizeHint()

    def minimumSizeHint(self):
        if self.pixmap:
            return self.scale * self.pixmap.size()
        return super(Canvas, self).minimumSizeHint()

    def wheelEvent(self, ev):
        qt_version = 4 if hasattr(ev, "delta") else 5
        if qt_version == 4:
            if ev.orientation() == Qt.Vertical:
                v_delta = ev.delta()
                h_delta = 0
            else:
                h_delta = ev.delta()
                v_delta = 0
        else:
            delta = ev.angleDelta()
            h_delta = delta.x()
            v_delta = delta.y()

        mods = ev.modifiers()
        if Qt.ControlModifier == int(mods) and v_delta:
            self.zoomRequest.emit(v_delta)
        else:
            v_delta and self.scrollRequest.emit(v_delta, Qt.Vertical)
            h_delta and self.scrollRequest.emit(h_delta, Qt.Horizontal)
        ev.accept()

    def keyPressEvent(self, ev):
        key = ev.key()
        if key == Qt.Key_Escape and self.current:
            print('ESC press')
            self.current = None
            self.drawingPolygon.emit(False)
            self.update()
        elif key == Qt.Key_Return and self.can_close_shape():
            self.finalise()
        elif key == Qt.Key_Left and self.selected_shape:
            self.move_one_pixel('Left')
        elif key == Qt.Key_Right and self.selected_shape:
            self.move_one_pixel('Right')
        elif key == Qt.Key_Up and self.selected_shape:
            self.move_one_pixel('Up')
        elif key == Qt.Key_Down and self.selected_shape:
            self.move_one_pixel('Down')

    def move_one_pixel(self, direction):
        # print(self.selectedShape.points)
        if direction == 'Left' and not self.move_out_of_bound(QPointF(-1.0, 0)):
            # print("move Left one pixel")
            self.selected_shape.points[0] += QPointF(-1.0, 0)
            self.selected_shape.points[1] += QPointF(-1.0, 0)
            self.selected_shape.points[2] += QPointF(-1.0, 0)
            self.selected_shape.points[3] += QPointF(-1.0, 0)
        elif direction == 'Right' and not self.move_out_of_bound(QPointF(1.0, 0)):
            # print("move Right one pixel")
            self.selected_shape.points[0] += QPointF(1.0, 0)
            self.selected_shape.points[1] += QPointF(1.0, 0)
            self.selected_shape.points[2] += QPointF(1.0, 0)
            self.selected_shape.points[3] += QPointF(1.0, 0)
        elif direction == 'Up' and not self.move_out_of_bound(QPointF(0, -1.0)):
            # print("move Up one pixel")
            self.selected_shape.points[0] += QPointF(0, -1.0)
            self.selected_shape.points[1] += QPointF(0, -1.0)
            self.selected_shape.points[2] += QPointF(0, -1.0)
            self.selected_shape.points[3] += QPointF(0, -1.0)
        elif direction == 'Down' and not self.move_out_of_bound(QPointF(0, 1.0)):
            # print("move Down one pixel")
            self.selected_shape.points[0] += QPointF(0, 1.0)
            self.selected_shape.points[1] += QPointF(0, 1.0)
            self.selected_shape.points[2] += QPointF(0, 1.0)
            self.selected_shape.points[3] += QPointF(0, 1.0)
        self.shapeMoved.emit()
        self.repaint()

    def move_out_of_bound(self, step):
        points = [p1 + p2 for p1, p2 in zip(self.selected_shape.points, [step] * 4)]
        return True in map(self.out_of_pixmap, points)

    def set_last_label(self, text, line_color=None, fill_color=None):
        assert text
        self.shapes[-1].label = text
        if line_color:
            self.shapes[-1].line_color = line_color

        if fill_color:
            self.shapes[-1].fill_color = fill_color

        return self.shapes[-1]

    def undo_last_line(self):
        assert self.shapes
        self.current = self.shapes.pop()
        self.current.set_open()
        self.line.points = [self.current[-1], self.current[0]]
        self.drawingPolygon.emit(True)

    def reset_all_lines(self):
        assert self.shapes
        self.current = self.shapes.pop()
        self.current.set_open()
        self.line.points = [self.current[-1], self.current[0]]
        self.drawingPolygon.emit(True)
        self.current = None
        self.drawingPolygon.emit(False)
        self.update()

    def load_pixmap(self, pixmap):
        self.un_highlight()
        self.de_select_shape()
        self.selected_shape_copy = None
        self.current = None
        self.prev_point = QPointF()
        self.visible.clear()
        self.pixmap = pixmap
        self.shapes = []
        # Switching images discards unapproved proposals.
        self.proposals = []
        self.highlighted_proposal = None
        self.repaint()

    def load_shapes(self, shapes):
        self.un_highlight()
        self.de_select_shape()
        self.selected_shape_copy = None
        self.prev_point = QPointF()
        self.visible.clear()
        self.shapes = list(shapes)
        self.current = None
        self.repaint()

    def set_shape_visible(self, shape, value):
        self.visible[shape] = value
        if not value and self.h_shape is shape:
            self.un_highlight()
        self.repaint()

    def current_cursor(self):
        cursor = QApplication.overrideCursor()
        if cursor is not None:
            cursor = cursor.shape()
        return cursor

    def override_cursor(self, cursor):
        self._cursor = cursor
        if self.current_cursor() is None:
            QApplication.setOverrideCursor(cursor)
        else:
            QApplication.changeOverrideCursor(cursor)

    def restore_cursor(self):
        QApplication.restoreOverrideCursor()

    def reset_state(self):
        self.un_highlight()
        self.de_select_shape()
        self.selected_shape_copy = None
        self.current = None
        self.shapes = []
        self.visible.clear()
        self.prev_point = QPointF()
        self.proposals = []
        self.highlighted_proposal = None
        self.restore_cursor()
        self.pixmap = None
        self.update()

    def set_drawing_shape_to_square(self, status):
        self.draw_square = status
