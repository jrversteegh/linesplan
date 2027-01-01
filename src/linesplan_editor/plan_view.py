"""2D views of the lines plan in which the control points of frames can be dragged"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

AXES = ("X", "Y", "Z")

FRAME_PEN = pg.mkPen("#909090", width=1)
LINE_PEN = pg.mkPen("#404040", width=1)
SELECTED_PEN = pg.mkPen("#00798c", width=2)
POLYGON_PEN = pg.mkPen("#d1495b", width=1, style=QtCore.Qt.PenStyle.DashLine)
POINT_BRUSH = pg.mkBrush("#d1495b")
POINT_SIZE = 9
SELECTED_POINT_SIZE = 16

# Time in ms before a pressed arrow key repeats and between the repeats
REPEAT_DELAY = 300
REPEAT_INTERVAL = 40

ARROW_KEYS = {
    QtCore.Qt.Key.Key_Left: (-1, 0),
    QtCore.Qt.Key.Key_Right: (1, 0),
    QtCore.Qt.Key.Key_Up: (0, 1),
    QtCore.Qt.Key.Key_Down: (0, -1),
}

TILE_HEIGHT = 90
TILE_STYLE = """
QPushButton { background: white; border: 1px solid #b0b0b0; }
QPushButton:hover, QPushButton:focus { border-color: #00798c; }
QPushButton:checked { border: 2px solid #00798c; }
"""


class ControlPoints(pg.GraphItem):
    """Control polygon with points that can be selected and then dragged

    A click on a point selects it and a click on the selected point deselects it."""

    drag_started = QtCore.Signal()
    dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()

    def __init__(self):
        self.selected = None
        self._points = np.empty((0, 2))
        self._grab_offset = None
        super().__init__()
        self.scatter.sigClicked.connect(self._on_clicked)

    def set_points(self, points):
        self._points = np.asarray(points, dtype=float).reshape(-1, 2)
        self._show()

    def select(self, index):
        """Select a point or, with None, no point"""
        self.selected = index
        self._show()

    def _show(self):
        points = self._points
        indices = np.arange(len(points))
        self.setData(
            pos=points,
            adj=np.column_stack((indices[:-1], indices[1:])),
            pen=POLYGON_PEN,
            symbol="o",
            size=np.where(indices == self.selected, SELECTED_POINT_SIZE, POINT_SIZE),
            symbolPen=None,
            symbolBrush=POINT_BRUSH,
        )

    def _on_clicked(self, _, points, event):
        # Points can overlap. Take the nearest and prefer the one that is selected
        x, y = event.pos()

        def get_order(point):
            distance = np.hypot(point.pos().x() - x, point.pos().y() - y)
            return distance, point.index() != self.selected

        index = int(min(points, key=get_order).index())
        self.select(None if index == self.selected else index)

    def mouseDragEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if event.isStart():
            position = event.buttonDownPos()
            points = self.scatter.pointsAt(position)
            points = [p for p in points if p.index() == self.selected]
            if not points:
                event.ignore()
                return
            self._grab_offset = points[0].pos() - position
            self.drag_started.emit()
        elif self._grab_offset is None:
            event.ignore()
            return
        event.accept()
        position = event.pos() + self._grab_offset
        self.dragged.emit(self.selected, position.x(), position.y())
        if event.isFinish():
            self._grab_offset = None
            self.drag_finished.emit()


class PlanView(pg.PlotWidget):
    """View of the lines plan along one of the axes

    The view along the X axis is the body plan, with the aft frames on the left and the
    forward frames on the right. The other views also show the lines at the ends of the
    hull."""

    frame_clicked = QtCore.Signal(int)
    drag_started = QtCore.Signal()
    point_dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()

    def __init__(self, axis):
        super().__init__(background="w", enableMenu=False)
        self.hideButtons()
        self.setAspectLocked(True)
        self._axis = axis
        self._lines = None
        self._curves = []
        self._end_curves = []
        self._selected = None
        self._points = []
        self._pressed_keys = set()
        # Repeated key events would pile up when the views are slower than these
        self._repeat_timer = QtCore.QTimer(self)
        self._repeat_timer.timeout.connect(self._on_repeat)
        self._control_points = ControlPoints()
        self._control_points.setZValue(10)
        self._control_points.drag_started.connect(self.drag_started)
        self._control_points.dragged.connect(self._on_dragged)
        self._control_points.drag_finished.connect(self.drag_finished)
        self.addItem(self._control_points)

    def _get_side(self, index):
        return -1.0 if index < len(self._curves) // 2 else 1.0

    def _project(self, index, yz):
        """Get points of a frame as shown in this view"""
        yz = np.asarray(yz, dtype=float).reshape(-1, 2)
        if self._axis == "X":
            return yz * [self._get_side(index), 1.0]
        xs = np.full(len(yz), self._lines.frames[index].x)
        return np.column_stack((xs, yz[:, 1 if self._axis == "Y" else 0]))

    def _on_dragged(self, index, horizontal, vertical):
        # The coordinate along the axis of the view remains the same
        y, z = self._points[index]
        if self._axis == "X":
            y, z = horizontal * self._get_side(self._selected), vertical
        elif self._axis == "Y":
            z = vertical
        else:
            y = vertical
        self.point_dragged.emit(index, y, z)

    def _on_frame_clicked(self, index):
        self._finish_keys()
        self.frame_clicked.emit(index)

    def keyPressEvent(self, event):
        """Move the selected point with an arrow key

        All moves until the release of the key are a single change."""
        if event.key() not in ARROW_KEYS or self._control_points.selected is None:
            super().keyPressEvent(event)
        elif not event.isAutoRepeat():
            if not self._pressed_keys:
                self.drag_started.emit()
            self._pressed_keys.add(event.key())
            self._move_selected()
            self._repeat_timer.start(REPEAT_DELAY)

    def _on_repeat(self):
        self._repeat_timer.setInterval(REPEAT_INTERVAL)
        self._move_selected()

    def _move_selected(self):
        """Move the selected point by one pixel in the direction of the pressed keys"""
        index = self._control_points.selected
        if index is None:
            return
        (position,) = self._project(self._selected, self._points[index])
        step = np.sum([ARROW_KEYS[key] for key in self._pressed_keys], axis=0)
        position = position + step * self.getViewBox().viewPixelSize()
        self._on_dragged(index, *position.tolist())

    def keyReleaseEvent(self, event):
        if event.key() not in self._pressed_keys:
            super().keyReleaseEvent(event)
        elif not event.isAutoRepeat():
            self._pressed_keys.remove(event.key())
            if not self._pressed_keys:
                self._repeat_timer.stop()
                self.drag_finished.emit()

    def focusOutEvent(self, event):
        self._finish_keys()
        super().focusOutEvent(event)

    def _finish_keys(self):
        if self._pressed_keys:
            self._pressed_keys.clear()
            self._repeat_timer.stop()
            self.drag_finished.emit()

    def set_axis(self, axis):
        """Look along another axis"""
        if axis == self._axis:
            return
        self._axis = axis
        if self._lines:
            self._update()

    def set_lines(self, lines):
        """Show another lines plan"""
        for curve in self._curves + self._end_curves:
            self.removeItem(curve)
        self._lines = lines
        self._selected = None
        self._points = []
        self._control_points.select(None)
        self._curves = [pg.PlotCurveItem(clickable=True) for _ in lines.frames]
        for i, curve in enumerate(self._curves):
            curve.setPen(FRAME_PEN)
            curve.sigClicked.connect(lambda *_, i=i: self._on_frame_clicked(i))
            self.addItem(curve)
        self._end_curves = [pg.PlotCurveItem(pen=LINE_PEN) for _ in range(3)]
        for curve in self._end_curves:
            self.addItem(curve)
        self._update()

    def _update(self):
        for i in range(len(self._curves)):
            self._update_curve(i)
        self._update_end_curves()
        self._control_points.set_points(
            self._project(self._selected or 0, self._points)
        )
        self.autoRange()

    def _update_curve(self, index):
        line = self._project(index, self._lines.frames[index].yz)
        self._curves[index].setData(line[:, 0], line[:, 1])

    def _update_end_curves(self):
        """Update the center line, transom and deck line"""
        for curve, line in zip(self._end_curves, _get_end_lines(self._lines)):
            if self._axis == "X" or line is None:
                curve.setData([], [])
            else:
                curve.setData(line[:, 0], line[:, 2 if self._axis == "Y" else 1])

    def select(self, index, points):
        """Show the control points of a frame"""
        if index != self._selected:
            self._control_points.select(None)
        if self._selected is not None:
            self._curves[self._selected].setPen(FRAME_PEN)
            self._curves[self._selected].setZValue(0)
        self._selected = index
        self._curves[index].setPen(SELECTED_PEN)
        self._curves[index].setZValue(5)
        self.update_selected(points)

    def update_selected(self, points):
        """Update the selected frame after a change

        :param points: Control points of the frame
        """
        self._points = points
        self._update_curve(self._selected)
        self._update_end_curves()
        self._control_points.set_points(self._project(self._selected, points))


class Tile(QtWidgets.QPushButton):
    """Button with a small view along one of the axes"""

    def __init__(self, axis):
        super().__init__()
        self.setCheckable(True)
        self.setFixedHeight(TILE_HEIGHT)
        self.setMinimumWidth(50)
        self.setStyleSheet(TILE_STYLE)
        self.view = PlanView(axis)
        self.view.hideAxis("left")
        self.view.hideAxis("bottom")
        self.view.setMinimumSize(0, 0)
        self.view.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.view.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 3, 3)
        layout.addWidget(QtWidgets.QLabel(axis))
        layout.addWidget(self.view, 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.view.autoRange()


class PlanViews(QtWidgets.QWidget):
    """View of the lines plan with tiles above it to choose the viewing direction"""

    def __init__(self):
        super().__init__()
        self.main_view = PlanView(AXES[0])
        self.tiles = [Tile(axis) for axis in AXES]
        group = QtWidgets.QButtonGroup(self)
        tile_layout = QtWidgets.QHBoxLayout()
        for axis, tile in zip(AXES, self.tiles):
            group.addButton(tile)
            tile.clicked.connect(lambda *_, axis=axis: self._on_tile_clicked(axis))
            tile_layout.addWidget(tile)
        self.tiles[0].setChecked(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(tile_layout)
        layout.addWidget(self.main_view, 1)
        self._views = [self.main_view] + [tile.view for tile in self.tiles]

    def _on_tile_clicked(self, axis):
        self.main_view.set_axis(axis)
        self.main_view.setFocus()  # For the arrow keys

    def set_lines(self, lines):
        """Show another lines plan"""
        for view in self._views:
            view.set_lines(lines)

    def select(self, index, points):
        """Show the control points of a frame"""
        for view in self._views:
            view.select(index, points if view is self.main_view else [])

    def update_selected(self, points):
        """Update the selected frame after a change"""
        for view in self._views:
            view.update_selected(points if view is self.main_view else [])


def _get_end_lines(lines):
    """Get 3D points of the center line, transom and deck line. None if there is none"""
    result = [None, None, None]
    if lines.center_line:
        xz = np.array(lines.center_line.to_line())
        result[0] = np.insert(xz, 1, lines.center_line.y, axis=1)
    if lines.transom:
        result[1] = np.array(lines.transom.xyz)
    if lines.deck_line:
        result[2] = np.array(lines.deck_line.to_line())
    return result
