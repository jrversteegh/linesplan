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

TILE_HEIGHT = 90
TILE_STYLE = """
QPushButton { background: white; border: 1px solid #b0b0b0; }
QPushButton:hover, QPushButton:focus { border-color: #00798c; }
QPushButton:checked { border: 2px solid #00798c; }
"""


class ControlPoints(pg.GraphItem):
    """Control polygon with points that can be dragged"""

    drag_started = QtCore.Signal()
    dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()

    def __init__(self):
        self._index = None
        self._grab_offset = None
        super().__init__()

    def set_points(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        indices = np.arange(len(points))
        self.setData(
            pos=points,
            adj=np.column_stack((indices[:-1], indices[1:])),
            pen=POLYGON_PEN,
            symbol="o",
            size=9,
            symbolPen=None,
            symbolBrush=POINT_BRUSH,
        )

    def mouseDragEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if event.isStart():
            position = event.buttonDownPos()
            points = self.scatter.pointsAt(position)
            if len(points) == 0:
                event.ignore()
                return
            self._index = int(points[0].index())
            self._grab_offset = points[0].pos() - position
            self.drag_started.emit()
        elif self._index is None:
            event.ignore()
            return
        event.accept()
        position = event.pos() + self._grab_offset
        self.dragged.emit(self._index, position.x(), position.y())
        if event.isFinish():
            self._index = None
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
        self._curves = [pg.PlotCurveItem(clickable=True) for _ in lines.frames]
        for i, curve in enumerate(self._curves):
            curve.setPen(FRAME_PEN)
            curve.sigClicked.connect(lambda *_, i=i: self.frame_clicked.emit(i))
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
            tile.clicked.connect(lambda *_, axis=axis: self.main_view.set_axis(axis))
            tile_layout.addWidget(tile)
        self.tiles[0].setChecked(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(tile_layout)
        layout.addWidget(self.main_view, 1)
        self._views = [self.main_view] + [tile.view for tile in self.tiles]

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
