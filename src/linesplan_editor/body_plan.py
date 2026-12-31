"""2D view of the frames in which their control points can be dragged"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore

FRAME_PEN = pg.mkPen("#909090", width=1)
SELECTED_PEN = pg.mkPen("#00798c", width=2)
POLYGON_PEN = pg.mkPen("#d1495b", width=1, style=QtCore.Qt.PenStyle.DashLine)
POINT_BRUSH = pg.mkBrush("#d1495b")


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


class BodyPlan(pg.PlotWidget):
    """Body plan with the aft frames on the left and the forward frames on the right"""

    frame_clicked = QtCore.Signal(int)
    drag_started = QtCore.Signal()
    point_dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()

    def __init__(self):
        super().__init__(background="w", enableMenu=False)
        self.hideButtons()
        self.setAspectLocked(True)
        self._curves = []
        self._selected = None
        self._control_points = ControlPoints()
        self._control_points.setZValue(10)
        self._control_points.drag_started.connect(self.drag_started)
        self._control_points.dragged.connect(self._on_dragged)
        self._control_points.drag_finished.connect(self.drag_finished)
        self.addItem(self._control_points)

    def _get_side(self, index):
        return -1.0 if index < len(self._curves) // 2 else 1.0

    def _on_dragged(self, index, y, z):
        self.point_dragged.emit(index, y * self._get_side(self._selected), z)

    def set_frames(self, frames):
        """Show other frames"""
        for curve in self._curves:
            self.removeItem(curve)
        self._selected = None
        self._control_points.set_points([])
        self._curves = [pg.PlotCurveItem(clickable=True) for _ in frames]
        for i, (curve, frame) in enumerate(zip(self._curves, frames)):
            curve.setPen(FRAME_PEN)
            curve.sigClicked.connect(lambda *_, i=i: self.frame_clicked.emit(i))
            self.addItem(curve)
            self.update_frame(i, frame, [])
        self.autoRange()

    def select(self, index, frame, points):
        """Show the control points of a frame"""
        if self._selected is not None:
            self._curves[self._selected].setPen(FRAME_PEN)
            self._curves[self._selected].setZValue(0)
        self._selected = index
        self._curves[index].setPen(SELECTED_PEN)
        self._curves[index].setZValue(5)
        self.update_frame(index, frame, points)

    def update_frame(self, index, frame, points):
        """Update a frame after a change

        :param points: Control points of the frame
        """
        mirror = np.array([self._get_side(index), 1.0])
        yz = np.asarray(frame.yz) * mirror
        self._curves[index].setData(yz[:, 0], yz[:, 1])
        if index == self._selected:
            self._control_points.set_points(np.asarray(points) * mirror)
