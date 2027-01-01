"""2D views of the lines plan in which the control points of frames can be dragged"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from .curvature import get_curvature
from .splitter import Splitter

AXES = ("X", "Y", "Z")

FRAME_PEN = pg.mkPen("#909090", width=1)
LINE_PEN = pg.mkPen("#404040", width=1)
SELECTED_PEN = pg.mkPen("#00798c", width=2)
POLYGON_PEN = pg.mkPen("#d1495b", width=1, style=QtCore.Qt.PenStyle.DashLine)
CURVATURE_PEN = pg.mkPen("#404040", width=2)
POINT_BRUSH = pg.mkBrush("#d1495b")
POINT_SIZE = 9
SELECTED_POINT_SIZE = 16
FRAME_POINT_BRUSH = pg.mkBrush("k")
FRAME_POINT_SIZE = 4

# Time in ms before a pressed arrow key repeats and between the repeats
REPEAT_DELAY = 300
REPEAT_INTERVAL = 40

ARROW_KEYS = {
    QtCore.Qt.Key.Key_Left: (-1, 0),
    QtCore.Qt.Key.Key_Right: (1, 0),
    QtCore.Qt.Key.Key_Up: (0, 1),
    QtCore.Qt.Key.Key_Down: (0, -1),
}

# Frames that turn less than this (radians) in total, are shown as straight
MIN_TURN = 0.01

STEP_STYLE = """
QPushButton { background: white; border: 1px solid #b0b0b0; }
QPushButton:hover { border-color: #00798c; }
QPushButton:disabled { color: #c0c0c0; border-color: #e0e0e0; }
"""

# Directions from the views to the panel next to them
PANEL_DIRECTIONS = {
    "left": QtWidgets.QBoxLayout.Direction.RightToLeft,
    "right": QtWidgets.QBoxLayout.Direction.LeftToRight,
    "top": QtWidgets.QBoxLayout.Direction.BottomToTop,
    "bottom": QtWidgets.QBoxLayout.Direction.TopToBottom,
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
    selection_changed = QtCore.Signal(object)  # Index or None

    def __init__(self, pen=POLYGON_PEN, is_movable=True):
        self.selected = None
        self._pen = pen
        self._is_movable = is_movable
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
            pen=self._pen,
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
        self.selection_changed.emit(self.selected)

    def mouseDragEvent(self, event):
        is_left = event.button() == QtCore.Qt.MouseButton.LeftButton
        if not is_left or not self._is_movable:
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


class FramePoints(pg.ScatterPlotItem):
    """Points of a frame to which splines are fitted"""

    def __init__(self):
        super().__init__(size=FRAME_POINT_SIZE, pen=None, brush=FRAME_POINT_BRUSH)

    def mouseClickEvent(self, event):
        event.ignore()  # The click is for the frame


class PlanView(pg.PlotWidget):
    """View of the lines plan along one of the axes

    The view along the X axis is the body plan, with the aft frames on the left and the
    forward frames on the right. The other views also show the lines at the ends of the
    hull. All views show the sections: the waterlines and verticals. These can be clicked
    in the view in which they are curved."""

    frame_clicked = QtCore.Signal(int)
    section_clicked = QtCore.Signal(int)  # Index in the waterlines and verticals
    drag_started = QtCore.Signal()
    point_dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()
    selection_changed = QtCore.Signal(object)

    def __init__(self, axis):
        super().__init__(background="w", enableMenu=False)
        self.hideButtons()
        self.setAspectLocked(True)
        self._axis = axis
        self._lines = None
        self._curves = []
        self._end_curves = []
        self._section_curves = []
        self._selected = None
        self._selected_section = None
        self._points = []
        self._frame_points = []
        self._pressed_keys = set()
        # Repeated key events would pile up when the views are slower than these
        self._repeat_timer = QtCore.QTimer(self)
        self._repeat_timer.timeout.connect(self._on_repeat)
        self._control_points = ControlPoints()
        self._control_points.setZValue(10)
        self._control_points.drag_started.connect(self.drag_started)
        self._control_points.dragged.connect(self._on_dragged)
        self._control_points.drag_finished.connect(self.drag_finished)
        self._control_points.selection_changed.connect(self.selection_changed)
        self.addItem(self._control_points)
        self._frame_points_item = FramePoints()
        self._frame_points_item.setZValue(7)
        self.addItem(self._frame_points_item)

    @property
    def axis(self):
        """Axis to look along"""
        return self._axis

    @property
    def selected_point(self):
        """Index of the selected control point or None"""
        return self._control_points.selected

    def select_point(self, index):
        """Select a control point of the selected frame or, with None, no point"""
        self.finish_keys()
        self._control_points.select(index)

    def _get_side(self, index):
        return -1.0 if index < len(self._curves) // 2 else 1.0

    def _project(self, index, yz):
        """Get points of a frame as shown in this view"""
        yz = np.asarray(yz, dtype=float).reshape(-1, 2)
        if len(yz) == 0:
            return yz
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
        self.finish_keys()
        self.frame_clicked.emit(index)

    def _on_section_clicked(self, index):
        self.finish_keys()
        self.section_clicked.emit(index)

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
        self.finish_keys()
        super().focusOutEvent(event)

    def finish_keys(self):
        """Finish the move of a point with the arrow keys"""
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
        for curve in self._curves + self._end_curves + self._section_curves:
            self.removeItem(curve)
        self._lines = lines
        self._selected = None
        self._selected_section = None
        self._points = []
        self._frame_points = []
        self._control_points.select(None)
        self._curves = [pg.PlotCurveItem(clickable=True) for _ in lines.frames]
        for i, curve in enumerate(self._curves):
            curve.setPen(FRAME_PEN)
            curve.sigClicked.connect(lambda *_, i=i: self._on_frame_clicked(i))
            self.addItem(curve)
        self._end_curves = [pg.PlotCurveItem(pen=LINE_PEN) for _ in range(3)]
        count = len(lines.waterlines) + len(lines.verticals)
        self._section_curves = [
            pg.PlotCurveItem(pen=FRAME_PEN, connect="finite") for _ in range(count)
        ]
        for i, curve in enumerate(self._section_curves):
            curve.sigClicked.connect(lambda *_, i=i: self._on_section_clicked(i))
        for curve in self._end_curves + self._section_curves:
            self.addItem(curve)
        self._update()

    def _update(self):
        for i in range(len(self._curves)):
            self._update_curve(i)
        self._update_end_curves()
        self.update_section_curves()
        self._control_points.set_points(
            self._project(self._selected or 0, self._points)
        )
        self._update_frame_points()
        self.autoRange()

    def _update_frame_points(self):
        points = self._project(self._selected or 0, self._frame_points)
        self._frame_points_item.setData(pos=points)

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

    def update_section_curves(self):
        """Update the waterlines and verticals after a change"""
        count = len(self._lines.waterlines)
        for i, curve in enumerate(self._section_curves):
            curve.setClickable(self._axis == ("Z" if i < count else "Y"))
        for i, line in enumerate(get_section_lines(self._lines)):
            if self._axis == "X":
                # On both sides, like the frames. Waterlines cross the center line
                gap = np.full((0 if i < count else 1, 3), np.nan)
                line = np.concatenate((line, gap, line * [1, -1, 1]))
            columns = {"X": (1, 2), "Y": (0, 2), "Z": (0, 1)}[self._axis]
            self._section_curves[i].setData(*line[:, columns].T)

    def select(self, index, points, frame_points=()):
        """Show the points of a frame or, with None, of no frame

        :param index: Index of the frame
        :param points: Control points
        :param frame_points: Points of the frame to which splines are fitted
        """
        if index != self._selected:
            self._control_points.select(None)
        if self._selected is not None:
            self._curves[self._selected].setPen(FRAME_PEN)
            self._curves[self._selected].setZValue(0)
        self._selected = index
        self.set_frame_points(frame_points)
        if index is None:
            self._points = []
            self._control_points.set_points([])
            return
        self._curves[index].setPen(SELECTED_PEN)
        self._curves[index].setZValue(5)
        self.update_selected(points)

    def select_section(self, index):
        """Highlight a waterline or vertical or, with None, neither"""
        if self._selected_section is not None:
            self._section_curves[self._selected_section].setPen(FRAME_PEN)
            self._section_curves[self._selected_section].setZValue(0)
        self._selected_section = index
        if index is not None:
            self._section_curves[index].setPen(SELECTED_PEN)
            self._section_curves[index].setZValue(5)

    def set_frame_points(self, points):
        """Change the points to which splines are fitted of the selected frame"""
        self._frame_points = points
        self._update_frame_points()

    def update_selected(self, points):
        """Update the selected frame after a change

        :param points: Control points of the frame
        """
        self._points = points
        self._update_curve(self._selected)
        self._update_end_curves()
        self._control_points.set_points(self._project(self._selected, points))


class CurvatureView(pg.PlotWidget):
    """View of the curvature along a frame

    The horizontal line is the frame, from the bottom to the top, with its control
    points. The curve is above the line where the frame is round and below it where the
    frame is hollow. It's scaled to the height of the view."""

    selection_changed = QtCore.Signal(object)

    def __init__(self):
        super().__init__(background="w", enableMenu=False)
        self.hideButtons()
        self.setMouseEnabled(x=False, y=False)
        self._curve = pg.PlotCurveItem(pen=CURVATURE_PEN, connect="finite")
        self._control_points = ControlPoints(SELECTED_PEN, is_movable=False)
        self._control_points.selection_changed.connect(self.selection_changed)
        self.addItem(self._control_points)
        self.addItem(self._curve)

    def select_point(self, index):
        """Select a control point or, with None, no point"""
        self._control_points.select(index)

    def set_frame(self, frame):
        """Show a frame"""
        curves, positions = get_curvature(frame)
        # At a chine, the curvature is unknown, so the curve is interrupted there
        gap = [np.nan]
        distances = np.concatenate([v for curve in curves for v in (curve[0], gap)])
        curvature = np.concatenate([v for curve in curves for v in (curve[1], gap)])
        self._curve.setData(distances, curvature)
        self._control_points.set_points(
            np.column_stack((positions, np.zeros(len(positions))))
        )
        length = max(float(positions[-1]), 1e-9)
        low = min(0.0, float(np.nanmin(curvature, initial=0.0)))
        high = max(0.0, float(np.nanmax(curvature, initial=0.0)))
        high = max(high, low + MIN_TURN / length)
        self.setXRange(0.0, length, padding=0.03)
        self.setYRange(low, high, padding=0.08)


class StepButtons(QtCore.QObject):
    """Buttons in the top corners of a view to step through a list of curves

    They don't know what the curves are, just which one is selected and how many there
    are. Page down and page up are the shortcuts for previous and next."""

    clicked = QtCore.Signal(int)  # Step: -1 or 1

    def __init__(self, view):
        super().__init__(view)
        layout = QtWidgets.QHBoxLayout(view)
        layout.setContentsMargins(40, 8, 8, 8)  # Right of the axis
        self.previous, self.next = [self._create(text) for text in "<>"]
        layout.addWidget(self.previous, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        layout.addStretch()
        layout.addWidget(self.next, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        self.previous.clicked.connect(lambda: self.clicked.emit(-1))
        self.next.clicked.connect(lambda: self.clicked.emit(1))
        # A shortcut of the button itself doesn't click while the key is held
        keys = QtCore.Qt.Key
        for key, button in (
            (keys.Key_PageDown, self.previous),
            (keys.Key_PageUp, self.next),
        ):
            QtGui.QShortcut(key, view).activated.connect(button.click)
        self.set_selected(None, 0)

    @staticmethod
    def _create(text):
        button = QtWidgets.QPushButton(text)
        button.setFixedSize(24, 24)
        button.setStyleSheet(STEP_STYLE)
        # The view keeps the focus for the arrow keys
        button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        return button

    def set_selected(self, index, count):
        """Set which curve is selected. With None, there are no buttons

        :param index: Index of the selected curve
        :param count: Number of curves
        """
        for button in (self.previous, self.next):
            button.setVisible(index is not None)
        self.previous.setEnabled(index is not None and index > 0)
        self.next.setEnabled(index is not None and index < count - 1)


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
    """View of the lines plan with tiles above it to choose the viewing direction

    When a frame is selected, there is a view of its curvature below it. A panel can be on
    each of the sides of these views."""

    selection_changed = QtCore.Signal(object)  # Index of the control point or None
    step_clicked = QtCore.Signal(int)  # To the previous (-1) or next (1) line

    def __init__(self):
        super().__init__()
        self._lines = None
        self._frame = None
        self.main_view = PlanView(AXES[0])
        self._step_buttons = StepButtons(self.main_view)
        self._step_buttons.clicked.connect(self._on_step_clicked)
        self.curvature_view = CurvatureView()
        self.main_view.selection_changed.connect(self.select_point)
        self.curvature_view.selection_changed.connect(self.select_point)
        self.splitter = Splitter(
            QtCore.Qt.Orientation.Vertical,
            [self.main_view, self.curvature_view],
            proportions=[2, 1],
            minimum=80,
        )
        self.splitter.set_view_visible(self.curvature_view, False)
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
        self._panel_layout = QtWidgets.QBoxLayout(PANEL_DIRECTIONS["right"])
        self._panel_layout.setSpacing(0)
        self._panel_layout.addWidget(self.splitter, 1)
        layout.addLayout(self._panel_layout, 1)
        self._views = [self.main_view] + [tile.view for tile in self.tiles]

    def _on_tile_clicked(self, axis):
        self.main_view.set_axis(axis)
        self.main_view.setFocus()  # For the arrow keys

    def _on_step_clicked(self, step):
        self.main_view.finish_keys()
        self.step_clicked.emit(step)

    def select_point(self, index):
        """Select a control point of the selected frame or, with None, no point"""
        self.main_view.select_point(index)
        self.curvature_view.select_point(index)
        self.main_view.setFocus()
        self.selection_changed.emit(index)

    def set_panel(self, panel, side):
        """Put a panel on one of the sides of the views

        :param panel: Widget. The same one for all sides
        :param side: "left", "right", "top" or "bottom"
        """
        self._panel_layout.setDirection(PANEL_DIRECTIONS[side])
        self._panel_layout.addWidget(panel)

    def set_lines(self, lines):
        """Show another lines plan"""
        self._lines = lines
        self.splitter.set_view_visible(self.curvature_view, False)
        self._step_buttons.set_selected(None, 0)
        for view in self._views:
            view.set_lines(lines)

    def select(self, index, points, frame_points=()):
        """Show the points of a frame or, with None, of no frame

        :param index: Index of the frame
        :param points: Control points
        :param frame_points: Points of the frame to which splines are fitted
        """
        self.main_view.select(index, points, frame_points)
        for tile in self.tiles:
            tile.view.select(index, [])
        self._step_buttons.set_selected(index, len(self._lines.frames))
        if index is None:
            self._frame = None
            self.splitter.set_view_visible(self.curvature_view, False)
            return
        self._frame = self._lines.frames[index]
        self.curvature_view.set_frame(self._frame)
        self.curvature_view.select_point(self.main_view.selected_point)
        self.splitter.set_view_visible(self.curvature_view, True)

    def select_section(self, index):
        """Highlight a waterline or vertical or, with None, neither

        :param index: Index in the list with the waterlines and then the verticals
        """
        for view in self._views:
            view.select_section(index)
        if index is not None:
            count = len(self._lines.waterlines)
            if index < count:
                self._step_buttons.set_selected(index, count)
            else:
                count_verticals = len(self._lines.verticals)
                self._step_buttons.set_selected(index - count, count_verticals)

    def update_selected(self, points):
        """Update the selected frame after a change"""
        self.curvature_view.set_frame(self._frame)
        for view in self._views:
            view.update_selected(points if view is self.main_view else [])

    def update_sections(self):
        """Update the waterlines and verticals after a change"""
        for view in self._views:
            view.update_section_curves()


def get_section_lines(lines):
    """Get 3D points of the waterlines and verticals"""
    result = []
    for curves, axis, name in ((lines.waterlines, 2, "z"), (lines.verticals, 1, "y")):
        for curve in curves:
            points = np.array(curve.to_line())
            result.append(np.insert(points, axis, getattr(curve, name), axis=1))
    return result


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
