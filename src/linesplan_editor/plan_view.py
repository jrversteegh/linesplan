"""2D views of the lines plan in which the control points of lines can be dragged"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from linesplan import Frame, Vertical, Waterline
from linesplan.network import PLANES, get_network_lines, to_3d

from .curvature import get_curvature
from .curvature_surface import CurvatureSurface
from .splitter import Splitter

AXES = ("X", "Y", "Z")
# Columns of the coordinates to the right and upwards in the views along the axes
COLUMNS = {"X": [1, 2], "Y": [0, 2], "Z": [0, 1]}

LINE_PEN = pg.mkPen("#909090", width=1)
END_PEN = pg.mkPen("#404040", width=1)
SELECTED_PEN = pg.mkPen("#00798c", width=2)
POLYGON_PEN = pg.mkPen("#d1495b", width=1, style=QtCore.Qt.PenStyle.DashLine)
CURVATURE_PEN = pg.mkPen("#404040", width=2)
POINT_BRUSH = pg.mkBrush("#d1495b")
POINT_SIZE = 9
SELECTED_POINT_SIZE = 16
LINE_POINT_BRUSH = pg.mkBrush("k")
LINE_POINT_SIZE = 4

# Time in ms before a pressed arrow key repeats and between the repeats
REPEAT_DELAY = 300
REPEAT_INTERVAL = 40

ARROW_KEYS = {
    QtCore.Qt.Key.Key_Left: (-1, 0),
    QtCore.Qt.Key.Key_Right: (1, 0),
    QtCore.Qt.Key.Key_Up: (0, 1),
    QtCore.Qt.Key.Key_Down: (0, -1),
}

# Lines that turn less than this (radians) in total, are shown as straight
MIN_TURN = 0.01

# Lines in the planes perpendicular to each axis
LINE_NAMES = {"X": "frames", "Y": "verticals", "Z": "waterlines"}

CHECK_BOX_COLOR = "#606060"
CHECK_BOX_STYLE = "QCheckBox { background: transparent; margin: 6px 6px 6px 40px; }"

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


class LinePoints(pg.ScatterPlotItem):
    """Points of a line to which splines are fitted"""

    def __init__(self):
        super().__init__(size=LINE_POINT_SIZE, pen=None, brush=LINE_POINT_BRUSH)

    def mouseClickEvent(self, event):
        event.ignore()  # The click is for the line


class PlanView(pg.PlotWidget):
    """View of the lines plan along one of the axes

    The view along the X axis is the body plan, with the aft frames on the left and the
    forward frames on the right. The other views also show the lines at the ends of the
    hull. Waterlines and verticals can only be clicked in the view in which they are
    curved."""

    line_clicked = QtCore.Signal(int)  # Index in the frames, waterlines and verticals
    drag_started = QtCore.Signal()
    point_dragged = QtCore.Signal(int, float, float)
    drag_finished = QtCore.Signal()
    selection_changed = QtCore.Signal(object)

    def __init__(self, axis):
        super().__init__(background="w", enableMenu=False)
        self.hideButtons()
        self.setAspectLocked(True)
        self._axis = axis
        self._plan = None
        self._lines = []
        self._curves = []
        self._end_curves = []
        self._selected = None
        self._points = []
        self._line_points = []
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
        self._line_points_item = LinePoints()
        self._line_points_item.setZValue(7)
        self.addItem(self._line_points_item)

    @property
    def axis(self):
        """Axis to look along"""
        return self._axis

    @property
    def selected_point(self):
        """Index of the selected control point or None"""
        return self._control_points.selected

    @property
    def selected_line(self):
        return None if self._selected is None else self._lines[self._selected]

    def select_point(self, index):
        """Select a control point of the selected line or, with None, no point"""
        self.finish_keys()
        self._control_points.select(index)

    def _get_side(self, index):
        """Get the side on which the body plan shows a line"""
        count = len(self._plan.frames)
        return -1.0 if self._axis == "X" and index < count // 2 else 1.0

    def _project(self, index, points=None):
        """Get points in the plane of a line, or the line itself, as shown in this view"""
        points = to_3d(self._lines[index], points)[:, COLUMNS[self._axis]]
        points[:, 0] *= self._get_side(index)
        return points

    def _on_dragged(self, index, horizontal, vertical):
        # The coordinate along the axis of the view and the plane of the line remain the
        # same
        line = self._lines[self._selected]
        (point,) = to_3d(line, self._points[index])
        horizontal *= self._get_side(self._selected)
        point[COLUMNS[self._axis]] = horizontal, vertical
        _, _, axes = PLANES[type(line)]
        self.point_dragged.emit(index, *point[list(axes)].tolist())

    def _on_line_clicked(self, index):
        self.finish_keys()
        self.line_clicked.emit(index)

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
        if self._plan:
            self._update()

    def set_lines(self, plan):
        """Show another lines plan"""
        for curve in self._curves + self._end_curves:
            self.removeItem(curve)
        self._plan = plan
        self._lines = get_network_lines(plan)
        self._selected = None
        self._points = []
        self._line_points = []
        self._control_points.select(None)
        self._curves = [pg.PlotCurveItem(pen=LINE_PEN) for _ in self._lines]
        for i, curve in enumerate(self._curves):
            curve.sigClicked.connect(lambda *_, i=i: self._on_line_clicked(i))
        self._end_curves = [pg.PlotCurveItem(pen=END_PEN) for _ in range(4)]
        for curve in self._curves + self._end_curves:
            self.addItem(curve)
        self._update()

    def _update(self):
        axes = {Waterline: "Z", Vertical: "Y"}
        for line, curve in zip(self._lines, self._curves):
            curve.setClickable(axes.get(type(line), self._axis) == self._axis)
        self.update_lines(range(len(self._lines)))
        self._update_points()
        self.autoRange()

    def _update_points(self):
        """Update the control points and the points of the selected line"""
        points, line_points = np.empty((2, 0, 2))
        if self._selected is not None:
            points = self._project(self._selected, self._points)
            line_points = self._project(self._selected, self._line_points)
        self._control_points.set_points(points)
        self._line_points_item.setData(pos=line_points)

    def update_lines(self, indices):
        """Update the lines with these indices and the ends of the hull after a change"""
        for index in indices:
            line, points, connect = self._lines[index], self._project(index), "finite"
            if isinstance(line, Frame):
                connect = np.append(~line.get_gaps(), False)
            elif self._axis == "X":
                # On both sides, like the frames. Waterlines cross the center line
                is_waterline = isinstance(line, Waterline)
                gap = np.full((0 if is_waterline else 1, 2), np.nan)
                points = np.concatenate((points, gap, points * [-1, 1]))
            self._curves[index].setData(*points.T, connect=connect)
        for curve, line in zip(self._end_curves, _get_end_lines(self._plan)):
            if self._axis == "X" or line is None:
                curve.setData([], [])
            else:
                curve.setData(*line[:, COLUMNS[self._axis]].T)

    def select(self, index):
        """Highlight a line or, with None, no line"""
        if index != self._selected:
            self._control_points.select(None)
        if self._selected is not None:
            self._curves[self._selected].setPen(LINE_PEN)
            self._curves[self._selected].setZValue(0)
        self._selected = index
        if index is not None:
            self._curves[index].setPen(SELECTED_PEN)
            self._curves[index].setZValue(5)

    def set_points(self, points, line_points):
        """Change the points to show of the selected line

        :param points: Control points
        :param line_points: Points to which splines are fitted
        """
        self._points = points
        self._line_points = line_points
        self._update_points()


class CurvatureView(pg.PlotWidget):
    """View of the curvature along a line

    The horizontal line is the frame, from the bottom to the top, or the waterline or
    vertical, from stern to stem, with its control points. The curve is above the line
    where the hull is round and below it where it's hollow. It's scaled to the height of
    the view."""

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

    def set_line(self, line):
        """Show a line or, with None, nothing"""
        if line is None:
            self._curve.setData([], [])
            self._control_points.set_points([])
            return
        curves, positions = get_curvature(line)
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


class CheckBox(QtWidgets.QCheckBox):
    """Check box of which the boundary is visible on a white background"""

    def __init__(self):
        super().__init__()
        self.setStyleSheet(CHECK_BOX_STYLE)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        element = QtWidgets.QStyle.SubElement.SE_CheckBoxIndicator
        box = self.style().subElementRect(element, option, self)
        painter = QtGui.QPainter(self)
        painter.setPen(CHECK_BOX_COLOR)
        painter.drawRect(box.adjusted(0, 0, -1, -1))
        painter.end()


class CurvaturePanel(QtWidgets.QWidget):
    """View of the curvature of the selected line or of all lines in the 2D view

    All lines are the frames, verticals or waterlines: those in the planes perpendicular
    to the axis of the 2D view."""

    def __init__(self):
        super().__init__()
        self.line_view = CurvatureView()
        self.surface_view = CurvatureSurface()
        self._plan = None
        self._axis = None
        self._selected = None
        self._shown = None  # Plan and axis that the camera of the 3D view looks at
        self._stack = QtWidgets.QStackedWidget()
        self._stack.addWidget(self.line_view)
        self._stack.addWidget(self.surface_view)
        self.check_box = CheckBox()
        # The 2D view keeps the focus for the arrow keys
        self.check_box.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.check_box.toggled.connect(self._on_toggled)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._stack, 0, 0)
        flags = QtCore.Qt.AlignmentFlag
        layout.addWidget(self.check_box, 0, 0, flags.AlignTop | flags.AlignLeft)
        self.set_axis(AXES[0])

    def _on_toggled(self, is_checked):
        self._stack.setCurrentIndex(int(is_checked))
        self._show_surface()

    def _show_surface(self):
        """Show the lines in the 3D view, if that's visible"""
        if not self._plan or not self.check_box.isChecked():
            return
        lines = getattr(self._plan, LINE_NAMES[self._axis])
        self.surface_view.set_lines(lines, self._selected)
        shown = self._plan, self._axis
        if lines and shown != self._shown:
            self._shown = shown
            self.surface_view.look_at_lines()

    def set_axis(self, axis):
        """Set the axis of the 2D view"""
        if axis == self._axis:
            return
        self._axis = axis
        self.check_box.setText(f"All {LINE_NAMES[axis]}")
        self._show_surface()

    def set_lines(self, plan):
        """Show another lines plan, without a selected line"""
        self._plan = plan
        self._selected = None
        self.line_view.select_point(None)
        self.line_view.set_line(None)
        self._show_surface()

    def select(self, line):
        """Show a line or, with None, no line"""
        self._selected = line
        self.line_view.set_line(line)
        if self.check_box.isChecked():
            self.surface_view.select(line)

    def update_lines(self, lines):
        """Update lines after a change"""
        if self._selected in lines:
            self.line_view.set_line(self._selected)
        if self.check_box.isChecked():
            self.surface_view.update_lines(lines)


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

    Below it is a view of the curvature of the selected line or of all lines. A panel
    can be on each of the sides of these views."""

    selection_changed = QtCore.Signal(object)  # Index of the control point or None
    step_clicked = QtCore.Signal(int)  # To the previous (-1) or next (1) line

    def __init__(self):
        super().__init__()
        self._plan = None
        self.main_view = PlanView(AXES[0])
        self._step_buttons = StepButtons(self.main_view)
        self._step_buttons.clicked.connect(self._on_step_clicked)
        self.curvature_panel = CurvaturePanel()
        self.curvature_view = self.curvature_panel.line_view
        self.main_view.selection_changed.connect(self.select_point)
        self.curvature_view.selection_changed.connect(self.select_point)
        self.splitter = Splitter(
            QtCore.Qt.Orientation.Vertical,
            [self.main_view, self.curvature_panel],
            proportions=[2, 1],
            minimum=80,
        )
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
        self.curvature_panel.set_axis(axis)
        self.main_view.setFocus()  # For the arrow keys

    def _on_step_clicked(self, step):
        self.main_view.finish_keys()
        self.step_clicked.emit(step)

    def select_point(self, index):
        """Select a control point of the selected line or, with None, no point"""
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

    def set_lines(self, plan):
        """Show another lines plan"""
        self._plan = plan
        self._step_buttons.set_selected(None, 0)
        for view in self._views:
            view.set_lines(plan)
        self.curvature_panel.set_lines(plan)

    def select(self, index, points=(), line_points=()):
        """Show the points of a line or, with None, of no line

        :param index: Index of the line in the frames, waterlines and verticals
        :param points: Control points
        :param line_points: Points to which splines are fitted
        """
        for view in self._views:
            view.select(index)
        self.curvature_view.select_point(self.main_view.selected_point)
        self.curvature_panel.select(self.main_view.selected_line)
        if index is None:
            self._step_buttons.set_selected(None, 0)
            self.main_view.set_points([], [])
            return
        # Steps are to lines of the same kind
        plan, i = self._plan, index
        for lines in (plan.frames, plan.waterlines, plan.verticals):
            if i < len(lines):
                self._step_buttons.set_selected(i, len(lines))
                break
            i -= len(lines)
        self.update_lines([], points, line_points)

    def update_lines(self, indices, points, line_points):
        """Update lines after a change

        :param indices: Indices of the lines that changed
        :param points: Control points of the selected line
        :param line_points: Points of the selected line to which splines are fitted
        """
        for view in self._views:
            view.update_lines(indices)
        self.main_view.set_points(points, line_points)
        lines = get_network_lines(self._plan)
        self.curvature_panel.update_lines([lines[i] for i in indices])


def _get_end_lines(lines):
    """Get 3D points of center line, transom, deck line and gunwale. None without it"""
    result = [None, None, None, None]
    if lines.center_line:
        xz = np.array(lines.center_line.to_line())
        result[0] = np.insert(xz, 1, lines.center_line.y, axis=1)
    if lines.transom:
        result[1] = np.array(lines.transom.xyz)
    if lines.deck_line:
        result[2] = np.array(lines.deck_line.to_line())
    if lines.gunwale:
        result[3] = np.array(lines.gunwale.to_line())
    return result
