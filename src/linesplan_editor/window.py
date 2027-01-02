"""Main window of the editor"""

import copy
from functools import partial
from pathlib import Path

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from linesplan import BSpline, Frame, Lines, Skin, load_lines_plan, save_lines_plan
from linesplan.network import PLANES, Network, get_network_lines

from .action_panel import SIDES, Action, ActionPanel, Status
from .add_dialog import AddDialog
from .control import (
    adjust_points,
    are_splines_fitted,
    fit_splines,
    get_control_points,
    get_point_line,
    has_same_sections,
    move_control_point,
    move_points,
    redistribute_points,
    set_points,
)
from .creation import (
    create_frame,
    create_vertical,
    create_waterline,
    get_minimum_count,
    get_skin,
)
from .hull_view import HullView
from .plan_view import PlanViews
from .preferences import get_relative, load_preferences, save_preferences
from .splitter import Splitter

FILE_FILTER = "Lines plan (*.json)"

# Rows of triangles in the length of the hull. While dragging a point, there are fewer, so
# the surface can follow the mouse
ROW_COUNT = 200
ROW_COUNT_DRAGGING = 80
# Corrections of the other lines. While dragging, a small gap may remain
ITERATIONS_DRAGGING = 2


class EditCommand(QtGui.QUndoCommand):
    """Change that can be undone"""

    def __init__(self, set_state, before, after):
        """Create command

        :param set_state: Function that gets the state to change to
        """
        super().__init__()
        self._set_state = set_state
        self._before = before
        self._after = after

    def undo(self):
        self._set_state(self._before)

    def redo(self):
        self._set_state(self._after)


class Window(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self._lines = Lines()
        self._filename = None
        self._point_lines = {}  # Points that define the shape of each line
        # Lines that were changed since their splines were fitted
        self._changed = set()
        # Lines with splines that were changed since their points were on these
        self._unsynchronized = set()
        self._skin = None
        self._selected = None  # Index in the frames, waterlines and verticals
        self._moved = []  # Lines that moved with the one that is dragged
        self._before = None

        self._plan_views = PlanViews()
        self._plan_views.step_clicked.connect(self._on_step_clicked)
        self._action_panel = ActionPanel(
            self._create_actions(), self._create_statuses()
        )
        self._action_panel.started.connect(self._plan_views.main_view.finish_keys)
        self._plan_views.selection_changed.connect(self._action_panel.refresh)
        main_view = self._plan_views.main_view
        main_view.line_clicked.connect(self._on_line_clicked)
        main_view.drag_started.connect(self._on_drag_started)
        main_view.point_dragged.connect(self._on_point_dragged)
        main_view.drag_finished.connect(self._on_drag_finished)
        self._hull_view = HullView()
        self._hydrostatics_view = QtWidgets.QFrame()
        self._hydrostatics_view.setStyleSheet("background: white")
        self._right_splitter = Splitter(
            QtCore.Qt.Orientation.Vertical,
            [self._hull_view, self._hydrostatics_view],
            proportions=[2, 1],
            minimum=80,
        )
        self._splitter = Splitter(
            QtCore.Qt.Orientation.Horizontal,
            [self._plan_views, self._right_splitter],
            proportions=[1, 1],
            minimum=200,
        )
        self.setCentralWidget(self._splitter)

        self._undo_stack = QtGui.QUndoStack(self)
        self._undo_stack.cleanChanged.connect(self._update_title)
        self._create_menus()
        self._update_title()
        self._apply_preferences()
        self._show_lines()

    def _create_actions(self):
        """Create the actions of the panel in the order in which they are shown"""

        def is_selected():
            return self._selected is not None

        def is_changed():
            return self._get_selected_line() in self._changed

        def is_synchronized():
            return self._get_selected_line() not in self._unsynchronized

        return [
            Action(
                "Add",
                "Add a frame, waterline or vertical",
                self._add,
                lambda: not is_selected(),
            ),
            Action(
                "Spline",
                "Fit the splines to the points again",
                self._fit_splines,
                is_selected,
                is_changed,
            ),
            Action(
                "Adjust",
                "Move the points to the spline",
                self._adjust_points,
                is_selected,
                is_changed,
            ),
            Action(
                "Redist",
                "Redistribute the points by curvature",
                self._redistribute_points,
                is_selected,
                is_synchronized,
            ),
            Action("Delete", "Remove the selected line", self._delete, is_selected),
        ]

    def _create_statuses(self):
        """Create what the panel shows of the selected line"""

        def get_offset():
            line = self._get_selected_line()
            if not line:
                return None
            _, name, _ = PLANES[type(line)]
            return f"{getattr(line, name):.7g}"

        def get_point_count():
            line = self._get_selected_line()
            return len(self._point_lines[line]) if line else None

        def get_control_point_count():
            line = self._get_selected_line()
            return len(get_control_points(line)) if line else None

        return [
            Status("Offset", get_offset),
            Status("Points", get_point_count),
            Status("Control points", get_control_point_count),
        ]

    def _get_selected_line(self):
        """Get the selected frame, waterline or vertical or None"""
        if self._selected is None:
            return None
        return get_network_lines(self._lines)[self._selected]

    def _set_panel_side(self, side):
        self._panel_side = side
        self._side_actions[side].setChecked(True)
        self._action_panel.set_vertical(side in ("left", "right"))
        self._plan_views.set_panel(self._action_panel, side)

    def _apply_preferences(self):
        preferences = load_preferences()
        size = QtCore.QSize(*map(round, preferences["window_size"]))
        self.resize(size.boundedTo(self.screen().availableSize()))
        if preferences["is_maximized"]:
            self.setWindowState(QtCore.Qt.WindowState.WindowMaximized)
        self._splitter.proportions = preferences["view_widths"]
        self._plan_views.splitter.proportions = preferences["plan_view_heights"]
        self._right_splitter.proportions = preferences["right_view_heights"]
        self._hull_view_action.setChecked(preferences["is_3d_view_visible"])
        self._hydrostatics_action.setChecked(preferences["is_hydrostatics_visible"])
        self._curvature_action.setChecked(preferences["is_curvature_visible"])
        self._show_checked_views()
        self._set_panel_side(preferences["action_panel_side"])

    def _show_checked_views(self):
        """Show the views that are checked in the menu"""
        is_any_visible = False
        for view, action in (
            (self._hull_view, self._hull_view_action),
            (self._hydrostatics_view, self._hydrostatics_action),
        ):
            self._right_splitter.set_view_visible(view, action.isChecked())
            is_any_visible |= action.isChecked()
        self._splitter.set_view_visible(self._right_splitter, is_any_visible)
        self._plan_views.splitter.set_view_visible(
            self._plan_views.curvature_panel, self._curvature_action.isChecked()
        )

    def _save_preferences(self):
        size = self.normalGeometry().size() if self.isMaximized() else self.size()
        save_preferences(
            {
                "window_size": [size.width(), size.height()],
                "is_maximized": self.isMaximized(),
                "is_3d_view_visible": self._hull_view_action.isChecked(),
                "is_hydrostatics_visible": self._hydrostatics_action.isChecked(),
                "is_curvature_visible": self._curvature_action.isChecked(),
                "view_widths": get_relative(self._splitter.proportions),
                "plan_view_heights": get_relative(
                    self._plan_views.splitter.proportions
                ),
                "right_view_heights": get_relative(self._right_splitter.proportions),
                "action_panel_side": self._panel_side,
            }
        )

    def _create_menus(self):
        keys = QtGui.QKeySequence.StandardKey
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("&Open...", keys.Open, self._on_open)
        self._save_action = file_menu.addAction("&Save", keys.Save, self.save)
        self._save_as_action = file_menu.addAction(
            "Save &as...", keys.SaveAs, self.save_as
        )
        file_menu.addAction("&Quit", keys.Quit, self.close)
        edit_menu = self.menuBar().addMenu("&Edit")
        for action, key in (
            (self._undo_stack.createUndoAction(self, "&Undo"), keys.Undo),
            (self._undo_stack.createRedoAction(self, "&Redo"), keys.Redo),
        ):
            action.setShortcut(key)
            edit_menu.addAction(action)
        view_menu = self.menuBar().addMenu("&View")
        self._hull_view_action = view_menu.addAction("&3D View")
        self._hydrostatics_action = view_menu.addAction("&Hydrostatics")
        self._curvature_action = view_menu.addAction("&Curvature")
        for action in (
            self._hull_view_action,
            self._hydrostatics_action,
            self._curvature_action,
        ):
            action.setCheckable(True)
            action.triggered.connect(self._show_checked_views)
        side_menu = view_menu.addMenu("&Action Panel")
        side_group = QtGui.QActionGroup(self)
        self._side_actions = {}
        for side in SIDES:
            action = side_group.addAction(f"&{side.capitalize()}")
            action.setCheckable(True)
            action.triggered.connect(lambda *_, side=side: self._set_panel_side(side))
            side_menu.addAction(action)
            self._side_actions[side] = action

    def _update_title(self, *_):
        has_lines = bool(get_network_lines(self._lines))
        self._save_action.setEnabled(has_lines)
        self._save_as_action.setEnabled(has_lines)
        name = self._filename.name if self._filename else "New"
        self.setWindowTitle(f"{name}[*] - Linesplan editor")
        self.setWindowModified(not self._undo_stack.isClean())

    def _show_error(self, message):
        QtWidgets.QMessageBox.critical(self, "Linesplan editor", message)

    def _confirm(self, message):
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self, "Linesplan editor", message, buttons.Yes | buttons.No, buttons.No
        )
        return answer == buttons.Yes

    def _confirm_discard(self):
        return self._undo_stack.isClean() or self._confirm("Discard your changes?")

    def closeEvent(self, event):
        event.setAccepted(self._confirm_discard())
        if event.isAccepted():
            self._save_preferences()

    def _on_open(self):
        if not self._confirm_discard():
            return
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open lines plan", self._get_directory(), FILE_FILTER
        )
        if filename:
            self.open_file(filename)

    def _get_directory(self):
        return str(self._filename.parent) if self._filename else ""

    def open_file(self, filename):
        """Open a lines plan. Fits splines to lines that don't have any"""
        try:
            lines = load_lines_plan(filename)
            network_lines = get_network_lines(lines)
            if not network_lines:
                raise ValueError("File has no frames")
            point_lines = {line: get_point_line(line) for line in network_lines}
            for line, point_line in point_lines.items():
                if not has_same_sections(line, point_line):
                    line.splines = []
            to_fit = [line for line in network_lines if not line.splines]
            if all(frame in to_fit for frame in lines.frames):
                lines.fit_splines()
            for line in to_fit:
                if not line.splines:
                    line.fit_splines()
            changed = {
                line
                for line, point_line in point_lines.items()
                if line not in to_fit and not are_splines_fitted(line, point_line)
            }
            for line in network_lines:
                line.update_from_splines()
        except (OSError, ValueError, KeyError, TypeError) as e:
            self._show_error(f"Can't open {filename}:\n{e}")
            return
        self._lines = lines
        self._filename = Path(filename)
        self._point_lines = point_lines
        self._changed = changed
        self._unsynchronized = changed.copy()
        self._undo_stack.clear()
        self._show_lines(is_new=True)

    def _show_lines(self, is_new=False):
        """Show the lines plan after a change of the objects in it

        :param is_new: Whether it's another lines plan
        """
        lines = self._lines
        try:
            self._skin = Skin(lines)
        except ValueError:
            self._skin = None  # Only show the frames
        self._selected = None
        self._plan_views.set_lines(lines)
        self._hull_view.set_lines(lines, self._get_patches(), is_new)
        self._action_panel.refresh()
        self._update_title()

    def _get_patches(self, row_count=ROW_COUNT):
        if not self._skin:
            return []
        length = self._lines.frames[-1].x - self._lines.frames[0].x
        self._skin.row_distance = length / row_count
        try:
            return self._skin.get_patches()
        except ValueError:
            return []  # Impossible shape, for example a frame that crosses itself

    def save(self):
        """Save to the current file or else to a new one"""
        if self._filename:
            self._save(self._filename)
        else:
            self.save_as()

    def save_as(self):
        """Save to another file"""
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save lines plan", str(self._filename or ""), FILE_FILTER
        )
        if filename:
            self._save(Path(filename))

    def _save(self, filename):
        lines = copy.deepcopy(self._lines)
        for line, copied in zip(
            get_network_lines(self._lines), get_network_lines(lines), strict=True
        ):
            set_points(copied, self._point_lines[line])
        try:
            save_lines_plan(lines, filename)
        except OSError as e:
            self._show_error(f"Can't save {filename}:\n{e}")
            return
        self._filename = filename
        self._undo_stack.setClean()
        self._update_title()

    def _on_line_clicked(self, index):
        self.select(None if index == self._selected else index)

    def _on_step_clicked(self, step):
        self.select(self._selected + step)

    def select(self, index):
        """Select the line to edit or, with None, no line

        :param index: Index in the list of frames, waterlines and verticals
        """
        self._selected = index
        self._plan_views.select(index, *self._get_points())
        self._hull_view.select(index)
        self._action_panel.refresh()

    def _get_points(self):
        """Get the control points and the points of the selected line"""
        line = self._get_selected_line()
        if not line:
            return [], []
        return get_control_points(line), self._point_lines[line].points

    def _get_plan(self):
        """Get everything of the lines plan that can be changed

        The lists of points in it are never changed, but replaced.

        :return: Tuple with the objects in the lines plan, the points of the lines that
            refer to these and the state of each object
        """
        lines = self._lines
        objects = lines.frames[:], lines.waterlines[:], lines.verticals[:]
        curves = [
            (curve, curve.points[:], curve.chines[:])
            for curve in (lines.center_line, lines.deck_line)
            if curve
        ]
        states = {line: self._get_state(line) for line in get_network_lines(lines)}
        return objects, curves, states

    def _get_state(self, line):
        splines = [(s.points, s.degree, s.knots) for s in line.splines]
        point_line = self._point_lines[line]
        flags = line in self._changed, line in self._unsynchronized
        return splines, point_line.points, point_line.chines, flags

    def _push(self, before, selected=None):
        """Make a change of the lines plan one that can be undone. Updates the views

        :param before: The result of `_get_plan` before the change
        :param selected: Line to select after the change and after it's undone
        """
        after = self._get_plan()
        changed = [
            line
            for line, state in after[2].items()
            if line in before[2] and state != before[2][line]
        ]
        has_other_lines = before[0] != after[0]
        set_plan = partial(self._set_plan, selected, changed, has_other_lines)
        self._undo_stack.push(EditCommand(set_plan, before, after))

    def _set_plan(self, selected, changed, has_other_lines, plan):
        """Set everything of the lines plan that can be changed

        :param selected: Line to select or None
        :param changed: Lines that have another state
        :param has_other_lines: Whether lines were added or removed
        :param plan: Result of `_get_plan`
        """
        objects, curves, states = plan
        lines = self._lines
        lines.frames, lines.waterlines, lines.verticals = (
            items[:] for items in objects
        )
        for curve, points, chines in curves:
            curve.points, curve.chines = points[:], chines[:]
        for line in changed:
            splines, points, chines, flags = states[line]
            line.splines = [BSpline(*spline) for spline in splines]
            line.update_from_splines()
            self._point_lines[line].points = points
            self._point_lines[line].chines = chines
            for items, flag in zip((self._changed, self._unsynchronized), flags):
                if flag:
                    items.add(line)
                else:
                    items.discard(line)
        if has_other_lines:
            self._show_lines()
        else:
            self._update_views(changed)
        index = None
        if selected:
            index = get_network_lines(lines).index(selected)
        if index != self._selected:
            self.select(index)

    def _update_views(self, changed, row_count=ROW_COUNT):
        """Update the views after a change of lines"""
        lines = get_network_lines(self._lines)
        indices = [lines.index(line) for line in changed]
        self._plan_views.update_lines(indices, *self._get_points())
        self._hull_view.update_lines(indices)
        if changed:
            self._hull_view.update_surface(self._get_patches(row_count))
        self._action_panel.refresh()

    def _connect(self, fixed=()):
        """Move the other lines after a change, so lines that cross remain connected

        :param fixed: Lines that don't move
        """
        lines = get_network_lines(self._lines)
        previous = {
            line: [BSpline(s.points, s.degree, s.knots) for s in line.splines]
            for line in lines
        }
        for line in Network(self._lines).connect(fixed):
            move_points(line, self._point_lines[line], previous[line])

    def _on_drag_started(self):
        self._before = self._get_plan()
        self._moved = []

    def _on_point_dragged(self, index, *point):
        line = self._get_selected_line()
        # The other lines move from where these were at the start, so the result doesn't
        # depend on the path of the point
        _, _, states = self._before
        for other in self._moved:
            for spline, (points, *_) in zip(other.splines, states[other][0]):
                spline.points = points
        move_control_point(line, index, point)
        previous = self._moved
        self._moved = Network(self._lines).connect([line], ITERATIONS_DRAGGING)
        returned = [other for other in previous if other not in self._moved]
        for other in returned:
            other.update_from_splines()
        self._update_views([line, *self._moved, *returned], ROW_COUNT_DRAGGING)

    def _on_drag_finished(self):
        line = self._get_selected_line()
        _, _, states = self._before
        if self._get_state(line) == states[line]:
            return
        # Without the small gaps that remained while dragging
        for other in self._moved:
            for spline, (points, *_) in zip(other.splines, states[other][0]):
                spline.points = points
            other.update_from_splines()
        self._connect([line])
        self._changed.add(line)
        self._unsynchronized.add(line)
        self._push(self._before, line)

    def _fit_splines(self):
        """Fit the splines of the selected line to its points again"""
        line, before = self._get_selected_line(), self._get_plan()
        fit_splines(line, self._point_lines[line])
        self._connect([line])
        self._changed.discard(line)
        self._unsynchronized.discard(line)
        self._push(before, line)

    def _adjust_points(self):
        """Move the points of the selected line to its splines"""
        line, before = self._get_selected_line(), self._get_plan()
        adjust_points(line, self._point_lines[line])
        self._changed.add(line)
        self._unsynchronized.discard(line)
        self._push(before, line)

    def _redistribute_points(self):
        """Move the points of the selected line to where it has the most curvature"""
        line, before = self._get_selected_line(), self._get_plan()
        redistribute_points(line, self._point_lines[line])
        self._changed.add(line)
        self._push(before, line)

    def _add(self):
        """Ask for the properties of a new object in the plane of the 2D view"""
        axis = self._plan_views.main_view.axis
        dialog = AddDialog(self, axis, get_minimum_count(self._lines, axis))
        if dialog.exec():
            self.add(axis, dialog.offset, dialog.count)

    def add(self, axis, offset, count):
        """Add a frame, vertical or waterline

        :param axis: Axis perpendicular to its plane: "X", "Y" or "Z"
        :param offset: Position of the plane on the axis
        :param count: Number of points
        """
        lines, before = self._lines, self._get_plan()
        create, add = {
            "X": (create_frame, lines.add_frame),
            "Y": (create_vertical, lines.add_vertical),
            "Z": (create_waterline, lines.add_waterline),
        }[axis]
        has_hull = get_skin(lines) is not None
        try:
            line, point_line = create(lines, offset, count)
            add(line)
        except ValueError as e:
            self._show_error(f"Can't add this:\n{e}")
            return
        self._point_lines[line] = point_line
        if has_hull:
            # The new line moves first and the others just close the gaps that remain
            self._connect([other for other in before[2]])
            self._connect()
        self._push(before)

    def _delete(self):
        """Remove the selected frame, waterline or vertical"""
        line, before = self._get_selected_line(), self._get_plan()
        if isinstance(line, Frame):
            self._lines.remove_frame(line)
        else:
            for items in (self._lines.waterlines, self._lines.verticals):
                if line in items:
                    items.remove(line)
        self._push(before)
