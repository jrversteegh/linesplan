"""Main window of the editor"""

import copy
from pathlib import Path

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from linesplan import Skin, load_lines_plan, save_lines_plan

from .action_panel import SIDES, Action, ActionPanel
from .control import (
    adjust_points,
    fit_splines,
    get_control_points,
    get_point_frame,
    move_control_point,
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


class EditCommand(QtGui.QUndoCommand):
    """Change of a frame that can be undone"""

    def __init__(self, window, index, before, after):
        super().__init__()
        self._window = window
        self._index = index
        self._before = before
        self._after = after

    def undo(self):
        self._window.set_state(self._index, self._before)

    def redo(self):
        self._window.set_state(self._index, self._after)


class Window(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self._lines = None
        self._filename = None
        self._is_fitted = False
        self._point_frames = []
        # Indices of frames that were changed since their splines were fitted
        self._changed = set()
        self._skin = None
        self._selected = None
        self._before = None

        self._plan_views = PlanViews()
        self._plan_views.step_clicked.connect(self._on_step_clicked)
        self._action_panel = ActionPanel(self._create_actions())
        self._action_panel.started.connect(self._plan_views.main_view.finish_keys)
        self._plan_views.selection_changed.connect(self._action_panel.refresh)
        main_view = self._plan_views.main_view
        main_view.frame_clicked.connect(self._on_frame_clicked)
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

    def _create_actions(self):
        """Create the actions of the panel in the order in which they are shown"""

        def is_available():
            return self._selected is not None

        def is_enabled():
            return self._selected in self._changed

        return [
            Action(
                "Spline",
                "Fit the splines to the points again",
                self._fit_splines,
                is_available,
                is_enabled,
            ),
            Action(
                "Adjust",
                "Move the points to the spline",
                self._adjust_points,
                is_available,
                is_enabled,
            ),
        ]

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
        self._update_right_views()
        self._set_panel_side(preferences["action_panel_side"])

    def _update_right_views(self):
        """Show the views on the right that are checked in the menu"""
        is_any_visible = False
        for view, action in (
            (self._hull_view, self._hull_view_action),
            (self._hydrostatics_view, self._hydrostatics_action),
        ):
            self._right_splitter.set_view_visible(view, action.isChecked())
            is_any_visible |= action.isChecked()
        self._splitter.set_view_visible(self._right_splitter, is_any_visible)

    def _save_preferences(self):
        size = self.normalGeometry().size() if self.isMaximized() else self.size()
        save_preferences(
            {
                "window_size": [size.width(), size.height()],
                "is_maximized": self.isMaximized(),
                "is_3d_view_visible": self._hull_view_action.isChecked(),
                "is_hydrostatics_visible": self._hydrostatics_action.isChecked(),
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
        for action in (self._hull_view_action, self._hydrostatics_action):
            action.setCheckable(True)
            action.triggered.connect(self._update_right_views)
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
        has_file = self._filename is not None
        self._save_action.setEnabled(has_file)
        self._save_as_action.setEnabled(has_file)
        name = f"{self._filename.name}[*] - " if has_file else ""
        self.setWindowTitle(f"{name}Linesplan editor")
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
        """Open a lines plan. Fits splines to frames that don't have any"""
        try:
            lines = load_lines_plan(filename)
            if not lines.frames:
                raise ValueError("File has no frames")
            to_fit = [frame for frame in lines.frames if not frame.splines]
            point_frames = [get_point_frame(frame) for frame in lines.frames]
            if len(to_fit) == len(lines.frames):
                lines.fit_splines()
            else:
                for frame in to_fit:
                    frame.fit_splines()
        except (OSError, ValueError, KeyError, TypeError) as e:
            self._show_error(f"Can't open {filename}:\n{e}")
            return
        self._lines = lines
        self._filename = Path(filename)
        self._is_fitted = bool(to_fit)
        self._point_frames = point_frames
        self._changed = set()
        self._selected = None
        self._undo_stack.clear()
        try:
            self._skin = Skin(lines)
        except ValueError:
            self._skin = None  # Only show the frames
        self._plan_views.set_lines(lines)
        self._hull_view.set_frames(lines.frames, self._get_patches())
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
        """Save to the current file"""
        if self._is_fitted and not self._confirm(
            "This file contains measured points. Saving replaces these by points on "
            "the splines. Replace them?"
        ):
            return
        self._save(self._filename)

    def save_as(self):
        """Save to another file"""
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save lines plan", str(self._filename), FILE_FILTER
        )
        if filename:
            self._save(Path(filename))

    def _save(self, filename):
        try:
            save_lines_plan(self._lines, filename)
        except OSError as e:
            self._show_error(f"Can't save {filename}:\n{e}")
            return
        self._filename = filename
        self._is_fitted = False
        self._undo_stack.setClean()
        self._update_title()

    def _on_frame_clicked(self, index):
        self.select(None if index == self._selected else index)

    def _on_step_clicked(self, step):
        self.select(self._selected + step)

    def select(self, index):
        """Select the frame to edit or, with None, no frame"""
        self._selected = index
        frame, points, frame_points = None, [], []
        if index is not None:
            frame = self._lines.frames[index]
            points = get_control_points(frame)
            frame_points = self._point_frames[index].yz
        self._plan_views.select(index, points, frame_points)
        self._hull_view.select(index, frame)
        self._action_panel.refresh()

    def _get_state(self):
        """Get what can be changed of the selected frame"""
        frame = self._lines.frames[self._selected]
        points = self._point_frames[self._selected].yz
        return copy.deepcopy((frame.splines, points, self._selected in self._changed))

    def set_state(self, index, state):
        """Set what can be changed of a frame"""
        frame = self._lines.frames[index]
        frame.splines, self._point_frames[index].yz, is_changed = copy.deepcopy(state)
        frame.update_from_splines()
        if is_changed:
            self._changed.add(index)
        else:
            self._changed.discard(index)
        if index != self._selected:
            self.select(index)
        self._update_views()

    def _update_views(self, row_count=ROW_COUNT):
        frame = self._lines.frames[self._selected]
        self._plan_views.update_selected(get_control_points(frame))
        self._plan_views.main_view.set_frame_points(
            self._point_frames[self._selected].yz
        )
        self._hull_view.update_frame(self._selected, frame)
        self._hull_view.update_surface(self._get_patches(row_count))
        self._action_panel.refresh()

    def _on_drag_started(self):
        self._before = self._get_state()

    def _on_point_dragged(self, index, y, z):
        move_control_point(self._lines.frames[self._selected], index, (y, z))
        self._update_views(ROW_COUNT_DRAGGING)

    def _on_drag_finished(self):
        splines, _, _ = self._before
        points = [s.points for s in self._lines.frames[self._selected].splines]
        if points != [s.points for s in splines]:
            self._changed.add(self._selected)
            self._push_edit(self._before)

    def _push_edit(self, before):
        """Make the change of the selected frame one that can be undone"""
        after = self._get_state()
        self._undo_stack.push(EditCommand(self, self._selected, before, after))

    def _fit_splines(self):
        """Fit the splines of the selected frame to its points again"""
        index, before = self._selected, self._get_state()
        fit_splines(self._lines.frames[index], self._point_frames[index])
        self._changed.discard(index)
        self._push_edit(before)

    def _adjust_points(self):
        """Move the points of the selected frame to its splines"""
        index, before = self._selected, self._get_state()
        adjust_points(self._lines.frames[index], self._point_frames[index])
        self._changed.add(index)
        self._push_edit(before)
