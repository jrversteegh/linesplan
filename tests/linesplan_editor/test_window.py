import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for name in ("PySide6", "pyqtgraph", "OpenGL", "appdirs"):
    pytest.importorskip(name)

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

from linesplan import Frame, load_lines_plan
from linesplan.lines import Curve, line_distance
from linesplan.network import Network, get_network_lines
from linesplan_editor import preferences
from linesplan_editor.action_panel import SIDES, Action, StatusBox
from linesplan_editor.control import get_control_points
from linesplan_editor.hull_view import _get_segments
from linesplan_editor.window import Window

scriptdir = Path(__file__).parent


class HullView(QtWidgets.QWidget):
    """Replaces the 3D view, which needs OpenGL"""

    def set_lines(self, *_):
        pass

    def select(self, *_):
        pass

    def update_lines(self, *_):
        pass

    def update_surface(self, *_):
        pass


class TestHullView(unittest.TestCase):

    def test_gap(self):
        frame = Frame([[0, 0], [1, 1], [0, 2], [0, 3], [1, 4]], x=5)
        ends = _get_segments(frame).reshape(-1, 2, 3)
        self.assertEqual({5}, set(ends[..., 0].ravel()))
        heights = [tuple(sorted(z)) for z in ends[..., 2].tolist() if z[0] != z[1]]
        self.assertEqual([(0, 1), (1, 2), (3, 4)], sorted(set(heights)))
        self.assertEqual(6, len(heights))


class WindowTestCase(unittest.TestCase):
    """Uses a temporary preferences file"""

    def setUp(self):
        self.app = pg.mkQApp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "linesplan" / "editor.json"
        for patch in (
            mock.patch.object(
                preferences, "user_config_dir", return_value=str(self.path.parent)
            ),
            mock.patch("linesplan_editor.window.HullView", HullView),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def open_window(self):
        window = Window()
        window.show()
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        window.select(0)
        QtTest.QTest.qWait(50)
        return window


class TestPreferences(WindowTestCase):

    @staticmethod
    def get_sizes(window):
        return (
            [window.width(), window.height()],
            preferences.get_relative(window._splitter.proportions),
            preferences.get_relative(window._plan_views.splitter.proportions),
        )

    def check_sizes(self, window, expected):
        size, widths, heights = self.get_sizes(window)
        self.assertEqual(expected[0], size)
        self.assertAlmostEqual(expected[1][0], widths[0], delta=0.01)
        self.assertAlmostEqual(expected[2][0], heights[0], delta=0.01)

    def test_sizes(self):
        window = self.open_window()
        size = [window.width(), window.height()]
        self.check_sizes(window, (size, [0.5, 0.5], [0.667, 0.333]))
        window.resize(700, 650)
        QtTest.QTest.qWait(50)
        window._splitter.setSizes([400, 300])
        window._plan_views.splitter.proportions = [1, 1]
        expected = self.get_sizes(window)
        # Also when the curvature view is hidden at the end
        window._curvature_action.trigger()
        window.close()
        self.assertTrue(self.path.exists())
        for _ in range(2):
            window = self.open_window()
            self.check_sizes(window, expected)
            window.close()

    def test_maximized(self):
        window = self.open_window()
        window.resize(700, 600)
        window.showMaximized()
        QtTest.QTest.qWait(50)
        window._splitter.setSizes([500, 300])
        expected = self.get_sizes(window)
        window.close()
        window = self.open_window()
        self.assertTrue(window.isMaximized())
        self.check_sizes(window, expected)
        window.showNormal()
        QtTest.QTest.qWait(50)
        self.assertEqual([700, 600], [window.width(), window.height()])
        window.close()

    def test_right_views(self):
        def get_visible():
            views = (window._right_splitter, window._hull_view)
            return [v.isVisible() for v in (*views, window._hydrostatics_view)]

        window = self.open_window()
        window.resize(700, 600)
        hull_action = window._hull_view_action
        hydrostatics_action = window._hydrostatics_action
        self.assertEqual([True, True, False], get_visible())
        self.assertEqual([True, False], self.get_checked(window))
        hydrostatics_action.trigger()
        QtTest.QTest.qWait(50)
        self.assertEqual([True, True, True], get_visible())
        top, bottom = window._hull_view.geometry(), window._hydrostatics_view.geometry()
        self.assertLess(top.bottom(), bottom.top())
        self.assertEqual(top.width(), bottom.width())
        window._splitter.setSizes([400, 300])
        window._right_splitter.setSizes([300, 250])
        widths, heights = window._splitter.sizes(), window._right_splitter.sizes()
        hull_action.trigger()
        self.assertEqual([True, False, True], get_visible())
        hydrostatics_action.trigger()
        QtTest.QTest.qWait(50)
        self.assertEqual([False, False, False], get_visible())
        self.assertEqual(window.width(), window._plan_views.width())
        window.close()
        # The views have the same sizes when they are visible again
        window = self.open_window()
        self.assertEqual([False, False, False], get_visible())
        self.assertEqual([False, False], self.get_checked(window))
        window._hydrostatics_action.trigger()
        window._hull_view_action.trigger()
        QtTest.QTest.qWait(50)
        self.assertEqual([True, True, True], get_visible())
        for expected, splitter in (
            (widths, window._splitter),
            (heights, window._right_splitter),
        ):
            self.assertAlmostEqual(expected[0], splitter.sizes()[0], delta=2)
        window.close()

    def test_curvature_view(self):
        window = self.open_window()
        views = window._plan_views
        action = window._curvature_action
        for is_visible in (True, False, True, False):
            self.assertEqual(is_visible, action.isChecked())
            # It doesn't matter whether a line is selected
            for index in (None, 3):
                window.select(index)
                self.assertEqual(is_visible, views.curvature_view.isVisible())
            action.trigger()
        action.trigger()
        window.close()
        window = self.open_window()
        self.assertFalse(window._curvature_action.isChecked())
        self.assertFalse(window._plan_views.curvature_view.isVisible())
        window.close()

    @staticmethod
    def get_checked(window):
        actions = (window._hull_view_action, window._hydrostatics_action)
        return [action.isChecked() for action in actions]

    def test_invalid(self):
        self.path.parent.mkdir()
        sizes = {"window_size": [700, 600], "view_widths": [1, 0]}
        for text, expected in (
            ("", {}),
            ("[1, 2]", {}),
            (json.dumps({"window_size": ["a", 1], "is_maximized": 3}), {}),
            (json.dumps({"action_panel_side": "middle"}), {}),
            (json.dumps({"action_panel_side": []}), {}),
            (json.dumps(sizes), {"window_size": [700, 600]}),
        ):
            with self.subTest(text=text):
                self.path.write_text(text)
                self.assertEqual(
                    {**preferences.DEFAULTS, **expected}, preferences.load_preferences()
                )

    def test_not_writable(self):
        self.path.parent.write_text("File instead of a directory")
        self.open_window().close()


class TestActionPanel(WindowTestCase):

    def setUp(self):
        super().setUp()
        self.runs = []

        def create_actions(window):
            def is_point_selected():
                return window._plan_views.main_view.selected_point is not None

            return [
                Action(
                    "Frame",
                    "Description",
                    run=lambda: self.runs.append("frame"),
                    is_available=lambda: window._selected is not None,
                    is_enabled=lambda: window._selected > 0,
                ),
                Action(
                    "Control point",
                    "Other description",
                    run=lambda: self.runs.append(window._undo_stack.count()),
                    is_available=is_point_selected,
                ),
            ]

        patch = mock.patch.object(Window, "_create_actions", create_actions)
        patch.start()
        self.addCleanup(patch.stop)

    @staticmethod
    def get_buttons(window):
        """Get visible buttons by text in the order of their positions"""
        panel = window._action_panel
        buttons = [
            button
            for action in panel.actions()
            if isinstance(
                button := panel.widgetForAction(action), QtWidgets.QToolButton
            )
            and button.isVisible()
        ]
        buttons.sort(key=lambda button: (button.y(), button.x()))
        return {button.text(): button for button in buttons}

    def get_enabled(self, window):
        QtTest.QTest.qWait(20)
        buttons = self.get_buttons(window)
        return {text: button.isEnabled() for text, button in buttons.items()}

    def click(self, window, text):
        button = self.get_buttons(window)[text]
        QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)

    def test_available(self):
        window = self.open_window()
        main_view = window._plan_views.main_view
        self.assertEqual({"Frame": False}, self.get_enabled(window))
        self.assertEqual("Description", self.get_buttons(window)["Frame"].toolTip())
        self.click(window, "Frame")
        self.assertEqual([], self.runs)
        window.select(1)
        self.assertEqual({"Frame": True}, self.get_enabled(window))
        self.click(window, "Frame")
        self.assertEqual(["frame"], self.runs)
        for view in (main_view, window._plan_views.curvature_view):
            for index, expected in (
                (2, {"Frame": True, "Control point": True}),
                (None, {"Frame": True}),
            ):
                view._control_points.select(index)
                view._control_points.selection_changed.emit(index)
                self.assertEqual(expected, self.get_enabled(window))
        width = main_view.width()
        window.select(None)
        self.assertEqual({}, self.get_enabled(window))
        self.assertEqual(width, main_view.width())
        window.select(1)
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        self.assertEqual({}, self.get_enabled(window))
        window.close()

    def test_finish_keys(self):
        window = self.open_window()
        window._plan_views.select_point(3)
        QtTest.QTest.qWait(50)
        main_view = window._plan_views.main_view
        QtTest.QTest.keyPress(main_view, QtCore.Qt.Key.Key_Right)
        self.assertEqual(0, window._undo_stack.count())
        # The move ends before the action runs
        self.click(window, "Control point")
        self.assertEqual([1], self.runs)
        window._undo_stack.setClean()
        window.close()

    def test_sides(self):
        def get_side():
            panel, views = (
                QtCore.QRect(w.mapTo(window, QtCore.QPoint(0, 0)), w.size())
                for w in (window._action_panel, window._plan_views.splitter)
            )
            return [
                panel.right() < views.left(),
                panel.left() > views.right(),
                panel.bottom() < views.top(),
                panel.top() > views.bottom(),
            ]

        window = self.open_window()
        window.resize(790, 700)
        QtTest.QTest.qWait(50)
        self.assertEqual([False, True, False, False], get_side())
        for i, side in enumerate(SIDES):
            with self.subTest(side=side):
                window._side_actions[side].trigger()
                QtTest.QTest.qWait(50)
                self.assertEqual([i == j for j in range(4)], get_side())
                window._plan_views.select_point(2)
                QtTest.QTest.qWait(50)
                buttons = self.get_buttons(window)
                self.assertEqual(["Frame", "Control point"], list(buttons))
                # A column on the left and right and a row on the top and bottom
                positions = {b.x() if i < 2 else b.y() for b in buttons.values()}
                self.assertEqual(1, len(positions))
                panel = window._action_panel.rect()
                for button in buttons.values():
                    self.assertTrue(panel.contains(button.geometry()))
                window.close()
                window = self.open_window()
                self.assertTrue(window._side_actions[side].isChecked())
                self.assertEqual([i == j for j in range(4)], get_side())
        window.close()


class TestStatus(WindowTestCase):

    def setUp(self):
        super().setUp()
        self.window = Window()
        self.window.resize(1400, 800)
        self.window.show()
        self.window.open_file(scriptdir / "../data/tally_ho.json")

    def tearDown(self):
        self.window._undo_stack.setClean()
        self.window.close()

    def get_boxes(self):
        QtTest.QTest.qWait(20)
        boxes = self.window._action_panel.findChildren(StatusBox)
        return [box for box in boxes if box.isVisible()]

    def get_status(self):
        return {box.label.text(): box.box.text() for box in self.get_boxes()}

    def test_values(self):
        window = self.window
        self.assertEqual({}, self.get_status())
        window.select(3)
        points = window._point_lines[window._lines.frames[3]].points
        count = len(get_control_points(window._lines.frames[3]))
        expected = {
            "Offset": "0.9144",
            "Points": str(len(points)),
            "Control points": str(count),
        }
        self.assertEqual(expected, self.get_status())
        for box in self.get_boxes():
            self.assertTrue(box.box.isReadOnly())
        window.add("Z", 1.5, 12)
        window.add("Y", 0.25, 8)
        window.add("X", 1.0, 20)
        self.assertEqual({}, self.get_status())
        for index, offset, count in (
            (46, "1.5", "12"),
            (47, "0.25", "8"),
            (4, "1", "20"),
        ):
            window.select(index)
            line = window._get_selected_line()
            expected = [offset, count, str(len(get_control_points(line)))]
            self.assertEqual(expected, list(self.get_status().values()))
        window._delete()
        self.assertEqual({}, self.get_status())

    def test_position(self):
        """At the other end of the panel than the buttons"""
        window, panel = self.window, self.window._action_panel
        for side in SIDES:
            with self.subTest(side=side):
                window._side_actions[side].trigger()
                window.select(None)
                QtTest.QTest.qWait(50)
                size = panel.size()
                window.select(3)
                boxes = self.get_boxes()
                self.assertEqual(3, len(boxes))
                self.assertEqual(size, panel.size())
                buttons = [
                    button
                    for button in panel.findChildren(QtWidgets.QToolButton)
                    if button.isVisible()
                ]
                self.assertEqual(4, len(buttons))
                for box in boxes:
                    self.assertTrue(panel.rect().contains(box.geometry()))
                    self.assertGreaterEqual(
                        box.label.width(), box.label.sizeHint().width()
                    )
                first, last = boxes[0].geometry(), boxes[-1].geometry()
                if side in ("left", "right"):
                    self.assertLess(panel.height() - last.bottom(), 10)
                    self.assertLess(max(b.geometry().bottom() for b in buttons), 200)
                    self.assertGreater(first.top(), 200)
                else:
                    self.assertLess(panel.width() - last.right(), 10)
                    edge = max(b.geometry().right() for b in buttons)
                    self.assertGreater(first.left(), edge)


class TestActions(WindowTestCase):

    def setUp(self):
        super().setUp()
        self.window = Window()
        self.window.show()
        self.window.open_file(scriptdir / "../data/tally_ho.json")
        self.window.select(20)
        QtTest.QTest.qWait(50)
        self.actions = {a.text(): a for a in self.window._action_panel.actions()}

    def tearDown(self):
        self.window._undo_stack.setClean()
        self.window.close()

    def move(self, index=5):
        window = self.window
        window._on_drag_started()
        line = window._get_selected_line()
        y, z = get_control_points(line)[index]
        if isinstance(line, Frame):
            window._on_point_dragged(index, y + 0.1, z)
        else:
            window._on_point_dragged(index, y, z + 0.1)
        window._on_drag_finished()

    def get_state(self):
        frame = self.window._lines.frames[20]
        dots = self.window._plan_views.main_view._line_points_item.data
        dots = list(zip(dots["x"].tolist(), dots["y"].tolist()))
        # Frame 20 is on the left
        points = self.window._point_lines[frame].points
        self.assertEqual(dots, [(-y, z) for y, z in points])
        return get_control_points(frame), dots, self.is_enabled()

    def get_visible(self):
        items = self.actions.items()
        return [name for name, action in items if name and action.isVisible()]

    def is_enabled(self):
        enabled = {self.actions[name].isEnabled() for name in ("Spline", "Adjust")}
        self.assertEqual(1, len(enabled))
        return enabled.pop()

    def test_availability(self):
        expected = ["Spline", "Adjust", "Redist", "Delete"]
        self.assertEqual(expected, self.get_visible())
        self.assertFalse(self.is_enabled())
        self.move()
        self.assertTrue(self.is_enabled())
        # Only for the frame that was changed
        self.window.select(21)
        self.assertFalse(self.is_enabled())
        self.window.select(20)
        self.assertTrue(self.is_enabled())
        self.window.select(None)
        self.assertEqual(["Add"], self.get_visible())
        self.window.open_file(scriptdir / "../data/tally_ho.json")
        self.window.select(20)
        self.assertFalse(self.is_enabled())

    def test_spline(self):
        states = [self.get_state()]
        self.move()
        states.append(self.get_state())
        self.actions["Spline"].trigger()
        # The same as before the move
        self.assertEqual(states[0], self.get_state())
        self.check_undo([*states, states[0]])

    def test_adjust(self):
        frame = self.window._lines.frames[20]
        lines = [frame.yz]
        states = [self.get_state()]
        self.move()
        states.append(self.get_state())
        lines.append(frame.yz)
        self.actions["Adjust"].trigger()
        states.append(self.get_state())
        self.assertEqual(states[1][0], states[2][0])
        self.assertNotEqual(states[1][1], states[2][1])
        self.assertTrue(self.is_enabled())
        self.actions["Spline"].trigger()
        states.append(self.get_state())
        self.assertEqual(states[2][1], states[3][1])
        self.assertFalse(self.is_enabled())
        # The shape is that after the move instead of that from the start
        change = line_distance(*lines)
        self.assertLess(line_distance(lines[1], frame.yz), 0.1 * change)
        self.check_undo(states)

    def test_redist(self):
        redist, spline, adjust = (
            self.actions[n] for n in ("Redist", "Spline", "Adjust")
        )
        frame = self.window._lines.frames[20]
        point_line = self.window._point_lines[frame]
        line, chines = frame.yz, point_line.chines
        states = [self.get_state()]
        self.assertTrue(redist.isEnabled())
        redist.trigger()
        states.append(self.get_state())
        self.assertEqual(line, frame.yz)
        self.assertNotEqual(states[0][1], states[1][1])
        self.assertEqual(len(states[0][1]), len(states[1][1]))
        self.assertNotEqual(chines, point_line.chines)
        # The points changed since the splines were fitted, but are on these
        self.assertTrue(self.is_enabled())
        self.assertTrue(redist.isEnabled())
        self.move()
        states.append(self.get_state())
        self.assertFalse(redist.isEnabled())
        adjust.trigger()
        states.append(self.get_state())
        self.assertTrue(redist.isEnabled())
        self.move()
        states.append(self.get_state())
        self.assertFalse(redist.isEnabled())
        spline.trigger()
        states.append(self.get_state())
        self.assertTrue(redist.isEnabled())
        self.window._undo_stack.undo()
        self.assertFalse(redist.isEnabled())
        self.window._undo_stack.redo()
        self.assertTrue(redist.isEnabled())
        self.check_undo(states)
        self.window._undo_stack.setIndex(0)
        self.assertEqual(chines, point_line.chines)

    def test_redist_during_keys(self):
        """Not when a control point moved just now"""
        window = self.window
        main_view = window._plan_views.main_view
        window._plan_views.select_point(5)
        QtTest.QTest.keyPress(main_view, QtCore.Qt.Key.Key_Right)
        points = window._point_lines[window._lines.frames[20]].points
        self.actions["Redist"].trigger()
        self.assertEqual(1, window._undo_stack.count())
        self.assertEqual(points, window._point_lines[window._lines.frames[20]].points)
        self.assertFalse(self.actions["Redist"].isEnabled())

    def test_curves(self):
        """The same actions for a waterline and a vertical"""
        window, stack = self.window, self.window._undo_stack
        window.add("Z", 1.0, 40)
        window.add("Y", 0.5, 40)
        lines = window._lines
        for index, line in ((45, lines.waterlines[0]), (46, lines.verticals[0])):
            with self.subTest(index=index):
                window.select(index)
                expected = ["Spline", "Adjust", "Redist", "Delete"]
                self.assertEqual(expected, self.get_visible())
                self.assertFalse(self.is_enabled())
                point_line = window._point_lines[line]
                points, shape = point_line.points, line.points
                self.actions["Redist"].trigger()
                self.assertEqual(40, len(point_line.points))
                self.assertNotEqual(points, point_line.points)
                self.assertEqual(shape, line.points)
                self.assertTrue(self.is_enabled())
                window.select(None)
                stack.undo()
                self.assertEqual(index, window._selected)
                self.assertEqual(points, point_line.points)
                self.move()
                self.assertFalse(self.actions["Redist"].isEnabled())
                moved = line.points
                change = line_distance(shape, moved)
                self.assertGreater(change, 0.03)
                self.actions["Adjust"].trigger()
                self.assertEqual(moved, line.points)
                self.assertTrue(self.actions["Redist"].isEnabled())
                stack.undo()
                self.actions["Spline"].trigger()
                self.assertLess(line_distance(shape, line.points), 0.5 * change)
                self.assertLess(Network(lines).get_gap(), 1e-3)

    def check_undo(self, states):
        stack = self.window._undo_stack
        self.assertEqual(len(states) - 1, stack.count())
        for state in states[-2::-1]:
            stack.undo()
            self.assertEqual(state, self.get_state())
        for state in states[1:]:
            # Also selects the frame again
            self.window.select(None)
            stack.redo()
            self.assertEqual(state, self.get_state())


class TestSave(WindowTestCase):
    """A file has the points that the editor shows"""

    def setUp(self):
        super().setUp()
        self.window = Window()
        self.window._show_error = self.fail
        self.filename = self.path.parent.parent / "saved.json"
        self.original = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.original.save(self.filename)
        self.window.open_file(self.filename)

    def tearDown(self):
        self.window._undo_stack.setClean()
        self.window.close()

    def get_points(self):
        """Get the points that are shown and the control points of each line"""
        window, result = self.window, []
        for i, line in enumerate(get_network_lines(window._lines)):
            window.select(i)
            points = window._plan_views.main_view._line_points
            result.append((np.array(points).tolist(), get_control_points(line)))
        window.select(20)
        return result

    def reopen(self):
        """Save and open again"""
        expected = self.get_points()
        shown = [frame.yz for frame in self.window._lines.frames]
        self.window.save()
        self.assertEqual(shown, [frame.yz for frame in self.window._lines.frames])
        self.window.open_file(self.filename)
        self.assertEqual(expected, self.get_points())
        return load_lines_plan(self.filename)

    def test_measured_points(self):
        for _ in range(2):
            saved = self.reopen()
            for f1, f2 in zip(self.original.frames, saved.frames, strict=True):
                self.assertEqual((f1.yz, f1.chines), (f2.yz, f2.chines))
                self.assertEqual(3, len(f2.splines))
            self.assertEqual(set(), self.window._changed)

    def test_changed_line(self):
        window = self.window
        window.add("Z", 1.5, 40)
        window.select(20)
        window._on_drag_started()
        window._on_point_dragged(5, 1.0, 1.0)
        window._on_drag_finished()
        saved = self.reopen()
        self.assertEqual(40, len(saved.waterlines[0]))
        frame = window._lines.frames[20]
        self.assertIn(frame, window._changed)
        self.assertIn(frame, window._unsynchronized)
        self.assertNotEqual(frame.yz, saved.frames[20].yz)
        # The points can still move to the splines
        window._adjust_points()
        saved = self.reopen()
        self.assertEqual(len(self.original.frames[20]), len(saved.frames[20]))
        self.assertNotEqual(self.original.frames[20].yz, saved.frames[20].yz)
        self.assertNotIn(window._lines.frames[20], window._changed)

    def test_other_sections(self):
        """Splines that don't belong to the points are replaced"""
        self.window.save()
        lines = load_lines_plan(self.filename)
        frame = lines.frames[20]
        frame.chines = frame.chines[:1]
        lines.save(self.filename)
        self.window.open_file(self.filename)
        frame = self.window._lines.frames[20]
        self.assertEqual(2, len(frame.splines))
        self.assertEqual(frame.yz[-1], lines.frames[20].yz[-1])


class TestAdd(WindowTestCase):

    def setUp(self):
        super().setUp()
        self.window = Window()
        self.window.show()
        self.errors = []
        self.window._show_error = self.errors.append

    def tearDown(self):
        self.window._undo_stack.setClean()
        self.window.close()

    def get_counts(self):
        lines = self.window._lines
        lists = (lines.frames, lines.waterlines, lines.verticals)
        for line in lines.frames + lines.waterlines + lines.verticals:
            self.assertIn(line, self.window._point_lines)
        return [len(items) for items in lists]

    def get_add_action(self):
        actions = self.window._action_panel.actions()
        return next(action for action in actions if action.text() == "Add")

    def test_new(self):
        window = self.window
        self.assertTrue(self.get_add_action().isEnabled())
        self.assertFalse(window._save_action.isEnabled())
        for i, (axis, offset) in enumerate(
            (("X", 4), ("X", 0), ("Z", 0.5), ("Y", 0.5), ("X", 2))
        ):
            window._plan_views.tiles["XYZ".index(axis)].click()
            window.add(axis, offset, 5)
            self.assertEqual(i + 1, sum(self.get_counts()))
        self.assertEqual([3, 1, 1], self.get_counts())
        self.assertEqual([0, 2, 4], [frame.x for frame in window._lines.frames])
        self.assertIsNotNone(window._skin)
        self.assertTrue(window.isWindowModified())
        window.select(1)
        self.assertFalse(self.get_add_action().isVisible())
        self.assertEqual(5, len(window._plan_views.main_view._line_points))
        window.select(None)
        self.assertTrue(self.get_add_action().isVisible())
        # Saves to a new file
        filename = self.path.parent.parent / "new.json"
        with mock.patch.object(
            QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(filename), "")
        ):
            window.save()
        window.open_file(filename)
        self.assertEqual([3, 1, 1], self.get_counts())
        self.assertEqual([], self.errors)

    def test_undo(self):
        window = self.window
        window.open_file(scriptdir / "../data/tally_ho.json")
        points = window._lines.center_line.points[:]
        window.add("X", 1.0, 20)
        window.add("Z", 1.5, 10)
        self.assertEqual([46, 1, 0], self.get_counts())
        self.assertEqual(len(points) + 2, len(window._lines.center_line))
        # An edit of a frame after the new one
        window.select(20)
        window._on_drag_started()
        window._on_point_dragged(5, 1.0, 1.0)
        window._on_drag_finished()
        frame = window._lines.frames[20]
        line = frame.yz
        while window._undo_stack.canUndo():
            window._undo_stack.undo()
        self.assertEqual([45, 0, 0], self.get_counts())
        self.assertEqual(points, window._lines.center_line.points)
        self.assertNotEqual(line, frame.yz)
        while window._undo_stack.canRedo():
            window._undo_stack.redo()
        self.assertEqual([46, 1, 0], self.get_counts())
        self.assertIs(frame, window._lines.frames[20])
        self.assertEqual(line, frame.yz)

    def test_select_curves(self):
        window = self.window
        window.resize(790, 790)
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        for axis, offset in (("Z", 0.4), ("Z", 0.8), ("Y", 0.2), ("Y", 0.9)):
            window.add(axis, offset, 10)
        plan_views = window._plan_views
        view = plan_views.main_view
        buttons = plan_views._step_buttons

        def click(x, y):
            QtTest.QTest.qWait(50)
            point = view.getViewBox().mapViewToScene(QtCore.QPointF(x, y))
            pixel = view.mapFromScene(point)
            left = QtCore.Qt.MouseButton.LeftButton
            QtTest.QTest.mouseClick(view.viewport(), left, pos=pixel)

        lines = window._lines
        for axis, curve, index, steps in (
            ("Z", lines.waterlines[0], 21, (False, True)),
            ("Z", lines.waterlines[1], 22, (True, False)),
            ("Y", lines.verticals[0], 23, (False, True)),
        ):
            with self.subTest(index=index):
                plan_views.tiles["XYZ".index(axis)].click()
                # Between two frames and away from the control points
                xs = [
                    (f1.x + f2.x) / 2 for f1, f2 in zip(lines.frames, lines.frames[1:])
                ]
                points = np.array(get_control_points(curve))
                x = max(xs[4:-4], key=lambda x: np.abs(points[:, 0] - x).min())
                y = np.interp(x, *np.transpose(curve.to_line()))
                click(x, y)
                self.assertEqual(index, window._selected)
                self.assertEqual(index, view._selected)
                enabled = (buttons.previous.isEnabled(), buttons.next.isEnabled())
                self.assertEqual(steps, enabled)
                self.assertTrue(buttons.next.isVisible())
                click(x, y)
                self.assertIsNone(window._selected)
                self.assertFalse(buttons.next.isVisible())
        window.select(23)
        buttons.next.click()
        self.assertEqual(24, window._selected)
        self.assertFalse(buttons.next.isEnabled())

    def test_delete(self):
        window = self.window
        window.open_file(scriptdir / "../data/tally_ho.json")
        window.add("Z", 1.5, 10)
        window.add("Y", 0.5, 10)
        lines = window._lines
        frame, points = lines.frames[20], lines.center_line.points[:]
        actions = {a.text(): a for a in window._action_panel.actions()}
        self.assertFalse(actions["Delete"].isVisible())
        for index, expected in (
            (20, [44, 1, 1]),
            (45, [44, 1, 0]),
            (44, [44, 0, 0]),
        ):
            window.select(index)
            self.assertTrue(actions["Delete"].isVisible())
            self.assertFalse(actions["Add"].isVisible())
            actions["Delete"].trigger()
            self.assertEqual(expected, self.get_counts())
            self.assertFalse(actions["Delete"].isVisible())
            self.assertTrue(actions["Add"].isVisible())
        self.assertNotIn(frame, lines.frames)
        self.assertEqual(len(points) - 2, len(lines.center_line))
        self.assertIsNotNone(window._skin)
        for _ in range(3):
            window._undo_stack.undo()
        self.assertEqual([45, 1, 1], self.get_counts())
        self.assertIs(frame, lines.frames[20])
        self.assertEqual(points, lines.center_line.points)

    def test_delete_all(self):
        window = self.window
        window.add("X", 1, 5)
        window.add("Z", 1, 5)
        window.select(0)
        window._delete()
        window.select(0)
        window._delete()
        self.assertEqual([0, 0, 0], self.get_counts())
        self.assertFalse(window._save_action.isEnabled())
        window._undo_stack.undo()
        self.assertEqual([0, 1, 0], self.get_counts())

    def drag(self, index, change, steps=3):
        """Drag the control point in the middle of the selected line"""
        window = self.window
        window.select(index)
        points = get_control_points(window._get_selected_line())
        point = np.array(points[len(points) // 2])
        window._on_drag_started()
        for i in range(1, steps + 1):
            position = (point + np.array(change) * i / steps).tolist()
            window._on_point_dragged(len(points) // 2, *position)
        window._on_drag_finished()

    def get_shapes(self):
        window = self.window
        lines = window._lines
        return [
            (line.to_line() if isinstance(line, Curve) else line.yz)
            for line in lines.frames + lines.waterlines + lines.verticals
        ]

    def test_edit_curves(self):
        """The other lines follow a change of a line"""
        window, stack = self.window, self.window._undo_stack
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        for axis, offset in (("Z", 0.4), ("Z", 0.8), ("Y", 0.4)):
            window.add(axis, offset, 20)
        self.assertLess(Network(window._lines).get_gap(), 5e-4)
        for index, change in ((21, (0, 0.1)), (23, (0, -0.1)), (10, (0.1, 0))):
            with self.subTest(index=index):
                count, before = stack.count(), self.get_shapes()
                unsynchronized = set(window._unsynchronized)
                points = {k: v.points for k, v in window._point_lines.items()}
                self.drag(index, change)
                after = self.get_shapes()
                self.assertEqual(count + 1, stack.count())
                self.assertLess(Network(window._lines).get_gap(), 1e-3)
                line = window._get_selected_line()
                kinds = window._lines.frames, window._lines.waterlines
                moved = [line_distance(b, a) for b, a in zip(before, after)]
                self.assertGreater(moved[index], 0.03)
                self.assertGreater(max(moved[:index] + moved[index + 1 :]), 0.02)
                # The points move with the lines, except for the one that was edited
                self.assertEqual(points[line], window._point_lines[line].points)
                largest = int(
                    np.argmax([m * (i != index) for i, m in enumerate(moved)])
                )
                other = [*kinds[0], *kinds[1], *window._lines.verticals][largest]
                self.assertNotEqual(points[other], window._point_lines[other].points)
                self.assertEqual(unsynchronized | {line}, window._unsynchronized)
                stack.undo()
                self.assertEqual(before, self.get_shapes())
                self.assertEqual(index, window._selected)
                for key, value in points.items():
                    self.assertEqual(value, window._point_lines[key].points)
                stack.redo()
                self.assertEqual(after, self.get_shapes())
                # The path doesn't matter
                stack.undo()
                self.drag(index, change, steps=1)
                for shape, other_shape in zip(after, self.get_shapes()):
                    np.testing.assert_allclose(shape, other_shape, atol=1e-9)
        # Back to where it started
        window._on_drag_started()
        before = self.get_shapes()
        points = get_control_points(window._get_selected_line())
        window._on_point_dragged(4, points[4][0] + 0.1, points[4][1])
        window._on_point_dragged(4, *points[4])
        window._on_drag_finished()
        self.assertEqual(before, self.get_shapes())
        filename = self.path.parent.parent / "curves.json"
        window._save(filename)
        window.open_file(filename)
        self.assertEqual(before, self.get_shapes())

    def test_surface(self):
        """The surface follows a waterline, also when no frame changes"""
        window = self.window
        for x in (0, 10):
            window.add("X", x, 10)
        window.add("Z", 0.5, 10)
        waterline = window._lines.waterlines[0]
        window.select(2)
        with mock.patch.object(window._hull_view, "update_surface") as update:
            self.drag(2, (0, 0.4))
            self.assertEqual(4, update.call_count)
            for call in update.call_args_list:
                self.assertTrue(call.args[0])
        y = float(np.interp(5, *np.transpose(waterline.points)))
        self.assertGreater(y, 0.6)
        surface = window._skin.get_waterline(0.5)
        self.assertAlmostEqual(
            y, float(np.interp(5, *np.transpose(surface.points))), delta=5e-3
        )

    def test_new_frame_follows_waterline(self):
        """A new frame gets the shape that waterlines have between the other frames"""
        window = self.window
        for x in (0, 10):
            window.add("X", x, 10)
        for z in (0.3, 0.6):
            window.add("Z", z, 10)
        self.drag(3, (0, 0.5))
        waterline = window._lines.waterlines[1]
        y = float(np.interp(5, *np.transpose(waterline.points)))
        self.assertGreater(y, 0.7)
        window.add("X", 5, 10)
        frame = window._lines.frames[1]
        self.assertAlmostEqual(
            y, float(np.interp(0.6, *np.transpose(frame.yz)[::-1])), delta=0.01
        )

    def test_impossible(self):
        window = self.window
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        for axis, offset in (("X", 0.0), ("Y", 5), ("Z", 9)):
            window.add(axis, offset, 10)
            self.assertEqual(1, len(self.errors))
            self.errors.clear()
        self.assertEqual([21, 0, 0], self.get_counts())
        self.assertEqual(0, window._undo_stack.count())

    def test_dialog(self):
        window = self.window
        for i, (axis, title) in enumerate(
            (("X", "Add frame"), ("Y", "Add vertical"), ("Z", "Add waterline"))
        ):
            window._plan_views.tiles[i].click()
            for is_accepted in (False, True):

                def answer():
                    dialog = QtWidgets.QApplication.activeModalWidget()
                    self.assertEqual(title, dialog.windowTitle())
                    dialog.offset_box.setValue(0.7)
                    dialog.count_box.setValue(4)
                    dialog.accept() if is_accepted else dialog.reject()

                with mock.patch.object(window, "add") as add:
                    QtCore.QTimer.singleShot(50, answer)
                    self.get_add_action().trigger()
                if is_accepted:
                    add.assert_called_once_with(axis, 0.7, 4)
                else:
                    add.assert_not_called()


if __name__ == "__main__":
    unittest.main()
