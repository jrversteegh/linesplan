import os
import unittest

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pg = pytest.importorskip("pyqtgraph")
pytest.importorskip("OpenGL")

from pyqtgraph.Qt import QtCore, QtTest

from linesplan import BSpline, Frame, Gunwale, Lines, Vertical, Waterline
from linesplan_editor.control import get_control_points, move_control_point
from linesplan_editor.curvature import POINT_COUNT, get_curvature
from linesplan_editor.curvature_surface import get_surface
from linesplan_editor.plan_view import PlanViews

LEFT = QtCore.Qt.MouseButton.LeftButton
KEYS = QtCore.Qt.Key


class TestPlanViews(unittest.TestCase):

    def setUp(self):
        self.app = pg.mkQApp()
        self.lines = Lines()
        for x in range(4):
            frame = Frame(x=float(x))
            frame.splines = [BSpline([[0, 0], [1, 0.2], [2, 1], [2, 2], [1.9, 3]])]
            frame.update_from_splines()
            self.lines.frames.append(frame)
        self.frame = self.lines.frames[3]
        self.views = PlanViews()
        self.view = self.views.main_view
        self.views.resize(600, 700)
        self.views.show()
        self.views.set_lines(self.lines)
        self.events = []
        self.view.drag_started.connect(lambda: self.events.append("start"))
        self.view.drag_finished.connect(lambda: self.events.append("finish"))
        self.view.point_dragged.connect(self.on_dragged)
        self.select(3)
        QtTest.QTest.qWait(50)

    def tearDown(self):
        self.views.close()

    def select(self, index):
        self.frame = self.lines.frames[index]
        self.line_points = []
        self.views.select(index, get_control_points(self.frame))

    def on_dragged(self, index, y, z):
        move_control_point(self.frame, index, (y, z))
        self.views.update_lines(
            [self.lines.frames.index(self.frame)],
            get_control_points(self.frame),
            self.line_points,
        )

    def get_selected(self):
        return self.view._control_points.selected

    def check_no_curvature(self):
        """Check that the curvature view is visible, but shows nothing"""
        view = self.views.curvature_view
        self.assertTrue(view.isVisible())
        self.assertIsNone(view._control_points.selected)
        self.assertEqual(0, len(view._control_points.scatter.data))
        self.assertEqual(0, len(view._curve.getData()[0]))

    def get_pixel(self, x, y, view=None):
        view = view or self.view
        point = view.getViewBox().mapViewToScene(QtCore.QPointF(x, y))
        return view.mapFromScene(point)

    def click(self, x, y, view=None):
        view = view or self.view
        QtTest.QTest.mouseClick(view.viewport(), LEFT, pos=self.get_pixel(x, y, view))

    def drag(self, start, end):
        viewport = self.view.viewport()
        start, end = self.get_pixel(*start), self.get_pixel(*end)
        QtTest.QTest.mouseMove(viewport, start)
        QtTest.QTest.mousePress(viewport, LEFT, pos=start)
        for i in range(1, 5):
            QtTest.QTest.mouseMove(viewport, start + (end - start) * i / 4)
            QtTest.QTest.qWait(10)
        QtTest.QTest.mouseRelease(viewport, LEFT, pos=end)

    def test_click(self):
        self.click(2, 1)
        self.assertEqual(2, self.get_selected())
        sizes = self.view._control_points.scatter.data["size"]
        self.assertEqual(2, sizes.argmax())
        self.assertGreater(sizes[2], sizes[1])
        self.click(1, 0.2)
        self.assertEqual(1, self.get_selected())
        self.click(1, 0.2)
        self.assertIsNone(self.get_selected())
        self.assertEqual([], self.events)

    def test_drag(self):
        points = get_control_points(self.frame)
        view_range = self.view.viewRange()
        self.click(2, 1)
        self.drag((2, 1), (1.8, 1.3))
        self.assertEqual(["start", "finish"], self.events)
        moved = get_control_points(self.frame)
        self.assertAlmostEqual(1.8, moved[2][0], delta=0.02)
        self.assertAlmostEqual(1.3, moved[2][1], delta=0.02)
        self.assertEqual(points[:2] + points[3:], moved[:2] + moved[3:])
        self.assertEqual(2, self.get_selected())
        self.assertEqual(view_range, self.view.viewRange())

    def test_drag_not_selected(self):
        points = get_control_points(self.frame)
        self.drag((2, 1), (1.8, 1.3))
        self.click(1, 0.2)
        self.drag((2, 1), (1.8, 1.3))
        self.assertEqual([], self.events)
        self.assertEqual(points, get_control_points(self.frame))

    def test_arrow_keys(self):
        QtTest.QTest.keyClick(self.view, KEYS.Key_Up)
        self.assertEqual([], self.events)
        self.click(2, 1)
        width, height = self.view.getViewBox().viewPixelSize()
        QtTest.QTest.keyPress(self.view, KEYS.Key_Right)
        self.assertEqual(["start"], self.events)
        QtTest.QTest.keyRelease(self.view, KEYS.Key_Right)
        self.assertEqual(["start", "finish"], self.events)
        QtTest.QTest.keyClick(self.view, KEYS.Key_Down)
        y, z = get_control_points(self.frame)[2]
        self.assertAlmostEqual(2 + width, y)
        self.assertAlmostEqual(1 - height, z)

    def test_hold_arrow_key(self):
        self.click(2, 1)
        width, _ = self.view.getViewBox().viewPixelSize()
        QtTest.QTest.keyPress(self.view, KEYS.Key_Right)
        QtTest.QTest.qWait(600)
        QtTest.QTest.keyRelease(self.view, KEYS.Key_Right)
        y = get_control_points(self.frame)[2][0]
        self.assertGreater(y, 2 + 2.5 * width)
        self.assertEqual(["start", "finish"], self.events)
        QtTest.QTest.qWait(100)
        self.assertEqual(y, get_control_points(self.frame)[2][0])

    def test_arrow_keys_directions(self):
        # The aft frames are on the left, so there the half width increases to the left
        self.select(0)
        self.click(-2, 1)
        QtTest.QTest.keyClick(self.view, KEYS.Key_Left)
        y, z = get_control_points(self.frame)[2]
        self.assertGreater(y, 2)
        self.assertAlmostEqual(1, z)
        # From the side, points only move up and down
        self.views.tiles[1].click()
        self.assertEqual(2, self.get_selected())
        QtTest.QTest.keyClick(self.view, KEYS.Key_Left)
        self.assertEqual([y, z], get_control_points(self.frame)[2])
        QtTest.QTest.keyClick(self.view, KEYS.Key_Up)
        self.assertEqual(y, get_control_points(self.frame)[2][0])
        self.assertGreater(get_control_points(self.frame)[2][1], 1)

    def test_other_frame(self):
        self.click(2, 1)
        self.select(3)
        self.assertEqual(2, self.get_selected())
        self.select(2)
        self.assertIsNone(self.get_selected())

    def test_deselect_frame(self):
        clicked = []
        self.view.line_clicked.connect(clicked.append)
        x, y = self.frame.yz[4]
        self.click(x, y)
        self.assertEqual([3], clicked)
        self.click(2, 1)
        sizes = self.views.splitter.sizes()
        self.views.select(None, [])
        self.assertIsNone(self.get_selected())
        self.assertEqual(0, len(self.view._control_points.scatter.data))
        self.check_no_curvature()
        QtTest.QTest.keyClick(self.view, KEYS.Key_Up)
        self.views.tiles[1].click()
        self.assertEqual([], self.events)
        self.select(3)
        self.assertGreater(len(self.views.curvature_view._curve.getData()[0]), 0)
        self.assertEqual(sizes, self.views.splitter.sizes())

    def test_step_buttons(self):
        buttons = self.views._step_buttons
        both = (buttons.previous, buttons.next)
        steps = []

        def on_step(step):
            steps.append(step)
            self.select(self.lines.frames.index(self.frame) + step)

        def press(button):
            QtTest.QTest.mouseClick(button, LEFT)

        self.views.step_clicked.connect(on_step)
        # The last frame is selected
        self.assertEqual([True, False], [b.isEnabled() for b in both])
        press(buttons.next)
        self.assertEqual([], steps)
        # Ends a move with the keys before the other frame is selected
        self.click(2, 1)
        QtTest.QTest.keyPress(self.view, KEYS.Key_Up)
        press(buttons.previous)
        self.assertEqual(["start", "finish"], self.events)
        self.assertEqual([-1], steps)
        self.assertIsNone(self.get_selected())
        self.assertEqual([True, True], [b.isEnabled() for b in both])
        press(buttons.previous)
        press(buttons.previous)
        self.assertEqual([False, True], [b.isEnabled() for b in both])
        press(buttons.next)
        self.assertEqual([-1, -1, -1, 1], steps)
        # In the top corners, also after a change of the size
        self.views.resize(500, 600)
        QtTest.QTest.qWait(50)
        self.assertLess(buttons.previous.geometry().right(), 80)
        self.assertGreater(buttons.next.geometry().left(), self.view.width() - 50)
        for button in both:
            self.assertLess(button.geometry().bottom(), 50)
        self.views.select(None, [])
        self.assertEqual([True, True], [b.isHidden() for b in both])
        self.select(1)
        self.assertEqual([False, False], [b.isHidden() for b in both])
        self.views.set_lines(self.lines)
        self.assertEqual([True, True], [b.isHidden() for b in both])

    def test_step_keys(self):
        steps = []
        self.views.step_clicked.connect(steps.append)
        self.views.activateWindow()
        QtTest.QTest.qWait(50)
        for index, expected in ((1, [1, -1]), (0, [1]), (3, [-1]), (None, [])):
            with self.subTest(index=index):
                steps.clear()
                self.views.select(index, [])
                for key in (KEYS.Key_PageUp, KEYS.Key_PageDown):
                    QtTest.QTest.keyClick(self.view, key)
                self.assertEqual(expected, steps)

    def test_line_points(self):
        def get_dots():
            data = self.view._line_points_item.data
            return list(zip(data["x"].tolist(), data["y"].tolist()))

        self.assertEqual([], get_dots())
        self.select(0)
        self.line_points = [[0, 0], [1.5, 0.5], [1.9, 3]]
        self.views.select(0, get_control_points(self.frame), self.line_points)
        self.assertEqual([(0, 0), (-1.5, 0.5), (-1.9, 3)], get_dots())
        # A change of the frame doesn't change them
        self.on_dragged(2, 2, 1.2)
        self.assertEqual([(0, 0), (-1.5, 0.5), (-1.9, 3)], get_dots())
        self.views.tiles[1].click()
        self.assertEqual([(0, 0), (0, 0.5), (0, 3)], get_dots())
        for tile in self.views.tiles:
            self.assertEqual(0, len(tile.view._line_points_item.data))
        # They don't block a click on the frame
        clicked = []
        self.view.line_clicked.connect(clicked.append)
        x, y = self.lines.frames[0].yz[4]
        self.views.tiles[0].click()
        self.views.select(0, [], [[x, y]])
        self.click(-x, y)
        self.assertEqual([0], clicked)
        self.select(1)
        self.assertEqual([], get_dots())

    def test_edit_curves(self):
        """Waterlines and verticals have control points, too"""
        waterline = Waterline([[0, 1], [3, 2]], 1.5)
        vertical = Vertical([[0, 1], [3, 2]], 0.5)
        for curve in (waterline, vertical):
            curve.splines = [BSpline([[0, 1], [1, 1.2], [2, 1.5], [3, 2]])]
            curve.update_from_splines()
        self.lines.add_waterline(waterline)
        self.lines.add_vertical(vertical)
        self.views.set_lines(self.lines)
        self.view.point_dragged.disconnect()
        dragged = []
        self.view.point_dragged.connect(lambda *args: dragged.append(args))
        buttons = self.views._step_buttons
        for index, tile, other in ((4, 2, 1), (5, 1, 2)):
            with self.subTest(index=index):
                self.views.tiles[tile].click()
                QtTest.QTest.qWait(50)
                points = get_control_points(self.view._lines[index])
                self.views.select(index, points, [[1, 1]])
                self.assertFalse(
                    buttons.previous.isEnabled() or buttons.next.isEnabled()
                )
                curve = self.views.curvature_view._curve
                self.assertGreater(len(curve.getData()[0]), 0)
                self.click(1, 1.2)
                self.assertEqual(1, self.get_selected())
                self.drag((1, 1.2), (1.3, 1.7))
                i, x, other_value = dragged[-1]
                self.assertEqual(1, i)
                self.assertAlmostEqual(1.3, x, delta=0.03)
                self.assertAlmostEqual(1.7, other_value, delta=0.03)
                # Stays in its plane in the other view
                self.views.tiles[other].click()
                self.view._on_dragged(1, 1.1, 9.0)
                self.assertEqual((1, 1.1, 1.2), dragged[-1])
                self.views.tiles[0].click()
                self.view._on_dragged(1, 7.0, 7.0)
                expected = (1, 1.0, 7.0)
                self.assertEqual(expected, dragged[-1])

    def test_gunwale(self):
        self.assertTrue(all(len(c.getData()[0]) == 0 for c in self.view._end_curves))
        self.lines.gunwale = Gunwale([[0, 1, 4], [3, 2, 5]])
        self.views.set_lines(self.lines)
        for tile, expected in zip(
            self.views.tiles, ([[], []], [[0, 3], [4, 5]], [[0, 3], [1, 2]])
        ):
            tile.click()
            data = self.view._end_curves[3].getData()
            np.testing.assert_allclose(
                [[v[0], v[-1]] if len(v) else [] for v in data], expected
            )

    def test_sections(self):
        self.lines.add_waterline(Waterline([[0, 1], [3, 2]], 1.5))
        self.lines.add_vertical(Vertical([[0, 1], [3, 2]], 0.5))
        self.views.set_lines(self.lines)
        waterline, vertical = self.view._curves[-2:]
        for tile, expected in zip(
            self.views.tiles,
            (
                (([-2, 2], [1.5, 1.5]), ([-0.5, 0.5], [1, 2])),
                (([0, 3], [1.5, 1.5]), ([0, 3], [1, 2])),
                (([0, 3], [1, 2]), ([0, 3], [0.5, 0.5])),
            ),
        ):
            tile.click()
            for curve, limits in zip((waterline, vertical), expected):
                data = curve.getData()
                for values, (low, high) in zip(data, limits):
                    self.assertAlmostEqual(low, np.nanmin(values))
                    self.assertAlmostEqual(high, np.nanmax(values))
                # Only a vertical has a gap at the center line
                has_gap = curve is vertical and tile is self.views.tiles[0]
                self.assertEqual(has_gap, bool(np.isnan(data[0]).any()))

    def test_gap(self):
        # There is nothing between two points on the center line
        self.frame.splines = [
            BSpline([[0, 0], [1, 1], [0, 2]]),
            BSpline([[0, 2], [0, 4]]),
            BSpline([[0, 4], [1, 5]]),
        ]
        self.frame.update_from_splines()
        self.views.set_lines(self.lines)
        clicked = []
        self.view.line_clicked.connect(clicked.append)
        for tile, x in zip(self.views.tiles, (0, 3)):
            tile.click()
            path = self.view._curves[3].getPath()
            heights = [
                (path.elementAt(i - 1).y, path.elementAt(i).y)
                for i in range(1, path.elementCount())
                if path.elementAt(i).isLineTo()
            ]
            self.assertEqual((0, 5), (min(heights)[0], max(heights)[1]))
            self.assertFalse([h for h in heights if h[0] < 3 < h[1]])
            self.click(x, 3)
            self.assertEqual([], clicked)
        self.click(3, 4.5)
        self.assertEqual([3], clicked)

    def test_curvature_view(self):
        view = self.views.curvature_view
        sizes = self.views.splitter.sizes()
        self.assertAlmostEqual(1 / 3, sizes[1] / sum(sizes), delta=0.02)
        _, positions = get_curvature(self.frame)
        self.click(positions[3], 0, view)
        self.assertEqual(3, self.get_selected())
        self.click(2, 1)
        self.assertEqual(2, view._control_points.selected)
        self.click(positions[2], 0, view)
        self.assertIsNone(self.get_selected())
        self.assertEqual([], self.events)
        # The curve fills the height
        for height in (1.0, 0.6):
            self.on_dragged(2, 2, height)
            _, (low, high) = view.viewRange()
            ((_, curvature),), _ = get_curvature(self.frame)
            self.assertGreater(high, curvature.max())
            self.assertLess(low, 0)
            self.assertGreater(
                curvature.max() - min(0, curvature.min()), 0.8 * (high - low)
            )
        self.click(2, 0.6)
        self.select(2)
        self.assertIsNone(view._control_points.selected)
        self.click(2, 1)
        self.views.set_lines(self.lines)
        self.check_no_curvature()

    def test_curvature_of_all_lines(self):
        self.lines.add_waterline(Waterline([[0, 1], [1, 1.5], [3, 2]], 1.5))
        self.lines.waterlines[0].fit_splines()
        self.views.set_lines(self.lines)
        panel = self.views.curvature_panel
        surface = panel.surface_view
        self.assertTrue(panel.line_view.isVisible())
        self.assertEqual("All frames", panel.check_box.text())
        QtTest.QTest.mouseClick(panel.check_box, LEFT, pos=QtCore.QPoint(50, 14))
        self.assertTrue(surface.isVisible())
        self.assertFalse(panel.line_view.isVisible())
        self.assertEqual(self.lines.frames, list(surface._points))
        self.assertTrue(surface._mesh.visible())
        self.assertFalse(surface._selected_curve.visible())
        self.select(3)
        self.assertTrue(surface._selected_curve.visible())
        before = {line: points.copy() for line, points in surface._points.items()}
        self.on_dragged(2, 2, 0.5)
        for line, points in surface._points.items():
            is_same = np.array_equal(before[line], points)
            self.assertEqual(line is not self.frame, is_same)
        # Another axis has other lines
        for index, name, lines in (
            (1, "verticals", []),
            (2, "waterlines", self.lines.waterlines),
        ):
            self.views.tiles[index].click()
            self.assertEqual(f"All {name}", panel.check_box.text())
            self.assertEqual(lines, list(surface._points))
            self.assertFalse(surface._mesh.visible())
            self.assertEqual(bool(lines), surface._curves.visible())
        # The camera only moves for another axis or lines plan
        self.views.tiles[0].click()
        surface.setCameraPosition(distance=3)
        self.views.set_lines(self.lines)
        self.assertEqual(3, surface.opts["distance"])
        panel.check_box.click()
        self.assertTrue(panel.line_view.isVisible())
        other = Lines()
        other.frames = self.lines.frames[:3]
        self.views.set_lines(other)
        panel.check_box.click()
        self.assertNotEqual(3, surface.opts["distance"])

    def test_curvature_surface(self):
        def get_points(x, curvatures):
            result = np.zeros((len(curvatures), POINT_COUNT, 3))
            result[..., 0] = x
            result[..., 1] = np.arange(result[..., 1].size).reshape(result.shape[:2])
            result[..., 2] = np.reshape(curvatures, (-1, 1))
            return result

        full = 2 * (POINT_COUNT - 1)
        for curvatures, count in (
            ([], 0),
            ([[1]], 0),
            ([[1, 0], [1, -2]], 2 * full),
            # No surface where there is no hull
            ([[1, 0], [np.nan, 0]], full),
            ([[np.nan], [np.nan]], 0),
            # The whole lines are connected
            ([[1, 0], [1], [1]], 2 * full),
        ):
            with self.subTest(curvatures=curvatures):
                points = [get_points(*item) for item in enumerate(curvatures)]
                vertices, faces, values = get_surface(points)
                self.assertEqual(count, len(faces))
                self.assertEqual(len(vertices), len(values))
                self.assertTrue(np.all(np.isfinite(vertices[faces])))
                if count:
                    self.assertEqual(1, np.nanmax(np.abs(values)))
                    self.assertEqual(1, np.ptp(vertices[faces][..., 0], axis=1).min())

    def test_straight_frame(self):
        self.frame.splines = [BSpline([[0, 0], [0.3, 0.7], [0.6, 1.4], [0.9, 2.1]])]
        self.select(3)
        _, (low, high) = self.views.curvature_view.viewRange()
        self.assertGreater(high - low, 1e-3)


if __name__ == "__main__":
    unittest.main()
