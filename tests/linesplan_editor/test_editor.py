import copy
import sys
import unittest
from unittest import mock

import numpy as np

from linesplan import BSpline, Frame, Vertical, Waterline
from linesplan.lines import line_distance
from linesplan_editor.__main__ import PACKAGES, main
from linesplan_editor.control import (
    adjust_points,
    are_splines_fitted,
    fit_splines,
    get_control_points,
    get_point_line,
    move_control_point,
    move_points,
    redistribute_points,
    set_control_points,
)
from linesplan_editor.curvature import get_curvature, get_curvature_points
from linesplan_editor.distribution import distribute_by_curvature, divide_count


class TestControl(unittest.TestCase):

    def setUp(self):
        self.frame = Frame(x=1)
        self.frame.splines = [
            BSpline([[0, 0], [0.1, 0]]),
            BSpline([[0.1, 0], [1, 0.1], [2, 1], [2, 2], [1.9, 3]]),
            BSpline([[1.9, 3], [1, 3.1], [0, 3.1]]),
        ]
        self.frame.update_from_splines()
        self.points = get_control_points(self.frame)

    def test_get_set(self):
        self.assertEqual(8, len(self.points))
        original = copy.deepcopy(self.frame)
        set_control_points(self.frame, self.points)
        self.assertEqual(original.yz, self.frame.yz)
        self.assertEqual(original.chines, self.frame.chines)

    def test_move(self):
        move_control_point(self.frame, 3, (2.5, 1.5))
        self.points[3] = [2.5, 1.5]
        self.assertEqual(self.points, get_control_points(self.frame))

    def test_move_chine(self):
        move_control_point(self.frame, 5, (1.8, 3.2))
        self.assertEqual([1.8, 3.2], self.frame.splines[1].points[-1])
        self.assertEqual([1.8, 3.2], self.frame.splines[2].points[0])
        self.assertEqual([1.8, 3.2], self.frame.yz[self.frame.chines[1]])

    def test_center_line(self):
        move_control_point(self.frame, 0, (0.5, -0.1))
        self.assertEqual([0, -0.1], self.frame.yz[0])
        move_control_point(self.frame, 3, (-1, 1))
        self.assertEqual([0, 1], get_control_points(self.frame)[3])


class TestPointFrame(unittest.TestCase):

    def setUp(self):
        angles = np.linspace(0, np.pi / 2, 20)
        side = np.column_stack((0.2 + 2 * np.sin(angles), 2 - 2 * np.cos(angles)))
        # The keel has a double chine, so there is a section without length
        self.frame = Frame([[0, 0], *side.tolist(), [1, 2.1], [0, 2.2]], x=1)
        self.frame.chines = [1, 1, 20]
        self.point_line = get_point_line(self.frame)
        self.points = copy.deepcopy(self.point_line.points)
        self.frame.fit_splines()

    def test_get_point_line(self):
        self.assertEqual(23, len(self.points))
        self.assertEqual([1, 20], self.point_line.chines)
        # Without other points, these are those on the splines
        point_line = get_point_line(self.frame)
        self.assertEqual(self.frame.yz, point_line.points)
        self.assertEqual(self.frame.chines, point_line.chines)

    def test_fit_splines(self):
        before = copy.deepcopy(self.frame)
        move_control_point(self.frame, 4, (1.5, 0.1))
        self.assertNotEqual(before.yz, self.frame.yz)
        self.assertFalse(are_splines_fitted(self.frame, self.point_line))
        fit_splines(self.frame, self.point_line)
        self.assertTrue(are_splines_fitted(self.frame, self.point_line))
        self.assertEqual(get_control_points(before), get_control_points(self.frame))
        self.assertEqual(before.yz, self.frame.yz)
        self.assertEqual(self.points, self.point_line.points)

    def test_adjust_points(self):
        chine = len(self.frame.splines[0].points) + len(self.frame.splines[1].points)
        y, z = get_control_points(self.frame)[5]
        move_control_point(self.frame, 5, (y + 0.1, z))
        move_control_point(self.frame, chine - 2, (2.3, 2.1))
        before = copy.deepcopy(self.frame)
        adjust_points(self.frame, self.point_line)
        self.assertEqual(before.yz, self.frame.yz)
        self.assertTrue(are_splines_fitted(self.frame, self.point_line))
        adjusted = self.point_line.points
        self.assertEqual(len(self.points), len(adjusted))
        self.assertEqual([1, 20], self.point_line.chines)
        self.assertEqual([2.3, 2.1], adjusted[20])
        self.assertEqual([self.points[i] for i in (0, -1)], [adjusted[0], adjusted[-1]])
        # A fit to points on the splines nearly keeps the shape of the frame
        fit_splines(self.frame, self.point_line)
        change = line_distance(self.points, before.yz)
        self.assertLess(line_distance(before.yz, self.frame.yz), 0.1 * change)

    def test_redistribute_points(self):
        before = copy.deepcopy(self.frame)
        redistribute_points(self.frame, self.point_line)
        self.assertEqual(before.yz, self.frame.yz)
        points, chines = self.point_line.points, self.point_line.chines
        self.assertEqual(len(self.points), len(points))
        # The keel is straight and the side turns more than the deck
        self.assertEqual(1, chines[0])
        self.assertGreater(chines[1] - chines[0], len(points) - 1 - chines[1])
        for index, old in zip((0, *chines, -1), (0, 1, 20, -1)):
            self.assertEqual(self.points[old], points[index])
        self.assertLess(line_distance(self.frame.yz, points), 0.02)
        # Again gives the same and a fit nearly keeps the shape
        redistribute_points(self.frame, self.point_line)
        self.assertEqual(points, self.point_line.points)
        fit_splines(self.frame, self.point_line)
        self.assertLess(line_distance(before.yz, self.frame.yz), 0.02)

    def test_move_points(self):
        previous = copy.deepcopy(self.frame.splines)
        # Not on the splines
        self.point_line.points[10][0] += 0.05
        before = np.array(self.point_line.points)
        vector = np.array([0.1, 0.2])
        for spline in self.frame.splines:
            spline.offset(vector)
        move_points(self.frame, self.point_line, previous)
        np.testing.assert_allclose(self.point_line.points, before + vector)
        # Just near the control point that moves
        previous = copy.deepcopy(self.frame.splines)
        move_control_point(self.frame, 3, (1.5, 0.3))
        before = np.array(self.point_line.points)
        move_points(self.frame, self.point_line, previous)
        changes = np.linalg.norm(self.point_line.points - before, axis=1)
        self.assertGreater(changes[2:8].max(), 0.05)
        self.assertEqual(0, changes[-5:].max())
        self.assertEqual(0, changes[:2].max())


class TestCurve(unittest.TestCase):
    """Waterlines and verticals have the same functions as frames"""

    def setUp(self):
        angles = np.linspace(0, np.pi, 30)
        points = np.column_stack((3 - 3 * np.cos(angles), np.sin(angles)))
        self.waterline = Waterline(points.tolist(), 1)
        self.point_line = get_point_line(self.waterline)
        self.waterline.fit_splines()

    def test_move(self):
        points = get_control_points(self.waterline)
        move_control_point(self.waterline, 0, (0.1, 0.5))
        self.assertEqual([0.1, 0], self.waterline.points[0])
        move_control_point(self.waterline, 2, (1, -1))
        self.assertEqual([1, 0], get_control_points(self.waterline)[2])
        vertical = Vertical([[0, 1], [1, 0], [3, 1]], 1)
        vertical.fit_splines()
        move_control_point(vertical, 1, (1, -1))
        self.assertEqual([1, -1], get_control_points(vertical)[1])
        self.assertEqual(len(points), len(get_control_points(self.waterline)))

    def test_fit_splines(self):
        shape, count = self.waterline.points, len(get_control_points(self.waterline))
        knots = self.waterline.splines[0].knots
        points = self.point_line.points
        move_control_point(self.waterline, 4, (3, 2))
        fit_splines(self.waterline, self.point_line)
        self.assertEqual(points, self.point_line.points)
        self.assertEqual(count, len(get_control_points(self.waterline)))
        self.assertEqual(knots, self.waterline.splines[0].knots)
        self.assertLess(line_distance(shape, self.waterline.points), 0.02)

    def test_curvature(self):
        """Positive where the hull is round"""
        ((_, curvature),), positions = get_curvature(self.waterline)
        self.assertGreater(np.median(curvature), 0)
        self.assertEqual(len(get_control_points(self.waterline)), len(positions))
        points = [[x, (x - 2) ** 2] for x in range(5)]
        vertical = Vertical(points, 1)
        vertical.fit_splines()
        ((_, curvature),), _ = get_curvature(vertical)
        self.assertGreater(np.median(curvature), 0)


class TestDistribution(unittest.TestCase):

    def test_divide_count(self):
        self.assertEqual([4, 2, 3], divide_count([3, 0, 2], 7))
        self.assertEqual([2, 2], divide_count([3, 2], 2))

    def test_proportional(self):
        spline = BSpline([[0, 0], [2, 0], [3, 0.5], [3.2, 2], [3, 4], [3.1, 6]])
        frame = Frame(x=0)
        frame.splines = [spline]
        count = 400
        points, chines = distribute_by_curvature([spline], count)
        self.assertEqual(count, len(points))
        self.assertEqual([], chines)
        ((distances, curvature),), _ = get_curvature(frame)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        middles = np.cumsum(lengths) - lengths / 2
        expected = np.abs(np.interp(middles, distances, curvature))
        # Without the large distances around the point without curvature
        is_known = expected > 0.1 * expected.max()
        self.assertGreater(is_known.sum(), 0.8 * count)
        ratios = (1 / lengths / expected)[is_known]
        np.testing.assert_allclose(ratios, np.median(ratios), rtol=0.05)

    def test_straight(self):
        splines = [BSpline([[0, 0], [3, 0]]), BSpline([[3, 0], [3, 1], [3, 2]])]
        points, chines = distribute_by_curvature(splines, 6)
        expected = [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2]]
        np.testing.assert_allclose(points, expected, atol=1e-9)
        self.assertEqual([3], chines)

    def test_coinciding_points(self):
        # Sharp corner in the spline
        corner = [[2, 0]] * 4
        spline = BSpline([[0, 0], [1, 0], *corner, [2, 1], [2, 2]])
        points, _ = distribute_by_curvature([spline], 9)
        self.assertTrue(np.all(np.isfinite(points)))
        self.assertEqual(9, len({tuple(point) for point in points}))


class TestCurvature(unittest.TestCase):

    def test_arc(self):
        # Round quarter of a circle with radius 2, a straight part and a hollow quarter
        angles = np.linspace(0, np.pi / 2, 30)
        arc = np.column_stack((2 * np.sin(angles), 2 - 2 * np.cos(angles)))
        hollow = np.column_stack((4 - 2 * np.cos(angles), 5 + 2 * np.sin(angles)))
        frame = Frame(x=0)
        frame.splines = [
            BSpline.fit(arc, 8),
            BSpline([[2, 2], [2, 5]]),
            BSpline.fit(hollow, 8),
        ]
        curves, positions = get_curvature(frame)
        for (distances, curvature), expected in zip(curves, (0.5, 0, -0.5)):
            np.testing.assert_allclose(curvature, expected, atol=0.03)
        for (distances, _), length in zip(curves, (np.pi, 3, np.pi)):
            self.assertAlmostEqual(length, np.ptp(distances), delta=1e-3)
        self.assertEqual(len(get_control_points(frame)), len(positions))
        self.assertTrue(np.all(np.diff(positions) > 0))
        # Ends of the splines are at the chines
        self.assertEqual(0, positions[0])
        for index, (distances, _) in zip((7, 8, 15), curves):
            self.assertAlmostEqual(distances[-1], positions[index])

    def test_coinciding_points(self):
        frame = Frame(x=0)
        frame.splines = [BSpline([[0, 0], [0, 0], [1, 1], [1, 2], [1, 3]])]
        ((_, curvature),), _ = get_curvature(frame)
        self.assertTrue(np.isnan(curvature[0]))
        self.assertTrue(np.all(np.isfinite(curvature[1:])))
        frame.splines = [BSpline([[1, 1]] * 4)]
        ((_, curvature),), positions = get_curvature(frame)
        self.assertTrue(np.all(np.isnan(curvature)))
        self.assertEqual([0] * 4, positions.tolist())
        self.assertTrue(np.all(get_curvature_points(frame)[..., 2] == 0))

    def test_corner(self):
        # Two straight parts in one spline
        points = [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]]
        frame = Frame(x=0)
        frame.splines = [BSpline(points, 2, [0, 0, 0, 0.5, 0.5, 1, 1, 1])]
        ((_, curvature),), _ = get_curvature(frame)
        np.testing.assert_allclose(curvature, 0, atol=1e-9)

    def test_points(self):
        frame = Frame(x=7)
        frame.splines = [
            BSpline([[0, 0], [1, 1], [0, 2]]),
            BSpline([[0, 2], [0, 4]]),
            BSpline([[0, 4], [1, 4]]),
        ]
        frame.update_from_splines()
        bulb, gap, bow = get_curvature_points(frame)
        self.assertTrue(np.all(bulb[:, 0] == 7))
        self.assertTrue(np.all(bulb[:, 2] > 0))
        # There is no hull between two points on the center line
        self.assertTrue(np.all(np.isnan(gap[:, 2])))
        self.assertTrue(np.all(bow[:, 2] == 0))
        self.assertAlmostEqual(3, bow[-1, 1] - gap[0, 1])
        for cls in (Waterline, Vertical):
            line = cls([[-2, 1], [3, 1]], 0.5)
            line.fit_splines()
            (points,) = get_curvature_points(line)
            expected = [[-2, 0.5, 0], [3, 0.5, 0]]
            np.testing.assert_allclose(points[[0, -1]], expected, atol=1e-9)


class TestMain(unittest.TestCase):

    def test_missing_packages(self):
        for name in PACKAGES:
            # None makes the import fail. The other packages don't have to be there
            modules = {**dict.fromkeys(PACKAGES, mock.Mock()), name: None}
            with self.subTest(name=name), mock.patch.dict(sys.modules, modules):
                with self.assertRaises(SystemExit) as context:
                    main()
                self.assertIn(name, str(context.exception))
                self.assertIn("linesplan[editor]", str(context.exception))
