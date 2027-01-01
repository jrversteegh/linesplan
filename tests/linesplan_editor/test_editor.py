import copy
import sys
import unittest
from unittest import mock

import numpy as np

from linesplan import BSpline, Frame
from linesplan.lines import line_distance
from linesplan_editor.__main__ import PACKAGES, main
from linesplan_editor.control import (
    adjust_points,
    fit_splines,
    get_control_points,
    get_point_frame,
    move_control_point,
    set_control_points,
)
from linesplan_editor.curvature import get_curvature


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
        self.point_frame = get_point_frame(self.frame)
        self.points = copy.deepcopy(self.point_frame.yz)
        self.frame.fit_splines()

    def test_get_point_frame(self):
        self.assertEqual(23, len(self.points))
        self.assertEqual([1, 20], self.point_frame.chines)
        self.assertEqual(1, self.point_frame.x)
        # Without other points, these are those on the splines
        point_frame = get_point_frame(self.frame)
        self.assertEqual(self.frame.yz, point_frame.yz)
        self.assertEqual(self.frame.chines, point_frame.chines)

    def test_fit_splines(self):
        before = copy.deepcopy(self.frame)
        move_control_point(self.frame, 4, (1.5, 0.1))
        self.assertNotEqual(before.yz, self.frame.yz)
        fit_splines(self.frame, self.point_frame)
        self.assertEqual(get_control_points(before), get_control_points(self.frame))
        self.assertEqual(before.yz, self.frame.yz)
        self.assertEqual(self.points, self.point_frame.yz)

    def test_adjust_points(self):
        chine = len(self.frame.splines[0].points) + len(self.frame.splines[1].points)
        y, z = get_control_points(self.frame)[5]
        move_control_point(self.frame, 5, (y + 0.1, z))
        move_control_point(self.frame, chine - 2, (2.3, 2.1))
        before = copy.deepcopy(self.frame)
        adjust_points(self.frame, self.point_frame)
        self.assertEqual(before.yz, self.frame.yz)
        adjusted = self.point_frame.yz
        self.assertEqual(len(self.points), len(adjusted))
        self.assertEqual([1, 20], self.point_frame.chines)
        self.assertEqual([2.3, 2.1], adjusted[20])
        self.assertEqual([self.points[i] for i in (0, -1)], [adjusted[0], adjusted[-1]])
        # A fit to points on the splines nearly keeps the shape of the frame
        fit_splines(self.frame, self.point_frame)
        change = line_distance(self.points, before.yz)
        self.assertLess(line_distance(before.yz, self.frame.yz), 0.1 * change)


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
