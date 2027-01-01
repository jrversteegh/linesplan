import copy
import sys
import unittest
from unittest import mock

from linesplan import BSpline, Frame
from linesplan_editor.__main__ import PACKAGES, main
from linesplan_editor.control import (
    get_control_points,
    move_control_point,
    set_control_points,
)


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
