import copy
import os
import unittest
from pathlib import Path

import numpy as np

from linesplan import BSpline, Frame, load_lines_plan
from linesplan_editor.control import (
    get_control_points,
    move_control_point,
    set_control_points,
)
from linesplan_editor.skin import Skin

scriptdir = Path(os.path.dirname(os.path.realpath(__file__)))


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


class TestSkin(unittest.TestCase):

    def setUp(self):
        self.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.lines.fit_splines()

    def test_interpolates_frames(self):
        frames = self.lines.frames
        surfaces = Skin(frames).get_surfaces()
        self.assertEqual(3, len(surfaces))
        for i, surface in enumerate(surfaces):
            rows = surface[:: Skin.segments_x]
            self.assertEqual(len(frames), len(rows))
            for frame, row in zip(frames, rows):
                points = np.array(frame.splines[i].points)
                np.testing.assert_allclose(row[:, 0], frame.x, atol=1e-9)
                np.testing.assert_allclose(row[0, 1:], points[0], atol=1e-9)
                np.testing.assert_allclose(row[-1, 1:], points[-1], atol=1e-9)

    def test_follows_changes(self):
        skin = Skin(self.lines.frames)
        before = skin.get_surfaces()[1]
        move_control_point(self.lines.frames[20], 6, (2.5, 1.5))
        change = np.abs(skin.get_surfaces()[1] - before).max(axis=(1, 2))
        self.assertAlmostEqual(20 * Skin.segments_x, np.argmax(change), delta=2)

    def test_no_surface(self):
        frames = self.lines.frames
        self.assertRaises(ValueError, Skin, frames[:1])
        self.assertRaises(ValueError, Skin, frames[::-1])
        frames[3].fit_splines([2, 8, 4])
        self.assertRaises(ValueError, Skin, frames)
