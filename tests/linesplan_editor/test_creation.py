import unittest
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("linesplan_editor.creation")

from linesplan import Gunwale, Lines, Skin, Waterline, load_lines_plan
from linesplan.lines import line_distance
from linesplan_editor.creation import (
    create_frame,
    create_vertical,
    create_waterline,
    get_minimum_count,
)

scriptdir = Path(__file__).parent


class TestNew(unittest.TestCase):
    """Without a hull shape, new objects are straight lines"""

    def setUp(self):
        self.lines = Lines()

    def test_frames(self):
        for x in (0, 4, 2, -3):
            self.assertEqual(2, get_minimum_count(self.lines, "X"))
            frame, point_line = create_frame(self.lines, x, 5)
            expected = [[v, v] for v in (0, 0.25, 0.5, 0.75, 1)]
            np.testing.assert_allclose(point_line.points, expected, atol=1e-9)
            self.assertEqual(x, frame.x)
            self.assertLess(line_distance(expected, frame.yz), 1e-9)
            self.assertEqual(1, len(frame.splines))
            self.lines.add_frame(frame)
        self.assertEqual([-3, 0, 2, 4], [frame.x for frame in self.lines.frames])
        Skin(self.lines).get_mesh()

    def test_curves(self):
        waterline, point_line = create_waterline(self.lines, 0.5, 3)
        self.assertEqual(0.5, waterline.z)
        self.assertEqual([[0, 1], [5, 1], [10, 1]], point_line.points)
        np.testing.assert_allclose(np.transpose(waterline.points)[1], 1)
        # Enough control points to give it a shape
        self.assertGreater(len(waterline.splines[0].points), 4)
        vertical, point_line = create_vertical(self.lines, 0.4, 2)
        self.assertEqual(0.4, vertical.y)
        self.assertEqual([[0, 0], [10, 0]], point_line.points)
        # Uses the size of what is there
        self.lines.add_waterline(Waterline([[2, 3], [12, 3]], 0.5))
        _, point_line = create_waterline(self.lines, 0.7, 2)
        self.assertEqual([[2, 3], [12, 3]], point_line.points)


class TestFit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        cls.lines.fit_splines()

    def test_frame(self):
        self.assertEqual(4, get_minimum_count(self.lines, "X"))
        frame, point_line = create_frame(self.lines, 5.2, 20)
        self.assertEqual(20, len(point_line.points))
        self.assertEqual(2, len(point_line.chines))
        self.assertEqual([2, 10, 4], [len(s.points) for s in frame.splines])
        surface = Skin(self.lines).get_frame(5.2)
        self.assertLess(line_distance(surface.yz, frame.yz), 2e-3)
        for points, chines in (
            (point_line.points, point_line.chines),
            (frame.yz, frame.chines),
        ):
            corners = [points[i] for i in (0, *chines, -1)]
            expected = [surface.yz[i] for i in (0, *surface.chines, -1)]
            np.testing.assert_allclose(corners, expected, atol=2e-3)
        # Before the first frame is just the transom
        self.assertRaises(ValueError, create_frame, self.lines, -0.2, 20)

    def test_gunwale(self):
        """New objects follow the hull, also when the gunwale is wrong"""
        lines = load_lines_plan(scriptdir / "../data/grendel_sailer.json")
        lines.fit_splines()
        expected, _ = create_frame(lines, 4.5, 20)
        lines.gunwale = Gunwale([[0, 1, -1], [8, 1, -1]])
        frame, _ = create_frame(lines, 4.5, 20)
        self.assertEqual(expected.yz, frame.yz)

    def test_curves(self):
        frames = self.lines.frames[12:30:6]
        waterline, line_1 = create_waterline(self.lines, 1.5, 30)
        vertical, line_2 = create_vertical(self.lines, 1.0, 30)
        # Chines at both sides of the sternpost and the stem
        self.assertEqual(2, len(waterline.chines))
        self.assertEqual([2, 2], [len(waterline.splines[i].points) for i in (0, 2)])
        self.assertEqual([], vertical.chines)
        for curve, point_line, axis, level in (
            (waterline, line_1, 1, 1.5),
            (vertical, line_2, 0, 1.0),
        ):
            self.assertEqual(30, len(point_line.points))
            self.assertEqual(len(curve.chines), len(point_line.chines))
            line = np.array(curve.to_line())
            for frame in frames:
                value = np.interp(frame.x, *line.T)
                yz = np.array(frame.yz[: frame.chines[-1]])
                expected = np.interp(level, yz[:, axis], yz[:, 1 - axis])
                self.assertAlmostEqual(expected, value, delta=8e-3)
        self.assertRaises(ValueError, create_waterline, self.lines, 9, 5)
        self.assertRaises(ValueError, create_vertical, self.lines, 9, 5)

    def test_continue(self):
        # Without center line, the hull ends at the last frame
        lines = load_lines_plan(scriptdir / "../data/grendel_sailer.json")
        lines.fit_splines()
        frame, point_line = create_frame(lines, 9.5, 30)
        self.assertEqual(30, len(point_line.points))
        self.assertLess(line_distance(lines.frames[-1].yz, frame.yz), 2e-3)


if __name__ == "__main__":
    unittest.main()
