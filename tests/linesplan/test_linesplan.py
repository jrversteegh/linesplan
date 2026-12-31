import difflib
import math
import os
import unittest
from pathlib import Path

import pytest

from linesplan.lines import *

scriptdir = Path(os.path.dirname(os.path.realpath(__file__)))


class TestLines(unittest.TestCase):

    def test_sections(self):
        for cls, dim in ((Frame, 2), (Vertical, 2), (Line, 3)):
            with self.subTest(cls=cls.__name__):
                points = [[float(i)] * dim for i in range(6)]
                obj = cls(points)
                self.assertEqual([points], list(obj.sections()))
                obj.add_chine(2)
                obj.add_chine(4)
                expected = [points[0:3], points[2:5], points[4:6]]
                self.assertEqual(expected, list(obj.sections()))


class TestBSpline(unittest.TestCase):

    def test_defaults(self):
        spline = BSpline([[0, 0], [1, 0], [2, 1], [2, 2], [2, 3]])
        self.assertEqual(3, spline.degree)
        self.assertEqual([0, 0, 0, 0, 0.5, 1, 1, 1, 1], spline.knots)
        self.assertEqual(1, BSpline([[0, 0], [1, 0]]).degree)

    def test_to_line(self):
        # Single span cubic is a Bezier curve
        spline = BSpline([[0, 0], [0, 1], [1, 1], [1, 0]])
        line = spline.to_line()
        self.assertEqual(16, len(line))
        for i, (y, z) in enumerate(line):
            t = i / 15
            self.assertAlmostEqual(3 * t**2 - 2 * t**3, y)
            self.assertAlmostEqual(3 * t * (1 - t), z)

    def test_to_line_degree_1(self):
        points = [[0, 0], [1, 0], [1, 3]]
        self.assertEqual(points, BSpline(points, degree=1).to_line())

    def test_invalid(self):
        points = [[0, 0], [1, 0], [2, 1]]
        for args in (
            ([[0, 0]],),  # Too few points
            (points, 3),  # Too few points for degree
            (points, 0),
            (points, 1, [0, 0, 1, 1]),  # Too few knots
            (points, 1, [0, 0, 2, 1, 1]),  # Not ascending
            (points, 1, [0, 0.2, 0.5, 1, 1]),  # Not clamped at start
            (points, 1, [0, 0, 0.5, 0.8, 1]),  # Not clamped at end
        ):
            with self.subTest(args=args):
                self.assertRaises(ValueError, BSpline, *args)


class TestFrameSplines(unittest.TestCase):

    def setUp(self):
        self.lines = Lines()
        self.lines.name = "Splines"
        for x in range(3):
            frame = Frame(x=x)
            frame.splines = [
                BSpline([[0, 0], [0.1, 0]]),
                BSpline([[0.1, 0], [1, 0.1], [2, 1], [2, 2], [1.9, 3]]),
                BSpline([[1.9, 3], [1, 3.1], [0, 3.1]]),
            ]
            frame.update_from_splines()
            self.lines.frames.append(frame)
        self.frame = self.lines.frames[0]

    def test_update_from_splines(self):
        self.assertEqual([1, 31], self.frame.chines)
        self.assertEqual(47, len(self.frame))
        self.assertEqual([0.1, 0], self.frame.yz[1])
        self.assertEqual([1.9, 3], self.frame.yz[31])
        lines = [spline.to_line() for spline in self.frame.splines]
        self.assertEqual(lines, list(self.frame.sections()))

    def test_disconnected(self):
        self.frame.splines[1].points[0] = [0.2, 0]
        self.assertRaises(ValueError, self.frame.update_from_splines)

    def test_scale_offset(self):
        self.frame.scale(2)
        self.frame.offset([0.5, -1])
        yz = self.frame.yz
        self.frame.update_from_splines()
        np.testing.assert_allclose(self.frame.yz, yz, atol=1e-12)
        self.assertEqual([4.3, 5], self.frame.yz[31])

    def test_insert_delete(self):
        yz = copy.deepcopy(self.frame.yz)
        self.assertRaises(ValueError, self.frame.insert, 1, [0, 0])
        self.assertRaises(ValueError, self.frame.delete, 1)
        self.assertEqual(yz, self.frame.yz)

    def test_close_frames(self):
        closed = copy.deepcopy(self.frame.splines)
        self.lines.close_frames()
        self.assertEqual(3, len(self.frame.splines))
        self.frame.splines = closed[1:2]
        self.lines.close_frames()
        self.assertEqual(3, len(self.frame.splines))
        self.assertEqual([1, 31], self.frame.chines)
        self.assertEqual([0, 0], self.frame.yz[0])
        self.assertEqual([0, 3], self.frame.yz[-1])

    def test_load_save(self):
        filename = scriptdir / "../output/splines.json"
        # Points should be updated from the splines on save
        self.frame.splines[1].points[2] = [2.5, 1]
        self.lines.save(filename)
        loaded = load_lines_plan(filename)
        self.assertEqual("Splines", loaded.name)
        for f1, f2 in zip(self.lines.frames, loaded.frames, strict=True):
            self.assertEqual(f1.yz, f2.yz)
            self.assertEqual(f1.chines, f2.chines)
            for s1, s2 in zip(f1.splines, f2.splines, strict=True):
                self.assertEqual(vars(s1), vars(s2))
        self.assertNotEqual(loaded.frames[0].yz, loaded.frames[1].yz)

    def test_load_invalid(self):
        filename = scriptdir / "../output/splines_invalid.json"
        self.lines.save(filename)
        with open(filename) as f:
            valid = json.load(f)
        self.assertEqual(2, valid["version"])
        newer = {**valid, "version": 3}
        disconnected = copy.deepcopy(valid)
        disconnected["frames"][1]["splines"][1]["points"][0] = [0.2, 0]
        for data in (newer, disconnected):
            with open(filename, "w") as f:
                json.dump(data, f)
            self.assertRaises(ValueError, load_lines_plan, filename)


class TestFunctions(unittest.TestCase):

    def setUp(self):
        # Create a cylindrical body
        f = np.linspace(0, np.pi, 101)
        ys = np.sin(f)
        zs = 1 - np.cos(f)
        frame = [[y, z] for y, z in zip(ys, zs)]
        self.frames = [Frame(frame, x=float(i)) for i in range(5)]
        for frame in self.frames:
            frame.chines.append(50)

    def test_load_save(self):
        f1 = scriptdir / "../data/grendel_sailer.json"
        f2 = scriptdir / "../output/grendel_sailer.json"
        lines = load_lines_plan(f1)
        save_lines_plan(lines, f2)
        with open(f1) as f:
            s1 = f.readlines()
        with open(f2) as f:
            s2 = f.readlines()
        diffs = list(difflib.unified_diff(s1, s2))
        self.assertFalse(diffs)

    def test_get_waterline_properties(self):
        w1 = [[1.0, 0.0, 2.0], [1.0, 1.0, 2.0], [2.0, 2.0, 2.0], [2.0, 0.0, 2.0]]
        w2 = [[-2.0, 0.0, 2.0], [-2.0, 2.0, 2.0], [-1.0, 1.0, 2.0], [-1.0, 0.0, 2.0]]
        a1, m1x, m1x2, m1y, m1y2 = get_waterline_properties(w1)
        a2, m2x, m2x2, m2y, m2y2 = get_waterline_properties(w2)
        self.assertEqual(a1, a2)
        self.assertEqual(m1x, m2x)
        self.assertEqual(m1x, 7.0 / 6.0)
        self.assertEqual(m1y, -m2y)
        self.assertEqual(m1y, 7.0 / 3.0)
        self.assertEqual(m1x2, m2x2)
        self.assertEqual(m1x2, 5.0 / 4.0)
        self.assertEqual(m1y2, m2y2)
        self.assertEqual(m1y2, 15.0 / 4.0)

    def test_get_km(self):
        km = get_km(self.frames, 1.0)
        dispvol = get_displacement(self.frames, 1.0)
        self.assertAlmostEqual(math.pi * 2.0, dispvol, delta=1e-2)
        self.assertAlmostEqual(1.0, km, delta=1e-2)
        km = get_km(self.frames, 0.5)
        self.assertAlmostEqual(1.0, km, delta=1e-2)
        tap, tfp = 0.75, 0.50
        km = get_km(self.frames, tap, tfp)
        lcb = get_lcb(self.frames, tap, tfp)
        expected = 1 + lcb / 4.0 * (tap - tfp)
        self.assertAlmostEqual(expected, km, delta=1e-2)

    def test_get_hull_areas(self):
        ha, da = get_hull_areas(self.frames)
        self.assertAlmostEqual(ha, da, delta=1e-3)
        self.assertAlmostEqual(4 * math.pi, ha, delta=1e-3)

    def test_get_wetted_surface(self):
        draft = 1 - 0.5 * math.sqrt(2)
        s = get_wetted_surface(self.frames, draft)
        self.assertAlmostEqual(2 * math.pi, s, delta=1e-3)
