import difflib
import math
import os
import unittest
from pathlib import Path
from unittest import mock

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


    def test_gaps(self):
        # Bulb, center line and bow
        points = [[0, 1], [1, 2], [0, 3], [0, 4], [0, 5], [1, 6], [0, 6]]
        frame = Frame(points)
        gaps = [False, False, True, True, False, False]
        self.assertEqual(gaps, frame.get_gaps().tolist())
        self.assertEqual([], Frame().get_gaps().tolist())
        with mock.patch("linesplan.lines.plt") as plt:
            plot_frames([frame])
        (y, _), _ = plt.plot.call_args
        np.testing.assert_array_equal([0, 1, 0, np.nan, 0, np.nan, 0, 1, 0], y)


class TestBSpline(unittest.TestCase):

    def test_fit_within(self):
        xs = np.linspace(0, 10, 400)
        line = np.column_stack((xs, 1 - np.exp(-4 * xs)))
        for tolerance in (0.05, 1e-3):
            spline = BSpline.fit_within(line, tolerance)
            self.assertLess(line_distance(line, spline.to_line()), 2 * tolerance + 1e-3)
            self.assertLess(len(spline.points), 30)
            self.assertEqual([0, 0], spline.points[0])
            # More knots where the line turns
            self.assertLess(np.median(spline.knots[5:-5]), 0.3)
        self.assertEqual(8, len(BSpline.fit_within(line, 0, max_count=8).points))

    def test_defaults(self):
        points = [[0, 0], [1, 0], [2, 1], [2, 2], [2, 3], [1, 4]]
        spline = BSpline(points)
        self.assertEqual(4, spline.degree)
        self.assertEqual([0, 0, 0, 0, 0, 0.5, 1, 1, 1, 1, 1], spline.knots)
        # Lower with fewer points
        self.assertEqual(
            [1, 2, 3, 4], [BSpline(points[:n]).degree for n in range(2, 6)]
        )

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

    def test_fit(self):
        original = BSpline([[0, 0], [1, 0], [2, 1], [2, 2], [1.5, 3], [1, 4]])
        line = original.to_line()
        distances = []
        for count in (4, 8, 16):
            spline = BSpline.fit(line, count)
            self.assertEqual(count, len(spline.points))
            self.assertEqual(line[0], spline.points[0])
            self.assertEqual(line[-1], spline.points[-1])
            distances.append(line_distance(line, spline.to_line()))
        self.assertEqual(sorted(distances, reverse=True), distances)
        self.assertLess(distances[-1], 0.004)

    def test_fit_straight(self):
        line = [[0.0, 1.0], [3.0, 1.0]]
        self.assertEqual(line, BSpline.fit(line, 2).points)
        # More control points than points in the line
        expected = [[0, 1], [1, 1], [2, 1], [3, 1]]
        np.testing.assert_allclose(BSpline.fit(line, 4).points, expected, atol=1e-9)

    def test_fit_few_points(self):
        line = [[0, 0], [1, 0.1], [2, 0.3], [3, 0.6]]
        spline = BSpline.fit(line, 10)
        self.assertLess(line_distance(line, spline.to_line()), 0.05)

    def test_fit_no_length(self):
        self.assertRaises(ValueError, BSpline.fit, [[1, 1], [1, 1]], 4)

    def test_get_nearest(self):
        spline = BSpline([[0, 0], [1, 0], [2, 1], [2, 2], [2, 3], [1, 4]])
        curve = interpolate.BSpline(spline.knots, spline.points, spline.degree)
        ts = np.array([0.1, 0.33, 0.5, 0.8])
        expected = curve(ts)
        dy, dz = curve.derivative()(ts).T
        normals = np.column_stack((-dz, dy)) / np.hypot(dy, dz)[:, np.newaxis]
        for distance in (0, 0.1, -0.1):
            points = (expected + distance * normals).tolist()
            result = spline.get_nearest(points)
            np.testing.assert_allclose(result, expected, atol=1e-6)
        # Beyond the ends and in the order of the spline
        result = spline.get_nearest([[0.5, 5], [-1, 0]])
        np.testing.assert_allclose(result, [[0, 0], [1, 4]], atol=1e-6)
        self.assertEqual([], spline.get_nearest([]))
        line = BSpline([[0, 0], [2, 0]])
        np.testing.assert_allclose(line.get_nearest([[0.7, 1]]), [[0.7, 0]], atol=1e-6)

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


class TestCenterLine(unittest.TestCase):

    def setUp(self):
        self.lines = Lines()
        for x, z in ((0, 1), (1, 0), (2, 0), (3, 0.5)):
            self.lines.frames.append(Frame([[0.0, float(z)], [1.0, 2.0]], x=x))
        f1, f2, f3, f4 = self.lines.frames
        # With a heel between the first two frames and a stem
        points = [[-1.0, 2.0], f1, [0.9, 0.1], f2, f3, f4, [3.5, 2.0]]
        self.lines.center_line = Vertical(points)
        self.lines.center_line.chines = [2]

    def test_through_points(self):
        center_line = self.lines.center_line
        self.assertEqual([0, 1], center_line.xz[1])
        s1, s2 = center_line.get_splines()
        self.assertEqual([2, 3], [s1.degree, s2.degree])
        for spline, section in zip((s1, s2), center_line.sections()):
            line = np.asarray(section)
            curve = interpolate.BSpline(spline.knots, spline.points, spline.degree)
            lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
            ts = np.concatenate(([0], np.cumsum(lengths))) / np.sum(lengths)
            np.testing.assert_allclose(curve(ts), line, atol=1e-9)

    def test_follows_frame(self):
        self.lines.frames[2].yz[0][1] = -0.2
        self.assertEqual([2, -0.2], self.lines.center_line.xz[4])
        # Copies have their own frames
        lines = copy.deepcopy(self.lines)
        lines.frames[2].yz[0][1] = -0.4
        self.assertEqual([2, -0.4], lines.center_line.xz[4])
        self.assertEqual([2, -0.2], self.lines.center_line.xz[4])

    def test_scale(self):
        self.lines.scale(2)
        self.assertEqual(
            [[-1, 4], [0, 2], [0.9, 0.2], [1, 0], [2, 0], [3, 1], [3.5, 4]],
            self.lines.center_line.xz,
        )

    def test_insert_delete(self):
        center_line = self.lines.center_line
        center_line.insert(1, [-0.5, 1.5])
        self.assertEqual([3], center_line.chines)
        center_line.delete(1)
        center_line.delete(1)
        self.assertEqual([1], center_line.chines)
        self.assertEqual([0.9, 0.1], center_line.xz[1])

    def test_load_save(self):
        filename = scriptdir / "../output/center_line.json"
        expected = self.lines.center_line.xz
        # Point of a removed frame remains and others still refer to the same frame
        self.lines.frames.pop(1)
        self.lines.save(filename)
        loaded = load_lines_plan(filename)
        self.assertEqual(expected, loaded.center_line.xz)
        self.assertEqual([2], loaded.center_line.chines)
        f1, f3, f4 = loaded.frames
        points = loaded.center_line.points
        self.assertEqual([1, 0], points[3])
        for i, frame in ((1, f1), (4, f3), (5, f4)):
            self.assertIs(frame, points[i])

    def test_load_invalid(self):
        filename = scriptdir / "../output/center_line_invalid.json"
        self.lines.save(filename)
        with open(filename) as f:
            data = json.load(f)
        for index in (4, -1, "a"):
            data["center_line"]["points"][1] = {"frame": index}
            with open(filename, "w") as f:
                json.dump(data, f)
            self.assertRaises(ValueError, load_lines_plan, filename)

    def close(self):
        """Continue the center line along the deck"""
        center_line = self.lines.center_line
        center_line.add_chine(len(center_line) - 1)
        center_line.points += [FrameTop(frame) for frame in self.lines.frames[::-1]]
        center_line.points.append([-1.0, 2.0])

    def test_deck(self):
        self.close()
        center_line = self.lines.center_line
        self.lines.frames[2].yz[-1][1] = 2.1
        deck = [[3.5, 2], [3, 2], [2, 2.1], [1, 2], [0, 2], [-1, 2]]
        self.assertEqual(deck, center_line.xz[6:])
        self.assertEqual(3, len(center_line.get_splines()))
        np.testing.assert_allclose(center_line.to_line()[0], center_line.to_line()[-1])
        center_line.add_chine(8)
        bottom, top = center_line.split_deck()
        self.assertEqual(center_line.xz[:7], bottom.xz)
        self.assertEqual([2], bottom.chines)
        self.assertEqual(deck, top.xz)
        self.assertEqual([2], top.chines)
        self.lines.scale(2)
        self.assertEqual([[x, 2 * z] for x, z in deck], center_line.xz[6:])

    def test_add_frame(self):
        self.close()
        center_line, frames = self.lines.center_line, self.lines.frames
        self.lines.deck_line = DeckLine([[-1, 1, 2], *frames, [3.5, 0, 2]])
        for x, bottom, top, deck in ((1.5, 4, 10, 3), (3.2, 7, 9, 6), (-0.5, 1, 16, 1)):
            with self.subTest(x=x):
                frame = Frame([[0.0, 0.2], [1.0, 2.0]], x=x)
                self.lines.add_frame(frame)
                self.assertEqual(sorted(f.x for f in frames), [f.x for f in frames])
                self.assertIn(frame, frames)
                self.assertIs(frame, center_line.points[bottom])
                self.assertIs(frame, center_line.points[top].frame)
                self.assertIs(frame, self.lines.deck_line.points[deck])
        self.assertEqual([3, 9], center_line.chines)
        self.assertEqual([0.9, 0.1], center_line.xz[3])
        self.assertRaises(ValueError, self.lines.add_frame, Frame(x=1.5))
        self.assertEqual(7, len(frames))
        # A point at the same position becomes the reference
        count = len(center_line)
        frame = Frame([[0.0, 0.1], [1.0, 2.0]], x=0.9)
        self.lines.add_frame(frame)
        self.assertIs(frame, center_line.points[3])
        self.assertEqual(count + 1, len(center_line))  # Just the top

    def test_remove_frame(self):
        self.close()
        center_line, frames = self.lines.center_line, self.lines.frames
        f1, f2, f3, f4 = frames
        self.lines.deck_line = DeckLine(frames)
        self.lines.add_waterline(Waterline([[-1, 1], f2, [4, 0]], 1))
        xz = center_line.xz
        center_line.add_chine(4)
        self.lines.remove_frame(f3)
        self.assertEqual([f1, f2, f4], frames)
        # Remains at the chine
        self.assertEqual([2, 4, 6], center_line.chines)
        self.assertEqual([2, 0], center_line.points[4])
        self.assertEqual(xz[:8] + xz[9:], center_line.xz)
        self.assertEqual([f1, f2, f4], self.lines.deck_line.points)
        self.lines.remove_frame(f2)
        self.assertEqual([2, 3, 5], center_line.chines)
        self.assertEqual([[-1, 1], [4, 0]], self.lines.waterlines[0].points)
        # Remains at the ends
        self.lines.remove_frame(f1)
        self.assertEqual([[0, 1, 2], f4], self.lines.deck_line.points)

    def test_add_frame_without_references(self):
        points = [[-1, 2], [0, 1], [3, 1], [3.5, 2]]
        self.lines.center_line = Vertical(points)
        self.lines.add_frame(Frame([[0.0, 0.2], [1.0, 2.0]], x=1.5))
        self.assertEqual(points, self.lines.center_line.points)

    def test_waterlines_verticals(self):
        f1, f2, *_ = self.lines.frames
        for z in (0.5, 1.5, 1.0):
            self.lines.add_waterline(Waterline([[0, 1], [1, 2], [2, 1]], z))
        self.lines.add_vertical(Vertical([[-1, 1], f1, f2], 0.5))
        self.assertEqual([0.5, 1, 1.5], [w.z for w in self.lines.waterlines])
        waterline = Waterline([], 1.0)
        self.assertRaises(ValueError, self.lines.add_waterline, waterline)
        self.lines.waterlines[0].chines = [1]
        filename = scriptdir / "../output/waterlines.json"
        self.lines.save(filename)
        loaded = load_lines_plan(filename)
        self.assertEqual([0.5, 1, 1.5], [w.z for w in loaded.waterlines])
        self.assertEqual([[0, 1], [1, 2], [2, 1]], loaded.waterlines[0].points)
        self.assertEqual([1], loaded.waterlines[0].chines)
        (vertical,) = loaded.verticals
        self.assertEqual(0.5, vertical.y)
        self.assertEqual([[-1, 1], *loaded.frames[:2]], vertical.points)
        loaded.scale(2)
        self.assertEqual([1, 2, 3], [w.z for w in loaded.waterlines])
        self.assertEqual([[0, 2], [1, 4], [2, 2]], loaded.waterlines[0].points)
        self.assertEqual(1, vertical.y)

    def test_curve_splines(self):
        ts = np.linspace(0, np.pi, 50)
        arc = np.column_stack((3 - 3 * np.cos(ts), 0.1 + np.sin(ts))).tolist()
        waterline = Waterline([[0, 0], *arc, [6, 0]], 1)
        waterline.chines = [1, 50]
        line = waterline.to_line()
        waterline.fit_splines(1e-3)
        counts = [len(spline.points) for spline in waterline.splines]
        # The ends are straight
        self.assertEqual([2, 2], [counts[0], counts[2]])
        self.assertLess(counts[1], 20)
        self.assertLess(line_distance(line, waterline.to_line()), 0.01)
        self.assertEqual(waterline.points, waterline.to_line())
        self.assertEqual([0.0, 0.1], waterline.points[waterline.chines[0]])
        self.lines.add_waterline(waterline)
        waterline.points[10] = [1.0, 0.5]  # Not on the spline
        filename = scriptdir / "../output/curve_splines.json"
        self.lines.save(filename)
        (loaded,) = load_lines_plan(filename).waterlines
        self.assertEqual(waterline.points, loaded.points)
        self.assertEqual(waterline.chines, loaded.chines)
        for s1, s2 in zip(waterline.splines, loaded.splines, strict=True):
            self.assertEqual(s1.points, s2.points)
            self.assertEqual(s1.knots, s2.knots)
        loaded.scale(2)
        np.testing.assert_allclose(
            np.array(waterline.to_line()) * [1, 2], loaded.to_line(), atol=1e-9
        )
        waterline.splines[0].points[1] = [0.0, 0.5]
        self.assertRaises(ValueError, waterline.update_from_splines)

    def test_no_deck(self):
        bottom, deck = self.lines.center_line.split_deck()
        self.assertEqual(self.lines.center_line.xz, bottom.xz)
        self.assertIsNone(deck)
        self.close()
        self.lines.center_line.chines = []
        self.assertRaises(ValueError, self.lines.center_line.split_deck)
        vertical = Vertical([FrameTop(self.lines.frames[0])], y=1)
        self.assertRaises(ValueError, lambda: vertical.xz)

    def test_load_save_deck(self):
        self.close()
        filename = scriptdir / "../output/center_line_deck.json"
        expected = self.lines.center_line.xz
        self.lines.frames.pop(1)
        self.lines.save(filename)
        loaded = load_lines_plan(filename)
        self.assertEqual(expected, loaded.center_line.xz)
        self.assertEqual([2, 6], loaded.center_line.chines)
        points = loaded.center_line.points
        self.assertIs(loaded.frames[2], points[7].frame)
        self.assertEqual([1, 2], points[9])


class TestCrossings(unittest.TestCase):

    def setUp(self):
        self.frames = [
            Frame([[0, 0], [2, 1], [3, 3 + x], [0, 4 + x]], x=x) for x in range(3)
        ]

    def test_vertical(self):
        vertical = Vertical([[-1, 2], *self.frames], y=1)
        self.assertEqual([[-1, 2], [0, 0.5], [1, 0.5], [2, 0.5]], vertical.xz)
        self.frames[1].yz[1] = [2, 2]
        self.assertEqual([1, 1], vertical.xz[2])

    def test_waterline(self):
        waterline = Waterline([*self.frames, [3, 0]], z=2)
        np.testing.assert_allclose(
            waterline.xy, [[0, 2.5], [1, 2 + 1 / 3], [2, 2.25], [3, 0]]
        )
        np.testing.assert_allclose(waterline.to_line()[-1], [3, 0], atol=1e-9)

    def test_deck_line(self):
        deck_line = DeckLine([*self.frames, [3, 0, 7]])
        # Without deck, the side ends at the last point
        self.assertEqual([2, 0, 6], deck_line.xyz[2])
        for frame in self.frames:
            frame.add_chine(2)
        self.assertEqual([[0, 3, 3], [1, 3, 4], [2, 3, 5], [3, 0, 7]], deck_line.xyz)
        deck_line.scale(2)
        self.assertEqual([[2, 3, 5], [3, 0, 14]], deck_line.xyz[2:])

    def test_gunwale(self):
        points = [[0, 1, 3], [1, 2, 3.2], [2, 1, 3.5], [2, 0, 3.5]]
        lines = Lines()
        lines.gunwale = Gunwale(points, 0.2, 0.08)
        lines.gunwale.chines = [2]
        self.assertEqual(points, lines.gunwale.xyz)
        self.assertEqual(2, len(lines.gunwale.get_splines()))
        filename = scriptdir / "../output/gunwale.json"
        lines.save(filename)
        loaded = load_lines_plan(filename).gunwale
        self.assertEqual(points, loaded.points)
        self.assertEqual([2], loaded.chines)
        self.assertEqual((0.2, 0.08), (loaded.width, loaded.bulwark_thickness))
        lines.scale(2)
        self.assertEqual([1, 4, 6.4], lines.gunwale.xyz[1])
        self.assertEqual(0.4, lines.gunwale.width)
        self.assertEqual(0.16, lines.gunwale.bulwark_thickness)
        # It's optional
        lines.gunwale = None
        lines.save(filename)
        self.assertIsNone(load_lines_plan(filename).gunwale)

    def test_no_crossing(self):
        self.assertRaises(ValueError, lambda: Vertical(self.frames, y=3.5).xz)
        self.assertRaises(ValueError, lambda: Waterline(self.frames, z=-1).xy)
        self.assertRaises(ValueError, lambda: Waterline([Frame()], z=1).xy)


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
        self.assertEqual([1, 16], self.frame.chines)
        self.assertEqual(32, len(self.frame))
        self.assertEqual([0.1, 0], self.frame.yz[1])
        self.assertEqual([1.9, 3], self.frame.yz[16])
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
        self.assertEqual([4.3, 5], self.frame.yz[16])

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
        self.frame.update_from_splines()
        self.frame.yz[5] = point = [1.7, 0.9]  # Not on the spline
        self.lines.close_frames()
        self.assertEqual(3, len(self.frame.splines))
        self.assertEqual([1, 16], self.frame.chines)
        self.assertEqual(18, len(self.frame))
        self.assertEqual(point, self.frame.yz[6])
        self.assertEqual([0, 0], self.frame.yz[0])
        self.assertEqual([0, 3], self.frame.yz[-1])

    def test_load_save(self):
        filename = scriptdir / "../output/splines.json"
        # The points define the shape, so these don't change with the splines
        points = copy.deepcopy(self.frame.yz)
        self.frame.splines[1].points[2] = [2.5, 1]
        self.lines.save(filename)
        loaded = load_lines_plan(filename)
        self.assertEqual("Splines", loaded.name)
        for f1, f2 in zip(self.lines.frames, loaded.frames, strict=True):
            self.assertEqual(f1.yz, f2.yz)
            self.assertEqual(f1.chines, f2.chines)
            for s1, s2 in zip(f1.splines, f2.splines, strict=True):
                self.assertEqual(vars(s1), vars(s2))
        self.assertEqual(points, loaded.frames[0].yz)

    def test_fit_splines(self):
        lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        original = copy.deepcopy(lines)
        distances = lines.fit_splines()
        self.assertEqual(3, len(distances))
        self.assertEqual(0.0, distances[0])
        self.assertLess(distances[1], 5e-3)
        self.assertLess(distances[2], 5e-2)
        for f1, f2 in zip(original.frames, lines.frames, strict=True):
            self.assertEqual([2, 10, 4], [len(s.points) for s in f2.splines])
            self.assertEqual(
                [f1.yz[0], *(f1.yz[c] for c in f1.chines), f1.yz[-1]],
                [f2.yz[0], *(f2.yz[c] for c in f2.chines), f2.yz[-1]],
            )
        for draft in (1.0, 1.5):
            d1 = get_displacement(original.frames, draft)
            d2 = get_displacement(lines.frames, draft)
            self.assertAlmostEqual(1.0, d2 / d1, delta=1e-3)

    def test_fit_splines_counts(self):
        frame = Frame([[0, 0], [1, 0], [2, 1], [2, 2], [1, 3], [0, 3]])
        frame.chines = [1, 5]  # Chine at last point gives a section without length
        frame.fit_splines([2, 5])
        self.assertEqual([2, 5], [len(s.points) for s in frame.splines])
        # Fits to the points instead of the previous splines
        frame.yz = [[0, 0], [2, 0], [2, 2], [0, 3]]
        frame.chines = [1]
        frame.fit_splines()
        self.assertEqual([2, 0], frame.splines[1].points[0])
        self.assertRaises(ValueError, frame.fit_splines, [2])
        self.assertRaises(ValueError, Frame().fit_splines)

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

    def test_line_distance(self):
        line1 = [[0, 0], [1, 0], [2, 0]]
        line2 = [[0, 0], [1, 0.5], [1, 0.5], [2, 0]]
        self.assertEqual(0, line_distance(line1, line1))
        self.assertEqual(0.5, line_distance(line1, line2))
        self.assertEqual(0.5, line_distance(line2, [[0, 0], [2, 0]]))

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
