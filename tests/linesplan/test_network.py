import unittest

import numpy as np

from linesplan import BSpline, Frame, Lines, Vertical, Waterline
from linesplan.network import Network, to_3d


def get_width(x, z):
    """Half width of a hull that is 10 long, 2 wide and 1 high"""
    return (1 - ((x - 5) / 5) ** 2) * np.sqrt(z)


class TestNetwork(unittest.TestCase):

    def setUp(self):
        self.lines = Lines()
        ts = np.linspace(0, 1, 60)
        for x in range(1, 10):
            frame = Frame(np.column_stack((get_width(x, ts**2), ts**2)).tolist(), x=x)
            frame.fit_splines(8)
            self.lines.add_frame(frame)
        for z in (0.3, 0.5, 0.7):
            waterline = Waterline(
                np.column_stack((10 * ts, get_width(10 * ts, z))).tolist(), z
            )
            self.lines.add_waterline(waterline)
        for y in (0.3, 0.6):
            # Until the height is 1
            xs = 5 + 5 * np.sqrt(1 - y) * np.linspace(-1, 1, 60)
            zs = (y / get_width(xs, 1)) ** 2
            self.lines.add_vertical(Vertical(np.column_stack((xs, zs)).tolist(), y))
        for curve in self.lines.waterlines + self.lines.verticals:
            curve.fit_splines()
        self.waterline = self.lines.waterlines[1]

    def get_control_points(self, line):
        return [spline.points for spline in line.splines]

    def get_y(self, frame, z):
        """Get half width of a frame"""
        y, zs = np.transpose(frame.yz)
        return float(np.interp(z, zs, y))

    def test_connect(self):
        self.assertGreater(Network(self.lines).get_gap(), 1e-4)
        changed = Network(self.lines).connect()
        self.assertTrue(changed)
        self.assertLess(Network(self.lines).get_gap(), 2e-4)
        for frame in self.lines.frames:
            self.assertAlmostEqual(get_width(frame.x, 0.5), self.get_y(frame, 0.5), 2)
            # Ends at the center line and the top remain
            self.assertEqual(0, frame.yz[0][0])
        # Nothing to do any more
        before = [self.get_control_points(line) for line in self.lines.frames]
        Network(self.lines).connect()
        after = [self.get_control_points(line) for line in self.lines.frames]
        for b, a in zip(before, after):
            np.testing.assert_allclose(b, a, atol=2e-3)

    def test_edit(self):
        Network(self.lines).connect()
        ends = [frame.splines[0].points[0] for frame in self.lines.frames]
        widths = [self.get_y(frame, 0.5) for frame in self.lines.frames]
        points = [point[:] for point in self.waterline.splines[0].points]
        index = len(points) // 2
        points[index][1] += 0.2
        self.waterline.splines[0].points = points
        self.waterline.update_from_splines()
        gap = Network(self.lines).get_gap()
        self.assertGreater(gap, 0.05)
        changed = Network(self.lines).connect([self.waterline])
        self.assertNotIn(self.waterline, changed)
        self.assertEqual(points, self.waterline.splines[0].points)
        self.assertLess(Network(self.lines).get_gap(), 5e-4)
        xs, ys = np.transpose(self.waterline.points)
        for frame in self.lines.frames:
            expected = float(np.interp(frame.x, xs, ys))
            self.assertAlmostEqual(expected, self.get_y(frame, 0.5), delta=2e-3)
        moved = [
            self.get_y(frame, 0.5) - width
            for frame, width in zip(self.lines.frames, widths)
        ]
        self.assertGreater(max(moved), 0.05)
        self.assertLess(abs(moved[0]), 0.01)
        self.assertEqual(ends, [f.splines[0].points[0] for f in self.lines.frames])
        for vertical in self.lines.verticals:
            self.assertIn(vertical, changed)

    def test_edit_frame(self):
        Network(self.lines).connect()
        frame = self.lines.frames[4]
        others = [self.get_control_points(f) for f in self.lines.frames if f != frame]
        points = [point[:] for point in frame.splines[0].points]
        points[4][0] += 0.1
        frame.splines[0].points = points
        frame.update_from_splines()
        Network(self.lines).connect([frame])
        self.assertLess(Network(self.lines).get_gap(), 5e-4)
        xs, ys = np.transpose(self.waterline.points)
        self.assertAlmostEqual(
            self.get_y(frame, 0.5), float(np.interp(frame.x, xs, ys)), delta=2e-3
        )
        # Far away is almost no change
        for index in (0, -1):
            f = [f for f in self.lines.frames if f != frame][index]
            np.testing.assert_allclose(
                others[index], self.get_control_points(f), atol=0.02
            )

    def test_no_crossings(self):
        lines = Lines()
        self.assertEqual([], Network(lines).connect())
        lines.frames = self.lines.frames
        before = [self.get_control_points(line) for line in lines.frames]
        self.assertEqual([], Network(lines).connect())
        # Lines without splines and those that are too high
        waterline = Waterline([[0, 1], [10, 1]], 0.5)
        lines.waterlines = [waterline]
        self.assertEqual([], Network(lines).connect())
        waterline.z = 3.0
        waterline.fit_splines()
        self.assertEqual([], Network(lines).connect())
        self.assertEqual(
            before, [self.get_control_points(line) for line in lines.frames]
        )

    def test_two_crossings(self):
        """A vertical is the nearest of both crossings with a frame"""
        lines = Lines()
        for x in range(3):
            frame = Frame(x=x)
            frame.splines = [BSpline([[0, 0], [1, 0], [2, 1], [1, 2], [0.5, 3]])]
            frame.update_from_splines()
            lines.frames.append(frame)
        yz = np.array(lines.frames[0].yz)
        top = yz[len(yz) // 2 :]
        z = float(np.interp(-0.9, -top[:, 0], top[:, 1]))
        vertical = Vertical([[0, z + 0.05], [2, z + 0.05]], 0.9)
        vertical.fit_splines()
        lines.add_vertical(vertical)
        Network(lines).connect(lines.frames)
        for x in range(3):
            actual = float(np.interp(x, *np.transpose(vertical.points)))
            self.assertAlmostEqual(z, actual, delta=5e-3)

    def test_chines(self):
        """The deck isn't part of the network and a shared point remains shared"""
        lines = Lines()
        for x in range(4):
            frame = Frame([[0, 0], [1, 0.5], [2, 1], [1, 1.1], [0, 1.2]], x=x)
            frame.chines = [2]
            frame.fit_splines()
            lines.add_frame(frame)
        for z in (0.5, 1.05):
            waterline = Waterline([[0, 1.1], [3, 1.1]], z)
            waterline.fit_splines()
            lines.add_waterline(waterline)
        deck = lines.frames[1].splines[1].points[-1]
        Network(lines).connect(lines.waterlines)
        for frame in lines.frames:
            frame.check_splines()
            self.assertAlmostEqual(1.1, self.get_y(frame, 0.5), delta=1e-3)
            np.testing.assert_allclose(frame.yz[frame.chines[0]], [2, 1], atol=0.03)
        self.assertEqual(deck, lines.frames[1].splines[1].points[-1])

    def test_to_3d(self):
        for line, expected in (
            (Frame([[1, 2]], x=5), [5, 1, 2]),
            (Vertical([[1, 2]], 5), [1, 5, 2]),
            (Waterline([[1, 2]], 5), [1, 2, 5]),
        ):
            self.assertEqual([expected], to_3d(line).tolist())


if __name__ == "__main__":
    unittest.main()
