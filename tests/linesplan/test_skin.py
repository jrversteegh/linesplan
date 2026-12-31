import os
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from linesplan import BSpline, Frame, Lines, Skin, load_lines_plan
from linesplan.lines import get_hull_volume

scriptdir = Path(os.path.dirname(os.path.realpath(__file__)))

# Buttock lines of the Tally Ho: y and the heights at x = 0.1, 0.2, 0.45 and 0.8
BUTTOCKS = [
    (0.1524, 2.082, 2.000, 1.807, 1.545),
    (0.3048, 2.215, 2.156, 2.015, 1.827),
    (0.6096, 2.391, 2.351, 2.246, 2.085),
    (0.9144, 2.573, 2.532, 2.426, 2.276),
]


def get_volume(vertices, faces):
    """Get volume inside mesh. Negative when the faces point inwards"""
    vertices = np.asarray(vertices)
    result = 0.0
    for face in faces:
        for i in range(1, len(face) - 1):
            a, b, c = vertices[[face[0], face[i], face[i + 1]]]
            result += np.dot(a, np.cross(b, c)) / 6.0
    return result


class TestSkin(unittest.TestCase):

    def setUp(self):
        self.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.lines.fit_splines()

    def test_interpolates_frames(self):
        frames = self.lines.frames
        self.lines.center_line = None
        self.lines.transom = None
        skin = Skin(self.lines)
        surfaces = skin.get_surfaces()
        self.assertEqual(3, len(surfaces))
        for i, surface in enumerate(surfaces):
            rows = surface[skin.frame_rows]
            self.assertEqual(len(frames), len(rows))
            for frame, row in zip(frames, rows):
                points = np.array(frame.splines[i].points)
                np.testing.assert_allclose(row[:, 0], frame.x, atol=1e-9)
                np.testing.assert_allclose(row[0, 1:], points[0], atol=1e-9)
                np.testing.assert_allclose(row[-1, 1:], points[-1], atol=1e-9)

    def test_follows_changes(self):
        skin = Skin(self.lines)
        first = skin.segments_end  # First rows are between frame and transom
        before = skin.get_surfaces()[1][first:]
        self.lines.frames[20].splines[1].points[5] = [2.5, 1.5]
        self.lines.frames[20].update_from_splines()
        change = np.abs(skin.get_surfaces()[1][first:] - before).max(axis=(1, 2))
        self.assertAlmostEqual(skin.frame_rows[20], np.argmax(change), delta=2)

    def test_no_surface(self):
        frames = self.lines.frames
        for wrong_frames in (frames[:1], frames[::-1]):
            self.lines.frames = wrong_frames
            self.assertRaises(ValueError, Skin, self.lines)
        self.lines.frames = frames
        frames[3].splines.pop()
        frames[3].update_from_splines()
        self.assertRaises(ValueError, Skin, self.lines)

    def test_different_splines(self):
        # Frames don't need the same number of control points
        expected = Skin(self.lines).get_points()
        self.lines.frames[20].fit_splines([2, 14, 5])
        points = Skin(self.lines).get_points()
        np.testing.assert_allclose(points, expected, atol=0.02)


class ClosedMeshTest(unittest.TestCase):

    def check_closed(self, vertices, faces):
        # In a closed mesh, every edge is used once in either direction
        edges = Counter(e for f in faces for e in zip(f, f[1:] + f[:1]))
        self.assertEqual({1}, set(edges.values()))
        self.assertTrue(all((b, a) in edges for a, b in edges))
        self.assertEqual(set(range(len(vertices))), {v for f in faces for v in f})
        # No holes through the hull
        self.assertEqual(2, len(vertices) - len(edges) // 2 + len(faces))


class TestMesh(ClosedMeshTest):

    def test_box(self):
        lines = Lines()
        for x in (0, 1, 3):
            frame = Frame(x=x)
            frame.splines = [
                BSpline([[0, 0], [1, 0]]),
                BSpline([[1, 0], [1, 2]]),
                BSpline([[1, 2], [0, 2]]),
            ]
            frame.update_from_splines()
            lines.frames.append(frame)
        vertices, faces = Skin(lines).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))
        # Flat deck when there is none
        for frame in lines.frames:
            frame.splines.pop()
            frame.update_from_splines()
        vertices, faces = Skin(lines).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))

    def test_hulls(self):
        # Grendel has no deck and a sharp bow
        for name in ("tally_ho", "grendel_sailer"):
            with self.subTest(name=name):
                lines = load_lines_plan(scriptdir / f"../data/{name}.json")
                lines.fit_splines()
                lines.center_line = None
                lines.transom = None
                vertices, faces = Skin(lines).get_mesh()
                self.check_closed(vertices, faces)
                lines.close_frames()
                expected = get_hull_volume(lines.frames)
                volume = get_volume(vertices, faces)
                self.assertAlmostEqual(1, volume / expected, delta=0.01)


class TestEnds(ClosedMeshTest):

    def setUp(self):
        self.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.lines.fit_splines()

    def test_mesh(self):
        center_line, transom = self.lines.center_line, self.lines.transom
        volumes = []
        for self.lines.center_line, self.lines.transom in (
            (None, None),
            (center_line, None),
            (None, transom),
            (center_line, transom),
        ):
            vertices, faces = Skin(self.lines).get_mesh()
            self.check_closed(vertices, faces)
            volumes.append(get_volume(vertices, faces))
        self.assertEqual(min(volumes), volumes[0])
        self.assertEqual(max(volumes), volumes[-1])

    def test_bow(self):
        bow = Skin(self.lines).get_points()[-1]
        np.testing.assert_allclose(bow[:, 1], 0, atol=1e-9)
        top = self.lines.center_line.xz[-1]
        np.testing.assert_allclose(bow[-1, [0, 2]], top, atol=1e-9)
        # All points are on the stem, which rises monotonically
        line = np.array(self.lines.center_line.to_line())
        x, z = line[line[:, 0] > self.lines.frames[-2].x].T
        np.testing.assert_allclose(np.interp(bow[:, 2], z, x), bow[:, 0], atol=2e-3)

    def test_transom(self):
        transom = self.lines.transom.xyz
        stern = Skin(self.lines).get_points()[0]
        np.testing.assert_allclose(stern[-1], transom[-1], atol=1e-9)
        edge = transom[self.lines.transom.chines[1]]
        self.assertLess(np.linalg.norm(stern - edge, axis=1).min(), 1e-9)
        # The transom of the Tally Ho is flat, but not vertical
        a = np.column_stack((stern[:, 2], np.ones(len(stern))))
        (slope, start), *_ = np.linalg.lstsq(a, stern[:, 0], rcond=None)
        self.assertAlmostEqual(-1405 / 3700, slope, delta=1e-3)
        np.testing.assert_allclose(a @ [slope, start], stern[:, 0], atol=1e-3)

    def test_smooth_at_frames(self):

        class FineSkin(Skin):
            segments_x = 50
            segments_x_end = 50
            segments_end = 50

        points = FineSkin(self.lines).get_points()
        for i in (FineSkin.segments_end, len(points) - 1 - FineSkin.segments_end):
            # Halfway the side, where the ends are well away from the frame
            p1, p2, p3 = points[i - 1 : i + 2, 25]
            d1, d2 = p2 - p1, p3 - p2
            cos = np.dot(d1, d2) / np.linalg.norm(d1) / np.linalg.norm(d2)
            self.assertLess(np.degrees(np.arccos(cos)), 1.5)

    def test_keel(self):
        skin = Skin(self.lines)
        points = skin.get_points()[Skin.segments_end : -Skin.segments_end]
        keel = points[:, 0]
        x, z = np.transpose(self.lines.center_line.to_line())
        np.testing.assert_allclose(keel[:, 2], np.interp(keel[:, 0], x, z), atol=0.01)
        # Frames stay the same and well above the keel, the surface hardly changes
        self.lines.center_line = None
        original = skin.get_points()[Skin.segments_end :]
        frames = skin.frame_rows
        np.testing.assert_allclose(points[frames], original[frames], atol=1e-9)
        above = original[:, :, 2] > keel[:, 2:] + 0.75
        np.testing.assert_allclose(points[above], original[above], atol=3e-3)

    def test_keel_follows_frame(self):
        skin = Skin(self.lines)
        row = Skin.segments_end + skin.frame_rows[20]
        before = skin.get_points()[:, 0, 2]
        frame = self.lines.frames[20]
        for point in (*frame.splines[0].points, frame.splines[1].points[0]):
            point[1] -= 0.1
        frame.update_from_splines()
        change = skin.get_points()[:, 0, 2] - before
        self.assertAlmostEqual(-0.1, change[row])
        self.assertEqual(row, np.argmax(np.abs(change)))
        # Neighbour frames stay where they are
        for i in (-Skin.segments_x, Skin.segments_x):
            self.assertAlmostEqual(0, change[row + i])

    def test_wrong_transom(self):
        self.lines.transom.chines = [1]
        self.assertRaises(ValueError, Skin, self.lines)

    def test_buttocks(self):
        # Heights of the buttock lines in the drawing, which aren't in the lines plan
        xs = (0.1, 0.2, 0.45, 0.8)
        points = Skin(self.lines).get_points()[Skin.segments_end :]
        for y, *heights in BUTTOCKS:
            line = [(row[0, 0], self.get_height(row, y)) for row in points[:20]]
            line = [(x, z) for x, z in line if z is not None]
            zs = np.interp(xs, *np.transpose(line))
            np.testing.assert_allclose(zs, heights, atol=0.02)

    @staticmethod
    def get_height(row, y):
        """Get lowest height where the row has distance y from the center line"""
        above = row[:, 1] > y
        if not above.any():
            return None
        i = int(np.argmax(above))
        return float(np.interp(y, row[i - 1 : i + 1, 1], row[i - 1 : i + 1, 2]))

    def test_waterlines_at_stem(self):
        # The hull gets narrower at a constant rate towards the blunt stem
        points = Skin(self.lines).get_points()
        rows = [row for row in points if 12.5 < row[0, 0] < 13.3]
        for z in (2.0, 2.05, 2.1, 2.15):
            side = [np.interp(z, row[1:45, 2], row[1:45, 1]) for row in rows]
            slopes = np.diff(side) / np.diff([row[0, 0] for row in rows])
            self.assertLess(np.ptp(slopes), 0.1)

    def test_scale_save(self):
        self.lines.scale(2)
        filename = scriptdir / "../output/ends.json"
        self.lines.save(filename)
        original = load_lines_plan(scriptdir / "../data/tally_ho.json")
        loaded = load_lines_plan(filename)
        for name, attribute, factors in (
            ("center_line", "xz", [1, 2]),
            ("transom", "xyz", [1, 2, 2]),
        ):
            points = np.array(getattr(getattr(original, name), attribute))
            scaled = getattr(getattr(loaded, name), attribute)
            np.testing.assert_allclose(scaled, points * factors)
            self.assertEqual(
                getattr(original, name).chines, getattr(loaded, name).chines
            )
