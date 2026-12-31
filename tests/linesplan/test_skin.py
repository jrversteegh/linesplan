import os
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from linesplan import BSpline, Frame, Lines, Skin, load_lines_plan
from linesplan.lines import get_hull_volume

scriptdir = Path(os.path.dirname(os.path.realpath(__file__)))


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
        self.lines.frames[20].splines[1].points[5] = [2.5, 1.5]
        change = np.abs(skin.get_surfaces()[1] - before).max(axis=(1, 2))
        self.assertAlmostEqual(20 * Skin.segments_x, np.argmax(change), delta=2)

    def test_no_surface(self):
        frames = self.lines.frames
        self.assertRaises(ValueError, Skin, frames[:1])
        self.assertRaises(ValueError, Skin, frames[::-1])
        frames[3].fit_splines([2, 8, 4])
        self.assertRaises(ValueError, Skin, frames)


class TestMesh(unittest.TestCase):

    def check_closed(self, vertices, faces):
        # In a closed mesh, every edge is used once in either direction
        edges = Counter(e for f in faces for e in zip(f, f[1:] + f[:1]))
        self.assertEqual({1}, set(edges.values()))
        self.assertTrue(all((b, a) in edges for a, b in edges))
        self.assertEqual(set(range(len(vertices))), {v for f in faces for v in f})
        # No holes through the hull
        self.assertEqual(2, len(vertices) - len(edges) // 2 + len(faces))

    def test_box(self):
        lines = Lines()
        for x in (0, 1, 3):
            frame = Frame(x=x)
            frame.splines = [
                BSpline([[0, 0], [1, 0]]),
                BSpline([[1, 0], [1, 2]]),
                BSpline([[1, 2], [0, 2]]),
            ]
            lines.frames.append(frame)
        vertices, faces = Skin(lines.frames).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))
        # Flat deck when there is none
        for frame in lines.frames:
            frame.splines.pop()
        vertices, faces = Skin(lines.frames).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))

    def test_hulls(self):
        # Grendel has no deck and a sharp bow
        for name in ("tally_ho", "grendel_sailer"):
            with self.subTest(name=name):
                lines = load_lines_plan(scriptdir / f"../data/{name}.json")
                lines.fit_splines()
                vertices, faces = Skin(lines.frames).get_mesh()
                self.check_closed(vertices, faces)
                lines.close_frames()
                expected = get_hull_volume(lines.frames)
                volume = get_volume(vertices, faces)
                self.assertAlmostEqual(1, volume / expected, delta=0.01)
