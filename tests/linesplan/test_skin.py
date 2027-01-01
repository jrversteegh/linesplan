import os
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from linesplan import (
    BSpline,
    Frame,
    Gunwale,
    Lines,
    Skin,
    Vertical,
    Waterline,
    load_lines_plan,
)
from linesplan.lines import get_hull_volume, line_distance
from linesplan.triangulation import triangulate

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
    a, b, c = np.asarray(vertices)[np.asarray(faces)].transpose(1, 0, 2)
    return float(np.sum(a * np.cross(b, c))) / 6.0


def get_ratios(points, triangles):
    """Get longest edge divided by height of triangles"""
    a, b, c = points[triangles].transpose(1, 0, 2)
    longest = np.max(
        [np.sum((p - q) ** 2, axis=1) for p, q in ((a, b), (b, c), (c, a))], 0
    )
    return longest / np.linalg.norm(np.cross(b - a, c - a), axis=1)


def get_section(patch, axis, level):
    """Get points where the edges of the triangles cross a plane, in order of height"""
    points, triangles = patch
    edges = np.concatenate((triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]]))
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    crosses = (a[:, axis] - level) * (b[:, axis] - level) < 0
    a, b = a[crosses], b[crosses]
    t = (level - a[:, axis]) / (b[:, axis] - a[:, axis])
    result = a + (b - a) * t[:, None]
    return result[np.argsort(result[:, 2])]


class TestTriangulate(unittest.TestCase):

    def check(self, boundary, inside, area):
        boundary = np.asarray(boundary, dtype=float)
        points = np.concatenate((boundary, np.reshape(inside, (-1, 2))))
        triangles = triangulate(boundary, inside)
        a, b, c = points[triangles].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        areas = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) / 2
        self.assertTrue(np.all(areas > 0))
        self.assertAlmostEqual(area, areas.sum())
        # Every segment of the boundary is the edge of one triangle
        edges = Counter((t[i], t[i - 2]) for t in triangles.tolist() for i in range(3))
        self.assertEqual({1}, set(edges.values()))
        outside = {(i, j) for i, j in edges if (j, i) not in edges}
        count = len(boundary)
        self.assertEqual({(i, (i + 1) % count) for i in range(count)}, outside)

    def test_square(self):
        # With points on straight sides
        boundary = [[0, 0], [1, 0], [2, 0], [2, 2], [1, 2], [0, 2], [0, 1]]
        self.check(boundary, [], 4)
        self.check(boundary, [[1, 1], [1.5, 0.5]], 4)

    def test_concave(self):
        self.check([[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [0, 1]], [[2.5, 0.5]], 5)

    def test_missing_edge(self):
        # Points close to the long edges, that would otherwise connect across these
        boundary = [[0, 0], [4, 0], [4, 1], [2, 0.2], [0, 1]]
        self.check(boundary, [[1, 0.05], [2, 0.05], [3, 0.05]], 2.4)

    def test_crosses_itself(self):
        boundary = np.array([[0, 0], [4, 0], [1, 1], [3, 1], [0, 0.5], [4, 0.5]])
        with self.assertRaises(ValueError):
            triangulate(boundary, [])


class TestSkin(unittest.TestCase):

    def setUp(self):
        self.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.lines.fit_splines()

    def test_follows_frames(self):
        patches = Skin(self.lines).get_patches(has_bulwark=False)
        self.assertEqual(4, len(patches))  # Three sections and the transom
        for i in (1, 3, 10, 22, 35, 43):
            frame = self.lines.frames[i]
            # Right beside the frame, as it isn't clear which edges cross it otherwise
            section = get_section(patches[1], 0, frame.x + 1e-5)
            yz = np.array(frame.yz)[frame.chines[0] : frame.chines[1] + 1]
            y = np.interp(section[:, 2], yz[:, 1], yz[:, 0])
            np.testing.assert_allclose(section[:, 1], y, atol=5e-3)

    def test_follows_changes(self):
        skin = Skin(self.lines)
        frame = self.lines.frames[20]
        before = get_section(skin.get_patches()[1], 0, frame.x)
        frame.splines[1].points[5][0] += 0.2
        frame.update_from_splines()
        after = get_section(skin.get_patches()[1], 0, frame.x)
        change = np.interp(before[:, 2], after[:, 2], after[:, 1]) - before[:, 1]
        self.assertGreater(change.max(), 0.05)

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
        x = self.lines.frames[20].x + 0.1
        expected = get_section(Skin(self.lines).get_patches()[1], 0, x)
        self.lines.frames[20].fit_splines([2, 14, 5])
        section = get_section(Skin(self.lines).get_patches()[1], 0, x)
        y = np.interp(expected[:, 2], section[:, 2], section[:, 1])
        np.testing.assert_allclose(y, expected[:, 1], atol=0.02)

    def test_shape_of_triangles(self):
        for name in ("tally_ho", "grendel_sailer"):
            with self.subTest(name=name):
                lines = load_lines_plan(scriptdir / f"../data/{name}.json")
                lines.fit_splines()
                patches = Skin(lines).get_patches(has_bulwark=False)
                # The stem and keel of the Tally Ho are narrower than the row distance
                if name == "tally_ho":
                    patches = patches[1:]
                # The stem of the Grendel Sailer is only 2 mm wide
                patches = [(p, t[p[t][:, :, 1].max(axis=1) > 2e-3]) for p, t in patches]
                ratios = np.concatenate([get_ratios(*p) for p in patches if len(p[1])])
                self.assertLess(np.mean(ratios > 3), 0.005)
                self.assertLess(ratios.max(), 6)

    def test_horizontal_rows(self):
        # Almost all triangles on the side have one horizontal edge
        points, triangles = Skin(self.lines).get_patches()[1]
        z = points[triangles][:, :, 2]
        rise = np.abs(z - np.roll(z, 1, axis=1)).min(axis=1)
        self.assertGreater(np.mean(rise < 1e-6), 0.9)

    def test_row_distance(self):
        skin = Skin(self.lines)
        counts = []
        for skin.row_distance in (0.2, 0.1):
            counts.append(sum(len(t) for _, t in skin.get_patches(False)))
        self.assertAlmostEqual(4, counts[1] / counts[0], delta=0.6)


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
        vertices, faces = Skin(lines, row_distance=0.1).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))
        # Flat deck when there is none
        for frame in lines.frames:
            frame.splines.pop()
            frame.update_from_splines()
        vertices, faces = Skin(lines, row_distance=0.1).get_mesh()
        self.check_closed(vertices, faces)
        self.assertAlmostEqual(12, get_volume(vertices, faces))

    def test_hulls(self):
        # Grendel has no deck and a sharp bow
        for name in ("tally_ho", "grendel_sailer"):
            with self.subTest(name=name):
                lines = load_lines_plan(scriptdir / f"../data/{name}.json")
                lines.fit_splines()
                lines.center_line = None
                lines.deck_line = None
                lines.gunwale = None
                lines.transom = None
                vertices, faces = Skin(lines).get_mesh()
                self.check_closed(vertices, faces)
                lines.close_frames()
                expected = get_hull_volume(lines.frames)
                volume = get_volume(vertices, faces)
                self.assertAlmostEqual(1, volume / expected, delta=0.01)

    def test_bulb(self):
        # The frames at the bow are on the center line between the bulb and the stem
        lines = Lines()
        necks = [(1, 1), (0.9, 1), (0.5, 0.6), (0.2, 0.3), (0, 0), (0, 0), (0, 0)]
        bulbs = [1.5, 1.5, 1.4, 1.2, 1, 0.8, 0.5]
        for x, ((bottom, top), width) in enumerate(zip(necks, bulbs)):
            frame = Frame(x=x)
            height = max(2.5, 0.8 * x - 0.7)
            frame.splines = [
                BSpline([[0, 0], [width, 0], [width, 2], [bottom, 2]]),
                BSpline([[bottom, 2], [top, height]]),
                BSpline([[top, height], [top + 1, 6]]),
            ]
            frame.update_from_splines()
            lines.frames.append(frame)
        skin = Skin(lines, row_distance=0.15)
        skin.get_mesh()  # Fails when the mesh isn't closed
        for points, triangles in skin.get_patches():
            self.assertTrue(np.all(points[triangles, 1].max(axis=1) > 0))


class TestBulb(ClosedMeshTest):
    """Hull with a center line that turns back between the frames, at a bulb"""

    def test_center_line(self):
        lines = load_lines_plan(scriptdir / "../data/smit_singapore.json")
        skin = Skin(lines)
        self.check_closed(*skin.get_mesh())
        # Points on the edges where the surface ends on the center line
        steps = np.linspace(0, 1, 20)[:, None, None]
        ends = []
        for points, triangles in skin.get_patches()[: skin._get_side_count()]:
            edges = points[triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)]
            edges = edges[np.all(edges[:, :, 1] == 0, axis=1)][:, :, [0, 2]]
            ends += (
                (edges[:, 0] * (1 - steps) + edges[:, 1] * steps)
                .reshape(-1, 2)
                .tolist()
            )
        bottom, _ = lines.center_line.split_deck()
        line = np.array(bottom.to_line())
        lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
        lengths = np.concatenate(([0.0], np.cumsum(lengths)))
        at = np.arange(0.0, lengths[-1], 0.02)
        line = np.column_stack([np.interp(at, lengths, c) for c in line.T])
        for part, low, high in (("skeg", -0.6, 0.2), ("bulb and stem", 64, 69)):
            with self.subTest(part=part):
                points, others = (
                    p[(p[:, 0] > low) & (p[:, 0] < high)]
                    for p in (np.array(ends), line)
                )
                distances = np.linalg.norm(points[:, None] - others, axis=2)
                self.assertLess(distances.min(axis=0).max(), 0.05)
                self.assertLess(distances.min(axis=1).max(), 0.05)


class TestCut(unittest.TestCase):

    def setUp(self):
        # Half of a round hull with a keel and a deck
        self.lines = Lines()
        angles = np.linspace(0, np.pi / 2, 40)
        for x in range(6):
            yz = np.column_stack((0.1 + np.sin(angles), 1 - np.cos(angles)))
            frame = Frame([[0.0, 0.0], *yz.tolist(), [0.0, 1.1]], x=x)
            frame.chines = [1, 40]
            self.lines.frames.append(frame)

    def test_frame(self):
        frame = Skin(self.lines).get_frame(2.3)
        self.assertEqual(2.3, frame.x)
        self.assertEqual(2, len(frame.chines))
        expected = self.lines.frames[0]
        self.assertLess(line_distance(expected.yz, frame.yz), 1e-3)
        for c1, c2 in zip([0, *expected.chines, -1], [0, *frame.chines, -1]):
            np.testing.assert_allclose(frame.yz[c2], expected.yz[c1], atol=1e-6)
        for x in (-1, 6):
            self.assertRaises(ValueError, Skin(self.lines).get_frame, x)

    def test_open_frame(self):
        for frame in self.lines.frames:
            frame.yz, frame.chines = frame.yz[1:-1], []
        frame = Skin(self.lines).get_frame(2.3)
        self.assertEqual([], frame.chines)
        self.assertLess(line_distance(self.lines.frames[0].yz, frame.yz), 1e-3)

    def test_waterline(self):
        waterline = Skin(self.lines).get_waterline(0.4)
        self.assertEqual(0.4, waterline.z)
        xs, ys = np.transpose(waterline.points)
        self.assertEqual([0, 5], [xs[0], xs[-1]])
        np.testing.assert_allclose(ys, 0.1 + np.sqrt(1 - 0.6**2), atol=2e-3)
        # Through the deck, but not the side
        self.assertRaises(ValueError, Skin(self.lines).get_waterline, 1.05)

    def test_vertical(self):
        vertical = Skin(self.lines).get_vertical(0.7)
        self.assertEqual(0.7, vertical.y)
        xs, zs = np.transpose(vertical.points)
        self.assertEqual([0, 5], [xs[0], xs[-1]])
        # On the bottom instead of the deck
        np.testing.assert_allclose(zs, 1 - np.sqrt(1 - 0.6**2), atol=2e-3)
        self.assertRaises(ValueError, Skin(self.lines).get_vertical, 1.2)


class TestEnds(ClosedMeshTest):

    def setUp(self):
        self.lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        self.lines.fit_splines()
        self.lines.gunwale = None

    def test_mesh(self):
        center_line, transom = self.lines.center_line, self.lines.transom
        deck_line = self.lines.deck_line
        volumes = []
        for ends in (
            (None, None, None),
            (center_line, None, None),
            (None, None, transom),
            (center_line, None, transom),
            (center_line, deck_line, transom),
        ):
            self.lines.center_line, self.lines.deck_line, self.lines.transom = ends
            vertices, faces = Skin(self.lines).get_mesh()
            self.check_closed(vertices, faces)
            volumes.append(get_volume(vertices, faces))
        self.assertEqual(min(volumes), volumes[0])
        self.assertEqual(max(volumes), volumes[-1])

    def test_bulge_at_end(self):
        # Last frame that is on the center line, except for a part of it
        lines = load_lines_plan(scriptdir / "../data/grendel_sailer.json")
        lines.fit_splines()
        lines.frames[-1].splines[0].points[3][0] = 0.08
        lines.frames[-1].update_from_splines()
        self.check_closed(*Skin(lines, row_distance=0.1).get_mesh())

    def test_not_closed(self):
        # Frame that crosses itself
        points = self.lines.frames[10].splines[1].points
        points[1:-1] = points[-2:0:-1]
        self.lines.frames[10].update_from_splines()
        self.assertRaises(ValueError, Skin(self.lines, row_distance=0.2).get_mesh)

    def get_stem(self):
        """Get half width, x and z of the points on the edge of the stem face"""
        points, _ = Skin(self.lines).get_patches()[0]
        points = points[points[:, 0] > self.lines.frames[-1].x + 1e-3]
        bottom, _ = self.lines.center_line.split_deck()
        stem = np.array(bottom.to_line())
        stem = stem[stem[:, 0] > self.lines.frames[-2].x]
        # All points are at the same position as the center line, seen from the side
        distances = np.linalg.norm(points[:, None, ::2] - stem[None], axis=2)
        self.assertLess(distances.min(axis=1).max(), 0.03)
        return points[points[:, 1] > 1e-6]

    def test_chine_to_deck_line(self):
        width = self.lines.frames[-1].yz[1][0]
        edge = self.get_stem()
        np.testing.assert_allclose(edge[:, 1], width, atol=2e-3)
        top = self.lines.deck_line.xyz[-2]
        self.assertAlmostEqual(width, top[1])
        self.assertLess(np.linalg.norm(edge - top, axis=1).min(), 1e-9)

    def test_chine_to_end_of_deck_line(self):
        self.lines.deck_line = None
        edge = self.get_stem()
        self.assertGreater(edge[:, 2].max(), 3.5)
        order = np.argsort(edge[:, 2])
        self.assertTrue(np.all(np.diff(edge[order, 1]) < 1e-3))
        self.assertLess(edge[order[-1], 1], 3e-3)

    def test_chine_to_center_line(self):
        center_line = self.lines.center_line
        index = center_line.chines[-1] - 2
        center_line.add_chine(index)
        z = center_line.xz[index][1]
        self.assertLess(self.get_stem()[:, 2].max(), z)
        self.check_closed(*Skin(self.lines).get_mesh())

    def test_deck_line(self):
        # Points between the frames and beyond them
        patch = Skin(self.lines).get_patches()[2]
        line = np.array(self.lines.deck_line.to_line())
        for x in (0.45, 7.0, 13.25, 13.6, 13.75):
            section = get_section(patch, 0, x)
            edge = section[np.argmax(section[:, 1])]
            for axis in (1, 2):
                expected = np.interp(x, line[:, 0], line[:, axis])
                self.assertAlmostEqual(expected, edge[axis], delta=3e-3)
        # Half width of the deck in the drawing
        self.assertAlmostEqual(0.138, np.interp(13.613, *line[:, :2].T), delta=5e-3)

    def test_transom(self):
        points, _ = Skin(self.lines).get_patches()[-1]
        for point in (0, self.lines.transom.chines[1], -1):
            point = self.lines.transom.xyz[point]
            if point[0] < 0:
                self.assertLess(np.linalg.norm(points - point, axis=1).min(), 1e-9)
        # The transom of the Tally Ho is flat, but not vertical
        a = np.column_stack((points[:, 2], np.ones(len(points))))
        (slope, start), *_ = np.linalg.lstsq(a, points[:, 0], rcond=None)
        self.assertAlmostEqual(-1405 / 3700, slope, delta=1e-3)
        np.testing.assert_allclose(a @ [slope, start], points[:, 0], atol=1e-3)

    def test_normals_at_stern(self):
        # The direction of the surface changes gradually
        points, triangles = Skin(self.lines).get_patches()[1]
        a, b, c = points[triangles].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        owners = {}
        angles = []
        for i, triangle in enumerate(triangles.tolist()):
            for j in range(3):
                other = owners.setdefault(frozenset((triangle[j], triangle[j - 1])), i)
                if other != i and a[i, 0] < 1.2:
                    angles.append(np.dot(normals[i], normals[other]))
        angles = np.degrees(np.arccos(np.clip(angles, -1, 1)))
        self.assertGreater(len(angles), 1000)
        self.assertLess(np.max(angles), 10)
        self.assertLess(np.percentile(angles, 99), 7)

    def test_buttocks(self):
        # Heights of the buttock lines in the drawing, which aren't in the lines plan
        xs = (0.1, 0.2, 0.45, 0.8)
        patch = Skin(self.lines).get_patches()[1]
        for y, *heights in BUTTOCKS:
            section = get_section(patch, 1, y)
            section = section[section[:, 0] < 1.5]
            section = section[np.argsort(section[:, 0])]
            z = np.interp(xs, section[:, 0], section[:, 2])
            np.testing.assert_allclose(z, heights, atol=0.02)

    def test_keel(self):
        bottom, _ = self.lines.center_line.split_deck()
        x, z = np.transpose(bottom.to_line())
        points, _ = Skin(self.lines).get_patches()[0]
        first, last = self.lines.frames[0].x, self.lines.frames[-1].x
        is_keel = (points[:, 1] == 0) & (points[:, 0] > first) & (points[:, 0] < last)
        keel = points[is_keel]
        self.assertGreater(len(keel), 100)
        np.testing.assert_allclose(keel[:, 2], np.interp(keel[:, 0], x, z), atol=0.01)

    def test_keel_follows_frame(self):
        skin = Skin(self.lines)
        frame = self.lines.frames[20]
        for point in (*frame.splines[0].points, frame.splines[1].points[0]):
            point[1] -= 0.1
        frame.update_from_splines()
        points, _ = skin.get_patches()[0]
        keel = points[points[:, 1] == 0]
        keel = keel[np.argsort(keel[:, 0])]
        for i in (19, 20, 21):
            frame = self.lines.frames[i]
            z = np.interp(frame.x, keel[:, 0], keel[:, 2])
            self.assertAlmostEqual(frame.yz[0][1], z, delta=5e-3)

    def test_deck_follows_center_line(self):
        center_line = self.lines.center_line
        # Points beyond the frames and a point between them
        center_line.insert(center_line.chines[-1] + 1, [13.65, 3.65])
        center_line.insert(len(center_line) - 1, [-0.2, 3.36])
        center_line.insert(center_line.chines[-1] + 22, [7.47, 3.35])
        self.lines.frames[10].splines[-1].points[-1][1] += 0.05
        self.lines.frames[10].update_from_splines()
        self.assertTrue(np.all(np.diff(np.array(center_line.xz[50:])[:, 0]) < 0))
        skin = Skin(self.lines)
        points, _ = skin.get_patches()[2]
        points = points[points[:, 1] == 0]
        points = points[np.argsort(points[:, 0])]
        _, deck = center_line.split_deck()
        x, z = np.transpose(deck.to_line())[:, ::-1]
        np.testing.assert_allclose(
            points[:, 2], np.interp(points[:, 0], x, z), atol=2e-3
        )
        self.assertLess(points[0, 0], -0.44)
        self.assertGreater(points[-1, 0], 13.85)
        self.check_closed(*skin.get_mesh())

    def test_wrong_transom(self):
        self.lines.transom.chines = [1]
        self.assertRaises(ValueError, Skin, self.lines)

    def test_scale_save(self):
        self.lines.scale(2)
        filename = scriptdir / "../output/ends.json"
        self.lines.save(filename)
        original = load_lines_plan(scriptdir / "../data/tally_ho.json")
        loaded = load_lines_plan(filename)
        for name, attribute, factors in (
            ("center_line", "xz", [1, 2]),
            ("deck_line", "xyz", [1, 2, 2]),
            ("transom", "xyz", [1, 2, 2]),
        ):
            points = np.array(getattr(getattr(original, name), attribute))
            scaled = getattr(getattr(loaded, name), attribute)
            np.testing.assert_allclose(scaled, points * factors)
            self.assertEqual(
                getattr(original, name).chines, getattr(loaded, name).chines
            )


class TestBulwark(ClosedMeshTest):

    def setUp(self):
        # A box of 8 x 2 x 1
        self.lines = Lines()
        for x in (0, 2, 4, 6, 8):
            frame = Frame([[0, 0], [1, 0], [1, 1], [0, 1]], x=x)
            frame.chines = [1, 2]
            self.lines.add_frame(frame)
        self.lines.gunwale = Gunwale([[0, 1, 1.4], [8, 1, 1.4]], 0.1, 0.05)
        # Of the cross section on one side: the wall and the wider part of the gunwale
        self.area = 0.4 * 0.05 + 0.05**2

    def get_mesh(self, lines=None, size=0.1):
        """Get mesh, which is always closed, and the volume of the bulwark"""
        lines = lines or self.lines
        vertices, faces = Skin(lines, size).get_mesh()
        self.check_closed(vertices, faces)
        gunwale, lines.gunwale = lines.gunwale, None
        volume = get_volume(vertices, faces) - get_volume(*Skin(lines, size).get_mesh())
        lines.gunwale = gunwale
        return np.array(vertices), volume

    def test_shape(self):
        vertices, volume = self.get_mesh()
        self.assertAlmostEqual(2 * 8 * self.area, volume)
        np.testing.assert_allclose(vertices.max(axis=0), [8, 1, 1.4])
        corners = {(y, z) for y, z in vertices[vertices[:, 2] > 1.01][:, 1:].round(6)}
        expected = {(1, 1.4), (0.9, 1.4), (0.9, 1.35), (0.95, 1.35)}
        self.assertEqual(expected | {(-y, z) for y, z in expected}, corners)
        # The deck ends at the bulwark
        deck = vertices[(vertices[:, 2] == 1) & (np.abs(vertices[:, 1]) < 0.999)]
        self.assertAlmostEqual(0.95, deck[:, 1].max())

    def test_narrow(self):
        """Gunwale that isn't wider than the bulwark"""
        for width, area in ((0.05, 0.02), (0.02, 0.02 - 0.03 * 0.05)):
            self.lines.gunwale.width = width
            self.assertAlmostEqual(2 * 8 * area, self.get_mesh()[1])

    def test_slope(self):
        """The thickness is perpendicular to the wall"""
        gunwale = self.lines.gunwale
        gunwale.points, gunwale.width = [[0, 1.3, 1.4], [8, 1.3, 1.4]], 0.0625
        self.assertAlmostEqual(2 * 8 * 0.0625 * 0.4, self.get_mesh()[1])

    def test_low(self):
        """Gunwale that isn't higher above the deck than its own height"""
        self.lines.gunwale.points = [[0, 1, 1.03], [8, 1, 1.03]]
        self.assertAlmostEqual(2 * 8 * 0.1 * 0.03, self.get_mesh()[1])

    def test_stern(self):
        """Gunwale that continues to the center line at the stern"""
        gunwale = self.lines.gunwale
        points = [[0, 0, 1.4], [0, 1, 1.4], [8, 1, 1.4]]
        gunwale.chines = [1]
        wall = 0.35 * 0.05 * (2 * 8 + 1.9)
        for gunwale.points in (points, points[::-1]):
            vertices, volume = self.get_mesh()
            self.assertAlmostEqual(wall + 0.05 * 0.1 * (2 * 8 + 1.8), volume)
            center = vertices[(vertices[:, 1] == 0) & (vertices[:, 0] < 1)]
            actual = {(x, z) for x, _, z in center.round(6) if z > 1}
            self.assertEqual({(0, 1.4), (0.1, 1.4), (0.1, 1.35), (0.05, 1.35)}, actual)
        # Higher in the middle and with a slope
        gunwale.points = [[-0.3, 0, 1.6], [-0.2, 0.5, 1.5], [-0.1, 1, 1.4], [8, 1, 1.4]]
        gunwale.chines = [2]
        vertices, _ = self.get_mesh()
        self.assertAlmostEqual(-0.3, vertices[:, 0].min())
        self.assertAlmostEqual(1.6, vertices[:, 2].max())

    def test_short(self):
        for points in ([[3, 1, 1.4], [6.123, 1, 1.4]], [[6.123, 1, 1.4], [3, 1, 1.4]]):
            self.lines.gunwale.points = points
            vertices, volume = self.get_mesh()
            self.assertAlmostEqual(2 * 3.123 * self.area, volume)
            xs = vertices[vertices[:, 2] > 1.01][:, 0]
            np.testing.assert_allclose([xs.min(), xs.max()], [3, 6.123])

    def test_long(self):
        """Ends that aren't exactly above those of the deck"""
        self.lines.gunwale.points = [[-0.2, 1, 1.4], [8.3, 1, 1.4]]
        vertices, volume = self.get_mesh()
        self.assertAlmostEqual(2 * 8.25 * self.area, volume, delta=3e-3)
        self.assertAlmostEqual(8.5, np.ptp(vertices[:, 0]))

    def test_corner(self):
        """A chine of the gunwale is exactly in the mesh"""
        gunwale = self.lines.gunwale
        gunwale.points = [
            [0, 1, 1.4],
            [3.21, 1, 1.4],
            [3.21 + 1e-3, 1, 1.2],
            [8, 1, 1.2],
        ]
        gunwale.chines = [1, 2]
        vertices, _ = self.get_mesh()
        for point in gunwale.points:
            distances = np.linalg.norm(vertices - point, axis=1)
            self.assertLess(distances.min(), 1e-6)

    def test_without_deck(self):
        """The flat deck that closes the hull also gets a bulwark"""
        for frame in self.lines.frames:
            frame.yz, frame.chines = frame.yz[:-1], [1]
        self.assertAlmostEqual(2 * 8 * self.area, self.get_mesh()[1])

    def test_other_lines(self):
        """New lines don't depend on the bulwark"""
        skin = Skin(self.lines, 0.1)
        frame = skin.get_frame(3)
        self.assertEqual(2, len(frame.chines))
        self.assertLess(line_distance(self.lines.frames[0].yz, frame.yz), 1e-9)
        self.assertRaises(ValueError, skin.get_waterline, 1.2)
        self.assertEqual(
            len(skin.get_patches()) - 1, len(skin.get_patches(has_bulwark=False))
        )

    def test_impossible(self):
        self.lines.gunwale.points = [[0, 1, 1.4], [4, 1, 0.8], [8, 1, 1.4]]
        with self.assertRaisesRegex(ValueError, "Gunwale is below"):
            Skin(self.lines, 0.1).get_mesh()
        self.lines.gunwale.points = [[10, 1, 1.4], [12, 1, 1.4]]
        with self.assertRaisesRegex(ValueError, "Gunwale should be above"):
            Skin(self.lines, 0.1).get_mesh()
        # Inside the other side of the bulwark
        self.lines.gunwale = Gunwale([[0, 0, 1.4], [0, 1, 1.4], [8, 1, 1.4]], 1.1, 0.05)
        self.lines.gunwale.chines = [1]
        with self.assertRaisesRegex(ValueError, "too thick"):
            Skin(self.lines, 0.1).get_mesh()
        # Closed frame without a corner at the deck
        self.lines.gunwale.points = [[0, 1, 1.4], [8, 1, 1.4]]
        for frame in self.lines.frames:
            frame.chines = []
        with self.assertRaisesRegex(ValueError, "frames with a deck"):
            Skin(self.lines, 0.1).get_mesh()

    def test_bow(self):
        """Both sides meet at the bow"""
        lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        lines.fit_splines()
        gunwale = lines.gunwale
        self.assertEqual((0.15, 0.1), (gunwale.width, gunwale.bulwark_thickness))
        line = np.array(gunwale.xyz)
        # The stern continues the flat transom
        stern = line[: gunwale.chines[0] + 1]
        bottom, *_, top = np.array(lines.transom.xyz)
        slope = (top - bottom)[0] / (top - bottom)[2]
        expected = top[0] + (stern[:, 2] - top[2]) * slope
        np.testing.assert_allclose(stern[:, 0], expected, atol=1e-3)
        edge = np.array([frame.yz[frame.get_deck_index()] for frame in lines.frames])
        height = np.mean(line[len(stern) : -1, 2] - edge[:, 1])
        length = 2 * np.hypot(*np.diff(line[:, :2], axis=0).T).sum()
        # The last one is thinner than half the width of the stem
        for width, thickness in ((0.15, 0.1), (0.05, 0.05), (0.03, 0.05), (0.01, 0.01)):
            with self.subTest(width=width, thickness=thickness):
                gunwale.width, gunwale.bulwark_thickness = width, thickness
                vertices, volume = self.get_mesh(lines, 0.08)
                area = height * thickness + (width - thickness) * thickness
                self.assertAlmostEqual(1, volume / (length * area), delta=0.07)
                self.assertAlmostEqual(line[:, 2].max(), vertices[:, 2].max())
                self.assertAlmostEqual(line[:, 0].min(), vertices[:, 0].min())


class TestFollowCurves(unittest.TestCase):
    """Waterlines and verticals with another shape than the frames between these"""

    ROUND = [[0, 0], [0.5, 0.05], [1, 0.3], [1.2, 0.6], [1.3, 1]]
    HARD = [[0, 0], [1, 0.3], [1.3, 1], [0, 1.05]]

    def create(self, points, chines=()):
        """Create a hull of frames with a distance of 2"""
        lines = Lines()
        for x in range(5):
            width = 1 - 0.1 * (x - 2) ** 2
            frame = Frame([[y * width, z] for y, z in points], x=2 * x)
            frame.chines = list(chines)
            frame.fit_splines()
            lines.add_frame(frame)
        return lines

    def add_bulge(self, lines, curve, axis):
        """Add curve with a bulge at x = 3, between two frames"""
        points = np.array(curve.points)
        points[:, 1] += 0.1 * axis * np.exp(-(((points[:, 0] - 3) / 0.4) ** 2))
        curve.points = points[::3].tolist()
        curve.chines = []
        curve.fit_splines(1e-4)
        add = lines.add_waterline if axis > 0 else lines.add_vertical
        add(curve)

    def check_follows(self, lines, curve, delta=4e-3):
        """Check the surface in the plane of a curve"""
        skin = Skin(lines, 0.05)
        if isinstance(curve, Waterline):
            actual = skin.get_waterline(curve.z)
        else:
            actual = skin.get_vertical(curve.y)
        xs = np.linspace(0.2, 7.8, 77)
        values = [
            np.interp(xs, *np.transpose(line.to_line())) for line in (curve, actual)
        ]
        np.testing.assert_allclose(*values, atol=delta)
        return skin

    def check_closed(self, skin, lines):
        vertices, faces = skin.get_mesh()
        self.assertGreater(get_volume(vertices, faces), 0)
        # Goes through the frames
        without = Lines()
        without.frames = lines.frames
        without = Skin(without, skin.row_distance)
        for frame in lines.frames[1:-1]:
            s1, s2 = (s.get_frame(frame.x + 1e-6).yz for s in (without, skin))
            self.assertLess(line_distance(s1, s2), 1e-3)

    def test_waterline(self):
        for points, chines in ((self.ROUND, []), (self.HARD, [1, 2])):
            with self.subTest(chines=chines):
                lines = self.create(points, chines)
                before = Skin(lines, 0.05).get_waterline(0.6)
                waterline = Skin(lines, 0.05).get_waterline(0.6)
                self.add_bulge(lines, waterline, 1)
                skin = self.check_follows(lines, waterline)
                self.check_closed(skin, lines)
                # Only between the two frames and less at another height
                y1, y2 = (
                    np.interp([1, 3, 5], *np.transpose(line.points))
                    for line in (before, skin.get_waterline(0.6))
                )
                np.testing.assert_allclose([0, 0.1, 0], y2 - y1, atol=4e-3)
                y1, y2 = (
                    np.interp(3, *np.transpose(skin.get_waterline(0.8).points))
                    for skin in (Skin(self.create(points, chines), 0.05), skin)
                )
                self.assertTrue(0.01 < y2 - y1 < 0.08)
                # A new frame has the same shape
                frame = skin.get_frame(3)
                side = frame.yz[: frame.chines[-1] + 1] if chines else frame.yz
                y = np.interp(0.6, *np.transpose(side)[::-1])
                self.assertAlmostEqual(
                    np.interp(3, *np.transpose(waterline.points)), y, delta=5e-3
                )

    def test_vertical(self):
        lines = self.create(self.ROUND)
        vertical = Skin(lines, 0.05).get_vertical(0.4)
        self.add_bulge(lines, vertical, -1)
        self.check_closed(self.check_follows(lines, vertical), lines)

    def test_both(self):
        """A waterline and vertical that move in the same direction"""
        lines = self.create(self.ROUND)
        skin = Skin(lines, 0.05)
        curves = skin.get_waterline(0.6), skin.get_vertical(0.4)
        for curve, axis in zip(curves, (1, -1)):
            self.add_bulge(lines, curve, axis)
        for curve in curves:
            self.check_closed(self.check_follows(lines, curve), lines)

    def test_no_change(self):
        """Curves that don't matter"""
        lines = self.create(self.ROUND)
        expected = np.array(Skin(lines, 0.1).get_mesh()[0])
        above, without = Waterline([[0, 1], [8, 1]], 3), Waterline(
            [[0, 1], [8, 2]], 0.5
        )
        beyond = Waterline([[20, 1], [30, 1]], 0.5)
        wide = Vertical([[0, 0.5], [8, 0.5]], 5)
        for curve in (above, beyond, wide):
            curve.fit_splines()
        lines.waterlines, lines.verticals = [above, without, beyond], [wide]
        np.testing.assert_allclose(Skin(lines, 0.1).get_mesh()[0], expected)
        # Partly outside the hull
        for y in (1.1, 1.25, 1.35, 2):
            vertical = Vertical([[0, 0.5], [8, 0.5]], y)
            vertical.fit_splines()
            lines.verticals = [vertical]
            points = np.array(Skin(lines, 0.05).get_mesh()[0])
            self.assertLess(np.abs(points[:, 1]).max(), 1.31)
            self.assertLess(points[:, 2].max(), 1.01)
        lines.verticals = [wide]
        # Or are on the surface already
        waterline = Skin(lines, 0.05).get_waterline(0.6)
        waterline.fit_splines(1e-5)
        lines.waterlines = [waterline]
        for (p1, _), (p2, _) in zip(
            Skin(self.create(self.ROUND), 0.1).get_patches(),
            Skin(lines, 0.1).get_patches(),
        ):
            self.assertEqual(p1.shape, p2.shape)
            np.testing.assert_allclose(p1, p2, atol=1e-3)

    def test_bow(self):
        """Between the last frame and the stem"""
        lines = load_lines_plan(scriptdir / "../data/tally_ho.json")
        lines.fit_splines()
        skin = Skin(lines)
        waterline = skin.get_waterline(3.0)
        points = np.array(waterline.points)
        bow = (points[:, 0] - lines.frames[-1].x) / (points[-1, 0] - lines.frames[-1].x)
        points[:, 1] += np.where(bow > 0, 0.05 * np.sin(np.pi * bow) ** 2, 0)
        curve = Waterline(points[::2].tolist() + points[-1:].tolist(), 3.0)
        curve.points = [
            p for i, p in enumerate(curve.points) if p != curve.points[i - 1]
        ]
        curve.fit_splines(1e-5)
        lines.add_waterline(curve)
        x = lines.frames[-1].x + 0.5 * (points[-1, 0] - lines.frames[-1].x)
        before, wanted, after = (
            np.interp(x, *np.transpose(line.points))
            for line in (waterline, curve, Skin(lines).get_waterline(3.0))
        )
        self.assertGreater(wanted - before, 0.04)
        self.assertAlmostEqual(wanted, after, delta=3e-3)
        vertices, faces = Skin(lines).get_mesh()
        self.assertGreater(get_volume(vertices, faces), 0)
