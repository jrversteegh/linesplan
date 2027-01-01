"""Hull surface through the frames, guided by waterlines and verticals"""

import numpy as np
from scipy import interpolate
from scipy.spatial import cKDTree

from .bulwark import Bulwark
from .lines import Frame, Vertical, Waterline, get_branch
from .offsets import Offsets
from .triangulation import triangulate

X, Y, Z = range(3)


class Skin:
    """Surface through the frames of a lines plan

    The surface consists of triangles between points on waterlines, where the hull is
    steep, and on verticals, where it is flat. These curves cross the frames and end at
    the edges of the hull. Chines are edges as well, so all frames need to have the same
    number of chines.

    Between the frames, the surface follows the waterlines and verticals of the lines plan
    that have splines.

    If the lines plan has a center line, the bottom of the surface follows it between
    the frames, also where it turns back, like at a bulb. The deck does the same when the
    center line continues along the deck.
    Beyond the first and last frame, the surface continues to the transom and the center
    line, if the lines plan has these. On the center line, the lowest chines end at the
    chines of the center line, the next at the chines of the deck line and others where
    the deck line ends.

    With a gunwale, there is a bulwark on the edge of the deck.
    """

    # Number of segments of the edges between two frames and beyond the frames
    segments_x = 16
    segments_end = 64

    # Points on the end of the hull closer than this to the frame, are on the frame
    tolerance = 1e-3

    # The surface follows waterlines, unless it is flatter than this (sine of the angle)
    min_steepness = 0.42

    # Number of rows over which offsets of chines disappear at the ends of the hull
    rows_end = 8

    def __init__(self, lines, row_distance=None):
        """Create skin

        :param lines: Lines plan
        :param row_distance: Distance between waterlines and between the points on these.
            By default, there are 250 in the length of the hull
        :raises ValueError: When there is no surface through the frames
        """
        frames = lines.frames
        xs = np.array([frame.x for frame in frames])
        if len(xs) < 2 or np.any(np.diff(xs) <= 0.0):
            raise ValueError("Need at least two frames, in order of x position")
        count = len(frames[0].chines)
        if any(len(frame.chines) != count for frame in frames):
            raise ValueError("Frames don't have the same number of chines")
        if lines.transom and len(lines.transom.chines) != count:
            raise ValueError("Transom and frames don't have the same number of chines")

        self.lines = lines
        self.row_distance = row_distance or float(np.ptp(xs)) / 250
        self._frame_xs = xs
        self._set_rows()

    def _set_rows(self):
        """Set x positions at which to calculate the edges between the frames"""
        xs = self._frame_xs
        n = self.segments_x
        self._xs = np.interp(np.arange((len(xs) - 1) * n + 1) / n, range(len(xs)), xs)
        self._frame_rows = np.arange(len(xs)) * n
        # Move rows to where the center line has a corner or turns back
        if self.lines.center_line:
            others = np.setdiff1d(np.arange(len(self._xs)), self._frame_rows)
            points = self.lines.center_line.xz
            stops = [points[c][0] for c in self.lines.center_line.chines]
            bottom, _ = self.lines.center_line.split_deck()
            for branch in self._get_branches(bottom.to_line()):
                stops += branch[[0, -1], 0].tolist()
            for x in stops:
                if xs[0] < x < xs[-1] and np.abs(xs - x).min() > self.tolerance:
                    i = others[np.argmin(np.abs(self._xs[others] - x))]
                    if self._xs[i - 1] < x < self._xs[i + 1]:
                        self._xs[i] = x

        spline = interpolate.make_interp_spline(
            xs, np.eye(len(xs)), k=min(3, len(xs) - 1)
        )
        self._lengthwise = spline(self._xs)
        self._end_slopes = spline(xs[[0, -1]], nu=1)

    def get_mesh(self):
        """Get closed mesh of the hull

        The mesh has both sides of the hull. Without transom or center line, there are
        flat faces at the first and last frame. When the frames have no deck, a flat
        deck closes the hull.

        :return: Tuple of vertices and faces: a list of 3D points and a list with lists
            of vertex indices, counterclockwise when viewed from the outside
        :raises ValueError: When the shape of the frames doesn't allow a closed mesh
        """
        vertices, faces, count = [], [], 0
        for points, triangles in self.get_patches():
            vertices += [points, points * [1.0, -1.0, 1.0]]
            faces += [triangles + count, triangles[:, ::-1] + count + len(points)]
            count += 2 * len(points)
        # Both sides and adjacent patches share the vertices on their edges. Adding zero
        # makes negative zeros positive
        vertices, index = np.unique(
            np.concatenate(vertices) + 0.0, axis=0, return_inverse=True
        )
        faces = index.reshape(-1)[np.concatenate(faces)]

        # Remove triangles without area and those that are the same on both sides
        corners = np.sort(faces, axis=1)
        faces = faces[np.all(np.diff(corners, axis=1) > 0, axis=1)]
        _, index, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        faces = faces[counts[index.reshape(-1)] == 1]
        # In a closed mesh, every edge is used once in either direction
        edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
        keys = np.sort(edges @ [len(vertices), 1])
        opposite = np.sort(edges @ [1, len(vertices)])
        if np.any(np.diff(keys) == 0) or np.any(keys != opposite):
            raise ValueError("Surface isn't closed")
        used, faces = np.unique(faces, return_inverse=True)
        return vertices[used].tolist(), faces.reshape(-1, 3).tolist()

    def get_patches(self, has_bulwark=True):
        """Get list with the parts of the surface on one side of the hull

        There is a patch for each section of the frames, one for each flat end and one for
        the bulwark.
        Adjacent patches have the same points on the edge between them.

        :param has_bulwark: Whether to include the bulwark, if there is a gunwale
        :return: List of tuples of arrays: points and triangles, which are three indices
            of points, counterclockwise when viewed from the outside
        """
        sections, others = self._get_patches(has_bulwark and bool(self.lines.gunwale))
        # There is no surface where both sides are on the center line, like between a
        # bulb and the stem
        return [
            (points, triangles[np.any(points[triangles, Y] != 0.0, axis=1)])
            for points, triangles in (*sections.values(), *others)
        ]

    def get_frame(self, x):
        """Get a frame by cutting the surface

        It has the same number of chines as the other frames and as many points as
        necessary to follow the surface.

        :param x: Position, which can't be that of a frame
        :raises ValueError: When a section of the frame would be missing
        """
        sections, _ = self._get_patches()
        nearest = self.lines.frames[int(np.argmin(np.abs(self._frame_xs - x)))]
        points, result = _to_3d(nearest), Frame(x=x)
        lines = self._split(points, nearest.chines)
        for i in range(len(nearest.chines) + 1):
            # Before the sections of the frames, there can be a flat bottom
            i += self._is_open[0]
            line = lines[i]
            cut = _cut([sections[i]] if i in sections else [], X, x)[:, Y:]
            if len(cut) < 2:
                raise ValueError(f"Surface can't be cut at x={x}")
            # In the same direction as the section of the nearest frame
            ends = line[[0, -1], Y:]
            distance, opposite = (
                np.linalg.norm(points[[0, -1]] - ends) for points in (cut, cut[::-1])
            )
            if opposite < distance:
                cut = cut[::-1]
            if result.yz:
                result.chines.append(len(result.yz) - 1)
            result.yz += cut[1 if result.yz else 0 :].tolist()
        return result

    def get_waterline(self, z):
        """Get a waterline by cutting the surface without the deck

        :param z: Height
        :raises ValueError: When the surface doesn't reach this height
        """
        return Waterline(self._cut_side(Z, z)[:, [X, Y]].tolist(), z)

    def get_vertical(self, y):
        """Get a vertical by cutting the surface without the deck

        :param y: Distance from the center line
        :raises ValueError: When the surface isn't this wide
        """
        return Vertical(self._cut_side(Y, y)[:, [X, Z]].tolist(), y)

    def _cut_side(self, axis, level):
        sections, _ = self._get_patches()
        count = self._get_side_count()
        patches = [patch for i, patch in sections.items() if i < count]
        cut = _cut(patches, axis, level)
        if len(cut) < 2:
            raise ValueError(f"Surface doesn't reach {'xyz'[axis]}={level}")
        return cut if cut[0, X] <= cut[-1, X] else cut[::-1]

    def _get_patches(self, has_bulwark=False):
        """Get patches of the sections by index and a list with the others

        :param has_bulwark: Whether to add the bulwark. The section of the deck ends there
        """
        self._bottom, self._deck = None, None
        if self.lines.center_line:
            self._bottom, self._deck = self.lines.center_line.split_deck()
            self._bottom_line = np.asarray(self._bottom.to_line())
        frames = [_to_3d(frame) for frame in self.lines.frames]
        self._is_open = [any(points[i, Y] > 1e-6 for points in frames) for i in (0, -1)]
        frames = [
            self._split(points, frame.chines)
            for points, frame in zip(frames, self.lines.frames)
        ]
        edges, ends, frame_rows = self._get_edges(frames)
        heights = np.concatenate(
            [edges[:, :, Z].ravel()]
            + [line[:, Z] for frame in frames for line in frame]
        )
        self._heights = np.arange(
            heights.min() + 0.5 * self.row_distance, heights.max(), self.row_distance
        )

        curves = self.lines.waterlines + self.lines.verticals
        curves = [curve for curve in curves if curve.splines]
        # Curves of the surface and lines around each of the sections that isn't straight
        guides, outlines = {}, {}
        for i in range(len(frames[0])):
            lines = [frame[i] for frame in frames]
            needs_guides = curves if i < self._get_side_count() else has_bulwark
            if self._is_straight(lines) and not needs_guides:
                continue
            rows = frame_rows
            if rows[0] > 0:
                lines, rows = [ends[0][i], *lines], [0, *rows]
            if rows[-1] < len(edges) - 1:
                lines, rows = [*lines, ends[1][i]], [*rows, len(edges) - 1]
            is_frame = [row in frame_rows for row in rows]
            outlines[i] = lines
            pair = edges[:, [i, i + 1]]
            guides[i] = self._get_guides(pair, lines, rows, is_frame)
            if self._bottom and i < self._get_side_count():
                guides[i] += self._get_center_guides(pair, frames, i)
        if curves:
            self._follow_curves(curves, edges, ends, guides, outlines)

        sides = [self._sample(edges[:, i]) for i in range(edges.shape[1])]
        samples = [[self._sample(line) for line in end] for end in ends]
        sections, flat_ends, others = {}, [], []
        if has_bulwark:
            deck = self._get_side_count()
            if deck == len(frames[0]):
                raise ValueError("Gunwale needs frames with a deck")
            bulwark = Bulwark(self.lines.gunwale, sides[deck], samples[0][deck])
            sides[deck] = bulwark.edge
            deck_boundary = self._end_deck(
                bulwark, sides[-1], guides[deck], [end[deck] for end in ends], samples
            )
            others.append(bulwark.get_patch())
        for i in range(len(frames[0])):
            edge = None
            if has_bulwark and i == deck:
                edge, boundary = bulwark.foot, deck_boundary
                if bulwark.stern_foot is not None:
                    edge = np.concatenate((bulwark.stern_foot, edge))
                    edge[:, X] = np.maximum.accumulate(edge[:, X])
            else:
                boundary = _join(
                    sides[i], samples[1][i], sides[i + 1][::-1], samples[0][i][::-1]
                )
            if len(boundary) < 3:
                continue
            if i in guides:
                direction = _get_direction(outlines[i])
                sections[i] = self._get_patch(boundary, guides[i], direction, edge)
            else:
                pair = edges[:, [i, i + 1]]
                sections[i] = self._get_straight_patch(boundary, pair)
        for end, lines, direction in zip(ends, samples, (-1, 1)):
            outline = _join(*end)
            y, z = outline[:, Y], outline[:, Z]
            if abs(np.sum(y * np.roll(z, -1) - z * np.roll(y, -1))) > 1e-6:
                flat_ends.append(self._get_flat_end(outline, _join(*lines), direction))
        return sections, flat_ends + others

    def _end_deck(self, bulwark, center, guides, ends, samples):
        """End the deck at the foot of the bulwark

        :param bulwark: Bulwark. The points at its foot get the height of the deck
        :param center: Points on the center of the deck
        :param guides: Guides on the deck
        :param ends: Lines from the edge of the deck to its center on both ends of the hull
        :param samples: For both ends the points on each of the sections. On the deck,
            these get a point at the foot of the bulwark
        :return: Points around the deck inside the bulwark, empty when there is none
        """
        foot, edge = bulwark.foot, bulwark.edge
        stops = []
        for line, row in zip(ends, (0, -1)):
            stops.append(None)
            if line[0, Y] < 1e-9 or (row == 0 and bulwark.stern_foot is not None):
                continue
            stops[-1] = _interpolate(foot[row, [Y]], line[::-1, Y], line[::-1])[0]
            shift = stops[-1][X] - foot[row, X]
            distances = np.abs(foot[:, X] - foot[row, X])
            reach = max(4.0 * abs(shift), 1e-9)
            foot[:, X] += shift * np.clip(1.0 - distances / reach, 0.0, 1.0)

        for line in (foot, bulwark.stern_foot):
            if line is None:
                continue
            xs = line[:, X]
            points = [_get_points_at(xs, edge), _get_points_at(xs, center)]
            for guide in guides:
                points.append(_get_points_at(xs, guide.line))
                points[-1][~guide.is_used(xs)] = np.nan
            for i, section in enumerate(np.stack(points, axis=1)):
                section = section[~np.isnan(section[:, 0])]
                if len(section):
                    section = section[np.argsort(section[:, 0], kind="stable")]
                    line[i, Z] = np.interp(line[i, Y], *section.T)
        for i, (line, stop) in enumerate(zip(ends, stops)):
            if stop is not None:
                foot[-i] = stop
                line = np.concatenate(([stop], line[line[:, Y] < stop[Y] - 1e-9]))
                stops[i] = self._sample(line)
                before = samples[i][-1]
                samples[i][-1] = np.concatenate((edge[[-i]], stops[i]))
                # A section of the side has the same edge when the stem is flat
                for j, side in enumerate(samples[i][:-1]):
                    count = len(side) - len(before)
                    if count >= 0 and np.array_equal(side[count:], before[::-1]):
                        side = side[:count], samples[i][-1][::-1]
                        samples[i][j] = np.concatenate(side)

        inside = np.flatnonzero(foot[:, Y] > 0.0)
        if len(inside) == 0:
            return foot[:0]
        first, last = max(inside[0] - 1, 0), min(inside[-1] + 1, len(foot) - 1)
        if foot[first, Y] == 0.0:
            center, stops[0] = center[center[:, X] > foot[first, X] + 1e-6], None
        if foot[last, Y] == 0.0:
            center, stops[1] = center[center[:, X] < foot[last, X] - 1e-6], None
        if bulwark.stern_foot is not None:
            stops[0] = bulwark.stern_foot[::-1]
            center = center[center[:, X] > stops[0][-1, X] + 1e-6]
        stern, bow = (foot[:0] if stop is None else stop for stop in stops)
        return _join(foot[first : last + 1], bow, center[::-1], stern[::-1])

    def _get_side_count(self):
        """Get number of sections without the deck"""
        chines = self.lines.frames[0].chines
        has_deck = self._is_open[1] or chines
        return len(chines) + 1 + sum(self._is_open) - (1 if has_deck else 0)

    @staticmethod
    def _is_straight(lines):
        return all(len(line) == 2 for line in lines)

    def _split(self, points, chines):
        """Split points into sections. Adds a flat bottom and deck when there is none"""
        ends = [0, *chines, len(points) - 1]
        result = [points[i : j + 1].copy() for i, j in zip(ends[:-1], ends[1:])]
        on_center = [1.0, 0.0, 1.0]
        if self._is_open[0]:
            result.insert(0, np.stack((points[0] * on_center, points[0])))
        if self._is_open[1]:
            result.append(np.stack((points[-1], points[-1] * on_center)))
        result[0][0, Y] = result[-1][-1, Y] = 0.0
        return result

    def _get_edges(self, frames):
        """Get edges of the sections, from stern to bow

        :param frames: List with for each frame a list with the points of each section
        :return: Tuple of array (length, edge, 3) with points on the edges, a list with
            for either end of the hull the points of each section on that end and a list
            with for each frame the row in the edges
        """
        corners = np.array(
            [[s[0] for s in frame] + [frame[-1][-1]] for frame in frames]
        )
        edges = np.tensordot(self._lengthwise, corners, axes=1)
        edges[:, :, Y] = np.maximum(edges[:, :, Y], 0.0)
        edges[:, [0, -1], Y] = 0.0
        for column in range(edges.shape[1]):
            _keep_on_center(self._xs, edges[:, column, Y], corners[:, column, [X, Y]])
        self._follow_bottom(edges, corners)
        self._follow_deck(edges)
        slopes = np.tensordot(self._end_slopes, corners, axes=1)

        rows = self._frame_rows
        ends = [frames[0], frames[-1]]
        parts = [edges]
        if self.lines.transom:
            ends[0], cut_off = self._get_transom(corners[0])
            if cut_off is not None:
                self._follow_transom(edges, corners, cut_off)
            stern = np.array([s[0] for s in ends[0]] + [ends[0][-1][-1]])
            stern = self._get_end(corners[0], slopes[0], stern)
            self._follow_deck(stern, -1.0, corners[0])
        else:
            stern = self._follow_center_line(corners[0], slopes[0], -1.0)
            if stern is not None:
                stern, ends[0] = stern
        if stern is not None:
            parts.insert(0, stern[::-1])
            rows = rows + len(stern)
        bow = self._follow_center_line(corners[-1], slopes[1], 1.0)
        if bow is not None:
            bow, ends[1] = bow
            parts.append(bow)
        return np.concatenate(parts), ends, rows.tolist()

    def _get_branches(self, center_line):
        """Get parts of the center line between the frames, on which it doesn't turn back

        :param center_line: Points (x, z) on the center line without the deck
        :return: List of arrays with points in order of x position. The first one is the
            keel
        """
        # Leave out the parts beyond the frames
        xs = self._frame_xs
        points = np.asarray(center_line)
        inside = np.flatnonzero((points[:, 0] > xs[0]) & (points[:, 0] < xs[-1]))
        if len(inside) == 0:
            return []
        points = points[max(inside[0] - 1, 0) : inside[-1] + 2]
        steps = np.diff(points[:, 0])
        rows = np.flatnonzero(np.abs(steps) > 1e-9)
        is_back = steps[rows] < 0.0
        turns = rows[1:][is_back[1:] != is_back[:-1]].tolist()
        ends = [0, *turns, len(points) - 1]
        branches = [points[i : j + 1] for i, j in zip(ends[:-1], ends[1:])]
        return [b if b[0, 0] <= b[-1, 0] else b[::-1] for b in branches]

    def _follow_bottom(self, edges, corners):
        """Let edges at the bottom follow the center line between the frames

        These are the lowest edge and those close to it. At the frames, these don't move.

        :param edges: Edges between the frames. These are changed
        :param corners: Points of the frames on the edges
        """
        if not self._bottom:
            return
        branches = self._get_branches(self._bottom_line)
        if not branches:
            return
        xs, rows, frame_xs = self._xs, self._frame_rows, self._frame_xs
        keel = branches[0]
        # There's no keel forward of the tip of a bulb
        last = keel[-1, 0] if len(branches) > 1 else frame_xs[-1]
        has_keel = frame_xs <= last
        offsets = corners[:, 0, Z] - np.interp(frame_xs, *keel.T)
        z = np.interp(xs, *keel.T)
        z += np.interp(xs, frame_xs[has_keel], offsets[has_keel])

        heights = corners[:, :, Z] - corners[:, :1, Z]
        highest = np.maximum(heights[:-1], heights[1:])
        intervals = np.searchsorted(rows, np.arange(len(xs)), side="right") - 1
        intervals = np.minimum(intervals, len(highest) - 1)
        shifts = np.maximum.reduceat(np.abs(z - edges[:, 0, Z]), rows[:-1])
        reach = np.maximum(4.0 * shifts, 1e-9)[:, None]
        weights = np.clip(1.0 - highest / reach, 0.0, 1.0)[intervals]
        weights[xs > last] = 0.0
        target = z[:, None] + _interpolate(xs, frame_xs, heights)
        edges[:, :, Z] += weights * (target - edges[:, :, Z])
        if len(branches) > 1:
            self._follow_branches(edges, corners, branches)

    def _follow_branches(self, edges, corners, branches):
        """Let edges follow the center line where that turns back, like at a bulb

        :param edges: Edges between the frames. These are changed
        :param corners: Points of the frames on the edges
        :param branches: Parts of the center line
        """
        tip = branches[0][-1]
        for i in range(len(self._frame_xs) - 1):
            rows = slice(self._frame_rows[i], self._frame_rows[i + 1] + 1)
            xs = self._xs[rows]
            has_tip = xs[0] <= tip[0] < xs[-1]
            for column in range(self._get_side_count()):
                start, end = corners[i : i + 2, column]
                edge = edges[rows, column]
                # Edges that meet at the tip, don't touch, so they don't cross either
                top = tip + [0.0, 1e-3 * self.row_distance * column]
                if start[Y] == end[Y] == 0.0:
                    if column == 0 and xs[-1] <= tip[0]:
                        continue
                    path = self._get_center_path(branches, start, end)
                    path[np.all(path == tip, axis=1)] = top
                    edge[:, Z] = np.interp(xs, *path.T)
                elif (
                    has_tip
                    and end[Y] == 0.0
                    and self._find_branch(branches, end) is None
                ):
                    beyond = xs >= tip[0]
                    edge[beyond, Y] = 0.0
                    path = np.array([top, end[[X, Z]]])
                    edge[beyond, Z] = np.interp(xs[beyond], *path.T)

    def _find_branch(self, branches, point):
        """Get the part of the center line that a point is on. None when it isn't"""
        for branch in branches:
            if branch[0, 0] <= point[X] <= branch[-1, 0]:
                if abs(np.interp(point[X], *branch.T) - point[Z]) < self.tolerance:
                    return branch
        return None

    def _get_center_path(self, branches, start, end):
        """Get points (x, z) between two points, on the center line where possible"""
        between = np.empty((0, 2))
        for point in (start, end):
            branch = self._find_branch(branches, point)
            if branch is not None and len(between) == 0:
                inside = (branch[:, 0] > start[X]) & (branch[:, 0] < end[X])
                between = branch[inside]
        return np.concatenate((start[None, [X, Z]], between, end[None, [X, Z]]))

    def _get_transom(self, corners):
        """Get sections of the transom and the part of its edge before the first frame

        :param corners: Ends of the sections of the first frame
        """
        x = corners[0, X]
        points = np.asarray(self.lines.transom.xyz, dtype=float)
        chines = list(self.lines.transom.chines)
        cut_off = None
        if points[0, X] > x:
            # Bottom is before the first frame. Cut it off and start at the center line
            i = int(np.argmax(points[:, X] <= x))
            if points[i, X] > x or not chines or i <= chines[0]:
                raise ValueError("First frame should be before the transom")
            cut = _interpolate_at(points[i - 1], points[i], x)
            cut_off = points[chines[0] : i]
            points = np.concatenate(([cut * [1.0, 0.0, 1.0], cut], points[i:]))
            chines = [1] + [c - i + 2 for c in chines[1:]]
        result = self._split(points, chines)
        for i, corner in enumerate(corners):
            for section, j in ((i, 0), (i - 1, -1)):
                if 0 <= section < len(result):
                    if np.linalg.norm(result[section][j] - corner) < self.tolerance:
                        result[section][j] = corner
        return result, cut_off

    def _follow_transom(self, edges, corners, cut_off):
        """Move the first chine to the edge of the transom before the first frame

        :param edges: Edges between the frames. These are changed
        :param corners: Points of the frames on the edges
        :param cut_off: Points on the edge of the transom
        """
        column = 2 if self._is_open[0] else 1
        points = np.concatenate((corners[:, column], cut_off))[:, [X, Y]]
        points = points[np.argsort(points[:, 0], kind="stable")]
        line = np.asarray(Waterline(self._separate(points).tolist()).to_line())
        edges[:, column, Y] = np.interp(self._xs, line[:, 0], line[:, 1])

    def _separate(self, points):
        """Leave out points that are too close to the previous one"""
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return points[np.concatenate(([True], distances > self.tolerance))]

    def _get_end(self, start, slopes, end):
        """Get edges between the first or last frame and the end of the hull

        :param start: Points on the frame
        :param slopes: Direction of the edges at the frame, per unit of x
        :param end: Points on the end of the hull
        """
        tangent = slopes * (end[:, :1] - start[:, :1])
        # Don't cross the center line on the way to a sharp end
        tangent[:, Y] = np.maximum(tangent[:, Y], -start[:, Y])
        ts = np.linspace(0, 1, self.segments_end + 1)[1:, None, None]
        result = start + tangent * ts + (end - start - tangent) * ts**2
        result[-1] = end
        return result

    def _get_deck(self, count):
        """Get index of the deck line in a number of edges"""
        return count - 2 if count > 2 else 1

    def _follow_deck(self, edges, direction=0.0, start=None):
        """Move the edge of the deck to the deck line and its center to the center line

        :param edges: Edges between the frames or from there to the end of the hull.
            These are changed
        :param direction: Direction of the end of the hull: 1 for bow and -1 for stern
        :param start: Points on the frame from where the edges go to the end of the hull
        """
        if self.lines.deck_line:
            line = np.asarray(self.lines.deck_line.to_line())
            column = self._get_deck(edges.shape[1])
            self._follow_line(edges, column, line, direction, start)
        if self._deck:
            line = np.insert(self._deck.to_line(), 1, 0.0, axis=1)[::-1]
            self._follow_line(edges, edges.shape[1] - 1, line, direction, start)

    def _follow_line(self, edges, column, line, direction, start):
        """Move an edge to a line

        :param column: Index of the edge
        :param line: Points from stern to bow
        """
        if direction == 0.0:
            if np.any(np.diff(line[:, X]) < 0.0):
                return
            for axis in (Y, Z):
                values = np.interp(self._xs, line[:, X], line[:, axis])
                is_known = (self._xs >= line[0, X]) & (self._xs <= line[-1, X])
                edges[is_known, column, axis] = values[is_known]
            return
        line = self._get_beyond(line, direction)
        if len(line) == 0:
            return
        # The end of the edge remains where it is
        end = edges[-1, column].copy()
        line = np.concatenate((start[column][None], line))
        line = line[: int(np.argmin(np.linalg.norm(line - end, axis=1))) + 1]
        lengths = _get_distances(line)
        ts = np.linspace(0, 1, len(edges) + 1)[1:]
        line = np.column_stack(
            [np.interp(ts * lengths[-1], lengths, c) for c in line.T]
        )
        edges[:, column] = line + (end - line[-1]) * ts[:, None] ** 2
        edges[-1, column] = end

    def _get_beyond(self, line, direction):
        """Get points of line beyond the first or last frame, away from that frame"""
        points = np.asarray(line)[:: int(-direction)]
        beyond = (points[:, 0] - self._frame_xs[0 if direction < 0 else -1]) * direction
        beyond = beyond > self.tolerance
        count = len(points) if beyond.all() else int(np.argmin(beyond))
        return points[:count][::-1]

    def _get_chines(self, curve, direction):
        """Get chines of curve beyond the first or last frame, away from that frame"""
        if not curve:
            return []
        x = self._frame_xs[0 if direction < 0 else -1]
        points = curve.coordinates
        chines = [points[c] for c in curve.chines[:: int(direction)]]
        return [p for p in chines if (p[0] - x) * direction > self.tolerance]

    def _follow_center_line(self, start, slopes, direction):
        """Get edges between the first or last frame and the end of the center line

        :param start: Points on the frame
        :param slopes: Direction of the edges at the frame, per unit of x
        :param direction: Direction of the end of the hull: 1 for bow and -1 for stern
        :return: Tuple of the edges and a list with the points of each section on the
            end. None when the hull already ends at the frame
        """
        center_line, deck_line = self._bottom, self.lines.deck_line
        if not center_line or np.all(start[:, Y] < 1e-6):
            return None
        points = self._get_beyond(center_line.to_line(), direction)
        if len(points) == 0:
            return None
        points = np.insert(points, 1, 0.0, axis=1)
        points = np.concatenate((start[:1], points))
        top = len(points) - 1

        # The end of the hull follows the center line up and, if the deck line has
        # chines, the deck line from there
        path = points
        chines = [
            int(np.argmin(np.linalg.norm(points - [x, 0.0, z], axis=1)))
            for x, z in self._get_chines(center_line, direction)
        ]
        last = top
        deck_chines = self._get_chines(deck_line, direction)[::-1]
        if deck_chines:
            deck_end = self._get_beyond(deck_line.to_line(), direction)[::-1]
            deck_end[0] = points[-1]
            stops = [
                int(np.argmin(np.linalg.norm(deck_end - p, axis=1)))
                for p in deck_chines
            ]
            path = np.concatenate((points, deck_end[1 : stops[-1] + 1]))
            chines += [top + stop for stop in stops]
            last = len(path) - 1

        count = len(start)
        deck = self._get_deck(count)
        stops = [last] * count
        stops[1:deck] = (chines + stops)[: deck - 1]
        stops[0] = min(stops[1], top)
        stops[-1] = top
        ends = path[stops]

        ts = np.linspace(0, 1, self.segments_end + 1)[1:]
        result = self._get_end(start, slopes, ends)
        for i in range(deck):
            base, t = start[0], ts[:, None]
            if start[1, Y] == start[i, Y] == 0.0:
                # No surface between this edge and the lowest one, like below a stem
                base = start[i]
                line = np.insert(self._bottom_line, 1, 0.0, axis=1)
                if _project(base[None], line)[0][0] > self.tolerance:
                    result[:-1, i] = (base + (ends[i] - base) * t)[:-1]
                    continue
            # Follow the center line. The distance to it changes gradually
            points = np.concatenate((base[None], points[1:]))
            lengths = _get_distances(points)
            length = lengths[min(stops[i], top)]
            line = np.column_stack(
                [np.interp(ts * length, lengths, c) for c in points.T]
            )
            offset = start[i] - base
            change = ends[i] - line[-1] - offset
            slope = (points[1, X] - points[0, X]) / lengths[1] * length
            tangent = (slopes[i] - slopes[0]) * slope * (start[i, Y] > 0.0)
            limit = abs(offset[Y]) + abs(change[Y])
            tangent[Y] = np.clip(tangent[Y], -min(offset[Y], limit), limit)
            result[:-1, i] = (
                line + offset + tangent * t + (change - tangent) * t**2
            )[:-1]
        self._follow_deck(result, direction, start)
        sections = [
            path[i : j + 1] if j >= i else path[j : i + 1][::-1]
            for i, j in zip(stops[:-1], stops[1:])
        ]
        return result, sections

    def _sample(self, line):
        """Get points on a line, at the corners and where it crosses waterlines

        Between these, there are more points where the distance is large.
        """
        distances = _get_distances(line)
        line = line[np.concatenate(([True], np.diff(distances) > 1e-9))]
        distances = _get_distances(line)
        if len(line) < 2:
            return line
        if line[0].tolist() > line[-1].tolist():
            return self._sample(line[::-1])[::-1]  # Same points in either direction
        directions = np.diff(line, axis=0) / np.diff(distances)[:, None]
        turns = np.sum(directions[1:] * directions[:-1], axis=1)
        is_corner = turns < np.cos(np.radians(20.0))
        # Also where the line reaches the center line
        is_center = line[:, Y] == 0.0
        is_corner |= is_center[1:-1] & (is_center[:-2] != is_center[2:])
        corners = np.flatnonzero(is_corner) + 1
        corners = distances[[0, *corners, len(line) - 1]]

        z = line[:, Z, None] - self._heights
        i, level = np.nonzero(z[:-1] * z[1:] < 0.0)
        fractions = z[i, level] / (z[i, level] - z[i + 1, level])
        crossings = np.sort(distances[i] + fractions * np.diff(distances)[i])

        result = [0.0]
        for start, end in zip(corners[:-1], corners[1:]):
            margin = min(0.5 * self.row_distance, 0.5 * (end - start))
            stops = crossings[(crossings > start + margin) & (crossings < end - margin)]
            for stop in (*stops, end):
                count = max(1, round((stop - result[-1]) / self.row_distance))
                result += np.linspace(result[-1], stop, count + 1)[1:].tolist()
        return np.column_stack([np.interp(result, distances, c) for c in line.T])

    def _get_guides(self, edges, lines, rows, is_frame):
        """Get the waterlines and verticals that the surface follows in a section

        :param edges: Points on the first and last edge of the section
        :param lines: Points of the section on the frames and the ends of the hull
        :param rows: Row in the edges of each of these
        :param is_frame: Whether each of these is a frame
        """
        guides = []
        for axis, other, limits in (
            (Z, Y, (self.min_steepness, 2.0)),
            (Y, Z, (-1.0, self.min_steepness)),
        ):
            width = max(line[:, Y].max() for line in lines)
            levels = self._heights
            if axis == Y:
                levels = np.arange(self.row_distance, width, self.row_distance)
            crossings = _Crossings(lines, levels, axis, other)
            for i, level in enumerate(levels):
                for run in _get_runs(crossings.exists[:, i]):
                    guide = self._get_guide(
                        crossings, i, run, edges, rows, is_frame, axis
                    )
                    if len(guide) < 2:
                        continue
                    line = np.empty((len(guide), 3))
                    line[:, X], line[:, axis], line[:, other] = (
                        guide[:, 0],
                        level,
                        guide[:, 1],
                    )
                    rows_used = slice(run[0], run[1] + 1)
                    steepness = (
                        crossings.x[rows_used, i],
                        crossings.steepness[rows_used, i],
                    )
                    guides.append(_Guide(axis, line, steepness, limits))
        return guides

    def _follow_curves(self, curves, edges, ends, guides, outlines):
        """Move the chines and guides, so the surface follows waterlines and verticals

        :param curves: Waterlines and verticals
        :param edges: Edges of the sections. These are changed
        :param ends: Points of each section on both ends of the hull
        :param guides: Guides in each of the sections. These are changed and removed when
            the section remains straight
        :param outlines: Lines around each of the sections. Gets those with an offset
        """
        offsets = Offsets(curves, self._frame_xs)
        xs = offsets.xs
        count = self._get_side_count()

        # Points in the plane of each offset and the order of these from the bottom up
        points, order, owners = [], [], []
        for i in range(count + 1):
            points.append(_get_points_at(xs, edges[:, i]))
            order.append(np.full(len(xs), 2.0 * i))
            owners.append(i)
            if i == count:
                break
            inside = [_get_points_at(xs, end[i]) for end in ends]
            owners += [None] * len(inside)
            for guide in guides.get(i, ()):
                if guide.axis == X:
                    continue
                inside.append(_get_points_at(xs, guide.line))
                inside[-1][~guide.is_used(xs)] = np.nan
                owners.append(guide)
            forward = np.zeros((len(inside), len(xs)))
            if i in outlines:
                forward = np.array(inside) @ _get_direction(outlines[i])
                forward -= np.nanmin(forward)
                forward /= np.nanmax(forward) + 1.0
            points += inside
            order += list(2.0 * i + 1.0 + forward)
        points = np.stack(points, axis=1)
        is_corner = np.array([isinstance(owner, int) for owner in owners])
        moved = offsets.get(points, np.stack(order, axis=1), is_corner)

        last = len(edges) - 1
        rows = np.arange(len(edges))
        fade = np.ones(len(edges))
        if self._frame_xs[0] != edges[0, 0, X]:
            fade = np.minimum(fade, rows / self.rows_end)
        if self._frame_xs[-1] != edges[-1, 0, X]:
            fade = np.minimum(fade, (last - rows) / self.rows_end)
        for column, owner in enumerate(owners):
            offset = moved[:, column]
            exists = ~np.isnan(offset[:, 0])
            if owner is None or not np.any(offset[exists]):
                continue
            if isinstance(owner, _Guide):
                owner.move(xs[exists], offset[exists])
            elif 0 < owner < count:
                edge = edges[:, owner]
                edge[:, Y:] += (
                    _interpolate(edge[:, X], xs[exists], offset[exists]) * fade[:, None]
                )
        points, order = points + moved, np.stack(order, axis=1)
        starts = np.flatnonzero(is_corner)
        for i, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
            if i in guides and self._is_straight(outlines[i]):
                across = points[:, stop] - points[:, start]
                across /= np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
                steps = points[:, start:stop] - points[:, start, None]
                distances = (
                    steps[:, :, 0] * across[:, 1:] - steps[:, :, 1] * across[:, :1]
                )
                if np.nanmax(np.abs(distances), initial=0.0) < 0.02 * self.row_distance:
                    del guides[i], outlines[i]

        # The direction in which all lines go forward may be another one now
        sizes = np.nanmax(np.abs(moved), axis=(1, 2), initial=0.0)
        rows = np.flatnonzero(sizes > 0.1 * self.row_distance)
        rows = rows[:: len(rows) // 50 + 1]
        for i, (start, stop) in enumerate(zip(starts[:-1], starts[1:] + 1)):
            for row in rows if i in outlines else ():
                line = points[row, start:stop][np.argsort(order[row, start:stop])]
                line = line[~np.isnan(line[:, 0])]
                if len(line) > 1:
                    line = np.insert(line, 0, xs[row], axis=1)
                    outlines[i] = [*outlines[i], line]

    def _get_patch(self, boundary, guides, direction, edge=None):
        """Get points and triangles of a section of the surface

        :param boundary: Points around the section, counterclockwise when viewed from
            the inside of the hull
        :param guides: Curves that the surface follows
        :param direction: Direction in the plane of the frames, in which the section goes
            forward
        :param edge: Line on the section. Leaves out the part outside of it
        """
        lines = {X: [], Z: [], Y: []}
        for guide in guides:
            # More points on the center line, as edges of triangles should follow it
            line = self._divide(guide.line, 0.5 if guide.axis == X else 1.0)
            line = line[guide.is_used(line[:, X])]
            if edge is not None:
                line = line[line[:, Y] < np.interp(line[:, X], edge[:, X], edge[:, Y])]
            lines[guide.axis].append(line)
        inside = self._keep_distance(_stack(lines[X]), boundary, True, 0.2)
        for axis in (Z, Y):
            others = self._keep_distance(_stack(lines[axis]), boundary, True)
            inside = np.concatenate((inside, self._keep_distance(others, inside)))

        vertices = np.concatenate((boundary, inside))
        flat = np.column_stack((vertices[:, X], vertices[:, Y:] @ direction))
        triangles = triangulate(flat[: len(boundary)], flat[len(boundary) :])
        return vertices, triangles[:, ::-1]

    def _get_straight_patch(self, boundary, edges):
        """Get points and triangles between two edges with straight lines between them"""
        direction = np.sum(edges[:, 1] - edges[:, 0], axis=0)[Y:]
        direction /= np.linalg.norm(direction)
        # Unroll the surface, as it can be steep in the length of the hull
        normal = np.array([-direction[1], direction[0]])
        steps = np.diff(edges, axis=0)
        steps = np.hypot(steps[:, :, X], steps[:, :, Y:] @ normal).mean(axis=1)
        lengths = np.concatenate(([0.0], np.cumsum(steps)))
        across = edges[:, :, Y:] @ direction

        axis = Z if abs(direction[1]) > abs(direction[0]) else Y
        values = edges[:, :, axis]
        levels = self._heights
        if axis == Y:
            levels = np.arange(self.row_distance, values.max(), self.row_distance)
        inside, flat = [], []
        size = values[:, 1] - values[:, 0]
        size = np.where(np.abs(size) < 1e-9, 1e-9, size)
        for level in levels:
            at = (level - values[:, 0]) / size
            for first, last in _get_runs((at > 0.0) & (at < 1.0)):
                run = slice(first, last + 1)
                t = at[run, None]
                line = edges[run, 0] * (1 - t) + edges[run, 1] * t
                v = across[run, 0] * (1 - t[:, 0]) + across[run, 1] * t[:, 0]
                line = self._divide(np.column_stack((line, lengths[run], v)))
                inside.append(line[:, :3])
                flat.append(line[:, 3:])
        inside, flat = _stack(inside), _stack(flat, 2)
        is_used = self._has_distance(inside, boundary, True)

        # Points on the boundary that aren't on an edge, are on the first or last row
        distances, positions = zip(*(_project(boundary, edges[:, i]) for i in (0, 1)))
        on_edge = np.argmin(distances, axis=0), np.arange(len(boundary))
        rows = np.array(positions)[on_edge]
        rows = np.where(
            np.array(distances)[on_edge] < 1e-9,
            np.interp(rows, np.arange(len(lengths)), lengths),
            np.where(rows > 0.5 * len(lengths), lengths[-1], lengths[0]),
        )
        flat_boundary = np.column_stack((rows, boundary[:, Y:] @ direction))
        triangles = triangulate(flat_boundary, flat[is_used])
        return np.concatenate((boundary, inside[is_used])), triangles[:, ::-1]

    def _get_flat_end(self, outline, samples, direction):
        """Get points and triangles of the transom or the first or last frame

        :param outline: Points around one side, from the bottom up
        :param samples: Points of the surface on this outline
        :param direction: Direction of the end of the hull: 1 for bow and -1 for stern
        """
        order = np.argsort(outline[:, Z], kind="stable")
        heights, xs = outline[order, Z], outline[order, X]
        zs = np.linspace(outline[-1, Z], outline[0, Z], 50)
        center = np.column_stack((np.interp(zs, heights, xs), np.zeros(len(zs)), zs))
        center[[0, -1]] = outline[[-1, 0]]
        center = self._sample(center)
        boundary = _join(samples, center)

        inside = []
        polygon = np.concatenate((outline, outline[:1]))
        for z in self._heights:
            above = polygon[:, Z] > z
            i = np.flatnonzero(above[1:] != above[:-1])
            a, b = polygon[i], polygon[i + 1]
            ys = a[:, Y] + (b - a)[:, Y] * (z - a[:, Z]) / (b - a)[:, Z]
            ys = np.sort(ys)
            for start, end in zip(ys[::2], ys[1::2]):
                x = float(np.interp(z, heights, xs))
                inside.append(self._divide(np.array([[x, start, z], [x, end, z]])))
        inside = self._keep_distance(_stack(inside), boundary, True)
        vertices = np.concatenate((boundary, inside))
        # Where the outline is on the center line, keep them apart in the triangulation
        flat = boundary[:, Y:].copy()
        flat[len(boundary) - len(center) + 1 :, 0] -= 1e-4 * self.row_distance
        triangles = triangulate(flat, inside[:, Y:])
        return vertices, triangles[:, ::direction]

    def _get_guide(self, crossings, index, run, edges, rows, is_frame, axis):
        """Get points on waterline or vertical, in order of x position

        :param crossings: Crossings of the curves with the frames and ends of the hull
        :param index: Index of the curve in the crossings
        :param run: First and last row in the crossings
        """
        first, last = run
        line = np.column_stack((crossings.x[:, index], crossings.other[:, index]))
        line = line[first : last + 1].tolist()
        ends = []
        for row, step in ((first, -1), (last, 1)):
            end = None
            if 0 <= row + step < len(rows):
                end = _find_end(
                    edges[:, crossings.edges[row]],
                    rows[row],
                    rows[row + step],
                    crossings.levels[index],
                    axis,
                )
                end = None if end is None else end[[X, Y if axis == Z else Z]]
            elif len(line) > 1 and not is_frame[row]:
                end = np.array(line.pop(0 if step < 0 else -1))
            ends.append(end)
        curve = self._get_curve(line, ends, axis)
        if axis == Z:
            stops = [point for point in (ends[0], *line, ends[1]) if point is not None]
            _keep_on_center(curve[:, 0], curve[:, 1], np.array(stops))
            if self._bottom:
                curve = self._end_on_center(curve, line, crossings.levels[index])
        return curve

    def _end_on_center(self, curve, line, level):
        """Let a waterline reach the center line where that is between two frames

        :param curve: Points (x, y) on the waterline
        :param line: Points of the waterline on the frames
        :param level: Height of the waterline
        """
        for point, other in zip(line[:-1], line[1:]):
            if (point[1] == 0.0) == (other[1] == 0.0):
                continue
            start, end = (point, other) if other[1] == 0.0 else (other, point)
            x = self._find_center(level, start[0], end[0])
            if x is None:
                continue
            first, last = sorted((start[0], end[0]))
            xs = curve[:, 0]
            piece = curve[(xs >= first) & (xs <= last) & (xs != end[0])]
            piece[:, 0] -= start[0]
            piece[:, 0] *= (x - start[0]) / (end[0] - start[0])
            piece[:, 0] += start[0]
            pieces = [piece, [[x, 0.0], [end[0], 0.0]]]
            if end[0] < start[0]:
                pieces = [pieces[1][::-1], piece]
            curve = np.concatenate((curve[xs < first], *pieces, curve[xs > last]))
        return curve

    def _find_center(self, level, start, end):
        """Get x position nearest to the start, where the center line is at a height"""
        x, z = self._bottom_line.T
        i = np.flatnonzero((z[1:] > level) != (z[:-1] > level))
        found = x[i] + (x[i + 1] - x[i]) * (level - z[i]) / (z[i + 1] - z[i])
        found = found[(found > min(start, end)) & (found < max(start, end))]
        return min(found, key=lambda x: abs(x - start), default=None)

    def _get_center_guides(self, edges, frames, index):
        """Get parts of the center line on which a section of the surface ends

        :param edges: Points on the first and last edge of the section
        :param frames: List with for each frame a list with the points of each section
        :param index: Index of the section
        """
        is_center = np.array([np.all(frame[index][:, Y] == 0.0) for frame in frames])
        line = np.insert(self._bottom_line, 1, 0.0, axis=1)
        positions = edges[:, 0, X]
        low, high = (np.interp(line[:, X], positions, edges[:, i, Z]) for i in (0, 1))
        is_inside = (line[:, Z] > low) & (line[:, Z] < high)
        guides = []
        for i in np.flatnonzero(is_center[1:] != is_center[:-1]):
            first, last = self._frame_xs[i : i + 2]
            exists = is_inside & (line[:, X] > first) & (line[:, X] < last)
            for start, stop in _get_runs(exists):
                part = line[start : stop + 1]
                guides.append(_Guide(X, part, ([first], [1.0]), (0.0, 2.0)))
        return guides

    def _get_curve(self, line, ends, axis):
        """Get points on a smooth curve through the frames to the ends of the hull

        Near a frame, the end can make a sudden turn. That shouldn't affect the rest of
        the curve, so then it is a separate piece. The change to that is gradual.

        :param line: Points on the frames
        :param ends: Point at either end of the curve, None if it ends at a frame
        :param axis: Axis perpendicular to the curve
        """
        line = np.array(line)
        spacing = np.diff(self._frame_xs).mean()
        weights = []
        for i, end in enumerate(ends):
            gap = 0.0 if end is None else (end[0] - line[-i, 0]) * (1 if i else -1)
            if gap < self.tolerance:
                ends[i] = None
            weight = np.clip((gap / spacing - 0.25) / 0.5, 0.0, 1.0)
            weights.append(weight**2 * (3 - 2 * weight))

        cls = Waterline if axis == Z else Vertical
        parts, slopes = [line], [None, None]
        if len(line) > 1:
            (spline,) = cls(line.tolist()).get_splines()
            parts = [np.asarray(spline.to_line())]
            directions = np.diff(spline.points, axis=0)[[0, -1]]
            slopes = (directions[:, 1] / directions[:, 0]).tolist()
        for i, (end, slope) in enumerate(zip(ends, slopes)):
            if end is None:
                continue
            start = line[-i]
            tangent = change = end - start
            if slope is not None:
                tangent = np.array([change[0], slope * change[0]])
                if axis == Z:
                    tangent[1] = max(tangent[1], -start[1])
            ts = np.linspace(0, 1, 9)[1:, None]
            part = start + tangent * ts + (change - tangent) * ts**2
            parts.insert(i * len(parts), part if i else part[::-1])
        result = np.concatenate(parts)
        result[:, 0] = np.maximum.accumulate(result[:, 0])

        whole = [line]
        for i, (end, weight) in enumerate(zip(ends, weights)):
            if end is not None and weight > 0.0:
                whole.insert(i * len(whole), end[None])
        if len(whole) == 1:
            return result
        whole = np.concatenate(whole)
        whole = np.asarray(cls(whole.tolist()).to_line())
        whole[:, 0] = np.maximum.accumulate(whole[:, 0])
        xs = np.union1d(result[:, 0], whole[:, 0])
        weight = np.interp(xs, xs[[0, -1]], weights)
        separate = np.interp(xs, result[:, 0], result[:, 1])
        whole = np.interp(xs, whole[:, 0], whole[:, 1])
        # Beyond the whole curve is a piece with a sudden turn
        return np.column_stack((xs, separate + weight * (whole - separate)))

    def _divide(self, line, factor=1.0):
        """Get points at regular distances on a line, without its ends

        :param line: Points. Other values may come after the coordinates
        :param factor: Distance, relative to that between the rows
        """
        distances = _get_distances(line[:, :3])
        count = max(1, round(distances[-1] / (factor * self.row_distance)))
        at = np.linspace(0.0, distances[-1], count + 1)[1:-1]
        return np.column_stack([np.interp(at, distances, c) for c in line.T])

    def _has_distance(self, points, others, is_polygon=False, factor=0.6):
        """Get which points aren't close to other points

        :param is_polygon: Whether the other points are the corners of a polygon
        :param factor: Smallest distance, relative to that between the rows
        """
        if len(points) == 0 or len(others) == 0:
            return np.ones(len(points), dtype=bool)
        if is_polygon:
            ts = np.arange(4)[:, None, None] / 4
            others = others * (1 - ts) + np.roll(others, -1, axis=0) * ts
        distances, _ = cKDTree(others.reshape(-1, 3)).query(points)
        return distances > factor * self.row_distance

    def _keep_distance(self, points, *args):
        return points[self._has_distance(points, *args)]


class _Guide:
    """Curve that the surface follows: a waterline or vertical through the frames"""

    def __init__(self, axis, line, steepness, limits):
        """Create guide

        :param axis: Axis perpendicular to the curve. X for the center line
        :param line: Points on the curve (3D), in order of x position
        :param steepness: Tuple with x positions and the steepness of the surface there
        :param limits: The surface only follows the curve where the steepness is between
            these
        """
        self.axis, self.line = axis, line
        self._steepness, self._limits = steepness, limits

    def is_used(self, xs):
        """Get whether the surface follows the curve at x positions"""
        steepness = np.interp(xs, *self._steepness)
        return (steepness >= self._limits[0]) & (steepness < self._limits[1])

    def move(self, xs, offsets):
        """Move the curve

        :param xs: X positions of the offsets
        :param offsets: Offsets in the directions of y and z
        """
        line = self.line
        inside = xs[(xs > line[0, X]) & (xs < line[-1, X])]
        line = np.concatenate((line, _interpolate(inside, line[:, X], line)))
        line = line[np.argsort(line[:, X], kind="stable")]
        line[:, Y:] += _interpolate(line[:, X], xs, offsets)
        line[:, Y] = np.maximum(line[:, Y], 0.0)
        self.line = line


class _Crossings:
    """Crossings of lines around the hull with waterlines or verticals"""

    def __init__(self, lines, levels, axis, other):
        self.levels = levels
        shape = (len(lines), len(levels))
        self.x, self.other = np.zeros(shape), np.zeros(shape)
        self.steepness = np.ones(shape)
        self.exists = np.zeros(shape, dtype=bool)
        self.edges = []  # Edges of the surface that the lines reach
        for i, line in enumerate(lines):
            branch = get_branch(line[:, axis])
            line = line[branch]
            values = np.maximum.accumulate(line[:, axis])
            self.exists[i] = (levels >= values[0]) & (levels <= values[-1])
            self.x[i] = np.interp(levels, values, line[:, X])
            self.other[i] = np.interp(levels, values, line[:, other])
            if len(line) > 1:
                changes = np.abs(np.diff(line, axis=0))
                lengths = np.maximum(np.hypot(changes[:, Y], changes[:, Z]), 1e-12)
                segments = np.searchsorted(values, levels) - 1
                segments = np.clip(segments, 0, len(changes) - 1)
                self.steepness[i] = (changes[:, Z] / lengths)[segments]
            ends = (branch[0], branch[-1])
            last = len(lines[i]) - 1
            self.edges.append([k for k, end in enumerate((0, last)) if end in ends])


def _cut(patches, axis, level):
    """Get the longest line on which patches cross a plane

    :param patches: List of tuples with points and triangles
    :param axis: Axis perpendicular to the plane
    :param level: Position of the plane on the axis
    :return: Array with points, which is empty when the patches don't cross the plane
    """
    if not patches:
        return np.empty((0, 3))
    counts = np.cumsum([0] + [len(points) for points, _ in patches])
    points, index = np.unique(
        np.concatenate([p for p, _ in patches]) + 0.0, axis=0, return_inverse=True
    )
    triangles = [t + count for (_, t), count in zip(patches, counts)]
    triangles = index.reshape(-1)[np.concatenate(triangles)]
    above = points[:, axis] >= level
    # A triangle links the two edges on which it crosses the plane
    links = {}
    for triangle in triangles[np.ptp(above[triangles].astype(int), axis=1) > 0]:
        edges = [
            (int(min(i, j)), int(max(i, j)))
            for i, j in zip(triangle, np.roll(triangle, 1))
            if above[i] != above[j]
        ]
        for edge, other in (edges, edges[::-1]):
            links.setdefault(edge, []).append(other)
    lines = []
    while links:
        edge = next((e for e, others in links.items() if len(others) == 1), None)
        edge = next(iter(links)) if edge is None else edge
        line = []
        while edge is not None:
            line.append(edge)
            edge = next((e for e in links.pop(edge) if e in links), None)
        start, end = points[np.array(line).T]
        fractions = (level - start[:, axis]) / (end - start)[:, axis]
        line = start + (end - start) * fractions[:, None]
        is_new = np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-9
        lines.append(line[np.concatenate(([True], is_new))])
    return max(lines, key=lambda line: _get_distances(line)[-1], default=points[:0])


def _to_3d(frame):
    yz = np.asarray(frame.yz, dtype=float).reshape(-1, 2)
    if len(yz) < 2:
        raise ValueError(f"Frame at x={frame.x} needs at least two points")
    return np.column_stack((np.full(len(yz), frame.x), yz))


def _get_direction(lines):
    """Get direction in the plane of the frames, in which all lines go forward

    :param lines: Points of a section on the frames and the ends of the hull
    :return: Vector with y and z
    """
    total = np.sum([line[-1] - line[0] for line in lines], axis=0)[Y:]
    segments = []
    for line in lines:
        distances = _get_distances(line)
        at = np.linspace(0.0, distances[-1], 17)
        points = np.column_stack([np.interp(at, distances, c) for c in line[:, Y:].T])
        segments.append(np.diff(points, axis=0))
    segments = np.concatenate(segments)
    lengths = np.linalg.norm(segments, axis=1)
    segments = segments[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    # Only use another direction than the average when that is necessary
    angles = np.arctan2(total[1], total[0]) + np.radians(np.arange(-85, 86, 5))
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    progress = np.min(directions @ segments.T, axis=1)
    middle = len(angles) // 2
    return directions[middle if progress[middle] > 0.2 else np.argmax(progress)]


def _join(*lines):
    """Join lines to one. Leaves out points that are the same as the previous one"""
    points = np.concatenate(lines)
    is_new = np.any(points != np.roll(points, 1, axis=0), axis=1)
    return points[is_new]


def _stack(lines, size=3):
    return np.concatenate([np.empty((0, size)), *lines])


def _get_runs(exists):
    """Get first and last index of all uninterrupted series"""
    changes = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(int), [0]))))
    return [(int(i), int(j) - 1) for i, j in zip(changes[::2], changes[1::2])]


def _keep_on_center(xs, ys, points):
    """Keep a curve on the center line between points that are both there

    A smooth curve through the points wouldn't stay there.

    :param xs: X positions on the curve
    :param ys: Distances to the center line. These are changed
    :param points: Array with x and y of points on the curve, in order of x position
    """
    is_center = points[:, 1] == 0.0
    for i in np.flatnonzero(is_center[:-1] & is_center[1:]):
        ys[(xs >= points[i, 0]) & (xs <= points[i + 1, 0])] = 0.0


def _find_end(edges, start, stop, level, axis):
    """Find point where a guide leaves the surface through an edge

    :param edges: Points on the edges (length, edge, 3)
    :param start: Row where the guide still is on the surface
    :param stop: Row where it isn't any more
    """
    step = 1 if stop > start else -1
    found = []
    for i in range(edges.shape[1]):
        edge = edges[np.arange(start, stop + step, step), i]
        above = edge[:, axis] > level
        changes = np.flatnonzero(above[1:] != above[:-1])
        if len(changes):
            p1, p2 = edge[changes[0]], edge[changes[0] + 1]
            point = p1 + (p2 - p1) * (level - p1[axis]) / (p2[axis] - p1[axis])
            found.append((changes[0], point))
    return min(found, key=lambda item: item[0])[1] if found else None


def _project(points, line):
    """Get distance of points to a line and their position on it, as fractional index"""
    changes = np.diff(line, axis=0)
    sizes = np.maximum(np.sum(changes**2, axis=1), 1e-30)
    ts = np.sum((points[:, None] - line[None, :-1]) * changes, axis=2) / sizes
    ts = np.clip(ts, 0.0, 1.0)
    nearest = line[None, :-1] + changes * ts[:, :, None]
    distances = np.linalg.norm(points[:, None] - nearest, axis=2)
    index = np.argmin(distances, axis=1)
    rows = np.arange(len(points))
    return distances[rows, index], index + ts[rows, index]


def _interpolate(xs, positions, values):
    return np.column_stack([np.interp(xs, positions, c) for c in values.T])


def _get_points_at(xs, line):
    """Get y and z of a line at x positions. These are NaN beyond the line"""
    line = line if line[0, X] <= line[-1, X] else line[::-1]
    positions = np.maximum.accumulate(line[:, X])
    result = _interpolate(xs, positions, line[:, Y:])
    result[(xs < positions[0]) | (xs > positions[-1])] = np.nan
    return result


def _get_distances(line):
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _interpolate_at(point1, point2, x):
    return point1 + (point2 - point1) * (x - point1[0]) / (point2[0] - point1[0])
