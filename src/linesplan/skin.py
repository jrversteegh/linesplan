"""Hull surface through the frames, guided by waterlines and verticals"""

import numpy as np
from scipy import interpolate

from .lines import Vertical, Waterline, get_branch

X, Y, Z = range(3)


class Skin:
    """Surface through the frames of a lines plan

    Between the frames, waterlines guide the surface where it is steep and verticals
    where it is flat. These cross the frames and end at the edges of the hull. Chines
    are edges as well, so all frames need to have the same number of chines.

    If the lines plan has a center line, the bottom of the surface follows it between
    the frames. Beyond the first and last frame, the surface continues to the transom
    and the center line, if the lines plan has these.
    """

    # Number of segments between two frames, between the first or last two frames,
    # between the first or last frame and the end of the hull, and along a frame
    segments_x = 4
    segments_x_end = 8
    segments_end = 8
    segments_yz = 64

    # Number of guides along the largest dimension of the frames
    guide_count = 25

    # Points on the end of the hull closer than this to the frame, are on the frame
    tolerance = 1e-3

    # The guides need the edges at more positions than the resulting surface has
    _fine_x = 4

    def __init__(self, lines):
        """Create skin

        :param lines: Lines plan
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
        self._frame_xs = xs
        self._set_rows()
        self._set_columns()

    def _set_rows(self):
        """Set x positions at which to calculate the surface"""
        xs = self._frame_xs
        rows = [xs[:1]]
        for i in range(len(xs) - 1):
            is_end = i in (0, len(xs) - 2)
            segments = self.segments_x_end if is_end else self.segments_x
            rows.append(np.linspace(xs[i], xs[i + 1], segments + 1)[1:])
        self.xs = np.concatenate(rows)
        self.frame_rows = np.searchsorted(self.xs, xs - 1e-9)
        # Move rows to the corners in the center line
        if self.lines.center_line:
            others = np.setdiff1d(np.arange(len(self.xs)), self.frame_rows)
            corners = [
                self.lines.center_line.xz[c] for c in self.lines.center_line.chines
            ]
            for x, _ in corners:
                if xs[0] < x < xs[-1] and np.abs(xs - x).min() > self.tolerance:
                    i = others[np.argmin(np.abs(self.xs[others] - x))]
                    if self.xs[i - 1] < x < self.xs[i + 1]:
                        self.xs[i] = x

        # Edges are calculated at more positions than the rest
        count = len(self.xs) - 1
        self._edge_xs = np.interp(
            np.arange(count * self._fine_x + 1) / self._fine_x,
            np.arange(count + 1),
            self.xs,
        )
        spline = interpolate.make_interp_spline(
            xs, np.eye(len(xs)), k=min(3, len(xs) - 1)
        )
        self._lengthwise = spline(self._edge_xs)
        self._end_slopes = spline(xs[[0, -1]], nu=1)

    def _set_columns(self):
        """Set relative positions in the sections at which to calculate the surface"""
        sections = [list(frame.sections()) for frame in self.lines.frames]
        lengths = []
        for section in zip(*sections):
            is_straight = all(len(line) == 2 for line in section)
            length = max(_get_distances(np.asarray(line))[-1] for line in section)
            lengths.append(0.0 if is_straight else length)
        total = sum(lengths) or 1.0
        self._counts = [
            max(4, round(self.segments_yz * length / total)) if length else 1
            for length in lengths
        ]
        self._chines = np.cumsum(self._counts)[:-1].tolist()

    def get_points(self):
        """Get array (length, girth, 3) with points on one side of the hull"""
        frames = self._get_frames()
        chines = self._chines
        ends = [0, *chines, frames.shape[1] - 1]

        loft = np.tensordot(self._lengthwise, frames, axes=1)
        loft[:, :, Y] = np.maximum(loft[:, :, Y], 0.0)
        loft[:, :, Z] += self._get_keel_shift(loft[:, :, Z])
        slopes = np.tensordot(self._end_slopes, frames, axes=1)

        # Collect the frames and ends of the hull that the guides cross, with their row
        crossed = frames
        rows = self.frame_rows
        surface = loft
        fine_rows = np.zeros(len(loft), dtype=bool)
        fine_rows[:: self._fine_x] = True
        stern, cut_off = self._get_stern(frames[0], chines)
        if stern is not None:
            if cut_off is not None:
                self._follow_edge(loft, frames[:, chines[0]], cut_off, chines[0])
            end = self._get_end(frames[0], slopes[0], stern)[::-1]
            surface = np.concatenate((end, surface))
            fine_rows = np.concatenate((np.ones(len(end), dtype=bool), fine_rows))
            crossed = np.concatenate((stern[None], crossed))
            rows = np.concatenate(([0], rows + len(end)))
        bow = self._get_center_line(frames[-1], 1.0)
        if bow is not None:
            end = self._get_end(frames[-1], slopes[1], bow)
            surface = np.concatenate((surface, end))
            fine_rows = np.concatenate((fine_rows, np.ones(len(end), dtype=bool)))
            crossed = np.concatenate((crossed, bow[None]))
            rows = np.concatenate((rows, [rows[-1] + len(end)]))

        points = surface[fine_rows]
        edge_rows = np.flatnonzero(fine_rows)[rows]
        for i, count in enumerate(self._counts):
            if count > 1:
                section = slice(ends[i], ends[i + 1] + 1)
                edges = surface[:, [ends[i], ends[i + 1]]]
                self._guide(points[:, section], crossed[:, section], edges, edge_rows)
        points[rows] = crossed
        return points

    def _get_frames(self):
        """Get points of the frames, at the same relative positions in each section"""
        result = []
        for frame in self.lines.frames:
            line = []
            for section, count in zip(frame.sections(), self._counts):
                section = np.asarray(section, dtype=float)
                at = np.linspace(0, 1, count + 1)
                points = _interpolate_line(section, _get_fractions(section), at)
                line.append(points[1 if line else 0 :])
            yz = np.concatenate(line)
            result.append(np.column_stack((np.full(len(yz), frame.x), yz)))
        return np.array(result)

    def _get_keel_shift(self, z):
        """Get vertical shift that makes the bottom follow the center line

        The frames don't shift. The shift only affects the surface close to the bottom.
        """
        center_line = self.lines.center_line
        if not center_line:
            return 0.0
        points = np.asarray(center_line.to_line())
        # Leave out the parts beyond the frames
        xs = self._edge_xs
        inside = (points[:, 0] > xs[0]) & (points[:, 0] < xs[-1])
        if not inside.any():
            return 0.0
        first, last = np.flatnonzero(inside)[[0, -1]]
        points = points[max(first - 1, 0) : last + 2]
        if np.any(np.diff(points[:, 0]) <= 0.0):
            return 0.0  # Center line has more than one height at the same position
        shift = np.interp(xs, points[:, 0], points[:, 1]) - z[:, 0]
        on_frames = self.frame_rows * self._fine_x
        shift -= np.interp(xs, xs[on_frames], shift[on_frames])
        return shift[:, None] * _get_influence(z - z[:, :1], shift)

    def _follow_edge(self, loft, corners, edge, column):
        """Move a chine near the stern to the edge of the transom

        :param loft: Points between the frames. These are changed
        :param corners: Points of the frames at the chine
        :param edge: Points on the edge of the transom, between the first frames
        :param column: Column of the chine
        """
        points = np.concatenate((corners, edge))[:, [X, Y]]
        points = points[np.argsort(points[:, 0], kind="stable")]
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        points = points[np.concatenate(([True], distances > self.tolerance))]
        line = np.asarray(Waterline(points.tolist()).to_line())
        shift = np.interp(self._edge_xs, line[:, 0], line[:, 1])
        shift -= loft[:, column, Y]
        distances = np.cumsum(
            np.linalg.norm(np.diff(loft[:, column:], axis=1), axis=2), axis=1
        )
        loft[:, column + 1 :, Y] += shift[:, None] * _get_influence(distances, shift)
        loft[:, : column + 1, Y] += shift[:, None] * np.linspace(0, 1, column + 1)

    def _guide(self, points, crossed, edges, edge_rows):
        """Move points of a section of the surface to the waterlines and verticals

        :param points: Points of the section. These are changed
        :param crossed: Points of the section on the frames and the ends of the hull
        :param edges: Points on the first and last edge of the section
        :param edge_rows: Row in edges of every frame and end of the hull
        """
        changes = np.diff(points, axis=1)
        changes = np.concatenate((changes[:, :1], changes, changes[:, -1:]), axis=1)
        changes = np.abs(changes[:, 1:] + changes[:, :-1])
        lengths = np.maximum(np.hypot(changes[:, :, Y], changes[:, :, Z]), 1e-12)
        steepness = np.clip((changes[:, :, Z] / lengths - 0.5) / 0.4, 0.0, 1.0)
        steepness = steepness**2 * (3 - 2 * steepness)

        moves = {}
        for axis, other, weight in ((Z, Y, steepness), (Y, Z, 1.0 - steepness)):
            if weight.max() > 0.0:
                moves[other] = weight * self._get_moves(
                    points, crossed, edges, edge_rows, axis, other
                )
        for other, move in moves.items():
            points[:, :, other] += move

    def _get_moves(self, points, crossed, edges, edge_rows, axis, other):
        """Get distance of points to the guides, in the plane of these guides

        :param axis: Axis perpendicular to the guides: Z for waterlines, Y for verticals
        :param other: Axis along which to get the distance
        """
        low, high = crossed[:, :, axis].min(), crossed[:, :, axis].max()
        pitch = np.ptp(crossed[:, :, Y:], axis=(0, 1)).max() / self.guide_count
        count = int(np.ceil((high - low) / pitch))
        levels = low + (np.arange(count) + 0.5) * (high - low) / max(count, 1)

        on_frames = _Crossings(crossed, levels, axis, other)
        on_points = _Crossings(points, levels, axis, other)
        distances = np.full(on_points.x.shape, np.nan)
        for i, level in enumerate(levels):
            crossings = np.column_stack((on_frames.x[:, i], on_frames.other[:, i]))
            for first, last in _get_runs(on_frames.exists[:, i]):
                line = crossings[first : last + 1].tolist()
                ends = []
                for row, step in ((first, -1), (last, 1)):
                    end = None
                    if 0 <= row + step < len(crossed):
                        end = _find_end(
                            edges[:, on_frames.edges[row]],
                            edge_rows[row],
                            edge_rows[row + step],
                            level,
                            axis,
                        )
                        end = None if end is None else end[[X, other]]
                    elif len(line) > 1 and not self._is_frame(crossed[row]):
                        end = np.array(line.pop(0 if step < 0 else -1))
                    ends.append(end)
                guide = self._get_guide(line, ends, level, axis)
                if len(guide) < 2:
                    continue
                x = on_points.x[:, i]
                on_guide = (
                    on_points.exists[:, i] & (x >= guide[0, 0]) & (x <= guide[-1, 0])
                )
                distances[on_guide, i] = (
                    np.interp(x[on_guide], guide[:, 0], guide[:, 1])
                    - on_points.other[on_guide, i]
                )
        return on_points.spread(distances)

    def _is_frame(self, points):
        """Whether points are on the first or last frame instead of on the end"""
        x = points[:, X]
        return np.ptp(x) == 0.0 and x[0] in self._frame_xs[[0, -1]]

    def _get_guide(self, crossings, ends, level, axis):
        """Get points on waterline or vertical, in order of x position

        The guide is a smooth curve through the frames. From there, it continues to the
        ends of the hull. A sudden turn at the end doesn't affect the rest this way.

        :param crossings: Points on the frames
        :param ends: Point at either end of the guide, None if it ends at a frame
        """
        if axis == Z:
            curve = Waterline(crossings, z=level)
        else:
            curve = Vertical(crossings, y=level)
        result = np.asarray(crossings)
        slopes = [None, None]
        if len(crossings) > 1:
            (spline,) = curve.get_splines()
            result = np.asarray(spline.to_line())
            directions = np.diff(spline.points, axis=0)[[0, -1]]
            slopes = (directions[:, 1] / directions[:, 0]).tolist()
        parts = [result]
        for i, (end, slope) in enumerate(zip(ends, slopes)):
            if end is None:
                continue
            start = result[-i]
            change = end - start
            if abs(change[0]) < self.tolerance:
                continue
            tangent = change
            if slope is not None:
                tangent = np.array([change[0], slope * change[0]])
                tangent[1] = max(tangent[1], -start[1])
            ts = np.linspace(0, 1, self.segments_end + 1)[1:, None]
            part = start + tangent * ts + (change - tangent) * ts**2
            parts.insert(0 if i == 0 else len(parts), part[::-1] if i == 0 else part)
        return np.concatenate(parts)

    def _get_end(self, start, slopes, end):
        """Get surface between the first or last frame and the end of the hull

        :param start: Points on the frame
        :param slopes: Direction of the surface at the frame, per unit of x
        :param end: Points on the end of the hull
        """
        is_close = np.linalg.norm(end - start, axis=1) < self.tolerance
        end = np.where(is_close[:, None], start, end)
        change = slopes * (end[:, :1] - start[:, :1])
        # Don't cross the center line on the way to a sharp end
        change[:, 1] = np.maximum(change[:, 1], -start[:, 1])
        ts = np.linspace(0, 1, self.segments_end + 1)[1:, None, None]
        return start + change * ts + (end - start - change) * ts**2

    def _get_stern(self, frame, chines):
        """Get points on the stern and the part of the transom before the first frame"""
        transom = self.lines.transom
        if transom:
            return self._get_transom(frame, chines, transom)
        return self._get_center_line(frame, -1.0), None

    def _get_transom(self, frame, frame_chines, transom):
        """Get points on the transom that correspond with those on the first frame"""
        x = frame[0, 0]
        points = np.asarray(transom.xyz, dtype=float)
        chines = list(transom.chines)
        cut_off = None
        if points[0, 0] > x:
            # Bottom is before the first frame. Cut it off and start at the center line
            i = int(np.argmax(points[:, 0] <= x))
            if points[i, 0] > x or not chines or i <= chines[0]:
                raise ValueError("First frame should be before the transom")
            cut = _interpolate_at(points[i - 1], points[i], x)
            cut_off = points[chines[0] : i]
            points = np.concatenate(([cut * [1.0, 0.0, 1.0], cut], points[i:]))
            chines = [1] + [c - i + 2 for c in chines[1:]]

        result = []
        frame_ends = [0, *frame_chines, len(frame) - 1]
        ends = [0, *chines, len(points) - 1]
        for i in range(len(ends) - 1):
            on_frame = _get_fractions(frame[frame_ends[i] : frame_ends[i + 1] + 1])
            section = points[ends[i] : ends[i + 1] + 1]
            section = _interpolate_line(section, _get_fractions(section), on_frame)
            result.append(section[1 if i else 0 :])
        return np.concatenate(result), cut_off

    def _get_center_line(self, frame, direction):
        """Get points on the center line that correspond with those on a frame

        :param frame: Points on the first or last frame
        :param direction: Direction of the end of the hull: 1 for bow and -1 for stern
        """
        center_line = self.lines.center_line
        if not center_line or np.all(frame[:, 1] == 0.0):
            return None
        points = np.array([[x, 0.0, z] for x, z in center_line.to_line()])
        if direction > 0:
            points = points[::-1]
        # Points run from the top down now. Find the part beyond the frame
        distances = (points[:, 0] - frame[0, 0]) * direction
        count = int(np.argmax(distances <= 0.0)) if distances.min() <= 0.0 else 0
        if count == 0:
            return None
        start = frame[0] * [1.0, 0.0, 1.0]
        points = np.concatenate(([start], points[:count][::-1]))
        # Connect at about the same height. The part of the distance that isn't
        # vertical, keeps apart points at the same height
        return _interpolate_line(
            points, _get_fractions(points, 0.01), _get_fractions(frame, 0.01)
        )

    def get_surfaces(self):
        """Get list of arrays (length, girth, 3) with points on one side of the hull

        There is a surface for each section of the frames and one for the transom.
        """
        points = self.get_points()
        ends = [0, *self._chines, points.shape[1] - 1]
        result = [points[:, i : j + 1] for i, j in zip(ends[:-1], ends[1:])]
        if self.lines.transom:
            result.append(np.stack((points[0], points[0] * [1.0, 0.0, 1.0])))
        return result

    def get_mesh(self):
        """Get closed mesh of the hull

        The mesh has both sides of the hull. Without transom or center line, there are
        flat faces at the first and last frame. When the frames have no deck, a flat
        deck closes the hull.

        :return: Tuple of vertices and faces: a list of 3D points and a list with lists
            of vertex indices, counterclockwise when viewed from the outside
        """
        points = self.get_points()

        # Both sides share the vertices on the center line. These are at the ends of
        # the frames or, for a sharp bow or stern, the entire first or last frame.
        on_center = points[:, :, 1] < 1e-6
        shared = np.zeros_like(on_center)
        for i in (0, -1):
            shared[:, i] |= on_center[:, i].all()
            shared[i, :] |= on_center[i, :].all()
        points[shared, 1] = 0.0

        # The end of the hull may start at the frame. Then, points there coincide
        side = np.arange(shared.size).reshape(shared.shape)
        coincide = np.linalg.norm(np.diff(points, axis=0), axis=2) < 1e-9
        for i in range(1, len(points)):
            side[i] = np.where(coincide[i - 1], side[i - 1], side[i])
        is_shared = np.zeros(shared.size, dtype=bool)
        is_shared[side[shared]] = True
        other_side = np.where(is_shared[side], side, side + shared.size)

        # Every row is a closed loop around the hull
        loops = np.concatenate((side, other_side[:, ::-1]), axis=1)
        next_loops = np.roll(loops, -1, axis=1)
        quads = np.stack(
            (loops[:-1], next_loops[:-1], next_loops[1:], loops[1:]), axis=-1
        )
        faces = quads.reshape(-1, 4).tolist()
        for row, loop in ((0, loops[0, ::-1]), (-1, loops[-1])):
            if not shared[row].all():
                faces.append(loop.tolist())
        faces = [list(dict.fromkeys(face)) for face in faces]
        faces = [face for face in faces if len(face) > 2]

        # Only keep the vertices that are used
        vertices = np.concatenate((points, points * [1.0, -1.0, 1.0])).reshape(-1, 3)
        used = np.unique(np.concatenate(faces))
        index = dict(zip(used.tolist(), range(len(used))))
        return vertices[used].tolist(), [[index[v] for v in face] for face in faces]


class _Crossings:
    """Crossings of rows of points with waterlines or verticals"""

    def __init__(self, points, levels, axis, other):
        self.levels = levels
        self.values = points[:, :, axis]
        self.branches = [get_branch(values) for values in self.values]
        shape = (len(points), len(levels))
        self.x, self.other = np.zeros(shape), np.zeros(shape)
        self.exists = np.zeros(shape, dtype=bool)
        self.edges = []  # Edges of the surface that the rows reach
        last = points.shape[1] - 1
        for i, branch in enumerate(self.branches):
            values = np.maximum.accumulate(self.values[i, branch])
            self.x[i] = np.interp(levels, values, points[i, branch, X])
            self.other[i] = np.interp(levels, values, points[i, branch, other])
            self.exists[i] = (levels >= values[0]) & (levels <= values[-1])
            ends = (branch[0], branch[-1])
            self.edges.append([k for k, end in enumerate((0, last)) if end in ends])

    def spread(self, distances):
        """Interpolate distances at the crossings to all points. Edges don't move"""
        result = np.zeros(self.values.shape)
        last = result.shape[1] - 1
        for i, branch in enumerate(self.branches):
            known = ~np.isnan(distances[i])
            levels, row = self.levels[known], distances[i, known]
            values = np.maximum.accumulate(self.values[i, branch])
            if branch[0] in (0, last):
                levels = np.concatenate((values[:1], levels))
                row = np.concatenate(([0.0], row))
            if branch[-1] in (0, last):
                levels = np.concatenate((levels, values[-1:]))
                row = np.concatenate((row, [0.0]))
            if len(levels):
                result[i, branch] = np.interp(values, levels, row)
        return result


def _get_runs(exists):
    """Get first and last index of all uninterrupted series"""
    changes = np.flatnonzero(np.diff(np.concatenate(([0], exists.astype(int), [0]))))
    return [(int(i), int(j) - 1) for i, j in zip(changes[::2], changes[1::2])]


def _find_end(edges, start, stop, level, axis):
    """Find point where a guide leaves the surface through an edge

    :param edges: Points on the edges (length, edge, 3)
    :param start: Row where the guide still is on the surface
    :param stop: Row where it isn't any more
    """
    step = 1 if stop > start else -1
    for i in range(edges.shape[1]):
        edge = edges[np.arange(start, stop + step, step), i]
        above = edge[:, axis] > level
        changes = np.flatnonzero(above[1:] != above[:-1])
        if len(changes):
            p1, p2 = edge[changes[0]], edge[changes[0] + 1]
            return p1 + (p2 - p1) * (level - p1[axis]) / (p2[axis] - p1[axis])
    return None


def _get_influence(distances, shift):
    """Get how much points at a distance from an edge move along with that edge"""
    reach = np.maximum(4.0 * np.abs(shift), 1e-9)
    return np.clip(1.0 - distances / reach[:, None], 0.0, 1.0)


def _get_distances(line):
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _get_fractions(line, horizontal=None):
    """Get position of points along a line, as fraction of its length

    :param horizontal: When provided, use the height climbed instead of the length, plus
        this fraction of the length
    """
    segments = np.diff(line, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if horizontal is not None:
        lengths = np.maximum(segments[:, 2], 0.0) + horizontal * lengths
    result = np.concatenate(([0.0], np.cumsum(lengths)))
    return result / result[-1] if result[-1] > 0.0 else result


def _interpolate_line(line, positions, at):
    return np.column_stack([np.interp(at, positions, c) for c in np.transpose(line)])


def _interpolate_at(point1, point2, x):
    return point1 + (point2 - point1) * (x - point1[0]) / (point2[0] - point1[0])
