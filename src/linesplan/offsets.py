"""Offsets that make the hull surface follow waterlines and verticals between the frames"""

import numpy as np

from .lines import Waterline

# Smallest distance between two sections, relative to the length of the hull
SPACING = 2e-4

# Distance above and below the curves over which the offsets disappear, relative to the
# length of the section
REACH = 0.3

# Distance below the top of the section over which the offsets of a curve get smaller,
# relative to the length of the section. Otherwise, there would be a step where a curve
# continues above the deck
TOP = 0.02

# Largest distance between a curve and a frame that it crosses, relative to the length of
# the hull
MAX_DISTANCE = 0.01


class Offsets:
    """Offsets of cross sections of the surface

    Every curve has one point in the plane of a section. The offset of the surface is the
    distance to that point and it changes gradually between the curves. There is none at
    the frames, at the ends of the curves and at the ends of the sections. Between two
    frames, a curve that isn't on the surface at both of these, doesn't matter.
    """

    def __init__(self, curves, frame_xs):
        """Create offsets

        :param curves: Waterlines and verticals
        :param frame_xs: X positions of the frames
        """
        self._frame_xs = np.asarray(frame_xs, dtype=float)
        lines = [np.array(curve.to_line()) for curve in curves]
        for line in lines:
            line[:, 0] = np.maximum.accumulate(line[:, 0])
        self._ends = [line[[0, -1], 0] for line in lines]
        # The sections are where the curves have points
        length = np.ptp(self._frame_xs)
        spacing = SPACING * length
        self._max_distance = MAX_DISTANCE * length
        nodes = np.unique(np.concatenate((self._frame_xs, *self._ends)))
        xs = np.concatenate([line[:, 0] for line in lines])
        xs = np.unique(np.round(xs / spacing)) * spacing
        nearest = np.clip(np.searchsorted(nodes, xs), 1, len(nodes) - 1)
        distances = np.minimum(
            np.abs(xs - nodes[nearest - 1]), np.abs(nodes[nearest] - xs)
        )
        xs = xs[(distances > spacing) & (xs > nodes[0]) & (xs < nodes[-1])]
        self.xs = np.union1d(nodes, xs)

        # Points of the curves (curve, section, 2) with y and z
        self._targets = np.full((len(curves), len(self.xs), 2), np.nan)
        for target, curve, line, ends in zip(self._targets, curves, lines, self._ends):
            inside = (self.xs >= ends[0]) & (self.xs <= ends[1])
            values = np.interp(self.xs[inside], line[:, 0], line[:, 1])
            is_waterline = isinstance(curve, Waterline)
            target[inside, 0 if is_waterline else 1] = values
            target[inside, 1 if is_waterline else 0] = (
                curve.z if is_waterline else curve.y
            )

    def get(self, points, order, is_corner):
        """Get offsets of points on the sections

        :param points: Points of the surface in the plane of each section (section, point,
            2). Coordinates are NaN where a section has no point
        :param order: Numbers that are higher for the next point on the section (section,
            point)
        :param is_corner: For each point whether the sections have a corner there
        :return: Array with the offsets of the points
        """
        # Move the missing points to the end, where they repeat the last point
        is_missing = np.isnan(points[:, :, 0])
        order = np.argsort(np.where(is_missing, np.inf, order), axis=1, kind="stable")
        counts = np.sum(~is_missing, axis=1)
        last = np.maximum(counts - 1, 0)[:, None]
        rows = np.arange(len(points))[:, None]
        index = np.minimum(np.arange(points.shape[1]), last)
        sections = points[rows, order[rows, index]]
        corners = np.asarray(is_corner)[order[rows, index]]
        steps = np.diff(sections, axis=1)
        lengths = np.linalg.norm(steps, axis=2)
        positions = np.cumsum(np.pad(lengths, ((0, 0), (1, 0))), axis=1)

        has_section = counts > 1
        stops, offsets = self._get_gaps(sections, corners, lengths, positions)
        offsets[:, ~has_section] = 0.0
        moved = _interpolate(stops, offsets, positions)
        result = np.zeros(points.shape)
        result[rows, order] = moved
        result[is_missing] = np.nan
        return result

    def _get_gaps(self, sections, corners, lengths, positions):
        """Get distances between the curves and the surface

        :return: Tuple of arrays: positions on the sections (curve, section) and distances
            (curve, section, 2)
        """
        ends = positions[:, -1]
        tangents = _get_tangents(sections, corners, lengths)
        stops = np.empty(self._targets.shape[:2])
        gaps = np.zeros(self._targets.shape)
        for i, (target, limits) in enumerate(zip(self._targets, self._ends)):
            exists = ~np.isnan(target[:, 0])
            stop, gap = _project(
                target[exists],
                *(a[exists] for a in (sections, lengths, positions)),
                *(a[exists] for a in tangents),
            )
            # The surface has to remain the same at the frames and the ends of the curve
            xs = self.xs[exists]
            nodes = self._frame_xs
            nodes = nodes[(nodes > limits[0]) & (nodes < limits[1])]
            at = np.searchsorted(xs, [limits[0], *nodes, limits[1]])
            is_far = np.linalg.norm(gap[at], axis=1) > self._max_distance
            parts = np.clip(np.searchsorted(xs[at], xs), 1, len(at) - 1)
            is_far = is_far[parts - 1] | is_far[parts]
            for axis in range(2):
                gap[:, axis] -= np.interp(xs, xs[at], gap[at, axis])
            length = np.maximum(ends[exists], 1e-12)
            margins = np.minimum(stop / length / 1e-9, (1 - stop / length) / TOP)
            gap *= np.where(is_far, 0.0, np.clip(margins, 0.0, 1.0))[:, None]
            gaps[i, exists] = gap
            stops[i] = ends
            stops[i, exists] = stop
        return stops, gaps


def _get_tangents(sections, corners, lengths):
    """Get directions of the sections at the start and the end of their segments"""
    sizes = np.maximum(lengths, 1e-12)[:, :, None]
    slopes = np.diff(sections, axis=1) / sizes
    h1, h2 = sizes[:, :-1], sizes[:, 1:]
    middle = (h2 * slopes[:, :-1] + h1 * slopes[:, 1:]) / (h1 + h2)
    # Corners, and next to points that are at the same place
    is_end = corners[:, 1:-1] | (np.minimum(h1, h2)[:, :, 0] < 1e-9)
    starts, stops = slopes.copy(), slopes.copy()
    starts[:, 1:] = np.where(is_end[:, :, None], slopes[:, 1:], middle)
    stops[:, :-1] = np.where(is_end[:, :, None], slopes[:, :-1], middle)
    return starts, stops


def _project(targets, sections, lengths, positions, starts, stops):
    """Get nearest points on sections, which are smooth curves through their points

    :param targets: Point for each of the sections
    :return: Tuple of arrays: position on the section and distance as vector
    """
    rows = np.arange(len(targets))
    steps = np.diff(sections, axis=1)
    sizes = np.maximum(lengths, 1e-12)
    ts = np.sum((targets[:, None] - sections[:, :-1]) * steps, axis=2) / sizes**2
    ts = np.clip(ts, 0.0, 1.0)
    vectors = sections[:, :-1] + steps * ts[:, :, None] - targets[:, None]
    index = np.argmin(np.sum(vectors**2, axis=2), axis=1)
    t = ts[rows, index]
    h = lengths[rows, index]
    p1, p2 = sections[rows, index], sections[rows, index + 1]
    m1, m2 = (m[rows, index] * h[:, None] for m in (starts, stops))
    a, b = 2 * (p1 - p2) + m1 + m2, 3 * (p2 - p1) - 2 * m1 - m2
    for _ in range(3):
        u = t[:, None]
        point = ((a * u + b) * u + m1) * u + p1
        slope = (3 * a * u + 2 * b) * u + m1
        size = np.maximum(np.sum(slope**2, axis=1), 1e-24)
        t = np.clip(t + np.sum((targets - point) * slope, axis=1) / size, 0.0, 1.0)
    u = t[:, None]
    gaps = targets - (((a * u + b) * u + m1) * u + p1)
    return positions[rows, index] + t * h, gaps


def _interpolate(stops, values, positions):
    """Interpolate without exceeding the values (monotone cubic interpolation)

    :param stops: Positions of the values (curve, section)
    :param values: Values (curve, section, 2)
    :param positions: Positions for which to interpolate (section, point). The values are
        zero at the first and last of these
    :return: Array (section, point, 2)
    """
    ends = positions[:, -1]
    reach = REACH * ends
    zeros = np.zeros(ends.shape)
    lowest = np.maximum(stops.min(axis=0) - reach, 0.0)
    exists = stops < ends
    highest = np.where(exists, stops, 0.0).max(axis=0) + reach
    extra = np.stack((zeros, lowest, np.minimum(highest, ends), ends))
    stops = np.concatenate((stops, extra)).T
    values = np.concatenate((values, np.zeros((len(extra), *values.shape[1:]))))
    values = values.transpose(1, 0, 2)
    rows = np.arange(len(stops))[:, None]
    order = np.argsort(stops, axis=1, kind="stable")
    stops, values = stops[rows, order], values[rows, order]

    h = np.maximum(np.diff(stops, axis=1), 1e-9)[:, :, None]
    slopes = np.diff(values, axis=1) / h
    w1, w2 = 2 * h[:, 1:] + h[:, :-1], h[:, 1:] + 2 * h[:, :-1]
    s1, s2 = slopes[:, :-1], slopes[:, 1:]
    is_monotone = s1 * s2 > 0.0
    s1, s2 = np.where(is_monotone, s1, 1.0), np.where(is_monotone, s2, 1.0)
    middle = np.where(is_monotone, (w1 + w2) / (w1 / s1 + w2 / s2), 0.0)
    tangents = np.pad(middle, ((0, 0), (1, 1), (0, 0)))

    index = np.sum(positions[:, :, None] >= stops[:, None, :], axis=2) - 1
    index = np.clip(index, 0, stops.shape[1] - 2)
    h = h[rows, index]
    t = np.clip((positions - stops[rows, index])[:, :, None] / h, 0.0, 1.0)
    v1, v2 = values[rows, index], values[rows, index + 1]
    m1, m2 = tangents[rows, index] * h, tangents[rows, index + 1] * h
    a, b = 2 * (v1 - v2) + m1 + m2, 3 * (v2 - v1) - 2 * m1 - m2
    return ((a * t + b) * t + m1) * t + v1
