"""Network of frames, waterlines and verticals that cross each other

Each of these lines has its own splines. Where two lines cross in a view, they should be
at the same point in space. A change of one line moves the control points of the others,
so this remains the case."""

from functools import lru_cache

import numpy as np
from scipy import interpolate, linalg, sparse

from .lines import Frame, Vertical, Waterline

# Axis perpendicular to the plane of a line, the name of the position on that axis and the
# axes of its points
PLANES = {
    Frame: (0, "x", (1, 2)),
    Vertical: (1, "y", (0, 2)),
    Waterline: (2, "z", (0, 1)),
}

# Number of samples per knot span to find the crossings
SAMPLES = 64

# How easy the ends and chines of a line move, compared to its other control points
END_MOBILITY = 0.1

# Trades the size of the remaining gaps for that of the changes. Without any damping, lines
# that cross almost at the same point, get large changes
DAMPING = 1e-3

# Gaps and changes that don't matter, relative to the length of the hull
GAP_TOLERANCE = 1e-5
TOLERANCE = 1e-6


def get_network_lines(lines):
    """Get all lines of a lines plan that cross each other"""
    return lines.frames + lines.waterlines + lines.verticals


def to_3d(line, points=None):
    """Get 3D coordinates of points in the plane of a line

    :param points: The points of the line itself when not provided
    """
    _, name, axes = PLANES[type(line)]
    if points is None:
        points = line.yz if isinstance(line, Frame) else line.points
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    result = np.full((len(points), 3), getattr(line, name))
    result[:, axes] = points
    return result


@lru_cache(maxsize=256)
def _get_basis(knots, degree):
    """Get the weights of the control points at the samples of a spline"""
    spans = np.unique(knots)
    count = (len(spans) - 1) * SAMPLES + 1
    ts = np.interp(np.arange(count) / SAMPLES, np.arange(len(spans)), spans)
    return interpolate.BSpline.design_matrix(ts, np.array(knots), degree).toarray()


class _NetworkLine:
    """Line with its control points in a single array: the chines occur once"""

    def __init__(self, line, offset):
        self.line = line
        self.offset = offset  # Of the first control point in that of all lines
        self.axis, name, self.axes = PLANES[type(line)]
        self.position = getattr(line, name)
        self.starts, points = [], []
        for spline in line.splines:
            self.starts.append(max(len(points) - 1, 0))
            points += spline.points[1 if points else 0 :]
        self.points = np.array(points, dtype=float)
        self.bases = [_get_basis(tuple(s.knots), s.degree) for s in line.splines]

    def get_mobility(self):
        """Get how easy the coordinates of each of the control points move"""
        result = np.ones(self.points.shape)
        ends = [0, -1]
        result[[*self.starts, -1]] = END_MOBILITY
        if isinstance(self.line, Frame):
            # The center line remains the same
            result[[i for i in ends if self.points[i, 0] < 1e-9]] = 0.0
        else:
            result[ends, 0] = 0.0
            if isinstance(self.line, Waterline):
                result[[i for i in ends if self.points[i, 1] < 1e-9], 1] = 0.0
        return result

    def move(self, change):
        self.points = self.points + change
        if 1 in self.axes:
            column = self.axes.index(1)
            self.points[:, column] = np.maximum(self.points[:, column], 0.0)

    def apply(self):
        for start, spline in zip(self.starts, self.line.splines):
            spline.points = self.points[start : start + len(spline.points)].tolist()
        self.line.update_from_splines()

    def get_crossings(self, axis, levels, tolerance):
        """Get where the line crosses planes

        :param axis: Axis perpendicular to the planes
        :param levels: Positions of the planes on the axis
        :return: List of tuples with the index of the plane, the coordinate along the
            plane, the normal in the directions along and perpendicular to the plane, the
            index of the first control point and the weights of these
        """
        column = self.axes.index(axis)
        bases = self.bases
        if (
            isinstance(self.line, Frame)
            and len(bases) > 1
            and self.points[-1, 0] < 1e-9
        ):
            bases = bases[:-1]  # Without the deck
        result = []
        for i, (start, basis) in enumerate(zip(self.starts, bases)):
            samples = basis @ self.points[start : start + basis.shape[1]]
            distances = samples[:, column, np.newaxis] - levels
            # Include ends that are in the plane
            for is_end, end, other in (
                (i == 0, 0, 1),
                (i == len(bases) - 1, -1, -2),
            ):
                if is_end:
                    is_at = np.abs(distances[end]) < tolerance
                    side = np.where(distances[other] < 0, 1e-15, -1e-15)
                    distances[end] = np.where(is_at, side, distances[end])
            is_above = distances >= 0
            rows, planes = np.nonzero(is_above[:-1] != is_above[1:])
            d1, d2 = distances[rows, planes], distances[rows + 1, planes]
            at = (d1 / (d1 - d2))[:, np.newaxis]
            weights = (1 - at) * basis[rows] + at * basis[rows + 1]
            others = (samples[rows] + at * (samples[rows + 1] - samples[rows]))[
                :, 1 - column
            ]
            steps = samples[rows + 1] - samples[rows]
            steps /= np.linalg.norm(steps, axis=1, keepdims=True)
            result += zip(
                planes.tolist(),
                others.tolist(),
                np.abs(steps[:, column]).tolist(),
                (-steps[:, 1 - column] * np.sign(steps[:, column])).tolist(),
                [start] * len(rows),
                weights,
            )
        return result


class Network:

    def __init__(self, lines):
        """Create network

        :param lines: Lines plan. Ignores lines without splines
        """
        self._lines, count = [], 0
        for line in get_network_lines(lines):
            if line.splines:
                self._lines.append(_NetworkLine(line, count))
                count += len(self._lines[-1].points)
        self._count = count
        points = [line.points[:, 0] for line in self._lines if line.axis != 0]
        xs = np.concatenate(
            [[line.position for line in self._lines if line.axis == 0], *points]
        )
        self._tolerance = TOLERANCE * max(float(np.ptp(xs)) if len(xs) else 0.0, 1e-9)

    def _get_pairs(self):
        """Get the crossings of two lines

        :return: List of tuples with for both of the lines its index and crossing
        """
        crossings = {}
        for axis in range(3):
            planes = [i for i, line in enumerate(self._lines) if line.axis == axis]
            levels = np.array([self._lines[i].position for i in planes])
            if not planes:
                continue
            for i, line in enumerate(self._lines):
                if line.axis == axis:
                    continue
                for plane, *crossing in line.get_crossings(
                    axis, levels, self._tolerance
                ):
                    crossings.setdefault((i, planes[plane]), []).append(crossing)
        result = []
        for (i, j), firsts in crossings.items():
            seconds = crossings.get((j, i))
            if i > j or not seconds:
                continue
            # The nearest ones, when the lines cross more than once
            distances = np.abs(
                np.subtract.outer([c[0] for c in firsts], [c[0] for c in seconds])
            )
            for k, first in enumerate(firsts):
                m = int(distances[k].argmin())
                if int(distances[:, m].argmin()) == k:
                    result.append(((i, first), (j, seconds[m])))
        return result

    def _get_equations(self):
        """Get linear equations for the changes that close the gaps

        :return: Tuple of a sparse matrix and an array with the gaps. These are less than
            the real gaps where a line is nearly parallel to the plane of the other
        """
        values, rows, columns, gaps = [], [], [], []
        for row, pair in enumerate(self._get_pairs()):
            scale = min(crossing[1] for _, crossing in pair)
            for sign, (i, (_, along, across, start, weights)) in zip((1, -1), pair):
                line = self._lines[i]
                factor = sign * scale / max(along, 1e-9)
                # Column of the coordinate that both lines have
                column = line.axes.index(3 - sum(self._lines[j].axis for j, _ in pair))
                first = 2 * (line.offset + start)
                indices = first + 2 * np.arange(len(weights))
                values += [factor * along * weights, factor * across * weights]
                columns += [indices + column, indices + 1 - column]
                rows += [np.full(2 * len(weights), row)]
            gaps.append(scale * (pair[1][1][0] - pair[0][1][0]))
        shape = len(gaps), 2 * self._count
        if not gaps:
            return sparse.csr_matrix(shape), np.zeros(0)
        indices = np.concatenate(rows), np.concatenate(columns)
        return sparse.csr_matrix((np.concatenate(values), indices), shape), np.array(
            gaps
        )

    def get_gap(self):
        """Get the largest distance between lines that should cross"""
        return float(np.abs(self._get_equations()[1]).max(initial=0.0))

    def connect(self, fixed=(), max_iterations=10):
        """Move the control points of the lines as little as needed to close the gaps

        :param fixed: Lines that don't change
        :param max_iterations: Maximum number of corrections
        :return: List of the lines that changed
        """
        if not self._lines:
            return []
        mobility = np.concatenate([line.get_mobility().ravel() for line in self._lines])
        for line in self._lines:
            if any(line.line is f for f in fixed):
                start = 2 * line.offset
                mobility[start : start + line.points.size] = 0.0
        original = [line.points for line in self._lines]
        best, best_gap = original, np.inf
        tolerance = self._tolerance * GAP_TOLERANCE / TOLERANCE
        for i in range(max_iterations + 1):
            matrix, gaps = self._get_equations()
            gap = np.abs(gaps).max(initial=0.0)
            if gap < best_gap:
                best = [line.points for line in self._lines]
            if gap < tolerance or gap > 0.9 * best_gap or i == max_iterations:
                break
            best_gap = gap
            matrix = matrix.multiply(mobility).tocsr()
            a = (matrix @ matrix.T).toarray()
            a[np.diag_indices_from(a)] += DAMPING
            change = mobility * (matrix.T @ linalg.solve(a, gaps, assume_a="pos"))
            change = change.reshape(-1, 2)
            for line in self._lines:
                line.move(change[line.offset : line.offset + len(line.points)])
        changed = []
        for line, before, after in zip(self._lines, original, best):
            line.points = before
            if np.abs(after - before).max() > self._tolerance:
                line.points = after
                line.apply()
                changed.append(line.line)
        return changed
