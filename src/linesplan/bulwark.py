"""Bulwark: the wall between the edge of the deck and the gunwale"""

import numpy as np

X, Y, Z = range(3)

# Largest factor between the thickness of a sloping wall in horizontal direction and its
# real thickness
MAX_SLOPE = 3.0

# Smallest distance between two cross sections and the distance to the center line where
# both sides of the bulwark meet, relative to the smallest of the width and the thickness
SPACING = 2e-3
MARGIN = 1e-2

# Number of times to look for the cross sections where both sides meet
ITERATIONS = 3


class Bulwark:
    """One side of the bulwark as a solid wall on the deck

    The gunwale is the top of the bulwark. Its cross section is a rectangle that's as
    high as the wall is thick and leans like the wall does. It starts at the gunwale line
    and its width is towards the center line, like the thickness of the wall.

    When the gunwale line starts on the center line, the part until its first chine is
    on the stern. The bulwark is on the edge of the deck there as well.
    """

    def __init__(self, gunwale, edge, stern):
        """Create bulwark

        :param gunwale: Gunwale of the lines plan
        :param edge: Points on the edge of the deck, from stern to bow
        :param stern: Points on the edge of the deck at the stern, from the first point
            of the other edge to the center line
        :raises ValueError: When the gunwale is below the edge of the deck or there is
            no space for the bulwark
        """
        line = np.array(gunwale.to_line())
        corners = np.array(gunwale.coordinates)[[0, *gunwale.chines, -1]]
        if line[0, X] > line[-1, X]:
            line, corners = line[::-1], corners[::-1]
        self._stern = None
        if line[0, Y] < 1e-6 < stern[0, Y] and len(corners) > 2:
            i = np.argmin(np.linalg.norm(line - corners[1], axis=1))
            self._stern = stern[::-1], _get_stern_line(line[: i + 1], stern[::-1])
            line, corners = line[i:], corners[1:]
        line[:, X] = np.maximum.accumulate(line[:, X])
        ends = [_find_foot(edge, line[i]) for i in (0, -1)]
        if ends[1] - ends[0] < 1e-6 or (self._stern and ends[0] > edge[0, X]):
            raise ValueError("Gunwale should be above the deck")

        # Also points where the bulwark starts and ends and at the corners in the gunwale
        self._size = max(min(gunwale.width, gunwale.bulwark_thickness), 1e-6)
        spacing = SPACING * self._size
        xs = corners[:, X]
        edge = _insert(edge, np.interp(xs, xs[[0, -1]], ends), spacing)
        # And where the insides of both sides meet on the center line
        for _ in range(ITERATIONS):
            edge = _insert(edge, self._set_lines(gunwale, line, edge, ends), spacing)
        self._set_lines(gunwale, line, edge, ends)

    def _set_lines(self, gunwale, line, edge, ends):
        """Set the lines around the cross section

        :param line: Points on the gunwale, from stern to bow
        :param edge: Points on the edge of the deck
        :param ends: X positions on the edge of the deck where the bulwark starts and ends
        :return: List with x positions on the edge where the insides of the bulwark reach
            the center line
        """
        self.first, self.last = np.searchsorted(edge[:, X], ends)
        if ends[1] >= edge[-1, X]:
            # The last points may have the same x position
            self.last = len(edge) - 1
        rows = slice(self.first, self.last + 1)
        xs = np.interp(edge[rows, X], ends, line[[0, -1], X])
        top = np.column_stack([np.interp(xs, line[:, X], c) for c in line.T])
        top[-1] = line[-1]
        thickness = np.full(len(edge), float(gunwale.bulwark_thickness))
        factors, drops = self._get_heights(gunwale, edge[rows], top, Y)
        thickness[rows] *= factors

        # Lines on the inside at the top and bottom of the gunwale and at the top and
        # foot of the wall. Y is negative where the other side is in the way
        low = _lower(top, edge[rows], drops)
        width = np.full(len(top), float(gunwale.width))
        lines = []
        for outside, distances in (
            (top, width),
            (low, width),
            (low, thickness[rows]),
            (edge, thickness),
        ):
            lines.append(outside.copy())
            lines[-1][:, Y] = _get_inside(outside, distances)
        stern_lines = []
        if self._stern:
            edge2, top2 = self._stern
            factors, drops = self._get_heights(gunwale, edge2, top2, X)
            low2 = _lower(top2, edge2, drops)
            width = np.full(len(top2), float(gunwale.width))
            wall = gunwale.bulwark_thickness * factors
            for i, (outside, distances) in enumerate(
                ((top2, width), (low2, width), (low2, wall), (edge2, wall))
            ):
                lines[i], stern_line = _turn_corner(lines[i], outside, distances)
                stern_lines.append(stern_line)
        *others, foot = lines

        margin = MARGIN * self._size
        crossings = []
        for xs, line in (
            (edge[:, X], foot),
            *((edge[rows, X], line) for line in others),
        ):
            ys = line[:, Y]
            i = np.flatnonzero(ys[:-1] * ys[1:] < 0.0)
            fractions = ys[i] / (ys[i] - ys[i + 1])
            crossings += (xs[i] + (xs[i + 1] - xs[i]) * fractions).tolist()
            ys[np.abs(ys) < margin] = -margin
            # Without a cross section where both sides meet, these don't meet at the end
            for end, previous in ((0, 1), (-1, -2)):
                if ys[end] < 0.0 < ys[previous]:
                    ys[end] = margin

        self.edge = edge
        self.foot = np.maximum(foot, [-np.inf, 0.0, -np.inf])
        self.stern_foot = stern_lines[-1] if self._stern else None
        self._lines = top, *others, foot[rows, Y]
        self._stern_lines = stern_lines
        return crossings

    @staticmethod
    def _get_heights(gunwale, edge, top, axis):
        """Get what depends on the height of the gunwale above the edge of the deck

        :param axis: Axis perpendicular to the wall
        :return: Tuple of the factors between the thickness of the wall in horizontal
            direction and its real thickness and the heights of the gunwale itself
        """
        heights = top[:, Z] - edge[:, Z]
        if heights.min() < -1e-6:
            x = float(edge[np.argmin(heights), X])
            raise ValueError(f"Gunwale is below the edge of the deck at x={x:.3f}")
        slopes = (top[:, axis] - edge[:, axis]) / np.maximum(heights, 1e-6)
        factors = np.minimum(np.hypot(1.0, slopes), MAX_SLOPE)
        return factors, np.clip(heights, 0.0, gunwale.bulwark_thickness)

    def get_patch(self):
        """Get points and triangles of the bulwark and the deck edge beyond it"""
        rows = slice(self.first, self.last + 1)
        # Lines around the cross section, from the edge of the deck to the foot
        *lines, ys = self._lines
        foot = self.foot[rows].copy()
        foot[:, Y] = ys
        lines = [self.edge[rows], *lines, foot]
        parts = [slice(None)]
        if self._stern:
            stern = [*self._stern, *self._stern_lines]
            lines = [np.concatenate((s[:-1], line)) for s, line in zip(stern, lines)]
            count = len(stern[0])
            parts = [slice(count), slice(count - 1, None)]
        edge, top, inside, below, wall, foot = lines
        lines = [edge, top, inside, _get_center(inside, below), below]
        lines += [_get_center(below, wall), wall, _get_center(wall, foot), foot]
        # All corners of the cross section are visible from the one on the inside
        corners = np.where(below[:, Y] < wall[:, Y], 6, 4)
        lines = [np.maximum(line, [-np.inf, 0.0, -np.inf]) for line in lines]
        # Every surface has its own points, because there are corners between these
        pairs = list(zip(lines[:-1], lines[1:]))
        strips = [(a[part], b[part]) for a, b in pairs for part in parts]
        for part in (slice(0, self.first + 1), slice(self.last, None)):
            strips.append((self.edge[part], self.foot[part]))
        points, triangles, count = [], [], 0
        for first, second in strips:
            index = np.arange(2 * len(first)).reshape(2, -1) + count
            points += [first, second]
            triangles.append(_get_strip(*index))
            count += index.size
        for row, step in ((0, -1), (-1, 1)):
            if row == 0 and self._stern:
                continue  # The other side continues there
            i = corners[row]
            points.append([line[row] for line in lines[i:] + lines[:i]])
            end = [[0, i, i + 1] for i in range(1, len(lines) - 1)]
            triangles.append(np.array(end)[:, ::step] + count)
            count += len(lines)
        return np.concatenate(points), np.concatenate(triangles)


def _find_foot(edge, point):
    """Get x position on the edge of the deck where the end of the gunwale belongs

    That's the end of the edge, unless the distance to it is larger than the height.
    """
    i = 0 if abs(edge[0, X] - point[X]) < abs(edge[-1, X] - point[X]) else -1
    if abs(edge[i, X] - point[X]) <= max(point[Z] - edge[i, Z], 1e-6):
        return edge[i, X]
    return float(np.clip(point[X], edge[0, X], edge[-1, X]))


def _get_stern_line(line, edge):
    """Get points on the gunwale above those on the edge of the deck at the stern

    :param line: Points on the gunwale, from the center line to the corner
    :param edge: Points on the edge of the deck in the same direction
    """
    ys = edge[:, Y] * line[-1, Y] / edge[-1, Y]
    positions = np.maximum.accumulate(line[:, Y])
    result = np.column_stack([np.interp(ys, positions, c) for c in line.T])
    result[:, Y] = ys
    result[-1] = line[-1]
    return result


def _turn_corner(line, outside, distances):
    """Let the insides of the bulwark on the side and on the stern meet at the corner

    :param line: Points on the inside on the side, from stern to bow
    :param outside: Points on the outside on the stern, from the center to the corner
    :param distances: Horizontal distances from the outside to the inside on the stern
    :return: Tuple of points on the inside on the side and on the stern. The last one of
        the stern is the first one of the side
    """
    ys = outside[:, Y]
    xs = -_get_inside(np.column_stack((ys, -outside[:, X])), distances)
    beyond = line[:, X] - np.interp(line[:, Y], ys, xs)
    i = int(np.argmax(beyond > 0.0))
    fraction = beyond[i - 1] / (beyond[i - 1] - beyond[i]) if i else 0.0
    corner = line[i - 1] + (line[i] - line[i - 1]) * fraction
    if i == 0 or corner[Y] <= 0.0:
        raise ValueError("Bulwark is too thick for the stern")
    # The points near the corner move as well, so these remain at regular distances
    shift = corner[X] - line[0, X]
    side = line.copy()
    side[:, X] += shift * np.clip(1.0 - (line[:, X] - line[0, X]) / (4.0 * shift), 0, 1)
    side[:, Y] = np.interp(side[:, X], line[:, X], line[:, Y])
    side[0, :Z] = corner[:Z]
    stern = outside.copy()
    stern[:, Y] = ys * corner[Y] / ys[-1]
    stern[:, X] = np.interp(stern[:, Y], ys, xs)
    stern[-1] = side[0]
    return side, stern


def _lower(top, edge, drops):
    """Get points on the outside of the wall at vertical distances below the top"""
    heights = np.maximum(top[:, Z] - edge[:, Z], 1e-9)
    return top + (edge - top) * np.clip(drops / heights, 0.0, 1.0)[:, None]


def _insert(edge, xs, spacing):
    """Insert points at x positions in the edge, unless there already is one nearby"""
    positions = np.maximum.accumulate(edge[:, X])
    edge = np.column_stack((positions, edge[:, Y:]))
    result = []
    for x in sorted(xs):
        if np.abs(positions - x).min() > spacing:
            if not result or x - result[-1] > spacing:
                result.append(x)
    xs = np.array(result)
    if len(xs) == 0:
        return edge
    points = np.column_stack([np.interp(xs, positions, c) for c in edge.T])
    return np.insert(edge, np.searchsorted(positions, xs), points, axis=0)


def _get_center(line1, line2):
    """Get where the surface between two lines crosses the center line

    :return: Points between the lines. Where it doesn't cross, those of the line that's
        closest to the center line
    """
    y1, y2 = line1[:, Y], line2[:, Y]
    fractions = y1 / np.where(y1 == y2, np.inf, y1 - y2)
    result = line1 + (line2 - line1) * np.clip(fractions, 0.0, 1.0)[:, None]
    result[y1 * y2 < 0.0, Y] = 0.0
    return result


def _get_inside(line, distances):
    """Get y of a line at a horizontal distance from another line, towards the center

    It's negative where this line would be beyond the center line.

    :param line: Points, in order of x position
    :param distances: Distance for each of the points
    """
    lengths = np.hypot(*np.diff(line[:, :2], axis=0).T)
    at = np.concatenate(([0.0], np.cumsum(lengths)))
    reach = max(distances.max(), 1e-9)
    # Points close to each other and, beyond the ends, in the same direction
    count = int(np.ceil(at[-1] / (0.1 * reach))) + 1
    ts = np.union1d(at, np.linspace(0.0, at[-1], min(count, 5000)))
    x, y, r = (np.interp(ts, at, c) for c in (line[:, X], line[:, Y], distances))
    beyond = np.linspace(0.1, 1.0, 10) * reach
    parts = [[x], [y], [r]]
    for i, j in ((0, 1), (-1, -2)):
        size = max(np.hypot(x[i] - x[j], y[i] - y[j]), 1e-12)
        parts[0].append(x[i] + (x[i] - x[j]) / size * beyond)
        parts[1].append(y[i] + (y[i] - y[j]) / size * beyond)
        parts[2].append(np.full(len(beyond), r[i]))
    x, y, r = (np.concatenate(part) for part in parts)
    # The lowest point of all circles around the points
    squares = r**2 - (line[:, X, None] - x) ** 2
    lowest = np.where(squares >= 0.0, y - np.sqrt(np.maximum(squares, 0.0)), np.inf)
    return lowest.min(axis=1)


def _get_strip(first, second):
    """Get triangles between two lines with the same number of points

    :param first: Indices of the points on a line, from stern to bow
    :param second: Indices of the points on the next line around the bulwark
    """
    a, b, c, d = first[:-1], second[:-1], first[1:], second[1:]
    return np.concatenate((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
