import copy
import json
import sys
from bisect import bisect_left, bisect_right, insort_left
from itertools import zip_longest

import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate
from scipy.integrate import simpson, trapezoid
from scipy.optimize import newton_krylov

# Version of the file format. Files with just frames without splines are saved as version
# 1, which has no version key.
FORMAT_VERSION = 2


class Object:
    """Multiple inheritance base class"""

    def __init__(self, *args, **kwargs):
        super().__init__()


class Chined(Object):
    """Object that has a list with indices to chine points"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if "chines" in kwargs:
            self.chines = list(kwargs["chines"])

    def add_chine(self, index):
        """Add a chine point

        :param index: Index of non smooth point
        """
        if index not in self.chines:
            insort_left(self.chines, index)

    def remove_chine(self, index, fail_non_existing=False):
        """Remove chine

        :param index: Index of chine point
        :param fail_non_existing: Whether to fail when the chine isn't in the list
        """
        if index in self.chines or fail_non_existing:
            self.chines.remove(index)

    def delete_chine(self, index):
        """Delete chine

        :param index: Index in list of chines
        """
        self.chines.pop(index)

    def update_chines(self, index, direction):
        i = bisect_left(self.chines, index)
        if direction < 0 and i < len(self.chines) and self.chines[i] == index:
            j = i + 1
        else:
            j = i
        self.chines = [c for c in self.chines[:i]] + [
            c + direction for c in self.chines[j:]
        ]


class BSpline(Object):
    """B-spline with clamped ends, i.e. it starts and ends at its outer points"""

    # Number of line segments per knot span when converting to a line
    segments = 15

    # Weight of the smoothness of the control points in a fit. Just enough to get a
    # sane result where there are too few points to define the spline
    smoothness = 0.01

    def __init__(self, points, degree=None, knots=None):
        """Create B-spline

        :param points: List of control points
        :param degree: Degree of the spline. 4 when not provided, or lower when there
            are fewer than 5 points
        :param knots: List of knots. Uniform when not provided
        """
        super().__init__()
        self.points = [[float(c) for c in point] for point in points]
        count = len(self.points)
        self.degree = min(4, count - 1) if degree is None else degree
        if self.degree < 1 or count <= self.degree:
            raise ValueError(
                f"B-spline of degree {self.degree} can't have {count} points"
            )
        if knots is None:
            inner = np.linspace(0.0, 1.0, count - self.degree + 1).tolist()
            knots = [0.0] * self.degree + inner + [1.0] * self.degree
        self.knots = [float(k) for k in knots]
        self._check_knots()

    def _check_knots(self):
        expected = len(self.points) + self.degree + 1
        if len(self.knots) != expected:
            raise ValueError(
                f"B-spline has {len(self.knots)} knots, but needs {expected}"
            )
        if any(k2 < k1 for k1, k2 in zip(self.knots[:-1], self.knots[1:])):
            raise ValueError("B-spline knots should be in ascending order")
        start, end = self.knots[0], self.knots[-1]
        if (
            start == end
            or self.knots[self.degree] != start
            or self.knots[-self.degree - 1] != end
        ):
            raise ValueError("B-spline knots should be clamped at both ends")

    @classmethod
    def fit(cls, line, count=10, knots=None):
        """Create B-spline by least squares fit to a line

        The spline starts and ends exactly at the outer points of the line.

        :param line: Line (list of points) to fit
        :param count: Number of control points
        :param knots: List of knots from 0 to 1. Uniform when not provided
        """
        line = np.asarray(line, dtype=float)
        lengths = np.linalg.norm(line[1:] - line[:-1], axis=1)
        ts = np.concatenate(([0.0], np.cumsum(lengths)))
        if ts[-1] == 0.0:
            raise ValueError("Can't fit a B-spline to a line without length")
        ts /= ts[-1]

        points = np.zeros((count, line.shape[1]))
        degree = None if knots is None else len(knots) - count - 1
        result = cls(points, degree, knots)
        points[0], points[-1] = line[0], line[-1]
        if count > 2:
            a = interpolate.BSpline.design_matrix(ts, result.knots, result.degree)
            smooth = np.diff(np.eye(count), 2, axis=0) * cls.smoothness
            a = np.vstack((a.toarray(), smooth))
            b = np.vstack((line, np.zeros((count - 2, line.shape[1]))))
            b -= a[:, [0, -1]] @ points[[0, -1]]
            points[1:-1] = np.linalg.lstsq(a[:, 1:-1], b, rcond=None)[0]
        result.points = points.tolist()
        return result

    @classmethod
    def fit_within(cls, line, tolerance, max_count=30):
        """Create B-spline by fitting it to a line with more knots where it needs these

        :param line: Line (list of points) to fit
        :param tolerance: Maximum distance between the points and the spline
        :param max_count: Number of control points at which to stop
        """
        line = np.asarray(line, dtype=float)
        ts = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        )
        ts /= max(ts[-1], 1e-300)
        inner = [0.0, 0.5, 1.0]
        while True:
            knots = [0.0] * 4 + inner + [1.0] * 4
            result = cls.fit(line, len(inner) + 3, knots)
            spline = interpolate.BSpline(knots, np.asarray(result.points), 4)
            distances = np.linalg.norm(spline(ts) - line, axis=1)
            if distances.max() <= tolerance or len(result.points) >= max_count:
                return result
            index = bisect_right(inner, ts[distances.argmax()], 1, len(inner) - 1)
            inner.insert(index, (inner[index - 1] + inner[index]) / 2)

    @classmethod
    def through(cls, line):
        """Create B-spline that goes through all points of a line

        :param line: Line (list of points)
        """
        line = np.asarray(line, dtype=float)
        lengths = np.linalg.norm(line[1:] - line[:-1], axis=1)
        if len(line) < 2 or np.any(lengths == 0.0):
            raise ValueError("Need at least two points, that don't coincide")
        ts = np.concatenate(([0.0], np.cumsum(lengths)))
        degree = min(3, len(line) - 1)
        spline = interpolate.make_interp_spline(ts / ts[-1], line, k=degree)
        return cls(spline.c, degree, spline.t)

    def scale(self, factor):
        """Scale the spline

        :param factor: Factor to scale by. Either a number or one for each coordinate
        """
        self.points = (np.asarray(self.points) * factor).tolist()

    def offset(self, vector):
        """Move the spline

        :param vector: Vector to move by
        """
        self.points = (np.asarray(self.points) + np.asarray(vector)).tolist()

    def get_nearest(self, points):
        """Get the nearest point on the spline for each of the points of a line

        :param points: Line (list of points)
        :return: List of points in their order along the spline
        """
        if not len(points):
            return []
        spline = interpolate.BSpline(self.knots, np.asarray(self.points), self.degree)
        spans = np.unique(self.knots)
        count = (len(spans) - 1) * self.segments + 1
        ts = np.interp(
            np.linspace(0, len(spans) - 1, count), np.arange(len(spans)), spans
        )
        ts = np.tile(ts, (len(points), 1))
        points = np.asarray(points, dtype=float)[:, np.newaxis]
        rows = np.arange(len(points))
        # Search between the neighbours of the nearest until these are close enough
        for _ in range(10):
            nearest = np.linalg.norm(spline(ts) - points, axis=2).argmin(axis=1)
            starts = ts[rows, np.maximum(nearest - 1, 0)]
            ends = ts[rows, np.minimum(nearest + 1, ts.shape[1] - 1)]
            ts = np.linspace(starts, ends, 21, axis=1)
        return spline(np.sort(ts[:, 10])).tolist()

    def to_line(self):
        """Convert to a list of points on the spline"""
        segments = 1 if self.degree == 1 else self.segments
        spans = np.unique(self.knots)
        ts = np.interp(
            np.linspace(0, len(spans) - 1, (len(spans) - 1) * segments + 1),
            np.arange(len(spans)),
            spans,
        )
        spline = interpolate.BSpline(self.knots, np.asarray(self.points), self.degree)
        result = spline(ts).tolist()
        # Prevent rounding errors at the ends, because splines have to connect
        result[0] = self.points[0][:]
        result[-1] = self.points[-1][:]
        return result


class Frame(Chined):
    """Object resprenting a frame/station in a lines plan.

    A list of points starting at the hull's base line upwards towards and the
    deckline and then continuing to the ship's centerline. The hull is assumed
    symmetrical, so the frame only contains one side of hull

    A frame can have a list of B-splines, that connect at the chines. When it has
    splines, these define the frame: points and chines are derived from them."""

    x = 0.0

    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) > 0:
            self.yz = args[0][:]
        else:
            self.yz = []
        if "x" in kwargs:
            self.x = float(kwargs["x"])
        self.chines = []
        self.splines = []

    def update_from_splines(self):
        """Derive points and chines from the splines, if there are any"""
        if self.splines:
            self.check_splines()
            self.yz, self.chines = _join_splines(self.splines)

    def fit_splines(self, counts=10):
        """Create splines by fitting them to the sections of the frame

        Points and chines of the frame are replaced by those of the splines.
        Sections without length are ignored.

        :param counts: Number of control points. Either a list with a number for each
            section or a single maximum
        :return: List with the largest distance between line and spline per section
        """
        self.update_from_splines()
        sections = self._sections_to_fit()
        if not sections:
            raise ValueError(f"Frame at x={self.x} has no sections to fit")
        if isinstance(counts, int):
            counts = [_get_fit_count([len(s)], counts) for s in sections]
        if len(counts) < len(sections):
            raise ValueError(
                f"Frame at x={self.x} has {len(sections)} sections, "
                f"but only {len(counts)} numbers of control points were provided"
            )
        self.splines = [BSpline.fit(s, count) for s, count in zip(sections, counts)]
        self.update_from_splines()
        return [
            line_distance(section, spline.to_line())
            for section, spline in zip(sections, self.splines)
        ]

    def _sections_to_fit(self):
        return [s for s in self.sections() if any(p != s[0] for p in s)]

    def check_splines(self):
        """Raise ValueError when the splines don't connect"""
        _check_splines(self.splines, f"frame at x={self.x}")

    def _check_no_splines(self):
        if self.splines:
            raise ValueError("Frame is defined by splines. Edit the splines instead")

    def scale(self, factor):
        """Scale the frame

        :param factor: Factor to scale y
        """
        scaled = np.asarray(self.yz) * factor
        self.yz = [list(i) for i in scaled]
        for spline in self.splines:
            spline.scale(factor)

    def offset(self, vector):
        """Move the frame in the plane of the frame

        :param vector: Vector (of size 2) to move by.
        """
        offset = np.asarray(self.yz) + np.asarray(vector)
        self.yz = [list(i) for i in offset]
        for spline in self.splines:
            spline.offset(vector)

    def insert(self, index, yz, chine=False):
        """Insert a point into the frame

        :param index: Position in frame point list to insert at
        :param yz: 2D coordinate of point to insert
        :param chine: Whether the point is a chine point
        """
        self._check_no_splines()
        self.yz.insert(index, yz)
        self.update_chines(index, 1)
        if chine:
            self.add_chine(index)

    def delete(self, index):
        """Remove point at index

        :param index: Index of point to delete
        """
        self._check_no_splines()
        self.yz.pop(index)
        self.update_chines(index, -1)

    def get_deck_index(self):
        """Get index of the point where the side meets the deck

        That's the last chine or, when there is no deck, the last point"""
        if self.chines and self.yz[-1][0] < 1e-6:
            return self.chines[-1]
        return len(self.yz) - 1

    def get_gaps(self):
        """Get for each segment between two points whether it's a gap in the frame

        There is no hull between two points on the center line, e.g. between the bulb
        and the stem. Such a segment only connects the parts of the frame.

        :return: Array of booleans
        """
        y = np.array(self.yz, dtype=float).reshape(-1, 2)[:, 0]
        is_center = np.abs(y) < 1e-6
        return is_center[:-1] & is_center[1:]

    def __len__(self):
        """Number of points in the frame"""
        return len(self.yz)

    def sections(self):
        """Generator of piecewise smooth sections in frame

        Adjacent sections share the chine point between them
        """
        i = 0
        for c in self.chines:
            yield self.yz[i : c + 1]
            i = c
        yield self.yz[i:]


class FrameTop:
    """Point of a curve that stands for the last point of a frame"""

    def __init__(self, frame):
        self.frame = frame


class Curve(Chined):
    """Lengthwise curve: base of verticals, waterlines and the deck line

    Its points are either coordinates or frames. A frame stands for the point where the
    curve crosses that frame, so the curve follows the frame when that changes.

    A curve can have a list of B-splines, that connect at the chines. When it has splines,
    these define the curve: points and chines are derived from them. Otherwise, it goes
    through its points."""

    def __init__(self, points=()):
        """Create curve

        :param points: List of points and frames
        """
        super().__init__()
        self.points = list(points)
        self.chines = []
        self.splines = []

    def _get_crossing(self, frame):
        raise NotImplementedError

    def _get_top(self, frame):
        raise ValueError("Only a center line can refer to the top of a frame")

    def _get_coordinates(self, point):
        if isinstance(point, Frame):
            return self._get_crossing(point)
        if isinstance(point, FrameTop):
            return self._get_top(point.frame)
        return list(point)

    @property
    def coordinates(self):
        """Coordinates of all points"""
        return [self._get_coordinates(p) for p in self.points]

    def _scale_points(self, factors):
        """Scale the splines and the points that don't refer to a frame"""
        for spline in self.splines:
            spline.scale(factors)
        self.points = [
            (
                p
                if isinstance(p, (Frame, FrameTop))
                else [v * factor for v, factor in zip(p, factors)]
            )
            for p in self.points
        ]

    def _cross(self, frame, axis, level):
        """Get other coordinate of the point where the frame has the level on the axis"""
        yz = np.asarray(frame.yz, dtype=float).reshape(-1, 2)
        if len(yz) == 0:
            raise ValueError(f"Frame at x={frame.x} has no points")
        branch = get_branch(yz[:, axis])
        levels = yz[branch, axis]
        if not levels[0] <= level <= levels[-1]:
            raise ValueError(f"Frame at x={frame.x} doesn't cross curve at {level}")
        return float(np.interp(level, levels, yz[branch, 1 - axis]))

    def insert(self, index, point, chine=False):
        """Insert a point into the curve

        :param index: Position in point list to insert at
        :param point: Coordinates of point to insert or a frame
        :param chine: Whether the point is a chine point
        """
        self.points.insert(index, point)
        self.update_chines(index, 1)
        if chine:
            self.add_chine(index)

    def delete(self, index):
        self.points.pop(index)
        self.update_chines(index, -1)

    def __len__(self):
        return len(self.points)

    def sections(self):
        """Generator of piecewise smooth sections in the curve

        Adjacent sections share the chine point between them
        """
        coordinates = self.coordinates
        i = 0
        for c in self.chines:
            yield coordinates[i : c + 1]
            i = c
        yield coordinates[i:]

    def get_splines(self):
        """Get list with a B-spline for each section

        Without own splines, these go through the points."""
        return self.splines or [BSpline.through(s) for s in self.sections()]

    def update_from_splines(self):
        """Derive points and chines from the splines, if there are any"""
        if self.splines:
            _check_splines(self.splines, type(self).__name__.lower())
            self.points, self.chines = _join_splines(self.splines)

    def fit_splines(self, tolerance=5e-4):
        """Create splines by fitting them to the curve

        Points and chines of the curve are replaced by those of the splines. A straight
        section between chines gets just 2 control points.

        :param tolerance: Maximum distance between the curve and the splines, relative to
            the length of the curve
        """
        lines = [spline.to_line() for spline in self.get_splines()]
        tolerance *= float(sum(sum(line_lengths(line)) for line in lines))
        self.splines = []
        for line in lines:
            ends = [line[0], line[-1]]
            if len(lines) > 1 and line_distance(line, ends) <= tolerance:
                self.splines.append(BSpline(ends))
            else:
                self.splines.append(BSpline.fit_within(line, tolerance))
        self.update_from_splines()

    def to_line(self):
        """Convert to a list of points on the splines"""
        result = []
        for spline in self.get_splines():
            result += spline.to_line()[1 if result else 0 :]
        return result


class Vertical(Curve):
    """Vertical section of lines plan: a curve with [x, z] points at constant y

    At the center line, a frame stands for the bottom of that frame and `FrameTop` for
    its top."""

    def __init__(self, points=(), y=0.0):
        """Create vertical

        :param y: Distance from center line
        """
        super().__init__(points)
        self.y = float(y)

    @property
    def xz(self):
        """Coordinates of all points"""
        return self.coordinates

    def _get_crossing(self, frame):
        if self.y == 0.0:
            return [frame.x, frame.yz[0][1]]
        return [frame.x, self._cross(frame, 0, self.y)]

    def _get_top(self, frame):
        if self.y != 0.0:
            return super()._get_top(frame)
        return [frame.x, frame.yz[-1][1]]

    def split_deck(self):
        """Split center line at the top of the stem

        That is the last chine before the line refers to the top of a frame.

        :return: Tuple of two center lines: one along the bottom, from stern to stem, and
            one along the deck, from stem to stern. The latter is None when the center
            line has no deck
        """
        tops = [i for i, p in enumerate(self.points) if isinstance(p, FrameTop)]
        if not tops:
            return self, None
        chines = [c for c in self.chines if c < tops[0]]
        if not chines:
            raise ValueError("Center line has no chine at the top of the stem")
        stem = chines[-1]
        bottom = Vertical(self.points[: stem + 1], self.y)
        bottom.chines = chines[:-1]
        deck = Vertical(self.points[stem:], self.y)
        deck.chines = [c - stem for c in self.chines if c > stem]
        return bottom, deck

    def scale(self, factor):
        """Scale the vertical. Frames aren't scaled

        :param factor: Factor to scale y and z
        """
        self.y *= factor
        self._scale_points((1, factor))


class Waterline(Curve):
    """Horizontal section of lines plan: a curve with [x, y] points at constant z"""

    def __init__(self, points=(), z=0.0):
        """Create waterline

        :param z: Height above the base line
        """
        super().__init__(points)
        self.z = float(z)

    @property
    def xy(self):
        """Coordinates of all points"""
        return self.coordinates

    def _get_crossing(self, frame):
        return [frame.x, self._cross(frame, 1, self.z)]

    def scale(self, factor):
        """Scale the waterline. Frames aren't scaled

        :param factor: Factor to scale y and z
        """
        self.z *= factor
        self._scale_points((1, factor))


class DeckLine(Curve):
    """Edge of the deck: a curve with [x, y, z] points

    A frame stands for the point where its side meets the deck. The deck line can
    continue beyond the first and last frame, to the ends of the hull. Chines of the
    frames that don't end elsewhere, continue to the chines of the deck line there."""

    @property
    def xyz(self):
        """Coordinates of all points"""
        return self.coordinates

    def _get_crossing(self, frame):
        return [frame.x, *frame.yz[frame.get_deck_index()]]

    def scale(self, factor):
        """Scale the deck line. Frames aren't scaled

        :param factor: Factor to scale y and z
        """
        self._scale_points((1, factor, factor))


class Gunwale(Curve):
    """Top of the bulwark: a curve with [x, y, z] points above the deck line

    The bulwark is the wall between the edge of the deck and this line. The gunwale can
    be shorter than the deck line. In that case, there's only a bulwark below it.

    When it starts on the center line, the part until the first chine is above the edge
    of the deck at the stern."""

    def __init__(self, points=(), width=0.2, bulwark_thickness=0.1):
        """Create gunwale

        :param width: Width of the cross section, from the points towards the center
        :param bulwark_thickness: Thickness of the bulwark below the gunwale and height
            of the cross section of the gunwale
        """
        super().__init__(points)
        self.width = float(width)
        self.bulwark_thickness = float(bulwark_thickness)

    @property
    def xyz(self):
        """Coordinates of all points"""
        return self.coordinates

    def scale(self, factor):
        """Scale the gunwale, its width and the thickness of the bulwark

        :param factor: Factor to scale y and z
        """
        self._scale_points((1, factor, factor))
        self.width *= factor
        self.bulwark_thickness *= factor


def get_branch(values):
    """Get indices of the part of a line between its lowest and highest value

    A line can have the same value at more than one place. In this part, that's only the
    case when the line isn't smooth.

    :param values: Array with one of the coordinates of the line
    :return: Array with indices in the direction in which the value rises
    """
    low, high = int(np.argmin(values)), int(np.argmax(values))
    step = 1 if high >= low else -1
    return np.arange(low, high + step, step)


class Line(Chined):
    """3D Line"""

    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) > 0:
            self.xyz = args[0][:]
        else:
            self.xyz = []
        self.chines = []

    def insert(self, index, xyz, chine=False):
        """Insert point in line

        :param index: Position in line point list to insert at
        :param yz: 3D coordinate of point to insert
        :param chine: Whether the point is a chine point
        """
        self.xyz.insert(index, xyz)
        self.update_chines(index, 1)
        if chine:
            self.add_chine(index)

    def delete(self, index):
        self.xyz.pop(index)
        self.update_chines(index, -1)

    def __len__(self):
        return len(self.xyz)

    def sections(self):
        """Generator of piecewise smooth sections in line

        Adjacent sections share the chine point between them
        """
        i = 0
        for c in self.chines:
            yield self.xyz[i : c + 1]
            i = c
        yield self.xyz[i:]


class Lines:
    """Lines plan: a collection of frames

    The optional center line, transom and deck line define the ends of the hull, beyond
    the first and last frame:
     - The center line runs from the top of the stern, along the keel, to the top of the
       stem. Between the frames and their references, it can have additional points.
       From a chine at the top of the stem, it can continue along the deck, through the
       tops of the frames, and close at the top of the stern.
     - The transom is one side of the outline of the stern. Like a frame, it runs from
       the center line at the bottom, along the deck edge, to the center line at the
       top. It has the same sections as the first frame, but doesn't have to be in a
       plane.
     - The deck line runs from the stern to the stem, where it ends at the center line.
       Like the center line, it can refer to frames.

    The optional gunwale is above the deck line. The surface between these is the bulwark.

    Waterlines and verticals are in order of their distance from the base line and the
    center line."""

    center_line: Vertical = None
    transom: Line = None
    deck_line: DeckLine = None
    gunwale: Gunwale = None
    chines: list[Line] = None

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.frames = []
        self.waterlines = []
        self.verticals = []
        self.name = ""

    def add_frame(self, frame):
        """Add a frame in order of x position

        When the center line and the deck line refer to frames, they also get references
        to this frame.

        :raises ValueError: When there already is a frame at this position
        """
        index = _insert_in_order(self.frames, frame, "x")
        before = self.frames[index - 1] if index > 0 else None
        after = self.frames[index + 1] if index + 1 < len(self.frames) else None
        if self.center_line:
            points = self.center_line.points
            tops = [i for i, p in enumerate(points) if isinstance(p, FrameTop)]
            stem = len(points) - 1
            if tops:
                stem = max([c for c in self.center_line.chines if c < tops[0]] or [0])
                # From stem to stern, so the frames are in opposite order
                top = FrameTop(frame)
                _add_reference(self.center_line, top, after, before, stem, None)
            _add_reference(self.center_line, frame, before, after, 0, stem)
        if self.deck_line:
            _add_reference(self.deck_line, frame, before, after, 0, None)

    def remove_frame(self, frame):
        """Remove a frame and the references to it

        A reference at a chine or an end of a curve becomes a point with coordinates.
        """
        curves = [curve for curve in (self.center_line, self.deck_line) if curve]
        for curve in curves + self.waterlines + self.verticals:
            for i in reversed(range(len(curve))):
                point = curve.points[i]
                if point is not frame:
                    if not isinstance(point, FrameTop) or point.frame is not frame:
                        continue
                if i in (0, len(curve) - 1, *curve.chines):
                    curve.points[i] = curve.coordinates[i]
                else:
                    curve.delete(i)
        self.frames.remove(frame)

    def add_waterline(self, waterline):
        """Add a waterline in order of height

        :raises ValueError: When there already is a waterline at this height
        """
        _insert_in_order(self.waterlines, waterline, "z")

    def add_vertical(self, vertical):
        """Add a vertical in order of distance from the center line

        :raises ValueError: When there already is a vertical at this distance
        """
        _insert_in_order(self.verticals, vertical, "y")

    def close_frames(self, margin=5e-3):
        """Close frames that have an open top (i.e. no deck)

        :param margin: Threshold y value of last frame point to consider it being on the center line
        """
        for frame in self.frames:
            if frame.splines:
                self._close_splines(frame, margin)
                continue

            if frame.yz[0][0] < margin:
                frame.yz[0][0] = 0.0
            else:
                frame.insert(0, [0.0, frame.yz[0][1]])
                frame.add_chine(1)

            if frame.yz[-1][0] < margin:
                frame.yz[-1][0] = 0.0
            else:
                frame.add_chine(len(frame) - 1)
                frame.yz.append([0.0, frame.yz[-1][1]])

    def fit_splines(self, counts=10):
        """Create splines by fitting them to the sections of all frames

        Corresponding sections get the same number of control points in all frames.
        This number is limited by the frame that has the fewest points in the section.

        :param counts: Number of control points. Either a list with a number for each
            section or a single maximum
        :return: List with the largest distance between line and spline per section
        """
        if isinstance(counts, int):
            for frame in self.frames:
                frame.update_from_splines()
            sizes = [[len(s) for s in f._sections_to_fit()] for f in self.frames]
            counts = [
                _get_fit_count([size for size in section if size], counts)
                for section in zip_longest(*sizes, fillvalue=0)
            ]
        distances = [frame.fit_splines(counts) for frame in self.frames]
        return [max(section) for section in zip_longest(*distances, fillvalue=0.0)]

    @staticmethod
    def _close_splines(frame, margin):
        start = frame.splines[0].points[0]
        if start[0] < margin:
            start[0] = 0.0
        else:
            frame.splines.insert(0, BSpline([[0.0, start[1]], start]))

        end = frame.splines[-1].points[-1]
        if end[0] < margin:
            end[0] = 0.0
        else:
            frame.splines.append(BSpline([end, [0.0, end[1]]]))
        frame.update_from_splines()

    def scale(self, factor):
        """Scale all frames

        :param factor: Factor to scale by. Will not scale x positions.
        """
        for frame in self.frames:
            frame.scale(factor)
        if self.center_line:
            self.center_line.scale(factor)
        if self.deck_line:
            self.deck_line.scale(factor)
        if self.gunwale:
            self.gunwale.scale(factor)
        for curve in self.waterlines + self.verticals:
            curve.scale(factor)
        if self.transom:
            self.transom.xyz = [
                [x, y * factor, z * factor] for x, y, z in self.transom.xyz
            ]

    def save(self, filename):
        """Save the lines to disk

        :param filename: Filename to save to
        """
        save_lines_plan(self, filename)


def load_lines_plan(filename):
    """Load lines plan from file

    :param filename: Filename of lines in dedicated file format
    """
    result = Lines()
    with open(filename) as f:
        data = json.loads(f.read())
        version = data.get("version", 1)
        if version > FORMAT_VERSION:
            raise ValueError(f"Unsupported lines plan format version: {version}")
        result.name = data["name"]
        for f in data["frames"]:
            frame = Frame()
            frame.x = f["x"]
            frame.yz = f["yz"]
            if "chines" in f:
                frame.chines = f["chines"]
            frame.splines = _load_splines(f)
            frame.check_splines()
            result.frames.append(frame)
        for name, cls in (("center_line", Vertical), ("deck_line", DeckLine)):
            if name in data:
                points = [
                    _load_reference(p, result.frames) if isinstance(p, dict) else p
                    for p in data[name]["points"]
                ]
                curve = cls(points)
                curve.chines = data[name]["chines"]
                setattr(result, name, curve)
        for name, axis, cls in (
            ("waterlines", "z", Waterline),
            ("verticals", "y", Vertical),
        ):
            for c in data.get(name, []):
                points = [
                    _load_reference(p, result.frames) if isinstance(p, dict) else p
                    for p in c["points"]
                ]
                curve = cls(points, c[axis])
                curve.chines = c["chines"]
                curve.splines = _load_splines(c)
                curve.update_from_splines()
                getattr(result, name).append(curve)
        if "gunwale" in data:
            gunwale = data["gunwale"]
            result.gunwale = Gunwale(
                gunwale["points"], gunwale["width"], gunwale["bulwark_thickness"]
            )
            result.gunwale.chines = gunwale["chines"]
        if "transom" in data:
            result.transom = Line(data["transom"]["xyz"])
            result.transom.chines = data["transom"]["chines"]
    return result


def _join_splines(splines):
    """Get the points on splines that connect and the indices of the chines"""
    points, chines = splines[0].to_line(), []
    for spline in splines[1:]:
        chines.append(len(points) - 1)
        points += spline.to_line()[1:]
    return points, chines


def _check_splines(splines, name):
    for i, (s1, s2) in enumerate(zip(splines[:-1], splines[1:])):
        if not np.allclose(s1.points[-1], s2.points[0], rtol=0, atol=1e-9):
            raise ValueError(f"Splines {i} and {i + 1} of {name} don't connect")


def _load_splines(data):
    return [
        BSpline(s["points"], s["degree"], s["knots"]) for s in data.get("splines", [])
    ]


def _save_splines(splines):
    """Get dictionary for the splines. Empty when there aren't any"""
    data = [{"degree": s.degree, "knots": s.knots, "points": s.points} for s in splines]
    return {"splines": data} if data else {}


def _insert_in_order(items, item, name):
    """Insert item in a list that is sorted by the attribute with the name

    :return: Index of the item
    """
    values = [getattr(i, name) for i in items]
    value = getattr(item, name)
    if any(abs(v - value) < 1e-6 for v in values):
        raise ValueError(f"There already is a {type(item).__name__.lower()} at {value}")
    index = bisect_left(values, value)
    items.insert(index, item)
    return index


def _add_reference(curve, reference, before, after, first, last):
    """Add reference to a frame between the references to the adjacent frames

    :param reference: Frame or `FrameTop`
    :param before: Frame of the previous reference or None
    :param after: Frame of the next reference or None
    :param first: Index where to start without previous frame
    :param last: Index where to end without next frame. None for the last point
    """
    is_top = isinstance(reference, FrameTop)
    if not any(isinstance(p, type(reference)) for p in curve.points):
        return
    x = (reference.frame if is_top else reference).x

    def find(frame, default):
        for i, point in enumerate(curve.points):
            if isinstance(point, FrameTop) == is_top:
                if frame and (point.frame if is_top else point) is frame:
                    return i
        return default

    first = find(before, first)
    last = find(after, len(curve) - 1 if last is None else last)
    xs = [point[0] for point in curve.coordinates]
    indices = range(first, last)
    for i in indices if before else reversed(indices):
        for j in (i, i + 1):
            if abs(xs[j] - x) < 1e-6 and not isinstance(curve.points[j], Frame):
                curve.points[j] = reference
                return
        if min(xs[i : i + 2]) <= x <= max(xs[i : i + 2]):
            curve.insert(i + 1, reference)
            return


def _load_reference(point, frames):
    index = point["frame"]
    if index not in range(len(frames)):
        raise ValueError(f"Line refers to frame {index}, which doesn't exist")
    return FrameTop(frames[index]) if point.get("top") else frames[index]


def _save_reference(point, coordinates, indices):
    """Get reference to a frame or else the coordinates

    :param indices: Index of each frame in the lines plan, by id
    """
    is_top = isinstance(point, FrameTop)
    index = indices.get(id(point.frame if is_top else point))
    if index is None:
        return coordinates
    return {"frame": index, "top": True} if is_top else {"frame": index}


def _save_curve(curve, indices):
    curve.update_from_splines()
    return {
        "points": [
            _save_reference(point, coordinates, indices)
            for point, coordinates in zip(curve.points, curve.coordinates)
        ],
        "chines": curve.chines,
        **_save_splines(curve.splines),
    }


def save_lines_plan(lines, filename):
    """Save linesplan to file in dedicated format

    Points and chines of frames with splines are updated from the splines first

    :param filename: Filename to save the lines to
    """
    data = {"name": lines.name, "frames": []}
    has_curves = lines.center_line or lines.transom or lines.deck_line
    has_curves = has_curves or lines.gunwale or lines.waterlines or lines.verticals
    if has_curves or any(frame.splines for frame in lines.frames):
        data = {"version": FORMAT_VERSION, **data}
    for frame in lines.frames:
        frame.update_from_splines()
        frame_data = {"x": frame.x, "yz": frame.yz, "chines": frame.chines}
        data["frames"].append({**frame_data, **_save_splines(frame.splines)})
    # Frames that were removed from the lines plan are saved as coordinates
    indices = {id(frame): i for i, frame in enumerate(lines.frames)}
    for name in ("center_line", "deck_line"):
        curve = getattr(lines, name)
        if curve:
            data[name] = _save_curve(curve, indices)
    for name, axis in (("waterlines", "z"), ("verticals", "y")):
        curves = getattr(lines, name)
        if curves:
            data[name] = [
                {axis: getattr(curve, axis), **_save_curve(curve, indices)}
                for curve in curves
            ]
    if lines.gunwale:
        data["gunwale"] = {
            "width": lines.gunwale.width,
            "bulwark_thickness": lines.gunwale.bulwark_thickness,
            **_save_curve(lines.gunwale, indices),
        }
    if lines.transom:
        data["transom"] = {"xyz": lines.transom.xyz, "chines": lines.transom.chines}
    s = json.dumps(data, indent=2)
    with open(filename, "w") as f:
        f.write(s)


def plot_frames(
    frames,
    title=None,
    show_legend=False,
    show_waterline=None,
    filename=None,
    ylim=None,
    xlim=None,
    cb=None,
):
    """Plot frames of lines plan using matplotlib

    :param frames: List of frames. Typically `Lines.frames`
    :param title: Title of plot
    :param show_legend: Whether to show a legend on the plot
    :param show_waterline: Show waterline a z level indicated by the value of this parameter
    :param filename: Filename to plot to rather than show on screen
    :param ylim: Y limits of plot range (z range of plan)
    :param xlim: X limits of plot range (y range of plan)
    :param cb: Plot center of buoyance at this location (3D point)
    """
    plt.clf()
    if title:
        plt.title(title)
    for i, frame in enumerate(frames):
        gaps = np.flatnonzero(frame.get_gaps())
        a = np.insert(np.array(frame.yz, dtype=float), gaps + 1, np.nan, axis=0)
        plt.plot(a.T[0, :], a.T[1, :], label=str(i))
    if show_legend:
        plt.legend()
    if show_waterline is not None:
        plt.axhline(y=show_waterline, color="b")
    if cb is not None:
        plt.scatter(cb[1], cb[2], marker="o", s=10, c="#000000")
        plt.axvline(x=cb[1], color="black", linestyle="--", linewidth=1)
    plt.axis("equal")
    if ylim is not None:
        plt.ylim(*ylim)
    if xlim is not None:
        plt.xlim(*xlim)
    if filename is None:
        plt.show()
    else:
        plt.savefig("%s.png" % filename)


def plot_waterlines(
    frames,
    drafts_ap,
    drafts_fp=None,
    title=None,
    show_frames=False,
    show_legend=False,
    filename=None,
):
    """Plot waterlines

    Interpolate waterlines from frame data and plot using matplotlib
    :param frames: List of frames (Typically `Lines.frames`)
    :param drafts_ap: List of drafs levels at aft perpendicular to draw waterlines at
    :param drafts_fp: List of drafs levels at forward perpendicular. Assumed equal to `drafts_ap` when not provided
    :param title: Plot title
    :param show_frames: Whether to show the frame locations
    :param show_legend: Whether to show plot legend
    :param filename: Filename to save plot to rather than show it on the screen
    """
    plt.clf()
    if title:
        plt.title(title)
    waterlines = get_waterlines(frames, drafts_ap, drafts_fp)
    for i, waterline in enumerate(waterlines):
        if not waterline:
            continue
        waterline = np.asarray(waterline)
        plt.plot(waterline.T[0, :], waterline.T[1, :], label=str(i))
    if show_frames:
        i = 0
        for x, y, z in waterlines[-1]:
            plt.plot([x, x], [0, y], label=str(i))
            i += 1
    plt.axis("equal")
    if filename is None:
        plt.show()
    else:
        plt.savefig("%s.png" % filename)


def line_segments(line):
    """Create list vectors from each point to the next for line

    :param lines: Line (list of points) to create vectors for
    """
    if len(line) < 2:
        return []
    line = np.asarray(line)
    segments = line[1:] - line[:-1]
    return [list(i) for i in segments]


def line_lengths(line):
    """Create list of lengths of segments in a line

    :param lines: Line (list of points) to create list of segment lengths for
    """
    if len(line) < 2:
        return []
    line = np.asarray(line)
    segments = line[1:] - line[:-1]
    segments *= segments
    lengths = np.sqrt(segments[:, 0] + segments[:, 1])
    return list(lengths)


def line_distance(line1, line2):
    """Get largest distance between two lines, measured from the points of either line

    :param line1: Line (list of points)
    :param line2: Line (list of points)
    """

    def distance(points, line):
        points, line = np.asarray(points, float), np.asarray(line, float)
        segments = line[1:] - line[:-1]
        vectors = points[:, None] - line[None, :-1]
        squares = np.sum(segments**2, axis=1)
        squares[squares == 0.0] = 1.0
        fractions = np.clip(np.sum(vectors * segments, axis=2) / squares, 0.0, 1.0)
        vectors -= fractions[:, :, None] * segments
        return float(np.linalg.norm(vectors, axis=2).min(axis=1).max())

    return max(distance(line1, line2), distance(line2, line1))


def _get_fit_count(sizes, count):
    """Get number of control points to fit to sections with the provided sizes"""
    if max(sizes) == 2:
        return 2  # Straight line
    return min(count, max(4, min(sizes)))


def get_waterline_points(frame, draft):
    """Get list of intersections of frame with waterline

    :param draft: Z coordinate of waterline
    :return: List of waterline intersection points
    """
    result = []
    prev = [0, 0]
    points = frame.yz
    for coord in points:
        prev_sub = draft - prev[1]
        new_sub = draft - coord[1]
        if prev_sub * new_sub < 0:
            dz = coord[1] - prev[1]
            dy = coord[0] - prev[0]
            if dz != 0:
                new = [prev[0] + prev_sub / dz * dy, draft]
            else:
                new = [prev[0], draft]
            result.append(new)
        prev = coord
    return result


def get_submerged_frame(frame, draft):
    """Get submerged section of frame as new frame

    :param frame: Frame to consider
    :param draft: Draftlevel (Z coordinate above baseline) of waterline
    :return: New frame containing only the submerged part of original
    """
    result = Frame(x=frame.x)
    points = frame.yz
    prev = frame.yz[0]
    for coord in points:
        prev_sub = draft - prev[1]
        new_sub = draft - coord[1]
        if prev_sub * new_sub < 0:
            dz = coord[1] - prev[1]
            dy = coord[0] - prev[0]
            if dz != 0:
                new = [prev[0] + prev_sub / dz * dy, draft]
            else:
                new = [prev[0], draft]
            result.yz.append(new)
        if new_sub >= 0:
            result.yz.append(coord)
        prev = coord
    return result


def get_cross_section(frame, full=False):
    """Get sectional area of frame

    :param frame: Frame to calculate sectional area of
    :param full: Wether to consider only the full frame or only half
    """
    if not len(frame.yz):
        return 0.0
    a = np.asarray(frame.yz)
    return trapezoid(a[:, 0], a[:, 1]) * (2 - full)


def get_mom_y(frame):
    """Get static area moment of frame about Y axis

    :param frame: Frame to consider
    """
    if not len(frame.yz):
        return 0.0
    a = np.asarray(frame.yz)
    dz = a[1:, 1] - a[:-1, 1]
    yy = a[:-1, 0] ** 2 + a[:-1, 0] * a[1:, 0] + a[1:, 0] ** 2
    return np.sum(dz * yy) / 6.0


def get_mom_z(frame):
    """Get static area moment of frame about Z axis

    Expected to be zero for symmetrical frame at no heel

    :param frame: Frame to consider
    """
    if not len(frame.yz):
        return 0.0
    a = np.asarray(frame.yz)
    dz = a[1:, 1] - a[:-1, 1]
    yz = 2 * (a[:-1, 1] * a[:-1, 0] + a[1:, 1] * a[1:, 0]) + (
        a[:-1, 1] * a[1:, 0] + a[1:, 1] * a[:-1, 0]
    )
    return np.sum(dz * yz) / 6.0


def get_submerged_frames(frames, draft_ap, draft_fp=None):
    """Get list of submerged parts of frames

    :param frames: List of frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: List of submerged parts of frames
    """
    if draft_fp is None:
        draft_fp = draft_ap
    xs = np.array([frame.x for frame in frames])
    drafts = xs / (xs[-1] - xs[0]) * (draft_fp - draft_ap) + draft_ap
    return [get_submerged_frame(frame, draft) for frame, draft in zip(frames, drafts)]


def get_displacement(frames, draft_ap, draft_fp=None, full=False):
    """Get displacement at specified draft

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: DISP
    """
    submerged_frames = get_submerged_frames(frames, draft_ap, draft_fp)
    xs = np.array([frame.x for frame in frames])
    cross_sections = [
        get_cross_section(submerged, full) for submerged in submerged_frames
    ]
    disp = simpson(cross_sections, x=xs)
    return disp


def get_lcb(frames, draft_ap, draft_fp=None):
    """Get longitudinal position of center of buoyancy

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: LCB
    """
    submerged_frames = get_submerged_frames(frames, draft_ap, draft_fp)
    xs = np.array([frame.x for frame in frames])
    cross_sections = [get_cross_section(submerged) for submerged in submerged_frames]
    disp = simpson(cross_sections, x=xs)
    mom = simpson(cross_sections * xs, x=xs)
    return mom / disp


def get_waterline(frames, draft_ap, draft_fp=None):
    """Get waterline at specified draft

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: Waterline
    """
    result = []
    if draft_fp is None:
        draft_fp = draft_ap
    xs = np.array([frame.x for frame in frames])
    drafts = xs / (xs[-1] - xs[0]) * (draft_fp - draft_ap) + draft_ap
    waterline_points_list = [
        (frame.x, get_waterline_points(frame, draft))
        for frame, draft in zip(frames, drafts)
    ]
    # Pop empty items from front and back (frames not touching the waterline)
    while waterline_points_list and not waterline_points_list[-1][1]:
        waterline_points_list.pop(-1)
    while waterline_points_list and not waterline_points_list[0][1]:
        waterline_points_list.pop(0)

    direction = -1
    # Start at the bow
    i = len(waterline_points_list)
    if i < 2:
        # If there are fewer than 2 points, there is no line
        return result
    while True:
        i += direction
        if i < 0 or i == len(waterline_points_list):
            direction = -direction
            i += 2 * direction

        waterline_points = waterline_points_list[i]
        if not waterline_points[1]:
            break
        p = waterline_points[1].pop(-1)
        result.append([waterline_points[0], p[0], p[1]])
    result.reverse()
    return result


def get_waterline_properties(waterline):
    """Get properties of waterline

    :param waterline: Waterline to consider
    :return: Area, Static moment X, Squared moment X, Static moment Y, Squared moment Y
    """
    area, momx, momx2, momy, momy2 = 0.0, 0.0, 0.0, 0.0, 0.0
    for p1, p2 in zip(waterline[:-1], waterline[1:]):
        x1, x2, y1, y2 = p1[0], p2[0], p1[1], p2[1]
        area += (x2 - x1) * (y1 + y2) / 2.0
        momx += (x2 - x1) * (y1**2 + y1 * y2 + y2**2) / 6.0
        momx2 += (x2 - x1) * (y1**3 + y1 * y2**2 + y1**2 * y2 + y2**3) / 12.0
        momy += (x2 - x1) * (2 * (x1 * y1 + x2 * y2) + (x1 * y2 + x2 * y1)) / 6.0
        momy2 += (
            (x2 - x1)
            * (
                y1 * (3 * x1**2 + 1 * x2**2 + 2 * x1 * x2)
                + y2 * (1 * x1**2 + 3 * x2**2 + 2 * x1 * x2)
            )
            / 12.0
        )
    return area, momx, momx2, momy, momy2


def get_waterlines(frames, drafts_ap, drafts_fp=None):
    """Get list of waterlines

    Interpolate waterlines from frames

    :param frames: List of half frames
    :param drafts_ap: List of drafts at aft perpendicular
    :param drafts_fp: List of drafts at forward perpendicular. Same as drafts_ap when not provided
    :return: List of waterlines
    """
    if drafts_fp is None:
        drafts_fp = drafts_ap
    result = []
    for tap, tfp in zip(drafts_ap, drafts_fp):
        waterline = get_waterline(frames, tap, tfp)
        result.append(waterline)
    return result


def get_bm(frames, draft_ap, draft_fp=None):
    """Get distance from center of buoyance to meta center

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: BM
    """
    waterline = get_waterline(frames, draft_ap, draft_fp)
    a, mx, mx2, my, my2 = get_waterline_properties(waterline)
    dispvol = get_displacement(frames, draft_ap, draft_fp)
    return 2 * mx2 / dispvol


def get_kb(frames, draft_ap, draft_fp=None):
    """Get height of center of buoyance above base line

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: KB
    """
    if draft_fp is None:
        draft_fp = draft_ap
    max_draft = max(draft_fp, draft_ap)
    drafts_ap = np.linspace(draft_ap - max_draft, draft_ap, 41)
    drafts_fp = np.linspace(draft_fp - max_draft, draft_fp, 41)
    trim_aft = max_draft == draft_ap
    waterlines = get_waterlines(frames, drafts_ap, drafts_fp)
    areas = [get_waterline_properties(waterline)[0] for waterline in waterlines]
    drafts = drafts_ap if trim_aft else drafts_fp
    dispvol = simpson(areas, x=drafts)
    m = simpson(areas * drafts, x=drafts)
    return m / dispvol


def get_km(frames, draft_ap, draft_fp=None):
    """Get meta centric height at specified draft

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: KM = KB + BM
    """
    return get_bm(frames, draft_ap, draft_fp) + get_kb(frames, draft_ap, draft_fp)


def get_lcf(frames, draft_ap, draft_fp=None):
    """Get longitudinal position of point of floatation (area center of waterline)

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    """
    waterline = get_waterline(frames, draft_ap, draft_fp)
    a, mx, mx2, my, my2 = get_waterline_properties(waterline)
    return my / a


def get_hull_volume(frames):
    """Get volume of hull

    :param frames: Get volume enclosed by frames
    """
    xs = np.array([frame.x for frame in frames])
    cross_sections = [get_cross_section(frame) for frame in frames]
    vol = simpson(cross_sections, x=xs)
    return vol


def get_hull_areas(frames, deck_chine=-1):
    """Get surface area of hull and deck

    :return: Tuple of hull area, deck area
    """
    hull = []
    deck = []
    xs = np.array([frame.x for frame in frames])
    for frame in frames:
        chine_index = frame.chines[deck_chine]
        hull.append(np.sum(line_lengths(frame.yz[: chine_index + 1])))
        deck.append(np.sum(line_lengths(frame.yz[chine_index:])))
    ha = 2 * simpson(np.asarray(hull), x=xs)
    da = 2 * simpson(np.asarray(deck), x=xs)
    return ha, da


def get_wetted_surface(frames, draft_ap, draft_fp=None):
    """Get area of wetted surface of submerged hull

    :param frames: List of half frames
    :param draft_ap: Draft at aft perpendicular
    :param draft_fp: Draft at forward perpendicular. Same as draft_ap when not provided
    :return: Area of wetted surface
    """
    xs = np.array([frame.x for frame in frames])
    submerged_frames = get_submerged_frames(frames, draft_ap, draft_fp)
    lengths = [np.sum(line_lengths(submerged.yz)) for submerged in submerged_frames]
    return 2 * simpson(np.asarray(lengths), x=xs)


def get_full_frames(frames):
    """Get list of full frames from list of one sided frames

    Add mirror image of each frame to turn each frame into a "full" frame
    """
    result = []
    for frame in frames:
        full_frame = Frame(x=frame.x)
        starboard = [[-y, z] for y, z in reversed(frame.yz)]
        port = [[y, z] for y, z in frame.yz]
        full_frame.yz = np.asarray(starboard + port)
        result.append(full_frame)
    return result


def get_rotated_frames(full_frames, phi):
    """Get copy of all frames rotated about the x axis by some angle

    Used to simulate heeling of the boat

    :param full_frames: List of symmetrical frames
    :param phi: Angle to rotate by
    :return: List of rotated/heeled over frames
    """
    result = []
    for frame in full_frames:
        new_frame = Frame(x=frame.x)
        new_frame.yz = np.zeros_like(frame.yz)
        new_frame.yz[:, 0] = np.cos(phi) * frame.yz[:, 0] + np.sin(phi) * frame.yz[:, 1]
        new_frame.yz[:, 1] = (
            -np.sin(phi) * frame.yz[:, 0] + np.cos(phi) * frame.yz[:, 1]
        )
        result.append(new_frame)
    return result


def submerge_frames(full_frames, draft, trim=0):
    """Get displacement and CB of frames at specified draft and trim

    :param full_frames: List of symmetrical (but potentially rotated) frames
    :param draft: Draft to submerge the frames by
    :param trim: Trim (Difference between Aft and forward draft)
    :return: Tuple of Displacement, XCB, YCB, ZCB
    """
    draft_ap = draft
    draft_fp = draft - trim
    xs = np.array([frame.x for frame in full_frames])
    drafts = xs / (xs[-1] - xs[0]) * (draft_fp - draft_ap) + draft_ap
    for i, frame in enumerate(full_frames):
        frame.yz[:, 1] -= drafts[i]
    submerged_frames = get_submerged_frames(full_frames, 0)
    cross_sections = [
        get_cross_section(submerged, full=True) for submerged in submerged_frames
    ]
    mom_ys = [get_mom_y(submerged) for submerged in submerged_frames]
    mom_zs = [get_mom_z(submerged) for submerged in submerged_frames]
    disp = simpson(cross_sections, x=xs)
    momx = simpson(cross_sections * xs, x=xs)
    momy = simpson(mom_ys, x=xs)
    momz = simpson(mom_zs, x=xs)
    return disp, momx / disp, momy / disp, momz / disp


def float_frames(full_frames, dispvol, lcb):
    """Get draft and trim for specified displacement and LCB

    :param full_frames: List of full (symmetrical) frames
    :param dispvol: Desired displacement
    :param lcb: Longitudinal position of center of buoyancy relative to midships (0.5 L)
    """

    def submerge(draft_trim):
        draft, trim = draft_trim
        ff = copy.deepcopy(full_frames)
        v, x = submerge_frames(ff, draft, trim)[:2]
        return dispvol - v, lcb - x

    main_frame = full_frames[len(full_frames) // 2]
    draft_guess = get_mom_z(main_frame) / get_cross_section(main_frame, full=True)

    return newton_krylov(submerge, [draft_guess, 0])
