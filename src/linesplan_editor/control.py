"""Editing of the control points and the points of a frame, waterline or vertical

Splines share their outer points with their neighbours at the chines. Here, the
control points of a line are a single list in which a shared point occurs once.

In the editor, the points and chines of a line with splines are derived from these, to
show the splines. The points that define the shape of the line, and to which the splines
are fitted, are in a separate curve without splines: the point line. Files have the points
of the point lines.
"""

import copy

import numpy as np

from linesplan import BSpline, Frame, Vertical
from linesplan.lines import Curve

from .curvature import get_parameters
from .distribution import distribute_by_curvature, evaluate

# Distance at which a point is on a spline
TOLERANCE = 1e-6


def get_control_points(line):
    """Get list of control points of all splines in the line"""
    result = []
    for spline in line.splines:
        result += [list(p) for p in spline.points[1 if result else 0 :]]
    return result


def set_control_points(line, points):
    """Set control points of all splines in the line

    :param points: List of points as returned by `get_control_points`
    """
    start = 0
    for spline in line.splines:
        end = start + len(spline.points)
        spline.points = [list(p) for p in points[start:end]]
        start = end - 1
    line.update_from_splines()


def move_control_point(line, index, point):
    """Move a control point

    Points can't move across the center line and the ends of a frame or waterline that are
    at the center line, stay there.

    :param index: Index in the list of control points
    :param point: New position in the plane of the line
    """
    points = get_control_points(line)
    point = [float(v) for v in point]
    if not isinstance(line, Vertical):
        column = 0 if isinstance(line, Frame) else 1
        is_end = index in (0, len(points) - 1)
        is_fixed = is_end and points[index][column] == 0.0
        point[column] = 0.0 if is_fixed else max(0.0, point[column])
    points[index] = point
    set_control_points(line, points)


def get_point_line(line):
    """Create point line from the points of a line. Skips sections without length"""
    result = Curve()
    for section in line.sections():
        if not _has_length(section):
            continue
        if result.points:
            result.chines.append(len(result.points) - 1)
        result.points += [list(p) for p in section[1 if result.points else 0 :]]
    return result


def set_points(line, point_line):
    """Replace the points and chines of a line by those of its point line"""
    setattr(line, "yz" if isinstance(line, Frame) else "points", point_line.points)
    line.chines = point_line.chines


def has_same_sections(line, point_line):
    """Check whether there is a spline for each of the sections of the point line"""
    return len(_get_splines(line)) == len(list(point_line.sections()))


def are_splines_fitted(line, point_line):
    """Check whether the splines are a fit to the points or go through these"""
    adjusted = copy.copy(point_line)
    adjust_points(line, adjusted)
    if np.allclose(adjusted.points, point_line.points, rtol=0.0, atol=TOLERANCE):
        return True
    fitted = copy.copy(line)
    fit_splines(fitted, point_line)
    points = get_control_points(line), get_control_points(fitted)
    return np.allclose(*points, rtol=0.0, atol=TOLERANCE)


def _has_length(points):
    return any(p != points[0] for p in points)


def _get_splines(line):
    """Get the splines that correspond to the sections of the point line"""
    return [s for s in line.splines if _has_length(s.points)]


def fit_splines(line, point_line):
    """Replace splines of a line by a fit to the points of its point line

    The numbers of control points and the knots remain the same."""
    line.splines = [
        BSpline.fit(section, len(spline.points), spline.knots)
        for section, spline in zip(
            point_line.sections(), _get_splines(line), strict=True
        )
    ]
    line.update_from_splines()


def adjust_points(line, point_line):
    """Move the points of a point line to the nearest points on the splines

    The ends and the chines move to the ends of the splines."""
    points = []
    for section, spline in zip(point_line.sections(), _get_splines(line), strict=True):
        start, end = spline.points[0], spline.points[-1]
        adjusted = [list(start), *spline.get_nearest(section[1:-1]), list(end)]
        points += adjusted[1 if points else 0 :]
    point_line.points = points


def redistribute_points(line, point_line):
    """Move the points of a point line to where the splines have the most curvature

    The number of points remains the same."""
    point_line.points, point_line.chines = distribute_by_curvature(
        _get_splines(line), len(point_line)
    )


def move_points(line, point_line, previous):
    """Move the points of a point line as much as the splines moved near these

    :param previous: The splines before these changed. Only the control points can differ
    """
    points = []
    previous = [s for s in previous if _has_length(s.points)]
    for section, old, new in zip(
        point_line.sections(), previous, _get_splines(line), strict=True
    ):
        moved = np.array(section)
        if old.points != new.points:
            ts = get_parameters(old)
            before, after = evaluate(old, ts), evaluate(new, ts)
            distances = np.linalg.norm(moved[:, np.newaxis] - before, axis=2)
            nearest = distances.argmin(axis=1)
            nearest[[0, -1]] = 0, -1
            moved += (after - before)[nearest]
        points += moved.tolist()[1 if points else 0 :]
    point_line.points = points
