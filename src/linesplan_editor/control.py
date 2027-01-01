"""Editing of the control points and the points of a frame

Splines share their outer points with their neighbours at the chines. Here, the
control points of a frame are a single list in which a shared point occurs once.

The points and chines of a frame with splines are derived from these. The points to which
the splines are fitted are in a separate frame without splines: the point frame.
"""

import copy

from linesplan import Frame

from .distribution import distribute_by_curvature


def get_control_points(frame):
    """Get list of control points of all splines in the frame"""
    result = []
    for spline in frame.splines:
        result += [list(p) for p in spline.points[1 if result else 0 :]]
    return result


def set_control_points(frame, points):
    """Set control points of all splines in the frame

    :param points: List of points as returned by `get_control_points`
    """
    start = 0
    for spline in frame.splines:
        end = start + len(spline.points)
        spline.points = [list(p) for p in points[start:end]]
        start = end - 1
    frame.update_from_splines()


def move_control_point(frame, index, point):
    """Move a control point

    Points can't move across the center line and the ends of a frame that is closed
    at the center line, stay there.

    :param index: Index in the list of control points
    :param point: New position
    """
    points = get_control_points(frame)
    is_end = index in (0, len(points) - 1)
    y = 0.0 if is_end and points[index][0] == 0.0 else max(0.0, float(point[0]))
    points[index] = [y, float(point[1])]
    set_control_points(frame, points)


def get_point_frame(frame):
    """Create point frame from the points of a frame. Skips sections without length"""
    frame.update_from_splines()
    result = Frame(x=frame.x)
    for section in frame.sections():
        if not _has_length(section):
            continue
        if result.yz:
            result.chines.append(len(result.yz) - 1)
        result.yz += [list(p) for p in section[1 if result.yz else 0 :]]
    return result


def _has_length(points):
    return any(p != points[0] for p in points)


def _get_splines(frame):
    """Get the splines that correspond to the sections of the point frame"""
    return [s for s in frame.splines if _has_length(s.points)]


def fit_splines(frame, point_frame):
    """Replace splines of a frame by a fit to the points of its point frame

    The numbers of control points remain the same."""
    fitted = copy.deepcopy(point_frame)
    fitted.fit_splines([len(s.points) for s in _get_splines(frame)])
    frame.splines = fitted.splines
    frame.update_from_splines()


def adjust_points(frame, point_frame):
    """Move the points of a point frame to the nearest points on the splines

    The ends and the chines move to the ends of the splines."""
    yz = []
    for section, spline in zip(
        point_frame.sections(), _get_splines(frame), strict=True
    ):
        start, end = spline.points[0], spline.points[-1]
        line = [list(start), *spline.get_nearest(section[1:-1]), list(end)]
        yz += line[1 if yz else 0 :]
    point_frame.yz = yz


def redistribute_points(frame, point_frame):
    """Move the points of a point frame to where the splines have the most curvature

    The number of points remains the same."""
    point_frame.yz, point_frame.chines = distribute_by_curvature(
        _get_splines(frame), len(point_frame.yz)
    )
