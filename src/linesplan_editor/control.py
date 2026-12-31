"""Editing of the control points of a frame

Splines share their outer points with their neighbours at the chines. Here, the
control points of a frame are a single list in which a shared point occurs once.
"""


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
