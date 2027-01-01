"""Curvature of the splines of a line"""

import numpy as np
from scipy import interpolate

from linesplan import Frame, Waterline
from linesplan.network import PLANES

# Number of line segments per knot span
SEGMENTS = 32
# Number of points per spline when lines are next to each other
POINT_COUNT = 100


def get_curvature(line):
    """Get curvature along a line and the positions of the control points along it

    A control point is where it has the most influence on the spline. Curvature is
    positive where the hull is round and negative where it's hollow.

    :param line: Frame, waterline or vertical with splines
    :return: Tuple of a list with for each spline an array of distances along the line
        and one with the curvature there, and an array with the distances of the control
        points as returned by `get_control_points`
    """
    curves, positions, start = [], [], 0.0
    # Waterlines go around the hull in the opposite direction
    sign = -1 if isinstance(line, Waterline) else 1
    for spline in line.splines:
        distances, curvature, points = _get_spline_curvature(spline)
        curves.append((start + distances, sign * curvature))
        positions.append(start + points[1 if positions else 0 :])
        start += distances[-1]
    return curves, np.concatenate(positions)


def get_curvature_points(line):
    """Get points to show the curvature next to that of other lines

    The position along the hull is that of a frame or else the distance along the line.
    For a frame, this distance is the position across the hull.

    :param line: Frame, waterline or vertical with splines
    :return: Array with the same number of points for each spline. These have a position
        along and across the hull and the curvature, which isn't a number in the gaps of
        a frame: there is no hull
    """
    result = []
    for spline, (distances, curvature) in zip(line.splines, get_curvature(line)[0]):
        points = np.zeros((POINT_COUNT, 3))
        points[:, 1] = np.linspace(distances[0], distances[-1], POINT_COUNT)
        is_known = np.isfinite(curvature)
        if is_known.any():
            points[:, 2] = np.interp(
                points[:, 1], distances[is_known], curvature[is_known]
            )
        if isinstance(line, Frame):
            gaps = Frame(_get_curve(spline)(get_parameters(spline))).get_gaps()
            points[gaps[np.searchsorted(distances[1:-1], points[:, 1])], 2] = np.nan
        result.append(points)
    result = np.array(result)
    if isinstance(line, Frame):
        result[..., 0] = line.x
    else:
        _, name, _ = PLANES[type(line)]
        result[..., 0] = line.points[0][0] + result[..., 1]
        result[..., 1] = getattr(line, name)
    return result


def get_parameters(spline):
    """Get the parameters of points on a spline at the ends of short segments"""
    spans = np.unique(spline.knots)
    count = (len(spans) - 1) * SEGMENTS + 1
    return np.interp(np.arange(count) / SEGMENTS, np.arange(len(spans)), spans)


def _get_curve(spline):
    return interpolate.BSpline(spline.knots, np.array(spline.points), spline.degree)


def _get_spline_curvature(spline):
    ts = get_parameters(spline)
    curve = _get_curve(spline)
    lengths = np.linalg.norm(np.diff(curve(ts), axis=0), axis=1)
    distances = np.concatenate(([0.0], np.cumsum(lengths)))

    curvature = np.zeros(len(ts))
    if spline.degree > 1:
        # Unlike `derivative`, this also works for a spline with a corner
        dy, dz = curve(ts, 1).T
        ddy, ddz = curve(ts, 2).T
        speed = np.hypot(dy, dz)
        # There is no curvature where control points coincide
        is_known = speed > 1e-9 * max(speed.max(), 1e-9)
        curvature[~is_known] = np.nan
        curvature[is_known] = (dy * ddz - dz * ddy)[is_known] / speed[is_known] ** 3

    windows = np.lib.stride_tricks.sliding_window_view(
        spline.knots[1:-1], spline.degree
    )
    return distances, curvature, np.interp(windows.mean(axis=1), ts, distances)
