"""Curvature of the splines of a line"""

import numpy as np
from scipy import interpolate

from linesplan import Waterline

# Number of line segments per knot span
SEGMENTS = 32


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


def get_parameters(spline):
    """Get the parameters of points on a spline at the ends of short segments"""
    spans = np.unique(spline.knots)
    count = (len(spans) - 1) * SEGMENTS + 1
    return np.interp(np.arange(count) / SEGMENTS, np.arange(len(spans)), spans)


def _get_spline_curvature(spline):
    ts = get_parameters(spline)
    curve = interpolate.BSpline(spline.knots, np.array(spline.points), spline.degree)
    lengths = np.linalg.norm(np.diff(curve(ts), axis=0), axis=1)
    distances = np.concatenate(([0.0], np.cumsum(lengths)))

    curvature = np.zeros(len(ts))
    if spline.degree > 1:
        dy, dz = curve.derivative(1)(ts).T
        ddy, ddz = curve.derivative(2)(ts).T
        speed = np.hypot(dy, dz)
        # There is no curvature where control points coincide
        is_known = speed > 1e-9 * max(speed.max(), 1e-9)
        curvature[~is_known] = np.nan
        curvature[is_known] = (dy * ddz - dz * ddy)[is_known] / speed[is_known] ** 3

    windows = np.lib.stride_tricks.sliding_window_view(
        spline.knots[1:-1], spline.degree
    )
    return distances, curvature, np.interp(windows.mean(axis=1), ts, distances)
