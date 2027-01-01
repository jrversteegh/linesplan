"""Distribution of points over lines"""

import numpy as np
from scipy import interpolate

from .curvature import get_parameters

# Lines that turn less than this angle in radians are straight
MINIMUM_TURN = 1e-6


def divide_count(sizes, count):
    """Divide a number of points over sections, which share the points at the chines

    :param sizes: Size of each section. Larger ones get more points
    :return: List with the number of points of each section, at least 2
    """
    segments = [1] * len(sizes)
    while sum(segments) < count - 1:
        remaining = [size / n for size, n in zip(sizes, segments)]
        segments[int(np.argmax(remaining))] += 1
    return [n + 1 for n in segments]


def distribute_by_curvature(splines, count):
    """Get points on splines with a density that is proportional to the curvature

    There always is a point at the chines. On straight lines, distances are equal.

    :param splines: List of splines that connect at the chines
    :param count: Number of points
    :return: Tuple with list of points and list of chines
    """
    samples = [_sample(spline) for spline in splines]
    # The curvature is the change of direction per length, so the density is proportional
    # when the direction changes by the same angle between all points
    sizes = [turns.sum() for _, _, turns in samples]
    if max(sizes) < MINIMUM_TURN:
        sizes = [lengths.sum() for _, lengths, _ in samples]
    points, chines = [], []
    for spline, (ts, lengths, turns), size in zip(
        splines, samples, divide_count(sizes, count)
    ):
        weights = lengths if turns.sum() < MINIMUM_TURN else turns
        totals = np.concatenate(([0.0], np.cumsum(weights)))
        at = np.interp(np.linspace(0.0, totals[-1], size)[1:-1], totals, ts)
        line = [spline.points[0][:], *evaluate(spline, at).tolist()]
        line.append(spline.points[-1][:])
        if points:
            chines.append(len(points) - 1)
        points += line[1 if points else 0 :]
    return points, chines


def evaluate(spline, ts):
    """Get the points on a spline at the parameters"""
    points = np.asarray(spline.points)
    return interpolate.BSpline(spline.knots, points, spline.degree)(ts)


def _sample(spline):
    """Divide a spline into short segments

    :return: Tuple of arrays with the parameters at the ends of the segments, their
        lengths and the change of direction over each of them
    """
    ts = get_parameters(spline)
    steps = np.diff(evaluate(spline, ts), axis=0)
    lengths = np.hypot(*steps.T)
    turns = np.zeros(len(steps))
    # There is no direction where control points coincide
    has_length = lengths > 1e-9 * lengths.max()
    angles = np.unwrap(np.arctan2(steps[has_length, 1], steps[has_length, 0]))
    # Halves of the changes at both ends
    changes = np.pad(np.abs(np.diff(angles)) / 2, 1, "edge")
    turns[has_length] = changes[:-1] + changes[1:]
    return ts, lengths, turns
