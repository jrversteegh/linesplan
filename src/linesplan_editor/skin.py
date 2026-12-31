"""Hull surface through the splines of the frames"""

import numpy as np
from scipy import interpolate


class Skin:
    """B-spline surfaces that interpolate the frames, one for each section

    The control points of the frames are interpolated lengthwise. This requires all
    frames to have the same splines, apart from the position of the control points.
    """

    # Number of segments between two frames and per knot span of the splines
    segments_x = 4
    segments_yz = 6

    def __init__(self, frames):
        """Create skin

        :raises ValueError: When there is no surface through the frames
        """
        xs = np.array([frame.x for frame in frames])
        if len(xs) < 2 or np.any(np.diff(xs) <= 0.0):
            raise ValueError("Need at least two frames, in order of x position")
        layout = _get_layout(frames[0])
        if not layout or any(_get_layout(frame) != layout for frame in frames):
            raise ValueError("Frames don't have the same number of control points")

        self.frames = frames
        self.xs = _subdivide(xs, self.segments_x)
        degree = min(3, len(xs) - 1)
        self._lengthwise = interpolate.make_interp_spline(
            xs, np.eye(len(xs)), k=degree
        )(self.xs)
        self._sections = [self._get_section_matrix(*section) for section in layout]

    def _get_section_matrix(self, degree, knots, count):
        segments = 1 if degree == 1 else self.segments_yz
        ts = _subdivide(np.unique(knots), segments)
        return interpolate.BSpline(knots, np.eye(count), degree)(ts)

    def get_surfaces(self):
        """Get list of arrays (length, girth, 3) with points on the surface"""
        result = []
        for i, matrix in enumerate(self._sections):
            points = np.array([frame.splines[i].points for frame in self.frames])
            yz = np.einsum("lf,gc,fcd->lgd", self._lengthwise, matrix, points)
            x = np.broadcast_to(self.xs[:, None, None], (*yz.shape[:2], 1))
            result.append(np.concatenate((x, yz), axis=2))
        return result


def _get_layout(frame):
    return [(s.degree, tuple(s.knots), len(s.points)) for s in frame.splines]


def _subdivide(values, segments):
    count = len(values) - 1
    return np.interp(
        np.linspace(0, count, count * segments + 1), np.arange(count + 1), values
    )
