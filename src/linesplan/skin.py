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

    def get_mesh(self):
        """Get closed mesh of the hull

        The mesh has both sides of the hull and flat faces at the first and last
        frame. When the frames have no deck, a flat deck closes the hull.

        :return: Tuple of vertices and faces: a list of 3D points and a list with lists
            of vertex indices, counterclockwise when viewed from the outside
        """
        # Join sections. These share the points at the chines
        surfaces = self.get_surfaces()
        points = np.concatenate(
            [surfaces[0]] + [surface[:, 1:] for surface in surfaces[1:]], axis=1
        )
        points[:, :, 1] = np.maximum(points[:, :, 1], 0.0)

        # Both sides share the vertices on the center line. These are at the ends of
        # the frames or, for a sharp bow or stern, the entire first or last frame.
        on_center = points[:, :, 1] < 1e-6
        shared = np.zeros_like(on_center)
        for i in (0, -1):
            shared[:, i] |= on_center[:, i].all()
            shared[i, :] |= on_center[i, :].all()
        points[shared, 1] = 0.0
        side = np.arange(shared.size).reshape(shared.shape)
        other_side = side.copy()
        other_side[~shared] = shared.size + np.arange(np.sum(~shared))
        vertices = np.concatenate(
            (points.reshape(-1, 3), points[~shared] * [1.0, -1.0, 1.0])
        )

        # Every row is a closed loop around the hull
        loops = np.concatenate((side, other_side[:, ::-1]), axis=1)
        next_loops = np.roll(loops, -1, axis=1)
        quads = np.stack(
            (loops[:-1], next_loops[:-1], next_loops[1:], loops[1:]), axis=-1
        )
        faces = [*quads.reshape(-1, 4).tolist(), loops[0, ::-1].tolist()]
        faces.append(loops[-1].tolist())
        faces = [list(dict.fromkeys(face)) for face in faces]
        caps = [
            face
            for face, row in zip(faces[-2:], (shared[0], shared[-1]))
            if not row.all()
        ]
        return vertices.tolist(), [f for f in faces[:-2] if len(f) > 2] + caps


def _get_layout(frame):
    return [(s.degree, tuple(s.knots), len(s.points)) for s in frame.splines]


def _subdivide(values, segments):
    count = len(values) - 1
    return np.interp(
        np.linspace(0, count, count * segments + 1), np.arange(count + 1), values
    )
