"""3D view of the curvature of all lines of one kind"""

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL import GL

from .curvature import POINT_COUNT, get_curvature_points
from .hull_view import FRAME_COLOR, SURFACE_OPTIONS, get_shades

ROUND_COLOR = np.array([0.0, 0.475, 0.549])
STRAIGHT_COLOR = np.array([0.88, 0.88, 0.88])
HOLLOW_COLOR = np.array([0.82, 0.286, 0.357])
SELECTED_COLOR = (0.0, 0.0, 0.0, 1.0)

# The selected line is also visible behind the surface
SELECTED_OPTIONS = {GL.GL_DEPTH_TEST: False, GL.GL_BLEND: False}

# Percentage of the points that isn't cut off. A few high peaks would flatten all others
PERCENTILE = 99
# Height of the surface, relative to the size of the hull
HEIGHT = 0.1
# Curvature, relative to the size of the hull, that is shown as straight
MIN_CURVATURE = 0.01


class CurvatureSurface(gl.GLViewWidget):
    """Shows the curvature of all lines of one kind as a surface

    The surface is above zero where the hull is round and below it where it's hollow."""

    def __init__(self):
        super().__init__()
        self.setBackgroundColor("w")
        self._points = {}  # By line
        self._selected = None
        self._mesh = gl.GLMeshItem(
            smooth=False, computeNormals=False, glOptions=SURFACE_OPTIONS
        )
        self._curves, self._selected_curve = (
            gl.GLLinePlotItem(
                mode="lines",
                antialias=True,
                glOptions=options,
                color=color,
                width=width,
            )
            for options, color, width in (
                ("translucent", FRAME_COLOR, 1),
                (SELECTED_OPTIONS, SELECTED_COLOR, 3),
            )
        )
        for item in (self._mesh, self._curves, self._selected_curve):
            self.addItem(item)

    def set_lines(self, lines, selected=None):
        """Show other lines

        :param lines: List of lines in the order in which they are next to each other
        :param selected: Line to highlight
        """
        self._points = {line: get_curvature_points(line) for line in lines}
        self._selected = selected
        self._update()

    def look_at_lines(self):
        """Move the camera to show all lines"""
        points = np.concatenate([p.reshape(-1, 3) for p in self._points.values()])
        low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
        self.setCameraPosition(
            pos=pg.Vector(*(low + high) / 2, 0),
            distance=1.2 * float(np.linalg.norm(high - low)),
            elevation=35,
            azimuth=-75,
        )

    def select(self, line):
        """Highlight a line or, with None, no line"""
        if line is not self._selected:
            self._selected = line
            self._update()

    def update_lines(self, lines):
        """Update those of these lines that are in the view, after a change"""
        changed = [line for line in lines if line in self._points]
        for line in changed:
            self._points[line] = get_curvature_points(line)
        if changed:
            self._update()

    def _update(self):
        lines = list(self._points)
        vertices, faces, values = get_surface(list(self._points.values()))
        self._mesh.setVisible(len(faces) > 0)
        if len(faces):
            self._mesh.setMeshData(
                vertexes=vertices,
                faces=faces,
                vertexColors=_get_colors(vertices, faces, values),
            )
        ends, start = {}, 0
        for line, points in self._points.items():
            stop = start + points.shape[0] * points.shape[1]
            curves = vertices[start:stop].reshape(points.shape)
            ends[line] = np.repeat(curves, 2, axis=1)[:, 1:-1].reshape(-1, 2, 3)
            ends[line] = ends[line][np.isfinite(ends[line]).all(axis=(1, 2))]
            start = stop
        for item, shown in (
            (self._curves, lines),
            (self._selected_curve, [line for line in lines if line is self._selected]),
        ):
            segments = [ends[line] for line in shown if len(ends[line])]
            item.setVisible(bool(segments))
            if segments:
                item.setData(pos=np.concatenate(segments).reshape(-1, 3))


def get_surface(points):
    """Get the surface through the curvature of lines that are next to each other

    It connects the splines of a line to those of the next one or, when it doesn't have
    the same number of splines, the whole lines.

    :param points: List with the result of `get_curvature_points` for each line
    :return: Tuple of vertices, triangles and the relative curvature, from -1 to 1, of
        the vertices. The points of the lines are the first vertices. Vertices where
        there is no hull are not a number
    """
    strips, others = [], []  # First vertices of both lines and the shape of the points
    starts = np.cumsum([0, *(len(p) * POINT_COUNT for p in points)])
    for i, (first, second) in enumerate(zip(points, points[1:])):
        if len(first) == len(second):
            strips.append((starts[i], starts[i + 1], len(first)))
        else:
            start = starts[-1] + len(others) * POINT_COUNT
            strips.append((start, start + POINT_COUNT, 1))
            others += [_resample(first), _resample(second)]
    vertices = np.concatenate(
        [np.empty((0, 3)), *(p.reshape(-1, 3) for p in points), *others]
    )
    curvature = vertices[:, 2]
    is_hull = np.isfinite(curvature)
    if not is_hull.any():
        return vertices, np.empty((0, 3), dtype=int), np.zeros(len(vertices))
    size = float(np.linalg.norm(np.ptp(vertices[:, :2], axis=0)))
    limit = float(np.percentile(np.abs(curvature[is_hull]), PERCENTILE))
    limit = max(limit, MIN_CURVATURE / max(size, 1e-9))
    values = np.clip(curvature / limit, -1, 1)
    vertices[:, 2] = HEIGHT * size * values

    faces = [np.empty((0, 3), dtype=int)]
    for first, second, count in strips:
        indices = np.arange(count * POINT_COUNT).reshape(count, POINT_COUNT)
        a, b = indices[:, :-1].ravel(), indices[:, 1:].ravel()
        faces.append(np.column_stack((first + a, first + b, second + a)))
        faces.append(np.column_stack((first + b, second + b, second + a)))
    faces = np.concatenate(faces)
    return vertices, faces[is_hull[faces].all(axis=1)], values


def _resample(points):
    """Get points at equal distances along a whole line instead of along each spline"""
    points = points.reshape(-1, 3)
    steps = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    distances = np.concatenate(([0.0], np.cumsum(steps)))
    at = np.linspace(0.0, distances[-1], POINT_COUNT)
    return np.column_stack([np.interp(at, distances, values) for values in points.T])


def _get_colors(vertices, faces, values):
    values = np.nan_to_num(values).reshape(-1, 1)
    poles = np.where(values > 0, ROUND_COLOR, HOLLOW_COLOR)
    colors = STRAIGHT_COLOR + np.abs(values) * (poles - STRAIGHT_COLOR)
    shades = get_shades(np.nan_to_num(vertices), faces)
    return np.column_stack((shades.reshape(-1, 1) * colors, np.ones(len(colors))))
