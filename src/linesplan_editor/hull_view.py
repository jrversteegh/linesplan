"""3D view of the hull"""

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL import GL

from linesplan import Frame
from linesplan.network import get_network_lines, to_3d

HULL_COLOR = np.array([0.45, 0.62, 0.72])
FRAME_COLOR = (0.0, 0.0, 0.0, 0.35)
SELECTED_COLOR = (0.82, 0.29, 0.36, 1.0)
LIGHT = np.array([0.4, 0.5, 0.77])

# Draw the surface slightly further away, so the frames on it remain visible
SURFACE_OPTIONS = {
    GL.GL_DEPTH_TEST: True,
    GL.GL_BLEND: False,
    GL.GL_CULL_FACE: False,
    GL.GL_POLYGON_OFFSET_FILL: True,
    "glPolygonOffset": (1.0, 1.0),
}


class HullView(gl.GLViewWidget):
    """Shows the frames, waterlines and verticals and the surface, if there is one"""

    def __init__(self):
        super().__init__()
        self.setBackgroundColor("w")
        self._mesh = None
        self._lines = []
        self._items = []
        self._selected = None
        self._limits = None  # Lowest and highest point that the camera shows

    def set_lines(self, lines, patches, is_new=True):
        """Show other frames, waterlines and verticals

        :param lines: Lines plan
        :param patches: Parts of the surface
        :param is_new: Whether it's another lines plan. Moves the camera to show all of
            it. Otherwise, it only moves when the lines plan became larger
        """
        self.clear()
        self._selected = None
        self._lines = get_network_lines(lines)
        self._mesh = None
        if patches:
            self._mesh = gl.GLMeshItem(
                smooth=False, computeNormals=False, glOptions=SURFACE_OPTIONS
            )
            self.addItem(self._mesh)
        self._items = [
            gl.GLLinePlotItem(mode="lines", antialias=True, glOptions="translucent")
            for _ in self._lines
        ]
        for item in self._items:
            self.addItem(item)
        self.update_lines(range(len(self._lines)))
        self.update_surface(patches)
        if not self._lines:
            return
        points = np.concatenate([_get_segments(line) for line in self._lines])
        low, high = points.min(axis=0), points.max(axis=0)
        margin = 0.01 * np.linalg.norm(high - low)
        if not is_new and self._limits is not None:
            if np.all(low > self._limits[0] - margin):
                if np.all(high < self._limits[1] + margin):
                    return
        self._limits = low, high
        self._look_at(low, high)

    def _look_at(self, low, high):
        self.setCameraPosition(
            pos=pg.Vector(*(low + high) / 2),
            distance=1.05 * float(np.linalg.norm(high - low)),
            elevation=20,
            azimuth=35,
        )

    def select(self, index):
        """Highlight a line or, with None, no line"""
        previous, self._selected = self._selected, index
        self.update_lines([i for i in (previous, index) if i is not None])

    def update_lines(self, indices):
        """Update the lines with these indices after a change"""
        for index in indices:
            is_selected = index == self._selected
            self._items[index].setData(
                pos=_get_segments(self._lines[index]),
                color=SELECTED_COLOR if is_selected else FRAME_COLOR,
                width=3 if is_selected else 1,
            )

    def update_surface(self, patches):
        """Update the surface after a change of a frame

        Without patches, the surface remains the same."""
        if not self._mesh or not patches:
            return
        vertices, faces, colors, count = [], [], [], 0
        for points, triangles in patches:
            for side in (1.0, -1.0):
                vertices.append(points * [1.0, side, 1.0])
                faces.append(triangles + count)
                colors.append(_get_colors(vertices[-1], triangles))
                count += len(points)
        self._mesh.setMeshData(
            vertexes=np.concatenate(vertices),
            faces=np.concatenate(faces),
            vertexColors=np.concatenate(colors),
        )


def _get_segments(line):
    """Get the ends of all segments of a line on both sides of the hull"""
    points = to_3d(line)
    mirrored = points * [1, -1, 1]
    if not isinstance(line, Frame):
        sides = [np.repeat(side, 2, axis=0)[1:-1] for side in (points, mirrored)]
        return np.concatenate(sides)
    segments = np.repeat(np.concatenate((mirrored[::-1], points)), 2, axis=0)[1:-1]
    gaps = line.get_gaps()
    is_gap = np.concatenate((gaps[::-1], [False], gaps))
    return segments[~np.repeat(is_gap, 2)]


def _get_colors(points, triangles):
    """Get colors of points, shaded by the direction of the surface"""
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals = np.column_stack(
        [
            np.bincount(
                triangles.ravel(), np.repeat(normals[:, i], 3), minlength=len(points)
            )
            for i in range(3)
        ]
    )
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0.0] = 1.0
    light = np.abs(normals @ LIGHT) / lengths
    colors = np.ones((len(points), 4))
    colors[:, :3] = (0.45 + 0.55 * light).reshape(-1, 1) * HULL_COLOR
    return colors
