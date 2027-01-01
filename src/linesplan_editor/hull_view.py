"""3D view of the hull"""

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL import GL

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
    """Shows the frames and, if there is one, the surface through the frames"""

    def __init__(self):
        super().__init__()
        self.setBackgroundColor("w")
        self._mesh = None
        self._lines = []
        self._selected = None

    def set_frames(self, frames, patches):
        """Show other frames"""
        self.clear()
        self._selected = None
        self._lines = [
            gl.GLLinePlotItem(antialias=True, glOptions="translucent") for _ in frames
        ]
        self._mesh = None
        if patches:
            self._mesh = gl.GLMeshItem(
                smooth=False, computeNormals=False, glOptions=SURFACE_OPTIONS
            )
            self.addItem(self._mesh)
        for i, (line, frame) in enumerate(zip(self._lines, frames)):
            self.addItem(line)
            self.update_frame(i, frame)
        self.update_surface(patches)
        self._look_at(frames)

    def _look_at(self, frames):
        points = np.concatenate([_get_frame_line(frame) for frame in frames])
        low, high = points.min(axis=0), points.max(axis=0)
        self.setCameraPosition(
            pos=pg.Vector(*(low + high) / 2),
            distance=1.05 * float(np.linalg.norm(high - low)),
            elevation=20,
            azimuth=35,
        )

    def select(self, index, frame):
        """Highlight a frame or, with None, no frame"""
        previous, self._selected = self._selected, index
        if previous is not None:
            self._lines[previous].setData(color=FRAME_COLOR, width=1)
        if index is not None:
            self.update_frame(index, frame)

    def update_frame(self, index, frame):
        """Update the line of a frame after a change"""
        selected = index == self._selected
        self._lines[index].setData(
            pos=_get_frame_line(frame),
            color=SELECTED_COLOR if selected else FRAME_COLOR,
            width=3 if selected else 1,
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


def _get_frame_line(frame):
    """Get 3D line of both sides of the frame"""
    yz = np.asarray(frame.yz, dtype=float)
    yz = np.concatenate((yz[::-1] * [-1.0, 1.0], yz))
    return np.column_stack((np.full(len(yz), frame.x), yz))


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
