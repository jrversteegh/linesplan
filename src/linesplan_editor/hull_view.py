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
        self._meshes = []
        self._lines = []
        self._selected = None

    def set_frames(self, frames, surfaces):
        """Show other frames"""
        self.clear()
        self._selected = None
        self._lines = [
            gl.GLLinePlotItem(antialias=True, glOptions="translucent") for _ in frames
        ]
        self._meshes = []
        for points in surfaces:
            faces = _get_faces(*points.shape[:2])
            for side in (1.0, -1.0):
                mesh = gl.GLMeshItem(
                    smooth=False, computeNormals=False, glOptions=SURFACE_OPTIONS
                )
                self._meshes.append((mesh, faces, side))
                self.addItem(mesh)
        for i, (line, frame) in enumerate(zip(self._lines, frames)):
            self.addItem(line)
            self.update_frame(i, frame)
        self.update_surfaces(surfaces)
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
        """Highlight a frame"""
        previous, self._selected = self._selected, index
        if previous is not None:
            self._lines[previous].setData(color=FRAME_COLOR, width=1)
        self.update_frame(index, frame)

    def update_frame(self, index, frame):
        """Update the line of a frame after a change"""
        selected = index == self._selected
        self._lines[index].setData(
            pos=_get_frame_line(frame),
            color=SELECTED_COLOR if selected else FRAME_COLOR,
            width=3 if selected else 1,
        )

    def update_surfaces(self, surfaces):
        """Update the surfaces after a change of a frame"""
        for i, (mesh, faces, side) in enumerate(self._meshes):
            points = surfaces[i // 2] * [1.0, side, 1.0]
            mesh.setMeshData(
                vertexes=points.reshape(-1, 3),
                faces=faces,
                vertexColors=_get_colors(points),
            )


def _get_frame_line(frame):
    """Get 3D line of both sides of the frame"""
    yz = np.asarray(frame.yz, dtype=float)
    yz = np.concatenate((yz[::-1] * [-1.0, 1.0], yz))
    return np.column_stack((np.full(len(yz), frame.x), yz))


def _get_faces(rows, columns):
    """Get triangles of a grid of points"""
    indices = np.arange(rows * columns).reshape(rows, columns)
    a, b = indices[:-1, :-1].ravel(), indices[1:, :-1].ravel()
    c, d = indices[1:, 1:].ravel(), indices[:-1, 1:].ravel()
    return np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def _get_colors(points):
    """Get colors of a grid of points, shaded by the direction of the surface"""
    normals = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    lengths = np.linalg.norm(normals, axis=2)
    lengths[lengths == 0.0] = 1.0
    light = np.abs(normals @ LIGHT) / lengths
    colors = np.ones((points.shape[0] * points.shape[1], 4))
    colors[:, :3] = (0.45 + 0.55 * light).reshape(-1, 1) * HULL_COLOR
    return colors
