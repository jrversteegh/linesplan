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
    """Shows the frames, waterlines and verticals and the surface, if there is one"""

    def __init__(self):
        super().__init__()
        self.setBackgroundColor("w")
        self._mesh = None
        self._lines = []
        self._sections = []
        self._selected = None
        self._selected_section = None
        self._limits = None  # Lowest and highest point that the camera shows

    def set_frames(self, frames, patches, sections=(), is_new=True):
        """Show other frames

        :param patches: Parts of the surface
        :param sections: List with 3D points of each waterline and vertical
        :param is_new: Whether it's another lines plan. Moves the camera to show all of
            it. Otherwise, it only moves when the lines plan became larger
        """
        self.clear()
        self._selected = None
        self._selected_section = None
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
        lines = _get_both_sides(sections)
        self._sections = [
            gl.GLLinePlotItem(
                pos=line, color=FRAME_COLOR, antialias=True, glOptions="translucent"
            )
            for line in lines
        ]
        for item in self._sections:
            self.addItem(item)
        self.update_surface(patches)
        lines += [_get_frame_line(frame) for frame in frames]
        if not lines:
            return
        points = np.concatenate(lines)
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

    def select(self, index, frame):
        """Highlight a frame or, with None, no frame"""
        previous, self._selected = self._selected, index
        if previous is not None:
            self._lines[previous].setData(color=FRAME_COLOR, width=1)
        if index is not None:
            self.update_frame(index, frame)

    def select_section(self, index):
        """Highlight a waterline or vertical or, with None, neither"""
        previous, self._selected_section = self._selected_section, index
        for i, color, width in ((previous, FRAME_COLOR, 1), (index, SELECTED_COLOR, 3)):
            if i is not None:
                for item in self._sections[2 * i : 2 * i + 2]:  # Both sides
                    item.setData(color=color, width=width)

    def update_frame(self, index, frame):
        """Update the line of a frame after a change"""
        selected = index == self._selected
        self._lines[index].setData(
            pos=_get_frame_line(frame),
            color=SELECTED_COLOR if selected else FRAME_COLOR,
            width=3 if selected else 1,
        )

    def update_sections(self, sections):
        """Update the waterlines and verticals after a change"""
        for item, line in zip(self._sections, _get_both_sides(sections)):
            item.setData(pos=line)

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


def _get_both_sides(lines):
    return [line * [1, side, 1] for line in lines for side in (1, -1)]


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
