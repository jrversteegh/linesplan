"""Hull surface through the splines of the frames"""

import numpy as np
from scipy import interpolate


class Skin:
    """B-spline surface that interpolates the frames

    The control points of the frames are interpolated lengthwise. This requires all
    frames to have the same splines, apart from the position of the control points.

    If the lines plan has a center line, the bottom of the surface follows it between
    the frames. Beyond the first and last frame, the surface continues smoothly to the
    transom and the center line.
    """

    # Number of segments between two frames, per knot span of the splines and between
    # the first or last frame and the end of the hull
    segments_x = 4
    segments_yz = 6
    segments_end = 8

    # Points on the end of the hull closer than this to the frame, are on the frame
    tolerance = 1e-3

    def __init__(self, lines):
        """Create skin

        :param lines: Lines plan
        :raises ValueError: When there is no surface through the frames
        """
        frames = lines.frames
        xs = np.array([frame.x for frame in frames])
        if len(xs) < 2 or np.any(np.diff(xs) <= 0.0):
            raise ValueError("Need at least two frames, in order of x position")
        layout = _get_layout(frames[0])
        if not layout or any(_get_layout(frame) != layout for frame in frames):
            raise ValueError("Frames don't have the same number of control points")

        self.lines = lines
        self.xs = _subdivide(xs, self.segments_x)
        spline = interpolate.make_interp_spline(
            xs, np.eye(len(xs)), k=min(3, len(xs) - 1)
        )
        self._lengthwise = spline(self.xs)
        self._end_slopes = spline(xs[[0, -1]], nu=1)
        self._sections = [self._get_section_matrix(*section) for section in layout]
        self._chines = np.cumsum([len(m) - 1 for m in self._sections])[:-1].tolist()

    def _get_section_matrix(self, degree, knots, count):
        segments = 1 if degree == 1 else self.segments_yz
        ts = _subdivide(np.unique(knots), segments)
        return interpolate.BSpline(knots, np.eye(count), degree)(ts)

    def _get_yz(self, lengthwise):
        """Get points for all sections, which share the points at the chines"""
        result = []
        for i, matrix in enumerate(self._sections):
            points = np.array([frame.splines[i].points for frame in self.lines.frames])
            yz = np.einsum("lf,gc,fcd->lgd", lengthwise, matrix, points)
            result.append(yz[:, 1 if result else 0 :])
        return np.concatenate(result, axis=1)

    def get_points(self):
        """Get array (length, girth, 3) with points on one side of the hull"""
        yz = self._get_yz(self._lengthwise)
        yz[:, :, 0] = np.maximum(yz[:, :, 0], 0.0)
        yz[:, :, 1] += self._get_keel_shift(yz[:, :, 1])
        x = np.broadcast_to(self.xs[:, None, None], (*yz.shape[:2], 1))
        points = np.concatenate((x, yz), axis=2)

        slopes = self._get_yz(self._end_slopes)
        slopes = np.concatenate((np.ones((*slopes.shape[:2], 1)), slopes), axis=2)
        stern = self._get_stern(points[0])
        if stern is not None:
            points = np.concatenate(
                (self._get_end(points[0], slopes[0], stern)[::-1], points)
            )
        bow = self._get_bow(points[-1])
        if bow is not None:
            points = np.concatenate((points, self._get_end(points[-1], slopes[1], bow)))
        return points

    def _get_keel_shift(self, z):
        """Get vertical shift that makes the bottom follow the center line

        The frames don't shift. The shift only affects the surface close to the bottom.
        """
        center_line = self.lines.center_line
        if not center_line:
            return 0.0
        points = np.asarray(center_line.to_line())
        # Leave out the parts beyond the frames
        inside = (points[:, 0] > self.xs[0]) & (points[:, 0] < self.xs[-1])
        if not inside.any():
            return 0.0
        first, last = np.flatnonzero(inside)[[0, -1]]
        points = points[max(first - 1, 0) : last + 2]
        if np.any(np.diff(points[:, 0]) <= 0.0):
            return 0.0  # Center line has more than one height at the same position
        shift = np.interp(self.xs, points[:, 0], points[:, 1]) - z[:, 0]
        on_frames = slice(None, None, self.segments_x)
        shift -= np.interp(self.xs, self.xs[on_frames], shift[on_frames])
        reach = np.maximum(4.0 * np.abs(shift), 1e-9)
        height = z - z[:, :1]
        return shift[:, None] * np.clip(1.0 - height / reach[:, None], 0.0, 1.0)

    def _get_end(self, start, slopes, end):
        """Get surface between the first or last frame and the end of the hull

        :param start: Points on the frame
        :param slopes: Direction of the surface at the frame, per unit of x
        :param end: Points on the end of the hull
        """
        is_close = np.linalg.norm(end - start, axis=1) < self.tolerance
        end = np.where(is_close[:, None], start, end)
        change = slopes * (end[:, :1] - start[:, :1])
        # Don't cross the center line on the way to a sharp end
        change[:, 1] = np.maximum(change[:, 1], -start[:, 1])
        ts = np.linspace(0, 1, self.segments_end + 1)[1:, None, None]
        return start + change * ts + (end - start - change) * ts**2

    def _get_stern(self, frame):
        transom = self.lines.transom
        if transom:
            return self._get_transom(frame, transom)
        return self._get_center_line(frame, -1.0)

    def _get_bow(self, frame):
        return self._get_center_line(frame, 1.0)

    def _get_transom(self, frame, transom):
        """Get points on the transom that correspond with those on the first frame"""
        x = frame[0, 0]
        points = np.asarray(transom.xyz, dtype=float)
        chines = list(transom.chines)
        if points[0, 0] > x:
            # Bottom is before the first frame, where it is part of the frames. Cut it
            # off and start at the center line again
            i = int(np.argmax(points[:, 0] <= x))
            if points[i, 0] > x or not chines or i <= chines[0]:
                raise ValueError("First frame should be before the transom")
            cut = _interpolate_at(points[i - 1], points[i], x)
            points = np.concatenate(([cut * [1.0, 0.0, 1.0], cut], points[i:]))
            chines = [1] + [c - i + 2 for c in chines[1:]]
        if len(chines) != len(self._chines):
            raise ValueError("Transom and frames don't have the same number of chines")

        result = []
        frame_ends = [0, *self._chines, len(frame) - 1]
        ends = [0, *chines, len(points) - 1]
        for i in range(len(ends) - 1):
            on_frame = _get_fractions(frame[frame_ends[i] : frame_ends[i + 1] + 1])
            section = points[ends[i] : ends[i + 1] + 1]
            section = _interpolate_line(section, _get_fractions(section), on_frame)
            result.append(section[1 if i else 0 :])
        return np.concatenate(result)

    def _get_center_line(self, frame, direction):
        """Get points on the center line that correspond with those on a frame

        :param frame: Points on the first or last frame
        :param direction: Direction of the end of the hull: 1 for bow and -1 for stern
        """
        center_line = self.lines.center_line
        if not center_line or np.all(frame[:, 1] == 0.0):
            return None
        points = np.array([[x, 0.0, z] for x, z in center_line.to_line()])
        if direction > 0:
            points = points[::-1]
        # Points run from the top down now. Find the part beyond the frame
        distances = (points[:, 0] - frame[0, 0]) * direction
        count = int(np.argmax(distances <= 0.0)) if distances.min() <= 0.0 else 0
        if count == 0:
            return None
        start = frame[0] * [1.0, 0.0, 1.0]
        points = np.concatenate(([start], points[:count][::-1]))
        # Connect at about the same height. The part of the distance that isn't
        # vertical, keeps apart points at the same height
        return _interpolate_line(
            points, _get_fractions(points, 0.01), _get_fractions(frame, 0.01)
        )

    def get_surfaces(self):
        """Get list of arrays (length, girth, 3) with points on one side of the hull

        There is a surface for each section of the frames and one for the transom.
        """
        points = self.get_points()
        ends = [0, *self._chines, points.shape[1] - 1]
        result = [points[:, i : j + 1] for i, j in zip(ends[:-1], ends[1:])]
        if self.lines.transom:
            result.append(np.stack((points[0], points[0] * [1.0, 0.0, 1.0])))
        return result

    def get_mesh(self):
        """Get closed mesh of the hull

        The mesh has both sides of the hull. Without transom or center line, there are
        flat faces at the first and last frame. When the frames have no deck, a flat
        deck closes the hull.

        :return: Tuple of vertices and faces: a list of 3D points and a list with lists
            of vertex indices, counterclockwise when viewed from the outside
        """
        points = self.get_points()

        # Both sides share the vertices on the center line. These are at the ends of
        # the frames or, for a sharp bow or stern, the entire first or last frame.
        on_center = points[:, :, 1] < 1e-6
        shared = np.zeros_like(on_center)
        for i in (0, -1):
            shared[:, i] |= on_center[:, i].all()
            shared[i, :] |= on_center[i, :].all()
        points[shared, 1] = 0.0

        # The end of the hull may start at the frame. Then, points there coincide
        side = np.arange(shared.size).reshape(shared.shape)
        coincide = np.linalg.norm(np.diff(points, axis=0), axis=2) < 1e-9
        for i in range(1, len(points)):
            side[i] = np.where(coincide[i - 1], side[i - 1], side[i])
        is_shared = np.zeros(shared.size, dtype=bool)
        is_shared[side[shared]] = True
        other_side = np.where(is_shared[side], side, side + shared.size)

        # Every row is a closed loop around the hull
        loops = np.concatenate((side, other_side[:, ::-1]), axis=1)
        next_loops = np.roll(loops, -1, axis=1)
        quads = np.stack(
            (loops[:-1], next_loops[:-1], next_loops[1:], loops[1:]), axis=-1
        )
        faces = quads.reshape(-1, 4).tolist()
        for row, loop in ((0, loops[0, ::-1]), (-1, loops[-1])):
            if not shared[row].all():
                faces.append(loop.tolist())
        faces = [list(dict.fromkeys(face)) for face in faces]
        faces = [face for face in faces if len(face) > 2]

        # Only keep the vertices that are used
        vertices = np.concatenate((points, points * [1.0, -1.0, 1.0])).reshape(-1, 3)
        used = np.unique(np.concatenate(faces))
        index = dict(zip(used.tolist(), range(len(used))))
        return vertices[used].tolist(), [[index[v] for v in face] for face in faces]


def _get_layout(frame):
    return [(s.degree, tuple(s.knots), len(s.points)) for s in frame.splines]


def _subdivide(values, segments):
    count = len(values) - 1
    return np.interp(
        np.linspace(0, count, count * segments + 1), np.arange(count + 1), values
    )


def _get_fractions(line, horizontal=None):
    """Get position of points along a line, as fraction of its length

    :param horizontal: When provided, use the height climbed instead of the length, plus
        this fraction of the length
    """
    segments = np.diff(line, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if horizontal is not None:
        lengths = np.maximum(segments[:, 2], 0.0) + horizontal * lengths
    result = np.concatenate(([0.0], np.cumsum(lengths)))
    return result / result[-1] if result[-1] > 0.0 else result


def _interpolate_line(line, positions, at):
    return np.column_stack([np.interp(at, positions, c) for c in np.transpose(line)])


def _interpolate_at(point1, point2, x):
    return point1 + (point2 - point1) * (x - point1[0]) / (point2[0] - point1[0])
