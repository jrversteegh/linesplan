"""Creation of frames, waterlines and verticals"""

import numpy as np

from linesplan import Frame, Skin, Vertical, Waterline

from .control import get_point_frame

# Limits of the x, y and z of a new plan
DEFAULT_LIMITS = np.array([[0.0, 0.0, 0.0], [10.0, 1.0, 1.0]])

# Rows of triangles in the length of the surface to which new objects are fitted and when
# only checking if there is a surface
ROW_COUNT = 400
ROW_COUNT_CHECK = 20


def get_skin(lines):
    """Get the surface through the frames or None when there is no hull shape yet"""
    try:
        length = lines.frames[-1].x - lines.frames[0].x if lines.frames else 0.0
        skin = Skin(lines, length / ROW_COUNT_CHECK)
        skin.get_patches()
        skin.row_distance = length / ROW_COUNT
        return skin
    except ValueError:
        return None


def get_minimum_count(lines, axis):
    """Get minimum number of points of a new object perpendicular to an axis"""
    if axis == "X" and lines.frames and get_skin(lines):
        return len(lines.frames[0].chines) + 2
    return 2


def create_frame(lines, x, count):
    """Create a frame that fits the hull shape or else is a straight line

    :param count: Number of points
    :return: Tuple of a frame with splines and its point frame
    :raises ValueError: When there is a hull shape, but not at this position
    """
    skin = get_skin(lines)
    if not skin:
        low, high = _get_limits(lines)
        frame = Frame(np.linspace(low[1:], high[1:], count).tolist(), x=x)
        point_frame = get_point_frame(frame)
        frame.fit_splines()
        return frame, point_frame

    nearest = min(lines.frames, key=lambda frame: abs(frame.x - x))
    is_beyond = not lines.frames[0].x < x < lines.frames[-1].x
    if is_beyond and not lines.center_line and not lines.transom:
        # The hull ends at the frame, so it can be continued with the same shape
        frame = Frame(nearest.yz, x=x)
        frame.chines = nearest.chines[:]
    else:
        frame = skin.get_frame(x)
    sections = [np.asarray(section) for section in frame.sections()]
    point_frame = Frame(x=x)
    for section, size in zip(sections, _divide_count(sections, count)):
        if point_frame.yz:
            point_frame.chines.append(len(point_frame.yz) - 1)
        line = _get_points(section, size)
        point_frame.yz += line[1 if point_frame.yz else 0 :]
    # Fit to the surface itself. It's more accurate than the points
    frame.fit_splines([len(spline.points) for spline in nearest.splines])
    return frame, point_frame


def create_waterline(lines, z, count):
    """Create a waterline that fits the hull shape or else is a straight line"""
    skin = get_skin(lines)
    if skin:
        return Waterline(_get_points(skin.get_waterline(z).points, count), z)
    low, high = _get_limits(lines)
    points = np.linspace([low[0], high[1]], [high[0], high[1]], count)
    return Waterline(points.tolist(), z)


def create_vertical(lines, y, count):
    """Create a vertical that fits the hull shape or else is a straight line"""
    skin = get_skin(lines)
    if skin:
        return Vertical(_get_points(skin.get_vertical(y).points, count), y)
    low, high = _get_limits(lines)
    points = np.linspace([low[0], low[2]], [high[0], low[2]], count)
    return Vertical(points.tolist(), y)


def _get_limits(lines):
    """Get lowest and highest x, y and z. Uses the defaults where there is no size"""
    points = [[f.x, y, z] for f in lines.frames for y, z in f.yz]
    points += [[x, y, w.z] for w in lines.waterlines for x, y in w.coordinates]
    points += [[x, v.y, z] for v in lines.verticals for x, z in v.coordinates]
    if not points:
        return DEFAULT_LIMITS
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    low[1] = 0.0
    has_size = high - low > 1e-6
    return np.where(
        has_size,
        (low, high),
        (np.minimum(low, DEFAULT_LIMITS[0]), np.maximum(high, DEFAULT_LIMITS[1])),
    )


def _get_distances(line):
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _get_points(line, count):
    """Get a number of points at equal distances on a line"""
    line = np.asarray(line)
    distances = _get_distances(line)
    at = np.linspace(0.0, distances[-1], count)
    return np.column_stack([np.interp(at, distances, c) for c in line.T]).tolist()


def _divide_count(sections, count):
    """Divide a number of points over sections, which share the points at the chines

    :return: List with the number of points of each section, at least 2
    """
    lengths = [_get_distances(section)[-1] for section in sections]
    segments = [1] * len(sections)
    while sum(segments) < count - 1:
        sizes = [length / n for length, n in zip(lengths, segments)]
        segments[int(np.argmax(sizes))] += 1
    return [n + 1 for n in segments]
