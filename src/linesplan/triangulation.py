"""Triangulation of the inside of a polygon"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay


def triangulate(boundary, inside):
    """Divide a polygon into triangles that are as regular as possible

    All segments of the boundary are edges of a triangle.

    :param boundary: Array with 2D points around the polygon, counterclockwise
    :param inside: Array with 2D points inside the polygon
    :raises ValueError: When the polygon crosses itself
    :return: Array with for each triangle three indices of points, counterclockwise. The
        points inside come after those on the boundary
    """
    count = len(boundary)
    points = np.concatenate((boundary, np.reshape(inside, (-1, 2))))
    low, high = points.min(axis=0), points.max(axis=0)
    center, size = (low + high) / 2, 10.0 * max(high - low)
    # Points far away make sure that the polygon is entirely inside the triangulation
    far = center + size * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    points = np.concatenate((points, far))
    triangles = Delaunay(points).simplices
    a, b, c = points[triangles].transpose(1, 0, 2)
    clockwise = _get_area(a, b, c) < 0.0
    triangles[clockwise] = triangles[clockwise][:, ::-1]

    segments = np.column_stack((np.arange(count), np.roll(np.arange(count), -1)))
    keys = _get_keys(_get_edges(triangles), len(points))
    is_missing = ~np.isin(_get_keys(segments, len(points)), keys)
    is_missing &= ~np.isin(_get_keys(segments[:, ::-1], len(points)), keys)
    for start, end in segments[is_missing].tolist():
        triangles = _insert_edge(points, triangles, start, end)
    result = _get_inside(triangles, segments, len(points))
    if len(result) == 0 or result.max() >= len(points) - len(far):
        raise ValueError("Boundary of surface crosses itself")
    return result


def _get_area(a, b, c):
    """Get twice the area of triangles, positive when these are counterclockwise"""
    ab, ac = b - a, c - a
    return ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0]


def _get_edges(triangles):
    return np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
    )


def _get_keys(edges, count):
    return edges[:, 0].astype(np.int64) * count + edges[:, 1]


def _get_inside(triangles, segments, count):
    """Get the triangles at the left side of the segments of the boundary"""
    edges = _get_keys(_get_edges(triangles), count)
    owners = np.tile(np.arange(len(triangles)), 3)
    order = np.argsort(edges)
    edges, owners = edges[order], owners[order]
    boundary = _get_keys(segments, count)

    # Connect triangles that share an edge, that isn't part of the boundary
    opposite = (edges % count) * count + edges // count
    index = np.minimum(np.searchsorted(edges, opposite), len(edges) - 1)
    is_shared = edges[index] == opposite
    is_shared &= ~np.isin(edges, boundary) & ~np.isin(opposite, boundary)
    pairs = owners[is_shared], owners[index[is_shared]]
    graph = coo_matrix((np.ones(len(pairs[0])), pairs), shape=(len(triangles),) * 2)
    _, labels = connected_components(graph, directed=False)
    inside = np.unique(labels[owners[np.isin(edges, boundary)]])
    return triangles[np.isin(labels, inside)]


def _insert_edge(points, triangles, start, end):
    """Replace the triangles that cross an edge by triangles at either side of it"""
    p, q = points[start], points[end]
    is_crossed = np.zeros(len(triangles), dtype=bool)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        u, v = triangles[:, i], triangles[:, j]
        a, b = points[u], points[v]
        crosses = _get_area(p, q, a) * _get_area(p, q, b) < 0.0
        crosses &= _get_area(a, b, p) * _get_area(a, b, q) < 0.0
        connected = np.isin(u, (start, end)) | np.isin(v, (start, end))
        is_crossed |= crosses & ~connected
    edges = {tuple(edge) for edge in _get_edges(triangles[is_crossed]).tolist()}
    following = {a: b for a, b in edges if (b, a) not in edges}

    result = triangles[~is_crossed].tolist()
    for first, last in ((start, end), (end, start)):
        chain = [first]
        while chain[-1] != last:
            if chain[-1] not in following or len(chain) > len(following):
                raise ValueError("Boundary of surface crosses itself")
            chain.append(following[chain[-1]])
        _fill(points, chain, result)
    return np.array(result)


def _fill(points, chain, result):
    """Add triangles between a chain of points and the line between its ends"""
    if len(chain) < 3:
        return
    # The best corner has the largest angle: no other points are in its circle then
    a, b = points[chain[-1]], points[chain[0]]
    corners = points[chain[1:-1]]
    to_a, to_b = a - corners, b - corners
    lengths = np.linalg.norm(to_a, axis=1) * np.linalg.norm(to_b, axis=1)
    i = int(np.argmin(np.sum(to_a * to_b, axis=1) / np.maximum(lengths, 1e-300))) + 1
    result.append([chain[0], chain[i], chain[-1]])
    _fill(points, chain[: i + 1], result)
    _fill(points, chain[i:], result)
