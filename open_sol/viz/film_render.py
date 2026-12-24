"""Lit pictures of triangle surfaces for print figures: orthographic camera, one depth buffer, colours by a value per
corner. matplotlib's own 3D axes sort whole faces and fail where a film lies close to its solid. numpy only."""
from dataclasses import dataclass, field

import numpy as np

SUPERSAMPLE = 2                # picture points per pixel and direction before the mean
LIGHT = (-0.45, 0.55, 0.72)    # towards the light, in the picture's (right, up, viewer)
CREASE = 0.82                  # cosine of the turn above which two faces are lit apart (35 deg)
CHUNK = 4_000_000              # picture points tested at once
INK = 0.55                     # darkness of outlines


@dataclass
class Surface:
    """Triangles to draw. points (n, 3) [m], cells (t, 3); values (n,) with a matplotlib colormap and limits, or one RGB
    `color`; gloss: strength of the highlight (liquids)."""
    points: np.ndarray
    cells: np.ndarray
    values: np.ndarray | None = None
    color: tuple = (0.7, 0.7, 0.7)
    cmap: object = None
    limits: tuple = (0.0, 1.0)
    gloss: float = 0.0
    nodal_line: bool = False   # a thin line where the values change sign


@dataclass
class Camera:
    """Orthographic view: elevation and azimuth [deg] of the viewer as in matplotlib (azimuth from +x towards +y)."""
    elevation: float = 28.0
    azimuth: float = -60.0
    axes: np.ndarray = field(init=False)     # rows: right, up, towards the viewer

    def __post_init__(self):
        e, a = np.radians(self.elevation), np.radians(self.azimuth)
        viewer = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        self.axes = np.stack([right, np.cross(viewer, right), viewer])

    def project(self, points) -> np.ndarray:
        """(.., 3) places as (right, up, towards the viewer) [m]."""
        return np.asarray(points, dtype=np.float64) @ self.axes.T


def corner_normals(points, cells) -> np.ndarray:
    """(t, 3, 3) unit normals at the corners of triangles: mean of the faces around a node that turn less than
    CREASE."""
    corners = points[cells]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(faces, axis=1)
    unit = faces / np.maximum(area, 1e-300)[:, None]
    nodes, owners = cells.ravel(), np.repeat(np.arange(len(cells)), 3)
    order = np.argsort(nodes, kind='stable')
    count = np.bincount(nodes, minlength=len(points))
    starts = np.concatenate([[0], np.cumsum(count)])
    around = count[nodes]                                                       # faces to compare with, per corner
    first = np.repeat(np.arange(len(nodes)), around)
    offset = np.arange(len(first)) - np.repeat(np.cumsum(around) - around, around)
    other = owners[order[starts[nodes[first]] + offset]]
    near = np.einsum('kc,kc->k', unit[owners[first]], unit[other]) > CREASE
    total = np.stack([np.bincount(first[near], faces[other[near], axis], minlength=len(nodes))
                      for axis in range(3)], axis=1)
    length = np.linalg.norm(total, axis=1)
    result = np.where(length[:, None] > 0.0, total / np.maximum(length, 1e-300)[:, None], unit[owners])
    return result.reshape(-1, 3, 3)


def _fragments(corners, shape):
    """Yields (triangle, picture point, weights (k, 3), depth) of all points of the (rows, columns) grid that lie in
    triangles with corners (t, 3, 3) in grid units, boxes of one size class at a time."""
    rows, columns = shape
    low = np.maximum(np.ceil(corners[:, :, :2].min(axis=1)).astype(np.int64), 0)
    high = np.minimum(np.floor(corners[:, :, :2].max(axis=1)).astype(np.int64), [columns - 1, rows - 1])
    size = high - low + 1
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    double = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    alive = np.flatnonzero((size > 0).all(axis=1) & (np.abs(double) > 1e-12))
    if not len(alive):
        return
    steps = np.ceil(np.log2(size[alive])).astype(np.int64)
    for wide, tall in np.unique(steps, axis=0):
        box = (1 << int(wide), 1 << int(tall))
        own = alive[(steps == (wide, tall)).all(axis=1)]
        across, along = (axis.ravel() for axis in np.meshgrid(np.arange(box[0]), np.arange(box[1]), indexing='ij'))
        for start in range(0, len(own), max(CHUNK // len(across), 1)):
            chosen = own[start:start + max(CHUNK // len(across), 1)]
            x = low[chosen, 0, None] + across
            y = low[chosen, 1, None] + along
            inside = (x <= high[chosen, 0, None]) & (y <= high[chosen, 1, None])
            owner, place = np.nonzero(inside)
            x, y, triangle = x[owner, place], y[owner, place], chosen[owner]
            p, q, r, twice = a[triangle], b[triangle], c[triangle], double[triangle]
            v = ((x - p[:, 0]) * (r[:, 1] - p[:, 1]) - (y - p[:, 1]) * (r[:, 0] - p[:, 0])) / twice
            w = ((q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x - p[:, 0])) / twice
            hit = (v >= -1e-9) & (w >= -1e-9) & (v + w <= 1.0 + 1e-9)
            v, w, triangle = v[hit], w[hit], triangle[hit]
            weights = np.stack([1.0 - v - w, v, w], axis=1)
            yield triangle, y[hit] * columns + x[hit], weights, (weights * corners[triangle, :, 2]).sum(axis=1)


def render(surfaces, camera, window, width) -> np.ndarray:
    """(rows, width, 4) RGBA uint8 picture, first row at the top, of Surfaces in the window (left, right, bottom, top)
    [m] of the camera plane."""
    left, right, bottom, top = window
    fine = width * SUPERSAMPLE
    scale = fine / (right - left)
    rows = int(round((top - bottom) * scale / SUPERSAMPLE)) * SUPERSAMPLE
    places, normals, tags = [], [], []
    for index, surface in enumerate(surfaces):
        cells = np.asarray(surface.cells, dtype=np.int64)
        view = camera.project(surface.points)
        places.append(view[cells])
        normals.append(corner_normals(view, cells))
        tags.append(np.full(len(cells), index))
    corners, normals, tags = np.concatenate(places), np.concatenate(normals), np.concatenate(tags)
    grid = np.stack([(corners[..., 0] - left) * scale - 0.5, (corners[..., 1] - bottom) * scale - 0.5, corners[..., 2]],
                    axis=-1)
    depth = np.full(rows * fine, -np.inf)
    owner = np.full(rows * fine, -1, dtype=np.int64)
    shares = np.zeros((rows * fine, 3))
    for triangle, point, weights, height in _fragments(grid, (rows, fine)):
        if not len(point):
            continue
        order = np.lexsort((height, point))                                     # the nearest one of a point comes last
        last = order[np.append(np.diff(point[order]) > 0, True)]
        last = last[height[last] > depth[point[last]]]
        spots = point[last]
        depth[spots], owner[spots], shares[spots] = height[last], triangle[last], weights[last]

    seen = np.flatnonzero(owner >= 0)
    face, weights = owner[seen], shares[seen]
    normal = np.einsum('kn,knc->kc', weights, normals[face])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    normal *= np.where(normal[:, 2] < 0.0, -1.0, 1.0)[:, None]                  # lit on the side that is seen
    light = np.array(LIGHT) / np.linalg.norm(LIGHT)
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    lit = 0.70 + 0.34 * np.maximum(normal @ light, 0.0)
    shine = np.maximum(normal @ half, 0.0) ** 60
    colors, line = np.zeros((len(seen), 3)), np.zeros(rows * fine, dtype=bool)
    first = np.concatenate([[0], np.cumsum([len(surface.cells) for surface in surfaces])])
    for index, surface in enumerate(surfaces):
        own = np.flatnonzero(tags[face] == index)
        if not len(own):
            continue
        base = np.array(surface.color, dtype=np.float64)[None, :3]
        if surface.values is not None:
            nodes = np.asarray(surface.cells)[face[own] - first[index]]
            value = (weights[own] * surface.values[nodes]).sum(axis=1)
            base = surface.cmap((value - surface.limits[0]) / (surface.limits[1] - surface.limits[0]))[:, :3]
            if surface.nodal_line:
                sign = np.zeros(rows * fine, dtype=np.int8)
                sign[seen[own]] = np.where(value >= 0.0, 1, -1)
                sign = sign.reshape(rows, fine)
                cut = np.zeros((rows, fine), dtype=bool)
                cut[:, 1:] |= sign[:, 1:] * sign[:, :-1] < 0
                cut[1:] |= sign[1:] * sign[:-1] < 0
                line |= cut.ravel()
        colors[own] = np.minimum(base * lit[own, None] + surface.gloss * shine[own, None], 1.0)
    picture = np.zeros((rows * fine, 4))
    picture[seen, :3], picture[seen, 3] = colors, 1.0
    picture[line, :3] *= 0.72

    # outlines: between surfaces, against the background, at sharp edges and where one part stands before another
    label = np.full(rows * fine, -1, dtype=np.int64)
    label[seen] = tags[face]
    facing = np.zeros((rows * fine, 3))
    facing[seen] = normal
    label, facing, height = label.reshape(rows, fine), facing.reshape(rows, fine, 3), depth.reshape(rows, fine)
    step = 6.0 / scale + 0.004 * (right - left)
    dark = np.zeros((rows, fine), dtype=bool)
    with np.errstate(invalid='ignore'):
        for here, there in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
            both = (label[here] >= 0) & (label[there] >= 0)
            turn = np.einsum('ijc,ijc->ij', facing[here], facing[there])
            edge = (label[here] != label[there]) | (both & (turn < CREASE)) \
                | (both & (np.abs(height[here] - height[there]) > step))
            dark[here] |= edge
            dark[there] |= edge
    dark = dark.ravel()
    picture[dark, :3] *= 1.0 - INK
    picture[dark, 3] = 1.0
    picture = picture.reshape(rows // SUPERSAMPLE, SUPERSAMPLE, width, SUPERSAMPLE, 4)
    alpha = picture[..., 3:].mean(axis=(1, 3))
    color = (picture[..., :3] * picture[..., 3:]).mean(axis=(1, 3)) / np.maximum(alpha, 1e-9)
    return np.round(255.0 * np.concatenate([color, alpha], axis=-1)[::-1]).astype(np.uint8)
