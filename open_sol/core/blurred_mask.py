"""Regions blurred by a Gaussian (host numpy): the exact image of polygons under a Gaussian blur, its gradient, the
outline where it takes a given value (lithography: an aerial image cut at a resist threshold), and the distance to the
polygons.

A region is a list of (n, 2) float64 rings of straight edges in metres that do not cross: outer rings counter-clockwise,
holes clockwise (model.polygon_booleans.loops). With G the normalised 2D Gaussian of standard deviation s,

    I(p) = integral over the region of G(r - p) d2r = closed integral of F . n dl,   div F = G,
    F = r (1 - exp(-r^2 / 2 s^2)) / (2 pi r^2).

An edge at the signed distance d from p (positive: p on the region's side) from s1 to s2 along its line gives
    [atan(s2 / d) - atan(s1 / d)] / 2 pi - [T(d / s, s2 / d) - T(d / s, s1 / d)],
T = Owen's T function: the first part counts the winding, the second vanishes beyond a few s. So I is exact to round-off
for every polygon; far edges enter by their winding alone.
    grad I = - sum over the edges of n g(d) [Phi(s2 / s) - Phi(s1 / s)],  n: outward normal, g: 1D Gaussian density.

The outline I = t: cells of s / 2 (below that the image has no detail) find its course, every vertex is then moved onto
the curve by Newton steps along paths on which I is the integral of grad I, chords are halved until they keep to the
curve within the tolerance, vertices it does not need are dropped, and long straight parts are put exactly on the line
parallel to their edge (at t = 1/2 far from corners: the edge itself)."""
import math

import numpy as np

_REACH = 8.5             # blur lengths: beyond it an edge contributes less than 1e-16
_SLOPE_REACH = 6.0       # the same where 1e-8 is enough: values and slopes that guide the outline
_SETTLED = 1e-7          # blur lengths: last Newton step of a vertex
_CELLS_PER_BLUR = 2
_BLOCK = 4               # cells per side of the blocks that hold the outline
_MAX_NODES = 6_000_000   # nodes evaluated at most (a blur far below the size of the layout)
_INPUT_TOLERANCE = 1e-3  # blur lengths: detail of the drawn polygons below this is dropped
_LEVEL = 1e-9            # an image value this close below the threshold counts as reaching it
_STRAIGHT = 2.0          # blur lengths: shortest side of the outline that is put parallel to its edge
_POINTS, _WEIGHTS = (0.5 * (1.0 + np.polynomial.legendre.leggauss(3)[0]), 0.5 * np.polynomial.legendre.leggauss(3)[1])
_PAIRS = 2_000_000       # points x edges per chunk


class _Edges:
    """The edges a -> b of rings with their unit tangents, outward normals and lengths; previous[i]: the edge ending
    where edge i starts."""

    def __init__(self, rings):
        self.a = np.concatenate(rings)
        self.b = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
        counts = np.array([len(ring) for ring in rings])
        self.previous = np.arange(len(self.a)) - 1
        starts = np.cumsum(counts) - counts
        self.previous[starts] = starts + counts - 1
        along = self.b - self.a
        self.length = np.hypot(along[:, 0], along[:, 1])
        self.tangent = along / self.length[:, None]
        self.normal = np.column_stack([self.tangent[:, 1], -self.tangent[:, 0]])
        self.low, self.high = np.minimum(self.a, self.b), np.maximum(self.a, self.b)

    def near(self, low, high, reach):
        """bool per edge: its box comes within reach of the box low .. high (else it is farther away)."""
        return np.all((self.low <= high + reach) & (self.high >= low - reach), axis=1)


def _tiles(points, size):
    """Index arrays of points grouped by square tiles of this size."""
    tile = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    key = tile[:, 0] * (tile[:, 1].max() + 1) + tile[:, 1]
    order = np.argsort(key, kind='stable')
    return np.split(order, np.flatnonzero(np.diff(key[order])) + 1)


def _turned(first, second):
    """Angle [rad] in (-pi, pi] from the vectors first to second (last axis x, y)."""
    return np.arctan2(first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0],
                      first[..., 0] * second[..., 0] + first[..., 1] * second[..., 1])


def _image(edges, blur, points, reach=_REACH):
    """I at points (n, 2); edges farther than reach (blur lengths) enter by their winding alone."""
    from scipy.special import owens_t

    values = np.empty(len(points))
    for chunk in _tiles(points, reach * blur):
        local = points[chunk]
        low, high = local.min(axis=0), local.max(axis=0)
        near = edges.near(low, high, reach * blur)
        centre = 0.5 * (low + high)
        # far edges: their winding about the centre, and how it changes from there to the point (only the ends of far
        # runs of edges count: no far edge lies between the two)
        far = ~near
        winding = np.sum(_turned(edges.a[far] - centre, edges.b[far] - centre))
        change = far[edges.previous].astype(np.float64) - far
        ends = np.flatnonzero(change)
        corner = edges.a[ends]
        pairs = len(local) * (np.count_nonzero(near) + len(ends))
        for part in np.array_split(np.arange(len(local)), 1 + pairs // _PAIRS):
            p = local[part, None, :]
            total = winding + _turned(corner - centre, corner - p) @ change[ends]
            if near.any():
                offset = edges.a[near] - p
                d = np.einsum('pec,ec->pe', offset, edges.normal[near])
                s1 = np.einsum('pec,ec->pe', offset, edges.tangent[near])
                s2 = s1 + edges.length[near]
                on_line = d == 0.0   # no flux through an edge seen end on
                d = np.where(on_line, 1.0, d)
                angle = np.arctan2(edges.length[near] * d, s1 * s2 + d * d)
                with np.errstate(over='ignore'):
                    tail = owens_t(d / blur, s2 / d) - owens_t(d / blur, s1 / d)
                total = total + np.sum(np.where(on_line, 0.0, angle - 2.0 * math.pi * tail), axis=1)
            values[chunk[part]] = total / (2.0 * math.pi)
    return values


def _gradient(edges, blur, points):
    """grad I [1/m] at points (n, 2)."""
    from scipy.special import ndtr

    groups = _tiles(points, 4.0 * blur)
    order, counts = np.concatenate(groups), np.array([len(group) for group in groups])
    sorted_points, starts = points[order], np.cumsum(counts) - counts
    low = np.minimum.reduceat(sorted_points, starts, axis=0) - _SLOPE_REACH * blur
    high = np.maximum.reduceat(sorted_points, starts, axis=0) + _SLOPE_REACH * blur
    result = np.zeros((len(points), 2))
    for block in np.array_split(np.arange(len(groups)), 1 + len(groups) * len(edges.a) // (8 * _PAIRS)):
        near = np.ones((len(block), len(edges.a)), dtype=bool)
        for axis in (0, 1):
            near &= edges.low[None, :, axis] <= high[block, None, axis]
            near &= edges.high[None, :, axis] >= low[block, None, axis]
        near_counts, near_edges = near.sum(axis=1), np.nonzero(near)[1]   # edges tile by tile
        near_starts = np.cumsum(near_counts) - near_counts
        tile = np.repeat(np.arange(len(block)), counts[block])   # of the points of the block, in order
        first, pairs = int(starts[block[0]]), near_counts[tile]
        for part in np.array_split(np.arange(len(tile)), 1 + int(pairs.sum()) // _PAIRS):
            point = np.repeat(part, pairs[part])
            within = np.arange(len(point)) - np.repeat(np.cumsum(pairs[part]) - pairs[part], pairs[part])
            edge = near_edges[near_starts[tile[point]] + within]
            offset_x = (edges.a[edge, 0] - sorted_points[first + point, 0]) / blur
            offset_y = (edges.a[edge, 1] - sorted_points[first + point, 1]) / blur
            normal_x, normal_y = edges.normal[edge, 0], edges.normal[edge, 1]
            d = offset_x * normal_x + offset_y * normal_y
            s1 = offset_y * normal_x - offset_x * normal_y   # along the tangent (-n_y, n_x)
            weight = np.exp(-0.5 * d * d) * (ndtr(s1 + edges.length[edge] / blur) - ndtr(s1))
            slot = point - part[0]
            result[order[first + part]] = -np.column_stack([
                np.bincount(slot, weight * normal, len(part)) for normal in (normal_x, normal_y)])
    return result / (math.sqrt(2.0 * math.pi) * blur)


def _change(edges, blur, start, end):
    """I(end) - I(start) along straight paths of at most about half a blur length."""
    path = end - start
    nodes = (start[None] + _POINTS[:, None, None] * path[None]).reshape(-1, 2)
    slope = np.einsum('qpc,pc->qp', _gradient(edges, blur, nodes).reshape(len(_POINTS), -1, 2), path)
    return _WEIGHTS @ slope


def _settled(edges, blur, points, value, reach):
    """(points moved onto the curve, the excess `value` of their image over the threshold gone) by Newton steps along
    the gradient, each at most reach."""
    points, value = points.copy(), value.copy()
    active = np.arange(len(points))
    for _ in range(12):
        slope = _gradient(edges, blur, points[active])
        size = np.maximum(np.hypot(slope[:, 0], slope[:, 1]), 1e-300)
        length = np.clip(-value[active] / size, -reach, reach)
        moved = points[active] + (length / size)[:, None] * slope
        value[active] += _change(edges, blur, points[active], moved)
        points[active] = moved
        active = active[np.abs(length) > _SETTLED * blur]
        if not len(active):
            break
    return points


# ---- public ----
def blurred_image(rings, blur, x, y):
    """I (0 .. 1, float64) at the broadcast positions x, y [m] of the region of rings blurred by a Gaussian of standard
    deviation blur [m] > 0; 0 for no rings."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if not len(rings) or not x.size:
        return np.zeros(x.shape)
    values = _image(_Edges(rings), float(blur), np.column_stack([x.ravel(), y.ravel()]))
    return np.clip(values, 0.0, 1.0).reshape(x.shape)


def outside_distance(rings, x, y):
    """Distance [m] of the broadcast positions x, y to the region of rings, 0 inside; inf for no rings."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if not len(rings):
        return np.full(x.shape, np.inf)
    edges, points = _Edges(rings), np.column_stack([x.ravel(), y.ravel()])
    result = np.empty(len(points))
    for part in np.array_split(np.arange(len(points)), 1 + len(points) * len(edges.a) // _PAIRS):
        first, second = edges.a - points[part, None, :], edges.b - points[part, None, :]
        along = np.clip(-np.einsum('pec,ec->pe', first, edges.tangent), 0.0, edges.length)
        nearest = first + along[..., None] * edges.tangent
        distance = np.sqrt(np.min(np.einsum('pec,pec->pe', nearest, nearest), axis=1))
        winding = np.sum(_turned(first, second), axis=1)
        result[part] = np.where(winding > math.pi, 0.0, distance)
    return result.reshape(x.shape)


def image_outline(rings, blur, threshold=0.5, tolerance=None) -> list:
    """Rings (outer counter-clockwise, holes clockwise) of the outline where the blurred region has the image value
    threshold (0 < threshold < 1); [] when it reaches it nowhere. blur [m] > 0: the standard deviation; tolerance [m]:
    how far the straight sides may leave the curve (default blur / 50, at most blur / 4). ValueError for more nodes than
    _MAX_NODES."""
    blur = float(blur)
    tolerance = 0.02 * blur if tolerance is None else float(tolerance)
    if not (blur > 0.0 and math.isfinite(blur)):
        raise ValueError(f'the blur length must be > 0 m, got {blur:g}')
    if not 0.0 < threshold < 1.0:
        raise ValueError(f'the threshold must lie between 0 and 1, got {threshold:g}')
    if not 0.0 < tolerance <= 0.25 * blur:
        raise ValueError(f'the tolerance must be above 0 and at most a quarter of the blur length ({0.25 * blur:g} m), '
                         f'got {tolerance:g} m')
    rings = [simplified_ring(np.asarray(ring, dtype=np.float64), _INPUT_TOLERANCE * blur) for ring in rings]
    rings = [ring for ring in rings if len(ring) >= 3]
    if not rings:
        return []
    edges = _Edges(rings)
    points, starts = _traced(edges, blur, threshold)
    if not len(points):
        return []
    points, starts = _refined(edges, blur, points, starts, 0.25 * tolerance)
    outline = [simplified_ring(ring, 0.7 * tolerance) for ring in np.split(points, starts[1:])]
    return _straightened(edges, blur, threshold, [ring for ring in outline if len(ring) >= 3], tolerance)


# ---- the outline ----
def _traced(edges, blur, threshold):
    """(points (n, 2) on the curve, start index of each ring): where the curve crosses the sides of the cells."""
    cell = blur / _CELLS_PER_BLUR
    reach = blur * math.sqrt(-2.0 * math.log(min(threshold, 1.0 - threshold)))   # the curve stays this close to an edge
    side = _BLOCK * cell
    origin = edges.a.min(axis=0) - reach - 2.381966 * cell   # no cell line on a round coordinate
    pieces = np.maximum(np.ceil(edges.length / side), 1.0).astype(np.int64)
    owner = np.repeat(np.arange(len(pieces)), pieces)
    step = np.arange(len(owner)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    along = (edges.b - edges.a)[owner] / pieces[owner, None]
    start = edges.a[owner] + step[:, None] * along
    low = np.floor((np.minimum(start, start + along) - reach - cell - origin) / side).astype(np.int64)
    high = np.floor((np.maximum(start, start + along) + reach + cell - origin) / side).astype(np.int64)
    low = np.maximum(low, 0)
    rows = int(high[:, 1].max()) + 1
    found = []
    for i in range(int((high[:, 0] - low[:, 0]).max()) + 1):
        for j in range(int((high[:, 1] - low[:, 1]).max()) + 1):
            block = low + (i, j)
            block = block[np.all(block <= high, axis=1)]
            found.append(np.unique(block[:, 0] * rows + block[:, 1]))
    blocks = np.unique(np.concatenate(found))
    if len(blocks) * _BLOCK ** 2 > _MAX_NODES:
        raise ValueError(f'a blur of {blur:g} m is too short for outlines of {edges.length.sum():g} m in all: '
                         f'{len(blocks) * _BLOCK ** 2:,} image points are needed, at most {_MAX_NODES:,} are allowed. '
                         'Raise the blur length or take fewer shapes')

    # nodes of the blocks, each once
    columns = np.arange(_BLOCK + 1)
    node_rows = rows * _BLOCK + 1
    node_x = (blocks // rows)[:, None, None] * _BLOCK + columns[None, :, None]
    node_y = (blocks % rows)[:, None, None] * _BLOCK + columns[None, None, :]
    keys, index = np.unique(node_x * node_rows + node_y, return_inverse=True)
    index = index.reshape(len(blocks), _BLOCK + 1, _BLOCK + 1)
    position = origin + cell * np.column_stack([keys // node_rows, keys % node_rows])
    value = _image(edges, blur, position, _SLOPE_REACH) - threshold
    if not np.all((value > -threshold - 1e-6) & (value < 1.0 - threshold + 1e-6)):
        raise ValueError('the blurred image leaves 0 .. 1: the rings cross or overlap, or run the wrong way round')
    inside = value > -_LEVEL

    # directed crossings of every mixed cell, the region on their left; cell side k runs from corner k to k + 1
    corner = np.stack([index[:, :-1, :-1], index[:, 1:, :-1], index[:, 1:, 1:], index[:, :-1, 1:]],
                      axis=-1).reshape(-1, 4)
    held = inside[corner]
    mixed = np.any(held, axis=1) & ~np.all(held, axis=1)
    corner, held = corner[mixed], held[mixed]
    if not len(corner):
        return np.zeros((0, 2)), np.zeros(1, dtype=np.int64)
    crossing = np.column_stack([2 * corner[:, 0], 2 * corner[:, 1] + 1, 2 * corner[:, 3], 2 * corner[:, 0] + 1])
    following = np.roll(held, -1, axis=1)
    leaves, enters = held & ~following, ~held & following
    single = leaves.sum(axis=1) == 1
    begin = [crossing[single, np.argmax(leaves[single], axis=1)]]
    end = [crossing[single, np.argmax(enters[single], axis=1)]]
    saddle = np.flatnonzero(~single)
    if len(saddle):   # joined across the cell or two corners apart: the image at the centre decides
        lower = position[corner[saddle, 0]]
        joined = value[corner[saddle, 0]] + _change(edges, blur, lower, lower + 0.5 * cell) > 0.0
        first = np.argmax(leaves[saddle], axis=1)
        for side_index in (first, (first + 2) % 4):
            begin.append(crossing[saddle, side_index])
            end.append(crossing[saddle, (side_index + np.where(joined, 1, 3)) % 4])
    begin, end = np.concatenate(begin), np.concatenate(end)
    names = np.unique(begin)
    if len(names) != len(begin) or not np.array_equal(names, np.unique(end)):
        raise RuntimeError('blurred mask: the outline does not close')
    successor = np.empty(len(names), dtype=np.int64)
    successor[np.searchsorted(names, begin)] = np.searchsorted(names, end)

    lower = names // 2
    upper = np.searchsorted(keys, keys[lower] + np.where(names % 2, 1, node_rows))
    points = _crossings(edges, blur, position[lower], position[upper], value[lower], value[upper])
    order, starts, seen, chain = [], [], np.zeros(len(names), dtype=bool), successor.tolist()
    for first in range(len(names)):
        if seen[first]:
            continue
        starts.append(len(order))
        item = first
        while not seen[item]:
            seen[item] = True
            order.append(item)
            item = chain[item]
    return points[order], np.array(starts, dtype=np.int64)


def _crossings(edges, blur, first, second, value_first, value_second):
    """Where the curve cuts the sides first -> second of the cells (values: the excess over the threshold there)."""
    path = second - first
    low, high = np.zeros(len(first)), np.ones(len(first))
    rising = value_second > value_first
    share = np.clip(value_first / np.where(value_first == value_second, 1.0, value_first - value_second), 0.0, 1.0)
    active = np.arange(len(first))
    for _ in range(60):
        at = first[active] + share[active, None] * path[active]
        value = value_first[active] + _change(edges, blur, first[active], at)
        slope = np.einsum('pc,pc->p', _gradient(edges, blur, at), path[active])
        above = (value > 0.0) == rising[active]
        high[active] = np.where(above, share[active], high[active])
        low[active] = np.where(above, low[active], share[active])
        with np.errstate(divide='ignore', invalid='ignore'):
            moved = share[active] - value / slope
        good = np.isfinite(moved) & (moved >= low[active]) & (moved <= high[active])
        moved = np.where(good, moved, 0.5 * (low[active] + high[active]))
        step = np.abs(moved - share[active])
        share[active] = moved
        active = active[step > _SETTLED]
        if not len(active):
            break
    return first + share[:, None] * path


def _refined(edges, blur, points, starts, tolerance):
    """points and starts with points of the curve added until every chord keeps to it within the tolerance."""
    ring = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(points))))
    open_chord = np.ones(len(points), dtype=bool)
    for _ in range(12):
        count = np.bincount(ring)
        starts = np.cumsum(count) - count
        following = np.arange(len(points)) + 1
        following[starts + count - 1] = starts
        chords = np.flatnonzero(open_chord)
        if not len(chords):
            break
        start, chord = points[chords], points[following[chords]] - points[chords]
        middle = start + 0.5 * chord
        length = np.hypot(chord[:, 0], chord[:, 1])
        on_curve = _settled(edges, blur, middle, _change(edges, blur, start, middle), 0.25 * blur)
        far = np.hypot(*(on_curve - middle).T)
        split = (far > tolerance) & (far < length)
        open_chord[:] = False
        open_chord[chords[split]] = True
        order = np.argsort(np.concatenate([np.arange(len(points)), chords[split] + 0.5]), kind='stable')
        points = np.concatenate([points, on_curve[split]])[order]
        ring = np.concatenate([ring, ring[chords[split]]])[order]
        open_chord = np.concatenate([open_chord, np.ones(np.count_nonzero(split), dtype=bool)])[order]
    return points, starts


def simplified_ring(ring, tolerance) -> np.ndarray:
    """The ring without the vertices that lie within tolerance of the straight line through the ones kept
    (Douglas-Peucker from its two outermost vertices)."""
    ring = np.asarray(ring, dtype=np.float64)
    if len(ring) < 4:
        return ring
    away = np.sum((ring - ring.mean(axis=0)) ** 2, axis=1)
    ring = np.roll(ring, -int(np.argmax(away)), axis=0)
    opposite = int(np.argmax(np.sum((ring - ring[0]) ** 2, axis=1)))
    closed = np.concatenate([ring, ring[:1]])
    kept = np.zeros(len(closed), dtype=bool)
    kept[[0, opposite]] = True
    stack = [(0, opposite), (opposite, len(ring))]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        chord, offset = closed[last] - closed[first], closed[first + 1:last] - closed[first]
        length = float(np.hypot(*chord))
        if length > 0.0:   # to the chord itself, not its line: a detour beyond its ends counts
            along = np.clip(offset @ chord / length ** 2, 0.0, 1.0)
            offset = offset - along[:, None] * chord
        distance = np.hypot(offset[:, 0], offset[:, 1])
        worst = int(np.argmax(distance))
        if distance[worst] > tolerance:
            middle = first + 1 + worst
            kept[middle] = True
            stack += [(first, middle), (middle, last)]
    return ring[kept[:-1]]


def _straightened(edges, blur, threshold, rings, tolerance):
    """The rings with each long side that follows an edge put on the line parallel to it through the curve beside its
    middle: a straight part of the mask stays straight, and exactly along an axis when it was."""
    from scipy.special import ndtri

    if not rings:
        return rings
    outline = _Edges(rings)
    following = np.empty(len(outline.a), dtype=np.int64)
    following[outline.previous] = np.arange(len(outline.a))
    long_sides = np.flatnonzero(outline.length > _STRAIGHT * blur)
    result, starts = outline.a.copy(), np.cumsum([len(ring) for ring in rings])[:-1]
    if not len(long_sides):
        return rings
    middle = 0.5 * (outline.a + outline.b)[long_sides]
    for _ in range(2):   # the gradient is cut short: the image itself settles the rest
        middle = _settled(edges, blur, middle, _image(edges, blur, middle) - threshold, 0.25 * blur)
    isolated = -blur * float(ndtri(threshold))   # outward offset of a lone straight edge
    for side, point in zip(long_sides, middle):
        direction = outline.tangent[side]
        beside = np.flatnonzero(edges.near(point, point, _REACH * blur + abs(isolated)))
        tangent, start = edges.tangent[beside], edges.a[beside]
        slant = np.abs(direction[0] * tangent[:, 1] - direction[1] * tangent[:, 0]) * outline.length[side]
        along = np.einsum('ec,ec->e', point - start, tangent)
        away = np.einsum('ec,ec->e', point - start, edges.normal[beside])
        fits = np.flatnonzero((slant <= 1.5 * tolerance) & (tangent @ direction > 0.0) & (along > 0.0)
                              & (along < edges.length[beside]))
        if not len(fits):
            continue
        choice = fits[np.argmin(np.abs(away[fits] - isolated))]
        edge, offset = beside[choice], away[choice]
        if abs(offset - isolated) < 0.1 * tolerance:   # corners and neighbours a few blur lengths off
            offset = isolated
        ends = result[[side, following[side]]] - edges.a[edge]
        if np.all(np.abs(ends @ edges.normal[edge] - offset) <= 0.75 * tolerance):
            along = (ends @ edges.tangent[edge])[:, None] * edges.tangent[edge]
            result[[side, following[side]]] = edges.a[edge] + along + offset * edges.normal[edge]
    return np.split(result, starts)
