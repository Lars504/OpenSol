"""Exact polygon booleans by a scanline trapezoid decomposition (host numpy, no package imports): union, intersection
and difference of even-odd ring sets as Trapezoids, their boundary loops (outer counter-clockwise, holes clockwise),
keyholed hole-free polygons, watertight extrusions into triangles and ear clipping of simple rings.

Slab lines are every edge end height plus every height where two edges cross, so inside one slab the edges keep their
x order and the region is a row of trapezoids. x positions on a slab line are snapped (`_SNAP`, relative to the largest
coordinate), so the trapezoids above and below a line share their corner coordinates exactly: loops are stitched and
triangles matched on exact float equality."""
from dataclasses import dataclass

import numpy as np

_SNAP = 1e-12        # relative to the largest coordinate: x values on one slab line this close are one point
_CROSSING = 1e-12    # relative: an edge pair whose x order differs by more than this at both slab lines crosses inside
_MAX_BISECTIONS = 48  # hole_free_polygons: halvings of one polygon before giving up


@dataclass(frozen=True, eq=False)
class Trapezoids:
    """A region as trapezoids between slab lines: trapezoid k spans ys[slab[k]] .. ys[slab[k] + 1], its left / right
    sides from bottom[k] to top[k] lie on source edges sides[k] (ids of one decomposition). Trapezoids of one slab are
    sorted left to right and never touch along a side (touching ones are merged)."""
    ys: np.ndarray       # (m + 1,) float64 slab line heights, increasing
    slab: np.ndarray     # (t,) int64, non-decreasing
    bottom: np.ndarray   # (t, 2) float64 x of the left / right side at the slab's lower line
    top: np.ndarray      # (t, 2) float64 x at the upper line
    sides: np.ndarray    # (t, 2) int64 source edge of the left / right side

    @property
    def empty(self) -> bool:
        return not len(self.slab)

    def area(self) -> float:
        """Exact area of the trapezoids [m^2]."""
        if self.empty:
            return 0.0
        heights = self.ys[self.slab + 1] - self.ys[self.slab]
        widths = (self.bottom[:, 1] - self.bottom[:, 0]) + (self.top[:, 1] - self.top[:, 0])
        return float(0.5 * np.sum(widths * heights))

    def bounds(self) -> tuple:
        """(x_min, y_min, x_max, y_max) of the region; ValueError when empty."""
        if self.empty:
            raise ValueError('bounds of an empty region')
        return (float(min(self.bottom[:, 0].min(), self.top[:, 0].min())), float(self.ys[self.slab[0]]),
                float(max(self.bottom[:, 1].max(), self.top[:, 1].max())), float(self.ys[self.slab[-1] + 1]))


def _empty() -> Trapezoids:
    return Trapezoids(np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros((0, 2)), np.zeros((0, 2)),
                      np.zeros((0, 2), dtype=np.int64))


# ---- rings ----
def as_ring(points) -> np.ndarray:
    """Float64 (n, 2) copy of a ring's points without a closing repeat of the first point and without consecutive
    duplicates (n may end below 3: no area)."""
    ring = np.array(points, dtype=np.float64).reshape(-1, 2)
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) > 1:
        ring = ring[np.any(ring != np.roll(ring, 1, axis=0), axis=1)]
    return ring


def ring_area(ring) -> float:
    """Signed area of a ring (shoelace): positive counter-clockwise."""
    ring = np.asarray(ring, dtype=np.float64)
    if len(ring) < 3:
        return 0.0
    following = np.roll(ring, -1, axis=0)
    return float(0.5 * np.sum(ring[:, 0] * following[:, 1] - following[:, 0] * ring[:, 1]))


def rings_area(rings) -> float:
    """Area of the even-odd region of rings (the signed loop areas of a loops() result summed)."""
    return boolean([rings]).area()


def reflected(rings, axis, position) -> list:
    """Rings mirrored across the line x = position (axis 0) or y = position (axis 1), each reversed so a
    counter-clockwise ring stays counter-clockwise."""
    mirrored = []
    for ring in rings:
        copy = np.array(ring, dtype=np.float64)
        copy[:, axis] = 2.0 * position - copy[:, axis]
        mirrored.append(copy[::-1].copy())
    return mirrored


def box_ring(x0, y0, x1, y1) -> np.ndarray:
    """Counter-clockwise ring of the rectangle [x0, x1] x [y0, y1]."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


# ---- decomposition ----
def boolean(positive, negative=(), mode='any', nonzero=()) -> Trapezoids:
    """Trapezoids of the points inside any ('any') or every ('all') positive operand and inside no negative operand;
    an operand is a list of rings ((n, 2) points, closed implicitly), a point being inside it when inside an odd
    number of them (even-odd), or for the operands indexed in nonzero (positive first, then negative) when the rings
    wind around it a non-zero number of times. Union: boolean(operands); intersection: mode 'all'; difference:
    boolean([a], [b, c, ...])."""
    if mode not in ('any', 'all'):
        raise ValueError(f"boolean mode must be 'any' or 'all', got {mode!r}")
    positive, negative = list(positive), list(negative)
    operands = positive + negative
    winding = np.zeros(len(operands), dtype=bool)
    winding[list(nonzero)] = True
    x_lo, y_lo, x_hi, y_hi, operand, upward = _edges(operands)
    present = np.zeros(len(operands), dtype=bool)
    present[operand] = True
    if not positive or not present[:len(positive)].any() or (mode == 'all' and not present[:len(positive)].all()):
        return _empty()
    scale = max(float(np.abs(x_lo).max()), float(np.abs(x_hi).max()), float(np.abs(y_lo).max()),
                float(np.abs(y_hi).max())) or 1.0
    snap = _SNAP * scale
    ys, crossings = _with_crossings(np.unique(np.concatenate([y_lo, y_hi])), x_lo, y_lo, x_hi, y_hi,
                                    _CROSSING * scale)

    edge, slab = _incidences(ys, y_lo, y_hi)
    exact_bottom = ys[slab] == y_lo[edge]
    exact_top = ys[slab + 1] == y_hi[edge]
    bottom = _x_at(x_lo[edge], y_lo[edge], x_hi[edge], y_hi[edge], ys[slab])
    top = _x_at(x_lo[edge], y_lo[edge], x_hi[edge], y_hi[edge], ys[slab + 1])
    bottom, top, exact_bottom, exact_top = _at_crossings(ys, edge, slab, bottom, top, exact_bottom, exact_top,
                                                         crossings)
    middle = 0.5 * (bottom + top)   # unsnapped: the x order inside the slab
    bottom, top = _snapped(slab, bottom, top, exact_bottom, exact_top, snap)
    order = np.lexsort((middle, slab))
    edge, slab, bottom, top = edge[order], slab[order], bottom[order], top[order]
    owner = operand[edge]
    count = len(edge)

    # each operand's incidences alternate entering / leaving in x order within a slab (even-odd); a nonzero operand
    # is entered / left where its running winding number turns non-zero / zero (other incidences change nothing)
    group_order = np.lexsort((np.arange(count), owner, slab))
    grouped_slab, grouped_owner = slab[group_order], owner[group_order]
    group_first = np.ones(count, dtype=bool)
    group_first[1:] = (grouped_slab[1:] != grouped_slab[:-1]) | (grouped_owner[1:] != grouped_owner[:-1])
    group_start = np.maximum.accumulate(np.where(group_first, np.arange(count), 0))
    rank = np.empty(count, dtype=np.int64)
    rank[group_order] = np.arange(count) - group_start
    sign = np.where(rank % 2 == 0, 1, -1)
    if winding.any():
        turns = np.where(upward[edge[group_order]], 1, -1)
        running = np.cumsum(turns)
        running -= np.where(group_start > 0, running[group_start - 1], 0)   # per group
        before = np.where(group_first, 0, np.roll(running, 1))
        change = np.empty(count, dtype=np.int64)
        change[group_order] = (running != 0).astype(np.int64) - (before != 0).astype(np.int64)
        sign = np.where(winding[owner], change, sign)
    is_positive = owner < len(positive)
    slab_first = np.ones(count, dtype=bool)
    slab_first[1:] = slab[1:] != slab[:-1]
    first_index = np.maximum.accumulate(np.where(slab_first, np.arange(count), 0))
    inside_counts = []
    for deltas in (np.where(is_positive, sign, 0), np.where(is_positive, 0, sign)):
        running = np.cumsum(deltas)
        before = np.where(first_index > 0, running[first_index - 1], 0)
        inside_counts.append(running - before)
    positive_count, negative_count = inside_counts
    inside = ((positive_count > 0) if mode == 'any' else (positive_count == len(positive))) & (negative_count == 0)
    previous = np.zeros(count, dtype=bool)
    previous[1:] = inside[:-1]
    previous[slab_first] = False
    starts = np.nonzero(inside & ~previous)[0]
    ends = np.nonzero(~inside & previous)[0]
    if len(starts) != len(ends) or np.any(slab[starts] != slab[ends]) or np.any(ends <= starts):
        raise RuntimeError('polygon boolean: an operand ring is not closed (odd edge count in a slab)')

    keep = (bottom[starts] != bottom[ends]) | (top[starts] != top[ends])    # zero-width trapezoids dropped
    starts, ends = starts[keep], ends[keep]
    if not len(starts):
        return _empty()
    trap_slab = slab[starts]
    trap_bottom = np.column_stack([bottom[starts], bottom[ends]])
    trap_top = np.column_stack([top[starts], top[ends]])
    trap_sides = np.column_stack([edge[starts], edge[ends]])
    joins = np.zeros(len(trap_slab), dtype=bool)   # a trapezoid touching its left neighbour along a whole side
    joins[1:] = ((trap_slab[1:] == trap_slab[:-1]) & (trap_bottom[1:, 0] == trap_bottom[:-1, 1])
                 & (trap_top[1:, 0] == trap_top[:-1, 1]))
    run_first = np.nonzero(~joins)[0]
    run_last = np.append(run_first[1:] - 1, len(trap_slab) - 1).astype(np.int64)
    return Trapezoids(ys, trap_slab[run_first],
                      np.column_stack([trap_bottom[run_first, 0], trap_bottom[run_last, 1]]),
                      np.column_stack([trap_top[run_first, 0], trap_top[run_last, 1]]),
                      np.column_stack([trap_sides[run_first, 0], trap_sides[run_last, 1]]))


def _edges(operands) -> tuple:
    """(x_lo, y_lo, x_hi, y_hi, operand, upward) arrays of the non-horizontal ring edges of the operands, lower end
    first, upward = the ring runs from the lower to the upper end (horizontal edges never cross a slab interior)."""
    parts = []
    for index, rings in enumerate(operands):
        for ring in rings:
            ring = as_ring(ring)
            if len(ring) < 3:
                continue
            following = np.roll(ring, -1, axis=0)
            slanted = ring[:, 1] != following[:, 1]
            start, end = ring[slanted], following[slanted]
            upward = (start[:, 1] < end[:, 1])[:, None]
            lower, upper = np.where(upward, start, end), np.where(upward, end, start)
            parts.append((lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1], np.full(len(lower), index),
                          upward[:, 0]))
    if not parts:
        empty = np.zeros(0)
        return empty, empty, empty, empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    return tuple(np.concatenate([part[column] for part in parts]) for column in range(6))


def _x_at(x_lo, y_lo, x_hi, y_hi, y):
    """x of the edges at heights y; an edge's own end x exactly at its end heights (shared vertices agree)."""
    x = x_lo + (y - y_lo) * ((x_hi - x_lo) / (y_hi - y_lo))
    return np.where(y == y_lo, x_lo, np.where(y == y_hi, x_hi, x))


def _incidences(ys, y_lo, y_hi) -> tuple:
    """(edge, slab) int arrays of every slab each edge spans (its ends are slab lines)."""
    first = np.searchsorted(ys, y_lo)
    counts = np.searchsorted(ys, y_hi) - first
    total = int(counts.sum())
    edge = np.repeat(np.arange(len(first)), counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    return edge, np.repeat(first, counts) + offsets


def _with_crossings(ys, x_lo, y_lo, x_hi, y_hi, tolerance) -> tuple:
    """(ys plus every height strictly inside a slab where two edges cross (their x order differs at its two lines by
    more than tolerance), crossings (heights, xs, edge_a, edge_b)): a crossing's x is taken on the more upright of
    its two edges and given to both at that line (`_at_crossings`), since x of a nearly horizontal edge at the
    rounded height may miss the other edge's by more than the snap."""
    none = (np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    edge, slab = _incidences(ys, y_lo, y_hi)
    if not len(edge):
        return ys, none
    bottom = _x_at(x_lo[edge], y_lo[edge], x_hi[edge], y_hi[edge], ys[slab])
    top = _x_at(x_lo[edge], y_lo[edge], x_hi[edge], y_hi[edge], ys[slab + 1])
    order = np.lexsort((top, bottom, slab))
    edge, slab, bottom, top = edge[order], slab[order], bottom[order], top[order]
    disordered = (slab[1:] == slab[:-1]) & (top[1:] < top[:-1] - tolerance)
    if not disordered.any():
        return ys, none
    heights_parts, a_parts, b_parts = [], [], []
    for crossing_slab in np.unique(slab[1:][disordered]):
        lo, hi = np.searchsorted(slab, crossing_slab), np.searchsorted(slab, crossing_slab, side='right')
        below, above = bottom[lo:hi], top[lo:hi]
        bottom_gap = below[:, None] - below[None, :]
        top_gap = above[:, None] - above[None, :]
        left, right = np.nonzero(np.triu((bottom_gap < -tolerance) & (top_gap > tolerance), 1))
        y_bottom, y_top = ys[crossing_slab], ys[crossing_slab + 1]
        fraction = bottom_gap[left, right] / (bottom_gap[left, right] - top_gap[left, right])
        heights = y_bottom + (y_top - y_bottom) * fraction
        inner = (heights > y_bottom) & (heights < y_top)
        heights_parts.append(heights[inner])
        a_parts.append(edge[lo:hi][left[inner]])
        b_parts.append(edge[lo:hi][right[inner]])
    heights, edge_a, edge_b = (np.concatenate(parts) for parts in (heights_parts, a_parts, b_parts))
    slant = np.abs((x_hi - x_lo) / (y_hi - y_lo))   # |dx / dy|: the x error per height error
    upright = np.where(slant[edge_a] <= slant[edge_b], edge_a, edge_b)
    xs = _x_at(x_lo[upright], y_lo[upright], x_hi[upright], y_hi[upright], heights)
    return np.unique(np.concatenate([ys, heights])), (heights, xs, edge_a, edge_b)


def _at_crossings(ys, edge, slab, bottom, top, exact_bottom, exact_top, crossings) -> tuple:
    """(bottom, top, exact_bottom, exact_top) with both edges of every crossing at its line set to the crossing's x,
    marked exact (so the snap keeps it)."""
    heights, xs, edge_a, edge_b = crossings
    if not len(heights):
        return bottom, top, exact_bottom, exact_top
    n_lines = len(ys)
    line = np.searchsorted(ys, heights)   # the heights are entries of ys
    keys, first = np.unique(np.concatenate([edge_a, edge_b]) * n_lines + np.tile(line, 2), return_index=True)
    values = np.tile(xs, 2)[first]
    result = []
    for x, exact, lines in ((bottom, exact_bottom, slab), (top, exact_top, slab + 1)):
        query = edge * n_lines + lines
        where = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
        hit = keys[where] == query
        result.append((np.where(hit, values[where], x), exact | hit))
    (bottom, exact_bottom), (top, exact_top) = result
    return bottom, top, exact_bottom, exact_top


def _snapped(slab, bottom, top, exact_bottom, exact_top, tolerance) -> tuple:
    """bottom / top x snapped per slab line: values on one line closer than tolerance (chained) take one value, an
    edge end's exact x when the group holds one, else its smallest."""
    count = len(slab)
    lines = np.concatenate([slab, slab + 1])
    values = np.concatenate([bottom, top])
    exact = np.concatenate([exact_bottom, exact_top])
    order = np.lexsort((values, lines))
    sorted_lines, sorted_values = lines[order], values[order]
    first = np.ones(len(values), dtype=bool)
    first[1:] = (sorted_lines[1:] != sorted_lines[:-1]) | (sorted_values[1:] - sorted_values[:-1] > tolerance)
    starts = np.nonzero(first)[0]
    candidates = np.where(exact[order], np.arange(len(values)), len(values))
    chosen = np.minimum.reduceat(candidates, starts)
    chosen = np.where(chosen < len(values), chosen, starts)
    snapped = np.empty_like(values)
    snapped[order] = sorted_values[chosen][np.cumsum(first) - 1]
    return snapped[:count], snapped[count:]


# ---- boundary ----
def _line_points(trapezoids) -> tuple:
    """(keys, lines, xs) of the unique trapezoid corners sorted by line then x (keys: int64 line * n_x + x rank),
    and the (t, 4) indices of each trapezoid's bottom-left, bottom-right, top-left, top-right corner among them."""
    slab = trapezoids.slab
    corner_lines = np.column_stack([slab, slab, slab + 1, slab + 1])
    corner_xs = np.column_stack([trapezoids.bottom, trapezoids.top])
    distinct_xs, x_rank = np.unique(corner_xs, return_inverse=True)
    keys = corner_lines.astype(np.int64) * len(distinct_xs) + x_rank.reshape(corner_xs.shape)
    unique_keys = np.unique(keys)
    return (unique_keys, unique_keys // len(distinct_xs), distinct_xs[unique_keys % len(distinct_xs)],
            np.searchsorted(unique_keys, keys))


def boundary_segments(trapezoids) -> tuple:
    """(start, end, source) of the region boundary as directed segments with the region on their left: (k, 2) float64
    points and the source edge (-1 for horizontal pieces). Sides span one slab; horizontal pieces run between
    consecutive trapezoid corners of their line (so they also subdivide extrusion walls)."""
    if trapezoids.empty:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    ys, slab = trapezoids.ys, trapezoids.slab
    y_bottom, y_top = ys[slab], ys[slab + 1]
    left_start = np.column_stack([trapezoids.top[:, 0], y_top])       # left sides run down
    left_end = np.column_stack([trapezoids.bottom[:, 0], y_bottom])
    right_start = np.column_stack([trapezoids.bottom[:, 1], y_bottom])  # right sides run up
    right_end = np.column_stack([trapezoids.top[:, 1], y_top])

    _, point_lines, point_xs, corners = _line_points(trapezoids)
    n_points = len(point_lines)
    # coverage of each line by the region below (trapezoid tops) and above (bottoms), from +1 / -1 at the corners
    above_delta = (np.bincount(corners[:, 0], minlength=n_points)
                   - np.bincount(corners[:, 1], minlength=n_points))
    below_delta = (np.bincount(corners[:, 2], minlength=n_points)
                   - np.bincount(corners[:, 3], minlength=n_points))
    below = np.cumsum(below_delta)[:-1] > 0   # piece k: between point k and k + 1 (same line: every line sums to 0)
    above = np.cumsum(above_delta)[:-1] > 0
    same_line = point_lines[1:] == point_lines[:-1]
    piece_y = ys[point_lines[:-1]]
    left_x, right_x = point_xs[:-1], point_xs[1:]
    top_piece = same_line & below & ~above      # region below only: runs -x
    bottom_piece = same_line & above & ~below   # region above only: runs +x
    horizontal_start = np.concatenate([np.column_stack([right_x[top_piece], piece_y[top_piece]]),
                                       np.column_stack([left_x[bottom_piece], piece_y[bottom_piece]])])
    horizontal_end = np.concatenate([np.column_stack([left_x[top_piece], piece_y[top_piece]]),
                                     np.column_stack([right_x[bottom_piece], piece_y[bottom_piece]])])
    start = np.concatenate([left_start, right_start, horizontal_start])
    end = np.concatenate([left_end, right_end, horizontal_end])
    source = np.concatenate([trapezoids.sides[:, 0], trapezoids.sides[:, 1],
                             np.full(len(horizontal_start), -1, dtype=np.int64)])
    return start, end, source


def loops(trapezoids, merge=True) -> list:
    """Closed boundary loops of the region as float64 (n, 2) rings (no closing repeat): outer loops counter-clockwise,
    holes clockwise; regions touching at a point give separate loops. merge: consecutive pieces of one source edge
    (and of one horizontal run) joined, so the input vertices and the crossings are the only vertices left."""
    start, end, source = boundary_segments(trapezoids)
    if not len(start):
        return []
    direction = end - start
    following = _successors(start, end, direction)
    following_list, visited, result = following.tolist(), bytearray(len(start)), []
    for first in range(len(start)):
        if visited[first]:
            continue
        chain, current = [], first
        while not visited[current]:
            visited[current] = 1
            chain.append(current)
            current = following_list[current]
        if current != first:
            raise RuntimeError('polygon boolean: open boundary loop (inconsistent trapezoid corners)')
        chain = np.array(chain)
        if merge:
            chain = _merged_chain(chain, source, direction)
        result.append(start[chain].copy())
    return result


def _successors(start, end, direction) -> np.ndarray:
    """The segment following each boundary segment: the one starting at its end; where several do (regions touching
    at a point), the most left turn, keeping the region on the left. RuntimeError unless every segment has exactly
    one follower and one predecessor (closed loops)."""
    count = len(start)
    points = np.concatenate([start, end]) + 0.0   # +0.0: -0.0 is 0.0
    _, point_ids = np.unique(points[:, 0] + 1j * points[:, 1], return_inverse=True)   # one sort, exact pairs
    point_ids = point_ids.reshape(-1)
    start_id, end_id = point_ids[:count], point_ids[count:]
    order = np.argsort(start_id, kind='stable')
    n_points = int(point_ids.max()) + 1
    outgoing_count = np.bincount(start_id, minlength=n_points)
    offsets = np.concatenate([[0], np.cumsum(outgoing_count)])
    if np.any(outgoing_count[end_id] == 0):
        raise RuntimeError('polygon boolean: open boundary loop (inconsistent trapezoid corners)')
    following = order[offsets[end_id]]
    for index in np.flatnonzero(outgoing_count[end_id] > 1).tolist():   # touching regions (rare)
        candidates = order[offsets[end_id[index]]:offsets[end_id[index] + 1]]
        incoming = direction[index]
        turns = np.arctan2(incoming[0] * direction[candidates, 1] - incoming[1] * direction[candidates, 0],
                           direction[candidates] @ incoming)
        following[index] = candidates[int(np.argmax(turns))]
    if np.any(np.bincount(following, minlength=count) != 1):
        raise RuntimeError('polygon boolean: boundary segments meet ambiguously (no closed loops)')
    return following


def _merged_chain(chain, source, direction) -> np.ndarray:
    """chain without the segments that continue the previous one (same source edge, or a horizontal run in the same
    direction): their start points are not vertices."""
    previous = np.roll(chain, 1)
    same_edge = (source[chain] >= 0) & (source[chain] == source[previous])
    same_run = ((source[chain] < 0) & (source[previous] < 0)
                & (np.sign(direction[chain, 0]) == np.sign(direction[previous, 0])))
    keep = ~(same_edge | same_run)
    return chain[keep] if keep.any() else chain[:1]


# ---- hole-free polygons ----
def keyholed(loop_list) -> list:
    """Hole-free (weakly simple) polygons of loops() output: each hole joined to the smallest outer loop holding it by a
    horizontal bridge from its rightmost vertex to the nearest outer edge on the right, traversed both ways; holes are
    bridged right to left so a bridge only meets earlier ones."""
    outers = [ring for ring in loop_list if ring_area(ring) > 0.0]
    holes = [ring for ring in loop_list if ring_area(ring) < 0.0]
    outer_areas = np.array([ring_area(ring) for ring in outers])
    holes_of = [[] for _ in outers]
    for hole in holes:
        probe = 0.5 * (hole[0] + hole[1])   # an edge midpoint never lies on another loop
        holders = [index for index, ring in enumerate(outers) if _inside(ring, probe)]
        if not holders:
            raise RuntimeError('polygon boolean: a hole lies in no outer loop')
        holes_of[min(holders, key=lambda index: outer_areas[index])].append(hole)
    polygons = []
    for outer, own in zip(outers, holes_of):
        polygon = outer
        for hole in sorted(own, key=lambda ring: -float(ring[:, 0].max())):
            polygon = _bridged(polygon, hole)
        polygons.append(polygon)
    return polygons


def _inside(ring, point) -> bool:
    """Even-odd point-in-ring test."""
    following = np.roll(ring, -1, axis=0)
    straddles = (ring[:, 1] > point[1]) != (following[:, 1] > point[1])
    with np.errstate(divide='ignore', invalid='ignore'):
        crossing_x = ring[:, 0] + (point[1] - ring[:, 1]) * (following[:, 0] - ring[:, 0]) / (following[:, 1] -
                                                                                              ring[:, 1])
    return bool(np.count_nonzero(straddles & (point[0] < crossing_x)) % 2)


def _bridged(polygon, hole) -> np.ndarray:
    """polygon with hole spliced in through a bridge from the hole's rightmost vertex P to the nearest point I of a
    polygon edge on the ray from P towards +x: ..., A, I, P, hole..., P, I, B, ..."""
    vertex = int(np.argmax(hole[:, 0]))
    point_x, point_y = hole[vertex]
    following = np.roll(polygon, -1, axis=0)
    y_a, y_b = polygon[:, 1], following[:, 1]
    spans = (np.minimum(y_a, y_b) <= point_y) & (point_y <= np.maximum(y_a, y_b)) & (y_a != y_b)
    with np.errstate(divide='ignore', invalid='ignore'):
        hit_x = np.where(point_y == y_a, polygon[:, 0], np.where(point_y == y_b, following[:, 0], polygon[:, 0] + (
            point_y - y_a) * (following[:, 0] - polygon[:, 0]) / (y_b - y_a)))
    hits = np.nonzero(spans & (hit_x >= point_x))[0]
    if not len(hits):
        raise RuntimeError('polygon boolean: no outer edge right of a hole (hole outside its loop)')
    edge = int(hits[np.argmin(hit_x[hits])])
    bridge_end = np.array([[hit_x[edge], point_y]])
    hole_from_vertex = np.roll(hole, -vertex, axis=0)
    spliced = np.concatenate([polygon[:edge + 1], bridge_end, hole_from_vertex, hole[vertex:vertex + 1], bridge_end,
                              polygon[edge + 1:]])
    return as_ring(spliced)


def hole_free_polygons(rings, max_points=None, _depth=0) -> list:
    """keyholed polygons of the even-odd region of rings, each of at most max_points vertices (None: no limit): a
    larger one is cut in two halves across its longer side, recursively."""
    polygons = keyholed(loops(boolean([rings])))
    if max_points is None:
        return polygons
    if max_points < 4:
        raise ValueError(f'max_points must be at least 4, got {max_points}')
    result = []
    for polygon in polygons:
        if len(polygon) <= max_points:
            result.append(polygon)
            continue
        if _depth >= _MAX_BISECTIONS:
            raise ValueError(f'a polygon of {len(polygon)} vertices stays above max_points = {max_points} after '
                             f'{_MAX_BISECTIONS} halvings')
        (x0, y0), (x1, y1) = polygon.min(axis=0), polygon.max(axis=0)
        margin = (x1 - x0) + (y1 - y0)
        if x1 - x0 >= y1 - y0:
            cut = 0.5 * (x0 + x1)
            halves = (box_ring(x0 - margin, y0 - margin, cut, y1 + margin),
                      box_ring(cut, y0 - margin, x1 + margin, y1 + margin))
        else:
            cut = 0.5 * (y0 + y1)
            halves = (box_ring(x0 - margin, y0 - margin, x1 + margin, cut),
                      box_ring(x0 - margin, cut, x1 + margin, y1 + margin))
        for half in halves:   # the bridges of a keyholed polygon are horizontal: they never count as edges
            part = loops(boolean([[polygon], [half]], mode='all'))
            result.extend(hole_free_polygons(part, max_points, _depth + 1))
    return result


# ---- triangles ----
def extrusion(trapezoids, z_lo, z_hi) -> np.ndarray:
    """Float64 (t, 3, 3) triangles of the closed surface of the region extruded from z_lo to z_hi, wound
    counter-clockwise seen from outside: caps from the trapezoids (each zipped between all corners on its two lines),
    walls from boundary_segments, so every edge is shared by exactly two triangles."""
    if trapezoids.empty:
        return np.zeros((0, 3, 3))
    if not z_hi > z_lo:
        raise ValueError(f'extrusion needs z_hi > z_lo, got {z_lo} .. {z_hi}')
    ys = trapezoids.ys
    _, point_lines, point_xs, corners = _line_points(trapezoids)
    points = np.column_stack([point_xs, ys[point_lines]])
    cap = _zipped(corners, point_xs)     # (c, 3) point indices, counter-clockwise in the plane
    cap_points = points[cap]             # (c, 3, 2)
    top = np.concatenate([cap_points, np.full(cap_points.shape[:2] + (1,), float(z_hi))], axis=2)
    bottom = np.concatenate([cap_points[:, ::-1], np.full(cap_points.shape[:2] + (1,), float(z_lo))], axis=2)
    start, end, _ = boundary_segments(trapezoids)
    low = np.full((len(start), 1), float(z_lo))
    high = np.full((len(start), 1), float(z_hi))
    start_low, end_low = np.hstack([start, low]), np.hstack([end, low])
    start_high, end_high = np.hstack([start, high]), np.hstack([end, high])
    walls = np.concatenate([np.stack([start_low, end_low, end_high], axis=1),
                            np.stack([start_low, end_high, start_high], axis=1)])
    return np.concatenate([bottom, top, walls])


def _zipped(corners, point_xs) -> np.ndarray:
    """(c, 3) counter-clockwise triangles of every trapezoid between its bottom corner run (indices corners[:, 0] ..
    corners[:, 1], consecutive points of its line) and its top run (corners[:, 2] .. corners[:, 3]): the next point of
    the run whose next x is smaller is taken first."""
    n_bottom = corners[:, 1] - corners[:, 0]   # steps along each run
    n_top = corners[:, 3] - corners[:, 2]
    trapezoid = np.concatenate([np.repeat(np.arange(len(corners)), n_bottom),
                                np.repeat(np.arange(len(corners)), n_top)])
    is_top = np.concatenate([np.zeros(int(n_bottom.sum()), dtype=bool), np.ones(int(n_top.sum()), dtype=bool)])
    step = np.concatenate([_ranges(n_bottom), _ranges(n_top)])   # 0-based step within the run
    run_start = np.where(is_top, corners[trapezoid, 2], corners[trapezoid, 0])
    reached = run_start + step + 1                                # the point a step moves to
    order = np.lexsort((is_top, point_xs[reached], trapezoid))
    trapezoid, is_top, reached = trapezoid[order], is_top[order], reached[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = trapezoid[1:] != trapezoid[:-1]
    first_index = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    tops_before = np.cumsum(is_top) - is_top                      # within the trapezoid: subtract its start
    tops_before = tops_before - (np.cumsum(is_top) - is_top)[first_index]
    bottoms_before = (np.arange(len(order)) - first_index) - tops_before
    current_bottom = corners[trapezoid, 0] + bottoms_before
    current_top = corners[trapezoid, 2] + tops_before
    return np.where(is_top[:, None],
                    np.column_stack([current_bottom, current_top + 1, current_top]),
                    np.column_stack([current_bottom, current_bottom + 1, current_top]))


def _ranges(counts) -> np.ndarray:
    """Concatenated arange(count) for each count."""
    total = int(counts.sum())
    return np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)


def ear_clipped(ring) -> np.ndarray:
    """(n - 2 or fewer, 3) int indices into ring of counter-clockwise triangles covering a simple ring (either
    orientation; consecutive duplicate points skipped); ValueError when no ear is left (a self-crossing ring)."""
    ring = np.asarray(ring, dtype=np.float64)
    indices = [index for index in range(len(ring)) if index == 0 or np.any(ring[index] != ring[index - 1])]
    if len(indices) > 1 and np.array_equal(ring[indices[0]], ring[indices[-1]]):
        indices.pop()
    if ring_area(ring[indices]) < 0.0:
        indices.reverse()
    if _convex(ring[indices]):
        return np.array([(indices[0], indices[k], indices[k + 1]) for k in range(1, len(indices) - 1)],
                        dtype=np.int64).reshape(-1, 3)
    triangles = []
    while len(indices) > 3:
        size = len(indices)
        points = ring[indices]
        before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
        turn = (points[:, 0] - before[:, 0]) * (after[:, 1] - points[:, 1]) - (points[:, 1] - before[:, 1]) * (
            after[:, 0] - points[:, 0])
        reflex = np.nonzero(turn <= 0.0)[0]
        ear = None
        for k in np.nonzero(turn > 0.0)[0]:
            others = reflex[(reflex != (k - 1) % size) & (reflex != (k + 1) % size)]
            if not len(others) or not _in_triangle(points[others], before[k], points[k], after[k]).any():
                ear = int(k)
                break
        if ear is None:
            collinear = np.nonzero(turn == 0.0)[0]
            if not len(collinear):
                raise ValueError('cannot triangulate a self-crossing ring (no ear left)')
            del indices[int(collinear[0])]   # a straight-through vertex: no triangle
            continue
        triangles.append((indices[(ear - 1) % size], indices[ear], indices[(ear + 1) % size]))
        del indices[ear]
    if len(indices) == 3:
        triangles.append(tuple(indices))
    return np.array(triangles, dtype=np.int64).reshape(-1, 3)


def _convex(points) -> bool:
    """True for a counter-clockwise ring turning strictly left at every vertex (a straight-through vertex would make a
    zero-area fan triangle, dropped by writers, leaving its edge unmatched: the ear loop handles those)."""
    before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    turn = (points[:, 0] - before[:, 0]) * (after[:, 1] - points[:, 1]) - (points[:, 1] - before[:, 1]) * (
        after[:, 0] - points[:, 0])
    return bool(np.all(turn > 0.0))


def _in_triangle(points, a, b, c) -> np.ndarray:
    """Points inside or on the counter-clockwise triangle abc (vertices equal to a, b or c excluded)."""
    def side(p, q):
        return (q[0] - p[0]) * (points[:, 1] - p[1]) - (q[1] - p[1]) * (points[:, 0] - p[0])

    inside = (side(a, b) >= 0.0) & (side(b, c) >= 0.0) & (side(c, a) >= 0.0)
    corner = np.all(points == a, axis=1) | np.all(points == b, axis=1) | np.all(points == c, axis=1)
    return inside & ~corner
