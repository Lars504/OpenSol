"""Exact widths, gaps and distances of plane regions given as boundary loops (host numpy, scipy inside a function):
where a region, or the space around it, is narrower than a length (`facing_spots`), where two regions come closer to
each other than a length or one lies less deep than that in the other (`region_spots`), and corners sharper than an
angle (`corner_spots`). Used by the design-rule check model.layout_rules. The rings are those of
polygon_booleans.loops (overlaps united, outer loops counter-clockwise, holes clockwise): the region lies on their left.
"""
# Narrow places. The boundary has a normal into the measured side (the region, or the space around it: the same rings
# run backwards) at every point of an edge, and at a corner every direction between the normals of its two edges, as if
# the corner were rounded by nothing. A chord p q through that side counts when it leaves p along a normal and arrives
# at q within FACING of a normal there; its length is the width or gap at that place. So parallel walls give their
# distance, two corners the straight distance between them, a corner before a wall the distance to it, and the chords
# of a circle drawn with n edges are its diameter times cos(pi / n) or more. FACING is the largest angle between two
# walls that core.length_scale takes as facing: 2 asin(0.4) = 47.2 deg. Along a bend, on a rounded or square corner and
# at any corner of more than 47.2 deg the normals never oppose each other, so nothing is found there however short the
# edges are; a sharper corner narrows to nothing at its tip, distance 0. A tip cut off by one edge between two facing
# walls is as wide as that edge.
#
# The shortest such chord is found, not sampled: moving a chord sideways along its two walls, or turning it in a corner,
# changes its length monotonically until an end reaches a corner, it stands square on the other wall, or it touches a
# corner in between. `_wall_chords` (corner to wall square on the wall; square on a wall at its end), `_corner_chords`
# and `_touching_rays` (chords past a corner they touch) list exactly these; a chord that an outline crosses is dropped.
#
# Cost: edges are sorted into square bins (`_box_pairs`), so only pairs within the asked length are looked at; edges
# much longer than the bins are cut and paired in a grid of their own. Points are complex numbers x + i y:
# conj(a) b holds the dot product of a and b (real) and their cross product (imaginary).
from dataclasses import dataclass

import numpy as np

from .polygon_booleans import ring_area

_FACING = 0.68            # cos of the largest angle between facing walls: 1 - 2 0.4^2 (core.length_scale)
_ANGLE = 1e-9             # [rad] round-off of directions
_SMOOTH = 0.98            # cos of the turn (11.5 deg) up to which a corner counts as part of a curve
_UNRELATED = 0.4          # two such corners whose normals have a larger product cannot share a chord
_BLOCK = 2 ** 20          # edge pairs looked at together: bounds the memory
_PIECES = 10 ** 6         # long edges are cut into at most about this many pieces


@dataclass(frozen=True)
class Spot:
    """One place: the shortest distance [m] there (corner_spots: the angle [rad]), the two points ((x, y), (x, y)) [m]
    it is measured between, the box (x_lo, y_lo, x_hi, y_hi) [m] around everything too close there and the indices of
    the two rings (region_spots: those of the second region follow those of the first; -1: a ring lies wholly on the
    wrong side of the other region)."""
    distance: float
    points: tuple
    box: tuple
    rings: tuple


# ---- public functions ----
def facing_spots(rings, reach, round_off, inside=True, max_pieces=None) -> list:
    """Spots, shortest first, where the region of rings (inside) or the space around it (not inside) is narrower than
    reach [m] (module header); neighbouring places are one spot. Outlines that touch in a point have distance 0 on
    both sides. round_off [m]: points closer than this are one. max_pieces: cuts of long edges (speed only)."""
    outline = _Outline(rings, reach, round_off, inside, max_pieces)
    found, rays = [outline.sharp_tips(), outline.cut_tips(reach)], []
    for a, b in outline.near_pairs(reach):
        related = ~(outline.smooth[a] & outline.smooth[b]) | (_dot(outline.normal[a], outline.normal[b]) < _UNRELATED)
        a, b = a[related], b[related]
        for corner, wall in ((a, b), (b, a)):
            _wall_chords(outline, corner, wall, reach, found, rays)
        _corner_chords(outline, a, b, reach, found, rays)
    if rays:
        found += _touching_rays(outline, reach, *map(np.concatenate, zip(*rays)))
    records = _joined(found)
    return _spots(outline, _where(outline.clear(records[3], records[4]), *records))


def region_spots(first, second, reach, round_off, inside=False, max_pieces=None) -> list:
    """Spots, shortest first, where the region of the rings first comes closer than reach [m] to the region second
    (straight distance between the nearest points, corners included; 0 where they touch or overlap), or, with inside,
    where a point of first lies less than reach deep in second (0 where first is not covered)."""
    outline = _Outline([*first, *second], reach, round_off, True, max_pieces)
    split = len(first)
    of_second = outline.loop >= split
    found = []
    for a, b in outline.near_pairs(reach):
        mixed = of_second[a] != of_second[b]
        a, b = a[mixed], b[mixed]
        for corner, wall in ((a, b), (b, a)):   # an edge's end is the start of the next one
            point, origin, tangent = outline.start[corner], outline.start[wall], outline.tangent[wall]
            along = np.clip(_dot(tangent, point - origin), 0.0, outline.length[wall])
            foot = origin + tangent * along
            distance = np.abs(point - foot)
            found.append(_where(distance < reach, corner, wall, distance, point, foot))
        start_b, end_b = (_cross(outline.tangent[a], points[b] - outline.start[a])
                          for points in (outline.start, outline.end))
        start_a, end_a = (_cross(outline.tangent[b], points[a] - outline.start[b])
                          for points in (outline.start, outline.end))
        cross = (start_a * end_a < 0.0) & (start_b * end_b < 0.0)
        a, b, share = a[cross], b[cross], start_b[cross] / (start_b[cross] - end_b[cross])
        point = outline.start[b] + share * (outline.end[b] - outline.start[b])
        found.append((a, b, np.zeros(len(a)), point, point))
    records = _joined(found)
    spots = _spots(outline, records)

    # rings that meet no edge of the other region lie wholly inside or outside it
    meets = np.zeros(split + len(second), dtype=bool)
    contact = records[2] <= round_off
    meets[outline.loop[records[0][contact]]] = True
    meets[outline.loop[records[1][contact]]] = True
    loops, item = np.unique(outline.loop, return_index=True)
    for own_second in (False, True):
        chosen = ((loops >= split) == own_second) & ~meets[loops]
        points, other = outline.start[item[chosen]], of_second != own_second
        contained = _contained(points, outline.start[other], outline.end[other])
        wrong = ~contained if inside and not own_second else contained
        for loop, point in zip(loops[chosen][wrong].tolist(), points[wrong]):
            ring = outline.start[outline.loop == loop]
            place = (float(point.real), float(point.imag))
            spots.append(Spot(0.0, (place, place), _box(ring), (loop, -1)))
    return sorted(spots, key=_by_distance)


def corner_spots(rings, smallest, round_off) -> list:
    """Spots of the corners sharper than smallest [rad], sharpest first: between the two edges through the region, or
    through the space around it at a corner that points inward; distance = the angle [rad]."""
    outline = _Outline(rings, np.inf, round_off)
    angle = np.pi - np.abs(np.angle(outline.bend))
    spots = []
    for item in np.flatnonzero(angle < smallest).tolist():
        point = outline.start[item]
        place, loop = (float(point.real), float(point.imag)), int(outline.loop[item])
        spots.append(Spot(float(angle[item]), (place, place), (*place, *place), (loop, loop)))
    return sorted(spots, key=_by_distance)


# ---- outlines ----
class _Outline:
    """The rings as one list of edges, item k running from start[k] to end[k] = start[following[k]] with the measured
    side on its left; corner k is the start of item k, between item previous[k] and item k."""

    def __init__(self, rings, reach, round_off, inside=True, max_pieces=None):
        self.round_off = float(round_off)
        corners = [_corners(ring, self.round_off) for ring in rings]
        sizes = np.array([len(points) for points in corners], dtype=np.int64)
        n = int(sizes.sum())
        if not n:
            raise ValueError('the outlines enclose no area above round-off: nothing to measure')
        points = np.concatenate([ring if inside else ring[::-1] for ring in corners])
        stop = np.cumsum(sizes)[sizes > 0]
        following = np.arange(1, n + 1)
        following[stop - 1] = stop - sizes[sizes > 0]
        step = points[following] - points
        length = np.abs(step)
        # bins: `fine` for the edges up to twice as long, `coarse` for the pieces of longer ones
        self.fine = max(float(reach), float(np.median(length)))
        self.coarse = max(2.0 * self.fine, float(length.sum()) / (max_pieces or max(4 * n, _PIECES)))
        counts = np.maximum(np.ceil(length / self.coarse), 1.0).astype(np.int64)
        edge, piece = np.repeat(np.arange(n), counts), _ramp(counts)
        first = np.cumsum(counts) - counts
        n_items = len(edge)
        self.start = points[edge] + step[edge] * (piece / counts[edge])
        self.following = np.where(piece == counts[edge] - 1, first[following[edge]], np.arange(1, n_items + 1))
        self.previous = np.empty(n_items, dtype=np.int64)
        self.previous[self.following] = np.arange(n_items)
        self.end = self.start[self.following]
        self.loop = np.repeat(np.arange(len(sizes)), sizes)[edge]
        self.length = np.abs(self.end - self.start)
        self.tangent = (step / length)[edge]
        self.normal = 1j * self.tangent               # into the measured side
        self.before = self.normal[self.previous]      # the normal on the other side of corner k
        self.bend = np.conj(self.before) * self.normal
        self.side = np.where(self.bend.imag >= 0.0, 1.0, -1.0)   # 1: the measured side has less than 180 deg here
        self.smooth = self.bend.real > _SMOOTH
        # the normals of the edges point into the measured side at corner k (not at a corner of less than 90 deg)
        self.upright = (self.side < 0.0) | (self.bend.real >= -_ANGLE)
        self.long = self.length > (2.0 + 1e-9) * self.fine

    def directions(self, corner, direction) -> tuple:
        """(normal, facing): the unit direction points along a normal of the corner / within FACING of one."""
        before, after = np.conj(self.before[corner]) * direction, np.conj(direction) * self.normal[corner]
        side = self.side[corner]
        normal = ((side * before.imag >= -_ANGLE) & (side * after.imag >= -_ANGLE)
                  & (before.real + after.real >= -_ANGLE))
        into = (side < 0.0) | ((before.real >= -_ANGLE) & (after.real >= -_ANGLE))
        return normal & into, (normal | (before.real >= _FACING) | (after.real >= _FACING)) & into

    def sharp_tips(self) -> tuple:
        """Records of the corners between two facing walls: distance 0 at the tip."""
        tip = np.flatnonzero((self.side > 0.0) & (self.bend.real <= -_FACING))
        return self.previous[tip], tip, np.zeros(len(tip)), self.start[tip], self.start[tip]

    def cut_tips(self, reach) -> tuple:
        """Records of the edges shorter than reach that end two facing walls which do not come closer beyond them."""
        item = np.flatnonzero((self.length < reach) & (self.side > 0.0) & (self.side[self.following] > 0.0))
        before, after = self.previous[item], self.following[item]
        turn = np.conj(self.normal[before]) * self.normal[after]
        cut = (turn.real <= -_FACING) & (turn.imag >= -_ANGLE) & (before != after)
        item = item[cut]
        return before[cut], after[cut], self.length[item], self.start[item], self.end[item]

    def near_pairs(self, reach):
        """Blocks (a, b) of the item pairs closer than reach in x and in y, each pair once."""
        boxes = _boxes(self.start, self.end, 0.5 * reach)
        short = np.flatnonzero(~self.long)
        for a, b in _box_pairs([values[short] for values in boxes], self.fine, np.ones(len(short), dtype=bool)):
            yield short[a], short[b]
        if self.long.any():
            yield from _box_pairs(boxes, self.coarse, self.long)

    def crossings(self, p, q):
        """Blocks (chord, item, distance from p, strict, loose) of the items that cross the chords p q (their ends
        included). A corner on the chord counts as beside it on one side in strict, on the other in loose: a chord
        passes through an outline where both say so, and only touches a corner where one does."""
        chords, items = _boxes(p, q, self.round_off), _boxes(self.start, self.end, 0.0)
        for chosen, bins in ((np.flatnonzero(~self.long), self.fine), (np.flatnonzero(self.long), self.coarse)):
            if not len(chosen):
                continue
            boxes = [np.concatenate([own, other[chosen]]) for own, other in zip(chords, items)]
            leads = np.arange(len(p) + len(chosen)) < len(p)
            for chord, item in _box_pairs(boxes, bins, leads, among=False):
                item = chosen[item - len(p)]
                direction = q[chord] - p[chord]
                direction = direction / np.abs(direction)
                start = np.conj(direction) * (self.start[item] - p[chord])
                end = np.conj(direction) * (self.end[item] - p[chord])
                strict = (start.imag > self.round_off) != (end.imag > self.round_off)
                loose = (start.imag > -self.round_off) != (end.imag > -self.round_off)
                hit = strict | loose
                chord, item, start, end, strict, loose = (values[hit] for values in (chord, item, start, end, strict,
                                                                                     loose))
                share = np.clip(start.imag / (start.imag - end.imag), 0.0, 1.0)
                yield chord, item, start.real + share * (end.real - start.real), strict, loose

    def clear(self, p, q) -> np.ndarray:
        """bool per chord p q: no outline passes through it between its ends."""
        span = np.abs(q - p)
        chords = np.flatnonzero(span > 2.0 * self.round_off)
        passed = np.zeros((2, len(p)), dtype=bool)
        if len(chords):
            for chord, _, position, strict, loose in self.crossings(p[chords], q[chords]):
                chord = chords[chord]
                between = (position > self.round_off) & (position < span[chord] - self.round_off)
                passed[0, chord[between & strict]] = True
                passed[1, chord[between & loose]] = True
        return ~(passed[0] & passed[1])


def _corners(ring, round_off) -> np.ndarray:
    """Complex corner points of a ring: without repeated points and points on a straight edge; empty for a ring
    thinner than round_off."""
    ring = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
    points = ring[:, 0] + 1j * ring[:, 1]
    points = points[np.abs(points - np.roll(points, 1)) > round_off]
    if len(points) >= 3:
        behind, ahead = points - np.roll(points, 1), np.roll(points, -1) - points
        bend = np.conj(behind) * ahead
        points = points[(np.abs(bend.imag) > _ANGLE * np.abs(bend)) | (bend.real < 0.0)]
    if len(points) < 3:
        return np.zeros(0, dtype=np.complex128)
    perimeter = float(np.abs(points - np.roll(points, 1)).sum())
    thin = abs(ring_area(ring - ring[0])) <= round_off * perimeter
    return np.zeros(0, dtype=np.complex128) if thin else points


# ---- chords: records are (item a, item b, distance, point p, point q) arrays ----
def _wall_chords(outline, corner, wall, reach, found, rays):
    """Appends the records of the chords from corner points that stand square on a wall or leave the corner along the
    normal of one of its edges, and the rays (origin item, point, direction) square on a wall that touch the corner."""
    apart = (wall != corner) & (wall != outline.previous[corner])
    corner, wall = corner[apart], wall[apart]
    offset = np.conj(outline.tangent[wall]) * (outline.start[corner] - outline.start[wall])
    near = (offset.imag >= -outline.round_off) & (offset.imag < reach)   # the height over the wall
    corner, wall, along, height = corner[near], wall[near], offset.real[near], offset.imag[near]
    point, normal, length = outline.start[corner], outline.normal[wall], outline.length[wall]
    touching = height <= outline.round_off
    over = (along >= -outline.round_off) & (along <= length + outline.round_off)
    facing = outline.directions(corner, -normal)[1]
    foot = point - normal * height
    found.append(_where(over & (touching | facing), corner, wall, np.maximum(height, 0.0), point, foot))
    for direction in (outline.normal[corner], outline.before[corner]):
        slope = -_dot(direction, normal)
        ahead = ~touching & outline.upright[corner] & (slope >= _FACING)
        distance = height / np.maximum(slope, _FACING)
        landing = along + distance * _dot(direction, outline.tangent[wall])
        ahead &= (distance < reach) & (landing >= -outline.round_off) & (landing <= length + outline.round_off)
        found.append(_where(ahead, corner, wall, distance, point, point + direction * distance))
    past = over & ~touching & ~facing & _touches(outline, corner, normal)
    rays.append(_where(past, wall, foot, normal))


def _corner_chords(outline, a, b, reach, found, rays):
    """Appends the records of the chords between corners a and b, and the rays from one that touch the other."""
    span = outline.start[b] - outline.start[a]
    distance = np.abs(span)
    near = distance < reach
    a, b, span, distance = a[near], b[near], span[near], distance[near]
    touching = distance <= outline.round_off
    direction = np.where(touching, 1.0, span / np.where(touching, 1.0, distance))
    normal_a, facing_a = outline.directions(a, direction)
    normal_b, facing_b = outline.directions(b, -direction)
    found.append(_where(touching | (normal_a & facing_b) | (normal_b & facing_a), a, b, distance, outline.start[a],
                        outline.start[b]))
    for origin, other, along, leaves, arrives in ((a, b, direction, normal_a, facing_b),
                                                  (b, a, -direction, normal_b, facing_a)):
        past = ~touching & leaves & ~arrives & _touches(outline, other, along)
        rays.append(_where(past, origin, outline.start[origin], along))


def _touches(outline, corner, direction) -> np.ndarray:
    """True where a line of the direction can run past the corner through the measured side, both edges on one side."""
    out, back = outline.tangent[corner], -outline.tangent[outline.previous[corner]]
    return (outline.side[corner] < 0.0) & (_cross(direction, out) * _cross(direction, back) >= 0.0)


def _touching_rays(outline, reach, item, point, direction) -> list:
    """Records of the walls that the rays from point along direction meet within reach, facing them."""
    found = []
    if len(item):
        for ray, wall, position, _, _ in outline.crossings(point, point + direction * reach):
            facing = ((position > outline.round_off) & (position < reach)
                      & (-_dot(direction[ray], outline.normal[wall]) >= _FACING))
            ray, wall, position = ray[facing], wall[facing], position[facing]
            found.append((item[ray], wall, position, point[ray], point[ray] + direction[ray] * position))
    return found


def _dot(a, b):
    return a.real * b.real + a.imag * b.imag


def _cross(a, b):
    return a.real * b.imag - a.imag * b.real


def _where(chosen, *columns) -> tuple:
    return tuple(column[chosen] for column in columns)


def _joined(parts) -> tuple:
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.complex128),
             np.zeros(0, dtype=np.complex128))
    return tuple(np.concatenate(columns) for columns in zip(empty, *parts))


# ---- places ----
def _spots(outline, records) -> list:
    """Spots of the records, shortest first: item pairs that are neighbours on both outlines belong to one place."""
    a, b, distance, p, q = records
    if not len(a):
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n_items = len(outline.start)
    pairs, pair = np.unique(np.minimum(a, b) * n_items + np.maximum(a, b), return_inverse=True)
    low, high = pairs // n_items, pairs % n_items
    after, before = outline.following, outline.previous
    rows, columns = [], []
    for first, second in ((after[low], high), (low, after[high]), (after[low], after[high]),
                          (after[low], before[high])):
        wanted = np.minimum(first, second) * n_items + np.maximum(first, second)
        at = np.minimum(np.searchsorted(pairs, wanted), len(pairs) - 1)
        present = np.flatnonzero(pairs[at] == wanted)
        rows.append(present)
        columns.append(at[present])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    links = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(pairs), len(pairs)))
    place = connected_components(links, directed=False)[1][pair.reshape(-1)]
    order = np.lexsort((p.imag, p.real, distance, place))
    first = np.flatnonzero(np.r_[True, np.diff(place[order]) != 0])
    x_lo, x_hi, y_lo, y_hi = (values[order] for values in _boxes(p, q, 0.0))
    box = np.column_stack([np.minimum.reduceat(x_lo, first), np.minimum.reduceat(y_lo, first),
                           np.maximum.reduceat(x_hi, first), np.maximum.reduceat(y_hi, first)]).tolist()
    best = order[first]
    spots = [Spot(float(distance[k]), ((float(p[k].real), float(p[k].imag)), (float(q[k].real), float(q[k].imag))),
                  tuple(extent), (int(outline.loop[a[k]]), int(outline.loop[b[k]])))
             for k, extent in zip(best.tolist(), box)]
    return sorted(spots, key=_by_distance)


def _by_distance(spot):
    return spot.distance, spot.points


def _box(points) -> tuple:
    return (float(points.real.min()), float(points.imag.min()), float(points.real.max()), float(points.imag.max()))


# ---- searching ----
def _boxes(start, end, margin) -> list:
    """[x_lo, x_hi, y_lo, y_hi] arrays of the boxes around the segments, margin wider on every side."""
    return [np.minimum(start.real, end.real) - margin, np.maximum(start.real, end.real) + margin,
            np.minimum(start.imag, end.imag) - margin, np.maximum(start.imag, end.imag) + margin]


def _box_pairs(boxes, bins, leads, among=True):
    """Blocks (a, b) of the pairs of overlapping boxes, a one of leads (bool per box), b another box (among: also a
    lead) or one that is no lead, each pair once: every box is entered in the square bins [m] it covers, and a pair
    counts in the bin that holds the lower left corner of its overlap."""
    if not leads.any():
        return
    x_lo, x_hi, y_lo, y_hi = boxes
    x_origin, y_origin = x_lo.min(), y_lo.min()
    column, row = (np.floor((values - origin) / bins).astype(np.int64)
                   for values, origin in ((x_lo, x_origin), (y_lo, y_origin)))
    n_columns, n_rows = (np.floor((values - origin) / bins).astype(np.int64) - first + 1
                         for values, origin, first in ((x_hi, x_origin, column), (y_hi, y_origin, row)))
    entries = n_columns * n_rows
    box = np.repeat(np.arange(len(entries)), entries)
    place = _ramp(entries)
    height = int((row + n_rows).max())
    key = (column[box] + place // n_rows[box]) * height + row[box] + place % n_rows[box]
    order = np.argsort(2 * key + ~leads[box])   # by bin, the leads first
    box, key = box[order], key[order]
    is_lead = leads[box]
    n_entries = len(box)
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sizes = np.diff(np.r_[first, n_entries])
    begin = np.arange(1, n_entries + 1) if among else np.repeat(first + np.add.reduceat(is_lead.astype(np.int64),
                                                                                         first), sizes)
    partners = np.where(is_lead, np.repeat(first + sizes, sizes) - begin, 0)
    for lo, hi in _blocks(partners):
        entry = np.repeat(np.arange(lo, hi), partners[lo:hi])
        a, b = box[entry], box[begin[entry] + _ramp(partners[lo:hi])]
        same = ((x_lo[a] <= x_hi[b]) & (x_lo[b] <= x_hi[a]) & (y_lo[a] <= y_hi[b]) & (y_lo[b] <= y_hi[a])
                & (np.maximum(column[a], column[b]) * height + np.maximum(row[a], row[b]) == key[entry]))
        if same.any():
            yield a[same], b[same]


def _contained(points, start, end) -> np.ndarray:
    """bool per complex point: inside the even-odd region of the edges start -> end (a point on one: either)."""
    order = np.argsort(points.imag)
    x, y = points.real[order], points.imag[order]
    first = np.searchsorted(y, np.minimum(start.imag, end.imag), side='left')
    counts = np.searchsorted(y, np.maximum(start.imag, end.imag), side='left') - first
    crossed = np.zeros(len(points), dtype=np.int64)
    for lo, hi in _blocks(counts):
        edge = np.repeat(np.arange(lo, hi), counts[lo:hi])
        point = first[edge] + _ramp(counts[lo:hi])
        a, b = start[edge], end[edge]
        right = x[point] < a.real + (y[point] - a.imag) * (b.real - a.real) / (b.imag - a.imag)
        crossed += np.bincount(point[right], minlength=len(points))
    inside = np.empty(len(points), dtype=bool)
    inside[order] = crossed % 2 == 1
    return inside


def _ramp(counts) -> np.ndarray:
    """0 .. count - 1 for every count, one after the other."""
    stop = np.cumsum(counts)
    return np.arange(int(stop[-1]) if len(stop) else 0) - np.repeat(stop - counts, counts)


def _blocks(counts):
    """(lo, hi) slices of counts whose sums stay near _BLOCK (one entry may be larger)."""
    total = np.cumsum(counts)
    lo = 0
    while lo < len(counts):
        done = int(total[lo - 1]) if lo else 0
        hi = max(int(np.searchsorted(total, done + _BLOCK, side='right')), lo + 1)
        if int(total[hi - 1]) > done:
            yield lo, hi
        lo = hi
