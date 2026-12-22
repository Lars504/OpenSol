"""Exact lateral offsets of plane regions given as loops (host numpy): every edge moved by one distance with mitred
corners, as model.geometry offsets the section of a tapered prism, but for whole regions: shapes that meet merge,
details that close vanish. Used for the wall tilt and width bias of imported layout layers."""
import numpy as np

from .geometry import _check_polygon_taper, _inward_mitres
from .polygon_booleans import boolean, loops, ring_area, rings_area

_SHORT = 1e-9   # relative to the region's extent: edges shorter than this are round-off, not detail


def tidied_rings(rings) -> list:
    """The rings without vertices closer than _SHORT of the region's extent to the one before, and without rings
    thinner than that (round-off slivers of booleans)."""
    rings = [np.asarray(ring, dtype=np.float64) for ring in rings]
    if not rings:
        return []
    short = _short_length(rings)
    result = []
    for ring in rings:
        steps = _edge_lengths(np.roll(ring, 1, axis=0), ring)
        kept = ring[steps > short]
        if len(kept) >= 3 and abs(ring_area(kept)) > short * float(steps.sum()):
            result.append(kept)
    return result


def offset_region(rings, distance) -> list:
    """Loops of the region of rings (loops() output: outer loops counter-clockwise, holes clockwise) with every edge
    moved outward by distance [m] (negative: inward), corners mitred. Outward: the union with one strip per edge and
    one kite per corner that opens; inward: the region minus them, so narrow gaps and details close correctly. A mitre
    is unlimited: a sharp tip grows by distance / sin(half its angle)."""
    rings = tidied_rings(rings)
    if not rings or distance == 0.0:
        return rings
    pieces = []
    for ring in rings:
        following = np.roll(ring, -1, axis=0)
        edges = following - ring
        outward = np.column_stack([edges[:, 1], -edges[:, 0]]) / _edge_lengths(ring, following)[:, None]
        shift = distance * outward                      # of edge i, from vertex i to vertex i + 1
        previous_edges, previous_shift = np.roll(edges, 1, axis=0), np.roll(shift, 1, axis=0)
        strips = np.stack([ring, following, following + shift, ring + shift], axis=1)
        turns = previous_edges[:, 0] * edges[:, 1] - previous_edges[:, 1] * edges[:, 0]
        opens = turns * distance > 0.0                  # convex corners moving out, reflex ones moving in
        denominators = 1.0 + np.sum(previous_shift * shift, axis=1) / distance ** 2
        if np.any(denominators[opens] < 1e-9):
            raise ValueError('a polygon turns back on itself: it cannot be offset')
        corner, before, after = ring[opens], previous_shift[opens], shift[opens]
        kites = np.stack([corner, corner + before, corner + (before + after) / denominators[opens][:, None],
                          corner + after], axis=1)
        # one winding direction for every piece (counter-clockwise), so the nonzero region of all is their union
        if distance > 0.0:
            strips = strips[:, ::-1]
        else:
            kites = kites[:, ::-1]
        pieces += [*strips, *kites]
    region = boolean([rings, pieces], nonzero=[1]) if distance > 0.0 else boolean([rings], [pieces], nonzero=[1])
    return tidied_rings(loops(region))


def check_taper(rings, retreat, upper) -> None:
    """ValueError unless tapered prisms of the region's loops (outer loops narrowing by retreat [m] on every side to
    their upper end, holes widening by it; negative the other way) end at the region of the rings upper: a detail that
    collapses, or a gap that opens or closes on the way, needs more than one prism per loop."""
    moved = []
    for ring in rings:
        inward = retreat if ring_area(ring) > 0.0 else -retreat   # of the loop's own polygon
        _check_polygon_taper(ring, inward)
        moved.append(ring + inward * _inward_mitres(ring))
    end_area = boolean([moved], nonzero=[0]).area()   # neighbours that grow together unite
    expected = rings_area(upper) if upper else 0.0
    perimeter = sum(float(_edge_lengths(ring, np.roll(ring, -1, axis=0)).sum()) for ring in rings)
    if not expected > 0.0 or abs(end_area - expected) > _short_length(rings) * perimeter:
        raise ValueError('shapes or holes meet, close or vanish between the bottom and the top')


def _edge_lengths(start, end) -> np.ndarray:
    return np.hypot(end[:, 0] - start[:, 0], end[:, 1] - start[:, 1])


def _short_length(rings) -> float:
    points = np.concatenate(rings)
    return _SHORT * float(np.max(points.max(axis=0) - points.min(axis=0)))
