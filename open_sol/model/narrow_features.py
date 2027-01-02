"""Triangles that the builtin 2D mesher adds at narrow places, for the element-count estimate: gaps between outlines
(thin plates and films, slots) and outline pieces shorter than the element size, which no size rule asks for.

The mesher halves an outline edge while the triangle across the gap has an angle below fem.mesher.MIN_ANGLE: an edge of
length l over a gap g needs l <= g / tan(MIN_ANGLE); an edge is never longer than the straight piece it lies on. From
there the elements grow back to the size field. Counted per outline sample as a source of size l that grows by
FEATURE_GROWTH x distance to both sides, up to the middle of a gap, minus what the size field alone gives there. A gap
too wide to split edges still holds whole rows of elements: two in a film as thick as its element size."""
import math

import numpy as np

from ..fem.mesher import MIN_ANGLE, window_inset
from .geometry import GEOMETRY_KINDS

# growth of the elements beside an edge that the angle rule split: built meshes give 7 .. 7.5 triangles per edge and
# side (strips of 6 to 240 nm in a 10 um window at h = 0.25 .. 1 um; polygons of short sides) = fill density / growth
FEATURE_GROWTH = 0.75
_FACING = 0.5             # |cos| of (nearest point direction, own normal) above which two pieces face each other: below
#                           it they meet at 60 deg (mesher.SMALL_INPUT_ANGLE) or more, or lie in one line
_ROW_HEIGHT = 0.5 * math.sqrt(3.0)   # of an equilateral triangle / its edge
_MIN_ARC_CHORDS = 4       # chords of a curve at least


def narrow_feature_counts(shapes, window, size_field, sizing, sample_step, count_density, edge_fill) -> tuple:
    """((n, 2) places [m], (n,) extra triangles there, smallest edge length [m]) of the outlines in shapes (the plain
    2D domain shapes and the lines) inside the window (x0, y0, x1, y1): size_field = the mesher's, sample_step [m]
    along the outlines, count_density = triangles x h^2 per area of the size-field count, edge_fill = edges per h along a
    side."""
    pieces = _outline_pieces(shapes, window, sizing, sample_step)
    points, piece, counted, own_length = _samples(pieces, window, sample_step)
    empty = np.zeros((0, 2)), np.zeros(0), math.inf
    if not counted.any():
        return empty
    normals = pieces['normals'][piece]
    gaps, shared, repeated = _side_gaps(points, piece, pieces, window_inset(window), sizing.h_min)
    counted &= ~repeated
    if not counted.any():
        return empty
    points, piece, normals, own_length, gaps, shared = (values[counted] for values in
                                                        (points, piece, normals, own_length, gaps, shared))
    size = size_field(points)                                  # the target size where nothing is narrow
    lengths = pieces['lengths'][piece]
    straight = ~pieces['curved'][piece]                        # a straight piece is cut into equal edges
    edge = np.where(straight, lengths / np.ceil(lengths / size * (1.0 - 1e-9)), size)
    allowed = gaps.min(axis=1) / math.tan(math.radians(MIN_ANGLE))
    halvings = np.ceil(np.log2(np.maximum(edge / allowed, 1.0)) - 1e-9)
    # an edge below h_min is not split again (an upper bound: sides whose nodes happen to lie opposite each other stay)
    halvings = np.minimum(halvings, np.floor(np.log2(np.maximum(edge / sizing.h_min, 0.5))) + 1.0)
    edge = edge / 2.0 ** halvings
    depth = np.minimum((np.maximum(size - edge, 0.0) / FEATURE_GROWTH)[:, None], 0.5 * gaps)
    beside = depth / (edge[:, None] * (edge[:, None] + FEATURE_GROWTH * depth)) - depth / size[:, None] ** 2
    extra = count_density * own_length[:, None] * beside
    # rows of elements across a gap, no higher than an equilateral triangle of the size there
    crossed = (halvings == 0)[:, None] & np.isfinite(gaps)
    across = np.where(crossed, gaps, 0.0) / size[:, None]
    missing = 2.0 * edge_fill * np.ceil(across / _ROW_HEIGHT * (1.0 - 1e-9)) - count_density * across
    extra += np.maximum(missing, 0.0) * (own_length / size)[:, None] * np.where(shared, 0.5, 1.0)
    # triangles on an edge below h_min keep their small angles, nothing grows from it: one per side
    short = straight & (lengths < sizing.h_min)
    extra[short] = (own_length[short] / lengths[short])[:, None]
    depth[short] = 0.0
    places = points[:, None, :] + 0.5 * (np.array([1.0, -1.0])[None, :, None] * depth[..., None]) * normals[:, None, :]
    corner_places, corner_extra = _corner_counts(pieces, piece, edge, size, depth, count_density)
    return (np.concatenate([places.reshape(-1, 2), corner_places]), np.concatenate([extra.ravel(), corner_extra]),
            float(np.where(edge < size, edge, math.inf).min()))


def _outline_pieces(shapes, window, sizing, sample_step) -> dict:
    """Straight pieces of the window sides, the mirror lines, the outlines (curves as chords of about sample_step) and
    the line objects: starts, ends (n, 2) [m], normals (left of the direction), lengths, curved, counted (False: only a
    neighbour of others), turn [rad] to the piece `following` (-1: none)."""
    from .triangle_meshing import _outline_parts, _shape_curves

    x0, y0, x1, y1 = window
    chains = [(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]), False, False)]   # points, curved, counted
    middle = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    chains += [(np.array([[middle[0], y0], [middle[0], y1]] if axis == 'x' else [[x0, middle[1]], [x1, middle[1]]]),
                False, False) for axis in sizing.mirror_axes]
    for shape in shapes.values():
        kind = GEOMETRY_KINDS[shape.kind]
        values = shape.values
        if kind.entity_kind == 'line':
            chains.append((np.array([[values['x0'], values['y0']], [values['x1'], values['y1']]]), False, True))
        elif kind.entity_kind == 'domain' and not kind.composite:
            curves = _shape_curves(shape)
            for curve in curves:
                count = curve.span * max(curve.a, curve.b) / sample_step
                chains.append((curve.arc_points(max(_MIN_ARC_CHORDS, math.ceil(count))), True, True))
            sides, _ = _outline_parts(shape)
            if curves:   # the sides between arcs
                chains += [(np.array(side, dtype=np.float64), False, True) for side in sides]
            else:
                chains.append((np.array([start for start, _ in sides] + [sides[-1][1]], dtype=np.float64), False,
                               True))
    counts = np.array([len(points) - 1 for points, _, _ in chains])
    starts = np.concatenate([points[:-1] for points, _, _ in chains])
    ends = np.concatenate([points[1:] for points, _, _ in chains])
    last = np.cumsum(counts) - 1
    following = np.arange(1, len(starts) + 1)
    closed = np.array([bool((points[0] == points[-1]).all()) for points, _, _ in chains])
    following[last] = np.where(closed, last - counts + 1, -1)
    lengths = np.linalg.norm(ends - starts, axis=1)
    directions = (ends - starts) / np.where(lengths > 0.0, lengths, 1.0)[:, None]
    after = directions[following]
    turn = np.arctan2(directions[:, 0] * after[:, 1] - directions[:, 1] * after[:, 0], (directions * after).sum(axis=1))
    return {'starts': starts, 'ends': ends, 'lengths': lengths,
            'normals': np.column_stack([-directions[:, 1], directions[:, 0]]),
            'curved': np.repeat([curved for _, curved, _ in chains], counts),
            'counted': np.repeat([count for _, _, count in chains], counts) & (lengths > 0.0),
            'following': following, 'turn': np.where(following < 0, 0.0, turn)}


def _samples(pieces, window, sample_step) -> tuple:
    """(points (n, 2), piece of each, counted, outline length each stands for [m]) every sample_step at most along the
    pieces, midpoints of equal parts, only inside the closed window."""
    counts = np.maximum(np.ceil(pieces['lengths'] / sample_step), 1.0).astype(np.int64)
    piece = np.repeat(np.arange(len(counts)), counts)
    step = np.arange(len(piece)) - np.repeat(np.cumsum(counts) - counts, counts)
    fraction = ((step + 0.5) / counts[piece])[:, None]
    points = pieces['starts'][piece] * (1.0 - fraction) + pieces['ends'][piece] * fraction
    inset = window_inset(window)
    x0, y0, x1, y1 = window
    kept = ((points[:, 0] >= x0 - inset) & (points[:, 0] <= x1 + inset)
            & (points[:, 1] >= y0 - inset) & (points[:, 1] <= y1 + inset) & (pieces['lengths'][piece] > 0.0))
    return points[kept], piece[kept], pieces['counted'][piece[kept]], (pieces['lengths'] / counts)[piece[kept]]


def _side_gaps(points, piece, pieces, tolerance, h_min) -> tuple:
    """((n, 2) distance [m] of each sample to the nearest piece facing it on its left and right side, inf without one;
    (n, 2) True where that piece is counted too, so the gap is seen from both sides; (n,) True where an earlier piece
    runs along the same line there). Not counted: a gap below h_min between two pieces exactly opposite each
    other (the long sides of a plate): their nodes match, the mesher keeps its stretched triangles. Candidates: the
    pieces of the Delaunay neighbours of the samples, so the work grows with the outlines, not with their pairs."""
    from scipy.spatial import Delaunay

    low, high = points.min(axis=0), points.max(axis=0)
    centre, radius = 0.5 * (low + high), 4.0 * float((high - low).max())
    unique, first = np.unique(np.round((points - low) / tolerance), axis=0, return_index=True)
    angles = np.radians([90.0, 210.0, 330.0])   # far points: thousands of samples on the hull slow Qhull down
    frame = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    first = np.sort(first)
    repeated = np.ones(len(points), dtype=bool)
    repeated[first] = False
    simplices = Delaunay(np.vstack([points[first], frame])).simplices
    pairs = np.concatenate([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]])
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    pairs = first[pairs[(pairs < len(first)).all(axis=1)]]
    pairs = pairs[piece[pairs[:, 0]] != piece[pairs[:, 1]]]
    sample, other = pairs[:, 0], piece[pairs[:, 1]]
    starts, along = pieces['starts'][other], pieces['ends'][other] - pieces['starts'][other]
    fraction = np.clip(((points[sample] - starts) * along).sum(axis=1) / (along ** 2).sum(axis=1), 0.0, 1.0)
    offset = starts + fraction[:, None] * along - points[sample]
    distance = np.linalg.norm(offset, axis=1)
    normals = pieces['normals'][piece[sample]]
    same_line = ((distance <= 2.0 * tolerance) & (other < piece[sample])
                 & (np.abs((normals * pieces['normals'][other]).sum(axis=1)) > 1.0 - 1e-6))
    repeated[sample[same_line]] = True
    towards = (offset * normals).sum(axis=1)
    facing = (distance > 2.0 * tolerance) & (np.abs(towards) >= _FACING * distance)
    own, middles = piece[sample], 0.5 * (pieces['starts'] + pieces['ends'])
    opposite = ((np.linalg.norm(middles[own] - middles[other], axis=1) <= distance + tolerance)
                & (np.abs(pieces['lengths'][own] - pieces['lengths'][other]) <= tolerance))
    facing &= ~(opposite & (distance < h_min))
    gaps, counted_gaps = np.full((len(points), 2), np.inf), np.full((len(points), 2), np.inf)
    for nearest, rows in ((gaps, facing), (counted_gaps, facing & pieces['counted'][other])):
        np.minimum.at(nearest, (sample[rows], (towards[rows] < 0.0).astype(np.int64)), distance[rows])
    return gaps, counted_gaps <= gaps, repeated


def _corner_counts(pieces, piece, edge, size, depth, count_density) -> tuple:
    """(places, extra triangles) of the sectors outside the corners between two pieces of a chain (the turn angle; an
    isolated small object: together the full circle around it)."""
    n_pieces = len(pieces['lengths'])
    first, last = np.full(n_pieces, -1), np.full(n_pieces, -1)
    order = np.arange(len(piece))
    last[piece] = order
    first[piece[::-1]] = order[::-1]
    corner = np.flatnonzero((last >= 0) & (pieces['following'] >= 0) & ~pieces['curved'])
    corner = corner[first[pieces['following'][corner]] >= 0]
    before, after = last[corner], first[pieces['following'][corner]]
    turn = pieces['turn'][corner]
    outside = (turn > 0.0).astype(np.int64)   # a turn to the left leaves the sector on the right side (1)
    reach = np.minimum(depth[before, outside], depth[after, outside])
    start, target = np.minimum(edge[before], edge[after]), np.minimum(size[before], size[after])
    end = start + FEATURE_GROWTH * reach
    sector = (np.log(end / start) + start / end - 1.0) / FEATURE_GROWTH ** 2 - 0.5 * (reach / target) ** 2
    return pieces['ends'][corner], count_density * np.abs(turn) * np.maximum(sector, 0.0)
