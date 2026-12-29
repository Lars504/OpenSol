"""Swept prism layers: a triangle mesh extruded through z layers, each prism split into 3
tetrahedra by the minimum-vertex rule (conforming between prisms, periodic sides matched by an order key); a structured
polar grid (polar_footprint + arrow_prism_mesh = polar_prism_mesh: rotation-invariant by one angular cell inside its
last ring, a sliding cylinder at every ring; optionally a ring out to a rectangle). Host numpy; coordinates in m."""
import math

import numpy as np

from .mesh import shifted_node_partners
from .mesh3d import build_tetrahedron_mesh, plane_slack


def _prism_permutations() -> np.ndarray:
    """(6, 6) int: row m = the prism vertex order (bottom a b c, top a' b' c' above them) whose first vertex is m (a
    rotation of the triangle, the layers swapped when m is on top)."""
    rows = []
    for first in range(6):
        layer, turn = divmod(first, 3)
        bottom = [3 * layer + (turn + step) % 3 for step in range(3)]
        rows.append(bottom + [3 * (1 - layer) + (turn + step) % 3 for step in range(3)])
    return np.array(rows, dtype=np.int64)


_PRISM_PERMUTATIONS = _prism_permutations()


def split_prisms(prisms, keys) -> np.ndarray:
    """(3 m, 4) int64 tetrahedra of prisms (m, 6) [bottom a b c, top a' b' c'] (tetrahedra 3 p .. 3 p + 2 of prism p):
    each quad face split by the diagonal from its smallest-key vertex (Dompierre et al. 1999), so prisms sharing a face
    agree; keys (m, 6) distinct within each row (ValueError otherwise)."""
    prisms = np.asarray(prisms, dtype=np.int64).reshape(-1, 6)
    keys = np.asarray(keys, dtype=np.int64).reshape(-1, 6)
    ordered = np.sort(keys, axis=1)
    repeated = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
    if repeated.any():
        raise ValueError(f'split_prisms: {int(repeated.sum())} prism(s) repeat an order key, e.g. prism '
                         f'{int(np.flatnonzero(repeated)[0])} (a triangle touching both sides of a periodic axis?)')
    order = _PRISM_PERMUTATIONS[np.argmin(keys, axis=1)]
    v = np.take_along_axis(prisms, order, axis=1)   # v0 = the smallest vertex, v3 above / below it
    k = np.take_along_axis(keys, order, axis=1)
    # the quad face opposite v0 (v1 v2 v5 v4): diagonal v1-v5 when its smallest vertex is v1 or v5, else v2-v4
    diagonal_15 = (np.minimum(k[:, 1], k[:, 5]) < np.minimum(k[:, 2], k[:, 4]))[:, None]
    first = np.where(diagonal_15, v[:, [0, 1, 2, 5]], v[:, [0, 1, 2, 4]])
    second = np.where(diagonal_15, v[:, [0, 1, 5, 4]], v[:, [0, 2, 4, 5]])
    third = v[:, [0, 3, 4, 5]]
    return np.stack([first, second, third], axis=1).reshape(-1, 4)


def periodic_order_key(points_2d, periodic_axes, periodic_shift=0.0) -> np.ndarray:
    """int64 (n,) order key of 2D nodes: each node on the hi side of a periodic axis ('x' / 'y') takes the key of its
    lo-side partner (corners: the lo-lo node; y_hi with a periodic_shift [m]: y_lo at x - shift, wrapped), else its own
    index, so the split picks matching diagonals on both sides; periodic_axes in the order x, y; ValueError when
    the sides' nodes do not match."""
    from scipy.spatial import cKDTree
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    keys = np.arange(len(points_2d), dtype=np.int64)
    low, high = points_2d.min(axis=0), points_2d.max(axis=0)
    slack = plane_slack(np.r_[low, high])
    for name in periodic_axes:
        axis = 'xy'.index(name)
        if axis == 1 and periodic_shift:
            inner, wrapped = shifted_node_partners(points_2d, low, high, periodic_shift, slack)
            partners = np.where(inner >= 0, inner, wrapped)
            keys = np.where(partners >= 0, keys[partners], keys)
            continue
        lo_nodes = np.flatnonzero(np.abs(points_2d[:, axis] - low[axis]) <= slack)
        hi_nodes = np.flatnonzero(np.abs(points_2d[:, axis] - high[axis]) <= slack)
        if len(lo_nodes) != len(hi_nodes) or not len(lo_nodes):
            raise ValueError(f'periodic {name}: {len(lo_nodes)} nodes on the {name}_lo side, {len(hi_nodes)} on '
                             f'{name}_hi; the triangle mesh is not periodic')
        distance, nearest = cKDTree(points_2d[lo_nodes][:, [1 - axis]]).query(points_2d[hi_nodes][:, [1 - axis]])
        if (distance > slack).any() or len(np.unique(nearest)) != len(hi_nodes):
            raise ValueError(f'periodic {name}: {int((distance > slack).sum())} {name}_hi nodes have no {name}_lo '
                             'node at the same position; the triangle mesh is not periodic')
        keys[hi_nodes] = keys[lo_nodes[nearest]]   # a corner already mapped along x keeps that chain
    return keys


def swept_tetrahedron_mesh(points_2d, triangles, z_edges, window=None, order_key=None, region=None, region_names=(),
                           entities=None):
    """fem.mesh3d.TetrahedronMesh of a triangle mesh (points (n, 2), triangles (t, 3)) extruded through the layers of
    increasing z_edges (L + 1,): node k n + i = (point i, z_k); element 3 p + j belongs to prism p = layer t + triangle;
    order_key (n,) int (periodic_order_key; None = the node index) ranks the 2D nodes, layers rank above within one;
    window / region / region_names / entities as build_tetrahedron_mesh."""
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    z_edges = np.asarray(z_edges, dtype=np.float64).ravel()
    if len(z_edges) < 2 or not (np.diff(z_edges) > 0.0).all():
        raise ValueError('swept_tetrahedron_mesh needs increasing z edges with >= 2 entries')
    n_points, n_layers = len(points_2d), len(z_edges) - 1
    points = np.column_stack([np.tile(points_2d, (n_layers + 1, 1)), np.repeat(z_edges, n_points)])
    key_2d = (np.arange(n_points, dtype=np.int64) if order_key is None
              else np.asarray(order_key, dtype=np.int64).reshape(n_points))
    node_keys = (np.tile(key_2d, n_layers + 1) * (n_layers + 1)
                 + np.repeat(np.arange(n_layers + 1, dtype=np.int64), n_points))
    lower = triangles[None, :, :] + (np.arange(n_layers, dtype=np.int64) * n_points)[:, None, None]
    prisms = np.concatenate([lower, lower + n_points], axis=2).reshape(-1, 6)
    tets = split_prisms(prisms, node_keys[prisms])
    return build_tetrahedron_mesh(points, tets, window=window, region=region, region_names=region_names,
                                  entities=entities)


def swept_counts(n_triangles, n_points, n_edges, n_layers) -> dict:
    """{'elements', 'nodes', 'edges', 'faces'} of a swept mesh from its triangle mesh counts: 3 t L tetrahedra,
    n (L + 1) nodes, e (L + 1) + n L + e L edges (one diagonal per quad face, none inside a prism), faces by Euler."""
    elements = 3 * n_triangles * n_layers
    nodes = n_points * (n_layers + 1)
    edges = n_edges * (n_layers + 1) + n_points * n_layers + n_edges * n_layers
    return {'elements': elements, 'nodes': nodes, 'edges': edges, 'faces': 1 - nodes + edges + elements}


_POLAR_PRISM_KEYS = np.array([0, 2, 4, 1, 3, 5], dtype=np.int64)   # triangle vertices in arrow order, bottom first
_CORNER_SNAP = 0.1      # x the pitch: a box corner this close to a ray becomes that ray's box node (no sliver)
_FOLD_RTOL = 1e-12      # 2 x area / (box diagonal)^2 at or below which a box-ring triangle counts as folded


def polar_footprint(radii, n_angles, centre=(0.0, 0.0), cells=None, start=0.0, box=None, maps=None) -> tuple:
    """(points (n, 2) [m], triangles (t, 3) with their vertices in arrow order, annulus (t,) int: triangle between
    radii[a] and radii[a + 1], a = len(radii) - 1 for the box ring) of a structured polar grid about centre (x, y)
    [m]: rings at increasing radii [m] (radii[0] == 0: a centre node with a fan of triangles), n_angles equal angular
    cells per full turn; cells None = the closed ring, else an open sector of that many cells from start [deg]. Each
    annulus cell is split by the diagonal from its inner corner at angle k to its outer corner at k + 1. Arrows: inner
    -> outer, angle k -> k + 1, box node -> box corner (acyclic in every triangle and one direction per edge, so the
    prisms of arrow_prism_mesh conform). box (x0, y0, x1, y1) [m] (closed ring only) adds a ring from the last radius
    out to the rectangle: one node per ray where it leaves the box (a corner within _CORNER_SNAP pitches of a ray
    becomes that node), the other corners as extra nodes of the cell they fall in (that cell a fan from its inner node
    at angle k), so the box sides are element sides; ValueError when the box does not hold the last ring strictly or
    a box-ring triangle would fold (an inner ring too close to the box for the pitch). maps (len(radii), 2, 2) [m]:
    elliptic rings, node = centre + map @ (cos, sin) (a circle: radius x identity; radii then only count and order the
    rings); ValueError when two of them cross. Node order: the centre, the
    rings inside out (angle k within a ring), the box nodes, the corners; triangles: the fan, the annuli inside out
    (two per cell), the box ring by cell."""
    radii = np.asarray(radii, dtype=np.float64).ravel()
    n_angles = int(n_angles)
    if radii.size < 2 or radii[0] < 0.0 or not (np.diff(radii) > 0.0).all():
        raise ValueError('polar_footprint needs >= 2 increasing radii from 0 or above')
    if n_angles < 3:
        raise ValueError(f'polar_footprint needs n_angles >= 3, got {n_angles}')
    closed = cells is None
    count = n_angles if closed else int(cells)
    if not closed and not 1 <= count < n_angles:
        raise ValueError(f'polar_footprint: a sector needs 1 <= cells < n_angles = {n_angles}, got {cells}')
    if box is not None and not closed:
        raise ValueError('polar_footprint: a box ring needs the closed ring (cells None)')
    fan = radii[0] == 0.0
    rings = radii[1:] if fan else radii
    per_ring = count if closed else count + 1
    pitch = 2.0 * math.pi / n_angles
    angles = math.radians(float(start)) + pitch * np.arange(per_ring)
    offsets = np.stack([np.outer(rings, np.cos(angles)), np.outer(rings, np.sin(angles))], axis=-1).reshape(-1, 2)
    offsets[np.abs(offsets) <= 1e-15 * float(radii[-1])] = 0.0   # exact window planes through the centre
    if maps is not None:
        ring_maps = np.asarray(maps, dtype=np.float64).reshape(radii.size, 2, 2)[radii.size - rings.size:]
        offsets = np.einsum('rab,kb->rka', ring_maps, offsets[:per_ring] / rings[0]).reshape(-1, 2)
    centre = np.asarray(centre, dtype=np.float64).reshape(2)
    points_2d = centre[None, :] + offsets
    first = 1 if fan else 0
    if fan:
        points_2d = np.vstack([centre[None, :], points_2d])
    k = np.arange(count, dtype=np.int64)

    def node(ring, index):
        return first + ring * per_ring + (index % per_ring if closed else index)

    triangles, annulus = [], []   # vertices in arrow order (the split keys)
    if fan:
        triangles.append(np.column_stack([np.zeros(count, dtype=np.int64), node(0, k), node(0, k + 1)]))
        annulus.append(np.zeros(count, dtype=np.int64))
    for ring in range(rings.size - 1):
        inner, outer = node(ring, k), node(ring + 1, k)
        inner_next, outer_next = node(ring, k + 1), node(ring + 1, k + 1)
        triangles.append(np.stack([np.column_stack([inner, outer, outer_next]),
                                   np.column_stack([inner, inner_next, outer_next])], axis=1).reshape(-1, 3))
        annulus.append(np.full(2 * count, first + ring, dtype=np.int64))
    if maps is not None:
        _refuse_crossed_rings(points_2d, triangles[-(rings.size - 1):] if rings.size > 1 else [])
    if box is not None:
        reach = float(rings[-1]) if maps is None else float(np.linalg.norm(ring_maps[-1], 2))
        added, ring_triangles = _box_ring(points_2d, centre, reach, angles, node(rings.size - 1, k), box,
                                          start, pitch)
        points_2d = np.vstack([points_2d, added])
        triangles.append(ring_triangles)
        annulus.append(np.full(len(ring_triangles), radii.size - 1, dtype=np.int64))
    return points_2d, np.concatenate(triangles), np.concatenate(annulus)


def _refuse_crossed_rings(points_2d, annuli) -> None:
    """ValueError when a cell between two elliptic rings of polar_footprint folds (annuli: its two triangles per cell in
    arrow order, the first counter-clockwise, the second clockwise)."""
    for cells in annuli:
        a, b, c = (points_2d[cells[:, column]] for column in range(3))
        twice_area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        twice_area[1::2] *= -1.0
        if not (twice_area > _FOLD_RTOL * np.ptp(points_2d[cells], axis=(0, 1)).max() ** 2).all():
            raise ValueError('polar_footprint: two elliptic rings cross or touch')


def _box_ring(points_2d, centre, radius, angles, last, box, start, pitch) -> tuple:
    """(new points (b + c, 2): the box node of each ray, then the off-ray corners; triangles in arrow order) of
    polar_footprint's box ring around the ring of nodes `last` (angle k, rows of points_2d) at radius [m]."""
    n_points = len(points_2d)
    x0, y0, x1, y1 = (float(value) for value in box)
    cx, cy = (float(value) for value in centre)
    if not (x0 < cx - radius and cx + radius < x1 and y0 < cy - radius and cy + radius < y1):
        raise ValueError(f'polar_footprint: the box ({x0:g}, {y0:g}) - ({x1:g}, {y1:g}) m must hold the last ring '
                         f'(radius {radius:g} m about ({cx:g}, {cy:g}) m) strictly')
    count = len(angles)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    tiny = 1e-15
    reach_x = np.full(count, np.inf)
    reach_y = np.full(count, np.inf)
    reach_x[cos_a > tiny] = (x1 - cx) / cos_a[cos_a > tiny]
    reach_x[cos_a < -tiny] = (x0 - cx) / cos_a[cos_a < -tiny]
    reach_y[sin_a > tiny] = (y1 - cy) / sin_a[sin_a > tiny]
    reach_y[sin_a < -tiny] = (y0 - cy) / sin_a[sin_a < -tiny]
    reach = np.minimum(reach_x, reach_y)
    outer = np.column_stack([cx + reach * cos_a, cy + reach * sin_a])
    on_x = reach_x <= reach_y   # exact box planes
    outer[on_x, 0] = np.where(cos_a[on_x] > 0.0, x1, x0)
    outer[~on_x, 1] = np.where(sin_a[~on_x] > 0.0, y1, y0)
    corners, cell_corners, snapped = [], {}, set()
    for corner in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        position = (math.atan2(corner[1] - cy, corner[0] - cx) - math.radians(float(start))) / pitch
        position %= count
        nearest = int(round(position))
        if abs(position - nearest) <= _CORNER_SNAP:
            if nearest % count in snapped:
                raise ValueError(f'polar_footprint: two box corners fall on one ray of {count} angular cells; use '
                                 'more cells')
            snapped.add(nearest % count)
            outer[nearest % count] = corner
            continue
        cell_corners.setdefault(int(math.floor(position)) % count, []).append((position, n_points + count
                                                                               + len(corners)))
        corners.append(corner)
    ids = n_points + np.arange(count, dtype=np.int64)
    points = np.vstack([outer, np.asarray(corners, dtype=np.float64).reshape(-1, 2)])
    every = np.vstack([points_2d, points])   # every node, for the fold check
    triangles, ccw = [], []   # arrow order, geometric counter-clockwise order
    for cell in range(count):
        inner, inner_next = int(last[cell]), int(last[(cell + 1) % count])
        out, out_next = int(ids[cell]), int(ids[(cell + 1) % count])
        chain = [node for _, node in sorted(cell_corners.get(cell, ()))]
        if not chain:
            triangles.append((inner, out, out_next))
            ccw.append((inner, out, out_next))
        else:
            boundary = [out, *chain, out_next]
            triangles.append((inner, out, chain[0]))
            triangles += [(inner, a, b) for a, b in zip(chain[:-1], chain[1:])]
            triangles.append((inner, out_next, chain[-1]))
            ccw += [(inner, a, b) for a, b in zip(boundary[:-1], boundary[1:])]
        triangles.append((inner, inner_next, out_next))
        ccw.append((inner, out_next, inner_next))
    ccw = np.asarray(ccw, dtype=np.int64)
    a, b, c = (every[ccw[:, column]] for column in range(3))
    twice_area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    folded = twice_area <= _FOLD_RTOL * ((x1 - x0) ** 2 + (y1 - y0) ** 2)
    if folded.any():
        raise ValueError(f'polar_footprint: {int(folded.sum())} triangle(s) of the box ring fold (the last ring at '
                         f'{radius:g} m is too close to the box for {count} angular cells); use more cells or a '
                         'smaller last ring')
    return points, np.asarray(triangles, dtype=np.int64)


def arrow_prism_mesh(points_2d, triangles, z_edges, window=None):
    """fem.mesh3d.TetrahedronMesh of a triangle mesh whose triangles list their vertices in arrow order (one direction
    per 2D edge, acyclic in every triangle: polar_footprint) extruded through increasing z_edges [m]: every prism split
    by split_prisms with keys from the arrows (bottom before top), so neighbouring prisms pick one diagonal per shared
    face whatever the global node order (an order the closed polar ring cannot have). Node k n + i = (point i, z_k);
    element 3 p + j belongs to prism p = layer x triangles + triangle; window as build_tetrahedron_mesh."""
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    z_edges = np.asarray(z_edges, dtype=np.float64).ravel()
    if len(z_edges) < 2 or not (np.diff(z_edges) > 0.0).all():
        raise ValueError('arrow_prism_mesh needs increasing z edges with >= 2 entries')
    n_points, n_layers = len(points_2d), len(z_edges) - 1
    points = np.column_stack([np.tile(points_2d, (n_layers + 1, 1)), np.repeat(z_edges, n_points)])
    lower = triangles[None, :, :] + (np.arange(n_layers, dtype=np.int64) * n_points)[:, None, None]
    prisms = np.concatenate([lower, lower + n_points], axis=2).reshape(-1, 6)
    tets = split_prisms(prisms, np.broadcast_to(_POLAR_PRISM_KEYS, prisms.shape))
    return build_tetrahedron_mesh(points, tets, window=window)


def polar_prism_mesh(radii, n_angles, z_edges, centre=(0.0, 0.0), cells=None, start=0.0, window=None, box=None):
    """fem.mesh3d.TetrahedronMesh of polar_footprint (radii [m], n_angles, centre (x, y) [m], cells, start [deg], box
    (x0, y0, x1, y1) [m] or None) about the z axis through centre, extruded through increasing z_edges [m] by
    arrow_prism_mesh: the tetrahedra conform and the mesh inside the last ring is invariant under a turn by 360 /
    n_angles deg (a structured sliding cylinder at every ring radius, physics/magnetic/sliding3d); window as
    build_tetrahedron_mesh."""
    points_2d, triangles, _ = polar_footprint(radii, n_angles, centre, cells, start, box)
    return arrow_prism_mesh(points_2d, triangles, z_edges, window=window)
