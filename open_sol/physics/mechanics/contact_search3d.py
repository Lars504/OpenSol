"""Contact search of the 3D nonlinear solid's deformable pairs (contact_pair3d.MortarContactPair3D): mesh faces oriented
out of the solid, candidate (slave face, master face) pairs by a sorted sweep of face boxes with an opposed-normal and a
separating-line filter, and the clipping of projected master triangles against the slave face (mortar cells). Host
numpy, no loop over faces or pairs."""
# Sweep: masters sorted by their box minimum along the longest axis of the search region; a slave's candidates are the
# masters whose minimum lies in [slave min - widest master box, slave max] (two searchsorted, the ranges expanded by
# np.repeat), then the box overlap along every axis and n_s . n_m < -FACING (contact_search.FACING). The slaves go in
# batches of about _BATCH_PAIRS swept pairs: a sweep along one axis meets ~sqrt(faces) masters per slave. Boxes of
# triangles overlap far more than the triangles do, and every pair widens the slave vertices' tangent rows, so the pairs
# left are tested once more in the slave face's plane: a pair is dropped when a line along an edge of either projected
# triangle separates them by more than the margin (two bodies that move by up to margin / 2 each keep every pair that
# can overlap; the turn of the slave normal within an increment is neglected).
# Clipping: the parallel projection of a conforming master mesh along the slave normal tiles the slave's plane, so the
# cells of one slave face neither gap nor overlap. Sutherland-Hodgman against the three sides of the unit triangle in
# the slave's own coordinates (xi, eta), every polygon padded with copies of its last vertex to a fixed width (a zero
# edge crosses nothing), then a fan of triangles from the first vertex.
import numpy as np

from ...fem.mesh import side_members
from .contact_search import FACING

_BATCH_PAIRS = 2_000_000   # swept pairs per batch (each ~ 200 bytes of temporaries)
_CELL_TOLERANCE = 1e-12    # cells below this area in (xi, eta) are round-off slivers


def face_normals(corners) -> tuple:
    """((k, 3) unit normals (b - a) x (c - a), (k,) areas) of triangles with corners (k, 3, 3)."""
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1)
    return normal / np.maximum(length, 1e-300)[:, None], 0.5 * length


def oriented_faces(mesh, faces, solid, what) -> tuple:
    """(faces with exactly one solid side (k,) int64, that solid element (k,), swapped (k,) bool) of mesh faces: with
    the nodes ascending (a, b, c) the normal (b - a) x (c - a) points out of the solid, or into it where swapped (then
    a, c, b points out); faces with no solid side are dropped. ValueError for a face with solid on both sides."""
    faces = np.unique(np.asarray(faces, dtype=np.int64))
    pairs = mesh.face_elements[faces]
    first, second = side_members(pairs, solid)
    welded = first & second
    if welded.any():
        raise ValueError(f'{what}: {int(welded.sum())} of its faces have solid elements on both sides (inside a body, '
                         'or two touching bodies sharing nodes: they are welded). Draw contacting bodies with a void '
                         'clearance (elements of youngs_modulus 0) between them; contact_offset closes it')
    keep = first | second
    faces, pairs, first = faces[keep], pairs[keep], first[keep]
    elements = np.where(first, pairs[:, 0], pairs[:, 1]).astype(np.int64)
    corners = mesh.faces[faces].astype(np.int64)
    fourth = mesh.tets[elements].astype(np.int64).sum(axis=1) - corners.sum(axis=1)   # the element's node off the face
    points = mesh.points[corners]
    normals, _ = face_normals(points)
    swapped = np.einsum('kd,kd->k', normals, mesh.points[fourth] - points[:, 0]) > 0.0
    return faces, elements, swapped


def _separated(slave, master, normals, margin) -> np.ndarray:
    """(n,) bool: a line along an edge of either triangle in the plane of the slave (unit normals (n, 3)) keeps the
    projected triangles (n, 3, 3) more than margin apart."""
    master = master - np.einsum('njd,nd->nj', master - slave[:, :1], normals)[..., None] * normals[:, None, :]
    apart = np.zeros(len(slave), dtype=bool)
    # outward in-plane edge normals: e x n for the slave (counter-clockwise about n), n x e for the opposed master
    for first, second, sign in ((slave, master, 1.0), (master, slave, -1.0)):
        for start in range(3):
            origin = first[:, start]
            edge = first[:, (start + 1) % 3] - origin
            outward = sign * np.cross(edge, normals)
            outward = outward / np.maximum(np.linalg.norm(outward, axis=1), 1e-300)[:, None]
            distances = np.einsum('njd,nd->nj', second - origin[:, None, :], outward)
            apart |= distances.min(axis=1) > margin
    return apart


def candidate_faces(slave, master, margin, offset=0.0) -> tuple:
    """(slave indices, master indices) int64, sorted by slave then master, of the pairs of outward-oriented triangles
    (k, 3, 3) that can overlap within `margin` along the surface and margin + offset across it (module header)."""
    nobody = np.zeros(0, dtype=np.int64)
    if not (len(slave) and len(master)):
        return nobody, nobody
    reach = 0.5 * (margin + offset)
    slave_low, slave_high = slave.min(axis=1) - reach, slave.max(axis=1) + reach
    master_low, master_high = master.min(axis=1) - reach, master.max(axis=1) + reach
    slave_normals, _ = face_normals(slave)
    master_normals, _ = face_normals(master)
    extent = (np.maximum(slave_high.max(axis=0), master_high.max(axis=0))
              - np.minimum(slave_low.min(axis=0), master_low.min(axis=0)))
    axis = int(np.argmax(extent))
    order = np.argsort(master_low[:, axis], kind='stable')
    sorted_low = master_low[order, axis]
    widest = float((master_high[:, axis] - master_low[:, axis]).max())
    first = np.searchsorted(sorted_low, slave_low[:, axis] - widest, side='left')
    counts = np.maximum(np.searchsorted(sorted_low, slave_high[:, axis], side='right') - first, 0)
    batch_of = np.cumsum(counts) // _BATCH_PAIRS
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(batch_of)) + 1, [len(slave)]])
    found_slave, found_master = [], []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        count = counts[start:stop]
        slave_index = np.repeat(np.arange(start, stop, dtype=np.int64), count)
        offsets = np.arange(slave_index.size, dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
        master_index = order[np.repeat(first[start:stop], count) + offsets]
        keep = np.einsum('kd,kd->k', slave_normals[slave_index], master_normals[master_index]) < -FACING
        for other in range(3):
            keep &= ((master_high[master_index, other] >= slave_low[slave_index, other])
                     & (master_low[master_index, other] <= slave_high[slave_index, other]))
        slave_index, master_index = slave_index[keep], master_index[keep]
        keep = ~_separated(slave[slave_index], master[master_index], slave_normals[slave_index], margin)
        found_slave.append(slave_index[keep])
        found_master.append(master_index[keep])
    slave_index, master_index = np.concatenate(found_slave), np.concatenate(found_master)
    ranked = np.lexsort((master_index, slave_index))
    return slave_index[ranked], master_index[ranked].astype(np.int64)


def clipped_cells(triangles) -> tuple:
    """(row (c,) of `triangles`, ascending; corners (c, 3, 2); area (c,)) of the triangles covering the intersection of
    each triangle (n, 3, 2) in (xi, eta) with the reference triangle (0, 0), (1, 0), (0, 1)."""
    points = np.asarray(triangles, dtype=np.float64)
    n = len(points)
    alive = np.ones(n, dtype=bool)
    for side in range(3):
        width = points.shape[1]
        inside_by = (1.0 - points[..., 0] - points[..., 1] if side == 0 else points[..., side - 1])   # L_side
        following = np.roll(points, -1, axis=1)
        next_by = np.roll(inside_by, -1, axis=1)
        inside = inside_by >= 0.0
        crossing = inside != (next_by >= 0.0)
        share = np.where(crossing, inside_by / np.where(crossing, inside_by - next_by, 1.0), 0.0)
        cuts = points + share[..., None] * (following - points)
        emitted = np.stack([points, cuts], axis=2).reshape(n, 2 * width, 2)
        mask = np.stack([inside, crossing], axis=2).reshape(n, 2 * width)
        count = mask.sum(axis=1)
        alive &= count > 0
        kept_first = np.argsort(~mask, axis=1, kind='stable')
        column = np.minimum(np.arange(width + 1)[None, :], np.maximum(count - 1, 0)[:, None])   # padded with the last
        points = np.take_along_axis(emitted, np.take_along_axis(kept_first, column, axis=1)[..., None], axis=1)
    n_cells = points.shape[1] - 2
    fan = np.stack([np.repeat(points[:, :1], n_cells, axis=1), points[:, 1:-1], points[:, 2:]], axis=2)   # (n, 4, 3, 2)
    second, third = fan[:, :, 1] - fan[:, :, 0], fan[:, :, 2] - fan[:, :, 0]
    area = 0.5 * np.abs(second[..., 0] * third[..., 1] - second[..., 1] * third[..., 0])
    row, cell = np.nonzero((area > _CELL_TOLERANCE) & alive[:, None])
    return row, fan[row, cell], area[row, cell]
