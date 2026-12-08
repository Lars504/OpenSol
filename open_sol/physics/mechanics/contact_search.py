"""Contact search of the nonlinear solid's deformable pairs (contact_pair.MortarContactPair): boundary edges oriented
with the solid on their left (outward normal (t_y, -t_x)) from mesh.edge_elements, and candidate (slave edge, master
edge) pairs of edge boxes inflated by a margin, found by a sorted sweep with an opposed-normal filter. Host numpy."""
# Sweep: masters sorted by their box minimum along the longer axis of the search region; a slave's candidates are the
# masters whose minimum lies in [slave min - widest master box, slave max] (two searchsorted, the ranges expanded by
# np.repeat, no Python loop), then the overlap along both axes and n_s . n_m < -FACING (chord normals) filter them. A
# pair of edges on the same side of a thin gap (both normals alike) never pairs, so outline edges facing away are not
# searched; nor do edges at about a right angle (a side meeting the contact face at a corner: round-off tilts would
# otherwise pair it now and then and change the corner node's lumped weight).
import numpy as np

from ...fem.mesh import side_members

FACING = 0.1   # candidate pairs need n_s . n_m < -FACING: normals opposed by more than ~96 degrees


def oriented_edges(mesh, edges, solid, what) -> tuple:
    """(edges with exactly one solid side (k,) int64, their end nodes (k, 2) int64 ordered with the solid on the left)
    of mesh edges; edges with no solid side are dropped. ValueError for an edge with solid on both sides (the selection
    runs through the solid, or two touching bodies share nodes and are welded)."""
    edges = np.unique(np.asarray(edges, dtype=np.int64))
    pairs = mesh.edge_elements[edges]
    first, second = side_members(pairs, solid)
    welded = first & second
    if welded.any():
        raise ValueError(f'{what}: {int(welded.sum())} of its edges have solid elements on both sides (inside a body, '
                         'or two touching bodies sharing nodes: they are welded). Draw contacting bodies with a void '
                         'clearance (elements of youngs_modulus 0) between them')
    keep = first | second
    edges, pairs, first = edges[keep], pairs[keep], first[keep]
    element = np.where(first, pairs[:, 0], pairs[:, 1]).astype(np.int64)
    ends = mesh.edges[edges].astype(np.int64)
    corners = mesh.triangles[element].astype(np.int64)
    third = corners.sum(axis=1) - ends.sum(axis=1)   # the element's node off the edge
    points = mesh.points
    start, end, inside = points[ends[:, 0]], points[ends[:, 1]], points[third]
    cross = ((end[:, 0] - start[:, 0]) * (inside[:, 1] - start[:, 1])
             - (end[:, 1] - start[:, 1]) * (inside[:, 0] - start[:, 0]))
    ends = np.where((cross < 0.0)[:, None], ends[:, ::-1], ends)
    return edges, ends


def edge_boxes(nodes) -> np.ndarray:
    """(k, 4) [x_min, y_min, x_max, y_max] of edge nodes (k, r, 2)."""
    return np.concatenate([nodes.min(axis=1), nodes.max(axis=1)], axis=1)


def chord_normals(nodes) -> np.ndarray:
    """(k, 2) unit outward normals (t_y, -t_x) / |t| of the chords of oriented edges (nodes (k, r, 2), ends first)."""
    chord = nodes[:, 1] - nodes[:, 0]
    length = np.maximum(np.hypot(chord[:, 0], chord[:, 1]), 1e-300)
    return np.stack([chord[:, 1], -chord[:, 0]], axis=1) / length[:, None]


def candidate_pairs(slave_boxes, master_boxes, slave_normals, master_normals, margin) -> tuple:
    """(slave indices, master indices) int64, sorted by slave then master, of the edge pairs whose boxes lie within
    margin of each other (each inflated by margin / 2: nodes moving up to margin / 2 each keep every pair that can
    touch) and whose normals oppose (n_s . n_m < -FACING)."""
    half = 0.5 * margin
    inflate = np.array([-half, -half, half, half])
    slave, master = slave_boxes + inflate, master_boxes + inflate
    if not (len(slave) and len(master)):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    low = np.minimum(slave[:, :2].min(axis=0), master[:, :2].min(axis=0))
    high = np.maximum(slave[:, 2:].max(axis=0), master[:, 2:].max(axis=0))
    axis = 0 if high[0] - low[0] >= high[1] - low[1] else 1
    other = 1 - axis
    order = np.argsort(master[:, axis], kind='stable')
    sorted_low = master[order, axis]
    widest = float((master[:, axis + 2] - master[:, axis]).max())
    first = np.searchsorted(sorted_low, slave[:, axis] - widest, side='left')
    last = np.searchsorted(sorted_low, slave[:, axis + 2], side='right')
    counts = np.maximum(last - first, 0)
    total = int(counts.sum())
    slave_index = np.repeat(np.arange(len(slave), dtype=np.int64), counts)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    master_index = order[np.repeat(first, counts) + offsets].astype(np.int64)
    keep = ((master[master_index, axis + 2] >= slave[slave_index, axis])
            & (master[master_index, other] <= slave[slave_index, other + 2])
            & (master[master_index, other + 2] >= slave[slave_index, other])
            & (np.einsum('kd,kd->k', slave_normals[slave_index], master_normals[master_index]) < -FACING))
    slave_index, master_index = slave_index[keep], master_index[keep]
    ranked = np.lexsort((master_index, slave_index))
    return slave_index[ranked], master_index[ranked]
