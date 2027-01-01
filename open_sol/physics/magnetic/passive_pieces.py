"""Electrically connected pieces of passive metal (meshed conductors, thin layers, impedance walls) in a planar applied
field: each has an applied field v of its own that holds its net current at 0. Host numpy, scipy inside functions."""
# Why. A planar uniform field fixes A = B_x (y - c_y) - B_y (x - c_x) up to a constant, and E = -j omega A + v counts
# from it. With v = 0 the reference point c drives a net current through every piece of metal whose mean A is not 0: the
# field inside a closed shell stays right (a uniform current sheet has none there), its loss and the field outside are
# wrong by orders of magnitude. A piece in a field that is uniform along z has open ends, so its net current is 0 and v
# follows from that.
# Which pieces: those of an external_field held on the window edge or applied beside infinite elements. Left as they are:
# - a piece reaching an A = 0 line on the window edge (an odd plane: its image carries the return current) or a
#   fixed_potential region (the user set its level);
# - beside a bem_exterior, where A counts from the return distance and a net current has a return path (a warning);
# - without an applied field: A counts from the A = 0 walls, which close the circuit.
# Pieces touching in one node are one piece (the two sides of a sheet without conductivity are not joined through it).
# Solid coils / solid conductors have their own v and split pieces.
from dataclasses import dataclass

import numpy as np

from .h_common import row_labels

ZERO_SHARE = 1e-9   # |A| below this share of the largest held value counts as 0 on the window edge


@dataclass(frozen=True, eq=False)
class PassivePieces:
    """Piece number per mesh element and per mesh edge (sheets, walls), -1 outside the isolated pieces."""
    count: int
    elements: np.ndarray
    edges: np.ndarray


def image_nodes(mesh, window, held_nodes, held_values) -> np.ndarray:
    """Host bool per mesh node: on a window-boundary edge whose two ends are held (bool held_nodes) at A = 0 (a whole
    edge: one node where a slanted field's A crosses 0 is no mirror line)."""
    scale = float(np.abs(held_values).max(initial=0.0))
    zero = held_nodes & (np.abs(held_values) <= ZERO_SHARE * scale)
    pairs = mesh.edge_elements.astype(np.int64)
    boundary = ((pairs >= 0) & window[np.maximum(pairs, 0)]).sum(axis=1) == 1
    ends = mesh.edges[boundary]
    marked = np.zeros(mesh.n_points, dtype=bool)
    marked[ends[zero[ends].all(axis=1)].ravel()] = True
    return marked


def passive_pieces(mesh, elements, element_dofs, edges, edge_dofs, stopped) -> PassivePieces | None:
    """PassivePieces of the metal elements (ids) and conducting sheet / wall edges (ids) with the dofs (m, k) each has,
    joined where they share one, without the pieces touching a stopped node (host bool per mesh node); None without
    any."""
    width = max(element_dofs.shape[1], edge_dofs.shape[1])
    rows = np.concatenate([np.pad(dofs, ((0, 0), (0, width - dofs.shape[1])), mode='edge')
                           for dofs in (element_dofs, edge_dofs)])
    if not rows.size:
        return None
    labels, count = row_labels(rows)
    ends = np.concatenate([stopped[mesh.triangles[elements]].any(axis=1), stopped[mesh.edges[edges]].any(axis=1)])
    isolated = np.bincount(labels, ends, minlength=count) == 0
    if not isolated.any():
        return None
    numbers = np.where(isolated, np.cumsum(isolated) - 1, -1)[labels]
    element_piece = np.full(mesh.n_elements, -1, dtype=np.int64)
    edge_piece = np.full(mesh.edges.shape[0], -1, dtype=np.int64)
    element_piece[elements], edge_piece[edges] = numbers[:elements.size], numbers[elements.size:]
    return PassivePieces(int(isolated.sum()), element_piece, edge_piece)


def stopped_cells(held, ring, flux, mirror_faces) -> np.ndarray:
    """Host bool (nx, ny): cells of a rectangular grid where a piece meets its image or a held region. held: every held
    cell, ring: those the applied field (B_x, B_y) = flux holds on the window edge, mirror_faces {face: sign of A}."""
    from scipy.ndimage import binary_dilation
    stopped = binary_dilation(held & ~ring)
    layers = {'x_lo': (slice(0, 2), slice(None)), 'x_hi': (slice(-1, None), slice(None)),
              'y_lo': (slice(None), slice(0, 2)), 'y_hi': (slice(None), slice(-1, None))}
    for face, layer in layers.items():
        # a field along a held lower face: A = 0 on it (the reference point is the lower corner off the mirror planes)
        corner = face.endswith('lo') and not {face, f'{face[0]}_hi'} & set(mirror_faces)
        if mirror_faces.get(face, 1) < 0 or (corner and flux['xy'.index(face[0])] == 0.0):
            stopped[layer] = True
    return stopped


def passive_cells(metal, stopped) -> tuple:
    """(piece number per cell of a rectangular grid, -1 outside; count) of the metal cells (host bool (nx, ny)) joined
    through faces, without the pieces that hold a stopped cell."""
    from scipy.ndimage import label
    labels, count = label(metal)
    isolated = np.ones(count + 1, dtype=bool)
    isolated[0] = False
    isolated[labels[stopped & metal]] = False
    return np.where(isolated, np.cumsum(isolated) - 1, -1)[labels], int(isolated.sum())
