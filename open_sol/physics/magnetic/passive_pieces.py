"""Electrically connected pieces of passive metal (meshed conductors, thin layers, impedance walls) of planar models: in
an applied field each has an applied field v of its own that holds its net current at 0; beside coils a loose piece that
carries a net current is warned of (LoosePieces). Host numpy, scipy inside functions."""
# Why. A planar uniform field fixes A = B_x (y - c_y) - B_y (x - c_x) up to a constant, and E = -j omega A + v counts
# from it. With v = 0 the reference point c drives a net current through every piece of metal whose mean A is not 0: the
# field inside a closed shell stays right (a uniform current sheet has none there), its loss and the field outside are
# wrong by orders of magnitude. A piece in a field that is uniform along z has open ends, so its net current is 0 and v
# follows from that.
# Which pieces: those of an external_field held on the window edge or applied beside infinite elements. Left as they are:
# - a piece reaching an A = 0 line on the window edge (an odd plane: its image carries the return current) or a
#   fixed_potential region (the user set its level);
# - beside a bem_exterior, where A counts from the return distance and a net current has a return path (a warning);
# - without an applied field: A counts from the A = 0 walls, which close the circuit (LoosePieces warns).
# Pieces touching in one node are one piece (the two sides of a sheet without conductivity are not joined through it).
# Solid coils / solid conductors have their own v and split pieces.
# LoosePieces: metal beside coils in a window with an A = 0 edge, without an applied field. Its net current returns
# through that edge: right for a return conductor, wrong for a shield or a core with open ends. Which one is meant the
# model cannot tell, so the run says it, judged on the solution: |net current| / int |J| dA > LOOSE_SHARE (1: all flows
# one way, 0: what flows out comes back in the piece). In a thin strip with J = J_0 + J_1 s the net part adds 3 J_0^2 /
# J_1^2 to the loss, J_0 / J_1 = share / 2 for small shares: 0.1 is below 1 % of the loss. Not judged: pieces at
# the window edge (a return conductor or its image), at a held region, and windows without an A = 0 edge (Ampere's law
# on the faces sets the sum of the currents).
from dataclasses import dataclass

import numpy as np

from .h_common import row_labels

ZERO_SHARE = 1e-9   # |A| below this share of the largest held value counts as 0 on the window edge
LOOSE_SHARE = 0.1          # |net current| / int |J| dA of a loose piece above which a run warns (header)
LOOSE_ROUND_OFF = 1e-9     # net currents below this share of the coils' and of the pieces' current are 0
LOOSE_NAMED = 3            # pieces a warning names
# the setting of each type that holds a piece at net current 0
AC_CURE = "a 'coil' feature over each (conductor 'solid', drive 'current', current 0)"
TRANSIENT_CURE = "a 'solid_conductor' feature over each (drive 'current', current 0)"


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
    ends = window_edge_nodes(mesh, window)
    marked = np.zeros(mesh.n_points, dtype=bool)
    marked[ends[zero[ends].all(axis=1)].ravel()] = True
    return marked


def window_edge_nodes(mesh, window) -> np.ndarray:
    """(k, 2) end nodes of the mesh edges on the boundary of the window (host bool per element)."""
    pairs = mesh.edge_elements.astype(np.int64)
    return mesh.edges[((pairs >= 0) & window[np.maximum(pairs, 0)]).sum(axis=1) == 1]


def isolated_numbers(element_dofs, edge_dofs, stopped) -> tuple:
    """(piece number per row, -1 for a piece that holds a stopped row (host bool per row), count) of the metal elements'
    dofs (m, k), then the sheet / wall edges' (n, k'), joined where they share a dof."""
    width = max(element_dofs.shape[1], edge_dofs.shape[1])
    rows = np.concatenate([np.pad(dofs, ((0, 0), (0, width - dofs.shape[1])), mode='edge')
                           for dofs in (element_dofs, edge_dofs)])
    if not rows.size:
        return np.zeros(0, dtype=np.int64), 0
    labels, count = row_labels(rows)
    isolated = np.bincount(labels, stopped, minlength=count) == 0
    return np.where(isolated, np.cumsum(isolated) - 1, -1)[labels], int(isolated.sum())


def passive_pieces(mesh, elements, element_dofs, edges, edge_dofs, stopped) -> PassivePieces | None:
    """PassivePieces of the metal elements (ids) and conducting sheet / wall edges (ids) with the dofs (m, k) each has,
    joined where they share one, without the pieces touching a stopped node (host bool per mesh node); None without
    any."""
    ends = np.concatenate([stopped[mesh.triangles[elements]].any(axis=1), stopped[mesh.edges[edges]].any(axis=1)])
    numbers, count = isolated_numbers(element_dofs, edge_dofs, ends)
    if not count:
        return None
    element_piece = np.full(mesh.n_elements, -1, dtype=np.int64)
    edge_piece = np.full(mesh.edges.shape[0], -1, dtype=np.int64)
    element_piece[elements], edge_piece[edges] = numbers[:elements.size], numbers[elements.size:]
    return PassivePieces(count, element_piece, edge_piece)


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


class LoosePieces:
    """Loose metal beside coils (header): piece number per row (elements or cells, then sheet / wall edges; -1: none),
    the rows' places (m, 2) [m], which rows are sheets; the largest net current and int |J| dA of each piece and of the
    coils over what was added (the steps of a run, the harmonics of a period, one phasor solution)."""

    def __init__(self, numbers, count, points, sheets):
        self.numbers, self.count = numbers, int(count)
        self._rows = np.flatnonzero(numbers >= 0)
        self._pieces = numbers[self._rows]
        self._low, self._high = np.full((self.count, 2), np.inf), np.full((self.count, 2), -np.inf)
        np.minimum.at(self._low, self._pieces, points[self._rows])
        np.maximum.at(self._high, self._pieces, points[self._rows])
        self._sheets = np.bincount(self._pieces, sheets[self._rows], minlength=self.count) > 0
        self.clear()

    def clear(self) -> None:
        self.net, self.gross, self.coil = np.zeros(self.count), np.zeros(self.count), 0.0

    def add(self, currents, coil_currents) -> None:
        """currents: (m,) current of every row [A] (real, or a complex peak phasor); coil_currents: current x turns of
        each coil and solid conductor."""
        values = currents[self._rows]
        net = np.bincount(self._pieces, values.real, minlength=self.count)
        if np.iscomplexobj(values):
            net = np.hypot(net, np.bincount(self._pieces, values.imag, minlength=self.count))
        np.maximum(self.net, np.abs(net), out=self.net)
        np.maximum(self.gross, np.bincount(self._pieces, np.abs(values), minlength=self.count), out=self.gross)
        self.coil = max([self.coil, *(abs(current) for current in coil_currents)])

    def warning(self, label, cure):
        """Text naming the pieces whose net current is more than LOOSE_SHARE of the current that flows in them, the
        largest first; None without one. cure: the setting that holds a piece at net current 0."""
        floor = LOOSE_ROUND_OFF * max(self.coil, float(self.gross.max(initial=0.0)))
        found = np.flatnonzero((self.net > LOOSE_SHARE * self.gross) & (self.net > floor))
        if not found.size:
            return None
        found = found[np.argsort(-self.net[found], kind='stable')]
        named = []
        for piece in found[:LOOSE_NAMED]:
            x, y = 0.5 * (self._low[piece] + self._high[piece])
            of_coil = f'{100.0 * self.net[piece] / self.coil:.3g} % of the largest coil current x turns, ' if \
                self.coil > 0.0 else ''
            named.append(f'{self.net[piece]:.4g} A in the piece around ({x:.4g}, {y:.4g}) m ({of_coil}'
                         f'{100.0 * self.net[piece] / self.gross[piece]:.3g} % of the current that flows in it)')
        if found.size > LOOSE_NAMED:
            named.append(f'{found.size - LOOSE_NAMED} more')
        sheets = (' A thin layer or impedance boundary has no such setting: draw it as meshed metal.'
                  if self._sheets[found].any() else '')
        return (f"{label}: metal without a drive of its own carries a net current (peak): {'; '.join(named)}. It "
                'returns through the A = 0 edge of the window, as if the piece were joined there at its far ends: right for a '
                f'return conductor, wrong for metal with open ends (a shield, a core, a magnet). For those add {cure}: '
                f'its net current is then 0.{sheets}')
