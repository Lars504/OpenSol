"""Bloch / Floquet unit cells of the 2D solid (solid_mechanics, periodic_x / periodic_y): the periodic identification of
the tensor mesh's Q1 corner nodes or of a triangle Lagrange map as a bloch3d.BlochCell3D (z never periodic), and the
free rigid motions of a body in the plane. Host numpy."""
# The phase convention is bloch3d's (fem.dofs.bloch_master_map): u(x + L) = u(x) e^{-j k L} with exp(+j omega t), every
# component of a node (u_x, u_y, the guided u_z amplitude, phi) shares the node's master and phase, K_r = P^H K P and
# M_r = P^H M P (complex Hermitian; real when every k L is a multiple of pi). Ties between solid and solid only, bodies
# and their rigid motions: bloch3d header.
import numpy as np

from ...fem.dofs import bloch_master_map, bloch_masters
from .bloch3d import BlochCell3D, rigid_rows

AXES_2D = ('x', 'y')
_RANK_TOLERANCE = 1e-9


def _cell(master, phase, periodic, wavenumbers, extents, shift=0.0) -> BlochCell3D:
    """BlochCell3D of 2D masters (phase within 1e-15 of real made real by bloch_master_map; float64 when real)."""
    if not np.any(np.asarray(phase).imag):
        phase = np.ascontiguousarray(np.asarray(phase).real)
    trivial = bool(np.all(phase == 1.0))
    return BlochCell3D(master=master, phase=phase, wavenumbers=(*wavenumbers, 0.0), periodic=(*periodic, False),
                       trivial=trivial, extents=tuple(float(extents[axis]) if axis < 2 and periodic[axis] else 1.0
                                                      for axis in range(3)), shift=shift)


def _checked(periodic, wavenumbers) -> tuple:
    periodic = tuple(bool(value) for value in periodic)
    if len(periodic) != 2 or not any(periodic):
        raise ValueError(f'a 2D Bloch cell needs (periodic_x, periodic_y) with at least one True, got {periodic!r}')
    wavenumbers = tuple(float(value) if periodic[axis] else 0.0 for axis, value in enumerate(wavenumbers))
    if not all(np.isfinite(wavenumbers)):
        raise ValueError(f'bloch_k must be finite wavenumbers [rad/m], got {wavenumbers!r}')
    return periodic, wavenumbers


def tensor_bloch_cell(node_shape, extents, periodic, wavenumbers) -> BlochCell3D:
    """BlochCell3D over the Q1 corner nodes of a tensor window (node = i ny_nodes + j, i along x): the x_hi column
    stands for x_lo, the y_hi row for y_lo (corners chain both), phase e^{-j k L} per crossed period with L = extents
    [m] (the window size along that axis)."""
    periodic, wavenumbers = _checked(periodic, wavenumbers)
    nx_nodes, ny_nodes = (int(count) for count in node_shape)
    nodes = np.arange(nx_nodes * ny_nodes, dtype=np.int64).reshape(nx_nodes, ny_nodes)

    def partners_of(axis):
        partners = np.full(nodes.size, -1, dtype=np.int64)
        if axis == 0:
            partners[nodes[-1, :]] = nodes[0, :]
        else:
            partners[nodes[:, -1]] = nodes[:, 0]
        return partners, None
    master, phase = bloch_master_map(nodes.size, tuple(float(value) for value in extents),
                                     {axis: wavenumbers[axis] for axis in range(2) if periodic[axis]}, partners_of)
    return _cell(master, phase, periodic, wavenumbers, extents)


def triangle_bloch_cell(dofs, periodic, wavenumbers) -> BlochCell3D:
    """BlochCell3D of a Lagrange DofMap of every triangle (fem.dofs.bloch_masters: L = the node extent along the axis;
    a solid's own map: BlochCell3D.on_solid_map); ValueError when the two sides of a periodic axis are meshed
    differently."""
    periodic, wavenumbers = _checked(periodic, wavenumbers)
    master, phase = bloch_masters(dofs, {axis: wavenumbers[axis] for axis in range(2) if periodic[axis]})
    points = dofs.mesh.points
    return _cell(master, phase, periodic, wavenumbers, points.max(axis=0) - points.min(axis=0),
                 dofs.mesh.periodic_shift)


def planar_null_basis(held_x, held_y, winds, centre) -> tuple:
    """(null basis (3, r), centre (2,), scale) of the free rigid motions (two translations, the turn; bloch3d.rigid_rows
    at (x - centre) / scale) of a body whose u_x is held at the points held_x (n, 2) and u_y at held_y (m, 2) (without
    any: about `centre`); winds: it continues into its own image, which excludes the turn."""
    at = np.concatenate([held_x, held_y])
    centre = at.mean(axis=0) if len(at) else np.asarray(centre, dtype=np.float64)
    relative = at - centre
    scale = float(np.abs(relative).max(initial=0.0)) or 1.0
    component = np.repeat([0, 1], [len(held_x), len(held_y)])
    turn = np.zeros((3, 3))   # with two zero rows: three singular vectors always
    turn[0, 2] = float(winds)
    _, singular, right = np.linalg.svd(np.concatenate([rigid_rows(relative / scale, component), turn]),
                                       full_matrices=False)
    rank = int(np.count_nonzero(singular > _RANK_TOLERANCE * max(singular[0], 1e-300)))
    return right[rank:].T, centre, scale


def planar_free_motions(held_x, held_y, winds) -> int:
    """Number (0 - 3) of the free rigid motions of planar_null_basis."""
    return planar_null_basis(held_x, held_y, winds, (0.0, 0.0))[0].shape[1]
