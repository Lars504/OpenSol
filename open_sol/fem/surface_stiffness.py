"""Tangential (surface) stiffness of thin conducting shells on element meshes: int_S h grad_t u . grad_t v dS of the
Lagrange P1 / P2 traces on mesh facets (2D edges: d/ds along the edge, x r axisymmetric per radian; 3D triangular
faces: the surface gradient, fem.assembly3d.face_stiffness_blocks_3d). shell_traces picks the trace(s) each facet's
shell term acts on (the solved elements beside it; a carrier element where none is solved); shell_matrix assembles
the host CSR; shell_facet_power / shell_element_power give the per-facet quadratic form and its share per element
(a surface loss put into the elements beside the shell). Host numpy, scipy inside functions."""
# Conventions:
# - Coefficient h [unknown flux per unit gradient x length]: a sheet conductance sigma d [S] (currents), eps0 eps d
#   [F] (electrostatics), their complex sum (AC), the sum over the layers of a layered shell; a number (real or
#   complex), one per mesh facet (n_facets,) or a callable f(points (k, q, d), facets (k,)) -> (k, q).
# - Traces (shell_traces): per facet the elements beside it that carry the unknown (`solved`): one solved side -> its
#   trace; two solved sides -> both (unsplit dofs: the same trace, the block once; dofs doubled by an interface layer
#   (fem.interface_layers) on the facet: a film whose potential is linear across its thickness, the blocks
#   [[K / 3, K / 6], [K / 6, K / 3]] over the two traces, which sum to K for equal traces); no solved side -> the first
#   `allowed` element of the map beside it (the carrier: an insulator under a shell; 2D diffusion systems add it to
#   the active map). A facet with no allowed map element raises.
# - Pattern: explicit zeros kept (_to_csr), so one facet set and map give one pattern whatever h.
from dataclasses import dataclass

import numpy as np

from .assembly import _to_csr, append_blocks
from .interface_layers import _coefficient_on, edge_trace_rule, facet_trace_dofs


@dataclass(frozen=True, eq=False)
class ShellTraces:
    """Traces of a shell's facets on one dof map (shell_traces): first / second (k, n) trace dofs in trace order (equal
    where the facet has one trace), elements (k, 2) int64 the element each trace is read from (second -1 when one),
    doubled (k,) bool the two traces differ (split dofs), carrier (k,) bool no solved element beside the facet."""
    facets: np.ndarray
    first: np.ndarray
    second: np.ndarray
    elements: np.ndarray
    doubled: np.ndarray
    carrier: np.ndarray

    def dofs(self) -> np.ndarray:
        """Sorted int64 dofs of every trace."""
        return np.unique(np.concatenate([self.first.ravel(), self.second[self.doubled].ravel()]))


def _three_d(mesh) -> bool:
    return mesh.points.shape[1] == 3


def facet_sides(mesh, facets) -> np.ndarray:
    """(k, 2) int64 elements beside mesh facets (2D edge_elements, 3D face_elements; -1: none)."""
    table = mesh.face_elements if _three_d(mesh) else mesh.edge_elements
    return table[np.asarray(facets, dtype=np.int64)].astype(np.int64)


def shell_carriers(mesh, facets, solved, allowed) -> np.ndarray:
    """Int64 (k,) element of each facet a shell term reads its trace from when no `solved` element (bool per element)
    lies beside it: the first `allowed` one (bool per element; -1 where a solved one exists). ValueError when a facet
    has neither (no allowed element beside it)."""
    pairs = facet_sides(mesh, facets)
    safe = np.maximum(pairs, 0)
    valid = (pairs >= 0) & np.asarray(allowed, dtype=bool)[safe]
    solved_side = valid & np.asarray(solved, dtype=bool)[safe]
    if not valid.any(axis=1).all():
        raise ValueError(f'shell: {int((~valid.any(axis=1)).sum())} shell facet(s) have no element of the solved '
                         'region beside them (outside the window): keep shells on boundaries of the modelled region')
    carrier = np.where(valid[:, 0], pairs[:, 0], pairs[:, 1])
    return np.where(solved_side.any(axis=1), -1, carrier)


def shell_traces(dofs, facets, solved, allowed=None) -> ShellTraces:
    """ShellTraces of mesh facets (2D edges / 3D faces) on a Lagrange P1 / P2 map (a 2D DofMap whose elements hold
    every carrier, or a full-mesh DofMap3D): module header. solved / allowed: bool per mesh element (allowed None:
    every map element)."""
    mesh = dofs.mesh
    facets = np.unique(np.asarray(facets, dtype=np.int64))
    pairs = facet_sides(mesh, facets)
    safe = np.maximum(pairs, 0)
    in_map = np.ones(mesh.n_elements, dtype=bool) if _three_d(mesh) else dofs.element_position >= 0
    allowed = in_map if allowed is None else in_map & np.asarray(allowed, dtype=bool)
    valid = (pairs >= 0) & allowed[safe]
    solved_side = valid & np.asarray(solved, dtype=bool)[safe]
    if not valid.any(axis=1).all():
        raise ValueError(f'shell: {int((~valid.any(axis=1)).sum())} shell facet(s) have no element of the map beside '
                         'them (a 2D map must hold the carriers: shell_carriers)')
    two = solved_side.all(axis=1)
    first_elements = np.where(solved_side[:, 0], pairs[:, 0],
                              np.where(solved_side[:, 1], pairs[:, 1], np.where(valid[:, 0], pairs[:, 0], pairs[:, 1])))
    first = facet_trace_dofs(dofs, facets, first_elements)
    second = first.copy()
    if two.any():
        second[two] = facet_trace_dofs(dofs, facets[two], pairs[two, 1])
    elements = np.stack([first_elements, np.where(two, pairs[:, 1], -1)], axis=1)
    return ShellTraces(facets, first, second, elements, (first != second).any(axis=1), ~solved_side.any(axis=1))


def facet_stiffness_blocks(dofs, facets, coefficient=1.0, *, axisymmetric=False) -> np.ndarray:
    """(k, n, n) int_facet h grad_t phi_i . grad_t phi_j dS of the facet traces in trace order (facet_trace_dofs): 2D
    the edge rule of fem.interface_layers (d/ds; x r axisymmetric, per radian), 3D face_stiffness_blocks_3d;
    coefficient: module header (complex allowed)."""
    facets = np.asarray(facets, dtype=np.int64).reshape(-1)
    if _three_d(dofs.mesh):
        if axisymmetric:
            raise ValueError('facet_stiffness_blocks: axisymmetric is a 2D (r, z) option')
        from .assembly3d import face_stiffness_blocks_3d
        return face_stiffness_blocks_3d(dofs, facets, coefficient)[1]
    _, slopes, weights, points, _ = edge_trace_rule(dofs, facets, axisymmetric, 0)
    weights = weights * _coefficient_on(coefficient, points, facets, dofs.mesh.n_edges, 'shell')
    return np.einsum('kqi,kqj,kq->kij', slopes, slopes, weights)


def _side_blocks(traces, blocks) -> tuple:
    """(dofs (k, 2n), blocks (k, 2n, 2n)) of the doubled facets (the linear-profile film form) and (dofs, blocks) of
    the rest."""
    doubled = traces.doubled
    single = (traces.first[~doubled], blocks[~doubled])
    mass = blocks[doubled]
    film = np.block([[mass / 3.0, mass / 6.0], [mass / 6.0, mass / 3.0]])
    return single, (np.concatenate([traces.first[doubled], traces.second[doubled]], axis=1), film)


def shell_matrix(dofs, traces, blocks):
    """Host CSR (n_dofs, n_dofs) of the shell term on `dofs` from its ShellTraces and facet_stiffness_blocks (module
    header: doubled facets as a linear-profile film); explicit zeros kept (a stable pattern)."""
    rows, columns, values = [], [], []
    for local, block in _side_blocks(traces, blocks):
        if local.shape[0]:
            append_blocks(rows, columns, values, local, block)
    return _to_csr(rows, columns, values, (dofs.n_dofs, dofs.n_dofs))


def shell_facet_power(traces, blocks, values) -> np.ndarray:
    """(k,) float64 Re(conj(u) . K_f u) per facet of the shell term at the dof values `values` (real or complex; the
    facet order of traces)."""
    power = np.zeros(traces.facets.size)
    (single_dofs, single_blocks), (film_dofs, film_blocks) = _side_blocks(traces, blocks)
    for mask, local, block in ((~traces.doubled, single_dofs, single_blocks), (traces.doubled, film_dofs, film_blocks)):
        if local.shape[0]:
            u = values[local]
            power[mask] = np.einsum('ki,kij,kj->k', np.conj(u), block, u).real
    return power


def shell_element_power(traces, facet_power, n_elements) -> np.ndarray:
    """(n_elements,) float64 facet powers put into the elements their traces are read from (a two-sided facet half to
    each side): a surface loss as a volume source in the elements beside the shell."""
    elements = traces.elements
    two = elements[:, 1] >= 0
    share = np.where(two, 0.5, 1.0) * facet_power
    power = np.bincount(elements[:, 0], weights=share, minlength=int(n_elements))
    if two.any():
        power += np.bincount(elements[two, 1], weights=share[two], minlength=int(n_elements))
    return power


__all__ = ('ShellTraces', 'facet_sides', 'facet_stiffness_blocks', 'shell_carriers', 'shell_element_power',
           'shell_facet_power', 'shell_matrix', 'shell_traces')
