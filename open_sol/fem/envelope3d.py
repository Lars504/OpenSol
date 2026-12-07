"""Beam-envelope element blocks of the Nedelec curl-curl on a TetrahedronMesh: the terms the substitution E = A
exp(-j k . x) (a constant real wave vector k) adds to the curl-curl blocks, so the slowly varying envelope A is solved
on a mesh much coarser than the wavelength along k. Host numpy."""
# Weak form (exp(+j omega t), unconjugated Galerkin of the full-field system with trial A e^{-j k.x} and test
# W e^{+j k.x}: the exponentials cancel pointwise, so mass, surface and port terms keep their full-field blocks):
#   int (curl A - j k x A) . nu (curl W + j k x W) dV = K + j (G - G^T) + C
#   G_ij = int curl W_j . nu (k x W_i) dV,  C_ij = int (k x W_j) . nu (k x W_i) dV   (i test, j trial)
# with nu the diagonal 1 / mu (PML: nu / Lambda) of the curl blocks. envelope_blocks_3d returns j (G - G^T) + C per
# element, to be added to the curl blocks of the same elements (fem.assembly3d.nedelec_blocks_3d) before the sparse
# sum. G - G^T is antisymmetric: with real nu and k the sum K + j (G - G^T) + C is Hermitian, not complex symmetric,
# so the driven factor is a general LU (A^T = A only for k = 0).
# Maps per point: physical vectors J^-T v, physical curls J c / det J (the module convention of fem.assembly3d). For
# an element-constant nu on a straight element the 3 x 3 tensors are per element and meet rule-summed reference
# products (one GEMM per chunk); a callable nu (PML stretch) or a curved element (fem.curved3d P2 map) takes per-point
# tensors against per-point reference products.
import functools

import numpy as np

from .assembly3d import (CHUNK_ELEMENTS, CURVED_EXTRA_DEGREE, _PAIR_FIRST, _PAIR_SECOND, _element_list,
                         _nedelec_pair_products, _nedelec_point_products, coefficient_at, element_chunks_3d)
from .elements3d import nedelec_basis_3d
from .quadrature3d import TETRAHEDRON_MAX_DEGREE, tetrahedron_rule


def cross_matrix(vector) -> np.ndarray:
    """(3, 3) float64 [k]_x with [k]_x a = k x a."""
    k_x, k_y, k_z = (float(value) for value in np.asarray(vector, dtype=np.float64).reshape(3))
    return np.array([[0.0, -k_z, k_y], [k_z, 0.0, -k_x], [-k_y, k_x, 0.0]])


@functools.lru_cache(maxsize=None)
def _cross_point_products(order, degree) -> np.ndarray:
    """Read-only (q 9, n n) reference products per point of tetrahedron_rule(degree): row (q, a, b), entry (i, j) =
    curl W_j[a] W_i[b] (no weights)."""
    rule = tetrahedron_rule(degree)
    vectors, curls = nedelec_basis_3d(order, rule.points)   # (q, n, 3) each
    products = np.einsum('qja,qib->qabij', curls, vectors)  # (q, 3, 3, n, n)
    table = np.ascontiguousarray(products.reshape(len(rule.weights) * 9, -1))
    table.flags.writeable = False
    return table


@functools.lru_cache(maxsize=None)
def _cross_pair_products(order, degree) -> np.ndarray:
    """Read-only (9, n n) rule-weighted sums of _cross_point_products (the affine form)."""
    weights = tetrahedron_rule(degree).weights
    table = _cross_point_products(order, degree)
    summed = np.ascontiguousarray(np.einsum('q,qkx->kx', weights, table.reshape(len(weights), 9, -1)))
    summed.flags.writeable = False
    return summed


def _products(tensor, table) -> np.ndarray:
    """(m, k) @ (k, n n) real table: two real GEMMs for a complex tensor."""
    if not np.iscomplexobj(tensor):
        return tensor @ table
    result = np.empty((len(tensor), table.shape[1]), dtype=np.complex128)
    result.real = np.ascontiguousarray(tensor.real) @ table
    result.imag = np.ascontiguousarray(tensor.imag) @ table
    return result


def _tensors(curl_maps, vector_maps, nu, cross, weights) -> tuple:
    """(Q, T) (m, q, 3, 3) weighted per point: Q = w P_c^T diag(nu) [k]_x P_v (the G products), T = w P_v^T [k]_x^T
    diag(nu) [k]_x P_v (the C products, symmetric); maps / nu / weights (m, q, 3, 3) / (m, q, 3) / (m, q)."""
    nu_cross = nu[..., :, None] * cross                                   # diag(nu) [k]_x
    q_tensor = np.einsum('mqca,mqcd,mqdb->mqab', curl_maps, nu_cross, vector_maps)
    middle = np.einsum('ca,mqcb->mqab', cross, nu_cross)                 # [k]_x^T diag(nu) [k]_x
    t_tensor = np.einsum('mqca,mqcd,mqdb->mqab', vector_maps, middle, vector_maps)
    scale = weights[..., None, None]
    return q_tensor * scale, t_tensor * scale


def _blocks(q_tensor, t_tensor, cross_table, mass_table, n_local) -> np.ndarray:
    """(m, n, n) complex128 j (G - G^T) + C of the weighted tensors against reference tables (point or summed)."""
    count = len(q_tensor)
    g_blocks = _products(q_tensor.reshape(count, -1), cross_table).reshape(count, n_local, n_local)
    pairs = t_tensor[..., _PAIR_FIRST, _PAIR_SECOND]                     # (m, q, 6), T symmetric
    c_blocks = _products(pairs.reshape(count, -1), mass_table).reshape(count, n_local, n_local)
    blocks = 1j * (g_blocks - g_blocks.swapaxes(1, 2))
    blocks += c_blocks
    return blocks


def envelope_blocks_3d(dofs, curl_coefficient, wave_vector, elements=None, degree=None) -> tuple:
    """(elements (m,) int64 ascending, blocks (m, n, n) complex128) of the envelope terms j (G - G^T) + C (module
    header) of a Nedelec dof map with the diagonal curl coefficient nu (fem.assembly3d coefficient forms: number,
    per-element values, callable at points) and a real wave vector (3,) [rad/m]; elements / degree as
    fem.assembly3d.nedelec_blocks_3d (same element order, so the blocks add to its curl blocks)."""
    if dofs.family != 'nedelec':
        raise ValueError('envelope_blocks_3d needs a Nedelec dof map')
    wave_vector = np.asarray(wave_vector, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(wave_vector)):
        raise ValueError(f'envelope_blocks_3d: wave vector must be finite [rad/m], got {wave_vector.tolist()}')
    mesh = dofs.mesh
    elements = _element_list(mesh, elements)
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    cross = cross_matrix(wave_vector)
    n_local = dofs.n_local
    blocks = np.empty((len(elements), n_local, n_local), dtype=np.complex128)
    curved = (mesh.curved_elements()[elements] if mesh.edge_midpoints is not None
              else np.zeros(len(elements), dtype=bool))
    straight = np.flatnonzero(~curved)
    if straight.size:
        blocks[straight] = _straight_blocks(dofs, curl_coefficient, cross, elements[straight], rule_degree)
    bent = np.flatnonzero(curved)
    if bent.size:
        blocks[bent] = _curved_blocks(dofs, curl_coefficient, cross, elements[bent],
                                      min(rule_degree + CURVED_EXTRA_DEGREE, TETRAHEDRON_MAX_DEGREE))
    return elements, blocks


def _straight_blocks(dofs, curl_coefficient, cross, elements, rule_degree) -> np.ndarray:
    """Envelope blocks of straight elements: per element tensors for an element-constant coefficient, per point for a
    callable."""
    mesh = dofs.mesh
    rule = tetrahedron_rule(rule_degree)
    pointwise = callable(curl_coefficient)
    if pointwise:
        cross_table = _cross_point_products(dofs.order, rule_degree)
        mass_table = _nedelec_point_products(dofs.order, rule_degree, 'mass')
    else:
        cross_table = _cross_pair_products(dofs.order, rule_degree)
        mass_table = _nedelec_pair_products(dofs.order, rule_degree, 'mass')
    result = np.empty((len(elements), dofs.n_local, dofs.n_local), dtype=np.complex128)
    start = 0
    for chunk, geometry in element_chunks_3d(mesh, elements):
        absolute = np.abs(geometry.determinant)
        curl_maps = (geometry.jacobian / geometry.determinant[:, None, None])[:, None]      # (m, 1, 3, 3)
        vector_maps = geometry.inverse.swapaxes(1, 2)[:, None]                              # J^-T
        if pointwise:
            points = geometry.points(rule.points)
            n_points = len(rule.weights)
            nu = coefficient_at(curl_coefficient, points, chunk, mesh.n_elements, n_points)
            weights = absolute[:, None] * rule.weights[None, :]
            curl_maps = np.broadcast_to(curl_maps, (len(chunk), n_points, 3, 3))
            vector_maps = np.broadcast_to(vector_maps, (len(chunk), n_points, 3, 3))
        else:
            nu = coefficient_at(curl_coefficient, None, chunk, mesh.n_elements, 1)        # (m, 1, 3)
            weights = absolute[:, None]
        q_tensor, t_tensor = _tensors(curl_maps, vector_maps, nu, cross, weights)
        result[start:start + len(chunk)] = _blocks(q_tensor, t_tensor, cross_table, mass_table, dofs.n_local)
        start += len(chunk)
    return result


def _curved_blocks(dofs, curl_coefficient, cross, elements, rule_degree) -> np.ndarray:
    """Envelope blocks of curved elements through their P2 map (fem.curved3d), per rule point."""
    from .curved3d import p2_geometry
    mesh = dofs.mesh
    rule = tetrahedron_rule(rule_degree)
    n_points = len(rule.weights)
    cross_table = _cross_point_products(dofs.order, rule_degree)
    mass_table = _nedelec_point_products(dofs.order, rule_degree, 'mass')
    result = np.empty((len(elements), dofs.n_local, dofs.n_local), dtype=np.complex128)
    for start in range(0, len(elements), CHUNK_ELEMENTS):
        chunk = elements[start:start + CHUNK_ELEMENTS]
        points, jacobian, determinant, inverse = p2_geometry(mesh, chunk, rule.points)
        weights = np.abs(determinant) * rule.weights[None, :]
        nu = coefficient_at(curl_coefficient, points, chunk, mesh.n_elements, n_points)
        q_tensor, t_tensor = _tensors(jacobian / determinant[..., None, None], inverse.swapaxes(-1, -2), nu, cross,
                                      weights)
        result[start:start + len(chunk)] = _blocks(q_tensor, t_tensor, cross_table, mass_table, dofs.n_local)
    return result
