"""Element loads of vector fields that are linear in each element, given by their values at its corners (n_elements,
d + 1, d): the drives between two scalar Lagrange solutions of order 2, whose gradients are linear in an element
(thermoelectric couplings); triangles and tetrahedra alike, host numpy. On curved elements linear means linear in the
reference coordinates. u and the loads are in the numbering of the dof map, `elements` are sorted mesh element ids."""
from collections import namedtuple

import numpy as np

from .assembly import _element_groups_by_kind, _weights
from .assembly3d import _volume_weights, point_chunks_3d, rule_chunks_3d
from .elements import barycentric, element_geometry, lagrange_basis
from .elements3d import LOCAL_EDGES, barycentric_3d, lagrange_basis_3d, tetrahedron_geometry
from .fixed_pattern import scatter_add

_MIDSIDES = ((1, 2), (2, 0), (0, 1))   # corners beside the midside dofs of a triangle

# One block of elements on a rule: mesh element ids (m,), their dofs (m, n), basis values (q, n) and reference gradients
# (n, q, d), corner weights (q, d + 1), J^-1 (m, 1 or q, d, d), weights x det J (m, q) (x r axisymmetric)
_Block = namedtuple('_Block', 'elements dofs basis gradients corners inverse weights')


def _blocks(dofs, elements, degree, axisymmetric):
    """Yield the _Block tuples of `elements` at the rule of `degree` (curved elements: a higher one)."""
    if dofs.mesh.points.shape[1] == 3:
        for chunk, geometry, rule in rule_chunks_3d(dofs, elements, degree):
            basis, gradients = lagrange_basis_3d(dofs.order, rule.points)
            inverse = geometry.inverse if geometry.inverse.ndim == 4 else geometry.inverse[:, None]
            yield _Block(chunk, dofs.element_dofs[chunk], basis, gradients.swapaxes(0, 1), barycentric_3d(rule.points),
                         inverse, _volume_weights(geometry, rule))
        return
    chosen = np.zeros(len(dofs.elements), dtype=bool)
    chosen[dofs.element_position[elements]] = True
    for positions, rule, curved in _element_groups_by_kind(dofs, degree, chosen):
        chunk = dofs.elements[positions]
        geometry = element_geometry(dofs.mesh, chunk, rule.points, dofs.geometry_order)
        basis, gradients = lagrange_basis(dofs.order, rule.points)
        yield _Block(chunk, dofs.element_dofs[positions], basis, gradients.swapaxes(0, 1), barycentric(rule.points),
                     geometry.inverse if curved else geometry.inverse[:, :1], _weights(geometry, rule, axisymmetric))


def _gradient(local, reference_gradients, inverse) -> np.ndarray:
    """(m, q, d) grad u of the local coefficients (m, n): the reference sum, mapped once per point."""
    n_local, points, d = reference_gradients.shape
    rows = np.einsum('mn,nk->mk', local, reference_gradients.reshape(n_local, -1)).reshape(-1, points, d)
    result = rows[..., 0, None] * inverse[..., 0, :]
    for axis in range(1, d):
        result += rows[..., axis, None] * inverse[..., axis, :]
    return result


def _gradient_test(vector, block) -> np.ndarray:
    """(m, n) int grad phi_n . g of the point values g (m, q, d): g mapped to the reference frame, one small product."""
    inverse, weights = block.inverse, block.weights
    rows = np.empty(vector.shape)
    for axis in range(vector.shape[2]):
        np.einsum('...c,...c->...', vector, inverse[..., axis, :], out=rows[..., axis])
    rows *= weights[..., None]
    n_local = block.gradients.shape[0]
    return np.einsum('mk,nk->mn', rows.reshape(len(rows), -1), block.gradients.reshape(n_local, -1))


def _at_points(vector, block) -> np.ndarray:
    """(m, q, d) values at the rule points of a corner field (n_elements, d + 1, d)."""
    return np.einsum('qk,mkc->mqc', block.corners, vector[block.elements])


def corner_gradients(dofs, u, elements) -> np.ndarray:
    """(n_elements, d + 1, d) grad u at the element corners, 0 off `elements`."""
    mesh = dofs.mesh
    d = mesh.points.shape[1]
    result = np.zeros((mesh.n_elements, d + 1, d))
    reference = np.concatenate([np.zeros((1, d)), np.eye(d)])
    if d == 3:
        gradients = lagrange_basis_3d(dofs.order, reference)[1].swapaxes(0, 1)
        for chunk, geometry in point_chunks_3d(dofs, elements, reference):
            inverse = geometry.inverse if geometry.inverse.ndim == 4 else geometry.inverse[:, None]
            result[chunk] = _gradient(u[dofs.element_dofs[chunk]], gradients, inverse)
        return result
    gradients = lagrange_basis(dofs.order, reference)[1].swapaxes(0, 1)
    inverse = element_geometry(dofs.mesh, elements, reference, dofs.geometry_order).inverse
    result[elements] = _gradient(u[dofs.element_dofs[dofs.element_position[elements]]], gradients, inverse)
    return result


def linear_gradients(dofs, u, elements) -> np.ndarray:
    """(n_elements, d) gradient of the linear interpolant of u (its corner values) on the straight elements, 0 off
    `elements`: grad u as a potential on linear elements can follow it."""
    mesh = dofs.mesh
    d = mesh.points.shape[1]
    if d == 3:
        local, inverse = u[dofs.element_dofs[elements, :4]], tetrahedron_geometry(mesh, elements).inverse
    else:
        local = u[dofs.element_dofs[dofs.element_position[elements], :3]]
        inverse = element_geometry(mesh, elements, np.full((1, 2), 1.0 / 3.0), order=1).inverse[:, 0]
    result = np.zeros((mesh.n_elements, d))
    result[elements] = np.einsum('ma,mac->mc', local[:, 1:] - local[:, :1], inverse)
    return result


def flux_load(dofs, vector, elements, degree, axisymmetric=False) -> np.ndarray:
    """(n_dofs,) int g . grad phi_i of a corner field g."""
    result = np.zeros(dofs.n_dofs)
    for block in _blocks(dofs, elements, degree, axisymmetric):
        scatter_add(result, block.dofs, _gradient_test(_at_points(vector, block), block))
    return result


def flux_integrals(dofs, u, vector, elements, degree, axisymmetric=False) -> tuple:
    """(int g (n_elements, d), int g . grad u (n_elements,)) of a corner field g, 0 off `elements`; the second sums to
    u . flux_load at the same degree."""
    integral, power = np.zeros((dofs.mesh.n_elements, vector.shape[2])), np.zeros(dofs.mesh.n_elements)
    for block in _blocks(dofs, elements, degree, axisymmetric):
        local = u[block.dofs]
        values = _at_points(vector, block)
        integral[block.elements] = np.einsum('mqc,mq->mc', values, block.weights)
        power[block.elements] = np.einsum('mn,mn->m', _gradient_test(values, block), local)
    return integral, power


def carried_load(dofs, u, offset, vector, elements, degree, axisymmetric=False, hats=False, released=False):
    """(n_dofs,) T_i int g . grad phi_i - int m phi_i, T = u + offset, of a corner field g: the flux T g that a
    source-free g carries (Peltier heat, g = S J), m = the element mean of g . grad T, which the element-mean heat
    source J . E holds. int g . grad(T phi_i) with T phi_i interpolated on the dofs: g is source-free against the test
    functions of its own solve only, so a g with one S then adds nothing to T, whatever the offset. hats: g solved on
    linear elements (linear_gradients), so phi_i in the first term and T in m are linear too (order 2: from the corner
    dofs). released: without m, the heat released."""
    result = np.zeros(dofs.n_dofs)
    for block in _blocks(dofs, elements, degree, axisymmetric):
        local = u[block.dofs]
        test = _gradient_test(_at_points(vector, block), block)
        if hats and dofs.order == 2:   # linear hat = its corner function + half of its midside ones
            corners = block.corners.shape[1]
            pairs = LOCAL_EDGES if corners == 4 else _MIDSIDES
            for middle, pair in enumerate(pairs, corners):
                for corner in pair:
                    test[:, corner] += 0.5 * test[:, middle]
            test[:, corners:] = 0.0
        load = test * (offset + local)
        if not released:
            power = np.einsum('mn,mn->m', test, local)
            load -= np.einsum('m,mq,qn->mn', power / block.weights.sum(axis=1), block.weights, block.basis)
        scatter_add(result, block.dofs, load)
    return result


def edge_ends(vertices) -> np.ndarray:
    """(n_edges, 2) local vertices of the edge dofs of a quadratic triangle (vertices 3) or tetrahedron (4), in the
    order of the dofs."""
    return np.array(LOCAL_EDGES if vertices == 4 else _MIDSIDES, dtype=np.int64)
