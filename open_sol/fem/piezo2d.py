"""Piezoelectric coupling of a vector Lagrange displacement (the solid map) with a scalar potential on the full map of
the same triangle mesh and order: K_uphi = int B^T e^T grad N, K_phiphi = int grad N . eps grad N, the prestress of e^T
grad phi, the polarisation load and the potential gradient at reference points. Host numpy, scipy inside functions."""
# Strain rows, B, ring weights (whole rings, dV = 2 pi r dA) and the PML stretch (gradients / s_i, weights x s_x s_y, x
# r~ / r axisymmetric; unconjugated, complex symmetric) are fem.elasticity's own helpers, so K_uphi and K_phiphi pair
# with K_uu and the stress load. The solid map numbers the dofs of its elements only, the full map every mesh element
# (row = mesh element). piezo (n_elements, 2, k): e_iJ over the Voigt rows J of fem.elasticity (planar xx, yy, g;
# axisymmetric rr, zz, tt, g), i = the in-plane field components; permittivity (n_elements, 2, 2) [F/m].
import numpy as np

from .assembly import _tensor_blocks, _to_csr, append_blocks
from .elasticity import (COMPONENTS, _append_blocks, _geometric_blocks, _groups, _operator_at, _stretch_degree,
                         _stretched, _weights, strain_rows, vector_dofs)
from .elements import element_geometry, lagrange_basis, physical_gradients
from .fixed_pattern import scatter_add


def _check_maps(solid_dofs, full_dofs) -> None:
    if solid_dofs.mesh is not full_dofs.mesh or solid_dofs.order != full_dofs.order:
        raise ValueError('piezo2d: the displacement and potential maps must share mesh and order')
    _check_full(full_dofs)


def _check_full(full_dofs) -> None:
    if len(full_dofs.elements) != full_dofs.mesh.n_elements:
        raise ValueError('piezo2d: the potential map must hold every mesh element')


def _planar_degree(dofs, stretch) -> int:
    return max(2 * dofs.order - 2, 2) + _stretch_degree(stretch)


def _gradients_at(dofs, positions, rule, axisymmetric, stretch=None, radial_ratio=None):
    """(basis (q, n), (stretched) gradients (m, q, n, 2), weights (m, q), points) of the map's elements at positions."""
    elements = dofs.elements[positions]
    geometry = element_geometry(dofs.mesh, elements, rule.points, dofs.geometry_order)
    basis, reference_gradients = lagrange_basis(dofs.order, rule.points)
    gradients, weights, points = _stretched(geometry, physical_gradients(reference_gradients, geometry.inverse),
                                            _weights(geometry, rule, axisymmetric), elements, stretch, radial_ratio,
                                            axisymmetric)
    return basis, gradients, weights, points


def assemble_piezo_coupling(solid_dofs, full_dofs, piezo, *, axisymmetric=False, stretch=None, radial_ratio=None):
    """CSR (2 n_solid, n_full) K_uphi = int B^T e^T grad N dV over the solid map's elements (planar per m of depth)."""
    _check_maps(solid_dofs, full_dofs)
    piezo = np.asarray(piezo, dtype=np.float64)
    expected = (solid_dofs.mesh.n_elements, COMPONENTS, strain_rows(axisymmetric))
    if piezo.shape != expected:
        raise ValueError(f'piezo has shape {piezo.shape}, expected {expected}')
    rows, cols, values = [], [], []
    for positions, rule in _groups(solid_dofs, axisymmetric, _planar_degree(solid_dofs, stretch)):
        elements = solid_dofs.elements[positions]
        _, operator, weights = _operator_at(solid_dofs, positions, rule, axisymmetric, stretch, radial_ratio)
        _, gradients, _, _ = _gradients_at(solid_dofs, positions, rule, axisymmetric, stretch, radial_ratio)
        stress = np.matmul(piezo[elements].swapaxes(1, 2)[:, None], gradients.swapaxes(-1, -2))   # e^T grad N (k, n)
        count = len(positions)
        left = (operator * weights[:, :, None, None]).reshape(count, -1, operator.shape[-1])
        blocks = left.transpose(0, 2, 1) @ stress.reshape(count, -1, stress.shape[-1])
        append_blocks(rows, cols, values, vector_dofs(solid_dofs.element_dofs[positions]), blocks,
                      full_dofs.element_dofs[elements])
    return _to_csr(rows, cols, values, (COMPONENTS * solid_dofs.n_dofs, full_dofs.n_dofs))


def assemble_dielectric(full_dofs, permittivity, elements, *, axisymmetric=False, stretch=None, radial_ratio=None):
    """CSR (n_full, n_full) K_phiphi = int grad N . eps grad N dV over the mesh elements under the bool mask."""
    _check_full(full_dofs)
    permittivity = np.asarray(permittivity, dtype=np.float64)
    elements = np.asarray(elements, dtype=bool)
    if permittivity.shape != (full_dofs.mesh.n_elements, 2, 2):
        raise ValueError(f'permittivity has shape {permittivity.shape}, expected ({full_dofs.mesh.n_elements}, 2, 2)')
    rows, cols, values = [], [], []
    for positions, rule in _groups(full_dofs, axisymmetric, _planar_degree(full_dofs, stretch)):
        positions = positions[elements[full_dofs.elements[positions]]]
        if not positions.size:
            continue
        _, gradients, weights, _ = _gradients_at(full_dofs, positions, rule, axisymmetric, stretch, radial_ratio)
        blocks = _tensor_blocks(gradients, gradients, permittivity[full_dofs.elements[positions]][:, None], weights)
        append_blocks(rows, cols, values, full_dofs.element_dofs[positions], blocks)
    return _to_csr(rows, cols, values, (full_dofs.n_dofs, full_dofs.n_dofs))


def assemble_potential_prestress(solid_dofs, full_dofs, piezo, potential, *, axisymmetric=False, stretch=None,
                                 radial_ratio=None):
    """CSR (2 n_solid, 2 n_solid) geometric stiffness of the stress e^T grad phi (= -e^T E) of a nodal potential
    (n_full,): the electric part of a piezoelectric prestress, added to assemble_geometric_stiffness of the elastic
    one (K_sigma is linear in the stress); with a PML the stress is evaluated unstretched, as there."""
    _check_maps(solid_dofs, full_dofs)
    piezo = np.asarray(piezo, dtype=np.float64)
    potential = np.asarray(potential, dtype=np.float64)
    n_vector = COMPONENTS * solid_dofs.n_dofs
    degree = max(3 * solid_dofs.order - 3, 2) + _stretch_degree(stretch)
    rows, cols, values = [], [], []
    for positions, rule in _groups(solid_dofs, axisymmetric, degree):
        elements = solid_dofs.elements[positions]
        _, plain, _, _ = _gradients_at(solid_dofs, positions, rule, axisymmetric)
        slope = np.einsum('mqnd,mn->mqd', plain, potential[full_dofs.element_dofs[elements]])
        stress = np.einsum('mik,mqi->mqk', piezo[elements], slope)
        basis, gradients, weights, points = _gradients_at(solid_dofs, positions, rule, axisymmetric, stretch,
                                                          radial_ratio)
        _append_blocks(rows, cols, values, solid_dofs, positions,
                       _geometric_blocks(basis, gradients, points, stress, weights, axisymmetric))
    return _to_csr(rows, cols, values, (n_vector, n_vector))


def assemble_polarisation_load(full_dofs, polarisation, *, axisymmetric=False) -> np.ndarray:
    """Vector (n_full,) -int grad N . P dV of a polarisation (n_elements, 2) [C/m^2] constant per mesh element."""
    _check_full(full_dofs)
    polarisation = np.asarray(polarisation, dtype=np.float64)
    result = np.zeros(full_dofs.n_dofs)
    charged = polarisation.any(axis=1)
    for positions, rule in _groups(full_dofs, axisymmetric, _planar_degree(full_dofs, None)):
        positions = positions[charged[full_dofs.elements[positions]]]
        if not positions.size:
            continue
        _, gradients, weights, _ = _gradients_at(full_dofs, positions, rule, axisymmetric)
        local = -np.einsum('mqnd,md,mq->mn', gradients, polarisation[full_dofs.elements[positions]], weights)
        scatter_add(result, full_dofs.element_dofs[positions], local)
    return result


def potential_gradients(full_dofs, potential, elements, reference_points) -> tuple:
    """(phi (m, q), grad phi (m, q, 2)) of a real or complex nodal potential in mesh elements (int64 (m,)) at reference
    points (q, 2)."""
    basis, reference_gradients = lagrange_basis(full_dofs.order, np.asarray(reference_points, dtype=np.float64))
    elements = np.asarray(elements, dtype=np.int64)
    geometry = element_geometry(full_dofs.mesh, elements, reference_points, full_dofs.geometry_order)
    local = np.asarray(potential)[full_dofs.element_dofs[elements]]
    return (np.einsum('qn,mn->mq', basis, local),
            np.einsum('mqnd,mn->mqd', physical_gradients(reference_gradients, geometry.inverse), local))
