"""Rule-point loops of the step post-processing of magnetic_fields_transient_3d (solver_transient_fem3d._publish) as host
twins on straight tetrahedra: step_fields (B, its change over the step, H = nu B, E, positions at the rule points) and
step_integrals (the element integrals of B, J, J x B, r x (J x B), |H|, the energy density, the ohmic loss and H . dB).
Between the two calls the solver replaces H on saturating / hysteretic elements and adds v x B on moving conductors. Host
float64: numba (elements in parallel), numpy in short runs (the two forms share their arguments)."""
import functools
import sys

import numpy as np

from ...core.kernels import host_twin
from ...fem.elements3d import nedelec_basis_3d
from ...fem.quadrature3d import tetrahedron_rule

# columns of the step_integrals table (m, N_INTEGRALS)
VOLUME = 0
FLUX, CURRENT, FORCE, MOMENT = slice(1, 4), slice(4, 7), slice(7, 10), slice(10, 13)   # B, J, J x B, r x (J x B)
FIELD_MAGNITUDE, ENERGY, LOSS, RIGHT_WORK = 13, 14, 15, 16                              # |H|, w, sigma |E|^2, H . dB
N_INTEGRALS = 17
_COLD_POINTS = 1_000_000   # rule points by the numpy forms (~1 us each) after which a run imports numba for the twins


@functools.lru_cache(maxsize=8)
def rule_basis(order, degree) -> tuple:
    """(tetrahedron_rule(degree), reference vectors (q, n, 3), reference curls (q, n, 3)) of the Nedelec basis at its
    points, kept (read only)."""
    rule = tetrahedron_rule(degree)
    return (rule, *nedelec_basis_3d(order, rule.points))


def step_kernels(numpy_points) -> tuple:
    """(step_fields, step_integrals) of a run whose numpy forms did `numpy_points` rule points so far: the numba twins
    once numba is loaded or the numpy passes cost about its import (_COLD_POINTS), else the numpy forms."""
    fields = host_twin('magnetic.transient_step_fields', _step_fields_host, _step_fields_numba)
    integrals = host_twin('magnetic.transient_step_integrals', _step_integrals_host, _step_integrals_numba)
    if 'numba' in sys.modules or numpy_points >= _COLD_POINTS:
        return fields, integrals
    return fields.cpu, integrals.cpu


def _mapped(reference, local, maps) -> np.ndarray:
    """(m, q, 3) sum_n local[m, n] reference[q, n, :] times maps (m, 3, 3)."""
    flat = np.ascontiguousarray(reference.transpose(1, 0, 2)).reshape(local.shape[1], -1)
    rows = np.einsum('mn,nk->mk', local, flat).reshape(local.shape[0], reference.shape[0], 3)
    return np.einsum('mqk,mkc->mqc', rows, maps)


def _step_fields_host(points, tets, element_dofs, rule_points, rule_weights, reference_vectors, reference_curls, values,
                      previous, rate, owners, voltages, gradients, reluctivity, flux, change, field, density, electric,
                      positions, weights) -> None:
    """Fill flux B, change B - B(previous), field nu B, electric -(rate + V grad phi0), positions (m, q, 3), density
    nu |B|^2 / 2 and weights (m, q) of the elements tets (m, 4) / element_dofs (m, n); owners (m,): the solid conductor
    (row of voltages (k,) / gradients (k, n_dofs)) of each element, -1 none; reluctivity (m, 3)."""
    corners = points[tets]
    edges = corners[:, 1:] - corners[:, :1]                                   # rows: the Jacobian's columns
    cofactors = np.stack([np.cross(edges[:, (row + 1) % 3], edges[:, (row + 2) % 3]) for row in range(3)], axis=1)
    determinant = np.einsum('mc,mc->m', edges[:, 0], cofactors[:, 0])
    weights[...] = np.abs(determinant)[:, None] * rule_weights
    positions[...] = corners[:, :1] + np.einsum('qk,mkc->mqc', rule_points, edges)
    curl_maps, vector_maps = edges / determinant[:, None, None], cofactors / determinant[:, None, None]
    latest = values[element_dofs]
    drive = rate[element_dofs]
    for owner in np.unique(owners[owners >= 0]):
        rows = owners == owner
        drive[rows] += voltages[owner] * gradients[owner][element_dofs[rows]]
    flux[...] = _mapped(reference_curls, latest, curl_maps)
    change[...] = _mapped(reference_curls, latest - previous[element_dofs], curl_maps)
    np.negative(_mapped(reference_vectors, drive, vector_maps), out=electric)
    np.multiply(reluctivity[:, None, :], flux, out=field)
    density[...] = 0.5 * np.einsum('mqc,mqc->mq', flux, field)


def _step_fields_numba(numba):
    """_step_fields_host per element (its arguments), elements in parallel."""
    @numba.njit(parallel=True, cache=True)
    def fields(points, tets, element_dofs, rule_points, rule_weights, reference_vectors, reference_curls, values,
               previous, rate, owners, voltages, gradients, reluctivity, flux, change, field, density, electric,
               positions, weights):
        n_points, n_local = reference_vectors.shape[0], reference_vectors.shape[1]
        for prange_row in numba.prange(tets.shape[0]):
            row = np.int64(prange_row)
            edges, cofactors = np.empty((3, 3)), np.empty((3, 3))
            local_values = np.empty((n_local, 3))   # A, its change over the step, dA/dt + V grad phi0
            first = tets[row, 0]
            for corner in range(3):
                for axis in range(3):
                    edges[corner, axis] = points[tets[row, corner + 1], axis] - points[first, axis]
            for corner in range(3):
                one, two = (corner + 1) % 3, (corner + 2) % 3
                cofactors[corner, 0] = edges[one, 1] * edges[two, 2] - edges[one, 2] * edges[two, 1]
                cofactors[corner, 1] = edges[one, 2] * edges[two, 0] - edges[one, 0] * edges[two, 2]
                cofactors[corner, 2] = edges[one, 0] * edges[two, 1] - edges[one, 1] * edges[two, 0]
            determinant = (edges[0, 0] * cofactors[0, 0] + edges[0, 1] * cofactors[0, 1]
                           + edges[0, 2] * cofactors[0, 2])
            owner = owners[row]
            for local in range(n_local):
                dof = element_dofs[row, local]
                local_values[local, 0] = values[dof]
                local_values[local, 1] = values[dof] - previous[dof]
                local_values[local, 2] = rate[dof]
                if owner >= 0:
                    local_values[local, 2] += voltages[owner] * gradients[owner, dof]
            for point in range(n_points):
                weights[row, point] = abs(determinant) * rule_weights[point]
                flux_0 = flux_1 = flux_2 = change_0 = change_1 = change_2 = drive_0 = drive_1 = drive_2 = 0.0
                for local in range(n_local):
                    curl_0, curl_1 = reference_curls[point, local, 0], reference_curls[point, local, 1]
                    curl_2 = reference_curls[point, local, 2]
                    latest, moved, driven = local_values[local, 0], local_values[local, 1], local_values[local, 2]
                    flux_0 += latest * curl_0
                    flux_1 += latest * curl_1
                    flux_2 += latest * curl_2
                    change_0 += moved * curl_0
                    change_1 += moved * curl_1
                    change_2 += moved * curl_2
                    drive_0 += driven * reference_vectors[point, local, 0]
                    drive_1 += driven * reference_vectors[point, local, 1]
                    drive_2 += driven * reference_vectors[point, local, 2]
                energy = 0.0
                for axis in range(3):
                    value = (flux_0 * edges[0, axis] + flux_1 * edges[1, axis] + flux_2 * edges[2, axis]) / determinant
                    flux[row, point, axis] = value
                    field[row, point, axis] = reluctivity[row, axis] * value
                    energy += 0.5 * reluctivity[row, axis] * value * value
                    change[row, point, axis] = (change_0 * edges[0, axis] + change_1 * edges[1, axis]
                                                + change_2 * edges[2, axis]) / determinant
                    electric[row, point, axis] = -(drive_0 * cofactors[0, axis] + drive_1 * cofactors[1, axis]
                                                   + drive_2 * cofactors[2, axis]) / determinant
                    positions[row, point, axis] = (points[first, axis] + rule_points[point, 0] * edges[0, axis]
                                                   + rule_points[point, 1] * edges[1, axis]
                                                   + rule_points[point, 2] * edges[2, axis])
                density[row, point] = energy
    return fields


def _step_integrals_host(flux, change, field, density, electric, positions, weights, sigma, coil_density,
                         integrals) -> None:
    """Fill integrals (m, N_INTEGRALS) (the column constants) from the rule-point fields (m, q, 3), energy density and
    weights (m, q), the diagonal conductivity and the coil current density (m, 3): J = coil_density + sigma E."""
    eddy = sigma[:, None, :] * electric
    current = coil_density[:, None, :] + eddy
    force = np.cross(current, flux)
    integrals[:, VOLUME] = weights.sum(axis=1)
    for columns, vector in ((FLUX, flux), (CURRENT, current), (FORCE, force), (MOMENT, np.cross(positions, force))):
        integrals[:, columns] = np.einsum('mqc,mq->mc', vector, weights)
    magnitude = np.sqrt(np.einsum('mqc,mqc->mq', field, field))
    for column, values in ((FIELD_MAGNITUDE, magnitude), (ENERGY, density),
                           (LOSS, np.einsum('mqc,mqc->mq', electric, eddy)),
                           (RIGHT_WORK, np.einsum('mqc,mqc->mq', field, change))):
        integrals[:, column] = np.einsum('mq,mq->m', values, weights)


def _step_integrals_numba(numba):
    """_step_integrals_host per element (its arguments), elements in parallel."""
    @numba.njit(parallel=True, cache=True)
    def element_integrals(flux, change, field, density, electric, positions, weights, sigma, coil_density, integrals):
        for prange_row in numba.prange(flux.shape[0]):
            row = np.int64(prange_row)
            integrals[row, :] = 0.0
            for point in range(flux.shape[1]):
                weight = weights[row, point]
                flux_0, flux_1, flux_2 = flux[row, point, 0], flux[row, point, 1], flux[row, point, 2]
                eddy_0 = sigma[row, 0] * electric[row, point, 0]
                eddy_1 = sigma[row, 1] * electric[row, point, 1]
                eddy_2 = sigma[row, 2] * electric[row, point, 2]
                current_0, current_1 = coil_density[row, 0] + eddy_0, coil_density[row, 1] + eddy_1
                current_2 = coil_density[row, 2] + eddy_2
                force_0 = current_1 * flux_2 - current_2 * flux_1
                force_1 = current_2 * flux_0 - current_0 * flux_2
                force_2 = current_0 * flux_1 - current_1 * flux_0
                x, y, z = positions[row, point, 0], positions[row, point, 1], positions[row, point, 2]
                field_0, field_1, field_2 = field[row, point, 0], field[row, point, 1], field[row, point, 2]
                integrals[row, 0] += weight
                integrals[row, 1] += weight * flux_0
                integrals[row, 2] += weight * flux_1
                integrals[row, 3] += weight * flux_2
                integrals[row, 4] += weight * current_0
                integrals[row, 5] += weight * current_1
                integrals[row, 6] += weight * current_2
                integrals[row, 7] += weight * force_0
                integrals[row, 8] += weight * force_1
                integrals[row, 9] += weight * force_2
                integrals[row, 10] += weight * (y * force_2 - z * force_1)
                integrals[row, 11] += weight * (z * force_0 - x * force_2)
                integrals[row, 12] += weight * (x * force_1 - y * force_0)
                integrals[row, 13] += weight * np.sqrt(field_0 * field_0 + field_1 * field_1 + field_2 * field_2)
                integrals[row, 14] += weight * density[row, point]
                integrals[row, 15] += weight * (electric[row, point, 0] * eddy_0 + electric[row, point, 1] * eddy_1
                                                + electric[row, point, 2] * eddy_2)
                integrals[row, 16] += weight * (field_0 * change[row, point, 0] + field_1 * change[row, point, 1]
                                                + field_2 * change[row, point, 2])
    return element_integrals
