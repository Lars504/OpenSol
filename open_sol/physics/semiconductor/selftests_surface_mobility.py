"""Surface-mobility self-tests of drift_diffusion on host systems (no model run): the Lombardi factor of every face of a
2D tensor plate (with an oxide row), a 3D voxel block and a jittered triangle plate held at a linear potential, against
1 / (1 + mu_b / mu_ac + mu_b / mu_sr) with the normal field and the Lombardi formulas written out here. Registered by
definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_SPACING = 10e-9
_DONORS = 1e23
_N_I = 1.0e16
_MU_N, _MU_P = 0.135, 0.048
_VT = K_B * 300.0 / ELEMENTARY_CHARGE
# silicon Lombardi (B [m/s], C [m^(5/3) V^(-2/3) s^-1], lambda, delta [V/s]): 4.75e7 cm/s, 580 cm^(5/3) V^(-2/3) s^-1
# (1.74e5 / 300 K), 0.125, 5.82e14 cm^2/(V s) for electrons; 9.925e6, 2947, 0.0317, 2.0546e14 for holes
_ELECTRON = (4.75e5, 580.0 * 1e-2 ** (5.0 / 3.0), 0.125, 5.82e14)
_HOLE = (9.925e4, 2947.0 * 1e-2 ** (5.0 / 3.0), 0.0317, 2.0546e14)


def _label():
    return 'drift_diffusion surface mobility selftest'


def _expected(field, mobility, parameters):
    """Lombardi factor mu / mu_b of normal field(s) [V/m] (temperature 300 K, N = _DONORS)."""
    b, c, power, delta = parameters
    field = np.asarray(field, dtype=np.float64)
    safe = np.where(field > 0.0, field, 1.0)
    inverse_ac = np.where(field > 0.0, 1.0 / (b / safe + c * (_DONORS / 1e6) ** power / np.cbrt(safe)), 0.0)
    inverse_sr = field * field / delta
    return 1.0 / (1.0 + mobility * inverse_ac + mobility * inverse_sr)


def _materials(count, semiconductor):
    return {'eps_dc_xx': np.full(count, 11.7), 'eps_dc_yy': np.full(count, 11.7), 'eps_dc_zz': np.full(count, 11.7),
            'n_intrinsic': np.where(semiconductor, _N_I, 0.0), 'mobility_n': np.full(count, _MU_N),
            'mobility_p': np.full(count, _MU_P), 'lifetime_n': np.full(count, 1e-6),
            'lifetime_p': np.full(count, 1e-6), 'radiative_recombination': np.zeros(count)}


def _configure(system, count, semiconductor):
    """Doping, a corner contact, surface_mobility everywhere, inputs set."""
    system.set_surface_mobility(np.ones(count, dtype=bool), _ELECTRON, _HOLE)
    system.add_doping(np.where(semiconductor, _DONORS, 0.0), np.zeros(count))
    contact = np.zeros(count, dtype=bool)
    contact[0] = True
    system.add_contact('corner', contact, 0.0)
    system.set_inputs(_materials(count, semiconductor), np.zeros(count), _VT)


def _factor_errors(system, normal, faces):
    """Largest relative error of both carriers' factors on `faces` against _expected(normal)."""
    errors = []
    for factors, mobility, parameters in ((system.surface_factor_n, _MU_N, _ELECTRON),
                                          (system.surface_factor_p, _MU_P, _HOLE)):
        expected = _expected(normal, mobility, parameters)
        errors.append(float(np.max(np.abs(factors[faces] - expected) / expected)))
    return max(errors)


def _check_surface_mobility(results_by_name):
    """Lombardi factors after _update_surface_mobility at a linear potential: 2D tensor (x faces see |E_y|, y faces
    |E_x|; top row oxide, its faces unselected and factor 1), 3D voxels (the two other components), triangles (|E x t|
    per edge; edges of a non-positive SG weight keep 1)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import DriftDiffusionSystem
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    from .selftests_statistics import _triangle_mesh

    def solver():
        return SparseDirectSolver(back_end='scipy_splu', backend='cpu')

    errors = {}
    field = np.array([2.0e7, 6.0e7, 3.5e7])
    # 2D tensor plate, 7 x 5 cells, top row oxide
    nx, ny = 7, 5
    system = DriftDiffusionSystem(np.full(nx, _SPACING), np.full(ny, _SPACING), label=_label, linear_solver=solver())
    semiconductor = np.broadcast_to(np.arange(ny)[None, :] < ny - 1, (nx, ny))
    _configure(system, nx * ny, semiconductor.ravel())
    centres = (np.arange(max(nx, ny)) + 0.5) * _SPACING
    u = (-(field[0] * centres[:nx, None] + field[1] * centres[None, :ny]) / _VT).ravel()
    system._update_surface_mobility(u)
    selected = semiconductor.ravel()[system.face_lo] & semiconductor.ravel()[system.face_hi]
    normal = np.where(system.face_axis == 0, abs(field[1]), abs(field[0]))
    errors['tensor_2d'] = _factor_errors(system, normal[selected], np.flatnonzero(selected))
    errors['tensor_2d_oxide'] = float(np.max(np.abs(system.surface_factor_n[~selected] - 1.0)))
    # 3D voxels, 5 x 4 x 3
    shape = (5, 4, 3)
    system = DriftDiffusionSystem3D(*(np.full(size, _SPACING) for size in shape), label=_label, linear_solver=solver())
    count = math.prod(shape)
    _configure(system, count, np.ones(count, dtype=bool))
    grids = np.meshgrid(*((np.arange(size) + 0.5) * _SPACING for size in shape), indexing='ij')
    u = (-sum(component * grid for component, grid in zip(field, grids)) / _VT).ravel()
    system._update_surface_mobility(u)
    others = np.array([math.hypot(field[1], field[2]), math.hypot(field[0], field[2]), math.hypot(field[0], field[1])])
    errors['tensor_3d'] = _factor_errors(system, others[system.face_axis], np.arange(system.face_lo.size))
    # triangles: 6 x 4 jittered plate
    mesh = _triangle_mesh(6, 4, _SPACING, jitter=0.15)
    system = FEMDriftDiffusionSystem(mesh, _label, linear_solver=solver())
    _configure(system, mesh.n_elements, np.ones(mesh.n_elements, dtype=bool))
    points = mesh.points[system.nodes]
    system._update_surface_mobility(-(field[0] * points[:, 0] + field[1] * points[:, 1]) / _VT)
    tangent = system.face_tangent
    normal = np.abs(field[0] * tangent[:, 1] - field[1] * tangent[:, 0])
    usable = (system.face_mobility_weight > 0.0) & (system.bulk_carrier_n > 0.0) & (system.bulk_carrier_p > 0.0)
    errors['triangles'] = _factor_errors(system, normal[usable], np.flatnonzero(usable))
    errors['triangles_unusable'] = float(np.max(np.abs(system.surface_factor_n[~usable] - 1.0), initial=0.0))
    return _scaled(errors, {name: 1e-12 for name in errors})


SURFACE_MOBILITY_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_surface_mobility_factor',
        label='Drift-diffusion: Lombardi surface mobility factors',
        description=('surface_mobility (silicon Lombardi coefficients) on uniform n plates (N_D 1e23, mu_n 0.135, mu_p '
                     '0.048, 10 nm cells) held at the linear potential of the field (2e7, 6e7, 3.5e7) V/m and updated '
                     'once (_update_surface_mobility): each face factor against 1 / (1 + mu_b / mu_ac + mu_b / mu_sr), '
                     'mu_ac = B / E + C (N / 1e6)^lambda / E^(1/3), mu_sr = delta / E^2 written out here, E the field '
                     'normal to the face: |E_y| / |E_x| on the faces of a 7 x 5 tensor plate whose top row is oxide '
                     '(its faces keep factor 1), the two other components on a 5 x 4 x 3 voxel block, |E x t| on the '
                     'edges of a jittered 6 x 4 triangle plate (edges of non-positive SG weight keep 1); relative '
                     'tolerance 1e-12, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_surface_mobility),
)
