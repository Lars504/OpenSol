"""3D drift-diffusion self-tests on host DriftDiffusionSystem3D (no model run): an abrupt silicon pn diode in a voxel
bar (2 x 2 voxels across) at 0 V and 1 V reverse bias against the analytic built-in potential and depletion width
and against the same diode on the 2D DriftDiffusionSystem. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_VT = K_B * 300.0 / ELEMENTARY_CHARGE
_N_I = 1.0e16
_DOPING = 1e23                 # N_A = N_D [1/m^3]
_CELLS, _DX = 240, 5e-9        # 1.2 um along x, junction at the middle
_ACROSS, _WIDTH = 2, 0.25e-6   # voxels across y and z, their width [m]
_EPS_R = 11.7


def _label():
    return 'drift_diffusion 3D selftest'


def _refusing_solver():
    """A cpu 'auto' runtime that the hinted size put on PARDISO, whose first factor misses its accuracy check at the
    solve (a stand-in: runs without pydiso)."""
    from ...solvers.host_direct import HostDirectAccuracyError
    from ...solvers.sparse_direct import AUTO_PARDISO_BACK_END, SparseDirectSolver

    class RefusedFactor:
        host_bytes = 0

        def solve_host(self, rhs):
            raise HostDirectAccuracyError('self-test refusal')

        def release(self):
            pass

    class RefusingSolver(SparseDirectSolver):
        def hint_unknowns(self, n_unknowns):
            if self.auto_decided_unknowns is None:
                self.auto_decided_unknowns = int(n_unknowns)
                self._back_end, self.fallback_back_end = AUTO_PARDISO_BACK_END, 'scipy_splu'

        def factorize_values(self, *args, **options):
            if self.back_end == AUTO_PARDISO_BACK_END:
                return RefusedFactor()
            return super().factorize_values(*args, **options)
    return RefusingSolver(backend='cpu')


def _diode(three_d, reverse_bias, linear_solver=None):
    """Solved abrupt pn diode (p on the left half, n on the right, ohmic contacts on the end layers, the anode at
    -reverse_bias): a DriftDiffusionSystem3D (_CELLS x _ACROSS x _ACROSS voxels) or the 2D system (_CELLS x
    _ACROSS cells); linear_solver: None = host SuperLU."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import DriftDiffusionSystem
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    options = dict(label=_label, tolerance=1e-10, max_newton_iterations=60, max_bias_step=0.1,
                   linear_solver=linear_solver or SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    across = np.full(_ACROSS, _WIDTH)
    if three_d:
        system = DriftDiffusionSystem3D(np.full(_CELLS, _DX), across, across, **options)
    else:
        system = DriftDiffusionSystem(np.full(_CELLS, _DX), across, **options)
    shape = system.shape
    layer = np.broadcast_to(np.arange(_CELLS).reshape((-1,) + (1,) * (len(shape) - 1)), shape).ravel()
    p_side = layer < _CELLS // 2
    system.add_doping(np.where(p_side, 0.0, _DOPING), np.where(p_side, _DOPING, 0.0))
    system.add_contact('anode', layer == 0, -reverse_bias)
    system.add_contact('cathode', layer == _CELLS - 1, 0.0)
    cells = system.n_cells
    materials = {name: np.full(cells, _EPS_R) for name in ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')}
    materials.update({'n_intrinsic': np.full(cells, _N_I), 'mobility_n': np.full(cells, 0.135),
                      'mobility_p': np.full(cells, 0.048), 'lifetime_n': np.full(cells, 1e-6),
                      'lifetime_p': np.full(cells, 1e-6), 'radiative_recombination': np.zeros(cells)})
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    return system


def _profile(system):
    """(V along x [V] (the first row), largest |V - its row value| across y / z [V], depletion width [m]) of a solved
    diode: W = x_n + x_p, each side's ionised charge per cross-section over q N."""
    outputs = system.outputs()
    potential = outputs['V'].reshape(_CELLS, -1)
    spread = float(np.max(np.abs(potential - potential[:, :1])))
    charge = (outputs['space_charge'].ravel() * system.cell_area).reshape(_CELLS, -1).sum(axis=1)
    cross_section = float(system.cell_area.reshape(_CELLS, -1)[0].sum() / _DX)
    half = _CELLS // 2
    x_p = -float(np.sum(charge[1:half])) / (ELEMENTARY_CHARGE * _DOPING * cross_section)
    x_n = float(np.sum(charge[half:-1])) / (ELEMENTARY_CHARGE * _DOPING * cross_section)
    return potential[:, 0], spread, x_n + x_p


def _check_pn(results_by_name):
    """3D pn diode at 0 V and 1 V reverse: built-in step of the neutral regions against V_T (asinh(N_D / 2 n_i) +
    asinh(N_A / 2 n_i)) + V_R, depletion width against the depletion approximation with the 2 V_T majority-tail
    correction W = sqrt(2 eps (V_bi + V_R - 2 V_T) (N_A + N_D) / (q N_A N_D)), uniformity across y / z, and the
    potential and width against the 2D system; at 0 V the 2D system again on _refusing_solver."""
    import warnings
    built_in = _VT * 2.0 * math.asinh(_DOPING / (2.0 * _N_I))
    errors, tolerances = {}, {}
    for reverse in (0.0, 1.0):
        system_3d = _diode(True, reverse)
        potential, spread, width = _profile(system_3d)
        reference, _, width_2d = _profile(_diode(False, reverse))
        quarter = _CELLS // 8   # neutral regions: ~0.15 um from the contacts and ~0.45 um from the junction
        step = float(potential[-quarter] - potential[quarter])
        analytic_width = math.sqrt(2.0 * EPS0 * _EPS_R * (built_in + reverse - 2.0 * _VT) * 2.0 * _DOPING
                                   / (ELEMENTARY_CHARGE * _DOPING * _DOPING))
        key = f'{reverse:.0f}V'
        errors[f'built_in_{key}'] = abs(step - (built_in + reverse)) / (built_in + reverse)
        errors[f'width_{key}'] = abs(width - analytic_width) / analytic_width
        errors[f'uniform_{key}'] = spread / (built_in + reverse)
        errors[f'vs_2d_V_{key}'] = float(np.max(np.abs(potential - reference))) / (built_in + reverse)
        errors[f'vs_2d_width_{key}'] = abs(width - width_2d) / width_2d
        tolerances.update({f'built_in_{key}': 1e-6, f'width_{key}': 0.03, f'uniform_{key}': 1e-9,
                           f'vs_2d_V_{key}': 1e-8, f'vs_2d_width_{key}': 1e-8})
        if not reverse:
            solver = _refusing_solver()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # the announced fallback
                system = _diode(False, reverse, solver)
            switched = (solver.n_auto_fallbacks == 1 and solver.back_end == 'scipy_splu'
                        and solver.auto_decided_unknowns == 3 * system.n_cells)
            errors['refused_factor'] = (float(np.max(np.abs(_profile(system)[0] - reference))) / built_in if switched
                                        else math.inf)
            tolerances['refused_factor'] = 1e-12
    return _scaled(errors, tolerances)


THREE_D_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_pn_diode_3d',
        label='Drift-diffusion 3D: abrupt pn diode against analytic and 2D',
        description=('DriftDiffusionSystem3D of an abrupt silicon pn diode (N_A = N_D = 1e23 1/m^3, n_i 1e16, 1.2 um '
                     'in 240 voxels of 5 nm along x, 2 x 2 voxels of 0.25 um across, ohmic contacts on the end voxel '
                     'layers) at 0 V and 1 V reverse bias: the potential step between the neutral regions against V_T '
                     '(asinh(N_D / 2 n_i) + asinh(N_A / 2 n_i)) + V_R (1e-6), the depletion width (ionised charge of '
                     'each side over q N) against the depletion approximation with the 2 V_T correction (3 %), the '
                     'spread of V across y and z (1e-9 of the step) and the potential profile and width against the '
                     'same diode on the 2D DriftDiffusionSystem (1e-8); at 0 V the 2D diode again on an automatic '
                     'solver that chose PARDISO by the size of the coupled system and whose first factor fails its '
                     'accuracy check at the solve (a stand-in): it must go on with SuperLU to the same potential '
                     '(1e-12); the largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_pn),
)
