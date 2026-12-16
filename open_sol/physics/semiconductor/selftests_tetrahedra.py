"""drift_diffusion on tetrahedron meshes (TetDriftDiffusionSystem / TetDriftDiffusionPhysics, box method on the
circumcentric dual), cpu backend: an abrupt pn diode on a Kuhn bar against the analytic junction and its tensor twin,
the ohmic bar resistor as a model run (plain and under a mirror plane) and a graded MOS stack's gate charge and
quasi-static capacitance against Poisson-Boltzmann and the DC charges. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0, K_B, TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import worst_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec,
                           StudySpec)
from .selftests import (_BAR_DONORS, _BAR_N0, _BAR_P0, _BAR_VOLTAGE, _MOBILITY_N, _MOBILITY_P, _PHYSICS, _SETTINGS,
                        DRIFT_DIFFUSION_TYPE_NAME, _silicon)
from .selftests_statistics import _scaled

_VT = K_B * 300.0 / ELEMENTARY_CHARGE


def _label():
    return 'drift_diffusion tetrahedra selftest'


def _solver_options(tolerance):
    from ...solvers.sparse_direct import SparseDirectSolver
    return dict(label=_label, tolerance=tolerance, max_newton_iterations=100, max_bias_step=0.1,
                linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))


def _materials(count, semiconductor, lifetime, insulator_eps=3.9):
    """set_inputs arrays: silicon (eps 11.7, n_i 1e16) where `semiconductor`, an insulator of insulator_eps elsewhere."""
    eps = np.where(semiconductor, 11.7, insulator_eps)
    return {'eps_dc_xx': eps, 'eps_dc_yy': eps, 'eps_dc_zz': eps,
            'n_intrinsic': np.where(semiconductor, 1e16, 0.0),
            'mobility_n': np.full(count, _MOBILITY_N), 'mobility_p': np.full(count, _MOBILITY_P),
            'lifetime_n': np.full(count, lifetime), 'lifetime_p': np.full(count, lifetime),
            'radiative_recombination': np.zeros(count)}


# ---- semiconductor_pn_diode_tetrahedra ----
# The diode of selftests_3d (N_A = N_D = 1e23, n_i 1e16, 1.2 um, 2 x 2 x 0.25 um across) on the Kuhn split of 240 x 2 x 2
# boxes of 5 nm x 0.25 um x 0.25 um: 241 x 3 x 3 nodes, the junction node layer 120 holds the mean N / 2 donors + N / 2
# acceptors, the contacts (the end box layers) hold node layers 0, 1 and 239, 240. On a Kuhn split the circumcentric dual
# is the node-centred tensor finite-volume scheme, so the same equations come from a DriftDiffusionSystem3D whose cells
# are the dual cells (x widths h / 2, h, ..., h / 2; across W / 2, W, W / 2): only the held end cells and the faces
# across the bar (no flux: the solution is uniform across) have other centre distances.
_CELLS, _DX = 240, 5e-9
_ACROSS, _WIDTH = 2, 0.25e-6
_DOPING, _N_I = 1e23, 1e16
_JUNCTION = _CELLS // 2   # node layer at the junction


def _tet_diode(reverse_bias):
    """Solved TetDriftDiffusionSystem of the diode (anode at -reverse_bias)."""
    from ...fem.mesh3d import structured_box_mesh
    from .drift_diffusion_tet import TetDriftDiffusionSystem
    across = np.arange(_ACROSS + 1) * _WIDTH
    mesh = structured_box_mesh(np.arange(_CELLS + 1) * _DX, across, across)
    system = TetDriftDiffusionSystem(mesh, **_solver_options(1e-10))
    layer = np.floor(mesh.centroids()[:, 0] / _DX).astype(np.int64)   # box layer of each element
    p_side = layer < _JUNCTION
    system.add_doping(np.where(p_side, 0.0, _DOPING), np.where(p_side, _DOPING, 0.0))
    system.add_contact('anode', layer == 0, -reverse_bias)
    system.add_contact('cathode', layer == _CELLS - 1, 0.0)
    count = mesh.n_elements
    system.set_inputs(_materials(count, np.ones(count, dtype=bool), 1e-6), np.zeros(count), _VT)
    system.solve()
    return system


def _twin_diode(reverse_bias):
    """Solved DriftDiffusionSystem3D of the dual cells of _tet_diode (same site order: (i * 3 + j) * 3 + k)."""
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    widths = np.r_[0.5 * _DX, np.full(_CELLS - 1, _DX), 0.5 * _DX]
    across = np.array([0.5, 1.0, 0.5]) * _WIDTH
    system = DriftDiffusionSystem3D(widths, across, across, **_solver_options(1e-10))
    layer = np.broadcast_to(np.arange(_CELLS + 1)[:, None, None], system.shape).ravel()
    half = 0.5 * _DOPING
    system.add_doping(np.where(layer > _JUNCTION, _DOPING, np.where(layer == _JUNCTION, half, 0.0)),
                      np.where(layer < _JUNCTION, _DOPING, np.where(layer == _JUNCTION, half, 0.0)))
    system.add_contact('anode', layer <= 1, -reverse_bias)
    system.add_contact('cathode', layer >= _CELLS - 1, 0.0)
    count = system.n_cells
    system.set_inputs(_materials(count, np.ones(count, dtype=bool), 1e-6), np.zeros(count), _VT)
    system.solve()
    return system


def _diode_profile(system):
    """(V along x [V] (the first node row), largest |V - its row value| across y / z [V], depletion width [m]) of a
    solved diode: W = x_n + x_p, each side's ionised charge over q N per cross-section, the junction layer's N / 2 of
    each kind (fully depleted: its net charge is ~0) counted on its side."""
    outputs = system.site_outputs()
    potential = outputs['V'].reshape(_CELLS + 1, -1)
    spread = float(np.max(np.abs(potential - potential[:, :1])))
    volume = system.cell_area.reshape(_CELLS + 1, -1).sum(axis=1)
    charge = (outputs['charge_density'] * system.cell_area).reshape(_CELLS + 1, -1).sum(axis=1)   # / q
    cross_section = float(volume[2] / _DX)
    junction = 0.5 * _DOPING * float(volume[_JUNCTION])
    x_p = (junction - float(np.sum(charge[2:_JUNCTION]))) / (_DOPING * cross_section)
    x_n = (junction + float(np.sum(charge[_JUNCTION + 1:-2]))) / (_DOPING * cross_section)
    return potential[:, 0], spread, x_n + x_p


def _check_pn_tetrahedra(results_by_name):
    """Tetrahedra diode at 0 V and 1 V reverse: neutral step against V_T (asinh(N_D / 2 n_i) + asinh(N_A / 2 n_i)) +
    V_R, depletion width against the depletion approximation with the 2 V_T correction, uniformity across y / z, and
    potential and width against the tensor twin."""
    built_in = _VT * 2.0 * math.asinh(_DOPING / (2.0 * _N_I))
    errors, tolerances = {}, {}
    for reverse in (0.0, 1.0):
        potential, spread, width = _diode_profile(_tet_diode(reverse))
        reference, _, width_twin = _diode_profile(_twin_diode(reverse))
        quarter = (_CELLS + 1) // 8   # neutral regions: ~0.15 um from the contacts, ~0.45 um from the junction
        step = float(potential[-quarter] - potential[quarter])
        analytic_width = math.sqrt(2.0 * EPS0 * 11.7 * (built_in + reverse - 2.0 * _VT) * 2.0 * _DOPING
                                   / (ELEMENTARY_CHARGE * _DOPING * _DOPING))
        key = f'{reverse:.0f}V'
        errors[f'built_in_{key}'] = abs(step - (built_in + reverse)) / (built_in + reverse)
        errors[f'width_{key}'] = abs(width - analytic_width) / analytic_width
        errors[f'uniform_{key}'] = spread / (built_in + reverse)
        errors[f'vs_twin_V_{key}'] = float(np.max(np.abs(potential - reference))) / (built_in + reverse)
        errors[f'vs_twin_width_{key}'] = abs(width - width_twin) / width_twin
        tolerances.update({f'built_in_{key}': 1e-6, f'width_{key}': 0.03, f'uniform_{key}': 1e-9,
                           f'vs_twin_V_{key}': 1e-8, f'vs_twin_width_{key}': 1e-8})
    return _scaled(errors, tolerances)


# ---- semiconductor_tet_resistor ----
# The n-type bar of selftests.py (N_D 1e22) as a 2 x 0.1 x 0.1 um box on builtin tetrahedra (25 nm cubes, Kuhn split),
# contacts on the boxes x < 0.1 um (0.3 V) and x > 1.9 um (0 V). The contacts hold every node of their elements, so the
# planes x = 0.1 / 1.9 um; uniform n0, p0 with psi linear between them solve the box equations exactly (the dual cells of
# interior nodes close, boundary dual faces are normal to x only on the x planes), so I = q (mu_n n0 + mu_p p0) A V /
# (1.8 um) in A. mirror: the half y > 0 with a symmetry feature on y_lo; both contacts reach the plane, so their
# currents count twice.
_TET_BAR_SIZE = (2e-6, 1e-7, 1e-7)
_TET_BAR_CELL = 2.5e-8
_TET_BAR_CONTACT = 1e-7
_TET_BAR_LENGTH = _TET_BAR_SIZE[0] - 2.0 * _TET_BAR_CONTACT
_TET_BAR_CURRENT = (ELEMENTARY_CHARGE * (_MOBILITY_N * _BAR_N0 + _MOBILITY_P * _BAR_P0) * _TET_BAR_SIZE[1]
                    * _TET_BAR_SIZE[2] * _BAR_VOLTAGE / _TET_BAR_LENGTH)
_EXACT_TOLERANCE = 1e-6   # Newton 1e-8; float64 tables


def _box(name, x0, x1, size):
    return GeometrySpec(name, 'box', {'x0': x0, 'y0': 0.0, 'z0': 0.0, 'x1': x1, 'y1': size[1], 'z1': size[2]})


def _tet_bar_model(mirror):
    size = (_TET_BAR_SIZE[0], 0.5 * _TET_BAR_SIZE[1] if mirror else _TET_BAR_SIZE[1], _TET_BAR_SIZE[2])
    features = [FeatureSpec('n_doping', 'doping', ['all'], {'donors': _BAR_DONORS}),
                FeatureSpec('left', 'ohmic_contact', ['left'], {'voltage': _BAR_VOLTAGE}),
                FeatureSpec('right', 'ohmic_contact', ['right'], {'voltage': 0.0})]
    if mirror:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo']))
    return ModelSpec(
        title=f"Self-test: ohmic n-type bar on tetrahedra{' (half, mirror y_lo)' if mirror else ''} (drift-diffusion)",
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]),
        geometry=[_box('left', 0.0, _TET_BAR_CONTACT, size), _box('right', size[0] - _TET_BAR_CONTACT, size[0], size)],
        materials=[_silicon()],
        physics=[PhysicsSpec(_PHYSICS, DRIFT_DIFFUSION_TYPE_NAME, settings=dict(_SETTINGS), features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_TET_BAR_CELL,
                         mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))


def _tet_bar_specs():
    return {'run': _tet_bar_model(False), 'mirror': _tet_bar_model(True)}


def _check_tet_bar(results_by_name):
    """Both contact currents of both runs (unit 'A') against the exact box solution."""
    errors, details = {}, {'L_held_m': _TET_BAR_LENGTH, 'I_expected_A': _TET_BAR_CURRENT}
    for run in ('run', 'mirror'):
        left, right = (results_by_name[run].result(_PHYSICS, name) for name in ('left', 'right'))
        units = [table['units'][2] for table in (left, right)]
        errors[f'{run}_left_current'] = abs(left['current'] - _TET_BAR_CURRENT) / _TET_BAR_CURRENT
        errors[f'{run}_right_current'] = abs(right['current'] + _TET_BAR_CURRENT) / _TET_BAR_CURRENT
        errors[f'{run}_current_unit'] = 0.0 if units == ['A', 'A'] else math.inf
        details.update({f'{run}_I_left': left['current'], f'{run}_I_right': right['current'], f'{run}_units': units})
    return {'measured': results_by_name['run'].result(_PHYSICS, 'left')['current'], 'expected': _TET_BAR_CURRENT,
            'error': worst_error(errors), 'tolerance': _EXACT_TOLERANCE, 'details': {'errors': errors, **details}}


# ---- semiconductor_tet_mos_cv ----
# The stack of examples/semiconductor/analytic_mos_capacitor_charge.json along z on a Kuhn column of 2 x 2 nm: p-type
# silicon (N_A 1e22, tau 1e-10 s) ~0.8 um thick in cells graded from 5 nm at the body to 0.5 nm at the interface (ratio
# 1.05), a 10 nm oxide (eps 3.9) and a 2 nm gate layer in 1 nm cells; the body contact on the bottom box layer, the gate
# on the gate layer (mid-gap). Gate charge per area against the Poisson-Boltzmann first integral at psi_s with V_g =
# V_fb + psi_s + Q_g / C_ox; quasi-static capacitance (small_signal at 1 Hz) against a central difference of the DC gate
# charges; Kirchhoff of the AC gate and body currents.
_MOS_WIDTH = 2e-9
_MOS_ACCEPTORS = 1e22
_MOS_SUBSTRATE = 0.8e-6
_MOS_FINEST, _MOS_COARSEST, _MOS_GROWTH = 0.5e-9, 5e-9, 1.05
_MOS_OXIDE, _MOS_GATE, _MOS_LAYER = 10, 2, 1e-9   # oxide and gate layers [cells of 1 nm]
_MOS_SURFACE = (-0.1, 0.3, 0.6)                   # psi_s [V]: accumulation, depletion, onset of inversion
_MOS_AC_SURFACE = 0.3
_MOS_STEP = 2e-4                                  # DC gate voltage step of the central difference [V]


def _mos_stack():
    """(TetDriftDiffusionSystem with inputs set, substrate thickness [m])."""
    from ...fem.mesh3d import structured_box_mesh
    from .drift_diffusion_tet import TetDriftDiffusionSystem
    widths = np.minimum(_MOS_FINEST * _MOS_GROWTH ** np.arange(2000), _MOS_COARSEST)
    layers = int(np.searchsorted(np.cumsum(widths), _MOS_SUBSTRATE)) + 1
    substrate = widths[:layers][::-1]   # coarse at the body, finest at the interface
    z_edges = np.r_[0.0, np.cumsum(np.r_[substrate, np.full(_MOS_OXIDE + _MOS_GATE, _MOS_LAYER)])]
    thickness = float(z_edges[layers])
    mesh = structured_box_mesh([0.0, _MOS_WIDTH], [0.0, _MOS_WIDTH], z_edges)
    height = mesh.centroids()[:, 2]
    semiconductor = height < thickness
    system = TetDriftDiffusionSystem(mesh, **_solver_options(1e-11))
    system.add_doping(np.zeros(mesh.n_elements), np.where(semiconductor, _MOS_ACCEPTORS, 0.0))
    system.add_contact('body', height < z_edges[1], 0.0)
    system.add_gate('gate', height > thickness + _MOS_OXIDE * _MOS_LAYER, 0.0, 0.0)
    count = mesh.n_elements
    system.set_inputs(_materials(count, semiconductor, 1e-10), np.zeros(count), _VT)
    return system


def _mos_analytic(surface):
    """(gate charge per area Q_g [C/m^2], gate voltage V_g [V]) of band bending `surface` (Poisson-Boltzmann)."""
    p0 = 0.5 * _MOS_ACCEPTORS + math.sqrt(0.25 * _MOS_ACCEPTORS ** 2 + _N_I ** 2)
    n0 = _N_I ** 2 / p0
    u = surface / _VT
    first_integral = math.sqrt(p0 * (math.exp(-u) + u - 1.0) + n0 * (math.exp(u) - u - 1.0))
    charge = math.copysign(math.sqrt(2.0 * EPS0 * 11.7 * ELEMENTARY_CHARGE * _VT) * first_integral, surface)
    flat_band = -_VT * math.asinh(_MOS_ACCEPTORS / (2.0 * _N_I))
    oxide_capacitance = EPS0 * 3.9 / (_MOS_OXIDE * _MOS_LAYER)
    return charge, flat_band + surface + charge / oxide_capacitance


def _gate_charge_at(system, voltage):
    system.gate_voltages[0] = voltage
    system.solve()
    return system.gate_charge(0)


def _check_tet_mos(results_by_name):
    """Gate charge per area at each _MOS_SURFACE against Q_g (1 %); at _MOS_AC_SURFACE Im I_gate / omega at 1 Hz
    against the central difference of the DC gate charges (1e-4) and Kirchhoff I_gate + I_body at 1 GHz (1e-8)."""
    from .small_signal import SmallSignalAnalysis
    system = _mos_stack()
    area = _MOS_WIDTH * _MOS_WIDTH
    errors, tolerances, details = {}, {}, {}
    for surface in _MOS_SURFACE:
        expected, voltage = _mos_analytic(surface)
        measured = _gate_charge_at(system, voltage) / area
        errors[f'Q_gate_{surface:+.1f}V'] = abs(measured - expected) / abs(expected)
        tolerances[f'Q_gate_{surface:+.1f}V'] = 0.01
        details[f'Q_gate_{surface:+.1f}V'] = (measured, expected)
    _, voltage = _mos_analytic(_MOS_AC_SURFACE)
    charge_hi = _gate_charge_at(system, voltage + _MOS_STEP)
    charge_lo = _gate_charge_at(system, voltage - _MOS_STEP)
    _gate_charge_at(system, voltage)   # the operating point
    expected = (charge_hi - charge_lo) / (2.0 * _MOS_STEP)
    analysis = SmallSignalAnalysis(system, [0.0], [1.0])
    try:
        omega = 2.0 * math.pi
        current = analysis.solve(1.0).gate_currents[0]
        errors['C_quasi_static'] = abs(current.imag / omega - expected) / expected
        point = analysis.solve(1e9)
        errors['kirchhoff_1GHz'] = (abs(point.gate_currents[0] + point.contact_currents[0])
                                    / abs(point.gate_currents[0]))
    finally:
        analysis.release()
    tolerances.update({'C_quasi_static': 1e-4, 'kirchhoff_1GHz': 1e-8})
    details['C_dc_F_per_m2'] = expected / area
    outcome = _scaled(errors, tolerances)
    outcome['details']['values'] = details
    return outcome


TETRAHEDRA_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_pn_diode_tetrahedra',
        label='Drift-diffusion on tetrahedra: abrupt pn diode against analytic and its tensor twin',
        description=('TetDriftDiffusionSystem of the abrupt silicon pn diode of semiconductor_pn_diode_3d (N_A = N_D = '
                     '1e23 1/m^3, n_i 1e16, 1.2 um) on the Kuhn split of 240 x 2 x 2 boxes of 5 nm x 0.25 um x 0.25 '
                     'um (the junction node layer holds N / 2 of each dopant), ohmic contacts on the end box layers, '
                     'at 0 V and 1 V reverse bias: the potential step between the neutral regions against V_T '
                     '(asinh(N_D / 2 n_i) + asinh(N_A / 2 n_i)) + V_R (1e-6), the depletion width (ionised charge of '
                     'each side over q N, the junction layer split evenly) against the depletion approximation with '
                     'the 2 V_T correction (3 %), the spread of V across y and z (1e-9 of the step), and the '
                     'potential profile and width against a DriftDiffusionSystem3D of the dual cells (x widths h / 2, '
                     'h, ..., h / 2, across W / 2, W, W / 2; the same equations, 1e-8); the largest error over its own '
                     'tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_pn_tetrahedra),
    SelfTestCase(
        name='semiconductor_tet_resistor',
        label='Drift-diffusion on tetrahedra: exact ohmic bar (model run, plain and mirrored)',
        description=('drift_diffusion on builtin tetrahedra (25 nm cubes, Kuhn split): an n-type silicon box (N_D 1e22, '
                     '2 x 0.1 x 0.1 um) with ohmic contacts on the outer 0.1 um boxes (0.3 V | 0 V). The contacts hold '
                     'the planes x = 0.1 / 1.9 um and uniform carriers with a linear potential solve the box equations '
                     'exactly, so both contact currents equal q (mu_n n0 + mu_p p0) A V / 1.8 um in A (1e-6). Also the '
                     'half y > 0 with a symmetry feature on y_lo: both contacts reach the mirror plane, so their '
                     'currents count twice and match the same value; error = the largest relative deviation.'),
        specs=_tet_bar_specs, check=_check_tet_bar),
    SelfTestCase(
        name='semiconductor_tet_mos_cv',
        label='Drift-diffusion on tetrahedra: MOS gate charge and quasi-static capacitance',
        description=('TetDriftDiffusionSystem of the MOS stack of analytic_mos_capacitor_charge.json along z on a 2 x 2 '
                     'nm Kuhn column: p-type silicon (N_A 1e22, tau 1e-10 s) ~0.8 um thick in cells graded from 5 nm '
                     'at the body contact to 0.5 nm at the interface, a 10 nm oxide (eps 3.9) and a 2 nm mid-gap gate '
                     'layer. The gate charge per area at psi_s = -0.1, 0.3 and 0.6 V (V_g = V_fb + psi_s + Q_g / '
                     'C_ox) against the Poisson-Boltzmann first integral Q_g (1 %); at psi_s = 0.3 V the small-signal '
                     'gate current at 1 Hz, Im I / omega, against the central difference (+-0.2 mV) of the DC gate '
                     'charges (1e-4) and Kirchhoff of the gate and body AC currents at 1 GHz (1e-8); the largest error '
                     'over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_tet_mos),
)
