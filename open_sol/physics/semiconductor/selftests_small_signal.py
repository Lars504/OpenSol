"""Small-signal (AC) self-tests of drift_diffusion on host DriftDiffusionSystems (no model run): the admittance of a
uniform n-type bar against its exact Scharfetter-Gummel conductance and geometric capacitance, and the quasi-static
gate capacitance of a 1D MOS stack against a central difference of DC gate charges, with Kirchhoff. Registered by
definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_VT = K_B * 300.0 / ELEMENTARY_CHARGE
_HEIGHT = 1e-6        # the single cell row [m]
_MU_N, _MU_P = 0.135, 0.048
_N_I = 1.0e16


def _label():
    return 'drift_diffusion small-signal selftest'


def _system(dx, semiconductor, tolerance=1e-8, three_d=False):
    """A 1D tensor system of cells dx (one row of _HEIGHT; three_d: one voxel row of _HEIGHT x _HEIGHT on a
    DriftDiffusionSystem3D) with silicon where `semiconductor` (an insulator of eps_r 3.9 elsewhere) and the material
    arrays of set_inputs."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import DriftDiffusionSystem
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    options = dict(label=_label, tolerance=tolerance, max_newton_iterations=100, max_bias_step=0.1,
                   linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    dx = np.asarray(dx, dtype=np.float64)
    if three_d:
        system = DriftDiffusionSystem3D(dx, np.full(1, _HEIGHT), np.full(1, _HEIGHT), **options)
    else:
        system = DriftDiffusionSystem(dx, np.full(1, _HEIGHT), **options)
    cells = semiconductor.size
    eps = np.where(semiconductor, 11.7, 3.9)
    materials = {'eps_dc_xx': eps, 'eps_dc_yy': eps, 'eps_dc_zz': eps,
                 'n_intrinsic': np.where(semiconductor, _N_I, 0.0),
                 'mobility_n': np.full(cells, _MU_N), 'mobility_p': np.full(cells, _MU_P),
                 'lifetime_n': np.full(cells, 1e-6), 'lifetime_p': np.full(cells, 1e-6),
                 'radiative_recombination': np.zeros(cells)}
    return system, materials


def _check_resistor(results_by_name, three_d=False):
    """n bar (N_D 1e23, 20 cells of 10 nm, contacts on the end cells) at equilibrium, the right contact driven: Y = G +
    j omega C with G = q (mu_n n0 + mu_p p0) A / L, C = eps A / L (A = h per m of depth; three_d: h^2 of a voxel row,
    in S), L the centre distance of the contact cells (the SG flux of uniform carriers is exactly linear), at 1 GHz and
    100 GHz."""
    from .small_signal import SmallSignalAnalysis
    cells, dx, donors = 20, 10e-9, 1e23
    semiconductor = np.ones(cells, dtype=bool)
    system, materials = _system(np.full(cells, dx), semiconductor, three_d=three_d)
    area = _HEIGHT * _HEIGHT if three_d else _HEIGHT
    system.add_doping(np.full(cells, donors), np.zeros(cells))
    for name, cell in (('left', 0), ('right', cells - 1)):
        mask = np.zeros(cells, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, 0.0)
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    analysis = SmallSignalAnalysis(system, [0.0, 1.0], [])
    length = (cells - 1) * dx
    n0 = donors / 2.0 + math.sqrt(donors ** 2 / 4.0 + _N_I ** 2)
    conductance = ELEMENTARY_CHARGE * (_MU_N * n0 + _MU_P * _N_I ** 2 / n0) * area / length
    capacitance = EPS0 * 11.7 * area / length
    errors = {}
    try:
        for frequency in (1e9, 1e11):
            point = analysis.solve(frequency)
            omega = 2.0 * math.pi * frequency
            admittance = point.contact_currents[1]
            expected = conductance + 1j * omega * capacitance
            errors[f'Y_{frequency:.0e}'] = abs(admittance - expected) / abs(expected)
            errors[f'C_{frequency:.0e}'] = abs(admittance.imag / omega - capacitance) / capacitance
            errors[f'kirchhoff_{frequency:.0e}'] = abs(sum(point.contact_currents)) / abs(admittance)
    finally:
        analysis.release()
    return _scaled(errors, {name: (1e-6 if name.startswith('C_') else 1e-9) for name in errors})


def _gate_charge_at(system, voltage):
    system.gate_voltages[0] = voltage
    system.solve()
    return system.gate_charge(0)


def _check_mos(results_by_name):
    """1D MOS stack: gate cell, 3 oxide cells (eps_r 3.9), 60 p-type silicon cells (N_A 1e24), 2 nm each, a contact on
    the last cell; gate at 0.2 V (depletion), driven. Im I_gate / omega at 1 Hz against (Q(V + dV) - Q(V - dV)) / 2 dV
    of the DC gate charges (dV 2e-4 V; 1e-4), Re I_gate / (omega C) (1e-4: SRH lags, omega tau 6e-6) and Kirchhoff
    I_gate + I_contact at 1 GHz (1e-8)."""
    from .small_signal import SmallSignalAnalysis
    oxide, silicon, dx, acceptors, gate_voltage, step = 4, 60, 2e-9, 1e24, 0.2, 2e-4
    cells = oxide + silicon
    semiconductor = np.arange(cells) >= oxide
    system, materials = _system(np.full(cells, dx), semiconductor, tolerance=1e-11)
    system.add_doping(np.zeros(cells), np.where(semiconductor, acceptors, 0.0))
    gate = np.zeros(cells, dtype=bool)
    gate[0] = True
    contact = np.zeros(cells, dtype=bool)
    contact[-1] = True
    system.add_contact('body', contact, 0.0)
    system.add_gate('gate', gate, gate_voltage, 0.0)
    system.set_inputs(materials, np.zeros(cells), _VT)
    charge_hi = _gate_charge_at(system, gate_voltage + step)
    charge_lo = _gate_charge_at(system, gate_voltage - step)
    _gate_charge_at(system, gate_voltage)   # the operating point
    expected = (charge_hi - charge_lo) / (2.0 * step)
    analysis = SmallSignalAnalysis(system, [0.0], [1.0])
    errors = {}
    try:
        omega = 2.0 * math.pi
        current = analysis.solve(1.0).gate_currents[0]
        errors['C_quasi_static'] = abs(current.imag / omega - expected) / expected
        errors['loss_quasi_static'] = abs(current.real) / (omega * expected)
        point = analysis.solve(1e9)
        errors['kirchhoff_1GHz'] = (abs(point.gate_currents[0] + point.contact_currents[0])
                                    / abs(point.gate_currents[0]))
    finally:
        analysis.release()
    return _scaled(errors, {'C_quasi_static': 1e-4, 'loss_quasi_static': 1e-4, 'kirchhoff_1GHz': 1e-8})


SMALL_SIGNAL_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_small_signal_resistor',
        label='Drift-diffusion: small-signal admittance of a uniform bar',
        description=('small_signal.SmallSignalAnalysis of an n-type silicon bar (N_D 1e23 1/m^3, 20 cells of 10 nm, one '
                     'row 1 um high, ohmic contacts on the end cells) at equilibrium, the right contact driven: the '
                     'terminal admittance against G + j omega C, G = q (mu_n n0 + mu_p p0) h / L and C = eps h / L (L '
                     'the distance of the contact cell centres; the Scharfetter-Gummel flux of uniform carriers is '
                     'exactly linear, so both are exact) at 1 GHz and 100 GHz: |Y - Y_ref| / |Y_ref| (1e-9), C alone '
                     '(1e-6: Im Y is 3e-4 of |Y| at 1 GHz) and the Kirchhoff sum of both contact currents (1e-9); the '
                     'largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_resistor),
    SelfTestCase(
        name='semiconductor_small_signal_resistor_3d',
        label='Drift-diffusion 3D: small-signal admittance of a uniform voxel bar',
        description=('semiconductor_small_signal_resistor on a DriftDiffusionSystem3D: the same bar as one row of 1 um '
                     'x 1 um voxels (x, y and z faces), Y in S against G + j omega C with G = q (mu_n n0 + mu_p p0) A / '
                     'L and C = eps A / L, A = 1 um^2; same tolerances.'),
        specs=lambda: {}, check=lambda results_by_name: _check_resistor(results_by_name, three_d=True)),
    SelfTestCase(
        name='semiconductor_small_signal_mos',
        label='Drift-diffusion: quasi-static small-signal gate capacitance',
        description=('A 1D MOS stack (gate cell, 6 nm oxide of eps_r 3.9, 120 nm p silicon N_A 1e24 1/m^3, 2 nm cells, '
                     'body contact on the last cell) at V_g = 0.2 V (depletion), the gate driven: Im I_gate / omega at '
                     '1 Hz against the central difference (dV 2e-4 V) of three DC gate charges (Newton tolerance '
                     '1e-11; 1e-4), the loss Re I_gate / (omega C) (1e-4) and Kirchhoff |I_gate + I_body| / |I_gate| at '
                     '1 GHz (1e-8; at 1 Hz the body current sits at the round-off floor of its SG reactions); the '
                     'largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_mos),
)
