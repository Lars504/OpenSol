"""Self-test of magnetic_fields_h_transient (h_formulation.py): the transport AC loss of a round superconducting wire
(E-J power law) against an independent 1D power-law solution of the same wire, Norris's critical-state value and the
energy balance. Registered by definition_h (H_FORMULATION_SELFTEST_CASES)."""
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, StudySpec)

H_TYPE_NAME = 'magnetic_fields_h_transient'   # = definition_h.MAGNETIC_H_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'

# ---- magnetic_h_norris_round_wire ----
_RADIUS, _HALF = 1e-3, 2e-3                      # m: wire radius, half window (wire centred)
_FINE, _COARSE = 80e-6, 0.4e-3                   # m: triangles in the wire, outside
_CRITICAL, _INDEX, _CRITICAL_FIELD = 1e8, 25.0, 1e-4   # J_c [A/m^2], n, E_c [V/m]
_CRITICAL_CURRENT = _CRITICAL * math.pi * _RADIUS ** 2   # I_c [A]
_FRACTION = 0.6                                  # F = I_m / I_c
_AMPLITUDE = _FRACTION * _CRITICAL_CURRENT       # I_m [A]
# 5 Hz puts the surface E near a few E_c at this I_m (mu0 dI/dt ln(R / a) / 2 pi): the power law sits close to Bean
_FREQUENCY, _STEPS, _PERIODS = 5.0, 200, 2       # Hz, backward-Euler steps per period, periods (the second measured)
_REFERENCE_CELLS, _REFERENCE_SAMPLES = 200, 4000   # radial cells of the 1D reference, loss samples over a period
_TOLERANCE = 0.08          # 80 um triangles (a few across the current shell) and the steps against the fine 1D solution
_NORRIS_TOLERANCE = 0.15   # n 25 at E ~ E_c: J a few % above J_c, so the power-law loss lies below Bean's
_BALANCE_TOLERANCE = 1e-4  # |energy_balance_error| / loss_energy (Newton residual)


def _value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _wire_spec():
    """The wire at the centre of a 4 mm square, superconductor and conductor features over it, I = I_m sin(2 pi f t);
    every outer face at the default (the line-current field of the transport current)."""
    features = [FeatureSpec('tape', 'superconductor', ['wire'], {'critical_current_density': _CRITICAL,
                                                                 'power_index': _INDEX,
                                                                 'critical_field': _CRITICAL_FIELD}),
                FeatureSpec('transport', 'conductor', ['wire'], {'current': _AMPLITUDE, 'waveform': 'sine',
                                                                 'frequency': _FREQUENCY})]
    step = 1.0 / (_FREQUENCY * _STEPS)
    return ModelSpec(
        title='Superconducting round wire with an AC transport current (H formulation, E-J power law)',
        domain=DomainSpec(size_x=2 * _HALF, size_y=2 * _HALF),
        geometry=[GeometrySpec('wire', 'circle', {'cx': _HALF, 'cy': _HALF, 'r': _RADIUS})],
        materials=[],
        physics=[PhysicsSpec(_PHYSICS, H_TYPE_NAME, settings={'time_step': step, 'thickness': 1.0,
                                                              'nonlinear_tolerance': 1e-8,
                                                              'nonlinear_max_iterations': 100},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_COARSE,
                         refinements=[RefinementSpec('wire', _FINE)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _PERIODS / _FREQUENCY}),
        derived_values=[_value('Q_cycle', 'tape_cycle_loss'), _value('E_loss', 'loss_energy'),
                        _value('balance_error', 'energy_balance_error')])


def _norris_loss() -> float:
    """Norris's critical-state transport loss per cycle and length of a round wire [J/m]."""
    fraction = _FRACTION
    return (MU0 * _CRITICAL_CURRENT ** 2 / math.pi
            * ((1.0 - fraction) * math.log(1.0 - fraction) + (2.0 - fraction) * fraction / 2.0))


def _power_law_wire_loss() -> float:
    """Loss of the last period per length [J/m] by an independent 1D solution of the same power law: the enclosed
    current u(r) = 2 pi r H_theta at the cell edges, mu0 du/dt = 2 pi r dE/dr, J the cell mean of du / (2 pi r dr),
    u(0) = 0, u(R) = I(t); adaptive LSODA."""
    import numpy as np
    from scipy.integrate import solve_ivp
    edges = np.linspace(0.0, _RADIUS, _REFERENCE_CELLS + 1)
    areas = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    width = _RADIUS / _REFERENCE_CELLS
    omega = 2.0 * math.pi * _FREQUENCY

    def current_and_field(time, inner):   # inner: u / I_m at the interior edges
        levels = np.concatenate(([0.0], inner, [math.sin(omega * time)]))
        current = np.diff(levels) * _AMPLITUDE / areas
        ratio = current / _CRITICAL
        return current, _CRITICAL_FIELD * np.abs(ratio) ** (_INDEX - 1.0) * ratio

    def rate(time, inner):
        electric = current_and_field(time, inner)[1]
        return 2.0 * math.pi * edges[1:-1] * np.diff(electric) / (MU0 * width * _AMPLITUDE)

    period = 1.0 / _FREQUENCY
    end = _PERIODS * period
    times = np.linspace(end - period, end, _REFERENCE_SAMPLES + 1)
    solution = solve_ivp(rate, (0.0, end), np.zeros(_REFERENCE_CELLS - 1), method='LSODA', t_eval=times, lband=1,
                         uband=1, rtol=1e-7, atol=1e-9, max_step=period / _STEPS)
    if not solution.success:
        raise RuntimeError(f'the 1D power-law wire reference failed: {solution.message}')
    power = np.empty(times.size)
    for index, time in enumerate(times):
        current, electric = current_and_field(time, solution.y[:, index])
        power[index] = float((current * electric) @ areas)
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(times)))


def _check_wire(results_by_name):
    """The last period's tape_cycle_loss against the 1D power-law solution and Norris; the energy balance."""
    derived = results_by_name['run'].summary()['derived']
    loss = float(derived['Q_cycle'])
    checks = SubChecks()
    checks.add_relative('cycle_loss_power_law', loss, _power_law_wire_loss(), _TOLERANCE)
    checks.add_relative('cycle_loss_norris', loss, _norris_loss(), _NORRIS_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _BALANCE_TOLERANCE)
    return checks.result(critical_current_A=_CRITICAL_CURRENT)


H_FORMULATION_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h_norris_round_wire',
        label='Magnetic fields, H formulation: transport AC loss of a superconducting round wire (Norris)',
        description=(f'magnetic_fields_h_transient: a round wire of radius {_RADIUS * 1e3:g} mm centred in a '
                     f'{2 * _HALF * 1e3:g} mm square ({_FINE * 1e6:g} um triangles in it, {_COARSE * 1e3:g} mm '
                     f'outside, air_resistivity 1 Ohm m), superconductor (J_c {_CRITICAL:g} A/m^2, n {_INDEX:g}, '
                     f'E_c {_CRITICAL_FIELD:g} V/m: I_c = {_CRITICAL_CURRENT:.4g} A) and conductor features over it, '
                     f'I = {_FRACTION:g} I_c sin(2 pi {_FREQUENCY:g} t), {_PERIODS} periods of {_STEPS} '
                     "backward-Euler steps. The second period's tape_cycle_loss [J/m] against an independent 1D "
                     f'power-law solution of the wire ({_REFERENCE_CELLS} radial cells, adaptive steps; tolerance '
                     f"{_TOLERANCE:g}: the triangles and the steps) and Norris's mu0 I_c^2 / pi ((1 - F) ln(1 - F) + "
                     f'(2 - F) F / 2) (tolerance {_NORRIS_TOLERANCE:g}: the power law at E ~ E_c carries J slightly '
                     'above J_c), |energy_balance_error| / loss_energy <= '
                     f'{_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _wire_spec()}, check=_check_wire, heavy=True),
)
