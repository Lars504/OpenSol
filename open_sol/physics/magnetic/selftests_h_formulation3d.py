"""Self-tests of magnetic_fields_h_transient_3d (h_formulation3d.py, builtin Kuhn tetrahedra). Case one, two runs: the
eddy-current AC loss of a copper slab in a sine field tangential to its faces against the closed-form 1D skin-effect
loss (BDF2), and a constant oblique applied field over a window with a conducting block relaxing to the exact uniform
field (the magnetic energy (1/2) B0^2 / mu0 V, no final loss, no moment, the element B); the same applied field over a
saturating (J_s) cube relaxing to B = B(H0) (the stored energy (H0 B(H0) - W(H0)) V of the co-energy W); the energy
balance of all three.
Case two, three runs: a DC-stepped transport current through a straight bar crossing the window (the uniform J = I / A,
the Joule loss I^2 L / (sigma A) and the voltage I L / (sigma A) after the L/R transient), the same bar as a half model
on a symmetry plane (the joined conductor's totals), and the uniform-field run on half the cube with a symmetry plane
(the energy of the whole cube). Registered by definition_h3d (H3D_SELFTEST_CASES)."""
import cmath
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box

H3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'   # = definition_h3d.MAGNETIC_H3D_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'

# ---- run 'slab': copper slab z in [0, d] filling the window, H_x = H_m sin(2 pi f t) held on z_lo / z_hi ----
_SLAB_SIZE = (2e-4, 2e-4, 4e-3)        # m: 2 x 2 x 40 Kuhn cubes; d = 4 mm along z
_SLAB_CELL = 1e-4                      # m (about 21 cells per skin depth)
_SLAB_SIGMA = 5.8e7                    # S/m
_SLAB_FIELD = 1e3                      # A/m: H_m
_SLAB_FREQUENCY = 1e3                  # Hz: skin depth 2.09 mm, d / delta = 1.9
_SLAB_STEPS, _SLAB_PERIODS = 100, 3    # BDF2 steps per period; periods (the last measured; tau = 0.12 ms << 1 ms)
_SLAB_TOLERANCE = 1e-2                 # the cells (h / delta ~ 0.05) and BDF2 at omega dt = 0.063 (~0.3 %)
# ---- run 'uniform': a constant oblique field held on every face of a 4 cm cube with a conducting block inside ----
_CUBE = 0.04                           # m: the window edge (4 x 4 x 4 Kuhn cubes)
_CUBE_CELL = 0.01                      # m
_BLOCK = (0.01, 0.03)                  # m: the block's range along every axis
_BLOCK_SIGMA = 1e5                     # S/m: its slowest eddy mode decays in ~5 us << dt
_UNIFORM_FLUX = (1e-3, -2e-3, 1.5e-3)  # T: B0
_UNIFORM_STEP, _UNIFORM_STEPS = 1e-3, 6   # s, backward-Euler steps (the eddy modes die by >1e-12 over them)
_PROBE_POINT = (0.021, 0.019, 0.0205)  # m: inside the block
_HALF_FLUX = 2e-3                      # T: B0 along x of the half-cube run (normal to its x_hi symmetry plane)
_HALF_PROBE_POINT = (0.0151, 0.019, 0.0205)   # m: inside the half block
_ENERGY_TOLERANCE = 1e-7               # relative: the factor's round-off in the curl-free (mass-only) directions
_FLUX_TOLERANCE = 1e-5                 # relative to |B0|: the float32 element field
_ZERO_TOLERANCE = 1e-8                 # final loss_power x duration / magnetic energy, |moment| / (|H0| V)
_BALANCE_TOLERANCE = 1e-6              # |energy_balance_error| / loss_energy (slab), / input_energy (uniform)
# ---- run 'saturable': the 'uniform' field held over a cube filled with a J_s material (air floor: no conductor) ----
_SAT_PERMEABILITY, _SAT_POLARIZATION = 1000.0, 1.5   # mu_dc, J_s [T]: H0 = |B0| / mu0 = 2.1 kA/m sits at the knee
_SAT_TOLERANCE = 1e-6                  # relative: the Newton tolerance (1e-9) and the relaxation (eddy time ~ 2 us)
# ---- runs 'wire' / 'wire_half': a square bar along z through a 5 x 5 x 1 cm window, I held from t = 0+ ----
_WIRE_WINDOW = (0.05, 0.05, 0.01)      # m: the bar crosses z_lo -> z_hi (current along +z)
_WIRE_CELL = 0.005                     # m: 10 x 10 x 2 Kuhn cubes (the half model 5 x 10 x 2)
_BAR = (0.02, 0.03)                    # m: the bar's range along x and y (2 x 2 cells)
_BAR_SIGMA = 1e7                       # S/m: slowest bar mode mu0 sigma a^2 / 2 pi^2 ~ 6e-5 s << dt
_WIRE_CURRENT = 100.0                  # A: the joined conductor's (the half model's drawn part carries 50 A)
_WIRE_STEP, _WIRE_STEPS = 1e-2, 6      # s, backward-Euler steps (the transient decays by > 1e-12 over them)
_WIRE_PROBE = (0.0251, 0.0249, 0.0026)  # m: inside the bar (both models: the half bar is x in [0.02, 0.025])
_WIRE_HALF_PROBE = (0.0226, 0.0249, 0.0026)
# J, loss and voltage of the uniform bar current: the air's parallel path (rho_c / rho_air ~ 1e-7 x the area ratio)
# and the float32 element field
_WIRE_TOLERANCE = 1e-5


def _value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _spec(title, size, cell, geometry, materials, features, settings, duration, derived):
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, H3D_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=list(derived))


def _slab_spec():
    """PMC on x_lo / x_hi (H normal to them), magnetic insulation on y_lo / y_hi (E = E_y normal to them), z faces
    holding the applied H_x: the 1D slab H_x(z, t), J_y, E_y."""
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': MU0 * _SLAB_FIELD, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'sine',
                             'frequency': _SLAB_FREQUENCY, 'phase': 0.0})]
    return _spec('Copper slab in a sine field (3D H formulation, skin-effect loss)', _SLAB_SIZE, _SLAB_CELL,
                 [_box('slab', (0.0, 0.0, 0.0), _SLAB_SIZE)],
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], features,
                 {'time_step': 1.0 / (_SLAB_FREQUENCY * _SLAB_STEPS), 'time_scheme': 'bdf2'},
                 _SLAB_PERIODS / _SLAB_FREQUENCY,
                 [_value('Q_cycle', 'cycle_loss'), _value('E_loss', 'loss_energy'),
                  _value('balance_error', 'energy_balance_error')])


def _slab_cycle_loss() -> float:
    """Eddy loss per cycle [J] of the slab with H_m on both faces: A H_m^2 Re(k tanh(k d / 2)) / (sigma f), k =
    (1 + j) / delta (both faces, the 1D sinusoidal steady state)."""
    delta = math.sqrt(2.0 / (2.0 * math.pi * _SLAB_FREQUENCY * MU0 * _SLAB_SIGMA))
    wave = (1.0 + 1.0j) / delta
    power = (_SLAB_SIZE[0] * _SLAB_SIZE[1] * _SLAB_FIELD ** 2
             * (wave * cmath.tanh(0.5 * wave * _SLAB_SIZE[2])).real / _SLAB_SIGMA)
    return power / _SLAB_FREQUENCY


def _uniform_spec():
    """Every face at the default (the applied field held), a sigma_dc block inside, a B_y probe in it."""
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': _UNIFORM_FLUX[0], 'B_y': _UNIFORM_FLUX[1], 'B_z': _UNIFORM_FLUX[2],
                             'waveform': 'constant'}),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_y'})]
    low, high = _BLOCK
    geometry = [_box('block', (low, low, low), (high, high, high)),
                GeometrySpec('centre_point', 'point', dict(zip('xyz', _PROBE_POINT)))]
    return _spec('Conducting block in a constant oblique field (3D H formulation, uniform-field exactness)',
                 (_CUBE, _CUBE, _CUBE), _CUBE_CELL, geometry,
                 [MaterialSpec('metal', properties={'sigma_dc': _BLOCK_SIGMA}, selection=['block'])], features,
                 {'time_step': _UNIFORM_STEP, 'time_scheme': 'backward_euler'}, _UNIFORM_STEP * _UNIFORM_STEPS,
                 [_value('W_mag', 'magnetic_energy'), _value('P_loss', 'loss_power'),
                  _value('E_in', 'input_energy'), _value('balance_error', 'energy_balance_error'),
                  *(_value(f'm_{axis}', f'magnetic_moment_{axis}') for axis in 'xyz')])


def _saturable_spec():
    """The 'uniform' run with the whole cube of saturation_polarization material, no conductor (air_resistivity
    only): every face holds H0 = B0 / mu0 (the H formulation holds H_t), the cube relaxes to B = B(H0) along H0."""
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': _UNIFORM_FLUX[0], 'B_y': _UNIFORM_FLUX[1], 'B_z': _UNIFORM_FLUX[2],
                             'waveform': 'constant'}),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_y'})]
    geometry = [_box('core', (0.0, 0.0, 0.0), (_CUBE, _CUBE, _CUBE)),
                GeometrySpec('centre_point', 'point', dict(zip('xyz', _PROBE_POINT)))]
    return _spec('Saturating cube in a constant oblique field (3D H formulation, co-energy exactness)',
                 (_CUBE, _CUBE, _CUBE), _CUBE_CELL, geometry,
                 [MaterialSpec('iron', properties={'mu_dc': _SAT_PERMEABILITY,
                                                   'saturation_polarization': _SAT_POLARIZATION},
                               selection=['core'])], features,
                 {'time_step': _UNIFORM_STEP, 'time_scheme': 'backward_euler', 'nonlinear_tolerance': 1e-9,
                  'nonlinear_max_iterations': 100}, _UNIFORM_STEP * _UNIFORM_STEPS,
                 [_value('W_mag', 'magnetic_energy'), _value('E_in', 'input_energy'),
                  _value('balance_error', 'energy_balance_error')])


def saturated_stored_energy(field_strength, permeability, polarization) -> tuple:
    """(B(H0) [T], stored energy density int_0^B H dB = H0 B - W(H0) [J/m^3]) of the Frohlich-Kennelly curve B = mu0
    H + J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s, written out independently of saturation.py (W = mu0 H^2 / 2 +
    J_s (a H - ln(1 + a H)) / a)."""
    slope = MU0 * (permeability - 1.0) / polarization
    scaled = slope * field_strength
    flux = MU0 * field_strength + polarization * scaled / (1.0 + scaled)
    coenergy = 0.5 * MU0 * field_strength ** 2 + polarization * (scaled - math.log1p(scaled)) / slope
    return flux, field_strength * flux - coenergy


def _wire_spec(half):
    """The bar with a conductor feature carrying I from t = 0+ (constant waveform), every outer face at the default
    (the line field of the current); half: the window and bar cut at x = 0.025 m with a symmetry feature on x_hi (the
    joined conductor's current I, the drawn part I / 2)."""
    low, high = _BAR
    size = (0.5 * _WIRE_WINDOW[0],) + _WIRE_WINDOW[1:] if half else _WIRE_WINDOW
    bar_high = 0.5 * (low + high) if half else high
    features = [FeatureSpec('wire', 'conductor', ['bar'], {'current': _WIRE_CURRENT, 'waveform': 'constant'}),
                FeatureSpec('bar_J', 'probe', ['bar_point'], {'component': 'J_z'})]
    if half:
        features.append(FeatureSpec('midplane', 'symmetry', ['x_hi']))
    probe = _WIRE_HALF_PROBE if half else _WIRE_PROBE
    geometry = [_box('bar', (low, low, 0.0), (bar_high, high, _WIRE_WINDOW[2])),
                GeometrySpec('bar_point', 'point', dict(zip('xyz', probe)))]
    return _spec(f"Bar with a DC transport current{' (half model on a symmetry plane)' if half else ''} (3D H "
                 'formulation, Joule loss)', size, _WIRE_CELL, geometry,
                 [MaterialSpec('metal', properties={'sigma_dc': _BAR_SIGMA}, selection=['bar'])], features,
                 {'time_step': _WIRE_STEP, 'time_scheme': 'backward_euler'}, _WIRE_STEP * _WIRE_STEPS,
                 [_value('P_wire', 'wire_loss'), _value('V_wire', 'wire_voltage'), _value('I_wire', 'wire_current'),
                  _value('E_in', 'input_energy'), _value('balance_error', 'energy_balance_error')])


def _half_cube_spec():
    """The 'uniform' run on x in [0, _CUBE / 2] with a symmetry feature on x_hi, the field along x (normal to the
    plane), the block cut at the plane."""
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': _HALF_FLUX, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'constant'}),
                FeatureSpec('midplane', 'symmetry', ['x_hi']),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_x'})]
    low, high = _BLOCK
    geometry = [_box('block', (low, low, low), (0.5 * _CUBE, high, high)),
                GeometrySpec('centre_point', 'point', dict(zip('xyz', _HALF_PROBE_POINT)))]
    return _spec('Conducting block in a constant field, half model on a symmetry plane (3D H formulation)',
                 (0.5 * _CUBE, _CUBE, _CUBE), _CUBE_CELL, geometry,
                 [MaterialSpec('metal', properties={'sigma_dc': _BLOCK_SIGMA}, selection=['block'])], features,
                 {'time_step': _UNIFORM_STEP, 'time_scheme': 'backward_euler'}, _UNIFORM_STEP * _UNIFORM_STEPS,
                 [_value('W_mag', 'magnetic_energy'), _value('P_loss', 'loss_power'),
                  _value('E_in', 'input_energy'), _value('balance_error', 'energy_balance_error'),
                  *(_value(f'm_{axis}', f'magnetic_moment_{axis}') for axis in 'xyz')])


def _check(results_by_name):
    """slab: the last period's cycle_loss against _slab_cycle_loss, the energy balance; uniform: the magnetic energy,
    the final loss power, the moment, the probed B_y and the energy balance."""
    checks = SubChecks()
    slab = results_by_name['slab'].summary()['derived']
    checks.add_relative('slab_cycle_loss', float(slab['Q_cycle']), _slab_cycle_loss(), _SLAB_TOLERANCE)
    checks.add_error('slab_energy_balance', abs(float(slab['balance_error'])) / abs(float(slab['E_loss'])),
                     _BALANCE_TOLERANCE)
    results = results_by_name['uniform']
    uniform = results.summary()['derived']
    flux = math.sqrt(sum(value * value for value in _UNIFORM_FLUX))
    volume = _CUBE ** 3
    energy = 0.5 * flux ** 2 / MU0 * volume
    checks.add_relative('uniform_magnetic_energy', float(uniform['W_mag']), energy, _ENERGY_TOLERANCE)
    duration = _UNIFORM_STEP * _UNIFORM_STEPS
    checks.add_error('uniform_final_loss', abs(float(uniform['P_loss'])) * duration / energy, _ZERO_TOLERANCE)
    moment = math.sqrt(sum(float(uniform[f'm_{axis}']) ** 2 for axis in 'xyz'))
    checks.add_error('uniform_moment', moment / (flux / MU0 * volume), _ZERO_TOLERANCE)
    probe = results.result(_PHYSICS, 'centre_B')
    values = np.asarray(probe['values'], dtype=np.float64)
    checks.add_error('uniform_probe_B_y', abs(float(values[-1]) - _UNIFORM_FLUX[1]) / flux, _FLUX_TOLERANCE)
    checks.add_error('uniform_energy_balance', abs(float(uniform['balance_error'])) / abs(float(uniform['E_in'])),
                     _BALANCE_TOLERANCE)
    results = results_by_name['saturable']
    saturable = results.summary()['derived']
    flux_density, density = saturated_stored_energy(flux / MU0, _SAT_PERMEABILITY, _SAT_POLARIZATION)
    saturated = density * volume
    checks.add_relative('saturable_magnetic_energy', float(saturable['W_mag']), saturated, _SAT_TOLERANCE)
    values = np.asarray(results.result(_PHYSICS, 'centre_B')['values'], dtype=np.float64)
    expected_flux = flux_density * _UNIFORM_FLUX[1] / flux
    checks.add_error('saturable_probe_B_y', abs(float(values[-1]) - expected_flux) / flux_density, _FLUX_TOLERANCE)
    checks.add_error('saturable_energy_balance',
                     abs(float(saturable['balance_error'])) / abs(float(saturable['E_in'])), _BALANCE_TOLERANCE)
    return checks.result(slab_cycle_loss_expected_J=_slab_cycle_loss(), uniform_energy_expected_J=energy,
                         saturable_energy_expected_J=saturated, saturable_flux_expected_T=flux_density)


def _check_transport(results_by_name):
    """wire / wire_half: the bar's J_z = I / A, wire_loss = I^2 L / (sigma A), wire_voltage = I L / (sigma A),
    wire_current = I (the joined conductor's in the half model), the energy balance; half_cube: the whole cube's
    magnetic energy, the held B_x, no final loss, no moment, the energy balance."""
    checks = SubChecks()
    area = (_BAR[1] - _BAR[0]) ** 2
    resistance = _WIRE_WINDOW[2] / (_BAR_SIGMA * area)
    for name in ('wire', 'wire_half'):
        results = results_by_name[name]
        derived = results.summary()['derived']
        current_density = np.asarray(results.result(_PHYSICS, 'bar_J')['values'], dtype=np.float64)
        checks.add_relative(f'{name}_J_z', float(current_density[-1]), _WIRE_CURRENT / area, _WIRE_TOLERANCE)
        checks.add_relative(f'{name}_loss', float(derived['P_wire']), _WIRE_CURRENT ** 2 * resistance, _WIRE_TOLERANCE)
        checks.add_relative(f'{name}_voltage', float(derived['V_wire']), _WIRE_CURRENT * resistance, _WIRE_TOLERANCE)
        checks.add_relative(f'{name}_current', float(derived['I_wire']), _WIRE_CURRENT, 1e-12)
        checks.add_error(f'{name}_energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_in'])),
                         _BALANCE_TOLERANCE)
    results = results_by_name['half_cube']
    half = results.summary()['derived']
    volume = _CUBE ** 3
    energy = 0.5 * _HALF_FLUX ** 2 / MU0 * volume
    checks.add_relative('half_cube_magnetic_energy', float(half['W_mag']), energy, _ENERGY_TOLERANCE)
    checks.add_error('half_cube_final_loss', abs(float(half['P_loss'])) * _UNIFORM_STEP * _UNIFORM_STEPS / energy,
                     _ZERO_TOLERANCE)
    moment = math.sqrt(sum(float(half[f'm_{axis}']) ** 2 for axis in 'xyz'))
    checks.add_error('half_cube_moment', moment / (abs(_HALF_FLUX) / MU0 * volume), _ZERO_TOLERANCE)
    values = np.asarray(results.result(_PHYSICS, 'centre_B')['values'], dtype=np.float64)
    checks.add_error('half_cube_probe_B_x', abs(float(values[-1]) - _HALF_FLUX) / abs(_HALF_FLUX), _FLUX_TOLERANCE)
    checks.add_error('half_cube_energy_balance', abs(float(half['balance_error'])) / abs(float(half['E_in'])),
                     _BALANCE_TOLERANCE)
    return checks.result(wire_loss_expected_W=_WIRE_CURRENT ** 2 * resistance, half_cube_energy_expected_J=energy)


H3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h3d_slab_and_uniform_field',
        label='Magnetic fields, H formulation 3D: skin-effect loss of a copper slab and a uniform applied field '
              '(linear and saturating)',
        description=(
            f"magnetic_fields_h_transient_3d on builtin Kuhn tetrahedra, three runs. 'slab': copper (sigma "
            f'{_SLAB_SIGMA:g} S/m) filling a {_SLAB_SIZE[0] * 1e3:g} x {_SLAB_SIZE[1] * 1e3:g} x '
            f'{_SLAB_SIZE[2] * 1e3:g} mm window ({_SLAB_CELL * 1e3:g} mm cubes), perfect_magnetic_conductor on x_lo / '
            'x_hi, magnetic_insulation on y_lo / y_hi, an external_field B_x = mu0 H_m sin(2 pi f t) held on z_lo / '
            f'z_hi (H_m {_SLAB_FIELD:g} A/m, f {_SLAB_FREQUENCY:g} Hz), {_SLAB_PERIODS} periods of {_SLAB_STEPS} BDF2 '
            "steps: the last period's cycle_loss against the 1D skin-effect loss A H_m^2 Re(k tanh(k d / 2)) / "
            f'(sigma f), k = (1 + j) / delta (tolerance {_SLAB_TOLERANCE:g}), |energy_balance_error| / loss_energy '
            f"<= {_BALANCE_TOLERANCE:g}. 'uniform': a {_CUBE * 1e2:g} cm cube ({_CUBE_CELL * 1e2:g} cm cubes) with a "
            f'conducting block (sigma {_BLOCK_SIGMA:g} S/m) in its middle, a constant external_field B0 = '
            f'{_UNIFORM_FLUX} T held on every face, {_UNIFORM_STEPS} backward-Euler steps of {_UNIFORM_STEP:g} s (the '
            'eddy modes die, the discrete div(mu H) stays 0): magnetic_energy = (1/2) |B0|^2 / mu0 V (relative '
            f'{_ENERGY_TOLERANCE:g}: the Whitney mass), the final loss_power x duration / that and |magnetic_moment| / (|H0| '
            f'V) <= '
            f'{_ZERO_TOLERANCE:g}, the probed element B_y = B0_y (relative to |B0| {_FLUX_TOLERANCE:g}: float32), '
            f"|energy_balance_error| / input_energy <= {_BALANCE_TOLERANCE:g}. 'saturable': the 'uniform' run with the "
            f'whole cube of a saturating material (mu_dc {_SAT_PERMEABILITY:g}, saturation_polarization '
            f'{_SAT_POLARIZATION:g} T: B = mu0 H + J_s a H / (1 + a H)) and no conductor (air_resistivity only), '
            'Newton tolerance 1e-9: the held H0 = B0 / mu0 relaxes to the uniform B(H0), magnetic_energy = (H0 B(H0) - '
            f'W(H0)) V with W the co-energy (relative {_SAT_TOLERANCE:g}: the saturable point quadrature and the '
            f'stored energy int H dB), the probed B_y = B(H0) H0_y / |H0| (relative {_FLUX_TOLERANCE:g}), the energy '
            'balance. Superconductors are not exercised.'),
        specs=lambda: {'slab': _slab_spec(), 'uniform': _uniform_spec(), 'saturable': _saturable_spec()},
        check=_check),
    SelfTestCase(
        name='magnetic_h3d_transport_and_mirror',
        label='Magnetic fields, H formulation 3D: DC transport current through a bar (full and half model) and a '
              'uniform field on a symmetry plane',
        description=(
            f"magnetic_fields_h_transient_3d on builtin Kuhn tetrahedra, three runs. 'wire': a square bar "
            f'({(_BAR[1] - _BAR[0]) * 1e2:g} cm side, sigma {_BAR_SIGMA:g} S/m) along z through a '
            f'{_WIRE_WINDOW[0] * 1e2:g} x {_WIRE_WINDOW[1] * 1e2:g} x {_WIRE_WINDOW[2] * 1e2:g} cm window '
            f'({_WIRE_CELL * 1e3:g} mm cubes), a conductor feature with a constant current I = {_WIRE_CURRENT:g} A '
            '(from t = 0+: a DC step), every outer face at the default (the held line field of the current, the bar\'s '
            f'end patches natural), {_WIRE_STEPS} backward-Euler steps of {_WIRE_STEP:g} s (the L/R transient decays): '
            'the probed J_z = I / A, wire_loss = I^2 L / (sigma A), wire_voltage = I L / (sigma A) (relative '
            f"{_WIRE_TOLERANCE:g}: the air's parallel path and float32), wire_current = I, |energy_balance_error| / "
            f"input_energy <= {_BALANCE_TOLERANCE:g}. 'wire_half': the same with window and bar cut at x = 2.5 cm "
            'and a symmetry feature on x_hi (the conductor joins its image: the same totals for the joined bar). '
            "'half_cube': the 'uniform' run on x in [0, 2 cm] with a symmetry feature on x_hi and B0 = "
            f'({_HALF_FLUX:g}, 0, 0) T normal to it: magnetic_energy = (1/2) B0^2 / mu0 of the whole cube (relative '
            f'{_ENERGY_TOLERANCE:g}: the image counts), the probed B_x = B0 (relative {_FLUX_TOLERANCE:g}), the final '
            f'loss_power and the unfolded moment <= {_ZERO_TOLERANCE:g}, the energy balance. The field outside the '
            'bar is not checked (the 5 mm cells resolve 1 / r poorly there).'),
        specs=lambda: {'wire': _wire_spec(False), 'wire_half': _wire_spec(True), 'half_cube': _half_cube_spec()},
        check=_check_transport),
)
