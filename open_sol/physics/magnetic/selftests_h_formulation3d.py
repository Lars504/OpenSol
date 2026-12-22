"""Self-tests of magnetic_fields_h_transient_3d (h_formulation3d.py, builtin Kuhn tetrahedra). Case one, two runs: the
eddy-current AC loss of a copper slab in a sine field tangential to its faces against the closed-form 1D skin-effect
loss (BDF2), and a constant oblique applied field over a window with a conducting block relaxing to the exact uniform
field (the magnetic energy (1/2) B0^2 / mu0 V, no final loss, no moment, the element B); the same applied field over a
saturating (J_s) cube relaxing to B = B(H0) (the stored energy (H0 B(H0) - W(H0)) V of the co-energy W); the energy
balance of all three.
Case two, three runs: a DC-stepped transport current through a straight bar crossing the window (the uniform J = I / A,
the Joule loss I^2 L / (sigma A) and the voltage I L / (sigma A) after the L/R transient), the same bar as a half model
on a symmetry plane (the joined conductor's totals), and the uniform-field run on half the cube with a symmetry plane
(the energy of the whole cube).
Case three, two runs: a superconducting slab one cube thick transversely (the copper-slab faces) in a field rising
over a quarter period to half its penetration field, constant J_c and Kim J_c(B): energy, loss and magnetisation against
an independent 1D power-law solution, the magnetisation against Bean (-Kim) loosely, the energy balance (the Newton
residual).
Case four, one run: the case-two bar driven by a DC voltage source through a resistor of an external circuit (the DC
end current V / (R + R_bar), the bar voltage, the field's input energy against the circuit's sum dt V I, the energy
balance).
Case five, one run and a scripted pair: a copper slab periodic along x and y (periodic conditions) under a stepped
field against the 1D diffusion series (probe, loss with the copies, energy balance), and a half-turn antiperiodic
sector against its full model (element B and J, energies); the eddy losses of an applied field along both cuts and of
a permeability changing at constant H.
Case six, three runs: a permeable block in a constant field inside a cartesian infinite-element layer against
magnetostatics_3d (P1) with the same layer (the DC limit: B_abs probes, the energy balance) and the truncated window.
Case seven, scripted on a few hundred tetrahedra: a square ring closed inside the window, whose four poorly conducting
legs between nearly ideal corner cubes give its resistance in closed form, driven by a voltage, by a current (also as a
superconductor), by an external circuit and as half a ring on an odd mirror plane; the duality of the two drives over a
transient; the refusals of bodies that are no single ring.
Case eight, scripted on a few hundred tetrahedra: a permanent magnet beside iron and copper against the linear elements
of magnetostatics_3d on the same mesh (the static start is the same discrete field), kept by the steps, as an
antiperiodic quarter too, and as the end state of a ramped remanence.
Case nine, scripted on 48 tetrahedra: Jiles-Atherton iron with an oblique cyclic H held on every face (vector model)
against the scalar reference of the 2D case, a step repeated after restore_solution; the 3-component law alone on the
rotated path of the 2-component one.
Registered by definition_h3d (H3D_SELFTEST_CASES)."""
import cmath
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_3d import MAGNETOSTATICS_3D_TYPE_NAME, _box
from .selftests_infinite import (_IMPROVEMENT, _NEDELEC_BLOCK_MU, _NEDELEC_CELL, _NEDELEC_FIELD, _NEDELEC_UNIT,
                                 _nedelec_window, _units)
from .selftests_transient3d import _SLAB_CELL as _STEP_CELL
from .selftests_transient3d import _SLAB_FIELD as _STEP_FIELD
from .selftests_transient3d import _SLAB_RANGE as _STEP_RANGE
from .selftests_transient3d import _SLAB_RUNS as _STEP_RUNS
from .selftests_transient3d import _SLAB_SIGMA as _STEP_SIGMA
from .selftests_transient3d import _SLAB_SIZE as _STEP_SIZE
from .selftests_transient3d import _SLAB_SKIP as _STEP_SKIP
from .selftests_transient3d import _SLAB_STEP as _STEP_DT
from .selftests_transient3d import _SLAB_STEPS as _STEP_COUNT
from .selftests_transient3d import _slab_centre_flux, _slab_eddy_loss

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
# ---- run of magnetic_h3d_circuit_wire_dc: the 'wire' bar driven by V1 (DC) through R1 of an external circuit ----
_CIRCUIT_SOURCE = 1.0                  # V
_CIRCUIT_RESISTANCE = 1e-5             # Ohm: = R_bar = L / (sigma A) (both terms of V / (R + R_bar) count alike)
# L ~ 3.5 nH (the held boundary at ~2.5 cm): L / (R + R_bar) ~ 0.2 ms and the bar's diffusion time ~ 6e-5 s decay by
# ~1e-11 over the 6 backward-Euler steps of 10 ms (_WIRE_STEP, _WIRE_STEPS)
_CIRCUIT_ENERGY_TOLERANCE = 1e-6       # field input energy against sum dt V I of the circuit series (the port voltage
#                                        is the field reaction: equal to the solve's round-off)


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


def _circuit_wire_spec():
    """The 'wire' bar with a conductor feature of drive 'circuit', the netlist V1 (DC) -> R1 -> X1 (the bar) -> ground,
    circuit probes of V(a) and I(X1); every outer face at the default (the line field of the circuit current)."""
    low, high = _BAR
    netlist = f'V1 in 0 DC {_CIRCUIT_SOURCE:g}\nR1 in a {_CIRCUIT_RESISTANCE:g}\nX1 a 0 wire'
    features = [FeatureSpec('wire', 'conductor', ['bar'], {'drive': 'circuit'}),
                FeatureSpec('supply', 'external_circuit', [], {'netlist': netlist}),
                FeatureSpec('v_wire', 'circuit_probe', [], {'quantity': 'V(a)'}),
                FeatureSpec('i_wire', 'circuit_probe', [], {'quantity': 'I(X1)'})]
    return _spec('Bar driven by a voltage source through a resistor (3D H formulation, external circuit)',
                 _WIRE_WINDOW, _WIRE_CELL, [_box('bar', (low, low, 0.0), (high, high, _WIRE_WINDOW[2]))],
                 [MaterialSpec('metal', properties={'sigma_dc': _BAR_SIGMA}, selection=['bar'])], features,
                 {'time_step': _WIRE_STEP, 'time_scheme': 'backward_euler'}, _WIRE_STEP * _WIRE_STEPS,
                 [_value('I_wire', 'wire_current'), _value('V_wire', 'wire_voltage'), _value('E_in', 'input_energy'),
                  _value('balance_error', 'energy_balance_error')])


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


def _check_circuit_wire(results_by_name):
    """DC end state I = V / (R + R_bar), V_bar = R_bar I (the conductor scalars and the circuit's last samples); the
    field's input_energy against the circuit's backward-Euler sum dt_k V_k I_k; the field's energy balance."""
    results = results_by_name['run']
    derived = results.summary()['derived']
    bar_resistance = _WIRE_WINDOW[2] / (_BAR_SIGMA * (_BAR[1] - _BAR[0]) ** 2)
    current = _CIRCUIT_SOURCE / (_CIRCUIT_RESISTANCE + bar_resistance)
    voltage = results.result(_PHYSICS, 'v_wire')
    times = np.asarray(voltage['t'], dtype=np.float64)
    volts = np.asarray(voltage['values'], dtype=np.float64)
    amps = np.asarray(results.result(_PHYSICS, 'i_wire')['values'], dtype=np.float64)
    delivered = float(np.sum(np.diff(np.concatenate(([0.0], times))) * volts * amps))
    checks = SubChecks()
    checks.add_relative('dc_current', float(derived['I_wire']), current, _WIRE_TOLERANCE)
    checks.add_relative('dc_voltage', float(derived['V_wire']), bar_resistance * current, _WIRE_TOLERANCE)
    checks.add_relative('circuit_dc_current', float(amps[-1]), current, _WIRE_TOLERANCE)
    checks.add_relative('circuit_dc_voltage', float(volts[-1]), bar_resistance * current, _WIRE_TOLERANCE)
    checks.add_relative('input_energy_vs_circuit', float(derived['E_in']), delivered, _CIRCUIT_ENERGY_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_in'])),
                     _BALANCE_TOLERANCE)
    return checks.result(dc_current_expected_A=current, bar_resistance_ohm=bar_resistance)


# ---- magnetic_h3d_superconducting_slab: a slab one cube thick transversely, H_x rising to H_m < H_p ----
# The copper-slab layout (PMC x faces, insulation y faces, the applied H_x held on z_lo / z_hi): H_x(z), J_y, E_y. Its
# current crosses the insulation y faces (no return path in the window), so the moment 1/2 int (r - r_c) x J dV / V
# counts HALF of the slab magnetisation <H> - H_a (a closed loop's far-end returns would give the other half).
_SC_THICKNESS = 2e-3                   # m: the slab z in [0, d] filling the window
_SC_CELL = 5e-5                        # m: 1 x 1 x 40 Kuhn cubes (240 tetrahedra; ~10 cells across the flux front)
_SC_CRITICAL, _SC_INDEX, _SC_CRITICAL_FIELD = 1e8, 25.0, 1e-4   # J_c0 [A/m^2], n, E_c [V/m]
_SC_PENETRATION = 0.5 * _SC_CRITICAL * _SC_THICKNESS            # H_p = J_c d / 2 [A/m] (Bean, no Kim)
_SC_FIELD = 0.5 * _SC_PENETRATION      # H_m [A/m]
_SC_KIM_FIELD = 0.05                   # T: Kim B_0 of the 'kim' run (J_c at the surface 0.44 J_c0; front ~0.8 d / 2)
# H_a = H_m sin(2 pi f t) over a quarter period (monotonic 0 -> H_m): 1 Hz puts the surface E near E_c (mu0 omega H_m^2
# / 2 J_c), as magnetic_h_bean_cylinder_axial
_SC_FREQUENCY, _SC_STEPS = 1.0, 100    # Hz, backward-Euler steps over the quarter period
_SC_REFERENCE_CELLS, _SC_REFERENCE_SAMPLES = 200, 1000   # 1D reference: cells over d / 2, loss samples
# against the 1D power-law solution: ~10 cells across the front, one transverse cube (the Whitney field of a 1D H_x(z)
# needs transverse parts) and the steps; 'kim' also the one-step lag of J_c(B) (~1 % of J_c per step early on)
_SC_TOLERANCE, _SC_KIM_TOLERANCE = 0.05, 0.07
_SC_BEAN_TOLERANCE = 0.2               # Bean (-Kim) closed form: flux creep at n = 25 moves the power law off it
_SC_BALANCE_TOLERANCE = 1e-4           # |energy_balance_error| / loss_energy (the Newton residual, tolerance 1e-8)
_SC_REGION_TOLERANCE = 1e-9            # tape_energy against loss_energy (the window is the superconductor)
_SC_RUNS = {'power_law': 0.0, 'kim': _SC_KIM_FIELD}


def _superconducting_slab_spec(kim_field):
    """The slab filling the window, superconductor over it (Kim B_0 = kim_field, 0: J_c constant), the copper-slab
    faces, B_x = mu0 H_m sin(2 pi f t) held on z_lo / z_hi over a quarter period."""
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': MU0 * _SC_FIELD, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'sine',
                             'frequency': _SC_FREQUENCY, 'phase': 0.0}),
                FeatureSpec('tape', 'superconductor', ['slab'],
                            {'critical_current_density': _SC_CRITICAL, 'power_index': _SC_INDEX,
                             'critical_field': _SC_CRITICAL_FIELD, 'kim_field': kim_field})]
    size = (_SC_CELL, _SC_CELL, _SC_THICKNESS)
    quarter = 0.25 / _SC_FREQUENCY
    return _spec(f"Superconducting slab in a rising field ({'Kim J_c(B)' if kim_field else 'constant J_c'}; 3D H "
                 'formulation, E-J power law)', size, _SC_CELL, [_box('slab', (0.0, 0.0, 0.0), size)], [], features,
                 {'time_step': quarter / _SC_STEPS, 'time_scheme': 'backward_euler', 'nonlinear_tolerance': 1e-8,
                  'nonlinear_max_iterations': 100}, quarter,
                 [_value('W_mag', 'magnetic_energy'), _value('E_loss', 'loss_energy'), _value('E_in', 'input_energy'),
                  _value('balance_error', 'energy_balance_error'), _value('E_tape', 'tape_energy'),
                  _value('M_x', 'tape_magnetization_x')])


def _power_law_slab(kim_field) -> tuple:
    """(stored energy [J/m^3], loss [J/m^3], magnetisation <H> - H_a [A/m]) at the end of the quarter period by an
    independent 1D solution of the same power law on the half slab: H_x at the nodes s_i = i ds from the midplane (s_0,
    natural: E = 0 there by symmetry) to the surface (s_N held at H_a(t)), J = dH/ds per cell, J_c per cell at its mean
    B = mu0 |H| (Kim, no lag), the flux balance mu0 V_i dH_i/dt = E_i - E_(i-1) over the dual cells (V_0 = ds / 2);
    adaptive LSODA."""
    from scipy.integrate import solve_ivp
    half = 0.5 * _SC_THICKNESS
    width = half / _SC_REFERENCE_CELLS
    volumes = np.full(_SC_REFERENCE_CELLS, width)
    volumes[0] = 0.5 * width
    omega = 2.0 * math.pi * _SC_FREQUENCY
    end = 0.25 / _SC_FREQUENCY

    def state(time, inner):   # inner: H / H_m at the free nodes 0 .. N - 1
        levels = np.append(inner, math.sin(omega * time)) * _SC_FIELD
        current = np.diff(levels) / width
        critical = (_SC_CRITICAL / (1.0 + MU0 * np.abs(0.5 * (levels[1:] + levels[:-1])) / kim_field) if kim_field
                    else _SC_CRITICAL)
        ratio = current / critical
        with np.errstate(over='ignore'):   # LSODA trial states overflow |J / J_c|^24: inf, a rejected step
            return levels, current, _SC_CRITICAL_FIELD * np.abs(ratio) ** (_SC_INDEX - 1.0) * ratio

    def rate(time, inner):
        electric = state(time, inner)[2]
        return np.diff(np.concatenate(([0.0], electric))) / (MU0 * volumes * _SC_FIELD)

    times = np.linspace(0.0, end, _SC_REFERENCE_SAMPLES + 1)
    solution = solve_ivp(rate, (0.0, end), np.zeros(_SC_REFERENCE_CELLS), method='LSODA', t_eval=times, lband=1,
                         uband=1, rtol=1e-7, atol=1e-9, max_step=end / _SC_STEPS)
    if not solution.success:
        raise RuntimeError(f'the 1D power-law slab reference failed: {solution.message}')
    power = np.empty(times.size)
    for index, time in enumerate(times):
        _, current, electric = state(time, solution.y[:, index])
        power[index] = width * float(current @ electric)
    loss = float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(times)))
    if not (np.isfinite(solution.y).all() and math.isfinite(loss)):
        raise RuntimeError('the 1D power-law slab reference is not finite (an overflowed power law was accepted)')
    levels = state(end, solution.y[:, -1])[0]
    low, high = levels[:-1], levels[1:]
    stored = 0.5 * MU0 * width * float(np.sum(low * low + low * high + high * high)) / 3.0
    mean = width * float(np.sum(0.5 * (low + high))) / half
    return stored / half, loss / half, mean - float(levels[-1])


def _bean_magnetization(kim_field) -> float:
    """Bean's (kim_field 0) or the Bean-Kim critical-state magnetisation <H> - H_m of the slab after the monotonic rise
    to H_m (virgin state): <H> = (H_m^2 / 2 + mu0 H_m^3 / (3 B_0)) / (J_c0 d / 2), i.e. -H_m + H_m^2 / (2 H_p) without
    Kim."""
    kim = MU0 * _SC_FIELD ** 3 / (3.0 * kim_field) if kim_field else 0.0
    return (0.5 * _SC_FIELD ** 2 + kim) / (0.5 * _SC_CRITICAL * _SC_THICKNESS) - _SC_FIELD


def _check_superconducting_slab(results_by_name):
    """Per run: magnetic_energy and loss_energy per volume and 2 x tape_magnetization_x against the 1D power-law
    solution, the magnetisation against Bean (-Kim) (order check), the energy balance, tape_energy = loss_energy."""
    checks = SubChecks()
    volume = _SC_CELL * _SC_CELL * _SC_THICKNESS
    expected = {}
    for name, kim_field in _SC_RUNS.items():
        derived = results_by_name[name].summary()['derived']
        stored, loss, magnetization = _power_law_slab(kim_field)
        bean = _bean_magnetization(kim_field)
        tolerance = _SC_KIM_TOLERANCE if kim_field else _SC_TOLERANCE
        measured = 2.0 * float(derived['M_x'])   # the open slab: the moment counts half of <H> - H_a
        checks.add_relative(f'{name}_magnetic_energy', float(derived['W_mag']) / volume, stored, tolerance)
        checks.add_relative(f'{name}_loss_energy', float(derived['E_loss']) / volume, loss, tolerance)
        checks.add_relative(f'{name}_magnetization', measured, magnetization, tolerance)
        checks.add_relative(f'{name}_magnetization_bean', measured, bean, _SC_BEAN_TOLERANCE)
        losses = float(derived['E_loss'])
        checks.add_error(f'{name}_energy_balance', abs(float(derived['balance_error'])) / abs(losses),
                         _SC_BALANCE_TOLERANCE)
        checks.add_error(f'{name}_region_energy', abs(float(derived['E_tape']) - losses) / abs(losses),
                         _SC_REGION_TOLERANCE)
        expected.update({f'{name}_energy_expected_J_per_m3': stored, f'{name}_loss_expected_J_per_m3': loss,
                         f'{name}_magnetization_expected_A_per_m': magnetization,
                         f'{name}_bean_magnetization_A_per_m': bean})
    return checks.result(penetration_field_A_per_m=_SC_PENETRATION, **expected)



# ---- magnetic_h3d_periodic_slab_step ----
# The magnetic_transient_3d_slab_step slab in the 3D H formulation: copper filling a window 2 x 2 cubes across (x, y:
# both periodic) and d thick along z, H_x = H0 stepped on at t = 0+ on z_lo / z_hi by a constant external field
_STEP_CELLS = (3, 2)                                  # copies along x / y the totals count (x 3 x 2 = 6)
# m: half the 3D A-formulation case's cube: the probe's element has its centroid within 3/4 cube of the slab centre
# (~3e-3 of mu0 H0 on the slowest mode)
_STEP_CUBE = 0.5 * _STEP_CELL
_STEP_WIDTH = 2 * _STEP_CUBE                          # m: the window's x and y side (two cubes)
_STEP_THICKNESS = _STEP_RANGE[1] - _STEP_RANGE[0]     # m: d (32 cubes)
_STEP_PROBE_FRACTIONS = (0.37, 0.41, 0.493)           # of the window: near the slab centre, off the cube faces
_STEP_PROBE, _STEP_LOSS = _STEP_RUNS['linear'][1:]    # backward-Euler tolerances of the 3D A-formulation case
_STEP_BALANCE = 1e-6                                  # |energy_balance_error| / loss_energy (direct solves)
# ---- its scripted antiperiodic sub-check: a half turn about z vs the full model ----
_TURN_CUBE = 0.01                                     # m: Kuhn cubes
_TURN_CUBES = (2, 2, 2)                               # half box x in [nx c, 2 nx c] (mirrored onto x < nx c)
_TURN_SIGMA, _TURN_MU = 1e6, 5.0                      # S/m and relative mu of the block (mu0 sigma c^2 ~ 1.3 dt)
_TURN_FLUX = (2e-3, -1e-3, 0.0)                       # T: normal to the axis: -R B0 = B0 (its antiperiodic image)
_TURN_STEP, _TURN_STEPS = 1e-4, 2                     # s, backward-Euler steps
_TURN_AIR_RESISTIVITY = 1e-3                          # Ohm m: air still ~1e3 x the block's rho, curl-curl / mass ~1e3
_TURN_TOLERANCE = 1e-9                                # sector vs full: two direct solves of one discrete problem
# ---- its scripted loss sub-checks (_cell_ratios; the cube, sigma and air resistivity above) ----
_CELL_LAYERS, _CELL_FLUX = 8, 0.01                    # cubes across the conductor, T: rise per step / the held B0
_CELL_MU = (2.0, 2.0, 3.0, 5.0)                       # mu_dc per step of the permeability run
_CELL_MU_ARRAYS = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
_CELL_SLOW = 1e4                                      # step / (mu0 mu sigma width^2)
_CELL_TOLERANCE = 0.02                                # Kuhn cubes: the discrete loss lies ~0.9 % low at 8 layers


def _periodic_step_spec():
    """Copper filling a window 2 x 2 x 32 cubes, x_lo -> x_hi and y_lo -> y_hi periodic (_STEP_CELLS), the z faces
    holding a constant external field B_x = mu0 H0 (1D diffusion through z), a B_x probe near the centre."""
    size = (_STEP_WIDTH, _STEP_WIDTH, _STEP_THICKNESS)
    features = [FeatureSpec(f'cell_{axis}', 'periodic_condition', [f'{axis}_hi'],
                            {'source_face': f'{axis}_lo', 'periodicity': 'periodic', 'transform': 'translation',
                             'cells': cells})
                for axis, cells in zip('xy', _STEP_CELLS)]
    features += [FeatureSpec('applied', 'external_field', ['all'],
                             {'B_x': MU0 * _STEP_FIELD, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'constant'}),
                 FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_x'})]
    probe = {axis: fraction * extent for axis, fraction, extent in zip('xyz', _STEP_PROBE_FRACTIONS, size)}
    return _spec('Field step on a periodic copper slab (3D H formulation, periodic conditions)', size, _STEP_CUBE,
                 [_box('slab', (0.0, 0.0, 0.0), size), GeometrySpec('centre_point', 'point', probe)],
                 [MaterialSpec('copper', properties={'sigma_dc': _STEP_SIGMA}, selection=['slab'])], features,
                 {'time_step': _STEP_DT, 'time_scheme': 'backward_euler'}, _STEP_DT * _STEP_COUNT,
                 [_value('P_loss', 'loss_power'), _value('E_loss', 'loss_energy'),
                  _value('balance_error', 'energy_balance_error')])


class _Reflection:
    """x -> 2 x0 - x (the mirror that makes the half-turn cut's triangulation its own image; a _merged map)."""

    def __init__(self, x0):
        self.x0 = float(x0)

    def points(self, points):
        mirrored = np.array(points, dtype=np.float64)
        mirrored[:, 0] = 2.0 * self.x0 - mirrored[:, 0]
        return mirrored


def _half_turn_models():
    """(sector, full, maps, signs): the sector x in [0, 2 nx c], y in [0, ny c], z in [0, nz c] (a Kuhn half box
    mirrored across x = nx c), 180 deg antiperiodic about z through (nx c, 0) on y_lo; the full model its two copies
    (nodes merged, copy 0 first); a conducting permeable block against the cut (x > nx c, y < c, z < c) copied with the
    materials; both under the constant _TURN_FLUX, _TURN_STEPS backward-Euler steps."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from ...fem.periodic_constraints import SymmetryMap
    from .h_formulation3d import MagneticHTransientFEMPhysics3D
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _assign, _merged, _tiled
    nx, ny, nz = _TURN_CUBES
    cube = _TURN_CUBE
    centre = nx * cube
    half = structured_box_mesh(cube * np.arange(nx, 2 * nx + 1), cube * np.arange(ny + 1), cube * np.arange(nz + 1))
    points, tets = _merged(half.points, half.tets.astype(np.int64), [None, _Reflection(centre)], cube)
    sector_mesh = build_tetrahedron_mesh(points, tets, window=(0.0, 0.0, 0.0, 2 * centre, ny * cube, nz * cube))
    turn = SymmetryMap('rotation', angle=math.pi, centre=(centre, 0.0, 0.0), axis=2)
    maps, signs = [None, turn], [1.0, -1.0]
    points, tets = _merged(sector_mesh.points, sector_mesh.tets.astype(np.int64), maps, cube)
    full_mesh = build_tetrahedron_mesh(points, tets, window=(0.0, -ny * cube, 0.0, 2 * centre, ny * cube, nz * cube))
    x, y, z = sector_mesh.centroids().T
    block = (x > centre) & (y < cube) & (z < cube)
    mu, sigma = np.where(block, _TURN_MU, 1.0), np.where(block, _TURN_SIGMA, 0.0)
    properties = {name: np.asarray(values, dtype=np.float32) for name, values in (
        ('mu_dc_xx', mu), ('mu_dc_yy', mu), ('mu_dc_zz', mu),
        ('sigma_dc_xx', sigma), ('sigma_dc_yy', sigma), ('sigma_dc_zz', sigma))}
    condition = periodic_condition('turn', ['y_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 180.0, 'axis': 'z',
                                                      'centre_x': centre, 'centre_y': 0.0, 'centre_z': 0.0},
                                   sector_mesh.window)

    def run(mesh, arrays, periodic):
        domain = TetrahedronDomain(mesh, backend='cpu')
        physics = MagneticHTransientFEMPhysics3D(domain, _TURN_STEP, air_resistivity=_TURN_AIR_RESISTIVITY)
        _assign(domain, arrays)
        if periodic is not None:
            physics.add_periodic_condition(periodic)
        physics.add_external_field('applied', *_TURN_FLUX, waveform='constant')
        physics.finalize()
        for index in range(_TURN_STEPS):
            physics.step(index * _TURN_STEP, _TURN_STEP)
        return physics

    sector = run(sector_mesh, properties, condition)
    full = run(full_mesh, _tiled(properties, maps, signs), None)
    return sector, full, maps, signs


def _cell_model(cubes, layers, axes, flux, step, waveform='constant', permeability=1.0, pmc=()):
    """MagneticHTransientFEMPhysics3D (BDF2, not yet built) on cubes = (nx, ny, nz) Kuhn cubes: conducting where a cube
    column x index lies in `layers`, periodic along the `axes`, an external field, perfect magnetic conductor faces."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh, window_faces
    from .h_formulation3d import MagneticHTransientFEMPhysics3D
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _assign
    mesh = structured_box_mesh(*(_TURN_CUBE * np.arange(count + 1) for count in cubes))
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticHTransientFEMPhysics3D(domain, step, air_resistivity=_TURN_AIR_RESISTIVITY, time_scheme='bdf2')
    conducting = np.isin(np.floor(mesh.centroids()[:, 0] / _TURN_CUBE).astype(np.int64), list(layers))
    sigma = np.where(conducting, _TURN_SIGMA, 0.0).astype(np.float32)
    _assign(domain, {**{key: np.full(mesh.n_elements, permeability, dtype=np.float32) for key in _CELL_MU_ARRAYS},
                     **{f'sigma_dc_{axis}': sigma for axis in ('xx', 'yy', 'zz')}})
    for axis in axes:
        physics.add_periodic_condition(periodic_condition(
            f'cell_{axis}', [f'{axis}_hi'], {'source_face': f'{axis}_lo', 'periodicity': 'periodic',
                                             'transform': 'translation', 'cells': 1}, mesh.window))
    for face in pmc:
        physics.set_perfect_magnetic_conductor(window_faces(mesh, face))
    physics.add_external_field('applied', *flux, waveform=waveform)
    return physics


def _cell_ratios() -> dict:
    """loss_power / (sigma B'^2 d^3 / 12 x face area) of two conductors _CELL_LAYERS cubes thick, one cube along the
    other axes, x and y periodic (y first), steps long against the eddy time (B' uniform): 'cut_drive', a plate normal
    to x that crosses the y cut, air at the x cut, in a B_z rising by _CELL_FLUX per step (no held face lies along z);
    'permeability', a slab normal to z between faces holding H_x while mu_dc takes the values _CELL_MU (BDF2)."""
    from .waveforms import Waveform
    ratios = {}
    thickness = _CELL_LAYERS * _TURN_CUBE
    step = _CELL_SLOW * MU0 * max(_CELL_MU) * _TURN_SIGMA * (thickness + 2 * _TURN_CUBE) ** 2
    ramp = Waveform('expression', function=lambda time: time / step, text='t / step')
    for name, cubes, layers, flux, waveform, mu in (
            ('cut_drive', (_CELL_LAYERS + 2, 1, 1), range(1, _CELL_LAYERS + 1), (0.0, 0.0, _CELL_FLUX), ramp,
             (1.0, 1.0)),
            ('permeability', (1, 1, _CELL_LAYERS), (0,), (_CELL_FLUX, 0.0, 0.0), 'constant', _CELL_MU)):
        physics = _cell_model(cubes, layers, 'yx', flux, step, waveform, mu[0])
        physics.finalize()
        for index, value in enumerate(mu):
            for key in _CELL_MU_ARRAYS:
                physics.domain.materials.assign(key, None, value)
            physics.materials_changed(frozenset(_CELL_MU_ARRAYS))
            physics.step(index * step, step)
        change = (_CELL_FLUX if name == 'cut_drive'
                  else _CELL_FLUX * (1.5 * mu[-1] - 2.0 * mu[-2] + 0.5 * mu[-3]))
        expected = _TURN_SIGMA * (change / step) ** 2 * thickness ** 3 / 12.0 * _TURN_CUBE ** 2
        ratios[name] = physics.scalars()['loss_power'] / expected
    return ratios


def _check_periodic_step(results_by_name):
    """The probed B_x (t >= _STEP_SKIP dt) against the slab series (max error / mu0 H0), the final loss_power against
    cells x width^2 x the series loss per unit area (selftests_transient3d's loss over its x y section / that area), the
    energy balance; the half-turn sector against its full model (element B and J, energies; window_mirror_factor 2); the
    eddy losses of an applied field along both cuts and of a changing permeability (_cell_ratios); the refusals of two
    plates per cell and of a one-sided perfect magnetic conductor along the field, and their overridden builds."""
    from .selftests_periodic_symmetry import _flux_error, _overridable
    results = results_by_name['run']
    derived = results.summary()['derived']
    probe = results.result(_PHYSICS, 'centre_B')
    times = np.asarray(probe['t'], dtype=np.float64)
    values = np.asarray(probe['values'], dtype=np.float64)
    kept = times >= _STEP_SKIP * _STEP_DT * (1.0 - 1e-9)
    error = float(np.abs(values[kept] - _slab_centre_flux(times[kept])).max()) / (MU0 * _STEP_FIELD)
    per_area = _slab_eddy_loss(_STEP_DT * _STEP_COUNT) / (_STEP_SIZE[0] * _STEP_SIZE[1])   # W/m^2 of slab face
    expected = _STEP_CELLS[0] * _STEP_CELLS[1] * _STEP_WIDTH ** 2 * per_area
    checks = SubChecks()
    checks.add_error('centre_B', error, _STEP_PROBE, samples=int(kept.sum()))
    checks.add_relative('loss_power', float(derived['P_loss']), expected, _STEP_LOSS)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_loss'])),
                     _STEP_BALANCE)
    sector, full, maps, signs = _half_turn_models()

    def element(physics, quantity):
        return np.stack([physics._element_values[f'{quantity}_{axis}'] for axis in 'xyz'], axis=1)

    checks.add('turn_sector_factor', sector.window_mirror_factor == 2.0, sector.window_mirror_factor)
    for quantity in ('B', 'J'):
        checks.add_error(f'turn_{quantity}_elements', _flux_error(element(sector, quantity), element(full, quantity),
                                                                  maps, signs), _TURN_TOLERANCE)
    sector_scalars, full_scalars = sector.scalars(), full.scalars()
    for name in ('magnetic_energy', 'loss_energy', 'input_energy'):
        checks.add_relative(f'turn_{name}', sector_scalars[name], full_scalars[name], _TURN_TOLERANCE)
    for name, ratio in _cell_ratios().items():
        checks.add_relative(f'{name}_loss_power', ratio, 1.0, _CELL_TOLERANCE)

    def build(cubes, layers, axes, pmc=()):
        def build_checked(check):
            physics = _cell_model(cubes, layers, axes, (0.0, 0.0, _CELL_FLUX), 1.0, pmc=pmc)
            physics.domain.model_check = check
            physics.finalize()
        return build_checked

    _overridable(checks, 'two_plates', build((5, 1, 1), (1, 3), 'yx'), 'separate conducting bodies')
    _overridable(checks, 'one_sided_pmc', build((1, 2, 1), (), 'x', ['y_lo']), 'net current through the cell')
    return checks.result(loss_power_expected_W=expected, turn_loss_energy_J=full_scalars['loss_energy'],
                         turn_elements=[sector.domain.mesh.n_elements, full.domain.mesh.n_elements])


# ---- infinite elements: the permeable block of selftests_infinite's edge-element case in a constant field ----
# Half model (symmetry on x_lo, B0 along x normal to it), builtin Kuhn cubes of 2 units, the modelled region 6 x 10 x
# 10 units inside a cartesian frame layer 6 units thick on the other five faces. Without a conductor the H
# formulation relaxes to a curl-free H = grad psi whose discrete div(mu H) and interface load are those of the P1
# reduced scalar potential of magnetostatics_3d with the same layer (the Whitney mass of gradients is the P1 stiffness
# at the same rule): the two agree to the relaxation and round-off.
_LAYER_DT = 1e-7                       # s: rho_air dt / (mu0 h^2) ~ 1e7 (the stretched outer cells ~1e3)
_LAYER_STEPS = 4                       # backward-Euler steps (each leaves <= ~1e-3 of the slowest curl mode)
_LAYER_PROBES = {'block': (0.6, 5.1, 5.6), 'air': (4.6, 5.1, 5.6)}   # units from (0, offset, offset): off cube faces
_LAYER_TOLERANCE = 1e-5                # |B_abs - B_abs reference| / B0: the relaxation, round-off and float32 fields
_LAYER_BALANCE = 1e-6                  # |energy_balance_error| / input_energy (the input: the applied field's work)
_LAYER_IMPROVEMENT = _IMPROVEMENT      # worst layer error / worst truncated-window error


def _layer_spec(type_name, layer):
    """The block in B_x = _NEDELEC_FIELD: 'layer' True: the window with the cartesian frame layer (selection 'layer' =
    window minus the modelled region, centred on the symmetry plane); False: the modelled region alone (the field held
    on its faces). type_name: this physics (constant waveform, backward Euler) or magnetostatics_3d ('linear': P1, the
    DC limit)."""
    size, (low, high) = _nedelec_window(layer)
    offset = low[1] / _NEDELEC_UNIT
    centre = 0.5 * (low[1] + high[1])
    applied = {'B_x': _NEDELEC_FIELD, 'B_y': 0.0, 'B_z': 0.0}
    if type_name == H3D_TYPE_NAME:
        applied['waveform'] = 'constant'
    geometry = [_box('block', _units(0, offset + 2, offset + 2), _units(4, offset + 8, offset + 8))]
    features = [FeatureSpec('midplane', 'symmetry', ['x_lo']),
                FeatureSpec('applied', 'external_field', ['all'], applied)]
    for name, (x, y, z) in _LAYER_PROBES.items():
        geometry.append(GeometrySpec(f'p_{name}', 'point', dict(zip('xyz', _units(x, offset + y, offset + z)))))
        features.append(FeatureSpec(f'probe_{name}', 'probe', [f'p_{name}'], {'component': 'B_abs'}))
    if layer:
        geometry += [_box('window_box', (0.0, 0.0, 0.0), size), _box('region', low, high),
                     GeometrySpec('layer', 'difference', {'base': 'window_box', 'subtract': ['region']})]
        features.append(FeatureSpec('open_space', 'infinite_elements', ['layer'],
                                    {'geometry_type': 'cartesian', 'center_x': 0.0, 'center_y': centre,
                                     'center_z': centre}))
    if type_name == H3D_TYPE_NAME:
        settings = {'time_step': _LAYER_DT, 'time_scheme': 'backward_euler'}
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _LAYER_DT * _LAYER_STEPS})
        derived = [_value('E_in', 'input_energy'), _value('balance_error', 'energy_balance_error')]
    else:
        settings, study, derived = {'discretization': 'linear'}, StudySpec(type=STATIONARY_STUDY), []
    return ModelSpec(
        title=f"Self-test: a permeable block in a field, {'infinite elements' if layer else 'truncated'} "
              f'({type_name})',
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=geometry,
        materials=[MaterialSpec('block', properties={'mu_dc': _NEDELEC_BLOCK_MU}, selection=['block'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_NEDELEC_CELL,
                         mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _layer_runs():
    return {'layer': _layer_spec(H3D_TYPE_NAME, True), 'reference': _layer_spec(MAGNETOSTATICS_3D_TYPE_NAME, True),
            'truncated': _layer_spec(H3D_TYPE_NAME, False)}


def _check_layer(results_by_name):
    """Per probe |B_abs(layer) - B_abs(reference)| / B0, the worst of them against the truncated window's worst, the
    energy balance of the layer run."""
    checks = SubChecks()
    values = {run: {name: last_value(results_by_name[run], _PHYSICS, f'probe_{name}') for name in _LAYER_PROBES}
              for run in ('layer', 'reference', 'truncated')}
    errors = {run: {name: abs(values[run][name] - values['reference'][name]) / _NEDELEC_FIELD
                    for name in _LAYER_PROBES} for run in ('layer', 'truncated')}
    for name, error in errors['layer'].items():
        checks.add_error(f'{name}_B_vs_magnetostatics_3d', error, _LAYER_TOLERANCE)
    worst, truncated = max(errors['layer'].values()), max(errors['truncated'].values())
    checks.add_error('vs_truncated', worst / truncated if truncated > 0.0 else math.inf, _LAYER_IMPROVEMENT)
    layer = results_by_name['layer'].summary()['derived']
    checks.add_error('energy_balance', abs(float(layer['balance_error'])) / abs(float(layer['E_in'])), _LAYER_BALANCE)
    return checks.result(B_abs=values, truncated_errors=errors['truncated'])


# ---- closed rings: 3 x 3 cubes without the middle one, one cube thick, inside a window of 5 x 5 x 3 cubes ----
_RING_CUBE = 0.01                      # m: h; the ring one cube off every face
_RING_SIGMA = 1e5                      # S/m of the four legs (the cubes between the corners)
_RING_CORNER_SIGMA = 1e9               # S/m of the corner cubes: equipotential leg ends, J uniform in the legs
_RING_RESISTANCE = 4.0 / (_RING_SIGMA * _RING_CUBE)   # Ohm: four legs h / (sigma h^2)
_RING_VOLTAGE = 100.0 * _RING_RESISTANCE               # V: 100 A
_RING_INDEX, _RING_CRITICAL = 5.0, 1e6  # superconducting legs: E = E_c (J / J_c)^n, J_c h^2 = 100 A,
_RING_CRITICAL_FIELD = _RING_CRITICAL / _RING_SIGMA    # V/m: the resistance of the normal legs at J_c
_RING_SC_CURRENT = 80.0                # A
_RING_SLOW, _RING_STEPS = 1.0, 4       # s, backward-Euler steps: L / R ~ 5 us, the corners' eddy currents ~ 10 ms
_RING_FAST, _RING_FAST_STEPS = 5e-6, 3   # s ~ L / R: the transient of the duality check
_RING_TOLERANCE = 1e-3                 # the corners' resistance (~1e-4) and the air's parallel path (~1e-5)
_RING_DUAL = 1e-6                      # two solves of one discrete problem
_RING_MOMENT = 0.2                     # the moment against I (2 h)^2 (the sense of the current; the corners' paths)


def _ring_model(step, plan='ring', half=False, superconducting=False, netlist=None, **drive):
    """MagneticHTransientFEMPhysics3D (backward Euler, built) of a window of Kuhn cubes with one conductor feature
    'ring' (add_conductor keywords `drive`) in its middle layer: plan 'ring', 'block' (the middle filled), 'plate' (5 x
    3 cubes with two holes) or 'bar' (one cube column across the window). half: cut at the middle of the ring by an odd
    mirror plane on x_hi; superconducting: its legs; netlist: an external circuit."""
    from ...core.circuit import FieldCircuit
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .h_formulation3d import MagneticHTransientFEMPhysics3D
    from .selftests_periodic_symmetry import _assign
    x_edges = np.array([0.0, 1.0, 2.0, 2.5]) if half else np.arange(8.0 if plan == 'plate' else 6.0)
    mesh = structured_box_mesh(_RING_CUBE * x_edges, _RING_CUBE * np.arange(6.0), _RING_CUBE * np.arange(4.0))
    i, j, k = np.floor(mesh.centroids() / _RING_CUBE).astype(np.int64).T
    body = (k == 1) & (j >= 1) & (j <= 3) & (i >= 1) & (i <= (5 if plan == 'plate' else 3))
    if plan == 'bar':
        body = (i == 2) & (j == 2)
    elif plan != 'block':
        body &= ~((j == 2) & (i % 2 == 0))
    corner = body & (i % 2 == 1) & (j % 2 == 1)
    legs = body & ~corner
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticHTransientFEMPhysics3D(domain, step)
    sigma = np.where(corner, _RING_CORNER_SIGMA, np.where(legs & (not superconducting), _RING_SIGMA, 0.0))
    _assign(domain, {f'sigma_dc_{axis}': sigma.astype(np.float32) for axis in ('xx', 'yy', 'zz')})
    if superconducting:
        physics.add_superconductor('legs', legs, _RING_CRITICAL, _RING_INDEX, _RING_CRITICAL_FIELD)
    if half:
        physics.set_mirror_faces({'x_hi': -1})
    physics.add_conductor('ring', body, **{'waveform': 'constant', **drive})
    if netlist is not None:
        physics.circuit = FieldCircuit(netlist, 'ring_supply')
    physics.finalize()
    return physics


def _ring_run(physics, step, steps) -> tuple:
    """(currents, voltages) of the 'ring' feature after each step."""
    series = []
    for index in range(steps):
        physics.step(index * step, step)
        scalars = physics.scalars()
        series.append((scalars['ring_current'], scalars['ring_voltage']))
    return tuple(np.array(values) for values in zip(*series))


def _check_rings(results_by_name):
    """End states V = I R (or 4 h E_c (I / I_c)^n) per drive, the sense of the current, the duality of the voltage and
    current drives over a transient (V, element J, energy balance), the refusals."""
    from .selftests_periodic_symmetry import _raises
    from .waveforms import Waveform
    checks = SubChecks()
    current = _RING_VOLTAGE / _RING_RESISTANCE
    sc_voltage = (4.0 * _RING_CUBE * _RING_CRITICAL_FIELD
                  * (_RING_SC_CURRENT / (_RING_CRITICAL * _RING_CUBE ** 2)) ** _RING_INDEX)
    runs = {'voltage': (dict(drive='voltage', voltage=_RING_VOLTAGE), current, _RING_VOLTAGE),
            'half_ring': (dict(half=True, drive='voltage', voltage=_RING_VOLTAGE), current, _RING_VOLTAGE),
            'circuit': (dict(netlist=f'V1 in 0 DC {_RING_VOLTAGE:g}\nR1 in a {_RING_RESISTANCE:g}\nX1 a 0 ring',
                             drive='circuit'), 0.5 * current, 0.5 * _RING_VOLTAGE),
            'superconductor': (dict(superconducting=True, current=_RING_SC_CURRENT), _RING_SC_CURRENT, sc_voltage)}
    for name, (options, amps, volts) in runs.items():
        physics = _ring_model(_RING_SLOW, **options)
        currents, voltages = _ring_run(physics, _RING_SLOW, _RING_STEPS)
        checks.add_relative(f'{name}_current', currents[-1], amps, _RING_TOLERANCE)
        checks.add_relative(f'{name}_voltage', voltages[-1], volts, _RING_TOLERANCE)
        scalars = physics.scalars()
        checks.add_relative(f'{name}_loss_power', scalars['loss_power'], amps * volts, 2.0 * _RING_TOLERANCE)
        checks.add_relative(f'{name}_moment', scalars['magnetic_moment_z'], amps * (2.0 * _RING_CUBE) ** 2,
                            _RING_MOMENT)
    driven = _ring_model(_RING_FAST, drive='voltage', voltage=_RING_VOLTAGE)
    currents, voltages = _ring_run(driven, _RING_FAST, _RING_FAST_STEPS)
    times = _RING_FAST * np.arange(_RING_FAST_STEPS + 1)
    table = np.concatenate(([0.0], currents))
    replay = Waveform('expression', function=lambda time: float(np.interp(time, times, table)), text='I(t)')
    twin = _ring_model(_RING_FAST, current=1.0, waveform=replay)
    _, returned = _ring_run(twin, _RING_FAST, _RING_FAST_STEPS)
    checks.add_error('dual_voltage', np.abs(returned - voltages).max() / _RING_VOLTAGE, _RING_DUAL)
    density = driven._element_current
    checks.add_error('dual_J_elements', np.abs(twin._element_current - density).max() / np.abs(density).max(),
                     _RING_DUAL)
    for name, physics in (('voltage_drive', driven), ('current_drive', twin)):
        scalars = physics.scalars()
        checks.add_error(f'{name}_energy_balance', abs(scalars['energy_balance_error']) / scalars['input_energy'],
                         _BALANCE_TOLERANCE)
    for plan, fragment in (('block', 'no loop'), ('plate', '2 independent loops'), ('bar', 'around a closed ring')):
        _raises(checks, f'{plan}_refused', lambda: _ring_model(_RING_SLOW, plan, drive='voltage'), fragment)
    return checks.result(ring_resistance_ohm=_RING_RESISTANCE, transient_current_A=currents.tolist())


# ---- permanent magnets: a block with an oblique remanence beside iron, under a copper layer, z_lo a perfect magnetic
# conductor, the other faces natural (B . n = 0) ----
_MAGNET_CUBES = (4, 4, 3)                             # Kuhn cubes of _TURN_CUBE
_MAGNET_REMANENCE, _MAGNET_MU = (0.3, -0.2, 1.1), 1.05   # T, recoil permeability
_MAGNET_SLOW = 100.0                                  # step / (mu0 sigma width^2)
_MAGNET_STEPS, _MAGNET_RAMP_STEPS, _MAGNET_RAMP_RUN = 2, 4, 8   # steps of the rest runs; of the ramp, of its run
_MAGNET_TOLERANCE = 1e-7                              # relative B: two direct solves of one discrete field
_MAGNET_RAMP_TOLERANCE = 1e-5                         # relative B: what 4 steps leave of the eddy field
_MAGNET_RAMP_LOSS = 1e-7                              # x the energy at least (7.5e-7, as 1 / ramp time; balance ~2e-9)


def _magnet_box(quarter):
    """(mesh, material arrays, periodic condition or None): the box, quarter: 90 deg antiperiodic about z."""
    from ...fem.mesh3d import structured_box_mesh
    from .periodic import periodic_condition
    mesh = structured_box_mesh(*(_TURN_CUBE * np.arange(count + 1) for count in _MAGNET_CUBES))
    i, j, k = np.floor(mesh.centroids() / _TURN_CUBE).astype(np.int64).T
    magnet = (i >= 1) & (i <= 2) & (j >= 1) & (j <= 2) & (k == 0)
    iron = (i == 3) & (j <= 1) & (k <= 1)
    mu = np.where(magnet, _MAGNET_MU, np.where(iron, _TURN_MU, 1.0))
    sigma = np.where(k == 2, _TURN_SIGMA, 0.0)
    properties = {**dict.fromkeys(_CELL_MU_ARRAYS, mu),
                  **{f'sigma_dc_{axis}': sigma for axis in ('xx', 'yy', 'zz')},
                  **{f'remanence_{axis}': np.where(magnet, value, 0.0)
                     for axis, value in zip('xyz', _MAGNET_REMANENCE)}}
    condition = periodic_condition('pole', ['x_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 90.0, 'axis': 'z'},
                                   mesh.window) if quarter else None
    return mesh, {name: values.astype(np.float32) for name, values in properties.items()}, condition


def _check_magnets(_):
    """Element B of the magnetized start after _MAGNET_STEPS steps (the box, its antiperiodic quarter) and of a ramped
    run against magnetostatics_3d (linear elements); the energies."""
    from ...core.fv_diffusion import BCSide
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import window_faces
    from .h_formulation3d import MagneticHTransientFEMPhysics3D
    from .selftests_periodic_symmetry import _assign
    from .solver_fem3d import MagneticFEMPhysics3D
    checks = SubChecks()
    step = _MAGNET_SLOW * MU0 * _TURN_SIGMA * (_MAGNET_CUBES[0] * _TURN_CUBE) ** 2

    def static(mesh, properties, condition):
        domain = TetrahedronDomain(mesh, backend='cpu')
        physics = MagneticFEMPhysics3D(domain, order=1)
        _assign(domain, properties)
        if condition is not None:
            physics.add_periodic_condition(condition)
        physics.set_face_bc('z_lo', BCSide('dirichlet', value=0.0))
        physics.finalize()
        physics.step()
        return np.stack([physics._values[f'B_{axis}'] for axis in 'xyz'], axis=1)

    def transient(mesh, properties, condition, steps, **settings):
        domain = TetrahedronDomain(mesh, backend='cpu')
        physics = MagneticHTransientFEMPhysics3D(domain, step, air_resistivity=_TURN_AIR_RESISTIVITY, **settings)
        _assign(domain, properties)
        if condition is not None:
            physics.add_periodic_condition(condition)
        for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_hi'):
            if condition is None or face not in ('x_lo', 'y_lo'):   # (the quarter's cuts are tied)
                physics.set_insulation(window_faces(mesh, face))
        physics.set_perfect_magnetic_conductor(window_faces(mesh, 'z_lo'))
        physics.finalize()
        for index in range(steps):
            physics.step(index * step, step)
        return np.stack([physics._element_values[f'B_{axis}'] for axis in 'xyz'], axis=1), physics.scalars()

    box, quarter = _magnet_box(False), _magnet_box(True)
    expected = {name: static(*model) for name, model in (('box', box), ('quarter', quarter))}
    ramp = dict(magnet_start='ramped', magnet_ramp_time=_MAGNET_RAMP_STEPS * step)
    for name, model, steps, settings, tolerance in (
            ('box', box, _MAGNET_STEPS, dict(time_scheme='bdf2'), _MAGNET_TOLERANCE),
            ('quarter', quarter, _MAGNET_STEPS, {}, _MAGNET_TOLERANCE),
            ('ramped', box, _MAGNET_RAMP_RUN, ramp, _MAGNET_RAMP_TOLERANCE)):
        reference = expected['quarter' if name == 'quarter' else 'box']
        flux, scalars = transient(*model, steps, **settings)
        checks.add_error(f'{name}_B_elements', float(np.abs(flux - reference).max() / np.abs(reference).max()),
                         tolerance)
        energy = scalars['magnetic_energy']
        checks.add_error(f'{name}_energy_balance', abs(scalars['energy_balance_error']) / energy, _BALANCE_TOLERANCE)
        if name == 'ramped':
            checks.add('ramped_loss', scalars['loss_energy'] > _MAGNET_RAMP_LOSS * energy,
                       scalars['loss_energy'] / energy)
        else:   # the stored energy of the start is the only input
            checks.add_relative(f'{name}_input_energy', scalars['input_energy'], energy, _BALANCE_TOLERANCE)
            checks.add_error(f'{name}_loss', abs(scalars['loss_energy']) / energy, _BALANCE_TOLERANCE)
    return checks.result(elements=box[0].n_elements)


# ---- case nine: Jiles-Atherton iron (the law, drive, reference and tolerances of selftests_h_formulation._LOOP_*) ----
_LOOP_CUBES, _LOOP_CUBE = 2, 1e-3                     # Kuhn cubes per axis, m
_LOOP_DIRECTION = (2 / 7, 3 / 7, 6 / 7)               # of H, a unit vector
_LOOP_NORMAL = (3 / 7, -6 / 7, 2 / 7)                 # across it: the plane of the law-alone path
_LOOP_ROUND = 1e-6                                    # a step repeated from its saved state (the Newton tolerance)
_LOOP_RAMP_STEPS, _LOOP_TURN_STEPS = 4, 24            # the law alone: a ramp to 5 ja_a, then one turn
_LOOP_LAW_TOLERANCE = 1e-9                            # M and loss of the turned path: round-off
_LOOP_TANGENT_TOLERANCE = 1e-5                        # its tangent: central differences of step 1e-4


def _oblique_law_errors(law) -> dict:
    """The 3-component Jiles-Atherton law (h_hysteresis, no field) on a ramp and one turn in the oblique plane of
    _LOOP_DIRECTION and _LOOP_NORMAL against the 2-component law on the same path in the plane: largest differences of M
    and the loss per step (relative to the largest), of the in-plane tangent; and after the first step from rest the
    whole tangent against (dM / dH) u u^T + (|M| / |H|) (I - u u^T) of the scalar law."""
    from .h_hysteresis import DirectJilesAtherton
    parameters = [np.array([value]) for value in law.values()]
    space, plane, scalar = (DirectJilesAtherton(*parameters, count, f'{count} components') for count in (3, 2, 1))
    frame = np.array([_LOOP_DIRECTION, _LOOP_NORMAL])                    # (2, 3), rows orthonormal
    angles = np.linspace(0.0, 2.0 * math.pi, _LOOP_TURN_STEPS + 1)[1:]
    path = np.concatenate([np.linspace(0.0, 1.0, _LOOP_RAMP_STEPS + 1)[1:, None] * np.array([[1.0, 0.0]]),
                           np.stack([np.cos(angles), np.sin(angles)], axis=1)]) * 5.0 * law['ja_a']
    first = scalar.evaluate(path[:1, :1])
    along = np.outer(frame[0], frame[0])
    expected = (scalar.tangent(first)[0, 0, 0] * along
                + first.magnetisation[0, 0] / path[0, 0] * (np.eye(3) - along))
    rows = []
    for index, point in enumerate(path):
        flat, turned = plane.evaluate(point[None]), space.evaluate((point @ frame)[None])
        tangents = plane.tangent(flat)[0], space.tangent(turned)[0]
        if index == 0:
            rest = float(np.abs(tangents[1] - expected).max() / np.abs(expected).max())
        losses = float(plane.dissipated(flat)[0]), float(space.dissipated(turned)[0])
        rows.append((np.abs(turned.magnetisation[0] - flat.magnetisation[0] @ frame).max(),
                     np.abs(flat.magnetisation).max(), abs(losses[1] - losses[0]), abs(losses[0]),
                     np.abs(frame @ tangents[1] @ frame.T - tangents[0]).max(), np.abs(tangents[0]).max()))
        plane.accept(flat.state)
        space.accept(turned.state)
    largest = np.max(rows, axis=0)
    return {'M': float(largest[0] / largest[1]), 'loss': float(largest[2] / largest[3]),
            'tangent': float(largest[4] / largest[5]), 'tangent_from_rest': rest}


def _check_hysteresis_loop(_):
    """H held on every face of a hysteretic box along _LOOP_DIRECTION, H_m sin from rest over a quarter and a whole
    period (vector model): B after every step, stored energy + hysteresis loss = int H dB, the loop area, the balance,
    the last step repeated after restore_solution; the 3-component law alone (_oblique_law_errors)."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .h_formulation3d import MagneticHTransientFEMPhysics3D
    from .selftests_h_formulation import (_LOOP_AIR_RESISTIVITY, _LOOP_ENERGY_TOLERANCE, _LOOP_FIELD,
                                          _LOOP_FLUX_TOLERANCE, _LOOP_LAW, _LOOP_QUARTER, _LOOP_STEP, _loop_reference)
    from .selftests_periodic_symmetry import _assign
    from .waveforms import Waveform
    mesh = structured_box_mesh(*[_LOOP_CUBE * np.arange(_LOOP_CUBES + 1)] * 3)
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticHTransientFEMPhysics3D(domain, _LOOP_STEP, air_resistivity=_LOOP_AIR_RESISTIVITY,
                                             nonlinear_tolerance=1e-9, hysteresis_model='vector')
    ones = np.ones(mesh.n_elements, dtype=np.float32)
    _assign(domain, {**{name: ones for name in _CELL_MU_ARRAYS},
                     **{f'sigma_dc_{axis}': 0.0 * ones for axis in ('xx', 'yy', 'zz')},
                     **{name: value * ones for name, value in _LOOP_LAW.items()}})
    period, steps = 4 * _LOOP_QUARTER * _LOOP_STEP, 5 * _LOOP_QUARTER
    physics.add_external_field('applied', *(MU0 * _LOOP_FIELD * part for part in _LOOP_DIRECTION), waveform=Waveform(
        'expression', function=lambda time: math.sin(2.0 * math.pi * time / period), text='sin(2 pi t / period)'))
    physics.finalize()
    fluxes, works = _loop_reference([_LOOP_FIELD * math.sin(0.5 * math.pi * index / _LOOP_QUARTER)
                                     for index in range(1, steps + 1)])
    largest = max(abs(value) for value in fluxes)
    area, volume = works[-1] - works[_LOOP_QUARTER - 1], (_LOOP_CUBES * _LOOP_CUBE) ** 3
    checks = SubChecks()

    def advance(index):
        physics.step(index * _LOOP_STEP, _LOOP_STEP)
        return np.stack([physics._element_values[name] for name in ('B_x', 'B_y', 'B_z')], axis=1)

    error = 0.0
    for index in range(steps):
        if index == steps - 1:   # the last step twice: the restored attempt leaves no trace
            saved = physics.solution_state()
            once = advance(index)
            physics.restore_solution(saved)
        values = advance(index)
        error = max(error, float(np.abs(values - fluxes[index] * np.array(_LOOP_DIRECTION)).max()) / largest)
        if index == _LOOP_QUARTER - 1:
            first = physics.scalars()['hysteresis_energy']
    scalars = physics.scalars()
    checks.add_error('B', error, _LOOP_FLUX_TOLERANCE)
    checks.add_error('int_H_dB', abs(scalars['magnetic_energy'] + scalars['hysteresis_energy'] - works[-1] * volume)
                     / (area * volume), _LOOP_ENERGY_TOLERANCE)
    checks.add_relative('loop_area', scalars['hysteresis_energy'] - first, area * volume, _LOOP_ENERGY_TOLERANCE)
    checks.add_error('energy_balance', abs(scalars['energy_balance_error']) / (area * volume), _BALANCE_TOLERANCE)
    checks.add_error('repeated_step', float(np.abs(values - once).max()) / largest, _LOOP_ROUND)
    for name, value in _oblique_law_errors(_LOOP_LAW).items():
        checks.add_error(f'law_alone_{name}', value,
                         _LOOP_TANGENT_TOLERANCE if 'tangent' in name else _LOOP_LAW_TOLERANCE)
    return checks.result(loop_area_J_per_m3=area)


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
            'balance. Superconductors: magnetic_h3d_superconducting_slab.'),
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
    SelfTestCase(
        name='magnetic_h3d_circuit_wire_dc',
        label='Magnetic fields, H formulation 3D: a bar driven by a voltage source through a resistor (external '
              'circuit)',
        description=(
            "magnetic_fields_h_transient_3d with an external_circuit: the 'wire' bar of "
            'magnetic_h3d_transport_and_mirror (R_bar = L / (sigma A) = '
            f'{_WIRE_WINDOW[2] / (_BAR_SIGMA * (_BAR[1] - _BAR[0]) ** 2):g} Ohm, the same mesh and steps), a conductor '
            f'feature over it with drive circuit, netlist V1 (DC {_CIRCUIT_SOURCE:g} V) - R1 '
            f'({_CIRCUIT_RESISTANCE:g} Ohm) - X1 (the bar) - ground, {_WIRE_STEPS} backward-Euler steps of '
            f'{_WIRE_STEP:g} s (the L/R transient and the bar diffusion have decayed): DC end state I = V / (R + '
            'R_bar) and V_bar = R_bar I from the conductor scalars and the last circuit_probe samples (relative '
            f"{_WIRE_TOLERANCE:g}: the air's parallel path), the field input_energy against the backward-Euler sum dt "
            'V(a) I(X1) of the circuit series (the port voltage is the held profile\'s reaction; relative '
            f'{_CIRCUIT_ENERGY_TOLERANCE:g}), |energy_balance_error| / input_energy <= {_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _circuit_wire_spec()}, check=_check_circuit_wire),
    SelfTestCase(
        name='magnetic_h3d_superconducting_slab',
        label='Magnetic fields, H formulation 3D: superconducting slab in a rising field (power law, Kim J_c, '
              'Newton)',
        description=(
            f"magnetic_fields_h_transient_3d on builtin Kuhn tetrahedra, two runs: a slab of thickness d = "
            f'{_SC_THICKNESS * 1e3:g} mm along z filling a {_SC_CELL * 1e6:g} um x {_SC_CELL * 1e6:g} um x d window '
            f'(1 x 1 x {round(_SC_THICKNESS / _SC_CELL)} cubes, {6 * round(_SC_THICKNESS / _SC_CELL)} tetrahedra), a '
            f'superconductor over it (J_c0 {_SC_CRITICAL:g} A/m^2, n {_SC_INDEX:g}, E_c {_SC_CRITICAL_FIELD:g} V/m: '
            f'H_p = J_c0 d / 2 = {_SC_PENETRATION:g} A/m), perfect_magnetic_conductor on x_lo / x_hi, '
            'magnetic_insulation on y_lo / y_hi and an external_field B_x = mu0 H_m sin(2 pi f t) held on z_lo / z_hi '
            f'(H_m = {_SC_FIELD / _SC_PENETRATION:g} H_p, f {_SC_FREQUENCY:g} Hz) over a quarter period (the '
            f'monotonic rise from the virgin state, below full penetration) in {_SC_STEPS} backward-Euler steps, '
            "Newton tolerance 1e-8: the 1D slab H_x(z), J_y. 'power_law': J_c constant; 'kim': Kim J_c = J_c0 / (1 + "
            f"|B| / B_0), B_0 = {_SC_KIM_FIELD:g} T (one step lag). Per run at the end: magnetic_energy and "
            'loss_energy per volume and the magnetisation <H> - H_a = 2 x tape_magnetization_x (the current crosses '
            'the insulation y faces: the moment 1/2 int r x J counts half of it) against an independent 1D power-law '
            f'solution of the half slab ({_SC_REFERENCE_CELLS} cells, Kim at the cell-mean B, adaptive steps; relative '
            f'{_SC_TOLERANCE:g}, kim {_SC_KIM_TOLERANCE:g}: the cells, the single transverse cube, the steps and the '
            "lag), the magnetisation against Bean's -H_m + H_m^2 / (2 H_p) or the Bean-Kim (H_m^2 / 2 + mu0 H_m^3 / "
            f'(3 B_0)) / (J_c0 d / 2) - H_m (an order check, relative {_SC_BEAN_TOLERANCE:g}: flux creep at n = '
            f'{_SC_INDEX:g}), |energy_balance_error| / loss_energy <= {_SC_BALANCE_TOLERANCE:g} (the Newton residual: '
            'the line search and the step bookkeeping), tape_energy = loss_energy (relative '
            f'{_SC_REGION_TOLERANCE:g}).'),
        specs=lambda: {name: _superconducting_slab_spec(kim_field) for name, kim_field in _SC_RUNS.items()},
        check=_check_superconducting_slab),
    SelfTestCase(
        name='magnetic_h3d_periodic_slab_step',
        label='Magnetic fields, H formulation 3D: field step on a periodic copper slab and a half-turn antiperiodic '
              'sector (periodic conditions)',
        description=(
            'magnetic_fields_h_transient_3d: the slab of magnetic_transient_3d_slab_step in the H formulation, copper '
            f'(sigma_dc {_STEP_SIGMA:g} S/m) filling a {_STEP_WIDTH * 1e3:g} x {_STEP_WIDTH * 1e3:g} x '
            f'{_STEP_THICKNESS * 1e3:g} mm window of {_STEP_CUBE * 1e3:g} mm Kuhn cubes, periodic_condition x_lo -> '
            f'x_hi ({_STEP_CELLS[0]} cells) and y_lo -> y_hi ({_STEP_CELLS[1]} cells: the Whitney edge circulations '
            'of the x and y faces tied, nothing held there but the rims on the z faces) and a constant external_field '
            f'B_x = mu0 H0 (H0 = {_STEP_FIELD:g} A/m) held on the z faces from t = 0+, {_STEP_COUNT} backward-Euler '
            f'steps of {_STEP_DT:g} s (tau = mu0 sigma d^2 / pi^2 = 118 us). The probed B_x near the centre (t >= '
            f'{_STEP_SKIP} dt) against mu0 H0 [1 - (4 / pi) sum (-1)^n exp(-(2n+1)^2 t / tau) / (2n+1)] (max error / '
            f'mu0 H0 <= {_STEP_PROBE:g}), the final loss_power against {_STEP_CELLS[0] * _STEP_CELLS[1]} x width^2 x '
            f'8 H0^2 / (sigma d) sum_k odd exp(-2 k^2 t / tau) (relative {_STEP_LOSS:g}: the backward-Euler damping '
            f'of the slowest mode, as the 3D case), |energy_balance_error| / loss_energy <= {_STEP_BALANCE:g} (P^T r = '
            '0 on the tied edges). Scripted antiperiodic sub-check (CPU): a sector of '
            f'{2 * _TURN_CUBES[0]} x {_TURN_CUBES[1]} x {_TURN_CUBES[2]} cubes of {_TURN_CUBE * 1e3:g} mm (a Kuhn half '
            'box mirrored across the middle of y_lo: the builtin meshes are not mirror symmetric), periodic_condition '
            '180 deg antiperiodic about z through the midpoint of y_lo, a block (sigma_dc '
            f'{_TURN_SIGMA:g} S/m, mu_dc {_TURN_MU:g}) one cube against the cut, air_resistivity '
            f'{_TURN_AIR_RESISTIVITY:g} Ohm m, a constant external_field B0 = {_TURN_FLUX} T normal to the axis (its '
            f'own antiperiodic image), {_TURN_STEPS} backward-Euler steps of {_TURN_STEP:g} s, against the full model '
            '(the sector and its turned copy, nodes merged, materials copied): window_mirror_factor 2, every full '
            'element B and J = -R x the sector element\'s (relative to the largest, '
            f'{_TURN_TOLERANCE:g}), magnetic, loss and input energy (relative {_TURN_TOLERANCE:g}: two direct solves '
            'of one discrete problem). Scripted loss sub-checks (_cell_ratios: x and y periodic, conductors d = '
            f'{_CELL_LAYERS} cubes thick, BDF2 steps of {_CELL_SLOW:g} mu sigma width^2): a plate normal to x that '
            'crosses the y cut in a B_z rising linearly, which no held face carries (it enters by the jump of E across '
            "the x cut, in the air), and a slab between z faces holding H_x whose mu_dc changes before each step (B' "
            "the scheme's difference of mu H0): loss_power against sigma B'^2 d^3 / 12 per face area (relative "
            f'{_CELL_TOLERANCE:g}: the Kuhn cubes). Two such plates in one cell and a B_z along a one-sided perfect '
            'magnetic conductor beside a periodic condition must be refused, and build with one warning with '
            "model_check 'warning'."),
        specs=lambda: {'run': _periodic_step_spec()}, check=_check_periodic_step),
    SelfTestCase(
        name='magnetic_h3d_infinite_elements',
        label='Magnetic fields, H formulation 3D: a permeable block in a field inside an infinite-element layer '
              'against magnetostatics_3d',
        description=(
            'magnetic_fields_h_transient_3d on builtin Kuhn cubes of '
            f'{_NEDELEC_CELL * 1e6:g} um: the external-field layout of magnetic_ac_3d_infinite_elements (half model, '
            f'symmetry on x_lo; a mu_dc {_NEDELEC_BLOCK_MU:g} block of 4 x 6 x 6 x {_NEDELEC_UNIT * 1e6:g} um in a 6 x '
            '10 x 10 unit region inside a cartesian infinite_elements frame 6 units thick on the other five faces, '
            'centred on the symmetry plane), a constant external_field B_x = '
            f'{_NEDELEC_FIELD:g} T (normal to the plane) applied at infinity from t = 0+, {_LAYER_STEPS} '
            f'backward-Euler steps of {_LAYER_DT:g} s (rho_air dt / (mu0 h^2) ~ 1e7: the air currents die, the '
            'discrete div(mu H) and the interface load fix the gradient part). That DC limit is the P1 reduced scalar '
            "potential: B_abs at a probe in the block and one in the air beside it against magnetostatics_3d "
            f"('linear', the same mesh and layer; |dB| / B0 <= {_LAYER_TOLERANCE:g}: the relaxation, round-off and "
            'float32 fields), the worst of them at most '
            f'{_LAYER_IMPROVEMENT:g} x the worst error of the H run on the modelled region alone (the applied field '
            'held on its faces), |energy_balance_error| / input_energy <= '
            f'{_LAYER_BALANCE:g} (the input: the work of the applied field through the interface). error = the '
            'largest error over its tolerance; tolerance 1.'),
        specs=_layer_runs, check=_check_layer),
    SelfTestCase(
        name='magnetic_h3d_closed_ring',
        label='Magnetic fields, H formulation 3D: a closed ring driven by a voltage, a current, a circuit and on a '
              'mirror plane',
        description=(
            'magnetic_fields_h_transient_3d, scripted (CPU): a square ring of 3 x 3 Kuhn cubes of '
            f'{_RING_CUBE * 1e3:g} mm without the middle one, one cube thick, inside a window of 5 x 5 x 3 cubes (450 '
            f'tetrahedra); corner cubes of {_RING_CORNER_SIGMA:g} S/m, the four legs of {_RING_SIGMA:g} S/m between '
            f'them: R = 4 / (sigma h) = {_RING_RESISTANCE:g} Ohm. After {_RING_STEPS} backward-Euler steps of '
            f'{_RING_SLOW:g} s (L / R ~ 5 us) its conductor feature has V = I R, loss_power = V I (relative '
            f'{_RING_TOLERANCE:g} and twice that: the corners and the air) with a positive magnetic_moment_z (against '
            f'I (2 h)^2, {_RING_MOMENT:g}) for: drive voltage {_RING_VOLTAGE:g} V; the same on half the ring ending on '
            "an odd mirror plane (the full ring's V); drive circuit behind a resistor R (half the voltage); drive "
            f'current {_RING_SC_CURRENT:g} A with superconducting legs (n = {_RING_INDEX:g}: V = 4 h E_c (I / I_c)^n, '
            f'the constrained Newton steps). Duality over {_RING_FAST_STEPS} steps of {_RING_FAST:g} s ~ L / R: the '
            'current of the voltage-driven ring prescribed on a second model returns its voltage and element J '
            f'(relative {_RING_DUAL:g}), the energy balance of both (sum dt V I = losses + stored energy; '
            f'{_BALANCE_TOLERANCE:g} of the input). Refused: a filled block (no loop), a plate with two holes (two '
            'loops), a voltage around a bar that crosses the window.'),
        specs=lambda: {}, check=_check_rings),
    SelfTestCase(
        name='magnetic_h3d_permanent_magnet',
        label='Magnetic fields, H formulation 3D: a linear permanent magnet, static start and ramped remanence, '
              'against magnetostatics_3d',
        description=(
            'magnetic_fields_h_transient_3d, scripted (CPU), '
            f'{" x ".join(str(count) for count in _MAGNET_CUBES)} Kuhn cubes of {_TURN_CUBE * 1e3:g} mm: '
            f'a magnet block (B_r {_MAGNET_REMANENCE} T, mu_dc {_MAGNET_MU:g}) beside '
            f'iron (mu_dc {_TURN_MU:g}) under a copper layer (sigma_dc {_TURN_SIGMA:g} S/m), z_lo a perfect magnetic '
            'conductor, no flux through the other faces; also as a quarter, 90 deg antiperiodic about z. Magnetized '
            f'start, {_MAGNET_STEPS} steps: every element B against magnetostatics_3d with linear elements on the same '
            f'mesh (relative to the largest {_MAGNET_TOLERANCE:g}: the gradients of the nodal functions are the '
            'curl-free edge functions, one discrete field), input_energy = magnetic_energy, loss_energy 0. Ramped '
            f'start ({_MAGNET_RAMP_STEPS} steps of ramp, {_MAGNET_RAMP_RUN - _MAGNET_RAMP_STEPS} after it, each '
            f'{_MAGNET_SLOW:g} mu0 sigma width^2): the same end state ({_MAGNET_RAMP_TOLERANCE:g}), a loss in the '
            f'copper, |energy_balance_error| / magnetic_energy <= {_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_magnets),
    SelfTestCase(
        name='magnetic_h3d_hysteresis_loop',
        label='Magnetic fields, H formulation 3D: Jiles-Atherton hysteresis in an oblique cyclic uniform field',
        description=(
            f'magnetic_fields_h_transient_3d, scripted (CPU), {6 * _LOOP_CUBES ** 3} tetrahedra of the iron of '
            'magnetic_h_hysteresis_loop (no conductor), hysteresis_model vector, its cyclic H held on every face along '
            '(2, 3, 6) / 7, a quarter and a whole period from rest. After every step B of every element against the '
            'separate scalar integration of that case; at the end magnetic_energy + hysteresis_energy = int H dB of '
            'the whole path and the gain of hysteresis_energy from peak to peak = the loop area (the tolerances of '
            f'that case), |energy_balance_error| / loop area <= {_BALANCE_TOLERANCE:g}; the last step repeated after '
            f'restore_solution gives the same B (relative {_LOOP_ROUND:g}). The 3-component law alone on a ramp and '
            f'one turn of H ({_LOOP_TURN_STEPS} steps, 5 ja_a) in an oblique plane against the 2-component law on the '
            f'same path in its plane: M and the loss per step (relative {_LOOP_LAW_TOLERANCE:g}), the in-plane '
            f'tangent ({_LOOP_TANGENT_TOLERANCE:g}); after the first step from rest the tangent across H is M / H.'),
        specs=lambda: {}, check=_check_hysteresis_loop),
)
