"""Self-tests of magnetic_fields_transient (MagneticTransientFEMPhysics, triangles): an air-cored coil pair
switched onto a DC source through a resistor by an external circuit (the backward-Euler RL recursion with L from a
current-driven run on the same mesh), and a sample in a uniform applied sine field (Jiles-Atherton: the reversible
limit against B = mu0 (H + c Ms L(H / a)), the hysteretic loop against the inverse model integrated on its own, the
hysteresis energy scalar against the loop area), and a turning rotor coil in a uniform field through a moving band
(the interaction torque 2 d N I L B0 cos theta), permanent magnets (a magnet layer's field; a magnet rotor's dipole
torque against the angle), solid conductors (net current or voltage drive against R = thickness / (sigma W H)), a
copper slab in an external sine field (the 1D skin-effect phasor through the harmonic analysis, backward Euler and
BDF2), half and quarter models with symmetry planes against the full model, axisymmetric fields (a uniform axial
field, an infinite solenoid), saturating curves under a slow ramp (bh_curve, saturation_polarization) and the BEM
exterior (planar, axisymmetric) against magnetostatics on the same mesh. Specs built fresh; registered by
definition_transient."""
import cmath
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value, solver_role
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import MAGNETOSTATICS_TYPE_NAME

TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'
_EDDY_LOSS_VALUE, _HYSTERESIS_ENERGY_VALUE = 'P_eddy', 'E_hysteresis'   # derived values of the scalar outputs


def _scalar_value(name, scalar):
    """Derived value of the physics' scalar output (operation 'expression': no field reduction)."""
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _spec(title, size, features, element, materials, geometry, settings, duration, backend='cpu', derived_values=(),
          mirror=(False, False)):
    """Time-dependent one-physics model on uniform triangles (Automatic 'linear': host SuperLU on cpu, cuDSS on gpu);
    mirror: MeshSpec.mirror_x / mirror_y (a mesh symmetric about the window centre lines)."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=element, mirror_x=mirror[0],
                         mirror_y=mirror[1])],
        solver_defaults=SolverDefaultsSpec(backend=backend),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=list(derived_values))


# ---- magnetic_transient_rl_circuit ----
_RL_SIZE = (40e-3, 40e-3)                      # m, insulation on every face
_RL_SIDES = {'go': (12e-3, 16e-3), 'ret': (24e-3, 28e-3)}   # m, x ranges of the two coil sides (y 16 to 24 mm)
_RL_TURNS, _RL_SIGMA, _RL_THICKNESS = 10, 5.8e7, 0.1   # turns, S/m (wire), m
_RL_SERIES, _RL_SOURCE = 0.01, 1.0             # Ohm (tau = L / R ~ 30 steps), V
_RL_STEP, _RL_DURATION = 1e-5, 2e-4            # s
_RL_CURRENT = 2.0                              # A (the current-driven reference)
_RL_NETLIST = f'V1 in 0 DC {_RL_SOURCE:g}\nR1 in a {_RL_SERIES:g}\nX1 a b go\nX2 b 0 ret'
_RL_TOLERANCE = 1e-8   # the circuit Schur complement and the linear field are exact; float64 round-off only


def _rl_spec(drive, backend='cpu'):
    """The two coil sides (copper, 'go' +z, 'ret' -z) current-driven (constant _RL_CURRENT) or in the netlist."""
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 16e-3, 'x1': x1, 'y1': 24e-3})
                for name, (x0, x1) in _RL_SIDES.items()]
    features = [FeatureSpec(name, 'coil', [name], {'drive': drive, 'current': _RL_CURRENT, 'waveform': 'constant',
                                                   'turns': _RL_TURNS, 'direction': direction})
                for name, direction in (('go', '+z'), ('ret', '-z'))]
    if drive == 'circuit':
        features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _RL_NETLIST}))
    return _spec(f'Transient magnetics: coil pair, {drive} drive', _RL_SIZE, features, 1e-3,
                 [MaterialSpec('copper', properties={'sigma_dc': _RL_SIGMA}, selection=list(_RL_SIDES))], geometry,
                 {'time_step': _RL_STEP, 'thickness': _RL_THICKNESS}, _RL_DURATION, backend)


def _check_rl(results_by_name):
    """L = (lambda_go + lambda_ret) / I and R = R_go + R_ret of the current-driven run; the circuit run's R1 current per
    step against I_n = (V dt_n + L I_n-1) / ((R1 + R) dt_n + L) on its own step times, KVL at the last step and the
    closed form V / R_total (1 - exp(-t / tau)) within the backward-Euler error."""
    reference = {name: results_by_name['reference'].result(_PHYSICS, name) for name in _RL_SIDES}
    inductance = sum(float(result['flux_linkage']) for result in reference.values()) / _RL_CURRENT
    resistance = _RL_SERIES + sum(float(result['resistance']) for result in reference.values())
    circuit = results_by_name['circuit'].result(_PHYSICS, 'circuit')
    times, currents = [float(t) for t in circuit['times']], [float(i) for i in circuit['current_R1']]
    expected, previous, last_time = [], 0.0, 0.0
    for time in times:
        dt = time - last_time
        previous = (_RL_SOURCE * dt + inductance * previous) / (resistance * dt + inductance)
        expected.append(previous)
        last_time = time
    checks = SubChecks()
    worst = max(abs(value - target) for value, target in zip(currents, expected)) / max(abs(expected[-1]), 1e-300)
    checks.add_error('backward_euler_current', worst, _RL_TOLERANCE, measured=currents[-1], expected=expected[-1],
                     steps=len(times))
    rows = {row[0]: row for row in circuit['rows']}
    kvl = abs(float(rows['R1'][2]) + float(rows['X1'][2]) + float(rows['X2'][2]) - _RL_SOURCE) / _RL_SOURCE
    checks.add_error('kvl', kvl, _RL_TOLERANCE)
    coils = {name: results_by_name['circuit'].result(_PHYSICS, name) for name in _RL_SIDES}
    checks.add_error('coil_current', abs(float(coils['go']['current']) - currents[-1]) / abs(currents[-1]),
                     _RL_TOLERANCE)
    tau = inductance / resistance
    closed = _RL_SOURCE / resistance * (1.0 - math.exp(-times[-1] / tau))
    # backward Euler lags the exponential by O(dt / tau) of the swing
    checks.add_error('exponential', abs(currents[-1] - closed) / closed, 2.0 * _RL_STEP / tau)
    if 'circuit_gpu' in results_by_name:
        gpu = [float(i) for i in results_by_name['circuit_gpu'].result(_PHYSICS, 'circuit')['current_R1']]
        checks.add_error('gpu_vs_cpu', max(abs(a - b) for a, b in zip(gpu, currents)) / abs(currents[-1]),
                         _RL_TOLERANCE, steps=len(gpu))
    return checks.result(inductance=inductance, resistance=resistance, tau=tau)


# ---- magnetic_transient_ja_loop ----
_JA_SIZE = (4e-3, 4e-3)            # m: H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi
_JA_ELEMENT = 1e-3                 # m
_JA_FIELD, _JA_FREQUENCY = 5000.0, 50.0           # A/m amplitude, Hz
_JA_STEPS_PER_PERIOD, _JA_PERIODS = 100, 2
_JA_THICKNESS = 0.01               # m
_JA_HYSTERETIC = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
_JA_REVERSIBLE = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 1e9, 'ja_c': 0.5, 'ja_alpha': 0.0}
_JA_NEWTON = 1e-11                 # nonlinear_tolerance of the runs
_JA_LOOP_TOLERANCE = 1e-6          # FEM loop against the standalone inverse model (Newton convergence)
# Explicit Euler in sub-increments h = 2e-3 mu0 Ms shifts B by (h / 2) ln(slope ratio) per branch; with mu_r 243 at H = 0
# and 36 at the peak: largest B error h ln(243 / 36) = 9.7e-3 of B_max, spurious loop area 2 h <ln(mu_r(H) / 36)> =
# 1.1e-2 of H0 B_max (both upper bounds: the remainder sub-increments are shorter)
_JA_REVERSIBLE_TOLERANCE = 1e-2
_JA_REVERSIBLE_AREA_TOLERANCE = 1.2e-2
_JA_ENERGY_TOLERANCE = 1e-9        # the scalar sums the same trapezoids over the (uniform) elements
_JA_PROBE_TOLERANCE = 1e-5         # float32 probe samples


def _ja_spec(properties):
    geometry = [GeometrySpec('centre', 'point', {'x': 0.5 * _JA_SIZE[0] + 0.3e-3, 'y': 0.5 * _JA_SIZE[1] + 0.2e-3})]
    period = 1.0 / _JA_FREQUENCY
    features = [FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _JA_FIELD, 'waveform': 'sine', 'frequency': _JA_FREQUENCY}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'x'}),
                FeatureSpec('probe_H', 'probe', ['centre'], {'component': 'H_x'})]
    return _spec('Transient magnetics: Jiles-Atherton sample in a sine field', _JA_SIZE, features, _JA_ELEMENT,
                 [MaterialSpec('steel', properties=dict(properties), selection=['all'])], geometry,
                 {'time_step': period / _JA_STEPS_PER_PERIOD, 'thickness': _JA_THICKNESS,
                  'nonlinear_tolerance': _JA_NEWTON, 'nonlinear_max_iterations': 200},
                 _JA_PERIODS * period,
                 derived_values=[_scalar_value(_HYSTERESIS_ENERGY_VALUE, 'hysteresis_energy')])


def _applied(time) -> float:
    return _JA_FIELD * math.sin(2.0 * math.pi * _JA_FREQUENCY * time)


def _langevin(x) -> float:
    return x / 3.0 - x ** 3 / 45.0 if abs(x) < 1e-4 else 1.0 / math.tanh(x) - 1.0 / x


def _standalone_loop(properties, times):
    """B per step of one element of the inverse model (hysteresis.JilesAtherton, float32 parameters as the material
    arrays) driven to H = H0 sin(omega t) by a scalar Newton on B."""
    import numpy as np   # lazy, as the model under test
    from .hysteresis import JilesAtherton
    model = JilesAtherton(*(np.array([float32_value(properties[name])]) for name in
                            ('ja_ms', 'ja_a', 'ja_k', 'ja_c', 'ja_alpha')))
    flux, values = 0.0, []
    for time in times:
        target = _applied(time)   # the feature value is float64
        for _ in range(100):
            H, slope, trial = model.evaluate(np.array([[flux, 0.0]]))
            residual = float(H[0, 0]) - target
            if abs(residual) <= 1e-12 * _JA_FIELD:
                break
            flux -= residual / float(slope[0, 0])
        else:
            raise RuntimeError('standalone Jiles-Atherton Newton did not converge')
        model.accept(trial)
        values.append(flux)
    return values


def _cap_raises(properties) -> bool:
    """True when one evaluation past MAX_SUBSTEPS sub-increments raises instead of coarsening them."""
    import numpy as np   # lazy, as the model under test
    from .hysteresis import MAX_SUBSTEP_FRACTION, MAX_SUBSTEPS, JilesAtherton
    model = JilesAtherton(*(np.array([float(properties[name])]) for name in
                            ('ja_ms', 'ja_a', 'ja_k', 'ja_c', 'ja_alpha')))
    flux = 1.01 * MAX_SUBSTEPS * MAX_SUBSTEP_FRACTION * MU0 * float(properties['ja_ms'])
    try:
        model.evaluate(np.array([[flux, 0.0]]))
    except RuntimeError:
        return True
    return False


def _loop_area(H, B) -> float:
    """sum (H_k + H_k-1) / 2 (B_k - B_k-1) over the given points."""
    return sum(0.5 * (H[k] + H[k - 1]) * (B[k] - B[k - 1]) for k in range(1, len(H)))


def _check_ja(results_by_name):
    """Hysteretic: B per step against the standalone model, the last-period loop area > 0 and equal to the standalone
    one, hysteresis_energy against loop_energy_density x area x thickness, the H_x probe against the applied field.
    Reversible: B against mu0 (H + c Ms L(H / a)) and a vanishing last-period area."""
    checks = SubChecks()
    details = {}
    for run, properties in (('hysteretic', _JA_HYSTERETIC), ('reversible', _JA_REVERSIBLE)):
        results = results_by_name[run]
        loop = results.result(_PHYSICS, 'loop')
        H, B, times = [float(v) for v in loop['x']], [float(v) for v in loop['series']['B_x']], loop['time']
        scale = max(abs(value) for value in B)
        probe = results.result(_PHYSICS, 'probe_H')
        probe_error = max(abs(float(value) - _applied(float(time))) for time, value in zip(probe['t'],
                                                                                           probe['values']))
        checks.add_error(f'{run}_probe_H', probe_error / _JA_FIELD, _JA_PROBE_TOLERANCE)
        last = len(H) - _JA_STEPS_PER_PERIOD - 1
        area = _loop_area(H[last:], B[last:])
        if run == 'hysteretic':
            reference = _standalone_loop(properties, times)
            error = max(abs(value - target) for value, target in zip(B, reference)) / scale
            checks.add_error('hysteretic_loop', error, _JA_LOOP_TOLERANCE)
            reference_area = _loop_area(H[last:], reference[last:])
            checks.add('hysteretic_loss_positive', area > 0.0, area)
            checks.add_error('hysteretic_loop_area', abs(area - reference_area) / abs(reference_area),
                             _JA_LOOP_TOLERANCE)
            energy = float(results.summary()['derived'][_HYSTERESIS_ENERGY_VALUE])   # float() also reads 'nan'
            expected = float(loop['loop_energy_density']) * _JA_SIZE[0] * _JA_SIZE[1] * _JA_THICKNESS
            checks.add_error('hysteresis_energy', abs(energy - expected) / abs(expected), _JA_ENERGY_TOLERANCE)
            details['loss_per_cycle_J_m3'] = area
            checks.add('substep_cap_raises', _cap_raises(properties), 'RuntimeError past MAX_SUBSTEPS')
        else:
            ms, a, c = (float(float32_value(properties[name])) for name in ('ja_ms', 'ja_a', 'ja_c'))
            error = max(abs(b - MU0 * (h + c * ms * _langevin(h / a))) for h, b in zip(H, B)) / scale
            checks.add_error('reversible_curve', error, _JA_REVERSIBLE_TOLERANCE)
            checks.add_error('reversible_area', abs(area) / (_JA_FIELD * scale), _JA_REVERSIBLE_AREA_TOLERANCE)
    return checks.result(**details)


# ---- magnetic_transient_rotor_torque ----
_ROT_SIZE = (60e-3, 60e-3)             # m, air; H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi
_ROT_CENTRE = (30e-3, 30e-3)           # m, rotation axis
_ROT_RADII = (15e-3, 17e-3)            # m, rotor surface and stator bore (the band)
_ROT_OFFSET, _ROT_HALF = 8e-3, 2e-3    # m, coil-side centroid distance from the axis, half side of the square sides
_ROT_TURNS, _ROT_CURRENT = 10, 1.0     # turns, A (constant)
_ROT_FIELD = 2e4                       # A/m: B0 = 25 mT
_ROT_SPEED, _ROT_ANGLE = 3000.0, 10.0  # rpm, deg
_ROT_STEP, _ROT_DURATION = 2e-4, 2e-3  # s: 3.6 deg per step (each step static), 36 deg in all
_ROT_THICKNESS = 0.05                  # m
_ROT_ELEMENT = 1.5e-3                  # m
_ROT_TOLERANCE = 1e-2                  # P1 traces of the band circles against the continuum torque


def _rotor_spec(sign):
    """Rotor coil sides at +-_ROT_OFFSET along x of the axis (+z / -z) in a uniform field sign x _ROT_FIELD."""
    cx, cy = _ROT_CENTRE
    geometry = [GeometrySpec('bore', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[1]}),
                GeometrySpec('rotor', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[0]})]
    for name, offset in (('side_a', _ROT_OFFSET), ('side_b', -_ROT_OFFSET)):
        geometry.append(GeometrySpec(name, 'rectangle', {'x0': cx + offset - _ROT_HALF, 'y0': cy - _ROT_HALF,
                                                         'x1': cx + offset + _ROT_HALF, 'y1': cy + _ROT_HALF}))
    features = [FeatureSpec(f'coil_{side}', 'coil', [f'side_{side}'],
                            {'current': _ROT_CURRENT, 'waveform': 'constant', 'turns': _ROT_TURNS,
                             'direction': direction})
                for side, direction in (('a', '+z'), ('b', '-z'))]
    features += [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'],
                             {'H_x': sign * _ROT_FIELD, 'waveform': 'constant'}),
                 FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                 FeatureSpec('band', 'moving_band', [],
                             {'centre_x': cx, 'centre_y': cy, 'inner_radius': _ROT_RADII[0],
                              'outer_radius': _ROT_RADII[1], 'speed': _ROT_SPEED, 'initial_angle': _ROT_ANGLE})]
    return _spec('Transient magnetics: rotor coil turning in a uniform field', _ROT_SIZE, features, _ROT_ELEMENT, [],
                 geometry, {'time_step': _ROT_STEP, 'thickness': _ROT_THICKNESS}, _ROT_DURATION)


def _check_rotor(results_by_name):
    """(T(+B0) - T(-B0)) / 2 per step (the coil-field interaction; the coil's own and the walls' image torques cancel)
    against 2 d N I L mu0 H0 cos(theta) at the step's rotor angle; the angles against theta0 + omega t."""
    plus, minus = (results_by_name[run].result(_PHYSICS, 'band') for run in ('plus', 'minus'))
    scale = 2.0 * _ROT_OFFSET * _ROT_TURNS * _ROT_CURRENT * _ROT_THICKNESS * MU0 * _ROT_FIELD
    torques, expected = [], []
    for up, down, angle in zip(plus['series']['torque'], minus['series']['torque'], plus['series']['angle']):
        torques.append(0.5 * (float(up) - float(down)))
        expected.append(scale * math.cos(math.radians(float(angle))))
    checks = SubChecks()
    error = max(abs(value - target) for value, target in zip(torques, expected)) / scale
    checks.add_error('interaction_torque', error, _ROT_TOLERANCE, measured=torques[-1], expected=expected[-1],
                     steps=len(torques))
    omega = 360.0 * _ROT_SPEED / 60.0
    angle_error = max(abs(float(angle) - (_ROT_ANGLE + omega * float(time)))
                      for time, angle in zip(plus['x'], plus['series']['angle']))
    checks.add_error('rotor_angle', angle_error, 1e-9)
    return checks.result(torque_scale=scale)


# ---- magnetic_transient_permanent_magnet ----
_PM_SIZE = (4e-3, 4e-3)                # m: layer run, magnet y < 2 mm, air above
_PM_MU, _PM_REMANENCE = 1.05, 1.2      # 1, T (along x)
_PM_FIELD = 1e4                        # A/m, applied H_x (constant from t = 0+)
_PM_LAYER_TOLERANCE = 1e-6             # P1 holds the piecewise-uniform field exactly; float32 probes
_PM_ROTOR_RADIUS = 10e-3               # m, rotor magnet disc (mu_dc 1) inside the band of the rotor-torque case
_PM_ROTOR_REMANENCE = 1.0              # T, along the rotor's x


def _pm_layer_spec():
    """A magnet layer (remanence_x, mu_dc 1.05) under an air layer in an applied uniform H_x; one step (no sigma)."""
    geometry = [GeometrySpec('magnet', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _PM_SIZE[0], 'y1': 0.5 * _PM_SIZE[1]}),
                GeometrySpec('in_magnet', 'point', {'x': 2.3e-3, 'y': 1.1e-3}),
                GeometrySpec('in_air', 'point', {'x': 2.3e-3, 'y': 3.1e-3})]
    features = [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'], {'H_x': _PM_FIELD, 'waveform': 'constant'}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('B_magnet', 'probe', ['in_magnet'], {'component': 'B_x'}),
                FeatureSpec('H_magnet', 'probe', ['in_magnet'], {'component': 'H_x'}),
                FeatureSpec('B_air', 'probe', ['in_air'], {'component': 'B_x'})]
    material = MaterialSpec('magnet', properties={'mu_dc': _PM_MU, 'remanence_x': _PM_REMANENCE}, selection=['magnet'])
    return _spec('Transient magnetics: permanent-magnet layer in a uniform field', _PM_SIZE, features, 1e-3,
                 [material], geometry, {'time_step': 1e-3}, 1e-3)


def _pm_rotor_spec(sign):
    """The rotor-torque case with the coil replaced by a magnet disc (remanence_x, mu_dc 1) on the rotor."""
    cx, cy = _ROT_CENTRE
    geometry = [GeometrySpec('bore', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[1]}),
                GeometrySpec('rotor', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[0]}),
                GeometrySpec('magnet', 'circle', {'cx': cx, 'cy': cy, 'r': _PM_ROTOR_RADIUS})]
    features = [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': sign * _ROT_FIELD, 'waveform': 'constant'}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('band', 'moving_band', [],
                            {'centre_x': cx, 'centre_y': cy, 'inner_radius': _ROT_RADII[0],
                             'outer_radius': _ROT_RADII[1], 'speed': _ROT_SPEED, 'initial_angle': _ROT_ANGLE})]
    material = MaterialSpec('magnet', properties={'remanence_x': _PM_ROTOR_REMANENCE}, selection=['magnet'])
    return _spec('Transient magnetics: permanent-magnet rotor in a uniform field', _ROT_SIZE, features, _ROT_ELEMENT,
                 [material], geometry, {'time_step': _ROT_STEP, 'thickness': _ROT_THICKNESS}, _ROT_DURATION)


def _check_pm(results_by_name):
    """Layer: B_x = mu0 mu_dc H0 + B_r in the magnet, H_x = H0 there, B_x = mu0 H0 in the air. Rotor: (T(+H0) -
    T(-H0)) / 2 per step (the magnet's own and image torques cancel) against the dipole torque -B_r pi R^2 H0 L
    sin(theta) of the turning magnet (moment B_r / mu0 pi R^2 L at theta) at the step's rotor angle."""
    checks = SubChecks()
    layer = results_by_name['layer']
    mu, remanence = float(float32_value(_PM_MU)), float(float32_value(_PM_REMANENCE))
    expected = {'B_magnet': MU0 * mu * _PM_FIELD + remanence, 'H_magnet': _PM_FIELD, 'B_air': MU0 * _PM_FIELD}
    for name, value in expected.items():
        checks.add_relative(f'layer_{name}', last_value(layer, _PHYSICS, name), value, _PM_LAYER_TOLERANCE)
    plus, minus = (results_by_name[run].result(_PHYSICS, 'band') for run in ('plus', 'minus'))
    scale = (float(float32_value(_PM_ROTOR_REMANENCE)) * math.pi * _PM_ROTOR_RADIUS ** 2 * _ROT_FIELD
             * _ROT_THICKNESS)
    torques, targets = [], []
    for up, down, angle in zip(plus['series']['torque'], minus['series']['torque'], plus['series']['angle']):
        torques.append(0.5 * (float(up) - float(down)))
        targets.append(-scale * math.sin(math.radians(float(angle))))
    error = max(abs(value - target) for value, target in zip(torques, targets)) / scale
    checks.add_error('rotor_torque', error, _ROT_TOLERANCE, measured=torques[-1], expected=targets[-1],
                     steps=len(torques))
    return checks.result(torque_scale=scale)


# ---- magnetic_transient_solid_conductor ----
_SC_SIZE = (20e-3, 20e-3)              # m, air box, insulation faces
_SC_BAR = (9e-3, 9.5e-3, 11e-3, 10.5e-3)   # m: x0, y0, x1, y1 of the copper bar (2 x 1 mm, on the 0.5 mm grid)
_SC_SIGMA, _SC_THICKNESS = 5.8e7, 0.1  # S/m, m
_SC_CURRENT, _SC_VOLTAGE = 10.0, 1e-3  # A, V (constant from t = 0+)
_SC_STEP, _SC_STEPS = 1.0, 3           # s: tau = mu0 sigma a^2 ~ 1e-4 s, backward Euler decays as (tau / dt)^n
_SC_TOLERANCE = 1e-6                   # float64 solves; the transient left after 3 steps ~ 1e-12
_SC_LOOSE = {'loose': 14e-3, 'freed': 4e-3}   # m: x0 of two more bars like it, their eddy currents gone as its own
_SC_ROW_TOLERANCE = 1e-9               # the bordered row holds the net current exactly


def _sc_spec(drive):
    """The bar under a drive; run voltage: the conductor also selects the air beside the bar (x1 .. 2 x1 - x0), which
    carries no current (a warning); run current: two more bars without a drive, 'freed' held at net current 0."""
    x0, y0, x1, y1 = _SC_BAR
    geometry = [GeometrySpec('bar', 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})]
    selection = ['bar']
    if drive == 'voltage':
        geometry.append(GeometrySpec('beside', 'rectangle', {'x0': x1, 'y0': y0, 'x1': 2.0 * x1 - x0, 'y1': y1}))
        selection.append('beside')
    params = {'drive': drive, 'current': _SC_CURRENT, 'voltage': _SC_VOLTAGE, 'waveform': 'constant'}
    features, copper = [FeatureSpec('bar', 'solid_conductor', selection, params)], ['bar']
    if drive == 'current':
        geometry += [GeometrySpec(name, 'rectangle', {'x0': start, 'y0': y0, 'x1': start + x1 - x0, 'y1': y1})
                     for name, start in _SC_LOOSE.items()]
        copper += list(_SC_LOOSE)
        features.append(FeatureSpec('freed', 'solid_conductor', ['freed'], {'drive': 'current', 'current': 0.0}))
    return _spec(f'Transient magnetics: solid conductor, {drive} drive', _SC_SIZE,
                 features, 0.5e-3,
                 [MaterialSpec('copper', properties={'sigma_dc': _SC_SIGMA}, selection=copper)], geometry,
                 {'time_step': _SC_STEP, 'thickness': _SC_THICKNESS}, _SC_STEPS * _SC_STEP,
                 derived_values=[_scalar_value(_EDDY_LOSS_VALUE, 'eddy_loss')])


def _check_sc(results_by_name):
    """R = thickness / (sigma W H); current drive: net current I at every step (bordered row) and, the eddy currents
    decayed, voltage I R and eddy_loss I^2 R, and the warning of the net current in the loose bar alone; voltage drive:
    current V / R and eddy_loss V^2 / R."""
    x0, y0, x1, y1 = _SC_BAR
    resistance = _SC_THICKNESS / (float(float32_value(_SC_SIGMA)) * (x1 - x0) * (y1 - y0))
    checks = SubChecks()
    for run, results in results_by_name.items():
        result = results.result(_PHYSICS, 'bar')
        current, voltage = float(result['current']), float(result['voltage'])
        loss = float(results.summary()['derived'][_EDDY_LOSS_VALUE])   # float() also reads 'nan'
        checks.add_relative(f'{run}_resistance', float(result['resistance']), resistance, _SC_TOLERANCE)
        if run == 'current':
            checks.add_relative('current_held', current, _SC_CURRENT, _SC_ROW_TOLERANCE)
            checks.add_relative('current_voltage', voltage, _SC_CURRENT * resistance, _SC_TOLERANCE)
            checks.add_relative('current_loss', loss, _SC_CURRENT ** 2 * resistance, _SC_TOLERANCE)
            told = [text for text in results.summary()['warnings'] if 'carries a net current' in text]
            checks.add('loose_bar_told', len(told) == 1 and told[0].count('piece around') == 1
                       and f'around ({_SC_LOOSE["loose"] + 0.5 * (x1 - x0):.4g}, ' in told[0], told)
        else:
            checks.add_relative('voltage_held', voltage, _SC_VOLTAGE, _SC_ROW_TOLERANCE)
            checks.add_relative('voltage_current', current, _SC_VOLTAGE / resistance, _SC_TOLERANCE)
            checks.add_relative('voltage_loss', loss, _SC_VOLTAGE ** 2 / resistance, _SC_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_transient_slab_skin_depth (external_field, harmonic_analysis; backward Euler and BDF2) ----
_SLAB_WINDOW = (4e-3, 0.2e-3)          # m: symmetry on y_lo / y_hi (a 1D cut along x), A held on x_lo / x_hi
_SLAB_HALF = 2e-3                      # m: copper x < a (x_lo the slab's mid-plane, held A 0 there), air above
_SLAB_SIGMA, _SLAB_FREQUENCY = 5.8e7, 1e3   # S/m, Hz: skin depth 2.09 mm, |k a| = 1.35
_SLAB_FIELD = 1e-3                     # T, amplitude of the applied B_y (sine)
_SLAB_ELEMENT = 0.05e-3                # m: (h |k|)^2 = 1.1e-3
# the slowest decay ~7e-5 s: the start-up has died out after 1 period, so windows 2 and 3 agree (the steady state); the
# extra 0.05 period closes window 3 whatever the round-off of the summed times
_SLAB_STEPS_PER_PERIOD, _SLAB_PERIODS = 200, 3.05
_SLAB_PROBE = (1.0e-3, 0.07e-3)        # m, in the copper
# Backward Euler replaces j w by (1 - exp(-j w dt)) / dt, shifting k by w dt / 4 = 7.9e-3 (relative), BDF2 by (w dt)^2
# / 6 = 1.6e-4; d ln A / d ln k is about 1 here, P1 adds ~(h |k|)^2 / 12 ~ 1e-4 and the linear interpolation of A at the
# probe (h^2 / 8) |k|^2 = 1.4e-4: tolerances 1.5e-2 (backward Euler) and 2e-3 (BDF2) of the complex amplitude
_SLAB_TOLERANCE = {'backward_euler': 1.5e-2, 'bdf2': 2e-3}
_SLAB_HARMONIC_TOLERANCE = 1e-3        # orders 2, 3 / the fundamental: a linear model driven by one sine
_SLAB_BALANCE_TOLERANCE = 1e-8         # energy_balance_error / eddy_energy: a linear solve per step (round-off)
_SLAB_FACTORIZATIONS = {'backward_euler': 1, 'bdf2': 2}   # bdf2: its backward-Euler first step, then its own operator
_BALANCE_VALUE, _INPUT_VALUE, _EDDY_ENERGY_VALUE = 'E_balance', 'E_input', 'E_eddy'


def _balance_values():
    return [_scalar_value(_BALANCE_VALUE, 'energy_balance_error'), _scalar_value(_INPUT_VALUE, 'input_energy'),
            _scalar_value(_EDDY_ENERGY_VALUE, 'eddy_energy')]


def _slab_spec(scheme):
    """Copper 0 < x < a, air a < x < W, a 1D cut (symmetry y faces) in external_field B_y = B0 sin(2 pi f t) (A held
    at -B_y x on x_lo / x_hi: the reference point is the window corner), an A_z probe and a harmonic_analysis."""
    x_size, y_size = _SLAB_WINDOW
    geometry = [GeometrySpec('slab', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _SLAB_HALF, 'y1': y_size}),
                GeometrySpec('inside', 'point', {'x': _SLAB_PROBE[0], 'y': _SLAB_PROBE[1]})]
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': _SLAB_FIELD, 'waveform': 'sine', 'frequency': _SLAB_FREQUENCY}),
                FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('A_probe', 'probe', ['inside'], {'component': 'A_z'}),
                FeatureSpec('harmonics', 'harmonic_analysis', [], {'period': 0.0, 'n_harmonics': 3, 'field': 'B_y'})]
    period = 1.0 / _SLAB_FREQUENCY
    return _spec(f'Transient magnetics: copper slab in a sine field ({scheme})', _SLAB_WINDOW, features, _SLAB_ELEMENT,
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], geometry,
                 {'time_step': period / _SLAB_STEPS_PER_PERIOD, 'time_scheme': scheme}, _SLAB_PERIODS * period,
                 derived_values=_balance_values())


def _slab_potential(x) -> complex:
    """Phasor of A_z (sine convention) at x in the copper: B_y = B_s cosh(k x) / cosh(k a), k = sqrt(j w mu0 sigma),
    A = -int_0^x B_y dx; the surface field B_s from the held flux B0 W = B_s (tanh(k a) / k + W - a)."""
    sigma = float32_value(_SLAB_SIGMA)
    k = cmath.sqrt(1j * 2.0 * math.pi * _SLAB_FREQUENCY * MU0 * sigma)
    a, width = _SLAB_HALF, _SLAB_WINDOW[0]
    surface = _SLAB_FIELD * width / (width - a + cmath.tanh(k * a) / k)
    return -surface * cmath.sinh(k * x) / (k * cmath.cosh(k * a))


def _check_slab(results_by_name):
    """Per scheme: the fundamental of the A_z probe series (harmonic_analysis, last closed window) against the 1D
    skin-effect phasor, higher orders against 0, the periodic steady state reached, the energy balance, the number of
    factorisations; BDF2 closer than backward Euler."""
    checks = SubChecks()
    expected = _slab_potential(_SLAB_PROBE[0])
    errors = {}
    for scheme, results in results_by_name.items():
        result = results.result(_PHYSICS, 'harmonics')
        amplitudes = [float(value) for value in result['series']['A_probe_amplitude']]
        phase = float(result['series']['A_probe_phase'][1])
        measured = amplitudes[1] * cmath.exp(1j * math.radians(phase))
        errors[scheme] = abs(measured - expected) / abs(expected)
        checks.add_error(f'{scheme}_fundamental', errors[scheme], _SLAB_TOLERANCE[scheme],
                         amplitude=amplitudes[1], expected_amplitude=abs(expected), phase_deg=phase,
                         expected_phase_deg=math.degrees(cmath.phase(expected)))
        checks.add_error(f'{scheme}_higher_orders', max(amplitudes[2:]) / amplitudes[1], _SLAB_HARMONIC_TOLERANCE)
        checks.add(f'{scheme}_steady', bool(result['steady']['reached']), result['steady']['time'])
        derived = results.summary()['derived']
        checks.add_error(f'{scheme}_energy_balance',
                         abs(float(derived[_BALANCE_VALUE])) / abs(float(derived[_EDDY_ENERGY_VALUE])),
                         _SLAB_BALANCE_TOLERANCE, input_energy=float(derived[_INPUT_VALUE]))
        counters = solver_role(results, _PHYSICS)['counters']
        checks.add(f'{scheme}_factorizations', counters['factorizations'] == _SLAB_FACTORIZATIONS[scheme],
                   counters['factorizations'])
    if len(errors) == 2:
        checks.add('bdf2_closer', errors['bdf2'] < errors['backward_euler'], errors)
    return checks.result(expected_amplitude=abs(expected))


# ---- magnetic_transient_mirror_planes (symmetry: half and quarter models against the full one) ----
_MIR_HALF = 10e-3                      # m: the full window is 20 x 20 mm, mirror-symmetric about x = y = 10 mm
_MIR_COIL = 2e-3                       # m: half side of the centred coil square
_MIR_BAR = (6e-3, 4e-3, 6e-3)          # m: bar half length along x, inner and outer distance from y = 10 mm
_MIR_FREQUENCY, _MIR_TURNS, _MIR_CURRENT = 1e3, 20, 1.0   # Hz, turns of the full coil, A
_MIR_VOLTAGE, _MIR_SIGMA, _MIR_THICKNESS = 1e-3, 5.8e7, 0.1   # V on each copper bar, S/m, m
_MIR_STEPS_PER_PERIOD, _MIR_DURATION_PERIODS = 50, 1.2
_MIR_ELEMENT = 0.5e-3                  # m
# The full mesh is mirror_x / mirror_y, the half one mirror_y: the half and quarter meshes are its exact pieces, so
# the models agree to round-off (a wrong image factor is off by 2, a mesh that is no exact piece by ~1e-3)
_MIR_TOLERANCE = 1e-8
_MIR_BALANCE_TOLERANCE = 1e-8          # energy_balance_error / eddy_energy (a linear solve per step)
_MIR_VALUES = {'V_coil': 'coil_voltage', 'lambda_coil': 'coil_flux_linkage', 'I_bottom': 'bottom_current',
               'P_eddy': 'eddy_loss', 'W_magnetic': 'magnetic_energy', 'E_in': 'input_energy'}


def _mirror_spec(model):
    """'full': a centred 20-turn coil square (the half model draws 10 turns, the quarter 5) between two voltage-driven copper bars (solid conductors) in a 20 mm box;
    'half': x < 10 mm with symmetry on x_hi; 'quarter': x, y < 10 mm with symmetry on x_hi and y_hi."""
    centre = _MIR_HALF
    x_end = 2.0 * centre if model == 'full' else centre
    y_end = centre if model == 'quarter' else 2.0 * centre

    def rectangle(name, x0, x1, y0, y1):
        return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': min(x1, x_end), 'y1': min(y1, y_end)})
    length, inner, outer = _MIR_BAR
    geometry = [rectangle('coil', centre - _MIR_COIL, centre + _MIR_COIL, centre - _MIR_COIL, centre + _MIR_COIL),
                rectangle('bottom', centre - length, centre + length, centre - outer, centre - inner)]
    if model != 'quarter':
        geometry.append(rectangle('top', centre - length, centre + length, centre + inner, centre + outer))
    bars = [shape.name for shape in geometry[1:]]
    drive = {'waveform': 'sine', 'frequency': _MIR_FREQUENCY}
    # turns are the drawn cross-section's (its images join in series): the full coil's split over the planes it reaches
    turns = _MIR_TURNS // {'full': 1, 'half': 2, 'quarter': 4}[model]
    features = [FeatureSpec('coil', 'coil', ['coil'], {'current': _MIR_CURRENT, 'turns': turns, **drive})]
    features += [FeatureSpec(bar, 'solid_conductor', [bar], {'drive': 'voltage', 'voltage': _MIR_VOLTAGE, **drive})
                 for bar in bars]
    faces = {'full': [], 'half': ['x_hi'], 'quarter': ['x_hi', 'y_hi']}[model]
    if faces:
        features.append(FeatureSpec('mirror', 'symmetry', faces))
    period = 1.0 / _MIR_FREQUENCY
    return _spec(f'Transient magnetics: coil and bars, {model} model', (x_end, y_end), features, _MIR_ELEMENT,
                 [MaterialSpec('copper', properties={'sigma_dc': _MIR_SIGMA}, selection=bars)], geometry,
                 {'time_step': period / _MIR_STEPS_PER_PERIOD, 'thickness': _MIR_THICKNESS},
                 _MIR_DURATION_PERIODS * period,
                 derived_values=[_scalar_value(name, scalar) for name, scalar in _MIR_VALUES.items()]
                 + _balance_values(), mirror=(model == 'full', model != 'quarter'))


def _check_mirror(results_by_name):
    """Half and quarter models against the full one at the last step: the coil's terminal voltage and flux linkage
    (images in series), the bottom bar's terminal current (images in parallel), eddy_loss, magnetic_energy and
    input_energy (x 2 per plane); the energy balance of every model."""
    checks = SubChecks()
    full = results_by_name['full'].summary()['derived']
    for model, results in results_by_name.items():
        derived = results.summary()['derived']
        checks.add_error(f'{model}_energy_balance',
                         abs(float(derived[_BALANCE_VALUE])) / abs(float(derived[_EDDY_ENERGY_VALUE])),
                         _MIR_BALANCE_TOLERANCE)
        if model == 'full':
            continue
        for name in _MIR_VALUES:
            checks.add_relative(f'{model}_{name}', derived[name], full[name], _MIR_TOLERANCE)
    return checks.result(**{name: float(value) for name, value in full.items() if name in _MIR_VALUES})


# ---- magnetic_transient_axisymmetric (uniform axial field, infinite solenoid) ----
_AXI_WINDOW = (10e-3, 10e-3)           # m (r, z): external_field B_z in air
_AXI_FIELD = 0.1                       # T
_AXI_POINT = (3.3e-3, 4.1e-3)          # m
_AXI_UNIFORM_TOLERANCE = 1e-6          # A_phi = B r / 2 is in the P1 space and solves the weak form: float32 probes
_SOL_WINDOW = (20e-3, 2e-3)            # m: symmetry on the z faces (an infinite solenoid), ideal iron at r_max
_SOL_RADII = (10e-3, 12e-3)            # m: winding R1 < r < R2 over the whole height
_SOL_TURNS, _SOL_CURRENT = 100, 1.0    # turns in the drawn height, A (constant)
_SOL_ELEMENT = 0.25e-3                 # m
_SOL_INSIDE, _SOL_OUTSIDE = (5.1e-3, 1.1e-3), (16.1e-3, 0.9e-3)   # m
# P1 on (h / R1)^2 = 6e-4 (A ~ 1 / r outside the winding, quadratic B inside it), the axial field and the flux linkage
_SOL_TOLERANCE = 2e-3


def _axisymmetric_uniform_spec():
    geometry = [GeometrySpec('point', 'point', {'x': _AXI_POINT[0], 'y': _AXI_POINT[1]})]
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': _AXI_FIELD, 'waveform': 'constant'}),
                *(FeatureSpec(f'probe_{component}', 'probe', ['point'], {'component': component})
                  for component in ('B_x', 'B_y', 'A_z'))]
    return _spec('Transient magnetics: axisymmetric uniform axial field', _AXI_WINDOW, features, 1e-3, [], geometry,
                 {'geometry': 'axisymmetric', 'time_step': 1e-3}, 2e-3)


def _solenoid_spec():
    r1, r2 = _SOL_RADII
    height = _SOL_WINDOW[1]
    geometry = [GeometrySpec('winding', 'rectangle', {'x0': r1, 'y0': 0.0, 'x1': r2, 'y1': height}),
                GeometrySpec('inside', 'point', {'x': _SOL_INSIDE[0], 'y': _SOL_INSIDE[1]}),
                GeometrySpec('outside', 'point', {'x': _SOL_OUTSIDE[0], 'y': _SOL_OUTSIDE[1]})]
    features = [FeatureSpec('coil', 'coil', ['winding'],
                            {'current': _SOL_CURRENT, 'turns': _SOL_TURNS, 'waveform': 'constant'}),
                FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('rim', 'perfect_magnetic_conductor', ['x_hi']),
                FeatureSpec('B_inside', 'probe', ['inside'], {'component': 'B_y'}),
                FeatureSpec('B_outside', 'probe', ['outside'], {'component': 'B_y'})]
    return _spec('Transient magnetics: axisymmetric infinite solenoid', _SOL_WINDOW, features, _SOL_ELEMENT, [],
                 geometry, {'geometry': 'axisymmetric', 'time_step': 1e-3}, 2e-3)


def _solenoid_flux_linkage(field) -> float:
    """Flux linkage of the drawn winding, N / (R2 - R1) int_R1^R2 Phi(r) dr with Phi(r) the flux inside r: B_z = B0
    for r < R1, B0 (R2 - r) / (R2 - R1) across the winding (Simpson, 2000 intervals)."""
    r1, r2 = _SOL_RADII
    width = r2 - r1

    def flux(r):
        return math.pi * field * (r1 ** 2 + 2.0 / width * (r2 * (r * r - r1 ** 2) / 2.0 - (r ** 3 - r1 ** 3) / 3.0))
    intervals = 2000
    step = width / intervals
    total = flux(r1) + flux(r2) + sum((4.0 if index % 2 else 2.0) * flux(r1 + index * step)
                                      for index in range(1, intervals))
    return _SOL_TURNS / width * total * step / 3.0


def _check_axisymmetric(results_by_name):
    """Uniform: B_z = B0, B_r = 0 and A_phi = B0 r / 2 at the probe. Solenoid: B_z = mu0 N I / l inside, 0 outside the
    winding, the coil's terminal flux linkage = 4 x the drawn winding's (its images across both z planes in series)."""
    checks = SubChecks()
    uniform = results_by_name['uniform']
    checks.add_relative('uniform_B_z', last_value(uniform, _PHYSICS, 'probe_B_y'), _AXI_FIELD, _AXI_UNIFORM_TOLERANCE)
    checks.add_error('uniform_B_r', abs(last_value(uniform, _PHYSICS, 'probe_B_x')) / _AXI_FIELD,
                     _AXI_UNIFORM_TOLERANCE)
    checks.add_relative('uniform_A_phi', last_value(uniform, _PHYSICS, 'probe_A_z'), 0.5 * _AXI_FIELD * _AXI_POINT[0],
                        _AXI_UNIFORM_TOLERANCE)
    solenoid = results_by_name['solenoid']
    field = MU0 * _SOL_TURNS * _SOL_CURRENT / _SOL_WINDOW[1]
    checks.add_relative('solenoid_B_inside', last_value(solenoid, _PHYSICS, 'B_inside'), field, _SOL_TOLERANCE)
    checks.add_error('solenoid_B_outside', abs(last_value(solenoid, _PHYSICS, 'B_outside')) / field, _SOL_TOLERANCE)
    coil = solenoid.result(_PHYSICS, 'coil')
    checks.add_relative('solenoid_flux_linkage', coil['flux_linkage'], 4.0 * _solenoid_flux_linkage(field),
                        _SOL_TOLERANCE)
    return checks.result(solenoid_field=field)


# ---- magnetic_transient_saturation_ramp (bh_curve and saturation_polarization under a slow ramp) ----
_SAT_SIZE, _SAT_THICKNESS = (4e-3, 4e-3), 0.01   # m: H_x applied on y_lo / y_hi, perfect magnetic conductor x faces
_SAT_FIELD, _SAT_STEPS = 8000.0, 20    # A/m at the end of the linear ramp, steps
_SAT_ROWS = [[0.0, 0.0], [100.0, 0.5], [300.0, 1.0], [1000.0, 1.4], [5000.0, 1.7]]   # (H A/m, B T): past the last row
_SAT_MU, _SAT_POLARIZATION = 1000.0, 2.0   # Frohlich-Kennelly run: initial mu_dc, J_s [T]
_SAT_NEWTON = 1e-12                    # nonlinear_tolerance of the runs
_SAT_TOLERANCE = 1e-8                  # uniform field: P1 exact, Newton converged to _SAT_NEWTON on a 1D curve
_SAT_RUNS = {'bh_curve': {'bh_curve': _SAT_ROWS},
             'saturation': {'mu_dc': _SAT_MU, 'saturation_polarization': _SAT_POLARIZATION}}
_MAGNETIC_ENERGY_VALUE = 'W_magnetic'


def _saturation_spec(run):
    duration = _SAT_STEPS * 1e-4
    geometry = [GeometrySpec('centre', 'point', {'x': 2.3e-3, 'y': 2.2e-3})]
    features = [FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _SAT_FIELD, 'waveform': 'expression', 'waveform_expression': f't / {duration!r}'}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'x'})]
    return _spec(f'Transient magnetics: {run} sample under a slow ramp', _SAT_SIZE, features, 1e-3,
                 [MaterialSpec('iron', properties=dict(_SAT_RUNS[run]), selection=['all'])], geometry,
                 {'time_step': duration / _SAT_STEPS, 'thickness': _SAT_THICKNESS, 'nonlinear_tolerance': _SAT_NEWTON,
                  'nonlinear_max_iterations': 100}, duration,
                 derived_values=[_scalar_value(_MAGNETIC_ENERGY_VALUE, 'magnetic_energy')])


def _table_point(field) -> tuple:
    """(B, int_0^B H dB) of the bh_curve rows at H = field >= 0 (B linear in H between rows, mu0 slope past them)."""
    energy = 0.0
    for (h0, b0), (h1, b1) in zip(_SAT_ROWS, _SAT_ROWS[1:]):
        if field <= h1:
            flux = b0 + (field - h0) * (b1 - b0) / (h1 - h0)
            return flux, energy + 0.5 * (h0 + field) * (flux - b0)
        energy += 0.5 * (h0 + h1) * (b1 - b0)
    h_last, b_last = _SAT_ROWS[-1]
    extra = MU0 * (field - h_last)
    return b_last + extra, energy + h_last * extra + extra * extra / (2.0 * MU0)


def _frohlich_point(field) -> tuple:
    """(B, w) of the J_s curve at H = field >= 0: B = mu0 H + J_s a H / (1 + a H), w = B H - mu0 H^2 / 2 - J_s (a H -
    ln(1 + a H)) / a, a = mu0 (mu_dc - 1) / J_s."""
    mu, polarization = float32_value(_SAT_MU), float32_value(_SAT_POLARIZATION)
    slope = MU0 * (mu - 1.0) / polarization
    scaled = slope * field
    flux = MU0 * field + polarization * scaled / (1.0 + scaled)
    return flux, flux * field - 0.5 * MU0 * field * field - polarization * (scaled - math.log1p(scaled)) / slope


def _check_saturation(results_by_name):
    """Per run and step: H of the sample against the applied ramp, B against the static curve at that H; the stored
    magnetic_energy at the end against w(B) x volume."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        curve = _table_point if run == 'bh_curve' else _frohlich_point
        loop = results.result(_PHYSICS, 'loop')
        H, B, times = [float(v) for v in loop['x']], [float(v) for v in loop['series']['B_x']], loop['time']
        duration = _SAT_STEPS * 1e-4
        field_error = max(abs(h - _SAT_FIELD * float(t) / duration) for h, t in zip(H, times)) / _SAT_FIELD
        checks.add_error(f'{run}_field', field_error, _SAT_TOLERANCE, steps=len(H))
        scale = curve(_SAT_FIELD)[0]
        checks.add_error(f'{run}_curve', max(abs(b - curve(h)[0]) for h, b in zip(H, B)) / scale, _SAT_TOLERANCE)
        energy = float(results.summary()['derived'][_MAGNETIC_ENERGY_VALUE])
        expected = curve(H[-1])[1] * _SAT_SIZE[0] * _SAT_SIZE[1] * _SAT_THICKNESS
        checks.add_relative(f'{run}_energy', energy, expected, _SAT_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_bem_exterior (open space without an air mesh, against magnetostatics) ----
_OPEN_WINDOW, _OPEN_ELEMENT = (8e-3, 6e-3), 0.5e-3   # m: every face open, the go coil and the iron lie on faces
_OPEN_SIDES = {'go': (0.0, 1e-3), 'ret': (3e-3, 4e-3)}   # m, x ranges of the coil sides (y 2 to 4 mm)
_OPEN_IRON = (6e-3, 1e-3, 8e-3, 5e-3)  # m: x0, y0, x1, y1 of the conducting iron block
_OPEN_IRON_MU, _OPEN_IRON_SIGMA = 50.0, 1e6   # 1, S/m: diffusion time mu sigma b^2 / pi^2 ~ 3e-5 s (b the 2 mm side)
_OPEN_TURNS, _OPEN_CURRENT = 10, 5.0   # turns, A
_OPEN_APPLIED = (2e-3, -3e-3)          # T, uniform field at infinity
_OPEN_RETURN = 0.05                    # m, return_distance
_OPEN_SETTLED = (1.0, 4)               # s, steps: backward Euler leaves (tau / dt)^4 < 1e-15 of the start
_OPEN_EDDY = (2e-5, 12, 2e3)           # s, steps, Hz: steps below the diffusion time
_OPEN_STATIC_TOLERANCE = 1e-7          # one linear system solved by both types (float64 direct solves)
_OPEN_BALANCE_TOLERANCE = 1e-9         # energy_balance_error / input_energy (a linear solve per step, round-off)
_OPEN_CURRENT_TOLERANCE = 1e-8         # Ampere's law of the discrete system, round-off only


def _open_spec(run):
    """The coil pair (+I / -I), the iron block and the field at infinity: 'static' (magnetostatics), 'settled' (constant
    drives, steps far above the diffusion time) and 'eddy' (sine drives a quarter period apart, BDF2)."""
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 2e-3, 'x1': x1, 'y1': 4e-3})
                for name, (x0, x1) in _OPEN_SIDES.items()]
    geometry.append(GeometrySpec('iron', 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), _OPEN_IRON))))
    title = f'Transient magnetics: BEM exterior ({run})'
    field = {'B_x': _OPEN_APPLIED[0], 'B_y': _OPEN_APPLIED[1]}
    iron = [MaterialSpec('iron', properties={'mu_dc': _OPEN_IRON_MU, 'sigma_dc': _OPEN_IRON_SIGMA},
                         selection=['iron'])]
    linkages = [_scalar_value(f'lambda_{name}', f'{name}_flux_linkage') for name in _OPEN_SIDES]
    if run == 'static':
        iron[0].properties.pop('sigma_dc')
        features = [FeatureSpec('open', 'bem_exterior', []), FeatureSpec('field', 'external_field', ['all'], field),
                    *(FeatureSpec(name, 'coil', [name], {'current': sign * _OPEN_CURRENT, 'turns': _OPEN_TURNS})
                      for name, sign in (('go', 1.0), ('ret', -1.0)))]
        return ModelSpec(
            title=title, domain=DomainSpec(size_x=_OPEN_WINDOW[0], size_y=_OPEN_WINDOW[1]), geometry=geometry,
            materials=iron,
            physics=[PhysicsSpec(_PHYSICS, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'linear'},
                                 features=features)],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_OPEN_ELEMENT)],
            solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
            derived_values=[_scalar_value('W', 'energy'), *linkages])
    step, steps = _OPEN_SETTLED if run == 'settled' else _OPEN_EDDY[:2]
    drive = {'waveform': 'constant'} if run == 'settled' else {'waveform': 'sine', 'frequency': _OPEN_EDDY[2]}
    shifted = drive if run == 'settled' else dict(drive, phase=90.0)
    features = [FeatureSpec('open', 'bem_exterior', [], {'return_distance': _OPEN_RETURN}),
                FeatureSpec('field', 'external_field', ['all'], dict(field, **shifted)),
                FeatureSpec('block', 'solid_conductor', ['iron'], {'drive': 'voltage', 'voltage': 0.0, **drive}),
                *(FeatureSpec(name, 'coil', [name], {'drive': 'current', 'current': _OPEN_CURRENT, 'direction': way,
                                                     'turns': _OPEN_TURNS, **drive})
                  for name, way in (('go', '+z'), ('ret', '-z')))]
    return _spec(title, _OPEN_WINDOW, features, _OPEN_ELEMENT, iron, geometry,
                 {'time_step': step, 'time_scheme': 'backward_euler' if run == 'settled' else 'bdf2'}, steps * step,
                 derived_values=[_scalar_value('W', 'magnetic_energy'), *linkages, *_balance_values(),
                                 _scalar_value('I_exterior', 'exterior_current'),
                                 _scalar_value('I_block', 'block_current')])


def _check_open(results_by_name):
    """settled: magnetic_energy and both flux linkages (1 m thick) against magnetostatics' per metre. Its linkages count
    along +z whatever the sign of the current, and its applied potential B_x y - B_y x is 0 in the window corner, the
    transient type's in the window centre; without a net current the rest of A is 0 at infinity in both. eddy: the net
    current through the exterior is that induced in the block; the energy balance of both transient runs."""
    checks = SubChecks()
    derived = {run: {name: float(value) for name, value in results.summary()['derived'].items()}
               for run, results in results_by_name.items()}
    centre = 0.5 * (_OPEN_APPLIED[0] * _OPEN_WINDOW[1] - _OPEN_APPLIED[1] * _OPEN_WINDOW[0])
    static = derived['static']
    checks.add_relative('static_W', derived['settled']['W'], static['W'], _OPEN_STATIC_TOLERANCE)
    for side, sign in (('go', 1.0), ('ret', -1.0)):
        checks.add_relative(f'static_lambda_{side}', derived['settled'][f'lambda_{side}'],
                            sign * (static[f'lambda_{side}'] - _OPEN_TURNS * centre), _OPEN_STATIC_TOLERANCE)
    eddy = derived['eddy']
    checks.add_relative('net_current', eddy['I_exterior'], eddy['I_block'], _OPEN_CURRENT_TOLERANCE)
    for run in ('settled', 'eddy'):
        checks.add_error(f'{run}_energy_balance',
                         abs(derived[run][_BALANCE_VALUE]) / abs(derived[run][_INPUT_VALUE]),
                         _OPEN_BALANCE_TOLERANCE, input_energy=derived[run][_INPUT_VALUE],
                         eddy_energy=derived[run][_EDDY_ENERGY_VALUE])
    return checks.result()


# ---- magnetic_transient_bem_exterior_axisymmetric (a rod in a coil in open space, half of it on a symmetry plane) ----
_OPEN_RING_WINDOW = (4e-3, 4e-3)       # m: r and z size, y_lo the symmetry plane, x_hi and y_hi open
_OPEN_RING_COIL = (3e-3, 0.0, 4e-3, 1e-3)   # m: x0, y0, x1, y1, on the face x_hi
_OPEN_RING_ROD = (0.0, 0.0, 1e-3, 2e-3)     # m, on the axis
_OPEN_RING_SIGMA = 1e7                 # S/m (mu_dc _OPEN_IRON_MU): diffusion time mu sigma R^2 / 5.78 ~ 1e-4 s
_OPEN_RING_FIELD = 3e-3                # T, axial, at infinity
# the static type integrates the curl by a degree-3 rule, the transient by degree 4: they differ in the A^2 / r terms
_OPEN_RING_TOLERANCE = 2e-3            # relative, uncalibrated


def _open_ring_spec(run):
    """Half a conducting iron rod in a ring coil on the open cylinder, in an axial field at infinity: 'static'
    (magnetostatics, linear elements), 'settled' (constant drives) and 'eddy' (sine drives a quarter period apart,
    BDF2), as _open_spec."""
    names = ('x0', 'y0', 'x1', 'y1')
    geometry = [GeometrySpec('winding', 'rectangle', dict(zip(names, _OPEN_RING_COIL))),
                GeometrySpec('rod', 'rectangle', dict(zip(names, _OPEN_RING_ROD)))]
    title = f'Transient magnetics: axisymmetric BEM exterior ({run})'
    static = run == 'static'
    step, steps = _OPEN_EDDY[:2] if run == 'eddy' else _OPEN_SETTLED
    if static:
        drive = shifted = {}
    elif run == 'settled':
        drive = shifted = {'waveform': 'constant'}
    else:
        drive = {'waveform': 'sine', 'frequency': _OPEN_EDDY[2]}
        shifted = dict(drive, phase=90.0)
    features = [FeatureSpec('mirror', 'symmetry', ['y_lo']), FeatureSpec('open', 'bem_exterior', []),
                FeatureSpec('field', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _OPEN_RING_FIELD, **shifted}),
                FeatureSpec('winding', 'coil', ['winding'], {'current': _OPEN_CURRENT, 'turns': _OPEN_TURNS, **drive})]
    properties = {'mu_dc': _OPEN_IRON_MU} if static else {'mu_dc': _OPEN_IRON_MU, 'sigma_dc': _OPEN_RING_SIGMA}
    iron = [MaterialSpec('iron', properties=properties, selection=['rod'])]
    linkage = _scalar_value('linkage', 'winding_flux_linkage')
    if static:
        return ModelSpec(
            title=title, domain=DomainSpec(size_x=_OPEN_RING_WINDOW[0], size_y=_OPEN_RING_WINDOW[1]),
            geometry=geometry, materials=iron,
            physics=[PhysicsSpec(_PHYSICS, MAGNETOSTATICS_TYPE_NAME,
                                 settings={'geometry': 'axisymmetric', 'discretization': 'linear'}, features=features)],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_OPEN_ELEMENT)],
            solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
            derived_values=[_scalar_value('W', 'energy'), linkage])
    return _spec(title, _OPEN_RING_WINDOW, features, _OPEN_ELEMENT, iron, geometry,
                 {'geometry': 'axisymmetric', 'time_step': step,
                  'time_scheme': 'backward_euler' if run == 'settled' else 'bdf2'}, steps * step,
                 derived_values=[_scalar_value('W', 'magnetic_energy'), linkage, *_balance_values()])


def _check_open_ring(results_by_name):
    """settled: magnetic_energy (all space, the scattered field's outside) and the flux linkage of whole rings against
    magnetostatics; the energy balance of both transient runs, eddy_energy > 0 in 'eddy'."""
    checks = SubChecks()
    derived = {run: {name: float(value) for name, value in results.summary()['derived'].items()}
               for run, results in results_by_name.items()}
    for name in ('W', 'linkage'):
        checks.add_relative(f'static_{name}', derived['settled'][name], derived['static'][name], _OPEN_RING_TOLERANCE)
    for run in ('settled', 'eddy'):
        checks.add_error(f'{run}_energy_balance',
                         abs(derived[run][_BALANCE_VALUE]) / abs(derived[run][_INPUT_VALUE]),
                         _OPEN_BALANCE_TOLERANCE, input_energy=derived[run][_INPUT_VALUE],
                         eddy_energy=derived[run][_EDDY_ENERGY_VALUE])
    checks.add('eddy_energy_positive', derived['eddy'][_EDDY_ENERGY_VALUE] > 0.0,
               derived['eddy'][_EDDY_ENERGY_VALUE])
    return checks.result()


TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_solid_conductor',
        label='Magnetic fields transient: solid conductor driven by a current or a voltage',
        description=(f'magnetic_fields_transient: a 2 x 1 mm copper bar (solid_conductor, sigma_dc {_SC_SIGMA:g} S/m, '
                     f'thickness {_SC_THICKNESS:g} m) in a 20 mm air box on 0.5 mm triangles, a step drive at t = 0+, '
                     f'{_SC_STEPS} backward-Euler steps of {_SC_STEP:g} s (the eddy currents decay as (tau / dt)^n, '
                     'tau ~ 1e-4 s). Run current (10 A): the net current held by the bordered row at the last step '
                     f'({_SC_ROW_TOLERANCE:g}), voltage I R and eddy_loss I^2 R with R = thickness / (sigma W H) '
                     f'({_SC_TOLERANCE:g}); of two more bars the one without a feature is told to carry a net current, '
                     'the one held at 0 A is not. Run voltage (1 mV; the conductor also selects the '
                     'air beside the bar, which carries no current): the current V / R and eddy_loss V^2 / R; both '
                     'runs the resistance result against R.'),
        specs=lambda: {'current': _sc_spec('current'), 'voltage': _sc_spec('voltage')}, check=_check_sc),
    SelfTestCase(
        name='magnetic_transient_permanent_magnet',
        label='Magnetic fields transient: permanent magnets (layer field, rotor torque)',
        description=(f'magnetic_fields_transient with remanence on uniform triangles (layer 1 mm, rotor '
                     f'{_ROT_ELEMENT * 1e3:g} mm), no conductor (each step is static). Layer: a '
                     f'{_PM_SIZE[0] * 1e3:g} mm square, the lower half a magnet (mu_dc '
                     f'{_PM_MU:g}, remanence_x {_PM_REMANENCE:g} T) under air, H_x = {_PM_FIELD:g} A/m applied on '
                     'y_lo / y_hi (perfect magnetic conductor x faces): B_x = mu0 mu_dc H0 + B_r and H_x = H0 in the '
                     'magnet, '
                     f'B_x = mu0 H0 in the air (P1 exact, float32 probes: {_PM_LAYER_TOLERANCE:g}). Rotor: the '
                     f'rotor-torque case with a magnet disc of r = {_PM_ROTOR_RADIUS * 1e3:g} mm (mu_dc 1, '
                     f'remanence_x {_PM_ROTOR_REMANENCE:g} T) instead of the coil: half the torque difference of the '
                     'two field signs per step against -B_r pi R^2 H0 L sin(theta) (the dipole torque m x B), '
                     f'tolerance {_ROT_TOLERANCE:g} of its amplitude (P1 band traces, polygonal disc).'),
        specs=lambda: {'layer': _pm_layer_spec(), 'plus': _pm_rotor_spec(1.0), 'minus': _pm_rotor_spec(-1.0)},
        check=_check_pm),
    SelfTestCase(
        name='magnetic_transient_rotor_torque',
        label='Magnetic fields transient: torque on a turning rotor coil (moving band)',
        description=(f'magnetic_fields_transient on uniform {_ROT_ELEMENT * 1e3:g} mm triangles: a {_ROT_TURNS}-turn '
                     'rotor coil (two '
                     f'{2 * _ROT_HALF * 1e3:g} mm square sides {2 * _ROT_OFFSET * 1e3:g} mm apart, {_ROT_CURRENT:g} A) '
                     f'inside a moving band r = {_ROT_RADII[0] * 1e3:g} to {_ROT_RADII[1] * 1e3:g} mm turning at '
                     f'{_ROT_SPEED:g} rpm from {_ROT_ANGLE:g} deg (time_step {_ROT_STEP:g} s for '
                     f'{_ROT_DURATION:g} s), in a uniform field +-{_ROT_FIELD:g} A/m (applied '
                     'H_x on y_lo / y_hi, perfect magnetic conductor x faces), thickness '
                     f'{_ROT_THICKNESS:g} m: half the torque difference of the two field signs per step against the '
                     f'continuum 2 d N I L mu0 H0 cos(theta), tolerance {_ROT_TOLERANCE:g} of its amplitude, and the '
                     'rotor angle against theta0 + omega t.'),
        specs=lambda: {'plus': _rotor_spec(1.0), 'minus': _rotor_spec(-1.0)}, check=_check_rotor),
    SelfTestCase(
        name='magnetic_transient_rl_circuit',
        label='Magnetic fields transient: coil pair switched on through a resistor',
        description=(f'magnetic_fields_transient on uniform 1 mm triangles: two {_RL_TURNS}-turn copper coil sides '
                     '(4 x 8 mm, 8 mm apart, +z / -z) in a 40 mm air box with insulation faces, thickness '
                     f"{_RL_THICKNESS:g} m, in the netlist '{_RL_NETLIST.replace(chr(10), '; ')}' (a DC step at t "
                     f'= 0), time_step {_RL_STEP:g} s: the R1 current of every step against the backward-Euler RL '
                     'recursion with L and R_coil of the same coils current-driven on the same mesh (tolerance '
                     f'{_RL_TOLERANCE:g}: the field is linear and the circuit Schur complement exact), KVL, and the '
                     'exponential V / R (1 - exp(-t / tau)) within 2 dt / tau; the circuit run again on the gpu '
                     f'backend (Automatic cuDSS, skipped without a GPU) against the cpu currents, {_RL_TOLERANCE:g}.'),
        specs=lambda: {'reference': _rl_spec('current'), 'circuit': _rl_spec('circuit'),
                       'circuit_gpu': _rl_spec('circuit', 'gpu')},
        check=_check_rl, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='magnetic_transient_ja_loop',
        label='Magnetic fields transient: Jiles-Atherton B-H loop in a sine field',
        description=(f'magnetic_fields_transient: a {_JA_SIZE[0] * 1e3:g} mm square sample, H_x = {_JA_FIELD:g} sin(2 '
                     f'pi {_JA_FREQUENCY:g} t) A/m applied on y_lo / y_hi, perfect magnetic conductor on the x faces '
                     f'(a uniform field), {_JA_STEPS_PER_PERIOD} steps per period, {_JA_PERIODS} periods. Hysteretic '
                     f'({_JA_HYSTERETIC}): the bh_loop B per step against the inverse model driven to the same H on '
                     f'its own (tolerance {_JA_LOOP_TOLERANCE:g}), a positive last-period loop area equal to the '
                     f'standalone one, hysteresis_energy against the loop energy x volume ({_JA_ENERGY_TOLERANCE:g}) '
                     f'and the H_x probe against the applied field ({_JA_PROBE_TOLERANCE:g}, float32). Reversible '
                     f'({_JA_REVERSIBLE}: k so large that Mirr stays 0, so M = c Man): B against mu0 (H + c Ms L(H / '
                     f'a)), tolerance {_JA_REVERSIBLE_TOLERANCE:g} of the largest B, and a vanishing loop area, '
                     f'{_JA_REVERSIBLE_AREA_TOLERANCE:g} of H0 B_max (both the first-order error of the explicit Euler '
                     'sub-increments); one evaluation past the sub-increment cap raises.'),
        specs=lambda: {'hysteretic': _ja_spec(_JA_HYSTERETIC), 'reversible': _ja_spec(_JA_REVERSIBLE)},
        check=_check_ja),
    SelfTestCase(
        name='magnetic_transient_slab_skin_depth',
        label='Magnetic fields transient: copper slab in a sine field (external field, harmonics, BDF2)',
        description=(f'magnetic_fields_transient on {_SLAB_ELEMENT * 1e3:g} mm triangles: a 1D cut (symmetry on the y '
                     f'faces, {_SLAB_WINDOW[1] * 1e3:g} mm high) of copper 0 < x < {_SLAB_HALF * 1e3:g} mm (sigma_dc '
                     f'{_SLAB_SIGMA:g} S/m, x = 0 its mid-plane) and air up to {_SLAB_WINDOW[0] * 1e3:g} mm in an '
                     f'external_field B_y = {_SLAB_FIELD:g} sin(2 pi {_SLAB_FREQUENCY:g} t) T, held on the x faces '
                     f'(A = -B_y x), {_SLAB_STEPS_PER_PERIOD} steps per period, {_SLAB_PERIODS} periods, a '
                     'harmonic_analysis with the automatic period. Per time scheme (backward_euler, bdf2): the '
                     'fundamental of the A_z probe series at x = 1 mm (last closed window, amplitude and phase) '
                     'against the 1D skin-effect phasor with the surface field set by the held flux, B0 W = B_s '
                     f'(tanh(k a) / k + W - a), tolerances {_SLAB_TOLERANCE} of the complex amplitude (the schemes\' '
                     f'shift of k plus P1); orders 2 and 3 below {_SLAB_HARMONIC_TOLERANCE:g} of it; the periodic '
                     f'steady state reached; energy_balance_error below {_SLAB_BALANCE_TOLERANCE:g} of eddy_energy '
                     '(the held potential\'s work closes the bookkeeping); BDF2 closer to the phasor than backward '
                     f'Euler; factorisations {_SLAB_FACTORIZATIONS} (a constant operator keeps its own factor).'),
        specs=lambda: {scheme: _slab_spec(scheme) for scheme in ('backward_euler', 'bdf2')}, check=_check_slab),
    SelfTestCase(
        name='magnetic_transient_mirror_planes',
        label='Magnetic fields transient: half and quarter models with symmetry planes',
        description=(f'magnetic_fields_transient on {_MIR_ELEMENT * 1e3:g} mm triangles, thickness '
                     f'{_MIR_THICKNESS:g} m: a {_MIR_TURNS}-turn coil square ({2 * _MIR_COIL * 1e3:g} mm, '
                     f'{_MIR_CURRENT:g} A sine at {_MIR_FREQUENCY:g} Hz) centred in a {2 * _MIR_HALF * 1e3:g} mm box '
                     f'between two copper bars (solid conductors, {_MIR_VOLTAGE:g} V sine), backward Euler with '
                     f'{_MIR_STEPS_PER_PERIOD} steps per period for {_MIR_DURATION_PERIODS:g} periods. The half model '
                     '(symmetry on x_hi, half the turns drawn) and the quarter model (symmetry on x_hi and y_hi, a '
                     'quarter of the turns) against the full one at '
                     'the last step: the coil voltage and flux linkage (its images in series), the bottom bar current '
                     '(its image in parallel), eddy_loss, magnetic_energy and input_energy (x 2 per plane), tolerance '
                     f'{_MIR_TOLERANCE:g} (the smaller meshes are exact pieces of the full one); energy_balance_error '
                     f'below {_MIR_BALANCE_TOLERANCE:g} of eddy_energy in every model.'),
        specs=lambda: {model: _mirror_spec(model) for model in ('full', 'half', 'quarter')}, check=_check_mirror),
    SelfTestCase(
        name='magnetic_transient_axisymmetric',
        label='Magnetic fields transient: axisymmetric uniform field and infinite solenoid',
        description=(f'magnetic_fields_transient with geometry axisymmetric (A_phi). Uniform: an external_field B_z = '
                     f'{_AXI_FIELD:g} T (constant) in a {_AXI_WINDOW[0] * 1e3:g} mm air window on 1 mm triangles: B_z, '
                     'B_r = 0 and A_phi = B r / 2 at a probe (A = B r / 2 is in the P1 space and the 6-point rule '
                     f'integrates its weak form exactly; float32 probes, {_AXI_UNIFORM_TOLERANCE:g}). Solenoid: a '
                     f'{_SOL_TURNS}-turn winding {_SOL_RADII[0] * 1e3:g} < r < {_SOL_RADII[1] * 1e3:g} mm over a '
                     f'{_SOL_WINDOW[1] * 1e3:g} mm slice with symmetry on both z faces (an infinite solenoid) and a '
                     f'perfect magnetic conductor at r = {_SOL_WINDOW[0] * 1e3:g} mm, {_SOL_CURRENT:g} A constant, '
                     f'{_SOL_ELEMENT * 1e3:g} mm triangles: B_z = mu0 N I / l inside, 0 outside, and the coil flux '
                     'linkage against 4 x N / (R2 - R1) int Phi(r) dr (the images across both planes in series), '
                     f'tolerance {_SOL_TOLERANCE:g} (P1).'),
        specs=lambda: {'uniform': _axisymmetric_uniform_spec(), 'solenoid': _solenoid_spec()},
        check=_check_axisymmetric),
    SelfTestCase(
        name='magnetic_transient_saturation_ramp',
        label='Magnetic fields transient: saturating sample under a slow field ramp',
        description=(f'magnetic_fields_transient: a {_SAT_SIZE[0] * 1e3:g} mm square sample (no conductivity), H_x '
                     f'ramped linearly to {_SAT_FIELD:g} A/m in {_SAT_STEPS} steps (waveform expression) on y_lo / '
                     'y_hi, perfect magnetic conductor on the x faces (a uniform field). Runs bh_curve '
                     f'({_SAT_ROWS}, past the last row mu0 slope) and saturation_polarization (mu_dc {_SAT_MU:g}, J_s '
                     f'{_SAT_POLARIZATION:g} T): per step the B-H loop H against the applied ramp and B against the '
                     'static curve at that H, and magnetic_energy at the end against the exact curve energy int H dB '
                     f'x volume, tolerance {_SAT_TOLERANCE:g} (P1 exact for a uniform field, Newton to '
                     f'{_SAT_NEWTON:g}).'),
        specs=lambda: {run: _saturation_spec(run) for run in _SAT_RUNS}, check=_check_saturation),
    SelfTestCase(
        name='magnetic_transient_bem_exterior',
        label='Magnetic fields transient: open space by boundary elements (against magnetostatics)',
        description=(f'magnetic_fields_transient with bem_exterior on every face of a {_OPEN_WINDOW[0] * 1e3:g} x '
                     f'{_OPEN_WINDOW[1] * 1e3:g} mm window ({_OPEN_ELEMENT * 1e3:g} mm triangles) and no air around: a '
                     f'coil pair at +I / -I (one side on a face), a conducting iron block on a face (mu_dc '
                     f'{_OPEN_IRON_MU:g}, a solid conductor of 0 V, connected at the return distance) and a uniform '
                     f'field applied at infinity. Settled: constant drives, {_OPEN_SETTLED[1]} steps far above the '
                     'diffusion time: magnetic_energy (outside included) and the flux linkages of both sides against '
                     f'magnetostatics with linear elements on the same mesh ({_OPEN_STATIC_TOLERANCE:g}). Eddy: sine '
                     f'drives, {_OPEN_EDDY[1]} BDF2 steps: exterior_current against the current induced in the block '
                     f'({_OPEN_CURRENT_TOLERANCE:g}); energy_balance_error below {_OPEN_BALANCE_TOLERANCE:g} of '
                     'input_energy in both runs.'),
        specs=lambda: {run: _open_spec(run) for run in ('static', 'settled', 'eddy')}, check=_check_open),
    SelfTestCase(
        name='magnetic_transient_bem_exterior_axisymmetric',
        label='Magnetic fields transient: open space by boundary elements (r, z)',
        description=('Axisymmetric magnetic_fields_transient with bem_exterior on x_hi and y_hi of a '
                     f'{_OPEN_RING_WINDOW[0] * 1e3:g} mm square window ({_OPEN_ELEMENT * 1e3:g} mm triangles, y_lo a '
                     f'symmetry plane): a ring coil on the open cylinder around a conducting iron rod on the axis '
                     f'(mu_dc {_OPEN_IRON_MU:g}, sigma_dc {_OPEN_RING_SIGMA:g} S/m) in a uniform axial field at '
                     'infinity. Settled: constant drives far above the diffusion time: magnetic_energy (whole rings, '
                     'all space) and the flux linkage against magnetostatics with linear elements on the same mesh '
                     f'({_OPEN_RING_TOLERANCE:g}: the two types use rules of degree 4 and 3 on the 1 / r terms). Eddy: '
                     f'sine drives, {_OPEN_EDDY[1]} BDF2 steps; energy_balance_error below {_OPEN_BALANCE_TOLERANCE:g} '
                     'of input_energy in both runs. Tolerances uncalibrated.'),
        specs=lambda: {run: _open_ring_spec(run) for run in ('static', 'settled', 'eddy')}, check=_check_open_ring),
)
