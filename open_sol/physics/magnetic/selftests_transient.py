"""Self-tests of magnetic_fields_transient (MagneticTransientFEMPhysics, planar triangles): an air-cored coil pair
switched onto a DC source through a resistor by an external circuit (the backward-Euler RL recursion with L from a
current-driven run on the same mesh), and a sample in a uniform applied sine field (Jiles-Atherton: the reversible
limit against B = mu0 (H + c Ms L(H / a)), the hysteretic loop against the inverse model integrated on its own, the
hysteresis energy scalar against the loop area), and a turning rotor coil in a uniform field through a moving band
(the interaction torque 2 d N I L B0 cos theta), permanent magnets (a magnet layer's field; a magnet rotor's dipole
torque against the angle), solid conductors (net current or voltage drive against R = thickness / (sigma W H)).
Specs built fresh; registered by definition_transient."""
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'
_EDDY_LOSS_VALUE, _HYSTERESIS_ENERGY_VALUE = 'P_eddy', 'E_hysteresis'   # derived values of the scalar outputs


def _scalar_value(name, scalar):
    """Derived value of the physics' scalar output (operation 'expression': no field reduction)."""
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _spec(title, size, features, element, materials, geometry, settings, duration, backend='cpu', derived_values=()):
    """Time-dependent one-physics model on uniform triangles (Automatic 'linear': host SuperLU on cpu, cuDSS on gpu)."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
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
_ROT_STEP, _ROT_DURATION = 1e-4, 2e-3  # s: 1.8 deg per step, 36 deg in all
_ROT_THICKNESS = 0.05                  # m
_ROT_TOLERANCE = 1e-2                  # P1 traces of the band circles (~1 mm nodes) against the continuum torque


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
    return _spec('Transient magnetics: rotor coil turning in a uniform field', _ROT_SIZE, features, 1e-3, [],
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
    return _spec('Transient magnetics: permanent-magnet rotor in a uniform field', _ROT_SIZE, features, 1e-3,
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
_SC_ROW_TOLERANCE = 1e-9               # the bordered row holds the net current exactly


def _sc_spec(drive):
    x0, y0, x1, y1 = _SC_BAR
    geometry = [GeometrySpec('bar', 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})]
    params = {'drive': drive, 'current': _SC_CURRENT, 'voltage': _SC_VOLTAGE, 'waveform': 'constant'}
    return _spec(f'Transient magnetics: solid conductor, {drive} drive', _SC_SIZE,
                 [FeatureSpec('bar', 'solid_conductor', ['bar'], params)], 0.5e-3,
                 [MaterialSpec('copper', properties={'sigma_dc': _SC_SIGMA}, selection=['bar'])], geometry,
                 {'time_step': _SC_STEP, 'thickness': _SC_THICKNESS}, _SC_STEPS * _SC_STEP,
                 derived_values=[_scalar_value(_EDDY_LOSS_VALUE, 'eddy_loss')])


def _check_sc(results_by_name):
    """R = thickness / (sigma W H); current drive: net current I at every step (bordered row) and, the eddy currents
    decayed, voltage I R and eddy_loss I^2 R; voltage drive: current V / R and eddy_loss V^2 / R."""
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
        else:
            checks.add_relative('voltage_held', voltage, _SC_VOLTAGE, _SC_ROW_TOLERANCE)
            checks.add_relative('voltage_current', current, _SC_VOLTAGE / resistance, _SC_TOLERANCE)
            checks.add_relative('voltage_loss', loss, _SC_VOLTAGE ** 2 / resistance, _SC_TOLERANCE)
    return checks.result(resistance=resistance)


TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_solid_conductor',
        label='Magnetic fields transient: solid conductor driven by a current or a voltage',
        description=(f'magnetic_fields_transient: a 2 x 1 mm copper bar (solid_conductor, sigma_dc {_SC_SIGMA:g} S/m, '
                     f'thickness {_SC_THICKNESS:g} m) in a 20 mm air box on 0.5 mm triangles, a step drive at t = 0+, '
                     f'{_SC_STEPS} backward-Euler steps of {_SC_STEP:g} s (the eddy currents decay as (tau / dt)^n, '
                     'tau ~ 1e-4 s). Run current (10 A): the net current held by the bordered row at the last step '
                     f'({_SC_ROW_TOLERANCE:g}), voltage I R and eddy_loss I^2 R with R = thickness / (sigma W H) '
                     f'({_SC_TOLERANCE:g}). Run voltage (1 mV): the current V / R and eddy_loss V^2 / R; both runs '
                     'the resistance result against R.'),
        specs=lambda: {'current': _sc_spec('current'), 'voltage': _sc_spec('voltage')}, check=_check_sc),
    SelfTestCase(
        name='magnetic_transient_permanent_magnet',
        label='Magnetic fields transient: permanent magnets (layer field, rotor torque)',
        description=(f'magnetic_fields_transient with remanence on uniform 1 mm triangles, no conductor (each step '
                     f'is static). Layer: a {_PM_SIZE[0] * 1e3:g} mm square, the lower half a magnet (mu_dc '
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
        description=(f'magnetic_fields_transient on uniform 1 mm triangles: a {_ROT_TURNS}-turn rotor coil (two '
                     f'{2 * _ROT_HALF * 1e3:g} mm square sides {2 * _ROT_OFFSET * 1e3:g} mm apart, {_ROT_CURRENT:g} A) '
                     f'inside a moving band r = {_ROT_RADII[0] * 1e3:g} to {_ROT_RADII[1] * 1e3:g} mm turning at '
                     f'{_ROT_SPEED:g} rpm from {_ROT_ANGLE:g} deg, in a uniform field +-{_ROT_FIELD:g} A/m (applied '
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
)
