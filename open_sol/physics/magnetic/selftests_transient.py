"""Self-tests of magnetic_fields_transient (MagneticTransientFEMPhysics, planar triangles): an air-cored coil pair
switched onto a DC source through a resistor by an external circuit (the backward-Euler RL recursion with L from a
current-driven run on the same mesh), and a sample in a uniform applied sine field (Jiles-Atherton: the reversible
limit against B = mu0 (H + c Ms L(H / a)), the hysteretic loop against the inverse model integrated on its own, the
hysteresis energy scalar against the loop area). Specs built fresh; registered by definition_transient."""
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'


def _spec(title, size, features, element, materials, geometry, settings, duration):
    """Time-dependent one-physics model on uniform triangles (cpu backend, Automatic host SuperLU)."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


# ---- magnetic_transient_rl_circuit ----
_RL_SIZE = (40e-3, 40e-3)                      # m, insulation on every face
_RL_SIDES = {'go': (12e-3, 16e-3), 'ret': (24e-3, 28e-3)}   # m, x ranges of the two coil sides (y 16 to 24 mm)
_RL_TURNS, _RL_SIGMA, _RL_THICKNESS = 10, 5.8e7, 0.1   # turns, S/m (wire), m
_RL_SERIES, _RL_SOURCE = 0.01, 1.0             # Ohm (tau = L / R ~ 30 steps), V
_RL_STEP, _RL_DURATION = 1e-5, 2e-4            # s
_RL_CURRENT = 2.0                              # A (the current-driven reference)
_RL_NETLIST = f'V1 in 0 DC {_RL_SOURCE:g}\nR1 in a {_RL_SERIES:g}\nX1 a b go\nX2 b 0 ret'
_RL_TOLERANCE = 1e-8   # the circuit Schur complement and the linear field are exact; float64 round-off only


def _rl_spec(drive):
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
                 {'time_step': _RL_STEP, 'thickness': _RL_THICKNESS}, _RL_DURATION)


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
_JA_REVERSIBLE_TOLERANCE = 1e-2    # first-order sub-increments (2e-3 mu0 Ms) against the closed-form curve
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
                 _JA_PERIODS * period)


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
            energy = float(results.summary()['derived'][f'{_PHYSICS}_hysteresis_energy'])
            expected = float(loop['loop_energy_density']) * _JA_SIZE[0] * _JA_SIZE[1] * _JA_THICKNESS
            checks.add_error('hysteresis_energy', abs(energy - expected) / abs(expected), _JA_ENERGY_TOLERANCE)
            details['loss_per_cycle_J_m3'] = area
        else:
            ms, a, c = (float(float32_value(properties[name])) for name in ('ja_ms', 'ja_a', 'ja_c'))
            error = max(abs(b - MU0 * (h + c * ms * _langevin(h / a))) for h, b in zip(H, B)) / scale
            checks.add_error('reversible_curve', error, _JA_REVERSIBLE_TOLERANCE)
            checks.add_error('reversible_area', abs(area) / (_JA_FIELD * scale), _JA_REVERSIBLE_TOLERANCE)
    return checks.result(**details)


TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_rl_circuit',
        label='Magnetic fields transient: coil pair switched on through a resistor',
        description=(f'magnetic_fields_transient on uniform 1 mm triangles: two {_RL_TURNS}-turn copper coil sides '
                     '(4 x 8 mm, 8 mm apart, +z / -z) in a 40 mm air box with insulation faces, thickness '
                     f"{_RL_THICKNESS:g} m, in the netlist '{_RL_NETLIST.replace(chr(10), '; ')}' (a DC step at t "
                     f'= 0), time_step {_RL_STEP:g} s: the R1 current of every step against the backward-Euler RL '
                     'recursion with L and R_coil of the same coils current-driven on the same mesh (tolerance '
                     f'{_RL_TOLERANCE:g}: the field is linear and the circuit Schur complement exact), KVL, and the '
                     'exponential V / R (1 - exp(-t / tau)) within 2 dt / tau.'),
        specs=lambda: {'reference': _rl_spec('current'), 'circuit': _rl_spec('circuit')}, check=_check_rl),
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
                     f'a)) and a vanishing loop area, tolerance {_JA_REVERSIBLE_TOLERANCE:g} (explicit Euler '
                     'sub-increments).'),
        specs=lambda: {'hysteretic': _ja_spec(_JA_HYSTERETIC), 'reversible': _ja_spec(_JA_REVERSIBLE)},
        check=_check_ja),
)
