"""Self-tests of electric_currents_transient (PotentialTransientFEMPhysics): two lossy layers in series switched onto
a voltage (Maxwell-Wagner interface charging) on planar triangles, directly (constant step and a PULSE waveform with
ideal edges: landing steps) and through an external series resistor, against the backward-Euler / BDF2 recursion of
the lumped two-layer network on the run's own step times (exact: the potential is linear per layer, so the element
solution is the lumped one) and against the closed-form relaxation (tau = eps0 (eps1 d2 + eps2 d1) / (sigma1 d2 +
sigma2 d1)) with the first- and second-order convergence of the two schemes; an insulating capacitor charged by a
current terminal (dV/dt = I / C, exact in both schemes) on quadratic triangles (BDF2, a probe; also on the gpu
backend) and on Kuhn tetrahedra (backward Euler: its numerical dissipation in closed form). Specs built fresh;
registered by definition_transient."""
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'   # = definition_transient.CURRENTS_TRANSIENT_TYPE_NAME
_PHYSICS = 'currents'
_EXACT = 1e-8          # the element solution equals the lumped recursion: float64 solves and sums only
_PROBE_EXACT = 1e-6    # float32 probe samples
_TOTALS = ('joule_loss', 'electric_energy', 'numerical_dissipation')   # scalars read back as derived values


def _spec(title, size, features, mesh, materials, geometry, settings, duration, backend='cpu'):
    """Time-dependent one-physics model (Automatic 'linear': host SuperLU on cpu, cuDSS on gpu with nvmath-python);
    size (x, y) or (x, y, z); each _TOTALS scalar a derived value of the same name."""
    domain = DomainSpec(size_x=size[0], size_y=size[1]) if len(size) == 2 else DomainSpec(
        size_x=size[0], size_y=size[1], size_z=size[2])
    return ModelSpec(
        title=title, domain=domain, geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, CURRENTS_TRANSIENT_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend=backend),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=[DerivedValueSpec(name, f'{_PHYSICS}_{name}', operation='expression') for name in _TOTALS])


def _derived(results, name):
    return float(results.summary()['derived'][name])


def _table(results, feature):
    """(times, {column: list}) of a terminal / ground series table."""
    result = results.result(_PHYSICS, feature)
    columns = list(result['columns'])
    rows = result['rows']
    values = {name: [float(row[index]) for row in rows] for index, name in enumerate(columns)}
    return values['time'], values


# ---- currents_transient_maxwell_wagner ----
_MW_LAYERS = {'left': (1e-3, 1e-4, 2.0), 'right': (1e-3, 1e-5, 8.0)}   # thickness d [m], sigma_dc [S/m], eps_dc
_MW_WIDTH, _MW_THICKNESS = 0.5e-3, 0.5             # m across (y), m out of plane
_MW_ELEMENT = 0.25e-3                              # m (V linear per layer: exact on any size)
_MW_VOLTAGE = 1.0                                  # V
_MW_RESISTOR, _MW_RESISTOR_TEXT = 1e5, '100k'      # Ohm, series resistor of the circuit run
_MW_STEPS = {'coarse': 20, 'fine': 40}             # steps per tau of the convergence runs (duration tau)
_MW_PULSE_STEPS = 20
_MW_PULSE = (0.33, 0.52)                           # x tau: delay and width of the ideal-edged PULSE
_MW_BE_CLOSED = 5e-2                               # backward Euler (fine) vs the closed form, of the swing
_MW_BDF2_CLOSED = 5e-3                             # BDF2 (fine) vs the closed form, of the swing
_MW_RATIOS = {'backward_euler': (1.6, 2.4), 'bdf2': (2.8, 5.6)}   # coarse / fine error at t = tau


def _mw_parts():
    """Whole-slab (G1, G2, C1, C2) of the two layers [S, F] from the float32 material values."""
    area = _MW_WIDTH * _MW_THICKNESS
    (d1, s1, e1), (d2, s2, e2) = _MW_LAYERS['left'], _MW_LAYERS['right']
    return (float32_value(s1) * area / d1, float32_value(s2) * area / d2,
            EPS0 * float32_value(e1) * area / d1, EPS0 * float32_value(e2) * area / d2)


def _mw_tau():
    g1, g2, c1, c2 = _mw_parts()
    return (c1 + c2) / (g1 + g2)


def _mw_pulse_text():
    tau = _mw_tau()
    delay, width = (fraction * tau for fraction in _MW_PULSE)
    return f'PULSE(0 1 {delay:.17g} 0 0 {width:.17g} 1)'


def _mw_spec(run, scheme, steps, drive='voltage', waveform=''):
    """The layers [0, d1] and [d1, d1 + d2] between a terminal on x_lo and a ground on x_hi, a probe on the interface;
    linear triangles, from rest, duration tau."""
    (d1, _, _), (d2, _, _) = _MW_LAYERS['left'], _MW_LAYERS['right']
    tau = _mw_tau()
    boxes = {'left': (0.0, d1), 'right': (d1, d1 + d2)}
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': _MW_WIDTH})
                for name, (x0, x1) in boxes.items()]
    geometry.append(GeometrySpec('interface_point', 'point', {'x': d1, 'y': 0.5 * _MW_WIDTH}))
    terminal = ({'drive': 'voltage', 'voltage': _MW_VOLTAGE, 'waveform': waveform} if drive == 'voltage'
                else {'drive': 'circuit'})
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], terminal), FeatureSpec('ground', 'ground', ['x_hi']),
                FeatureSpec('interface', 'probe', ['interface_point'], {'component': 'V'})]
    if drive == 'circuit':
        features.append(FeatureSpec('circuit', 'external_circuit', [], {
            'netlist': f'V1 in 0 DC {_MW_VOLTAGE:g}\nR1 in t {_MW_RESISTOR_TEXT}\nX1 t 0 drive'}))
    duration = (1.5 if waveform else 1.0) * tau
    return _spec(f'Transient currents: Maxwell-Wagner two-layer slab ({run})', (d1 + d2, _MW_WIDTH), features,
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_MW_ELEMENT),
                 [MaterialSpec(f'{name}_material', properties={'sigma_dc': sigma, 'eps_dc': eps}, selection=[name])
                  for name, (_, sigma, eps) in _MW_LAYERS.items()], geometry,
                 {'time_step': tau / steps, 'time_scheme': scheme, 'discretization': 'linear',
                  'thickness': _MW_THICKNESS}, duration)


def _mw_runs() -> dict:
    """run -> (scheme, steps per tau, drive, waveform text)."""
    runs = {f'{scheme}_{level}': (scheme, steps, 'voltage', '') for scheme in _MW_RATIOS
            for level, steps in _MW_STEPS.items()}
    runs['pulse'] = ('backward_euler', _MW_PULSE_STEPS, 'voltage', _mw_pulse_text())
    runs['circuit'] = ('backward_euler', _MW_PULSE_STEPS, 'circuit', '')
    return runs


def _lumped(times, levels, scheme, circuit=None):
    """Terminal voltage v, interface potential u and terminal current I per time of the lumped two-layer network
    (G1 || C1 then G2 || C2 to ground), from rest, stepped as the solver does: backward Euler, BDF2 from the third
    step on (core.time_stepping.bdf_coefficients on the actual step lengths); v = levels[n] (voltage drive) or, with
    circuit = (R, Vs), the terminal of a source Vs behind R (I = (Vs - v) / R)."""
    from ...core.time_stepping import bdf_coefficients   # lazy: selftests import no numerics at module level
    g1, g2, c1, c2 = _mw_parts()
    points, currents = [(0.0, 0.0)], [0.0]
    for n in range(1, len(times)):
        dt = times[n] - times[n - 1]
        previous = times[n - 1] - times[n - 2] if scheme == 'bdf2' and n >= 3 else None
        c0, weight, weight_previous = bdf_coefficients(dt, previous, scheme)
        history = [weight * value for value in points[-1]]
        if weight_previous:
            history = [h + weight_previous * value for h, value in zip(history, points[-2])]
        h_v, h_u = history
        a = g1 + c1 * c0 / dt
        b = g1 + g2 + (c1 + c2) * c0 / dt
        f2 = ((c1 + c2) * h_u - c1 * h_v) / dt
        if circuit is None:
            v = levels[n]
            u = (f2 + a * v) / b
        else:
            resistance, source = circuit
            f1 = source / resistance + c1 * (h_v - h_u) / dt
            det = (a + 1.0 / resistance) * b - a * a
            v = (f1 * b + a * f2) / det
            u = ((a + 1.0 / resistance) * f2 + a * f1) / det
        currents.append(g1 * (v - u) + c1 * ((c0 * v - h_v) - (c0 * u - h_u)) / dt)
        points.append((v, u))
    return [v for v, _ in points], [u for _, u in points], currents


def _closed_current(time):
    """Terminal current of the ideal voltage step V0 at t = 0 for t > 0: I = G1 (V0 - u) - C1 du/dt with u = u_inf +
    (u0 - u_inf) exp(-t / tau), u0 = V0 C1 / (C1 + C2) (capacitive divider), u_inf = V0 G1 / (G1 + G2)."""
    g1, g2, c1, c2 = _mw_parts()
    tau = (c1 + c2) / (g1 + g2)
    start, final = _MW_VOLTAGE * c1 / (c1 + c2), _MW_VOLTAGE * g1 / (g1 + g2)
    decay = math.exp(-time / tau)
    interface = final + (start - final) * decay
    return g1 * (_MW_VOLTAGE - interface) + c1 * (start - final) / tau * decay


def _check_mw_run(checks, run, results, scheme, waveform, circuit):
    """Terminal voltage and current series against _lumped on the run's times (exact), the ground current, the probe's
    interface potential, joule_loss and electric_energy at the end; returns (times, currents)."""
    times, table = _table(results, 'drive')
    if waveform:
        from ...core.circuit_sources import parse_source   # lazy: selftests import no numerics at module level
        source = parse_source(waveform.split(), 'pulse')
        levels = [_MW_VOLTAGE * source.at(time) for time in times]
        tau = _mw_tau()
        corners = [fraction * tau for fraction in (_MW_PULSE[0], sum(_MW_PULSE))]
        landed = all(min(abs(time - corner) for time in times) <= 1e-12 * tau for corner in corners)
        checks.add(f'{run}_lands_on_edges', landed, value=corners)
    else:
        levels = [0.0] + [_MW_VOLTAGE] * (len(times) - 1)
    voltages, interfaces, currents = _lumped(times, levels, scheme,
                                             (_MW_RESISTOR, _MW_VOLTAGE) if circuit else None)
    scale = max(abs(current) for current in currents)
    checks.add_error(f'{run}_current', max(abs(a - b) for a, b in zip(table['current'], currents)) / scale, _EXACT,
                     steps=len(times) - 1)
    checks.add_error(f'{run}_voltage', max(abs(a - b) for a, b in zip(table['voltage'], voltages)) / _MW_VOLTAGE,
                     _EXACT)
    _, ground = _table(results, 'ground')
    checks.add_error(f'{run}_current_balance', max(abs(a + b) for a, b in zip(table['current'], ground['current']))
                     / scale, _EXACT)
    checks.add_error(f'{run}_interface_probe', abs(last_value(results, _PHYSICS, 'interface') - interfaces[-1])
                     / _MW_VOLTAGE, _PROBE_EXACT)
    g1, g2, c1, c2 = _mw_parts()
    v, u = voltages[-1], interfaces[-1]
    checks.add_relative(f'{run}_joule_loss', _derived(results, 'joule_loss'), g1 * (v - u) ** 2 + g2 * u ** 2, _EXACT)
    checks.add_relative(f'{run}_electric_energy', _derived(results, 'electric_energy'),
                        0.5 * (c1 * (v - u) ** 2 + c2 * u ** 2), _EXACT)
    if circuit:
        circuit_result = results.result(_PHYSICS, 'circuit')
        resistor = float(circuit_result['current_R1'][-1])
        checks.add_error(f'{run}_resistor_current', abs(resistor - table['current'][-1]) / scale, _EXACT)
    return times, table['current']


def _check_mw(results_by_name):
    """Every run exact against _lumped; the constant-step runs at t = tau against _closed_current (error of the swing
    I(0+) - I_inf), backward Euler and BDF2 within _MW_BE_CLOSED / _MW_BDF2_CLOSED on the fine steps and their
    coarse / fine error ratios within _MW_RATIOS (first and second order)."""
    g1, g2, c1, c2 = _mw_parts()
    swing = abs(_closed_current(0.0) - _MW_VOLTAGE * g1 * g2 / (g1 + g2))
    checks = SubChecks()
    closed = {}
    for run, (scheme, _, drive, waveform) in _mw_runs().items():
        results = results_by_name[run]
        times, currents = _check_mw_run(checks, run, results, scheme, waveform, drive == 'circuit')
        if run.endswith(tuple(_MW_STEPS)):
            closed[run] = abs(currents[-1] - _closed_current(times[-1])) / swing
    for scheme, (low, high) in _MW_RATIOS.items():
        coarse, fine = closed[f'{scheme}_coarse'], closed[f'{scheme}_fine']
        checks.add_error(f'{scheme}_closed_form', fine, _MW_BE_CLOSED if scheme == 'backward_euler'
                         else _MW_BDF2_CLOSED, coarse=coarse)
        ratio = coarse / fine if fine > 0.0 else math.inf
        checks.add(f'{scheme}_convergence_ratio', low <= ratio <= high, value=ratio, bounds=[low, high])
    return checks.result(tau=_mw_tau(), closed_form_errors=closed)


# ---- currents_transient_charging_capacitor ----
_CAP_LENGTH, _CAP_EPS = 1e-3, 4.0                 # m between the plates (x), relative permittivity (sigma_dc 0)
_CAP_STEP, _CAP_DURATION = 1e-6, 1e-5             # s
_CAP_RUNS = {   # run -> (mesh kind, cross-section (y[, z]) [m], current [A], scheme, discretization, backend)
    'triangles_bdf2': (TRIANGLE_MESH, (0.5e-3,), 1e-6, 'bdf2', 'quadratic', 'cpu'),
    'triangles_bdf2_gpu': (TRIANGLE_MESH, (0.5e-3,), 1e-6, 'bdf2', 'quadratic', 'gpu'),
    'tetrahedra_backward_euler': (TETRAHEDRON_MESH, (0.5e-3, 0.5e-3), 1e-9, 'backward_euler', 'linear', 'cpu'),
}
_CAP_THICKNESS = 0.5                              # m out of plane (triangles)
_CAP_CELL = 0.25e-3                               # m (triangles and Kuhn cubes)


def _cap_spec(run):
    kind, section, current, scheme, order, backend = _CAP_RUNS[run]
    size = (_CAP_LENGTH, *section)
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CAP_CELL, mesher='builtin')
            if kind == TETRAHEDRON_MESH
            else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL))
    geometry, features = [], [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'current', 'current': current}),
                              FeatureSpec('ground', 'ground', ['x_hi'])]
    if kind == TRIANGLE_MESH:
        geometry.append(GeometrySpec('middle', 'point', {'x': 0.5 * _CAP_LENGTH, 'y': 0.5 * section[0]}))
        features.append(FeatureSpec('middle', 'probe', ['middle'], {'component': 'V'}))
    return _spec(f'Transient currents: capacitor charged by a current ({run})', size, features, mesh,
                 [MaterialSpec('insulator', properties={'eps_dc': _CAP_EPS}, selection=['all'])], geometry,
                 {'time_step': _CAP_STEP, 'time_scheme': scheme, 'discretization': order, 'thickness': _CAP_THICKNESS},
                 _CAP_DURATION, backend)


def _check_cap(results_by_name):
    """V(t) = I t / C, C = eps0 eps A / d (A: width x thickness, or the y-z section), exact in both schemes (a linear
    ramp, backward-Euler start); the terminal's displacement current = I and conduction current 0; electric_energy C
    V^2 / 2; the probe midway V / 2; backward Euler's numerical_dissipation I^2 / C (sum dt_n t_n - T^2 / 2) (the
    input sum_n V_n I dt_n minus the stored energy; no joule loss)."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        kind, section, current, scheme, _, _ = _CAP_RUNS[run]
        area = section[0] * (_CAP_THICKNESS if kind == TRIANGLE_MESH else section[1])
        capacitance = EPS0 * float32_value(_CAP_EPS) * area / _CAP_LENGTH
        times, table = _table(results, 'drive')
        expected = [current * time / capacitance for time in times]
        final = expected[-1]
        checks.add_error(f'{run}_voltage_ramp', max(abs(a - b) for a, b in zip(table['voltage'], expected)) / final,
                         _EXACT, steps=len(times) - 1, final_voltage=final)
        checks.add_error(f'{run}_displacement_current',
                         max(abs(value - current) for value in table['displacement_current'][1:]) / current, _EXACT)
        checks.add_error(f'{run}_conduction_current',
                         max(abs(value) for value in table['conduction_current']) / current, _EXACT)
        checks.add_relative(f'{run}_electric_energy', _derived(results, 'electric_energy'),
                            0.5 * capacitance * final ** 2, _EXACT)
        if kind == TRIANGLE_MESH:
            checks.add_error(f'{run}_probe_midway', abs(last_value(results, _PHYSICS, 'middle') - 0.5 * final) / final,
                             _PROBE_EXACT)
        if scheme == 'backward_euler':
            stepped = sum((b - a) * b for a, b in zip(times, times[1:]))
            checks.add_relative(f'{run}_numerical_dissipation', _derived(results, 'numerical_dissipation'),
                                current ** 2 / capacitance * (stepped - 0.5 * times[-1] ** 2), _EXACT)
    return checks.result()


CURRENTS_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_maxwell_wagner',
        label='Electric currents in time: Maxwell-Wagner charging of two lossy layers',
        description=(
            'electric_currents_transient on linear planar triangles of '
            f'{_MW_ELEMENT * 1e3:g} mm (thickness {_MW_THICKNESS:g} m): two layers (d [m], sigma_dc [S/m], eps_dc) '
            f"{_MW_LAYERS['left']} and {_MW_LAYERS['right']} between a terminal (x_lo) and a ground (x_hi), from "
            f'rest. Runs backward_euler / bdf2 x {_MW_STEPS} steps per tau (a {_MW_VOLTAGE:g} V step, duration tau = '
            'eps0 (eps1 d2 + eps2 d1) / (sigma1 d2 + sigma2 d1)), pulse (backward Euler, the voltage x '
            f'PULSE(0 1 {_MW_PULSE[0]:g} tau 0 0 {_MW_PULSE[1]:g} tau 1) with ideal edges: the steps land on both '
            f'edges) and circuit (backward Euler, the terminal behind a {_MW_RESISTOR_TEXT} Ohm resistor from a '
            f'{_MW_VOLTAGE:g} V DC source in an external_circuit). Every run: the terminal voltage and current series, '
            'the ground current, the interface probe, joule_loss and electric_energy against the lumped two-layer '
            'network stepped by the same scheme on the run\'s own step times (exact: V is linear per layer; tolerance '
            f'{_EXACT:g}, the float32 probe {_PROBE_EXACT:g}), the circuit run also the resistor current. Constant '
            'steps: the current at t = tau against the closed-form relaxation (error of the current swing: backward '
            f'Euler <= {_MW_BE_CLOSED:g}, BDF2 <= {_MW_BDF2_CLOSED:g} on the fine steps) and the coarse / fine error '
            f"ratio (backward Euler {_MW_RATIOS['backward_euler']}, BDF2 {_MW_RATIOS['bdf2']}: first and second "
            'order).'),
        specs=lambda: {run: _mw_spec(run, scheme, steps, drive, waveform)
                       for run, (scheme, steps, drive, waveform) in _mw_runs().items()},
        check=_check_mw),
    SelfTestCase(
        name='currents_transient_charging_capacitor',
        label='Electric currents in time: insulating capacitor charged by a current',
        description=(
            f'electric_currents_transient: a {_CAP_LENGTH * 1e3:g} mm insulator (sigma_dc 0, eps_dc {_CAP_EPS:g}) '
            'between a current-driven terminal (x_lo, a floating equipotential) and a ground (x_hi), from rest, '
            f'time step {_CAP_STEP:g} s for {_CAP_DURATION:g} s: quadratic planar triangles (thickness '
            f'{_CAP_THICKNESS:g} m) with BDF2 and a probe midway (also on the gpu backend: Automatic cuDSS with '
            'nvmath-python, skipped without a GPU) and linear Kuhn tetrahedra with backward Euler. The terminal '
            'voltage ramp I t / C (C = eps0 eps A / d; exact in both schemes: a linear ramp), its displacement current '
            '= I and conduction current 0, electric_energy C V^2 / 2, the probe V / 2, and on tetrahedra the backward '
            'Euler numerical_dissipation I^2 / C (sum dt_n t_n - T^2 / 2); tolerance '
            f'{_EXACT:g} (the float32 probe {_PROBE_EXACT:g}).'),
        specs=lambda: {run: _cap_spec(run) for run in _CAP_RUNS}, check=_check_cap, backends=('cpu', 'gpu')),
)
