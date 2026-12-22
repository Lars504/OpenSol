"""Self-tests of electric_currents_transient (PotentialTransientFEMPhysics): two lossy layers in series switched onto
a voltage (Maxwell-Wagner interface charging) on planar triangles, directly (constant step and a PULSE waveform with
ideal edges: landing steps) and through an external series resistor, against the backward-Euler / BDF2 recursion of
the lumped two-layer network on the run's own step times (exact: the potential is linear per layer, so the element
solution is the lumped one) and against the closed-form relaxation (tau = eps0 (eps1 d2 + eps2 d1) / (sigma1 d2 +
sigma2 d1)) with the first- and second-order convergence of the two schemes; an insulating capacitor charged by a
current terminal (dV/dt = I / C, exact in both schemes) on quadratic triangles (BDF2, a probe; also on the gpu
backend) and on Kuhn tetrahedra (backward Euler: its numerical dissipation in closed form); the same plates with a
permittivity that changes during the run (isolated: the charge stays; held: the current V dC/dt); a dispersive
dielectric (Debye relaxation, a Debye and a Lorentz pole, Drude carriers) charged by a current against its lumped
network stepped by the same scheme (exact: uniform field), on linear and quadratic triangles and on Kuhn tetrahedra with
adaptive BDF2;
a lossy capacitor behind an R-L divider of an external circuit started from the coupled DC operating point (initial
'stationary': flat at the divider values); a ferroelectric capacitor (electric Jiles-Atherton hysteresis, component-wise
and vector model) driven by a sine voltage against the scalar model replayed on the run's own steps (exact: uniform
field), its loop (remanence, coercive field) and energy balance (the vector model at the point level:
selftests_ferroelectric); a lossy capacitor charged through a diode (a nonlinear external circuit) against
core.circuit_transient.simulate_transient with the plates as a lumped C || G on the same steps; the capacitor and the
diode-charged plates also as halves under a symmetry plane (the unfolded results). Specs built fresh; registered by
definition_transient."""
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
_TOTALS = ('joule_loss', 'dielectric_loss', 'electric_energy', 'kinetic_energy',
           'numerical_dissipation', 'hysteresis_energy')   # scalars read back as derived values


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
    'triangles_backward_euler_half': (TRIANGLE_MESH, (0.5e-3,), 1e-6, 'backward_euler', 'linear', 'cpu'),
}
# runs drawn as the y < W / 2 half with a symmetry feature on y_lo (the section and the current are the whole device's:
# the terminal and the ground reach the plane, so the drive and every result are the unfolded ones)
_CAP_HALF_RUNS = frozenset({'triangles_backward_euler_half'})
_CAP_THICKNESS = 0.5                              # m out of plane (triangles)
_CAP_CELL = 0.25e-3                               # m (triangles and Kuhn cubes)


def _cap_spec(run):
    kind, section, current, scheme, order, backend = _CAP_RUNS[run]
    half = run in _CAP_HALF_RUNS
    size = (_CAP_LENGTH, section[0] * (0.5 if half else 1.0), *section[1:])
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CAP_CELL, mesher='builtin')
            if kind == TETRAHEDRON_MESH
            else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL))
    geometry, features = [], [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'current', 'current': current}),
                              FeatureSpec('ground', 'ground', ['x_hi'])]
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo'], {}))
    if kind == TRIANGLE_MESH:
        geometry.append(GeometrySpec('middle', 'point', {'x': 0.5 * _CAP_LENGTH, 'y': 0.5 * size[1]}))
        features.append(FeatureSpec('middle', 'probe', ['middle'], {'component': 'V'}))
    return _spec(f'Transient currents: capacitor charged by a current ({run})', size, features, mesh,
                 [MaterialSpec('insulator', properties={'eps_dc': _CAP_EPS}, selection=['all'])], geometry,
                 {'time_step': _CAP_STEP, 'time_scheme': scheme, 'discretization': order, 'thickness': _CAP_THICKNESS},
                 _CAP_DURATION, backend)


def _check_cap(results_by_name):
    """V(t) = I t / C, C = eps0 eps A / d (A: width x thickness, or the y-z section), exact in both schemes (a linear
    ramp, backward-Euler start); the terminal's displacement current = I and conduction current 0; electric_energy C
    V^2 / 2; the probe midway V / 2; backward Euler's numerical_dissipation I^2 / C (sum dt_n t_n - T^2 / 2) (the
    input sum_n V_n I dt_n minus the stored energy; no joule loss). A half run (_CAP_HALF_RUNS) is checked against the
    whole capacitor: its current drive, terminal currents, energy and numerical dissipation are the unfolded ones."""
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


# ---- currents_transient_dispersion ----
_DISP_LENGTH = 1e-3                                 # m between the terminal (x_lo) and the ground (x_hi)
_DISP_MATERIAL = {'sigma_dc': 1e-5, 'eps_dc': 10.0, 'relaxation_delta_eps': 3.0, 'relaxation_tau': 5e-6,
                  'drude_tau': 3e-6, 'debye_poles': [[2.0, 2e-5]], 'lorentz_poles': [[1.5, 2e5, 5e4]]}
_DISP_STEP, _DISP_DURATION = 1e-6, 4e-5             # s
_DISP_PULSE = (7.3e-6, 1.53e-5)                     # s: delay and width of the ideal-edged current PULSE
_DISP_RUNS = {   # run -> (mesh kind, cross-section (y[, z]) [m], current [A], scheme, discretization, adaptive, pulse)
    'triangles_backward_euler': (TRIANGLE_MESH, (0.5e-3,), 1e-6, 'backward_euler', 'linear', False, False),
    'triangles_bdf2_pulse': (TRIANGLE_MESH, (0.5e-3,), 1e-6, 'bdf2', 'quadratic', False, True),
    'tetrahedra_bdf2_adaptive': (TETRAHEDRON_MESH, (0.5e-3, 0.5e-3), 1e-9, 'bdf2', 'linear', True, False),
}


def _disp_waveform(pulse):
    return f'PULSE(0 1 {_DISP_PULSE[0]:.17g} 0 0 {_DISP_PULSE[1]:.17g} 1)' if pulse else ''


def _disp_spec(run):
    kind, section, current, scheme, order, adaptive, pulse = _DISP_RUNS[run]
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CAP_CELL, mesher='builtin')
            if kind == TETRAHEDRON_MESH
            else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL))
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'current', 'current': current,
                                                            'waveform': _disp_waveform(pulse)}),
                FeatureSpec('ground', 'ground', ['x_hi'])]
    return _spec(f'Transient currents: dispersive dielectric charged by a current ({run})', (_DISP_LENGTH, *section),
                 features, mesh, [MaterialSpec('dispersive', properties=dict(_DISP_MATERIAL), selection=['all'])], [],
                 {'time_step': _DISP_STEP, 'time_scheme': scheme, 'discretization': order,
                  'thickness': _CAP_THICKNESS, 'adaptive_time_step': adaptive}, _DISP_DURATION)


def _disp_lumped(times, currents, scheme, area, corners):
    """Per time (v, conduction current, (joule, dielectric, stored, kinetic)) of the lumped network of the slab
    (C_inf = eps0 eps_inf A / d beside a Debye branch per relaxation / pole (C_k = eps0 delta_k A / d, tau_k q_k' + q_k
    = v, current C_k q_k'), a Lorentz branch (q'' + gamma q' + omega_0^2 q = omega_0^2 v, current C_l q') and the Drude
    carriers (tau u' + u = v, current G u)) driven by the currents, from rest: the 6 x 6 linear system M x' = A x + b
    of x = (v, q_relaxation, q_debye, q_lorentz, r = q_lorentz', u) stepped as the solver does (core.time_stepping
    bdf_coefficients on the actual step lengths; BDF2 from two steps after a restart point: t0 and the corners), so
    independent of the solver's per-pole elimination. Float32 values of the MaterialGrid arrays (the pole tables are
    float64)."""
    import numpy as np   # lazy: selftests import no numerics at module level
    from ...core.time_stepping import bdf_coefficients
    m = _DISP_MATERIAL
    geometry = area / _DISP_LENGTH
    delta_relaxation, tau_relaxation = float32_value(m['relaxation_delta_eps']), float32_value(m['relaxation_tau'])
    (delta_debye, tau_debye), = m['debye_poles']
    (delta_lorentz, omega, gamma), = m['lorentz_poles']
    tau_drude = float32_value(m['drude_tau'])
    eps_inf = float32_value(m['eps_dc']) - delta_relaxation - delta_debye - delta_lorentz
    c_inf, c_relaxation, c_debye, c_lorentz = (EPS0 * value * geometry for value in
                                               (eps_inf, delta_relaxation, delta_debye, delta_lorentz))
    conductance = float32_value(m['sigma_dc']) * geometry
    square = omega * omega
    mass = np.diag([0.0, tau_relaxation, tau_debye, 1.0, 1.0, tau_drude])
    mass[0, :4] = (c_inf, c_relaxation, c_debye, c_lorentz)
    coupling = np.zeros((6, 6))
    coupling[0, 5] = -conductance
    coupling[1, :2] = (1.0, -1.0)
    coupling[2, [0, 2]] = (1.0, -1.0)
    coupling[3, 4] = 1.0
    coupling[4, [0, 3, 4]] = (square, -square, -gamma)
    coupling[5, [0, 5]] = (1.0, -1.0)
    states = [np.zeros(6)]
    outputs = [(0.0, 0.0, (0.0, 0.0, 0.0, 0.0))]
    since_restart = 0
    for n in range(1, len(times)):
        dt = times[n] - times[n - 1]
        previous = times[n - 1] - times[n - 2] if since_restart >= 2 else None
        c0, weight, weight_previous = bdf_coefficients(dt, previous, scheme)
        history = weight * states[-1] + (weight_previous * states[-2] if weight_previous else 0.0)
        load = mass @ history / dt
        load[0] += currents[n]
        x = np.linalg.solve(c0 / dt * mass - coupling, load)
        states.append(x)
        v, q_relaxation, q_debye, q_lorentz, rate, u = (float(value) for value in x)
        dielectric = (c_relaxation * (v - q_relaxation) ** 2 / tau_relaxation
                      + c_debye * (v - q_debye) ** 2 / tau_debye + gamma * c_lorentz * rate ** 2 / square)
        stored = 0.5 * (c_inf * v * v + c_relaxation * q_relaxation ** 2 + c_debye * q_debye ** 2
                        + c_lorentz * (q_lorentz ** 2 + rate ** 2 / square))
        outputs.append((v, conductance * u, (conductance * u * u, dielectric, stored, 0.5 * tau_drude * conductance
                                             * u * u)))
        landed = any(abs(times[n] - corner) <= 1e-12 * _DISP_DURATION for corner in corners)
        since_restart = 0 if landed else since_restart + 1
    return outputs


def _check_disp(results_by_name):
    """Per run the terminal voltage, conduction (Drude) and displacement current series against _disp_lumped on the
    run's own times (exact), the ground current = -I, joule_loss, dielectric_loss, electric_energy, kinetic_energy at
    the end and numerical_dissipation (input - dissipated - stored, accumulated as the solver does: step-end powers x
    dt; of the input energy); the pulse run lands on both edges."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        kind, section, current, scheme, _, _, pulse = _DISP_RUNS[run]
        area = section[0] * (_CAP_THICKNESS if kind == TRIANGLE_MESH else section[1])
        times, table = _table(results, 'drive')
        corners = ()
        if pulse:
            from ...core.circuit_sources import parse_source   # lazy: selftests import no numerics at module level
            source = parse_source(_disp_waveform(pulse).split(), 'pulse')
            drive = [current * source.at(time) for time in times]
            corners = (_DISP_PULSE[0], sum(_DISP_PULSE))
            landed = all(min(abs(time - corner) for time in times) <= 1e-12 * _DISP_DURATION for corner in corners)
            checks.add(f'{run}_lands_on_edges', landed, value=list(corners))
        else:
            drive = [0.0] + [current] * (len(times) - 1)
        lumped = _disp_lumped(times, drive, scheme, area, corners)
        voltages = [v for v, _, _ in lumped]
        scale = max(abs(v) for v in voltages)
        checks.add_error(f'{run}_voltage', max(abs(a - b) for a, b in zip(table['voltage'], voltages)) / scale,
                         _EXACT, steps=len(times) - 1, final_voltage=voltages[-1])
        checks.add_error(f'{run}_conduction_current', max(abs(a - b) for a, (_, b, _) in
                                                          zip(table['conduction_current'], lumped)) / current, _EXACT)
        checks.add_error(f'{run}_displacement_current',
                         max(abs(a - (i - b)) for a, i, (_, b, _) in zip(table['displacement_current'][1:], drive[1:],
                                                                         lumped[1:])) / current, _EXACT)
        _, ground = _table(results, 'ground')
        checks.add_error(f'{run}_current_balance', max(abs(a + b) for a, b in zip(table['current'], ground['current']))
                         / current, _EXACT)
        joule, dielectric, stored, kinetic = lumped[-1][2]
        for name, expected in (('joule_loss', joule), ('dielectric_loss', dielectric), ('electric_energy', stored),
                               ('kinetic_energy', kinetic)):
            checks.add_relative(f'{run}_{name}', _derived(results, name), expected, _EXACT)
        supplied = dissipated = 0.0
        for n in range(1, len(times)):
            dt = times[n] - times[n - 1]
            supplied += dt * voltages[n] * drive[n]
            dissipated += dt * (lumped[n][2][0] + lumped[n][2][1])
        numerical = supplied - dissipated - (stored + kinetic)
        checks.add_error(f'{run}_numerical_dissipation', abs(_derived(results, 'numerical_dissipation') - numerical)
                         / supplied, _EXACT, expected=numerical, input_energy=supplied)
    return checks.result()


# ---- currents_transient_diode_circuit ----
# A lossy parallel-plate capacitor (the field device) charged through a resistor and a diode by a voltage PULSE in the
# external circuit: the diode conducts on the pulse, blocks after it (the plates hold their charge, leaking through
# sigma). Every PULSE corner lies on the time_step grid, so the field run (one sub-step per study step) and the
# standalone circuit (fixed steps of max_step from t = 0) step on the same times.
_DIODE_SIZE = (1e-3, 1e-3)                  # m: plate gap (x), plate height (y); thickness 1 m out of plane
_DIODE_THICKNESS = 1.0
_DIODE_MATERIAL = {'sigma_dc': 1e-4, 'eps_dc': 100.0}   # C = eps0 eps A / d ~ 0.885 nF, leak 1 / G = 10 kOhm
_DIODE_STEP, _DIODE_STEPS = 1e-7, 24        # s, steps (the pulse: corners at 2, 3, 13, 14 steps)
_DIODE_VOLTAGE = 5.0                        # V, pulse level
_DIODE_PULSE = f'PULSE(0 {_DIODE_VOLTAGE:g} 2e-7 1e-7 1e-7 1e-6 1e-5)'
_DIODE_CIRCUIT = ('.model dmod D(IS=1e-14 N=1)\n'
                  f'V1 in 0 {_DIODE_PULSE}\n'
                  'R1 in a 1k\n'
                  'D1 a t dmod\n')
# both engines run the same Newton (core.circuit_mna, reltol 1e-3) on the same equations: the field device's port law
# V = Z I + V0 is the lumped C || G up to the field solve's round-off, so only a converged-iteration decision taken
# differently (an extra Newton step: ~ the quadratic remainder) separates them
_DIODE_TOLERANCE = 1e-5                     # of the pulse level / the peak current
_DIODE_TIMES = 1e-9                         # x time_step: the two time grids
_DIODE_HALF = 'half'                        # run: the plates' lower half under a y_lo symmetry feature


def _diode_parts():
    """(C [F], G [S]) of the plates from the float32 material values."""
    area = _DIODE_SIZE[1] * _DIODE_THICKNESS
    return (EPS0 * float32_value(_DIODE_MATERIAL['eps_dc']) * area / _DIODE_SIZE[0],
            float32_value(_DIODE_MATERIAL['sigma_dc']) * area / _DIODE_SIZE[0])


def _diode_spec(half=False):
    """The plates (terminal x_lo driven by the circuit as X1 t 0 drive, ground x_hi) on linear planar triangles,
    backward Euler, fixed steps, from rest; half: their lower half (height / 2) with a symmetry feature on y_lo, which
    the terminal and the ground reach (the circuit port carries the whole terminal's current)."""
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'circuit'}),
                FeatureSpec('ground', 'ground', ['x_hi']),
                FeatureSpec('circuit', 'external_circuit', [], {'netlist': _DIODE_CIRCUIT + 'X1 t 0 drive'})]
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo'], {}))
    return _spec('Transient currents: lossy capacitor charged through a diode (external circuit'
                 + (', half: y_lo symmetry)' if half else ')'),
                 (_DIODE_SIZE[0], _DIODE_SIZE[1] * (0.5 if half else 1.0)), features, MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL),
                 [MaterialSpec('dielectric', properties=dict(_DIODE_MATERIAL), selection=['all'])], [],
                 {'time_step': _DIODE_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                  'thickness': _DIODE_THICKNESS, 'adaptive_time_step': False}, _DIODE_STEPS * _DIODE_STEP)


def _check_diode(results_by_name):
    """The field run's circuit series (times, V(t), V(a)), its terminal voltage and current series against
    core.circuit_transient.simulate_transient of the same netlist with the plates as C1 || R2 (C, 1 / G of
    _diode_parts), backward Euler, fixed steps of time_step, from rest; the diode both conducts (forward voltage >
    0.5 V on the pulse) and blocks (reverse at the end) in that reference. The half run (_DIODE_HALF, checks prefixed
    half_) against the same reference: its port and terminal results are the whole plates'."""
    from ...core.circuit_transient import simulate_transient   # lazy: selftests import no numerics at module level
    capacitance, conductance = _diode_parts()
    lumped = simulate_transient(_DIODE_CIRCUIT + f'C1 t 0 {capacitance:.17g}\nR2 t 0 {1.0 / conductance:.17g}\n',
                                _DIODE_STEPS * _DIODE_STEP, scheme='backward_euler', max_step=_DIODE_STEP,
                                adaptive=False, label='diode reference')
    reference_times = [float(time) for time in lumped.times[1:]]
    node_t = [float(value) for value in lumped.node_voltages['t'][1:]]
    node_a = [float(value) for value in lumped.node_voltages['a'][1:]]
    diode = [float(value) for value in lumped['I(D1.anode)'][1:]]
    checks = SubChecks()
    forward = max(a - t for a, t in zip(node_a, node_t))
    checks.add_bound('reference_diode_conducts', forward, 0.5, at_least=True)
    checks.add_bound('reference_diode_blocks', node_a[-1] - node_t[-1], 0.0)
    scale = max(abs(value) for value in diode)
    for run, prefix in (('run', ''), (_DIODE_HALF, 'half_')):
        results = results_by_name[run]
        circuit = results.result(_PHYSICS, 'circuit')
        times = [float(time) for time in circuit['times']]
        _, table = _table(results, 'drive')
        terminal_voltage, terminal_current = table['voltage'][1:], table['current'][1:]
        lengths = {len(reference_times), len(times), len(terminal_voltage)}
        checks.add(prefix + 'steps', lengths == {_DIODE_STEPS}, value=sorted(lengths), expected=_DIODE_STEPS)
        if lengths != {_DIODE_STEPS}:
            continue
        checks.add_error(prefix + 'times', max(abs(a - b) for a, b in zip(times, reference_times)) / _DIODE_STEP,
                         _DIODE_TIMES)
        for name, measured, expected in (('capacitor_voltage', circuit['voltage_t'], node_t),
                                         ('anode_voltage', circuit['voltage_a'], node_a),
                                         ('terminal_voltage', terminal_voltage, node_t)):
            checks.add_error(prefix + name, max(abs(float(a) - b) for a, b in zip(measured, expected))
                             / _DIODE_VOLTAGE, _DIODE_TOLERANCE)
        checks.add_error(prefix + 'terminal_current', max(abs(a - b) for a, b in zip(terminal_current, diode)) / scale,
                         _DIODE_TOLERANCE, peak_current=scale)
    return checks.result(capacitance=capacitance, conductance=conductance, peak_voltage=max(node_t),
                         final_voltage=node_t[-1], forward_voltage=forward)


# ---- currents_transient_dc_start_circuit ----
# initial 'stationary' with an external circuit: V1 - R1 - L1 - node t - (the field's lossy plates || C2) - ground. The
# coupled operating point (L1 shorted, C2 and the plates' capacitance open) is the divider V(t) = V R / (R1 + R), I =
# V / (R1 + R), R = 1 / G of the plates (uniform field: exact on linear triangles); started there, the linear network
# stays there (no first-step spike). V1 is a PULSE whose first edge lies far beyond the run: its value is 5 V over the
# run but its DC value 0, so the start must take the sources' t0 values (a DC-value start would begin at 0 V).
_DC_VOLTAGE = 5.0                                  # V, V1 over the run
_DC_RESISTOR, _DC_RESISTOR_TEXT = 1e3, '1k'        # Ohm, R1
_DC_CIRCUIT = (f'V1 in 0 PULSE({_DC_VOLTAGE:g} 0 1 0 0 1 2)\n'
               f'R1 in a {_DC_RESISTOR_TEXT}\n'
               'L1 a t 1m\n'
               'C2 t 0 1n\n'
               'X1 t 0 drive')
_DC_STEP, _DC_STEPS = 1e-7, 4                     # s, time_step steps (tau of R1 || R with C + C2 ~ 1.7 us)
_DC_TOLERANCE = 1e-9                               # of the DC values: float64 solves of a network in equilibrium


def _dc_start_spec():
    """The diode case's plates (terminal x_lo driven by the circuit as X1 t 0 drive, ground x_hi) on linear planar
    triangles, adaptive BDF2, initial 'stationary'."""
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'circuit'}),
                FeatureSpec('ground', 'ground', ['x_hi']),
                FeatureSpec('circuit', 'external_circuit', [], {'netlist': _DC_CIRCUIT})]
    return _spec('Transient currents: DC start of a lossy capacitor behind an R-L divider (external circuit)',
                 _DIODE_SIZE, features, MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL),
                 [MaterialSpec('dielectric', properties=dict(_DIODE_MATERIAL), selection=['all'])], [],
                 {'time_step': _DC_STEP, 'time_scheme': 'bdf2', 'discretization': 'linear',
                  'thickness': _DIODE_THICKNESS, 'adaptive_time_step': True, 'initial': 'stationary'},
                 _DC_STEPS * _DC_STEP)


def _check_dc_start(results_by_name):
    """Every terminal row (the initial state at t = 0 and each accepted sub-step) at the divider: voltage V R / (R1 +
    R), current and conduction current V / (R1 + R), displacement current 0; the ground current -I; the circuit's
    committed steps: V(t), V(in) = 5 V, I(L1) = I, I(C2) = 0; joule_loss V(t)^2 G at the end; the run reaches the
    duration."""
    results = results_by_name['run']
    _, conductance = _diode_parts()
    resistance = 1.0 / conductance
    voltage = _DC_VOLTAGE * resistance / (_DC_RESISTOR + resistance)
    current = _DC_VOLTAGE / (_DC_RESISTOR + resistance)
    checks = SubChecks()
    times, table = _table(results, 'drive')
    _, ground = _table(results, 'ground')
    checks.add('initial_row', len(times) >= 2 and times[0] == 0.0, value=times[:2], expected=0.0)
    if len(times) < 2:
        return checks.result()
    checks.add_error('duration', abs(times[-1] - _DC_STEPS * _DC_STEP) / _DC_STEP, 1e-9, steps=len(times) - 1)

    def spread(values, expected, scale):
        return max(abs(float(value) - expected) for value in values) / scale

    checks.add_error('terminal_voltage', spread(table['voltage'], voltage, voltage), _DC_TOLERANCE, expected=voltage)
    for key in ('current', 'conduction_current'):
        checks.add_error(f'terminal_{key}', spread(table[key], current, current), _DC_TOLERANCE, expected=current)
    checks.add_error('terminal_displacement_current', spread(table['displacement_current'], 0.0, current),
                     _DC_TOLERANCE)
    checks.add_error('ground_current', spread(ground['current'], -current, current), _DC_TOLERANCE)
    circuit = results.result(_PHYSICS, 'circuit')
    checks.add('circuit_steps', len(circuit['times']) == len(times) - 1, value=len(circuit['times']),
               expected=len(times) - 1)
    for name, values, expected, scale in (('circuit_node_voltage', circuit['voltage_t'], voltage, voltage),
                                          ('circuit_source_voltage', circuit['voltage_in'], _DC_VOLTAGE, _DC_VOLTAGE),
                                          ('inductor_current', circuit['current_L1'], current, current),
                                          ('capacitor_current', circuit['current_C2'], 0.0, current)):
        checks.add_error(name, spread(values, expected, scale), _DC_TOLERANCE)
    checks.add_relative('joule_loss', _derived(results, 'joule_loss'), voltage * voltage * conductance, _DC_TOLERANCE)
    return checks.result(voltage=voltage, current=current, resistance=resistance)


# ---- currents_transient_ferroelectric ----
_FERRO_LENGTH = 1e-3                                # m between the terminal (x_lo) and the ground (x_hi)
_FERRO_MATERIAL = {'eps_dc': 50.0, 'ferro_ps': 0.3, 'ferro_a': 1e6, 'ferro_k': 1e6, 'ferro_c': 0.1,
                   'ferro_alpha': 1e5}               # insulator (sigma_dc 0): eps_dc the background permittivity
_FERRO_NAMES = ('ferro_ps', 'ferro_a', 'ferro_k', 'ferro_c', 'ferro_alpha')   # = fields_transient.FERRO_PARAMETERS
_FERRO_VOLTAGE, _FERRO_FREQUENCY = 3e3, 1e3         # V amplitude (3 MV/m = 3 ferro_k), Hz
_FERRO_STEPS, _FERRO_PERIODS = 40, 1.25             # steps per period, duration in periods (virgin curve + one loop)
_FERRO_EXACT = 1e-7                                 # the FEM run equals the replay up to the Newton tolerance (1e-12)
_FERRO_RUNS = {   # run -> (mesh kind, cross-section (y[, z]) [m], scheme, discretization, probes, ferroelectric_model)
    'triangles_backward_euler': (TRIANGLE_MESH, (0.5e-3,), 'backward_euler', 'linear', True, 'component'),
    'triangles_backward_euler_vector': (TRIANGLE_MESH, (0.5e-3,), 'backward_euler', 'linear', False, 'vector'),
    'triangles_bdf2_quadratic': (TRIANGLE_MESH, (0.5e-3,), 'bdf2', 'quadratic', True, 'component'),
    'tetrahedra_backward_euler': (TETRAHEDRON_MESH, (0.5e-3, 0.5e-3), 'backward_euler', 'linear', False, 'component'),
}


def _ferro_waveform():
    return f'SIN(0 1 {_FERRO_FREQUENCY:.17g})'


def _ferro_spec(run):
    kind, section, scheme, order, probes, model = _FERRO_RUNS[run]
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CAP_CELL, mesher='builtin')
            if kind == TETRAHEDRON_MESH
            else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL))
    geometry = []
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': _FERRO_VOLTAGE,
                                                            'waveform': _ferro_waveform()}),
                FeatureSpec('ground', 'ground', ['x_hi'])]
    if probes:
        geometry.append(GeometrySpec('middle', 'point', {'x': 0.5 * _FERRO_LENGTH, 'y': 0.5 * section[0]}))
        features += [FeatureSpec('probe_P', 'probe', ['middle'], {'component': 'P_x'}),
                     FeatureSpec('probe_E', 'probe', ['middle'], {'component': 'E_x'})]
    return _spec(f'Transient currents: ferroelectric capacitor driven by a sine voltage ({run})',
                 (_FERRO_LENGTH, *section), features, mesh,
                 [MaterialSpec('ferroelectric', properties=dict(_FERRO_MATERIAL), selection=['all'])], geometry,
                 {'time_step': 1.0 / (_FERRO_FREQUENCY * _FERRO_STEPS), 'time_scheme': scheme, 'discretization': order,
                  'thickness': _CAP_THICKNESS, 'nonlinear_tolerance': 1e-12, 'ferroelectric_model': model},
                 _FERRO_PERIODS / _FERRO_FREQUENCY)


def _ferro_replay(times, scheme, area):
    """Per time (E, P, terminal current, cumulative polarisation work) of the uniform slab: the scalar electric
    Jiles-Atherton model (ferroelectric.ElectricJilesAtherton, one point, float32 material values) stepped from the
    virgin state through E_n = V(t_n) / L on the run's own times (the same evaluation as the solver's: exact), the
    current area x the scheme rate of D = eps0 eps_dc E + P (backward Euler, BDF2 from the third step:
    core.time_stepping.bdf_coefficients), the work volume x trapezoid (E_n-1 + E_n) / 2 (P_n - P_n-1)."""
    import numpy as np   # lazy: selftests import no numerics at module level
    from ...core.circuit_sources import parse_source
    from ...core.time_stepping import bdf_coefficients
    from .ferroelectric import ElectricJilesAtherton
    model = ElectricJilesAtherton(*([float32_value(_FERRO_MATERIAL[name])] for name in _FERRO_NAMES), components=2)
    source = parse_source(_ferro_waveform().split(), 'sine')
    permittivity = EPS0 * float32_value(_FERRO_MATERIAL['eps_dc'])
    volume = area * _FERRO_LENGTH
    state = model.virgin()
    rows = [(0.0, 0.0, 0.0, 0.0)]
    flux = [0.0]   # D per time
    for n in range(1, len(times)):
        field = _FERRO_VOLTAGE * source.at(times[n]) / _FERRO_LENGTH
        _, _, trial = model.evaluate(state, np.array([[field, 0.0]]))
        polarisation = float(trial.P[0, 0])
        flux.append(permittivity * field + polarisation)
        dt = times[n] - times[n - 1]
        previous = times[n - 1] - times[n - 2] if scheme == 'bdf2' and n >= 3 else None
        c0, weight, weight_previous = bdf_coefficients(dt, previous, scheme)
        history = weight * flux[-2] + (weight_previous * flux[-3] if weight_previous else 0.0)
        old_field, old_polarisation = rows[-1][0], rows[-1][1]
        work = rows[-1][3] + volume * 0.5 * (old_field + field) * (polarisation - old_polarisation)
        rows.append((field, polarisation, area * (c0 * flux[-1] - history) / dt, work))
        state = trial
    return rows


def _probe_series(results, feature):
    data = results.result(_PHYSICS, feature)
    return [float(time) for time in data['t']], [float(value) for value in data['values']]


def _crossings(fields, polarisations):
    """(remanence, coercive field) of the first descending branch after the largest field: P where E falls through
    0, -E where P falls through 0 (a magnitude; linear interpolation between the samples); None where not crossed."""
    start = max(range(len(fields)), key=lambda index: fields[index])
    remanence = coercive = None
    for index in range(start, len(fields) - 1):
        (e1, e2), (p1, p2) = fields[index:index + 2], polarisations[index:index + 2]
        if remanence is None and e1 > 0.0 >= e2:
            remanence = p1 + (p2 - p1) * e1 / (e1 - e2)
        if coercive is None and p1 > 0.0 >= p2:
            coercive = -(e1 + (e2 - e1) * p1 / (p1 - p2))
    return remanence, coercive


def _check_ferro(results_by_name):
    """Per run against _ferro_replay on the run's own times (exact: the field is uniform, so every material point
    carries the scalar model): the terminal current series (of its largest value), hysteresis_energy and
    numerical_dissipation at the end (input sum dt V I - stored eps0 eps_dc E^2 / 2 x volume - the work; of the
    input), the current balance, electric_energy; with probes the P_x / E_x samples (float32, of ferro_ps / the field
    amplitude) and the remanence / coercive field of the descending branch against the replay's (relative 1e-5); the
    loop itself: 0 < remanence < ferro_ps, 0 < coercive field < the amplitude, hysteresis_energy > 0; backward Euler
    numerical_dissipation >= 0."""
    checks = SubChecks()
    ps = float32_value(_FERRO_MATERIAL['ferro_ps'])
    amplitude = _FERRO_VOLTAGE / _FERRO_LENGTH
    for run, results in results_by_name.items():
        kind, section, scheme, _, probes, _ = _FERRO_RUNS[run]
        area = section[0] * (_CAP_THICKNESS if kind == TRIANGLE_MESH else section[1])
        times, table = _table(results, 'drive')
        replay = _ferro_replay(times, scheme, area)
        scale = max(abs(row[2]) for row in replay)
        checks.add_error(f'{run}_current', max(abs(a - row[2]) for a, row in zip(table['current'], replay)) / scale,
                         _FERRO_EXACT, steps=len(times) - 1)
        _, ground = _table(results, 'ground')
        checks.add_error(f'{run}_current_balance', max(abs(a + b) for a, b in zip(table['current'], ground['current']))
                         / scale, _FERRO_EXACT)
        work = replay[-1][3]
        checks.add_relative(f'{run}_hysteresis_energy', _derived(results, 'hysteresis_energy'), work, _FERRO_EXACT)
        checks.add(f'{run}_hysteresis_energy_positive', work > 0.0, value=work)
        volume = area * _FERRO_LENGTH
        stored = 0.5 * EPS0 * float32_value(_FERRO_MATERIAL['eps_dc']) * replay[-1][0] ** 2 * volume
        checks.add_relative(f'{run}_electric_energy', _derived(results, 'electric_energy'), stored, _FERRO_EXACT)
        supplied = sum((times[n] - times[n - 1]) * table['voltage'][n] * replay[n][2] for n in range(1, len(times)))
        numerical = supplied - stored - work
        measured = _derived(results, 'numerical_dissipation')
        checks.add_error(f'{run}_numerical_dissipation', abs(measured - numerical) / abs(supplied), _FERRO_EXACT,
                         expected=numerical, input_energy=supplied)
        if scheme == 'backward_euler':
            checks.add(f'{run}_numerical_dissipation_nonnegative', measured >= -_FERRO_EXACT * abs(supplied),
                       value=measured)
        if not probes:
            continue
        step = times[1] - times[0]
        series = {}
        for feature, column, reference in (('probe_P', 1, ps), ('probe_E', 0, amplitude)):
            sample_times, values = _probe_series(results, feature)
            matched = [(value, replay[index][column]) for time, value in zip(sample_times, values)
                       for index in [min(range(len(times)), key=lambda n: abs(times[n] - time))]
                       if abs(times[index] - time) <= 1e-6 * step]
            checks.add_error(f'{run}_{feature}', max(abs(a - b) for a, b in matched) / reference, _PROBE_EXACT,
                             samples=len(matched))
            series[feature] = [value for value, _ in matched]
        measured_loop = _crossings(series['probe_E'], series['probe_P'])
        replay_loop = _crossings([row[0] for row in replay], [row[1] for row in replay])
        for name, value, expected, bound in (('remanence', measured_loop[0], replay_loop[0], ps),
                                             ('coercive_field', measured_loop[1], replay_loop[1], amplitude)):
            ok = value is not None and expected is not None
            checks.add(f'{run}_{name}_in_range', ok and 0.0 < value < bound, value=value, bounds=[0.0, bound])
            if ok:
                checks.add_relative(f'{run}_{name}', value, expected, 1e-5)
    return checks.result(amplitude=amplitude)


# ---- currents_transient_changing_permittivity ----
# the charging capacitor's plates with eps_dc rewritten during the run (an expression of t, read at each step's start)
_EPS_CHARGE_STEPS, _EPS_JUMP_STEPS, _EPS_STEPS = 3.5, 6.5, 10   # x _CAP_STEP: current pulse, the doubling, the run
_EPS_SIZE = (_CAP_LENGTH, 0.5e-3)                 # m
# opposed run: +-V across two layers, the left eps_dc x (1 + change, below time_tolerance) at the study step that starts
# one sub-step after a waveform corner; the interface, at 0 V before, jumps to V change / (2 + change)
_EPS_OPPOSED = (500.0, 5e-4, 2.95, 5)             # V, change, corner (x _CAP_STEP), steps of the run
_EPS_RAMP_STEPS = 8                               # held run: eps_dc = _CAP_EPS (1 + t / (8 steps)), run of 8 steps


def _eps_capacitance():
    return EPS0 * float32_value(_CAP_EPS) * _EPS_SIZE[1] * _CAP_THICKNESS / _CAP_LENGTH


def _eps_specs():
    """isolated: a current pulse charges the plates to 1 V, then the electrode is open and eps_dc doubles (adaptive
    BDF2, quadratic triangles); held: 1 V across a linearly rising eps_dc (fixed BDF2, linear triangles), |J_disp|
    probed; opposed: a small change beside a restart (adaptive BDF2, linear triangles)."""
    charge, jump = _EPS_CHARGE_STEPS * _CAP_STEP, _EPS_JUMP_STEPS * _CAP_STEP
    runs = {
        'isolated': ({'drive': 'current', 'current': _eps_capacitance() / charge,
                      'waveform': f'PULSE(1 0 {charge:.17g} 0 0 1 2)'},
                     f'where(t < {jump:.17g}, {_CAP_EPS:g}, {2.0 * _CAP_EPS:g})', 'quadratic', True, _EPS_STEPS),
        'held': ({'drive': 'voltage', 'voltage': 1.0}, f'{_CAP_EPS:g}*(1 + t/{_EPS_RAMP_STEPS * _CAP_STEP:.17g})',
                 'linear', False, _EPS_RAMP_STEPS)}
    specs = {run: _spec(f'Transient currents: capacitor with a changing permittivity ({run})', _EPS_SIZE,
                        [FeatureSpec('drive', 'terminal', ['x_lo'], drive), FeatureSpec('ground', 'ground', ['x_hi']),
                         FeatureSpec('density', 'probe', ['middle'], {'component': 'J_disp_abs'})],
                        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL),
                        [MaterialSpec('insulator', properties={'eps_dc': eps}, selection=['all'])],
                        [GeometrySpec('middle', 'point', {'x': 0.5 * _CAP_LENGTH, 'y': 0.5 * _EPS_SIZE[1]})],
                        {'time_step': _CAP_STEP, 'time_scheme': 'bdf2', 'discretization': order,
                         'thickness': _CAP_THICKNESS, 'adaptive_time_step': adaptive}, steps * _CAP_STEP)
             for run, (drive, eps, order, adaptive, steps) in runs.items()}
    voltage, change, corner, steps = _EPS_OPPOSED
    waveform = f'PWL(0 1 {corner * _CAP_STEP:.17g} 1 1 2)'   # a corner to land on; 1 V / V per s after it
    middle = 0.5 * _CAP_LENGTH
    specs['opposed'] = _spec(
        'Transient currents: capacitor with a changing permittivity (opposed)', _EPS_SIZE,
        [FeatureSpec(name, 'terminal', [side], {'drive': 'voltage', 'voltage': level, 'waveform': waveform})
         for name, side, level in (('plus', 'x_lo', voltage), ('minus', 'x_hi', -voltage))]
        + [FeatureSpec('interface', 'probe', ['middle'], {'component': 'V'})],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CAP_CELL),
        [MaterialSpec('left_material', selection=['left'], properties={
             'eps_dc': f'where(t < {(math.ceil(corner) - 0.5) * _CAP_STEP:.17g}, {_CAP_EPS:g}, '
                       f'{_CAP_EPS * (1.0 + change):.17g})'}),
         MaterialSpec('right_material', selection=['right'], properties={'eps_dc': _CAP_EPS})],
        [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': _EPS_SIZE[1]})
         for name, x0, x1 in (('left', 0.0, middle), ('right', middle, _CAP_LENGTH))]
        + [GeometrySpec('middle', 'point', {'x': middle, 'y': 0.5 * _EPS_SIZE[1]})],
        {'time_step': _CAP_STEP, 'time_scheme': 'bdf2', 'discretization': 'linear', 'thickness': _CAP_THICKNESS,
         'adaptive_time_step': True}, steps * _CAP_STEP)
    return specs


def _check_eps(results_by_name):
    """isolated: Q = I t_pulse kept: 1 V before the doubling, 0.5 V after it, energy Q V / 2; held: every step after the
    first draws V (C_n+1 - C_n) / dt = V C_0 / (8 steps) as displacement current, the terminal's and the probe's;
    opposed: the run ends, the interface at V (C_left - C_right) / (C_left + C_right)."""
    capacitance = _eps_capacitance()
    checks = SubChecks()
    times, table = _table(results_by_name['isolated'], 'drive')
    charged = [value for time, value in zip(times, table['voltage'])
               if (_EPS_CHARGE_STEPS + 0.1) * _CAP_STEP < time < (_EPS_JUMP_STEPS + 0.4) * _CAP_STEP]
    checks.add('isolated_charged_steps', len(charged) >= 1, value=len(charged))
    checks.add_error('isolated_voltage_before', max((abs(value - 1.0) for value in charged), default=math.inf), _EXACT)
    checks.add_relative('isolated_voltage_after', table['voltage'][-1], 0.5, _EXACT)
    checks.add_relative('isolated_electric_energy', _derived(results_by_name['isolated'], 'electric_energy'),
                        0.25 * capacitance, _EXACT)
    _, table = _table(results_by_name['held'], 'drive')
    expected = capacitance / (_EPS_RAMP_STEPS * _CAP_STEP)
    checks.add('held_steps', len(table['current']) == _EPS_RAMP_STEPS + 1, value=len(table['current']))
    checks.add_error('held_displacement_current', max(abs(value - expected) for value in
                                                      table['displacement_current'][2:]) / expected, _EXACT)
    density = expected / (_EPS_SIZE[1] * _CAP_THICKNESS)
    checks.add_relative('held_displacement_density', last_value(results_by_name['held'], _PHYSICS, 'density'), density,
                        _PROBE_EXACT)
    voltage, change, corner, steps = _EPS_OPPOSED
    left, right = float32_value(_CAP_EPS * (1.0 + change)), float32_value(_CAP_EPS)
    level = 1.0 + (steps - corner) * _CAP_STEP / (1.0 - corner * _CAP_STEP)   # the waveform at the end
    checks.add_relative('opposed_interface', last_value(results_by_name['opposed'], _PHYSICS, 'interface'),
                        voltage * level * (left - right) / (left + right), _PROBE_EXACT)
    return checks.result(capacitance=capacitance, expected_current=expected)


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
            'nvmath-python, skipped without a GPU), linear Kuhn tetrahedra with backward Euler and linear triangles '
            'with backward Euler drawn as the lower half under a y_lo symmetry feature (the current and every result '
            'those of the whole capacitor: the unfolded terminal and totals). The terminal '
            'voltage ramp I t / C (C = eps0 eps A / d; exact in both schemes: a linear ramp), its displacement current '
            '= I and conduction current 0, electric_energy C V^2 / 2, the probe V / 2, and on tetrahedra the backward '
            'Euler runs the numerical_dissipation I^2 / C (sum dt_n t_n - T^2 / 2); tolerance '
            f'{_EXACT:g} (the float32 probe {_PROBE_EXACT:g}).'),
        specs=lambda: {run: _cap_spec(run) for run in _CAP_RUNS}, check=_check_cap, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='currents_transient_changing_permittivity',
        label='Electric currents in time: capacitor whose permittivity changes',
        description=(
            f'electric_currents_transient on planar triangles: a {_CAP_LENGTH * 1e3:g} mm insulator with eps_dc an '
            'expression of t between a terminal (x_lo) and a ground (x_hi). Run isolated (adaptive BDF2, quadratic '
            f'elements): a current pulse of {_EPS_CHARGE_STEPS:g} time_step charges it to 1 V, then no current flows '
            f'and eps_dc doubles from {_CAP_EPS:g} to {2.0 * _CAP_EPS:g}: the charge stays, so V falls to 0.5 V and '
            'electric_energy = Q V / 2. Run held (fixed BDF2, linear elements): 1 V held while eps_dc rises linearly '
            f'from {_CAP_EPS:g} at a rate that doubles it in {_EPS_RAMP_STEPS} steps: the displacement current V dC/dt '
            'of the terminal at every step after the first, and the |J_disp| probe = that current / area. Run opposed '
            f'(adaptive BDF2): two equal layers between +-{_EPS_OPPOSED[0]:g} V, the left eps_dc x '
            f'{1.0 + _EPS_OPPOSED[1]:g} one sub-step after a waveform corner: the interface moves from 0 V to V (C_l - '
            'C_r) / (C_l + C_r) without the steps shrinking below min_step. Tolerance '
            f'{_EXACT:g} (uniform field: exact; the float32 probe {_PROBE_EXACT:g}).'),
        specs=_eps_specs, check=_check_eps),
    SelfTestCase(
        name='currents_transient_dispersion',
        label='Electric currents in time: dispersive dielectric (Debye, Lorentz, Drude) charged by a current',
        description=(
            f'electric_currents_transient: a {_DISP_LENGTH * 1e3:g} mm slab of one dispersive material '
            f'{_DISP_MATERIAL} (eps_dc the static permittivity: eps_inf = eps_dc - 3 - 2 - 1.5; drude_tau moves the '
            'conduction into a Drude carrier ODE) between a current-driven terminal (x_lo) and a ground (x_hi), '
            f'from rest, time step {_DISP_STEP:g} s for {_DISP_DURATION:g} s: linear planar triangles (thickness '
            f'{_CAP_THICKNESS:g} m) with backward Euler and a constant current, quadratic triangles with BDF2 and the '
            f'current x PULSE(0 1 {_DISP_PULSE[0]:g} 0 0 {_DISP_PULSE[1]:g} 1) (ideal edges: landing steps and '
            'restarts), linear Kuhn tetrahedra with adaptive BDF2. Every run against the lumped network (C_inf, a '
            'Debye branch per relaxation / pole, the Lorentz branch, the Drude R-L branch) solved as one 6 x 6 linear '
            "system per step by the same scheme on the run's own step times (exact: the field is uniform, so every "
            'pole state is linear in x): the terminal voltage, conduction (Drude) and displacement current series, '
            'the ground current, joule_loss, dielectric_loss, electric_energy (field + polarisation), '
            f'kinetic_energy and numerical_dissipation; tolerance {_EXACT:g}.'),
        specs=lambda: {run: _disp_spec(run) for run in _DISP_RUNS}, check=_check_disp),
    SelfTestCase(
        name='currents_transient_diode_circuit',
        label='Electric currents in time: lossy capacitor charged through a diode (nonlinear external circuit)',
        description=(
            f'electric_currents_transient on linear planar triangles (thickness {_DIODE_THICKNESS:g} m): plates '
            f'{_DIODE_SIZE[0] * 1e3:g} mm apart, {_DIODE_SIZE[1] * 1e3:g} mm high, of {_DIODE_MATERIAL} (C = eps0 '
            'eps A / d ~ 0.885 nF, G = sigma A / d = 1e-4 S), the x_lo terminal driven by an external_circuit '
            f'{_DIODE_CIRCUIT!r} + X1 t 0 drive (x_hi grounded): the diode conducts on the pulse and blocks after it. '
            f'Backward Euler, fixed time_step {_DIODE_STEP:g} s, {_DIODE_STEPS} steps from rest (every PULSE corner on '
            'the step grid: one sub-step per step). Reference: core.circuit_transient.simulate_transient of the same '
            'netlist with the plates as C1 t 0 C || R2 t 0 1 / G (float32 material values), backward Euler, '
            'adaptive False, max_step = time_step, from rest (it must show the diode forward above 0.5 V and '
            'reverse at the end). The circuit result\'s step times (within 1e-9 time_step), its V(t) and V(a) '
            'series and the terminal voltage series (of the pulse level) and the terminal current series against '
            f'the reference diode current (of its peak), each within {_DIODE_TOLERANCE:g} (both engines run the '
            f'same Newton of core.circuit_mna). Run {_DIODE_HALF}: the plates\' lower half with a symmetry feature on '
            'y_lo, which the terminal and the ground reach: the circuit port carries the unfolded terminal\'s '
            'current, so every check above holds against the same reference.'),
        specs=lambda: {'run': _diode_spec(), _DIODE_HALF: _diode_spec(half=True)}, check=_check_diode),
    SelfTestCase(
        name='currents_transient_dc_start_circuit',
        label='Electric currents in time: DC start of a lossy capacitor in an external R-L-C circuit',
        description=(
            "electric_currents_transient with initial 'stationary' beside an external_circuit, on linear planar "
            f'triangles (thickness {_DIODE_THICKNESS:g} m): the diode case\'s plates ({_DIODE_MATERIAL}, G = sigma A / '
            f'd = 1e-4 S) as X1 t 0 drive in {_DC_CIRCUIT!r} (x_hi grounded): V1 holds {_DC_VOLTAGE:g} V over the run '
            'while its DC value is 0 (its first edge at 1 s), so the coupled operating point must take the sources\' '
            f't0 values. Adaptive BDF2, time_step {_DC_STEP:g} s for {_DC_STEPS} steps. The DC divider (L1 shorted, '
            'C2 and the plates\' capacitance open): V(t) = V R / (R1 + R), I = V / (R1 + R), R = 1 / G (float32 '
            'material values); started there, the network stays there. Every terminal row (initial state and each '
            'sub-step): voltage, current and conduction current at the divider, displacement current 0; the ground '
            'current -I; the circuit series V(t), V(in), I(L1) = I, I(C2) = 0; joule_loss = V(t)^2 G; each within '
            f'{_DC_TOLERANCE:g} of its scale; the run reaches the duration.'),
        specs=lambda: {'run': _dc_start_spec()}, check=_check_dc_start),
    SelfTestCase(
        name='currents_transient_ferroelectric',
        label='Electric currents in time: ferroelectric capacitor hysteresis loop (electric Jiles-Atherton)',
        description=(
            f'electric_currents_transient: a {_FERRO_LENGTH * 1e3:g} mm insulating slab of one ferroelectric material '
            f'{_FERRO_MATERIAL} between a voltage terminal (x_lo) driven by {_FERRO_VOLTAGE:g} V x '
            f'{_ferro_waveform()} and a ground (x_hi), from rest (unpoled), {_FERRO_STEPS} steps per period for '
            f'{_FERRO_PERIODS:g} periods (the virgin curve and one loop), nonlinear_tolerance 1e-12: linear planar '
            f'triangles (thickness {_CAP_THICKNESS:g} m) with backward Euler and P_x / E_x probes, the same with '
            "ferroelectric_model 'vector' (no probes; along one axis it is the scalar model), quadratic triangles "
            'with BDF2 and the probes, linear Kuhn tetrahedra with backward Euler. Every run against the scalar '
            'electric Jiles-Atherton model replayed on E_n = V(t_n) / L at the run\'s own times (exact: the field is '
            'uniform, so every material point carries the same model; tolerance '
            f'{_FERRO_EXACT:g}): the terminal current (area x the scheme rate of eps0 eps_dc E + P), the ground '
            'current, electric_energy, hysteresis_energy (the trapezoid polarisation work) and numerical_dissipation '
            '(input - stored - hysteresis work; >= 0 for backward Euler); with probes the P_x and E_x samples '
            f'({_PROBE_EXACT:g}, float32) and the remanent polarisation and coercive field of the descending branch '
            'against the replay\'s (1e-5) and inside (0, ferro_ps) / (0, amplitude).'),
        specs=lambda: {run: _ferro_spec(run) for run in _FERRO_RUNS}, check=_check_ferro, heavy=True),
)
