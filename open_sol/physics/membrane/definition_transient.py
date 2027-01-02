"""Time domain of the membrane in the model layer (runtime: transient.py, solver_common's time_dependent hooks): the
settings (time_integration, time_step, rho_infinity, initial_state, absorbing_reflection, fitted_frequency), the
time_function Param of the loads, the MembraneDynamics of create, the initial_values / energy_monitor / time_domain_port features, validation
and the memory / run-time estimate additions. Light at import (transient.py is numpy only)."""
from ...core import time_estimate as te
from ...core.constants import FACES
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, solver_item
from ...core.model_check import reported_elsewhere
from ...model.definition_helpers import (cudss_external, evaluates_to, on_triangles, resolved_back_end,
                                         selected_material_data, uses_time)
from ...model.expressions import Expression, evaluate_scalar
from ...model.geometry import expand_entities
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, refusal_issue
from ...solvers.device_matrices import device_matrix_bytes
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .materials import BENDING_ARRAY, BENDING_LOSS_ARRAY, LOSS_ARRAY, SHEET_MODULUS_ARRAY, STRETCHING_LOSS_ARRAY
from .transient import (DEFAULT_ABSORBING_REFLECTION, ENERGY_QUANTITIES, ENVELOPES, INITIAL_STATES,
                        PLATE_PORT_CONSEQUENCE, SERIES_INITIAL_ROWS, TIME_INTEGRATIONS, Envelope, MembraneDynamics,
                        TimeDomainPort)

INITIAL_VALUES_FEATURE = 'initial_values'
ENERGY_MONITOR_FEATURE = 'energy_monitor'
TIME_PORT_FEATURE = 'time_domain_port'
LOAD_FEATURES = ('pressure_load', 'line_force', 'line_force_line', 'point_force')   # carry phase and time_function
_STEP_VECTORS = 12          # free-dof float64 vectors of a step (u, v, a, f0, f1, kinematics, residual, products)
_STEP_PRODUCTS = 3          # CSR products per step (M, K, C) besides the back substitution
STRETCH_SOLVES_GUESS = 2.1   # solves per step of a stretching film (driven 1.2 to 2.8, free vibration to 3.9, by amplitude)
STRETCH_FORCES_GUESS = 1.2   # evaluations of its force per step (driven 1.0 to 1.8, free vibration to 2.9)
_FORCE_BYTES_PER_ELEMENT = 3500   # streamed by the products of one evaluation (0.35 us per element at 10 GB/s)
MIN_FITTED_STEPS = 10       # steps per period of the fitted frequency below which validation warns
STRETCHING_OPERATORS = 'operators of the stretched film (gradient, strain, in-plane matrix; float64 CSR)'
STRETCHING_FACTOR = 'in-plane factor of the stretched film (real, host)'
_CSR_COPIES = 5             # real K, C, M free blocks, the effective matrix and the mass factor's input (host CSR)

TRANSIENT_PARAMS = (
    Param('time_integration', 'choice', 'generalized_alpha', label='Time integration', choices=TIME_INTEGRATIONS,
          choice_labels=(('newmark', 'Newmark (average acceleration)'), ('generalized_alpha', 'Generalized-alpha')),
          help='time_dependent study only: M a + C v + K w = f(t) on the free dofs (the real pencil of the harmonic '
               'system), implicit and unconditionally stable; newmark = average acceleration (no numerical damping, '
               'energy conserving), generalized_alpha = Chung-Hulbert (second order, damps the highest frequencies '
               "by rho_infinity). One factorisation of the effective matrix per step size on the 'linear' role, one "
               'back substitution per step (cuDSS on the gpu backend: the state stays on the device). Damping C: '
               'rayleigh_alpha / rayleigh_beta materials and the absorbing rings; refused: loss_factor and bending_loss_factor (hysteretic), '
               'ports (use time_domain_port), periodic axes, axial_wavenumber, a load phase.',
          tip='Which implicit scheme steps the membrane in a time-dependent study.'),
    Param('time_step', 'float', 1e-7, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='time_dependent study only: the step (dt_limit; another physics with a smaller one sets the step). '
               'Resolve the shortest period of interest with ~ 20-40 steps. Without a fitted frequency every period '
               'comes out long by ~ (pi f dt)^2 / 3 (0.2 % at 40 steps); fitted_frequency, or by itself the carrier of a '
               'driven time_domain_port, removes that where it matters. A step that divides the port carrier period makes the port demodulation exact. Changing '
               'it refactorises.',
          tip='Time step of the membrane dynamics.'),
    Param('rho_infinity', 'float', 0.9, label='Spectral radius at infinity', unit='1', min=0.0, max=1.0,
          help='generalized_alpha rho_infinity: 1 = no numerical damping, 0 = the highest frequencies annihilated in '
               'one step. Well resolved frequencies are damped too, as dt^-3: at 0.9 a numerical quality factor of 1.8e6 '
               'at 40 steps per period, 2.2e5 at 20. With a fitted frequency the log and the time_domain_port give it '
               'there, and a warning says when it reaches 5 % of the weakest Rayleigh damping; newmark has none.',
          tip='Numerical damping of the highest frequencies (1 none, 0 strongest).'),
    Param('initial_state', 'choice', INITIAL_STATES[0], label='Initial state', choices=INITIAL_STATES,
          choice_labels=(('rest', 'At rest'), ('initial_values', 'Initial values'),
                         ('static_equilibrium', 'Static equilibrium of the start loads')),
          help='time_dependent study only. rest: w = 0, v = 0. initial_values: w0 and v0 from the initial_values '
               'features (0 elsewhere; held dofs stay 0). static_equilibrium: w0 = K^-1 f(t0) (a release from the '
               'loaded state, e.g. a pressure with time_function where(t > 0, 0, 1)), v0 from the features; with '
               'sheet_youngs_modulus or an electrode the stretched equilibrium at V(t0). The start '
               'acceleration solves M a0 = f(t0) - K w0 - C v0.',
          tip='How the membrane starts: at rest, from given displacement and velocity, or from its loaded '
              'equilibrium.'),
    Param('absorbing_reflection', 'float', DEFAULT_ABSORBING_REFLECTION, label='Absorbing reflection', unit='1',
          min=0.0, min_exclusive=True, max=1.0,
          help='time_dependent study: the pml_<face> rings become graded damping layers (mass-proportional rho_s '
               'sigma, sigma = sigma_max (d / w)^2, no stretch; outer side held) with sigma_max = 3 c ln(1 / R) / w for '
               'the fastest wave c of the ring (film speed, or the plate wave at pml_frequency when set): R is the '
               'normal-incidence round trip. Waves with omega below ~ sigma_max reflect off the layer instead: keep R '
               'modest (1e-2 .. 1e-4) and the ring a fair part of the longest wavelength (more pml_cells).',
          tip='Share of a wave that comes back from the absorbing border in a time-dependent run; smaller absorbs '
              'more but needs a thicker border.'),
    Param('fitted_frequency', 'float', None, label='Fitted frequency', unit='Hz', min=0.0, min_exclusive=True,
          optional=True,
          help='time_dependent study: the frequency at which the time scheme is made exact. Empty: the carrier of the '
               'driven time_domain_port features (several: the middle of the lowest and highest, with a warning when '
               'that leaves more than 1e-4 at one of them), without one nothing is fitted. A value here goes before the '
               'carriers. The scheme then runs with an inner step h (newmark: tan(pi f dt) / (pi f)) while time '
               'advances by time_step. Exact at f: the frequency of a resonance and, with newmark, the steady state '
               'driven at f with its damping (generalized_alpha: but for its own small damping), whatever the number of '
               'steps. Not exact: what is slow against the period (decay and rise times, detuning from f, the power in '
               'work_done / time) is off by sin(x) / x - 1, x = 2 pi f dt (-0.4 % at 40 steps per period, -1.6 % at '
               '20), and frequencies far from f, the third harmonic of a stretching film among them, keep an error of '
               'the order of the plain scheme. The energy balance closes as before.',
          tip='Frequency at which the time steps reproduce resonances exactly, so that fewer steps per period are '
              'enough.\n\nEmpty uses the carrier of a driven time-domain port.'),
)

TIME_FUNCTION_PARAM = Param(
    'time_function', 'float', 1.0, label='Time function', unit='1', time_dependent=True,
    help='time_dependent study: the load is its amplitude x this factor, a number or an expression of t (e.g. '
         'sin(2 * pi * 1e6 * t) * (1 - exp(-t / 1e-6)), or where(t < 1e-6, 1, 0)); evaluated once per step time for '
         'every load sharing it. Ignored by the frequency-domain studies.',
    tip='How the load changes in time in a time-dependent study; 1 keeps it constant.')


def membrane_dynamics(spec, physics_name, values):
    """MembraneDynamics of a membrane the time_dependent study solves, else None."""
    study = spec.study
    if study.type != TIME_DEPENDENT_STUDY or not study.solves(physics_name):
        return None
    reference = values.get('pml_frequency')
    return MembraneDynamics(float(values['time_step']), values['time_integration'], float(values['rho_infinity']),
                            values['initial_state'], float(values['absorbing_reflection']),
                            None if reference is None else float(reference),
                            None if values.get('fitted_frequency') is None else float(values['fitted_frequency']))


def steps_in_time(settings_values) -> bool:
    """A membrane steps in a time_dependent study (finite dt_limit = time_step)."""
    return True


def time_function(ctx, value):
    """None for the constant 1, else a callable of t [s] (a number: constant; an expression of t)."""
    if isinstance(value, (int, float)) and float(value) == 1.0:
        return None
    if uses_time(value):
        namespace = dict(ctx.parameters)

        def at(t):
            namespace['t'] = float(t)
            return evaluate_scalar(value, namespace)
        return at
    number = float(ctx.eval_scalar(value)) if isinstance(value, (str, Expression)) else float(value)
    return None if number == 1.0 else (lambda t: number)


def _point_value(parameters, value):
    """A number / None as it is; an x, y Expression the callable of (n, 2) points."""
    if not isinstance(value, Expression):
        return value

    def at_points(points):
        return value.evaluate({**parameters, 'x': points[:, 0], 'y': points[:, 1]})
    return at_points


# ---- features ----
def _apply_initial_values(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_initial_values(mask, _point_value(ctx.parameters, values['w']),
                              _point_value(ctx.parameters, values['w_velocity']))
    return None


def _apply_energy_monitor(ctx, solver, feature_spec, values, selection):
    return solver.add_energy_monitor(feature_spec.name, values['every'])


def _energy_result(session, solver, monitor, feature_spec, options):
    times, series = solver.energy_series()
    return {'kind': 'xy', 'x': times, 'x_label': 't', 'x_unit': 's', 'series': series,
            'series_units': {name: 'J' for name in series}, 'y_label': 'membrane energies'}


def _apply_time_port(ctx, solver, feature_spec, values, selection):
    faces = list(selection.outer_faces)
    if len(faces) != 1 or selection.objects:
        raise ValueError(f"{TIME_PORT_FEATURE} '{feature_spec.name}': one outer face of a triangle mesh")
    kind = values['envelope']
    function = time_function(ctx, values['envelope_expression']) if kind == 'expression' else None
    if kind == 'expression' and function is None:
        function = lambda t: 1.0   # noqa: E731 - the constant 1 of an expression envelope
    envelope = Envelope(kind, switch_time=values['switch_time'], rise_time=values['rise_time'],
                        center=values['pulse_center'], width=values['pulse_width'], function=function)
    port = TimeDomainPort(feature_spec.name, faces[0], values['mode_count'], values['incident_mode'],
                          values['amplitude'], values['phase'], values['carrier_frequency'], envelope,
                          tension_tolerance=values['tension_tolerance'])
    return solver.add_time_port(port, model_check=reported_elsewhere())   # transient_issues judged a plate guide


def _time_port_result(session, solver, port, feature_spec, options):
    times, totals = solver.time_port_series(port)
    return port.result(times, totals)


INITIAL_VALUES_FEATURE_TYPE = FeatureType(
    INITIAL_VALUES_FEATURE, 'Initial values', 'domain_condition', 'domain',
    params=(Param('w', 'float', None, label='Initial displacement', unit='m', optional=True, field_dependent=True,
                  help='w at the start (may use x, y; a 1D model: x); empty: unset.',
                  tip='Out-of-plane displacement at the start; empty leaves it 0.'),
            Param('w_velocity', 'float', None, label='Initial velocity', unit='m/s', optional=True,
                  field_dependent=True, help='dw/dt at the start (may use x, y); empty: unset.',
                  tip='Out-of-plane velocity at the start; empty leaves it 0.')),
    summary='Sets the displacement and velocity the selected domains start from in a time-dependent study, for '
            'example a plucked or struck membrane.',
    description="time_dependent study with initial_state 'initial_values' (or 'static_equilibrium': velocity only): "
                'w and w_velocity on every dof of the selected elements (values of x, y evaluated per dof, P2 edge '
                'nodes included; Hermite slope dofs of a 1D plate take the x derivative by a central difference), 0 '
                'where no feature sets them; a later feature overwrites. Held dofs stay 0.',
    apply=_apply_initial_values, grids=('triangles', 'tensor'))

ENERGY_MONITOR_FEATURE_TYPE = FeatureType(
    ENERGY_MONITOR_FEATURE, 'Energy monitor', 'monitor', None, result_kind='xy',
    params=(Param('every', 'int', 1, label='Every', unit='steps', min=1,
                  help='Steps between samples (two extra sparse products per sample); several monitors share the '
                       'smallest.',
                  tip='How often the energies are recorded, in time steps.'),),
    summary='Records the kinetic, strain and total energy of the membrane, the work of the loads and the energy '
            'dissipated (damping and absorbing borders) over time.',
    description=f"Result 'xy' vs t [s]: {', '.join(ENERGY_QUANTITIES)} [J]: 1/2 v^T M v, 1/2 w^T K w, their sum, "
                'the work of the loads (port drives included) int f . dw, summed as mean force x displacement per step, '
                'and work - (total - total at the start) (the energy taken by rayleigh damping and the absorbing rings; '
                'newmark without damping keeps it at round-off, with sheet_youngs_modulus to second order in the step). '
                'The energies include the stretching. Work and energies follow the discrete motion: at x = 2 pi f dt '
                'the work per time is sin(x) / x of the true power (0.4 % low at 40 steps per period). time_dependent only; recorded on the run backend without host syncs.',
    apply=_apply_energy_monitor, result=_energy_result, grids=('triangles', 'tensor'))

TIME_PORT_FEATURE_TYPE = FeatureType(
    TIME_PORT_FEATURE, 'Time-domain port', 'boundary_condition', 'boundary', max_entities=1, allow_interior=False,
    result_kind='xy',
    params=(Param('mode_count', 'int', 4, label='Modes', unit='1', min=1, max=200,
                  help='Strip modes phi_n recorded at the drive line (film profiles of ports.py; a symmetry wall '
                       'free).', tip='How many guide modes are monitored.'),
            Param('incident_mode', 'int', 1, label='Incident mode', unit='1', min=0, max=200,
                  help='Mode m driven (0 = monitor only), numbered on the drawn guide; must propagate at the carrier.',
                  tip='Which guide mode is sent in; 0 only listens.'),
            Param('amplitude', 'float', 1e-9, label='Incident amplitude', unit='m',
                  help='A of the incident wave A env(t) phi_m(s) cos(omega0 t + phase) at the drive line.',
                  tip='Size of the incoming wave.'),
            Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Carrier phase.', tip='Carrier phase.'),
            Param('carrier_frequency', 'float', 1e6, label='Carrier frequency', unit='Hz', min=0.0,
                  min_exclusive=True, help='f0 of the drive and of the demodulated powers.',
                  tip='Frequency of the guided wave sent in.'),
            Param('envelope', 'choice', 'smooth_step', label='Envelope', choices=ENVELOPES,
                  choice_labels=(('smooth_step', 'Smooth switch-on'), ('gaussian', 'Gaussian pulse'),
                                 ('expression', 'Expression of t')),
                  help="smooth_step: 0 before switch_time, 1/2 (1 - cos(pi (t - switch_time) / rise_time)) over "
                       "rise_time, then 1; gaussian: exp(-(t - pulse_center)^2 / (2 pulse_width^2)); expression: "
                       'envelope_expression of t.',
                  tip='How the drive is switched on: a smooth ramp, a pulse or your own function of time.'),
            Param('switch_time', 'float', 0.0, label='Switch time', unit='s', min=0.0,
                  visible_if=(('envelope', ('smooth_step',)),), help='Start of the ramp.', tip='When the drive starts.'),
            Param('rise_time', 'float', 1e-6, label='Rise time', unit='s', min=0.0,
                  visible_if=(('envelope', ('smooth_step',)),),
                  help='Ramp duration (several carrier periods keep the drive narrow-band).', tip='Ramp duration.'),
            Param('pulse_center', 'float', 5e-6, label='Pulse centre', unit='s',
                  visible_if=(('envelope', ('gaussian',)),), help='Time of the pulse peak.', tip='Pulse peak time.'),
            Param('pulse_width', 'float', 1e-6, label='Pulse width', unit='s', min=0.0, min_exclusive=True,
                  visible_if=(('envelope', ('gaussian',)),), help='Standard deviation of the Gaussian envelope.',
                  tip='Pulse duration (standard deviation).'),
            Param('envelope_expression', 'float', 1.0, label='Envelope expression', unit='1', time_dependent=True,
                  visible_if=(('envelope', ('expression',)),), help='env(t), an expression of t.',
                  tip='Your own envelope as a function of time t.'),
            Param('tension_tolerance', 'float', 1e-6, label='Tension tolerance', unit='1', min=0.0,
                  min_exclusive=True, max=1.0,
                  help='Largest relative spread of T_nn, T_ss and rho_s along the drive line (the mean is used).',
                  tip='How much the medium may vary along the port before it is refused.')),
    summary='Sends a guided mode into a membrane strip in a time-dependent study through an absorbing border and '
            'reports the modal power going in and coming back out over time.',
    description='time_dependent, triangle meshes, film guides (a plate, bending_stiffness set, needs '
                'model_check and is driven as a film: right while its tension dominates), on an outer face '
                'with pml_<face> on: the ring is the absorbing layer, the drive a line force sum_m 2 T_nn beta_m '
                'g_m(t) int phi_m v ds on the window edge of the face (g_m = -A env(t) sin(omega0 t + phase): it '
                'launches A env phi_m cos(omega0 t + phase) both ways, the outward half absorbed). Each step records '
                'a_n = (2 / W) int w phi_n ds on the drive line. Result \'xy\' vs t [s]: mode_<n> (a_n), outgoing_<n> '
                '(b_n = a_n - incident) [m], power_<n> = W omega0 Re(T_nn beta_n) |B_n|^2 / 4 [W] (B_n the complex '
                'envelope of b_n over the last carrier period: NaN before one period; x 2 per mirror wall), '
                'energy_out_<n> [J] (cumulative), incident_power [W], incident_energy [J]; extras carrier_frequency, '
                'width, beta, power_factor and, of a driven port, fitted_frequency, fitted_step_ratio (inner step / time_step, '
                'fitted_frequency setting) and numerical_q_factor (what generalized_alpha damps by itself there). The incident split is exact for a narrow-band envelope (several periods); '
                'a short pulse disperses, so judge balances by the energies. Over electrodes with an '
                'alternating voltage the film rings when the voltages start, and the port reads that as wave until it has died '
                'out (a warning when it is above 100 x amplitude): run longer, or subtract outgoing_<n> of the same run with '
                'amplitude 0 (a ramp of the voltage with a kink rings again where it ends). One time-domain port per face; '
                'frequency-domain ports are refused in the time domain.',
    apply=_apply_time_port, result=_time_port_result, grids=('triangles',))

TRANSIENT_FEATURES = (INITIAL_VALUES_FEATURE_TYPE, ENERGY_MONITOR_FEATURE_TYPE, TIME_PORT_FEATURE_TYPE)


# ---- validation ----
def _enabled(physics_spec, *types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _outer_faces(vctx, feature_spec) -> list:
    try:
        return [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []


def _plain(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def transient_issues(vctx, physics_spec, settings_values, path, pml_faces, periodic_axes, one_d) -> list:
    """Errors of the time domain (loss_factor, bending_loss_factor, periodic axes, axial_wavenumber, a load phase, a time-domain port off a
    ringed face, on a plate guide unless overridden (core.model_check), initial_values with initial_state rest) and of
    time-domain features in other studies; warnings for a time function outside the time domain."""
    study = vctx.spec.study
    dynamic = vctx.study_type == TIME_DEPENDENT_STUDY and study.solves(physics_spec.name)
    issues = []
    initial = _enabled(physics_spec, INITIAL_VALUES_FEATURE)
    ports = _enabled(physics_spec, TIME_PORT_FEATURE)
    monitors = _enabled(physics_spec, ENERGY_MONITOR_FEATURE)
    if not dynamic:
        for feature in initial + ports:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}' needs a {TIME_DEPENDENT_STUDY} study (this model runs "
                                f'{vctx.study_type})'))
        for feature in monitors:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f"energy_monitor '{feature.name}' records only in a {TIME_DEPENDENT_STUDY} study"))
        for feature in _enabled(physics_spec, *LOAD_FEATURES):
            value = feature.params.get('time_function', 1.0)
            if not (_plain(value) and float(value) == 1.0) and value is not None:
                issues.append(Issue('info', feature_path(physics_spec, feature),
                                    f"{feature.type} '{feature.name}': time_function is read only by a "
                                    f'{TIME_DEPENDENT_STUDY} study; the {vctx.study_type} study ignores it'))
        return issues
    for _, properties, _ in selected_material_data(vctx.spec):
        for name in (LOSS_ARRAY, BENDING_LOSS_ARRAY, STRETCHING_LOSS_ARRAY):
            value = properties.get(name)
            if value is not None and not evaluates_to(value, vctx.parameters, lambda number: number == 0.0):
                remedy = ('' if name == LOSS_ARRAY else ', at rayleigh_alpha = 2 pi f / Q with the f and Q of the '
                                                        'resonance that matters, from an eigenfrequency study')
                issues.append(Issue('error', path, f'{name} has no time-domain form (hysteretic damping is not '
                                                   'causal): use rayleigh_alpha / rayleigh_beta in a time_dependent '
                                                   f'study{remedy}'))
                break
    if periodic_axes:
        issues.append(Issue('error', path, f"periodic axes ({', '.join(periodic_axes)}) are eigenfrequency only"))
    if one_d and settings_values.get('axial_wavenumber'):
        issues.append(Issue('error', path, 'axial_wavenumber is a frequency-domain guide setting: set it to 0 in a '
                                           'time_dependent study'))
    for feature in _enabled(physics_spec, *LOAD_FEATURES):
        phase = feature.params.get('phase', 0.0)
        if _plain(phase) and float(phase) != 0.0:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}': phase {phase:g} deg has no meaning in the time "
                                'domain: set 0 and shape the load with time_function'))
    issues.extend(_fitted_step_issues(ports, settings_values, path))
    plate = any(properties.get(BENDING_ARRAY) is not None for _, properties, _ in selected_material_data(vctx.spec))
    port_faces = {}
    for feature in ports:
        feature_issues = []
        if one_d or not on_triangles(vctx, physics_spec):
            feature_issues.append('needs a 2D model on a triangle mesh')
        faces = _outer_faces(vctx, feature)
        if len(faces) != 1:
            feature_issues.append(f"needs exactly one outer face, got {', '.join(faces) or 'none'}")
        for face in faces:
            if face not in pml_faces:
                feature_issues.append(f'sits on {face} without pml_{face}: its ring is the absorbing layer behind the '
                                      'drive')
            if face in port_faces:
                feature_issues.append(f"shares {face} with {port_faces[face]}: one time-domain port per face")
            port_faces.setdefault(face, f"'{feature.name}'")
        if plate:
            issues.append(refusal_issue(vctx.spec, feature_path(physics_spec, feature),
                                        f"{TIME_PORT_FEATURE} '{feature.name}' drives film guides only (a material "
                                        'sets bending_stiffness)', PLATE_PORT_CONSEQUENCE))
        count = feature.params.get('mode_count', 4)
        mode = feature.params.get('incident_mode', 1)
        if _plain(count) and _plain(mode) and mode > count:
            feature_issues.append(f'incident_mode {mode} > mode_count {count}')
        issues.extend(Issue('error', feature_path(physics_spec, feature), f"{TIME_PORT_FEATURE} '{feature.name}' {text}")
                      for text in feature_issues)
    state = settings_values.get('initial_state', INITIAL_STATES[0])
    if initial and state == 'rest':
        issues.append(Issue('error', path, "initial_values features need initial_state 'initial_values' (or "
                                           "'static_equilibrium' for velocities)"))
    loads = _enabled(physics_spec, *LOAD_FEATURES, 'electrode', 'static_pressure')
    driven = [port for port in ports if port.params.get('incident_mode', 1)]
    if not (loads or initial or driven) and state != 'static_equilibrium':
        issues.append(Issue('warning', path, 'nothing drives the membrane in the time domain (no load, initial values '
                                             'or driven time_domain_port): it stays at rest'))
    return issues


def _fitted_step_issues(ports, settings_values, path) -> list:
    """An error (fewer than two steps per period) or a warning (fewer than MIN_FITTED_STEPS) at the frequency the scheme
    is fitted to: fitted_frequency, else each driven port's carrier."""
    frequency, dt = settings_values.get('fitted_frequency'), settings_values.get('time_step')
    frequencies = ([frequency] if frequency is not None else
                   [port.params.get('carrier_frequency', 1e6) for port in ports if port.params.get('incident_mode', 1)])
    steps = [1.0 / (float(value) * float(dt)) for value in frequencies if _plain(value) and _plain(dt) and value * dt > 0.0]
    if not steps or min(steps) >= MIN_FITTED_STEPS:
        return []
    if min(steps) <= 2.0:
        return [Issue('error', path, f'time_step gives {min(steps):.3g} steps per period of the fitted or carrier '
                                     'frequency; the scheme needs more than 2: reduce time_step')]
    return [Issue('warning', path, f'time_step gives only {min(steps):.3g} steps per period of the fitted or carrier '
                                   'frequency: resonances there stay in place, but decay and rise times and higher '
                                   'frequencies are off by many per cent: reduce time_step')]


# ---- estimates ----
def stretching_operator_bytes(dofs, triangles) -> int:
    """Host arrays of stretching.py: P2 triangles (dofs / 2 elements): 18 local dofs with an index and a CSR entry each, 30
    values at the points (weight, material, loss factor) and 14 constants per element, the in-plane matrix on two unknowns per dof (whole and
    condensed); a line: a few CSR entries."""
    if not triangles:
        return int(FLOAT64_CSR_ENTRY_BYTES * 40 * dofs)
    return int((18 * (8 + FLOAT64_CSR_ENTRY_BYTES) + 44 * FLOAT64_BYTES) * dofs // 2
               + 2 * FLOAT64_CSR_ENTRY_BYTES * 46 * dofs)


def time_domain(context) -> bool:
    """The estimated membrane runs a time_dependent study (estimates' context)."""
    physics_spec = getattr(context, 'physics_spec', None)
    study = context.spec.study
    return physics_spec is not None and study.type == TIME_DEPENDENT_STUDY and study.solves(physics_spec.name)


def transient_memory(dofs, entries, factor_bytes, cudss, device_items, host_items, run_items, stretches=False,
                     triangles=True, in_plane_factor=0) -> MemoryEstimate:
    """The whole time-domain estimate: the caller's device / host / run items (element state, assembled pencil,
    assembly) + the real K, C, M and effective-matrix copies (host CSR), the effective factor of the 'linear' role
    (host: factor_bytes twice; cuDSS: outside the pool, real LDL^T), the state and step
    vectors on the run backend (+ the device K, C, M of a cuDSS run) and the series buffers (a guess:
    SERIES_INITIAL_ROWS rows of a few outputs); stretches: the operators of stretching.py and on triangles its in-
    plane factor (in_plane_factor bytes on the host)."""
    host = list(host_items) + [('time domain: real K, C, M, effective matrix (host CSR)',
                                _CSR_COPIES * FLOAT64_CSR_ENTRY_BYTES * entries)]
    run = list(run_items) + [('time domain state and step vectors (float64)', _STEP_VECTORS * FLOAT64_BYTES * dofs),
                             ('time domain series buffers (probes, ports, energies)',
                              SERIES_INITIAL_ROWS * 16 * FLOAT64_BYTES)]
    factors = ()
    if cudss:
        run.append(('time domain device K, C, M (device_matrix)',
                    3 * device_matrix_bytes(dofs, entries, symmetric=True, real=True)))
        factors = ((solver_item('linear', 'time domain effective-matrix cuDSS factor (real)'), dofs, entries,
                    FLOAT64_BYTES, 2, False),)
    else:
        host.append((solver_item('linear', 'time domain effective-matrix and start factors (real)'),
                     2 * factor_bytes))
    if stretches:
        size = stretching_operator_bytes(dofs, triangles)
        host.append((STRETCHING_OPERATORS, size))
        if cudss:
            run.append((f'{STRETCHING_OPERATORS} on the device', size))
        if triangles and cudss:
            factors += ((solver_item('linear', 'in-plane cuDSS factor of the stretched film (real)'), 2 * dofs,
                         4 * entries, FLOAT64_BYTES, 2, False),)
        elif triangles:
            host.append((solver_item('linear', STRETCHING_FACTOR), in_plane_factor))
    return MemoryEstimate.from_items(tuple(device_items), host_items=tuple(host), run_items=tuple(run),
                                     **cudss_external(factors))


def transient_time(build, settings_values, context, dofs, entries, scales, triangles=True) -> te.TimeEstimate:
    """build + per step the K, M, C products and vector updates (device with a cuDSS factor, else host streams) and
    the 'linear' role's back substitution; its effective-matrix and mass factorisations (+ the static start),
    dt_limit = time_step. A stretching film: STRETCH_SOLVES_GUESS back substitutions and STRETCH_FORCES_GUESS evaluations
    of the force per step (stretching.py: element products, on triangles one in-plane back substitution on two unknowns
    per dof, factored once)."""
    cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
    stretches = context.material_sets(SHEET_MODULUS_ARRAY)
    electrodes = bool(_enabled(context.physics_spec, 'electrode'))
    solves = STRETCH_SOLVES_GUESS if stretches or electrodes else 1.0
    if cudss:
        ops = (te.Spmv(float(dofs), float(entries) * _STEP_PRODUCTS),
               te.Elementwise(_STEP_VECTORS * FLOAT64_BYTES * dofs, 4 * FLOAT64_BYTES * dofs, launches=12))
    else:
        ops = (te.HostStream(_STEP_PRODUCTS * FLOAT64_CSR_ENTRY_BYTES * entries + _STEP_VECTORS * FLOAT64_BYTES * dofs),)
    items = (te.TimeItem('membrane time step: products and vector updates', 'step', 1.0, 'exact', ops,
                         per_step=True),)
    if stretches:
        size = _FORCE_BYTES_PER_ELEMENT * dofs / 2.0 if triangles else float(stretching_operator_bytes(dofs, False))
        products = ((te.Spmv(3.0 * dofs, size / FLOAT64_CSR_ENTRY_BYTES),) if cudss else (te.HostStream(size),))
        items += (te.TimeItem('stretching force of the film: products', 'step', STRETCH_FORCES_GUESS, 'guess', products,
                              per_step=True),)
    if electrodes:      # the deflection at the quadrature points and back: at most 18 entries per dof each
        products = te.Spmv(float(dofs), 36.0 * dofs) if cudss else te.HostStream(36.0 * FLOAT64_CSR_ENTRY_BYTES * dofs)
        items += (te.TimeItem('pull of the electrodes: products', 'step', STRETCH_FORCES_GUESS, 'guess', (products,),
                              per_step=True),)
    factorizations = 3.0 if settings_values.get('initial_state') == 'static_equilibrium' else 2.0

    def solver_work(size, nonzeros, factorizations, solves):
        return context.solver_work('linear', unknowns=float(size), nnz=float(nonzeros), value_bytes=FLOAT64_BYTES,
                                   dimensions=2, solves=solves, per_step=True, factorizations=factorizations,
                                   factorizations_kind='bounded', factorizations_per_step=False, device_values=cudss,
                                   **scales(cudss), **({'solves_kind': 'guess'} if stretches or electrodes else {}))
    parts = [build, te.TimeEstimate(items, dt_limit=float(settings_values['time_step'])),
             solver_work(dofs, entries, factorizations, solves)]
    if stretches and triangles:
        parts.append(solver_work(2 * dofs, 4 * entries, 1.0, STRETCH_FORCES_GUESS))
    return te.combine(tuple(parts))
