"""Model-layer pieces of transient drift-diffusion (setting time_stepping 'transient', transient.py): the settings, the
waveform params of contacts, gates and generation and their runtime transient.Waveform, the transient_probe and
transient_current features, validation and the memory / run-time items; imported by definition.py."""
import numpy as np

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES
from ...core.solve_method import MethodStep
from ...model.definition_helpers import point_cells, uses_time, validate_points_inside
from ...model.expressions import Expression, evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .solver import PROBE_COMPONENTS, TIME_STEPPING_MODES
from .transient import TIME_SCHEMES, WAVEFORMS, Waveform

QUASI_STATIC, TRANSIENT = TIME_STEPPING_MODES
TRANSIENT_PROBE_FEATURE = 'transient_probe'
TRANSIENT_CURRENT_FEATURE = 'transient_current'
# transient_current runs wherever the type does (the Newton core is shared: definition._ALL_GRIDS); transient_probe
# needs a cell (tensor) or a point node (BuildContext.point_node: triangles only), so not on tetrahedra
_ALL_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
_PROBE_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)
_TRANSIENT_ONLY = (('time_stepping', (TRANSIENT,)),)
# host float64 arrays per site of a transient run beside the Newton ones: 3 history points x (state 3 + stored 2 +
# rate 2 + potential rate 1), the stage history / guess / error temporaries (~12) and the per-site generation inputs
# (~4); uncalibrated
_TRANSIENT_ARRAYS_PER_SITE = 40
# run-time guesses (calibrate from the summary counters transient_steps / rejected_steps / newton_iterations):
# accepted + rejected internal steps per time_step (the controller grows the step to time_step on smooth stretches) and
# Newton iterations per stage (from the extrapolated guess)
TRANSIENT_STEPS_PER_SYNC_GUESS = 3
NEWTON_ITERATIONS_PER_STAGE_GUESS = 3
CHORD_STEPS_PER_STAGE_GUESS = 1
NEWTON_TRANSIENT = 'Newton time steps'   # _time_estimate part label (definition._newton_method reads it)


# ---- settings ----
TRANSIENT_SETTINGS = (
    Param('time_stepping', 'choice', QUASI_STATIC, label='Time stepping', choices=TIME_STEPPING_MODES,
          choice_labels=((QUASI_STATIC, 'Quasi-static (steady state at each time)'),
                         (TRANSIENT, 'Transient (carrier dynamics)')),
          help="'quasi_static' (default): a time_dependent study re-solves the steady state when an input changed "
               '(voltages and generation of their waveforms at the step time, materials, the coupled generation): '
               'carriers follow instantly. Alone it is no time-dependent study (no physics steps in time): for a series of '
               "steady states sweep the voltage in a stationary study. 'transient': carrier continuity in time, dS/dt + div flux = G - R with the "
               'stored carriers S = n - N_D+ (p - N_A-; ionisation instantaneous, as the small-signal M), Poisson '
               'quasi-static (algebraic), integrated from the steady state at the study start by time_scheme with '
               'adaptive internal steps (time_tolerance) of at most time_step, landing on time_step multiples and on '
               'the waveform corners (switch, rise and pulse ends, where the history restarts). Light from an optics '
               'coupling is no part of the steady state at the start: it acts from the first step on. A coupled '
               'lattice temperature moves linearly over a coupling interval without a restart (one interval of lag). '
               'Contact currents then include the displacement current (transient_current); stationary and '
               'frequency_response studies ignore the setting.',
          tip='Quasi-static re-solves the steady state at each time; transient follows the carriers in time (charge '
              'storage, recovery, dielectric relaxation). For steady states at several voltages use a sweep.'),
    Param('time_step', 'float', 1e-9, label='Largest time step', unit='s', min=0.0, min_exclusive=True,
          visible_if=_TRANSIENT_ONLY,
          help='dt_limit of the physics: the largest internal step and the synchronisation step with the other '
               'physics and the study (fields, probes and scalars are written at its multiples; transient_probe and '
               'transient_current record every internal step). Below the shortest time to resolve where the '
               'controller should not step over it (a pulse shorter than it is still landed on). Traps that relax over '
               'seconds to years: about 1/20 of the duration; the steps start small and grow to it.',
          tip='Largest time step; the solver takes smaller steps where the carriers change fast.'),
    Param('time_scheme', 'choice', 'bdf2', label='Time scheme', choices=TIME_SCHEMES,
          choice_labels=(('bdf2', 'BDF2 (variable step, second order)'), ('bdf1', 'Backward Euler (first order)'),
                         ('tr_bdf2', 'TR-BDF2 (two stages, second order)')),
          visible_if=_TRANSIENT_ONLY,
          help="'bdf2': variable-step BDF2 (one Newton solve per step, L-stable at constant step; the first step "
               "after a start or waveform corner is BDF1). 'bdf1': backward Euler, first order, most robust. "
               "'tr_bdf2': trapezoidal stage to (2 - sqrt 2) dt then BDF2 (two Newton solves per step, L-stable, "
               'smaller error constant). Local error of the carriers by divided differences (BDF) or the Bank et '
               'al. estimate (TR-BDF2); a step above time_tolerance is rejected and retried smaller.',
          tip='Time integration method; BDF2 suits most runs.'),
    Param('time_tolerance', 'float', 1e-3, label='Time step tolerance', unit='1', min=0.0, min_exclusive=True,
          max=0.5, visible_if=_TRANSIENT_ONLY,
          help='Relative local error per step of every free electron and hole density: |error| <= time_tolerance x '
               '(max(|n_new|, |n_old|) + absolute_density); the potential is algebraic and not controlled.',
          tip='Accuracy of each time step, relative; smaller is more accurate and slower.'),
    Param('absolute_density', 'float', 0.0, label='Absolute density floor', unit='1/m^3', min=0.0,
          visible_if=_TRANSIENT_ONLY,
          help='Density below which errors count absolutely in the step control; 0 = 1e-6 x the largest doping '
               '(or n_i, density at a Schottky contact, density of bulk_traps) of the window. '
               'Raise it when minority carriers far below interest dictate tiny steps.',
          tip='Carrier densities below this level do not shrink the time step; 0 chooses one from the doping.'),
    Param('initial_time_step', 'float', 0.0, label='Initial time step', unit='s', min=0.0,
          visible_if=_TRANSIENT_ONLY,
          help='First internal step after the start and after every waveform corner; 0 = 1e-3 x min(time_step, '
               'the time to the next corner). The controller grows it by at most 2x per step.',
          tip='First time step after a start or a switching event; 0 chooses one automatically.'),
)


def steps_in_time(settings_values) -> bool:
    """PhysicsType.steps_in_time: a finite dt_limit (time_step) only with time_stepping 'transient'."""
    return settings_values.get('time_stepping', QUASI_STATIC) == TRANSIENT


def is_transient(settings_values, study_type) -> bool:
    """Whether the run integrates carriers in time (the setting in a time_dependent study)."""
    return study_type == TIME_DEPENDENT_STUDY and steps_in_time(settings_values)


# ---- waveform params of contacts, gates and generation ----
_SHAPED = ('step', 'pulse')
_WAVEFORM_HELP = {
    'constant': 'the base value (which may itself be an expression of t)',
    'step': 'base until switch_time, then linear over rise_time to final_value (rise_time 0: abrupt; give a rise '
            'time comparable to the resolved time scale for a large jump, Newton must reach it in one step)',
    'pulse': 'final_value from switch_time + rise_time for pulse_width, linear rise and fall over rise_time, base '
             'outside',
    'sine': 'base + amplitude sin(2 pi frequency (t - switch_time) + phase), base before switch_time',
}


def waveform_params(base_name, unit, quantity, visible_if=()):
    """Params of the time shape of feature value `base_name` (unit: of the value, '1' for a factor); visible_if: of the
    waveform choice."""
    shape_text = '; '.join(f"'{kind}' {text}" for kind, text in _WAVEFORM_HELP.items())
    return (
        Param('waveform', 'choice', 'constant', label='Waveform', choices=WAVEFORMS, visible_if=visible_if,
              choice_labels=(('constant', 'Constant'), ('step', 'Step / ramp'), ('pulse', 'Pulse'),
                             ('sine', 'Sine')),
              help=f'Time shape of the {quantity} about {base_name} (the base): {shape_text}. Evaluated at every '
                   "transient stage (time_stepping 'transient') or at each step time (quasi_static); a stationary "
                   'study takes t = 0.',
              tip=f'How the {quantity} changes in time.'),
        Param('final_value', 'float', 0.0, label='Final value', unit=unit, visible_if=(('waveform', _SHAPED),),
              help=f'{quantity.capitalize()} after the step / at the top of the pulse.',
              tip=f'{quantity.capitalize()} after the switch.'),
        Param('switch_time', 'float', 0.0, label='Switch time', unit='s', min=0.0,
              visible_if=(('waveform', _SHAPED + ('sine',)),),
              help='Start of the step, pulse or sine.', tip='When the change starts.'),
        Param('rise_time', 'float', 0.0, label='Rise time', unit='s', min=0.0, visible_if=(('waveform', _SHAPED),),
              help='Linear ramp duration of the step / pulse edges (0: abrupt).', tip='Duration of the ramp.'),
        Param('pulse_width', 'float', 0.0, label='Pulse width', unit='s', min=0.0,
              visible_if=(('waveform', ('pulse',)),),
              help='Duration at final_value between the edges.', tip='How long the pulse stays at its top value.'),
        Param('amplitude', 'float', 0.0, label='Amplitude', unit=unit, visible_if=(('waveform', ('sine',)),),
              help=f'Sine amplitude of the {quantity}.', tip=f'Amplitude of the sine {quantity}.'),
        Param('frequency', 'float', 0.0, label='Frequency', unit='Hz', min=0.0,
              visible_if=(('waveform', ('sine',)),), help='Sine frequency.', tip='Frequency of the sine.'),
        Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=(('waveform', ('sine',)),),
              help='Sine phase at switch_time.', tip='Phase of the sine at its start.'),
    )


def _time_value(ctx, value):
    """A number, or a callable t -> float for a value of time t (implicit stages need values at any t, so the
    waveforms do not use follow_time)."""
    if uses_time(value):
        namespace = dict(ctx.parameters)

        def at(t):
            namespace['t'] = float(t)
            return evaluate_scalar(value, namespace)
        return at
    return ctx.eval_scalar(value) if isinstance(value, (str, Expression)) else float(value)


def feature_waveform(ctx, values, base_name):
    """(transient.Waveform or None for a constant number, the base number or 0.0 for an expression of t) of a feature's
    value `base_name` and its waveform params."""
    base = _time_value(ctx, values[base_name])
    kind = values.get('waveform') or 'constant'
    number = 0.0 if callable(base) else float(base)
    if kind == 'constant' and not callable(base):
        return None, number
    return Waveform(kind, base, float(values['final_value']), float(values['switch_time']),
                    float(values['rise_time']), float(values['pulse_width']), float(values['amplitude']),
                    float(values['frequency']), float(values['phase'])), number


def constant_waveform(value) -> Waveform:
    """A fixed factor as a Waveform (DriftDiffusionPhysics.add_generation scales the rate by it)."""
    return Waveform('constant', float(value))


def validate_waveform(vctx, physics_spec, feature_spec, values):
    """Warnings for a waveform that cannot change (pulse of width and rise 0, sine of frequency or amplitude 0)."""
    path = feature_path(physics_spec, feature_spec)
    kind = values.get('waveform') or 'constant'
    plain = {name: values.get(name) for name in ('pulse_width', 'rise_time', 'frequency', 'amplitude')}
    if not all(isinstance(value, (int, float)) for value in plain.values()):
        return []
    if kind == 'pulse' and plain['pulse_width'] == 0.0 and plain['rise_time'] == 0.0:
        return [Issue('warning', path, 'pulse waveform with pulse_width 0 and rise_time 0 never leaves its base')]
    if kind == 'sine' and (plain['frequency'] == 0.0 or plain['amplitude'] == 0.0):
        return [Issue('warning', path, 'sine waveform with frequency or amplitude 0 is constant')]
    return []


# ---- transient_probe ----
def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"{TRANSIENT_PROBE_FEATURE} '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        site = solver.node_site(ctx.point_node(selection.objects[0]))
    else:
        site = solver.probe_site(point_cells(ctx, feature_spec, selection)[0])
    return solver.add_probe(site, values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return {'kind': 'timeseries', 't': np.array(probe.times, dtype=np.float64),
            'values': np.array(probe.values, dtype=np.float64), 'component': probe.component,
            'unit': PROBE_COMPONENTS[probe.component]}


PROBE_FEATURE = FeatureType(
    TRANSIENT_PROBE_FEATURE, 'Semiconductor probe', 'probe', 'point',
    params=(Param('component', 'choice', 'N', label='Quantity', choices=tuple(PROBE_COMPONENTS),
                  choice_labels=(('V', 'Potential V'), ('N', 'Electron density N'), ('P', 'Hole density P')),
                  help='Site value sampled: V [V], N or P [1/m^3] (tensor meshes: the cell holding the point; '
                       'triangles: the point node).',
                  tip='Quantity recorded at the point.'),),
    object_kinds=('point',), max_entities=1, result_kind='timeseries',
    summary='Records the potential or a carrier density at a point over time.',
    description="Result 'timeseries' of V, N or P at the point: time_stepping 'transient' after every accepted "
                'internal step (and the start), quasi_static after every solve and at the stationary result (t = 0).',
    apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_PROBE_GRIDS)


# ---- transient_current ----
TRANSIENT_CURRENT_SERIES = ('I', 'I_conduction', 'I_displacement', 'I_electron', 'I_hole')


def _apply_current(ctx, solver, feature_spec, values, selection):
    return str(values['terminal'])


def _current_result(session, solver, terminal, feature_spec, options):
    times, total, conduction, displacement, electron, hole, residual = solver.transient_terminal(terminal)
    unit = solver.current_unit
    series = dict(zip(TRANSIENT_CURRENT_SERIES, (total, conduction, displacement, electron, hole)))
    charge = float(np.sum(0.5 * (total[1:] + total[:-1]) * np.diff(times))) if times.size > 1 else 0.0
    return {'kind': 'xy', 'x': times, 'x_label': 'Time', 'x_unit': 's', 'y_label': 'Current', 'series': series,
            'series_units': {name: unit for name in series}, 'terminal': terminal, 'I_last': float(total[-1]),
            'charge': charge, 'charge_unit': solver.charge_unit, 'current_sum': residual}


def _validate_current(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if vctx.study_type != TIME_DEPENDENT_STUDY or settings.get('time_stepping', QUASI_STATIC) != TRANSIENT:
        issues.append(Issue('warning', path, f"{TRANSIENT_CURRENT_FEATURE} is filled only by time_stepping "
                                             f"'transient' in a {TIME_DEPENDENT_STUDY} study: its result will be "
                                             'missing'))
    terminal = values.get('terminal') or ''
    terminals = {feature.name for feature in physics_spec.features
                 if feature.enabled and feature.type in ('ohmic_contact', 'schottky_contact', 'gate')}
    if terminal not in terminals:
        issues.append(Issue('error', path, f"terminal '{terminal}' is no enabled ohmic_contact, schottky_contact or "
                                           f"gate of {physics_spec.name}; terminals: {', '.join(sorted(terminals)) or 'none'}"))
    return issues


CURRENT_FEATURE = FeatureType(
    TRANSIENT_CURRENT_FEATURE, 'Transient terminal current', 'monitor', None, result_kind='xy',
    params=(Param('terminal', 'str', '', label='Terminal',
                  help='ohmic_contact, schottky_contact or gate whose current is reported.',
                  tip='Contact or gate whose current is recorded.'),),
    summary='Current through a contact or gate versus time, including the displacement current (switching, '
            'reverse recovery). Needs transient time stepping.',
    description="time_stepping 'transient' in a time_dependent study. Result 'xy' versus time [s] at every accepted "
                'internal step (and the start) of the current into the device through `terminal`: series '
                f"{', '.join(TRANSIENT_CURRENT_SERIES)} (total = conduction + displacement; conduction = electron + "
                'hole; displacement = the time derivative of the D flux out of the contact by the same discrete scheme. The '
                'total is summed over the whole device, free of the round-off at the contact); '
                'A/m (A axisymmetric or 3D), x 2 per model mirror plane the terminal reaches. Extras: terminal, '
                'I_last, charge (trapezoidal integral of I over the run, C/m), current_sum (max over the steps of '
                'the sum of every terminal current or the estimated error of one contact current, whichever is larger / '
                'the largest electron, hole or displacement part of the run: ~ the Newton tolerance).',
    apply=_apply_current, result=_current_result, validate=_validate_current, grids=_ALL_GRIDS)


# ---- validation ----
def transient_issues(vctx, physics_spec, settings_values, path):
    """Warning for time_stepping 'transient' outside a time_dependent study (it solves the steady state)."""
    if steps_in_time(settings_values) and vctx.study_type not in (TIME_DEPENDENT_STUDY, None):
        return [Issue('warning', path, f"time_stepping 'transient' acts only in a {TIME_DEPENDENT_STUDY} study; this "
                                       f'{vctx.study_type} study solves the steady state')]
    return []


# ---- estimates ----
def transient_memory_items(settings_values, study_type, sites) -> list:
    """Host items of a transient run: the history points and stage arrays per site (the per-step terminal records
    grow by ~(3 contacts + gates) floats per accepted step: not counted)."""
    if not is_transient(settings_values, study_type):
        return []
    return [('transient history and stage arrays (float64)', _TRANSIENT_ARRAYS_PER_SITE * FLOAT64_BYTES * int(sites))]


def transient_iterations(settings_values):
    """(Newton iterations, chord steps, Newton limit factor) guessed per runner step (time_step) of a transient."""
    stages = 2 if settings_values.get('time_scheme') == 'tr_bdf2' else 1
    steps = TRANSIENT_STEPS_PER_SYNC_GUESS * stages
    return (float(steps * NEWTON_ITERATIONS_PER_STAGE_GUESS), float(steps * CHORD_STEPS_PER_STAGE_GUESS), steps)


def transient_dt_limit(settings_values) -> te.TimeEstimate:
    """The finite dt_limit of a transient run (time_step)."""
    return te.TimeEstimate(dt_limit=float(settings_values['time_step']))


def transient_method_step(settings_values) -> MethodStep:
    """SolveMethod step of the time integration (between the ramp to the start state and the Newton steps): the
    equation of the setting time_scheme (transient.py header: BDF1, variable-step BDF2, TR-BDF2); BDF2 and TR-BDF2 take
    a backward Euler step at the start and after every switching time of the waveforms."""
    scheme = settings_values.get('time_scheme', 'bdf2')
    names = {'bdf2': 'variable-step BDF2', 'bdf1': 'backward Euler', 'tr_bdf2': 'TR-BDF2'}
    if scheme not in names:
        raise ValueError(f"semiconductor transient: time_scheme {scheme!r} has no solve-method step "
                         f"({', '.join(names)})")
    align = '&' if scheme == 'tr_bdf2' else ''   # TR-BDF2: three lines aligned at '='
    storage = (r'\frac{\mathrm{d} S}{\mathrm{d} t} + \mathbf{F}(\mathbf{x}) ' + align + r'= 0, \quad S = \left( n - '
               r'N_{D}^{+}, p - N_{A}^{-} \right) V \\ ')
    symbols = (('S', 'stored electrons and holes of a cell (with the charge of ionised dopants)'),
               ('V', 'cell volume'),
               (r'\mathbf{F}', 'the steady residual (net outflow plus recombination minus generation); Poisson has no '
                               'time term'),
               (r'S_{k}, S_{k+1}', 'the stored carriers at the start and the end of the step'),
               (r'\Delta t', 'the time step'))
    restart = ''
    if scheme == 'bdf1':
        stepped = r'\frac{\mathrm{d} S}{\mathrm{d} t} \approx \frac{S_{k+1} - S_{k}}{\Delta t}'
        terms = ('implicit_euler', 'newton')
    elif scheme == 'bdf2':
        stepped = (r'\frac{\mathrm{d} S}{\mathrm{d} t} \approx \frac{1 + 2\omega}{1 + \omega} \frac{S_{k+1}}{\Delta '
                   r't} - \left( 1 + \omega \right) \frac{S_{k}}{\Delta t} + \frac{\omega^{2}}{1 + \omega} '
                   r'\frac{S_{k-1}}{\Delta t}')
        symbols += ((r'S_{k-1}', 'the stored carriers one step earlier'),
                    (r'\omega', 'ratio of this step to the previous one'))
        terms = ('bdf2', 'newton')
        restart = ' The first step, and the first after a switching time, is a backward Euler step.'
    else:
        stepped = (r'S_{g} - S_{k} &= \frac{\gamma \Delta t}{2} \left( \dot{S}_{k} + \dot{S}_{g} \right) \\ '
                   r'\dot{S}_{k+1} &\approx \frac{1}{\Delta t} \left( \frac{2 - \gamma}{1 - \gamma} S_{k+1} - '
                   r'\frac{S_{g}}{\gamma \left( 1 - \gamma \right)} + \frac{1 - \gamma}{\gamma} S_{k} \right), '
                   r'\quad \gamma = 2 - \sqrt{2}')
        symbols += ((r'S_{g}', 'the stored carriers at the inner time t_k + gamma dt (trapezoidal stage)'),
                    (r'\dot{S}', 'rate of change of the stored carriers'),
                    (r'\gamma', 'fraction of the step taken by the trapezoidal stage'))
        terms = ('bdf2', 'newton')
        restart = (' Each step is two Newton solves: a trapezoidal stage to the inner time, then a BDF2 stage to the '
                   'end. The first step, and the first after a switching time, is a backward Euler step.')
    return MethodStep(
        'time_steps', f'Step the carriers in time ({names[scheme]})',
        'From the steady state at the start, each time step solves the same Newton system with the stored carriers '
        f"added, at most {float(settings_values['time_step']):g} s; a step whose estimated carrier error exceeds "
        f"{float(settings_values['time_tolerance']):g} is repeated smaller, and the steps land on every switching "
        'time of the waveforms.' + restart,
        terms=terms, equation=storage + stepped, symbols=symbols)
