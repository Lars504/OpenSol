"""Model feature power_sweep of the NLFD-chi physics: the sources of one channel swept through a list of powers or along
the solution curve (continuation.py); its params, validation, result and the estimate factors (imported by
definition.py)."""
import numpy as np

from ...model.schema import NONLINEAR_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from .continuation import SNAPSHOT_CHOICES, SWEEP_METHODS, SWEEP_NEEDS, PowerSweep, power_list_issue, up_and_down

POWER_SWEEP_FEATURE = 'power_sweep'
_LISTED = (('method', ('listed',)),)
_ARCLENGTH = (('method', ('arclength',)),)
# work guesses of the run-time estimate (standalone 1D strip prototype of a bistable Kerr cavity; not calibrated)
_LISTED_STEPS_GUESS = 5            # Newton steps of a warm-started point
_ARCLENGTH_POINTS_GUESS = 20       # points of one S-curve at max_step 0.2 (inversely proportional to it)
_ARCLENGTH_EVALUATIONS_GUESS = 6   # per point: the corrector, rejected steps, the final evaluation
_ARCLENGTH_PRODUCTS_GUESS = 20     # per point: the corrector's and the tangent's GMRES

POWER_SWEEP_PARAMS = (
    Param('channel', 'str', '', label='Swept channel',
          help="Harmonic channel whose linear sources (mode_source, plane_wave, line_source, ...) are all scaled "
               "together; '' = the first input channel. The sources of the other channels stay as drawn (a fixed "
               'signal or seed).',
          tip='Which wave is swept in power. Empty: the first input wave, usually the pump. The other waves keep their '
              'power.'),
    Param('method', 'choice', 'listed', label='Method', choices=SWEEP_METHODS,
          choice_labels=(('listed', 'Listed powers, up and down'), ('arclength', 'Follow the curve (arclength)')),
          help="listed: Newton at each power of power_sweep, started from the previous point's fields, so a bistable "
               'device stays on its branch until that branch ends and then jumps (hysteresis). Where Newton stalls '
               '(beyond a fold) the solution curve is followed to the wanted power. arclength: pseudo-arclength '
               'continuation from start to stop along the solution curve itself, through the folds and the branch '
               'between them that no power sweep reaches; it reports the fold powers and behind_fold.',
          tip='How the powers are visited.\n\n- Listed powers: one after the other, each starting from the fields of '
              'the one before, as when you turn a laser up and down.\n- Follow the curve: also finds the middle part '
              'of an S-shaped curve and the powers at which the device switches.'),
    Param('power_sweep', 'float_list', None, label='Powers', unit='1', min=0.0, min_exclusive=True, optional=True,
          visible_if=_LISTED,
          help='Factors on the power of the swept sources as drawn, in solve order (field amplitudes scale with the '
               'square root); at least two, neighbours different. Draw a mode_source with 1 W/m to read them as W/m. '
               'Small steps follow a branch closely: a step that is too large can change branch unnoticed (series '
               'field_change).',
          tip='The powers to solve, as multiples of the drawn source power. With a mode source of 1 watt per metre '
              'they are the power itself.'),
    Param('up_and_down', 'bool', True, label='Go back down', visible_if=_LISTED,
          help='Append the same powers in reverse order (the last one once): list them rising to trace a hysteresis '
               'loop.',
          tip='After the last power, visit the same powers again backwards. Needed to see hysteresis.'),
    Param('start', 'float', 0.1, label='Start power', unit='1', min=0.0, min_exclusive=True, visible_if=_ARCLENGTH,
          help='First power factor (as power_sweep), solved from zero fields. behind_fold counts folds from here and '
               'takes this solution as stable: start at a power low enough for one solution only.',
          tip='Power of the first point, as a multiple of the drawn source power. Choose it low, where the device has '
              'only one state.'),
    Param('stop', 'float', 1.0, label='Stop power', unit='1', min=0.0, min_exclusive=True, visible_if=_ARCLENGTH,
          help='Power factor at which the curve ends (the last point lies exactly there). Also ends when the curve '
               'returns to start or after max_points (warning).',
          tip='Power at which following the curve ends, as a multiple of the drawn source power.'),
    Param('max_step', 'float', 0.2, label='Largest step', unit='1', min=0.0, min_exclusive=True, max=1.0,
          help='Largest relative change of the fields or the source amplitude from one arclength point to the next '
               '(sqrt(|dE|^2 / |E|^2 + (ds / s)^2)); the step shortens by itself in bends. Also used by method listed '
               'to pass a fold.',
          tip='How much the fields may change from one point to the next when following the curve: 0.2 means 20 '
              'percent. Smaller gives more points.'),
    Param('max_points', 'int', 200, label='Most points', min=2,
          help='arclength: points at most (a warning when the stop power is not reached). listed: steps at most of one '
               'passage around a fold.',
          tip='Upper limit on the number of points when following the curve.'),
    Param('x_axis', 'choice', 'power', label='Result axis', choices=('power', 'point'),
          choice_labels=(('power', 'Power'), ('point', 'Point number')),
          help='Abscissa of the result: the power factor, which a hysteresis loop or an S-curve visits several times, '
               "or the 1-based point number, unique per point: use 'point' for derived values with operation at and "
               'for derived curves (they sort by the abscissa and would mix the branches).',
          tip='What the horizontal axis of the plot shows. The point number keeps the branches apart when you read '
              'single values from the curve.'),
    Param('snapshots', 'choice', 'last', label='Stored fields', choices=SNAPSHOT_CHOICES,
          choice_labels=(('last', 'Last point only'), ('every_point', 'Every point')),
          help='last: field snapshots of the last converged point; every_point: one per channel and point (labels '
               'with the power; intermediate ones stop at the snapshot memory limit).',
          tip='Whether the field pictures of every power are kept, or only those of the last one.'),
)

_DESCRIPTION = (
    "Power sweep inside one nonlinear solve (pump_depleted with iteration_method 'newton'): the linear sources of one "
    'channel are scaled and every point starts from the fields of the previous one, unlike a parameter sweep, whose '
    'values start from zero fields. Result xy versus the power factor (or the point number), one sample per point in '
    'solve order: <monitor>_flux, <monitor>_mode_power_positive / _negative (W/m), <probe>_field_abs / _field_phase of '
    'the flux_monitor, mode_monitor and field_probe features, the scalars power_exchange_<channel>, '
    'power_exchange_imbalance, nonlinear_absorption, free_carrier_absorption, peak_carrier_density, and power, '
    'field_change (|dE| / |E| to the previous point), residual, newton_steps, jumped (listed: 1 where the branch ended '
    'and the point lies on another one), behind_fold (arclength); fold_powers = power factors of the folds (cubic '
    'interpolation between points; listed: those passed at jumps). A point that is not reached gives NaN and a '
    'warning; a first point that does not converge is an error. behind_fold 1 = unstable: an odd number of folds since '
    'the start, so an odd number of real growing modes, valid for the real time dynamics if the start is stable. 0 '
    'does not mean stable: self-pulsing (Hopf), modulation sidebands and other modes at frequencies that are no '
    'channel, and symmetry breaking are not detected. Every mixing channel must be fixed by the sources: a parametric '
    'oscillation without a seed leaves a free phase and a singular Jacobian. The other results, fields and scalars of '
    'the physics are those of the last converged point; its sources keep that power. Studies: '
    'nonlinear_frequency_domain; not with couplings that feed this physics back into others (their state belongs to '
    'one power).')


def _enabled_sweeps(physics_spec):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == POWER_SWEEP_FEATURE]


def _powers(values):
    """Power factors of resolved values in solve order (arclength: start, stop)."""
    if values['method'] == 'arclength':
        return float(values['start']), float(values['stop'])
    powers = tuple(float(value) for value in values['power_sweep'] or ())
    return up_and_down(powers) if values['up_and_down'] and powers else powers


def _first_input(channels):
    """Name of the first input channel (rank 0) in declared order."""
    return next(channel.name for channel in channels if channel.rank == 0)


def _apply_power_sweep(ctx, solver, feature_spec, values, selection):
    return solver.set_power_sweep(PowerSweep(
        channel=values['channel'] or _first_input(solver.channels), powers=_powers(values),
        method=values['method'], max_step=float(values['max_step']), max_points=int(values['max_points']),
        snapshots=values['snapshots']))


_SCALAR_UNITS = {'power_exchange_imbalance': '1', 'peak_carrier_density': '1/m^3'}   # the others W/m
_UNPLOTTED_SCALARS = ('iterations', 'residual')                                      # have a series of their own
_MONITOR_UNITS = {'flux': 'W/m', 'mode_power_positive': 'W/m', 'mode_power_negative': 'W/m', 'field_phase': 'rad'}


def _power_sweep_result(session, solver, sweep, feature_spec, options):
    """'xy' of the points (_DESCRIPTION): monitor series by the feature names, then the scalars and point records."""
    points = sweep.points
    if not points:
        raise ValueError(f"power sweep '{feature_spec.name}': not solved yet (run the {NONLINEAR_STUDY} study)")
    solved = next(point for point in points if point['converged'])
    series, units = {}, {}

    def add(name, values, unit):
        if name in series:
            raise ValueError(f"power sweep '{feature_spec.name}': two series named {name!r}; rename the monitor")
        series[name] = np.array([np.nan if value is None else value for value in values], dtype=np.float64)
        units[name] = unit

    monitors = {}   # id(monitor) -> feature name
    for (_, name), runtime in session.features.items():
        target = getattr(runtime, 'target', None)
        if target is not None:
            monitors[id(target)] = name
    for key, entry in solved['monitors'].items():
        monitor = solver.channel_physics[key[0]].monitors[key[1]]
        label = monitors.get(id(monitor), f'{solver.channels[key[0]].name}_monitor_{key[1] + 1}')
        for quantity in entry:
            add(f'{label}_{quantity}', [point['monitors'].get(key, {}).get(quantity) for point in points],
                _MONITOR_UNITS.get(quantity) or monitor.unit)
    for name in solved['scalars']:
        if name not in _UNPLOTTED_SCALARS:
            add(name, [point['scalars'].get(name) for point in points], _SCALAR_UNITS.get(name, 'W/m'))
    add('field_change', [point['field_change'] for point in points], '1')
    add('residual', [point['residual'] for point in points], '1')
    add('newton_steps', [point['newton_steps'] for point in points], '1')
    if sweep.method == 'arclength':
        add('behind_fold', [point['behind_fold'] for point in points], '1')
    else:
        add('jumped', [point['jumped'] for point in points], '1')
    power = np.array([point['power'] for point in points], dtype=np.float64)
    result = {'kind': 'xy', 'x': power, 'x_label': 'Power factor', 'x_unit': '1', 'y_label': 'Power',
              'series': series, 'series_units': units, 'fold_powers': np.array(sweep.fold_powers, dtype=np.float64)}
    if feature_spec.params.get('x_axis', 'power') == 'point':
        add('power', power, '1')
        result.update(x=np.arange(1.0, power.size + 1.0), x_label='Point', x_unit='1')
    return result


def _validate_power_sweep(vctx, physics_spec, feature_spec, values):
    from .definition import _model_channels, _source_channels   # definition imports this module
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if len(_enabled_sweeps(physics_spec)) > 1:
        issues.append(Issue('error', path, 'only one enabled power_sweep per physics (one power axis)'))
    if vctx.study_type != NONLINEAR_STUDY:
        issues.append(Issue('error', path, f'power_sweep runs in the {NONLINEAR_STUDY} study only, not in '
                                           f'{vctx.study_type}: disable it'))
    try:
        settings = resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                                  vctx.parameters)
    except (ValueError, KeyError, TypeError):
        settings = None   # reported by the physics validate
    if settings is not None and (settings['coupling_mode'] != 'pump_depleted'
                                 or settings['iteration_method'] != 'newton'):
        issues.append(Issue('error', path, f'power_sweep {SWEEP_NEEDS}'))
    feeding = [coupling.name for coupling in vctx.spec.couplings
               if coupling.enabled and coupling.source == physics_spec.name]
    if feeding:
        issues.append(Issue('error', path, f"coupling(s) {', '.join(feeding)} feed this physics back into another one, "
                                           'whose state would belong to the last power only: sweep the source with a '
                                           'parameter sweep instead'))
    if values['method'] == 'listed' and not values['power_sweep']:
        issues.append(Issue('error', path, 'method listed needs power_sweep, the list of power factors'))
    else:
        problem = power_list_issue(_powers(values))
        if problem:
            issues.append(Issue('error', path, problem if values['method'] == 'listed'
                                else 'start and stop must differ'))
    channels, _ = _model_channels(physics_spec, vctx.parameters)
    if not channels:
        return issues   # reported by the physics validate
    names = [channel.name for channel in channels]
    channel = values['channel'] or _first_input(channels)
    if channel not in names:
        issues.append(Issue('error', path, f"channel '{channel}' is no harmonic channel ({', '.join(names)})"))
    elif channel not in _source_channels(physics_spec):
        issues.append(Issue('error', path, f"channel '{channel}' has no enabled source to sweep"))
    return issues


def sweep_values(physics_spec, parameters):
    """Resolved values of the enabled power_sweep of a physics spec, None without one or when they do not resolve
    (estimates)."""
    for feature in _enabled_sweeps(physics_spec):
        try:
            return resolve_values(POWER_SWEEP_PARAMS, feature.params if isinstance(feature.params, dict) else {},
                                  parameters)
        except ValueError:
            return None
    return None


def sweep_work(values, evaluations, products):
    """(channel-map evaluations, Jacobian products) guess of a whole sweep, from those of its first point (one plain
    Newton solve)."""
    if values['method'] == 'arclength':
        points = min(_ARCLENGTH_POINTS_GUESS * 0.2 / float(values['max_step']), float(values['max_points']))
        return (evaluations + points * _ARCLENGTH_EVALUATIONS_GUESS, products + points * _ARCLENGTH_PRODUCTS_GUESS)
    ratio = max(len(_powers(values)) - 1, 0)
    return evaluations + ratio * _LISTED_STEPS_GUESS, products + ratio * _LISTED_STEPS_GUESS * 3


POWER_SWEEP = FeatureType(
    POWER_SWEEP_FEATURE, 'Power sweep (hysteresis, S-curve)', 'monitor', None, params=POWER_SWEEP_PARAMS,
    result_kind='xy', description=_DESCRIPTION,
    summary='Turns the power of one wave up and down, or follows the full S-shaped curve of a bistable device, and '
            'plots every monitor of the model against the power.',
    apply=_apply_power_sweep, result=_power_sweep_result, validate=_validate_power_sweep)
