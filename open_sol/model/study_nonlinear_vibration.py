"""The 'nonlinear_vibration' StudyType: background physics to a stationary fixed point, then every steady state of a
driven film that stretches (solve_steady_states: membrane), over the drive level at one frequency or over the frequency at
one drive level, unstable ones included; labelled snapshots of the states the setting snapshots picks. The frequencies are
typed, or detunings in linewidths from a resonance that the run finds first (resonance_window.detuned_range)."""
# A study of its own, not a setting of frequency_response: there one frequency has one state and every record (probes,
# ports, S matrix, windows, reduced sweeps) is keyed by the frequency; here one frequency or drive level has several
# states, whose number comes out of the solve, and the rows are keyed by the state.

import math

from .definition_helpers import AROUND_RESONANCE, RANGE_PARAM, START_STOP, around_resonance
from .resonance_window import WINDOW_ONLY, detuned_range, resonance_params, window_issues
from .schema import NONLINEAR_VIBRATION_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import SteadyStatesSolver
from .study import (Cancelled, LogEvent, _background_fixed_point_params, _background_stage, _count_progress,
                    _numbered_snapshots, _physics_text, _scipy_issues, _selected_physics, _solver_roles, run_clock)
from .study_frequency_response import find_window, window_physics

STUDY_NAME = NONLINEAR_VIBRATION_STUDY
SWEEP_CHOICES = ('drive', 'frequency')
LEVEL_CHOICES = ('factor', 'power')
SNAPSHOT_CHOICES = ('all', 'stable', 'folds', 'last')
_STAGE = 'Steady states'
_RESONANCE_STAGE = 'Resonance for the drive frequency'
ONSET = 0.5 * math.sqrt(3.0)   # [linewidths f / Q] above one mode of a stiffening film where two stable states can start
_TICK_UNIT = 'steady state'
_OVER_DRIVE = (('sweep', ('drive',)),)
_OVER_FREQUENCY = (('sweep', ('frequency',)),)


def _run_nonlinear_vibration(session, values, emit, control, service):
    """Background physics to a stationary fixed point, the resonance the frequencies are counted from, then the states of
    every solved physics and the snapshots."""
    runner, detuned, window = session.runner, around_resonance(values), None
    solved, background = _solver_roles(runner.physics, SteadyStatesSolver, STUDY_NAME, 'add a membrane physics',
                                       selected=_selected_physics(session))
    swept = ('drive level' if values['sweep'] == 'drive' else 'frequency')
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        (STUDY_NAME, f'the {STUDY_NAME} study feeds no vibration back into other physics'),
        f"Nonlinear vibration study: all steady states over the {swept} of {', '.join(solved)}; background physics "
        f"{', '.join(background) or 'none'}", [_RESONANCE_STAGE] * detuned + [_STAGE])
    status, n_states = stage.status, 0
    if status == 'completed' and detuned:
        window, status = find_window(
            session, solved, values, stage.stages.stage_emit(_RESONANCE_STAGE), emit, control, service,
            lambda *found: detuned_range(*found, _detunings(values)))
    if status == 'completed':
        if window is not None:
            values = {**window.values(values), 'frequency': window.frequency_start, 'resonance_window': window.record}
        try:
            status, n_states = _solve_states(session, solved, values, stage.recorder, stage.live,
                                             stage.stages.stage_emit(_STAGE), control, service)
        except Cancelled:
            status = 'cancelled'
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_states, 'tick_unit': _TICK_UNIT, 't_end': runner.t,
            'fixed_point': stage.fixed_point, **({'resonance_window': window.record} if window is not None else {})}


def _detunings(values) -> tuple:
    """(first, last) detuning [linewidths], equal in a sweep of the drive."""
    names = ('detuning', 'detuning') if values['sweep'] == 'drive' else ('detuning_start', 'detuning_stop')
    return tuple(float(values[name]) for name in names)


def _solve_states(session, solved, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the picked states; the snapshot number counts the pictures, the label names the row
    of the steady_states table."""
    picked = {}

    def solve(name, solver):
        index, start = solved.index(name), run_clock()

        def progress(fraction, label):
            emit(_count_progress(session.runner, (index + min(fraction, 1.0)) / len(solved), index, start,
                                 f'{_physics_text(session, name)}: {label}', _TICK_UNIT))
            control.checkpoint(service)   # raises Cancelled
        states = solver.solve_steady_states(values, progress)
        emit(LogEvent('info', f'{name}: {states.summary()}'))
        for text in states.notes:
            emit(LogEvent('info', f'{name}: {text}'))
        for text in states.warnings:
            emit(LogEvent('warning', f'{name}: {text}'))
        labels = states.labels()
        rows = states.pick(values['snapshots'])
        picked[name] = rows
        return [f'row {row}, {labels[row - 1]}' for row in rows]

    def select(solver, number):
        solver.select_steady_state(picked[next(name for name in solved if session.runner.physics[name] is solver)]
                                   [number - 1])

    def reselect(solver, count):
        if not count:
            return None
        select(solver, count)
        return count
    return _numbered_snapshots(session, solved, solve, select, reselect, 'steady state', _TICK_UNIT, recorder, live,
                               emit, control, service)


def swept_frequencies(values) -> tuple:
    """(lowest, highest) drive frequency [Hz] of resolved values, equal in a sweep of the drive."""
    if around_resonance(values):
        raise ValueError('the frequencies around a resonance are known in the run only')
    if values['sweep'] == 'drive':
        return float(values['frequency']), float(values['frequency'])
    listed = values['frequencies'] or (values['frequency_start'], values['frequency_stop'])
    return float(min(listed)), float(max(listed))


def _validate(vctx, values):
    issues = list(_scipy_issues(STUDY_NAME, 'sparse factorisations and the search for resonances'))

    def error(text):
        issues.append(Issue('error', ('study',), text))
    over_drive = values['sweep'] == 'drive'
    if over_drive and values['drive_levels'] and not max(values['drive_levels']) > 0.0:
        error('drive_levels holds only 0: there is one state, at rest. Add the levels of interest (the decay at rest alone: '
              'an eigenfrequency study)')
    if around_resonance(values):
        first, last = _detunings(values)
        issues += window_issues(vctx, {**values, 'frequencies': None} if over_drive else values,
                                *window_physics(vctx, STUDY_NAME), values['window_modes'],
                                'the drive frequency is counted from')
        if not over_drive and not last > first:
            error(f'detuning_stop {last:.6g} must exceed detuning_start {first:.6g} (linewidths above the resonance)')
        if last <= ONSET:
            issues.append(Issue('info', ('study',), (
                f'detuning up to {last:.4g} linewidths: one resonance of a film that stiffens has two stable states only '
                f'more than sqrt(3) / 2 = {ONSET:.3f} linewidths above it (positive detuning)')))
    elif not over_drive:
        low, high = swept_frequencies(values)
        if not values['frequencies'] and not values['frequency_stop'] > values['frequency_start']:
            error('frequency_stop must exceed frequency_start')
        elif values['frequencies'] and not high > low:
            error('frequencies needs at least two different values; one frequency: sweep drive with drive_levels')
    return issues


def _time_counts(values):
    listed = values['drive_levels'] if values['sweep'] == 'drive' else values['frequencies']
    return {'steady_states': 2 * len(listed) if listed else int(values['n_points']),
            'fixed_point_limit': int(values['max_iterations'])}


_PARAMS = (
    Param('sweep', 'choice', 'drive', label='Sweep', choices=SWEEP_CHOICES,
          choice_labels=(('drive', 'Drive level at one frequency'), ('frequency', 'Frequency at one drive level')),
          help='drive: the states over the level of all loads and incident waves at `frequency`, from zero. frequency: '
               'the states between frequency_start and frequency_stop at drive_level.',
          tip='What changes along the curve: how hard the film is driven, or the frequency it is driven at.'),
    Param('frequency', 'float', 1e6, label='Frequency', unit='Hz', min=0.0, min_exclusive=True, visible_if=_OVER_DRIVE,
          help='Drive frequency of a sweep of the drive (frequency_range resonance: detuning instead). A film '
               'stiffens as it stretches: two stable states at one '
               'drive exist above a resonance, by more than sqrt(3) / 2 of its full linewidth f / Q.',
          tip='Frequency the film is driven at. Two stable states appear a little above a resonance.'),
    Param('level_kind', 'choice', 'factor', label='Drive given as', choices=LEVEL_CHOICES,
          choice_labels=(('factor', 'Factor on the drives of the model'), ('power', 'Power coming in at the ports')),
          help='Meaning of drive_max, drive_levels and drive_level. factor: multiplies the amplitude of every load and '
               'incident wave (the power grows with its square). power [W]: that of all incident port modes together, '
               'all drives scaled together to reach it, at every frequency; it needs a port with an incident mode.',
          tip='Whether the drive level is a multiple of the loads as entered in the model, or the power in watts of the '
              'waves that come in through the ports.'),
    Param('drive_max', 'float', 1.0, label='Largest drive', unit='', min=0.0, min_exclusive=True,
          visible_if=_OVER_DRIVE,
          help='End of the curve (as level_kind says); unused with drive_levels, whose largest level ends the curve.',
          tip='The curve starts without drive and ends here. Not used when drive levels are listed.'),
    Param('drive_levels', 'float_list', None, label='Drive levels', unit='', min=0.0, optional=True,
          visible_if=_OVER_DRIVE,
          help='Report every state at exactly these levels (as level_kind says), plus the folds, in place of a curve of '
               'n_points: what the table of a gate needs. 0: a row for the film at rest (phases nan, growth_rate the '
               'decay of small vibrations); at least one level above 0.',
          tip='Drive levels at which all states are listed; 0 is the film at rest. Empty: points along the whole curve.'),
    Param('drive_level', 'float', 1.0, label='Drive level', unit='', min=0.0, min_exclusive=True,
          visible_if=_OVER_FREQUENCY, help='The fixed drive of a frequency sweep (as level_kind says).',
          tip='How hard the film is driven at every frequency.'),
    Param('frequency_start', 'float', 1e6, label='Start frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_OVER_FREQUENCY,
          help='Lower end of a frequency sweep. A resonance bent upwards beyond frequency_stop still gives all states '
               'inside the range, from both ends.',
          tip='Lowest frequency of the sweep.'),
    Param('frequency_stop', 'float', 2e6, label='Stop frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_OVER_FREQUENCY, help='Upper end of a frequency sweep.', tip='Highest frequency of the sweep.'),
    Param('frequencies', 'float_list', None, label='Frequencies', unit='Hz', min=0.0, min_exclusive=True, optional=True,
          visible_if=_OVER_FREQUENCY,
          help='Report every state at exactly these frequencies, plus the folds between the lowest and the highest of '
               'them, in place of a curve of n_points (frequency_start and frequency_stop are then unused).',
          tip='Frequencies at which all states are listed. Empty: points along the whole curve.'),
    Param('n_points', 'int', 30, label='Points per curve', min=2, max=2000,
          help='States reported per curve without a list, evenly spaced on the picture of size over drive or frequency; '
               'the folds come on top. The curve itself is followed in finer steps of its own.',
          tip='How many points of each curve go into the table.'),
    Param('search_isolated', 'bool', True, label='Look for separate curves',
          help='States of several drums, or of a frequency sweep, can lie on closed curves that no change of the drive '
               'reaches from rest. On: Newton solves from combinations of the states found and from random mixtures of '
               'the resonances, at the listed levels (at most 10 of them) or at five levels of the curve; a curve found '
               'is followed too (column curve 2, 3, ...). A good search, not a proof that nothing is missing. Off: only '
               'the curve from rest (frequency sweep: those from both ends of the range).',
          tip='Also search for states that a slow change of the drive does not reach, such as two drums where only the '
              'second one is on.'),
    Param('follow_beyond', 'float', 10.0, label='Follow beyond the end', unit='1', min=1.0, visible_if=_OVER_DRIVE,
          help='The curve is followed up to this times the power of the largest drive, since it can turn back into the '
               'range; points out there are not reported.',
          tip='How far past the largest drive power the curve is followed, in case it comes back.'),
    Param('largest_displacement', 'float', 0.0, label='Largest displacement', unit='m', min=0.0,
          help='0: no limit. An error when a state inside the range is larger: the table would miss states.',
          tip='Stops with an error when the film moves further than this. 0 means no limit.'),
    Param('state_tolerance', 'float', 1e-4, label='State tolerance', unit='1', min=0.0, min_exclusive=True, max=0.1,
          help='Largest error of every reported state, checked in the full equations on the mesh: relative correction of '
               'the displacement, and imbalance of the resonance relative to the drive (so it counts against the '
               'linewidth at any Q).',
          tip='How exactly each reported state must fulfil the equations of the film.'),
    Param('third_harmonic', 'bool', True, label='Estimate the third harmonic',
          help='Size of the vibration at three times the drive frequency, which the states leave out, for the largest '
               'state; one more factorisation. Above 5 % of the displacement a warning says so.',
          tip='Checks how much the film moves at three times the drive frequency, which this study otherwise neglects.'),
    Param('max_steps', 'int', 5000, label='Most steps per curve', min=100,
          help='Steps along one curve (cheap ones, on a small basis); an error when they do not reach the end, which says '
               'whether more steps would help.',
          tip='Upper limit on the steps along one curve.'),
    Param('snapshots', 'choice', 'all', label='Stored fields', choices=SNAPSHOT_CHOICES,
          choice_labels=(('all', 'Every state'), ('stable', 'Stable states'), ('folds', 'Switching points'),
                         ('last', 'Last state only')),
          help='States that keep a snapshot, labelled with their row of the steady_states table; folds without any fold: '
               'the last state. The table is complete either way.',
          tip='Which states keep a picture of the film.'),
    Param(RANGE_PARAM, 'choice', START_STOP, label='Drive frequency given as', choices=(START_STOP, AROUND_RESONANCE),
          choice_labels=((START_STOP, 'Frequencies in hertz'), (AROUND_RESONANCE, 'Detuning from a resonance')),
          help=f"'{START_STOP}': frequency, or frequency_start to frequency_stop, or frequencies. '{AROUND_RESONANCE}': "
               'the run first finds resonance window_mode of window_physics (same mesh, ports and static state) and '
               'drives at detuning, or detuning_start to detuning_stop, linewidths from it: a finer mesh or a changed '
               'film then keeps its place on the resonance curve. The log, the extras resonance_* of steady_states and '
               'summary resonance_window give what was found. In a sweep the same vibration is followed by its shape.',
          tip='How the drive frequency is given.\n\n'
              '- Frequencies in hertz: the values you type.\n'
              '- Detuning from a resonance: the resonance is computed first and the drive placed next to it. Best for '
              'high quality factors, where a new mesh moves the resonance by more than its width.'),
    *resonance_params(4, 'the drive frequency is counted from'),
    Param('detuning', 'float', 2.0, label='Detuning', unit='linewidths', visible_if=WINDOW_ONLY,
          help='Sweep of the drive: drive frequency minus resonance, in units of its full width at half maximum f0 / Q. '
               'Positive: above the linear resonance, the side where a film that stiffens has two stable states; for one '
               'resonance they start at sqrt(3) / 2 = 0.866.',
          tip='How far above the resonance the film is driven, in widths of the resonance peak. Two stable states need '
              'more than 0.87; negative values lie below the resonance.'),
    Param('detuning_start', 'float', -5.0, label='Start detuning', unit='linewidths', visible_if=WINDOW_ONLY,
          help='Sweep of the frequency: its lower end, counted like detuning.',
          tip='Lowest frequency of the sweep, in widths of the resonance peak from the resonance.'),
    Param('detuning_stop', 'float', 10.0, label='Stop detuning', unit='linewidths', visible_if=WINDOW_ONLY,
          help='Sweep of the frequency: its upper end, counted like detuning.',
          tip='Highest frequency of the sweep, in widths of the resonance peak from the resonance.'),
    *_background_fixed_point_params('the vibration is computed'),
)
_DESCRIPTION = (
    'Every steady vibration of a film that stretches (membrane with sheet_youngs_modulus and plate_poisson_ratio) under '
    'its loads and incident port waves at one frequency, found directly: no time steps, so a drum of any Q costs the same. '
    'w = Re(W e^(j omega t)); the tension of the stretching follows W at 0 and 2 omega (a relaxed in-plane problem, no '
    'uniform-strain model, any number of drums and modes). Under an electrode or a static_pressure: about the rest shape, to the '
    'third order in w. The third harmonic of w is left out and its size estimated. '
    'The solution curve is followed from zero drive through its folds; each state reports whether it is stable and its '
    'growth rate, from the eigenvalues of the linearised film in the frame of the drive, not from the slope of the curve. '
    'Results: the steady_states feature (one row per state; switch-on and switch-off power); one snapshot per chosen '
    'state. frequency_range resonance finds the resonance on the same mesh first and drives a given number of linewidths '
    'from it. Growth rates describe disturbances slow against the drive, within 10 % of its frequency; self-pulsing is '
    'reported where it starts. With a symmetry feature only states and disturbances of that symmetry are found. Ends with '
    'an error, not with a short table, when a curve cannot be followed to its end. For the way from one state to another in '
    'time: time_dependent.')


def register(registry):
    """Register the 'nonlinear_vibration' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Nonlinear vibration',
        summary='Finds all steady vibrations of a strongly driven film, stable or not, and the drive at which it switches '
                'between them.',
        description=_DESCRIPTION, params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_nonlinear_vibration,
        validate=_validate, supports_solved_physics=True, time_counts=_time_counts,
        feedback_alternative='the nonlinear vibration study feeds no solution back into other physics',
        solver_protocols=(SteadyStatesSolver,)))
