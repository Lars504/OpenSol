"""The feature swing of a film seen from above: how vortices turn the direction in which the solid under it swings, over
a film at rest and in a run in time, as curves and as a table."""
import math

from ...core.constants import AZIMUTHAL_ORDER_SETTING, TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import study_duration
from ...model.schema import EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import MOTION_COUPLING, enabled, on_vibrating_solid
from .definition_vortices import MOTION_FEATURE, SWING_FEATURE, _apply_splitting, _table, _vortices

TABLE_FEATURE = 'swing_table'
_STUDIES = (EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY)
_REST_PARAMS = ('start_amplitude', 'drive_force', 'drive_frequency', 'duration')
_RUN_PARAMS = ('read_from', 'window')
_SEEN = 0.1                    # = swing.SEEN_TURN (the runtime modules load with the solver only)
_MANY_PERIODS = 2e4            # of a run in time: more than an hour or so


def _apply_swing(ctx, solver, feature_spec, values, selection):
    from .swing import Swing
    if solver.time_stepper is None:
        _apply_splitting(ctx, solver, feature_spec, values, selection)
    vortices = _vortices(solver)
    vortices.swing = Swing(solver, values)
    return vortices.swing


def _reading(solver, feature_spec):
    swing = None if solver.vortices is None else solver.vortices.swing
    reading = None if swing is None else swing.reading(solver)
    if reading is None:
        raise ResultNotSolved(f"{feature_spec.type} '{feature_spec.name}': nothing solved yet (it needs a study "
                              f"{' or '.join(_STUDIES)})")
    return reading


def _curve_text(name) -> str:
    """'splitting_expected_3' -> 'resonance 3, expected from the vortices'; the axis says what is drawn."""
    *words, number = name.split('_')
    extra = {'expected': ', expected from the vortices', 'ccw': ', counter-clockwise wave', 'cw': ', clockwise wave'}
    return f"resonance {number}{extra.get(words[-1], '')}"


def _swing_result(session, solver, swing, feature_spec, options):
    reading = _reading(solver, feature_spec)
    angles = 'direction and phase' if any(name.startswith('phase') for name in reading.series) else (
        'direction of the swing')
    return {'kind': 'xy', 'x': reading.times, 'x_label': 'Time', 'x_unit': 's', 'y_label': 'swing of the solid',
            'y_labels': {'deg': angles, '1': 'ellipse: short / long axis'},
            'series': {name: values for name, (_, values) in reading.series.items()},
            'series_units': {name: unit for name, (unit, _) in reading.series.items()},
            'series_labels': {name: _curve_text(name) for name in reading.series},
            'notes': reading.notes, 'warnings': reading.warnings}


def _table_result(session, solver, runtime, feature_spec, options):
    from .swing import COLUMNS, RUN_COLUMNS
    reading = _reading(solver, feature_spec)
    columns = COLUMNS + (RUN_COLUMNS if solver.time_stepper is not None else ())
    return _table(columns, reading.rows, notes=reading.notes, warnings=reading.warnings)


# ---- validation ----
def _solid_order(vctx, physics_spec):
    """azimuthal_order of the solid under the film (None: unknown)."""
    for coupling in vctx.spec.couplings:
        if coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == physics_spec.name:
            solid = next((other for other in vctx.spec.physics if other.name == coupling.source), None)
            values = None if solid is None else vctx.values(vctx.registry.physics_type(solid.type).settings,
                                                            solid.settings)
            return None if values is None else values.get(AZIMUTHAL_ORDER_SETTING)
    return None


def _validate_swing(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type not in _STUDIES:
        return [Issue('warning', path, f"filled only by {' and '.join(_STUDIES)} studies (this model runs "
                                       f'{vctx.study_type}): its result will be missing')]
    if not on_vibrating_solid(vctx, physics_spec):
        return [Issue('error', path, 'reads the motion of the solid under the film: add the coupling '
                                     f'{MOTION_COUPLING} from that solid to this film')]
    issues, live = [], vctx.study_type == TIME_DEPENDENT_STUDY
    if _solid_order(vctx, physics_spec) == 0:
        issues.append(Issue('error', path,
                            f'a solid that moves the same all round ({AZIMUTHAL_ORDER_SETTING} 0) has no '
                            'direction that vortices could turn: set it to 1 (a sway) or more'))
    unused = [name for name in (_REST_PARAMS if live else _RUN_PARAMS) if values[name] is not None]
    if unused:
        issues.append(Issue('error', path, f"{', '.join(unused)} belong(s) to the "
                                           f'{EIGENFREQUENCY_STUDY if live else TIME_DEPENDENT_STUDY} study: leave '
                                           f"{'it' if len(unused) == 1 else 'them'} empty in this one"
                                           + (' (the loads and signals of the run make the swing)' if live else '')))
    for feature in enabled(physics_spec, SWING_FEATURE)[1:]:
        if feature.name == feature_spec.name:
            issues.append(Issue('error', path, f'a film has one {SWING_FEATURE}: remove or disable the others'))
    duration = study_duration(vctx) if live else _rest_duration(physics_spec, path, values, issues)
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if not live and values['drive_force'] is None and values['drive_frequency'] is not None:
        issues.append(Issue('error', path, 'drive_frequency without a drive_force: type the force, or clear it'))
    if not isinstance(duration, (int, float)) or settings is None:
        return issues
    begin = values['read_from'] or 0.0
    if live and begin >= duration:
        issues.append(Issue('error', path,
                            f'read_from {begin:.4g} s is not before the end of the run ({duration:.4g} s)'))
        return issues
    span, frequency = duration - (begin if live else 0.0), float(settings['target_frequency'])
    text = (f'read over {span:.4g} s: a splitting above {_SEEN / (math.pi * span):.3g} Hz turns the swing by '
            f'{_SEEN:g} rad ({math.degrees(_SEEN):.1f} deg) and is seen, if it is also above {_SEEN:g} x the line '
            'width')
    if live and frequency > 0.0:
        text += f'; that is {span * frequency:.3g} periods at target_frequency'
    issues.append(Issue('info', path, text))
    if live and duration * frequency > _MANY_PERIODS:
        issues.append(Issue('warning', path,
                            f'the run follows {duration * frequency:.2g} periods step by step. Stop it when '
                            'the drive is over and go on in a second model: the same film with '
                            f'earlier_vortices, a {MOTION_FEATURE} with a duration and this feature '
                            f'in an {EIGENFREQUENCY_STUDY} study follow the slow turn of the swing '
                            'alone, in seconds'))
    return issues


def _rest_duration(physics_spec, path, values, issues):
    """[s] the time of the vortices over the film at rest."""
    moving = [(feature.params or {}).get('duration') for feature in enabled(physics_spec, MOTION_FEATURE)]
    given = [value for value in moving if value is not None]
    if given and values['duration'] is not None:
        issues.append(Issue('error', path, f'the {MOTION_FEATURE} feature has a duration already: clear the one here'))
    elif not given and values['duration'] is None:
        issues.append(Issue('error', path, 'has no time to run: type a duration (the vortices stay where they are), or '
                                           f'give the {MOTION_FEATURE} feature one (they move)'))
    return given[0] if given else values['duration']


def _validate_table(vctx, physics_spec, feature_spec, values):
    if enabled(physics_spec, SWING_FEATURE):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'lists what a {SWING_FEATURE} feature reads: add one')]


# ---- features ----
_COLUMN_TEXT = (
    'One row per pair of joint waves: resonance_at_rest as in vortex_splitting, frequency [Hz], solid_share; splitting '
    '[Hz] read from the turning, > 0 where the counter-clockwise wave is faster and the swing turns '
    'counter-clockwise; splitting_expected [Hz], averaged over the time in the same way, from the places of the '
    'vortices (first order in their flow); direction_turned [deg] in the plane, direction_end [deg]; ellipse_largest: '
    'short / long axis; line_width [Hz], full, from the losses; splitting_over_line_width: also the angle [rad] of m x '
    'direction by which the swing turns while '
    'it falls to 1 / e; smallest_splitting [Hz] that turns it by 0.1 rad both within the time and within that fall; '
    'resolved: yes, run too short, line too wide, joint lines not told apart (a run in time); amplitude_start, '
    'amplitude_end [m] of the long axis where the solid moves most. ')
FLAT_FEATURES = (
    FeatureType(
        SWING_FEATURE, 'Swing of the solid', 'monitor', None, result_kind='xy',
        params=(
            Param('resonance', 'int', None, label='Pair of waves', min=1, optional=True,
                  help='Number of one pair of joint waves (resonance_at_rest). Empty: every pair with more than 1 % of '
                       'its energy in the solid; in a run in time, where 1 is the line nearest the strongest, every '
                       'line above 1 % of the strongest.',
                  tip='Which of the two or more joint vibrations to show.\n\nEmpty: all that move the solid.'),
            Param('start_amplitude', 'float', None, label='Amplitude at the start', unit='m', min=0.0, optional=True,
                  help='eigenfrequency study: largest displacement of the solid at time 0. The answer is linear: only '
                       'the warning about high waves depends on it. Empty: 1 pm, with a drive 0.',
                  tip='How far the solid swings when you let it go.\n\nEmpty: one picometre, or at rest with a drive.'),
            Param('start_direction', 'float', 0.0, label='Direction at the start', unit='deg',
                  help='eigenfrequency study: from the x axis of the film, counter-clockwise.',
                  tip='Along which direction the swing begins. 0: along x.'),
            Param('drive_force', 'float', None, label='Steady force', unit='N', min=0.0, min_exclusive=True,
                  optional=True,
                  help='eigenfrequency study: amplitude of a force on the solid where it moves most, along that '
                       'motion, from time 0 on. Every pair is driven alone; what the other resonances add off their '
                       'lines is left out (response_tensor has it). Empty: the swing rings down.',
                  tip='A force that keeps the solid swinging.\n\nEmpty: it is let go and rings down.'),
            Param('drive_frequency', 'float', None, label='Frequency of the force', unit='Hz', min=0.0,
                  min_exclusive=True,
                  optional=True, help='Empty: the middle of the two waves of each pair at time 0.',
                  tip='How often the force pushes.\n\nEmpty: on resonance.'),
            Param('drive_direction', 'float', 0.0, label='Direction of the force', unit='deg',
                  help='From the x axis of the film, counter-clockwise.',
                  tip='Along which direction the force pushes.'),
            Param('duration', 'float', None, label='Duration', unit='s', min=0.0, min_exclusive=True, optional=True,
                  help='eigenfrequency study, vortices that stay: how long the swing is followed. Empty: the '
                       f'duration of the {MOTION_FEATURE} feature.',
                  tip='How long to follow the swing when the vortices do not move.\n\nEmpty: as long as the vortices '
                      'are followed.'),
            Param('read_from', 'float', None, label='Read from', unit='s', min=0.0, optional=True,
                  help='time_dependent study: what the solid does before this time is not read. Take the end of the '
                       'pulse: a drive that still acts turns the swing too. Empty: from the start.',
                  tip='Skip the time in which the solid is still being pushed.\n\nEmpty: read everything.'),
            Param('window', 'float', None, label='Window', unit='s', min=0.0, min_exclusive=True, optional=True,
                  help='time_dependent study: length of the sliding (Hann) window. Empty: 4 / the distance to the next '
                       'joint line, at least 8 periods.',
                  tip='Time over which each value is averaged.\n\nEmpty: just long enough to tell two resonances '
                      'apart.'),
            Param('both_waves', 'bool', False, label='Show both running waves',
                  help='Also draw amplitude and phase of the two waves that make up the swing, about the frequency in '
                       'the middle of them: amplitude_ccw_n, amplitude_cw_n [m], phase_ccw_n, phase_cw_n [deg].',
                  tip='A swing is two waves that run around in opposite senses. Draws each of them too.')),
        summary='How vortices turn the direction in which the solid swings, against time: a pendulum that senses them '
                'without any drive.',
        description=f'For a film seen from above on a vibrating solid ({MOTION_COUPLING}) of azimuthal_order m >= 1. '
                    'Vortices pull the two waves of a pair apart by the splitting df, so a flat swing turns by pi x '
                    'df x time / m, with the sense of the vortices. eigenfrequency study: every pair of joint waves '
                    'is let go with start_amplitude, or driven by drive_force, while the vortices stay (duration) or '
                    f'go their way ({MOTION_FEATURE} with a duration, friction, pins, pairs, removal): the slow '
                    'change of the swing alone is solved, exact in time for each recorded place, so millions of '
                    'periods cost nothing. Right while '
                    'the vortices move slowly against the distance to the next joint line (a warning where other waves '
                    'mix in) and the waves stay low. The vortices do not feel the swing. time_dependent study: the '
                    'motion of the solid in the run is read line by line through a sliding window and compared with '
                    'the vortices of that run; the error of the time steps is taken out. Series per pair n: '
                    'direction_n [deg], splitting_n [Hz] from its turning, splitting_expected_n [Hz] from the places '
                    'of the vortices, amplitude_n [m] and ellipse_n (short / long axis, > 0 counter-clockwise). An '
                    'uneven film and an ellipse in a high wave turn a swing too: warnings say when. swing_table gives '
                    'the numbers.',
        apply=_apply_swing, result=_swing_result, validate=_validate_swing, grids=(TRIANGLE_MESH,)),
    FeatureType(
        TABLE_FEATURE, 'Table of the swing', 'monitor', None, result_kind='table',
        summary='What the turning of the swing says about the vortices: splitting, angle, line width, and whether it '
                'can be seen.',
        description=_COLUMN_TEXT + 'In a time_dependent study also frequency_in_run and splitting_in_run, as the time '
                                   'steps left them: the other columns are put right.',
        apply=lambda ctx, solver, feature_spec, values, selection: None, result=_table_result, validate=_validate_table,
        grids=(TRIANGLE_MESH,)),
)
