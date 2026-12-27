"""The superfluid film at finite wave heights: the time-dependent study of the full film (settings, pressure and heat
signals, initial states, records) and the table of how the frequency of a wave shifts with its height."""
# Runtime: nonlinear.FilmTimeStepper, installed by set_up in a time-dependent study only (solver.time_stepper is None
# otherwise and the features of such a run do nothing), and mode_nonlinearity.ModeNonlinearity. All of it works on every
# kind of film space; profile_history alone needs the arc length of a line or an outline.
import math

import numpy as np

from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import plain_number, preview_selection_mask, study_duration, validate_points_inside
from ...model.expressions import ExpressionError
from ...model.geometry import preview_pixel_centers
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from ..acoustics.signals import SIGNAL_KINDS, Signal
from .definition_common import (_LOAD_PARAMS, _PART_PARAM, DAMPING_FEATURE, EIGEN_STUDIES, EVAPORATION_FEATURE,
                                FILM_FEATURE, FILM_GRIDS, FILM_TEMPERATURE_FEATURE, FILM_TYPE_NAME, HELD_EDGE_FEATURE,
                                _expected_film, at_points, enabled, helium_state, point_row, study_values)
from .definition_vortices import FLOW_FEATURES, MOTION_FEATURE

SIGNAL_FEATURE, WARMING_FEATURE = 'pressure_signal', 'heat_signal'
INITIAL_FEATURE, MODE_FEATURE = 'initial_thickness', 'initial_mode'
POINT_HISTORY_FEATURE, PROFILE_HISTORY_FEATURE = 'thickness_history', 'profile_history'
ENERGY_HISTORY_FEATURE, SHIFT_FEATURE = 'energy_history', 'mode_nonlinearity'
STUDIES = (TIME_DEPENDENT_STUDY,)
NOT_ON_SURFACES = (PROFILE_HISTORY_FEATURE,)
# what sets the film moving in a run in time
_MOVING = (SIGNAL_FEATURE, WARMING_FEATURE, INITIAL_FEATURE, MODE_FEATURE, MOTION_FEATURE)

_IN_TIME = 'time-dependent study, '
SCALARS = {
    'wave_energy': _IN_TIME + 'energy of the film above rest [J] (1D: J/m)',
    'wave_kinetic_energy': _IN_TIME + 'its kinetic part [J]',
    'largest_rise': _IN_TIME + 'largest thickness change now [m]',
    'largest_dip': _IN_TIME + 'smallest (most negative) thickness change now [m]',
    'drive_work': _IN_TIME + 'work done on the film since the start [J]',
    'damping_loss': _IN_TIME + 'energy lost to linear_damping since the start [J]',
    'evaporated_mass': _IN_TIME + 'helium that evaporated less what condensed since the start [kg]; 0 without evaporation',
    'evaporation_energy': _IN_TIME + 'wave energy that left with it [J]; negative: the waves gained',
    'evaporation_heat': _IN_TIME + 'heat that evaporation and the gas took from the film since the start [J]; whatever '
                                   'warms the film must bring it'}

SETTINGS = (
    Param('time_step', 'float', None, label='Time step', unit='s', min=0.0, min_exclusive=True, optional=True,
          help='Longest step of a time_dependent study. Empty: 1/20 of the period of a wave 8 quadratic (16 linear) elements '
               'long, shorter where a pressure_signal or heat_signal needs it. The step is implicit and stable at any '
               'length; a wave of angular frequency omega runs late by the share (omega x step)^2 / 12 (0.8 % at 20 steps '
               'per period), without losing height. On a fine mesh the automatic step follows ripples you may not care '
               'about: type 1/40 of the period of the waves of interest then.',
          tip='How finely a time-dependent run steps. Used by no other study.\n\nEmpty: chosen from the mesh. Halve it to '
              'check a result.'),
    Param('time_tolerance', 'float', None, label='Error per time step', unit='1', min=0.0, min_exclusive=True, max=0.1,
          optional=True,
          help='Empty: every step has the full length and is halved only when it does not solve. A number: also halved until '
               'the estimated error of one step, relative to the largest wave so far, is below it (1e-5 is strict), for '
               'pulses and steep fronts that come and go.',
          tip='Leave empty for steps of one length.\n\nA small number such as 1e-5 shortens the steps while something fast '
              'happens.'),
)


def set_up(ctx, solver, physics_spec, values) -> None:
    """The time stepper of a time-dependent run."""
    if ctx.study_type == TIME_DEPENDENT_STUDY:
        from .nonlinear import install
        install(solver, time_step=values['time_step'], time_tolerance=values['time_tolerance'])


# ---- drives and initial states ----
def _signal(values) -> Signal:
    return Signal(values['signal'], 1.0, values['frequency'], values['delay'], values['width'], values['cycles'])


def _pattern(ctx, values, selection, axes, field):
    """nonlinear.SignalPattern of a source feature: field(solver, points) x its time signal on the selected objects."""
    from .nonlinear import SignalPattern
    return SignalPattern(_signal(values), field, ctx.domain_mask(selection.entities),
                         [float(values[f'travel_speed_{axis}']) for axis in axes])


def _apply_signal(axes):
    def apply(ctx, solver, feature_spec, values, selection):
        if solver.time_stepper is None:
            return None
        from .nonlinear import signal_step

        def potential(solver, points):
            return (at_points(ctx, values['pressure'], points) / solver.helium.density
                    + at_points(ctx, values['potential'], points))
        pattern = _pattern(ctx, values, selection, axes, potential)
        solver.time_stepper.add_drive(feature_spec.name, pattern, signal_step(pattern.signal))
        return None
    return apply


def _apply_heat_signal(axes):
    def apply(ctx, solver, feature_spec, values, selection):
        if solver.time_stepper is None:
            return None
        from .nonlinear import signal_step
        from .warming import FilmWarming
        pattern = _pattern(ctx, values, selection, axes,
                           lambda solver, points: at_points(ctx, values['temperature_change'], points))
        heat, drive = solver.film_heat, lambda solver, space, time: None       # the first feature acts for all of them:
        if heat.warming is None:                                               # temperatures add up, potentials do not
            duration = study_values(ctx.spec, ctx.registry, ctx.parameters)['duration']
            heat.warming = drive = FilmWarming(heat.temperature, duration)
        heat.warming.add(feature_spec.name, pattern)
        solver.time_stepper.add_drive(feature_spec.name, drive, signal_step(pattern.signal))
        return None
    return apply


def _apply_initial_thickness(ctx, solver, feature_spec, values, selection):
    if solver.time_stepper is None:
        return None

    def state(solver, space):
        points = space.dof_points[None]                                                         # (1, n_dofs, d)
        eta = np.array(at_points(ctx, values['thickness_change'], points)[0])
        if values['keep_volume']:
            weights = space.load(1.0)
            eta -= (space.component_sums(weights * eta) / space.component_sums(weights))[space.component_of_dof]
        return eta, at_points(ctx, values['velocity_potential'], points)[0]
    solver.time_stepper.add_initial(feature_spec.name, state)
    return None


def _apply_initial_mode(ctx, solver, feature_spec, values, selection):
    if solver.time_stepper is None:
        return None
    number, turn = int(values['mode_number']), complex(math.cos(math.radians(values['phase'])),
                                                       math.sin(math.radians(values['phase'])))

    def state(solver, space):
        from .modes import solve_film_modes
        modes = solve_film_modes(solver.new_film(terms=False), solver.target_frequency, number).modes
        if len(modes) < number:
            raise ValueError(f"{solver.label}: '{feature_spec.name}' asks for wave {number}, but only {len(modes)} exist on "
                             'this mesh')
        mode = sorted(modes, key=lambda mode: abs(mode.frequency - solver.target_frequency))[number - 1]
        size = float(values['amplitude']) * turn
        return np.real(size * mode.eta), np.real(size * mode.velocity_potential)
    solver.time_stepper.add_initial(feature_spec.name, state)
    return None


# ---- records ----
def _recorded(record, feature_spec) -> dict:
    if record is None or not record.times:
        raise ResultNotSolved(f"{feature_spec.type} '{feature_spec.name}': recorded by a {TIME_DEPENDENT_STUDY} study only, "
                              'and none has run')
    return record.result()


def _history_result(session, solver, record, feature_spec, options):
    return _recorded(record, feature_spec)


def _apply_point_history(ctx, solver, feature_spec, values, selection):
    if solver.time_stepper is None:
        return None
    from .nonlinear import PointHistory
    return solver.time_stepper.add_record(PointHistory(point_row(ctx, feature_spec, selection.objects[0])))


def _apply_profile_history(ctx, solver, feature_spec, values, selection):
    if solver.time_stepper is None:
        return None
    from .nonlinear import ProfileHistory
    duration = study_values(ctx.spec, ctx.registry, ctx.parameters)['duration']
    return solver.time_stepper.add_record(ProfileHistory(values['part'], values['count'], duration))


def _apply_energy_history(ctx, solver, feature_spec, values, selection):
    if solver.time_stepper is None:
        return None
    from .nonlinear import EnergyHistory
    return solver.time_stepper.add_record(EnergyHistory('J/m' if ctx.spec.dimensions == 1 else 'J'))


# ---- shift with the amplitude ----
class _Shifts:
    """What the last resonance solve gave."""

    def __init__(self):
        self.solve, self.rows, self.notes = None, [], []

    def observe(self, solver, eigen_solve) -> None:
        from .mode_nonlinearity import ModeNonlinearity
        work = ModeNonlinearity(solver)
        try:
            self.rows, self.notes = work.shifts(eigen_solve)
        finally:
            work.release()
        self.solve = eigen_solve


def _apply_shifts(ctx, solver, feature_spec, values, selection):
    record = _Shifts()
    solver.add_mode_observer(feature_spec.name, record.observe)
    return record


_SHIFT_PARTS = (('shift', 'Hz/m^2'), ('relative_shift', '1'), ('shift_per_phonon', 'Hz'), ('second_harmonic', '1'),
                ('amplitude_limit', 'm'))


def _shift_result(session, solver, record, feature_spec, options):
    if record.solve is None or record.solve is not solver.eigen_solve:
        raise ResultNotSolved(f"{SHIFT_FEATURE} '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    columns = [('resonance_number', '1'), ('frequency', 'Hz')]
    columns += [(f'{wave}_{name}', unit) for wave in ('standing', 'travelling') for name, unit in _SHIFT_PARTS]
    rows = []
    for resonance, shifts in zip(record.solve.resonances, record.rows):
        row = [resonance.number, resonance.frequency]
        for shift in shifts:
            row += ([math.nan] * len(_SHIFT_PARTS) if shift is None else
                    [shift.per_square, shift.relative, shift.kerr, shift.second_harmonic, shift.amplitude_limit])
        rows.append(row)
    return {'kind': 'table', 'columns': [name for name, _ in columns], 'units': [unit for _, unit in columns],
            'rows': rows, 'azimuthal_order': solver.azimuthal_order, 'warnings': list(record.notes)}


# ---- validation ----
def _validate_in_time(vctx, physics_spec, feature_spec, values):
    """Drives and initial states."""
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        return []
    return [Issue('info', feature_path(physics_spec, feature_spec),
                  f'has no effect in this study: it moves the film in a {TIME_DEPENDENT_STUDY} study')]


def _uniform_issues(values, names, what, path) -> list:
    """A pattern that travels but looks the same everywhere."""
    if (all(isinstance(values[name], (int, float)) for name in names)
            and any(values[name] for name in values if name.startswith('travel_speed_'))):
        return [Issue('warning', path, f'a uniform {what} looks the same when it travels: write it as an expression of '
                                       'the coordinates, e.g. a gaussian in x')]
    return []


def _validate_signal(vctx, physics_spec, feature_spec, values):
    issues, path = _validate_in_time(vctx, physics_spec, feature_spec, values), feature_path(physics_spec, feature_spec)
    if values['pressure'] in (0, 0.0) and values['potential'] in (0, 0.0):
        issues.append(Issue('warning', path, 'pressure and potential are both 0: it pushes nothing'))
    return issues + _uniform_issues(values, ('pressure', 'potential'), 'pressure', path)


def _expected_changes(vctx, physics_spec, feature_spec, change):
    """[lowest, highest] typed temperature change [K] on the film, from the drawing; None where the drawing does not show
    the film points (outlines, surfaces) or the change travels."""
    number = plain_number(change, vctx.parameters)
    if number is not None:
        return [number]
    drawing = vctx.material_map() if physics_spec.type == FILM_TYPE_NAME else None
    masks = [] if drawing is None else [preview_selection_mask(vctx, feature.selection) for feature
                                        in (feature_spec, *enabled(physics_spec, FILM_FEATURE))]
    if len(masks) < 2 or any(mask is None for mask in masks):
        return None
    here = masks[0] & np.logical_or.reduce(masks[1:])
    if not here.any():
        return None
    image, _, extent = drawing
    centres = np.stack(np.meshgrid(*preview_pixel_centers(extent, image.shape), indexing='ij'), axis=-1)
    try:
        values = at_points(vctx, change, centres)[here]
    except ExpressionError:                                         # reported at the parameter
        return None
    return [float(values.min()), float(values.max())]


def _validate_heat_signal(vctx, physics_spec, feature_spec, values):
    """What a run would refuse or warn of (warming.FilmWarming.judge), as far as the drawing tells."""
    issues, path = _validate_in_time(vctx, physics_spec, feature_spec, values), feature_path(physics_spec, feature_spec)
    change = values['temperature_change']
    if change in (0, 0.0):
        return issues + [Issue('warning', path, 'temperature_change is 0: it moves nothing')]
    issues += _uniform_issues(values, ('temperature_change',), 'temperature', path)
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    duration = study_duration(vctx) if vctx.study_type == TIME_DEPENDENT_STUDY else None
    if settings is None or not duration or any(values[name] for name in values if name.startswith('travel_speed_')):
        return issues
    changes = _expected_changes(vctx, physics_spec, feature_spec, change)
    if changes is None:
        return issues
    from .warming import expected_verdict
    expected = (None if enabled(physics_spec, EVAPORATION_FEATURE)                          # computed, not estimated
                else _expected_film(vctx, physics_spec, settings))
    refused, notes = expected_verdict(float(settings['temperature']), changes, _signal(values), float(duration),
                                      expected, helium_state(settings).density)
    return issues + ([Issue('error', path, refused)] if refused else
                     [Issue('warning', path, text) for _, text in notes])


def _validate_initial(vctx, physics_spec, feature_spec, values):
    issues = _validate_in_time(vctx, physics_spec, feature_spec, values)
    if values['thickness_change'] in (0, 0.0) and values['velocity_potential'] in (0, 0.0):
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            'thickness change and velocity potential are both 0: the film starts at rest'))
    return issues


def _validate_history(vctx, physics_spec, feature_spec, values):
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values) if feature_spec.selection else []
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            f'records the {TIME_DEPENDENT_STUDY} study only (this model runs {vctx.study_type}): its result '
                            'will be missing'))
    return issues


def _validate_profile_history(vctx, physics_spec, feature_spec, values):
    if physics_spec.type == FILM_TYPE_NAME and vctx.spec.dimensions != 1:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f'a film on a plane has no single line to plot along: use {POINT_HISTORY_FEATURE} at points, or the '
                      'film_eta fields of the snapshots')]
    return _validate_history(vctx, physics_spec, feature_spec, values)


def _validate_shifts(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type not in EIGEN_STUDIES:
        return [Issue('warning', path, f"filled only by {' and '.join(EIGEN_STUDIES)} studies (this model runs "
                                       f'{vctx.study_type}): its result will be missing')]
    issues = [Issue('error', path, f"is computed for a film without damping and flow: disable '{feature.name}' "
                                   f'({feature.type}), or this feature. Weak damping does not change the shift')
              for feature in enabled(physics_spec, DAMPING_FEATURE, FILM_TEMPERATURE_FEATURE, *FLOW_FEATURES)]
    return issues + [Issue('error', path, f"cannot tell what the motion of twice the frequency does at '{feature.name}' "
                                          f'({HELD_EDGE_FEATURE}): draw the whole film without it')
                     for feature in enabled(physics_spec, HELD_EDGE_FEATURE)]


def validate(vctx, physics_spec, values) -> list:
    """What a time-dependent run needs."""
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        return []
    path, issues = ('physics', physics_spec.name), []
    if int(values.get('azimuthal_order') or 0):
        issues.append(Issue('error', path, 'a time-dependent study needs azimuthal_order 0: waves of finite height mix the '
                                           'orders around the axis. Use the planar film type for waves around a disk'))
    if not enabled(physics_spec, *_MOVING):
        issues.append(Issue('warning', path, 'nothing sets the film moving: add a '
                                             f'{SIGNAL_FEATURE}, {WARMING_FEATURE}, {INITIAL_FEATURE} or '
                                             f'{MODE_FEATURE} feature'))
    return issues


# ---- features ----
_FREQUENCY = (('signal', ('ricker', 'sine', 'tone_burst')),)
_LATE = (('signal', ('gaussian_pulse', 'ricker')),)


def _signal_params(what, axes) -> tuple:
    """Time signal and travel of a source whose pattern is called `what`."""
    return (
        Param('signal', 'choice', 'gaussian_pulse', label='Time signal', choices=SIGNAL_KINDS,
              choice_labels=(('gaussian_pulse', 'Gaussian pulse'), ('ricker', 'Ricker pulse (no mean push)'),
                             ('sine', 'Sine from the start on'), ('tone_burst', 'Tone burst')),
              help=f'Factor s(t) of the {what}: gaussian_pulse exp(-((t - delay) / width)^2); ricker (1 - 2 u^2) '
                   'exp(-u^2), u = pi f (t - delay); sine sin(2 pi f t) from t = 0 on; tone_burst sin(2 pi f t) '
                   'sin^2(pi t / T) for T = cycles / f.',
              tip=f'How the {what} varies in time.'),
        Param('frequency', 'float', 1e5, label='Frequency', unit='Hz', min=0.0, min_exclusive=True,
              visible_if=_FREQUENCY, help='Of the sine or burst; peak of the spectrum of a Ricker pulse.',
              tip='Oscillations per second. A 10 nm film on glass answers at 0.1 MHz with waves about 28 '
                  'micrometres long.'),
        Param('width', 'float', 2e-6, label='Pulse width', unit='s', min=0.0, min_exclusive=True,
              visible_if=(('signal', ('gaussian_pulse',)),), help='Half width at 1/e of the pulse.',
              tip='Half the duration of the pulse.'),
        Param('delay', 'float', 8e-6, label='Delay', unit='s', min=0.0, visible_if=_LATE,
              help='Time of the peak. Below about 4 widths (Ricker: 1.5 / f) the pulse starts with a jump.',
              tip='When the push is strongest, after the start of the run.'),
        Param('cycles', 'float', 5.0, label='Cycles', unit='1', min=0.0, min_exclusive=True,
              visible_if=(('signal', ('tone_burst',)),), help='Length of the burst in periods.',
              tip='Number of oscillations in the burst.'),
        *(Param(f'travel_speed_{axis}', 'float', 0.0, label=f'Travel speed {axis}', unit='m/s',
                help=f'The {what} pattern p(x, y) moves with this velocity: p(position - speed x t) acts at time t, '
                     'inside the selected objects. Near the speed of third sound it pushes one wave all the way.',
                tip='Makes the pattern run along the film. 0: it stays.') for axis in axes))


def _signal_features(axes) -> tuple:
    """pressure_signal and heat_signal of a film type whose drawing has these axes."""
    return (
        FeatureType(
            SIGNAL_FEATURE, 'Pressure pulse or signal', 'source', 'domain',
            params=(*_LOAD_PARAMS, *_signal_params('pressure', axes)),
            summary='A push on the film surface in time: a pulse, a sine, a burst or a pattern that runs along the '
                    'film.',
            description='Pressure [Pa] and / or potential per mass [m^2/s^2] on the film of the selected objects times '
                        'the time signal, taken at the middle of every time step. A uniform one over a whole closed film '
                        'moves nothing. Used by the time_dependent study.',
            apply=_apply_signal(axes), validate=_validate_signal, grids=FILM_GRIDS),
        FeatureType(
            WARMING_FEATURE, 'Heat pulse or signal', 'source', 'domain',
            params=(Param('temperature_change', 'float', 0.01, label='Temperature change', unit='K', field_dependent=True,
                          help='Of the film against the temperature setting of the physics, times the time signal; may '
                               'depend on x, y (r, z; 3D: x, y, z), e.g. a warm spot '
                               '0.05*exp(-((x-50e-6)**2+(y-50e-6)**2)/5e-6**2). The film must stay between 0 and 2.17 K.',
                          tip='How much warmer the film gets, for example under a laser spot. Helium flows to the warm '
                              'place.'),
                    *_signal_params('temperature', axes)),
            summary='Warms a spot of the film for a while, as a laser pulse does: helium flows to the warm place '
                    '(fountain effect) and waves run away from it.',
            description='The film has the temperature setting + temperature_change x time signal, whatever it does. That '
                        'acts as the potential per mass -int s dT [m^2/s^2] with the entropy s of bulk helium-4 (52 '
                        'J/(kg K) at 1.2 K, 6.9 T^3 below 0.5 K), integrated because s rises steeply. A lasting change '
                        'dT makes the film thicker by about s dT / f, f = 3 alpha_vdw / h^4; a uniform one over a whole '
                        'closed film moves nothing. The temperatures of several such features add up. The work is '
                        'booked as that of a pressure. With another entropy: type potential = -(int s dT) in a '
                        'pressure_signal. Evaporation takes helium away at the warm place (50 mK above 0.65 K a 10 nm '
                        'film within 1 ms, above 1 K within 20 us): add an evaporation feature to compute it. The gas is '
                        'then a reservoir that stays at the pressure and temperature of the film at rest, and the film no '
                        'longer keeps its volume. The lower superfluid fraction at the warm place is left out. The run '
                        'estimates what is left out and warns from 3 % on. The temperature is typed, not solved: how much '
                        'heat it takes and how the wave itself warms the film are not in it. Used by the time_dependent '
                        'study.',
            apply=_apply_heat_signal(axes), validate=_validate_heat_signal, grids=FILM_GRIDS))


FLAT_FEATURES = AXISYMMETRIC_FEATURES = _signal_features(('x', 'y'))
SURFACE_FEATURES = _signal_features(('x', 'y', 'z'))
FEATURES = (
    FeatureType(
        INITIAL_FEATURE, 'Initial thickness', 'domain_condition', None,
        params=(Param('thickness_change', 'float', 0.0, label='Thickness change', unit='m', field_dependent=True,
                      help='Added to the film at rest at t = 0; may depend on x, y (r, z; 3D: x, y, z), e.g. '
                           '1e-9*exp(-((x-50e-6)/3e-6)**2). It must leave some film everywhere.',
                      tip='The bump or dip the film starts with, for example a gaussian.'),
                Param('velocity_potential', 'float', 0.0, label='Velocity potential', unit='m^2/s', field_dependent=True,
                      help='phi at t = 0, the helium flows with v = grad phi. 0: the film starts from standing still, a bump '
                           'then splits into two waves. A wave eta(x - c t) alone: d phi / dx = c eta / d in small '
                           'waves of a superfluid fraction 1.',
                      tip='Starting flow of the helium. 0: it stands still at first.'),
                Param('keep_volume', 'bool', True, label='Keep the volume',
                      help='Subtracts the mean of the thickness change on every film part, so the film holds as much helium '
                           'as at rest. Off: the change is taken as written and adds or removes helium.',
                      tip='The helium of a bump then comes from the rest of the film.')),
        summary='Starts a time-dependent run from a film that is thicker or thinner in places.',
        description='h = film at rest + thickness_change at t = 0. Several such features and initial_mode add up.',
        apply=_apply_initial_thickness, validate=_validate_initial, grids=FILM_GRIDS),
    FeatureType(
        MODE_FEATURE, 'Initial wave', 'domain_condition', None,
        params=(Param('amplitude', 'float', 1e-10, label='Amplitude', unit='m', min=0.0, min_exclusive=True,
                      help='Largest thickness change of the wave.', tip='Height of the starting wave. Keep it below the film '
                                                                       'thickness.'),
                Param('mode_number', 'int', 1, label='Wave number in the list', min=1, max=200,
                      help='Of the resonances of small waves, nearest target_frequency first (0: lowest first), as an '
                           'eigenfrequency study lists them; without damping and flow.',
                      tip='1 is the wave nearest to the target frequency of the physics, or the lowest one.'),
                Param('phase', 'float', 0.0, label='Phase', unit='deg',
                      help='0: largest height, no flow; 90: flat film, largest flow (thickness ~ cos(omega t + phase)).',
                      tip='Where in its oscillation the wave starts.')),
        summary='Starts a time-dependent run with one resonance of the film at a given height.',
        description='The shape of a small wave. At a height that is not small against the film its overtones follow within a '
                    'few periods; compare with the mode_nonlinearity table.',
        apply=_apply_initial_mode, validate=_validate_in_time, grids=FILM_GRIDS),
    FeatureType(
        POINT_HISTORY_FEATURE, 'Thickness over time', 'probe', 'point', object_kinds=('point',), max_entities=1,
        result_kind='timeseries',
        summary='Records the thickness of the film at a point after every time step.',
        description='values: thickness change against the film at rest [m]; thickness: h [m]. The point must lie on the film. '
                    'Its Fourier transform shows the frequencies in the film.',
        apply=_apply_point_history, result=_history_result, validate=_validate_history, grids=FILM_GRIDS),
    FeatureType(
        PROFILE_HISTORY_FEATURE, 'Profiles over time', 'monitor', None, result_kind='xy',
        params=(_PART_PARAM, Param('count', 'int', 10, label='Number of profiles', min=1, max=200,
                                   help='Besides the one at the start, spread evenly over the duration.',
                                   tip='How many curves to record.')),
        summary='The thickness change along the film at several times of the run, one curve each.',
        description='Exact nodal values against arc length [m] for one film part (1D models and outlines); a series per time.',
        apply=_apply_profile_history, result=_history_result, validate=_validate_profile_history, grids=FILM_GRIDS),
    FeatureType(
        ENERGY_HISTORY_FEATURE, 'Energy over time', 'monitor', None, result_kind='timeseries',
        summary='Energy of the waves after every time step, where it is stored, and how well energy and volume are kept.',
        description='values: energy above the film at rest [J] (a 1D model: J/m); kinetic, attraction (van der Waals) and '
                    'tension (surface) add up to it; work of the pressures, loss to linear_damping: total - start = work - '
                    'loss up to the solver tolerance; volume_change [m^3] since the start (0 up to roundoff). With '
                    'evaporation: evaporated_mass [kg] = - density x volume_change, evaporation_energy [J] that left with '
                    'it (total - start = work - loss - evaporation_energy) and evaporation_heat [J] taken from the film. A 3D '
                    'model with mirror planes: of the drawn part.',
        apply=_apply_energy_history, result=_history_result, validate=_validate_history, grids=FILM_GRIDS),
    FeatureType(
        SHIFT_FEATURE, 'Frequency shift with height', 'monitor', None, result_kind='table',
        summary='How much the frequency of each wave shifts when the wave gets higher, and by how much one phonon shifts it.',
        description='Eigenfrequency study; second order in the amplitude, from the static bend and the overtone each wave '
                    'drives. Per resonance (resonance_number, frequency [Hz]) and wave (standing; travelling: running '
                    'around, for a pair of waves of one frequency or an outline of order >= 1; nan without one): shift '
                    '[Hz/m^2] x (largest thickness change)^2 '
                    'is the change of the frequency, relative_shift = shift x (mean thickness)^2 / frequency, '
                    'shift_per_phonon [Hz] (Kerr rate / 2 pi, also the difference between the first two transitions; a 1D '
                    'model: of a strip 1 m wide, divide by the width in m), second_harmonic = overtone height x thickness '
                    '/ amplitude^2, amplitude_limit [m] up to which second order is meant to hold (its part of the wave is '
                    'then 10 %). Where twice the frequency is a resonance as well (long waves on a strip), no such shift '
                    'exists: nan and a warning. The standing row is the wave as listed; damping, flow and held_edge are '
                    'refused. Costs about two more solves per wave.',
        apply=_apply_shifts, result=_shift_result, validate=_validate_shifts, grids=FILM_GRIDS),
)
