"""Features of the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra) that superpose the modes
of an eigenfrequency study: random_vibration (RMS and expected peaks under a power spectral density) and shock_response
(peaks under a base pulse or a response spectrum): params, apply, results, validation, memory (runtime:
random_vibration.py, shock_spectrum.py, modal_superposition.py)."""
import numpy as np

from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import is_axisymmetric
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_common import _solid_settings
from .definition_rotating_frame import (displacement_dofs, modal_study_warning, one_per_solid, refusal_issues,
                                        symmetry_axes)
from .modal_superposition import LOW_MASS_FRACTION, MODAL_FIELD_INFOS, RANDOM_PREFIX, SHOCK_PREFIX, quantity_names
from .random_vibration import BASE_ACCELERATION, LOADS, STANDARD_GRAVITY, checked_density
from .shock_spectrum import (ABSOLUTE_SUM, COMBINATIONS, CQC, MAXIMAX, SPECTRUM_KINDS, SRSS, checked_pulse,
                             half_sine_pulse)

RANDOM_VIBRATION, SHOCK_RESPONSE = 'random_vibration', 'shock_response'
_AXES = 'xyz'
_REFUSED = ('piezoelectric', 'geometric_nonlinearity', 'periodic_x', 'periodic_y', 'periodic_z')
_G, _SI = 'g', 'm_s2'
_HALF_SINE, _TABLE, _SPECTRUM = 'half_sine', 'table', 'spectrum'
_PEAKS, _MODES, _CURVE = 'peaks', 'modes', 'spectrum'
_UNIT_FACTORS = {_G: STANDARD_GRAVITY, _SI: 1.0}

_MODES_TEXT = (
    'Superposes the undamped modes of the eigenfrequency study with one damping ratio, so solve the modes from the '
    'lowest one on (target_frequency 0 or a low target). The supports move together with the base; displacements are '
    'relative to them. What the modes that were not solved would add is missing: the table gives mass_fraction, the '
    f'share of the mass (effective modal masses along the direction) the used modes carry, and warns below '
    f'{100.0 * LOW_MASS_FRACTION:g} %. ')
_LIMITS_TEXT = (' Linear solid (no geometric_nonlinearity); not with material damping (mechanical_loss_factor), '
                'elastic PML, periodic axes, piezoelectric, guided or azimuthal modes, generalized plane strain or '
                'free rigid motions. Re-entrant corners and clamped edges are singular: the largest '
                'stress there grows with refinement, so use points away from them.')


# ---- params ----
def _direction_params(dimensions, visible) -> tuple:
    return tuple(Param(f'direction_{axis}', 'float', 1.0 if axis == _AXES[dimensions - 1] else 0.0,
                       label=f'Direction {axis}', unit='1', visible_if=visible,
                       help=f'{axis} component of the direction the base moves in (any length, it is normalised).',
                       tip=f'Direction of the shaking: its share along {axis}.') for axis in _AXES[:dimensions])


_DAMPING = Param('damping_ratio', 'float', 0.01, label='Damping ratio', unit='1', min=1e-6, max=0.99,
                 help='Damping ratio zeta of every mode (1 = critical; quality factor Q = 1 / (2 zeta)). RMS values at '
                      'a resonance grow as 1 / sqrt(zeta). The default is a placeholder.',
                 tip='How strongly the vibrations are damped, as a fraction of critical damping. Typical assemblies: '
                     '0.01 to 0.05; small silicon parts in vacuum far less.')


def _points_param(dimensions) -> Param:
    axes = _AXES[:dimensions]
    return Param('points', 'table', None, label='Report points', optional=True,
                 columns=tuple((axis, 'm') for axis in axes),
                 help=f"Rows of {', '.join(axes)}: the table reports the solid's mesh node (element corner or edge "
                      'middle) nearest to each. Empty: only the places of the largest displacement and stress.',
                 tip='Positions you want numbers for. The place of the largest displacement and of the largest stress '
                     'are always listed.')


def _random_params(dimensions) -> tuple:
    base = (('excitation', (BASE_ACCELERATION,)),)
    return (
        Param('excitation', 'choice', BASE_ACCELERATION, label='What is random', choices=(BASE_ACCELERATION, LOADS),
              choice_labels=((BASE_ACCELERATION, 'Acceleration of the base'), (LOADS, 'The loads of the solid')),
              help='base_acceleration: the supports shake with this acceleration density along the direction. loads: '
                   'every load of this solid (tractions, pressures, body_force, acceleration_load) is multiplied by '
                   'one random factor s(t) of zero mean whose density the table gives in 1/Hz.',
              tip='Whether the base shakes or the applied loads fluctuate (all together).'),
        *_direction_params(dimensions, base),
        Param('density_table', 'table', ((20.0, 0.01), (2000.0, 0.01)), label='Power spectral density', min=0.0,
              columns=(('frequency', 'Hz'), ('density', 'per Hz')),
              help='Rows of frequency [Hz] and one-sided density (per Hz of positive frequencies; its integral is '
                   'the mean square), two or more, frequencies increasing, all > 0; straight lines in log-log, 0 '
                   'outside the table. Unit: density_unit, or 1/Hz for loads. The default is a placeholder.',
              tip='The vibration specification: one line per corner of the curve with its frequency and its level.'),
        Param('density_unit', 'choice', _G, label='Unit of the density', choices=(_G, _SI),
              choice_labels=((_G, 'g^2/Hz'), (_SI, '(m/s^2)^2/Hz')), visible_if=base,
              help=f'g: g^2/Hz with g = {STANDARD_GRAVITY} m/s^2; m_s2: (m/s^2)^2/Hz.',
              tip='Unit in which the level is given; test specifications mostly use g^2/Hz.'),
        _DAMPING,
        Param('duration', 'float', 60.0, label='Duration', unit='s', min=0.0, min_exclusive=True,
              help='Exposure time of the column expected_peak (the mean largest value in that time).',
              tip='How long the vibration lasts. The longer, the higher the largest peak to expect.'),
        _points_param(dimensions))


def _shock_params(dimensions) -> tuple:
    half_sine, pulse_table = (('shock', (_HALF_SINE,)),), (('shock', (_TABLE,)),)
    pulses, spectrum = (('shock', (_HALF_SINE, _TABLE)),), (('shock', (_SPECTRUM,)),)
    return (
        Param('shock', 'choice', _HALF_SINE, label='Shock given as', choices=(_HALF_SINE, _TABLE, _SPECTRUM),
              choice_labels=((_HALF_SINE, 'Half-sine pulse'), (_TABLE, 'Acceleration table'),
                             (_SPECTRUM, 'Response spectrum')),
              help='half_sine: base acceleration A sin(pi t / D) for 0 < t < D; table: rows of time and acceleration '
                   '(straight lines between them, 0 before and after); spectrum: a response spectrum for the damping '
                   'ratio below, typed in.',
              tip='A drop test is usually given as a half-sine pulse, an earthquake or a specification as a response '
                  'spectrum.'),
        *_direction_params(dimensions, ()),
        Param('amplitude', 'float', 500.0, label='Peak acceleration', unit='g or m/s^2', visible_if=half_sine,
              help='A of the half-sine, in acceleration_unit. The default is a placeholder.',
              tip='Highest acceleration of the pulse.'),
        Param('pulse_duration', 'float', 1e-3, label='Pulse duration', unit='s', min=0.0, min_exclusive=True,
              visible_if=half_sine, help='D of the half-sine. The default is a placeholder.',
              tip='How long the pulse lasts.'),
        Param('pulse_table', 'table', None, label='Pulse', optional=True, visible_if=pulse_table,
              columns=(('time', 's'), ('acceleration', 'g or m/s^2')),
              help='Rows of increasing time [s] and base acceleration (acceleration_unit) along the direction.',
              tip='Measured or prescribed acceleration of the base over time.'),
        Param('spectrum_table', 'table', None, label='Response spectrum', optional=True, min=0.0, visible_if=spectrum,
              columns=(('frequency', 'Hz'), ('acceleration', 'g or m/s^2')),
              help='Rows of increasing natural frequency [Hz] and pseudo-acceleration omega^2 max |z| '
                   '(acceleration_unit), all > 0, straight lines in log-log; it must cover every solved mode.',
              tip='Peak acceleration of a simple oscillator against its natural frequency.'),
        Param('acceleration_unit', 'choice', _G, label='Unit of the acceleration', choices=(_G, _SI),
              choice_labels=((_G, 'g'), (_SI, 'm/s^2')),
              help=f'g: multiples of {STANDARD_GRAVITY} m/s^2; m_s2: m/s^2.',
              tip='Unit in which the accelerations are given.'),
        Param('spectrum_kind', 'choice', MAXIMAX, label='Peak that counts', choices=SPECTRUM_KINDS,
              choice_labels=((MAXIMAX, 'Largest of all'), ('primary', 'During the pulse'),
                             ('residual', 'After the pulse')), visible_if=pulses,
              help='Which peak of each mode is taken: maximax = the larger of primary (during the pulse) and residual '
                   '(the free vibration after it).',
              tip='Leave at the largest of all unless you compare with a spectrum of another kind.'),
        _DAMPING,
        Param('combination', 'choice', CQC, label='Combination of the modes', choices=COMBINATIONS,
              choice_labels=((CQC, 'Complete quadratic (CQC)'), (SRSS, 'Root of the sum of squares'),
                             (ABSOLUTE_SUM, 'Absolute sum (upper bound)')),
              help='The peaks of different modes come at different times. cqc: with the correlation of modes of close '
                   'frequencies (equal to srss when they are far apart); srss: root of the sum of squares; '
                   'absolute_sum: all peaks at once, an upper bound. cqc and srss are estimates made for long, '
                   'irregular motions: a short pulse on a stiff part moves all modes together, where only '
                   'absolute_sum is safe (exact: a time_dependent study with acceleration_load).',
              tip='How the peaks of the single vibrations are put together. The absolute sum is always on the safe '
                  'side.'),
        _points_param(dimensions),
        Param('report', 'choice', _PEAKS, label='Result table', choices=(_PEAKS, _MODES, _CURVE),
              choice_labels=((_PEAKS, 'Peak displacements and stresses'), (_MODES, 'Modes and effective masses'),
                             (_CURVE, 'Response spectrum of the shock')),
              help='peaks: displacement and stress per place; modes: participation and effective mass per mode; '
                   'spectrum: the response spectrum of the shock (needs no solution).',
              tip='What the result table lists.'))


# ---- apply and results ----
def _direction(values, dimensions) -> np.ndarray:
    return np.array([values[f'direction_{axis}'] for axis in _AXES[:dimensions]], dtype=np.float64)


def _require_fem(solver, feature_spec) -> None:
    from .structural_dynamics import DynamicSolid
    if not isinstance(solver, DynamicSolid):
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs the solid on a triangle or tetrahedron mesh")


def _density(values) -> tuple:
    """(frequencies, density in SI) of resolved params."""
    frequencies, density = checked_density(values['density_table'])
    if values['excitation'] == BASE_ACCELERATION:
        density = density * _UNIT_FACTORS[values['density_unit']] ** 2
    return frequencies, density


def _apply_random(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .random_vibration import RandomVibration
        _require_fem(solver, feature_spec)
        base = values['excitation'] == BASE_ACCELERATION
        return solver.add_modal_result(RandomVibration(
            feature_spec.name, *_density(values), values['damping_ratio'],
            direction=_direction(values, dimensions) if base else None, duration=values['duration'],
            points=values['points'] or ()))
    return apply


def _shock_input(values) -> dict:
    """pulse= or spectrum= of ShockResponse in SI from resolved params; ValueError for a bad table."""
    factor = _UNIT_FACTORS[values['acceleration_unit']]
    if values['shock'] == _HALF_SINE:
        if values['amplitude'] == 0.0:
            raise ValueError('amplitude is 0: there is no shock')
        return {'pulse': half_sine_pulse(factor * values['amplitude'], values['pulse_duration'])}
    name = 'pulse_table' if values['shock'] == _TABLE else 'spectrum_table'
    rows = values[name]
    if not rows:
        raise ValueError(f'{name} is empty')
    try:
        if values['shock'] == _SPECTRUM:
            frequencies, spectrum = checked_density(rows)
            return {'spectrum': (frequencies, factor * spectrum)}
        rows = np.asarray(rows, dtype=np.float64)
        return {'pulse': checked_pulse(rows[:, 0], factor * rows[:, 1])}
    except ValueError as exc:
        raise ValueError(f'{name}: {exc}') from None


def _apply_shock(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .shock_spectrum import ShockResponse
        _require_fem(solver, feature_spec)
        return solver.add_modal_result(ShockResponse(
            feature_spec.name, _direction(values, dimensions), values['damping_ratio'], kind=values['spectrum_kind'],
            combination=values['combination'], points=values['points'] or (), report=values['report'],
            **_shock_input(values)))
    return apply


def _result(session, solver, runtime, feature_spec, options):
    return runtime.result(solver)


# ---- validation ----
def _direction_issues(vctx, physics_spec, feature_spec, values, dimensions) -> list:
    path = feature_path(physics_spec, feature_spec)
    direction = {axis: values[f'direction_{axis}'] for axis in _AXES[:dimensions]}
    if not any(direction.values()):
        return [Issue('error', path, 'the direction of the base motion is zero')]
    if is_axisymmetric(_solid_settings(vctx, physics_spec)):
        if direction['x']:
            return [Issue('error', path, 'an axisymmetric solid can be shaken along its axis only (direction_x 0): '
                                         'model the body in 3D for a sideways motion')]
    across = [axis for axis in symmetry_axes(vctx, physics_spec) if direction[axis]]
    return [Issue('error', path, f"a base motion along {', '.join(across)} pushes across a symmetry plane, whose "
                                 'mirror image would move the other way: model the full structure')] if across else []


def _common_issues(vctx, physics_spec, feature_spec) -> list:
    issues = (refusal_issues(vctx, physics_spec, feature_spec, _REFUSED) + one_per_solid(physics_spec, feature_spec)
              + modal_study_warning(vctx, physics_spec, feature_spec))
    if _solid_settings(vctx, physics_spec).get('out_of_plane') == 'generalized_plane_strain':
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f'{feature_spec.type} is not available with out_of_plane generalized_plane_strain'))
    if symmetry_axes(vctx, physics_spec):
        issues.append(Issue('info', feature_path(physics_spec, feature_spec),
                            'the solid is cut at symmetry planes: its modes are the symmetric ones, all that a base '
                            'motion along the planes excites; masses are those of the drawn part'))
    return issues


def _validate_random(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = _common_issues(vctx, physics_spec, feature_spec)
        if values['excitation'] == BASE_ACCELERATION:
            issues += _direction_issues(vctx, physics_spec, feature_spec, values, dimensions)
        elif _solid_settings(vctx, physics_spec).get('stress_stiffening'):
            issues.append(Issue('error', path, 'excitation loads with stress_stiffening: the loads would be the static '
                                               'state of the modes and the random excitation at once'))
        try:
            _density(values)
        except ValueError as exc:
            issues.append(Issue('error', path, f'density_table: {exc}'))
        return issues
    return validate


def _validate_shock(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        issues = (_common_issues(vctx, physics_spec, feature_spec)
                  + _direction_issues(vctx, physics_spec, feature_spec, values, dimensions))
        try:
            _shock_input(values)
        except ValueError as exc:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec), str(exc)))
        return issues
    return validate


def modal_field_issues(vctx, physics_spec, dimensions) -> list:
    """Errors for a stored random_* / shock_* field without its feature."""
    stored = set(vctx.spec.study.stored_fields or [])
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    issues = []
    for name in MODAL_FIELD_INFOS[dimensions]:
        needed = RANDOM_VIBRATION if name.startswith(f'{RANDOM_PREFIX}_') else SHOCK_RESPONSE
        if f'{physics_spec.name}.{name}' in stored and needed not in enabled:
            issues.append(Issue('error', ('physics', physics_spec.name),
                                f"stored field '{physics_spec.name}.{name}' needs an enabled {needed} feature"))
    return issues


# ---- memory ----
def _memory(dimensions):
    def memory_estimate(values, n_selected_cells, mesh, context):
        nodes = FLOAT64_BYTES * displacement_dofs(mesh, context)[0]
        n_fields = len(quantity_names(dimensions))
        return MemoryEstimate.from_items(host_items=(
            ('combined displacement and stress fields (host)', (2 * n_fields + 1) * nodes),
            ('stress of one combined mode shape (host, estimate)', (20 if dimensions == 2 else 60) * n_fields * nodes)))
    return memory_estimate


# ---- features ----
def _field_text(prefix, dimensions) -> str:
    return ', '.join(f'{prefix}_{name}' for name in quantity_names(dimensions))


def modal_response_features(grid, dimensions) -> tuple:
    """The random_vibration and shock_response FeatureTypes of a 2D / 3D solid on its triangle / tetrahedron mesh kind
    `grid`."""
    return (
        FeatureType(
            RANDOM_VIBRATION, 'Random vibration', 'monitor', None, result_kind='table', grids=(grid,),
            params=_random_params(dimensions),
            summary='Predicts the typical and the largest displacement and stress of a part on a randomly shaking '
                    'base, from its vibration modes.',
            description=('Response to a stationary random excitation given by its power spectral density. '
                         f'{_MODES_TEXT}The cross terms between modes are included and the integrals over the band are '
                         'exact to round-off for any damping. Result '
                         "'table', per place (points, largest displacement, largest von Mises stress) one row per "
                         'quantity with its unit: u_x .. and absolute_acceleration_x .. (of the point, base included; '
                         'the missing modes follow the base rigidly), von_mises; columns rms, three_sigma = 3 rms, '
                         'zero_crossing_rate [Hz] (mean frequency), expected_peak = the mean largest value of a '
                         'Gaussian process in `duration` (NaN where too few cycles or no rate). von_mises: its mean '
                         'square is the quadratic form of the stress covariance, not the von Mises stress of the RMS '
                         'components; it is not Gaussian, so its peak columns only show the size. Extras '
                         'max_rms_displacement, max_rms_von_mises, input_rms, mass_fraction. Display fields (nodal '
                         'averages, stored only when stored_fields names them): '
                         f'{_field_text(RANDOM_PREFIX, dimensions)}, {RANDOM_PREFIX}_rate (mean frequency of the '
                         f'von Mises stress).{_LIMITS_TEXT}'),
            apply=_apply_random(dimensions), result=_result, validate=_validate_random(dimensions),
            memory_estimate=_memory(dimensions), memory_estimate_context=True),
        FeatureType(
            SHOCK_RESPONSE, 'Shock response', 'monitor', None, result_kind='table', grids=(grid,),
            params=_shock_params(dimensions),
            summary='Estimates the largest displacement and stress of a part whose base gets a shock, such as a drop '
                    'or an impact, from its vibration modes.',
            description=('Response-spectrum method: the peak of every mode under the base pulse is that of a damped '
                         'oscillator (exact), scaled with the participation factor of the mode; the peaks are then '
                         f'combined by a rule. {_MODES_TEXT}'
                         "Result 'table' by report. peaks: per place (points, largest displacement, largest von Mises "
                         'stress) one row per quantity with its unit and peak (without sign). modes: '
                         'resonance_number, frequency, participation_factor (mode scaled to a peak of 1), '
                         'effective_mass, mass_share, cumulative_share, spectral_acceleration (pseudo-acceleration), '
                         'peak_displacement of the mode. spectrum: pseudo_acceleration omega^2 max |z| (maximax), '
                         'primary, residual, absolute_acceleration, relative_displacement over natural frequencies '
                         'from 0.05 to 50 / pulse length. Extras max_displacement, max_von_mises, mass_fraction, '
                         'total_mass. Display fields (nodal averages, stored only when stored_fields names them): '
                         f'{_field_text(SHOCK_PREFIX, dimensions)}.{_LIMITS_TEXT}'),
            apply=_apply_shock(dimensions), result=_result, validate=_validate_shock(dimensions),
            memory_estimate=_memory(dimensions), memory_estimate_context=True))
