"""The nonlinear_vibration study of the membrane (steady_state_report.py): the steady_states feature with its table,
validation and the estimate items."""
from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...model.definition_helpers import around_resonance, evaluates_to, selected_material_data
from ...model.schema import EIGENFREQUENCY_STUDY, NONLINEAR_VIBRATION_STUDY, FeatureType, Issue, Param, feature_path
from ...model.time_estimate import study_counts
from .definition_electrode import ELECTRODE_FEATURE, rest_features
from .materials import BENDING_LOSS_ARRAY, LOSS_ARRAY, SHEET_MODULUS_ARRAY, STRETCHING_LOSS_ARRAY

STEADY_STATES = 'steady_states'
# FeatureType.effect_elsewhere of features whose values are columns of the table here
PROBE_EFFECTS = (((NONLINEAR_VIBRATION_STUDY,), f'Its amplitude and phase are columns of the {STEADY_STATES} table, one '
                                                'row per state.'),)
PORT_EFFECTS = (
    ((EIGENFREQUENCY_STUDY,), 'The port works in this study: vibration leaves through it, which is part of every Q; '
                              'waves sent in are ignored.'),
    ((NONLINEAR_VIBRATION_STUDY,), 'The port works in this study: vibration leaves through it, and its incident modes '
                                   f'drive the film; power and phase per mode are columns of the {STEADY_STATES} table.'))
_LOADS = ('pressure_load', 'line_force', 'point_force', 'line_force_line')
# guesses (one drum: 14 shapes, two: 25): shapes of the basis, solves beside those of the states, rounds of the states
_SHAPES, _BASE_SOLVES, _SOLVES_PER_STATE = 20, 40, 1.5
# about a rest shape (guesses): solves per state of a sweep of the (drive, frequency), in-plane solves (once, per state)
_REST_SOLVES, _REST_IN_PLANE = (12.0, 40.0), (400.0, 60.0)


def _apply(ctx, solver, feature_spec, values, selection):
    return {'all_modes': bool(values['all_port_modes'])}


def _result(session, solver, choices, feature_spec, options):
    if solver.steady_states is None:
        raise ValueError(f"steady_states '{feature_spec.name}': not solved yet: run a {NONLINEAR_VIBRATION_STUDY} study")
    return solver.steady_states.table(**choices)


def _validate(vctx, physics_spec, feature_spec, values):
    others = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type == STEADY_STATES and feature.name != feature_spec.name]
    if others:
        return [Issue('info', feature_path(physics_spec, feature_spec), f"'{others[0]}' lists the same states")]
    return []


STEADY_STATES_FEATURE = FeatureType(
    STEADY_STATES, 'Steady states', 'monitor', None, result_kind='table',
    params=(Param('all_port_modes', 'bool', False, label='List port modes without power',
                  help='Off: port modes below their cut-off in the whole run (they carry no power) have no columns; the '
                       'extra modes_without_power names them. On: the columns of every mode of every port.',
                  tip='Also list the port modes that carry no power because the drive frequency is below their '
                      'cut-off.'),),
    summary="Lists every steady vibration a 'Nonlinear vibration' study finds: size, stability and port powers, and the "
            'drive at which the film switches.',
    description=(
        f"The states of the last {NONLINEAR_VIBRATION_STUDY} study. Result 'table', one row per state: state, curve (1: "
        'the one from rest; more: separate curves), branch (counted along the curve, one more behind every fold), fold '
        '(1: a switching point where the branch ends upwards in drive or frequency, -1 downwards, 0: a state), frequency '
        '[Hz], drive_level (as the study setting level_kind), incident_power [W] of all ports, stable (1 / 0), '
        'growth_rate [1/s] of the slowest disturbance (amplitude ~ exp(rate t); negative: it dies out, the film settles '
        'within a few 1 / |rate|) and growth_offset [Hz] (its beating against the drive; > 0 on an unstable state: '
        'pulsing), largest_displacement [m] (complex amplitude, |w| at its peak), energy [J] (cycle average, stretching '
        'included), per field_probe <name>_abs [m] and <name>_phase [rad], per port and mode <port>_power_<n> [W] '
        '(outgoing) and <port>_phase_<n> [rad], modes below cut-off in the whole run left out (extra '
        'modes_without_power, setting all_port_modes). Drive level 0: the film at rest, phases nan, growth_rate the '
        'decay of small vibrations. Study setting frequency_range resonance: last column detuning [linewidths f0 / Q '
        'above the resonance], extras resonance_frequency, resonance_linewidth, resonance_q, resonance_number. Powers and energy of the whole film (x 2 per mirror plane), 1D per m '
        'along y. Order: a curve along its path; with listed drive levels or frequencies by level, then size, the folds '
        'last. About a rest shape (electrode, static_pressure) w, energy and displacement are those beside it; per electrode '
        '<name>_motional_current (whole film, [A], 1D [A/m]: j omega eta w, without the current j omega C v of the capacitance) '
        'and _motional_phase; extras higher_order_share (force of the largest state that the third order in w leaves out), '
        'alternating_share (drive terms beyond V_dc V_ac), double_resonance_share (a resonance near twice the drive frequency), '
        'smallest_gap_share of the states; a warning above 5 %. '
        'Extras: switch_on_level / _power (the drive raised from rest: where branch 1 of curve 1 ends), '
        'switch_off_level / _power (lowered again: the first lower fold of that curve), nan where the range holds none (a note of the '
        'log then says where beyond it the film switches); fold_levels, fold_powers, fold_frequencies, fold_kinds, '
        'fold_curves (every fold in range, refined), pulsing_starts, branch_points, n_curves, third_harmonic_ratio, '
        'largest_field_error, largest_drive_error. Threshold versus a parameter: a derived value with source '
        "'<physics>.<this feature>', expression switch_on_power, operation last."),
    apply=_apply, result=_result, validate=_validate, grids=(TENSOR_MESH, TRIANGLE_MESH),
    result_studies=(NONLINEAR_VIBRATION_STUDY,))


def steady_state_issues(vctx, physics_spec, settings_values, path, study_values) -> list:
    """Of a nonlinear_vibration study: errors without stretching film, without a drive, with a power level but no
    incident port mode, with axes a Bloch cell or a plain loss refuse elsewhere; infos on the table and mirror planes."""
    if vctx.study_type != NONLINEAR_VIBRATION_STUDY or not vctx.spec.study.solves(physics_spec.name):
        return []
    issues = []
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    materials = [properties for _, properties, _ in selected_material_data(vctx.spec)]
    if not rest_features(physics_spec) and not any(
            evaluates_to(properties.get(SHEET_MODULUS_ARRAY), vctx.parameters, lambda value: value != 0.0)
            for properties in materials):
        issues.append(Issue('error', path, f'a {NONLINEAR_VIBRATION_STUDY} study needs a film that stretches: set '
                                           'sheet_youngs_modulus (Young modulus x thickness) and plate_poisson_ratio in '
                                           'its materials; without them one frequency_response gives the only state'))
    ports = [feature for feature in enabled if feature.type == 'port']
    incident = [port for port in ports if port.params.get('incident_mode') or port.params.get('incident_modes')]
    if study_values.get('level_kind') == 'power' and not incident:
        issues.append(Issue('error', ('study',), 'level_kind power needs a port with an incident mode'))
    shaken = any(feature.type == ELECTRODE_FEATURE and not evaluates_to(
        feature.params.get('ac_voltage', 0.0), vctx.parameters, lambda value: value == 0.0) for feature in enabled)
    if not incident and not shaken and not any(feature.type in _LOADS for feature in enabled) and not any(
            coupling.enabled and coupling.target == physics_spec.name for coupling in vctx.spec.couplings):
        issues.append(Issue('error', path, 'nothing drives the film: add an incident port mode, a pressure, a force or '
                                           'the ac_voltage of an electrode'))
    if not (ports or any(settings_values.get(f'pml_{face}') for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi'))
            or any(not evaluates_to(properties.get(name), vctx.parameters, lambda value: value == 0.0)
                   for properties in materials for name in (LOSS_ARRAY, BENDING_LOSS_ARRAY, 'rayleigh_alpha',
                                                            'rayleigh_beta')
                   if properties.get(name) is not None)):
        issues.append(Issue('error', path, 'the film has no loss (loss_factor, bending_loss_factor, rayleigh '
                                           'damping, a port or an absorbing '
                                           'layer): a driven film then never settles into a steady state'))
    if any(evaluates_to(properties.get(BENDING_LOSS_ARRAY), vctx.parameters, lambda value: value != 0.0)
           and properties.get(STRETCHING_LOSS_ARRAY) is None for properties in materials):
        issues.append(Issue('info', path, f'{STRETCHING_LOSS_ARRAY} is not set: the loss of the stretching, which grows with '
                                          'the square of the amplitude, is left out (equal to bending_loss_factor where '
                                          'the whole thickness loses alike, a third of it for losses in the surfaces; 0 '
                                          'says that none is meant)'))
    if not any(feature.type == STEADY_STATES for feature in enabled):
        issues.append(Issue('warning', path, f"no '{STEADY_STATES}' feature: the states are only shown as fields; add "
                                             'one for the table with drive, stability, probes and port powers'))
    if around_resonance(study_values) and study_values.get('window_physics') in ('', None, physics_spec.name):
        issues.extend(_resonance_issues(vctx, settings_values, path, materials, enabled, bool(ports)))
    if any(feature.type in ('symmetry', 'antisymmetry') for feature in enabled):
        issues.append(Issue('info', path, 'a mirror plane keeps only the states and disturbances of its symmetry: a '
                                          'state called stable can still be unstable against an uneven motion, which '
                                          'only the whole film shows'))
    return issues


def _resonance_issues(vctx, settings_values, path, materials, enabled, with_ports) -> list:
    """What the search for the resonance the drive frequency is counted from refuses with ports (port_resonances.py)."""
    if not with_ports:
        return []
    instead = "set the study's frequency_range 'start_stop' and type the frequencies"
    issues = []
    if not settings_values.get('target_frequency'):
        issues.append(Issue('error', path, 'the search for the resonance of a film with ports starts at target_frequency: '
                                           f'set it near the resonance that is meant, or {instead}'))
    if any(not evaluates_to(properties.get(name), vctx.parameters, lambda value: value == 0.0)
           for properties in materials for name in ('rayleigh_alpha', 'rayleigh_beta')
           if properties.get(name) is not None):
        issues.append(Issue('error', path, 'the search for the resonance of a film with ports takes no rayleigh_alpha / '
                                           f'rayleigh_beta: use loss_factor, or {instead}'))
    if any(feature.selection for feature in enabled if feature.type == 'resonance_table'):
        issues.append(Issue('error', path, 'the search for the resonance of a film with ports takes no resonance_table '
                                           f'with a region: remove its selection, or {instead}'))
    return issues


def _n_states(context) -> int:
    """States of the curve, as the time estimate counts them; the default while the settings do not resolve (validate
    reports that)."""
    try:
        return study_counts(context.spec, context.parameters, context.registry).counts['steady_states']
    except (KeyError, ValueError, TypeError):
        return 30


def _band(context) -> bool:
    settings = context.spec.study.settings
    return isinstance(settings, dict) and settings.get('sweep') == 'frequency'


def steady_state_memory(context, dofs, entries, film_dofs) -> list:
    """[(label, bytes)] host: the shapes, gradients kept per shape, the solutions of the states, and the copy of K in
    extended precision that a product takes (DrivenOperator.at_reference); about a rest shape (film_dofs of w alone) the
    loads and answers per pair of shapes (BiasedReduction._parts)."""
    pairs = []
    if rest_features(getattr(context, 'physics_spec', None)):
        lossy = 2 if context.material_sets(STRETCHING_LOSS_ARRAY) else 1
        count = _SHAPES * (_SHAPES + 1) // 2
        kept = lossy * (2 * FLOAT64_BYTES + (2 if _band(context) else 1) * COMPLEX128_BYTES)
        joined = lossy * 4 * COMPLEX128_BYTES if _band(context) else 0      # _projected: vectors and their images
        pairs = [('steady states about the rest shape: loads and answers per pair of shapes',
                  count * (kept + joined) * int(film_dofs))]
    return [*pairs, ('steady states: shapes and their stretching (float64)', 8 * _SHAPES * FLOAT64_BYTES * int(dofs)),
            ('steady states: displacements and residuals of the states (complex128)',
             3 * _n_states(context) * COMPLEX128_BYTES * int(dofs)),
            ('steady states: stiffness values in extended precision (transient)', 2 * COMPLEX128_BYTES * int(entries))]


def steady_state_work(context, dofs, entries, scales, cudss, triangles, stretching_bytes, film_dofs,
                      film_scales) -> list:
    """TimeEstimates of the study: two factors of the driven film (the second for the third harmonic) with the solves of
    the basis and the states, one in-plane factor with a solve per pair of shapes and per state, the dense curve; about a
    rest shape two factors more (at rest and at twice the frequency) and the slaved motion of every pair and state."""
    states = float(_n_states(context))
    factors = 2.0 if (context.study.values or {}).get('third_harmonic', True) else 1.0
    pairs = 0.5 * _SHAPES * (_SHAPES + 1) + _SOLVES_PER_STATE * states
    if context.material_sets(STRETCHING_LOSS_ARRAY):   # N'' of each (none where one loss factor holds everywhere)
        pairs *= 2.0
    solves = _BASE_SOLVES + _SOLVES_PER_STATE * states
    if rest_features(getattr(context, 'physics_spec', None)):
        band = _band(context)
        factors += 2.0
        solves += 0.5 * _SHAPES * (_SHAPES + 1) * (3.0 if band else 2.0) + _REST_SOLVES[band] * states
        pairs += _REST_IN_PLANE[0] + _REST_IN_PLANE[1] * states
    parts = [context.solver_work('linear', unknowns=dofs, nnz=entries, value_bytes=16, dimensions=2,
                                 solves=solves, solves_kind='guess',
                                 factorizations=factors, factorizations_kind='exact', device_values=cudss,
                                 **scales(cudss)),
             te.TimeEstimate((te.TimeItem('steady states: stretching of the shapes and curves', 'solve', pairs, 'guess',
                                          (te.HostStream(float(stretching_bytes)), te.PythonCalls(200))),))]
    if triangles:
        parts.append(context.solver_work('linear', unknowns=2.0 * film_dofs, nnz=4.0 * entries * (film_dofs / dofs) ** 2,
                                         value_bytes=8, dimensions=2,
                                         solves=pairs, solves_kind='guess', factorizations=1.0,
                                         factorizations_kind='exact', device_values=cudss, **film_scales(cudss)))
    return parts
