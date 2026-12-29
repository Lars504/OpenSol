"""The nonlinear_vibration study of the membrane (steady_state_report.py): the steady_states feature with its table,
validation and the estimate items."""
from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...model.definition_helpers import evaluates_to, selected_material_data
from ...model.schema import NONLINEAR_VIBRATION_STUDY, FeatureType, Issue, feature_path
from .materials import LOSS_ARRAY, SHEET_MODULUS_ARRAY

STEADY_STATES = 'steady_states'
_RECORDED_PER_FREQUENCY = ('field_probe', 'port')   # features whose values are columns of the table here
_LOADS = ('pressure_load', 'line_force', 'point_force', 'line_force_line')
# guesses (one drum: 14 shapes, two: 25): shapes of the basis, solves beside those of the states, rounds of the states
_SHAPES, _BASE_SOLVES, _SOLVES_PER_STATE = 20, 40, 1.5


def _apply(ctx, solver, feature_spec, values, selection):
    return feature_spec.name


def _result(session, solver, name, feature_spec, options):
    if solver.steady_states is None:
        raise ValueError(f"steady_states '{feature_spec.name}': not solved yet: run a {NONLINEAR_VIBRATION_STUDY} study")
    return solver.steady_states.table()


def _validate(vctx, physics_spec, feature_spec, values):
    others = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type == STEADY_STATES and feature.name != feature_spec.name]
    if others:
        return [Issue('info', feature_path(physics_spec, feature_spec), f"'{others[0]}' lists the same states")]
    return []


STEADY_STATES_FEATURE = FeatureType(
    STEADY_STATES, 'Steady states', 'monitor', None, result_kind='table',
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
        '(outgoing) and <port>_phase_<n> [rad]. Powers and energy of the whole film (x 2 per mirror plane), 1D per m '
        'along y. Order: a curve along its path; with listed drive levels or frequencies by level, then size, the folds '
        'last. Extras: switch_on_level / _power (the drive raised from rest: where branch 1 of curve 1 ends), '
        'switch_off_level / _power (lowered again: the first lower fold of that curve), nan where the range holds none; fold_levels, fold_powers, fold_frequencies, fold_kinds, '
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
    if not any(evaluates_to(properties.get(SHEET_MODULUS_ARRAY), vctx.parameters, lambda value: value != 0.0)
               for properties in materials):
        issues.append(Issue('error', path, f'a {NONLINEAR_VIBRATION_STUDY} study needs a film that stretches: set '
                                           'sheet_youngs_modulus (Young modulus x thickness) and plate_poisson_ratio in '
                                           'its materials; without them one frequency_response gives the only state'))
    ports = [feature for feature in enabled if feature.type == 'port']
    incident = [port for port in ports if port.params.get('incident_mode') or port.params.get('incident_modes')]
    if study_values.get('level_kind') == 'power' and not incident:
        issues.append(Issue('error', ('study',), 'level_kind power needs a port with an incident mode'))
    if not incident and not any(feature.type in _LOADS for feature in enabled) and not any(
            coupling.enabled and coupling.target == physics_spec.name for coupling in vctx.spec.couplings):
        issues.append(Issue('error', path, 'nothing drives the film: add an incident port mode, a pressure or a force'))
    if not (ports or any(settings_values.get(f'pml_{face}') for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi'))
            or any(not evaluates_to(properties.get(name), vctx.parameters, lambda value: value == 0.0)
                   for properties in materials for name in (LOSS_ARRAY, 'rayleigh_alpha', 'rayleigh_beta')
                   if properties.get(name) is not None)):
        issues.append(Issue('error', path, 'the film has no loss (loss_factor, rayleigh damping, a port or an absorbing '
                                           'layer): a driven film then never settles into a steady state'))
    if not any(feature.type == STEADY_STATES for feature in enabled):
        issues.append(Issue('warning', path, f"no '{STEADY_STATES}' feature: the states are only shown as fields; add "
                                             'one for the table with drive, stability, probes and port powers'))
    for feature in enabled:
        if feature.type in _RECORDED_PER_FREQUENCY:
            issues.append(Issue('info', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}': its values are columns of the {STEADY_STATES} table "
                                'in this study (one row per state); its own result against the frequency stays empty'))
    if any(feature.type in ('symmetry', 'antisymmetry') for feature in enabled):
        issues.append(Issue('info', path, 'a mirror plane keeps only the states and disturbances of its symmetry: a '
                                          'state called stable can still be unstable against an uneven motion, which '
                                          'only the whole film shows'))
    return issues


def _n_states(context) -> float:
    return float(context.spec.study.settings.get('n_points') or 30) if not isinstance(
        context.spec.study.settings.get('n_points'), str) else 30.0


def steady_state_memory(context, dofs) -> list:
    """[(label, bytes)] host: the shapes, gradients kept per shape and the solutions of the states."""
    return [('steady states: shapes and their stretching (float64)', 8 * _SHAPES * FLOAT64_BYTES * int(dofs)),
            ('steady states: displacements and residuals of the states (complex128)',
             int(3 * _n_states(context)) * COMPLEX128_BYTES * int(dofs))]


def steady_state_work(context, dofs, entries, scales, cudss, triangles, stretching_bytes) -> list:
    """TimeEstimates of the study: two factors of the driven film (the second for the third harmonic) with the solves of
    the basis and the states, one in-plane factor with a solve per pair of shapes and per state, the dense curve."""
    states = float(context.count('steady_states', 30) or 30)
    factors = 2.0 if (context.study.values or {}).get('third_harmonic', True) else 1.0
    pairs = 0.5 * _SHAPES * (_SHAPES + 1) + _SOLVES_PER_STATE * states
    parts = [context.solver_work('linear', unknowns=dofs, nnz=entries, value_bytes=16, dimensions=2,
                                 solves=_BASE_SOLVES + _SOLVES_PER_STATE * states, solves_kind='guess',
                                 factorizations=factors, factorizations_kind='exact', device_values=cudss,
                                 **scales(cudss)),
             te.TimeEstimate((te.TimeItem('steady states: stretching of the shapes and curves', 'solve', pairs, 'guess',
                                          (te.HostStream(float(stretching_bytes)), te.PythonCalls(200))),))]
    if triangles:
        parts.append(context.solver_work('linear', unknowns=2.0 * dofs, nnz=4.0 * entries, value_bytes=8, dimensions=2,
                                         solves=pairs, solves_kind='guess', factorizations=1.0,
                                         factorizations_kind='exact', device_values=cudss, **scales(cudss)))
    return parts
