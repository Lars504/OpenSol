"""The load_path study of the shell and the frame (load_path.LoadPathFollowing): the equilibrium_path feature with its
table and stop condition, validation and the estimate items."""
from ...core.memory_estimate import FLOAT64_BYTES
from ...model.schema import LOAD_PATH_STUDY, FeatureType, Issue, Param, feature_path
from .definition_constant_loads import CONSTANT_COUPLED, CONSTANT_LOAD, force_couplings

EQUILIBRIUM_PATH = 'equilibrium_path'
_ITERATIONS_PER_POINT = 5   # factorisations per point: Newton, the slope there, cuts and limit points (guess)


def _apply_equilibrium_path(ctx, solver, feature_spec, values, selection):
    if values['stop_probe']:
        solver.add_path_stop(feature_spec.name, values['stop_probe'].split('.')[-1], values['stop_value'])
    return feature_spec.name


def _equilibrium_path_result(session, solver, name, feature_spec, options):
    return solver.path_table()


def _validate_equilibrium_path(probe_type):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = []
        if vctx.study_type != LOAD_PATH_STUDY:
            issues.append(Issue('warning', path, f'{EQUILIBRIUM_PATH} is filled only by a {LOAD_PATH_STUDY} study '
                                                 f'(this model runs {vctx.study_type}): its result will be missing'))
        if values.get('stop_probe'):
            probes = [f'{physics_spec.name}.{feature.name}' for feature in physics_spec.features
                      if feature.enabled and feature.type == probe_type]
            if values['stop_probe'] not in probes:
                issues.append(Issue('error', path, f"stop_probe '{values['stop_probe']}' is no enabled {probe_type} of "
                                                   f"'{physics_spec.name}' (there: {', '.join(probes) or 'none'})"))
        return issues
    return validate


def equilibrium_path_feature(probe_type, grids, forces) -> FeatureType:
    """The FeatureType on `grids`; probe_type: the type's point probe; forces: text of the reaction columns."""
    return FeatureType(
        EQUILIBRIUM_PATH, 'Equilibrium path', 'monitor', None, result_kind='table', grids=tuple(grids),
        params=(
            Param('stop_probe', 'ref', None, label='Stop at probe', ref_kind='feature', optional=True,
                  help=f"'physics.feature' key of a {probe_type} of this physics whose value ends the path.",
                  tip='A probe that ends the run when its value gets large enough, such as the deflection at the '
                      'middle.\n\nEmpty: the run ends only by the settings of the study.'),
            Param('stop_value', 'float', 1.0, label='Stop value', min=0.0, min_exclusive=True,
                  help="The path ends at the first point where |value| of stop_probe reaches this, in the probe's "
                       'unit (metres for a displacement).',
                  tip="The value of the probe at which the run stops, in the probe's own unit.")),
        summary="Lists load, displacement and stability along the path of a 'Load path' study, with its peak loads.",
        description=(f"The points of the last {LOAD_PATH_STUDY} study. Result 'table', one row per point: point, "
                     'load_factor, unstable_motions (negative eigenvalues of the tangent stiffness; 0: stable; empty: '
                     'could not be counted), limit_point (1: a located extremum of the load), largest_displacement '
                     f'[m] of any node, one column per {probe_type} (its feature name) and per support its reaction '
                     f'({forces}, columns <support>_F_x, ...). Extras limit_load_factors (in path order), '
                     'first_limit_load_factor (the snap-through load; nan without one), last_load_factor, ended (why '
                     'the path stops). Snap-through load versus a parameter: a derived value with source '
                     "'<physics>.<this feature>', expression first_limit_load_factor, operation last."),
        apply=_apply_equilibrium_path, result=_equilibrium_path_result, validate=_validate_equilibrium_path(probe_type))


def load_path_issues(vctx, physics_spec, large, setting, probe_type, live_loads) -> list:
    """Of a load_path study (vctx: the background_context): the large-deflection `setting` off, nothing to scale
    (live_loads: names of the features and couplings whose load the study scales), probes without a time series."""
    if vctx.study_type != LOAD_PATH_STUDY:
        return []
    path, issues = ('physics', physics_spec.name), []
    if not large:
        issues.append(Issue('error', path, f'a {LOAD_PATH_STUDY} study needs {setting}: without it the deflection is '
                                           'proportional to the load'))
    if not live_loads:
        issues.append(Issue('error', path, f'the {LOAD_PATH_STUDY} study has no load to raise (temperature and film '
                                           f'stress stay constant): add one, or untick {CONSTANT_LOAD} or '
                                           f'{CONSTANT_COUPLED}'))
    tabled = any(feature.enabled and feature.type == EQUILIBRIUM_PATH for feature in physics_spec.features)
    for feature in physics_spec.features:
        if feature.enabled and feature.type == probe_type:
            issues.append(Issue('info' if tabled else 'warning', feature_path(physics_spec, feature),
                                f"{probe_type} '{feature.name}' records solves and time steps: its values along the "
                                f"path are a column of the {EQUILIBRIUM_PATH} feature"
                                + ('' if tabled else ', which this model lacks')))
    return issues


def scaled_loads(vctx, physics_spec, load_types, constant_coupled=False) -> list:
    """Names of the enabled features of load_types without constant_load and, unless they stay constant, of the
    couplings that bring a force (a temperature is never scaled)."""
    return ([feature.name for feature in physics_spec.features if feature.enabled and feature.type in load_types
             and not (feature.params or {}).get(CONSTANT_LOAD)]
            + ([] if constant_coupled else force_couplings(vctx, physics_spec)))


def path_memory_items(what, context, unknowns) -> tuple:
    """Kept displacements of the points, two vectors each while a snapshot is read; () for the other studies."""
    if context.spec.study.type != LOAD_PATH_STUDY:
        return ()
    points = context.spec.study.settings.get('max_points', 60)
    points = int(points) if isinstance(points, (int, float)) else 60
    return ((f'{what}: displacements of the load path (host)', (points + 20) * FLOAT64_BYTES * unknowns),)


def path_iterations(context) -> int:
    """Newton iterations (one factorisation each) of the path; 0 for the other studies."""
    if context.study.type != LOAD_PATH_STUDY:
        return 0
    return _ITERATIONS_PER_POINT * int(context.study.counts.get('path_points', 60))
