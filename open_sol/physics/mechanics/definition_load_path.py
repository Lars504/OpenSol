"""The load_path study of the shell, the frame and the nonlinear solids (load_path.LoadPathFollowing): the
equilibrium_path feature with its table and stop condition, the load_cycle feature, the setting load_path_scales,
validation and the estimate items."""
from ...core.memory_estimate import FLOAT64_BYTES
from ...model.schema import LOAD_PATH_STUDY, FeatureType, Issue, Param, coupling_writes, feature_path
from .definition_constant_loads import CONSTANT_COUPLED, CONSTANT_LOAD, force_couplings
from .line_thermal import TEMPERATURE_SLOT
from .load_path import LOAD_PATH_SCALES, SCALE_ALL, SCALE_LOADS, SCALE_TEMPERATURE

EQUILIBRIUM_PATH, LOAD_CYCLE = 'equilibrium_path', 'load_cycle'
DRIVE_FORCE, DRIVE_DISPLACEMENT = 'force', 'displacement'
_ITERATIONS_PER_POINT = 5   # factorisations per point: Newton, the slope there, cuts and limit points (guess)

LOAD_PATH_SCALES_PARAM = Param(
    'load_path_scales', 'choice', SCALE_LOADS, label='Load path raises', choices=LOAD_PATH_SCALES,
    choice_labels=((SCALE_LOADS, 'The loads'), (SCALE_TEMPERATURE, 'The temperature'),
                   (SCALE_ALL, 'Loads and temperature')),
    help='load_path study: what the load factor multiplies. loads: the forces, pressures and drive voltages without '
         'constant_load (frames and nonlinear solids: and the prescribed displacements), while the temperature acts in '
         'full from the start. temperature: the temperature changes of the features and couplings, while every load is '
         'constant: with a '
         'change of dT the state at load factor f is that at f dT, and the two limit points of a bimetal snap '
         'disc are its two switching temperatures. all: both. Nonlinear solids raise no temperature that a stiffness '
         'factor of the material follows. The other studies ignore the setting.',
    tip='What grows along a load path study: the forces, or the temperature change, for example to find both snap '
        'temperatures of a bimetal disc. Only used by the load path study.')


def _apply_equilibrium_path(ctx, solver, feature_spec, values, selection):
    if values['stop_probe']:
        solver.add_path_stop(feature_spec.name, values['stop_probe'].split('.')[-1], values['stop_value'])
    return feature_spec.name


def _equilibrium_path_result(session, solver, name, feature_spec, options):
    return solver.path_table()


def _probe_issues(physics_spec, feature_spec, name, value, probe_type) -> list:
    """An error where the parameter `name` names no enabled probe of the physics."""
    probes = [f'{physics_spec.name}.{feature.name}' for feature in physics_spec.features
              if feature.enabled and feature.type == probe_type]
    if not value or value in probes:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"{name} '{value}' is no enabled {probe_type} of '{physics_spec.name}' (there: "
                  f"{', '.join(probes) or 'none'})")]


def _validate_equilibrium_path(probe_type):
    def validate(vctx, physics_spec, feature_spec, values):
        return _probe_issues(physics_spec, feature_spec, 'stop_probe', values.get('stop_probe'), probe_type)
    return validate


def _apply_load_cycle(ctx, solver, feature_spec, values, selection):
    solver.add_load_cycle(feature_spec.name, values['probe'].split('.')[-1], values['driven_by'] == DRIVE_FORCE)
    return feature_spec.name


def _load_cycle_result(session, solver, name, feature_spec, options):
    return solver.load_cycle_table(name)


def _validate_load_cycle(probe_type):
    def validate(vctx, physics_spec, feature_spec, values):
        issues = _probe_issues(physics_spec, feature_spec, 'probe', values.get('probe'), probe_type)
        scales = (physics_spec.settings or {}).get('load_path_scales', SCALE_LOADS)
        if vctx.study_type == LOAD_PATH_STUDY and scales != SCALE_LOADS:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f'load_path_scales {scales}: loading and unloading are evaluated for loads and '
                                'prescribed displacements only. The temperatures at which the structure snaps are the '
                                f'limit_load_factors of the {EQUILIBRIUM_PATH} feature'))
        return issues
    return validate


def load_path_features(probe_type, grids, forces) -> tuple:
    """equilibrium_path_feature and load_cycle_feature."""
    return equilibrium_path_feature(probe_type, grids, forces), load_cycle_feature(probe_type, grids)


def load_cycle_feature(probe_type, grids) -> FeatureType:
    return FeatureType(
        LOAD_CYCLE, 'Loading and unloading', 'monitor', None, result_kind='table', grids=tuple(grids),
        params=(
            Param('probe', 'ref', None, label='Travel probe', ref_kind='feature',
                  help=f"'physics.feature' key of the {probe_type} of this physics that measures the travel: the "
                       'displacement of the loaded (or moved) point along the force. Any probe that stays in '
                       'proportion to the travel of the scaled loads will do; with another one (e.g. the middle of a '
                       'plate under pressure) the forces are nan, load factors and energies hold.',
                  tip='The probe at the point that is pushed, recording its movement in the direction of the push.'),
            Param('driven_by', 'choice', DRIVE_FORCE, label='Driven by', choices=(DRIVE_FORCE, DRIVE_DISPLACEMENT),
                  choice_labels=((DRIVE_FORCE, 'A force (dead weight)'), (DRIVE_DISPLACEMENT, 'A displacement')),
                  help='What a slow test raises and lowers again. force: it keeps its value while the structure jumps, '
                       'the travel changes. displacement: the travel of the loads (the prescribed displacement) keeps '
                       'its value, the force changes. Independent of what the load path scales: both are read off the '
                       'same path.',
                  tip='How the structure is pushed.\n\nForce: like a weight that is made heavier. Displacement: like a '
                      'testing machine that moves slowly and measures the force.')),
        summary='Reads loading and unloading off a computed load path: jumps, peak force and the energy lost in the '
                'loop.',
        description=('Loading from the first state to the end of the path and unloading back to the force or travel of '
                     'the start, taken from the points of the last load_path study without a further solve: the '
                     'structure follows a stable stretch until it ends and then jumps, at the same driven quantity, to '
                     'the next stable state along the path (the nearest one: a jump with little damping may carry it '
                     'further). Stop the path where unloading shall start. Needs load_path_scales loads, and only '
                     "forces or only prescribed displacements under the load factor. Result 'table' in the order "
                     'passed: unloading (0 / 1), jump (1: first state after a jump), load_factor, force and travel '
                     '(the probe from its first value, both positive the way the structure is driven). Extras: '
                     'peak_force (largest force of the loading curve after which it falls), jump_force and '
                     'force_after_jump (before and after the first jump of the loading), jump_travel (its length), '
                     'return_force (at which it first jumps back), n_jumps, n_return_jumps, work_loading, '
                     'work_unloading, lost_energy (area of the loop; energy_unit: J, per metre of depth J/m), returned '
                     '(0: the structure stays snapped; lost_energy is then nan, as part of the work is stored), '
                     'stopped (why the evaluation ended early, also a warning of the run). nan: there is none. Points '
                     'of smaller steps sharpen the jumps of a driven displacement, which are interpolated.'),
        apply=_apply_load_cycle, result=_load_cycle_result, validate=_validate_load_cycle(probe_type),
        result_studies=(LOAD_PATH_STUDY,))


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
                     'first_limit_load_factor (the snap-through load; nan without one), second_limit_load_factor '
                     '(where the structure snaps back when the load falls again; nan without one), last_load_factor, '
                     'ended (why '
                     'the path stops). Snap-through load versus a parameter: a derived value with source '
                     "'<physics>.<this feature>', expression first_limit_load_factor, operation last."),
        apply=_apply_equilibrium_path, result=_equilibrium_path_result, validate=_validate_equilibrium_path(probe_type),
        result_studies=(LOAD_PATH_STUDY,))


def scales_unread(vctx, physics_spec, settings_values) -> list:
    """An info for a load_path_scales that another study does not read."""
    if vctx.study_type == LOAD_PATH_STUDY or settings_values.get('load_path_scales', SCALE_LOADS) == SCALE_LOADS:
        return []
    return [Issue('info', ('physics', physics_spec.name),
                  f'load_path_scales is read only by a {LOAD_PATH_STUDY} study')]


def scaled_heat(vctx, physics_spec) -> list:
    """Names of what brings a temperature that a load path can scale: thermal_load features without constant_load,
    couplings that write the temperature."""
    return ([feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'thermal_load'
             and not (feature.params or {}).get(CONSTANT_LOAD)]
            + [coupling.name for coupling in vctx.spec.couplings if coupling.enabled
               and coupling.target == physics_spec.name and TEMPERATURE_SLOT in coupling_writes(vctx, coupling)])


def load_path_issues(vctx, physics_spec, settings_values, setting, probe_type, live_loads) -> list:
    """Of a load_path study of a shell or frame (vctx: the background_context): the large-deflection `setting` off,
    nothing to scale (live_loads: names of the features and couplings whose load the study can scale), probes without a
    time series."""
    if vctx.study_type != LOAD_PATH_STUDY:
        return scales_unread(vctx, physics_spec, settings_values)
    large, scales = settings_values.get(setting), settings_values.get('load_path_scales', SCALE_LOADS)
    heat = scaled_heat(vctx, physics_spec)
    live_loads = {SCALE_TEMPERATURE: heat, SCALE_ALL: live_loads + heat}.get(scales, live_loads)
    path, issues = ('physics', physics_spec.name), []
    if not large:
        issues.append(Issue('error', path, f'a {LOAD_PATH_STUDY} study needs {setting}: without it the deflection is '
                                           'proportional to the load'))
    if not live_loads:
        issues.append(Issue('error', path, f'the {LOAD_PATH_STUDY} study has nothing to raise with load_path_scales '
                                           f'{scales} (film stress stays constant): add a '
                                           + {SCALE_LOADS: 'load', SCALE_TEMPERATURE: 'thermal_load'}.get(
                                               scales, 'load or a thermal_load')
                                           + f', untick {CONSTANT_LOAD} or {CONSTANT_COUPLED}, or change the setting'))
    return issues + probe_table_issues(vctx, physics_spec, probe_type)


def probe_table_issues(vctx, physics_spec, probe_type) -> list:
    """Point probes of a load_path study have no time series: their column of the equilibrium_path table."""
    issues = []
    tabled = any(feature.enabled and feature.type == EQUILIBRIUM_PATH for feature in physics_spec.features)
    read = {(feature.params or {}).get('probe') for feature in physics_spec.features
            if feature.enabled and feature.type == LOAD_CYCLE}
    for feature in physics_spec.features:
        if feature.enabled and feature.type == probe_type and f'{physics_spec.name}.{feature.name}' not in read:
            issues.append(Issue('info' if tabled else 'warning', feature_path(physics_spec, feature),
                                f"{probe_type} '{feature.name}' records solves and time steps: its values along the "
                                f"path are a column of the {EQUILIBRIUM_PATH} feature"
                                + ('' if tabled else ', which this model lacks')))
    return issues


def scaled_loads(vctx, physics_spec, load_types, constant_coupled=False) -> list:
    """Names of the enabled features of load_types without constant_load and, unless they stay constant, of the
    couplings that bring a force."""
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
