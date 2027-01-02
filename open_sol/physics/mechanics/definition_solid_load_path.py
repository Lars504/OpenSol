"""The load_path study of the nonlinear solids (nonlinear_solid, nonlinear_solid_3d; solid_load_path.py): the switch
constant_load of the load features, the features of the path, validation, and the estimate items of the path and of
the snap search (snap_through.py, continued_solid.py)."""
import re
from dataclasses import replace
from functools import wraps

from ...core import time_estimate as te
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, superlu_copy_bytes,
                                     superlu_host_bytes)
from ...model.schema import (LOAD_PATH_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, Issue, Param, feature_path)
from ...model.switches import model_switches
from .constitutive import ANNEALING, HYPERELASTIC, initial_history
from .definition_common import plain_value
from .definition_constant_loads import CONSTANT_LOAD
from .definition_load_path import (load_path_features, path_iterations, path_memory_items, probe_table_issues,
                                   scales_unread)
from .definition_material_laws import used_laws
from .load_path import SCALE_ALL, SCALE_LOADS, SCALE_TEMPERATURE
from .viscoelastic_laws import has_transition
from .snap_through import STABILITY_SOLVES

TEMPERATURE_FEATURE = 'temperature_change'
LOAD_FEATURES = ('displacement', 'boundary_load', 'body_force', 'pressure_load')
REMEMBERING_FEATURES = ('rigid_contact', 'contact_pair', 'self_contact', 'cohesive_interface')
_FACTORS = ('youngs_modulus_factor', 'poisson_ratio_factor')
_KEPT_STATES = 4     # before, after and tried state of a bisection, and the previous value's of a continued sweep

_CONSTANT_LOAD_PARAM = Param(
    CONSTANT_LOAD, 'bool', False, label='Constant load',
    help='load_path study: the load (or prescribed displacement) acts in full from the start, the load factor scales '
         'only the others. The other studies ignore the switch.',
    tip='Tick for a load that is always there at full size, such as weight, while the others grow in a load path '
        'study. Only used by that study.')


def _marking(apply):
    """apply, whose loads keep their value on a load path when constant_load is ticked."""
    @wraps(apply)
    def run(ctx, solver, feature_spec, values, selection):
        with solver.constant_loads(values[CONSTANT_LOAD]):
            return apply(ctx, solver, feature_spec, values, selection)
    return run


def with_load_path(features, grid, forces) -> tuple:
    """The FeatureTypes of a nonlinear solid on mesh kind `grid` with constant_load on its loads, equilibrium_path and
    load_cycle (forces: text of the reaction columns)."""
    missing = set(LOAD_FEATURES) - {feature.name for feature in features}
    if missing:
        raise ValueError(f"with_load_path: no feature type {', '.join(sorted(missing))}")
    return (*(replace(feature, params=(*feature.params, _CONSTANT_LOAD_PARAM), apply=_marking(feature.apply))
              if feature.name in LOAD_FEATURES else feature for feature in features),
            *load_path_features('solid_probe', (grid,), forces))


def _loads_something(vctx, feature) -> bool:
    """False for a displacement held at 0, which is a support."""
    values = [value for name, value in (feature.params or {}).items() if name.startswith('u_') and value is not None]
    return feature.type != 'displacement' or any(plain_value(value, vctx.parameters) != 0.0 for value in values)


def solid_path_issues(vctx, physics_spec, settings_values) -> list:
    """Of a load_path study: something to scale, laws and features without memory, probes without a time series; else
    an info for ticked switches."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    scales = settings_values.get('load_path_scales', SCALE_LOADS)
    if vctx.study_type != LOAD_PATH_STUDY:
        issues = [Issue('info', feature_path(physics_spec, feature),
                        f"constant_load of '{feature.name}' has no effect in this {vctx.study_type} study")
                  for feature in enabled if (feature.params or {}).get(CONSTANT_LOAD)]
        return issues + scales_unread(vctx, physics_spec, settings_values)
    issues = []
    coupled = [coupling.name for coupling in vctx.spec.couplings
               if coupling.enabled and coupling.target == physics_spec.name]
    heated = [feature.name for feature in enabled if feature.type == TEMPERATURE_FEATURE] + coupled
    loads = [feature.name for feature in enabled if feature.type in LOAD_FEATURES
             and not (feature.params or {}).get(CONSTANT_LOAD) and _loads_something(vctx, feature)]
    live = {SCALE_LOADS: loads, SCALE_TEMPERATURE: heated, SCALE_ALL: loads + heated}.get(scales, loads)
    if not live:
        issues.append(Issue('error', path, {
            SCALE_LOADS: f'the {LOAD_PATH_STUDY} study has no load to raise: add one, untick {CONSTANT_LOAD}, or set '
                         'load_path_scales to temperature to raise the temperature change',
            SCALE_TEMPERATURE: f'the {LOAD_PATH_STUDY} study raises the temperature, but the solid has no '
                               f'{TEMPERATURE_FEATURE} feature and no coupled temperature'}.get(
            scales, f'the {LOAD_PATH_STUDY} study has nothing to raise: add a load or a {TEMPERATURE_FEATURE}')))
    laws = list(used_laws(physics_spec, settings_values))
    remembering = sorted({model for model, _, _ in laws} - {'linear_elastic', *HYPERELASTIC})
    if remembering:
        issues.append(Issue('error', path, f"a {LOAD_PATH_STUDY} study needs laws without a history (linear_elastic, "
                                           f"{', '.join(HYPERELASTIC)}), got {', '.join(remembering)}: the state would "
                                           'depend on how the path is stepped'))
    if not remembering and not any(model in HYPERELASTIC for model, _, _ in laws):
        issues.append(Issue('warning', path, 'linear_elastic is a small-strain law: its path is a straight line '
                                             'without limit points. For large rotations and snap-through set '
                                             'material_model to neo_hookean'))
    if scales != SCALE_LOADS and heated:
        factors = sorted({name for _, values, _ in laws for name in _FACTORS if values.get(name) not in (None, '')}
                         | {'expansion_above_transition' for _, values, _ in laws if has_transition(values)})
        if factors:
            issues.append(Issue('error', path, f"load_path_scales {scales} does not work with {', '.join(factors)}: "
                                               'the path needs the exact slope of the stress over the temperature'))
    for feature in enabled:
        if feature.type in REMEMBERING_FEATURES:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"a {LOAD_PATH_STUDY} study takes no {feature.type}: contact, friction and damage "
                                'remember how they were loaded. Use a stationary study whose sweep continues from the '
                                'previous value (continue_previous)'))
    return issues + probe_table_issues(vctx, physics_spec, 'solid_probe')


# ---- estimates ----
def _snaps_watched(context, settings_values, curved_features) -> bool:
    """SnapThrough._may_snap from the model data, in a solve that ramps the loads."""
    study = context.spec.study.type
    if study not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, LOAD_PATH_STUDY) or (
            study == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') != 'quasi_static'
            and settings_values.get('initial_state') != 'static_equilibrium'):
        return False
    return bool(curved_features) or any(model in HYPERELASTIC
                                        for model, _, _ in used_laws(context.physics_spec, settings_values))


def _curved_features(context) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled
            and (feature.type in ('contact_pair', 'self_contact')
                 or feature.type == 'pressure_load' and feature.params.get('surface', 'deformed') == 'deformed'
                 or feature.type == 'rigid_contact' and feature.params.get('shape', 'plane') != 'plane')]


def _history_floats(context, settings_values) -> int:
    """Numbers a point keeps as its history, of the law with the most."""
    counts = [0]
    for model, values, _ in used_laws(context.physics_spec, settings_values):
        try:
            counts.append(sum(array.size for array in initial_history(model, 1, values).values())
                          + (18 if values.get(ANNEALING) not in (None, '') else 0))   # its reference strain and stress
        except (TypeError, ValueError, KeyError):   # constants that do not resolve here: their own error says so
            pass
    return max(counts)


def path_and_snap_memory(what, context, settings_values, unknowns, entries, points, columns, fill) -> list:
    """Host items: the committed states a snap search keeps (deformation, stress and history of the points; five vectors
    of the unknowns) with the Lanczos vectors of the stability test, the mass matrix of a continued sweep, and of a load
    path the displacements of its points, its SuperLU factor (fill: counted) and the copies of L and U that
    count the unstable motions."""
    items = []
    if _snaps_watched(context, settings_values, _curved_features(context)):
        state = (columns + 9 + _history_floats(context, settings_values)) * points + 5 * unknowns
        items.append((f'{what}: states and vectors of the snap-through search (host)',
                      FLOAT64_BYTES * (_KEPT_STATES * state + 2 * STABILITY_SOLVES * unknowns)))
    study = context.spec.study
    sweep = study.sweep if study.sweep is not None else getattr(study, 'reused_sweep', None)   # one value's build
    if getattr(sweep, 'continue_previous', False) is True:
        items.append((f'{what}: mass matrix of the damped motion of a snap and its scaled values (host, on the '
                      'pattern of the tangent)', 2 * FLOAT64_BYTES * entries))
    if context.spec.study.type == LOAD_PATH_STUDY:
        items.extend(path_memory_items(what, context, unknowns))
        items.append((f'{what}: SuperLU factor of the load path with the copies of L and U (counted fill)',
                      superlu_host_bytes(fill.entries, unknowns, entries, complex_values=False)
                      + superlu_copy_bytes(fill.entries, unknowns, complex_values=False)))
        items.append((f'{what}: tangent of the load path and its scaled copy (host CSR)',
                      2 * FLOAT64_CSR_ENTRY_BYTES * entries))
    return items


def kept_step_items(what, context, settings_values, unknowns, points, columns) -> list:
    """Host items of a solid that steps in time beside threshold switches: the start of the running step
    (nonlinear_state.step_state: point data and six vectors), kept until the next one."""
    if context.spec.study.type != TIME_DEPENDENT_STUDY or not model_switches(context.spec):
        return []
    state = (columns + 9 + _history_floats(context, settings_values)) * points + 6 * unknowns
    return [(f'{what}: start of the time step kept for threshold switches (host)', FLOAT64_BYTES * int(state))]


def switching_work(context) -> tuple:
    """What the run-time estimate leaves out beside threshold switches."""
    if context.spec.study.type != TIME_DEPENDENT_STUDY or not model_switches(context.spec):
        return ()
    return ('switchings of the threshold switches (each takes about 2 to 4 more time steps to find its moment, up to '
            '12 where the solid snaps)',)


def shown_field_items(what, context, elements, full_dofs, element_outputs, nodal_outputs) -> tuple:
    """(host items, run-backend items): the output fields of the shown state (float64, on every mesh element / dof)
    and the per-element float32 arrays of those another physics reads (state())."""
    spec, name = context.spec, context.physics_spec.name
    host = [(f'{what}: output fields of the shown state (host float64)',
             FLOAT64_BYTES * (element_outputs * elements + nodal_outputs * full_dofs))]
    words = set(re.findall(r'\w+', repr((spec.materials, spec.physics, spec.couplings))))
    published = context.registry.physics_type(context.physics_spec.type).state_fields
    read = [info.name for info in published if info.name in words or f'{name}_{info.name}' in words]
    return host, ([(f'{what}: fields handed to other physics (float32 per element)',
                    FLOAT32_BYTES * len(read) * elements)] if read else [])


def snap_time_items(what, context, settings_values, unknowns, increments, dimensions, solve_scale, per_step) -> tuple:
    """The STABILITY_SOLVES back substitutions of every increment of a solid that is watched."""
    if not _snaps_watched(context, settings_values, _curved_features(context)):
        return ()
    return (te.TimeItem(f'{what}: stability test of the accepted states', 'solve', increments * STABILITY_SOLVES,
                        'guess', (te.HostSolve(int(unknowns), dimensions=dimensions, scale=solve_scale),),
                        per_step=per_step),)


def path_time_items(what, context, unknowns, assembly_ops, dimensions, scale) -> tuple:
    """Newton iterations of a load path: one assembly, one host SuperLU and two solves each."""
    iterations = path_iterations(context)
    if not iterations:
        return ()
    return (te.TimeItem(f'{what}: Newton iterations of the load path', 'solve', iterations, 'guess',
                        (*assembly_ops, te.HostLU(int(unknowns), dimensions=dimensions, scale=scale),
                         te.HostSolve(2 * int(unknowns), dimensions=dimensions, scale=scale))),)

