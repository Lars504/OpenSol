"""Model-layer pieces of the loads that stay constant while the others are scaled (linear_buckling, every structural
type: buckling_loads.py; load_path of shell, frame and nonlinear solids: load_path.py) or vibrate (frequency_response
of shell, beam and frame): the switch constant_load of the load features, the settings for inputs that are no feature,
their validation and estimate items."""
# One switch per load feature rather than a setting that lists feature names: it stands beside the load it describes,
# survives a rename or copy, and is seen where the load is edited. Inputs that no feature of the physics makes (coupled
# sources, the initial stress of the materials, the plate's prestress) have a setting of the physics each.
from dataclasses import replace
from functools import wraps

from ...core import time_estimate as te
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, Issue, Param, coupling_writes,
                             feature_path)
from .definition_common import plain_value
from .line_thermal import TEMPERATURE_SLOT   # = laminate.TEMPERATURE_SLOT

CONSTANT_LOAD = 'constant_load'
CONSTANT_COUPLED = 'constant_coupled_loads'
CONSTANT_INITIAL_STRESS = 'constant_initial_stress'

_BUCKLING_HELP = ('linear_buckling study: this load keeps its value while the load factor multiplies the others, so '
                  'the structure buckles under constant loads + load factor x the other loads (e.g. self-weight or an '
                  'assembly preload under a growing force). ')
_PATH_HELP = 'load_path study: the load acts in full from the start, the load factor scales only the others. '
_LINE_RESPONSE_HELP = ('frequency_response study: the load does not vibrate; the axial forces it causes stiffen or '
                       'soften the structure whose vibration the other loads drive (needs prestressed_modes). ')
CONSTANT_LOAD_PARAM = Param(
    CONSTANT_LOAD, 'bool', False, label='Constant load',
    help=_BUCKLING_HELP + 'The other studies ignore the switch.',
    tip='Tick for a load that is always there at full size, such as weight, while the buckling study raises the other '
        'loads. Only used by the linear buckling study.')
SHELL_CONSTANT_LOAD_PARAM = replace(
    CONSTANT_LOAD_PARAM,
    help=_BUCKLING_HELP + _PATH_HELP +
         'frequency_response study: the load does not vibrate; it only shapes and prestresses the '
                          'shell about which the other loads drive the vibration (needs prestressed_modes or '
                          'large_deflection). The other studies ignore the switch.',
    tip='Tick for a load that stays as it is, such as weight or an overpressure, while the others grow (buckling and '
        'load path studies) or vibrate (frequency response study).')
FRAME_CONSTANT_LOAD_PARAM = replace(
    CONSTANT_LOAD_PARAM,
    help=_BUCKLING_HELP + _PATH_HELP + _LINE_RESPONSE_HELP + 'The other studies ignore the switch.',
    tip='Tick for a load that stays as it is, such as weight, while the others grow (buckling and load path studies) '
        'or vibrate (frequency response study).')
BEAM_CONSTANT_LOAD_PARAM = replace(
    CONSTANT_LOAD_PARAM,
    help=_BUCKLING_HELP + _LINE_RESPONSE_HELP + 'The other studies ignore the switch.',
    tip='Tick for a load that stays as it is, such as weight, while the others grow (buckling study) or vibrate '
        '(frequency response study).')
CONSTANT_SUPPORT_PARAM = replace(
    CONSTANT_LOAD_PARAM, label='Constant displacement',
    help='linear_buckling study: the prescribed displacement keeps its value while the load factor multiplies the '
         'loads and displacements that are not constant (e.g. a pretension by a fixed stretch). Without a displacement '
         'there is nothing to keep. The other studies ignore the switch.',
    tip='Tick when the support is moved once and stays, while the buckling study raises the other loads. Only used '
        'by the linear buckling study.')
FRAME_CONSTANT_SUPPORT_PARAM = replace(
    CONSTANT_SUPPORT_PARAM,
    help=CONSTANT_SUPPORT_PARAM.help.replace('The other studies', _PATH_HELP.replace('the load acts', 'the prescribed '
                                             'displacement acts') + 'The other studies'),
    tip='Tick when the support is moved once and stays, while the buckling or load path study raises the other loads.')
CONSTANT_LAYER_PARAM = replace(
    CONSTANT_LOAD_PARAM, label='Constant film stress and voltage',
    help="linear_buckling study of a shell: the layer's film stress, voltage and bias voltage keep their values while "
         'the load factor multiplies the other loads (e.g. a film under tension that is heated; its thermal strain '
         'belongs to the thermal_load). The other studies ignore the switch.',
    tip='Tick when the built-in stress of this layer is always there, while the buckling study raises the other loads. '
        'Only used by the linear buckling study of a shell.')
CONSTANT_COUPLED_PARAM = Param(
    CONSTANT_COUPLED, 'bool', False, label='Coupled loads stay constant',
    help='linear_buckling study: what couplings bring from other physics (temperature, swelling, electromagnetic '
         'forces, ...) keeps its value while the load factor multiplies the other loads; off: the load factor '
         'multiplies it too. The other studies ignore the switch.',
    tip='Tick when the heat or force from another physics is always there in full, while the buckling study raises '
        'the loads of this one. Only used by the linear buckling study.')
SHELL_CONSTANT_COUPLED_PARAM = replace(
    CONSTANT_COUPLED_PARAM,
    help='What couplings bring from other physics keeps its value. linear_buckling study: temperature and forces, '
         'while the load factor multiplies the other loads; off: it multiplies them too. load_path study: the coupled '
         'forces (e.g. magnetic) act in full from the start; off: the load factor scales them. frequency_response '
         'study: the coupled forces do not vibrate, they only shape and prestress the shell about which the other '
         'loads drive the vibration (needs prestressed_modes or large_deflection); off: they are an amplitude of the '
         'drive (phase 0). In the last two a coupled temperature is constant either way. The other studies ignore the '
         'switch.',
    tip='Tick when the heat or force from another physics is always there in full, while the loads of this one grow '
        '(buckling and load path studies) or vibrate (frequency response study).')
CONSTANT_INITIAL_STRESS_PARAM = Param(
    CONSTANT_INITIAL_STRESS, 'bool', False, label='Initial stress stays constant',
    help='linear_buckling study: the initial_stress_* of the materials keep their values while the load factor '
         'multiplies the loads (e.g. a film or string with a built-in tension under growing heat); off: the load '
         'factor multiplies them too. The other studies ignore the switch.',
    tip='Tick when the built-in stress of the materials is always there, while the buckling study raises the loads. '
        'Only used by the linear buckling study.')


# ---- features ----
class _ConstantContext:
    """The BuildContext of a feature's second application: a sweep follower registered by it acts on the constant
    inputs."""

    def __init__(self, ctx, inputs):
        self._ctx, self._inputs = ctx, inputs

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def follow_parameters(self, raw_params, values, names, setter, solver, label) -> bool:
        def set_constant(*new_values):
            with self._inputs.active():
                setter(*new_values)
        return self._ctx.follow_parameters(raw_params, values, names, set_constant, solver, label)


def _applied_twice(apply):
    """apply, then in a linear_buckling study with constant_load ticked once more on the solver's constant inputs
    (buckling_loads.ConstantLoads)."""
    @wraps(apply)
    def run(ctx, solver, feature_spec, values, selection):
        runtime = apply(ctx, solver, feature_spec, values, selection)
        if values[CONSTANT_LOAD] and ctx.spec.study.type == LINEAR_BUCKLING_STUDY:
            inputs = solver.constant_load_inputs()
            with inputs.active():
                apply(_ConstantContext(ctx, inputs), solver, feature_spec, values, selection)
        return runtime
    return run


def with_constant_loads(features, loads, supports=()) -> tuple:
    """The FeatureTypes with the switch constant_load (added where a feature does not declare its own) on those named in
    loads and supports (prescribed displacements), kept by ConstantLoads."""
    params = {**{name: CONSTANT_LOAD_PARAM for name in loads}, **{name: CONSTANT_SUPPORT_PARAM for name in supports}}
    missing = set(params) - {feature.name for feature in features}
    if missing:
        raise ValueError(f"with_constant_loads: no feature type {', '.join(sorted(missing))}")

    def switched(feature):
        declared = any(param.name == CONSTANT_LOAD for param in feature.params)
        return feature.params if declared else (*feature.params, params[feature.name])
    return tuple(replace(feature, params=switched(feature), apply=_applied_twice(feature.apply))
                 if feature.name in params else feature for feature in features)


def with_constant_settings(create):
    """The physics type's create(ctx, physics_spec, values) whose solver takes the ticked settings constant_*."""
    @wraps(create)
    def created(ctx, physics_spec, values):
        solver = create(ctx, physics_spec, values)
        for name in (CONSTANT_COUPLED, CONSTANT_INITIAL_STRESS):
            if values.get(name):
                setattr(solver, name, True)
        return solver
    return created


# ---- validation ----
def _constant_settings(settings_values, names) -> list:
    return [name for name in names if settings_values.get(name)]


def without_displacement(types, names, parameters):
    """no_load of constant_load_issues: a feature of `types` whose displacements `names` are all unset or 0."""
    def no_load(feature):
        values = [(feature.params or {}).get(name) for name in names]
        return feature.type in types and all(value is None or plain_value(value, parameters) == 0.0 for value in values)
    return no_load


def constant_load_issues(vctx, physics_spec, settings_values, *, constant_settings=(), scaled_elsewhere=False,
                         no_load=lambda feature: False, read_by=None, settings_read_by=()) -> list:
    """linear_buckling: an error when every load is constant, for the model data that show it (scaled_elsewhere: other
    inputs that scale, e.g. an initial stress; couplings are taken as loads; no_load(feature): a load feature without a
    load, e.g. a support at 0); the solve refuses the rest. Other studies: an info for the ticked switches
    (constant_settings: names of the physics settings that are such switches; read_by: {other study type that reads the
    switch: feature types whose switch it reads}; settings_read_by: those other studies that read the settings)."""
    path = ('physics', physics_spec.name)
    switches = _constant_settings(settings_values, constant_settings)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    ticked = [feature for feature in enabled if (feature.params or {}).get(CONSTANT_LOAD)]
    if vctx.study_type != LINEAR_BUCKLING_STUDY:
        read = (read_by or {}).get(vctx.study_type, ())
        if vctx.study_type in settings_read_by:
            switches = []
        readers = ', '.join((LINEAR_BUCKLING_STUDY, *settings_read_by))
        return ([Issue('info', feature_path(physics_spec, feature),
                       f"constant_load of '{feature.name}' has no effect in this {vctx.study_type} study")
                 for feature in ticked if feature.type not in read]
                + [Issue('info', path, f'{name} has no effect in this {vctx.study_type} study (it is read by '
                                       f'{readers})') for name in switches])
    if not ticked or scaled_elsewhere:
        return []
    coupled = any(coupling.enabled and coupling.target == physics_spec.name for coupling in vctx.spec.couplings)
    if coupled and not settings_values.get(CONSTANT_COUPLED):
        return []
    loads = {feature.name for feature in vctx.registry.physics_type(physics_spec.type).features
             if any(param.name == CONSTANT_LOAD for param in feature.params)}
    if any(feature.type in loads and feature not in ticked and not no_load(feature) for feature in enabled):
        return []
    return [Issue('error', path, f"every load of {physics_spec.name} is constant "
                                 f"({', '.join(feature.name for feature in ticked)}): linear_buckling has no load left "
                                 'to scale; untick constant_load on the load that grows')]


def force_couplings(vctx, physics_spec) -> list:
    """Names of the enabled couplings that bring a force into the physics: every one that writes more than its
    temperature (one whose slots are unknown counts)."""
    return [coupling.name for coupling in vctx.spec.couplings
            if coupling.enabled and coupling.target == physics_spec.name
            and set(coupling_writes(vctx, coupling)) != {TEMPERATURE_SLOT}]


def response_constant_issues(vctx, physics_spec, has_static_state, types, coupled=(), *,
                             remedy='prestressed_modes or large_deflection (the vibration of the loaded '
                                    'shell)') -> list:
    """Errors for constant loads (feature types `types`; coupled: names of couplings whose force is kept constant) of a
    frequency response without a static state for them to act on; remedy: the settings that give one."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or has_static_state:
        return []
    return ([Issue('error', feature_path(physics_spec, feature),
                   f"the constant load '{feature.name}' changes nothing here: tick {remedy}, or switch the feature off")
             for feature in physics_spec.features
             if feature.enabled and feature.type in types and (feature.params or {}).get(CONSTANT_LOAD)]
            + [Issue('error', ('physics', physics_spec.name),
                     f"the force of '{name}', kept constant by {CONSTANT_COUPLED}, changes nothing here: tick "
                     f'{remedy}, or switch the coupling off') for name in coupled])


def coupled_drive_issues(vctx, physics_spec, remedy) -> list:
    """Warnings of a frequency_response whose drive takes the force of a coupling; remedy: how to keep it out."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return []
    return [Issue('warning', ('physics', physics_spec.name),
                  f"the static force of '{name}' acts as an amplitude (phase 0) that vibrates at every frequency of "
                  f'this {FREQUENCY_RESPONSE_STUDY} study. If it is a constant force, {remedy}')
            for name in force_couplings(vctx, physics_spec)]


# ---- estimates ----
def has_constant_part(physics_spec, settings_values, study_type, settings=(CONSTANT_COUPLED,)) -> bool:
    """Whether a linear_buckling study of this physics solves a constant state too."""
    return study_type == LINEAR_BUCKLING_STUDY and (
        bool(_constant_settings(settings_values, settings))
        or any(feature.enabled and (feature.params or {}).get(CONSTANT_LOAD) for feature in physics_spec.features))


def constant_memory_items(what, context, settings_values, entries, settings=(CONSTANT_COUPLED,)) -> tuple:
    """Host CSR of K_sigma of the constant loads, of the scaled ones and K + the first; () without constant loads."""
    if not has_constant_part(context.physics_spec, settings_values, context.spec.study.type, settings):
        return ()
    return ((f'{what}: K_sigma of constant and scaled loads (host CSR)', 3 * FLOAT64_CSR_ENTRY_BYTES * entries),)


def constant_time_items(what, context, settings_values, entries, work=()) -> tuple:
    """The second static state and its K_sigma; work: what its solve and the pivot count cost beyond the assembly."""
    if not has_constant_part(context.physics_spec, settings_values, context.spec.study.type):
        return ()
    return (te.TimeItem(f'{what}: state of the constant loads', 'solve', 1.0, 'guess',
                        (te.HostStream(12 * FLOAT64_CSR_ENTRY_BYTES * entries), *work)),)
