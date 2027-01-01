"""The reaction_history feature of the structural and solid types (reaction_history.py): with_reaction_history adds it
to a type's features and registers the supports it reads."""
from dataclasses import replace
from functools import wraps

from ...core import time_estimate as te
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, feature_path
from .definition_common import SUPPORT_FEATURES
from .reaction_history import add_reaction_history, register_reactions

REACTION_HISTORY = 'reaction_history'
_SPRINGS = 'spring_support'


def _apply(ctx, solver, feature_spec, values, selection):
    return add_reaction_history(solver) if ctx.spec.study.type == TIME_DEPENDENT_STUDY else None


def reaction_time_items(context, entries, solves, kind, per_step) -> tuple:
    """TimeItems of a linear solid on triangles / tetrahedra with an enabled reaction_history: one host product K u
    (`entries` values of K) per support and solve. The other types keep the forces of a solve: nothing to add."""
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    if not per_step or not any(feature.type == REACTION_HISTORY for feature in features):
        return ()
    supports = sum(feature.type in SUPPORT_FEATURES for feature in features)
    return (te.TimeItem('support forces over time: K u per support', 'solve', supports * solves, kind,
                        (te.HostStream((FLOAT64_BYTES + INT32_BYTES) * entries), te.PythonCalls(20)),
                        per_step=per_step),)


def _registered(feature):
    """The FeatureType of a support, which tells the solver how its forces are read."""
    @wraps(feature.apply)
    def apply(ctx, solver, feature_spec, values, selection):
        runtime = feature.apply(ctx, solver, feature_spec, values, selection)
        register_reactions(solver, feature_spec.name,
                           lambda: feature.result(None, solver, runtime, feature_spec, {}))
        return runtime
    return replace(feature, apply=apply)


def with_reaction_history(features, support_result, grids, also=()) -> tuple:
    """features with reaction_history on `grids`; supports: the features whose result function is support_result,
    spring_support and the feature types named in `also`."""
    supports = [feature.name for feature in features
                if feature.result is support_result or feature.name in (_SPRINGS, *also)]
    if not supports:
        raise ValueError('with_reaction_history: no feature has the result function of the supports')

    def validate(vctx, physics_spec, feature_spec, values):
        if any(feature.enabled and feature.type in supports for feature in physics_spec.features):
            return []
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"'{physics_spec.name}' has no support whose force could be recorded ({', '.join(supports)})")]
    return (*(_registered(feature) if feature.name in supports else feature for feature in features), FeatureType(
        REACTION_HISTORY, 'Support forces over time', 'monitor', None, result_kind='table', grids=tuple(grids),
        summary='Records the force of every support at each time step, for example to plot force over travel.',
        description=(f"The forces of every support of this physics ({', '.join(supports)}) after each step of a "
                     "time_dependent study, without a further solve. Result 'table', one row per step: time [s], the "
                     'point probes of a shell, frame or nonlinear solid (their feature names), then '
                     '<support>_F_x, .. as in the result of each support. A curve over the column of a probe follows '
                     'the time, so loading and unloading draw a loop. A step in which nothing changes (static states '
                     'under constant loads) adds no row. load_path study: the equilibrium_path feature has these '
                     'columns per point.'),
        apply=_apply,
        result=lambda session, solver, history, feature_spec, options: history.table(),
        validate=validate, result_studies=(TIME_DEPENDENT_STUDY,)))
