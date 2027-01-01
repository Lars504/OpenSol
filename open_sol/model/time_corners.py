"""Corners in time of the expressions of a model: where interpolate(t, ...) and temperature_cycle(t, ...) change their
slope. feature_corners: of the features of a physics, for solvers that divide a step there; corner_issues: what a
time_dependent run does with the corners of the others."""
import ast
import math

from ..core.piecewise_linear import PIECEWISE_LINEAR, corner_nodes
from .expressions import Expression, ExpressionError, expression_from_tree, parse_expression
from .schema import Issue, feature_path
from .time_stages import built_step, common_ticks, plan_stages

_ON_STEP = 1e-6   # share of a step a corner may lie beside its end


def _corners(text, parameters) -> set:
    """Times [s] of the corners in an expression; only calls whose first argument is a + b t with numbers."""
    if not any(name in text for name in PIECEWISE_LINEAR):
        return set()
    found = set()
    for node in ast.walk(parse_expression(text)):
        if not (isinstance(node, ast.Call) and node.func.id in PIECEWISE_LINEAR):
            continue
        first, *others = map(expression_from_tree, node.args)
        try:
            nodes, _ = corner_nodes(node.func.id, [other.evaluate(parameters) for other in others])
            at = [float(first.evaluate({**parameters, 't': t})) for t in (0.0, 1.0, 2.0)]
        except (ExpressionError, TypeError, ValueError):   # reported where the value is checked
            continue
        slope = at[1] - at[0]
        if slope == 0.0 or not math.isclose(at[2] - at[1], slope, rel_tol=1e-9):
            continue
        found.update(((nodes - at[0]) / slope).tolist())
    return found


def _texts(value):
    if isinstance(value, Expression):
        yield value.text
    elif isinstance(value, str):
        yield value


def _of_feature(feature, parameters) -> set:
    corners = set()
    for value in (feature.params or {}).values():
        for text in _texts(value):
            try:
                corners |= _corners(text, parameters)
            except ExpressionError:   # a name or another text, or reported where the value is checked
                continue
    return corners


def feature_corners(physics_spec, parameters) -> tuple:
    """Sorted times [s] > 0 of the corners in the parameters of the enabled features of a physics."""
    parameters = {name: value for name, value in parameters.items() if name != 't'}
    return tuple(sorted(time for time in set().union(*(_of_feature(feature, parameters)
                                                       for feature in physics_spec.features if feature.enabled))
                        if time > 0.0))


def _missed(corners, stages) -> list:
    """The corners inside a step of the stages [(duration, dt)]."""
    missed, begin = [], 0.0
    for duration, dt in stages:
        for corner in corners:
            steps = (corner - begin) / dt
            if begin < corner < begin + duration and abs(steps - round(steps)) > _ON_STEP:
                missed.append((corner, dt))
        begin += duration
    return missed


def corner_issues(vctx, values) -> list:
    """Infos of a time_dependent study for corners that fall inside a step of a physics that does not divide its steps
    there (PhysicsType.meets_corners)."""
    spec, registry, parameters = vctx.spec, vctx.registry, vctx.parameters
    step = built_step(spec, registry, parameters)
    if not math.isfinite(step):
        return []
    try:
        plan = plan_stages(values, step, common_ticks(spec))
    except ValueError:   # reported by stage_issues
        return []
    stages = [(stage.duration, stage.dt) for stage in plan] or [(values['duration'], step)]
    issues = []
    for physics_spec in spec.physics:
        try:
            physics_type = registry.physics_type(physics_spec.type)
        except KeyError:
            continue
        if physics_type.meets_corners or physics_type.steps_in_time is None:
            continue
        for feature in physics_spec.features:
            if not feature.enabled:
                continue
            missed = _missed(sorted(time for time in _of_feature(feature, parameters) if time > 0.0), stages)
            if missed:
                corner, dt = missed[0]
                issues.append(Issue('info', feature_path(physics_spec, feature), (
                    f'{len(missed)} corner{"s" if len(missed) > 1 else ""} of its course in time (the first at '
                    f'{corner:.6g} s) lie{"" if len(missed) > 1 else "s"} inside a step of {dt:.4g} s and '
                    'take effect up to a step late: choose a time step that divides every ramp and dwell, or give each '
                    'its row in the study setting stages')))
    return issues
