"""Names of the threshold switches (feature threshold_switch) in the expressions of a model: with_switches puts each
switch beside the parameters with the factor it stands for, SwitchedParameters says which names those are."""
import itertools

from .expressions import ExpressionError, evaluate_scalar, is_identifier, is_reserved_name

SWITCH_FEATURE = 'threshold_switch'
MAX_CHECKED_SWITCHES = 4   # switches in one value whose on / off combinations a range check tries


class SwitchedParameters(dict):
    """{parameter: value} plus {switch: factor of its present state}; `switches`: {switch name: (off, on) factor}. The
    session's own is changed in place when a switch acts, so a derived value that names a switch reads its state."""

    def __init__(self, values, switches):
        super().__init__(values)
        self.switches = dict(switches)

    def copy(self):
        return SwitchedParameters(self, self.switches)


def switches_of(parameters) -> dict:
    """{switch name: (off, on) factor} of a parameter mapping ({} for plain parameters)."""
    return getattr(parameters, 'switches', {})


def model_switches(spec) -> list:
    """[(PhysicsSpec, FeatureSpec)] of the enabled threshold switches, in model order."""
    return [(physics, feature) for physics in spec.physics for feature in physics.features
            if feature.enabled and feature.type == SWITCH_FEATURE]


def with_switches(spec, parameters):
    """`parameters` with the switches of spec at their initial state (the same mapping without a switch). A switch
    whose name or factor is not usable is left out or stands at 1: its feature's validation says why."""
    switches, factors = {}, {}
    for _, feature in model_switches(spec):
        name, params = feature.name, feature.params if isinstance(feature.params, dict) else {}
        if name in parameters or name in switches or not is_identifier(name) or is_reserved_name(name):
            continue
        try:
            switches[name] = (evaluate_scalar(params.get('off_factor', 0.0), parameters),
                              evaluate_scalar(params.get('on_factor', 1.0), parameters))
        except (ExpressionError, TypeError, ValueError):
            switches[name] = (0.0, 1.0)
        factors[name] = switches[name][int(params.get('initial_state', 'on') != 'off')]
    return SwitchedParameters({**parameters, **factors}, switches) if switches else parameters


def switch_states(parameters, names):
    """Parameter mappings of the on / off combinations of the switches `names` (the first MAX_CHECKED_SWITCHES)."""
    switches = switches_of(parameters)
    names = sorted(names)[:MAX_CHECKED_SWITCHES]
    for factors in itertools.product(*(switches[name] for name in names)):
        yield {**parameters, **dict(zip(names, factors))}
