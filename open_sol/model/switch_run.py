"""Threshold switches of a built time_dependent model: attach_switches gives its runner the ThresholdSwitching that
reads the watched derived values on the live session and switches the values that name them."""
from ..core.solver_base import ResultNotSolved
from ..coupling.threshold_switch import ThresholdSwitch, ThresholdSwitching
from .analytic import derived_names
from .definition_sensor import needed_derived_values
from .definition_switch import SWITCH_PARAMS
from .schema import output_field_names, resolve_values, scalar_output_names
from .session import ScalarNotReported
from .switches import model_switches, switches_of


def _watched_physics(spec, registry, watch) -> frozenset:
    """Names of the physics whose fields or scalar outputs the derived value reads, directly or through others."""
    owners = {**output_field_names(spec, registry), **scalar_output_names(spec, registry)}
    names = frozenset().union(*(derived_names(derived) for derived in needed_derived_values(spec, watch)))
    return frozenset(owners[name][0] for name in names if name in owners)


def _reader(session, watch):
    """read() -> the watched derived value on the live session; None before its physics has a solution."""
    needed = needed_derived_values(session.spec, watch)

    def read():
        numbers = {}
        try:
            with session.shared_field_reads():
                for derived in needed:
                    numbers[derived.name] = session.derived_value(derived, earlier=numbers)
        except (ResultNotSolved, ScalarNotReported):
            if session.runner.t > session.runner.switching.started_at:
                raise   # the run has begun: a value that is never there would never switch
            return None
        return numbers[watch]
    return read


def attach_switches(session) -> ThresholdSwitching:
    """The ThresholdSwitching of a time_dependent model with switches, set on its runner (Session.runner.switching;
    the caller prepares the runner again)."""
    spec, parameters = session.spec, session.parameters
    switches = []
    for _, feature in model_switches(spec):
        values = resolve_values(SWITCH_PARAMS, feature.params, parameters)
        switches.append(ThresholdSwitch(
            feature.name, values['watch'], _reader(session, values['watch']),
            _watched_physics(spec, session.registry, values['watch']), values['on_level'], values['off_level'],
            values['initial_state'] == 'on', values['latching'], values['direction'] == 'rising',
            switches_of(parameters)[feature.name]))
    context = session.context
    session.runner.switching = ThresholdSwitching(
        session.runner, switches, context.switch_followers, parameters,
        lambda level, text: context.log(level, text, keep=False))
    return session.runner.switching
