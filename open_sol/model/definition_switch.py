"""Feature threshold_switch, offered by every physics type: a switch that a result of the run turns on and off
(thermostat, relay, fuse, limit switch). Its name stands for its on / off factor in the values it switches."""
# Not applied to a solver: feature values and material properties that name the switch follow it (BuildContext
# .follow_time, follow_parameters, follow_switches); model.switch_run attaches it to the runner, where
# coupling.threshold_switch finds the moments in the tick loop.
import math

import numpy as np

from ..core.solver_base import ResultNotSolved
from .definition_sensor import needed_derived_values
from .expressions import is_identifier, is_reserved_name, reserved_name_message
from .field_laws import field_laws
from .schema import (MESH_KINDS, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, output_field_names,
                     scalar_output_names)
from .sweep_reuse import refused_uses
from .switches import SWITCH_FEATURE, model_switches

SWITCH_PARAMS = (
    Param('watch', 'ref', None, label='Watched value', ref_kind='derived_value', optional=True,
          tip='The derived value that turns the switch on and off, for example the temperature at a point, the '
              'largest displacement or the current of a terminal.\n\nAdd it under Derived values first.',
          help='Name of a derived value over fields or scalar outputs (source null), read at every time step in its '
               'own unit; needed. It may name earlier derived values and this or other switches.'),
    Param('on_level', 'float', None, label='Turns on at', optional=True,
          tip='The switch turns on when the watched value reaches this level.\n\nA heater turns on at the lower level '
              'and off at the higher one; a cooler the other way round.',
          help='In the unit of the watched value. Below off_level: on when the value falls to it (heating '
               'thermostat); above off_level: on when it rises to it (cooling, overheat fan). The distance of the '
               'two is the hysteresis; it must not be 0. With latching only the level that ends the initial state '
               'is given.'),
    Param('off_level', 'float', None, label='Turns off at', optional=True,
          tip='The switch turns off when the watched value reaches this level.',
          help='In the unit of the watched value. Above on_level: off when the value rises to it; below on_level: '
               'off when it falls to it.'),
    Param('initial_state', 'choice', 'on', label='State at the start', choices=('on', 'off'),
          choice_labels=(('on', 'On'), ('off', 'Off')),
          tip='State before the run. If the watched value is already past the level that ends this state, the switch '
              'acts right at the start.',
          help='Every study but time_dependent keeps this state.'),
    Param('latching', 'bool', False, label='Acts only once',
          tip='The switch changes its state once and then stays as it is, like a fuse that has blown or a protection '
              'that must be reset by hand.',
          help='Leaves initial_state at the one level given (off_level when it starts on, on_level when it starts '
               'off; the other one stays empty) and never returns.'),
    Param('direction', 'choice', 'rising', label='Acts when the value is', choices=('rising', 'falling'),
          choice_labels=(('rising', 'Rising to the level'), ('falling', 'Falling to the level')),
          visible_if=(('latching', (True,)),),
          tip='A fuse acts when the temperature rises to its level, an undervoltage protection when the voltage '
              'falls to it.',
          help='rising: acts once the value is at or above the level; falling: at or below it. With two levels their '
               'order decides.'),
    Param('on_factor', 'float', 1.0, label='Factor when on',
          tip='Number that the name of the switch stands for while it is on.', help='1 = the full value.'),
    Param('off_factor', 'float', 0.0, label='Factor when off',
          tip='Number that the name of the switch stands for while it is off.\n\nUse a small number instead of 0 '
              'for a source that is only turned down, or for the conductivity of an open contact, which must stay '
              'above 0.',
          help='0 = nothing. on_factor and off_factor must differ.'),
)


# ---- result ----
def _phases(switch):
    """[(begin, end, on)] of a run."""
    times = [switch.start, *(time for time, _, _ in switch.moments), switch.end]
    states = [switch.initially_on, *(on for _, on, _ in switch.moments)]
    return [(begin, end, on) for begin, end, on in zip(times, times[1:], states)]


def _switch_result(session, _solver, _runtime, feature_spec, _options):
    switching = session.runner.switching
    switch = None if switching is None else next(item for item in switching.switches
                                                 if item.name == feature_spec.name)
    if switch is None or switch.start is None:
        raise ResultNotSolved(f"threshold switch '{feature_spec.name}': no time run has started")
    phases = _phases(switch)
    moments = [time for time, _, _ in switch.moments]
    nan = math.nan
    # the last complete on and off phases (the first phase starts with the run, the last one is cut by its end)
    lasted = {state: next((end - begin for begin, end, on in reversed(phases[1:-1]) if on is state), nan)
              for state in (True, False)}
    ons = [time for time, on, _ in switch.moments if on]
    offs = [time for time, on, _ in switch.moments if not on]
    cycle = max((times for times in (ons, offs) if len(times) > 1), key=lambda times: times[-1], default=None)
    period = duty = nan
    if cycle is not None:
        begin, end = cycle[-2:]
        period = end - begin
        duty = sum(stop - start for start, stop, on in phases if on and begin <= start and stop <= end) / period
    whole = switch.end - switch.start
    share = sum(end - begin for begin, end, on in phases if on) / whole if whole > 0.0 else nan
    return {'kind': 'xy', 'x': np.repeat([begin for begin, _, _ in phases] + [switch.end], 2)[1:-1],
            'x_label': 'Time', 'x_unit': 's', 'y_label': 'State (1 = on)',
            'series': {'state': np.repeat([float(on) for _, _, on in phases], 2)}, 'series_units': {'state': ''},
            'switchings': len(moments), 'first_switching': moments[0] if moments else nan,
            'last_switching': moments[-1] if moments else nan, 'on_time': lasted[True], 'off_time': lasted[False],
            'period': period, 'duty_cycle': duty, 'on_share': share,
            'switching_times': moments, 'switching_states': [int(on) for _, on, _ in switch.moments],
            'switching_values': [nan if value is None else float(value) for _, _, value in switch.moments],
            'latest_by': switching.delay_ticks * session.runner.dt_sync}


# ---- validation ----
def _name_problem(vctx, feature_spec) -> str:
    """Why the name of the switch cannot stand in expressions ('' : it can)."""
    name, spec = feature_spec.name, vctx.spec
    if not is_identifier(name):
        return f"'{name}' cannot be used in expressions: take letters, digits and _, not starting with a digit"
    if is_reserved_name(name):
        return reserved_name_message(name)
    taken = [('a parameter', {item.name for item in spec.parameters}),
             ('a derived value', {item.name for item in spec.derived_values}),
             ('a field or scalar output', {*output_field_names(spec, vctx.registry),
                                           *scalar_output_names(spec, vctx.registry)})]
    for what, names in taken:
        if name in names:
            return f"'{name}' is also the name of {what}; rename the switch"
    if sum(feature.name == name for _, feature in model_switches(spec)) > 1:
        return f"two switches are named '{name}'; rename one"
    return ''


def _level_problem(values) -> str:
    on_level, off_level = values['on_level'], values['off_level']
    if values['latching']:
        starts_on = values['initial_state'] == 'on'
        needed, other = ('off_level', 'on_level') if starts_on else ('on_level', 'off_level')
        if values[needed] is None or values[other] is not None:
            return (f"a latching switch that starts {'on' if starts_on else 'off'} acts once, at {needed}: give that "
                    f'level and leave {other} empty')
    elif on_level is None or off_level is None:
        return ('on_level and off_level are both needed; a switch that acts only once and has one level is latching '
                '(a fuse)')
    elif on_level == off_level:
        return ('on_level and off_level are equal: without a distance (hysteresis) the switch would turn on and off '
                'without end')
    return ''


def _watch_problem(spec, values) -> str:
    watch = values['watch']
    if watch is None:
        return 'watch: name the derived value that turns the switch on and off'
    if not any(derived.name == watch for derived in spec.derived_values):
        return ''   # an unknown name is reported at the parameter
    for derived in needed_derived_values(spec, watch):
        if derived.source is not None:
            return (f"watch: derived value '{derived.name}' reads the result '{derived.source}', which is made after "
                    'the run or from its whole history; watch a value over fields or scalar outputs (source null), '
                    'for a probe the field at its point')
    return ''


def _result_read(spec, physics_spec, feature_spec) -> bool:
    """True when a derived value or curve reads the switch's result (the times it acted at)."""
    key = f'{physics_spec.name}.{feature_spec.name}'
    sources = {derived.source for derived in spec.derived_values}
    inputs = {source for curve in spec.derived_curves for source in curve.inputs.values()}
    return any(isinstance(source, str) and source.partition(':')[0] == key for source in sources | inputs)


def _validate_switch(vctx, physics_spec, feature_spec, values):
    path, spec = feature_path(physics_spec, feature_spec), vctx.spec
    issues = [Issue('error', path, problem)
              for problem in (_name_problem(vctx, feature_spec), _watch_problem(spec, values), _level_problem(values))
              if problem]
    if values['on_factor'] == values['off_factor']:
        issues.append(Issue('error', path, 'on_factor and off_factor are equal: the switch would change nothing'))
    if issues:
        return issues
    name = feature_spec.name
    used, refused = refused_uses(spec, vctx.registry, name)
    issues += [Issue('error', where, f"{what} uses the switch '{name}': it is fixed when the model is built. A switch "
                                     'acts on values of features (drives, sources, loads, held values) and on '
                                     'material properties') for where, what in refused]
    issues += [Issue('error', ('material', material.name),
                     f"material '{material.name}' {law.property_name} uses the switch '{name}' together with the "
                     'electric field of its own physics, which solves such a value itself: a switch cannot act on it')
               for material, law in field_laws(spec, vctx.registry)
               if law.solved and name in law.expression.names]
    if not used and not _result_read(spec, physics_spec, feature_spec):
        issues.append(Issue('warning', path, f"no value uses the switch: write its name into what it switches, e.g. "
                                             f"a source of 'P0*{name}'. A switch may also only tell when it acts: a "
                                             f"derived value with source '{physics_spec.name}.{name}' reads that"))
    elif spec.study.type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, f"the switch stays {values['initial_state']} in this {spec.study.type} "
                                          'study: it acts in time_dependent studies only'))
    return issues


# ---- registration ----
THRESHOLD_SWITCH = FeatureType(
    SWITCH_FEATURE, 'Threshold switch', 'monitor', None, params=SWITCH_PARAMS, result_kind='xy', grids=MESH_KINDS,
    result_studies=(TIME_DEPENDENT_STUDY,),
    description='Turns values of the model on and off when a derived value reaches a level: thermostat, relay, fuse, '
                'limit switch. Offered by every physics type (it is not tied to the physics that holds it). The name '
                "of the feature stands for its factor (on_factor 1 / off_factor 0) wherever a feature value may "
                "change during a run: write 'P0*heater' into a heat source, 'I0*relay' into a terminal current. "
                'Values it can switch: those that take time t and those that follow a reused sweep (drives, sources, '
                'fluxes, loads, held temperatures), and material properties; anything fixed when the model is built '
                'is refused. In an external_circuit it opens and closes the switch element '
                'S<name> n+ n- model CONTROL(<name of the switch>). '
                'The moment is found inside the time step: a step in which the watched value reaches the level is '
                'taken again up to that moment, the switch acts, and the rest of the step follows, so on and off '
                'times converge at the order of the time integration. This needs every physics that steps in time to '
                'step at every time step (every = 1) and to be able to repeat a step (heat transfer, solids); '
                'quasi-static physics and couplings then follow at the end of each step. When the watched value jumps '
                "because a solid snaps through, the solid's Newton tolerance decides how late the snap is found "
                '(a bimetal disc: 2 K late at 1e-6, 0.03 K at 1e-8). In other models the switch acts at the '
                'end of the step in which the level is reached (with strides: at the next common step), and a '
                'warning names the delay. A level crossed and crossed back within one step is not seen. Studies other '
                "than time_dependent keep the initial state. Result 'xy': state (0 / 1) versus time; numbers for "
                'derived values: switchings, first_switching, last_switching, on_time and off_time (last complete '
                'ones), period and duty_cycle (last complete cycle), on_share (of the whole run), latest_by (largest '
                'delay, 0 = moments found) [s]; lists switching_times, switching_states, switching_values.',
    summary='A thermostat, relay, fuse or limit switch: turns sources and drives on and off when a result of the '
            'simulation reaches a level, and reports the period and the share of time it is on.',
    result=_switch_result, validate=_validate_switch)


def register(registry):
    """Offer the feature in every registered physics type; its self-test."""
    registry.register_shared_feature(THRESHOLD_SWITCH)
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    from .selftests_switch import SWITCH_SELFTEST_CASES
    return SWITCH_SELFTEST_CASES
