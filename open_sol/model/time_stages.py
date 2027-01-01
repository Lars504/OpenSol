"""Stages of a time-dependent run (study setting `stages`): rows (duration, output_interval, time_step) run one after
the other on one clock with one state. Here: the setting's param and checks, the plan of a run (plan_stages: steps per
stage, for study._run_time_dependent) and the counts for the estimates, which size a run by its steps: step_duration is
the duration / time_step rule's duration for a staged run.

Each stage is divided into a whole number of equal steps, at most its time_step (0: the runner's own step) and a
multiple of MultiphysicsRunner.common_ticks, so that it ends exactly and no averaging window crosses the end; the
physics' own time steps scale together (MultiphysicsRunner.change_step)."""
import math
from dataclasses import dataclass

from .schema import Issue, Param, resolve_values

STAGES = 'stages'
_ROUND = 1e-9   # relative: a duration this little over a whole number of steps takes that number


@dataclass(frozen=True)
class Stage:
    """One planned stage: steps = its whole number of steps of dt [s] (None: the steps of the build, which cannot
    change, to the nearest one)."""
    duration: float
    output_interval: float   # [s] from its start; 0: the state at its end only
    dt: float
    steps: int | None


def _stored_times(rows) -> int:
    """Snapshots of the rows: the start, every output interval and the end of each stage."""
    return 1 + sum(max(math.ceil(duration / interval - _ROUND), 1) if interval > 0.0 else 1
                   for duration, interval, _ in rows)


def _totals(rows) -> dict:
    """What the other settings of the study mean with stages (Param.derives)."""
    return {'duration': float(sum(duration for duration, _, _ in rows)), 'output_interval': 0.0,
            'n_snapshots': _stored_times(rows)}


STAGES_PARAM = Param(
    STAGES, 'table', None, label='Stages', optional=True, min=0.0, derives=_totals,
    columns=(('duration', 's'), ('output_interval', 's'), ('time_step', 's')),
    help='Time steps of different length. Rows [duration, output_interval, time_step], run one after the other as '
         'one run (one clock, one state): e.g. [[345600, 3600, 3600], [120, 30, 30], [7200, 3600, 3600]] = 96 h in 1'
         ' h steps, 2 min in 30 s steps, 2 h in 1 h steps. Replaces duration, output_interval and n_snapshots (the '
         'duration is the sum). time_step: the largest step of the stage, 0 = as set in the physics; with several '
         'physics the time_step of each scales by the same factor, the shortest becoming this value; physics with '
         'adaptive steps take it as their longest step. Every stage is divided into whole steps (and whole windows '
         'of `every` ticks), so it ends exactly; corners of waveforms inside a step are met as in any run. '
         'output_interval counts from the start of the stage; 0 = only its end. The start and the end of every stage'
         ' are always stored. A matrix factored per step length is kept within a stage. Checks that judge the '
         'time_step of a physics judge its setting, not the stages. Types with a fixed step (em_fdtd_*, '
         'elastic_waves, lattice-Boltzmann and compressible flow, superfluid films) and 3D sliding interfaces take '
         'stages with time_step 0 only.',
    tip='Parts of the run with their own time steps, one line each: duration, time between stored snapshots, time '
        'step.\n\nExample: 345600, 3600, 3600 for 96 hours in steps of an hour, then 120, 30, 30 for two minutes in '
        'steps of 30 s.\n\n'
        '- Replaces the duration, the output interval and the number of snapshots above.\n'
        '- Time step 0 keeps the one set in the physics. With several physics all their steps change by the same '
        'factor.\n- Snapshot interval 0 stores only the end of that part.')


def stage_rows(values) -> list:
    """The (duration, output_interval, time_step) rows [s] of resolved study settings; [] without stages."""
    return list(values.get(STAGES) or ())


def _steps(duration, longest, common) -> int:
    """Equal steps of at most `longest` that fill the duration, a multiple of `common`."""
    return common * max(math.ceil(duration / (longest * common) * (1.0 - _ROUND)), 1)


def plan_stages(values, built_step, common=1, refusal='') -> list:
    """[Stage] of a run whose physics were built for steps of built_step [s]; common: runner.common_ticks. refusal: why
    the step cannot change (then ValueError for a stage with another step). [] without stages."""
    plan = []
    for number, (duration, interval, time_step) in enumerate(stage_rows(values), 1):
        if not duration > 0.0:
            raise ValueError(f'study setting stages, row {number}: the duration must be > 0 s, got {duration:g}')
        asked = time_step if time_step > 0.0 else built_step
        if refusal:
            if abs(asked - built_step) > _ROUND * built_step:
                raise ValueError(f'study setting stages, row {number}: {refusal} (its step is {built_step:.6g} s): set '
                                 'time_step 0')
            plan.append(Stage(duration, interval, built_step, None))
            continue
        steps = _steps(duration, asked, common)
        dt = duration / steps
        plan.append(Stage(duration, interval, asked if abs(dt - asked) <= 1e-12 * asked else dt, steps))
    return plan


def planned_steps(values, built_step, common=1) -> int:
    """Steps of the runner over the whole run, for the estimates."""
    rows = stage_rows(values)
    if not rows:
        return max(int(round(float(values['duration']) / built_step)), 0)
    return sum(_steps(duration, time_step if time_step > 0.0 else built_step, common)
               for duration, _, time_step in rows if duration > 0.0)


def common_ticks(spec) -> int:
    """runner.common_ticks of a spec: of the enabled physics and couplings whose every is a number."""
    return math.lcm(1, *(item.every for item in (*spec.physics, *spec.couplings) if getattr(item, 'enabled', True)
                         and type(getattr(item, 'every', None)) is int and item.every > 0))


def built_step(spec, registry, parameters) -> float:
    """The shortest time_step [s] set in the physics that step in time; inf when none states one."""
    from .meshing import physics_settings
    steps = []
    for physics_spec in spec.physics:
        try:
            physics_type = registry.physics_type(physics_spec.type)
            settings = physics_settings(physics_type, physics_spec, parameters)
            if physics_type.steps_in_time is not None and physics_type.steps_in_time(settings):
                steps.append(float(settings.get('time_step') or 0.0))
        except (KeyError, ValueError, TypeError):   # reported by validate
            continue
    return min((step for step in steps if step > 0.0), default=math.inf)


def step_duration(spec, registry, parameters, values=None):
    """[s] The duration for the rule `steps of a physics = duration / its time_step`: the steps of the stages times the
    shortest time_step; without stages the duration itself. values: resolved study settings. None when the study has no
    duration or its settings do not resolve (reported by validate)."""
    if values is None:
        study = spec.study
        try:
            values = resolve_values(registry.study_type(study.type).params,
                                    study.settings if isinstance(study.settings, dict) else {}, parameters)
        except (KeyError, ValueError, TypeError):
            return None
    duration = values.get('duration')
    if not isinstance(duration, (int, float)) or not stage_rows(values):
        return duration
    step = built_step(spec, registry, parameters)
    return planned_steps(values, step, common_ticks(spec)) * step if math.isfinite(step) else duration


def stage_issues(vctx, values) -> list:
    """StudyType.validate part: rows without a duration, physics whose step cannot change, windows of `every` ticks that
    force far shorter steps, and a duration setting the stages replace."""
    rows = stage_rows(values)
    if not rows:
        return []
    path, issues = ('study',), []
    for number, (duration, _, _) in enumerate(rows, 1):
        if not duration > 0.0:
            issues.append(Issue('error', path, f'stages, row {number}: the duration must be > 0 s'))
    if issues:
        return issues
    spec, registry, parameters = vctx.spec, vctx.registry, vctx.parameters
    if any(time_step > 0.0 for _, _, time_step in rows):
        for physics_spec in spec.physics:
            try:
                physics_type = registry.physics_type(physics_spec.type)
            except KeyError:
                continue
            settings = vctx.values(physics_type.settings, physics_spec.settings)
            if (physics_type.fixed_time_step and settings is not None and physics_type.steps_in_time is not None
                    and physics_type.steps_in_time(settings)):
                issues.append(Issue('error', path, f"stages: physics '{physics_spec.name}' cannot change its time step "
                                                   f'during a run: {physics_type.fixed_time_step}; set time_step 0 in '
                                                   'every row'))
    step, common = built_step(spec, registry, parameters), common_ticks(spec)
    for number, (duration, _, time_step) in enumerate(rows, 1):
        asked = time_step if time_step > 0.0 else step
        if common > 1 and math.isfinite(asked):
            taken = duration / _steps(duration, asked, common)
            if 2.0 * taken < asked:
                issues.append(Issue('warning', path, (
                    f'stages, row {number}: {duration:.6g} s take {_steps(duration, asked, common):,} steps of '
                    f'{taken:.4g} s, far shorter than {asked:.4g} s, because a stage ends with a whole window of the '
                    f'{common} steps set by `every` of the physics and couplings: lower `every`, or join the stage to '
                    'its neighbour')))
    raw = spec.study.settings.get('duration')
    if isinstance(raw, (int, float)) and abs(float(raw) - values['duration']) > _ROUND * values['duration']:
        issues.append(Issue('info', path, f"the stages last {values['duration']:.6g} s together; the setting duration "
                                          f'({float(raw):.6g} s) is not used'))
    return issues
