"""Continued sweeps (SweepSpec.continue_previous, hysteresis): what refuses them (continue_issues), the state that goes
from one value to the next (carried_state, continue_session)."""
# Each value is a build of its own; its stationary solve starts from the converged state of the value before
# (solver_hooks.ContinuedSweepSolver), so the result depends on the order of the values, which may repeat and turn back.
# Their sweep table has 'continued': True: curves over the parameter keep the order of the sweep.
# warm_start is no such thing: it speeds a solve up, extrapolates over two values and falls back to a cold solve.
# A failed value ends the branch: nothing after it is solved, since it would not be the state this history leads to.
from .schema import STATIONARY_STUDY, Issue, known_physics
from .solver_hooks import ContinuedSweepSolver
from .sweep_reuse import _value_uses, live_parameter_names

SWEEP_BROKEN = 'not solved: the continued sweep (continue_previous) broke at {parameter} = {value:g}'


def continue_issues(spec, registry) -> list:
    """Issues of a sweep with continue_previous: errors for a study or setting that has no such state, a swept
    parameter that reaches the geometry, a mesh, the domain or a material, and a model without a physics that keeps its
    state; an info naming the physics that solve every value anew."""
    sweep, issues = spec.study.sweep, []

    def refuse(text, path=('study',)):
        issues.append(Issue('error', path, f'sweep continue_previous: {text}'))
    if spec.study.type != STATIONARY_STUDY:
        refuse(f'the {spec.study.type} study has no static state to go on from; it works with a {STATIONARY_STUDY} '
               'study (in time: one time_dependent study whose loads follow t)')
    settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
    if settings.get('warm_start') is True:
        refuse('switch warm_start off: it extrapolates the start and falls back to the undeformed state, which would '
               'erase the history')
    if settings.get('parity_sectors') is True:
        refuse('switch parity_sectors off: each sector is a build of its own')
    if sweep.reuse_build is True:
        refuse('switch reuse_build off: every value is a build that takes over the last state')
    if spec.study.adaptation is not None:
        refuse('clear the mesh refinement (adaptation): the state needs the same mesh at every value')
    entries = list(known_physics(spec, registry))
    keeping = [physics.name for physics, physics_type in entries if physics_type.continues_sweep]
    if not keeping:
        refuse('no physics of this model keeps a state from one value to the next (nonlinear_solid and '
               'nonlinear_solid_3d do); every value would be solved anew')
    elif len(keeping) < len(entries):
        others = ', '.join(physics.name for physics, _ in entries if physics.name not in keeping)
        issues.append(Issue('info', ('study',), f"sweep continue_previous: {', '.join(keeping)} goes on from the "
                                                f'state of the previous value; {others} solves every value anew'))
    if sweep.parameter in {item.name for item in spec.parameters}:
        live = live_parameter_names(spec, sweep.parameter)
        for path, what, names, _, _ in _value_uses(spec, registry):
            if path[0] in ('geometry', 'mesh', 'material') and not names.isdisjoint(live):
                refuse(f'{what} uses {", ".join(sorted(names & live))}, which the sweep changes: a state cannot be '
                       'carried over to another body, mesh or material. Sweep a load, a prescribed displacement or a '
                       'temperature', path)
    return issues


def refuse_misfits(spec, registry) -> None:
    """ValueError with the first refusal of continue_issues (validation of the full spec names every one)."""
    refusals = [issue.message for issue in continue_issues(spec, registry) if issue.level == 'error']
    if refusals:
        raise ValueError(refusals[0] + (f' (and {len(refusals) - 1} more)' if len(refusals) > 1 else ''))


def carried_state(session, value, mesh_key) -> dict:
    """What the next value starts from: the states of the ContinuedSweepSolvers of a computed value's session."""
    return {'value': float(value), 'mesh_key': mesh_key,
            'states': {name: solver.continued_state() for name, solver in session.runner.physics.items()
                       if isinstance(solver, ContinuedSweepSolver)}}


def continue_session(session, carried, parameter, value, same_mesh) -> None:
    """Hand the previous value's states to the solvers of a new build; ValueError where one cannot take it."""
    if not same_mesh:
        raise ValueError(f"the mesh at {parameter} = {value:g} differs from the one at {carried['value']:g}: a "
                         'continued sweep (continue_previous) needs the same mesh at every value')
    solvers = {name: solver for name, solver in session.runner.physics.items()
               if isinstance(solver, ContinuedSweepSolver)}
    if solvers.keys() != carried['states'].keys():
        raise ValueError('a continued sweep (continue_previous) needs the same physics at every value')
    for name, solver in solvers.items():
        solver.continue_from(carried['states'][name], parameter, carried['value'], value)
