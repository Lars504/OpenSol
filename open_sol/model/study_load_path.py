"""The 'load_path' StudyType: background physics to a stationary fixed point, then per structure with solve_load_path
(shell with large_deflection, frame with large_rotation, nonlinear solid) its equilibria over the load factor of all
loads that are not constant or of the temperature, through limit points (snap-through, snap-back); one labelled snapshot
per equilibrium, the last one stays shown."""
from ..core.memory_estimate import EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE
from .schema import LOAD_PATH_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import LoadPathSolver
from .study import (Cancelled, LogEvent, _background_fixed_point_params, _background_stage, _count_progress,
                    _numbered_snapshots, _physics_text, _scipy_issues, _selected_physics, _solver_roles, run_clock)

STUDY_NAME = LOAD_PATH_STUDY
_STAGE = 'Load path'
_TICK_UNIT = 'path point'
_SOLVED_TYPES_TEXT = 'shell with large_deflection, frame with large_rotation or nonlinear solid'


def _run_load_path(session, values, emit, control, service):
    """Background physics to a stationary fixed point, then the path of every solved structure, one snapshot per
    point; the last point stays shown."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, LoadPathSolver, STUDY_NAME, f'add a {_SOLVED_TYPES_TEXT}',
                                       selected=_selected_physics(session))
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        (STUDY_NAME, f'the {STUDY_NAME} study scales the loads of the structure as they are and feeds no point of the '
                     'path back into other physics (use a stationary study at one load for that)'),
        f"Load path study: load factors {values['load_factor_min']:g} to {values['load_factor_max']:g}, at most "
        f"{values['max_points']} points for {', '.join(solved)}; background physics {', '.join(background) or 'none'}",
        [_STAGE])
    status, n_found = stage.status, 0
    if status == 'completed':
        try:
            status, n_found = _solve_paths(session, solved, values, stage.recorder, stage.live,
                                           stage.stages.stage_emit(_STAGE), control, service)
        except Cancelled:
            status = 'cancelled'
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': _TICK_UNIT, 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_path_points': n_found}


def _solve_paths(session, solved, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the points, labelled 'path point k: load factor = ..., stable'."""
    def solve(name, solver):
        index, start = solved.index(name), run_clock()

        def progress(count, label):
            fraction = (index + min(count / values['max_points'], 1.0)) / len(solved)
            emit(_count_progress(session.runner, fraction, count, start, f'{_physics_text(session, name)}: {label}',
                                 _TICK_UNIT))
            control.checkpoint(service)   # raises Cancelled
        path = solver.solve_load_path(values, progress)
        emit(LogEvent('info', f'{name}: {path.summary()}'))
        for text in path.warnings:
            emit(LogEvent('warning', f'{name}: {text}'))
        return path.labels()

    def reselect(solver, count):
        if not count:
            return None
        solver.select_path_point(count)
        return count

    return _numbered_snapshots(session, solved, solve, lambda solver, number: solver.select_path_point(number),
                               reselect, 'path point', _TICK_UNIT, recorder, live, emit, control, service,
                               solve_phase=EIGEN_SOLVE_PHASE, select_phase=SELECT_RESONANCE_PHASE)


def _validate_load_path(vctx, values):
    """Load factors and steps in order; scipy present (find_spec only)."""
    issues = list(_scipy_issues(STUDY_NAME, 'host factorisations of the tangent stiffness'))
    if values['first_load_step'] > values['largest_load_step']:
        issues.append(Issue('error', ('study',), f"first_load_step ({values['first_load_step']:g}) is larger than "
                                                 f"largest_load_step ({values['largest_load_step']:g})"))
    return issues


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): most points and the background iteration limit."""
    return {'path_points': int(values['max_points']), 'fixed_point_limit': int(values['max_iterations'])}


_PARAMS = (
    Param('load_factor_max', 'float', 1.0, label='Largest load factor', min=0.0, min_exclusive=True,
          help='The path starts at load factor 0 towards rising load and ends when it reaches this factor (1: the '
               'loads as given); that last point lies exactly on it.',
          tip='How far to raise the load, as a multiple of the loads in the model.\n\n1 stops at the loads as given.'),
    Param('load_factor_min', 'float', -1.0, label='Smallest load factor', max=0.0,
          help='The path also ends when it falls to this factor. After a snap-through the load can go through zero '
               'and turn negative before it rises again; 0 ends the path when the load is used up.',
          tip='How far the load may fall behind a peak before the run stops. A negative value lets it reverse.'),
    Param('first_load_step', 'float', 0.05, label='First load step', min=0.0, min_exclusive=True,
          help='Change of the load factor aimed at in the first step; the length of the step along the path that it '
               'gives is then adapted to the number of Newton iterations.',
          tip='How much of the load the first step applies. Smaller for a structure that softens early.'),
    Param('largest_load_step', 'float', 0.1, label='Largest load step', min=0.0, min_exclusive=True,
          help='Largest change of the load factor from one point to the next (a step that changes it by more than 1.5 '
               'x this is repeated with half the length). Steps that land on a neighbouring branch of '
               'solutions are noticed and repeated too, unless the branches lie closer than a few hundredths of the '
               'step and have equally many unstable motions: then take a smaller value.',
          tip='Largest load change between two points of the curve. Smaller gives a finer curve and more snapshots.'),
    Param('max_points', 'int', 60, label='Largest number of points', min=2, max=10000,
          help='Points (snapshots) after which the path ends, the unloaded state and the located limit points '
               'included.',
          tip='The run stops after this many points, wherever it is.'),
    Param('max_step_cuts', 'int', 10, label='Largest number of halvings', min=0, max=100,
          help='Times one step may be halved before the path ends with a warning and the points found so far.',
          tip='How often a failing step is cut in half before the run stops.'),
    Param('largest_displacement', 'float', 0.0, label='Largest displacement', unit='m', min=0.0,
          help='The path ends at the first point where the displacement of any node reaches this size (0: no limit). '
               'The equilibrium_path feature can stop at the value of a probe instead.',
          tip='Stops the run once some part has moved this far. 0 means no limit.'),
    *_background_fixed_point_params('the load path is computed'),
)
_DESCRIPTION = (
    f'Equilibrium path of every {_SOLVED_TYPES_TEXT} (StudySpec.solved_physics restricts them; the others run as '
    'stationary background physics whose couplings apply once). The static state of the constant loads comes first '
    '(loads with constant_load, film stress, bias voltages, coupled forces on a shell with constant_coupled_loads, and '
    'the temperature); all other loads, and prescribed displacements (frames, nonlinear solids) without constant_load, '
    'taken at t = 0, are then multiplied by one load factor that is found together with the displacement '
    '(cylindrical arc-length method), so '
    'the path passes limit points, where a static solve at a given load fails (snap-through), and points where the '
    'displacement turns back (snap-back). Limit points are located and added to the curve. Unstable equilibria are '
    'part of the path: every point reports its number of unstable motions (negative eigenvalues of the tangent '
    'stiffness). The physics setting load_path_scales puts the temperature under the load factor, alone (all loads '
    'constant) or together with the loads: the limit points are then the temperatures at which the structure snaps, '
    'for a bimetal disc those of switching on and off. Nonlinear solids need laws without a history (linear elastic, '
    'hyperelastic) and no contact; for these use a stationary sweep that continues from the previous value. A crossed '
    'branch point (buckling of a perfect structure) is reported as a warning; the path stays on '
    'its branch, so give the model a small imperfection to follow the buckled one. Where the path comes back to an '
    'earlier point of itself it ends with "the path returned to point k": a closed curve of equilibria (k = 1), or the '
    'sign that it has passed to another branch before (nearly equal parts in series have such branches). '
    'Newton tolerance and iterations are those of the physics. Results: one snapshot per point labelled "path point k: '
    'load factor = ..., stable"; the equilibrium_path feature lists load factor, probes, unstable motions '
    'and support reactions and holds the limit loads; load_cycle reads loading and unloading off the path: the jumps, '
    'the force before and after them, the energy lost in the loop.')


def register(registry):
    """Register the 'load_path' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Load path (snap-through)',
        summary='Follows how a structure deforms as its load or temperature grows, past the peak where it snaps '
                'through, and finds that peak.',
        description=_DESCRIPTION,
        params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_load_path, validate=_validate_load_path,
        supports_solved_physics=True, time_counts=_time_counts, solver_protocols=(LoadPathSolver,)))
