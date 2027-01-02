"""The 'electrostatic_pull_in' StudyType: background physics to a stationary fixed point, then per solid with an
electrostatic_transducer feature its equilibria of voltage over deflection, through pull-in and (with a stop) the
release voltage; one labelled snapshot per equilibrium, the pull-in point stays shown."""
from ..core.memory_estimate import EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE
from .schema import ELECTROSTATIC_PULL_IN_STUDY, STATIONARY_STUDY, Param, StudyType
from .solver_hooks import PullInSolver
from .study import (LogEvent, _background_fixed_point_params, _background_stage, _numbered_snapshots, _scipy_issues,
                    _selected_physics, _solver_roles)

STUDY_NAME = ELECTROSTATIC_PULL_IN_STUDY
_STAGE = 'Pull-in curve'
_SOLVED_TYPES_TEXT = ('solid_mechanics (triangles) or solid_mechanics_3d (tetrahedra) with an electrostatic_transducer '
                      'feature, or membrane with an electrode feature')


def _run_pull_in(session, values, emit, control, service):
    """Background physics to a stationary fixed point (the electrostatics at rest among them), then the equilibrium
    curve of every solved solid, one snapshot per point; the pull-in point stays shown."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, PullInSolver, STUDY_NAME, f'add a {_SOLVED_TYPES_TEXT}',
                                       selected=_selected_physics(session))
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        (STUDY_NAME, f'the {STUDY_NAME} study moves the electrostatics with the solid itself and applies no coupling '
                     'that reads the solid (use a stationary study at one voltage for those)'),
        f"Electrostatic pull-in study: {values['n_points']} deflections up to {values['deflection_range']:g} of the "
        f"electrical gap for {', '.join(solved)}; background physics {', '.join(background) or 'none'}", [_STAGE])
    status, n_found = stage.status, 0
    if status == 'completed':
        status, n_found = _solve_points(session, solved, values, stage.recorder, stage.live,
                                        stage.stages.stage_emit(_STAGE), control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'bias point', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_equilibria': n_found}


def _solve_points(session, solved, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the equilibria, labelled 'bias point k: V = ..., deflection = ...'."""
    def solve(name, solver):
        curve = solver.solve_pull_in(values)
        recorder.fixed_physics -= frozenset(curve.moved)   # their field differs from point to point
        emit(LogEvent('info', f'{name}: {curve.summary()}'))
        for text in curve.warnings:
            emit(LogEvent('warning', f'{name}: {text}'))
        return curve.labels()

    return _numbered_snapshots(session, solved, solve, lambda solver, number: solver.select_pull_in_point(number),
                               lambda solver, count: solver.select_pull_in_point(None) if count else None,
                               'bias point', 'bias point', recorder, live, emit, control, service,
                               final_last=False, solve_phase=EIGEN_SOLVE_PHASE, select_phase=SELECT_RESONANCE_PHASE)


def _validate_pull_in(vctx, values):
    """Error when scipy (the host factorisations of the mesh maps) is missing (find_spec only)."""
    return _scipy_issues(STUDY_NAME, 'host factorisations of the mesh motion')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): equilibria and the background iteration limit."""
    return {'equilibria': int(values['n_points']), 'fixed_point_limit': int(values['max_iterations'])}


_PARAMS = (
    Param('n_points', 'int', 12, label='Number of deflections', min=3, max=500,
          help='Equal deflection steps of the control point (the point of the solid that the field moves most) from '
               'the state at 0 V up to deflection_range; the pull-in point itself is found between them by parabolas '
               'and added.',
          tip='How many points of the voltage curve to compute. The pull-in voltage is refined between them.\n\n'
              '10 to 20 is typical.'),
    Param('deflection_range', 'float', 0.6, label='Largest deflection / gap', min=0.0, min_exclusive=True, max=0.99,
          help='Last deflection as a fraction of the electrical gap at the control point (1 V / field strength there: '
               'the gap itself between parallel plates, + thickness / relative permittivity of a dielectric). A '
               'rigid plate on a spring pulls in at 1/3, bending beams near 0.4 to 0.5; stiffening ones later. The '
               'mesh in the gap follows the solid: many layers or a large value may turn elements over, which ends '
               'the curve with a warning.',
          tip='How far to push the part towards the electrode, as a share of the gap.\n\n0.6 covers most pull-in '
              'points; raise it when the run reports that the voltage still rises at the end.'),
    Param('equilibrium_tolerance', 'float', 1e-6, label='Equilibrium tolerance', min=1e-12, max=1e-2,
          help='Largest change of the displacement in the last iteration of one equilibrium, relative to the largest '
               'electrostatic displacement.',
          tip='How exactly each point is solved.\n\n1e-6 is typical.'),
    Param('equilibrium_iterations', 'int', 60, label='Iterations per equilibrium', min=2, max=10000,
          help='Most field solves per equilibrium; not reaching the tolerance ends the curve with a warning.',
          tip='Upper limit of the iterations at each point. Rarely needs a change.'),
    *_background_fixed_point_params('the pull-in curve is computed'),
)
_DESCRIPTION = (
    f'Voltage over deflection of every {_SOLVED_TYPES_TEXT} (StudySpec.solved_physics restricts them; the '
    'electrostatics and the other physics first run as stationary background physics). At each prescribed deflection '
    'of the control point the voltage that holds the solid there is solved together with its shape, on the mesh moved '
    'with it, so the curve passes through pull-in, where a solve at a given voltage has no solution. Results: one '
    'snapshot per equilibrium labelled "bias point k: V = ..., deflection = ..." with the field of that point; the '
    "pull-in point stays shown. The electrostatic_transducer result holds voltage, charge, capacitance and force over "
    'the deflection and the scalars pull_in_voltage, pull_in_deflection and, with a stop_distance, release_voltage. '
    'The static loads of the solid act throughout. Every equilibrium past the pull-in point is unstable at constant '
    'voltage. Without a maximum in the range the pull-in voltage is missing and a warning says so.')


def register(registry):
    """Register the 'electrostatic_pull_in' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Electrostatic pull-in',
        summary='Finds the voltage at which an electrode snaps a movable part into contact, and with a stop the '
                'voltage at which it comes free again.',
        description=_DESCRIPTION,
        params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_pull_in, validate=_validate_pull_in,
        supports_solved_physics=True, time_counts=_time_counts, solver_protocols=(PullInSolver,)))
