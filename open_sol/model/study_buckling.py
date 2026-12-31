"""The 'linear_buckling' StudyType: background physics to a stationary fixed point, then per solver with
solve_buckling (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra, beam on 1D models, frame, shell,
plate) the static state of every load and the smallest positive critical load factors of (K + lambda K_sigma)
phi = 0, one labelled snapshot per buckling mode number (mode 1 stays shown). Loads marked constant are not
multiplied by lambda (physics/mechanics/buckling_loads.py)."""
from ..core.memory_estimate import EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE
from .schema import LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, Param, StudyType
from .solver_hooks import BucklingSolver
from .study import (_background_fixed_point_params, _background_stage, _log_modes, _numbered_snapshots,
                    _scipy_issues, _selected_physics, _solver_roles)

STUDY_NAME = LINEAR_BUCKLING_STUDY
_BUCKLING_STAGE = 'Buckling solve'
_SOLVED_TYPES_TEXT = ('solid_mechanics (triangles), solid_mechanics_3d (tetrahedra), beam (1D models), frame (2D / 3D '
                      'models), shell or plate (its prestress settings)')


def _run_buckling(session, values, emit, control, service):
    """Background physics to a stationary fixed point, background -> buckling-solved couplings once, then the static
    state and the buckling modes of every solved physics, one snapshot per mode number; mode 1 stays shown."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, BucklingSolver, 'linear_buckling',
                                       f'add a {_SOLVED_TYPES_TEXT} physics', selected=_selected_physics(session))
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        ('linear_buckling', 'a linear buckling study feeds no mode shape back into other physics (use a stationary '
                            'study for the static state)'),
        f"Linear buckling study: up to {values['n_modes']} smallest positive load factor(s) of "
        f"{', '.join(solved)}; background physics {', '.join(background) or 'none'}",
        [_BUCKLING_STAGE])
    status, n_found = stage.status, 0
    if status == 'completed':
        status, n_found = _solve_buckling_snapshots(session, solved, values, stage.recorder, stage.live,
                                                    stage.stages.stage_emit(_BUCKLING_STAGE), control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'buckling mode', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_buckling_modes': n_found}


def _reselect_first_mode(solver, count):
    """_numbered_snapshots reselect: buckling mode 1 live again (None without any)."""
    if count:
        solver.select_buckling_mode(1)
        return 1
    return None


def _solve_buckling_snapshots(session, solved, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the buckling modes (smallest positive load factor first), labelled 'buckling mode
    k: load factor = ...' -> (status, largest count)."""
    def solve(name, solver):
        buckling = solver.solve_buckling(int(values['n_modes']))
        _log_modes(name, buckling, emit)   # load factors: no Q
        return [mode.text() for mode in buckling.modes]

    return _numbered_snapshots(session, solved, solve, lambda solver, number: solver.select_buckling_mode(number),
                               _reselect_first_mode, 'buckling mode', 'buckling solve', recorder, live, emit, control,
                               service, solve_phase=EIGEN_SOLVE_PHASE, select_phase=SELECT_RESONANCE_PHASE,
                               mode_shapes=True)


def _validate_buckling(vctx, values):
    """Error when scipy (the host eigensolver) is missing (find_spec only)."""
    return _scipy_issues(STUDY_NAME, 'host factorisation and ARPACK eigensolver')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): eigenpairs and buckling modes asked, the background iteration
    limit."""
    n_modes = int(values['n_modes'])
    return {'eigenpairs': n_modes, 'buckling_modes': n_modes, 'eigen_shifts': 1,
            'fixed_point_limit': int(values['max_iterations'])}


_BUCKLING_PARAMS = (
    Param('n_modes', 'int', 3, label='Number of buckling modes', min=1, max=100,
          help='Smallest positive critical load factors kept per solved physics (fewer may come back, with a warning, '
               'when the loads put the structure mostly in tension).',
          tip='How many buckling modes to find, starting with the lowest critical load.\n\n1 to 5 is typical.'),
    *_background_fixed_point_params('the buckling modes are computed'),
)
_DESCRIPTION = (
    f'Linear (eigenvalue) buckling of every buckling-capable physics ({_SOLVED_TYPES_TEXT}; StudySpec.solved_physics '
    'restricts them, the others run as stationary background physics whose couplings apply once). Per physics: the '
    'linear static solve of every load, prescribed displacement, initial stress and thermal strain (its stress '
    'sigma_0), then the critical load factors lambda of (K + lambda K_sigma(sigma_0)) phi = 0, K the elastic '
    'stiffness and K_sigma the geometric (stress) stiffness, supports held at 0: the structure buckles when every '
    'applied load (the whole static state) is multiplied by lambda. Constant loads: features with constant_load ticked '
    '(and the settings constant_coupled_loads, constant_initial_stress, the constant_n_* of the plate) keep their '
    'size: (K + K_sigma(constant) + lambda K_sigma(others)) phi = 0, the structure buckles under constant + lambda x '
    'others; the static state shown first still holds every load (lambda = 1), and a structure that the '
    'constant loads buckle alone is refused. The smallest positive lambda come first; a state in '
    'tension gives none (warning; negative factors, the reversed load, are not reported). Solved on the host by a '
    "factor of K on the 'eigen' runtime (arpack_shift_invert factorization) and ARPACK in regular inverse mode on "
    '-K_sigma phi = mu K phi, lambda = 1 / mu. Results: one snapshot per mode labelled "buckling mode k: load factor '
    '= <lambda>" (with constant loads it adds what the factor multiplies), the shape scaled to a peak |u| of 1 m '
    '(strain and stress of that shape, arbitrary scale); the buckling_table feature lists the load factors. '
    'Refused: geometric nonlinearity (the pencil is about the undeformed state), free bodies, elastic PML, Bloch '
    'cells, azimuthal orders, generalized plane strain, piezoelectric solids and solids on '
    'tensor meshes (the beam runs on 1D models). Imperfection sensitivity and '
    'post-buckling need a load-stepped geometrically nonlinear stationary study.')


def register(registry):
    """Register the 'linear_buckling' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Linear buckling',
        summary='Finds the load multipliers at which a loaded structure buckles, and the buckled shapes. Heat or '
                'current physics are first solved to a steady state.',
        description=_DESCRIPTION,
        params=_BUCKLING_PARAMS, background_study=STATIONARY_STUDY, run=_run_buckling, validate=_validate_buckling,
        supports_solved_physics=True, time_counts=_time_counts, solver_protocols=(BucklingSolver,)))
