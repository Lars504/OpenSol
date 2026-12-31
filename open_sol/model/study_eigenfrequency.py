"""The 'eigenfrequency' StudyType (A6): background physics to a stationary fixed point, then the source-free resonances
of every solver with solve_eigenfrequencies (em_fdfd_ez / _hz / _bor, solid_mechanics(_3d), membrane, beam, frame,
plate, shell, magnetostrictive_vibration(_3d), superfluid_film(_axisymmetric, _3d)), one labelled snapshot per resonance
number."""
import math
from dataclasses import replace

from ..core import run_times
from ..core.memory_estimate import EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE
from .definition_quantum import NONLINEAR_COUPLING_FEATURE, feature_records
from .resonance_follow import begin as begin_following, follow_issues, follow_params
from .schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import (BandEigenSolver, DispersionSweepSolver, EigenfrequencySolver, ModalNonlinearitySolver,
                           ModeCouplingSolver, MultiShiftEigenSolver)
from .study import (_PARITY_SECTORS_PARAM, Cancelled, LogEvent, _background_fixed_point_params, _background_stage,
                    _count_progress, _log_eigen_solve, _numbered_snapshots, _physics_text, _reselect_first_resonance,
                    _scipy_issues, _selected_physics, _solve_static_states, _solver_roles, _study_solved_types,
                    _with_parity_sectors, join_modes, joint_order, run_clock, tell_unabsorbing_materials)

STUDY_NAME = EIGENFREQUENCY_STUDY
_RESONANCE_STAGE = 'Resonance solve'
# solve_duffing_coefficients of the solved ModalNonlinearitySolvers with features (only when one has any)
_NONLINEAR_MODES_STAGE = 'Nonlinear mode coefficients'
_NONLINEAR_TICK_UNIT = 'static solve'
# solve_dispersion_sweeps of the solved DispersionSweepSolvers with features (only when one has any)
_DISPERSION_STAGE = 'Band diagram'
_DISPERSION_TICK_UNIT = 'full eigen solve'
# the eigen-solved types (missing-physics remedy and texts)
_SOLVED_TYPES_TEXT = ('em_fdfd_ez, em_fdfd_hz, em_fdfd_bor, em_fdfd_conical, em_fdfd_sphere, em_fdfd_3d, '
                      'solid_mechanics, solid_mechanics_3d, membrane, superfluid_film, '
                      'superfluid_film_axisymmetric or superfluid_film_3d')
SEARCH_CHOICES = ('nearest', 'targets', 'band')   # setting search (PhysicsType.eigen_searches lists a type's)
_TARGETS_SEARCH = (('search', ('targets',)),)     # visible_if
_BAND_SEARCH = (('search', ('band',)),)
# run-time estimate of a band without a mode density (optics has one, em.definition_common.over_shifts): a band chosen
# to hold a few times n_resonances, searched in half-overlapping trusted windows (B1 march), a guess
_BAND_SLICES = 3
_BAND_SHIFTS_PER_SLICE = 2.0
_BAND_COUNT_FACTORIZATIONS = 2      # inertia counts at the band edges (symmetric pencils)


def _search_text(values) -> str:
    """Log text of the search: nearest the target setting, the listed targets, or the band."""
    search = values['search']
    if search == 'targets':
        targets = ', '.join(f'{target:.6g}' for target in values['target_frequencies'] or ())
        return f"up to {values['n_resonances']} resonance(s) nearest each of f = {targets} Hz"
    if search == 'band':
        return (f"every resonance in f = {values['frequency_min']:.6g} - {values['frequency_max']:.6g} Hz (at most "
                f"{values['max_resonances']}, {values['n_resonances']} per shift)")
    return f"up to {values['n_resonances']} resonance(s) nearest the target (wavelength or target_frequency setting)"


def _run_eigenfrequency(session, values, emit, control, service):
    """Background physics to a stationary fixed point, background -> eigen-solved couplings once, the static states of
    the prestressed solvers, the resonances of every eigen-solved physics, then one labelled snapshot per resonance
    number, then the Duffing models of the modes (stage 'Nonlinear mode coefficients', only when a solved physics has
    duffing_coefficients features) and the band diagrams (stage 'Band diagram', only with bloch_bands features);
    resonance 1 stays shown."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, EigenfrequencySolver, 'eigenfrequency',
                                       f'add an {_SOLVED_TYPES_TEXT} physics', selected=_selected_physics(session))
    solved = joint_order(runner.couplings, solved)
    nonlinear = [name for name in solved if isinstance(runner.physics[name], ModalNonlinearitySolver)
                 and runner.physics[name].duffing_features]
    dispersive = [name for name in solved if isinstance(runner.physics[name], DispersionSweepSolver)
                  and runner.physics[name].dispersion_sweeps]
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        ('eigenfrequency', 'an eigenfrequency study feeds no resonance field back into other physics (use a '
                           'stationary study with a source for that)'),
        f"Eigenfrequency study: {_search_text(values)} of {', '.join(solved)}; background physics "
        f"{', '.join(background) or 'none'}",
        [_RESONANCE_STAGE] + [_NONLINEAR_MODES_STAGE] * bool(nonlinear) + [_DISPERSION_STAGE] * bool(dispersive))
    status, n_found = stage.status, 0
    follow = begin_following(session, values, solved, emit)
    if status == 'completed':
        _solve_static_states(runner, solved, True, emit)
        status, n_found = _solve_resonance_snapshots(session, solved, values, stage.recorder, stage.live,
                                                     stage.stages.stage_emit(_RESONANCE_STAGE), control, service,
                                                     follow)
    if status == 'completed':   # every physics solved first: a coupling reads its partner's resonances too
        _evaluate_mode_couplings(runner.physics, emit)
    if status == 'completed' and nonlinear:   # after the snapshots: the hook leaves the shown resonance as it is
        status = _solve_modal_nonlinearity(session, nonlinear, stage.stages.stage_emit(_NONLINEAR_MODES_STAGE), emit,
                                           control, service)
    if status == 'completed' and dispersive:
        status = _solve_dispersion_sweeps(session, dispersive, stage.stages.stage_emit(_DISPERSION_STAGE), emit,
                                          control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'resonance', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_resonances': n_found,
            **({} if session.followed_resonance is None else {'followed_resonance': session.followed_resonance})}


def _evaluate_mode_couplings(physics, emit):
    """ModeCouplingSolver.evaluate_mode_couplings of every physics owning a nonlinear_mode_coupling record (after all
    eigen solves); TypeError when its solver lacks the hook."""
    owners = list(dict.fromkeys(record.physics for record in feature_records(physics, NONLINEAR_COUPLING_FEATURE)))
    for name in owners:
        solver = physics[name]
        if not isinstance(solver, ModeCouplingSolver):
            raise TypeError(f"physics '{name}' has a {NONLINEAR_COUPLING_FEATURE} feature, but its solver "
                            f'{type(solver).__name__} has no evaluate_mode_couplings (solver_hooks.ModeCouplingSolver)')
        with run_times.work(name, 'mode couplings'):
            solver.evaluate_mode_couplings(physics)
        emit(LogEvent('info', f'{name}: nonlinear mode couplings evaluated'))


def _solve_modal_nonlinearity(session, names, emit_stage, emit, control, service) -> str:
    """solve_duffing_coefficients of every named ModalNonlinearitySolver (an equal share of the stage each, its
    progress(done, total) per static solve), its log lines emitted; cancel checks between physics and inside progress
    -> 'completed' / 'cancelled' (the hook restores the solid's state on any exit)."""
    runner = session.runner
    wall_start = run_clock()
    done = [0]
    for index, name in enumerate(names):
        if control.checkpoint_cancelled(service):
            return 'cancelled'
        text = _physics_text(session, name)

        def progress(count, total, index=index, text=text):
            done[0] += 1
            emit_stage(_count_progress(runner, min((index + count / max(total, 1)) / len(names), 1.0), done[0],
                                       wall_start, f'{text}: Duffing static solve {count} of about {total}',
                                       _NONLINEAR_TICK_UNIT))
            control.checkpoint(service)   # raises Cancelled
        emit_stage(_count_progress(runner, index / len(names), done[0], wall_start,
                                   f'{text}: nonlinear mode coefficients ({index + 1}/{len(names)})',
                                   _NONLINEAR_TICK_UNIT))
        try:
            with run_times.work(name, 'nonlinear coefficients'):
                lines = runner.physics[name].solve_duffing_coefficients(progress)
        except Cancelled:
            return 'cancelled'
        for level, line in lines:
            emit(LogEvent(level, f'{name}: {line}'))
    emit_stage(_count_progress(runner, 1.0, done[0], wall_start, f'{done[0]} Duffing static solves',
                               _NONLINEAR_TICK_UNIT))
    return 'completed'


def _solve_dispersion_sweeps(session, names, emit_stage, emit, control, service) -> str:
    """solve_dispersion_sweeps of every named DispersionSweepSolver (an equal share of the stage each), its log lines
    emitted; cancel checks between physics and inside progress -> 'completed' / 'cancelled'."""
    runner = session.runner
    wall_start = run_clock()
    solved = 0   # full eigen solves of the physics that are finished
    for index, name in enumerate(names):
        if control.checkpoint_cancelled(service):
            return 'cancelled'
        text = _physics_text(session, name)
        latest = [0]

        def progress(done, total, index=index, text=text, solved=solved, latest=latest):
            latest[0] = done
            emit_stage(_count_progress(runner, min((index + done / max(total, 1)) / len(names), 1.0), solved + done,
                                       wall_start, f'{text}: band diagram, {done} of about {total} full eigen solves',
                                       _DISPERSION_TICK_UNIT))
            control.checkpoint(service)   # raises Cancelled
        try:
            with run_times.work(name, 'band diagram'):
                lines = runner.physics[name].solve_dispersion_sweeps(progress)
        except Cancelled:
            return 'cancelled'
        solved += latest[0]
        for level, line in lines:
            emit(LogEvent(level, f'{name}: {line}'))
    emit_stage(_count_progress(runner, 1.0, solved, wall_start, f'band diagram: {solved} full eigen solves',
                               _DISPERSION_TICK_UNIT))
    return 'completed'


def search_solve(name, solver, values, target=None):
    """The eigen solve of one physics as the search setting asks: solve_eigenfrequencies (nearest; with a target [Hz]
    nearest that), or the MultiShiftEigenSolver hooks (targets / band; ValueError for a solver without them)."""
    search = values['search']
    n_resonances = values['n_resonances']
    if search == 'nearest' and target is not None:
        return solver.solve_eigenfrequencies_targets(n_resonances, [float(target)])
    if search == 'nearest':
        return solver.solve_eigenfrequencies(n_resonances)
    if not isinstance(solver, MultiShiftEigenSolver if search == 'targets' else BandEigenSolver):
        raise ValueError(f"eigenfrequency search '{search}': physics '{name}' ({type(solver).__name__}) does not have "
                         "this search; use search 'nearest'")
    if search == 'targets':
        return solver.solve_eigenfrequencies_targets(n_resonances, [float(target) for target in
                                                                    values['target_frequencies']])
    return solver.solve_eigenfrequencies_band(float(values['frequency_min']), float(values['frequency_max']),
                                              n_resonances, int(values['max_resonances']))


def _solve_resonance_snapshots(session, solved, values, recorder, live, emit, control, service, follow=None):
    """study._numbered_snapshots of the resonances: the search's eigen solve of every eigen-solved physics (nearest:
    nearest the target first; targets / band: frequency order), one snapshot per resonance number labelled 'resonance
    k: lambda = ... nm, Q = ...', resonance 1 (follow, resonance_follow.Follow: the followed one of its physics)
    selected again -> (status, largest count)."""
    def solve(name, solver):
        join_modes(name, solver, session.runner.physics, emit)
        followed = follow is not None and name == follow.name
        eigen_solve = search_solve(name, solver, values, follow.target() if followed else None)
        _log_eigen_solve(session, name, eigen_solve, emit)
        tell_unabsorbing_materials(session, name, eigen_solve.resonances, emit)
        if followed:
            follow.recognise(eigen_solve, emit)
        return [resonance.text() for resonance in eigen_solve.resonances]

    def reselect(solver, count):
        if follow is None or solver is not follow.solver:
            return _reselect_first_resonance(solver, count)
        number = session.followed_resonance['number']
        solver.select_resonance(number)
        return number

    return _numbered_snapshots(session, solved, solve, lambda solver, number: solver.select_resonance(number),
                               reselect, 'resonance', 'eigen solve', recorder, live, emit, control, service,
                               solve_phase=EIGEN_SOLVE_PHASE, select_phase=SELECT_RESONANCE_PHASE,
                               mode_shapes=True)


def _validate_eigenfrequency(vctx, values):
    """Error when scipy (the host shift-invert eigensolver) is missing (find_spec only, nothing imported); search
    checks (search_issues), the followed resonance (resonance_follow)."""
    return (_scipy_issues(STUDY_NAME, 'host shift-invert eigensolver')
            + search_issues(vctx, values, _study_solved_types(vctx, STUDY_NAME))
            + follow_issues(vctx, values, [physics.name for physics, _ in _study_solved_types(vctx, STUDY_NAME)]))


def search_issues(vctx, values, solved):
    """Errors for an empty target list, a band whose end does not exceed its start, and a search that the type of a
    solved physics ([(PhysicsSpec, PhysicsType)]) does not list in eigen_searches (at that physics)."""
    search = values['search']
    if search == 'nearest':
        return []
    issues = []
    if search == 'targets' and not values.get('target_frequencies'):
        issues.append(Issue('error', ('study',), "search 'targets' needs at least one frequency in target_frequencies"))
    if search == 'band' and not values['frequency_max'] > values['frequency_min']:
        issues.append(Issue('error', ('study',), f"search 'band': frequency_max {values['frequency_max']:.6g} Hz must "
                                                 f"exceed frequency_min {values['frequency_min']:.6g} Hz"))
    for physics, physics_type in solved:
        if search not in physics_type.eigen_searches:
            issues.append(Issue('error', ('physics', physics.name),
                                f"eigenfrequency search '{search}': physics '{physics.name}' ({physics_type.label}) "
                                f"supports {' and '.join(physics_type.eigen_searches)} only; use search 'nearest' or "
                                'leave it out of solved_physics'))
    return issues


def most_resonances(values, n_resonances) -> int:
    """Upper bound of the resonances a search lists, n_resonances per shift."""
    if values['search'] == 'targets':
        return n_resonances * max(len(values.get('target_frequencies') or ()), 1)
    return int(values['max_resonances']) if values['search'] == 'band' else n_resonances


def vibration_search_params(count) -> tuple:
    """The search settings of this study for the vibrations of an optomechanical one, whose setting `count` is the
    number of modes (search_solve, search_issues and search_counts read them)."""
    texts = {
        'search': dict(
            help=f"Of the vibrations only; the light keeps its own search. 'nearest': {count} nearest target_frequency "
                 'of the solid or film; the log and the notes of the coupling tables say from which to which frequency '
                 f"that list is complete. 'targets': the union of the {count} nearest each of target_frequencies. "
                 "'band': "
                 'every vibration with frequency_min <= Re f <= frequency_max (at most max_resonances, the lowest), '
                 f'{count} per shift: for an undamped solid checked by a count of the eigenvalues, else (loss factor, '
                 'absorbing layer, Bloch phase) searched with overlapping shifts and a warning. Targets and band list '
                 'in frequency order. Each vibration found gets its couplings, its snapshot and its rows. Not '
                 'available: the band of a piezoelectric solid, targets of a superfluid film, a film with '
                 'vortex_splitting, vortex_count or swing (nearest only).',
            tip='Which vibrations to find.\n\n'
                '- Nearest the target of each physics: the vibrations closest to the target frequency of the solid. '
                'One that couples strongly to the light but lies farther away is missed.\n'
                '- Nearest several targets: the vibrations closest to each frequency of a list.\n'
                '- Every resonance in a band: all vibrations between two frequencies. Best when you do not know which '
                'vibration couples to the light, for example with many waveguide modes nearby.'),
        'target_frequencies': dict(help='0 = the lowest vibrations of a supported solid without loss; else > 0. '
                                        'Overrides the target_frequency setting of every solid.'),
        'max_resonances': dict(
            help='The search stops once reached (warning). Bounds the run time and the stored mode shapes (one host '
                 'vector each, and one snapshot).')}
    names = ('search', 'target_frequencies', 'frequency_min', 'frequency_max', 'max_resonances')
    return tuple(replace(param, **texts.get(param.name, {})) for param in _EIGENFREQUENCY_PARAMS if param.name in names)


_EIGENFREQUENCY_PARAMS = (
    Param('n_resonances', 'int', 6, label='Number of resonances', min=1, max=100,
          help='Resonances kept per eigen-solved physics (fewer may come back, with a warning; 1-10 typical; '
               'targets: per target; band: per shift of the march, more = fewer, larger shifts). EM: 2 n + 10 '
               'eigenvalues k^2 are found (2D: nearest k_t^2; em_fdfd_3d, em_fdfd_bor, em_fdfd_conical: nearest on a '
               'logarithmic frequency scale, then a second, smaller search at a lower frequency where a nearer '
               'resonance below the target could be missing: one more factorisation, the more likely the larger n and '
               'the fewer resonances lie below the target), those with over half their |field|^2 in PML cells (and '
               'static ones) dropped, the rest ranked by |omega - omega_t|: with PML ask for a few more. '
               'solid_mechanics, solid_mechanics_3d on tetrahedra and membrane: the n + 4 eigenvalues omega^2 nearest '
               '(2 pi target_frequency)^2 (2 n + 4 complex ones with a loss factor or PML; a free solid adds its '
               'rigid motions, dropped); solid_mechanics_3d on a tensor mesh: the n + 4 lowest. superfluid_film '
               '(_axisymmetric): searched until the n nearest are complete.',
          tip='How many resonances to find, starting with the one closest to the target set in the physics '
              '(its wavelength or target frequency).\n\nFewer may be found. 1 to 10 is typical. With several '
              'targets: per target; with a band: per step through the band.'),
    Param('search', 'choice', 'nearest', label='Search', choices=SEARCH_CHOICES,
          choice_labels=(('nearest', 'Nearest the target of each physics'), ('targets', 'Nearest several targets'),
                         ('band', 'Every resonance in a band')),
          help="'nearest': n_resonances nearest each solved physics' own target (wavelength or target_frequency "
               "setting). 'targets': the union of the n_resonances nearest each of target_frequencies, from one "
               'build (one shift-invert factorisation per target; duplicates merged). '
               "'band': every resonance with frequency_min <= Re f <= frequency_max (at most max_resonances, the "
               'lowest): shifts march upward; a real symmetric pencil (an undamped solid without Bloch phase, a '
               'lossless membrane without PML) is counted per interval by Sylvester inertia (the summary gives the '
               'count, a short interval gets a repair shift, a mismatch warns); damped, PML, loaded or complex Bloch '
               'pencils march with half-overlapping shifts and no count (warning: modes may be missing). Optics: the '
               'eigenvalues of a shift tell the range that it searched completely, the next shift goes on where that '
               'ends, so modes of the absorbing layers or below min_q_factor cost more shifts but never end the '
               'search; a warning names every part of the band that was not reached, a note the Q above which the list '
               'is complete (typically 5 to 50). Every shift uses the mesh, the absorbing layers and the material '
               'values of the wavelength setting: put it in the middle of the band, at most a factor 2 from any '
               'searched frequency (f = c / wavelength), and for the exact value of one resonance search again with '
               'the wavelength set to it. targets and '
               "band list in frequency order and leave the resonance_table's target_frequency NaN (it carries "
               'targets / band / expected_count). They serve solid_mechanics and solid_mechanics_3d on tetrahedra '
               '(piezoelectric: targets only), membrane (PML strength at pml_frequency, else the mean target / '
               'the band centre), em_fdfd_ez / _hz, em_fdfd_bor, em_fdfd_conical and em_fdfd_3d; superfluid films: '
               'band only, searched window by window without gaps, damped waves too (not with vortex_splitting, '
               'vortex_count or swing); the other types take nearest only.',
          tip='Which resonances to find.\n\n'
              '- Nearest the target of each physics: the resonances closest to the target set in the physics.\n'
              '- Nearest several targets: the resonances closest to each frequency of a list, from one build.\n'
              '- Every resonance in a band: all resonances between two frequencies, checked by a count where '
              'possible.\n\n'
              'The last two serve solid mechanics, membranes and optics (not the layered sphere), the band also '
              'superfluid films. For light, choose '
              'the band when most resonances near the target are poor ones: frequency = 2.998e8 m/s / wavelength.'),
    Param('target_frequencies', 'float_list', None, label='Target frequencies', unit='Hz', min=0.0, optional=True,
          visible_if=_TARGETS_SEARCH,
          help="0 = the lowest modes of a supported solid; a damped, PML or loaded pencil and optics need > 0. "
               'Overrides the target_frequency setting of every solved physics (optics: the target, not the '
               'wavelength setting).',
          tip='Frequencies in hertz to search near; the resonances closest to each are found.'),
    Param('frequency_min', 'float', 0.0, label='Band start', unit='Hz', min=0.0, visible_if=_BAND_SEARCH,
          help="Resonances with Re f >= it are kept; a free body's 0 Hz rigid-body modes are dropped.",
          tip='Lowest frequency of the band, in hertz.'),
    Param('frequency_max', 'float', 1e6, label='Band end', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_BAND_SEARCH,
          help='Must exceed frequency_min.',
          tip="Highest frequency of the band, in hertz. Must be larger than 'Band start'."),
    Param('max_resonances', 'int', 200, label='Most resonances in the band', min=1, visible_if=_BAND_SEARCH,
          help='The march stops once reached (warning). Bounds the run time and the stored mode shapes (one host '
               'vector each).',
          tip='Upper limit on the resonances found in the band; the lowest ones are kept.'),
    *_background_fixed_point_params('the resonances are computed'),
    _PARITY_SECTORS_PARAM,
    *follow_params(),
)
_DESCRIPTION = (
    f'Source-free resonances of every eigen-capable physics ({_SOLVED_TYPES_TEXT}; StudySpec.solved_physics '
    'restricts them, the others then run as stationary background physics). Background physics iterate to a '
    'stationary fixed point, then their couplings into the eigen-solved physics apply once; couplings or material '
    'properties reading an eigen-solved physics: validation error, but for solid_superfluid_motion, which joins the modes of '
    'a solid and of its superfluid film (the solid is solved first). Results: complex omega, Im > 0 decaying (exp(+j '
    'omega t)), Q = Re(omega) / (2 Im(omega)) (radiation into the PML plus material loss), the resonance_table '
    'feature, one snapshot per resonance k (several physics: names and values joined; mirror faces add the parity), '
    'nearest the target first; afterwards each physics shows resonance 1; ticks = the resonance snapshots. Sources '
    'and monitors play no part (their results stay empty). Q or the wavelength versus a parameter: a sweep with a '
    'derived value of resonance_table (follow_resonance keeps to one resonance by its field, also through '
    'crossings); a band diagram along a path of Bloch vectors from few solves: the feature '
    'bloch_bands of em_fdfd_ez / _hz / _3d (solved after the snapshots). '
    'em_fdfd_ez / _hz: near omega_t = 2 pi C0 / lambda_t of the wavelength setting, L u = -(omega / C0)^2 M u '
    '(M = eps cells for E_z, mu cells for H_z) by host shift-invert Arnoldi '
    '(scipy eigs on SuperLU, the eigen role arpack_shift_invert whatever the linear back end: ~1e6 unknowns at most; '
    'the shift sits 1e-4 above the target). Accuracy: dispersion (sigma_e, poles) and the PML stretch are frozen at '
    'omega_t, so a resonance far from the target errs to first order in |omega / omega_t - 1| (exact only without '
    'dispersion and PML): set the wavelength near the resonance and re-run (one or two steps converge). Each field '
    'is scaled to 1 (V/m E_z, A/m H_z) real at its peak, in-plane fields from the curl at omega_t. em_fdfd_bor: at '
    'its azimuthal order m, or n_resonances per order of azimuthal_orders from one assembly (labels "resonance k: m = '
    '<m>, lambda = ..."), on the full-vector (r, z) curl-curl operator (M = eps ring volumes). em_fdfd_conical: at '
    'its k_z on the three-component operator; at k_z = beta the resonances are the guided modes of propagation '
    'constant beta. em_fdfd_3d: the 3D curl-curl operator (Yee grid: M = face eps; tetrahedra: Nedelec elements), '
    'snapshots its z cut planes, host factor ~ n^(4/3) (size rule 1e6 / 4e6 E unknowns). These three drop static '
    'gradient '
    'solutions (|k^2| < 1e-6 k_t^2) and scale each resonance to 1 V/m real at its largest component. solid_mechanics '
    '(plane strain): '
    'undamped K u = omega^2 M u (consistent mass) nearest target_frequency (0 = the lowest) by host shift-invert '
    'Lanczos, exact for the discretisation, Q infinite; with axial_wavenumber k_z the guided (2.5D) modes u ~ exp(i '
    '(k_z z - omega t)); labels "resonance k: f = <Hz> Hz", shapes scaled to a peak |u| of 1 m; loads and thermal '
    'strain play no part unless stress_stiffening (triangles, tetrahedra: the geometric stiffness K_sigma of the '
    'static state joins K; a free body, Bloch cell or elastic PML takes initial_stress alone). Triangles / '
    'tetrahedra: a mechanical_loss_factor eta makes K_el (1 + j eta) complex (K_sigma stays real). '
    'solid_mechanics_3d: tensor mesh the n_resonances lowest only (matrix-free shift-invert Lanczos at 0 on PCG solves '
    "of its double 'linear' solver, accuracy by the CG tolerance); tetrahedra nearest target_frequency (> 0 also for a "
    'free body, its 0 Hz modes dropped). membrane: -div(T (1 + j eta) grad w) = rho_s omega^2 w nearest '
    'target_frequency (complex with loss_factor / PML), labels "resonance k: f = <Hz> Hz[, Q = ...]", scaled to 1 m '
    'real at the peak; clamps held at 0, loads ignored. magnetostrictive_vibration(_3d): undamped coupled modes '
    'about the static magnetic bias nearest target_frequency, every coil open, scaled to 1 m. '
    'superfluid_film(_axisymmetric, _3d): third-sound waves (surface tension included) about the static film thickness '
    'nearest target_frequency (0 = the lowest, undamped films only), labels "resonance k: f = <Hz> Hz[, Q = ...]", '
    'scaled to a largest thickness change of 1 m; drives ignored. '
    'em_fdfd_sphere (1D spherical): shift-invert per multipole '
    'term (each listed order, er before hr) on its radial operator with the outgoing-wave term frozen at the target, '
    'then every resonance refined with the exact outgoing condition at its own complex omega (no PML; materials at '
    'the target), labels "resonance k: l = <l> <family>, lambda = ...", fields scaled to a peak sphere-RMS |E| of 1 '
    'V/m.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): eigenpairs per shift, shift solves (eigen_shifts) and inertia
    count factorisations, resonances kept and their upper bound max_resonances (band: guesses; definition_helpers.
    eigen_search_counts and kept_resonance_count read them), the background iteration limit."""
    n_resonances = int(values['n_resonances'])
    return {'eigenpairs': n_resonances, **search_counts(values, n_resonances),
            'fixed_point_limit': int(values['max_iterations'])}


def search_counts(values, n_resonances) -> dict:
    """The counts of the search setting for n_resonances per shift (_time_counts)."""
    counts = {'eigen_shifts': 1, 'resonances': n_resonances}
    search = values['search']
    if search == 'targets':
        shifts = max(len(values.get('target_frequencies') or ()), 1)
        counts.update(eigen_shifts=shifts, resonances=n_resonances * shifts)
    elif search == 'band':
        bound = int(values['max_resonances'])
        found = min(_BAND_SLICES * n_resonances, bound)
        counts.update(eigen_shifts=int(math.ceil(_BAND_SHIFTS_PER_SLICE * found / n_resonances)),
                      eigen_count_factorizations=_BAND_COUNT_FACTORIZATIONS, eigen_band=1, resonances=found,
                      resonances_limit=bound)
    return counts


def register(registry):
    """Register the 'eigenfrequency' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Eigenfrequency',
        summary='Finds the resonances of a frequency-domain wave model near the wavelength set in the wave physics '
                '(resonance wavelength, quality factor and field shape; accurate only near that wavelength), or the '
                'vibration frequencies and mode shapes of solids, membranes and superfluid films. Heat or current '
                'physics are first solved to a steady state.',
        description=_DESCRIPTION,
        params=_EIGENFREQUENCY_PARAMS, background_study=STATIONARY_STUDY, run=_run_eigenfrequency,
        validate=_with_parity_sectors(_validate_eigenfrequency), supports_adaptation=True,
        supports_solved_physics=True,
        feedback_alternative='use a stationary study with a source to couple the FDFD field into other physics',
        time_counts=_time_counts, solver_protocols=(EigenfrequencySolver,)))
