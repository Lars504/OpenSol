"""The 'frequency_response' StudyType: background physics to a stationary fixed point, then
the driven time-harmonic response of every solver with solve_frequency_response (solid_mechanics, beam, frame, membrane,
plate, shell, pressure_acoustics, drift_diffusion, superfluid_film(_axisymmetric, _3d)) at each
frequency of a list in Hz, one labelled snapshot per frequency (setting snapshots: all, last or none)."""
# A frequency-domain study (a frequency list in Hz) for the mechanics; the EM frequency_domain study stays
# wavelength-based. Each frequency is one complex factorisation per solved physics (a cuDSS factor reuses its plan).

from ..core import run_times
from .definition_helpers import around_resonance, study_frequencies
from .resonance_window import (FIXED_ONLY, RESONANCE_SOURCE, ResponseCheck, open_window, range_param,
                               window_issues, window_params)
from .schema import FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import FrequencyResponseSolver, PhysicsDriveSolver, ReducedSweepSolver, ResonanceWindowSolver
from .study import (_PARITY_SECTORS_PARAM, Cancelled, LogEvent, _SolverWarnings, _background_fixed_point_params,
                    _background_stage, _count_progress, _frequency_range_issues, _log_eigen_solve, _physics_text,
                    _scipy_issues, _selected_physics, _solve_static_states, _solver_roles, _study_solved_types,
                    _with_parity_sectors, run_clock)

STUDY_NAME = FREQUENCY_RESPONSE_STUDY
_FREQUENCY_STAGE = 'Frequency solves'
_DRIVE_STAGE = 'Optical drives'   # bind_physics_drives of the solved PhysicsDriveSolvers (only when one has drives)
_WINDOW_STAGE = 'Resonance for the window'
_DRIVE_TICK_UNIT = 'drive column set'
# the frequency-response types (missing-physics remedy)
_SOLVED_TYPES_TEXT = ('solid_mechanics, solid_mechanics_3d, beam, frame, membrane, plate, shell, pressure_acoustics, '
                      'drift_diffusion, superfluid_film, superfluid_film_axisymmetric or superfluid_film_3d')
SNAPSHOT_CHOICES = ('all', 'last', 'none')   # setting snapshots: frequencies that keep a snapshot
SWEEP_METHOD_CHOICES = ('direct', 'adaptive', 'modal')   # setting sweep_method (fem.reduced_harmonic for the others)
_REDUCED_METHODS = (('sweep_method', ('adaptive', 'modal')),)   # visible_if of the reduced-model settings


def frequency_label(frequency):
    """Snapshot label of one frequency: 'f = 1.8e+07 Hz' style (6 significant digits)."""
    return f'f = {frequency:.6g} Hz'


def _run_frequency_response(session, values, emit, control, service):
    """Background stationary solve, background -> solved couplings once, the static states, the physics drives of the
    solved PhysicsDriveSolvers (bind_physics_drives, stage 'Optical drives' only when one has drives; before them the
    resonance a window follows, _resonance_window), then per frequency solve_frequency_response of every solved physics
    and a snapshot labelled 'f = <Hz> Hz' as the snapshots setting selects."""
    runner = session.runner
    frequencies = study_frequencies(values)
    snapshots = values['snapshots']
    solved, background = _solver_roles(runner.physics, FrequencyResponseSolver, 'frequency response',
                                       f'add a {_SOLVED_TYPES_TEXT} physics', selected=_selected_physics(session))
    drivers = [name for name in solved
               if isinstance(runner.physics[name], PhysicsDriveSolver) and runner.physics[name].physics_drives]
    windowed, window, response = around_resonance(values), None, None
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        ('frequency response', 'a frequency response study feeds no harmonic solution back into other physics'),
        'Frequency response study: '
        + (f"{values['n_frequencies']} frequencies around a resonance; " if windowed else
           f'{len(frequencies)} frequencies, {min(frequencies):.6g}-{max(frequencies):.6g} Hz; ')
        + f"solved physics {', '.join(solved)}; background physics {', '.join(background) or 'none'}",
        [_WINDOW_STAGE] * windowed + [_DRIVE_STAGE] * bool(drivers) + [_FREQUENCY_STAGE])
    status, n_solved, frequency_sweep = stage.status, 0, None
    if status == 'completed':
        _solve_static_states(runner, solved, False, emit)   # loads are the drive: the initial stress alone
        if windowed:   # about the static states of the drive
            window, status = _resonance_window(session, solved, values, stage.stages.stage_emit(_WINDOW_STAGE), emit,
                                               control, service)
    if status == 'completed':
        if windowed:
            values = window.values(values)
            frequencies = study_frequencies(values)
        if drivers:   # after the optics' background solve and the static states, before the records are reset
            status = _bind_physics_drives(session, drivers, stage.stages.stage_emit(_DRIVE_STAGE), emit, control,
                                          service)
    if status == 'completed':
        solvers = {name: runner.physics[name] for name in solved}
        solver_warnings = _SolverWarnings(solvers, emit)
        for solver in solvers.values():
            solver.reset_frequency_response()
        emit_stage = stage.stages.stage_emit(_FREQUENCY_STAGE)
        frequency_sweep = _plan_reduced_sweeps(solvers, frequencies, values, emit, emit_stage, runner)
        if windowed:
            if snapshots == 'all':   # else the sweep forms no fields to compare
                response = ResponseCheck(window, solvers[window.record['physics']], emit)
            else:
                emit(LogEvent('info', 'whether the driven peak lies inside the window is checked only with a stored '
                                      'snapshot of every frequency'))
        wall_start = run_clock()
        for index, frequency in enumerate(frequencies):
            if control.checkpoint_cancelled(service):
                status = 'cancelled'
                break
            label = frequency_label(frequency)
            emit_stage(_count_progress(runner, index / len(frequencies), index, wall_start,
                                       f"Solving {', '.join(solved)} at {label} ({index + 1}/{len(frequencies)})",
                                       'frequency', counted=(index, len(frequencies), 'frequencies')))
            for name, solver in solvers.items():
                with run_times.work(name):
                    solver.solve_frequency_response(frequency)
            solver_warnings.check()
            if response is not None:
                response.sample(frequency)
            if snapshots == 'all':
                stage.recorder.record(final=index == len(frequencies) - 1, label=label)
            stage.live.update()
            n_solved = index + 1
            if index == 0:
                first_seconds = run_clock() - wall_start
            elif index == 1:   # E7: the first frequency also pays the assembly / factor plan, so extrapolate the second
                second_seconds = run_clock() - wall_start - first_seconds
                emit(LogEvent('info', f'first frequency {first_seconds:.3g} s, second {second_seconds:.3g} s; all '
                                      f'{len(frequencies)} about '
                                      f'{first_seconds + second_seconds * (len(frequencies) - 1):.3g} s'))
        emit_stage(_count_progress(runner, 1.0, n_solved, wall_start, f'{n_solved} frequencies solved', 'frequency'))
        if response is not None and status == 'completed':
            response.finish()
        if n_solved:   # A4 / R6: a fields-free last solve (snapshots last / none, or a cancel) is shown now
            for solver in solvers.values():
                if isinstance(solver, ReducedSweepSolver):
                    solver.publish_frequency_response()
        if snapshots == 'last' and n_solved:   # the last solved frequency (also after a cancel) = the live state
            stage.recorder.record(final=True, label=frequency_label(frequencies[n_solved - 1]))
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_solved, 'tick_unit': 'frequency', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'response_frequencies': frequencies[:n_solved],
            'frequency_sweep': frequency_sweep, **({'resonance_window': window.record} if window is not None else {})}


def _resonance_window(session, solved, values, emit_stage, emit, control, service) -> tuple:
    """(ResonanceWindow, status) around the resonance the settings name: one search of its physics before the drive."""
    return find_window(session, solved, values, emit_stage, emit, control, service, open_window)


def find_window(session, solved, values, emit_stage, emit, control, service, opened) -> tuple:
    """(ResonanceWindow, status) of `opened` (resonance_window.open_window or a function of its arguments) for the
    resonance the settings name, searched in its physics."""
    runner = session.runner
    joined = {coupling.target for coupling in runner.couplings if getattr(coupling, 'joint_modes', False)}
    able = [name for name in solved if isinstance(runner.physics[name], ResonanceWindowSolver) and name not in joined]
    name = values['window_physics'] or (able[0] if len(able) == 1 else None)
    if name not in able:
        raise ValueError(f"window_physics '{values['window_physics'] or ''}': the frequency window needs one of the "
                         f"solved physics that can give a resonance ({', '.join(able) or 'none here'})")
    if control.checkpoint_cancelled(service):
        return None, 'cancelled'
    wall_start = run_clock()
    emit_stage(_count_progress(runner, 0.0, 0, wall_start, f'{_physics_text(session, name)}: resonance search for the '
                                                           'frequency window', 'search'))
    with run_times.work(name, 'resonances'):
        solve, shapes, qualities = runner.physics[name].solve_window_resonances(values['window_modes'])
    _log_eigen_solve(session, name, solve, emit)
    window = opened(session, values, name, solve, shapes, emit,
                    lambda number: (qualities[number - 1], RESONANCE_SOURCE))
    emit_stage(_count_progress(runner, 1.0, 1, wall_start, 'frequency window set', 'search'))
    return window, 'completed'


def _bind_physics_drives(session, drivers, emit_stage, emit, control, service) -> str:
    """bind_physics_drives of every solved PhysicsDriveSolver with drives (each an equal share of the stage, its
    progress(done, total) per bound column set: one optical solve each), its log lines emitted; cancel checks between
    physics and inside progress -> 'completed' / 'cancelled' (a cancelled bind keeps the previous bound state)."""
    runner = session.runner
    wall_start = run_clock()
    done = [0]
    for index, name in enumerate(drivers):
        if control.checkpoint_cancelled(service):
            return 'cancelled'
        text = _physics_text(session, name)

        def progress(count, total, index=index, text=text):
            done[0] += 1
            emit_stage(_count_progress(runner, min((index + count / max(total, 1)) / len(drivers), 1.0), done[0],
                                       wall_start, f'{text}: optical drive {count} of {total}', _DRIVE_TICK_UNIT))
            control.checkpoint(service)   # raises Cancelled
        emit_stage(_count_progress(runner, index / len(drivers), done[0], wall_start,
                                   f'{text}: binding the optical drives ({index + 1}/{len(drivers)})',
                                   _DRIVE_TICK_UNIT))
        try:
            lines = runner.physics[name].bind_physics_drives(runner.physics, progress)
        except Cancelled:
            return 'cancelled'
        for level, line in lines:
            emit(LogEvent(level, f'{name}: {line}'))
    emit_stage(_count_progress(runner, 1.0, done[0], wall_start, f'{done[0]} optical drive column sets bound',
                               _DRIVE_TICK_UNIT))
    return 'completed'


def _plan_reduced_sweeps(solvers, frequencies, values, emit, emit_stage, runner):
    """plan_frequency_response of every solved physics: 'direct' only passes the field policy (R6) -> None; 'adaptive' /
    'modal' build the reduced models (logged) -> summary record {method, physics: {name: info}}."""
    method = values['sweep_method']
    fields = 'all' if values['snapshots'] == 'all' else 'last'   # A4 / R6: fields of stored snapshots only
    if method == 'direct':
        for solver in solvers.values():   # a solver without the hook publishes every frequency
            if isinstance(solver, ReducedSweepSolver):
                solver.plan_frequency_response(frequencies, {'method': method, 'fields': fields})
        return None
    from ..fem.reduced_harmonic import sweep_text
    options = {'method': method, 'tolerance': float(values['rom_tolerance']), 'moments': int(values['rom_moments']),
               'max_points': int(values['rom_max_points']), 'modal_count': int(values['modal_count']),
               'fields': fields}
    records = {}
    wall_start = run_clock()
    for index, (name, solver) in enumerate(solvers.items()):
        if not isinstance(solver, ReducedSweepSolver):
            raise ValueError(f"sweep_method '{method}': physics '{name}' ({type(solver).__name__}) has no reduced "
                             "frequency sweep; use sweep_method 'direct'")
        emit_stage(_count_progress(runner, 0.0, 0, wall_start, f'Building the {method} reduced model of {name} '
                                                               f'({index + 1}/{len(solvers)})', 'frequency'))
        info = solver.plan_frequency_response(frequencies, options)
        records[name] = info
        emit(LogEvent('info', f'{name}: {sweep_text(info)}'))
        for warning in info.get('warnings') or ():
            emit(LogEvent('warning', f'{name} reduced sweep: {warning}'))
    return {'method': method, 'physics': records}


def _validate_frequency_response(vctx, values):
    """Errors without scipy (host SuperLU) and for a frequency range that does not increase (unless a list is given)."""
    # scipy: the reductions need it even with a cuDSS factor
    issues = _scipy_issues(STUDY_NAME, 'host sparse factorisation') + _frequency_range_issues(values)
    issues.extend(_sweep_method_issues(vctx, values['sweep_method']))
    if around_resonance(values):
        issues.extend(_window_issues(vctx, values))
    return issues


def _window_issues(vctx, values):
    """window_issues of this study."""
    issues = window_issues(vctx, values, *window_physics(vctx, STUDY_NAME), values['window_modes'])
    if values['parity_sectors']:
        issues.append(Issue('error', ('study',), 'a window around a resonance does not go with parity_sectors: each '
                                                 'sector has other resonances. Set the symmetry faces of one sector '
                                                 'instead'))
    return issues


def window_physics(vctx, study_name) -> tuple:
    """(candidates, refused) of window_issues: the solved physics that give a resonance on their mesh, and why the others
    do not."""
    driven_with = {coupling.target: coupling.source for coupling in vctx.spec.couplings
                   if coupling.enabled and _joins_modes(vctx, coupling)}
    candidates, refused = {}, {}
    for physics, physics_type in _study_solved_types(vctx, study_name):
        kind, grids = vctx.spec.mesh_of(physics).kind, physics_type.resonance_window_grids
        if physics.name in driven_with:
            refused[physics.name] = f"it is driven together with '{driven_with[physics.name]}'"
        elif kind in grids:
            candidates[physics.name] = physics
        else:
            refused[physics.name] = (f"{physics_type.label} gives this study no resonance"
                                     + (f" on a mesh of kind '{kind}' (it does on {' and '.join(grids)})" if grids
                                        else ''))
    return candidates, refused


def _joins_modes(vctx, coupling) -> bool:
    try:
        return vctx.registry.coupling_type(coupling.type).joint_modes
    except KeyError:   # reported at the coupling
        return False


def _sweep_method_issues(vctx, method):
    """Errors for a sweep_method a solved physics' type does not list in frequency_sweep_methods."""
    if method == 'direct':
        return []
    issues = []
    for physics, physics_type in _study_solved_types(vctx, STUDY_NAME):
        if method not in physics_type.frequency_sweep_methods:
            issues.append(Issue('error', ('study',), f"sweep_method '{method}': physics '{physics.name}' "
                                                     f"({physics_type.label}) supports "
                                                     f"{', '.join(physics_type.frequency_sweep_methods)} only; use "
                                                     "sweep_method 'direct'"))
    return issues


_PARAMS = (
    range_param('frequencies of the sweep'),
    Param('frequency_start', 'float', 1e6, label='Start frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=FIXED_ONLY, help='Range used when frequencies is empty.',
          tip='Lowest frequency of the sweep, in hertz.'),
    Param('frequency_stop', 'float', 2e6, label='Stop frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=FIXED_ONLY, help='Must exceed frequency_start (equal allowed with n_frequencies = 1).',
          tip="Highest frequency of the sweep, in hertz. Must be larger than 'Start frequency'."),
    *window_params(6),
    Param('n_frequencies', 'int', 101, label='Number of frequencies', min=1,
          help='Both ends included, spaced as log_spacing selects (1 = the arithmetic or geometric mean). Each costs '
               'one complex factorisation per solved physics; resolve a resonance of quality factor Q at f0 with a '
               'step well below f0 / Q.',
          tip='Number of frequencies between the start and stop frequency.\n\nEach costs one full solve. A sharp '
              'resonance needs a fine step.'),
    Param('log_spacing', 'bool', False, label='Logarithmic spacing',
          help='false: evenly in f (a resonance sweep); true: evenly in log f (a spectrum over decades).',
          tip='On: frequencies evenly spaced on a logarithmic scale.\n\nOff: equal steps in hertz.'),
    Param('frequencies', 'float_list', None, label='Frequency list', unit='Hz', min=0.0, min_exclusive=True,
          optional=True,
          help='Solved in this order; a non-empty list overrides the range. Feature results (admittance) are sorted '
               'by frequency.',
          tip='Frequencies in hertz, solved in this order; when filled, it replaces the range above.'),
    Param('snapshots', 'choice', 'all', label='Stored snapshots', choices=SNAPSHOT_CHOICES,
          choice_labels=(('all', 'Every frequency'), ('last', 'Last frequency only'), ('none', 'None')),
          help="Which frequencies keep a snapshot: 'all' one each, 'last' the last solved one (also after a "
               "cancel), 'none'. A snapshot is ~1 MB per field for a large window, so hundreds of frequencies may "
               'keep only the last. Feature records per frequency and the live last-frequency state are the same for '
               "every choice; with 'last' / 'none' fields are formed for the last frequency only (the live view is "
               'not refreshed during the sweep).',
          tip='Which frequencies keep a copy of the field plots.\n\n'
              '- Every frequency: one plot per frequency (memory grows with the sweep).\n'
              '- Last frequency only: only the final one.\n'
              '- None: no stored copies.\n\n'
              'Probe curves, tables and the final shown fields are kept in every case. With the last frequency only or '
              'none, the field plot is updated at the end of the sweep only (faster).'),
    Param('sweep_method', 'choice', 'direct', label='Sweep method', choices=SWEEP_METHOD_CHOICES,
          choice_labels=(('direct', 'Direct (one solve per frequency)'), ('adaptive', 'Adaptive reduced model'),
                         ('modal', 'Modal superposition')),
          help="'direct': one complex factorisation per frequency. 'adaptive' (asymptotic waveform evaluation): a "
               'reduced model trained on the list: factorisations at the ends and the middle, each adding the '
               'solution and rom_moments frequency derivatives to a Galerkin basis, then one more at the frequency '
               'of the largest estimated residual until it is <= rom_tolerance or rom_max_points; every listed '
               'frequency is then a small dense solve (use a fine list). Pays off for a few to tens of resonances in '
               "the window; hundreds of modes need as many basis vectors (keep 'direct'). 'modal': the modal_count "
               "eigenmodes nearest the band centre (membrane: its 'eigen' solver; solids and pressure_acoustics: a "
               'host shift-invert of K, M) plus the direct solution at the centre (static correction); exact for a '
               'uniform loss_factor once every mode is in the basis. Both end with one verification factorisation at '
               'the worst frequency; summary frequency_sweep {method, physics: {name: {basis_size, factorizations, '
               'expansion_frequencies [Hz], max_residual, worst_frequency [Hz], verified_error, converged, warnings, '
               '...}}}. Records come from the reduced coordinates, fields only for the stored snapshots. Types: '
               'membrane (not with ports), solid_mechanics and solid_mechanics_3d (modal: not piezoelectric), '
               'plate, shell, '
               'pressure_acoustics (background_pressure_field or a damping boundary: adaptive only, one snapshot per '
               'expansion, no derivatives). pressure_acoustics with structure_coupling, sound_port or periodic faces: '
               'adaptive only, one reduced model of the joined system, the faster frequency sweep for many '
               'frequencies (transmission loss at 181 frequencies: 5 to 6 full solves). It stops only when the port '
               'amplitudes are also right to 1e-3 (0.01 dB); frequencies it does not reach are solved directly with a '
               'warning (summary direct_frequencies), and so are all of fewer than 6.',
          tip='How the frequencies are solved.\n\n'
              '- Direct: one full solve per frequency.\n'
              '- Adaptive reduced model: a few full solves build a small model that gives every frequency of the list '
              'quickly; best for a window holding a few to tens of resonances.\n'
              '- Modal superposition: adds up the resonances nearest the middle of the window.\n\n'
              'Membranes with ports need Direct; piezoelectric solids cannot use Modal. With a reduced model, '
              'field plots are made only for the stored snapshots; probe curves and tables are kept for every '
              'frequency.'),
    Param('rom_tolerance', 'float', 1e-6, label='Reduced model tolerance', min=0.0, min_exclusive=True,
          visible_if=_REDUCED_METHODS,
          help="Largest estimated relative residual ||b - A x|| / ||b|| over the list ('adaptive': training stops "
               "below it; 'modal': a warning above it). Near a resonance of quality factor Q the error can be ~Q "
               'times the residual: for Q = 1e4 use 1e-8 or below; the summary reports the true worst error.',
          tip='Accuracy target of the reduced model; smaller is more accurate but takes more full solves.'),
    Param('rom_moments', 'int', 4, label='Derivatives per expansion', min=0, max=20,
          visible_if=(('sweep_method', ('adaptive',)),),
          help='Frequency derivatives per expansion frequency (back-solves on its factor): each factorisation adds '
               'rom_moments + 1 basis vectors.',
          tip='How many frequency derivatives each full solve adds to the reduced model; 4 is typical.'),
    Param('rom_max_points', 'int', 40, label='Most expansion frequencies', min=1,
          visible_if=(('sweep_method', ('adaptive',)),),
          help='Expansion frequencies (factorisations, verification not counted) at most; reaching it without '
               'rom_tolerance warns.',
          tip='Upper limit on the full solves the adaptive model may use.'),
    Param('modal_count', 'int', 20, label='Number of modes', min=1,
          visible_if=(('sweep_method', ('modal',)),),
          help="Eigenmodes nearest the band centre ((min + max) / 2 of the list); take every resonance of the band "
               'plus a margin on either side.',
          tip='How many resonances near the middle of the window build the modal model.'),
    *_background_fixed_point_params('the frequency solves'),
    _PARITY_SECTORS_PARAM,
)
_DESCRIPTION = (
    'Driven time-harmonic response (exp(+j omega t), omega = 2 pi f) at a list of frequencies (the EM frequency_domain '
    f'study takes wavelengths) of every frequency-response physics ({_SOLVED_TYPES_TEXT}; solid_mechanics 2D: planar '
    'plane strain / plane stress or axisymmetric, not generalized plane strain or guided modes; solid_mechanics_3d on '
    'tetrahedra; pressure_acoustics: -div(grad p / rho) - omega^2 p / (rho c^2) = j omega q on triangles / '
    'tetrahedra). Solids: (K (1 + j eta) - omega^2 M) u = f, consistent mass of rho (every solid cell needs rho > '
    '0), eta = mechanical_loss_factor, piezoelectric: the coupled potential with eps (1 - j dielectric_loss_tangent); '
    'triangles / tetrahedra: frequency-dependent moduli G*(omega), K*(omega) per material (viscosity, relaxation '
    'branches; sweep_method direct) and the setting formulation mixed (the u-p saddle point, liquids included); '
    'every load, prescribed displacement, electrode voltage and floating charge is a complex drive amplitude (phase '
    '0); one complex symmetric factor per frequency (2D tensor meshes: host SuperLU outside the solver roles, '
    "counters in the summary; triangles and solid_mechanics_3d: the 'linear' sparse_direct solver, SuperLU or cuDSS "
    'LDL^T with the plan reused). '
    'With stress_stiffening the initial_stress is first relaxed by a static solve (loads stay the drive) and its '
    'K_sigma joins K (real, no loss). A free body is allowed (regular at f > 0). beam, frame: the same equation with '
    'Rayleigh damping besides mechanical_loss_factor, the mechanical loads at t = 0 the drive; temperature changes, '
    'displaced supports and loads ticked constant_load are static and stiffen or soften the structure with '
    'prestressed_modes. membrane: the pressure_load / '
    "line_force / point_force phasors, one complex factor per frequency on its 'linear' sparse_direct solver. "
    'plate, shell: (K (1 + j eta) + j omega (alpha M + beta K) - omega^2 M) u = f, one complex host SuperLU factor '
    'per frequency; loads, base_acceleration and layer voltages at t = 0 are the amplitudes, film stress, temperature, '
    'bias voltages and loads ticked constant_load only prestress (shell: prestressed_modes, large_deflection); the '
    'static force of a coupling (e.g. magnetic) is an amplitude too, on a shell with constant_coupled_loads a '
    'prestress. '
    'drift_diffusion: small-signal AC about its DC solution (the ac_voltage of a contact or gate; the '
    'small_signal_admittance feature) and the noise of its terminal currents (device_noise, dopant_spread; no AC '
    'drive needed). superfluid_film(_axisymmetric, _3d): the thickness change under the pressure_drive phasors about '
    'the static film, recorded by film_probe; with the coupling solid_superfluid_motion solid and film answer their '
    'drives together, recorded by the probes of both and by response_tensor. Results: '
    'the admittance feature (Y = I / V of an electrode versus f, Butterworth-Van Dyke fit); snapshots labelled "f = '
    '<Hz> Hz" holding the real parts (phase 0), u_abs = |u|, u_x_im / u_y_im (/ u_z_im) the imaginary parts, '
    'pressure / pressure_im '
    '(triangles / tetrahedra; store them through stored_fields); the last frequency stays live. Triangles / '
    'tetrahedra: frequency_probe records the complex displacement per frequency (u_x_re, u_x_im, u_x_abs, u_x_phase, '
    '...), every support result becomes a table of its complex reaction per frequency (F_x_re, F_x_im, ..., and '
    'W_re, W_im: the work sum R u_held of the support on its prescribed displacement; W / X the force of a rigid '
    'translation by X, W / theta the torque of a rigid rotation by theta where one can be prescribed (triangles: a '
    'planar model, or a tilt about a transverse axis at azimuthal_order 1; tetrahedra hold uniform values, so '
    'translations only), omega Im(W) / 2 the mean power into the solid); '
    'solid_probe samples and electrode tables stay empty; membrane: field_probe, port and mode_projection records '
    'per frequency. Physics drives (solid_mechanics on triangles and on planar tensor meshes: brillouin_scattering) '
    'are built after the background stage from the solved optics (stage Optical drives), one optical solve on its '
    'kept factor and one drive column per scan position, every column solved on the same solid factor per '
    'frequency; the drive is then the only load. Background physics run first (their couplings into the '
    'solved physics apply once); couplings '
    'reading a solved physics: validation error; StudySpec.solved_physics restricts the solved physics. ticks = '
    'frequencies; summary response_frequencies (+ frequency_sweep with a reduced sweep). parity_sectors: membrane '
    'symmetry / antisymmetry faces are mirror planes too. frequency_range resonance: solid_mechanics on triangles, '
    'solid_mechanics_3d on tetrahedra, membrane and superfluid films (not on a solid driven with them) first search '
    'their own resonances in the static state of the drive (solids and films: the default host eigenvalue solver) and '
    'the frequencies are laid around the chosen one. That search counts material loss, PML and squeeze films, not '
    'frequency-dependent moduli or a sound field or film on the solid; with snapshots all the run compares the driven '
    'motion in the shape of the resonance and warns when its peak is not inside.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): frequencies, driven factorisations (a reduced sweep: at most
    rom_max_points + 1 / two), the background iteration limit."""
    frequencies = values['frequencies'] or []
    points = len(frequencies) if frequencies else int(values['n_frequencies'])
    factorizations = {'direct': points, 'adaptive': min(points, int(values['rom_max_points'])) + 1,
                      'modal': 2}[values['sweep_method']]
    return {'harmonic_points': points, 'harmonic_factorizations': factorizations,
            'fixed_point_limit': int(values['max_iterations'])}


def register(registry):
    """Register the 'frequency_response' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Frequency response',
        summary='Solves the steady vibration of a structure, membrane, helium film or sound field driven at a list of '
                'frequencies, for example the electrical admittance of a piezoelectric resonator. Any heat or current '
                'physics is first solved to a steady state.',
        description=_DESCRIPTION, params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_frequency_response,
        validate=_with_parity_sectors(_validate_frequency_response), supports_solved_physics=True,
        feedback_alternative='the frequency response study feeds no harmonic solution back into other physics',
        time_counts=_time_counts, solver_protocols=(FrequencyResponseSolver,)))
