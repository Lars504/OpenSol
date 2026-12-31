"""The 'optomechanics' StudyType: background physics to a stationary fixed point, the optical eigen-solve named by the
optomechanical_coupling features of a solid or a superfluid film (em_modes modes or em_fdfd_ez / _hz / _bor / _3d
resonances), the vibration modes (film waves), the g0 tables, then one labelled snapshot per mechanical mode."""

import math

from ..core import run_times
from .definition_helpers import search_counts
from .schema import OPTOMECHANICS_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import EigenfrequencySolver, ModeSolver, OpticalLoadSolver, OptomechanicalSolver
from .study import (LogEvent, _background_fixed_point_params, _background_stage, _count_progress, _log_eigen_solve,
                    _numbered_snapshots, _refuse_stepping_background, _reselect_first_resonance, _scipy_issues,
                    _selected_physics, _solve_static_states, _study_solved_types, join_modes, joint_order, run_clock,
                    tell_unabsorbing_materials)
from .study_eigenfrequency import search_issues, search_solve, vibration_search_params

STUDY_NAME = OPTOMECHANICS_STUDY
# progress stage names; the stage helpers below (optomechanical_roles, coupled_optical_modes, solve_optical_stage,
# solve_mechanical_stage) are also the first stages of the quantum_noise study (study_quantum_noise)
OPTICAL_STAGE = 'Optical solve'
MECHANICAL_STAGE = 'Mechanical modes'
_FEATURE = 'optomechanical_coupling'
_SAME = 1e-6                    # relative distance of two vibrations at one frequency


def optomechanical_roles(physics, selected=(), study_name=STUDY_NAME, extra_optical=()):
    """(mechanical, optical, background) physics names in runner order: mechanical = solvers with optomechanical
    couplings (with `selected`, StudySpec.solved_physics: the listed ones), optical = the physics they name plus
    `extra_optical` (quantum_noise: the physics its optical quantum features solve; each must be listed then);
    ValueError (naming study_name) when neither a mechanical nor an extra optical physics exists, for an unknown or
    unlisted name or a time-stepped background."""
    mechanical = [name for name, solver in physics.items()
                  if isinstance(solver, OptomechanicalSolver) and solver.optomechanical_couplings
                  and (not selected or name in selected)]
    if not mechanical and not extra_optical:
        raise ValueError(f'no solid or superfluid film has an {_FEATURE} feature: the {study_name} study needs one'
                         + (' among StudySpec.solved_physics' if selected else ''))
    optical = []
    for name in extra_optical:
        if name not in physics:
            raise ValueError(f"the {study_name} study solves the optical physics '{name}', which the model does not "
                             'have')
        if selected and name not in selected:
            raise ValueError(f"the {study_name} study solves the optical physics '{name}' (a quantum feature names "
                             'it), which StudySpec.solved_physics leaves out')
        if name not in optical:
            optical.append(name)
    for name in mechanical:
        for coupling in physics[name].optomechanical_couplings:
            if coupling.typed_light is not None:
                continue
            if coupling.optical_physics not in physics:
                raise ValueError(f"{_FEATURE} '{coupling.name}' names the optical physics "
                                 f"'{coupling.optical_physics}', which the model does not have")
            if selected and coupling.optical_physics not in selected:
                raise ValueError(f"{_FEATURE} '{coupling.name}' names the optical physics "
                                 f"'{coupling.optical_physics}', which StudySpec.solved_physics leaves out")
            if coupling.optical_physics not in optical:
                optical.append(coupling.optical_physics)
    solved = set(mechanical) | set(optical)
    background = [name for name in physics if name not in solved]
    _refuse_stepping_background(physics, background,
                                f"{'an' if study_name[:1] in 'aeiou' else 'a'} {study_name} study")
    return mechanical, [name for name in physics if name in optical], background


def coupled_light(physics, coupling):
    """What an optomechanical_coupling reads its light from: the solved optical physics it names, or its typed light
    (typed_optical_resonance of a film, em3d.saved_light.SavedLight of a 3D solid)."""
    typed = coupling.typed_light
    return physics[coupling.optical_physics] if typed is None else typed


def coupled_optical_modes(physics, mechanical) -> dict:
    """{optical physics: optical_mode of the first optomechanical_coupling naming it} (mechanical order, then coupling
    order): the mode each optical solve selects."""
    modes = {}
    for solid in mechanical:
        for coupling in physics[solid].optomechanical_couplings:
            if coupling.typed_light is None:
                modes.setdefault(coupling.optical_physics, coupling.optical_mode)
    return modes


def _run_optomechanics(session, values, emit, control, service):
    """Background fixed point, background couplings once, the optical solves (the coupled mode selected), the
    vibration modes with the g0 tables, one snapshot per mechanical mode number; mode 1 stays shown."""
    runner = session.runner
    mechanical, optical, background = optomechanical_roles(runner.physics, _selected_physics(session))
    mechanical = joint_order(runner.couplings, mechanical)
    stage = _background_stage(
        session, background, mechanical + optical, values, emit, control, service,
        ('optomechanics', 'an optomechanics study feeds no optical or mechanical mode back into other physics'),
        f"Optomechanics study: optical physics {', '.join(optical) or 'none (typed light, or light from a file)'}, "
        f"mechanical physics {', '.join(mechanical)}; background physics {', '.join(background) or 'none'}",
        [OPTICAL_STAGE, MECHANICAL_STAGE])
    status, n_found = stage.status, 0
    if status == 'completed':
        _solve_static_states(runner, mechanical, True, emit)
        status = solve_optical_stage(session, optical, coupled_optical_modes(runner.physics, mechanical), values,
                                     stage.stages.stage_emit(OPTICAL_STAGE), control, service)
        stage.recorder.fixed_physics |= frozenset(optical)   # their coupled mode stays shown through the snapshots
    if status == 'completed':
        status, n_found = solve_mechanical_stage(session, mechanical, values, stage.recorder, stage.live,
                                                 stage.stages.stage_emit(MECHANICAL_STAGE), control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'resonance', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_resonances': n_found}


def solve_optical_stage(session, optical, modes, values, emit, control, service):
    """Mode solve (a ModeSolver: em_modes) or eigen-solve (n_optical_resonances: em_fdfd_ez / _hz / _3d, em_fdfd_bor
    per azimuthal order) of every optical physics, then its mode modes[name] (optomechanics: coupled_optical_modes, the
    first coupling's) selected for display -> status."""
    runner = session.runner
    wall_start = run_clock()
    for index, name in enumerate(optical):
        if control.checkpoint_cancelled(service):
            return 'cancelled'
        solver = runner.physics[name]
        emit(_count_progress(runner, index / len(optical), index, wall_start,
                             f'Solving the optical modes of {name}; stopping waits for this solve', 'eigen solve'))
        number = modes[name]
        if isinstance(solver, ModeSolver):
            with run_times.work(name, 'optical modes'):
                count = solver.solve_modes()
            summary = solver.solve_summary()
            if summary:
                emit(LogEvent('info', f'{name}: {summary}'))
            if count:
                solver.select_mode(number)
                session.show_mode_of(name)
        else:
            with run_times.work(name, 'optical modes'):
                eigen_solve = solver.solve_eigenfrequencies(values['n_optical_resonances'])
            _log_eigen_solve(session, name, eigen_solve, emit)
            tell_unabsorbing_materials(session, name, eigen_solve.resonances, emit)
            if number <= len(eigen_solve.resonances):
                solver.select_resonance(number)
                session.show_mode_of(name)
            else:
                emit(LogEvent('info', f"physics '{name}': the eigen-solve found {len(eigen_solve.resonances)} "
                                      f'resonance(s), so optical mode {number} cannot be shown'))   # its coupling warns
    emit(_count_progress(runner, 1.0, len(optical), wall_start, f'{len(optical)} optical solve(s) done',
                         'eigen solve'))
    return 'completed'


def _absent_couplings(physics, name, solver) -> dict:
    """{coupling name: what is missing} of the optomechanical_couplings of physics `name` whose optical resonance the
    eigen solve did not find; ValueError when that leaves no coupling with light."""
    absent = {}
    for coupling in solver.optomechanical_couplings:
        solve = getattr(coupled_light(physics, coupling), 'eigen_solve', None)
        if solve is not None and int(coupling.optical_mode) > len(solve.resonances):
            absent[coupling.name] = (
                f"optical resonance {coupling.optical_mode} of '{coupling.optical_physics}' was not found, only "
                f'{len(solve.resonances)}: raise n_optical_resonances, move the wavelength, or choose another '
                'optical_mode')
    if absent and len(absent) == len(solver.optomechanical_couplings):
        raise ValueError(f'{name}: ' + '; '.join(f"{_FEATURE} '{key}': {text}" for key, text in absent.items()))
    return absent


def _empty_table(coupling, sibling, text) -> dict:
    """The table of a coupling without light, in the form of a filled one of the same solver (sibling): number and
    frequency of every mode, all else nan or None, 'absent' True."""
    kept = [sibling['columns'].index(column) for column in ('mechanical_mode', 'frequency')]
    table = {key: math.nan if isinstance(value, float) else value for key, value in sibling.items()}
    return {**table, 'rows': [[value if index in kept else math.nan for index, value in enumerate(row)]
                              for row in sibling['rows']],
            'optical_physics': coupling.optical_physics, 'optical_mode': coupling.optical_mode,
            **{key: None for key in ('optical_azimuthal_order', 'optical_normalisation') if key in table},
            'absent': True, 'notes': [text]}


def _edge_text(eigen_solve, table, search) -> str:
    """Warning when the largest |rate| of a coupling table belongs to the last vibration at an end of the range that was
    searched completely (info 'searched'): what lies beyond may couple more. '' for one vibration in the range, a lowest
    one from 0 Hz on, no rate at all."""
    rate = table.get('rate_column', 'g0')
    column = table['columns'].index(rate)
    rates = [abs(row[column]) for row in table['rows']]
    largest = max((value for value in rates if math.isfinite(value)), default=0.0)
    if not largest > 0.0:
        return ''
    place = rates.index(largest)
    frequencies = [resonance.frequency for resonance in eigen_solve.resonances]
    own, ranges = frequencies[place], eigen_solve.info.get('searched') or [(-math.inf, math.inf)]
    low, high = min(ranges, key=lambda ends: max(ends[0] - own, own - ends[1], 0.0))
    beside = [value for value in frequencies if low * (1.0 - _SAME) <= value <= high * (1.0 + _SAME)]
    if not beside or max(beside) - min(beside) <= _SAME * own:
        return ''
    if own >= max(beside) * (1.0 - _SAME):
        side, end = 'above', 'highest'
    elif own <= min(beside) * (1.0 + _SAME) and low > 0.0:
        side, end = 'below', 'lowest'
    else:
        return ''
    remedy = 'widen the band' if search == 'band' else "raise n_mechanical_modes, move the target, or set search 'band'"
    return (f'the largest |{rate}| ({largest:.4g} Hz) belongs to vibration {place + 1} (f = {own:.6g} Hz), the {end} '
            f'one of the searched range: others {side} it may couple more. To see them {remedy}')


def solve_mechanical_stage(session, mechanical, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the vibration modes: solve_eigenfrequencies, every coupling's g0 table, labels
    'mechanical mode k: f = ... Hz, g0 / 2 pi = ... Hz' (the first coupling; its table may name another rate in
    'rate_column': '<name> / 2 pi') -> (status, largest count). A coupling whose optical resonance was not found
    warns and gets an empty table while another one has its light (_absent_couplings). An OpticalLoadSolver gets the
    solved light first, a JointModeSolver the modes of its solid, whose table is filled by then (mechanical: in
    joint_order). The vibrations as `search` asks (study_eigenfrequency.search_solve);
    what their list misses is a note of every table (_edge_text: a warning). What is wrong with an optical mode itself
    (coupling.mode_messages, the same text among the messages of the optical loads) is logged once, not for every
    coupling to it. Each table also lists the rate with the other resonances of the optical solve
    (coupling.compare_resonances: a warning where one couples far more)."""
    runner, told = session.runner, set()

    def solve(name, solver):
        absent = _absent_couplings(runner.physics, name, solver)
        lit = [coupling for coupling in solver.optomechanical_couplings if coupling.name not in absent]
        for coupling in lit:                               # backward: k_z = 2 Re beta (validation: one per solid)
            wavenumber = coupling.axial_wavenumber(coupled_light(runner.physics, coupling))
            if wavenumber is not None:
                solver.set_axial_wavenumber(wavenumber)
                emit(LogEvent('info', f"{name}: backward Brillouin scattering ('{coupling.name}'): guided vibration "
                                      f'modes at k_z = 2 Re beta = {wavenumber:.6g} rad/m'))
                break
        if isinstance(solver, OpticalLoadSolver):   # the static state under the solved light, before its vibrations
            for level, text in solver.apply_optical_loads(runner.physics):
                if text not in told:
                    emit(LogEvent(level, f'{name}: {text}'))
                    told.add(text)
        join_modes(name, solver, runner.physics, emit)
        eigen_solve = search_solve(name, solver, {**values, 'n_resonances': values['n_mechanical_modes']})
        _log_eigen_solve(session, name, eigen_solve, emit)
        searched = eigen_solve.info.get('searched_text')
        tables = [coupling.evaluate(coupled_light(runner.physics, coupling), solver) for coupling in lit]
        read = {}                                          # {optical physics: resonances nobody has to be warned about}
        for coupling in lit:
            read.setdefault(coupling.optical_physics, set()).add(int(coupling.optical_mode))
        for coupling in lit:                               # another resonance of the same solve that couples far more
            light, known = coupled_light(runner.physics, coupling), read[coupling.optical_physics]
            if coupling.compare_resonances(light, solver, known):    # said once for each light, listed in every table
                known.update(range(1, len(light.eigen_solve.resonances) + 1))
        for coupling in solver.optomechanical_couplings:
            if coupling.name in absent:
                text = f'{absent[coupling.name]}. Its rows are empty (nan)'
                coupling.messages, coupling.table = [('warning', text)], _empty_table(coupling, tables[0], text)
                coupling.mode_messages = []
        for coupling in solver.optomechanical_couplings:   # open / lossy resonances: normalisation, linewidth coupling
            fresh = [message for message in coupling.mode_messages if message[1] not in told]
            told.update(text for _, text in fresh)
            for level, text in (*fresh, *coupling.messages):
                emit(LogEvent(level, f"{name}: '{coupling.name}': {text}"))
            if searched:                                   # what the list of vibrations misses
                coupling.table['notes'] = [*coupling.table['notes'], searched]
        for coupling in lit:
            text = _edge_text(eigen_solve, coupling.table, values['search'])
            if text:
                coupling.table['notes'].append(text)
                emit(LogEvent('warning', f"{name}: '{coupling.name}': {text}"))
        rate = tables[0].get('rate_column', 'g0')
        rate_column = tables[0]['columns'].index(rate)
        return [f'{resonance.text()}, {rate} / 2 pi = {row[rate_column]:.4g} Hz'
                for resonance, row in zip(eigen_solve.resonances, tables[0]['rows'])]

    return _numbered_snapshots(session, mechanical, solve, lambda solver, number: solver.select_resonance(number),
                               _reselect_first_resonance, 'mechanical mode', 'eigen solve', recorder, live, emit,
                               control, service, mode_shapes=True)


def _validate_optomechanics(vctx, values):
    """Errors without scipy and without an optomechanical_coupling feature (couplings / materials reading a solved
    physics: the generic background-study rule, every optical type lists this study)."""
    issues = _scipy_issues(STUDY_NAME, 'host shift-invert eigensolvers')
    if not any(feature.enabled and feature.type == _FEATURE
               for physics in vctx.spec.physics for feature in physics.features):
        issues.append(Issue('error', ('study',), f'the {STUDY_NAME} study needs an {_FEATURE} feature on a '
                                                 'solid_mechanics physics or a superfluid film (it names the optical '
                                                 'physics)'))
    return issues + vibration_search_issues(vctx, values, STUDY_NAME)


def vibration_search_issues(vctx, values, study_name) -> list:
    """study_eigenfrequency.search_issues of the physics that vibrate (with an optomechanical_coupling)."""
    return search_issues(vctx, values, [
        (physics, physics_type) for physics, physics_type in _study_solved_types(vctx, study_name)
        if any(feature.enabled and feature.type == _FEATURE for feature in physics.features)])


# the mode counts solve_optical_stage / solve_mechanical_stage read (values['n_optical_resonances'] /
# ['n_mechanical_modes']); the quantum_noise study lists these same Params
MODE_COUNT_PARAMS = (
    Param('n_mechanical_modes', 'int', 6, label='Number of vibration modes', min=1, max=100,
          help='Per solid (superfluid film) with an optomechanical_coupling: the n + 4 eigenvalues omega^2 nearest (2 pi '
               'target_frequency)^2 (0 = the lowest), ranked by |omega - omega_target|; one g0 row and one snapshot '
               'each. 4-20 typical. A vibration farther away is not in the list, however strongly it couples: the log '
               'says how far the list is complete, search band finds all of a range (search targets: per target; band: '
               'per shift).',
          tip='How many vibration modes are computed, starting closest to the target frequency of the solid or '
              'film.\n\n'
              "The best coupled one can lie farther away: see 'Search' to find every vibration in a range."),
    Param('n_optical_resonances', 'int', 4, label='Number of optical resonances', min=1, max=100,
          help='em_fdfd_ez / _hz / _bor / _3d optics only: resonances near its wavelength setting (eigenfrequency '
               'study rules; em_fdfd_bor per azimuthal order); optical_mode picks one. em_modes solves its n_modes '
               'modes. With 2 or more the run compares the chosen resonance with the others and warns when it looks '
               'like the wrong light (a table lists their rates); with 1 it cannot. Each further one costs about half '
               'the time of a coupling table and no solve of its own, but a larger search.',
          tip='Resonator light (not a waveguide mode): how many light resonances are searched near the wavelength.\n\n'
              'Take at least 2: the program can then tell you that another one couples much better to the vibrations '
              'than the one you chose.'),
)
# of the vibrations (solve_mechanical_stage); the last settings of both studies
VIBRATION_SEARCH_PARAMS = vibration_search_params('n_mechanical_modes')
_PARAMS = (*MODE_COUNT_PARAMS, *_background_fixed_point_params('the modes are computed'), *VIBRATION_SEARCH_PARAMS)
_DESCRIPTION = (
    'Vacuum optomechanical coupling g0 between optical and mechanical eigenmodes of one model: every solid_mechanics '
    '(or solid_mechanics_3d) physics with an optomechanical_coupling feature is mechanical, the physics those features '
    'name are optical (em_modes: cross-section modes at its wavelength setting; em_fdfd_ez / _hz: n_optical_resonances '
    'in-plane resonances near its wavelength setting; em_fdfd_bor on triangles: resonances of its azimuthal order(s), '
    'paired with an axisymmetric solid on triangles or a 3D solid on tetrahedra; em_fdfd_3d on tetrahedra or a tensor '
    'grid: n_optical_resonances 3D resonances, paired with a solid_mechanics_3d on tetrahedra, which may run on its '
    'own mesh); a superfluid_film_axisymmetric or superfluid_film_3d with an optomechanical_coupling is mechanical too: '
    'its waves take the place of the vibrations, with em_fdfd_bor or em_fdfd_3d light on the same mesh, and its '
    'optical_deformation features act on the film at rest between the optical solves and its own, and any superfluid '
    'film may type its light (typed_optical_resonance) instead of naming an optical physics; a 3D solid on tetrahedra '
    'may read em_fdfd_3d light that another model has solved and saved (light_source file), the model then has no '
    'light physics; every other physics runs as a '
    'stationary background physics first (an FDFD physics no feature names too), its couplings into the solved '
    'physics applied once; couplings or material properties reading a solid_mechanics, em_modes or em_fdfd_* physics '
    "are a validation error. Order: background, optical solves (the first coupling's optical mode is shown), the "
    'vibration modes of each solid (consistent mass, supports held at 0, prestressed only with stress_stiffening, '
    'which the tensor-mesh solid does not offer; a coupling with scattering backward makes the solid solve its guided '
    '2.5D modes at k_z = 2 Re beta of that optical mode), the g0 table of every coupling, then one snapshot per '
    'mechanical mode labelled "mechanical mode k: f = <Hz> Hz, g0 / 2 pi = <Hz> Hz" (the first coupling\'s g0); '
    'default stored fields are the primary fields (mode shape, optical intensity); the solid field om_integrand '
    '(this study and quantum_noise) maps the moving-boundary g_om density of the shown mode; mode 1 stays shown, the '
    'optical physics keeps its selected mode. An optical resonance that was not found leaves the rows of its '
    'coupling empty (nan) with a warning, and fails the run when the solid or film has no other coupling. A resonance '
    'with a finite Q is normalised as an open or lossy cavity '
    "(the coupling's optical_normalisation): its table also holds the change of the optical linewidth (dkappa_dx, "
    'g_kappa). ticks = the mechanical snapshots, summary n_resonances.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the solid's eigenpairs, the optical eigenpairs (optical recipes
    read 'optical_eigenpairs' first), the background iteration limit."""
    return {**mode_counts(values), 'fixed_point_limit': int(values['max_iterations'])}


def mode_counts(values) -> dict:
    """Counts of both eigen solves: the vibrations' with those of their search (only beside a search that is not
    'nearest': definition_helpers.search_counts), 'optical_eigenpairs'."""
    vibrations = int(values['n_mechanical_modes'])
    return {'eigenpairs': vibrations, 'optical_eigenpairs': int(values['n_optical_resonances']),
            **({} if values['search'] == 'nearest' else search_counts(values, vibrations))}


def register(registry):
    """Register the 'optomechanics' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Optomechanics',
        summary='Computes a light mode and the vibration modes of a structure, and how strongly each vibration '
                'shifts the light frequency (vacuum optomechanical coupling rate). Heat or current physics are first '
                'solved to a steady state.',
        description=_DESCRIPTION, params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_optomechanics,
        validate=_validate_optomechanics, supports_solved_physics=True,
        feedback_alternative='the optical and mechanical modes are only tabulated, not fed back',
        time_counts=_time_counts, solver_protocols=(ModeSolver, EigenfrequencySolver)))
