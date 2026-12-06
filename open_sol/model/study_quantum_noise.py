"""The quantum_noise study: optical and mechanical modes at the classical operating point, then Gaussian quantum noise
(cooling, readout spectra, feedback, squeezing) over the analysis frequencies. The first stages are those of the
optomechanics study (model.study_optomechanics helpers); the quantum stages are the handlers of _QUANTUM_STAGES, one
per quantum feature kind (model.definition_quantum records), added by the work packages that add the features."""
import time
from dataclasses import dataclass, field

import numpy as np

from .definition_helpers import study_frequencies
from .definition_quantum import (CAVITY_DRIVE_FEATURE, LOSS_BUDGET_FEATURE, MECHANICAL_BATH_FEATURE,
                                 NONLINEAR_COUPLING_FEATURE, OPTICAL_MODE_PARAM, OPTICAL_QUANTUM_FEATURES,
                                 PARTNER_MODE_PARAM, PARTNER_PHYSICS_PARAM, QUANTUM_FEATURES, bath_modes, bath_table,
                                 feature_records, rad_to_hz, record_optical_physics, thermal_occupation)
from .schema import QUANTUM_NOISE_STUDY, STATIONARY_STUDY, Issue, Param, StudyType, feature_path
from .solver_hooks import EigenfrequencySolver, ModeCouplingSolver, ModeSolver
from .study import (Cancelled, LogEvent, _background_fixed_point_params, _background_stage, _count_progress,
                    _frequency_range_issues, _scipy_issues, _selected_physics, _solve_static_states)
from .study_optomechanics import (MECHANICAL_STAGE, MODE_COUNT_PARAMS, OPTICAL_STAGE, coupled_optical_modes,
                                  optomechanical_roles, solve_mechanical_stage, solve_optical_stage)

STUDY_NAME = QUANTUM_NOISE_STUDY
QUANTUM_STAGE = 'Quantum noise'   # progress stage of the quantum stage handlers (only with records they handle)
_COUPLING_FEATURE = 'optomechanical_coupling'


@dataclass
class QuantumRun:
    """What a quantum stage handler reads and writes (one per run, built after the mode stages): the solved optical and
    mechanical physics, the records and the run's emit / cancel. The g0 rows are each mechanical solver's
    optomechanical_couplings[i].table (filled by the mechanical stage); the shown optical mode is
    optical_modes[name]."""
    session: object
    values: dict                  # the resolved study settings
    frequencies: np.ndarray       # analysis frequencies [Hz], ascending (study_frequencies), float64
    optical: list                 # optical physics names, runner order
    optical_modes: dict           # optical physics -> its selected mode / resonance number (1-based)
    mechanical: list              # solid physics with optomechanical couplings, runner order ([] = optical only)
    records: list                 # every QuantumFeatureRecord of the run (definition_quantum.feature_records order)
    emit: object                  # the QUANTUM_STAGE emit (Progress / LogEvent)
    control: object
    service: object
    summary: dict = field(default_factory=dict)   # the run summary 'quantum' (JSON-able; non-finite floats survive io)
    # the bath stage's definition_quantum.bath_modes dicts (MechanicalModeData fields; g0 rad/s, NaN without a coupling
    # row), one per bathed mode; [] before it or without a mechanical_bath
    mechanical_modes: list = field(default_factory=list)

    def solver(self, name):
        """The solver of physics `name`."""
        return self.session.runner.physics[name]

    def records_of(self, kind) -> list:
        """The run's records of one feature kind (apply order)."""
        return [record for record in self.records if record.kind == kind]

    def checkpoint(self):
        """Cancel check between records: raises study.Cancelled (the run then reports 'cancelled')."""
        self.control.checkpoint(self.service)


def _solve_mechanical_bath(run, records):
    """Quantum stage of MECHANICAL_BATH_FEATURE: each record's bath table (definition_quantum.bath_table: Q, the
    mode-weighted bath temperature, n_th) on its solid's modes of the mechanical stage, then run.mechanical_modes (the
    MechanicalModeData dicts with the g0 of the solid's first evaluated optomechanical_coupling) and the summary
    'mechanical' entries per bathed mode; ValueError for a bath on a solid the mechanical stage did not solve."""
    for record in records:
        run.checkpoint()
        if record.physics not in run.mechanical:
            raise ValueError(f"{MECHANICAL_BATH_FEATURE} '{record.feature}': physics '{record.physics}' was not "
                             f'eigen-solved by the mechanical stage (it needs an enabled {_COUPLING_FEATURE} in the '
                             f'{STUDY_NAME} study)')
        record.result = bath_table(run.session, run.solver(record.physics), record)
        table = record.result
        run.emit(LogEvent('info', f"{record.physics}: mechanical bath '{record.feature}': "
                                  + '; '.join(f'mode {row[0]} Q = {row[2]:.4g} ({quality}), T = {row[4]:.4g} K '
                                              f'({temperature}), n_th = {row[5]:.4g}'
                                              for row, quality, temperature in zip(table['rows'],
                                                                                   table['quality_sources'],
                                                                                   table['temperature_sources']))))
    run.mechanical_modes = bath_modes(run.session, records)
    bathed = {mode['physics'] for mode in run.mechanical_modes}
    run.summary['mechanical'] = (
        [{'physics': name} for name in run.mechanical if name not in bathed]
        + [{'physics': mode['physics'], 'mode': mode['mode'], 'frequency': rad_to_hz(mode['omega']),
            'quality_factor': mode['quality_factor'], 'bath_temperature': mode['bath_temperature'],
            'thermal_occupation': thermal_occupation(mode['omega'], mode['bath_temperature']),
            'g0': rad_to_hz(mode['g0']) if np.isfinite(mode['g0']) else float('nan')}
           for mode in run.mechanical_modes])


# --- extension points ------------------------------------------------------------------------------------------------
# Quantum stages in run order: (feature kind, handler(run: QuantumRun, records: its QuantumFeatureRecords)) -> None. A
# handler fills record.result of every record it gets (the run raises RuntimeError otherwise), may add notes and
# entries to run.summary, raises ValueError for a run-time impossibility (unstable detuning, missing Q: integration
# design B4.2) and calls run.checkpoint() between records. Planned entries: WP3 (MECHANICAL_BATH_FEATURE, ...) first
# (the bath numbers every later stage reads); WP4 (CAVITY_DRIVE_FEATURE, ...), (QUANTUM_READOUT_FEATURE, ...),
# (FEEDBACK_COOLING_FEATURE, ...); WP5b (PARAMETRIC_SOURCE_FEATURE, ...). The handlers call model.quantum_seam.
_QUANTUM_STAGES = ((MECHANICAL_BATH_FEATURE, _solve_mechanical_bath),)
# Kinds whose records the solver (or the feature's result callback) fills without a quantum stage: WP2
# LOSS_BUDGET_FEATURE (LossBudgetSolver after the optical eigen-solve), WP5a NONLINEAR_COUPLING_FEATURE
# (ModeCouplingSolver.evaluate_mode_couplings, called by this run after the optical stage).
SOLVER_FILLED_KINDS = (LOSS_BUDGET_FEATURE,)


def handled_kinds() -> frozenset:
    """Quantum feature kinds this study solves (a quantum stage or the solver): any other enabled quantum feature is a
    validation error and a refusal of the run."""
    return frozenset(kind for kind, _handler in _QUANTUM_STAGES) | frozenset(SOLVER_FILLED_KINDS)


def _run_quantum_noise(session, values, emit, control, service):
    """Background fixed point, background couplings once, the optical solves (mode chosen by _optical_modes), the
    nonlinear mode couplings, the vibration modes with the g0 tables and one snapshot per mechanical mode (as
    optomechanics), then the quantum stages of the records present; an optical-only run keeps one final snapshot."""
    runner = session.runner
    frequencies = np.asarray(study_frequencies(values, ascending=True), dtype=np.float64)
    records = feature_records(runner.physics)
    _refuse_unhandled(records)
    named = record_optical_physics(records)
    mechanical, optical, background = optomechanical_roles(runner.physics, _selected_physics(session), STUDY_NAME,
                                                           [name for name in runner.physics if name in named])
    for name in optical:
        if not isinstance(runner.physics[name], (ModeSolver, EigenfrequencySolver)):
            raise TypeError(f"the {STUDY_NAME} study solves physics '{name}' as optical physics, but its solver "
                            f'{type(runner.physics[name]).__name__} has no mode or eigen-solve (ModeSolver / '
                            'EigenfrequencySolver)')
    modes = _optical_modes(runner.physics, mechanical, optical, records)
    staged = [(kind, handler, [record for record in records if record.kind == kind])
              for kind, handler in _QUANTUM_STAGES]
    staged = [entry for entry in staged if entry[2]]
    stage = _background_stage(
        session, background, mechanical + optical, values, emit, control, service,
        ('quantum noise', 'a quantum noise study feeds no optical or mechanical mode back into other physics'),
        f'Quantum noise study: {len(frequencies)} analysis frequencies, {frequencies[0]:.4g}-{frequencies[-1]:.4g} '
        f"Hz; optical physics {', '.join(optical)}; mechanical physics {', '.join(mechanical) or 'none'}; quantum "
        f"features {', '.join(record.feature for record in records) or 'none'}; background physics "
        f"{', '.join(background) or 'none'}",
        [OPTICAL_STAGE] + [MECHANICAL_STAGE] * bool(mechanical) + [QUANTUM_STAGE] * bool(staged))
    status, n_found = stage.status, 0
    if status == 'completed':
        _solve_static_states(runner, mechanical, True, emit)
        status = solve_optical_stage(session, optical, modes, values, stage.stages.stage_emit(OPTICAL_STAGE), control,
                                     service)
        stage.recorder.fixed_physics |= frozenset(optical)   # their selected mode stays shown through the snapshots
    if status == 'completed':
        _evaluate_mode_couplings(runner.physics, records, emit)
    if status == 'completed' and mechanical:
        status, n_found = solve_mechanical_stage(session, mechanical, values, stage.recorder, stage.live,
                                                 stage.stages.stage_emit(MECHANICAL_STAGE), control, service)
    run = QuantumRun(session, values, frequencies, optical, modes, mechanical, records,
                     stage.stages.stage_emit(QUANTUM_STAGE) if staged else emit, control, service,
                     {'features': [{'feature': record.feature, 'kind': record.kind, 'physics': record.physics}
                                   for record in records],
                      'optical': [{'physics': name, 'mode': modes[name]} for name in optical],
                      'mechanical': [{'physics': name} for name in mechanical]})
    if status == 'completed' and staged:
        status = _solve_quantum_stages(run, staged)
    if not mechanical:   # no mechanical snapshots: one of the optical state (the quantum stages change no field)
        stage.recorder.record(final=True, label='quantum noise' if status == 'completed' else None)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'resonance', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_resonances': n_found,
            'noise_frequencies': frequencies.tolist() if status == 'completed' else [], 'quantum': run.summary}


def _refuse_unhandled(records):
    """ValueError naming every record whose kind this study does not solve (validation reports them first)."""
    handled = handled_kinds()
    unhandled = [f"{record.kind} '{record.physics}.{record.feature}'" for record in records
                 if record.kind not in handled]
    if unhandled:
        raise ValueError(f"the {STUDY_NAME} study does not solve the quantum feature(s) {', '.join(unhandled)}: no "
                         'quantum stage handles their kind yet (study_quantum_noise._QUANTUM_STAGES)')


def _optical_modes(physics, mechanical, optical, records) -> dict:
    """{optical physics: mode number its solve selects}: the first optomechanical_coupling's optical_mode naming it
    (coupled_optical_modes), else the optical_mode of the first optical quantum record on it, else the partner_mode of
    a record naming it as partner_physics, else 1."""
    modes = coupled_optical_modes(physics, mechanical)
    for record in records:
        number = record.values.get(OPTICAL_MODE_PARAM)
        if record.kind in OPTICAL_QUANTUM_FEATURES and number:
            modes.setdefault(record.physics, int(number))
    for record in records:
        partner, number = record.values.get(PARTNER_PHYSICS_PARAM), record.values.get(PARTNER_MODE_PARAM)
        if record.kind in OPTICAL_QUANTUM_FEATURES and partner and number:
            modes.setdefault(partner, int(number))
    return {name: modes.get(name, 1) for name in optical}


def _evaluate_mode_couplings(physics, records, emit):
    """ModeCouplingSolver.evaluate_mode_couplings(physics) of every physics owning a nonlinear_mode_coupling record
    (after the optical stage: both partners solved); TypeError when its solver lacks the hook."""
    owners = []
    for record in records:
        if record.kind == NONLINEAR_COUPLING_FEATURE and record.physics not in owners:
            owners.append(record.physics)
    for name in owners:
        solver = physics[name]
        if not isinstance(solver, ModeCouplingSolver):
            raise TypeError(f"physics '{name}' has a {NONLINEAR_COUPLING_FEATURE} feature, but its solver "
                            f'{type(solver).__name__} has no evaluate_mode_couplings (solver_hooks.ModeCouplingSolver)')
        solver.evaluate_mode_couplings(physics)
        emit(LogEvent('info', f'{name}: nonlinear mode couplings evaluated'))


def _solve_quantum_stages(run, staged) -> str:
    """Every (kind, handler, records) of staged in order with progress per kind and cancel checks -> status;
    RuntimeError when a handler leaves a record without result."""
    runner = run.session.runner
    total = sum(len(records) for _kind, _handler, records in staged)
    wall_start, done = time.perf_counter(), 0
    try:
        for kind, handler, records in staged:
            run.checkpoint()
            run.emit(_count_progress(runner, done / total, done, wall_start,
                                     f"quantum: {kind} ({', '.join(record.feature for record in records)})",
                                     'feature'))
            handler(run, records)
            missing = [record.feature for record in records if record.result is None]
            if missing:
                raise RuntimeError(f"the {kind} quantum stage left no result for {', '.join(missing)}")
            done += len(records)
    except Cancelled:
        return 'cancelled'
    run.emit(_count_progress(runner, 1.0, done, wall_start, f'{done} quantum feature(s) solved', 'feature'))
    return 'completed'


def _validate_quantum_noise(vctx, values):
    """Errors without scipy, for a frequency range that does not increase, without an optomechanical_coupling or optical
    quantum feature, for an enabled quantum feature no stage handles yet and for more than one cavity_drive; info for
    none (the run then gives the optomechanics stages only)."""
    issues = _scipy_issues(STUDY_NAME, 'host shift-invert eigensolvers') + _frequency_range_issues(values)
    enabled = [(physics, feature) for physics in vctx.spec.physics for feature in physics.features if feature.enabled]
    if not any(feature.type == _COUPLING_FEATURE or feature.type in OPTICAL_QUANTUM_FEATURES
               for _physics, feature in enabled):
        features = ', '.join(OPTICAL_QUANTUM_FEATURES)
        issues.append(Issue('error', ('study',), f'the {STUDY_NAME} study needs an {_COUPLING_FEATURE} feature on a '
                                                 'solid_mechanics physics (it names the optical physics) or a quantum '
                                                 f'feature on an optical physics ({features})'))
    handled = handled_kinds()
    for physics, feature in enabled:
        if feature.type in QUANTUM_FEATURES and feature.type not in handled:
            issues.append(Issue('error', feature_path(physics, feature),
                                f'{feature.type} is not solved by the {STUDY_NAME} study yet (no quantum stage '
                                'handles it): disable it'))
    drives = [(physics, feature) for physics, feature in enabled if feature.type == CAVITY_DRIVE_FEATURE]
    for physics, feature in drives[1:]:
        first = f'{drives[0][0].name}.{drives[0][1].name}'
        issues.append(Issue('error', feature_path(physics, feature),
                            f"a second {CAVITY_DRIVE_FEATURE} (the first is '{first}'): the {STUDY_NAME} study drives "
                            'one optical mode per model'))
    if not drives:
        issues.append(Issue('info', ('study',), f'no enabled {CAVITY_DRIVE_FEATURE}: the {STUDY_NAME} study solves the '
                                                'optical and mechanical modes and the g0 tables (as optomechanics) '
                                                'and no driven quantum noise figure'))
    return issues


_PARAMS = (
    Param('frequency_start', 'float', 1e5, label='Start analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Lowest analysis (sideband) frequency Omega / (2 pi) of the noise spectra, used when frequencies is '
               'empty. Typical: a decade below the lowest mechanical frequency.',
          tip='Lowest frequency of the noise spectra, in hertz. Noise is measured at frequencies offset from the '
              'laser (sidebands), not at the light frequency itself.'),
    Param('frequency_stop', 'float', 1e9, label='Stop analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Must exceed frequency_start. Typical: a decade above the highest mechanical frequency or the optical '
               'linewidth kappa / (2 pi), whichever is larger.',
          tip="Highest frequency of the noise spectra, in hertz. Must be larger than 'Start analysis frequency'."),
    Param('n_frequencies', 'int', 401, label='Number of analysis frequencies', min=1, max=100000,
          help='Both ends included, spaced as log_spacing selects (1 = the geometric or arithmetic mean). Each is one '
               'small linear solve of the mode equations (no field solve): thousands are cheap.',
          tip='Number of points of the noise spectra between the start and stop frequency. More points resolve '
              'narrow mechanical peaks better and cost almost nothing.'),
    Param('log_spacing', 'bool', True, label='Logarithmic spacing',
          help='true: evenly in log f (spectra spanning decades); false: evenly in f.',
          tip='On: frequencies spaced evenly on a logarithmic scale, suited to a range spanning several decades.'
              '\n\nOff: frequencies spaced evenly (equal steps in hertz), suited to zooming into one peak.'),
    Param('frequencies', 'float_list', None, label='Analysis frequency list', unit='Hz', min=0.0, min_exclusive=True,
          optional=True,
          help='Solved and reported in ascending order; a non-empty list overrides the range.',
          tip='Analysis frequencies in hertz; when filled, it replaces the range above.'),
    *MODE_COUNT_PARAMS,
    *_background_fixed_point_params('the modes are computed'),
)
_DESCRIPTION = (
    'Quantum noise of coupled optical and mechanical modes (linearised, Gaussian states): the optical and mechanical '
    'eigenmodes of the optomechanics study, then the quantum features turn them into figures of merit over the '
    'analysis frequencies. Roles: every solid_mechanics (or solid_mechanics_3d) physics with an '
    'optomechanical_coupling feature is mechanical; the physics those features name, and every physics carrying an '
    f"optical quantum feature ({', '.join(OPTICAL_QUANTUM_FEATURES)}) or named by one as partner_physics, are optical (em_modes: cross-section "
    'modes; em_fdfd_ez / _hz / _bor: n_optical_resonances resonances near the wavelength setting); every other physics '
    'runs as a stationary background physics first, its couplings into the solved physics applied once; couplings or '
    'material properties reading a solved physics are a validation error. Order: background, optical solves (shown '
    "mode: the first coupling's optical_mode, else the optical_mode of the physics' quantum feature, else 1), "
    'nonlinear mode couplings, the vibration modes and g0 table of every coupling with one snapshot per mechanical '
    'mode (labels as optomechanics: "mechanical mode k: f = <Hz> Hz, g0 / 2 pi = <Hz> Hz"; without a mechanical '
    'physics one final snapshot "quantum noise"), then the quantum stages of the features present (bath, drive, '
    'readout, feedback, squeezing; each fills its feature result table / xy). Units: rates and linewidths in result '
    'columns are X / (2 pi) in Hz (kappa / (2 pi) full width at half maximum of the energy decay), occupations in '
    'quanta, noise in shot-noise units (SNU) or dB. Without quantum features the run equals an optomechanics run '
    '(same g0 tables). One cavity_drive per model. ticks = the mechanical snapshots; summary n_resonances, '
    'noise_frequencies [Hz] and quantum {features, optical [{physics, mode}], mechanical [{physics}; a '
    'mechanical_bath replaces its solid\'s entry by one per bathed mode {physics, mode, frequency [Hz], '
    'quality_factor, bath_temperature [K], thermal_occupation, g0 [Hz] (NaN without a coupling row)}], extended by '
    'the quantum stages}.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): those of optomechanics (the solid's eigenpairs, the optical
    eigenpairs, the background iteration limit) and the analysis frequencies (solve flow text only: the quantum
    numerics are below the time-recipe resolution; never 'harmonic_points', which harmonic-solve recipes read)."""
    listed = values['frequencies']
    return {'eigenpairs': int(values['n_mechanical_modes']), 'optical_eigenpairs': int(values['n_optical_resonances']),
            'fixed_point_limit': int(values['max_iterations']),
            'analysis_frequencies': len(listed) if listed else int(values['n_frequencies'])}


def register(registry):
    """Register the 'quantum_noise' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Quantum noise',
        summary='Computes the light and vibration modes of a structure as in an optomechanics study, then the quantum '
                'noise of the coupled modes: laser cooling of the vibration, the noise of the measured light and '
                'squeezed light. Heat or current physics are first solved to a steady state.',
        description=_DESCRIPTION, params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_quantum_noise,
        validate=_validate_quantum_noise, supports_solved_physics=True,
        feedback_alternative='the optical and mechanical modes and the quantum noise are only tabulated, not fed back',
        time_counts=_time_counts, solver_protocols=(ModeSolver, EigenfrequencySolver)))
