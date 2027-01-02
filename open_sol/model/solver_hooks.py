"""Solver hooks the studies call, as runtime-checkable Protocols; StudyType.solver_protocols names those a solver of a
physics listing the study satisfies (one of them), checked by the builder right after create (check_study_hooks)."""
from typing import Protocol, runtime_checkable


@runtime_checkable
class HarmonicSolver(Protocol):
    """frequency_domain (optimization: with AdjointSolver): one driven solve at omega [rad/s]."""
    def solve_harmonic(self, omega): ...


@runtime_checkable
class ReducedWavelengthSolver(Protocol):
    """Optional on a HarmonicSolver (frequency_domain sweep_method 'reduced'): start_reduced_wavelengths(tolerance,
    max_basis) before the wavelength loop, then each solve_harmonic tries the residual-checked reduced basis
    (solvers.reduced_basis) before an exact solve; finish_reduced_wavelengths() -> its JSON-able record, after the loop
    (also after a failure or cancel)."""
    def start_reduced_wavelengths(self, tolerance, max_basis): ...
    def finish_reduced_wavelengths(self): ...


@runtime_checkable
class PulsedHarmonicSolver(Protocol):
    """frequency_domain beside time stepping (em_fdtd_*): DFT of the pulse at the study frequencies, one shown."""
    def attach_harmonic(self, frequencies): ...
    def select_harmonic_frequency(self, index): ...


@runtime_checkable
class HarmonicFrequencyPlanner(Protocol):
    """Optional on a HarmonicSolver: plan_harmonic_frequencies(omegas) before the wavelength loop, () after."""
    def plan_harmonic_frequencies(self, omegas): ...


@runtime_checkable
class ModeSolver(Protocol):
    """mode_analysis, thermal_noise, optomechanics, quantum_noise: solve_modes() -> mode count, then mode k selected or
    labelled."""
    mode_index: int
    def solve_modes(self): ...
    def select_mode(self, number): ...
    def n_eff_text(self, number): ...


@runtime_checkable
class EigenfrequencySolver(Protocol):
    """eigenfrequency, optomechanics, quantum_noise: solve_eigenfrequencies(n) -> EigenSolve, then resonance k
    selected. Every entry of its `resonances` states a q_factor: inf without a loss, None where the solve knows no Q
    (undamped modes, eigenvalues of a PDE)."""
    def solve_eigenfrequencies(self, n_resonances): ...
    def select_resonance(self, number): ...


@runtime_checkable
class AbsorptionReporter(Protocol):
    """Optional on an EigenfrequencySolver: the names of the materials of the model without any absorption."""
    unabsorbing_materials: tuple


@runtime_checkable
class ModeShapeSolver(Protocol):
    """Optional on an EigenfrequencySolver: mode_shape(resonance) -> (points (n, d) [m], values (n, c), weights
    (n,) >= 0) of a resonance of its last eigen solve; the weights (diagonal of the mass) make different modes
    nearly orthogonal (model.resonance_window recognises a mode by it)."""
    def mode_shape(self, resonance): ...


@runtime_checkable
class ResonanceWindowSolver(ModeShapeSolver, Protocol):
    """frequency_response on the grids of PhysicsType.resonance_window_grids: solve_window_resonances(n) -> (EigenSolve,
    [mode_shape of each], [Q of each, inf: no loss]) about the static state of the drive, before
    reset_frequency_response, nothing of it kept; response_shape() -> the complex (n, c)
    values, as of mode_shape, of the shown driven response."""
    def solve_window_resonances(self, n_resonances): ...
    def response_shape(self): ...


@runtime_checkable
class EigenProgressSolver(Protocol):
    """Optional on an EigenfrequencySolver whose solve can take minutes: progress(fraction, text) is called during
    solve_eigenfrequencies and raises to cancel it; None: nobody listens."""
    def report_eigen_progress(self, progress): ...


@runtime_checkable
class BandEigenSolver(Protocol):
    """Optional on an EigenfrequencySolver (search 'band'): every resonance in [f_lo, f_hi] [Hz]; sets eigen_solve
    (frequency order) like the single solve."""
    def solve_eigenfrequencies_band(self, f_lo, f_hi, n_per_slice, max_resonances): ...


@runtime_checkable
class MultiShiftEigenSolver(BandEigenSolver, Protocol):
    """A BandEigenSolver that also serves search 'targets': the union of the n nearest each target [Hz], frequency
    order."""
    def solve_eigenfrequencies_targets(self, n_resonances, target_frequencies): ...


@runtime_checkable
class BucklingSolver(Protocol):
    """linear_buckling: solve_buckling(n) -> a BucklingSolve (physics/mechanics/buckling.py: the n smallest positive
    load factors lambda of (K + lambda K_sigma) phi = 0 about the static state of every load, which it solves and
    shows first), then mode k selected (its shape shown)."""
    def solve_buckling(self, n_modes): ...
    def select_buckling_mode(self, number): ...


@runtime_checkable
class PullInSolver(Protocol):
    """electrostatic_pull_in: solve_pull_in(options) (the study's param dict) -> a curve with labels() (one text per
    equilibrium), summary(), warnings and moved (names of the physics it solves along); then equilibrium k selected
    (None: the pull-in point, or the last one), here and in those physics -> its number. Solids without an
    electrostatic_transducer feature and membranes without an electrode raise."""
    def solve_pull_in(self, options): ...
    def select_pull_in_point(self, number): ...


@runtime_checkable
class LoadPathSolver(Protocol):
    """load_path: solve_load_path(options, progress) (the study's param dict; progress(points kept, label) after every
    point, which may raise to cancel) -> a path with labels() (one text per point), summary() and warnings, about the
    static state of the constant loads, which it solves first; then point k selected."""
    def solve_load_path(self, options, progress=None): ...
    def select_path_point(self, number): ...


@runtime_checkable
class SteadyStatesSolver(Protocol):
    """nonlinear_vibration: solve_steady_states(options, progress) (the study's param dict; progress(fraction, label) may
    raise to cancel) -> the states with labels() (one text per row), summary(), notes, warnings and pick(which) -> row
    numbers (which: the study's snapshots choice); then the state of row k (1-based) selected."""
    def solve_steady_states(self, options, progress=None): ...
    def select_steady_state(self, number): ...


@runtime_checkable
class PeriodicSteadyStateSolver(Protocol):
    """periodic_steady_state: solve_periodic_steady_state(options) -> an outcome with .labels (one text per stored
    sample of the period) and .summary (log line), from rest (the study's param dict: period, highest_order,
    harmonics, time_points, n_samples, newton_tolerance, newton_max_iterations; irreversible material states, e.g.
    demagnetised magnets, stay those of earlier solves); then sample k (1-based) selected."""
    def solve_periodic_steady_state(self, options): ...
    def select_periodic_sample(self, number): ...


@runtime_checkable
class FrequencyResponseSolver(Protocol):
    """frequency_response: reset once, then one driven solve per frequency [Hz]."""
    def reset_frequency_response(self): ...
    def solve_frequency_response(self, frequency): ...


@runtime_checkable
class ReducedSweepSolver(Protocol):
    """Optional on a FrequencyResponseSolver: after reset_frequency_response, plan_frequency_response(frequencies [Hz],
    options) -> info dict ('adaptive' / 'modal'; 'direct' -> None, only options['fields'] stored); solve_frequency_response
    publishes fields only as options['fields'] asks ('all' | 'last'); publish_frequency_response() shows the last solved
    frequency's fields when they were skipped (the study calls it after every sweep)."""
    def plan_frequency_response(self, frequencies, options): ...
    def publish_frequency_response(self): ...


@runtime_checkable
class PhysicsDriveSolver(Protocol):
    """Optional on a FrequencyResponseSolver: physics_drives (list; empty = none) are loads built from other physics'
    solved fields (brillouin_scattering); with any, the study calls bind_physics_drives(physics_by_name, progress) ->
    [(log level, text)] after the background stage and the static states, before reset_frequency_response
    (progress(done, total) per bound column set; it may raise Cancelled)."""
    physics_drives: list
    def bind_physics_drives(self, physics_by_name, progress=None): ...


@runtime_checkable
class DriveOpticsSolver(Protocol):
    """An optical physics a physics drive reads in bind_physics_drives (em_fdfd_ez / _hz, em_fdfd_bor for
    brillouin_scattering): drive_sources() -> {name: enabled focused beam}, solve_moved_beam(source, offset) -> one
    solve with that beam moved on the kept factor, drive_fields(solution) -> its host DriveFields (em
    focused_beam.DriveFields), and its domain."""
    domain: object
    def drive_sources(self): ...
    def solve_moved_beam(self, source, offset): ...
    def drive_fields(self, solution): ...


@runtime_checkable
class PrestressSolver(Protocol):
    """Optional on an eigenfrequency / frequency_response / optomechanics / quantum_noise solver (stress stiffening or
    geometric nonlinearity): while prestressed, the study calls solve_static_state(with_loads) -> log text after its
    background stage, before its own solves: the static state (with_loads: every load, else the initial stress alone)
    whose K_sigma joins every pencil."""
    prestressed: bool
    def solve_static_state(self, with_loads): ...


@runtime_checkable
class FinishedRunReporter(Protocol):
    """Optional on any solver: after the run (derived values computed) the study logs every text of
    finished_run_warnings() as a warning: what can only be judged on the finished solution. It changes no state."""
    def finished_run_warnings(self): ...


@runtime_checkable
class ModalNonlinearitySolver(Protocol):
    """Optional on an EigenfrequencySolver (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra: feature
    duffing_coefficients): duffing_features (list; empty = none); with any, the eigenfrequency study calls
    solve_duffing_coefficients(progress) -> [(log level, text)] after the resonance snapshots (progress(done, total)
    per static solve; it may raise Cancelled). The hook leaves the shown resonance, the modes and the static state as
    they were, since snapshots and results read them afterwards."""
    duffing_features: list
    def solve_duffing_coefficients(self, progress=None): ...


@runtime_checkable
class DispersionSweepSolver(Protocol):
    """Optional on an EigenfrequencySolver that solves a periodic cell along a path of wave vectors by itself
    (em_fdfd_ez / _hz, em_fdfd_3d on tensor meshes: feature bloch_bands): dispersion_sweeps (list; empty = none); with
    any, the eigenfrequency study calls solve_dispersion_sweeps(progress) -> [(log level, text)] after the resonance
    snapshots (progress(done, total) in full eigen solves, total a guess, done / total never decreasing; called between
    the steps, it may raise Cancelled). The hook leaves the shown resonance, the modes and the solution as they were."""
    dispersion_sweeps: list
    def solve_dispersion_sweeps(self, progress=None): ...


@runtime_checkable
class NonlinearSolver(Protocol):
    """nonlinear_frequency_domain: the cascaded solve of every channel, then channels selected by name. power_sweep:
    None, or the sweep whose points one solve_nonlinear runs (nlfd continuation.PowerSweep), after_point(point) each."""
    channels: list
    power_sweep: object
    def solve_nonlinear(self, before_channel=None, after_sweep=None, after_point=None): ...
    def select_channel(self, name): ...
    def channel_index(self, name): ...
    def mixing_lines(self): ...


@runtime_checkable
class ThermalNoiseSolver(Protocol):
    """thermal_noise (heat): the noise spectra at the study frequencies [Hz] from the mode physics' modes."""
    def solve_thermal_noise(self, physics_by_name, frequencies, progress=None): ...


@runtime_checkable
class AdjointSolver(Protocol):
    """optimization: design regions and dJ/d eps of the solved state (one transposed solve)."""
    design_regions: list
    def eps_sensitivity(self): ...


@runtime_checkable
class HarmonicAdjointSolver(HarmonicSolver, AdjointSolver, Protocol):
    """optimization on a solver solved at its wavelength setting (em_fdfd_ez / _hz, em_eme)."""


@runtime_checkable
class DesignAdjointSolver(AdjointSolver, Protocol):
    """optimization on a solver solving its own frequencies (em_fdfd_nonlinear, em_fdfd_3d, em_fdtd_3d) or a
    steady state (diffusion physics, linear static solids)."""
    def solve_design(self): ...


@runtime_checkable
class PulsedDesignSolver(DesignAdjointSolver, Protocol):
    """optimization on a solver whose solve_design time-steps pulses (em_fdtd_3d): the study hands over its pulse
    settings and checkpoint(text), called between chunks of steps (raises to cancel inside a solve; None: none). It
    follows its own design regions only: no other physics may write its material arrays."""
    def configure_design_pulses(self, auto_shutoff, max_duration, checkpoint=None): ...


@runtime_checkable
class DesignFollowingSolver(HarmonicAdjointSolver, Protocol):
    """optimization on a solver that takes dJ/d eps on the cells of the design regions only (em_eme_3d): the study tells
    it the regions other physics write on its mesh (the same device at another wavelength)."""
    def follow_design(self, regions): ...


@runtime_checkable
class OptomechanicalSolver(Protocol):
    """optomechanics, quantum_noise (solid_mechanics, superfluid films): the optomechanical_coupling features and the
    backward-scattering k_z. A coupling whose typed_light is not None reads that (typed or from a
    file) in place of an optical physics (study_optomechanics.coupled_light)."""
    optomechanical_couplings: list
    def set_axial_wavenumber(self, wavenumber): ...


@runtime_checkable
class OpticalLoadSolver(Protocol):
    """Optional on an OptomechanicalSolver whose static state the solved light may change (superfluid films:
    optical_deformation): apply_optical_loads(physics_by_name) -> [(log level, text)], called after the optical solves and
    before its own eigen-solve; without such a feature it does nothing and returns []."""
    def apply_optical_loads(self, physics_by_name): ...


@runtime_checkable
class JointModeSolver(Protocol):
    """Optional on an EigenfrequencySolver that can take the modes of another physics as unknowns of its own (superfluid films:
    coupling solid_superfluid_motion, CouplingType.joint_modes): join_modes(physics_by_name) -> [(log level, text)], called by
    the eigenfrequency, optomechanics and quantum_noise studies after that physics' eigen solve (and its coupling tables) and
    before its own; without such a coupling it does nothing and returns []. A frequency_response study does not call it:
    there the film finds the solid by itself (superfluid.driven_wall)."""
    def join_modes(self, physics_by_name): ...


@runtime_checkable
class QuantumFeatureSolver(Protocol):
    """quantum_noise (optional, any physics carrying quantum features): quantum_features is the list of
    model.definition_quantum.QuantumFeatureRecord its feature applies attached (apply order; empty = none); the study
    or the solver fills each record's result."""
    quantum_features: list


@runtime_checkable
class LossBudgetSolver(Protocol):
    """Optional on an EigenfrequencySolver / ModeSolver (loss_budget, cavity_drive; em_fdfd_ez / _hz on tensor meshes,
    em_fdfd_bor on tensor and triangle meshes, em_modes rings): loss_budget(number) -> the decay-rate budget dict of
    resonance (mode) `number` (1-based) of its last eigen / mode solve: rates in rad/s (energy decay, kappa =
    2 Im omega), keys of the integration design A1.4; ValueError before a solve or for a number it did not find."""
    def loss_budget(self, number): ...


@runtime_checkable
class ModeCouplingSolver(Protocol):
    """Optional on an EigenfrequencySolver (nonlinear_mode_coupling; em_fdfd_ez / _hz on tensor meshes):
    evaluate_mode_couplings(physics_by_name) after every optical eigen-solve of the study (the partner physics read
    from physics_by_name) fills its coupling tables; returns None."""
    def evaluate_mode_couplings(self, physics_by_name): ...


@runtime_checkable
class MechanicalBathSolver(Protocol):
    """Optional on the EigenfrequencySolver of a solid or a superfluid film (mechanical_bath): mode_weights(number,
    weighting) -> (points (n, d) float64 [m], weights (n,) float64 >= 0 integrated over their cell / quadrature area) of
    vibration mode `number` ('dissipation' | 'strain' | 'kinetic' energy density) for the mode-weighted bath temperature;
    resonance_quality(number) -> Q of the damped pencil (inf when undamped). ValueError before an eigen solve."""
    def mode_weights(self, number, weighting): ...
    def resonance_quality(self, number): ...


@runtime_checkable
class WarmStartSolver(Protocol):
    """Optional (study warm_start): host fields of the solve, written into the next sweep value's build (only on an
    unchanged mesh; never device arrays: they would outlive their session, which release_session reports as a leak).
    A class attribute warm_start_extrapolate = True gets float array fields extrapolated linearly in the swept value
    over the last two states (factor clamped to [-1, 1])."""
    def warm_start_fields(self): ...
    def seed_warm_start(self, fields): ...


@runtime_checkable
class ContinuedSweepSolver(Protocol):
    """Optional (SweepSpec.continue_previous, PhysicsType.continues_sweep): continued_state() -> host copies of the
    converged static state with its material history and the loads it balances; continue_from(state, parameter, start,
    end) on the next value's build (same mesh): every stationary solve starts from that state and ramps the inputs from
    those of the value `start` of the swept parameter to those of `end`, never from rest and never extrapolated.
    ValueError for what cannot carry over (another material, support or contact)."""
    def continued_state(self): ...
    def continue_from(self, carried, parameter, start, end): ...


@runtime_checkable
class SolutionStateSolver(Protocol):
    """Optional (snapshot solutions, GUI runs): solution_state(materials) -> dict of host copies of everything its
    renderer reads that a study changes (materials: also the material arrays couplings write); restore_solution(state)
    writes one back in place, after which every output field renders from it (cached derived fields invalidated)."""
    def solution_state(self, materials=False): ...
    def restore_solution(self, state): ...


@runtime_checkable
class RerunSolver(Protocol):
    """Optional (SweepSpec.reuse_build): reset_records() before each rerun of the reused build drops the run records
    (probe series) and what depends on a changed input (static-state products): the next run gives the results of a new
    build; a model with a physics lacking it is rebuilt per sweep value."""
    def reset_records(self): ...


@runtime_checkable
class SettlingSolver(Protocol):
    """Optional (coupling loops of a steady solve): a physics whose own nonlinear steady solve may fail to settle. While
    solved_again is True a loop solves it again with newer fields, so a solve that did not settle is kept instead of
    raised; check_settled() raises the RuntimeError of the last one. The loop sets solved_again and calls it."""
    solved_again: bool
    def check_settled(self): ...


@runtime_checkable
class SourceReadingSolver(Protocol):
    """Optional (stationary and time-dependent solves): a physics that reads the solved state of other physics lazily,
    outside the couplings (charged_particle_tracing). read_sources() brings it up to date with their latest solves,
    without work when it is; called after the last sweep / step of every physics and before the study's last look at
    runtime_warnings, since the physics may have stepped before its sources (their order is free)."""
    def read_sources(self): ...


@runtime_checkable
class ErrorIndicatorSolver(Protocol):
    """Optional (StudySpec.adaptation): the solver's own refinement indicator, eta^2 parts (n_axes, *window) on a
    tensor mesh (2 axes; 3 in 3D), (n_elements,) on triangles and tetrahedra (the only source there: no interpolation
    fallback). It wins over
    PhysicsType.indicator_fields and raises where it does not apply (study_adaptation warns and skips the physics, no
    fallback)."""
    def error_indicator(self): ...


@runtime_checkable
class ConservationSolver(Protocol):
    """Optional (every run, model.conservation): conservation_records() -> list of {check (a conservation.CHECKS
    name), residual (relative, >= 0), terms {name: number}, label, note} or {check, skipped: reason} of the solver's
    own balances (worst over its solves since the build); read once after the study, cheap (no solve)."""
    def conservation_records(self): ...


@runtime_checkable
class ScatteringSolver(Protocol):
    """Optional (StudySpec.adaptation delta_s): scattering_results() -> the S matrices of the last study, one record per
    solved frequency with .frequency [Hz], .labels and .s (n, n) complex (em3d fem_driven_terms3d.ScatteringResult3D);
    [] without port excitations."""
    def scattering_results(self): ...


@runtime_checkable
class LorentzForceSolver(Protocol):
    """3D magnetic solvers (coupling magnetic_solid_lorentz_force_3d): lorentz_force_density() -> (f_x, f_y, f_z)
    [N/m^3] of the latest solve on the solver's backend (float32): full-grid (nx, ny, nz) cell values on a tensor
    mesh, (n_elements,) element means on a tetrahedron mesh (0 outside the window and where no current flows); J x B
    of the total current density (magnetic_fields_ac_3d: the time average Re(J B*) / 2)."""
    def lorentz_force_density(self): ...


@runtime_checkable
class MagneticStressSolver(Protocol):
    """Magnetic solvers whose `fields` hold no per-item B / H components, or whose H is not B / (mu0 mu_dc) (couplings
    magnetic_solid_maxwell_force / _3d, the magnetostriction couplings: physics/magnetic/magnetoelastic.py; the hook
    wins over `fields`): magnetic_stress_fields() -> (B, H), each a tuple of per-item arrays of the field shape
    ((n_elements,) element means, or the full grid on a tensor mesh) on the solver's backend, of the latest solve /
    step: 2 components (2D: in-plane x, y; axisymmetric r, z) or 3 (3D). H is the solver's constitutive H of that state
    (saturation, hysteresis, remanence, an effective or small-signal reluctivity). Real instantaneous values, or complex
    peak phasors (exp(+j omega t)) of a time-harmonic solver (time averages taken by the reader)."""
    def magnetic_stress_fields(self): ...


@runtime_checkable
class SteadyStateStopSolver(Protocol):
    """Optional on a time-stepping solver (time_dependent study): steady_state_stop() -> None (no stop rule), False
    (rule set, not reached) or True (its periodic steady state is reached: the study may end). The study asks
    after every tick (host only, no device read) and ends after the first one at which at least one physics has a rule
    and every physics with a rule returns True (status 'completed', a log line names the time)."""
    def steady_state_stop(self): ...


@runtime_checkable
class BiasedSolver(Protocol):
    """Optional on a stationary-study solver (magnetic_fields_ac / _ac_3d with ac_nonlinearity 'small_signal'):
    bias_physics names the physics whose solved state it linearises about (None or '': none). With one, the stationary
    study solves that physics and every physics feeding it first, then calls bind_bias(physics_by_name) -> [(log level,
    text)], then solves the remaining physics with the first group held as inputs (model.study._run_stationary)."""
    bias_physics: object
    def bind_bias(self, physics_by_name): ...


@runtime_checkable
class MagneticBiasSource(Protocol):
    """A static magnetic solver a BiasedSolver reads in bind_bias (magnetostatics on triangles, magnetostatics_3d on
    tetrahedra): bias_reluctivity() -> (elements (k,) int64, flux (k, d) float64 element B [T], pairs float64 (k, 3)
    in 2D (xx, yy, xy) / (k, 6) in 3D (xx, yy, zz, xy, xz, yz) differential reluctivity dH/dB [m/H]) of its window
    elements on a saturating curve at the latest solve; bias_revision() -> int, changed by every solve; its domain."""
    domain: object
    def bias_reluctivity(self): ...
    def bias_revision(self): ...


@runtime_checkable
class ScalarFeature(Protocol):
    """A feature runtime object (FeatureType.apply's return) that reports scalar outputs of its physics itself (the
    force_calculation totals, model.definition_force): Session merges feature_scalars(solver) -> {name: float} into
    solver.scalars() when it reads the physics' scalars ({} before a solve; names declared by the type's
    scalar_outputs like the solver's own)."""
    def feature_scalars(self, solver): ...


def hook_names(protocol):
    """Member names of a hook Protocol (methods and annotated attributes, its Protocol bases included)."""
    names = []
    for klass in reversed(protocol.__mro__):
        if klass is Protocol or not vars(klass).get('_is_protocol', False):
            continue
        for name in (*vars(klass).get('__annotations__', {}), *vars(klass)):
            if not name.startswith('_') and name not in names:
                names.append(name)
    return tuple(names)


def check_study_hooks(physics_name, solver, study_type):
    """TypeError naming the missing hooks when `solver` satisfies none of study_type.solver_protocols."""
    protocols = study_type.solver_protocols
    if not protocols or any(isinstance(solver, protocol) for protocol in protocols):
        return
    missing = '; or '.join(f"{', '.join(name for name in hook_names(protocol) if not hasattr(solver, name))} "
                           f'({protocol.__name__})' for protocol in protocols)
    raise TypeError(f"physics '{physics_name}' lists the {study_type.name} study, but its solver "
                    f'{type(solver).__name__} has no {missing}')


@runtime_checkable
class ResonanceTunedSolver(Protocol):
    """A driven harmonic solver whose laser may follow the design (optimization retune 'resonance'; em_fdfd_ez / _hz /
    _nonlinear): retune_window(half_range [m], omega) -> the omega window about its wavelength setting, or omega;
    solve_at_resonance(window, previous) solves at a peak of its J in it (previous: that of the design before, followed;
    None: the highest) and returns it: omega, wavelength, linewidth [rad/s], jumped_from (None when followed) and the
    log texts warning() ('' at a verified peak) and choice() (the peaks seen, '' when followed)."""
    def retune_window(self, half_range, omega=None): ...
    def solve_at_resonance(self, window, previous=None): ...


@runtime_checkable
class ArtificialLossSolver(Protocol):
    """A harmonic solver that can carry a uniform artificial loss tangent (optimization q_limit)."""
    def set_loss_tangent(self, value): ...
