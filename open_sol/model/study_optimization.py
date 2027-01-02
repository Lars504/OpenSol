"""The 'optimization' StudyType (C7): density topology optimisation of the design_region features of the em_fdfd_* /
em_eme / em_eme_3d / em_fdfd_nonlinear / em_fdfd_3d (tetrahedra) / em_fdtd_3d (pulses) and the steady diffusion physics
(heat, electric_currents, electrostatics: core.fv_adjoint) and the linear static solids on triangles and tetrahedra
(solid_mechanics, solid_mechanics_3d: physics.mechanics.solid_design), and shape optimisation of the shape_region
features (outline parameters: core.shape_map) of em_fdfd_ez / em_fdfd_hz / em_fdtd_3d / em_eme_3d, maximising J = the
sum of their adjoint_objective terms by scipy L-BFGS-B on the adjoint gradient, or under a volume limit by MMA
(volume_limit); with a minimum width / gap a constrained phase (core.mma, core.length_scale) follows, then the check and
clean-up of the finished design."""
import hashlib
import math
import time

import numpy as np

from ..core import run_times
from ..core.design_density import (DESIGN_FEATURE_TYPES, OBJECTIVE_FEATURE_TYPES, POLING_FEATURE,
                                   POLING_LENGTHS_TEXT)
from ..core.iteration_log import IterationStream, record as iteration_record
from ..core.length_scale import LengthScaleConstraint
from ..core.mirror import unfold_faces
from .schema import OPTIMIZATION_STUDY, Issue, Param, StudyType, feature_path
from .shape_starts import ShapeStarts
from .solver_hooks import (AdjointSolver, ArtificialLossSolver, DesignAdjointSolver, DesignFollowingSolver,
                           HarmonicAdjointSolver, PulsedDesignSolver, ResonanceTunedSolver)
from .study import (LIVE_UPDATE_PARAM, Cancelled, LogEvent, _count_progress, _LiveFeed, _log_solve_summaries,
                    _scipy_issues, _SnapshotRecorder, _SolverWarnings, _StageProgress, run_clock)
from .study_nonlinear import tell_depletion
from .volume_limit import VOLUME_FEASIBLE, VolumeLimit, constrained_ascent, volume_issues

STUDY_NAME = OPTIMIZATION_STUDY
_DESIGN_FEATURE = 'design_region'          # = physics.em.definition_design feature type (em_eme, nlfd, diffusion too)
_SHAPE_FEATURE = 'shape_region'            # = model.definition_shape (em_fdfd_ez / _hz, em_fdtd_3d, em_eme_3d)
_DENSITY_FEATURES = (_DESIGN_FEATURE, POLING_FEATURE)   # with a filter and a projection (poling: em_fdfd_nonlinear)
_PHYSICS_TEXT = ('em_fdfd_ez / em_fdfd_hz / em_fdfd_nonlinear / em_eme / em_eme_3d / em_fdfd_3d (tetrahedra) / '
                 'em_fdtd_3d / heat / electric_currents / electrostatics / solid_mechanics (triangles) / '
                 'solid_mechanics_3d (tetrahedra)')

_EVALUATIONS_PER_ITERATION = 5             # L-BFGS-B maxfun = this x max_iterations (line-search trials included)
_OBJECTIVE_FLOOR = 1e-30                   # |J| (W/m, em_eme 1) of the initial design below it leaves J unscaled
# robust optimization: each evaluation solves the design at projection_eta + shift (eroded), - shift (dilated) and the
# nominal eta, in that order (the solvers end on the nominal design, which snapshots and results show)
ROBUST_CHOICES = ('none', 'mean', 'worst')
_ROBUST_SHIFT_SIGNS = {'none': (0.0,), 'mean': (1.0, -1.0, 0.0), 'worst': (1.0, -1.0, 0.0)}
_SCENARIO_NAMES = {1.0: 'eroded', -1.0: 'dilated', 0.0: 'nominal'}
# retune: every scenario solved at the wavelength of its own peak (physics.em.resonance_tuning)
RETUNE_CHOICES = ('none', 'resonance')
OBJECTIVE_SCALES = ('linear', 'log')
_AT_RANGE_END = 0.1           # linewidths from an end of retune_range within which a finished peak is reported
_RETUNED_PHYSICS = ('em_fdfd_ez', 'em_fdfd_hz', 'em_fdfd_nonlinear')   # ResonanceTunedSolver, ArtificialLossSolver
# minimum width / gap phase: MMA after the last L-BFGS-B stage (which takes bounds only), at the final beta
_LENGTH_MOVE = 0.1            # largest density change per iteration (sharp projection: small steps)
_LENGTH_FEASIBLE = 0.05       # constraint value counted as satisfied (g <= 0 wanted; 1 = one more tolerated ridge)
_LENGTH_CELLS_ADVISED = 3     # cells per requested length below which the one-cell check resolution is warned about
_SHAPE_LENGTHS_TEXT = ('minimum_width / minimum_gap do not apply to a shape_region: its bounds set the narrowest '
                       'width and gap, and the clean-up would replace the polygon by cells. Set both to 0 and bound '
                       'the parameters')


def _objective_unit_text(solvers):
    """' <unit>' of J when every physics declares one objective_unit ('W/m' FDFD, 'K' heat, 'V' potentials; '' for
    '1', em_eme power fractions), ' (mixed units)' when they differ ('' of one physics: its own do)."""
    units = {getattr(solver, 'objective_unit', 'W/m') for solver in solvers.values()}
    if len(units) > 1 or '' in units:
        return ' (mixed units)'
    unit = units.pop()
    return '' if unit == '1' else f' {unit}'


def robust_combination(robust, objectives, gradients, sharpness=0.0):
    """(J, dJ/d densities) of scenario objectives J_s and gradients: 'none' the one value, 'mean' their mean, 'worst'
    the Kreisselmeier-Steinhauser soft minimum m - log(mean exp(-p (J_s - m))) / p (m = min J_s, p = sharpness > 0 in
    1 / J units), whose gradient weights each scenario by exp(-p (J_s - m)) (-> the worst one as p grows)."""
    if robust == 'none':
        if len(objectives) != 1:
            raise ValueError(f"robust 'none' takes one scenario, got {len(objectives)}")
        return float(objectives[0]), gradients[0]
    values = np.asarray(objectives, dtype=np.float64)
    if robust == 'mean':
        return float(values.mean()), np.mean(np.asarray(gradients), axis=0)
    if robust != 'worst':
        raise ValueError(f"robust must be one of {', '.join(ROBUST_CHOICES)}, got {robust!r}")
    if not sharpness > 0.0:
        raise ValueError(f"robust 'worst' needs a sharpness > 0, got {sharpness!r}")
    lowest = float(values.min())
    weights = np.exp(-sharpness * (values - lowest))   # in (0, 1]: the worst scenario weighs 1
    objective = lowest - math.log(float(weights.mean())) / sharpness
    weights /= weights.sum()
    return objective, np.tensordot(weights, np.asarray(gradients), axes=1)


def _design_key(densities) -> bytes:
    return hashlib.blake2b(np.asarray(densities, dtype=np.float64).tobytes(), digest_size=16).digest()


class _DesignProblem:
    """J and dJ/d densities of every design region: writes the densities, solves every physics at its wavelength
    setting and chains dJ/d eps of every physics reading a region's arrays back to that region's densities."""

    def __init__(self, session, solvers, max_iterations, recorder, live, emit, control, service, robust='none',
                 eta_shift=0.0, robust_sharpness=20.0, edge_shift=0.0, method='L-BFGS-B', retune_range=0.0,
                 objective_scale='linear', n_starts=1):
        self.runner = session.runner
        self.solvers = solvers
        # each FDFD physics' wavelength setting; a DesignAdjointSolver (em_fdfd_nonlinear) solves its own channels
        self.omegas = {name: solver.omega for name, solver in solvers.items()
                       if not isinstance(solver, DesignAdjointSolver)}
        self.regions = [region for solver in solvers.values() for region in solver.design_regions]
        # MaterialGrid of each physics' mesh: a physics' dJ/d eps reaches only the regions written on its own mesh
        self.mesh_materials = {name: session.domain_of(name).materials for name in solvers}
        self.region_materials = [self.mesh_materials[name] for name, solver in solvers.items()
                                 for _ in solver.design_regions]
        for index, region in enumerate(self.regions):   # same-physics overlaps are refused when the region is added
            for other in self.regions[index + 1:]:
                if region.overlaps(other):
                    raise ValueError('two design regions of different physics write the same permittivity array on a '
                                     'common cell; give them disjoint domains')
        for name, solver in solvers.items():
            if isinstance(solver, PulsedDesignSolver) and any(
                    materials is self.mesh_materials[name] and region not in solver.design_regions
                    for region, materials in zip(self.regions, self.region_materials)):
                raise ValueError(f"physics '{name}' steps pulses and follows the design cells of its own regions only: "
                                 'another physics with a design_region on its mesh cannot be optimised with it')
            if isinstance(solver, DesignFollowingSolver):
                solver.follow_design([
                    region for region, materials in zip(self.regions, self.region_materials)
                    if materials is self.mesh_materials[name] and region not in solver.design_regions])
        self.offsets = np.concatenate(([0], np.cumsum([region.n_variables for region in self.regions]))).astype(int)
        self.written_arrays = tuple(sorted({name for region in self.regions for name in region.array_names}))
        self.max_iterations = max_iterations
        if robust not in ROBUST_CHOICES:
            raise ValueError(f"robust must be one of {', '.join(ROBUST_CHOICES)}, got {robust!r}")
        self.robust = robust
        self.eta_shift, self.edge_shift = float(eta_shift), float(edge_shift)
        self.robust_sharpness = float(robust_sharpness)
        self.nominal_etas = [region.map.projection_eta for region in self.regions]
        self.shift_signs = _ROBUST_SHIFT_SIGNS[robust]
        if robust != 'none':
            for region, eta in zip(self.regions, self.nominal_etas):
                if region.has_outline:
                    if not self.edge_shift > 0.0:
                        raise ValueError(f'robust {robust!r} needs robust_edge_shift > 0 for a shape_region, got '
                                         f'{edge_shift!r}')
                    region.map.outline.check_bounds((-self.edge_shift, self.edge_shift))
                    continue
                if not self.eta_shift > 0.0:
                    raise ValueError(f'robust {robust!r} needs robust_eta_shift > 0, got {eta_shift!r}')
                if region.map.projection_beta == 0.0:
                    raise ValueError(f'robust {robust!r} needs projection_beta > 0 on every design region: without '
                                     'a projection the eroded and dilated designs equal the nominal one')
                if not (eta - self.eta_shift >= 0.0 and eta + self.eta_shift <= 1.0):
                    raise ValueError(f'robust_eta_shift {self.eta_shift:g} moves projection_eta {eta:g} out of '
                                     '[0, 1]: lower the shift or move projection_eta toward 0.5')
        self.robust_normaliser = None   # KS soft-min scale: max |J| over the scenarios of the first evaluation
        self.scenario_objectives = {}   # {scenario name: J} of the last evaluation
        self.log_scale = objective_scale == 'log'   # evaluate() then gives ln J (robust: combines the ln J_s)
        self.log_start = 0.0                        # ln J of the initial design (L-BFGS-B sees ln(J / J0))
        self.windows, self.peaks = {}, {}           # {physics: omega window}, {(scenario name, physics): peak}
        self.design_peaks = {}        # {hash of the densities: the peaks found for them}
        self.accepted = None          # (densities, peaks) of the last iterate: line-search trials start from it
        self.tuning_notes = set()     # (scenario name, physics, subject) said once
        if retune_range > 0.0:
            for name, solver in solvers.items():
                if not isinstance(solver, ResonanceTunedSolver):
                    raise ValueError(f"retune 'resonance' needs {' / '.join(_RETUNED_PHYSICS)} physics; '{name}' "
                                     'cannot follow a resonance')
                self.windows[name] = solver.retune_window(retune_range)
        self.recorder, self.live, self.emit = recorder, live, emit
        self.control, self.service = control, service
        self.solver_warnings = _SolverWarnings(solvers, emit)
        self.unit_text = _objective_unit_text(solvers)   # ' W/m' or '' after J in labels and log lines
        self.scale = 1.0              # 1 / |J| of the initial design (L-BFGS-B sees an O(1) objective)
        self.iteration = 0            # accepted L-BFGS-B iterations (of the present start)
        self.n_starts, self.start = n_starts, 0    # shape_starts.ShapeStarts; start: index of the present one
        self.solved_start = 0         # the start of `last`
        self.earlier_iterations = 0   # of the starts before
        self.n_evaluations = 0
        self.last = None              # (densities, J, dJ/d densities) of the state the solvers hold
        self.snapshot_current = False   # the last snapshot shows the state the solvers hold
        self.wall_start = run_clock()
        self.iteration_stream = IterationStream(
            'study/optimization', ', '.join(solvers), 'improving the design (the material in the design regions)',
            f'{method} on the adjoint gradient', f'objective J{self.unit_text}, higher is better', log_y=False,
            solve_label='optimization')

    @property
    def n_cells(self):
        """Design variables of every region (densities: one per design cell, one per column of an extruded region; the
        parameters of a shape region)."""
        return int(self.offsets[-1])

    @property
    def total_iterations(self):
        return self.earlier_iterations + self.iteration

    def begin_start(self, index) -> list:
        """Forget what the start before set (iterations, objective scale, peak followed, histories): this one runs as
        it would alone. Returns per region its (history, position_history or None), which the run fills."""
        if index:
            self.start = index
            self.earlier_iterations, self.iteration = self.total_iterations, 0
            self.scale, self.log_start = 1.0, 0.0
            self.peaks, self.accepted = {}, None
            for region in self.regions:
                region.history = []
                if region.has_outline:
                    region.position_history = []
        return [(region.history, region.position_history if region.has_outline else None) for region in self.regions]

    @property
    def start_text(self) -> str:
        """'' or 'start 2, ' before the iteration in labels and log lines."""
        return f'start {self.start + 1}, ' if self.n_starts > 1 else ''

    def region_slices(self):
        """[(region, slice of its densities)]."""
        return [(region, slice(int(start), int(stop)))
                for region, start, stop in zip(self.regions, self.offsets[:-1], self.offsets[1:])]

    def initial_densities(self):
        """Concatenated densities of every region (the initial_density designs at the start)."""
        return np.concatenate([region.density for region in self.regions])

    def evaluate(self, densities):
        """(J [W/m, em_eme 1], dJ/d densities) at `densities` (no solve when the solvers already hold that state)."""
        if self.last is not None and np.array_equal(self.last[0], densities):
            return self.last[1], self.last[2]
        self.control.checkpoint(self.service)
        self._progress(f'Iteration {self.iteration + 1}: solving evaluation {self.n_evaluations + 1}')
        objectives, gradients = [], []
        if self.windows:
            self.peaks = dict(self._peaks_to_follow(densities))
        try:
            for sign in self.shift_signs:   # the nominal threshold last: the solvers end on the nominal design
                for index, region in enumerate(self.regions):
                    if self.robust != 'none':
                        region.set_scenario(self.nominal_etas[index], sign, self.eta_shift, self.edge_shift)
                    region.set_density(densities[self.offsets[index]:self.offsets[index + 1]])
                objective, eps_gradients = self._solve_written_design(_SCENARIO_NAMES[sign])
                parts = []
                for region, eps_gradient in zip(self.regions, eps_gradients):
                    part = region.density_gradient(eps_gradient)
                    cost, cost_gradient = region.cost_terms()   # J - material_cost x fill fraction
                    if cost_gradient is not None:
                        objective -= cost
                        part = part - cost_gradient
                    parts.append(part)
                objectives.append(objective)
                gradients.append(np.concatenate(parts))
        finally:   # a failed or cancelled scenario leaves no shifted threshold or edge behind
            for region, eta in zip(self.regions, self.nominal_etas):
                region.set_scenario(eta, 0.0, self.eta_shift, self.edge_shift)
        for region, eps_gradient in zip(self.regions, eps_gradients):   # the nominal scenario's dJ/d eps
            region.record_sensitivity(eps_gradient)
        self.scenario_objectives = {_SCENARIO_NAMES[sign]: value for sign, value in zip(self.shift_signs, objectives)}
        objective, gradient = (self._combined(*self._logarithms(objectives, gradients)) if self.log_scale
                               else self._combined(objectives, gradients))
        self.n_evaluations += 1
        self.last = (np.array(densities, dtype=np.float64), objective, gradient)
        self.solved_start = self.start
        if self.windows:
            self.design_peaks[_design_key(densities)] = dict(self.peaks)
        self.snapshot_current = False
        self.solver_warnings.check()
        self._progress(f'Iteration {self.iteration + 1}, evaluation {self.n_evaluations}: J = '
                       f'{self.reported(objective):.6g}{self.unit_text}{self.scenario_text()}')
        self.live.update()
        return objective, gradient

    def _logarithms(self, objectives, gradients):
        """(ln J_s, d ln J_s / d densities) per scenario; ValueError unless every J_s > 0."""
        for sign, value in zip(self.shift_signs, objectives):
            if not value > 0.0:   # also NaN
                raise ValueError(f'objective_scale log needs J > 0, but the {_SCENARIO_NAMES[sign]} design gives J = '
                                 f'{value:.6g}{self.unit_text}: use linear, or an objective that is a positive power '
                                 '(no negative weight, no cost above the signal)')
        return [math.log(value) for value in objectives], [gradient / value
                                                           for gradient, value in zip(gradients, objectives)]

    def reported(self, value) -> float:
        """J [unit of J] of an evaluate() value: exp with the log scale (robust mean: the geometric mean)."""
        return math.exp(value) if self.log_scale else value

    def set_scale(self, initial):
        """Scale of the optimiser's objective from the initial design's value; False when J is too small for one."""
        if self.log_scale:
            self.log_start = initial
        elif abs(initial) > _OBJECTIVE_FLOOR:
            self.scale = 1.0 / abs(initial)
        else:
            return False
        return True

    def pulse_checkpoint(self, text):
        """Between chunks of a PulsedDesignSolver's steps: cancel / pause, progress and its warnings."""
        self.control.checkpoint(self.service)
        self.solver_warnings.check()
        self._progress(f'Iteration {self.iteration + 1}, evaluation {self.n_evaluations + 1}: {text}')
        time.sleep(0)   # hand the GIL to the GUI thread

    def restore_last(self):
        """After a cancel inside an evaluation: the design of the last finished evaluation back into the materials
        (nothing is solved again)."""
        self.solver_warnings.check()
        if self.last is None:
            self.emit(LogEvent('warning', 'cancelled before the present design was solved: no solve belongs to it'))
            return
        self.peaks = self.design_peaks.get(_design_key(self.last[0]), self.peaks)
        parts = [self.last[0][part] for _, part in self.region_slices()]
        if all(np.array_equal(region.density, part) for region, part in zip(self.regions, parts)):
            return
        for region, part in zip(self.regions, parts):
            region.set_density(part)
        for solver in self.solvers.values():
            solver.materials_changed(self.written_arrays)

    def evaluate_finished(self, densities):
        """J of finished 0 / 1 designs (DesignMap.set_binary): one solve of the nominal design whatever robust says (its
        shifted thresholds have no meaning there); the scenario objectives and the eta sensitivities stay those of the
        optimised design."""
        kept = self.robust, self.shift_signs, self.scenario_objectives
        sensitivities = [region.eta_sensitivity for region in self.regions]
        self.robust, self.shift_signs = 'none', _ROBUST_SHIFT_SIGNS['none']
        self.last = None   # the same densities may have been solved through the filter before
        try:
            return self.reported(self.evaluate(densities)[0])
        finally:
            self.robust, self.shift_signs, self.scenario_objectives = kept
            for region, sensitivity in zip(self.regions, sensitivities):
                region.eta_sensitivity = sensitivity

    def _peaks_to_follow(self, densities) -> dict:
        """The peaks this design's search starts from: its own when it was solved before, else those of the nearer of
        the last iterate and the last design solved. A trial that lost its peak far out in a line search so does not
        keep the shorter trials on another one."""
        own = self.design_peaks.get(_design_key(densities))
        if own is not None or self.last is None or self.accepted is None:
            return self.peaks if own is None else own
        far = [float(np.linalg.norm(densities - start)) for start in (self.accepted[0], self.last[0])]
        return self.accepted[1] if far[0] <= far[1] else self.peaks

    def _solve_at_peak(self, name, solver, scenario):
        """Solve a physics at the peak of its J near its wavelength, from that of this scenario's design before."""
        key = scenario, name
        peak = self.peaks[key] = solver.solve_at_resonance(self.windows[name], self.peaks.get(key))
        place = f"'{name}', {scenario} design, evaluation {self.n_evaluations + 1}: "
        choice, problem = peak.choice(), peak.warning()
        if choice and (peak.jumped_from is not None or (*key, 'choice') not in self.tuning_notes):
            self.tuning_notes.add((*key, 'choice'))
            self.emit(LogEvent('info', place + choice))
        if problem and (*key, 'problem') not in self.tuning_notes:
            self.tuning_notes.add((*key, 'problem'))
            self.emit(LogEvent('warning', f'{place}{problem}; said once per scenario'))

    def warn_untuned(self):
        """Name the scenarios of the last evaluation that were not solved at a peak of J or at one the range stops."""
        for (scenario, name), peak in self.peaks.items():
            if peak.warning():
                self.emit(LogEvent('warning', f"'{name}', finished {scenario} design: {peak.warning()} (raise "
                                              'retune_range, or start from a design that resonates inside it)'))
            elif min(abs(peak.omega - end) for end in self.windows[name][::2]) < _AT_RANGE_END * peak.linewidth:
                self.emit(LogEvent('warning', f"'{name}', finished {scenario} design: its peak lies at the end of "
                                              f'retune_range ({1e9 * peak.wavelength:.7g} nm), which keeps the '
                                              'optimization from moving it on: raise retune_range'))

    def _solve_written_design(self, scenario):
        """(J, [dJ/d eps per design cell of each region]) of the densities the regions wrote: every physics solved
        (retune: at the peak of this scenario) and its eps sensitivity (one transposed solve per channel when it has
        objectives) gathered per region."""
        for solver in self.solvers.values():
            solver.materials_changed(self.written_arrays)
        objective = 0.0
        eps_gradients = [np.zeros(region.n_cells) for region in self.regions]
        for name, solver in self.solvers.items():
            with run_times.work(name):
                if name in self.windows:
                    self._solve_at_peak(name, solver, scenario)
                elif name in self.omegas:
                    solver.solve_harmonic(self.omegas[name])
                else:
                    solver.solve_design()
            with run_times.work(name, 'sensitivity'):
                sensitivity = solver.eps_sensitivity()
            objective += sensitivity.objective
            materials = self.mesh_materials[name]
            for index, region in enumerate(self.regions):
                if self.region_materials[index] is materials:
                    eps_gradients[index] += region.gather_gradient(sensitivity.cell_gradients)
        return objective, eps_gradients

    def _combined(self, objectives, gradients):
        """(J, dJ/d densities) of the scenarios (robust_combination; the 'worst' scale N = max |J_s| of the first
        evaluation, fixed for the run so J stays one function of the densities)."""
        # a non-finite J or gradient is a failed solve (densities stay in [0, 1]): stop rather than feed L-BFGS-B NaN
        scenarios = ', '.join(f'{_SCENARIO_NAMES[sign]} {value:.6g}' for sign, value in zip(self.shift_signs,
                                                                                            objectives))
        if not np.all(np.isfinite(objectives)):
            raise ValueError(f'optimization: the objective J is not finite ({scenarios})')
        for sign, gradient in zip(self.shift_signs, gradients):
            if not np.all(np.isfinite(gradient)):
                raise ValueError(f'optimization: the {_SCENARIO_NAMES[sign]} gradient dJ/d density has '
                                 f'{int(np.count_nonzero(~np.isfinite(gradient)))} non-finite values ({scenarios})')
        if self.robust == 'worst' and self.robust_normaliser is None:
            largest = 1.0 if self.log_scale else float(np.max(np.abs(objectives)))   # ln J: p per factor e
            self.robust_normaliser = largest if largest > _OBJECTIVE_FLOOR else 1.0
        sharpness = self.robust_sharpness / self.robust_normaliser if self.robust == 'worst' else 0.0
        return robust_combination(self.robust, objectives, gradients, sharpness)

    def scenario_text(self):
        """'' (robust 'none') or ' (eroded a, dilated b, nominal c)' of the last evaluation."""
        if not self.scenario_objectives or self.robust == 'none' and not self.windows:
            return ''
        parts = ', '.join(f'{name} {value:.6g}{self._wavelength_text(name)}'
                          for name, value in self.scenario_objectives.items())
        return f' ({parts})'

    def _wavelength_text(self, scenario):
        found = [f'{self.peaks[scenario, name].wavelength * 1e9:.7g}' for name in self.windows
                 if (scenario, name) in self.peaks]
        return f" at {' / '.join(found)} nm" if found else ''

    def tuning_summary(self) -> dict:
        """Run summary entries of a retuned run: {scenario: {physics: m}} of the last evaluation."""
        if not self.windows:
            return {}
        entries = {'scenario_wavelengths': {}, 'scenario_linewidths': {}}
        for (scenario, name), peak in self.peaks.items():
            entries['scenario_wavelengths'].setdefault(scenario, {})[name] = peak.wavelength
            entries['scenario_linewidths'].setdefault(scenario, {})[name] = (peak.wavelength * peak.linewidth
                                                                             / peak.omega)
        return entries

    def scaled(self, densities):
        """scipy objective: (-J scale, -dJ/d densities scale) (L-BFGS-B minimises)."""
        objective, gradient = self.evaluate(np.asarray(densities, dtype=np.float64))
        return -self.scale * (objective - self.log_start), -self.scale * gradient

    def accept(self, densities):
        """L-BFGS-B iteration callback: the accepted iterate (solved again only if the last trial was elsewhere)."""
        objective, _ = self.evaluate(np.asarray(densities, dtype=np.float64))
        self.iteration += 1
        self.record(objective)

    def record(self, objective, detail=''):
        """History point of every region and one snapshot labelled 'iteration k: J = ...' (+ ' W/m' unless em_eme);
        detail goes into the log line."""
        objective = self.reported(objective)
        if self.windows:
            self.accepted = self.last[0], dict(self.peaks)
        for region in self.regions:
            region.record(self.iteration, objective)
        iteration_record(self.iteration_stream, self.iteration, objective)
        self.recorder.record(label=f'{self.start_text}iteration {self.iteration}: J = {objective:.6g}{self.unit_text}')
        self.snapshot_current = not self.recorder.full
        self.emit(LogEvent('info', f'optimization {self.start_text}iteration {self.iteration}: J = {objective:.6g}'
                                   f'{self.unit_text}{self.scenario_text()}{detail} '
                                   f'({self.n_evaluations} evaluations)'))

    def _progress(self, message):
        fraction = min(self.iteration / self.max_iterations, 1.0)
        if self.n_starts > 1:
            fraction = (self.start + fraction) / self.n_starts
            message = f'Start {self.start + 1} of {self.n_starts}, {message[0].lower()}{message[1:]}'
        self.emit(_count_progress(self.runner, fraction, self.total_iterations, self.wall_start, message, 'iteration'))


def _design_solvers(runner):
    """{name: solver} of every physics; ValueError unless each has an adjoint sensitivity (FDFD, EME, NLFD,
    pulses, a 2D diffusion physics or a solid), nothing couples them and at least one has a design region."""
    for name, solver in runner.physics.items():
        if not isinstance(solver, AdjointSolver):
            raise ValueError(f"physics '{name}' has no adjoint sensitivity: an optimization study runs {_PHYSICS_TEXT} "
                             'physics only (diffusion physics on 1D / 2D tensor meshes, solids on triangle / '
                             'tetrahedron meshes)')
    if runner.couplings:
        raise ValueError(f"'{runner.couplings[0].name}' couples physics or rewrites materials, which an optimization "
                         'study does not support (it would overwrite the design permittivity or need its own '
                         'gradient): remove couplings and state-dependent material properties')
    if not any(solver.design_regions for solver in runner.physics.values()):
        raise ValueError(f'no {_DESIGN_FEATURE} feature: add one to an {_PHYSICS_TEXT} physics (or a {_SHAPE_FEATURE} '
                         f'to em_fdfd_ez / em_fdfd_hz / em_fdtd_3d / em_eme_3d, a {POLING_FEATURE} to '
                         'em_fdfd_nonlinear)')
    return dict(runner.physics)


class _LengthScalePhase:
    """The minimum width / gap part of a run, on every design region: `optimise` continues the design under the
    length-scale constraints (core.length_scale) with MMA, `finish` measures it and, where it fails, replaces it by its
    cleaned 0 / 1 version and solves that again; `summary` is the 'length_scale' entry of the run summary."""

    def __init__(self, session, problem, values, emit, volume=None):
        self.problem, self.emit = problem, emit
        self.volume = volume   # volume_limit.VolumeLimit that stays in force, None
        self.width, self.gap = values['minimum_width'], values['minimum_gap']
        self.max_iterations = values['length_scale_iterations']
        self.tolerance = values['tolerance']
        self.clean_up = values['length_scale_cleanup']
        domain_spec = session.spec.domain
        if domain_spec.size_y is None or domain_spec.coordinates != 'cartesian':
            raise ValueError('minimum_width / minimum_gap need a 2D or 3D model in cartesian coordinates')
        self.constraints = []
        for region in problem.regions:
            if region.has_outline:
                raise ValueError(_SHAPE_LENGTHS_TEXT)
            if region.lengths_refusal:
                raise ValueError(region.lengths_refusal)
            if region.map.layout is None:
                raise ValueError("minimum_width / minimum_gap need a planar design: set the design_region's "
                                 'extrude_axis (one density per column) in a 3D model')
            if region.map.projection_beta == 0.0:
                raise ValueError('minimum_width / minimum_gap need projection_beta > 0 on every design region')
            self._check_resolution(region.map.layout)
            self.constraints.append(LengthScaleConstraint(region.map.layout, self.width, self.gap,
                                                          region.map.projection_eta))
        for name, solver in problem.solvers.items():
            if solver.design_regions:
                faces, extent = unfold_faces(session.spec, name), session.domain_of(name).physical_extent()
                planes = tuple(tuple(float(extent[2 * axis + side]) if f'{letter}_{end}' in faces else None
                                     for side, end in enumerate(('lo', 'hi')))
                               for axis, letter in enumerate('xyz'[:len(extent) // 2]))
                for region in solver.design_regions:
                    region.mirrors = tuple(planes[axis] for axis in region.plane)
        self.stream = IterationStream(
            'study/length_scale', ', '.join(problem.solvers), 'enforcing the minimum width and gap',
            'method of moving asymptotes', 'largest length-scale constraint (0 or less: satisfied)', log_y=False)
        self.summary = {'required_width': self.width, 'required_gap': self.gap}

    def _check_resolution(self, layout):
        shortest = min(length for length in (self.width, self.gap) if length > 0.0)
        cells = shortest / max(float(widths.max()) for axis, widths in enumerate(layout.widths)
                               if layout.strip_axis in (None, axis))
        if cells < 1.0:
            raise ValueError(f'the shortest requested length ({shortest:g} m) is {cells:.2g} cells of a design region: '
                             'the mesh cannot resolve it; refine the mesh there')
        if cells < _LENGTH_CELLS_ADVISED:
            self.emit(LogEvent('warning', f'the shortest requested length ({shortest:g} m) is only {cells:.2g} design '
                                          'cells: lengths are checked to within one cell, so use at least '
                                          f'{_LENGTH_CELLS_ADVISED} cells'))

    def _evaluate(self, densities):
        """(constraint values, their gradients (m, n)) of every region at the full density vector."""
        values, rows = [], []
        for (region, part), constraint in zip(self.problem.region_slices(), self.constraints):
            region_values, gradients = constraint.evaluate(region.map, densities[part])
            block = np.zeros((region_values.size, densities.size))
            block[:, part] = gradients
            values.append(region_values)
            rows.append(block)
        return np.concatenate(values), np.concatenate(rows)

    def _constraints(self, densities):
        """constrained_ascent constraints: the length-scale ones and a volume limit, whose tolerance counts as theirs
        in the violation."""
        values, rows = self._evaluate(densities)
        violation = float(values.max())
        if self.volume is None:
            return values, rows, violation
        volumes, volume_rows = self.volume.evaluate(densities)
        violation = max(violation, float(volumes.max()) * _LENGTH_FEASIBLE / VOLUME_FEASIBLE)
        return np.concatenate([values, volumes]), np.concatenate([rows, volume_rows]), violation

    def optimise(self, densities):
        """The best densities of up to max_iterations MMA steps from `densities`: the feasible design of the highest J,
        else the one that violates least."""
        problem = self.problem
        best, history = constrained_ascent(
            problem, densities, self._constraints, move=_LENGTH_MOVE, feasible=_LENGTH_FEASIBLE,
            tolerance=self.tolerance, max_iterations=self.max_iterations,
            describe=lambda violation: f', length-scale constraint {violation:.3g}',
            report=lambda step, violation: iteration_record(self.stream, step, violation))
        reached = float(self._evaluate(best)[0].max())
        initial = history[0] if self.volume is None else float(self._evaluate(densities)[0].max())
        self.summary.update(iterations=len(history) - 1, constraint_initial=initial, constraint_final=reached)
        satisfied = reached <= _LENGTH_FEASIBLE
        self.emit(LogEvent('info' if satisfied else 'warning',
                           f'minimum width / gap: constraint {initial:.3g} -> {reached:.3g} in {len(history) - 1} '
                           'iteration(s)' + ('' if satisfied else ' (not satisfied: raise length_scale_iterations or '
                                                                 'the filter radius; the check below decides)')))
        return best

    def finish(self, densities):
        """(densities, J) of the finished design the solvers end on: `densities` when every region passes the
        measurement (or clean-up is off), else the cleaned 0 / 1 designs of all regions."""
        problem = self.problem
        objective = problem.reported(problem.evaluate(densities)[0])
        checks = self._measure()
        passed = all(check['passed'] for check in checks)
        self.summary.update(passed_before_cleanup=passed, objective_before_cleanup=objective, cleaned=False)
        if not passed and self.clean_up:
            binary = np.concatenate([region.cleaned_densities(self.width, self.gap) for region in problem.regions])
            nominal_before = problem.scenario_objectives['nominal']
            densities, objective = binary, problem.evaluate_finished(binary)
            checks = self._measure()
            passed = all(check['passed'] for check in checks)
            self.summary.update(cleaned=True, nominal_before_cleanup=nominal_before)
            self.emit(LogEvent('info', f'clean-up of the finished design: nominal J {nominal_before:.6g} -> '
                                       f'{objective:.6g}{problem.unit_text}'))
        self.summary.update(
            objective_after_cleanup=objective, passed=passed,
            minimum_width=min(check['minimum_width'] for check in checks),
            minimum_gap=min(check['minimum_gap'] for check in checks),
            resolution=max(check['resolution'] for check in checks),
            n_violations=sum(check['n_violations'] for check in checks),
            grayness=max(float(np.mean(4.0 * density * (1.0 - density)))
                         for density in (region.physical_density() for region in problem.regions)))
        text = (f"measured minimum width {self.summary['minimum_width']:.4g} m (wanted {self.width:.4g}), gap "
                f"{self.summary['minimum_gap']:.4g} m (wanted {self.gap:.4g}), known to within "
                f"{self.summary['resolution']:.3g} m; grayness {self.summary['grayness']:.3g} (0: the solved material "
                'is the drawn shape)')
        if passed:
            self.emit(LogEvent('info', f'finished design passes the length check: {text}'))
        else:
            region, (kind, first, second, length) = min(
                ((region, spot) for region, check in zip(problem.regions, checks) for spot in check['violations']),
                key=lambda entry: entry[1][3])
            letters = ', '.join('xyz'[axis] for axis in region.plane)
            self.emit(LogEvent('warning', f"finished design FAILS the length check at {self.summary['n_violations']} "
                                          f'place(s): {text}; shortest: {kind} {length:.4g} m at ({letters}) = '
                                          f'({first:.6g}, {second:.6g}) m (design_region result: length_violations)'))
        return densities, objective

    def _measure(self):
        """measure_lengths of every region's current design, kept as its length_check."""
        for region in self.problem.regions:
            region.length_check = region.measure_lengths(self.width, self.gap)
        return [region.length_check for region in self.problem.regions]


def _run_optimization(session, values, emit, control, service):
    """Solve the initial design, then per continuation stage (projection beta raised toward the design_region values)
    L-BFGS-B over every design density (bounds [0, 1]) maximising J with one snapshot and history point per accepted
    iteration; with a minimum width / gap then the constrained phase, check and clean-up (_LengthScalePhase). The
    solvers end on the returned design."""
    import scipy.optimize
    runner = session.runner
    solvers = _design_solvers(runner)
    runner.prepare()
    recorder = _SnapshotRecorder(session, emit)
    recorder.changing_materials = frozenset(runner.physics)   # every evaluation writes the design densities into eps
    live = _LiveFeed(session, control, emit, values['live_update_hz'])
    max_iterations = values['max_iterations']
    stages = values['continuation_stages']
    stage_emit = _StageProgress(emit, ['Optimization']).stage_emit('Optimization')
    limits_length = values['minimum_width'] > 0.0 or values['minimum_gap'] > 0.0
    method = 'MMA' if values['volume_limit'] > 0.0 else 'L-BFGS-B'
    planned_iterations = max_iterations * stages + (values['length_scale_iterations'] if limits_length else 0)
    problem = _DesignProblem(session, solvers, planned_iterations, recorder, live, stage_emit, control, service,
                             robust=values['robust'], eta_shift=values['robust_eta_shift'],
                             robust_sharpness=values['robust_sharpness'], edge_shift=values['robust_edge_shift'],
                             method=method, objective_scale=values['objective_scale'], n_starts=values['starts'],
                             retune_range=values['retune_range'] if values['retune'] != 'none' else 0.0)
    volume = VolumeLimit(problem, values['volume_limit']) if values['volume_limit'] > 0.0 else None
    lengths = _LengthScalePhase(session, problem, values, emit, volume) if limits_length else None
    pulsed = [solver for solver in solvers.values() if isinstance(solver, PulsedDesignSolver)]
    for solver in pulsed:
        solver.configure_design_pulses(values['auto_shutoff'], values['max_duration'], problem.pulse_checkpoint)
    final_betas = [region.map.projection_beta for region in problem.regions]
    stage_text = f' in each of {stages} beta-continuation stages' if stages > 1 else ''
    outlines = [region.has_outline for region in problem.regions]
    shifts = ([] if all(outlines) else [f'projection_eta -/+ {problem.eta_shift:g}']) + (
        [f'edges +/- {problem.edge_shift:g} m'] if any(outlines) else [])
    robust_text = (f"; robust '{problem.robust}' over {' and '.join(shifts)} (3 solves per evaluation)"
                   if problem.robust != 'none' else '')
    starts = ShapeStarts(problem, values['starts'], values['start_seed'], emit)
    starts_text = f" from each of {starts.count} starts" if starts.count > 1 else ''
    length_text = (f"; then up to {values['length_scale_iterations']} MMA iterations for minimum width "
                   f"{values['minimum_width']:g} m, gap {values['minimum_gap']:g} m" if limits_length else '')
    volume_text = f", filling at most {volume.limit:g} of each region" if volume is not None else ''
    emit(LogEvent('info', f"Optimization study: {problem.n_cells} design "
                          f"{'variables' if any(outlines) else 'cells'} in {len(problem.regions)} design "
                          f'region(s), {method} up to {max_iterations} iterations{stage_text}{starts_text}{volume_text}'
                          f'{robust_text}'
                          f"{length_text}; "
                          f"physics {', '.join(solvers)}"))
    q_limit, q_summary = values['q_limit'], None
    if q_limit > 0.0:
        for name, solver in solvers.items():
            if not isinstance(solver, ArtificialLossSolver):
                raise ValueError(f"q_limit needs {' / '.join(_RETUNED_PHYSICS)} physics; '{name}' cannot carry the "
                                 'artificial loss')

    def climb(densities, record):
        """Every stage from one start (for shape_starts.ShapeStarts.run)."""
        stage_messages = []
        for stage in range(stages):
            if stages > 1:
                beta_factor = values['beta_growth'] ** (stage + 1 - stages)   # the last stage = the feature beta
                for region, final_beta in zip(problem.regions, final_betas):
                    region.set_projection_beta(final_beta * beta_factor)
                problem.last = None   # equal densities now map to another eps: re-solve
                emit(LogEvent('info', f'continuation stage {stage + 1}/{stages}: projection beta = {beta_factor:.4g} '
                                      'x the design_region projection_beta'))
            if stage == 0:
                initial_value, _ = problem.evaluate(densities)
                record['objective_initial'] = initial_objective = problem.reported(initial_value)
                if problem.start == 0:
                    _log_solve_summaries(solvers, emit, ' (initial design)')
                if not problem.set_scale(initial_value):
                    emit(LogEvent('warning', f'J of the initial design is {initial_objective:.3g}{problem.unit_text}: '
                                             'the objective is not scaled, and a zero gradient leaves the design '
                                             'unchanged'))
                problem.record(initial_value)
            else:   # the stage start at its beta (the optimiser's first call reuses it: no extra solve)
                problem.evaluate(densities)
            if volume is not None:
                densities, stopped = volume.optimise(densities, max_iterations, values['tolerance'])
                stage_messages.append(f'stage {stage + 1}: {stopped}' if stages > 1 else stopped)
                record['stopped'] = '; '.join(stage_messages)
                continue
            result = scipy.optimize.minimize(
                problem.scaled, densities, jac=True, method='L-BFGS-B',
                bounds=scipy.optimize.Bounds(np.zeros(problem.n_cells), np.ones(problem.n_cells)),
                callback=problem.accept,
                options={'maxiter': max_iterations, 'maxfun': _EVALUATIONS_PER_ITERATION * max_iterations,
                         'ftol': values['tolerance'], 'gtol': 0.0})
            densities = np.asarray(result.x, dtype=np.float64)
            stage_messages.append(f'stage {stage + 1}: {result.message}' if stages > 1 else str(result.message))
            record['stopped'] = '; '.join(stage_messages)
        reached = problem.reported(problem.evaluate(densities)[0])   # no solve when current
        emit(LogEvent('info', f'{problem.start_text}{method} stopped after {problem.iteration} iteration(s), '
                              f"{problem.n_evaluations} evaluations: {record['stopped']}; J "
                              f"{record['objective_initial']:.6g} -> {reached:.6g}{problem.unit_text}"))
        return densities

    status = 'completed'
    final_objective = float('nan')
    try:
        for solver in solvers.values() if q_limit > 0.0 else ():
            solver.set_loss_tangent(1.0 / q_limit)
        densities = starts.run(climb)
        final_objective = problem.reported(problem.evaluate(densities)[0])   # no solve when current
        if lengths is not None:
            densities = lengths.optimise(densities)
        if q_limit > 0.0:
            q_summary, final_objective = _drop_artificial_loss(problem, solvers, densities, q_limit, emit)
        if lengths is not None:
            densities, final_objective = lengths.finish(densities)
    except Cancelled:
        status = 'cancelled'
        problem.restore_last()
        starts.cancelled()
        if problem.last is not None:
            final_objective = problem.reported(problem.last[1])
        if q_limit > 0.0 and q_summary is None:
            emit(LogEvent('warning', f'cancelled with the artificial loss of q_limit {q_limit:g} still in the solved '
                                     'state: the J reported and the fields shown include it'))
            q_summary = {'limit': q_limit, 'objective_with_loss': final_objective, 'objective_without_loss': math.nan}
    except BaseException:   # the solvers outlive this run
        _remove_artificial_loss(solvers, q_limit)
        raise
    finally:
        for solver in pulsed:   # the solvers outlive this run's control
            solver.configure_design_pulses(values['auto_shutoff'], values['max_duration'])
    message = '; '.join(filter(None, [
        '' if starts.count == 1 or starts.best is None else f'best of {starts.count} starts: start {starts.best + 1}',
        starts.records[problem.start]['stopped']]))
    if status == 'completed':
        tell_depletion(solvers, emit)
    if not problem.snapshot_current and problem.last is not None:   # the state differs from the last snapshot
        recorder.record(final=True, label=f'{problem.start_text}final: J = {problem.reported(problem.last[1]):.6g}'
                                          f'{problem.unit_text}')
    live.update(final=True)
    _remove_artificial_loss(solvers, q_limit)   # still in after a cancel only
    problem.warn_untuned()
    _log_solve_summaries(solvers, emit, ' (last evaluation)')
    length_summary = {} if lengths is None else {'length_scale': lengths.summary}
    length_summary.update(problem.tuning_summary())
    if q_limit > 0.0:
        length_summary['q_limit'] = q_summary
    if volume is not None and problem.last is not None:
        length_summary['volume_limit'] = entry = volume.summary(problem.last[0])
        fills = ', '.join(f'{fill:.4g}' for fill in entry['fill_fractions'])
        emit(LogEvent('info' if entry['satisfied'] else 'warning',
                      f"volume limit {volume.limit:g}: the design fills {fills}"
                      + ('' if entry['satisfied'] else ' (above the limit: raise max_iterations, or lower '
                                                       'volume_limit when the clean-up of a minimum width / gap '
                                                       'added the material)')))
    if any(outlines):
        length_summary['edge_sensitivities'] = [region.edge_sensitivity if region.has_outline else math.nan
                                                for region in problem.regions]
        length_summary.update(starts.finish(problem.last[0], status == 'completed') if problem.last is not None else {})
    return {'status': status, 'ticks': problem.total_iterations, 'tick_unit': 'iteration', 't_end': runner.t,
            'optimization': {'iterations': problem.total_iterations, 'evaluations': problem.n_evaluations,
                             'design_cells': problem.n_cells,
                             'objective_initial': starts.records[0]['objective_initial'],
                             'objective_final': final_objective, 'continuation_stages': stages,
                             'robust': problem.robust, 'scenario_objectives': dict(problem.scenario_objectives),
                             'eta_sensitivities': [region.eta_sensitivity for region in problem.regions],
                             'message': message, **length_summary}}


def _remove_artificial_loss(solvers, q_limit):
    if q_limit > 0.0:
        for solver in solvers.values():
            solver.set_loss_tangent(0.0)


def _drop_artificial_loss(problem, solvers, densities, q_limit, emit):
    """Solve the finished design without the loss of q_limit -> ('q_limit' entry of the run summary, its J)."""
    with_loss = problem.reported(problem.evaluate(densities)[0])
    _remove_artificial_loss(solvers, q_limit)
    problem.last = None   # the same densities without the loss: another J
    without_loss = problem.reported(problem.evaluate(densities)[0])
    emit(LogEvent('info', f'artificial loss of q_limit {q_limit:g} taken out of the finished design: J '
                          f'{with_loss:.6g} -> {without_loss:.6g}{problem.unit_text}{problem.scenario_text()}'))
    return {'limit': q_limit, 'objective_with_loss': with_loss, 'objective_without_loss': without_loss}, without_loss


def _validate_optimization(vctx, values):
    """Errors without scipy, without an enabled design / shape region, poling design or adjoint_objective feature, and
    for enabled couplings."""
    issues = _scipy_issues(STUDY_NAME, 'L-BFGS-B')
    enabled_types = {feature.type for physics in vctx.spec.physics for feature in physics.features if feature.enabled}
    for feature_types, role in (((*DESIGN_FEATURE_TYPES, POLING_FEATURE), 'the cells it may change'),
                                (OBJECTIVE_FEATURE_TYPES, 'what it maximises')):
        if enabled_types.isdisjoint(feature_types):
            issues.append(Issue('error', ('study',), f"the optimization study needs an enabled "
                                                     f"{' or '.join(feature_types)} feature on an {_PHYSICS_TEXT} "
                                                     f'physics ({role})'))
    for coupling in vctx.spec.couplings:
        if coupling.enabled:
            issues.append(Issue('error', ('coupling', coupling.name), 'an optimization study runs its physics '
                                                                      'uncoupled: disable this coupling'))
    if values['continuation_stages'] > 1 and not any(
            feature.enabled and feature.type in _DENSITY_FEATURES and feature.params.get('projection_beta', 0.0) != 0.0
            for physics in vctx.spec.physics for feature in physics.features):
        issues.append(Issue('info', ('study',), 'continuation_stages > 1 has no effect: no design_region or '
                                                'poling_design sets a projection_beta > 0 (the stages only scale it)'))
    if values['robust'] != 'none':
        issues += _robust_issues(vctx, values)
    issues += _tuning_issues(vctx, values)
    if values['minimum_width'] > 0.0 or values['minimum_gap'] > 0.0:
        issues += _length_issues(vctx, values)
    if values['volume_limit'] > 0.0:
        issues += volume_issues(vctx, _SHAPE_FEATURE)
    if values['starts'] > 1 and _SHAPE_FEATURE not in enabled_types:
        issues.append(Issue('error', ('study',), f'starts > 1 needs a {_SHAPE_FEATURE}: a {_DESIGN_FEATURE} starts '
                                                 'from its initial_density (run a parameter sweep over that instead)'))
    return issues


def _length_issues(vctx, values):
    """Errors of a minimum width / gap that no design_region setting can carry: a 1D or curvilinear model, no
    projection, a filter radius of at most half a requested length, a free 3D design."""
    issues, domain = [], vctx.spec.domain
    if domain.size_y is None or domain.coordinates != 'cartesian':
        issues.append(Issue('error', ('study',), 'minimum_width / minimum_gap need a 2D or 3D model in cartesian '
                                                 'coordinates'))
    longest = max(values['minimum_width'], values['minimum_gap'])
    for physics in vctx.spec.physics:
        for feature in physics.features:
            if feature.enabled and feature.type == _SHAPE_FEATURE:
                issues.append(Issue('error', feature_path(physics, feature), _SHAPE_LENGTHS_TEXT))
            if feature.enabled and feature.type == POLING_FEATURE:
                issues.append(Issue('error', feature_path(physics, feature), POLING_LENGTHS_TEXT))
            if not (feature.enabled and feature.type == _DESIGN_FEATURE):
                continue
            path = feature_path(physics, feature)
            if _plain_number(feature.params.get('projection_beta', 0.0)) == 0.0:
                issues.append(Issue('error', path, 'minimum_width / minimum_gap (study) need projection_beta > 0: '
                                                   'without a projection the design has no edges to measure'))
            radius = _plain_number(feature.params.get('filter_radius', 0.0))
            if radius is not None and 2.0 * radius <= longest:
                issues.append(Issue('error', path, f'a filter_radius of {radius:g} m cannot carry the minimum length '
                                                   f'{longest:g} m of the study: use about the length itself (it must '
                                                   'be above half of it)'))
            if domain.size_z is not None and feature.params.get('extrude_axis', 'none') == 'none':
                issues.append(Issue('error', path, "minimum_width / minimum_gap (study) need extrude_axis set in a 3D "
                                                   'model (not none): lengths are defined on the mask of a planar '
                                                   'design'))
    return issues


def _plain_number(value):
    """float of a literal number, None for an expression (its value is checked at run time)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _robust_issues(vctx, values):
    """Errors for a robust run whose shift is not positive, a design_region without projection (the scenarios would
    be equal) or a projection_eta the shift moves out of [0, 1]; for a shape_region an edge shift that is not
    positive (the build checks the shifted outlines)."""
    shift, issues = values['robust_eta_shift'], []
    enabled_types = {feature.type for physics in vctx.spec.physics for feature in physics.features if feature.enabled}
    for feature_type, name in (*((density_type, 'robust_eta_shift') for density_type in _DENSITY_FEATURES),
                               (_SHAPE_FEATURE, 'robust_edge_shift')):
        if feature_type in enabled_types and not values[name] > 0.0:
            issues.append(Issue('error', ('study',), f"robust '{values['robust']}' needs {name} > 0 for a "
                                                     f'{feature_type}'))
    if not shift > 0.0:
        return issues
    for physics in vctx.spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type in _DENSITY_FEATURES):
                continue
            path = feature_path(physics, feature)
            beta = _plain_number(feature.params.get('projection_beta', 0.0))
            eta = _plain_number(feature.params.get('projection_eta', 0.5))
            if beta == 0.0:
                issues.append(Issue('error', path, f"robust '{values['robust']}' needs projection_beta > 0: without a "
                                                   'projection the eroded and dilated designs equal the nominal one'))
            if eta is not None and not (eta - shift >= 0.0 and eta + shift <= 1.0):
                issues.append(Issue('error', path, f'robust_eta_shift {shift:g} moves projection_eta {eta:g} out of '
                                                   '[0, 1]: lower the shift or move projection_eta toward 0.5'))
    return issues


def _tuning_issues(vctx, values):
    """Errors of retune and q_limit: a physics type without them, a range of 0, a plane wave box under q_limit."""
    issues, asked = [], [name for name, used in (("retune 'resonance'", values['retune'] != 'none'),
                                                 ('q_limit', values['q_limit'] > 0.0)) if used]
    if not asked:
        return issues
    for physics in vctx.spec.physics:
        if physics.type not in _RETUNED_PHYSICS:
            issues.append(Issue('error', ('physics', physics.name), f"{' and '.join(asked)} of the optimization study: "
                                                                    f"{' / '.join(_RETUNED_PHYSICS)} only"))
            continue
        kinds = [feature for feature in physics.features if feature.enabled]
        if values['retune'] != 'none' and physics.type == 'em_fdfd_nonlinear' and sum(
                feature.type == 'harmonic_channel' and feature.params.get('definition') != 'combination'
                for feature in kinds) != 1:
            issues.append(Issue('error', ('physics', physics.name), "retune 'resonance' tunes one laser: it needs "
                                                                    'exactly one input harmonic_channel'))
        if values['q_limit'] > 0.0:
            issues += [Issue('error', feature_path(physics, feature), 'q_limit makes every material lossy, which a '
                             'plane wave box does not allow: drive with a line_source, gaussian_beam or mode_source')
                       for feature in kinds if feature.type == 'plane_wave_tfsf']
    if values['retune'] != 'none' and not values['retune_range'] > 0.0:
        issues.append(Issue('error', ('study',), "retune 'resonance' needs retune_range > 0"))
    return issues


def _default_stored_fields(spec):
    """'<physics>.design_density' of every physics with an enabled design / shape region, '<physics>.poling' with a
    poling design (snapshots keep the design)."""
    fields = []
    for physics in spec.physics:
        enabled_types = {feature.type for feature in physics.features if feature.enabled}
        fields += [f'{physics.name}.design_density'] * (not enabled_types.isdisjoint(DESIGN_FEATURE_TYPES))
        fields += [f'{physics.name}.poling'] * (POLING_FEATURE in enabled_types)
    return fields


_OPTIMIZATION_PARAMS = (
    Param('max_iterations', 'int', 20, label='Maximum iterations', min=1, max=10000,
          help=f'L-BFGS-B iterations per continuation stage; each needs one or more evaluations (at most '
               f'{_EVALUATIONS_PER_ITERATION} x max_iterations in all), one evaluation = per FDFD physics one '
               'assembly, one solve and one transposed (adjoint) solve. Typical 20-200.',
          tip='Largest number of design updates (per sharpening stage). Each costs one or a few field solves; 20 to '
              '200 is typical.'),
    Param('continuation_stages', 'int', 1, label='Sharpening stages', unit='1', min=1, max=20,
          help='Beta continuation of the design_region projection: stage s (1 .. n) runs L-BFGS-B with '
               'projection_beta x beta_growth^(s - n), so the last uses the design_region value. 1 = none; '
               'projection_beta 0 regions stay unprojected. Typical 3-5 with a final beta 8-32.',
          tip='Number of rounds in which the design is pushed step by step toward empty or filled cells. 1 uses the '
              "'Projection sharpness' of the design regions from the start."),
    Param('beta_growth', 'float', 2.0, label='Sharpening growth', unit='1', min=1.0, min_exclusive=True,
          help='Projection beta factor between consecutive continuation stages; typical 1.5-2.',
          tip='How much sharper each round is than the one before; 2 doubles it. Unused with one stage.'),
    Param('tolerance', 'float', 1e-5, label='Relative tolerance', unit='1', min=0.0,
          help='L-BFGS-B ftol on f = -J / |J0|: stop once an iteration lowers f by at most tolerance * max(|f|, 1); '
               '0 runs all max_iterations. Typical 1e-4 to 1e-6.',
          tip='The optimisation stops when an update improves the objective by less than this fraction. 0 always '
              'runs the maximum number of iterations.'),
    Param('volume_limit', 'float', 0.0, label='Volume limit', unit='1', min=0.0, max=1.0,
          help='Largest fill fraction (volume-weighted mean rho_bar, at the nominal projection_eta) of every '
               'design_region; 0 = no limit. With a limit each continuation stage runs the method of moving asymptotes '
               '(Svanberg 1987, density steps up to 0.2) under fill / volume_limit - 1 <= 0 instead of L-BFGS-B, which '
               'takes bounds only: one evaluation per iteration, up to max_iterations, stopping once the limit holds '
               '(to 0.1 %) and J changes by less than the tolerance for three iterations. The limit stays in force in '
               'the minimum_width / minimum_gap phase, not in its clean-up. Start with initial_density = volume_limit. '
               'Compliance minimisation of a solid needs it (or a material_cost); typical 0.2-0.6. Not for '
               'shape_region or poling_design.',
          tip='Largest share of each design area that may be filled with material: 0.4 allows 40 %. Needed when more '
              'material is always better, as for the stiffest structure. 0 sets no limit.'),
    Param('robust', 'choice', 'none', label='Robust design', choices=ROBUST_CHOICES,
          choice_labels=(('none', 'Off (nominal design only)'), ('mean', 'Average of thinner, nominal and thicker'),
                         ('worst', 'Worst of thinner, nominal and thicker')),
          help="Fabrication-robust objective over projection thresholds (Wang, Lazarov, Sigmund 2011): 'none' "
               "optimises the nominal design; 'mean' and 'worst' solve each evaluation three times, at "
               'projection_eta + robust_eta_shift (eroded), - shift (dilated) and the nominal eta, and maximise the '
               "mean or a smooth minimum (Kreisselmeier-Steinhauser, robust_sharpness) of the three J. Needs "
               'projection_beta > 0 on every design_region and eta -/+ shift inside [0, 1]; a shape_region has its '
               'edges moved by robust_edge_shift instead (inward = eroded). Triples the cost per '
               'evaluation; the solvers, snapshots and results end on the nominal design, while the recorded J '
               "(history, objective_initial / _final) is the robust one; summary optimization scenario_objectives "
               'gives the three J of the last evaluation.',
          tip='Makes the design tolerate fabrication errors: every step also checks slightly thinner and slightly '
              'thicker versions of the design and improves their average or the worst of them. Costs three solves '
              "per step and needs 'Projection sharpness' above 0."),
    Param('robust_eta_shift', 'float', 0.1, label='Thinner / thicker shift', unit='1', min=0.0,
          max=0.5, visible_if=(('robust', ('mean', 'worst')),),
          help='Shift d eta of the eroded (eta + d eta) and dilated (eta - d eta) designs. With a conic filter of '
               'radius R and a sharp projection an edge moves by roughly R d eta to 2 R d eta; typical 0.05-0.2 '
               '(match the expected edge bias of the process).',
          tip='How much thinner and thicker the checked versions are: 0.1 moves edges by about a tenth to a fifth of '
              'the filter radius.'),
    Param('robust_edge_shift', 'float', 1e-8, label='Edge shift of shapes', unit='m', min=0.0,
          visible_if=(('robust', ('mean', 'worst')),),
          help='shape_region only: distance by which every edge of the outline moves inward (eroded, an over-etch) and '
               'outward (dilated) along its normal, corners mitred; the edge bias expected of the process, typically '
               '5-20 nm. The shape must be wider than twice this everywhere within its bounds.',
          tip='For shape regions: how far the edges of the thinner and thicker versions lie inside and outside the '
              'drawn shape. Use the edge error of your fabrication.'),
    Param('robust_sharpness', 'float', 20.0, label='Worst-case sharpness', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('robust', ('worst',)),),
          help="robust 'worst': p of the smooth minimum m - log(mean exp(-p (J_s - m) / N)) N / p, N = max |J_s| of "
               'the first evaluation; it lies between the worst and the mean of the three, within about N log(3) / p '
               'of the worst. Larger: closer to the true minimum but a less smooth objective; typical 10-50.',
          tip='How strictly the worst version counts: larger follows the worst one more closely, smaller averages '
              'more.'),
    Param('minimum_width', 'float', 0.0, label='Minimum width', unit='m', min=0.0,
          help='Shortest width of solid (density 1) the finished design may have; 0 = no limit. With this or '
               'minimum_gap > 0 the L-BFGS-B stages are followed by up to length_scale_iterations iterations of the '
               'method of moving asymptotes at the final projection_beta under geometric length-scale constraints '
               '(Zhou, Lazarov, Wang, Sigmund 2015: solid ridges of the filtered density above, void valleys below the '
               'threshold that belongs to the length), then a measurement of the thresholded design (distance '
               'transform, independent of the constraint, known to within one design cell) and, if it fails, the '
               'clean-up. Needs projection_beta > 0 (typical 16-64) and filter_radius > half the length (typical: the '
               'length itself), several cells per length, a cartesian 2D model or a 3D design with extrude_axis '
               'set.',
          tip='Smallest line width your fabrication can make. The finished design is measured against it, and thin '
              'parts are widened or removed. 0 sets no limit.'),
    Param('minimum_gap', 'float', 0.0, label='Minimum gap', unit='m', min=0.0,
          help='Shortest width of void (density 0) between solid parts, the fixed structure around the design region '
               'included; 0 = no limit. As minimum_width.',
          tip='Smallest gap or hole your fabrication can make. Narrower gaps are widened or filled. 0 sets no limit.'),
    Param('length_scale_iterations', 'int', 40, label='Width / gap iterations', min=1, max=10000,
          help='Limit of the constrained iterations of minimum_width / minimum_gap (one evaluation each; unused '
               'without them). They stop earlier once the constraints hold and J changes by less than the tolerance '
               'for three iterations. Typical 20-100.',
          tip='Largest number of extra design updates that enforce the minimum width and gap. Each costs one '
              'evaluation. Unused when both are 0.'),
    Param('length_scale_cleanup', 'bool', True, label='Clean up the finished design',
          help='When the finished design fails the minimum_width / minimum_gap measurement: replace it by a 0 / 1 '
               'design per cell with too thin solid and too narrow gaps removed (morphological opening of solid and '
               'void, widening of the necks left), measure it again and solve it once more; J before and after are in '
               'the summary. False keeps the design and only reports the violations.',
          tip='Removes or widens whatever is still too thin or too narrow at the end, then solves the corrected design '
              'again. Off: such places are only reported.'),
    Param('auto_shutoff', 'float', 1e-5, label='Pulse shutoff level', unit='1', min=0.0, min_exclusive=True, max=1.0,
          help='em_fdtd_3d only (ignored by the other physics): each forward and adjoint pulse ends once its source '
               'has ended and the field energy in the window is <= auto_shutoff times its peak, or at max_duration. J '
               'and its gradient miss the rest of the ring-down, an error of roughly sqrt(auto_shutoff) times its '
               'share. Typical 1e-4 to 1e-6.',
          tip='Only for the 3D time-domain model: each pulse stops once the field energy has fallen to this fraction '
              'of its peak. Smaller is more accurate and takes longer.'),
    Param('max_duration', 'float', 2e-12, label='Maximum pulse duration', unit='s', min=0.0, min_exclusive=True,
          help='em_fdtd_3d only (ignored by the other physics): upper bound of the simulated time of EACH forward or '
               'adjoint pulse; ending before auto_shutoff logs a warning once (resonant designs: raise it). Typical '
               '1e-12 to 1e-11 s.',
          tip='Only for the 3D time-domain model: the longest simulated time of one pulse.'),
    LIVE_UPDATE_PARAM,
    Param('retune', 'choice', 'none', label='Wavelength of each solve', choices=RETUNE_CHOICES,
          choice_labels=(('none', 'Fixed (the wavelength of the model)'),
                         ('resonance', 'Tuned to the resonance of each design')),
          help="'resonance' (em_fdfd_ez / _hz, em_fdfd_nonlinear with one input channel): every design solved, and in "
               'a robust run each of the eroded, dilated and nominal ones, is solved at the wavelength within '
               'retune_range where its own J peaks, as with a laser tuned to the finished device; generated channels '
               'follow their combination. Right when the laser (or a heater on the device) is tuned after fabrication '
               'and only the peak height matters. Wrong for a device that must work at one fixed wavelength, with '
               'others on the same laser, or for two resonances that must coincide at a given wavelength: keep none, '
               'which makes robust runs lower Q until every scenario covers that wavelength. The gradient is the '
               'plain one at the peak (dJ/d omega = 0 there). Of several peaks the first design takes the one of the '
               'highest J in the range (the log lists them), found by a model of J over the range from 10 to 24 solves '
               'and verified by lower J solved on both sides; later designs follow that peak, about 5 to 15 solves per '
               'scenario and evaluation. When it is gone the highest one is taken and the log says that J jumps. '
               'Without a peak above J at the wavelength of the model the better end of the range is used, with a '
               'warning: the gradient is then that at this fixed wavelength. The highest peak may be a very narrow '
               'line: q_limit keeps those out. Bloch wave vectors, n2 reference wavelengths and material values quoted '
               'at a wavelength stay. Summary optimization: scenario_wavelengths and scenario_linewidths [m] per '
               'physics.',
          tip='Fixed solves every version of the design at the wavelength of the model. Tuned lets each version use '
              'its own resonance, which is right if you can tune the laser to the finished device. Without it, small '
              'fabrication errors move a sharp resonance away and the optimiser can only make it broader.'),
    Param('retune_range', 'float', 1e-8, label='Tuning range', unit='m', min=0.0, min_exclusive=True,
          visible_if=(('retune', ('resonance',)),),
          help='The peak is looked for within the wavelength of the model -+ this. Take the tuning range of the laser, '
               'above the shift the robust edge move causes. A wide range holds several peaks: the first design takes '
               'the highest (see retune).',
          tip='How far the wavelength may move to either side of the one in the model.'),
    Param('objective_scale', 'choice', 'linear', label='Scale of the objective', choices=OBJECTIVE_SCALES,
          choice_labels=(('linear', 'Linear'), ('log', 'Logarithmic')),
          help='log: the optimiser works on ln J, whose slope does not grow with J: for resonant designs, where J '
               'spans decades (conversion grows as Q^2 and more). The best design stays the same, robust mean becomes '
               'the geometric mean, robust worst compares ratios (its sharpness per factor e). Needs J > 0 in every '
               'design solved (no negative weight); a material_cost is taken from J first. tolerance is then the '
               'relative change of J. J is reported in its own unit.',
          tip='Logarithmic helps when the objective can grow by factors of ten or more, as in resonators: each step '
              'then counts as a percentage.'),
    Param('q_limit', 'float', 0.0, label='Quality factor limit', unit='1', min=0.0,
          help='0 = none. > 0 (em_fdfd_ez / _hz / _nonlinear, no eps_xy): the optimiser sees every material with an '
               'extra loss tangent of 1 / q_limit at every channel, so 1 / Q = 1 / Q_design + 1 / q_limit and a '
               'resonance much sharper than the limit gains nothing: smoother steps and designs that tolerate '
               'errors. The loss is taken out of the finished design (before the check of minimum widths), which is '
               'solved again: summary optimization q_limit {limit, objective_with_loss, objective_without_loss}. It '
               'also damps the path between source and objective by about exp(-k n L / q_limit): keep lines close or '
               'the limit well above 2 pi n L / wavelength. History and snapshots before the end include it. Typical '
               '100 to 1e4. Without retune the sharper final resonance may sit beside the wavelength.',
          tip='Keeps the optimiser from building extremely sharp resonances: it works as if the materials absorbed a '
              'little. The extra absorption is removed at the end. 0 switches it off.'),
    Param('starts', 'int', 1, label='Starts of a shape search', unit='1', min=1, max=1000,
          help='shape_region only: number of searches from different start shapes; the best one is the result. The '
               'first start is the present values of the shape parameters, the others are spread over their bounds '
               '(Latin hypercube of start_seed: each parameter takes starts - 1 values, one in each of as many equal '
               'parts of its range), density design regions in the model begin each time from their initial density. '
               'Each start runs as it would alone, with up to max_iterations, one after the other, so the run takes '
               'starts times as long and needs no more memory. A start that fails (a self-crossing outline, J <= 0 with'
               ' the log scale) is left out with a warning. History, snapshots at the end and results are those of the '
               'best; snapshot labels name their start. Summary optimization: starts (one record each: initial, final, '
               'objective_initial, objective, iterations, evaluations, stopped, at_bounds, status), best_start, '
               'start_seed. In a parameter sweep every value runs all its starts. Typical 4-20: a gradient search ends '
               'in the nearest local optimum.',
          tip='How many different start shapes the search tries. It always ends at the best shape near its start, so '
              'several starts make it more likely to find the best one of all. The run takes as many times longer. 1 '
              'only improves the present shape.'),
    Param('start_seed', 'int', 0, label='Random seed of the starts', unit='1', min=0, max=2 ** 31 - 1,
          help='Seed of the start shapes after the first (used with starts > 1): the same seed gives the same starts.',
          tip='Another number gives other random start shapes. Used with more than one start only.'),
)
_DESCRIPTION = (
    'Density-based topology optimisation over the design_region features and shape optimisation over the parameters of '
    'the shape_region features (em_fdfd_ez, em_fdfd_hz, em_fdtd_3d, em_eme_3d; both kinds may run together): '
    'maximises J = the sum of weight * quantity of every adjoint_objective and intensity_objective of every physics '
    '(weight -1 minimises), '
    'each physics at its own wavelength setting '
    '(several physics of one polarisation at different wavelengths share the permittivity arrays: one design region '
    'serves a broadband objective). Densities rho in [0, 1] are filtered, projected and mapped to eps (see '
    'design_region). scipy L-BFGS-B with bounds [0, 1] minimises -J / |J0| (J0 = J of the initial design), or with '
    'volume_limit > 0 the method of moving asymptotes under a largest fill of every design_region (summary '
    'optimization then gives volume_limit {limit, fill_fractions, satisfied}); each '
    'evaluation writes the densities, solves every physics (scipy_splu reuses the previous factor as a GMRES '
    'preconditioner while the design changes little) and takes dJ/d eps from one transposed solve (eps_sensitivity). '
    'The variables of a shape_region are its parameters scaled to [0, 1] between their bounds; dJ/d eps is chained '
    'through the area shares of the cells its outline crosses, and stages, projection and minimum lengths do not '
    'apply. starts > 1 repeats the search from several shapes spread over the bounds and keeps the best; summary '
    "optimization then gives starts, best_start and start_seed, and at_bounds {parameter: 'lower' | 'upper'} names the "
    'shape parameters that end on a bound (also a warning). Stops at max_iterations, the tolerance or '
    '5 x max_iterations evaluations, per continuation stage '
    '(iterations count on across stages, objective_initial is J at the first stage beta). Snapshots: the initial '
    'design (iteration 0) and every accepted iteration, labelled "iteration k: J = <value> W/m" (em_eme, em_eme_3d: no '
    'unit, a power fraction), plus "final: J = ..." when the last evaluated state differs; default stored fields '
    'include '
    '"<physics>.design_density"; afterwards the physics hold the returned design. Each design_region result is J and '
    'its grayness versus iteration; summary optimization {iterations, evaluations, design_cells, objective_initial, '
    'objective_final, continuation_stages, message}; ticks = iterations. Physics: em_fdfd_ez / em_fdfd_hz / '
    'em_fdfd_nonlinear / em_eme / em_eme_3d / em_fdfd_3d / em_fdtd_3d, and heat / electric_currents / '
    'electrostatics on 1D / 2D tensor meshes (steady, '
    'linear: no radiation, nonlinear electrolyte or driven terminals; design_region writes the xx and yy '
    'conductivity / permittivity by SIMP, adjoint_objective is a mean or p-norm of T or V over domains, the gradient '
    'one adjoint solve on the forward system: core.fv_adjoint), and solid_mechanics on triangles / solid_mechanics_3d '
    'on tetrahedra (linear static: design_region scales the stiffness and mass of the drawn material by SIMP or RAMP, '
    'adjoint_objective is the compliance, a mean displacement or a p-norm von Mises stress, the gradient at most one '
    'more solve on the held factor); no couplings or state-dependent material properties. robust mean / worst: '
    'each evaluation solves the eroded, dilated and nominal designs (projection_eta + / - robust_eta_shift, then the '
    'nominal one) and J is their mean or smooth minimum; summary optimization also gives robust, '
    'scenario_objectives {eroded, dilated, nominal} (or {nominal}) of the last evaluation and eta_sensitivities '
    '(dJ/d projection_eta of each design region at the nominal design, region order; also the design_region result '
    'extra eta_sensitivity), with a shape_region also edge_sensitivities (dJ per metre of outward edge shift; nan for '
    'density regions). minimum_width / minimum_gap > 0 add a constrained phase, a measurement of the finished '
    'design and its clean-up; summary optimization then gives length_scale {required_width, required_gap, iterations, '
    'constraint_initial, constraint_final (0 or less: satisfied), passed_before_cleanup, objective_before_cleanup, '
    'cleaned, nominal_before_cleanup (cleaned only), objective_after_cleanup, passed, minimum_width, minimum_gap (inf: '
    'nothing below 3 x the longest requested length), resolution (one cell: a length passes from the requested one '
    'minus this), n_violations, grayness}; objective_final is J of the design the solvers hold (cleaned: the nominal J '
    'of the 0 / 1 design) and the design_region results list the violations. export_layout(design=...) writes the '
    'finished design to GDSII / DXF / SVG. The gradient is exact for '
    'the discrete model except on source, port and objective lines (keep design regions off them); mu_r of design '
    'cells is not optimised, sigma_e and poles only with sigma_e_min / sigma_e_max or void_material / solid_material '
    'of a design_region. retune resonance, objective_scale log and q_limit (em_fdfd_ez / _hz / _nonlinear; log: every '
    'physics) are for resonant designs: see the settings. em_fdfd_nonlinear: design_region writes eps_r, eps_xx, '
    'eps_yy; objectives of its channels; the adjoint is one transposed solve per channel in reverse order (undepleted) '
    'or the transposed fixed point by GMRES (pump_depleted; no free carriers, and iteration_method newton with a chi3 '
    'medium); the strength of a chi2_medium / chi3_medium follows the density with its design_response, and '
    'poling_design makes the domain sign of chi2 media a design (densities per strip or cell, no permittivity, no '
    'minimum lengths; default stored field "<physics>.poling"). em_eme (polarization ez or hz, section_tolerance 0): '
    'design_region (ez: eps_r; hz: eps_xx, eps_yy) and port power fraction objectives (unit 1); each evaluation '
    're-solves the changed sections, dJ/d eps from the cascade adjoint (exact for n_modes 0). em_eme_3d '
    '(section_tolerance 0, no eme_periodic of several periods): design_region per cell or per column along y '
    '(extrude_axis y: a mask in the zx plane, the plane of a chip whose guides run along z) and shape_region outlines '
    'in the zx plane; port power fractions (unit 1); the gradient is exact for any n_modes: on top of the changed '
    'mode solves one factorisation and some tens of block solves per design section, whatever the number of variables; '
    'the design keeps off the first and last z layer. em_fdfd_3d (tetrahedra, Nedelec FEM): design_region per '
    'element (eps_r, eps_xx, eps_yy), port_power (W) and field_intensity objectives '
    'at their design wavelengths; each evaluation refreshes the design elements\' mass blocks of the kept assembly, '
    'refactorises and takes dJ/d eps from one adjoint solve on that factor per design wavelength (sparse_direct, no '
    'Bloch phase or beam_envelope). em_fdtd_3d: design_region per cell (or per column, extrude_axis z), objectives = '
    "the launched mode's power fraction in the mode of a mode_monitor (unit 1) at a list of wavelengths; one "
    'evaluation is one forward pulse and one adjoint pulse per output port and direction, for every wavelength '
    'together, each from zero fields until auto_shutoff or max_duration; the gradient is that of the discrete '
    'model up to the cut-off ring-down and single precision. A cancel inside a pulse returns to the last solved '
    'design.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the iteration limit over every stage and the evaluation limit
    (the initial design + maxfun per stage; each a forward and an adjoint solve, line-search trials included) and the
    scenarios (designs solved) per evaluation: 3 in a robust run. A minimum width / gap adds its iterations and the
    solves of the best and the cleaned design; a volume limit takes one evaluation per iteration (MMA) and
    the return to the best one per stage. Several starts multiply all of this, and the best is solved again. The solves
    that tune a design (retune) are counted by the physics (em.resonance_tuning.driven_solves). max_duration: the
    longest simulated time of a pulse (em_fdtd_3d)."""
    iterations, stages = int(values['max_iterations']), int(values['continuation_stages'])
    starts = int(values['starts'])
    limited = values['minimum_width'] > 0.0 or values['minimum_gap'] > 0.0
    extra = int(values['length_scale_iterations']) + 2 if limited else 0
    per_stage = iterations + 2 if values['volume_limit'] > 0.0 else _EVALUATIONS_PER_ITERATION * iterations
    return {'iterations': starts * iterations * stages + extra, 'starts': starts,
            'evaluations': starts * (1 + stages * per_stage) + (starts > 1) + extra,
            'scenarios': len(_ROBUST_SHIFT_SIGNS[values['robust']]),
            'max_duration': float(values['max_duration'])}


def _length_scale_selftests():
    from .selftests_length_scale import LENGTH_SCALE_SELFTEST_CASES
    return LENGTH_SCALE_SELFTEST_CASES


def _shape_design_selftests():
    from .selftests_shape_design import SHAPE_DESIGN_SELFTEST_CASES
    return SHAPE_DESIGN_SELFTEST_CASES


def register(registry):
    """Register the 'optimization' StudyType (no background study)."""
    registry.register_selftests(_length_scale_selftests)
    registry.register_selftests(_shape_design_selftests)
    registry.register_study(StudyType(
        STUDY_NAME, 'Optimization',
        summary='Changes the material of the design regions cell by cell, or the outline of a shape through a few '
                'parameters, to maximise the optimisation objectives of a '
                'wave model (frequency domain, or 3D time domain), for example the power reaching an output '
                'waveguide, or of a steady heat or electrical model, for example the temperature of a hot spot.',
        description=_DESCRIPTION, params=_OPTIMIZATION_PARAMS, run=_run_optimization,
        validate=_validate_optimization, default_stored_fields=_default_stored_fields, time_counts=_time_counts,
        solver_protocols=(HarmonicAdjointSolver, DesignAdjointSolver)))
