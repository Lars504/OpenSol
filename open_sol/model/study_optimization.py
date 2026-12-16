"""The 'optimization' StudyType (C7): density topology optimisation of the design_region features of the em_fdfd_* /
em_eme / em_fdfd_nonlinear / em_fdfd_3d (tetrahedra) physics and the steady diffusion physics (heat, electric_currents,
electrostatics: core.fv_adjoint), maximising J = the sum of their adjoint_objective terms by scipy L-BFGS-B on the
adjoint gradient."""
import math

import numpy as np

from ..core.iteration_log import IterationStream, record as iteration_record
from .schema import OPTIMIZATION_STUDY, Issue, Param, StudyType, feature_path
from .solver_hooks import AdjointSolver, DesignAdjointSolver, HarmonicAdjointSolver
from .study import (LIVE_UPDATE_PARAM, Cancelled, LogEvent, _count_progress, _LiveFeed, _log_solve_summaries,
                    _scipy_issues, _SnapshotRecorder, _SolverWarnings, _StageProgress, run_clock)

STUDY_NAME = OPTIMIZATION_STUDY
_DESIGN_FEATURE = 'design_region'          # = physics.em.definition_design feature type (em_eme, nlfd, diffusion too)
_OBJECTIVE_FEATURE = 'adjoint_objective'   # = physics.em.definition_adjoint / eme / model.definition_diffusion_design
_PHYSICS_TEXT = ('em_fdfd_ez / em_fdfd_hz / em_fdfd_nonlinear / em_eme / em_fdfd_3d (tetrahedra) / heat / '
                 'electric_currents / electrostatics')

_EVALUATIONS_PER_ITERATION = 5             # L-BFGS-B maxfun = this x max_iterations (line-search trials included)
_OBJECTIVE_FLOOR = 1e-30                   # |J| (W/m, em_eme 1) of the initial design below it leaves J unscaled
# robust optimization: each evaluation solves the design at projection_eta + shift (eroded), - shift (dilated) and the
# nominal eta, in that order (the solvers end on the nominal design, which snapshots and results show)
ROBUST_CHOICES = ('none', 'mean', 'worst')
_ROBUST_SHIFT_SIGNS = {'none': (0.0,), 'mean': (1.0, -1.0, 0.0), 'worst': (1.0, -1.0, 0.0)}
_SCENARIO_NAMES = {1.0: 'eroded', -1.0: 'dilated', 0.0: 'nominal'}


def _objective_unit_text(solvers):
    """' <unit>' of J when every physics declares one objective_unit ('W/m' FDFD, 'K' heat, 'V' potentials; '' for
    '1', em_eme power fractions), ' (mixed units)' when they differ (J is then their weighted sum)."""
    units = {getattr(solver, 'objective_unit', 'W/m') for solver in solvers.values()}
    if len(units) > 1:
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


class _DesignProblem:
    """J and dJ/d densities of every design region: writes the densities, solves every physics at its wavelength
    setting and chains dJ/d eps of every physics reading a region's arrays back to that region's densities."""

    def __init__(self, session, solvers, max_iterations, recorder, live, emit, control, service, robust='none',
                 eta_shift=0.0, robust_sharpness=20.0):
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
        self.offsets = np.concatenate(([0], np.cumsum([region.n_cells for region in self.regions]))).astype(int)
        self.written_arrays = tuple(sorted({name for region in self.regions for name in region.array_names}))
        self.max_iterations = max_iterations
        if robust not in ROBUST_CHOICES:
            raise ValueError(f"robust must be one of {', '.join(ROBUST_CHOICES)}, got {robust!r}")
        self.robust = robust
        self.eta_shift = float(eta_shift)
        self.robust_sharpness = float(robust_sharpness)
        self.nominal_etas = [region.map.projection_eta for region in self.regions]
        self.shift_signs = _ROBUST_SHIFT_SIGNS[robust]
        if robust != 'none':
            if not self.eta_shift > 0.0:
                raise ValueError(f'robust {robust!r} needs robust_eta_shift > 0, got {eta_shift!r}')
            for region, eta in zip(self.regions, self.nominal_etas):
                if region.map.projection_beta == 0.0:
                    raise ValueError(f'robust {robust!r} needs projection_beta > 0 on every design region: without '
                                     'a projection the eroded and dilated designs equal the nominal one')
                if not (eta - self.eta_shift >= 0.0 and eta + self.eta_shift <= 1.0):
                    raise ValueError(f'robust_eta_shift {self.eta_shift:g} moves projection_eta {eta:g} out of '
                                     '[0, 1]: lower the shift or move projection_eta toward 0.5')
        self.robust_normaliser = None   # KS soft-min scale: max |J| over the scenarios of the first evaluation
        self.scenario_objectives = {}   # {scenario name: J} of the last evaluation
        self.recorder, self.live, self.emit = recorder, live, emit
        self.control, self.service = control, service
        self.solver_warnings = _SolverWarnings(solvers, emit)
        self.unit_text = _objective_unit_text(solvers)   # ' W/m' or '' after J in labels and log lines
        self.scale = 1.0              # 1 / |J| of the initial design (L-BFGS-B sees an O(1) objective)
        self.iteration = 0            # accepted L-BFGS-B iterations
        self.n_evaluations = 0
        self.last = None              # (densities, J, dJ/d densities) of the state the solvers hold
        self.snapshot_current = False   # the last snapshot shows the state the solvers hold
        self.wall_start = run_clock()
        self.iteration_stream = IterationStream(
            'study/optimization', ', '.join(solvers), 'improving the design (the material in the design regions)',
            'L-BFGS-B on the adjoint gradient', f'objective J{self.unit_text}, higher is better', log_y=False,
            solve_label='optimization')

    @property
    def n_cells(self):
        return int(self.offsets[-1])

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
        try:
            for sign in self.shift_signs:   # the nominal threshold last: the solvers end on the nominal design
                for index, region in enumerate(self.regions):
                    if self.robust != 'none':
                        region.set_projection_eta(self.nominal_etas[index] + sign * self.eta_shift)
                    region.set_density(densities[self.offsets[index]:self.offsets[index + 1]])
                objective, eps_gradients = self._solve_written_design()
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
        finally:   # a failed or cancelled scenario leaves no shifted threshold behind
            for region, eta in zip(self.regions, self.nominal_etas):
                region.set_projection_eta(eta)
        for region, eps_gradient in zip(self.regions, eps_gradients):   # the nominal scenario's dJ/d eps
            region.eta_sensitivity = region.eta_gradient(eps_gradient)
        self.scenario_objectives = {_SCENARIO_NAMES[sign]: value for sign, value in zip(self.shift_signs, objectives)}
        objective, gradient = self._combined(objectives, gradients)
        self.n_evaluations += 1
        self.last = (np.array(densities, dtype=np.float64), objective, gradient)
        self.snapshot_current = False
        self.solver_warnings.check()
        self._progress(f'Iteration {self.iteration + 1}, evaluation {self.n_evaluations}: J = '
                       f'{objective:.6g}{self.unit_text}{self.scenario_text()}')
        self.live.update()
        return objective, gradient

    def _solve_written_design(self):
        """(J, [dJ/d eps per design cell of each region]) of the densities the regions wrote: every physics solved
        and its eps sensitivity (one transposed solve per channel when it has objectives) gathered per region."""
        for solver in self.solvers.values():
            solver.materials_changed(self.written_arrays)
        objective = 0.0
        eps_gradients = [np.zeros(region.n_cells) for region in self.regions]
        for name, solver in self.solvers.items():
            if name in self.omegas:
                solver.solve_harmonic(self.omegas[name])
            else:
                solver.solve_design()
            sensitivity = solver.eps_sensitivity()
            objective += sensitivity.objective
            materials = self.mesh_materials[name]
            for array_name, cell_gradient in sensitivity.cell_gradients.items():
                for index, region in enumerate(self.regions):
                    if array_name in region.array_names and self.region_materials[index] is materials:
                        eps_gradients[index] += region.gather(cell_gradient)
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
            largest = float(np.max(np.abs(objectives)))
            self.robust_normaliser = largest if largest > _OBJECTIVE_FLOOR else 1.0
        sharpness = self.robust_sharpness / self.robust_normaliser if self.robust == 'worst' else 0.0
        return robust_combination(self.robust, objectives, gradients, sharpness)

    def scenario_text(self):
        """'' (robust 'none') or ' (eroded a, dilated b, nominal c)' of the last evaluation."""
        if self.robust == 'none' or not self.scenario_objectives:
            return ''
        parts = ', '.join(f'{name} {value:.6g}' for name, value in self.scenario_objectives.items())
        return f' ({parts})'

    def scaled(self, densities):
        """scipy objective: (-J scale, -dJ/d densities scale) (L-BFGS-B minimises)."""
        objective, gradient = self.evaluate(np.asarray(densities, dtype=np.float64))
        return -self.scale * objective, -self.scale * gradient

    def accept(self, densities):
        """L-BFGS-B iteration callback: the accepted iterate (solved again only if the last trial was elsewhere)."""
        objective, _ = self.evaluate(np.asarray(densities, dtype=np.float64))
        self.iteration += 1
        self.record(objective)

    def record(self, objective):
        """History point of every region and one snapshot labelled 'iteration k: J = ...' (+ ' W/m' unless em_eme)."""
        for region in self.regions:
            region.record(self.iteration, objective)
        iteration_record(self.iteration_stream, self.iteration, objective)
        self.recorder.record(label=f'iteration {self.iteration}: J = {objective:.6g}{self.unit_text}')
        self.snapshot_current = not self.recorder.full
        self.emit(LogEvent('info', f'optimization iteration {self.iteration}: J = {objective:.6g}{self.unit_text}'
                                   f'{self.scenario_text()} ({self.n_evaluations} evaluations)'))

    def _progress(self, message):
        self.emit(_count_progress(self.runner, min(self.iteration / self.max_iterations, 1.0), self.iteration,
                                  self.wall_start, message, 'iteration'))


def _design_solvers(runner):
    """{name: solver} of every physics; ValueError unless each has an adjoint sensitivity (FDFD, 2D EME, NLFD or a
    2D diffusion physics), nothing couples them and at least one has a design region."""
    for name, solver in runner.physics.items():
        if not isinstance(solver, AdjointSolver):
            raise ValueError(f"physics '{name}' has no adjoint sensitivity: an optimization study runs {_PHYSICS_TEXT} "
                             'physics only (diffusion physics on 1D / 2D tensor meshes)')
    if runner.couplings:
        raise ValueError(f"'{runner.couplings[0].name}' couples physics or rewrites materials, which an optimization "
                         'study does not support (it would overwrite the design permittivity or need its own '
                         'gradient): remove couplings and state-dependent material properties')
    if not any(solver.design_regions for solver in runner.physics.values()):
        raise ValueError(f'no {_DESIGN_FEATURE} feature: add one to an {_PHYSICS_TEXT} physics')
    return dict(runner.physics)


def _run_optimization(session, values, emit, control, service):
    """Solve the initial design, then per continuation stage (projection beta raised toward the design_region values)
    L-BFGS-B over every design density (bounds [0, 1]) maximising J with one snapshot and history point per accepted
    iteration; the solvers end on the returned design."""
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
    problem = _DesignProblem(session, solvers, max_iterations * stages, recorder, live, stage_emit, control, service,
                             robust=values['robust'], eta_shift=values['robust_eta_shift'],
                             robust_sharpness=values['robust_sharpness'])
    final_betas = [region.map.projection_beta for region in problem.regions]
    stage_text = f' in each of {stages} beta-continuation stages' if stages > 1 else ''
    robust_text = (f"; robust '{problem.robust}' over projection_eta -/+ {problem.eta_shift:g} (3 solves per "
                   'evaluation)' if problem.robust != 'none' else '')
    emit(LogEvent('info', f'Optimization study: {problem.n_cells} design cells in {len(problem.regions)} design '
                          f'region(s), L-BFGS-B up to {max_iterations} iterations{stage_text}{robust_text}; physics '
                          f"{', '.join(solvers)}"))
    status, stage_messages = 'completed', []
    initial_objective = final_objective = float('nan')
    try:
        densities = problem.initial_densities()
        for stage in range(stages):
            if stages > 1:
                beta_factor = values['beta_growth'] ** (stage + 1 - stages)   # the last stage = the feature beta
                for region, final_beta in zip(problem.regions, final_betas):
                    region.set_projection_beta(final_beta * beta_factor)
                problem.last = None   # equal densities now map to another eps: re-solve
                emit(LogEvent('info', f'continuation stage {stage + 1}/{stages}: projection beta = {beta_factor:.4g} '
                                      'x the design_region projection_beta'))
            if stage == 0:
                initial_objective, _ = problem.evaluate(densities)
                _log_solve_summaries(solvers, emit, ' (initial design)')
                if abs(initial_objective) > _OBJECTIVE_FLOOR:
                    problem.scale = 1.0 / abs(initial_objective)
                else:
                    emit(LogEvent('warning', f'J of the initial design is {initial_objective:.3g}{problem.unit_text}: '
                                             'the objective is not scaled, and a zero gradient leaves the design '
                                             'unchanged'))
                problem.record(initial_objective)
            else:   # the stage start at its beta (L-BFGS-B's first call reuses it: no extra solve)
                problem.evaluate(densities)
            result = scipy.optimize.minimize(
                problem.scaled, densities, jac=True, method='L-BFGS-B',
                bounds=scipy.optimize.Bounds(np.zeros(problem.n_cells), np.ones(problem.n_cells)),
                callback=problem.accept,
                options={'maxiter': max_iterations, 'maxfun': _EVALUATIONS_PER_ITERATION * max_iterations,
                         'ftol': values['tolerance'], 'gtol': 0.0})
            densities = np.asarray(result.x, dtype=np.float64)
            stage_messages.append(f'stage {stage + 1}: {result.message}' if stages > 1 else str(result.message))
        final_objective, _ = problem.evaluate(densities)   # no solve when current
        emit(LogEvent('info', f'L-BFGS-B stopped after {problem.iteration} iteration(s), {problem.n_evaluations} '
                              f"evaluations: {'; '.join(stage_messages)}; J {initial_objective:.6g} -> "
                              f'{final_objective:.6g}{problem.unit_text}'))
    except Cancelled:
        status = 'cancelled'
        if problem.last is not None:
            final_objective = problem.last[1]
    message = '; '.join(stage_messages)
    if not problem.snapshot_current and problem.last is not None:   # the state differs from the last snapshot
        recorder.record(final=True, label=f'final: J = {problem.last[1]:.6g}{problem.unit_text}')
    live.update(final=True)
    _log_solve_summaries(solvers, emit, ' (last evaluation)')
    return {'status': status, 'ticks': problem.iteration, 'tick_unit': 'iteration', 't_end': runner.t,
            'optimization': {'iterations': problem.iteration, 'evaluations': problem.n_evaluations,
                             'design_cells': problem.n_cells, 'objective_initial': initial_objective,
                             'objective_final': final_objective, 'continuation_stages': stages,
                             'robust': problem.robust, 'scenario_objectives': dict(problem.scenario_objectives),
                             'eta_sensitivities': [region.eta_sensitivity for region in problem.regions],
                             'message': message}}


def _validate_optimization(vctx, values):
    """Errors without scipy, without an enabled design_region or adjoint_objective feature, and for enabled
    couplings."""
    issues = _scipy_issues(STUDY_NAME, 'L-BFGS-B')
    enabled_types = {feature.type for physics in vctx.spec.physics for feature in physics.features if feature.enabled}
    for feature_type, role in ((_DESIGN_FEATURE, 'the cells it may change'), (_OBJECTIVE_FEATURE, 'what it maximises')):
        if feature_type not in enabled_types:
            issues.append(Issue('error', ('study',), f'the optimization study needs an enabled {feature_type} feature '
                                                     f'on an {_PHYSICS_TEXT} physics ({role})'))
    for coupling in vctx.spec.couplings:
        if coupling.enabled:
            issues.append(Issue('error', ('coupling', coupling.name), 'an optimization study runs its physics '
                                                                      'uncoupled: disable this coupling'))
    if values['continuation_stages'] > 1 and not any(
            feature.enabled and feature.type == _DESIGN_FEATURE and feature.params.get('projection_beta', 0.0) != 0.0
            for physics in vctx.spec.physics for feature in physics.features):
        issues.append(Issue('info', ('study',), 'continuation_stages > 1 has no effect: no design_region sets a '
                                                'projection_beta > 0 (the stages only scale it)'))
    if values['robust'] != 'none':
        issues += _robust_issues(vctx, values)
    return issues


def _plain_number(value):
    """float of a literal number, None for an expression (its value is checked at run time)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _robust_issues(vctx, values):
    """Errors for a robust run whose shift is not positive, a design_region without projection (the scenarios would
    be equal) or a projection_eta the shift moves out of [0, 1]."""
    shift = values['robust_eta_shift']
    if not shift > 0.0:
        return [Issue('error', ('study',), f"robust '{values['robust']}' needs robust_eta_shift > 0")]
    issues = []
    for physics in vctx.spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type == _DESIGN_FEATURE):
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


def _default_stored_fields(spec):
    """'<physics>.design_density' of every physics with an enabled design_region (snapshots keep the design)."""
    return [f'{physics.name}.design_density' for physics in spec.physics
            if any(feature.enabled and feature.type == _DESIGN_FEATURE for feature in physics.features)]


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
    Param('robust', 'choice', 'none', label='Robust design', choices=ROBUST_CHOICES,
          choice_labels=(('none', 'Off (nominal design only)'), ('mean', 'Average of thinner, nominal and thicker'),
                         ('worst', 'Worst of thinner, nominal and thicker')),
          help="Fabrication-robust objective over projection thresholds (Wang, Lazarov, Sigmund 2011): 'none' "
               "optimises the nominal design; 'mean' and 'worst' solve each evaluation three times, at "
               'projection_eta + robust_eta_shift (eroded), - shift (dilated) and the nominal eta, and maximise the '
               "mean or a smooth minimum (Kreisselmeier-Steinhauser, robust_sharpness) of the three J. Needs "
               'projection_beta > 0 on every design_region and eta -/+ shift inside [0, 1]. Triples the cost per '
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
    Param('robust_sharpness', 'float', 20.0, label='Worst-case sharpness', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('robust', ('worst',)),),
          help="robust 'worst': p of the smooth minimum m - log(mean exp(-p (J_s - m) / N)) N / p, N = max |J_s| of "
               'the first evaluation; it lies between the worst and the mean of the three, within about N log(3) / p '
               'of the worst. Larger: closer to the true minimum but a less smooth objective; typical 10-50.',
          tip='How strictly the worst version counts: larger follows the worst one more closely, smaller averages '
              'more.'),
    LIVE_UPDATE_PARAM,
)
_DESCRIPTION = (
    'Density-based topology optimisation over the design_region features: maximises J = the sum of weight * quantity '
    'of every adjoint_objective of every physics (weight -1 minimises), each physics at its own wavelength setting '
    '(several physics of one polarisation at different wavelengths share the permittivity arrays: one design region '
    'serves a broadband objective). Densities rho in [0, 1] are filtered, projected and mapped to eps (see '
    'design_region). scipy L-BFGS-B with bounds [0, 1] minimises -J / |J0| (J0 = J of the initial design); each '
    'evaluation writes the densities, solves every physics (scipy_splu reuses the previous factor as a GMRES '
    'preconditioner while the design changes little) and takes dJ/d eps from one transposed solve (eps_sensitivity). '
    'Stops at max_iterations, the tolerance or 5 x max_iterations evaluations, per continuation stage (iterations '
    'count on across stages, objective_initial is J at the first stage beta). Snapshots: the initial design '
    '(iteration 0) and every accepted iteration, labelled "iteration k: J = <value> W/m" (em_eme: no unit, a power '
    'fraction), plus "final: J = ..." when the last evaluated state differs; default stored fields include '
    '"<physics>.design_density"; afterwards the physics hold the returned design. Each design_region result is J and '
    'its grayness versus iteration; summary optimization {iterations, evaluations, design_cells, objective_initial, '
    'objective_final, continuation_stages, message}; ticks = iterations. Physics: em_fdfd_ez / em_fdfd_hz / '
    'em_fdfd_nonlinear / em_eme, and heat / electric_currents / electrostatics on 1D / 2D tensor meshes (steady, '
    'linear: no radiation, nonlinear electrolyte or driven terminals; design_region writes the xx and yy '
    'conductivity / permittivity by SIMP, adjoint_objective is a mean or p-norm of T or V over domains, the gradient '
    'one adjoint solve on the forward system: core.fv_adjoint); no couplings or state-dependent material properties. robust mean / worst: '
    'each evaluation solves the eroded, dilated and nominal designs (projection_eta + / - robust_eta_shift, then the '
    'nominal one) and J is their mean or smooth minimum; summary optimization also gives robust, '
    'scenario_objectives {eroded, dilated, nominal} (or {nominal}) of the last evaluation and eta_sensitivities '
    '(dJ/d projection_eta of each design region at the nominal design, region order; also the design_region result '
    'extra eta_sensitivity). The gradient is exact for '
    'the discrete model except on source, port and objective lines (keep design regions off them); sigma_e, poles '
    'and mu_r of design cells are not optimised. em_fdfd_nonlinear: design_region writes eps_r, eps_xx, eps_yy; '
    'objectives of its channels; the adjoint is one transposed solve per channel in reverse order (undepleted) or the '
    'transposed fixed point by GMRES (pump_depleted; no free carriers, and iteration_method newton with a chi3 '
    'medium); chi2 / chi3 tensors and poling stay fixed. em_eme (polarization ez or hz, section_tolerance 0): '
    'design_region (ez: eps_r; hz: eps_xx, eps_yy) and port power fraction objectives (unit 1); each evaluation '
    're-solves the changed sections, dJ/d eps from the cascade adjoint (exact for n_modes 0). em_fdfd_3d (tetrahedra, '
    'Nedelec FEM): design_region per element (eps_r, eps_xx, eps_yy), port_power (W) and field_intensity objectives '
    'at their design wavelengths; each evaluation refreshes the design elements\' mass blocks of the kept assembly, '
    'refactorises and takes dJ/d eps from one adjoint solve on that factor per design wavelength (sparse_direct, no '
    'Bloch phase or beam_envelope).')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the iteration limit over every stage and the evaluation limit
    (the initial design + maxfun per stage; each a forward and an adjoint solve, line-search trials included) and the
    scenarios (designs solved) per evaluation: 3 in a robust run."""
    iterations, stages = int(values['max_iterations']), int(values['continuation_stages'])
    return {'iterations': iterations * stages, 'evaluations': 1 + stages * _EVALUATIONS_PER_ITERATION * iterations,
            'scenarios': len(_ROBUST_SHIFT_SIGNS[values['robust']])}


def register(registry):
    """Register the 'optimization' StudyType (no background study)."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Optimization',
        summary='Changes the material of the design regions cell by cell to maximise the optimisation objectives of a '
                'frequency-domain wave model, for example the power reaching an output waveguide, or of a steady heat '
                'or electrical model, for example the temperature of a hot spot.',
        description=_DESCRIPTION, params=_OPTIMIZATION_PARAMS, run=_run_optimization,
        validate=_validate_optimization, default_stored_fields=_default_stored_fields, time_counts=_time_counts,
        solver_protocols=(HarmonicAdjointSolver, DesignAdjointSolver)))
