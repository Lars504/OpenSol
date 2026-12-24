"""The volume limit of an optimization study (parameter volume_limit): the fill fraction of every density design region
as a constraint of the method of moving asymptotes, and the constrained ascent it shares with the minimum width / gap
phase of study_optimization."""
import math

import numpy as np

from ..core.design_density import POLING_FEATURE, POLING_LENGTHS_TEXT
from ..core.iteration_log import IterationStream, record as iteration_record
from ..core.mma import MovingAsymptotes
from .schema import Issue, feature_path

VOLUME_MOVE = 0.2             # largest density change per iteration
VOLUME_FEASIBLE = 1e-3        # relative excess over the limit counted as satisfied
_QUIET_ITERATIONS = 3         # feasible iterations in a row with |change of J| below the tolerance that stop it
_REGION_TEXT = ('volume_limit bounds the filled share of density design regions; {} has none: set it to 0 or disable '
                'the region')
_SHAPE_TEXT, _POLING_TEXT = (_REGION_TEXT.format(name) for name in ('a shape_region', 'a poling_design'))


def constrained_ascent(problem, densities, constraints, *, move, feasible, tolerance, max_iterations, describe, report):
    """(best densities, violation of every iterate) of up to max_iterations MMA steps from `densities` that raise J of
    a study_optimization._DesignProblem: the feasible design of the highest J, else the one that violates least.
    constraints(densities) -> (values g <= 0 (m,), gradients (m, n), violation: `feasible` or less counts as satisfied);
    describe(violation): text for the log line; report(step, violation): the iteration stream."""
    history = []
    steps = MovingAsymptotes(np.zeros(problem.n_cells), np.ones(problem.n_cells), move=move)
    densities = np.clip(densities, 0.0, 1.0)
    best_rank = best = None
    previous, quiet = math.nan, 0
    for step in range(max_iterations + 1):
        objective, gradient = problem.evaluate(densities)
        values, gradients, violation = constraints(densities)
        history.append(violation)
        if step:
            problem.iteration += 1
            problem.record(objective, describe(violation))
        report(step, violation)
        satisfied = violation <= feasible
        rank = (0, -objective) if satisfied else (1, violation)
        if best is None or rank < best_rank:
            best_rank, best = rank, densities.copy()
        change = abs(objective - previous) * problem.scale   # NaN at the first point: not quiet
        previous = objective
        quiet = quiet + 1 if satisfied and change <= tolerance else 0
        if quiet >= _QUIET_ITERATIONS or step == max_iterations:
            break
        densities = steps.step(densities, -problem.scale * gradient, values, gradients)
    return best, history


class VolumeLimit:
    """fill fraction <= limit on every design region of a _DesignProblem: g = fill / limit - 1, the fill
    (volume-weighted mean of the filtered, projected density) at the nominal threshold, also in robust runs."""

    def __init__(self, problem, limit):
        self.problem, self.limit = problem, float(limit)
        if not 0.0 < self.limit <= 1.0:
            raise ValueError(f'volume_limit must lie in (0, 1], got {limit!r}')
        for region in problem.regions:
            if region.has_outline:
                raise ValueError(_SHAPE_TEXT)
            if region.lengths_refusal == POLING_LENGTHS_TEXT:
                raise ValueError(_POLING_TEXT)
        self.stream = IterationStream(
            'study/volume_limit', ', '.join(problem.solvers), 'keeping the material use below its limit',
            'method of moving asymptotes', 'largest relative excess over the volume limit (0 or less: satisfied)',
            log_y=False)

    def evaluate(self, densities) -> tuple:
        """(g (m,), dg/d densities (m, n)), one row per region."""
        values, rows = [], np.zeros((len(self.problem.regions), densities.size))
        for index, (region, part) in enumerate(self.problem.region_slices()):
            values.append(region.map.fill_fraction(densities[part]) / self.limit - 1.0)
            rows[index, part] = region.map.fill_gradient(densities[part]) / self.limit
        return np.asarray(values), rows

    def _constraints(self, densities):
        values, rows = self.evaluate(densities)
        return values, rows, float(values.max())

    def optimise(self, densities, max_iterations, tolerance) -> tuple:
        """(best densities, stop message) of one continuation stage."""
        first = self.problem.iteration
        best, history = constrained_ascent(
            self.problem, densities, self._constraints, move=VOLUME_MOVE, feasible=VOLUME_FEASIBLE,
            tolerance=tolerance, max_iterations=max_iterations,
            describe=lambda violation: f', volume limit exceeded by {100.0 * max(violation, 0.0):.3g} %',
            report=lambda step, violation: iteration_record(self.stream, first + step, violation))
        converged = len(history) - 1 < max_iterations
        return best, ('J changed by less than the tolerance' if converged else 'iteration limit reached')

    def summary(self, densities) -> dict:
        """The 'volume_limit' entry of the run summary for the finished densities."""
        fills = [region.map.fill_fraction(densities[part]) for region, part in self.problem.region_slices()]
        return {'limit': self.limit, 'fill_fractions': fills,
                'satisfied': max(fills) <= self.limit * (1.0 + VOLUME_FEASIBLE)}


def volume_issues(vctx, shape_feature) -> list:
    """Validation errors of a volume_limit > 0: regions without a density."""
    refused = {shape_feature: _SHAPE_TEXT, POLING_FEATURE: _POLING_TEXT}
    return [Issue('error', feature_path(physics, feature), refused[feature.type])
            for physics in vctx.spec.physics for feature in physics.features
            if feature.enabled and feature.type in refused]
