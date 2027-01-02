"""Latent heat of a transient heat step: the smoothed melting curve and the solver of its implicit-Euler step on every
mesh, for any step length and any width of the melting interval (settle_phase_step)."""
# Each phase row i (a cell, a node) keeps the energy c_i u_i + l_i alpha(u_i): the capacity and the latent heat of that
# row alone (lumped), so the step
#     F(u) = A u - b + l (alpha(u) - alpha_n) = 0        [W], A: conduction + losses + capacity / dt, without latent heat
# is the minimum of one convex function, J(u) = u A u / 2 - b u + sum l_i (int alpha du - alpha_n u_i), for symmetric A.
# |F| is no measure of the distance to it: alpha is nearly a jump, so a row that melts changes F by its whole latent heat
# and a search that wants |F| to fall allows steps of a few rows only. Every step here lowers J:
#   1. a sweep: each row takes the T that balances it while its neighbours stand still, with sum_j |A_ij| as its
#      diagonal (that majorises A, so J falls whatever the mesh, obtuse triangles included). It starts and ends melting
#      row by row, where a linearisation sees only one side of the jump, and alone it would already converge, slowly.
#   2. a Newton step (one linear solve with l alpha' on the diagonal), followed along two paths: the temperatures in a
#      straight line, and the energies in a straight line (a row then passes through the interval instead of jumping over
#      it). On each, half steps are tried as long as they lower J; the lower of the two is taken.
# Where a front crosses hundreds of rows in a step and the interval is very narrow, 16 solves may not do: then the front
# is found for a wide interval first, and for ten times narrower ones from there.
# With an unsymmetric A (heat in fluids) there is no J: the same work integral along the step takes its place.
import math
from dataclasses import dataclass, replace
from typing import Any

from ...core.backend import array_module_of, to_host

PHASE_MAX_ITERATIONS = 60     # linear solves of one step; steps that melt most of a body in one go take 10 to 20
# A step is settled when its missing heat (the sum of |F| dt, a bound of the error of all energies together: the step
# is a contraction in that norm) is below this share of the heat all rows store or release in the step.
PHASE_TOLERANCE = 1e-8
# The missing heat of the run so far, as a share of the heat exchanged so far, above which an unsettled step is
# reported: 1e-3 is far below the error of an implicit-Euler step that melts anything (several %), and far above what the
# rounding of a single-precision solver leaves (1e-7 to 1e-5).
PHASE_REPORTED_SHARE = 1e-3
# ... or what is missing is the rounding of F itself, this share of the terms F is the difference of: a body at rest
# exchanges nothing to compare with
_ROUNDING = 1e-14
_MIN_STEP_SCALE = 2.0 ** -12  # shortest step along a path
_GOOD_STEP = 0.1              # a step that cuts the missing heat to this share is taken without looking at J
_DIRECT_SOLVES = 16           # linear solves on the interval as it is, before wider ones are tried
_STAGE_FACTOR = 0.1           # ... each this much narrower than the one before
_STAGE_TOLERANCE = 1e-2       # ... and solved to this share of the exchanged heat
_STALLED_ROUNDS = 4           # rounds at the rounding of the linear solver that no longer halve the missing heat


def phase_fraction(temperature, centre, width, xp) -> tuple:
    """(liquid fraction alpha, d alpha / dT [1/K]) of the smoothed phase change: alpha = 3 s^2 - 2 s^3 with
    s = clip((T - T_pc) / dT + 1/2, 0, 1) (0 below T_pc - dT / 2, 1 above T_pc + dT / 2, C1 at both ends)."""
    s = xp.clip((temperature - centre) / width + 0.5, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / width


@dataclass
class PhaseRows:
    """The rows of a step that take latent heat, all float64 [u: the rise T - T0 of the flat unknown]."""
    rows: Any       # positions in the unknown
    capacity: Any   # c: lumped capacity / dt [W/K]
    latent: Any     # l: lumped latent heat / dt [W]
    centre: Any     # T_pc - T0 [K]
    width: Any      # dT [K]

    def fraction(self, rise) -> tuple:
        return phase_fraction(rise, self.centre, self.width, array_module_of(rise))

    def fraction_integral(self, rise):
        """int alpha du up to `rise` [K]."""
        xp = array_module_of(rise)
        s = (rise - self.centre) / self.width + 0.5
        inside = xp.clip(s, 0.0, 1.0)
        return self.width * (inside ** 3 * (1.0 - 0.5 * inside) + xp.maximum(s - 1.0, 0.0))

    def rise_of(self, energy, capacity):
        """The u with capacity u + l alpha(u) = energy [W] (capacity > 0 per row): the cubic of the interval in closed
        form, t^3 - p t + q = 0 for t = s - 1/2, whose root in the interval is the middle one."""
        xp = array_module_of(energy)
        low = self.centre - 0.5 * self.width
        span = capacity * self.width                      # sensible heat of the interval
        above = energy - capacity * low                   # energy above its lower end
        latent = xp.maximum(self.latent, 1e-300)
        p = 0.75 + 0.5 * span / latent
        q = 0.5 * (above - 0.5 * (span + latent)) / latent
        radius = 2.0 * xp.sqrt(p / 3.0)
        middle = radius * xp.sin(xp.arcsin(xp.clip(4.0 * q / radius ** 3, -1.0, 1.0)) / 3.0)
        inside = low + self.width * xp.clip(0.5 + middle, 0.0, 1.0)
        return xp.where(above <= 0.0, energy / capacity,
                        xp.where(above >= span + self.latent, (energy - self.latent) / capacity, inside))


@dataclass
class PhaseStep:
    """A solved step: the unknown, the latent power l (alpha - alpha_n) [W] per phase row, the linear solves, the missing
    and the exchanged heat flow [W], whether the missing heat is below the tolerance (settled), and whether the search
    ended above it at the rounding of the linear solver (stalled)."""
    values: Any
    latent_power: Any
    solves: int
    missing: float
    exchanged: float
    settled: bool
    stalled: bool


class PhaseRecord:
    """The missing and the exchanged heat [J] of the steps of a run: what an unsettled step is judged by."""

    def __init__(self):
        self.missing = self.exchanged = 0.0
        self.reported = PHASE_REPORTED_SHARE

    def warning(self, name, time, time_step, step, latent) -> str:
        """Count a PhaseStep; the run warning it is due ('' for none), again only when the missing share has doubled.
        latent: the latent heat of all phase rows / time_step [W]."""
        self.missing += step.missing * time_step
        self.exchanged += step.exchanged * time_step
        if step.settled or not self.missing > self.reported * self.exchanged:
            return ''
        share = self.missing / self.exchanged
        self.reported = 2.0 * share
        melted = f', or {self.missing / (latent * time_step):.2g} of melted fraction' if latent > 0.0 else ''
        return (f"heat '{name}': the phase change of the step to t = {time + time_step:.6g} s did not settle in "
                f'{step.solves} linear solves. Up to {share:.2g} of the heat exchanged so far is missing or in '
                f'excess{melted}: shorten time_step or widen dT')


def check_phase_change(name, T_pc, dT, L) -> None:
    """ValueError unless T_pc > 0 K, dT > 0 K and L >= 0 J/kg (all finite)."""
    if not (math.isfinite(T_pc) and T_pc > 0.0 and math.isfinite(dT) and dT > 0.0 and math.isfinite(L)
            and L >= 0.0):
        raise ValueError(f"heat '{name}': phase change needs T_pc > 0 K, dT > 0 K and L >= 0 J/kg, got "
                         f'{T_pc}, {dT}, {L}')


def settle_phase_step(linear, phase, start, guess=None) -> PhaseStep:
    """One implicit-Euler step with latent heat (module header), float64 on the arrays' backend. `start`: the unknown at
    the step start, `guess`: where the search begins (None: there). `linear` is the step without latent heat: residual(u)
    = A u - b (0 on rows that are held), solve(slope, residual) -> the d with (A + diag(slope on the phase rows)) d =
    - residual, stored(d) the power that a change d stores [W per row], row_sums sum_j |A_ij| of every row (> 0)."""
    xp = array_module_of(start)
    start_fraction, _ = phase.fraction(start[phase.rows])
    step = _descend(linear, phase, start, start_fraction, start.copy() if guess is None else guess.copy(),
                    PHASE_TOLERANCE, _DIRECT_SOLVES)
    if step.settled or step.stalled:
        return step
    # a sharp interval that the front crosses many rows of: first the front of a wide interval, then narrower ones
    factor = float(xp.max(xp.abs(step.values[phase.rows] - start[phase.rows]) / phase.width))
    while True:
        factor = max(1.0, factor)
        wide = replace(phase, width=factor * phase.width)
        solves = step.solves
        step = _descend(linear, wide, start, start_fraction, step.values,
                        PHASE_TOLERANCE if factor == 1.0 else _STAGE_TOLERANCE, PHASE_MAX_ITERATIONS - solves)
        step.solves += solves
        if factor == 1.0:
            return step
        factor *= _STAGE_FACTOR


def _descend(linear, phase, start, start_fraction, values, tolerance, limit) -> PhaseStep:
    """Sweeps and Newton steps from `values` until the missing heat is below this share of the exchanged heat, or for
    `limit` linear solves."""
    xp = array_module_of(start)
    rows, latent = phase.rows, phase.latent
    row_sums = linear.row_sums

    def state(values) -> tuple:
        """(alpha on the phase rows, F) of `values`."""
        fraction, _ = phase.fraction(values[rows])
        residual = linear.residual(values)
        residual[rows] += latent * (fraction - start_fraction)
        return fraction, residual

    def measure(values, fraction, residual) -> tuple:
        """(slope l alpha' per phase row, missing heat, exchanged heat, sum of the terms of F)."""
        stored = linear.stored(values - start)
        stored[rows] += latent * (fraction - start_fraction)
        slope = latent * phase.fraction(values[rows])[1]
        size = xp.abs(values)
        return slope, *_scalars(xp.sum(xp.abs(residual)), xp.sum(xp.abs(stored)),
                                xp.sum(row_sums * size) + xp.sum(slope * size[rows] + latent))

    fraction, residual = state(values)
    _, missing, exchanged, terms = measure(values, fraction, residual)
    if missing <= _ROUNDING * terms:   # at rest: not a bit moves, so a balance of zeros stays one
        return PhaseStep(values, latent * (fraction - start_fraction), 0, missing, exchanged, True, False)
    solves, best, idle = 0, math.inf, 0
    while True:
        # the sweep
        energy = row_sums[rows] * values[rows] + latent * fraction - residual[rows]
        values = values - residual / row_sums
        values[rows] = phase.rise_of(energy, row_sums[rows])
        fraction, residual = state(values)
        slope, missing, exchanged, terms = measure(values, fraction, residual)
        if not math.isfinite(missing):
            raise RuntimeError('the temperature of a phase change step is not finite')
        idle = 0 if missing <= 0.5 * best else idle + 1
        best = min(best, missing)
        stalled = idle >= _STALLED_ROUNDS and missing <= PHASE_REPORTED_SHARE * exchanged
        settled = missing <= max(tolerance * exchanged, _ROUNDING * terms)
        if settled or stalled or solves >= limit:
            return PhaseStep(values, latent * (fraction - start_fraction), solves, missing, exchanged, settled, stalled)
        # the Newton step
        direction = linear.solve(slope, residual)
        solves += 1
        values, fraction, residual = _search(phase, state, values, fraction, slope, residual, direction, best)


def _scalars(*values) -> list:
    """Host floats of 0-d arrays, in one read."""
    return [float(value) for value in to_host(array_module_of(values[0]).stack(values))]


def _search(phase, state, values, fraction, slope, residual, direction, best) -> tuple:
    """(unknown, alpha, F) at the lowest J on the two paths of a Newton step (module header), or at the first point whose
    missing heat is below _GOOD_STEP of the best so far."""
    xp = array_module_of(values)
    rows, latent = phase.rows, phase.latent
    integral = phase.fraction_integral(values[rows])
    energy = phase.capacity * values[rows] + latent * fraction
    energy_step = (phase.capacity + slope) * direction[rows]

    def point(scale, by_energy) -> tuple:
        """(change of J, its slope along the step, missing heat, unknown, alpha, F) after this share of the step."""
        trial = values + scale * direction
        if by_energy:
            trial[rows] = phase.rise_of(energy + scale * energy_step, phase.capacity)
        trial_fraction, trial_residual = state(trial)
        change = trial - values
        moved = change[rows]
        latent_work = latent * (phase.fraction_integral(trial[rows]) - integral)
        # of the quadratic part exactly: the mean of its two gradients
        linear_work = 0.5 * xp.sum(change * (residual + trial_residual)) - 0.5 * xp.sum(
            latent * moved * (fraction + trial_fraction))
        return (*_scalars(linear_work + xp.sum(latent_work), xp.sum(change * trial_residual),
                          xp.sum(xp.abs(trial_residual))), trial, trial_fraction, trial_residual)

    lowest = None
    for by_energy in (True, False):
        scale, current = 1.0, point(1.0, by_energy)
        while True:
            work, gradient, missing = current[:3]
            if missing <= _GOOD_STEP * best:
                return current[3:]
            if gradient <= 0.0 or scale <= _MIN_STEP_SCALE:   # J still falls at the end of the step
                break
            half = point(0.5 * scale, by_energy)
            if work <= half[0] and work < 0.0:
                break
            scale, current = 0.5 * scale, half
        if lowest is None or current[0] < lowest[0]:
            lowest = current
    return lowest[3:]
