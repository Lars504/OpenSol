"""Solve a driven frequency-domain physics at the peak of its own objective near the nominal wavelength: what a laser
tuned to the finished device sees (robust optimization with retune 'resonance', model.study_optimization)."""
# J(rho) = max over omega in a window of J(rho, omega). Where the maximum is an interior one dJ/d omega = 0, and at a
# window edge omega is fixed, so dJ/d rho is the plain gradient at that omega (envelope theorem): one adjoint solve at
# the peak, no derivative of the peak itself. An omega off by d gives a gradient error of first order in d / linewidth,
# times the shift of the resonance, so PEAK_TOLERANCE is tight (the last steps of the climb cost one solve each).
# First search: the driven solution x0 at the start and a Krylov space of A^-1 dA/d omega from it (one back-substitution
# per vector on the kept factor) give x(omega) ~ V (I + (omega - omega0) H)^-1 beta e1 over the whole window; the
# strongest field in the design is the start of the climb and the nearest pole its linewidth. Climb: solves at a few
# omega, the next one where the parabola through 1 / J of the three nearest points has its minimum (exact for a
# Lorentzian, however far away). Later evaluations of a changing design start at the last peak, and look over the window
# again only when that has moved by more than a part of the linewidth.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0
from .adjoint import is_objective
from .yee_grid import cell_row

KRYLOV_VECTORS = 10          # back-substitutions of a first search
_DERIVATIVE_STEP = 1e-5      # relative d omega of the finite difference of the operator
_SCAN_POINTS = 2001          # omega of the reduced model over the window (small dense algebra only)
_TRIAL_SPACING = 0.02        # of the linewidth: distance of the first trial solves (1 / J is a parabola there)
_LONGEST_JUMP = 10.0         # linewidths per step of the climb
PEAK_TOLERANCE = 3e-5        # of the linewidth: the climb ends when its next step is shorter
_NEARBY = 0.25               # linewidths: a peak that moved further since the design before is searched for afresh
MAX_PEAK_SOLVES = 14         # of one climb
_FLAT = 1e-12                 # relative curvature of 1 / J below which three points show no peak


@dataclass(frozen=True)
class ResonancePeak:
    """Where a tuned solve ended: omega [rad/s], full linewidth [rad/s] (of the resonance or of J), the solves it took,
    at_edge: J still rises at the edge of the window, converged: the climb met PEAK_TOLERANCE."""
    omega: float
    linewidth: float
    solves: int
    at_edge: bool = False
    converged: bool = True

    @property
    def wavelength(self) -> float:
        return 2.0 * math.pi * C0 / self.omega


def omega_window(wavelength, half_range) -> tuple:
    """(lowest, nominal, highest) omega [rad/s] of wavelength -+ half_range [m]."""
    if not 0.0 < half_range < wavelength:
        raise ValueError(f'retune_range must lie between 0 and the wavelength {wavelength:g} m, got {half_range!r}')
    return tuple(2.0 * math.pi * C0 / value for value in (wavelength + half_range, wavelength, wavelength - half_range))


def has_objective(physics) -> bool:
    return any(is_objective(monitor) and monitor.weight != 0.0 for monitor in physics.monitors)


def objective_value(physics) -> float:
    """J of the objectives of an FDFDPhysics at its last solve, without a gradient."""
    return sum(monitor.weight * float(monitor.adjoint_terms(physics, physics.system)[0])
               for monitor in physics.monitors if is_objective(monitor))


def solve_at_peak(evaluate, search, window, previous=None) -> ResonancePeak:
    """Leave a physics solved at the maximum of J over the omega window (omega_window): evaluate(omega) solves and
    returns J, search() gives (omega, linewidth) of the strongest resonance in the window after a solve (the first
    search and the way out of a failed climb); previous: the ResonancePeak of the design before."""
    climb = _Climb(evaluate, window)
    searched = previous is None
    if searched:
        climb.solve(window[1])
        start, width = search()
    else:
        start, width = previous.omega, previous.linewidth
    while True:
        peak = climb.run(start, width, known=searched)
        if peak is not None:
            return peak
        searched = True   # the peak of the design before is far or lost: look over the whole window once
        start, width = search()


class _Climb:
    """The solves of one tuned evaluation: every J(omega) so far, the last omega solved and how many solves it took."""

    def __init__(self, evaluate, window):
        self._evaluate = evaluate
        self.low, _, self.high = window
        self.values, self.last, self.solves = {}, math.inf, 0

    def solve(self, omega):
        self.last = float(omega)
        self.values[self.last] = value = float(self._evaluate(self.last))
        self.solves += 1
        if not math.isfinite(value):
            raise ValueError(f'the objective J at wavelength {2.0 * math.pi * C0 / self.last:.9g} m is not finite')

    def run(self, start, width, known=True):
        """Climb from start in steps that suit a peak of this full linewidth -> ResonancePeak; known False (start is the
        peak of another design): None as soon as the peak is not near it."""
        low, high, values = self.low, self.high, self.values
        limit = self.solves + MAX_PEAK_SOLVES
        start = min(max(start, low), high)
        kept = values.get(self.last) if abs(start - self.last) <= PEAK_TOLERANCE * width else None
        values.clear()
        if kept is None:
            self.solve(start)
        else:
            start, values[self.last] = self.last, kept
        step = min(_TRIAL_SPACING * width, 0.25 * (high - low))
        second = start + step if start + step <= high else start - step
        self.solve(second)
        uphill, downhill = (second, start) if values[second] > values[start] else (start, second)
        third = uphill + (uphill - downhill)
        self.solve(third if low <= third <= high else 0.5 * (start + second))
        while True:
            best = max(values, key=values.get)
            nearest = sorted(sorted(values, key=lambda omega: abs(omega - best))[:3])
            vertex, fitted = _vertex(nearest, [values[omega] for omega in nearest])
            if fitted is not None:
                width = min(max(fitted, 0.25 * width), 4.0 * width)
            if vertex is None:   # no peak between or near the three points: on uphill
                if not known:
                    return None
                rising = values[nearest[2]] > values[nearest[0]]
                vertex = best + (2.0 if rising else -2.0) * (nearest[2] - nearest[0])
            elif not known and abs(vertex - start) > _NEARBY * width and low < start < high:
                return None
            vertex = min(max(vertex, best - _LONGEST_JUMP * width), best + _LONGEST_JUMP * width)
            target = min(max(vertex, low), high)
            if abs(target - self.last) <= PEAK_TOLERANCE * width:
                return ResonancePeak(self.last, width, self.solves, target in (low, high))
            if self.solves >= limit:
                if not known:
                    return None
                if self.last != best:
                    self.solve(best)
                return ResonancePeak(best, width, self.solves, best in (low, high), converged=False)
            self.solve(target)


def _vertex(omegas, objectives):
    """(omega of the peak of J through three points, its full width at half maximum), (None, None) without one: the
    minimum of the parabola through 1 / J where J > 0, else through -J."""
    lorentzian = min(objectives) > 0.0
    values = [1.0 / value for value in objectives] if lorentzian else [-value for value in objectives]
    left, right = omegas[1] - omegas[0], omegas[2] - omegas[1]
    slope_left, slope_right = (values[1] - values[0]) / left, (values[2] - values[1]) / right
    curvature = (slope_right - slope_left) / (left + right)   # half the second derivative
    scale = max(abs(value) for value in values)
    if not curvature * (left + right) ** 2 > _FLAT * scale:
        return None, None
    vertex = 0.5 * (omegas[0] + omegas[1]) - 0.5 * slope_left / curvature
    floor = values[1] - curvature * (omegas[1] - vertex) ** 2
    return vertex, (2.0 * math.sqrt(floor / curvature) if lorentzian and floor > 0.0 else None)


def strongest_resonance(physics, window, cells=None) -> tuple:
    """(omega, full linewidth) [rad/s] of the strongest field in `cells` (bool (nx, ny) of the run backend, None:
    every cell) that the drive of an FDFDPhysics' last solve excites within the omega window, from a Krylov space on the
    factor of that solve; without a resonance there: the strongest point and a quarter of the window."""
    system = physics.system
    xp = physics.domain.xp
    physics.factorise_current()
    step = _DERIVATIVE_STEP * system.omega
    derivative = (physics._assemble(system.omega + step).operator - system.operator) * (1.0 / step)
    start = physics.solution.copy()
    for axis, outer, _, _, _ in physics._wall_rows:   # the solved unknowns
        cell_row(start, axis, outer)[...] = 0
    start = start.ravel()
    norm = float(xp.linalg.norm(start))
    if norm == 0.0:
        raise ValueError('retune: the driven field is zero, so there is no resonance to follow; add a source')
    basis, hessenberg = [start / norm], np.zeros((KRYLOV_VECTORS + 1, KRYLOV_VECTORS), dtype=np.complex128)
    size = 0
    for column in range(KRYLOV_VECTORS):
        vector = physics._solve_linear(derivative @ basis[-1])
        before = float(xp.linalg.norm(vector))
        for _ in range(2):   # Gram-Schmidt twice
            for row, other in enumerate(basis):
                overlap = complex(xp.vdot(other, vector))
                hessenberg[row, column] += overlap
                vector = vector - overlap * other
        size = column + 1
        remaining = float(xp.linalg.norm(vector))
        hessenberg[column + 1, column] = remaining
        if remaining <= 1e-12 * before or column + 1 == KRYLOV_VECTORS:
            break
        basis.append(vector / remaining)
    reduced = hessenberg[:size, :size]
    gram = []
    for vector in basis[:size]:
        weighted = vector.conj() if cells is None else xp.where(cells.ravel(), vector.conj(), 0.0)
        gram.append(xp.stack([weighted @ other for other in basis[:size]]))
    gram = to_host(xp.stack(gram))
    values, vectors = np.linalg.eig(reduced)
    shifts = np.linspace(window[0], window[-1], _SCAN_POINTS) - system.omega
    with np.errstate(divide='ignore', invalid='ignore'):
        poles = -1.0 / values
    poles = poles[np.isfinite(poles)]
    inside = poles[(poles.real >= shifts[0]) & (poles.real <= shifts[-1])]
    shifts = np.sort(np.concatenate([shifts, inside.real]))
    weights = np.linalg.solve(vectors, np.eye(size, 1, dtype=np.complex128))   # y = V (1 + d theta)^-1 V^-1 e1
    amplitudes = vectors @ (weights / (1.0 + np.multiply.outer(values, shifts)))
    strength = np.einsum('is,ij,js->s', amplitudes.conj(), gram, amplitudes).real
    best = float(shifts[int(np.argmax(strength))])
    quarter = 0.25 * (window[-1] - window[0])
    near = inside[np.abs(inside.real - best) <= 2.0 * np.abs(inside.imag)]
    if near.size == 0:
        return float(system.omega + best), quarter
    pole = near[int(np.argmin(np.abs(near.real - best)))]
    return float(system.omega + best), float(min(max(2.0 * abs(pole.imag), 1e-12 * system.omega), 2.0 * quarter))


def design_cells(physics):
    """bool (nx, ny) union of the design regions of a physics (run backend), None without one."""
    cells = None
    for region in physics.design_regions:
        if cells is None:
            cells = physics.domain.xp.zeros(physics.domain.materials.shape, dtype=bool)
        cells[region.box] |= region.box_mask
    return cells
