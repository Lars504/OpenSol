"""Method of moving asymptotes (Svanberg, Int. J. Numer. Meth. Eng. 24, 359, 1987; the bounds and constants of his 2007
notes) for minimising f0(x) under a few constraints g_i(x) <= 0 and simple bounds on many variables: host numpy,
O(n m^2) per dual Newton step, one evaluation of f0, g and their gradients per iteration."""
# Subproblem at x_k: f_i ~ sum_j p_ij / (U_j - x_j) + q_ij / (x_j - L_j) + const, separable and convex between the
# asymptotes L < x < U, with p_ij = (U - x)^2 (1.001 g+ + 0.001 g- + r), q_ij = (x - L)^2 (0.001 g+ + 1.001 g- + r) (g+-
# the positive / negative part of df_i/dx_j, r a small convexity). Every constraint has an elastic variable y_i >= 0
# (g_i <= y_i, cost c y_i + y_i^2 / 2), so an infeasible start always has a subproblem solution and is driven toward
# feasibility. For multipliers lam >= 0 the minimiser is explicit, x_j = (L sqrt P + U sqrt Q) / (sqrt P + sqrt Q)
# clipped to the move limits (P = p_0 + lam^T p, Q likewise) and y_i = max(0, lam_i - c); the concave dual is maximised
# by a projected Newton iteration in the m multipliers.
import numpy as np

_ASYMPTOTE_START = 0.5      # initial distance of the asymptotes / variable range
_ASYMPTOTE_GROW, _ASYMPTOTE_SHRINK = 1.2, 0.7   # after a steady / an oscillating variable
_ASYMPTOTE_RANGE = (0.01, 10.0)                 # limits of that distance / variable range
_ASYMPTOTE_GAP = 0.1        # the variables keep this share of the distance to the asymptotes
_CONVEXITY = 1e-5           # largest r x variable range; at most 1 % of the mean |gradient| (weak gradients stay)
_ELASTIC_COST = 1000.0      # c: far above the multipliers of an O(1) objective and O(1) constraints
_NEWTON_STEPS = 200
_DUAL_TOLERANCE = 1e-9      # residual of the dual optimality / (1 + largest |constraint constant|)
_DUAL_ACCEPTED = 1e-5       # residual accepted when round-off stops the line search


class MovingAsymptotes:
    """MMA iteration state (the last two designs and the asymptotes) over bounds lower < upper ((n,) arrays); move =
    largest change of a variable per step as a share of its range."""

    def __init__(self, lower, upper, move=0.2):
        self.lower = np.array(lower, dtype=np.float64)
        self.upper = np.array(upper, dtype=np.float64)
        if self.lower.ndim != 1 or self.lower.shape != self.upper.shape or not np.all(self.upper > self.lower):
            raise ValueError('MMA needs 1D bounds with lower < upper for every variable')
        if not 0.0 < float(move) <= 1.0:
            raise ValueError(f'MMA move must be in (0, 1], got {move!r}')
        self.move = float(move)
        self._range = self.upper - self.lower
        self._previous = []      # the last two designs, newest last
        self._low = self._high = None

    def step(self, x, gradient, constraints, constraint_gradients):
        """The next design: x (n,), gradient df0/dx (n,), constraints g(x) (m,) (feasible: <= 0) and dg/dx (m, n). Scale
        f0 and g to O(1): their sizes are judged against _ELASTIC_COST."""
        x = np.array(x, dtype=np.float64)
        gradient = np.asarray(gradient, dtype=np.float64)
        constraints = np.asarray(constraints, dtype=np.float64).reshape(-1)
        constraint_gradients = np.asarray(constraint_gradients, dtype=np.float64).reshape(constraints.size, x.size)
        if x.shape != self.lower.shape or gradient.shape != x.shape:
            raise ValueError(f'MMA step: x {x.shape} and gradient {gradient.shape} need shape {self.lower.shape}')
        for label, values in (('x', x), ('gradient', gradient), ('constraints', constraints),
                              ('constraint gradients', constraint_gradients)):
            if not np.all(np.isfinite(values)):
                raise ValueError(f'MMA step: non-finite {label}')
        if np.any(x < self.lower) or np.any(x > self.upper):
            raise ValueError('MMA step: x lies outside its bounds')
        self._move_asymptotes(x)
        low, high = self._low, self._high
        smallest = np.maximum(np.maximum(self.lower, low + _ASYMPTOTE_GAP * (x - low)), x - self.move * self._range)
        largest = np.minimum(np.minimum(self.upper, high - _ASYMPTOTE_GAP * (high - x)), x + self.move * self._range)
        p_0, q_0 = self._coefficients(x, gradient[None, :])
        p, q = self._coefficients(x, constraint_gradients)
        bound = (p / (high - x) + q / (x - low)).sum(axis=1) - constraints
        result = _solve_subproblem(smallest, largest, low, high, p_0[0], q_0[0], p, q, bound)
        self._previous = (self._previous + [x])[-2:]
        return result

    def _move_asymptotes(self, x):
        """Asymptotes for the subproblem at x: the start distance for the first two steps, then narrower where a
        variable oscillates and wider where it keeps its direction."""
        if len(self._previous) < 2:
            distance = _ASYMPTOTE_START * self._range
            self._low, self._high = x - distance, x + distance
            return
        older, newer = self._previous
        trend = (x - newer) * (newer - older)
        factor = np.where(trend > 0.0, _ASYMPTOTE_GROW, np.where(trend < 0.0, _ASYMPTOTE_SHRINK, 1.0))
        nearest, farthest = (share * self._range for share in _ASYMPTOTE_RANGE)
        self._low = x - np.clip(factor * (newer - self._low), nearest, farthest)
        self._high = x + np.clip(factor * (self._high - newer), nearest, farthest)

    def _coefficients(self, x, gradients):
        """(p, q) of the (k, n) gradients."""
        up, down = np.maximum(gradients, 0.0), np.maximum(-gradients, 0.0)
        if gradients.shape[0]:
            weak = 0.01 * np.mean((up + down) * self._range, axis=1, keepdims=True)
        else:
            weak = np.zeros((0, 1))
        convexity = np.minimum(_CONVEXITY, weak + 1e-12) / self._range
        return ((self._high - x) ** 2 * (1.001 * up + 0.001 * down + convexity),
                (x - self._low) ** 2 * (0.001 * up + 1.001 * down + convexity))


def _solve_subproblem(smallest, largest, low, high, p_0, q_0, p, q, bound):
    """x of the separable convex subproblem (module header): the dual maximised over lam in [0, lam_max], lam_max from
    the largest value the approximated constraints can take between the move limits."""
    count = bound.size

    def primal(multipliers):
        p_all, q_all = p_0 + multipliers @ p, q_0 + multipliers @ q
        root_p, root_q = np.sqrt(p_all), np.sqrt(q_all)
        return p_all, q_all, np.clip((root_p * low + root_q * high) / (root_p + root_q), smallest, largest)

    if not count:
        return primal(np.zeros(0))[2]

    def dual(multipliers):
        """(value, slope, primal x, curvature sums) of the dual at the multipliers."""
        p_all, q_all, x = primal(multipliers)
        above, below = 1.0 / (high - x), 1.0 / (x - low)
        elastic = np.maximum(multipliers - _ELASTIC_COST, 0.0)
        value = float(np.sum(p_all * above + q_all * below) - multipliers @ bound
                      + np.sum(_ELASTIC_COST * elastic + 0.5 * elastic ** 2 - multipliers * elastic))
        slope = (p * above + q * below).sum(axis=1) - bound - elastic
        free = (x > smallest) & (x < largest)
        slopes = p[:, free] * above[free] ** 2 - q[:, free] * below[free] ** 2
        curvature = 2.0 * (p_all[free] * above[free] ** 3 + q_all[free] * below[free] ** 3)
        hessian = (slopes / curvature) @ slopes.T + np.diag((multipliers > _ELASTIC_COST).astype(np.float64))
        return value, slope, x, hessian

    def residual(multipliers, slope):
        """Largest violation of the dual optimality: |slope|, or 0 where a zero multiplier would only fall."""
        return float(np.max(np.where((multipliers <= 0.0) & (slope <= 0.0), 0.0, np.abs(slope))))

    ends = [p / (high - x) + q / (x - low) for x in (smallest, largest)]   # convex: the largest value at an end
    ceiling = _ELASTIC_COST + np.maximum(np.maximum(*ends).sum(axis=1) - bound, 0.0) + 1.0
    scale = 1.0 + float(np.max(np.abs(bound)))
    multipliers = np.zeros(count)
    value, slope, x, hessian = dual(multipliers)
    error = residual(multipliers, slope)
    for _ in range(_NEWTON_STEPS):
        if error <= _DUAL_TOLERANCE * scale:
            return x
        free = ~((multipliers <= 0.0) & (slope <= 0.0))
        matrix = hessian[np.ix_(free, free)]
        shift = 1e-12 * float(np.trace(matrix)) + 1e-30
        newton = np.zeros(count)
        newton[free] = np.linalg.solve(matrix + shift * np.eye(matrix.shape[0]), slope[free])
        moved = None
        for direction in (newton, np.where(free, slope, 0.0)):   # Newton, else along the slope
            direction = np.clip(multipliers + direction, 0.0, ceiling) - multipliers
            length = 1.0
            for _ in range(60):
                trial = multipliers + length * direction
                state = dual(trial)
                trial_error = residual(trial, state[1])
                # near the optimum the gain drowns in the round-off of the value: there the slope decides
                level = abs(state[0] - value) <= 1e-12 * (1.0 + abs(value)) and trial_error < 0.5 * error
                if level or state[0] > value + 1e-4 * length * float(slope @ direction):
                    moved = trial
                    break
                length *= 0.5
            if moved is not None:
                break
        if moved is None:
            break
        multipliers, (value, slope, x, hessian), error = moved, state, trial_error
    if error <= _DUAL_ACCEPTED * scale:
        return x
    raise RuntimeError(f'MMA subproblem: the dual iteration stopped at residual {error:.3g} ({count} constraint(s))')
