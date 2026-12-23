"""Cure kinetics of thermosets (underfill, mould compound) at the quadrature points of the nonlinear solids
(viscoelastic_laws.py): the degree of cure p in [0, 1] by the autocatalytic rate law dp/dt = (k_1 + k_2 p^m)(1 - p)^n
with Arrhenius rate constants k_i = A_i exp(-Q_i / T) (Q_i = activation energy / gas constant [K]), and the growth of
the moduli behind the gel point. Host numpy."""
# Kamal, Polym. Eng. Sci. 14 (1974) 231 (Kamal and Sourour). The variable w = int dp / (1 - p)^n turns the rate law into
# dw/dt = k_1 + k_2 p(w)^m, whose right-hand side stays between k_1 and k_1 + k_2: p can neither pass 1 nor go stiff
# there, whatever the step. A step dw maps r = 1 - p to r exp(-dw) (n = 1) or r (1 + (n - 1) r^(n-1) dw)^(-1/(n-1)), 0
# once the bracket is used up (n < 1 reaches p = 1 in a finite time). k_2 = 0 (n-th order): w grows by int k_1 dt, so
# one step is exact however long it is. k_2 > 0: classical Runge-Kutta (4th order) in w with sub-steps per point that
# keep the change of p below min(CHANGE_LIMIT, GROWTH_LIMIT (p + SMALL_DEGREE)) (a bound, not an estimate: the rate is
# taken at the largest p the sub-step may reach) and the growth exponent k_2 m p^(m-1) (1 - p)^n dt below GROWTH_LIMIT:
# of the order of a hundred sub-steps through a whole cure, one in a step that resolves it.
# Modulus growth (Adolf and Martin, J. Compos. Mater. 30 (1996) 13, for the relaxed shear modulus of a gel, with the
# exponent 8/3): g(p) = g_0 + (1 - g_0) (<p^2 - p_gel^2> / (1 - p_gel^2))^e.
import numpy as np

CHANGE_LIMIT = 0.05        # largest change of p in a sub-step
GROWTH_LIMIT = 0.15        # largest relative growth of p + SMALL_DEGREE and largest growth exponent in a sub-step
SMALL_DEGREE = 1e-3
MAX_SUBSTEPS = 5000
_FIRST_ORDER = 1e-12       # |n - 1| below which the map of n = 1 is used


def exponential_mean(first, second) -> np.ndarray:
    """Mean of exp(f) over an interval on which f runs linearly from `first` to `second` (their logarithmic mean):
    exact for such an f, never outside the two end values."""
    return np.exp(np.maximum(first, second)) * decay_mean(np.abs(np.subtract(first, second)))


def decay_mean(x) -> np.ndarray:
    """(1 - exp(-x)) / x for x >= 0 (1 at x = 0): the mean of exp(-y) over 0 .. x."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 0.0, -np.expm1(-x) / np.where(x > 0.0, x, 1.0), 1.0)


def rate_integral(rate, q_over_r, start, end, duration) -> np.ndarray:
    """int A exp(-(Q/R) / T) dt over `duration` [s] with T running from start to end [K] (1 / T taken linear)."""
    return rate * duration * exponential_mean(-q_over_r / np.asarray(start, dtype=np.float64),
                                              -q_over_r / np.asarray(end, dtype=np.float64))


def _remaining(rest, change, order) -> np.ndarray:
    """1 - p after w grew by `change` from 1 - p = rest."""
    if abs(order - 1.0) < _FIRST_ORDER:
        return rest * np.exp(-change)
    power = np.maximum(rest, 1e-300) ** (order - 1.0)
    bracket = np.maximum((order - 1.0) * power * change, -1.0)
    return rest * np.exp(-np.log1p(bracket) / (order - 1.0))


def advance_cure(degree, first, second, autocatalytic_order, reaction_order) -> np.ndarray:
    """Degree of cure after a step with int k_1 dt = first and int k_2 dt = second (their ratio constant over the step),
    from `degree` ((N,), 0 .. 1). FloatingPointError after MAX_SUBSTEPS."""
    degree = np.asarray(degree, dtype=np.float64)
    first, second = np.broadcast_to(first, degree.shape), np.broadcast_to(second, degree.shape)
    m, n = float(autocatalytic_order), float(reaction_order)
    with np.errstate(over='ignore', divide='ignore', under='ignore'):
        if not np.any(second > 0.0):
            return 1.0 - _remaining(1.0 - degree, first, n)
        rest = 1.0 - degree
        left = np.ones(degree.shape)   # share of the step still to go

        def slope(change):
            return first + second * (1.0 - _remaining(rest, change, n)) ** m
        for _ in range(MAX_SUBSTEPS):
            p = 1.0 - rest
            limit = np.minimum(CHANGE_LIMIT, GROWTH_LIMIT * (p + SMALL_DEGREE))
            highest = np.minimum(p + limit, 1.0)
            speed = np.maximum(rest, 1e-300) ** n
            fastest = (first + second * highest ** m) * speed
            growth = second * m * highest ** (m - 1.0) * speed
            share = np.minimum(left, np.minimum(limit / np.maximum(fastest, 1e-300),
                                                GROWTH_LIMIT / np.maximum(growth, 1e-300)))
            one = slope(0.0)
            two = slope(0.5 * share * one)
            three = slope(0.5 * share * two)
            four = slope(share * three)
            rest = _remaining(rest, share / 6.0 * (one + 2.0 * two + 2.0 * three + four), n)
            left = left - share
            if not np.any((left > 0.0) & (rest > 0.0)):
                return 1.0 - rest
    raise FloatingPointError(f'cure: {MAX_SUBSTEPS} sub-steps do not follow the rate law over the time step')


def modulus_share(degree, gel_degree, uncured_fraction, exponent) -> np.ndarray:
    """g(p): the share of the fully cured moduli reached at the degree of cure p (header)."""
    grown = np.maximum(np.square(degree) - gel_degree ** 2, 0.0) / (1.0 - gel_degree ** 2)
    return uncured_fraction + (1.0 - uncured_fraction) * grown ** exponent
