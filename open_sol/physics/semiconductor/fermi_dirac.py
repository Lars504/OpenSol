"""Complete Fermi-Dirac integral of order 1/2 (normalised, F(eta) -> exp(eta) for eta -> -inf) for the drift-diffusion
carrier statistics: g = ln F(eta) - eta and g' (so F_-1/2 = F (1 + g')), and the inverse eta(ln F); host numpy
float64, relative error ~1e-10."""
# Representation (each piece accurate to ~1e-10 relative or better; the pieces meet with jumps of that size):
# - eta <= _TABLE_LOW: the alternating series F = sum_k (-1)^(k+1) exp(k eta) / k^(3/2) (k <= _SERIES_TERMS);
# - _TABLE_LOW < eta < _TABLE_HIGH: a cubic Hermite interpolant of g on a uniform grid (step 1 / _STEPS_PER_UNIT), its
#   node values and slopes from the trapezoid rule in t (x = t^2): F_1/2 = (4 / sqrt(pi)) int_0^inf t^2 f(t^2 - eta) dt,
#   F_-1/2 = (2 / sqrt(pi)) int_0^inf f(t^2 - eta) dt, f(z) = 1 / (1 + e^z). Both integrands are even and analytic in a
#   strip |Im t| < pi / (2 sqrt(eta)) (the Fermi poles t^2 = eta +- j pi), so the trapezoid error is
#   ~exp(-pi^2 / (sqrt(eta) h)) < 1e-22 at h = 1/32, eta <= 36; the interpolation error is ~h_eta^4 g'''' / 384 ~ 1e-10;
# - eta >= _TABLE_HIGH: the Sommerfeld asymptotic series F = eta^(3/2) / Gamma(5/2) (1 + sum_k c_k eta^-2k), c_k = 2 (1
#   - 2^(1-2k)) zeta(2k) (3/2)(1/2)...(3/2 - 2k + 1), whose optimally truncated error is ~exp(-eta) < 1e-15.
# The derivative is the derivative of each piece (the interpolant's own slope inside the table), so the inverse and
# every Jacobian term built from F and g' are consistent with the forward values to round-off. The table is built at
# import (~7e5 exponentials, a few ms): it depends on nothing but these constants.
import math

import numpy as np

_TABLE_LOW, _TABLE_HIGH = -2.0, 36.0
_STEPS_PER_UNIT = 64
_SERIES_TERMS = 24
_QUADRATURE_STEP = 1.0 / 32.0
_QUADRATURE_TAIL = 45.0          # t_max^2 - eta_max: f(t^2 - eta) < e^-45 beyond it
_ASYMPTOTIC_TERMS = 12
_INVERSE_TOLERANCE = 1e-13       # Newton on ln F: |d eta| below it (eta is O(1..100)) or below the round-off floor
_INVERSE_ITERATIONS = 60
# round-off floor of a Newton update: h = eta + g - ln F rounds at ~eps (|eta| + |g| + |ln F|) and the update divides it
# by h' = 1 + g' ~ 1.5 / eta, so for degenerate eta the floor exceeds _INVERSE_TOLERANCE (eta 80: ~2e-12)
_INVERSE_ROUNDOFF_ULPS = 4.0
# Joyce-Dixon start of the inverse for x = F <= _JOYCE_DIXON_LIMIT: eta ~ ln x + sum_k A_k x^k (Joyce and Dixon 1977)
_JOYCE_DIXON = (3.53553e-1, -4.95009e-3, 1.48386e-4, -4.42563e-6)
_JOYCE_DIXON_LIMIT = 4.0
_SQRT_PI = math.sqrt(math.pi)


def _zeta_even(order):
    """zeta(order) for even order >= 2 (exact for 2..8, a direct sum beyond: tail < 60^(1 - order))."""
    exact = {2: math.pi ** 2 / 6.0, 4: math.pi ** 4 / 90.0, 6: math.pi ** 6 / 945.0, 8: math.pi ** 8 / 9450.0}
    if order in exact:
        return exact[order]
    return math.fsum(float(m) ** -order for m in range(1, 61))


def _asymptotic_coefficients(order, terms):
    """c_k (k = 1..terms) of F_order(eta) ~ eta^(order+1) / Gamma(order+2) (1 + sum c_k eta^-2k)."""
    coefficients = []
    for k in range(1, terms + 1):
        falling = 1.0
        for i in range(2 * k):
            falling *= order + 1.0 - i
        coefficients.append(2.0 * (1.0 - 2.0 ** (1 - 2 * k)) * _zeta_even(2 * k) * falling)
    return np.array(coefficients)


_ASYMPTOTIC = _asymptotic_coefficients(0.5, _ASYMPTOTIC_TERMS)
_ASYMPTOTIC_LOG_PREFACTOR = -math.log(math.gamma(2.5))


def _quadrature(eta):
    """(F_1/2, F_-1/2) at the grid values eta (trapezoid rule in t, see the module header)."""
    t_max = math.sqrt(_TABLE_HIGH + _QUADRATURE_TAIL)
    t = np.arange(0.0, t_max + _QUADRATURE_STEP, _QUADRATURE_STEP)
    weights = np.full(t.size, _QUADRATURE_STEP)
    weights[0] *= 0.5
    half, minus_half = np.empty(eta.size), np.empty(eta.size)
    for start in range(0, eta.size, 256):   # bounded temporaries
        chunk = eta[start:start + 256, None]
        occupation = np.exp(-np.logaddexp(0.0, t[None, :] ** 2 - chunk))
        half[start:start + 256] = (4.0 / _SQRT_PI) * (occupation * (t * t * weights)[None, :]).sum(axis=1)
        minus_half[start:start + 256] = (2.0 / _SQRT_PI) * (occupation * weights[None, :]).sum(axis=1)
    return half, minus_half


def _build_table():
    """(g, g') at the grid nodes of [_TABLE_LOW, _TABLE_HIGH]."""
    count = int(round((_TABLE_HIGH - _TABLE_LOW) * _STEPS_PER_UNIT)) + 1
    eta = _TABLE_LOW + np.arange(count) / _STEPS_PER_UNIT
    half, minus_half = _quadrature(eta)
    return np.log(half) - eta, minus_half / half - 1.0


_TABLE_G, _TABLE_SLOPE = _build_table()


def _series(eta):
    """(g, g') for eta <= _TABLE_LOW: S = sum (-1)^(k+1) e^((k-1) eta) / k^1.5, g = ln S, g' = S' / S."""
    total = np.zeros_like(eta)
    derivative = np.zeros_like(eta)
    for k in range(2, _SERIES_TERMS + 1):   # k = 1 is the leading 1
        term = (-1.0) ** (k + 1) * np.exp((k - 1) * eta) / k ** 1.5
        total += term
        derivative += (k - 1) * term
    return np.log1p(total), derivative / (1.0 + total)


def _asymptotic(eta):
    """(g, g') for eta >= _TABLE_HIGH (Sommerfeld series)."""
    inverse_square = 1.0 / (eta * eta)
    total = np.zeros_like(eta)
    derivative = np.zeros_like(eta)   # d(sum)/d eta
    power = np.ones_like(eta)
    for k, coefficient in enumerate(_ASYMPTOTIC, start=1):
        power = power * inverse_square
        total += coefficient * power
        derivative += -2.0 * k * coefficient * power / eta
    g = _ASYMPTOTIC_LOG_PREFACTOR + 1.5 * np.log(eta) + np.log1p(total) - eta
    return g, 1.5 / eta + derivative / (1.0 + total) - 1.0


def _table(eta):
    """(g, g') of the cubic Hermite interpolant for _TABLE_LOW < eta < _TABLE_HIGH."""
    position = (eta - _TABLE_LOW) * _STEPS_PER_UNIT
    index = np.clip(np.floor(position).astype(np.int64), 0, _TABLE_G.size - 2)
    s = position - index
    step = 1.0 / _STEPS_PER_UNIT
    y0, y1 = _TABLE_G[index], _TABLE_G[index + 1]
    m0, m1 = _TABLE_SLOPE[index] * step, _TABLE_SLOPE[index + 1] * step
    s2 = s * s
    s3 = s2 * s
    value = (2.0 * s3 - 3.0 * s2 + 1.0) * y0 + (s3 - 2.0 * s2 + s) * m0 + (3.0 * s2 - 2.0 * s3) * y1 + (s3 - s2) * m1
    slope = ((6.0 * s2 - 6.0 * s) * y0 + (3.0 * s2 - 4.0 * s + 1.0) * m0 + (6.0 * s - 6.0 * s2) * y1
             + (3.0 * s2 - 2.0 * s) * m1) * _STEPS_PER_UNIT
    return value, slope


def degeneracy_log(eta):
    """(g, g') of eta (float64 array): g = ln F_1/2(eta) - eta (<= 0: ln of the degeneracy factor gamma = F / e^eta),
    g' = F_-1/2 / F_1/2 - 1. NaN in, NaN out; ValueError for +inf."""
    eta = np.asarray(eta, dtype=np.float64)
    if np.any(eta == np.inf):
        raise ValueError('degeneracy_log: eta = +inf (an infinite carrier density)')
    g, slope = np.empty_like(eta), np.empty_like(eta)
    low, high = eta <= _TABLE_LOW, eta >= _TABLE_HIGH
    middle = ~(low | high)
    if np.any(low):
        g[low], slope[low] = _series(eta[low])
    if np.any(middle):
        g[middle], slope[middle] = _table(eta[middle])
    if np.any(high):
        g[high], slope[high] = _asymptotic(eta[high])
    return g, slope


def fermi_half(eta):
    """F_1/2(eta), normalised (2 / sqrt(pi)) int_0^inf sqrt(x) / (1 + e^(x - eta)) dx."""
    eta = np.asarray(eta, dtype=np.float64)
    g, _ = degeneracy_log(eta)
    return np.exp(eta + g)


def fermi_minus_half(eta):
    """F_-1/2(eta) = d F_1/2 / d eta (normalised as fermi_half)."""
    eta = np.asarray(eta, dtype=np.float64)
    g, slope = degeneracy_log(eta)
    return np.exp(eta + g) * (1.0 + slope)


def inverse_fermi_half(log_value):
    """eta with ln F_1/2(eta) = log_value (float64 array, any finite value): Newton on h(eta) = eta + g(eta) -
    log_value (increasing and concave, so it converges from any start) from the Joyce-Dixon / degenerate estimate;
    RuntimeError when it does not reach _INVERSE_TOLERANCE (or the update's round-off floor) in _INVERSE_ITERATIONS."""
    log_value = np.asarray(log_value, dtype=np.float64)
    if not np.all(np.isfinite(log_value)):
        raise ValueError('inverse_fermi_half: non-finite ln F (a zero, infinite or NaN carrier density)')
    value = np.exp(np.minimum(log_value, 700.0))
    small = value <= _JOYCE_DIXON_LIMIT
    correction = np.zeros_like(value)
    power = np.ones_like(value)
    for coefficient in _JOYCE_DIXON:
        power = power * np.where(small, value, 0.0)
        correction += coefficient * power
    degenerate = (0.75 * _SQRT_PI * np.where(small, 1.0, value)) ** (2.0 / 3.0)
    eta = np.where(small, log_value + correction, degenerate)
    roundoff = _INVERSE_ROUNDOFF_ULPS * np.finfo(np.float64).eps
    for _ in range(_INVERSE_ITERATIONS):
        g, slope = degeneracy_log(eta)
        update = (eta + g - log_value) / (1.0 + slope)
        limit = np.maximum(_INVERSE_TOLERANCE,
                           roundoff * (np.abs(eta) + np.abs(g) + np.abs(log_value)) / (1.0 + slope))
        eta = eta - update
        if bool(np.all(np.abs(update) <= limit)):
            return eta
    raise RuntimeError(f'inverse_fermi_half: Newton did not converge in {_INVERSE_ITERATIONS} iterations (largest '
                       f'update {float(np.max(np.abs(update))):.3g})')
