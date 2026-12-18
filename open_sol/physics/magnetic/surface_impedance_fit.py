"""Rational (Foster RL-ladder) fit of the half-space surface admittance for time-domain impedance boundaries: sqrt(s)
~ a0 + b s + sum_k r_k s / (s + p_k) over a band [f_min, f_max] (all coefficients >= 0: a passive ladder, a positive
stored energy and loss), its closed-form check against sqrt(j omega), the exact BDF update of its branch states (one
step of the transient solver's recursion, for the self-tests' replay) and the continuous step responses (the fit's by
a matrix exponential, the half-space's 2 sqrt(t / pi)). Pure numpy, scipy inside functions."""
# Physics: a good conductor (sigma, mu = mu0 mu_r) filling the half-space behind a boundary has, in the Laplace domain,
# H_t = Y(s) A with Y(s) = nu_c gamma = kappa sqrt(s), kappa = sqrt(sigma / (mu0 mu_r)) [the AC Leontovich nu_c gamma at
# s = j omega]. The time-domain impedance boundary keeps Y(s) ~ kappa (a0 + b s + sum_k r_k s / (s + p_k)): H_t = kappa
# a0 A + kappa b dA/dt + sum_k z_k with dz_k/dt + p_k z_k = kappa r_k dA/dt (auxiliary states per boundary dof).
# Fit: s normalised by omega_c = sqrt(omega_min omega_max); poles log-spaced over [omega_min / POLE_EXTENSION, omega_max
# x POLE_EXTENSION] (the integral sqrt(s) = (1 / pi) int_0^inf s / (s + p) p^(-1/2) dp sampled in ln p: a trapezoid
# rule, error ~ exp(-pi^2 / h) at spacing h in ln p; a0 and b take the tails beyond the poles); non-negative least
# squares on relative residuals (rows / |sqrt(j x)|, real and imaginary parts) at FIT_SAMPLES_PER_DECADE; the error
# reported on CHECK_SAMPLES_PER_DECADE (max relative error over the band). Branches with r_k = 0 are dropped.
# Energy of the fitted boundary (per kappa M-weighted trace): stored (1/2) kappa a0 A^2 + sum z_k^2 / (2 kappa r_k),
# loss rate kappa b (dA/dt)^2 + sum p_k z_k^2 / (kappa r_k) (>= 0 for every coefficient >= 0).
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

DEFAULT_POLES = 10                # Foster branches of the default fit (~1.9 per decade over the 10 Hz .. 100 kHz band
                                  # widened by POLE_EXTENSION: spacing h ~ 1.4 in ln p, trapezoid error ~ exp(-7))
# the poles reach this factor beyond the band on either side: the integral's tails beyond them are a constant (a0)
# and a slope (b) plus (2 / (3 pi)) (1 / POLE_EXTENSION)^(3/2) ~ 2 % (relative, at the band edges) that the least
# squares spreads over the end residues
POLE_EXTENSION = 5.0
FIT_SAMPLES_PER_DECADE = 40       # least-squares samples per decade of the band (at least MIN_FIT_SAMPLES)
MIN_FIT_SAMPLES = 24
CHECK_SAMPLES_PER_DECADE = 200    # samples per decade of the reported max relative error
FIT_TOLERANCE = 0.01              # max relative error above which the definitions warn
MAX_POLES = 40


@dataclass(frozen=True, eq=False)
class AdmittanceFit:
    """sqrt(s) ~ constant + slope s + sum residues s / (s + poles) (s in rad/s; constant and residues in s^(-1/2),
    slope in s^(1/2), poles in rad/s; every value >= 0, residues > 0) fitted over [f_min, f_max] Hz with its
    max_relative_error there (fit_error)."""
    constant: float
    slope: float
    residues: np.ndarray
    poles: np.ndarray
    f_min: float
    f_max: float
    max_relative_error: float

    def value(self, s) -> np.ndarray:
        """The fitted function at complex s (array or scalar)."""
        s = np.asarray(s, dtype=np.complex128)
        terms = self.residues * s[..., None] / (s[..., None] + self.poles)
        return self.constant + self.slope * s + terms.sum(axis=-1)

    def discrete(self, c) -> float:
        """The fit at real s = c > 0 (the BDF step's c0 / dt): the admittance per kappa of one step's operator."""
        c = float(c)
        return self.constant + self.slope * c + float((self.residues * c / (c + self.poles)).sum())

    @property
    def n_branches(self) -> int:
        return int(self.poles.size)


def _check_band(f_min, f_max, n_poles) -> tuple:
    f_min, f_max, n_poles = float(f_min), float(f_max), int(n_poles)
    if not (math.isfinite(f_min) and math.isfinite(f_max) and 0.0 < f_min < f_max):
        raise ValueError(f'impedance fit: needs 0 < f_min < f_max (finite, Hz), got f_min = {f_min!r}, f_max = '
                         f'{f_max!r}')
    if not 1 <= n_poles <= MAX_POLES:
        raise ValueError(f'impedance fit: n_poles must be 1 .. {MAX_POLES}, got {n_poles}')
    return f_min, f_max, n_poles


def _log_samples(low, high, per_decade, minimum) -> np.ndarray:
    count = max(int(math.ceil(per_decade * math.log10(high / low))) + 1, minimum)
    return np.geomspace(low, high, count)


@lru_cache(maxsize=32)
def fit_sqrt_admittance(f_min, f_max, n_poles=DEFAULT_POLES) -> AdmittanceFit:
    """AdmittanceFit of sqrt(s) over [f_min, f_max] Hz with n_poles Foster branches (module header; cached per
    arguments: the definition's validation and the build share one fit)."""
    from scipy.optimize import nnls
    f_min, f_max, n_poles = _check_band(f_min, f_max, n_poles)
    omega_min, omega_max = 2.0 * math.pi * f_min, 2.0 * math.pi * f_max
    centre = math.sqrt(omega_min * omega_max)
    x = _log_samples(omega_min / centre, omega_max / centre, FIT_SAMPLES_PER_DECADE, MIN_FIT_SAMPLES)
    poles = np.geomspace(omega_min / centre / POLE_EXTENSION, omega_max / centre * POLE_EXTENSION, n_poles)
    s = 1j * x
    target = np.sqrt(s)
    columns = np.concatenate([np.ones((x.size, 1)), s[:, None], s[:, None] / (s[:, None] + poles[None, :])], axis=1)
    scale = 1.0 / np.abs(target)
    rows = columns * scale[:, None]
    matrix = np.concatenate([rows.real, rows.imag], axis=0)
    rhs = np.concatenate([(target * scale).real, (target * scale).imag])
    norms = np.linalg.norm(matrix, axis=0)
    coefficients, _ = nnls(matrix / norms, rhs, maxiter=50 * matrix.shape[1])
    coefficients = coefficients / norms
    root = math.sqrt(centre)
    residues = coefficients[2:] * root
    keep = residues > 0.0
    fit = AdmittanceFit(constant=float(coefficients[0]) * root, slope=float(coefficients[1]) / root,
                        residues=residues[keep], poles=poles[keep] * centre, f_min=f_min, f_max=f_max,
                        max_relative_error=math.nan)
    error = fit_error(fit, f_min, f_max)
    return AdmittanceFit(fit.constant, fit.slope, fit.residues, fit.poles, f_min, f_max, error)


def fit_error(fit, f_min, f_max, samples_per_decade=CHECK_SAMPLES_PER_DECADE) -> float:
    """Closed-form check: max over [f_min, f_max] Hz of |fit(j omega) - sqrt(j omega)| / |sqrt(j omega)|."""
    omega = 2.0 * math.pi * _log_samples(float(f_min), float(f_max), samples_per_decade, 2)
    exact = np.sqrt(1j * omega)
    return float(np.max(np.abs(fit.value(1j * omega) - exact) / np.abs(exact)))


def branch_update(fit, c, kappa, rate, history_states, dt) -> np.ndarray:
    """(n_branches, ...) branch states z_k at the step end of the BDF step dz/dt + p z = kappa r dA/dt with dz/dt ~ c z
    - history_states / dt: z_k = (kappa r_k rate + history_k / dt) / (c + p_k), rate the step's dA/dt (c A - history_A
    / dt) at the dofs, history_states (n_branches, ...) the weighted earlier states (w_n z_n + w_previous z_n-1)."""
    denominator = (float(c) + fit.poles).reshape((-1,) + (1,) * np.ndim(rate))
    residues = fit.residues.reshape(denominator.shape)
    return (float(kappa) * residues * rate + history_states / float(dt)) / denominator


def surface_field(fit, kappa, values, rate, states) -> np.ndarray:
    """H_t (per trace dof) of the fitted boundary: kappa (a0 A + b dA/dt) + sum_k z_k."""
    return float(kappa) * (fit.constant * values + fit.slope * rate) + states.sum(axis=0)


def replay_step_response(fit, kappa, field, dt, n_steps, scheme='backward_euler') -> np.ndarray:
    """(n_steps,) A of the scalar Robin balance -H(t) = kappa (a0 A + b dA/dt) + sum z_k (a unit-height boundary
    under the applied tangential field `field` switched on at t = 0+, fixed dt) stepped by the transient solver's
    scheme: backward Euler, or BDF2 after one backward-Euler step (core.time_stepping.bdf_coefficients); A at t = dt ..
    n dt. The self-tests' replay of the FEM recursion."""
    from ...core.time_stepping import bdf_coefficients
    values = [0.0]
    states = [np.zeros(fit.n_branches)]
    dt_previous = None
    out = np.empty(int(n_steps))
    for step in range(int(n_steps)):
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, scheme)
        c = c0 / dt
        history = weight * values[-1] + (weight_previous * values[-2] if weight_previous else 0.0)
        history_states = weight * states[-1] + (weight_previous * states[-2] if weight_previous else 0.0)
        # -field = kappa (a0 A + b (c A - h / dt)) + sum (kappa r (c A - h / dt) + hz / dt) / (c + p), linear in A
        gain = kappa * fit.discrete(c)
        offset = (-kappa * (fit.slope + float((fit.residues / (c + fit.poles)).sum())) * history / dt
                  + float((history_states / (c + fit.poles)).sum()) / dt)
        value = (-float(field) - offset) / gain
        rate = c * value - history / dt
        states.append(branch_update(fit, c, kappa, np.asarray(rate), history_states, dt))
        values.append(value)
        out[step] = value
        dt_previous = dt
    return out


def fitted_step_response(fit, times) -> np.ndarray:
    """A(t) of the fit's Robin balance kappa (a0 A + b dA/dt + sum z_k) = 1 per kappa (a unit field step at t = 0, A
    from rest) at times >= 0, exact (matrix exponential of the linear ODE in A and v_k = z_k / kappa - r_k A): b > 0: b
    A' = 1 - D A - sum v, v_k' = -p_k (v_k + r_k A); b = 0: A = (1 - sum v) / D (D = a0 + sum r_k)."""
    from scipy.linalg import expm
    times = np.asarray(times, dtype=np.float64)
    poles, residues = fit.poles, fit.residues
    count = poles.size
    total = fit.constant + float(residues.sum())
    if fit.slope > 0.0:
        system = np.zeros((count + 2, count + 2))   # x = (A, v, input 1)
        system[0, 0] = -total / fit.slope
        system[0, 1:count + 1] = -1.0 / fit.slope
        system[0, -1] = 1.0 / fit.slope
        system[1:count + 1, 0] = -poles * residues
        system[1:count + 1, 1:count + 1] = np.diag(-poles)
        start = np.zeros(count + 2)
        start[-1] = 1.0
        return np.array([(expm(system * t) @ start)[0] for t in times])
    if not total > 0.0:
        raise ValueError('impedance fit: a fit without constant, slope and residues has no step response')
    system = np.zeros((count + 1, count + 1))   # x = (v, input 1); A = (1 - sum v) / D
    system[:count, :count] = np.diag(-poles) + (poles * residues)[:, None] / total
    system[:count, -1] = -poles * residues / total
    start = np.zeros(count + 1)
    start[-1] = 1.0
    out = []
    for t in times:
        state = expm(system * t) @ start
        out.append((1.0 - float(state[:count].sum())) / total)
    return np.array(out)


def half_space_step_response(times) -> np.ndarray:
    """A(t) per kappa of the exact admittance sqrt(s) under a unit field step: 1 / s^(3/2) -> 2 sqrt(t / pi)."""
    return 2.0 * np.sqrt(np.maximum(np.asarray(times, dtype=np.float64), 0.0) / math.pi)


def admittance_scale(sigma, mu_r) -> float:
    """kappa = sqrt(sigma / (mu0 mu_r)) of a conductor (sigma > 0): its surface admittance Y(s) = kappa sqrt(s) [1/H]
    (= the AC nu_c gamma at s = j omega)."""
    from ...core.constants import MU0
    sigma, mu_r = float(sigma), float(mu_r)
    if not (sigma > 0.0 and mu_r > 0.0 and math.isfinite(sigma) and math.isfinite(mu_r)):
        raise ValueError(f'impedance boundary: sigma > 0 and mu_r > 0 needed, got sigma = {sigma!r}, mu_r = {mu_r!r}')
    return math.sqrt(sigma / (MU0 * mu_r))
