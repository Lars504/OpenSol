"""Foster series of passive (positive-real) frequency responses and their auxiliary states in time stepping, shared by
the time-domain impedance boundaries (surface_impedance_fit), laminated cores and litz windings
(transient_homogenization): y(s) = constant + slope s + sum_k over real poles p_k > 0 of 'rate' branches r_k s / (s +
p_k) (an admittance-type response: the power is y dx/dt, e.g. H = nu(s) B or H_t = Y(s) A) or 'level' branches r_k p_k
/ (s + p_k) (an impedance-type response: the power is x dy/dt, e.g. B = mu(s) mu0 H); exact truncated series
(lamination modes, strand impedance) or a passive fit over a band (fit_foster: non-negative least squares on fixed
log-spaced poles, every coefficient >= 0); the BDF elimination of the branch states per step. Pure numpy, scipy inside
functions."""
# Branch states z_k (input x, output y = constant x + slope dx/dt + sum_k z_k):
#   rate:  dz_k/dt + p_k z_k = r_k dx/dt        (z_k = r_k s / (s + p_k) x)
#   level: dz_k/dt + p_k z_k = r_k p_k x        (z_k = r_k p_k / (s + p_k) x; slope must be 0)
# BDF step (core.time_stepping.bdf_coefficients): dX/dt ~ c X - h_X / dt with c = c0 / dt and the history h_X = w_n
# X_n + w_p X_n-1, so per step z_k = (r_k (c x - h_x / dt) + h_z,k / dt) / (c + p_k) (rate) or (r_k p_k x + h_z,k /
# dt) / (c + p_k) (level), and y = gain(c) x - offset with gain(c) = the series at real s = c and offset = (slope + sum
# r_k / (c + p_k)) h_x / dt - sum h_z,k / ((c + p_k) dt) (rate; level: - sum h_z,k / ((c + p_k) dt)): the operator of
# a step depends on c alone, the offset on the history alone.
# Energy (every coefficient >= 0): rate (power y dx/dt): stored constant x^2 / 2 + sum z_k^2 / (2 r_k), loss rate slope
# (dx/dt)^2 + sum p_k z_k^2 / r_k; level (power x dy/dt): stored constant x^2 / 2 + sum z_k^2 / (2 r_k), loss rate sum
# (dz_k/dt)^2 / (r_k p_k). Backward Euler then dissipates the rest (>= 0): (constant / 2) dx^2 + sum dz_k^2 / (2 r_k).
# Arrays broadcast: constant / slope (...), residues / poles (..., b) with the branch axis LAST; states (..., b).
import math
from dataclasses import dataclass

import numpy as np

RATE, LEVEL = 'rate', 'level'
SERIES_KINDS = (RATE, LEVEL)
POLE_EXTENSION = 5.0              # fitted poles reach this factor beyond the band on either side
FIT_SAMPLES_PER_DECADE = 40       # least-squares samples per decade of the band (at least MIN_FIT_SAMPLES)
MIN_FIT_SAMPLES = 24
CHECK_SAMPLES_PER_DECADE = 200    # samples per decade of the reported max relative error
FIT_TOLERANCE = 0.01              # max relative error above which the definitions warn
MAX_POLES = 40


@dataclass(frozen=True, eq=False)
class FosterSeries:
    """y(s) = constant + slope s + sum_k branches (module header) of `kind` RATE or LEVEL: constant / slope floats or
    (...) arrays, residues / poles (..., b) (poles in rad/s > 0, residues > 0 for a passive series)."""
    constant: object
    slope: object
    residues: np.ndarray
    poles: np.ndarray
    kind: str = RATE

    def __post_init__(self):
        if self.kind not in SERIES_KINDS:
            raise ValueError(f'Foster series: kind must be one of {SERIES_KINDS}, got {self.kind!r}')
        if self.kind == LEVEL and np.any(np.asarray(self.slope) != 0.0):
            raise ValueError('Foster series: a level series has no slope term')

    @property
    def n_branches(self) -> int:
        return int(np.shape(self.poles)[-1]) if np.ndim(self.poles) else 0

    def _branches(self, s):
        poles, residues = np.asarray(self.poles), np.asarray(self.residues)
        if self.kind == RATE:
            return residues * s / (s + poles)
        return residues * poles / (s + poles)

    def value(self, s) -> np.ndarray:
        """The series at complex s (scalar series: any array of s; array series: s broadcast with the constant)."""
        s = np.asarray(s, dtype=np.complex128)
        terms = self._branches(s[..., None]).sum(axis=-1) if self.n_branches else 0.0
        return self.constant + self.slope * s + terms

    def discrete(self, c):
        """gain(c): the series at real s = c > 0 (the BDF step's c0 / dt), float or (...) array."""
        c = float(c)
        terms = self._branches(c).sum(axis=-1) if self.n_branches else 0.0
        out = self.constant + self.slope * c + terms
        return float(out) if np.ndim(out) == 0 else out

    def offset(self, c, dt, history, branch_history):
        """The step's offset u (y = gain(c) x - u): history = h_x (rate; ignored by a level series, may be None),
        branch_history = h_z (..., b) (None: no branches)."""
        c, dt = float(c), float(dt)
        out = 0.0
        if branch_history is not None and self.n_branches:
            out = -(np.asarray(branch_history) / (c + np.asarray(self.poles))).sum(axis=-1) / dt
        if self.kind == RATE:
            factor = self.slope + ((np.asarray(self.residues) / (c + np.asarray(self.poles))).sum(axis=-1)
                                   if self.n_branches else 0.0)
            out = out + factor * np.asarray(history) / dt
        return out

    def states(self, c, dt, value, history, branch_history) -> np.ndarray:
        """(..., b) branch states at the step end for the input `value` (x at the step end), history = h_x (rate) and
        branch_history = h_z (..., b) (None from rest)."""
        c, dt = float(c), float(dt)
        poles, residues = np.asarray(self.poles), np.asarray(self.residues)
        value = np.asarray(value)[..., None]
        drive = (residues * (c * value - np.asarray(history)[..., None] / dt) if self.kind == RATE
                 else residues * poles * value)
        if branch_history is not None:
            drive = drive + np.asarray(branch_history) / dt
        return drive / (c + poles)

    def stored(self, value, states) -> np.ndarray:
        """Stored energy constant x^2 / 2 + sum z_k^2 / (2 r_k) (both kinds; x the input, z the states)."""
        value = np.asarray(value)
        out = 0.5 * self.constant * value * value
        if self.n_branches:
            out = out + (np.asarray(states) ** 2 / (2.0 * np.asarray(self.residues))).sum(axis=-1)
        return out

    def loss_rate(self, rate, states, state_rates) -> np.ndarray:
        """Loss rate: rate series slope (dx/dt)^2 + sum p_k z_k^2 / r_k (rate = dx/dt); level series sum (dz_k/dt)^2 /
        (r_k p_k) (state_rates = dz/dt (..., b))."""
        poles, residues = np.asarray(self.poles), np.asarray(self.residues)
        if self.kind == RATE:
            rate = np.asarray(rate)
            out = self.slope * rate * rate
            if self.n_branches:
                out = out + (poles * np.asarray(states) ** 2 / residues).sum(axis=-1)
            return out
        if not self.n_branches:
            return np.zeros(np.shape(rate))
        return (np.asarray(state_rates) ** 2 / (residues * poles)).sum(axis=-1)


def branch_history(states, previous, weight, weight_previous, label) -> np.ndarray:
    """h_z = w_n z_n + w_p z_n-1 of a BDF step (previous None is only allowed without a w_p term: RuntimeError)."""
    history = weight * states
    if weight_previous:
        if previous is None:
            raise RuntimeError(f'{label}: a BDF2 step without the branch states one step back')
        history = history + weight_previous * previous
    return history


def check_band(f_min, f_max, n_poles, label='Foster fit', min_poles=1) -> tuple:
    """(f_min, f_max, n_poles) as float, float, int; ValueError unless 0 < f_min < f_max (finite) and min_poles <=
    n_poles <= MAX_POLES."""
    f_min, f_max, n_poles = float(f_min), float(f_max), int(n_poles)
    if not (math.isfinite(f_min) and math.isfinite(f_max) and 0.0 < f_min < f_max):
        raise ValueError(f'{label}: needs 0 < f_min < f_max (finite, Hz), got f_min = {f_min!r}, f_max = {f_max!r}')
    if not min_poles <= n_poles <= MAX_POLES:
        raise ValueError(f'{label}: n_poles must be {min_poles} .. {MAX_POLES}, got {n_poles}')
    return f_min, f_max, n_poles


def log_samples(low, high, per_decade, minimum) -> np.ndarray:
    count = max(int(math.ceil(per_decade * math.log10(high / low))) + 1, minimum)
    return np.geomspace(low, high, count)


def fit_foster(target, f_min, f_max, n_poles, constant=None) -> FosterSeries:
    """Passive RATE FosterSeries (constant, slope, residues all >= 0, branches with residue 0 dropped) of the response
    target(s) (a callable of a complex array s = j omega [rad/s]) over [f_min, f_max] Hz: poles log-spaced over the
    band widened by POLE_EXTENSION, s normalised by the band centre, non-negative least squares on the real and
    imaginary parts of the residuals relative to |target| (constant None: fitted) or to |target - constant| (a given
    constant, e.g. an exact dc value: the dispersive part is then fitted to its own relative accuracy)."""
    from scipy.optimize import nnls
    f_min, f_max, n_poles = check_band(f_min, f_max, n_poles)
    omega_min, omega_max = 2.0 * math.pi * f_min, 2.0 * math.pi * f_max
    centre = math.sqrt(omega_min * omega_max)
    x = log_samples(omega_min / centre, omega_max / centre, FIT_SAMPLES_PER_DECADE, MIN_FIT_SAMPLES)
    poles = np.geomspace(omega_min / centre / POLE_EXTENSION, omega_max / centre * POLE_EXTENSION, n_poles)
    s = 1j * x
    values = np.asarray(target(centre * s), dtype=np.complex128)
    rest = values if constant is None else values - float(constant)
    branches = [s[:, None], s[:, None] / (s[:, None] + poles[None, :])]
    columns = np.concatenate(([np.ones((x.size, 1))] if constant is None else []) + branches, axis=1)
    weight = np.abs(rest)
    if not (weight > 0.0).all():
        raise ValueError('Foster fit: the fitted part of the response vanishes inside the band')
    scale = 1.0 / weight
    rows = columns * scale[:, None]
    matrix = np.concatenate([rows.real, rows.imag], axis=0)
    rhs = np.concatenate([(rest * scale).real, (rest * scale).imag])
    norms = np.linalg.norm(matrix, axis=0)
    coefficients, _ = nnls(matrix / norms, rhs, maxiter=50 * matrix.shape[1])
    coefficients = coefficients / norms
    if constant is None:
        fitted_constant, coefficients = float(coefficients[0]), coefficients[1:]
    else:
        fitted_constant = float(constant)
    residues = coefficients[1:]
    keep = residues > 0.0
    return FosterSeries(fitted_constant, float(coefficients[0]) / centre, residues[keep], poles[keep] * centre)


def fit_error(series, target, f_min, f_max, constant=None, samples_per_decade=CHECK_SAMPLES_PER_DECADE) -> float:
    """Max over [f_min, f_max] Hz of |series(j omega) - target(j omega)| / |target| (constant given: / |target -
    constant|, the error of the dispersive part)."""
    omega = 2.0 * math.pi * log_samples(float(f_min), float(f_max), samples_per_decade, 2)
    exact = np.asarray(target(1j * omega), dtype=np.complex128)
    reference = exact if constant is None else exact - float(constant)
    return float(np.max(np.abs(series.value(1j * omega) - exact) / np.abs(reference)))
