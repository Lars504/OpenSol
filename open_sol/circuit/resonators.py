"""Classical Kerr (Duffing) resonators in coupled-mode form on plain numbers (host numpy): steady states at a drive
frequency and their stability, the bistability onset and hysteresis turning points in closed form, the S-parameters of
the reflection / side-coupled / travelling-wave / in-line / two-port geometries, a fixed-step RK4 integrator with
quasi-static drive sweeps, drives that vary in time and thermal noise (resonator_dynamics), conversions from the
membrane's resonance table and the solid's Duffing and Kerr tables, and the Lorentzian / Fano fit of a resonance line
(omega0, kappa_i, kappa_e)."""
# Convention exp(+j omega t) (as the mechanics frequency_response study). Angular frequencies and rates in rad/s; an
# argument named `frequency` is in Hz (a result table's column) and converted once. Mode amplitude a with |a|^2 =
# stored energy [J] (planar 2D tables per m of depth: J/m, and every power / drive rate below per m too); port waves s
# with |s|^2 = power [W]:
#   da/dt = (j (omega0 + K |a|^2) - kappa / 2) a + sqrt(kappa_in) s_in,   kappa = kappa_i + kappa_e
# kappa_i intrinsic, kappa_e external energy decay rates (FWHM of the line; amplitudes decay at half); K [rad/s per J]
# the Kerr shift per stored energy (> 0 hardening, < 0 softening); kappa_in the rate the drive enters through.
# Geometries (kappa_in; S-parameters with chi = 1 / (j (Delta - K n) + kappa / 2)):
#   reflection  one port:                                   kappa_e,     S11 = -1 + kappa_e chi
#   side        standing-wave mode beside a bus, radiating  kappa_e / 2, S21 = 1 - (kappa_e / 2) chi,
#               kappa_e / 2 into each direction                          S11 = -(kappa_e / 2) chi
#   travelling  travelling-wave mode (ring) coupled to the   kappa_e,     S21 = 1 - kappa_e chi, S11 = 0
#               forward direction only (its counter-propagating twin stays dark)
#   inline      two-port: the mode between two guides,      kappa_e / 2, S21 = (kappa_e / 2) chi,
#               kappa_e / 2 into each                                    S11 = -1 + (kappa_e / 2) chi
#   two_port    the mode between two guides with rates of    kappa_e,     S21 = sqrt(kappa_e kappa_out) chi,
#               its own: kappa_e to the guide that drives,                S11 = -1 + kappa_e chi
#               kappa_out to the other; kappa = kappa_i +
#               kappa_e + kappa_out (inline: kappa_e = kappa_out, there written as the halves of one kappa_e)
# Background (fano_phase theta, side / inline / two_port): with s_out = C s_in + D a, da/dt = .. + D^T s_in, energy
# conservation and time reversal ask for D^+ D = kappa_1 + kappa_2 and C conj(D) = -D of the lossless reciprocal
# scattering C of the guide without the mode. Reference planes where D is real, D = v = (sqrt kappa_1, sqrt kappa_2):
# C v = -v leaves C one angle, C = -(v v^T + exp(-2 j theta) w w^T) / |v|^2 with w = (sqrt kappa_2, -sqrt kappa_1):
#   inline, two_port  C11 = -1 + (1 - exp(-2 j theta)) kappa_2 / (kappa_1 + kappa_2),
#                     C21 = (exp(-2 j theta) - 1) sqrt(kappa_1 kappa_2) / (kappa_1 + kappa_2),  S = C + v v^T chi:
#                     a direct path between the guides, |C21| <= 2 sqrt(kappa_1 kappa_2) / (kappa_1 + kappa_2)
#   side              the same matrix at theta - pi / 2 with kappa_1 = kappa_2, times -exp(j theta) (planes where C21
#                     is real): C11 = j sin(theta), C21 = cos(theta), S = C - exp(j theta) (kappa_e / 2) chi, so
#                     S21 / C21 = 1 - (kappa_e / 2) (1 + j tan(theta)) chi: theta is the fano_phase of fit_resonance.
# The rates |D|^2 do not depend on theta: neither do kappa_in, the steady states and the fold powers. S11 of inline is
# a side line too: S11 / C11 = 1 - (kappa_e / 2) (1 + j tan(theta)) chi. A mode beside a guide with unequal rates into
# its ends needs no second angle but |C11| >= |kappa_1 - kappa_2| / (kappa_1 + kappa_2): two_port at theta - pi / 2,
# whose S21 / C21 = 1 - ((kappa_1 + kappa_2) / 2) (1 + j tan(theta)) chi.
# Linear extremes at Delta = 0: reflection |S11|^2 = ((kappa_e - kappa_i) / kappa)^2 (under / over coupling alike),
# side |S21|^2 = (kappa_i / kappa)^2 and |S11|^2 = (kappa_e / kappa)^2, travelling |S21|^2 = ((kappa_i - kappa_e) /
# kappa)^2, inline |S21|^2 = (kappa_e / kappa)^2, two_port |S21|^2 = 4 kappa_e kappa_out / kappa^2; every line has FWHM
# kappa (|S|^2 is a Lorentzian of width kappa).
# Steady state at the drive s_in = S exp(j omega t) (S real > 0), Delta = omega - omega0 (drive minus cold resonance),
# a = A exp(j omega t), n = |A|^2, drive rate R = kappa_in |S|^2 [W]:
#   n [(Delta - K n)^2 + kappa^2 / 4] = R,   A = sqrt(R) / (j (Delta - K n) + kappa / 2)
# Scaled: u = |K| n / (kappa / 2), d = sign(K) Delta / (kappa / 2), p = R |K| / (kappa / 2)^3: u [(d - u)^2 + 1] = p
# (duffing.py's x [(s - e x)^2 + 1] = g with x = u, e s = d, g = p). Its discriminant
#   D = 4 d^3 p + 36 d p - 4 (d^2 + 1)^2 - 27 p^2
# is > 0 exactly where three real roots exist. Onset (triple root) at d = sqrt 3, p = 8 / (3 sqrt 3), u = 2 / sqrt 3:
#   Delta_c = sign(K) sqrt(3) kappa / 2,  R_c = kappa^3 / (3 sqrt(3) |K|)  (P_c = R_c / kappa_in),
#   n_c = kappa / (sqrt(3) |K|) at the cusp, peak energy R_c / (kappa / 2)^2 = 4 kappa / (3 sqrt(3) |K|).
# Turning points at fixed d > sqrt 3: dp/du = 3 u^2 - 4 d u + d^2 + 1 = 0 at u_-+ = (2 d -+ sqrt(d^2 - 3)) / 3; the
# lower branch ends (jump up) at p_up = p(u_-), the upper branch ends (jump down) at p_down = p(u_+); as roots of D = 0
# in p: p_-+ = [b -+ sqrt(b^2 - 432 (d^2 + 1)^2)] / 54, b = 4 d^3 + 36 d (p_down taken as 8 (d^2 + 1)^2 / (b + sqrt):
# no cancellation). At fixed p > p_c the bistable detunings lie between the two positive roots of D = 0 in d:
#   d^4 - p d^3 + 2 d^2 - 9 p d + 1 + 27 p^2 / 4 = 0.
# Stability: the linearisation about A in the frame of the drive has eigenvalues -kappa / 2 +- sqrt((Delta - K n)(3 K n
# - Delta)); it is unstable exactly where dp/du < 0 (the middle root). growth = the larger real part.
# Solid tables (duffing.py: modal mass m, k = omega0^2 m, backbone kappa_b [1/m^2] of omega = omega0 (1 + kappa_b a^2),
# a the first-harmonic amplitude of the 1-m-peak mode): E = m omega0^2 a^2 / 2, so omega = omega0 + K E with
#   K = 2 kappa_b / (m omega0);  cross-Kerr of mode i by the energy of mode j (omega_i = omega_i0 (1 + c_ij a_j^2)):
#   K_ij = 2 c_ij omega_i0 / (m_j omega_j0^2).
# A modal force F cos(omega t) (duffing: G = F / (2 m omega0)) gives E [(Delta - K E)^2 + kappa^2 / 4] = F^2 / (8 m):
# the drive rate R = F^2 / (8 m), so F_c = sqrt(8 m R_c) = k a_c / Q (duffing.critical_drive_force) and the peak energy
# at the onset is m omega0^2 a_c^2 / 2 (duffing.critical_amplitude a_c).
# Fit (fit_resonance): complex S = c0 + c1 chi (variable projection: c0, c1 by linear least squares at each (omega0,
# kappa)); rho = c1 / c0 = -f kappa_e exp(j theta) with f = 1 (reflection, travelling) or 1 / 2 (side), and kappa_e =
# -Re(rho) / f (the diameter-correction rule: a Fano phase theta from a mismatched background rotates the circle
# without changing Re); inline: kappa_e = 2 |c1| (S normalised to the guides' matched waves). |S|^2 data: B + (A + C
# (omega - omega0)) / ((omega - omega0)^2 + kappa^2 / 4) (C = 0 without Fano), B = |c0|^2, Im rho = C / (2 B),
# Re rho^2 + kappa Re rho + Im rho^2 - A / B = 0: side takes kappa_e <= kappa, reflection / travelling need the coupling
# regime (under: kappa_e < kappa_i), inline kappa_e = 2 sqrt(A) (no Fano from |S|^2).
# Result tables that feed these: the membrane's resonance_table (frequency, q_factor, modal_mass [kg],
# amplitude_frequency_coefficient [1/m^2] = kappa_b; with ports loss_rate_<port> and loss_rate_internal [rad/s], sum
# omega0 / Q) -> KerrResonator.from_resonance_row; the solid's duffing_coefficients (frequency [Hz], modal_mass,
# backbone_coefficient) -> from_resonance_row / from_duffing; kerr_coefficients (kerr_coefficient
# [1/m^2] with the same peak-1-m normalisation, or shift_per_energy [rad/s per J] = K directly); damped modes'
# quality factor -> decay_rate; a waveguide_port feature's S table of the frequency_response study (one complex S per
# (port:mode) channel pair) -> fit_resonance (frequency [Hz] x 2 pi).
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT

GEOMETRIES = ('reflection', 'side', 'travelling', 'inline', 'two_port')
REGIMES = ('under', 'over')
_INPUT_FRACTION = {'reflection': 1.0, 'side': 0.5, 'travelling': 1.0, 'inline': 0.5,
                   'two_port': 1.0}   # kappa_in / kappa_e
_BACKGROUND_GEOMETRIES = ('side', 'inline', 'two_port')   # where the wave has a way past the mode (fano_phase)
_EXTERNAL_FRACTION = {'reflection': 1.0, 'side': 0.5, 'travelling': 1.0}   # f of rho = -f kappa_e exp(j theta)
SQRT3 = math.sqrt(3.0)
ONSET_SCALED_DETUNING = SQRT3                 # d at the onset of bistability
ONSET_SCALED_POWER = 8.0 / (3.0 * SQRT3)      # p at the onset
ONSET_SCALED_ENERGY = 2.0 / SQRT3             # u at the cusp
RK4_STABILITY = 2.5           # largest |rate| x dt accepted (RK4 is stable to ~2.8 on both axes)
_ROOT_TOLERANCE = 1e-7        # |Im u| / (1 + |u|) of a real root of a scaled cubic / quartic
_SETTLE_CHUNK = 4.0           # sweep: time between settling checks, in units of 1 / (kappa / 2)
_SETTLE_LIMIT = 4e4           # sweep: default longest settling time per point, in units of 1 / kappa
CLAMPED_Q = 'total_q_factor'   # the same: q_factor and the clamps with a mobility together
LOSS_PREFIX, INTERNAL_LOSS = 'loss_rate_', 'loss_rate_internal'   # columns of a resonance table with ports [rad/s]
_AMPLITUDE_COLUMNS = ('amplitude_frequency_coefficient', 'backbone_coefficient', 'kerr_coefficient')   # c [1/m^2]
_LOSS_SUM_TOLERANCE = 1e-2    # |sum of the loss columns - omega0 / Q| / (omega0 / Q) of a consistent row
_LOSSLESS = 1e-11             # rate / omega0 that a table's infinite q_factor may stand for
_NO_LOSS = 1e-6               # a loss rate below this share of the sum is round-off (a small negative one too)
_NO_DISCRIMINANT = 1e-9       # fit of |S|^2: a discriminant / kappa^2 above minus this is the round-off of 0
_SIDE_ASYMMETRY = 1e-2        # |rate_1 - rate_2| / sum of the two guide ends that 'side' takes for equal


# ---- checks ----
def _positive(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0, got {value!r}')
    return value


def _nonnegative(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f'{name} must be finite and >= 0, got {value!r}')
    return value


def _finite_array(name, value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite')
    return array


def _nonnegative_array(name, value) -> np.ndarray:
    array = _finite_array(name, value)
    if np.any(array < 0.0):
        raise ValueError(f'{name} must be >= 0')
    return array


def step_count(duration, dt) -> int:
    """Number of equal steps of at most dt covering duration (> 0 both)."""
    duration, dt = _positive('duration', duration), _positive('dt', dt)
    return max(1, int(math.ceil(duration / dt - 1e-9)))


# ---- conversions ----
def decay_rate(angular_frequency, quality_factor) -> float:
    """Energy decay rate kappa = omega0 / Q [rad/s] (the FWHM of the line in angular frequency)."""
    return _positive('angular_frequency', angular_frequency) / _positive('quality_factor', quality_factor)


def kerr_from_coefficient(angular_frequency, coefficient, modal_mass, source_angular_frequency=None) -> float:
    """Kerr shift per stored energy [rad/s per J] of a mode of angular frequency omega_i whose frequency follows omega_i
    = omega_i0 (1 + c a_j^2) (c [1/m^2]: duffing backbone_coefficient or kerr_coefficient, peak-1-m modes) with a_j the
    first-harmonic amplitude of the source mode (modal mass m_j, omega_j; default the mode itself): 2 c omega_i /
    (m_j omega_j^2), i.e. 2 c / (m omega0) for self-Kerr. Planar 2D tables (mass per m of depth): per (J/m)."""
    omega = _positive('angular_frequency', angular_frequency)
    source = omega if source_angular_frequency is None else _positive('source_angular_frequency',
                                                                      source_angular_frequency)
    coefficient = float(coefficient)
    if not math.isfinite(coefficient):
        raise ValueError(f'coefficient must be finite, got {coefficient!r}')
    return 2.0 * coefficient * omega / (_positive('modal_mass', modal_mass) * source * source)


def modal_energy(amplitude, modal_mass, angular_frequency):
    """Stored energy m omega0^2 a^2 / 2 [J] of first-harmonic modal amplitudes a [m]."""
    omega = _positive('angular_frequency', angular_frequency)
    return 0.5 * _positive('modal_mass', modal_mass) * omega * omega * np.asarray(amplitude, dtype=np.float64) ** 2


def modal_amplitude(energy, modal_mass, angular_frequency):
    """First-harmonic modal amplitude sqrt(2 E / (m omega0^2)) [m] of stored energies E [J] (NaN, e.g. a missing
    middle branch, stays NaN)."""
    omega = _positive('angular_frequency', angular_frequency)
    energy = np.asarray(energy, dtype=np.float64)
    if np.any(energy < 0.0) or np.any(np.isinf(energy)):
        raise ValueError('modal_amplitude: energies must be >= 0 and finite (NaN passes through)')
    return np.sqrt(2.0 * energy / (_positive('modal_mass', modal_mass) * omega * omega))


def drive_rate_from_force(force, modal_mass):
    """Drive rate R = F^2 / (8 m) [W] of a modal force amplitude F cos(omega t) [N] (the R of kappa_in |S|^2)."""
    force = _finite_array('force', force)
    return force * force / (8.0 * _positive('modal_mass', modal_mass))


def force_from_drive_rate(drive_rate, modal_mass):
    """Modal force amplitude sqrt(8 m R) [N] of a drive rate R [W]."""
    return np.sqrt(8.0 * _positive('modal_mass', modal_mass) * _nonnegative_array('drive_rate', drive_rate))


def input_rate(kappa_e, geometry) -> float:
    """kappa_in [rad/s] the drive of the geometry enters through (kappa_e or kappa_e / 2: module header)."""
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {', '.join(GEOMETRIES)}, got {geometry!r}")
    return _INPUT_FRACTION[geometry] * _nonnegative('kappa_e', kappa_e)


# ---- scaled closed forms ----
def scaled_roots(detuning, power) -> np.ndarray:
    """(n, 3) real roots u >= 0 of u [(d - u)^2 + 1] = p (lower, middle, upper) at scaled detunings d and powers p >= 0
    (broadcast, flattened); one real root: lower = upper = it, middle NaN. Companion eigenvalues, real when |Im u| <=
    1e-7 (1 + |u|), then two Newton polishes."""
    d, p = np.broadcast_arrays(_finite_array('detuning', detuning), _nonnegative_array('power', power))
    d, p = d.reshape(-1), p.reshape(-1)
    companion = np.zeros((d.size, 3, 3))
    companion[:, 0, 0] = 2.0 * d                 # -c2 of u^3 + c2 u^2 + c1 u + c0, c2 = -2 d
    companion[:, 0, 1] = -(d * d + 1.0)          # -c1
    companion[:, 0, 2] = p                       # -c0, c0 = -p
    companion[:, 1, 0] = 1.0
    companion[:, 2, 1] = 1.0
    roots = np.linalg.eigvals(companion)
    real = np.abs(roots.imag) <= _ROOT_TOLERANCE * (1.0 + np.abs(roots))
    values = np.where(real, roots.real, np.nan)
    dd = d[:, None]
    for _ in range(2):   # simple roots: two Newton steps reach round-off; near a double root the slope guard holds
        residual = values * ((dd - values) ** 2 + 1.0) - p[:, None]
        slope = 3.0 * values ** 2 - 4.0 * dd * values + dd * dd + 1.0
        usable = np.abs(slope) > 1e-8 * (1.0 + values ** 2)
        values = values - np.nan_to_num(np.where(usable, residual / np.where(usable, slope, 1.0), 0.0))
    values = np.sort(values, axis=1)   # NaN last
    count = np.sum(np.isfinite(values), axis=1)
    if np.any(count == 0):
        raise ArithmeticError('scaled_roots: a cubic without a real root (round-off beyond the tolerance)')
    result = np.full((d.size, 3), np.nan)
    result[:, 0] = values[:, 0]
    result[:, 2] = values[np.arange(d.size), count - 1]
    three = count == 3
    result[three, 1] = values[three, 1]
    return result


def fold_scaled_powers(detuning) -> tuple:
    """(p_up, p_down) arrays like d: the scaled drive where the lower branch ends (jump up) and where the upper branch
    ends (jump down), the roots of the discriminant in p; NaN where d <= sqrt 3 (no bistability)."""
    d = _finite_array('detuning', detuning)
    b = 4.0 * d ** 3 + 36.0 * d
    disc = b * b - 432.0 * (d * d + 1.0) ** 2
    bistable = (d > SQRT3) & (disc >= 0.0)
    root = np.sqrt(np.where(bistable, disc, 0.0))
    up = np.where(bistable, (b + root) / 54.0, np.nan)
    down = np.where(bistable, 8.0 * (d * d + 1.0) ** 2 / np.where(bistable, b + root, 1.0), np.nan)
    return up, down


def fold_scaled_detunings(power) -> tuple:
    """(d_low, d_high) arrays like p: the scaled detunings bounding the bistable window at drive p (the two positive
    roots of the discriminant in d); NaN where p <= 8 / (3 sqrt 3)."""
    p = _nonnegative_array('power', power)
    shape = p.shape
    flat = p.reshape(-1)
    companion = np.zeros((flat.size, 4, 4))
    companion[:, 0, 0] = flat                            # d^4 - p d^3 + 2 d^2 - 9 p d + (1 + 27 p^2 / 4)
    companion[:, 0, 1] = -2.0
    companion[:, 0, 2] = 9.0 * flat
    companion[:, 0, 3] = -(1.0 + 6.75 * flat * flat)
    companion[:, 1, 0] = companion[:, 2, 1] = companion[:, 3, 2] = 1.0
    roots = np.linalg.eigvals(companion)
    order = np.argsort(np.abs(roots.imag), axis=1)[:, :2]   # the real pair (the other pair is complex)
    pair = np.sort(np.take_along_axis(roots, order, axis=1).real, axis=1)
    pp = flat[:, None]
    for _ in range(2):
        residual = (((pair - pp) * pair + 2.0) * pair - 9.0 * pp) * pair + 1.0 + 6.75 * pp * pp
        slope = ((4.0 * pair - 3.0 * pp) * pair + 4.0) * pair - 9.0 * pp
        usable = np.abs(slope) > 1e-8 * (1.0 + pair ** 3)
        pair = pair - np.where(usable, residual / np.where(usable, slope, 1.0), 0.0)
    bistable = flat > ONSET_SCALED_POWER
    low = np.where(bistable, pair[:, 0], np.nan).reshape(shape)
    high = np.where(bistable, pair[:, 1], np.nan).reshape(shape)
    return low, high


# ---- the resonator ----
@dataclass(frozen=True)
class KerrResonator:
    """One Kerr (Duffing) mode with its ports, e.g. a drum that stiffens when it stretches, between waveguides: its two
    stable states (bistability), S-parameters, pulses and switching in time, thermal noise.

    From a model's result: from_resonance_row. By numbers: omega0 [rad/s], kappa_i / kappa_e [rad/s] (energy decay
    rates), kerr K [rad/s per J] and the port geometry (GEOMETRIES: 'reflection' one port, 'two_port' between two
    guides, 'side' beside a guide, 'travelling' a ring, 'inline' between two guides that take equal halves of kappa_e;
    module header for kappa_in and the S-parameters). kappa_e = 0 is a portless mode driven by a
    force (drive rates only). kappa_out [rad/s] belongs to geometry 'two_port' alone: the rate into the second port,
    where kappa_e is that of the port the drive comes in at (driven from the other side: swap the two).

    fano_phase [rad]: part of the wave takes another way than through the mode, which skews the line (a
    Fano line); every lossless background conserves power, and the switching powers do not depend on it. 0: none.
    'side': the guide reflects by itself (sin^2 of the angle, cos^2 passes); it is the 'fano_phase' that
    fit_resonance(omega, S21, 'side', fano=True) gives. 'inline', 'two_port': a direct path between the guides (of
    'inline' sin^2 of the angle passes; fit S11 as 'side' for it). A mode beside a guide with unequal rates into its
    two ends: 'two_port' with the angle of 'side' - pi/2 (the 'side' fit of its S21 gives this angle and, as kappa_e,
    the sum of the two rates). The other geometries have one way only: 0."""
    omega0: float
    kappa_i: float
    kappa_e: float = 0.0
    kerr: float = 0.0
    geometry: str = 'reflection'
    kappa_out: float = 0.0
    fano_phase: float = 0.0

    def __post_init__(self):
        _positive('omega0', self.omega0)
        _nonnegative('kappa_i', self.kappa_i)
        _nonnegative('kappa_e', self.kappa_e)
        _nonnegative('kappa_out', self.kappa_out)
        if self.kappa_out > 0.0 and self.geometry != 'two_port':
            raise ValueError(f"KerrResonator: kappa_out is the second port of geometry 'two_port', not of "
                             f'{self.geometry!r}')
        if not self.kappa > 0.0:
            raise ValueError('KerrResonator: kappa_i + kappa_e must be > 0 (an undamped mode has no steady state)')
        if not math.isfinite(float(self.kerr)):
            raise ValueError(f'KerrResonator: kerr must be finite, got {self.kerr!r}')
        input_rate(self.kappa_e, self.geometry)
        if not abs(float(self.fano_phase)) <= math.pi:
            raise ValueError(f'KerrResonator: fano_phase must be an angle in rad within -pi .. pi, got '
                             f'{self.fano_phase!r}')
        if self.fano_phase != 0.0 and self.geometry not in _BACKGROUND_GEOMETRIES:
            raise ValueError(f"KerrResonator: geometry {self.geometry!r} has no second way for the wave: fano_phase "
                             f"belongs to {', '.join(_BACKGROUND_GEOMETRIES)}")
        if self.fano_phase != 0.0 and self.kappa_e + self.kappa_out == 0.0:
            raise ValueError('KerrResonator: fano_phase needs a port (kappa_e or kappa_out > 0)')

    @classmethod
    def from_quality(cls, omega0, quality_factor, external_quality=math.inf, kerr=0.0, geometry='reflection'):
        """From the intrinsic Q (kappa_i = omega0 / Q) and the external Q (inf: no port)."""
        kappa_e = 0.0 if external_quality == math.inf else decay_rate(omega0, external_quality)
        return cls(float(omega0), decay_rate(omega0, quality_factor), kappa_e, float(kerr), geometry)

    @classmethod
    def from_duffing(cls, frequency, modal_mass, backbone_coefficient, quality_factor, kappa_e=0.0,
                     geometry='reflection'):
        """From a duffing_coefficients row: frequency [Hz], modal_mass, backbone_coefficient [1/m^2] and the intrinsic
        quality factor (the feature's quality_factor or a damped mode's); kappa_e [rad/s] from a port fit."""
        omega0 = 2.0 * math.pi * _positive('frequency', frequency)
        return cls(omega0, decay_rate(omega0, quality_factor), float(kappa_e),
                   kerr_from_coefficient(omega0, backbone_coefficient, modal_mass), geometry)

    @classmethod
    def from_resonance_row(cls, row, input_port=None, output_port=None, geometry=None, kappa_e=None, kappa_out=None,
                           intrinsic_quality=None, resonance_number=None):
        """From one resonance of a result table: the membrane's resonance_table (needs sheet_youngs_modulus in the
        model), or the solid's duffing_coefficients or kerr_coefficients. row: {column: value}, or the whole result
        ({'columns', 'rows', ...}, as Results.result gives it) with the resonance_number to take.

        Loss rates, by what the row has:
        - loss_rate_<port> columns: name the input_port (the drive comes in there; optional with one port only) and,
          for a drum between two guides, the output_port: geometry 'two_port' with the rate of each. Losses into ports
          not named count as kappa_i with loss_rate_internal. geometry 'side' (a drum beside a guide whose two ends are
          the ports) needs both ends to take equal rates.
        - a finite q_factor only: the table does not say which part of omega0 / Q goes into ports, so give kappa_e (0:
          none of it) and for a second port kappa_out [rad/s]; the rest is kappa_i.
        With a total_q_factor column (clamps with a mobility) the loss into the clamps counts as kappa_i.
        - no loss (q_factor infinite or no such column): give intrinsic_quality, and kappa_e / kappa_out of ports.
        intrinsic_quality is for a model without losses in the film: omega0 / Q_i becomes kappa_i, refused where the
        row has an internal loss already.

        kerr is per J of the body that modal_mass is the mass of (a shift_per_energy column counts the whole body). The
        membrane's table gives that of the whole film; the solid's of the drawn part: of a half or quarter model
        multiply it by 2 per mirror plane, or energies, powers and thermal noise are those of the drawn part. Planar 2D
        and 1D models: per J/m.

        The table does not say what the guide does without the mode, so fano_phase is 0: fit it to the S-parameters
        of a frequency sweep (fit_resonance), then dataclasses.replace(resonator, fano_phase=...)."""
        row = _table_row(row, resonance_number)
        omega0 = 2.0 * math.pi * _positive("the row's frequency [Hz]", _cell(row, 'frequency'))
        ports, internal, total = _row_losses(row, omega0)
        kappa_i, kappa_e, kappa_out = _split_losses(ports, internal, total, omega0, input_port, output_port, kappa_e,
                                                    kappa_out, intrinsic_quality)
        if ports and geometry == 'inline':
            raise ValueError("the row has the rate of each port: take geometry 'two_port' ('inline' is its case of "
                             'equal rates)')
        if ports and geometry == 'side' and output_port is None:
            raise ValueError("geometry 'side' counts the rates into both ends of its guide: name input_port and "
                             'output_port')
        if geometry is None:
            geometry = 'two_port' if kappa_out is not None else 'reflection'
        if geometry == 'side' and kappa_out is not None:
            if abs(kappa_e - kappa_out) > _SIDE_ASYMMETRY * (kappa_e + kappa_out):
                raise ValueError(f"geometry 'side' radiates equally into both ends of its guide, the row has "
                                 f"{kappa_e:.6g} and {kappa_out:.6g} rad/s: take 'two_port', for a drum "
                                 "between two guides as it is, for one beside a guide with fano_phase = -pi/2 (the "
                                 'guide then reflects as little as such rates allow)')
            kappa_e, kappa_out = kappa_e + kappa_out, None
        if (geometry == 'two_port') != (kappa_out is not None):
            raise ValueError(f"geometry {geometry!r} does not fit "
                             f"{'two ports' if kappa_out is not None else 'one port'}: one port is 'reflection' (or "
                             "'travelling'), two are 'two_port' (a drum between two guides) or 'side' (beside one "
                             "guide)")
        return cls(omega0, kappa_i, kappa_e, _row_kerr(row, omega0), geometry, 0.0 if kappa_out is None else kappa_out)

    @property
    def kappa(self) -> float:
        return self.kappa_i + self.kappa_e + self.kappa_out

    @property
    def input_rate(self) -> float:
        return input_rate(self.kappa_e, self.geometry)

    def _port(self) -> float:
        rate = self.input_rate
        if rate <= 0.0:
            raise ValueError('KerrResonator: no port (kappa_e = 0): give drive rates [W] (drive_rate_from_force for a '
                             'modal force), not powers')
        return rate

    def drive_rates(self, power=None, drive_rate=None) -> np.ndarray:
        """R = kappa_in P [W] from port powers P [W], or the drive rates themselves (exactly one of the two)."""
        if (power is None) == (drive_rate is None):
            raise ValueError('give exactly one of power [W] (port drive) and drive_rate [W] (kappa_in P or F^2 / 8 m)')
        if power is not None:
            return self._port() * _nonnegative_array('power', power)
        return _nonnegative_array('drive_rate', drive_rate)

    def steady_state(self, detuning, power=None, drive_rate=None) -> dict:
        """Steady states at drive detunings Delta = omega - omega0 [rad/s] and port powers P [W] (or drive rates R
        [W]), broadcast: 'energy' (..., 3) [J] lower / middle / upper (one root: lower = upper, middle NaN),
        'amplitude' (..., 3) complex A [sqrt(J)] relative to a real drive wave, 'growth' (..., 3) [1/s] the larger
        real part of the linearisation's eigenvalues, 'stable' (..., 3) (growth < 0), 'n_roots' (...) 1 or 3."""
        rate = self.drive_rates(power, drive_rate)
        delta, rate = np.broadcast_arrays(_finite_array('detuning', detuning), rate)
        shape = delta.shape
        half = 0.5 * self.kappa
        if self.kerr == 0.0:
            n = rate / (delta * delta + half * half)
            energy = np.stack([n, np.full(shape, np.nan), n], axis=-1)
        else:
            sign = math.copysign(1.0, self.kerr)
            u = scaled_roots(sign * delta / half, rate * abs(self.kerr) / half ** 3)
            energy = (u * (half / abs(self.kerr))).reshape(shape + (3,))
        detuned = delta[..., None] - self.kerr * energy
        with np.errstate(invalid='ignore'):   # the NaN middle root of a single-root point
            amplitude = np.sqrt(rate)[..., None] / (1j * detuned + half)
        product = detuned * (3.0 * self.kerr * energy - delta[..., None])   # (Delta - K n)(3 K n - Delta)
        growth = -half + np.sqrt(np.maximum(product, 0.0))
        return {'energy': energy, 'amplitude': amplitude, 'growth': growth,
                'stable': np.isfinite(energy) & (growth < 0.0),
                'n_roots': np.where(np.isfinite(energy[..., 1]), 3, 1)}

    def _background(self) -> tuple:
        """(C11, C21, phase factor of the emitted waves) of the guides without the mode (module header)."""
        theta = float(self.fano_phase)
        if self.geometry == 'side':
            return 1j * math.sin(theta), math.cos(theta), complex(math.cos(theta), math.sin(theta))
        share = 0.5 if self.geometry == 'inline' else self.kappa_out / ((self.kappa_e + self.kappa_out) or 1.0)
        turned = 1.0 - complex(math.cos(2.0 * theta), -math.sin(2.0 * theta))
        return -1.0 + turned * share, -turned * math.sqrt(share * (1.0 - share)), 1.0

    def scattering(self, detuning, energy=0.0) -> dict:
        """{'S11'[, 'S21']} of the geometry (S11 at the port the drive comes in) at detunings Delta [rad/s] with
        stored energies n [J] (the Kerr-shifted line; a steady_state 'energy' column per branch), broadcast; reflection
        has S11 only."""
        delta, n = np.broadcast_arrays(_finite_array('detuning', detuning), np.asarray(energy, dtype=np.float64))
        chi = 1.0 / (1j * (delta - self.kerr * n) + 0.5 * self.kappa)
        ke = self.kappa_e
        if self.geometry == 'reflection':
            return {'S11': -1.0 + ke * chi}
        if self.geometry == 'travelling':
            return {'S11': np.zeros_like(chi), 'S21': 1.0 - ke * chi}
        reflected, passed, phase = self._background()
        if self.geometry == 'side':
            line = phase * (0.5 * ke * chi)
            return {'S11': reflected - line, 'S21': passed - line}
        if self.geometry == 'two_port':
            return {'S11': reflected + ke * chi, 'S21': passed + math.sqrt(ke * self.kappa_out) * chi}
        return {'S11': reflected + 0.5 * ke * chi, 'S21': passed + 0.5 * ke * chi}

    def outgoing_waves(self, amplitude, wave) -> dict:
        """{'reflected'[, 'transmitted']} [sqrt(W)]: the waves leaving at the ports (|.|^2 = power) for mode amplitudes
        b [sqrt(J)] under an incoming wave s [sqrt(W)] at the input port, both in the frame of the drive, broadcast;
        settled, they are S11 s and S21 s. {} for a mode without ports."""
        if self.kappa_e == 0.0 and self.kappa_out == 0.0:
            return {}
        b, s = np.broadcast_arrays(np.asarray(amplitude, dtype=np.complex128), np.asarray(wave, dtype=np.complex128))
        emitted = math.sqrt(self.input_rate) * b
        if self.geometry == 'reflection':
            return {'reflected': emitted - s}
        if self.geometry == 'travelling':
            return {'reflected': np.zeros_like(emitted), 'transmitted': s - emitted}
        reflected, passed, phase = self._background()
        if self.geometry == 'side':
            return {'reflected': reflected * s - phase * emitted, 'transmitted': passed * s - phase * emitted}
        second = emitted if self.geometry == 'inline' else math.sqrt(self.kappa_out) * b
        return {'reflected': reflected * s + emitted, 'transmitted': passed * s + second}

    def bistability_onset(self) -> dict:
        """The cusp: {'detuning' sign(K) sqrt(3) kappa / 2 [rad/s], 'drive_rate' R_c = kappa^3 / (3 sqrt(3) |K|) [W],
        'power' R_c / kappa_in [W] (inf without a port), 'energy' kappa / (sqrt(3) |K|) at the cusp, 'peak_energy'
        R_c / (kappa / 2)^2 [J] (the linear peak at that drive: duffing's critical amplitude)}. ValueError for K = 0."""
        if self.kerr == 0.0:
            raise ValueError('KerrResonator: kerr = 0 is a linear resonator: never bistable')
        kappa, kerr = self.kappa, abs(self.kerr)
        rate = kappa ** 3 / (3.0 * SQRT3 * kerr)
        return {'detuning': math.copysign(SQRT3 * 0.5 * kappa, self.kerr), 'drive_rate': rate,
                'power': rate / self.input_rate if self.input_rate > 0.0 else math.inf,
                'energy': kappa / (SQRT3 * kerr), 'peak_energy': rate / (0.5 * kappa) ** 2}

    def fold_powers(self, detuning, rates=False) -> dict:
        """{'up', 'down'} like detuning: the port power [W] (drive rate with rates=True) where the lower branch ends
        (jump up in an upward sweep) and where the upper branch ends (jump down); NaN outside the bistable side
        (|Delta| <= sqrt(3) kappa / 2, or Delta of the other sign than K)."""
        delta = _finite_array('detuning', detuning)
        if self.kerr == 0.0:
            nothing = np.full(delta.shape, np.nan)
            return {'up': nothing, 'down': nothing.copy()}
        half = 0.5 * self.kappa
        up, down = fold_scaled_powers(math.copysign(1.0, self.kerr) * delta / half)
        factor = half ** 3 / abs(self.kerr) / (1.0 if rates else self._port())
        return {'up': up * factor, 'down': down * factor}

    def fold_detunings(self, power=None, drive_rate=None) -> dict:
        """{'low', 'high'} detunings [rad/s] bounding the bistable window at a port power (or drive rate), low < high
        (both on the side of sign(K)); NaN at or below the onset."""
        rate = self.drive_rates(power, drive_rate)
        if self.kerr == 0.0:
            nothing = np.full(rate.shape, np.nan)
            return {'low': nothing, 'high': nothing.copy()}
        half = 0.5 * self.kappa
        low, high = fold_scaled_detunings(rate * abs(self.kerr) / half ** 3)
        sign = math.copysign(1.0, self.kerr)
        first, second = sign * half * low, sign * half * high
        return {'low': np.minimum(first, second), 'high': np.maximum(first, second)}

    # ---- time domain (frame of the drive: b = a exp(-j omega t)) ----
    def rotating_derivative(self, amplitude, detuning, forcing):
        """db/dt = (-j (Delta - K |b|^2) - kappa / 2) b + forcing, forcing = sqrt(kappa_in) S = sqrt(R) for a real
        drive wave [sqrt(J)/s]."""
        b = np.asarray(amplitude, dtype=np.complex128)
        return ((-1j * np.asarray(detuning) + 1j * self.kerr * (b.real * b.real + b.imag * b.imag) - 0.5 * self.kappa)
                * b + forcing)

    def _rate_bound(self, detuning, rate, initial) -> float:
        """Upper bound of the linearised rates over the run: |Delta| + 3 |K| (largest energy) + kappa / 2, the energy at
        most the peak R / (kappa / 2)^2 or the initial one."""
        half = 0.5 * self.kappa
        energy = max(float(np.max(rate)) / (half * half), float(np.max(np.abs(initial) ** 2)))
        return float(np.max(np.abs(detuning))) + 3.0 * abs(self.kerr) * energy + half

    def _checked_dt(self, dt, bound, default, model_check) -> float:
        """dt, or default / bound when None; beyond the RK4 stability limit model_check.refuse."""
        if dt is None:
            return default / bound
        dt = _positive('dt', dt)
        if dt * bound > RK4_STABILITY:
            model_check.refuse(f'KerrResonator: dt = {dt:.4g} s is beyond the RK4 stability limit for rates up to '
                               f'{bound:.4g} 1/s (dt x rate {dt * bound:.3g} > {RK4_STABILITY}); lower dt',
                               'the run uses this step: it can grow without limit or settle on a state that is only '
                               'an artefact of the step')
        return dt

    def _rk4(self, b, detuning, forcing, dt, steps):
        linear = -1j * detuning - 0.5 * self.kappa
        kerr_j = 1j * self.kerr
        half_dt, sixth = 0.5 * dt, dt / 6.0

        def rate(x):
            return (linear + kerr_j * (x.real * x.real + x.imag * x.imag)) * x + forcing

        for _ in range(steps):
            k1 = rate(b)
            k2 = rate(b + half_dt * k1)
            k3 = rate(b + half_dt * k2)
            k4 = rate(b + dt * k3)
            b = b + sixth * (k1 + 2.0 * (k2 + k3) + k4)
        return b

    def integrate(self, detuning, duration, dt=None, power=None, drive_rate=None, initial=0.0,
                  model_check=SCRIPT_STRICT):
        """Mode amplitude b [sqrt(J)] in the frame of the drive after `duration` [s] of fixed-step RK4 (steps of at
        most dt; default a quarter of the inverse rate bound) under a constant real drive (port power or drive
        rate), from `initial`; detuning / drive / initial broadcast (a batch of independent runs). A dt beyond the RK4
        stability limit goes to model_check.refuse (core.model_check)."""
        rate = self.drive_rates(power, drive_rate)
        delta, rate, start = np.broadcast_arrays(_finite_array('detuning', detuning), rate,
                                                 np.asarray(initial, dtype=np.complex128))
        dt = self._checked_dt(dt, self._rate_bound(delta, rate, start), 0.25, model_check)
        steps = step_count(duration, dt)
        return self._rk4(start.astype(np.complex128), delta, np.sqrt(rate), float(duration) / steps, steps)

    def sweep(self, detuning, powers=None, drive_rates=None, dt=None, tolerance=1e-10, max_duration=None,
              model_check=SCRIPT_STRICT) -> dict:
        """Quasi-static drive sweep: powers / drive_rates (n_points, *batch) [W] in sweep order, each held until the
        relative residual |db/dt| / sqrt(R) <= tolerance (checked every 8 / kappa) starting from the previous point's
        state (the first from b = 0); detuning broadcast against the batch; default dt = 1 / the rate bound (only the
        settled states matter: RK4 keeps the exact fixed points at any stable step). {'drive_rate' (n, *batch),
        'energy' (n, *batch) [J], 'amplitude' (n, *batch), 'settle_time' (n,) [s]}. RuntimeError when a point does not
        settle within max_duration [s] (default 4e4 / kappa: a point on a fold settles only algebraically); ValueError
        for a zero drive; model_check: integrate."""
        if (powers is None) == (drive_rates is None):
            raise ValueError('sweep: give exactly one of powers and drive_rates')
        rates = self.drive_rates(power=powers) if powers is not None else self.drive_rates(drive_rate=drive_rates)
        if rates.ndim == 0 or rates.shape[0] < 1:
            raise ValueError('sweep: powers / drive_rates need a leading axis of sweep points')
        if np.any(rates <= 0.0):
            raise ValueError('sweep: every drive must be > 0 (the settling test is relative to the drive)')
        batch = np.broadcast_shapes(rates.shape[1:], np.shape(detuning))
        rates = np.broadcast_to(rates, (rates.shape[0],) + batch)
        delta = np.broadcast_to(_finite_array('detuning', detuning), batch)
        dt = self._checked_dt(dt, self._rate_bound(delta, rates, 0.0), 1.0, model_check)
        half = 0.5 * self.kappa
        chunk = max(1, int(math.ceil(_SETTLE_CHUNK / (half * dt))))
        limit = _SETTLE_LIMIT / self.kappa if max_duration is None else _positive('max_duration', max_duration)
        max_chunks = max(1, int(math.ceil(limit / (chunk * dt))))
        b = np.zeros(batch, dtype=np.complex128)
        energy = np.empty(rates.shape)
        amplitude = np.empty(rates.shape, dtype=np.complex128)
        settle = np.empty(rates.shape[0])
        for index in range(rates.shape[0]):
            forcing = np.sqrt(rates[index])
            for count in range(1, max_chunks + 1):
                b = self._rk4(b, delta, forcing, dt, chunk)
                residual = np.abs(self.rotating_derivative(b, delta, forcing)) / forcing
                if float(np.max(residual)) <= tolerance:
                    break
            else:
                largest = float(np.max(rates[index]))
                raise RuntimeError(f'KerrResonator.sweep: point {index} (drive rate up to {largest:.4g} W) did not '
                                   f'settle to {tolerance:g} within {limit:.4g} s (residual '
                                   f'{float(np.max(residual)):.3g}): it sits on or very near a fold; move the point')
            energy[index] = np.abs(b) ** 2
            amplitude[index] = b
            settle[index] = count * chunk * dt
        return {'drive_rate': rates, 'energy': energy, 'amplitude': amplitude, 'settle_time': settle}

    def evolve(self, times, power=None, drive_rate=None, wave=None, phase=0.0, detuning=0.0, initial=0.0, runs=None,
               temperature=0.0, seed=0, max_step=None, model_check=SCRIPT_STRICT) -> dict:
        """The mode in time under a drive that varies, with thermal noise if asked: pulses, ring-up and ring-down,
        switching between the two states.

        times (n,) [s], ascending: where the result is given, from the state `initial` [sqrt(J)] at times[0] (a
        steady_state 'amplitude' starts on a branch). The drive is one of power [W] at the input port, wave [sqrt(W)]
        there (complex) or drive_rate [W] (a force on the mode itself, F^2 / (8 m): no wave comes in at the ports);
        phase [rad] turns the first and the last. detuning [rad/s] is that of the drive from omega0; where it varies,
        amplitudes are in the frame of the drive's running phase. Each of them is a number, an array over times ((n,),
        or (n, *batch) with one drive per run; straight lines between the samples) or a function of an array of m times
        that returns (m,) or (m, *batch); it is sampled as finely as its curvature asks, but a pulse that lies wholly
        between two of the times goes unseen. runs: that many copies as leading axis of the batch.

        temperature [K] > 0 adds the Langevin force of classical equipartition, <|b|^2> = k_B T without a drive, all
        loss channels at that temperature (else give their mean weighted by the rates); seed: int or numpy Generator.
        The step follows the Kerr shift; damping and detuning are exact at any step (a linear mode takes one step per
        interval of times). max_step [s] caps it.

        {'time' (n,), 'amplitude' b, 'energy' |b|^2 [J], 'wave' (the incoming one), 'reflected'[, 'transmitted']:
        outgoing_waves, without the noise that enters at the ports and is reflected there}, each (n[, runs], *batch)."""
        from .resonator_dynamics import evolve
        return evolve(self, times, power, drive_rate, wave, phase, detuning, initial, runs, temperature, seed, max_step,
                      model_check)

    def state_loss(self, detuning, duration, temperature, power=None, drive_rate=None, branch='upper', runs=1000,
                   seed=0, model_check=SCRIPT_STRICT) -> dict:
        """How often thermal noise throws a bistable mode out of its lower or upper state: `runs` runs under a constant
        drive start on that branch and last `duration` [s]. A run is lost when, left without noise, it would settle
        on the other branch (looked at every 5 / kappa).

        {'lost': their number, 'runs', 'fraction' and 'fraction_error' (binomial), 'rate' [1/s] and 'rate_error': of
        losses at a constant rate (0 lost: rate 0, error 1 over the time watched), 'loss_time' (runs,) [s], NaN where
        the state survived}. Errors are one standard deviation, reliable from about 10 lost runs. The rate is meant for
        lifetimes long against 1 / kappa: the first few 1 / kappa, before the noise has built up, lose fewer."""
        from .resonator_dynamics import state_loss
        return state_loss(self, detuning, duration, temperature, power, drive_rate, branch, runs, seed, model_check)


# ---- rows of result tables ----
def _table_row(row, resonance_number) -> dict:
    """{column: value} of a row, or of a 'table' result and the resonance_number to take."""
    if 'rows' not in row:
        if resonance_number is not None and row.get('resonance_number') != resonance_number:
            raise ValueError(f"the row is resonance {row.get('resonance_number')}, not {resonance_number}")
        return dict(row)
    rows = [dict(zip(row['columns'], values, strict=True)) for values in row['rows']]
    if resonance_number is not None:
        rows = [found for found in rows if found.get('resonance_number') == resonance_number
                and found.get('partner', resonance_number) == resonance_number]
    if len(rows) != 1:
        raise ValueError(f'{len(rows)} rows of the table fit: give resonance_number' if resonance_number is None else
                         f'the table has {len(rows)} rows of resonance {resonance_number}')
    return rows[0]


def _cell(row, column) -> float:
    if column not in row:
        raise ValueError(f"the row has no column {column!r}; it has {', '.join(map(str, row))}")
    return float(row[column])


def _finite_cell(row, column) -> float:
    value = _cell(row, column)
    if not math.isfinite(value):
        raise ValueError(f"the row's {column} must be finite, got {value!r}")
    return value


def _row_kerr(row, omega0) -> float:
    """K [rad/s per J] of a table row."""
    if row.get('partner', row.get('resonance_number')) != row.get('resonance_number'):
        raise ValueError(f"the row is the shift of resonance {row['resonance_number']} by resonance {row['partner']} "
                         '(cross-Kerr): take the row whose partner is the resonance itself')
    if abs(float(row.get('wavenumber', math.nan))) > 0.0:   # NaN and 0: a resonator
        raise ValueError('the row is a travelling mode of a periodic cell (energies per unit length): its gamma_nls '
                         'goes into envelope.propagate')
    if 'shift_per_energy' in row:   # K itself, of the whole body
        return _finite_cell(row, 'shift_per_energy')
    column = next((name for name in _AMPLITUDE_COLUMNS if name in row), None)
    if column is None:
        raise ValueError(f"the row has none of the columns {', '.join(_AMPLITUDE_COLUMNS)}: the membrane's "
                         "resonance_table has the first when a material sets sheet_youngs_modulus, the solid's "
                         "duffing_coefficients and kerr_coefficients the others")
    return kerr_from_coefficient(omega0, _finite_cell(row, column), _finite_cell(row, 'modal_mass'))


def _row_losses(row, omega0) -> tuple:
    """({port: rate}, internal rate, total rate) [rad/s] of a row; ports None without loss columns."""
    quality = float(row.get('q_factor', math.inf))
    if math.isnan(quality) or quality <= 0.0:
        raise ValueError(f"the row's q_factor must be > 0, got {quality!r}"
                         + (' (a growing mode)' if quality < 0.0 else ''))
    total = omega0 / quality
    clamps = 0.0   # the loss into clamps with a mobility is in neither q_factor nor the loss columns
    if CLAMPED_Q in row:
        clamps = max(omega0 / _cell(row, CLAMPED_Q) - total, 0.0)
    if not any(str(column).startswith(LOSS_PREFIX) for column in row):
        return None, total + clamps, total + clamps
    rates = {column: float(value) for column, value in row.items() if str(column).startswith(LOSS_PREFIX)}
    found = math.fsum(rates.values())
    if INTERNAL_LOSS not in rates or not all(math.isfinite(rate) for rate in rates.values()):
        raise ValueError(f'the loss columns must be finite and hold {INTERNAL_LOSS}, got {rates}')
    if abs(found - total) > _LOSS_SUM_TOLERANCE * max(total, found) + _LOSSLESS * omega0:
        raise ValueError(f'the loss columns add up to {found:.6g} rad/s, 2 pi frequency / q_factor is {total:.6g}: '
                         'they must be energy decay rates in rad/s that share out the whole loss')
    if min(rates.values()) < -_NO_LOSS * found:
        raise ValueError(f'negative loss rates in the row (gain): {rates}')
    rates = {column: max(rate, 0.0) for column, rate in rates.items()}
    internal = rates.pop(INTERNAL_LOSS)
    return {column.removeprefix(LOSS_PREFIX): rate for column, rate in rates.items()}, internal + clamps, total + clamps


def _split_losses(ports, internal, total, omega0, input_port, output_port, kappa_e, kappa_out,
                  intrinsic_quality) -> tuple:
    """(kappa_i, kappa_e, kappa_out) [rad/s] of from_resonance_row; kappa_out None without a second port."""
    if ports:
        names = ', '.join(ports)
        if kappa_e is not None or kappa_out is not None:
            raise ValueError(f'the row has the loss rate of each port ({names}): name input_port / output_port, no '
                             'kappa_e / kappa_out')
        if input_port is None:
            if len(ports) > 1 or output_port is not None:
                raise ValueError(f'name the input_port, one of {names}')
            input_port = next(iter(ports))
        for port in (input_port,) if output_port is None else (input_port, output_port):
            if port not in ports:
                raise ValueError(f'the row has no port {port!r}; its ports: {names}')
        if output_port == input_port:
            raise ValueError(f'input_port and output_port are both {input_port!r}: leave output_port out for one port')
        kappa_e, kappa_out = ports[input_port], None if output_port is None else ports[output_port]
        internal += math.fsum(rate for port, rate in ports.items() if port not in (input_port, output_port))
        own = _intrinsic_rate(internal, total, omega0, intrinsic_quality)
        return own, kappa_e, kappa_out
    if input_port is not None or output_port is not None:
        raise ValueError(f'the row has no {LOSS_PREFIX}<port> columns, so ports have no rates by name: give kappa_e '
                         '(and kappa_out) in rad/s')
    if total == 0.0:   # nothing lost in the model: the ports, if any, are the caller's
        if intrinsic_quality is None:
            raise ValueError('the row has no loss (q_factor infinite or not in the table): give intrinsic_quality, the '
                             'Q of the mode without its ports')
        kappa_out = None if kappa_out is None else _nonnegative('kappa_out', kappa_out)
        return decay_rate(omega0, intrinsic_quality), _nonnegative('kappa_e', kappa_e or 0.0), kappa_out
    if ports is None and kappa_e is None:
        raise ValueError(f'the row has a total loss of {total:.6g} rad/s (2 pi frequency / q_factor) but not which '
                         'part of it goes into ports: give kappa_e [rad/s] (0 when none does), and kappa_out for a '
                         'second port, or run the eigenfrequency study with ports for the loss_rate columns')
    kappa_e = _nonnegative('kappa_e', kappa_e or 0.0)
    kappa_out = None if kappa_out is None else _nonnegative('kappa_out', kappa_out)
    rest = total - kappa_e - (kappa_out or 0.0)
    if rest < -_NO_LOSS * total:
        raise ValueError(f'kappa_e + kappa_out exceed the whole loss of the row, {total:.6g} rad/s')
    return _intrinsic_rate(max(rest, 0.0), total, omega0, intrinsic_quality), kappa_e, kappa_out


def _intrinsic_rate(internal, total, omega0, intrinsic_quality) -> float:
    if intrinsic_quality is None:
        return internal
    if internal > _NO_LOSS * total:
        raise ValueError(f'the row has {internal:.6g} rad/s of loss outside the named ports already: '
                         'intrinsic_quality is for a model without it')
    return decay_rate(omega0, intrinsic_quality)


# ---- line fit ----
def _guess(x, power):
    """(x0, width) of the strongest feature of |S|^2 samples on the scaled axis: its extremum from the median and the
    span of the contiguous samples beyond half its height."""
    base = float(np.median(power))
    excursion = power - base
    centre = int(np.argmax(np.abs(excursion)))
    beyond = np.abs(excursion) >= 0.5 * abs(excursion[centre])
    low = centre
    while low > 0 and beyond[low - 1]:
        low -= 1
    high = centre
    while high < x.size - 1 and beyond[high + 1]:
        high += 1
    spacing = float(np.min(np.diff(x)))
    return float(x[centre]), max(float(x[high] - x[low]), 2.0 * spacing)


def fit_resonance(omega, response, geometry='side', regime=None, fano=False, delay=0.0) -> dict:
    """Fit one resonance line: omega (n,) [rad/s] ascending and either complex S (the geometry's S21, S11 for
    reflection) or real |S|^2 samples. Complex data are multiplied by exp(+j omega delay) first (a known reference-
    plane delay [s]) and fitted as c0 + c1 chi (Fano phase always free); |S|^2 data as B + (A + C (omega - omega0)) /
    ((omega - omega0)^2 + kappa^2 / 4) (C only with fano=True). {'omega0', 'kappa', 'kappa_i', 'kappa_e' [rad/s],
    'background' (c0 complex, or B), 'fano_phase' [rad], 'residual' (rms misfit / rms line), 'geometry'}; kappa_e
    by the module header's rules. A side line goes on as KerrResonator(fit['omega0'], fit['kappa_i'], fit['kappa_e'],
    kerr, 'side', fano_phase=fit['fano_phase']): its S21 is normalised to a lossless guide, where |background| =
    cos(fano_phase); what the data have less is loss on the way. (inline: 'fano_phase' is the phase of the line itself,
    a reference plane, not KerrResonator's: fit S11 as 'side'.) ValueError: |S|^2 of reflection / travelling without
    regime ('under' / 'over'), inline |S|^2 with fano, or a fitted line outside 0 <= kappa_e <= kappa (wrong geometry,
    background or delay)."""
    from scipy.optimize import least_squares
    if geometry not in GEOMETRIES:
        raise ValueError(f"fit_resonance: geometry must be one of {', '.join(GEOMETRIES)}, got {geometry!r}")
    if geometry == 'two_port':
        raise ValueError("fit_resonance: S21 of a 'two_port' line holds only the product of its two rates: fit S11 of "
                         "each port as 'reflection' (kappa_e: the rate of that port, kappa_i: all the rest)")
    w = _finite_array('omega', omega).reshape(-1)
    data = np.asarray(response).reshape(-1)
    if w.size != data.size or w.size < 6:
        raise ValueError(f'fit_resonance: needs >= 6 samples of omega and response of one length, got {w.size} / '
                         f'{data.size}')
    if np.any(np.diff(w) <= 0.0):
        raise ValueError('fit_resonance: omega must be strictly ascending')
    complex_data = np.iscomplexobj(data)
    if not np.all(np.isfinite(data)):
        raise ValueError('fit_resonance: the response must be finite')
    if complex_data:
        data = data.astype(np.complex128) * np.exp(1j * w * float(delay))
        power = np.abs(data) ** 2
    else:
        if delay != 0.0:
            raise ValueError('fit_resonance: delay applies to complex S data only')
        if np.any(data < 0.0):
            raise ValueError('fit_resonance: real data are |S|^2 samples (>= 0); pass complex S as complex')
        data = data.astype(np.float64)
        power = data
        if geometry in ('reflection', 'travelling') and regime not in REGIMES:
            raise ValueError(f"fit_resonance: |S|^2 of a {geometry} line is the same for under and over coupling: give "
                             f"regime 'under' (kappa_e < kappa_i) or 'over', or fit complex S")
        if geometry == 'inline' and fano:
            raise ValueError('fit_resonance: an inline Fano line needs complex S (|S|^2 cannot split leak and line)')
    centre, scale = 0.5 * (w[0] + w[-1]), 0.5 * (w[-1] - w[0])
    x = (w - centre) / scale

    def design(params):
        x0, width = params[0], math.exp(params[1])
        if complex_data:
            return np.stack([np.ones_like(x), 1.0 / (1j * (x - x0) + 0.5 * width)], axis=1).astype(np.complex128)
        lorentz = 1.0 / ((x - x0) ** 2 + 0.25 * width * width)
        columns = [np.ones_like(x), lorentz] + ([(x - x0) * lorentz] if fano else [])
        return np.stack(columns, axis=1)

    def projected(params):
        matrix = design(params)
        coefficients = np.linalg.lstsq(matrix, data, rcond=None)[0]
        return matrix, coefficients, data - matrix @ coefficients

    def residuals(params):
        misfit = projected(params)[2]
        return np.concatenate([misfit.real, misfit.imag]) if complex_data else misfit

    x0, width = _guess(x, power)
    solution = least_squares(residuals, np.array([x0, math.log(width)]), method='lm', xtol=1e-15, ftol=1e-15,
                             gtol=1e-15, max_nfev=2000)
    _, coefficients, misfit = projected(solution.x)
    omega0, kappa = centre + scale * float(solution.x[0]), scale * math.exp(float(solution.x[1]))
    line = data - coefficients[0]
    residual = float(np.sqrt(np.mean(np.abs(misfit) ** 2) / max(np.mean(np.abs(line) ** 2), 1e-300)))
    theta = 0.0
    if complex_data:
        c0, c1 = complex(coefficients[0]), complex(coefficients[1]) * scale   # chi_scaled = scale chi
        if geometry == 'inline':
            kappa_e, theta = 2.0 * abs(c1), math.atan2(c1.imag, c1.real)
        else:
            if c0 == 0.0:
                raise ValueError(f'fit_resonance: a {geometry} line needs a nonzero background (the off-resonance S)')
            rho = c1 / c0
            kappa_e = -rho.real / _EXTERNAL_FRACTION[geometry]
            theta = math.atan2(-rho.imag, -rho.real)
        background = c0
    else:
        background = float(coefficients[0])
        a_true = float(coefficients[1]) * scale * scale                  # lorentz_scaled = scale^2 lorentz
        c_true = float(coefficients[2]) * scale if fano else 0.0        # (x - x0) lorentz_scaled = scale (..)
        if geometry == 'inline':
            if a_true < 0.0:
                raise ValueError('fit_resonance: an inline |S21|^2 line must be a peak (fitted a dip)')
            kappa_e = 2.0 * math.sqrt(a_true)
        else:
            if background <= 0.0:
                raise ValueError(f'fit_resonance: a {geometry} line needs a positive background level')
            imag = c_true / (2.0 * background)
            disc = kappa * kappa - 4.0 * (imag * imag - a_true / background)
            if -_NO_DISCRIMINANT * kappa * kappa <= disc < 0.0:   # a lossless side line has 0
                disc = 0.0
            if disc < 0.0:
                raise ValueError(f'fit_resonance: the fitted |S|^2 line (depth / width) fits no {geometry} resonator '
                                 '(negative discriminant): wrong geometry or background')
            if geometry == 'side':
                real = 0.5 * (-kappa + math.sqrt(disc))
            else:
                real = 0.5 * (-kappa + (math.sqrt(disc) if regime == 'under' else -math.sqrt(disc)))
            kappa_e = -real / _EXTERNAL_FRACTION[geometry]
            theta = math.atan2(-imag, -real)
    if not -1e-9 * kappa <= kappa_e <= kappa * (1.0 + 1e-9):
        raise ValueError(f'fit_resonance: fitted kappa_e = {kappa_e:.6g} rad/s outside [0, kappa = {kappa:.6g}] for a '
                         f'{geometry} line: wrong geometry, background or delay')
    kappa_e = min(max(kappa_e, 0.0), kappa)
    return {'omega0': omega0, 'kappa': kappa, 'kappa_i': kappa - kappa_e, 'kappa_e': kappa_e,
            'background': background, 'fano_phase': theta, 'residual': residual, 'geometry': geometry}
