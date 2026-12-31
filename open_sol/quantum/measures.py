"""Figures of merit of Gaussian states and noise spectra (host numpy): occupation, quadrature variances and squeezing,
spectra minimised over the quadrature angle, purity, symplectic eigenvalues, logarithmic negativity, thermal occupation
and the quantum fluctuation-dissipation weights."""
# Conventions (package sub file): r = (X_1, P_1, ..., X_n, P_n), X = (a + a^dag) / sqrt(2), [X, P] = i; covariance
# V_ij = <{dr_i, dr_j}> / 2, vacuum V = I / 2. The quadrature at angle theta is X_theta = X cos(theta) + P sin(theta)
# (u = (cos, sin)); its variance u^T V u. Reported variances are in shot-noise units (SNU: 2 u^T V u, vacuum 1); dB =
# 10 log10(SNU), negative below shot noise. Angles are defined modulo pi and returned in (-pi/2, pi/2].
# Occupation n = (V_xx + V_pp - 1) / 2 (fluctuations about the mean only). Purity mu = 1 / sqrt(det(2 V)).
# Symplectic eigenvalues nu_k = |eig(i Omega V)| (each twice), Omega = direct sum of [[0, 1], [-1, 0]]; physical
# states have nu_k >= 1/2. Logarithmic negativity of modes (a, b): E_N = max(0, -ln(2 nu_min)) of the partially
# transposed 4 x 4 covariance (P_b -> -P_b).
# Thermal occupation n_th = 1 / expm1(hbar W / (k_B T)) (T = 0: 0). Quantum FDT: the symmetrised fluctuation of a
# dissipative coordinate carries hbar W coth(hbar W / (2 k_B T)) = hbar |W| (2 n_th + 1) where the classical theorem
# has 2 k_B T, so a one-sided classical spectrum 4 k_B T Im(chi) / W becomes fdt_prefactor(W, T) Im(chi) / W with
# fdt_prefactor = 2 hbar |W| (2 n_th + 1) (-> 4 k_B T for hbar W << k_B T). Sideband-resolved (unsymmetrised,
# two-sided) spectra at +W / -W carry 2 hbar |W| (n_th + 1) / 2 hbar |W| n_th (S(+W) ~ n + 1: the Fourier convention
# f(W) = int f(t) exp(+i W t) dt with a(t) ~ exp(-i omega t)); the two sum to fdt_prefactor, as the two sideband
# displacement series sum to the one-sided symmetrised one.
import math

import numpy as np

from ..core.constants import HBAR, K_B

_HALF = 0.5                 # vacuum variance of one quadrature
_SMALL_ARGUMENT = 1e-6      # x = hbar W / (k_B T) below this: series x coth(x / 2) = 2 + x^2 / 6


def symplectic_form(n_modes):
    """Omega (2n x 2n) of r = (X_1, P_1, ..., X_n, P_n): [r_i, r_j] = i Omega_ij."""
    if int(n_modes) != n_modes or n_modes < 1:
        raise ValueError(f'n_modes must be a positive integer, got {n_modes!r}')
    return np.kron(np.eye(int(n_modes)), np.array([[0.0, 1.0], [-1.0, 0.0]]))


def as_covariance(covariance):
    """float64 copy of a real symmetric (2n, 2n) covariance; ValueError on a wrong shape, non-finite or asymmetric
    values."""
    matrix = np.array(covariance, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 2 or matrix.shape[0] == 0:
        raise ValueError(f'a covariance must be a square (2n, 2n) matrix, got shape {matrix.shape}')
    if not np.all(np.isfinite(matrix)):
        raise ValueError('the covariance holds non-finite values')
    scale = max(float(np.max(np.abs(matrix))), 1e-300)
    if float(np.max(np.abs(matrix - matrix.T))) > 1e-9 * scale:
        raise ValueError('the covariance is not symmetric')
    return 0.5 * (matrix + matrix.T)


def mode_block(covariance, mode=0):
    """2 x 2 covariance block (X, P) of mode index `mode`."""
    matrix = as_covariance(covariance)
    n_modes = matrix.shape[0] // 2
    if int(mode) != mode or not 0 <= mode < n_modes:
        raise ValueError(f'mode index must be in [0, {n_modes}), got {mode!r}')
    i = 2 * int(mode)
    return matrix[i:i + 2, i:i + 2]


def occupation(covariance, mode=0):
    """Mean excitation number (V_xx + V_pp - 1) / 2 of a mode about its mean (vacuum 0)."""
    block = mode_block(covariance, mode)
    return 0.5 * (block[0, 0] + block[1, 1] - 1.0)


def quadrature_vector(angle):
    """u = (cos(angle), sin(angle)): X_angle = u . (X, P)."""
    return np.array([math.cos(angle), math.sin(angle)])


def quadrature_variance(covariance, mode=0, angle=0.0):
    """Variance of X_angle of a mode in shot-noise units (2 u^T V u; vacuum 1); `angle` may be an array [rad]."""
    block = mode_block(covariance, mode)
    angles = np.asarray(angle, dtype=np.float64)
    cos, sin = np.cos(angles), np.sin(angles)
    return 2.0 * (block[0, 0] * cos * cos + 2.0 * block[0, 1] * cos * sin + block[1, 1] * sin * sin)


def to_db(snu):
    """10 log10 of a positive shot-noise-unit variance (negative = below shot noise)."""
    values = np.asarray(snu, dtype=np.float64)
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f'dB needs finite positive shot-noise-unit values, got min {np.min(values)!r}')
    result = 10.0 * np.log10(values)
    return float(result) if result.ndim == 0 else result


def from_db(db):
    """Shot-noise-unit variance of a dB value (10^(db / 10))."""
    result = 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0)
    return float(result) if result.ndim == 0 else result


def _wrap_angle(angle):
    """Angle modulo pi in (-pi/2, pi/2]."""
    wrapped = np.pi / 2.0 - np.mod(np.pi / 2.0 - angle, np.pi)
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def extremes_over_angle(matrices):
    """{'min', 'max', 'min_angle', 'max_angle'} of u^T S u over the quadrature angle for a stack (..., 2, 2) of
    symmetric (or Hermitian: the real part is used) matrices; the same units as S, angles in (-pi/2, pi/2]."""
    stack = np.asarray(matrices)
    if stack.shape[-2:] != (2, 2):
        raise ValueError(f'extremes_over_angle needs (..., 2, 2) matrices, got shape {stack.shape}')
    a = stack[..., 0, 0].real
    d = stack[..., 1, 1].real
    b = 0.5 * (stack[..., 0, 1].real + stack[..., 1, 0].real)
    mean = 0.5 * (a + d)
    radius = np.hypot(0.5 * (a - d), b)
    max_angle = 0.5 * np.arctan2(2.0 * b, a - d)
    return {'min': mean - radius, 'max': mean + radius, 'min_angle': _wrap_angle(max_angle + np.pi / 2.0),
            'max_angle': _wrap_angle(max_angle)}


def variance_extremes(covariance, mode=0):
    """{'min', 'max' (SNU), 'min_db', 'max_db', 'min_angle', 'max_angle' [rad]} of a mode's quadrature variance."""
    extremes = extremes_over_angle(2.0 * mode_block(covariance, mode))
    result = {key: float(value) for key, value in extremes.items()}
    result['min_db'] = to_db(result['min'])
    result['max_db'] = to_db(result['max'])
    return result


def purity(covariance):
    """Tr(rho^2) = 1 / sqrt(det(2 V)) of a Gaussian state (1 for pure states)."""
    sign, log_det = np.linalg.slogdet(2.0 * as_covariance(covariance))
    if sign <= 0.0:
        raise ValueError('purity: the covariance is not positive definite')
    return float(math.exp(-0.5 * log_det))


def symplectic_eigenvalues(covariance):
    """Ascending symplectic eigenvalues nu_k (n values; physical states: all >= 1/2)."""
    matrix = as_covariance(covariance)
    n_modes = matrix.shape[0] // 2
    values = np.sort(np.abs(np.linalg.eigvals(1j * symplectic_form(n_modes) @ matrix)))
    return values[0::2]


def logarithmic_negativity(covariance, mode_a, mode_b):
    """E_N = max(0, -ln(2 nu_min)) of modes (mode_a, mode_b) (indices), nu_min the smallest symplectic eigenvalue of
    the partial transpose (P_b -> -P_b); > 0 = entangled."""
    matrix = as_covariance(covariance)
    n_modes = matrix.shape[0] // 2
    for mode in (mode_a, mode_b):
        if int(mode) != mode or not 0 <= mode < n_modes:
            raise ValueError(f'mode index must be in [0, {n_modes}), got {mode!r}')
    if mode_a == mode_b:
        raise ValueError('logarithmic_negativity needs two different modes')
    slots = [2 * int(mode_a), 2 * int(mode_a) + 1, 2 * int(mode_b), 2 * int(mode_b) + 1]
    pair = matrix[np.ix_(slots, slots)]
    flip = np.diag([1.0, 1.0, 1.0, -1.0])
    nu_min = float(symplectic_eigenvalues(flip @ pair @ flip)[0])
    return max(0.0, -math.log(2.0 * nu_min))


def _frequency_temperature(omega, temperature):
    omega = np.asarray(omega, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    if np.any(~np.isfinite(omega)) or np.any(~np.isfinite(temperature)):
        raise ValueError('angular frequency and temperature must be finite')
    if np.any(temperature < 0.0):
        raise ValueError(f'temperature must be >= 0 K, got min {np.min(temperature)!r}')
    return omega, temperature


def thermal_occupation(omega, temperature):
    """Bose-Einstein n_th = 1 / (exp(hbar omega / (k_B T)) - 1) of angular frequency omega > 0 [rad/s] at T [K]
    (T = 0: 0); arrays broadcast."""
    omega, temperature = _frequency_temperature(omega, temperature)
    if np.any(omega <= 0.0):
        raise ValueError(f'thermal_occupation needs omega > 0 rad/s, got min {np.min(omega)!r}')
    with np.errstate(divide='ignore', over='ignore'):
        exponent = np.where(temperature > 0.0, HBAR * omega / (K_B * np.where(temperature > 0.0, temperature, 1.0)),
                            np.inf)
        result = 1.0 / np.expm1(exponent)
    return float(result) if result.ndim == 0 else result


def occupation_temperature(omega, occupation):
    """Temperature [K] at which a mode at omega > 0 [rad/s] holds `occupation` thermal quanta (the inverse of
    thermal_occupation; 0: 0 K)."""
    omega, occupation = float(omega), float(occupation)
    if not (math.isfinite(omega) and omega > 0.0 and math.isfinite(occupation) and occupation >= 0.0):
        raise ValueError(f'occupation_temperature needs omega > 0 rad/s and an occupation >= 0, got {omega!r}, '
                         f'{occupation!r}')
    return HBAR * omega / (K_B * math.log1p(1.0 / occupation)) if occupation > 0.0 else 0.0


def fdt_energy(omega, temperature):
    """hbar |omega| coth(hbar |omega| / (2 k_B T)) = hbar |omega| (2 n_th + 1) [J]: the quantum replacement of the
    classical 2 k_B T (its limit for hbar omega << k_B T; hbar |omega| at T = 0; 2 k_B T at omega = 0)."""
    omega, temperature = _frequency_temperature(omega, temperature)
    omega = np.abs(omega)
    thermal = K_B * temperature
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        x = np.where(temperature > 0.0, HBAR * omega / np.where(temperature > 0.0, thermal, 1.0), np.inf)
        small = x < _SMALL_ARGUMENT
        x_safe = np.where(small | ~np.isfinite(x), 1.0, x)
        general = thermal * x_safe * (1.0 + 2.0 / np.expm1(x_safe))
        result = np.where(temperature > 0.0, np.where(small, thermal * (2.0 + x * x / 6.0), general), HBAR * omega)
    return float(result) if result.ndim == 0 else result


def fdt_prefactor(omega, temperature):
    """2 hbar |omega| coth(hbar |omega| / (2 k_B T)) [J]: drop-in for the 4 k_B T of a one-sided classical FDT spectrum
    (S = 4 k_B T Im(chi) / omega -> fdt_prefactor Im(chi) / omega, symmetrised)."""
    return 2.0 * fdt_energy(omega, temperature)


def fdt_sideband_prefactors(omega, temperature):
    """(positive, negative) = (2 hbar |omega| (n_th + 1), 2 hbar |omega| n_th) [J]: prefactors of the two
    sideband-resolved (unsymmetrised, two-sided) spectra at +omega / -omega; they sum to fdt_prefactor (classical
    limit 2 k_B T each)."""
    energy = fdt_energy(omega, temperature)
    quantum = HBAR * np.abs(np.asarray(omega, dtype=np.float64))
    positive, negative = energy + quantum, energy - quantum
    if np.ndim(positive) == 0:
        return float(positive), float(negative)
    return positive, negative
