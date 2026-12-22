"""Nonlinear Schrodinger envelopes along a guide on plain numbers (host numpy): symmetric split-step Fourier propagation
of a pulse envelope with group velocity dispersion, Kerr nonlinearity and loss, the soliton numbers (dispersion length,
fundamental and higher-order soliton power, soliton period) and the conversions from the band and Kerr results of the
solid (beta2, the wavenumber Kerr gamma, the attenuation)."""
# Convention exp(+j omega t): the guided field is Re{A(z, T) exp(j (omega0 t - k0 z))} x the mode profile, T = t - z /
# v_g the retarded time, |A|^2 = power [W]. A spectral component exp(j Omega T) travels with k(omega0 + Omega) = k0 + k1
# Omega + beta2 Omega^2 / 2 (beta2 = d^2k/domega^2 [s^2/m]) and a power P adds gamma P to the wavenumber (gamma
# [1/(W m)]: delta k = +gamma P, the optics meaning: gamma > 0 is a Kerr effect that slows the phase), so
#   dA/dz = +j (beta2 / 2) d^2A/dT^2 - j gamma |A|^2 A - (alpha / 2) A        (alpha [1/m] power attenuation)
# Its complex conjugate is the optics form (Agrawal, exp(-i omega t)): dA'/dz = -i (beta2 / 2) d^2A'/dT^2 + i gamma
# |A'|^2 A' - (alpha / 2) A' with A' = conj(A) and the same beta2, gamma, alpha: every optics result carries over with
# phases conjugated. Bright solitons need beta2 gamma < 0 (as in optics: anomalous beta2 < 0 with gamma > 0):
#   A = sqrt(P0) sech(T / T0) exp(j sign(beta2) z / (2 L_D)),  P0 = |beta2| / (|gamma| T0^2),  L_D = T0^2 / |beta2|,
#   N^2 = |gamma| P T0^2 / |beta2| (soliton order), period z0 = (pi / 2) L_D (an N = 2 pulse returns there).
# From the solid (frequency-shift sign): a travelling mode whose frequency at fixed k shifts by Delta omega = K' W for a
# line energy W [J/m] (K' [rad/s per (J/m)], > 0 hardening) carries P = v_g W, and at fixed omega the wavenumber
# shifts by delta k = -Delta omega / v_g (d omega = v_g dk + K' dW = 0), so
#   gamma = -K' / v_g^2 (the mechanics kerr_coefficients' gamma_nls already is this gamma: pass it unchanged); a
#   frequency-sign Kerr gamma_f = K' / v_g^2 from elsewhere enters as -gamma_f.
# A hardening guide (K' > 0, gamma < 0) carries bright solitons where beta2 > 0 (Lighthill: d^2omega/dk^2 K' < 0, with
# d^2omega/dk^2 = -beta2 v_g^3). beta2 from a band: -(d^2omega/dk^2) / v_g^3, or -(dv_g/domega) / v_g^2. alpha from a
# mode's temporal Q: omega / (Q v_g).
# Split-step (Strang): half linear step exp(h (-j (beta2 / 2) Omega^2 - alpha / 2) / 2) in the spectrum (numpy fft:
# A = ifft(spectrum) has exp(+j Omega T) with Omega = 2 pi fftfreq), full nonlinear step A exp(-j gamma |A|^2 h) (exact:
# it keeps |A|), half linear step; consecutive half steps merged. Global error O(h^2) on a periodic window (the pulse
# and its spectrum must decay inside it); the linear and nonlinear parts alone are exact.
# Solid results that feed these: band_dispersion (group_velocity [m/s], gvd_beta2 [s^2/m]; or dispersion_curvature
# [m^2/s] through beta2_from_curvature), kerr_coefficients of a Bloch cell (gamma_nls [1/(W m)], this module's gamma
# sign, used as it is; or shift_per_energy [rad/s per (J/m)] through wavenumber_kerr(shift_per_line_energy=)).
import math

import numpy as np

from ..core.model_check import SCRIPT_STRICT

SECH_FWHM = 2.0 * math.log(1.0 + math.sqrt(2.0))   # FWHM of sech^2(T / T0) in units of T0 (1.7627)


def _positive(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0, got {value!r}')
    return value


def _finite(name, value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return value


# ---- conversions ----
def wavenumber_kerr(group_velocity=None, shift_per_line_energy=None, frequency_gamma=None) -> float:
    """gamma [1/(W m)] of the envelope equation (delta k = gamma P) from the frequency shift per line energy K' [rad/s
    per (J/m)] and v_g [m/s] (gamma = -K' / v_g^2), or from a frequency-sign gamma_f = K' / v_g^2 (gamma = -gamma_f);
    exactly one of the two. The mechanics kerr_coefficients' gamma_nls is already gamma: never pass it here."""
    if (shift_per_line_energy is None) == (frequency_gamma is None):
        raise ValueError('wavenumber_kerr: give exactly one of shift_per_line_energy (with group_velocity) and '
                         'frequency_gamma')
    if frequency_gamma is not None:
        return -_finite('frequency_gamma', frequency_gamma)
    velocity = _positive('group_velocity', group_velocity)
    return -_finite('shift_per_line_energy', shift_per_line_energy) / (velocity * velocity)


def beta2_from_curvature(group_velocity, curvature) -> float:
    """beta2 = d^2k/domega^2 [s^2/m] of a band's curvature d^2omega/dk^2 [m^2/s] at group velocity v_g: -curvature /
    v_g^3."""
    return -_finite('curvature', curvature) / _positive('group_velocity', group_velocity) ** 3


def attenuation_from_quality(angular_frequency, group_velocity, quality_factor) -> float:
    """Power attenuation alpha = omega / (Q v_g) [1/m] of a travelling mode whose energy decays at omega / Q."""
    return (_positive('angular_frequency', angular_frequency)
            / (_positive('quality_factor', quality_factor) * _positive('group_velocity', group_velocity)))


# ---- soliton numbers ----
def dispersion_length(t0, beta2) -> float:
    """L_D = T0^2 / |beta2| [m] (T0 [s] the sech width: FWHM / SECH_FWHM)."""
    beta2 = _finite('beta2', beta2)
    if beta2 == 0.0:
        raise ValueError('dispersion_length: beta2 = 0 (no dispersion: infinite length)')
    return _positive('t0', t0) ** 2 / abs(beta2)


def nonlinear_length(power, gamma) -> float:
    """L_NL = 1 / (|gamma| P) [m]."""
    gamma = _finite('gamma', gamma)
    if gamma == 0.0:
        raise ValueError('nonlinear_length: gamma = 0 (linear guide: infinite length)')
    return 1.0 / (abs(gamma) * _positive('power', power))


def _bright(beta2, gamma) -> None:
    if not _finite('beta2', beta2) * _finite('gamma', gamma) < 0.0:
        raise ValueError(f'no bright soliton: needs beta2 gamma < 0 (beta2 = {beta2:.4g} s^2/m, gamma = {gamma:.4g} '
                         '1/(W m); a hardening guide has gamma < 0 and needs beta2 > 0)')


def soliton_power(t0, beta2, gamma, order=1.0) -> float:
    """Peak power N^2 |beta2| / (|gamma| T0^2) [W] of a soliton of order N (1: fundamental); ValueError unless beta2
    gamma < 0."""
    _bright(beta2, gamma)
    return _positive('order', order) ** 2 * abs(beta2) / (abs(gamma) * _positive('t0', t0) ** 2)


def soliton_order(power, t0, beta2, gamma) -> float:
    """N = sqrt(|gamma| P T0^2 / |beta2|)."""
    return math.sqrt(abs(_finite('gamma', gamma)) * _positive('power', power) * _positive('t0', t0) ** 2
                     / abs(_finite('beta2', beta2)))


def soliton_period(t0, beta2) -> float:
    """z0 = (pi / 2) L_D [m]."""
    return 0.5 * math.pi * dispersion_length(t0, beta2)


def sech_pulse(times, t0, power):
    """sqrt(P) sech(T / T0) (complex) at retarded times T [s]."""
    argument = np.asarray(times, dtype=np.float64) / _positive('t0', t0)
    return math.sqrt(_positive('power', power)) / np.cosh(argument) + 0j


def fundamental_soliton(times, z, t0, beta2, gamma):
    """Exact fundamental soliton sqrt(P0) sech(T / T0) exp(j sign(beta2) z / (2 L_D)) at distance z [m] (lossless)."""
    power = soliton_power(t0, beta2, gamma)
    phase = math.copysign(1.0, beta2) * float(z) / (2.0 * dispersion_length(t0, beta2))
    return sech_pulse(times, t0, power) * np.exp(1j * phase)


def time_grid(n_points, window):
    """(T (n,) [s] centred on 0, spacing dT) of a periodic window [s] with n points (even n puts a sample at T = 0)."""
    n_points = int(n_points)
    if n_points < 4:
        raise ValueError(f'time_grid: needs >= 4 points, got {n_points!r}')
    spacing = _positive('window', window) / n_points
    return (np.arange(n_points) - n_points // 2) * spacing, spacing


# ---- propagation ----
def propagate(envelope, dt, length, steps, beta2, gamma, alpha=0.0, n_records=0, model_check=SCRIPT_STRICT) -> dict:
    """Split-step Fourier (module header) of envelopes A(T) (..., n) [sqrt(W)] on a uniform periodic T grid of
    spacing dt [s] over `length` [m] in `steps` equal steps; beta2 [s^2/m], gamma [1/(W m)], alpha [1/m] (a gain,
    alpha < 0, goes to model_check.refuse). {'envelope' (..., n) at length, 'z' (n_records + 1,), 'records' (n_records
    + 1, ..., n) (with n_records > 0: equally spaced, 0 and length included; steps must be a multiple of
    n_records)}."""
    field = np.array(envelope, dtype=np.complex128)
    if field.ndim < 1 or field.shape[-1] < 4 or not np.all(np.isfinite(field)):
        raise ValueError('propagate: envelope must be finite with >= 4 samples along its last axis')
    dt, length = _positive('dt', dt), _positive('length', length)
    steps, n_records = int(steps), int(n_records)
    if steps < 1 or n_records < 0 or (n_records and steps % n_records):
        raise ValueError(f'propagate: steps >= 1 and a multiple of n_records >= 0, got {steps!r}, {n_records!r}')
    beta2, gamma, alpha = _finite('beta2', beta2), _finite('gamma', gamma), _finite('alpha', alpha)
    if alpha < 0.0:
        model_check.refuse(f'propagate: alpha must be >= 0 (a passive guide), got {alpha!r}',
                           'the guide amplifies every frequency by the same constant gain: no gain bandwidth, '
                           'saturation or noise')
    h = length / steps
    omega = 2.0 * math.pi * np.fft.fftfreq(field.shape[-1], dt)
    half = np.exp(0.5 * h * (-0.5j * beta2 * omega * omega - 0.5 * alpha))
    full = half * half
    nonlinear = -1j * gamma * h
    every = steps // n_records if n_records else 0
    records = [field.copy()] if n_records else None
    spectrum = np.fft.fft(field, axis=-1)
    spectrum *= half
    for index in range(1, steps + 1):
        field = np.fft.ifft(spectrum, axis=-1)
        field *= np.exp(nonlinear * (field.real * field.real + field.imag * field.imag))
        spectrum = np.fft.fft(field, axis=-1)
        if index == steps:
            spectrum *= half
        else:
            if every and index % every == 0:
                records.append(np.fft.ifft(spectrum * half, axis=-1))
            spectrum *= full
    field = np.fft.ifft(spectrum, axis=-1)
    result = {'envelope': field}
    if n_records:
        records.append(field)
        result['z'] = np.linspace(0.0, length, n_records + 1)
        result['records'] = np.stack(records)
    return result
