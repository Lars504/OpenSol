"""Delayed Raman response of a medium in the frequency domain (numpy only): the damped-oscillator spectrum H(Omega) of
the two-time model of silica and of a Raman line given by its shift and width."""
# h_R(t) = (tau1^2 + tau2^2) / (tau1 tau2^2) exp(-t / tau2) sin(t / tau1) for t > 0, int h_R = 1, and with exp(+j omega
# t) H(Omega) = int h_R(t) exp(-j Omega t) dt = (a^2 + b^2) / ((a + j Omega)^2 + b^2), a = 1 / tau2, b = 1 / tau1: the
# Lorentz line Omega_R^2 / (Omega_R^2 - Omega^2 + j Gamma Omega) of Omega_R^2 = a^2 + b^2, Gamma = 2 a (width at half
# height of -Im H). H(0) = 1, H(-Omega) = conj H(Omega), Im H < 0 at Omega > 0.
import math

import numpy as np

SILICA_RAMAN_FRACTION = 0.18   # Stolen et al., J. Opt. Soc. Am. B 6, 1159 (1989)
SILICA_RAMAN_TIMES = (12.2e-15, 32e-15)   # s: tau1 (1 / oscillation rate) and tau2 (decay) of the silica h_R; Blow,
#                                           Wood, IEEE J. Quantum Electron. 25, 2665 (1989)


def _positive(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0, got {value!r}')
    return value


def raman_spectrum(angular_frequency, times=SILICA_RAMAN_TIMES):
    """H(Omega) = int h_R(t) exp(-j Omega t) dt of the two-time response h_R = (tau1^2 + tau2^2) / (tau1 tau2^2)
    exp(-t / tau2) sin(t / tau1) (H(0) = 1) at offsets Omega [rad/s] from the carrier (default silica times [s])."""
    tau1, tau2 = (_positive('raman tau1', times[0]), _positive('raman tau2', times[1]))
    a, b = 1.0 / tau2, 1.0 / tau1
    omega = np.asarray(angular_frequency, dtype=np.float64)
    return (a * a + b * b) / ((a + 1j * omega) ** 2 + b * b)


def raman_delay(times=SILICA_RAMAN_TIMES) -> float:
    """First moment int t h_R(t) dt = 2 a / (a^2 + b^2) [s] of the two-time response (a = 1 / tau2, b = 1 / tau1);
    T_R = f_R x this sets the Raman shift rate."""
    a, b = 1.0 / _positive('raman tau2', times[1]), 1.0 / _positive('raman tau1', times[0])
    return 2.0 * a / (a * a + b * b)


def raman_line_times(frequency, linewidth) -> tuple:
    """(tau1, tau2) [s] of the Raman line at the shift `frequency` [Hz] with the full width at half height `linewidth`
    [Hz]; ValueError unless 0 < linewidth < 2 frequency (else no oscillation)."""
    resonance = 2.0 * math.pi * _positive('Raman frequency', frequency)
    decay = math.pi * _positive('Raman linewidth', linewidth)
    if not decay < resonance:
        raise ValueError(f'the Raman linewidth {linewidth:.4g} Hz must be below twice the Raman frequency '
                         f'{frequency:.4g} Hz')
    return 1.0 / math.sqrt((resonance - decay) * (resonance + decay)), 1.0 / decay
