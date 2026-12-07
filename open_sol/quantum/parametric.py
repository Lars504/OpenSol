"""Squeezed-light sources below threshold from plain numbers (host numpy): degenerate and non-degenerate parametric
oscillators, Kerr (four-wave-mixing) squeezing linearised about a pumped mode, their output spectra per port with escape
and detection efficiency, and the pure loss channel for squeezing carried through a lossy structure."""
# Frame of half the pump (degenerate) / of the signal and idler carriers (omega_s + omega_i = omega_pump, or 2 omega_L
# for four-wave mixing); detunings Delta = omega_frame - omega_mode (negative = the mode above the carrier), in Hz as
# Delta / (2 pi). Decay channels as in gaussian.DecayChannel (energy rates, linewidths in Hz); kappa = their sum.
# Degenerate (DPO): H = -Delta a^dag a + i (eps / 2) (a^dag^2 - a^2), eps the parametric gain rate (chi2 coupling x pump
# amplitude), pump parameter sigma = eps / (kappa / 2) = sqrt(P / P_threshold) (P_threshold at zero detuning). X (angle
# 0) is amplified, P (angle pi/2) squeezed. Threshold sigma_th = sqrt(1 + (2 Delta / kappa)^2): at or above it
# UnstableSystemError. Output of a port of escape efficiency eta_esc = kappa_port / kappa, detected with eta_det, at
# Delta = 0 (eta = eta_esc eta_det, W = 2 pi f):
#   S_P(W) = 1 - eta 4 sigma / ((1 + sigma)^2 + (W / (kappa / 2))^2), S_X(W) = 1 + eta 4 sigma / ((1 - sigma)^2 + (W /
#   (kappa / 2))^2)   [shot-noise units; exact for this model].
# Non-degenerate (NOPO): H = -Delta_s a^dag a - Delta_i b^dag b + i g (a^dag b^dag - a b), sigma = 2 g / sqrt(kappa_s
# kappa_i); X_s - X_i and P_s + P_i squeezed, X_s + X_i and P_s - P_i amplified; threshold sigma_th = sqrt(1 + (2
# (Delta_s + Delta_i) / (kappa_s + kappa_i))^2) (from (l - i Delta_s + kappa_s / 2)(l + i Delta_i + kappa_i / 2) = g^2
# at l = i nu). Equal kappa, Delta = 0: (X_s,out - X_i,out) / sqrt(2) has the DPO's S_P with sigma, and the intracavity
# log negativity is ln(1 + sigma).
# Kerr (one mode, shift K per photon: omega_c(n) = omega_c + K n, H_K = (K / 2) a^dag^2 a^2), linearised about n photons
# with detuning Delta from the shifted resonance: H = (-Delta + K n) a^dag a + (K n / 2)(a^dag^2 + a^2), i.e. G = diag(
# -Delta + 2 K n, -Delta); unstable (bistable turning point) when Delta (2 K n - Delta) >= kappa^2 / 4.
# Four-wave-mixing pair (pump undepleted with n photons, equal mode overlaps: H = (K / 2)[a_p^dag^2 a_p^2 + 4 a_p^dag
# a_p (a_s^dag a_s + a_i^dag a_i) + 2 (a_p^2 a_s^dag a_i^dag + h.c.)]): H = sum_j (-Delta_j + 2 K n) a_j^dag a_j + K n
# (a_s^dag a_i^dag + a_s a_i), detunings from the cold signal / idler resonances; threshold as the NOPO with gain K n and
# detunings Delta_j - 2 K n.
# Loss channel (beam splitter of transmission eta with a thermal port of occupation n): V -> eta V + (1 - eta)(2 n + 1)
# in shot-noise units; efficiencies in series multiply.
import math

import numpy as np

from .gaussian import (GaussianSystem, UnstableSystemError, efficiency_value, nonnegative, positive, total_kappa,
                       unique_channels)
from .measures import extremes_over_angle, from_db, logarithmic_negativity, to_db

SIGNAL_MODE = 'signal'
IDLER_MODE = 'idler'
QUADRATURES = ('squeezed', 'antisqueezed')
_TWO_PI = 2.0 * math.pi


class LightSource:
    """A linear squeezed-light source below threshold: system (GaussianSystem), model (LinearModel), gain_rate [rad/s],
    pump_parameter (gain over its zero-detuning threshold), threshold_pump_parameter (None when not a single number,
    e.g. Kerr: the stability check decides). Spectra in shot-noise units (vacuum 1) at analysis frequencies [Hz]."""

    def __init__(self, system, port_kappas, gain_rate, pump_parameter, threshold_pump_parameter):
        self.system = system
        self.model = system.model()
        self.model.check_stable()
        self._port_kappas = dict(port_kappas)   # port: (kappa of the port, total kappa of its mode) [rad/s]
        self.gain_rate = gain_rate
        self.pump_parameter = pump_parameter
        self.threshold_pump_parameter = threshold_pump_parameter
        self._covariance = None

    @property
    def covariance(self):
        """Intracavity steady covariance (cached)."""
        if self._covariance is None:
            self._covariance = self.model.steady_covariance()
        return self._covariance

    def _port(self, port):
        if port not in self._port_kappas:
            raise ValueError(f'unknown port {port!r}; ports: {list(self._port_kappas)}')
        return self._port_kappas[port]

    def escape_efficiency(self, port):
        """kappa_port / kappa of its mode."""
        kappa_port, kappa = self._port(port)
        return kappa_port / kappa

    def spectrum(self, port, frequencies, angle, efficiency=1.0):
        """Detected homodyne noise of output `port` at quadrature angle [rad] with detection efficiency (escape
        efficiency included by the model) [SNU]."""
        self._port(port)
        return self.model.homodyne_spectrum(frequencies, port, angle, efficiency)

    def optimal(self, port, frequencies, efficiency=1.0):
        """{'min', 'max' [SNU], 'min_db', 'max_db', 'min_angle', 'max_angle' [rad]} of the detected noise of `port`
        over the quadrature angle, per analysis frequency."""
        self._port(port)
        efficiency = efficiency_value(efficiency)
        extremes = extremes_over_angle(2.0 * self.model.output_spectrum(frequencies, [port]))
        for key in ('min', 'max'):
            extremes[key] = efficiency * extremes[key] + (1.0 - efficiency)
            extremes[f'{key}_db'] = to_db(extremes[key])
        return extremes

    def joint_spectrum(self, port_a, port_b, frequencies, angle_a, angle_b, sign=-1.0, efficiency=1.0):
        """Detected noise [SNU] of (Y_a + sign Y_b) / sqrt(2), Y the output quadratures of the two ports at angle_a /
        angle_b [rad], sign +1 or -1, the same detection efficiency on both."""
        self._port(port_a)
        self._port(port_b)
        if sign not in (1, -1, 1.0, -1.0):
            raise ValueError(f'sign must be +1 or -1, got {sign!r}')
        efficiency = efficiency_value(efficiency)
        vector = np.array([math.cos(angle_a), math.sin(angle_a), sign * math.cos(angle_b),
                           sign * math.sin(angle_b)]) / math.sqrt(2.0)
        spectrum = self.model.output_spectrum(frequencies, [port_a, port_b])
        detected = 2.0 * np.einsum('i,fij,j->f', vector, spectrum, vector).real
        return efficiency * detected + (1.0 - efficiency)

    def duan(self, port_a, port_b, frequencies, efficiency=1.0):
        """Duan sum S(X_a - X_b) + S(P_a + P_b) [SNU] of two outputs (< 2: inseparable at that frequency)."""
        return (self.joint_spectrum(port_a, port_b, frequencies, 0.0, 0.0, -1.0, efficiency)
                + self.joint_spectrum(port_a, port_b, frequencies, 0.5 * math.pi, 0.5 * math.pi, 1.0, efficiency))

    def log_negativity(self):
        """Intracavity logarithmic negativity of a two-mode source."""
        if self.system.n_modes != 2:
            raise ValueError('log_negativity needs a two-mode source')
        return logarithmic_negativity(self.covariance, 0, 1)


def _rate(pump_parameter, gain, scale):
    """(gain rate [rad/s], pump parameter) from exactly one of pump_parameter (rate / scale) and gain [Hz]."""
    if (pump_parameter is None) == (gain is None):
        raise ValueError('give exactly one of pump_parameter and gain [Hz]')
    if pump_parameter is not None:
        sigma = nonnegative('pump_parameter', pump_parameter)
        return sigma * scale, sigma
    rate = _TWO_PI * nonnegative('gain', gain)
    return rate, rate / scale


def _ports(system, mode, channels, ports):
    kappa = total_kappa(channels)
    for channel in channels:
        system.add_port(channel.name, mode, channel.kappa, channel.input_covariance)
        ports[channel.name] = (channel.kappa, kappa)
    return kappa


def _refuse_threshold(sigma, threshold, what):
    if sigma >= threshold:
        raise UnstableSystemError(f'{what}: pump parameter {sigma!r} at or above the threshold {threshold!r}; the '
                                  'linearised below-threshold model does not apply')


def degenerate_parametric_oscillator(channels, pump_parameter=None, gain=None, detuning=0.0):
    """LightSource of a degenerate parametric oscillator (mode 'signal'): DecayChannels, pump parameter sigma = sqrt(P /
    P_threshold) or gain eps / (2 pi) [Hz], detuning [Hz]; angle 0 amplified, pi/2 squeezed (at zero detuning)."""
    channels = unique_channels(channels)
    kappa = total_kappa(channels)
    rate, sigma = _rate(pump_parameter, gain, 0.5 * kappa)
    delta = _TWO_PI * float(detuning)
    threshold = math.sqrt(1.0 + (2.0 * delta / kappa) ** 2)
    _refuse_threshold(sigma, threshold, 'degenerate parametric oscillator')
    system = GaussianSystem((SIGNAL_MODE,))
    system.add_frequency(SIGNAL_MODE, -delta)
    system.add_squeezing(SIGNAL_MODE, rate, 0.0)
    ports = {}
    _ports(system, SIGNAL_MODE, channels, ports)
    return LightSource(system, ports, rate, sigma, threshold)


def _two_mode(signal_channels, idler_channels):
    signal_channels = unique_channels(signal_channels)
    idler_channels = unique_channels(idler_channels)
    names = [channel.name for channel in signal_channels + idler_channels]
    if len(set(names)) != len(names):
        raise ValueError(f'signal and idler channel names must be unique together, got {names}')
    return signal_channels, idler_channels, total_kappa(signal_channels), total_kappa(idler_channels)


def nondegenerate_threshold(kappa_signal, kappa_idler, detuning_signal, detuning_idler):
    """sigma_th = sqrt(1 + (2 (Delta_s + Delta_i) / (kappa_s + kappa_i))^2) of a non-degenerate oscillator (rates and
    detunings in rad/s)."""
    return math.sqrt(1.0 + (2.0 * (detuning_signal + detuning_idler) / (kappa_signal + kappa_idler)) ** 2)


def nondegenerate_parametric_oscillator(signal_channels, idler_channels, pump_parameter=None, gain=None,
                                        signal_detuning=0.0, idler_detuning=0.0):
    """LightSource of a non-degenerate parametric oscillator (modes 'signal', 'idler'; two-mode squeezing): pump
    parameter sigma = 2 g / sqrt(kappa_s kappa_i) or gain g / (2 pi) [Hz], detunings [Hz]; X_s - X_i and P_s + P_i
    squeezed."""
    signal_channels, idler_channels, kappa_s, kappa_i = _two_mode(signal_channels, idler_channels)
    rate, sigma = _rate(pump_parameter, gain, 0.5 * math.sqrt(kappa_s * kappa_i))
    delta_s, delta_i = _TWO_PI * float(signal_detuning), _TWO_PI * float(idler_detuning)
    threshold = nondegenerate_threshold(kappa_s, kappa_i, delta_s, delta_i)
    _refuse_threshold(sigma, threshold, 'non-degenerate parametric oscillator')
    system = GaussianSystem((SIGNAL_MODE, IDLER_MODE))
    system.add_frequency(SIGNAL_MODE, -delta_s)
    system.add_frequency(IDLER_MODE, -delta_i)
    system.add_two_mode_squeezing(SIGNAL_MODE, IDLER_MODE, rate, 0.0)
    ports = {}
    _ports(system, SIGNAL_MODE, signal_channels, ports)
    _ports(system, IDLER_MODE, idler_channels, ports)
    return LightSource(system, ports, rate, sigma, threshold)


def kerr_squeezer(channels, kerr_shift, photon_number, detuning=0.0):
    """LightSource of a Kerr mode (mode 'signal') linearised about photon_number intracavity photons: kerr_shift K / (2
    pi) [Hz per photon] (sign kept), detuning [Hz] from the Kerr-shifted resonance; pump_parameter = |K n| / (kappa /
    2), no single threshold (the stability check raises past the bistable turning point)."""
    channels = unique_channels(channels)
    kappa = total_kappa(channels)
    shift = _TWO_PI * float(kerr_shift) * nonnegative('photon_number', photon_number)
    if not math.isfinite(shift):
        raise ValueError(f'kerr_shift must be finite, got {kerr_shift!r}')
    delta = _TWO_PI * float(detuning)
    system = GaussianSystem((SIGNAL_MODE,))
    system.add_hamiltonian_block(SIGNAL_MODE, SIGNAL_MODE, np.diag([-delta + 2.0 * shift, -delta]))
    ports = {}
    _ports(system, SIGNAL_MODE, channels, ports)
    return LightSource(system, ports, shift, abs(shift) / (0.5 * kappa), None)


def kerr_parametric_pair(signal_channels, idler_channels, kerr_shift, pump_photon_number, signal_detuning=0.0,
                         idler_detuning=0.0):
    """LightSource of the four-wave-mixing signal / idler pair of a pumped Kerr resonator below the parametric
    threshold (modes 'signal', 'idler'): kerr_shift K / (2 pi) [Hz per photon], pump_photon_number n, detunings [Hz]
    from the cold signal / idler resonances (frame omega_s + omega_i = 2 omega_pump)."""
    signal_channels, idler_channels, kappa_s, kappa_i = _two_mode(signal_channels, idler_channels)
    shift = _TWO_PI * float(kerr_shift) * nonnegative('pump_photon_number', pump_photon_number)
    if not math.isfinite(shift):
        raise ValueError(f'kerr_shift must be finite, got {kerr_shift!r}')
    delta_s, delta_i = _TWO_PI * float(signal_detuning), _TWO_PI * float(idler_detuning)
    sigma = abs(shift) / (0.5 * math.sqrt(kappa_s * kappa_i))
    threshold = nondegenerate_threshold(kappa_s, kappa_i, delta_s - 2.0 * shift, delta_i - 2.0 * shift)
    _refuse_threshold(sigma, threshold, 'four-wave-mixing pair')
    system = GaussianSystem((SIGNAL_MODE, IDLER_MODE))
    system.add_frequency(SIGNAL_MODE, -delta_s + 2.0 * shift)
    system.add_frequency(IDLER_MODE, -delta_i + 2.0 * shift)
    system.add_two_mode_squeezing(SIGNAL_MODE, IDLER_MODE, shift, -0.5 * math.pi)
    ports = {}
    _ports(system, SIGNAL_MODE, signal_channels, ports)
    _ports(system, IDLER_MODE, idler_channels, ports)
    return LightSource(system, ports, shift, sigma, threshold)


def dpo_spectrum_reference(frequencies, linewidth, pump_parameter, efficiency=1.0, quadrature='squeezed'):
    """Closed-form DPO output noise [SNU] at zero detuning: 1 -+ eta 4 sigma / ((1 +- sigma)^2 + (2 f / linewidth)^2)
    (linewidth = kappa / (2 pi) [Hz], eta = escape x detection efficiency)."""
    if quadrature not in QUADRATURES:
        raise ValueError(f'quadrature must be one of {QUADRATURES}, got {quadrature!r}')
    frequencies = np.asarray(frequencies, dtype=np.float64)
    sigma = nonnegative('pump_parameter', pump_parameter)
    eta = efficiency_value(efficiency)
    scaled = (2.0 * frequencies / positive('linewidth', linewidth)) ** 2
    if quadrature == 'squeezed':
        return 1.0 - eta * 4.0 * sigma / ((1.0 + sigma) ** 2 + scaled)
    return 1.0 + eta * 4.0 * sigma / ((1.0 - sigma) ** 2 + scaled)


# ---- loss ----
def after_loss(variance, efficiency, thermal_occupation=0.0):
    """Variance [SNU] after a loss channel of transmission `efficiency`: eta V + (1 - eta)(2 n + 1), n the occupation of
    the port the loss couples in (0 = vacuum)."""
    eta = efficiency_value(efficiency)
    n_thermal = nonnegative('thermal_occupation', thermal_occupation)
    values = np.asarray(variance, dtype=np.float64)
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError('variances must be finite and > 0 (shot-noise units)')
    result = eta * values + (1.0 - eta) * (2.0 * n_thermal + 1.0)
    return float(result) if result.ndim == 0 else result


def total_efficiency(*efficiencies):
    """Product of efficiencies in series (each in (0, 1])."""
    if not efficiencies:
        raise ValueError('total_efficiency needs at least one efficiency')
    return math.prod(efficiency_value(value) for value in efficiencies)


def squeezing_after_loss_db(squeezing_db, efficiency):
    """dB below shot noise left of squeezing_db >= 0 after a vacuum loss of transmission `efficiency`."""
    return -to_db(after_loss(from_db(-nonnegative('squeezing_db', squeezing_db)), efficiency))
