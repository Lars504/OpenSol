"""Photodetector and receiver front end of an optical link (host numpy): the detected signal, the standard deviation of
its noise at every sample, and drawn noise.

The photocurrent i = R |A|^2 plus the dark current I_d passes the detector response H_d and the receiver response H_r
(transimpedance amplifier and filter), then the gain. One-sided noise densities [A^2/Hz]:
    before H_d H_r:  2 q (i(t) + I_d) + RIN i(t)^2       shot noise, following the signal, and intensity noise of the
                                                          light where it is white over the receiver band
    before H_r:      noise_current^2                      thermal noise of the load and amplifier noise
White noise of density S has the variance S / (2 time_step) per sample. With h the discrete impulse response behind it,
the variance after filtering is sum_m S[m] h[k - m]^2 / (2 time_step): S times the noise bandwidth for a constant S,
and exact for a signal that changes within the filter's memory.

The noise is Gaussian (many electrons within the receiver's response time), light in one polarisation is detected as
|A|^2 and its beat with amplifier noise (ASE) exists only where that noise is in the envelope. Saturation, avalanche
gain and slow diffusion tails (a response function can hold them) are not modelled."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import ELEMENTARY_CHARGE, K_B
from .modulators import optical_waveform
from .signals import not_negative, positive, response_values


def resistor_noise(resistance, temperature=300.0) -> float:
    """Thermal noise current sqrt(4 k T / R) [A/sqrt(Hz)] of a load, one-sided. Independent sources add as squares:
    math.hypot(resistor_noise(50.0), amplifier)."""
    return math.sqrt(4.0 * K_B * positive('temperature', temperature, 'K')
                     / positive('resistance', resistance, 'ohm'))


@dataclass(frozen=True, eq=False)
class DetectedSignal:
    """Noise-free output (n,) and the standard deviation of its noise at each sample, in A x gain."""
    signal: np.ndarray
    noise: np.ndarray


@dataclass(frozen=True, eq=False)
class Receiver:
    """Photodetector and front end (module header). Responses: signals header; the reference receiver has
    response=bessel_thomson(0.75 x bit rate)."""
    responsivity: float                  # [A/W]: quantum efficiency x q / (h nu)
    response: object = None              # amplifier and filter
    detector_response: object = None     # e.g. first_order(1 / (2 pi R C)); carrier transit
    dark_current: float = 0.0            # [A]
    noise_current: float = 0.0           # input-referred, one-sided [A/sqrt(Hz)]
    gain: float = 1.0                    # transimpedance [V/A]

    def __post_init__(self):
        positive('responsivity', self.responsivity, 'A/W')
        positive('gain', self.gain)
        not_negative('dark_current', self.dark_current, 'A')
        not_negative('noise_current', self.noise_current, 'A/sqrt(Hz)')

    def _sources(self, envelope, time_step, relative_intensity_noise):
        """(current [A], variances of the white noise per sample before H_d H_r (n,) and before H_r [A^2])."""
        envelope, time_step = optical_waveform(envelope), positive('time_step', time_step, 's')
        noise = not_negative('relative_intensity_noise', relative_intensity_noise, '1/Hz')
        light = self.responsivity * (envelope.real ** 2 + envelope.imag ** 2)
        current = light + self.dark_current
        return (current, (2.0 * ELEMENTARY_CHARGE * current + noise * light ** 2) / (2.0 * time_step),
                self.noise_current ** 2 / (2.0 * time_step))

    def _responses(self, size, time_step):
        receiver = response_values(self.response, size, time_step)
        return receiver * response_values(self.detector_response, size, time_step), receiver

    def detect(self, envelope, time_step, relative_intensity_noise=0.0) -> DetectedSignal:
        """Signal and noise of an envelope [sqrt(W)]. relative_intensity_noise [1/Hz], one-sided: of light whose noise
        is not in the envelope."""
        current, fast, slow = self._sources(envelope, time_step, relative_intensity_noise)
        size = current.size
        both, receiver = self._responses(size, time_step)
        signal = np.fft.irfft(np.fft.rfft(current) * both, size)
        squares = [np.fft.irfft(values, size) ** 2 for values in (both, receiver)]                # h[m]^2
        variance = np.fft.irfft(np.fft.rfft(fast) * np.fft.rfft(squares[0]), size) + slow * np.sum(squares[1])
        return DetectedSignal(self.gain * signal, self.gain * np.sqrt(np.maximum(variance, 0.0)))

    def draw_noise(self, envelope, time_step, repeats=1, relative_intensity_noise=0.0, seed=0) -> np.ndarray:
        """Noise (repeats, n) to add to DetectedSignal.signal: independent for each repeat of the pattern."""
        current, fast, slow = self._sources(envelope, time_step, relative_intensity_noise)
        both, receiver = self._responses(current.size, time_step)
        generator = np.random.default_rng(seed)
        shape = (int(repeats), current.size)
        spectrum = np.fft.rfft(np.sqrt(fast) * generator.standard_normal(shape)) * both
        if slow > 0.0:
            spectrum += np.fft.rfft(math.sqrt(slow) * generator.standard_normal(shape)) * receiver
        return self.gain * np.fft.irfft(spectrum, current.size)
