"""Light source and electro-optic modulators of an optical link (host numpy; the ring's time loop is numba when it is
installed): continuous-wave light with phase and intensity noise, a phase section, a Mach-Zehnder and a microring.

Field convention of open_sol.circuit and open_sol.laser: Re{A(t) exp(j 2 pi reference_frequency t)}, |A|^2 = power [W].
A longer optical path delays: a section with extra propagation phase phi = 2 pi dn L / lambda and power loss `loss_db`
multiplies A by 10^(-loss_db / 20) exp(-j phi).

A law of the voltage is a function V -> value (voltage_table makes one from computed points) or a number or sequence of
polynomial coefficients, constant term first: phase=(0, pi / V_pi) is a linear electro-optic section. The electrical
response (signals header) acts on the voltage before the law, so a non-linear junction sees the filtered voltage.

Mach-Zehnder, u_i the field factors of the arms, s / c the power fractions of arm 1 at the splitter / combiner:
    sum port         sqrt(s c) u_1 + sqrt((1 - s) (1 - c)) u_2
    difference port  sqrt(s (1 - c)) u_1 - sqrt((1 - s) c) u_2        (radiated by a Y junction)
up to constant phases of the ports. Both arms are equally long: a path difference is not modelled.

Microring: one resonance, energy |a|^2 [J], kappa = internal + external + drop rate [1/s],
    da/dt = (j 2 pi (f_ring(V) - reference_frequency) - kappa / 2) a + sqrt(external) A_in
    A_through = A_in - sqrt(external) a,    A_drop = sqrt(drop) a       (up to constant phases)
which is the exact ring near a resonance: relative error (kappa / (2 FSR))^2 / 24 on it. Photon lifetime, peaking and
chirp are in the equation; other resonances and the heat of absorbed light (photonic_circuit.self_heating) are not. Each
step is integrated exactly for a rate held at its mean over the step and a linear input (second order in the step, no
stability limit), and the start is the state that repeats after one period."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT
from .signals import filtered, not_negative, positive, real_waveform

_SPAN_OF_ONE_RESONANCE = 0.25            # largest detuning of the one-resonance model over the free spectral range
_DECIBEL = math.log(10.0) / 10.0


def optical_waveform(envelope) -> np.ndarray:
    """envelope as a finite complex128 array (n >= 2,)."""
    envelope = np.asarray(envelope, dtype=np.complex128)
    if envelope.ndim != 1 or envelope.size < 2 or not np.all(np.isfinite(envelope)):
        raise ValueError(f'envelope must be a finite 1D array of at least 2 samples, got shape {envelope.shape}')
    return envelope


# ---- source ----
def continuous_wave(power, size, time_step, linewidth=0.0, relative_intensity_noise=0.0, seed=0) -> np.ndarray:
    """Envelope (size,) [sqrt(W)] of a laser at the reference frequency. linewidth: Lorentzian full width [Hz], a phase
    random walk of variance 2 pi linewidth time_step per step. relative_intensity_noise [1/Hz], one-sided and white up
    to 1 / (2 time_step). Noise that Receiver takes as a number must not be drawn here too."""
    power, time_step = positive('power', power, 'W'), positive('time_step', time_step, 's')
    linewidth = not_negative('linewidth', linewidth, 'Hz')
    noise = not_negative('relative_intensity_noise', relative_intensity_noise, '1/Hz')
    generator = np.random.default_rng(seed)
    amplitude = np.full(int(size), math.sqrt(power), dtype=np.complex128)
    if noise > 0.0:
        amplitude *= 1.0 + 0.5 * math.sqrt(noise / (2.0 * time_step)) * generator.standard_normal(amplitude.size)
    if linewidth > 0.0:
        steps = math.sqrt(2.0 * math.pi * linewidth * time_step) * generator.standard_normal(amplitude.size)
        amplitude *= np.exp(1j * np.cumsum(steps))
    return amplitude


# ---- laws of the voltage ----
def voltage_table(voltages, values, model_check=SCRIPT_STRICT):
    """Law through computed points: monotone cubic interpolation (scipy pchip) of values (n >= 2,) at ascending voltages
    (a bias sweep of drift_diffusion with em_modes: index, loss). A voltage outside goes to model_check."""
    from scipy.interpolate import PchipInterpolator
    voltages, values = real_waveform('voltages', voltages), real_waveform('values', values)
    if voltages.ndim != 1 or voltages.shape != values.shape or np.any(np.diff(voltages) <= 0.0):
        raise ValueError('voltage_table: needs strictly ascending voltages and one value for each')
    curve = PchipInterpolator(voltages, values)
    low, high = voltages[0], voltages[-1]
    margin = 1e-9 * (high - low)                           # round-off of a filtered drive

    def law(voltage):
        voltage = np.asarray(voltage, dtype=np.float64)
        if np.min(voltage) < low - margin or np.max(voltage) > high + margin:
            model_check.refuse(f'the drive spans {np.min(voltage):.4g} .. {np.max(voltage):.4g} V, the voltage table '
                               f'{low:.4g} .. {high:.4g} V (overshoot of the driver counts)',
                               'the section keeps its phase or loss of the end of the table there')
        return curve(np.clip(voltage, low, high))
    return law


def law_values(law, voltage) -> np.ndarray:
    """Values of a law (module header) at voltage, in its shape."""
    values = law(voltage) if callable(law) else np.polynomial.polynomial.polyval(voltage, np.atleast_1d(law))
    values = np.asarray(values, dtype=np.float64)
    if values.shape not in ((), voltage.shape) or not np.all(np.isfinite(values)):
        raise ValueError('a law of the voltage must return one finite real value per voltage')
    return np.broadcast_to(values, voltage.shape)


# ---- phase section and Mach-Zehnder ----
@dataclass(frozen=True, eq=False)
class PhaseSection:
    """A section whose phase [rad] and power loss [dB] follow the voltage (laws, module header) behind an electrical
    response (signals: a pole, a table, or that of a travelling-wave electrode, travelling_wave.Electrode.
    time_response, with the voltage at low frequency as drive). Alone it is a phase modulator, with a loss that depends
    on the voltage an electro-absorption modulator with chirp."""
    phase: object
    loss_db: object = 0.0
    response: object = None
    model_check: object = SCRIPT_STRICT

    def transmission(self, voltage) -> np.ndarray:
        """Field factor 10^(-loss_db / 20) exp(-j phase) at the junction voltage."""
        voltage = np.asarray(voltage, dtype=np.float64)
        loss = law_values(self.loss_db, voltage)
        if np.min(loss) < 0.0:
            self.model_check.refuse(f'PhaseSection: the loss falls to {np.min(loss):.4g} dB: the section amplifies',
                                    'the light gains power without saturation or noise')
        return np.exp(-0.5 * _DECIBEL * loss - 1j * law_values(self.phase, voltage))

    def modulate(self, envelope, voltage, time_step) -> np.ndarray:
        """Envelope behind the section under the drive voltage (n,)."""
        return optical_waveform(envelope) * self.transmission(filtered(voltage, time_step, self.response))


def phase_section_from_modes(voltages, effective_index, length, wavelength, loss_db_per_m=None, response=None,
                             model_check=SCRIPT_STRICT) -> PhaseSection:
    """PhaseSection of length [m] from a mode analysis over the bias: real effective index and loss [dB/m] (n,) at
    ascending voltages; phase 0 at voltages[0]."""
    length, wavelength = positive('length', length, 'm'), positive('wavelength', wavelength, 'm')
    index = np.asarray(effective_index, dtype=np.float64)
    phase = voltage_table(voltages, 2.0 * math.pi / wavelength * length * (index - index[0]), model_check)
    loss = 0.0 if loss_db_per_m is None else voltage_table(voltages, length * np.asarray(loss_db_per_m), model_check)
    return PhaseSection(phase, loss, response, model_check)


@dataclass(frozen=True, eq=False)
class MachZehnder:
    """Two phase sections between a splitter and a combiner (module header). bias_phase [rad] is added to arm 1; split
    and combine are the power fractions of arm 1: away from 1/2 they limit the extinction, split = combine = s to
    1 / (2 s - 1)^2."""
    first: PhaseSection
    second: PhaseSection
    bias_phase: float = 0.0
    split: float = 0.5
    combine: float = 0.5
    loss_db: float = 0.0                 # of the couplers and guides, both arms alike

    def __post_init__(self):
        if not (0.0 <= self.split <= 1.0 and 0.0 <= self.combine <= 1.0):
            raise ValueError(f'MachZehnder: split and combine must lie in [0, 1], got {self.split!r}, {self.combine!r}')
        not_negative('loss_db', self.loss_db, 'dB')

    def _ports(self, upper, lower):
        scale = 10.0 ** (-self.loss_db / 20.0)
        upper = upper * (scale * np.exp(-1j * self.bias_phase))
        lower = lower * scale
        s, c = self.split, self.combine
        return (math.sqrt(s * c) * upper + math.sqrt((1.0 - s) * (1.0 - c)) * lower,
                math.sqrt(s * (1.0 - c)) * upper - math.sqrt((1.0 - s) * c) * lower)

    def transmission(self, first_voltage, second_voltage):
        """(sum, difference) port field factors at constant junction voltages."""
        return self._ports(self.first.transmission(first_voltage), self.second.transmission(second_voltage))

    def outputs(self, envelope, first_voltage, second_voltage, time_step):
        """(sum, difference) port envelopes under the arm voltages (n,); push-pull is v / 2 and -v / 2 around each
        arm's own bias."""
        envelope = optical_waveform(envelope)
        return self._ports(self.first.modulate(envelope, first_voltage, time_step),
                           self.second.modulate(envelope, second_voltage, time_step))

    def modulate(self, envelope, first_voltage, second_voltage, time_step) -> np.ndarray:
        """Envelope at the sum port."""
        return self.outputs(envelope, first_voltage, second_voltage, time_step)[0]


# ---- microring ----
@dataclass(frozen=True, eq=False)
class RingResponse:
    """The mode of a ring under one period of its drive, a linear map: the amplitude a of da/dt = rate(t) a + source(t)
    that repeats after the period (module header). From RingModulator.mode_response, for any number of sources."""
    time_step: float
    mean_rate: complex                   # of the period [1/s]
    growth: np.ndarray                   # (n,) factor of a from sample k to k + 1
    flat: np.ndarray                     # (n,) weights of the source at k and of its change up to k + 1
    ramp: np.ndarray
    closing: np.ndarray                  # (n,) what a run from zero lacks, per amplitude at its end

    def stored(self, source) -> np.ndarray:
        """Amplitude (n,) [sqrt(J)] of a source (n,) [sqrt(W) x sqrt(1/s)]."""
        from ..core.kernels import host_twin
        drive = self.time_step * (self.flat * source + self.ramp * (np.roll(source, -1) - source))
        stored = np.empty(drive.size, dtype=np.complex128)
        host_twin('photonic_link.ring', _recursion, _recursion_numba)(self.growth, drive, stored)
        stored += stored[-1] * self.closing            # the start that repeats itself; stored[k] is at sample k + 1
        return np.roll(stored, 1)


def _recursion(decay, drive, out):
    """out[k] = decay[k] out[k - 1] + drive[k], from zero."""
    state = 0.0 + 0.0j
    for k in range(out.shape[0]):
        state = decay[k] * state + drive[k]
        out[k] = state


def _recursion_numba(numba):
    return numba.njit(cache=True)(_recursion)


@dataclass(frozen=True, eq=False)
class RingModulator:
    """Microring on a bus guide (module header), with a drop guide where drop_rate > 0. `ring_modulator` makes one from
    the geometry."""
    resonance_frequency: float           # where `shift` is 0 [Hz]
    shift: object                        # law of the voltage [Hz]; an index change dn shifts by -f dn / n_g
    internal_rate: object                # law of the voltage: energy decay by loss [1/s], power loss alpha x v_g
    external_rate: float                 # energy decay into the bus guide [1/s]
    drop_rate: float = 0.0               # energy decay into the drop guide [1/s]
    response: object = None
    free_spectral_range: float = math.inf     # [Hz]
    model_check: object = SCRIPT_STRICT

    def __post_init__(self):
        positive('resonance_frequency', self.resonance_frequency, 'Hz')
        positive('external_rate', self.external_rate, '1/s')
        not_negative('drop_rate', self.drop_rate, '1/s')
        if not self.free_spectral_range > 0.0:
            raise ValueError(f'free_spectral_range must be > 0 [Hz], got {self.free_spectral_range!r}')

    def _rates(self, voltage, frequency):
        """j (ring frequency - light) - kappa / 2 [1/s] at the junction voltage."""
        internal = law_values(self.internal_rate, voltage)
        if np.min(internal) < 0.0:
            raise ValueError(f'RingModulator: internal_rate falls to {np.min(internal):.4g} 1/s: a ring with gain is '
                             'not modelled')
        detuning = self.resonance_frequency - frequency + law_values(self.shift, voltage)
        largest = np.max(np.abs(detuning))
        if largest > _SPAN_OF_ONE_RESONANCE * self.free_spectral_range:
            self.model_check.refuse(
                f'RingModulator: light and resonance lie up to {largest:.4g} Hz apart, more than '
                f'{_SPAN_OF_ONE_RESONANCE} of the free spectral range {self.free_spectral_range:.4g} Hz',
                'the neighbouring resonances are missing from the transmission')
        return 2j * math.pi * detuning - 0.5 * (internal + self.external_rate + self.drop_rate)

    def transmission(self, voltage, frequency):
        """(through, drop) field factors for steady light at frequency [Hz] and a constant junction voltage."""
        amplitude = -math.sqrt(self.external_rate) / self._rates(np.asarray(voltage, dtype=np.float64), frequency)
        return 1.0 - math.sqrt(self.external_rate) * amplitude, math.sqrt(self.drop_rate) * amplitude

    def mode_response(self, voltage, time_step, reference_frequency) -> RingResponse:
        """The ring's mode under the drive voltage (n,), for light around reference_frequency [Hz]; the same for the
        light that runs the other way round."""
        rates = self._rates(filtered(voltage, time_step, self.response), reference_frequency)
        exponent = 0.5 * time_step * (rates + np.roll(rates, -1))                # of the step from sample k to k + 1
        with np.errstate(divide='ignore', invalid='ignore'):
            ramp = np.where(np.abs(exponent) < 1e-2,                                         # (e^z - 1 - z) / z^2
                            0.5 + exponent * (1.0 / 6.0 + exponent * (1.0 / 24.0 + exponent * (
                                1.0 / 120.0 + exponent / 720.0))),
                            (np.exp(exponent) - 1.0 - exponent) / (exponent * exponent))
        flat = 1.0 + exponent * ramp                                                         # (e^z - 1) / z
        passed = np.cumsum(exponent)
        return RingResponse(time_step, complex(np.mean(rates)), 1.0 + exponent * flat, flat, ramp,
                            np.exp(passed) / -np.expm1(passed[-1]))

    def outputs(self, envelope, voltage, time_step, reference_frequency):
        """(through, drop) envelopes under the drive voltage (n,), the light around reference_frequency [Hz]."""
        envelope = optical_waveform(envelope)
        response = self.mode_response(voltage, time_step, reference_frequency)
        if response.flat.shape != envelope.shape:
            raise ValueError(f'voltage {response.flat.shape} and envelope {envelope.shape} must have the same samples')
        stored = response.stored(math.sqrt(self.external_rate) * envelope)
        return envelope - math.sqrt(self.external_rate) * stored, math.sqrt(self.drop_rate) * stored

    def modulate(self, envelope, voltage, time_step, reference_frequency) -> np.ndarray:
        """Envelope behind the ring on the bus guide."""
        return self.outputs(envelope, voltage, time_step, reference_frequency)[0]


def ring_modulator(resonance_frequency, shift, length, group_index, coupling, loss_db_per_m, drop_coupling=0.0,
                   response=None, model_check=SCRIPT_STRICT) -> RingModulator:
    """RingModulator of round-trip length [m] with power couplings to the bus (and drop) guide and a law of the voltage
    for the loss [dB/m]. The same ring as circuit.ring_all_pass / ring_add_drop around one resonance."""
    length = positive('length', length, 'm')
    velocity = C0 / positive('group_index', group_index)
    if not (0.0 < coupling < 1.0 and 0.0 <= drop_coupling < 1.0):
        raise ValueError(f'ring_modulator: power couplings must lie in (0, 1), got {coupling!r}, {drop_coupling!r}')
    return RingModulator(resonance_frequency, shift,
                         lambda voltage: _DECIBEL * velocity * law_values(loss_db_per_m, voltage),
                         -velocity / length * math.log1p(-coupling), -velocity / length * math.log1p(-drop_coupling),
                         response, velocity / length, model_check)
