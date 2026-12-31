"""Piezo-optomechanical transducers from plain numbers: the coupling rate of a vibration to a microwave circuit
(electromechanical_coupling, coupling_from_frequencies) or to a transmission line (line_coupling), and the linearised
microwave - vibration - light system (Transducer) with its conversion efficiency, bandwidth, added noise and
cooperativities."""
# Circuit (SI, one driven electrode, every other electrode grounded or floating). A vibration mode x (its peak |u| = 1
# m shape) of the structure with the driven electrode at 0 V: angular frequency w_s, modal mass m [kg], electrode
# charge theta [C/m] per unit x. Reciprocity: q = C V + theta x, force on x = theta V. Total capacitance C at the
# electrode (its clamped capacitance and everything in parallel), inductance L to ground, flux phi:
#   H = p^2 / 2m + m w_s^2 x^2 / 2 + (q - theta x)^2 / 2C + phi^2 / 2L.
# Expanding the square: the vibration at constant charge has w_b^2 = w_s^2 + theta^2 / (m C) = w_s^2 (1 + C_m / C), C_m
# = theta^2 / (m w_s^2) the motional capacitance; the circuit w_a = 1 / sqrt(L C), V_zpf = sqrt(hbar w_a / 2C), x_zpf =
# sqrt(hbar / (2 m w_b)); the coupling hbar g (a + a^dag)(b + b^dag) (the sign is a phase of a) with
#   g = theta x_zpf V_zpf / hbar = (w_s / 2) sqrt(C_m / C) sqrt(w_a / w_b),
# and between two vibrations k, l the term theta_k theta_l x_k x_l / C = hbar (2 g_k g_l / w_a)(b_k + b_k^dag)(b_l +
# b_l^dag) (kept: with it H is a complete square, stable at any coupling). The normal modes solve (w_a^2 - w^2)(w_b^2 -
# w^2) = 4 g^2 w_a w_b, which is the circuit equation (w_a^2 - w^2)(w_s^2 - w^2) = w^2 w_s^2 C_m / C.
# Open / short route: k_eff^2 = (f_open^2 - f_short^2) / f_open^2 = C_m / (C_0 + C_m) for one mode, so C_m = C_0
# k_eff^2 / (1 - k_eff^2) with the clamped capacitance C_0. Other modes shift f_open: a few per cent at k^2 ~ 0.2.
# Line of real impedance Z on the electrode (C_0 in parallel): V = -i w theta x / (1 / Z + i w C_0) (exp(+i w t)):
#   gamma_e = (theta^2 / m) Z / (1 + s^2) = C_m w_s^2 Z / (1 + s^2) [energy rate], s = w_s C_0 Z,
# frequency shift + gamma_e s / 2 and between two modes hbar sign_k sign_l sqrt(gamma_k gamma_l) (s / 2)(b_k^dag b_l +
# b_k b_l^dag). First order in gamma_e / w_s.
#
# Transducer (package conventions of gaussian.py): microwave a and vibrations b_k in the laboratory frame, the light c
# in the frame of its laser (frequency -Delta, Delta = f_laser - f_cavity, red < 0): at the analysis frequency f a
# microwave photon of frequency f meets light at f_laser + f. Couplings g_em (a + a^dag)(b + b^dag), g_om (c + c^dag)(b
# + b^dag), g_om = g0 sqrt(n_cav): the counter-rotating parts are kept. Losses are rotating-wave channels (thermal
# inputs, linewidth << frequency), so the scattering matrix keeps the commutators exactly.
# Output field of port j: o_j(f) = sum_k U_jk(f) in_k(f) + V_jk(f) in_k^dag(f), sum_k |U_jk|^2 - |V_jk|^2 = 1.
# Conversion efficiency = |U|^2 between the microwave line and the optical port (photons out per photon in; equal both
# ways: every coupling is real). Output noise flux sum_k |U_jk|^2 n_k + |V_jk|^2 (n_k + 1) [photons / s / Hz], n_k the
# occupation of input k; the added noise referred to the input is that sum without the signal port's own U term, over
# |U|^2: thermal part (the n_k) + amplification part (the 1: vacuum turned into photons by the wrong optical
# sideband). The microwave line's own thermal photons count in down-conversion (they are reflected into the
# output) and are input noise in up-conversion; the light's excess noise the other way round.
# One mode, resonant, sidebands resolved (Gamma the vibration's internal linewidth, eta = external / total):
#   C_em = 4 g_em^2 / (kappa_e Gamma) (line: gamma_e / Gamma, eta_e = 1), C_om = 4 g_om^2 / (kappa_o Gamma),
#   efficiency = eta_e eta_o 4 C_em C_om / (1 + C_em + C_om)^2, bandwidth Gamma (1 + C_em + C_om) (<< kappa_e, kappa_o),
#   added noise of the vibration's bath n_th / (eta_e C_em) upwards, n_th / (eta_o C_om) downwards.
import math
import warnings
from dataclasses import dataclass

import numpy as np

from ..core.constants import HBAR
from ..core.model_check import STRICT
from .gaussian import (GaussianSystem, input_covariance, nonnegative, positive, thermal_input, total_kappa,
                       unique_channels)
from .measures import thermal_occupation

LINE = 'line'                          # microwave signal port
MICROWAVE_LOSS = 'microwave_loss'      # internal loss of the resonator
_MICROWAVE, _OPTICAL = 'microwave', 'optical'
_TWO_PI = 2.0 * math.pi
_BROAD_FRACTION = 0.1                  # linewidth / frequency above which the rotating-wave losses warn
_ISOTROPY = 1e-9                       # relative departure of an input covariance from (n + 1/2) I that is refused
_POLE_OFFSETS = np.concatenate([[0.0], np.geomspace(1e-2, 1e3, 71)])   # half linewidths around each pole
_ZOOM_POINTS, _ZOOM_ROUNDS = 33, 9     # bracket / 16 per round
_CHUNK = 4096                          # frequencies per transfer evaluation


# ---- circuit side ----
def resonator_capacitance(frequency, impedance):
    """Total capacitance C = 1 / (2 pi f Z) [F] of an LC resonator of frequency f [Hz] and impedance Z = sqrt(L / C)
    [Ohm]."""
    return 1.0 / (_TWO_PI * positive('resonator frequency', frequency) * positive('resonator impedance', impedance))


def motional_capacitance(charge, mass, short_frequency):
    """C_m = theta^2 / (m w_s^2) [F] (header): electrode charge theta [C/m] and mass m [kg] of the same mode shape,
    frequency [Hz] with the electrode at 0 V."""
    charge = float(charge)
    if not math.isfinite(charge):
        raise ValueError(f'the electrode charge per displacement must be finite, got {charge!r}')
    omega = _TWO_PI * positive('short_frequency', short_frequency)
    return charge ** 2 / (positive('mass', mass) * omega ** 2)


def _tuned(resonator_frequency, loaded):
    return loaded if resonator_frequency is None else positive('resonator_frequency', resonator_frequency)


def electromechanical_coupling(charge, mass, short_frequency, total_capacitance, resonator_frequency=None):
    """Coupling of a vibration to a microwave LC mode from its zero-point charge (header): {'coupling' g / (2 pi) [Hz]
    with the sign of the charge, 'loaded_frequency' [Hz] of the vibration beside the circuit's capacitance,
    'resonator_frequency' [Hz] (None: in tune with it), 'zero_point_motion' [m], 'zero_point_voltage' [V],
    'motional_capacitance' [F]}. charge [C/m] and mass [kg] of one mode shape, total_capacitance [F] at the electrode
    including its own clamped capacitance."""
    capacitance = positive('total_capacitance', total_capacitance)
    motional = motional_capacitance(charge, mass, short_frequency)
    loaded = float(short_frequency) * math.sqrt(1.0 + motional / capacitance)
    resonator = _tuned(resonator_frequency, loaded)
    motion = math.sqrt(HBAR / (2.0 * float(mass) * _TWO_PI * loaded))
    voltage = math.sqrt(HBAR * _TWO_PI * resonator / (2.0 * capacitance))
    return {'coupling': float(charge) * motion * voltage / HBAR / _TWO_PI, 'loaded_frequency': loaded,
            'resonator_frequency': resonator, 'zero_point_motion': motion, 'zero_point_voltage': voltage,
            'motional_capacitance': motional}


def coupling_from_frequencies(short_frequency, open_frequency, clamped_capacitance, total_capacitance,
                              resonator_frequency=None):
    """The same coupling from the resonance with the electrode shorted and open (one-mode circuit, header):
    {'coupling' [Hz, >= 0], 'loaded_frequency' [Hz], 'k_eff_squared', 'motional_capacitance' [F]}."""
    short, opened = positive('short_frequency', short_frequency), positive('open_frequency', open_frequency)
    if opened < short:
        raise ValueError(f'open_frequency {opened!r} Hz below short_frequency {short!r} Hz: the open electrode can '
                         'only stiffen a mode (another mode, or the two exchanged?)')
    clamped = positive('clamped_capacitance', clamped_capacitance)
    total = positive('total_capacitance', total_capacitance)
    if total < clamped * (1.0 - 1e-9):
        raise ValueError(f'total_capacitance {total!r} F below the clamped capacitance {clamped!r} F of the electrode, '
                         'which is part of it')
    k_squared = (opened - short) * (opened + short) / opened ** 2
    motional = clamped * k_squared / (1.0 - k_squared)
    loaded = short * math.sqrt(1.0 + motional / total)
    resonator = _tuned(resonator_frequency, loaded)
    return {'coupling': 0.5 * short * math.sqrt(motional / total) * math.sqrt(resonator / loaded),
            'loaded_frequency': loaded, 'k_eff_squared': k_squared, 'motional_capacitance': motional}


def line_coupling(motional, short_frequency, clamped_capacitance, impedance=50.0):
    """Decay of a vibration into a transmission line of `impedance` [Ohm] on its electrode (header): {'linewidth'
    gamma_e / (2 pi) [Hz], 'frequency_shift' [Hz], 'capacitive_load' s = w C_0 Z}; motional and clamped capacitance
    [F]. First order: linewidth << frequency."""
    omega = _TWO_PI * positive('short_frequency', short_frequency)
    impedance = positive('line impedance', impedance)
    load = omega * nonnegative('clamped_capacitance', clamped_capacitance) * impedance
    linewidth = nonnegative('motional capacitance', motional) * omega ** 2 * impedance / (1.0 + load ** 2) / _TWO_PI
    return {'linewidth': linewidth, 'frequency_shift': 0.5 * linewidth * load, 'capacitive_load': load}


# ---- the parts of a transducer (Hz, K) ----
def _broad_warning(label, linewidth, frequency):
    if linewidth >= 2.0 * frequency:
        raise ValueError(f'{label}: linewidth {linewidth!r} Hz is not that of a resonance at {frequency!r} Hz '
                         '(quality factor <= 1/2)')
    if linewidth > _BROAD_FRACTION * frequency:
        warnings.warn(f'{label}: linewidth {linewidth:.4g} Hz is {linewidth / frequency:.2g} of the frequency; the '
                      'losses are modelled for linewidths far below it (rotating-wave)', RuntimeWarning, stacklevel=4)


@dataclass(frozen=True)
class MicrowaveResonator:
    """Microwave LC mode: frequency [Hz], linewidth into the signal line and internal linewidth [Hz] (energy rate / 2
    pi), temperature [K] of its internal loss, line_temperature [K] of the photons arriving on the line (None = the
    same)."""
    frequency: float
    external_linewidth: float
    internal_linewidth: float = 0.0
    temperature: float = 0.0
    line_temperature: object = None

    def __post_init__(self):
        positive('microwave frequency', self.frequency)
        positive('microwave external_linewidth', self.external_linewidth)
        nonnegative('microwave internal_linewidth', self.internal_linewidth)
        nonnegative('microwave temperature', self.temperature)
        if self.line_temperature is not None:
            nonnegative('microwave line_temperature', self.line_temperature)
        _broad_warning('microwave resonator', self.linewidth, self.frequency)

    @property
    def linewidth(self):
        """Total linewidth [Hz]."""
        return float(self.external_linewidth) + float(self.internal_linewidth)

    @property
    def signal_temperature(self):
        """Temperature [K] of the line's photons."""
        return float(self.temperature if self.line_temperature is None else self.line_temperature)


@dataclass(frozen=True)
class TransmissionLine:
    """A line on the piezoelectric electrode itself, no resonator (TransducerMode.line_linewidth): temperature [K] of
    its photons, capacitive_load s = w C_0 Z of the electrode (line_coupling; it only couples several modes to each
    other: each mode's own shift belongs in its frequency)."""
    temperature: float = 0.0
    capacitive_load: float = 0.0

    def __post_init__(self):
        nonnegative('line temperature', self.temperature)
        nonnegative('line capacitive_load', self.capacitive_load)

    @property
    def signal_temperature(self):
        """Temperature [K] of the line's photons."""
        return float(self.temperature)


@dataclass(frozen=True)
class TransducerMode:
    """One vibration: frequency [Hz] in its circuit (loaded_frequency of electromechanical_coupling, or short_frequency
    + the line's shift), internal linewidth = frequency / Q [Hz], temperature [K] of its bath (absorbed
    light raises it and may add linewidth: PhotonBath.at and occupation_temperature turn a measured table into both),
    optical_coupling g0 sqrt(n_cav) [Hz] and either microwave_coupling g_em [Hz] (MicrowaveResonator) or line_linewidth
    [Hz] (TransmissionLine; negative: the electrode charge has the other sign). Signs matter between several modes
    only."""
    name: str
    frequency: float
    linewidth: float
    temperature: float = 0.0
    optical_coupling: float = 0.0
    microwave_coupling: float = 0.0
    line_linewidth: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name in (_MICROWAVE, _OPTICAL):
            raise ValueError(f"a vibration needs a non-empty name other than '{_MICROWAVE}' / '{_OPTICAL}', got "
                             f'{self.name!r}')
        label = f"vibration '{self.name}'"
        positive(f'frequency of {label}', self.frequency)
        positive(f'linewidth of {label}', self.linewidth)
        nonnegative(f'temperature of {label}', self.temperature)
        for key in ('optical_coupling', 'microwave_coupling', 'line_linewidth'):
            if not math.isfinite(float(getattr(self, key))):
                raise ValueError(f'{key} of {label} must be finite, got {getattr(self, key)!r}')
        _broad_warning(label, float(self.linewidth) + abs(float(self.line_linewidth)), float(self.frequency))

    @property
    def n_thermal(self):
        """Thermal occupation of its bath."""
        return thermal_occupation(_TWO_PI * float(self.frequency), float(self.temperature))


def _isotropic_occupation(name, covariance):
    """n of an input covariance (n + 1/2) I; ValueError for a phase-sensitive (squeezed) one."""
    matrix = input_covariance(covariance)
    mean = 0.5 * (matrix[0, 0] + matrix[1, 1])
    if max(abs(matrix[0, 0] - matrix[1, 1]), 2.0 * abs(matrix[0, 1])) > _ISOTROPY * mean:
        raise ValueError(f"the light entering channel '{name}' has phase-sensitive (squeezed) noise: added photons are "
                         'defined here for phase-insensitive noise only; use a vacuum or thermal input')
    return max(mean - 0.5, 0.0)


def _ratio(noise, efficiency):
    """noise / efficiency, inf where nothing is converted."""
    noise, efficiency = np.asarray(noise, dtype=np.float64), np.asarray(efficiency, dtype=np.float64)
    result = np.full(noise.shape, math.inf)
    return np.divide(noise, efficiency, out=result, where=efficiency > 0.0)


# ---- the transducer ----
class Transducer:
    """Linearised microwave - vibration(s) - light converter (header). microwave: MicrowaveResonator or
    TransmissionLine; modes: TransducerMode(s); optical_channels: DecayChannel(s) of the driven optical resonance
    (linewidths [Hz]); detuning = (laser - resonance) [Hz], red negative; optical_port: the channel the light signal
    uses. UnstableSystemError when the couplings leave no steady state (blue detuning above threshold). Attributes
    system (GaussianSystem), model (LinearModel)."""

    def __init__(self, microwave, modes, optical_channels, detuning, optical_port, model_check=STRICT):
        if not isinstance(microwave, (MicrowaveResonator, TransmissionLine)):
            raise ValueError(f'microwave must be a MicrowaveResonator or a TransmissionLine, got {microwave!r}')
        modes = (modes,) if isinstance(modes, TransducerMode) else tuple(modes)
        if not modes or not all(isinstance(mode, TransducerMode) for mode in modes):
            raise ValueError('modes must be a non-empty sequence of TransducerMode')
        self.microwave, self.modes = microwave, modes
        self.resonant = isinstance(microwave, MicrowaveResonator)
        for mode in modes:
            unused = mode.line_linewidth if self.resonant else mode.microwave_coupling
            if float(unused) != 0.0:
                raise ValueError(f"vibration '{mode.name}': a {type(microwave).__name__} takes "
                                 f"{'microwave_coupling' if self.resonant else 'line_linewidth'}, not "
                                 f"{'line_linewidth' if self.resonant else 'microwave_coupling'}")
        self.optical_channels = unique_channels(optical_channels)
        ports = {channel.name: channel for channel in self.optical_channels}
        if optical_port not in ports or ports[optical_port].kind != 'port':
            raise ValueError(f"optical_port {optical_port!r} must be a channel of kind 'port'; channels: "
                             f"{', '.join(f'{name} ({channel.kind})' for name, channel in ports.items())}")
        self.optical_port = optical_port
        self.optical_kappa = total_kappa(self.optical_channels)
        self.optical_escape = ports[optical_port].kappa / self.optical_kappa
        self.detuning = float(detuning)
        if not math.isfinite(self.detuning):
            raise ValueError(f'the detuning must be finite, got {detuning!r}')
        self.occupations = {}   # input channel -> occupation of what enters it
        self.system = self._build()
        self.model = self.system.model()
        self.model.model_check = model_check
        self.model.check_stable()
        self._signals = (LINE, self._optical_name(optical_port))
        self._summary = None

    @classmethod
    def from_optomechanics(cls, system, microwave, couplings, optical_port=None, frequencies=None):
        """Transducer of a solved quantum.OptomechanicalSystem: its light-enhanced couplings, detuning, optical
        channels and vibration baths (taken rotating-wave). couplings {mode name: g_em, or the signed line linewidth
        with a TransmissionLine [Hz]} (a mode left out: 0); frequencies {mode name: frequency in the circuit [Hz]}
        (left out: the system's); optical_port None = the drive port."""
        if any(system.linewidth_couplings.values()):
            raise ValueError('a vibration that changes the optical linewidth (linewidth_g0) is not modelled in a '
                             'transducer: its light also leaves through the changing loss')
        names = [mode.name for mode in system.modes]
        frequencies = dict(frequencies or {})
        for given in (couplings, frequencies):
            unknown = sorted(set(given) - set(names))
            if unknown:
                raise ValueError(f"unknown vibration(s) {', '.join(unknown)}; the system has {', '.join(names)}")
        key = 'microwave_coupling' if isinstance(microwave, MicrowaveResonator) else 'line_linewidth'
        modes = [TransducerMode(mode.name, frequencies.get(mode.name, mode.frequency),
                                float(mode.frequency) / float(mode.quality_factor), mode.temperature,
                                system.couplings[mode.name] / _TWO_PI, **{key: couplings.get(mode.name, 0.0)})
                 for mode in system.modes]
        channels = []
        for channel in system.channels:
            covariance = channel.input_covariance
            if channel.name == system.drive.port and system.drive.input_covariance is not None:
                covariance = system.drive.input_covariance
            channels.append(type(channel)(channel.name, channel.linewidth, channel.kind, covariance))
        return cls(microwave, modes, channels, system.detuning_effective / _TWO_PI,
                   optical_port or system.drive.port, system.model.model_check)

    @staticmethod
    def _optical_name(channel):
        return f'optical:{channel}'

    def _build(self):
        names = [mode.name for mode in self.modes]
        system = GaussianSystem(([_MICROWAVE] if self.resonant else []) + names + [_OPTICAL])
        system.add_frequency(_OPTICAL, -_TWO_PI * self.detuning)
        for mode in self.modes:
            system.add_frequency(mode.name, _TWO_PI * float(mode.frequency))
            system.add_position_coupling(_OPTICAL, mode.name, _TWO_PI * float(mode.optical_coupling))
        if self.resonant:
            self._add_resonator(system)
        else:
            self._add_line(system)
        for mode in self.modes:
            name = f'{mode.name}_bath'
            self.occupations[name] = mode.n_thermal
            system.add_port(name, mode.name, _TWO_PI * float(mode.linewidth), thermal_input(mode.n_thermal))
        for channel in self.optical_channels:
            name = self._optical_name(channel.name)
            self.occupations[name] = _isotropic_occupation(channel.name, channel.input_covariance)
            system.add_port(name, _OPTICAL, channel.kappa, thermal_input(self.occupations[name]))
        return system

    def _add_resonator(self, system):
        """LC mode, its couplings, the circuit's coupling between vibrations and its two loss channels."""
        microwave = self.microwave
        omega = _TWO_PI * float(microwave.frequency)
        system.add_frequency(_MICROWAVE, omega)
        rates = [_TWO_PI * float(mode.microwave_coupling) for mode in self.modes]
        for position, (mode, rate) in enumerate(zip(self.modes, rates)):
            system.add_position_coupling(_MICROWAVE, mode.name, rate)
            for other, other_rate in zip(self.modes[:position], rates):
                system.add_position_coupling(mode.name, other.name, 2.0 * rate * other_rate / omega)
        self.occupations[LINE] = thermal_occupation(omega, microwave.signal_temperature)
        system.add_port(LINE, _MICROWAVE, _TWO_PI * float(microwave.external_linewidth),
                        thermal_input(self.occupations[LINE]))
        if float(microwave.internal_linewidth) > 0.0:
            self.occupations[MICROWAVE_LOSS] = thermal_occupation(omega, float(microwave.temperature))
            system.add_port(MICROWAVE_LOSS, _MICROWAVE, _TWO_PI * float(microwave.internal_linewidth),
                            thermal_input(self.occupations[MICROWAVE_LOSS]))

    def _add_line(self, system):
        """One collective channel L = sum_k sign_k sqrt(gamma_k) b_k of every vibration on the electrode, with the
        electrode capacitance's coupling between them."""
        amplitudes = [math.copysign(math.sqrt(_TWO_PI * abs(float(mode.line_linewidth))), float(mode.line_linewidth))
                      for mode in self.modes]
        total = sum(value ** 2 for value in amplitudes)
        if not total > 0.0:
            raise ValueError('no vibration has a line_linewidth: nothing connects the line to the structure')
        load = 0.5 * float(self.microwave.capacitive_load)
        coupling = np.zeros(system.dimension, dtype=np.complex128)
        for position, (mode, value) in enumerate(zip(self.modes, amplitudes)):
            slot = 2 * system.index(mode.name)
            coupling[slot], coupling[slot + 1] = value / math.sqrt(2.0), 1j * value / math.sqrt(2.0)
            for other, other_value in zip(self.modes[:position], amplitudes):
                system.add_beam_splitter(mode.name, other.name, load * value * other_value)
        # one occupation for the whole line: at the mean of the modes' frequencies weighted by their decay into it
        centre = sum(value ** 2 * float(mode.frequency) for mode, value in zip(self.modes, amplitudes)) / total
        self.occupations[LINE] = thermal_occupation(_TWO_PI * centre, self.microwave.signal_temperature)
        system.add_channel(LINE, coupling, thermal_input(self.occupations[LINE]))

    @property
    def connected(self):
        """True when some vibration couples to both sides (vibrations on the electrode only, or on the light only, pass
        nothing on by themselves)."""
        return any(float(mode.optical_coupling) != 0.0
                   and float(mode.microwave_coupling if self.resonant else mode.line_linewidth) != 0.0
                   for mode in self.modes)

    # -- scattering --
    def amplitudes(self, frequencies):
        """(U, V) complex (n_f, 2, n_inputs) of the header at the frequencies [Hz]: outputs (microwave line, optical
        port), inputs in the order of model.inputs."""
        transfer = self.model.output_transfer(frequencies, self._signals)
        n_inputs = len(self.model.inputs)
        blocks = transfer.reshape(transfer.shape[0], 2, 2, n_inputs, 2)
        xx, xp, px, pp = (blocks[:, :, i, :, j] for i in (0, 1) for j in (0, 1))
        direct, conjugate = 0.5 * (xx + pp + 1j * (px - xp)), 0.5 * (xx - pp + 1j * (px + xp))
        if not self.connected:   # exactly nothing passes, not round-off
            line, port = (self._position(name) for name in self._signals)
            for values in (direct, conjugate):
                values[:, 1, line] = values[:, 0, port] = 0.0
        return direct, conjugate

    def efficiency(self, frequencies):
        """Conversion efficiency microwave -> light (n_f,) at the frequencies [Hz] (the reverse is equal)."""
        return np.abs(self.amplitudes(frequencies)[0][:, 1, self._position(LINE)]) ** 2

    def _position(self, name):
        return [item.name for item in self.model.inputs].index(name)

    def scattering(self, frequencies):
        """Conversion at microwave frequencies f [Hz] (light at f_laser + f) -> dict of (n_f,) arrays: 'frequency',
        'efficiency_up' (microwave -> light), 'efficiency_down', 'microwave_reflection', 'optical_reflection' (photon
        ratios), 'conjugate_up' / 'conjugate_down' (photons at f from the input's opposite sideband: what a blue-detuned
        laser converts by), 'added_noise_up' / 'added_noise_down' [photons referred to the input; inf without
        conversion] = 'thermal_noise_*' + 'amplification_noise_*', 'output_noise_up' / '_down' [photons / s / Hz leaving
        the port, the signal port's own input noise included], and 'noise_by_input_up' / '_down' {input: its share of
        added_noise}."""
        frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
        if frequencies.size > _CHUNK:
            parts = [self.scattering(frequencies[start:start + _CHUNK]) for start in range(0, frequencies.size,
                                                                                          _CHUNK)]
            return {key: ({name: np.concatenate([part[key][name] for part in parts]) for name in value}
                          if isinstance(value, dict) else np.concatenate([part[key] for part in parts]))
                    for key, value in parts[0].items()}
        direct, conjugate = (np.abs(values) ** 2 for values in self.amplitudes(frequencies))
        names = [item.name for item in self.model.inputs]
        occupations = np.array([self.occupations[name] for name in names])
        line, port = names.index(LINE), names.index(self._signals[1])
        result = {'frequency': frequencies, 'efficiency_up': direct[:, 1, line], 'efficiency_down': direct[:, 0, port],
                  'microwave_reflection': direct[:, 0, line], 'optical_reflection': direct[:, 1, port],
                  'conjugate_up': conjugate[:, 1, line], 'conjugate_down': conjugate[:, 0, port]}
        for direction, output, signal in (('up', 1, line), ('down', 0, port)):
            others = direct[:, output, :].copy()
            others[:, signal] = 0.0
            thermal = (others + conjugate[:, output, :]) * occupations
            created = conjugate[:, output, :]
            efficiency = direct[:, output, signal]
            result[f'thermal_noise_{direction}'] = _ratio(thermal.sum(axis=1), efficiency)
            result[f'amplification_noise_{direction}'] = _ratio(created.sum(axis=1), efficiency)
            result[f'added_noise_{direction}'] = _ratio((thermal + created).sum(axis=1), efficiency)
            result[f'output_noise_{direction}'] = (thermal + created).sum(axis=1) + efficiency * occupations[signal]
            result[f'noise_by_input_{direction}'] = {name: _ratio(thermal[:, k] + created[:, k], efficiency)
                                                     for k, name in enumerate(names)}
        return result

    # -- numbers --
    def mode_numbers(self, name=None):
        """Closed-form numbers of one vibration alone (default the first): 'cooperativity_microwave' C_em,
        'cooperativity_optical' C_om, their quantum values (/ n_th, inf at n_th = 0), 'microwave_escape' eta_e,
        'optical_escape' eta_o, 'efficiency_resolved' = eta_e eta_o 4 C_em C_om / (1 + C_em + C_om)^2 and
        'bandwidth_resolved' = Gamma (1 + C_em + C_om) [Hz] (header: resonant, sidebands resolved, one mode),
        'occupation' n_th."""
        mode = self.modes[0] if name is None else next((mode for mode in self.modes if mode.name == name), None)
        if mode is None:
            raise ValueError(f"unknown vibration {name!r}; modes: {', '.join(mode.name for mode in self.modes)}")
        gamma, occupation = float(mode.linewidth), mode.n_thermal
        if self.resonant:
            microwave = 4.0 * float(mode.microwave_coupling) ** 2 / (self.microwave.linewidth * gamma)
            escape = float(self.microwave.external_linewidth) / self.microwave.linewidth
        else:
            microwave, escape = abs(float(mode.line_linewidth)) / gamma, 1.0
        optical = 4.0 * float(mode.optical_coupling) ** 2 / (self.optical_kappa / _TWO_PI * gamma)
        total = 1.0 + microwave + optical

        def quantum(value):
            return value / occupation if occupation > 0.0 else (math.inf if value > 0.0 else 0.0)
        return {'cooperativity_microwave': microwave, 'cooperativity_optical': optical,
                'quantum_cooperativity_microwave': quantum(microwave),
                'quantum_cooperativity_optical': quantum(optical),
                'microwave_escape': escape, 'optical_escape': self.optical_escape,
                'efficiency_resolved': escape * self.optical_escape * 4.0 * microwave * optical / total ** 2,
                'bandwidth_resolved': gamma * total, 'occupation': occupation}

    def _pole_grid(self):
        """Sorted positive frequencies [Hz] resolving every resonance of the drift (each pole +- 1e3 half widths)."""
        values = self.model.eigenvalues()
        values = values[values.imag >= 0.0]
        centres, halves = np.abs(values.imag) / _TWO_PI, np.maximum(-values.real, 0.0) / _TWO_PI
        offsets = np.concatenate([-_POLE_OFFSETS[1:], _POLE_OFFSETS])
        grid = np.unique((centres[:, None] + halves[:, None] * offsets[None, :]).ravel())
        return grid[grid > 0.0]

    def _edge(self, inner, outer, level):
        """Frequency between inner (efficiency >= level) and outer (below) where it crosses level, by zooming."""
        for _ in range(_ZOOM_ROUNDS):
            points = np.linspace(inner, outer, _ZOOM_POINTS)
            below = np.nonzero(self.efficiency(points[1:]) < level)[0]
            if below.size == 0:   # round-off at the last bracket
                break
            inner, outer = points[below[0]], points[below[0] + 1]
        return 0.5 * (inner + outer)

    def summary(self):
        """Numbers at the largest efficiency over all frequencies: 'peak_frequency' [Hz], 'peak_efficiency',
        'bandwidth' [Hz] (full width at half of it, the interval around the peak), the scattering() values there
        ('added_noise_up' ... as floats), the noise shares, and mode_numbers() of the vibration nearest the peak
        ('mode' = its name). Without any conversion: efficiency 0, NaN frequency and bandwidth, infinite noise."""
        if self._summary is None:
            self._summary = self._summarise()
        return dict(self._summary)

    def _summarise(self):
        grid = self._pole_grid()
        values = self.efficiency(grid)
        best = int(np.argmax(values))
        if not values[best] > 0.0:
            return {'peak_frequency': math.nan, 'peak_efficiency': 0.0, 'bandwidth': math.nan,
                    'added_noise_up': math.inf, 'added_noise_down': math.inf, 'mode': self.modes[0].name,
                    **self.mode_numbers()}
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
        peak, height = grid[best], values[best]
        for _ in range(_ZOOM_ROUNDS):
            points = np.linspace(low, high, _ZOOM_POINTS)
            sampled = self.efficiency(points)
            index = int(np.argmax(sampled))
            if sampled[index] > height:
                peak, height = points[index], sampled[index]
            low, high = points[max(index - 1, 0)], points[min(index + 1, _ZOOM_POINTS - 1)]
        half = 0.5 * height
        edges = []
        for side in (grid[grid < peak][::-1], grid[grid > peak]):
            path = np.concatenate([[peak], side])
            below = np.nonzero(self.efficiency(path) < half)[0]
            edges.append(self._edge(path[below[0] - 1], path[below[0]], half) if below.size else math.nan)
        point = self.scattering([peak])
        nearest = min(self.modes, key=lambda mode: abs(float(mode.frequency) - peak))
        numbers = {key: float(value[0]) for key, value in point.items() if not isinstance(value, dict)}
        shares = {key: {name: float(share[0]) for name, share in value.items()} for key, value in point.items()
                  if isinstance(value, dict)}
        numbers.pop('frequency')
        return {'peak_frequency': float(peak), 'peak_efficiency': float(height),
                'bandwidth': float(edges[1] - edges[0]),
                **numbers, **shares, 'mode': nearest.name, **self.mode_numbers(nearest.name)}
