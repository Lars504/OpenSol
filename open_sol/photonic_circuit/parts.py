"""Numerical form of the components of a photonic circuit (host numpy): a time-independent S matrix for each, light
sources, bit patterns and receivers, and the modulators as linear maps of the light from both sides.

Convention of open_sol.circuit and open_sol.photonic_link: exp(+j omega t), power-normalised waves, one mode and one
polarisation per port. S_ij is the wave out of port i per wave into port j.

Modulators. While the voltage changes a modulator maps the waves into its ports to the waves out of them linearly:
  - phase sections and Mach-Zehnders multiply by the field factor T(t) of photonic_link, the same for light from either
    side: the light sees the voltage of the moment it passes, and the part has no length. The delay of its guides
    belongs into waveguides beside it. A modulator whose electrodes follow the light in one direction modulates the
    light of the other direction less at high rates; that is not modelled.
  - a ring holds two modes, one per direction of travel round it, with the same rate(t) (photonic_link.RingModulator).
    Each is fed by two ports, a1 (bus) and a2 (drop guide), and leaves by the two opposite ones:
        da/dt = rate(t) a + sqrt(external) a1 - sqrt(drop) a2
        b1 = a1 - sqrt(external) a,   b2 = a2 + sqrt(drop) a
    The signs conserve energy and are those of circuit.ring_add_drop for an odd number of wavelengths round the ring,
    which `ring_component` therefore takes. Scattering between the two directions inside the ring is not in it.

Temperature. The builders know none: temperature.operate gives them the values a component has at its temperature, by
its TemperatureResponse (last sections)."""
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..circuit import (Component, directional_coupler, partial_reflector, phase_shifter, ring_add_drop, ring_all_pass,
                       tabulated, termination, waveguide, y_splitter)
from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT
from ..core.sparameters import FREQUENCY_MATCH_RTOL, SParameters, passivity_excess, read_sparameters
from ..photonic_link.modulators import (MachZehnder, PhaseSection, RingResponse, law_values, ring_modulator,
                                        voltage_table)
from ..photonic_link.propagation import LEAST_POINTS, fibre_transmission, tabulated_transmission
from ..photonic_link.receiver import Receiver
from ..photonic_link.signals import bessel_thomson, drive_waveform, filtered, first_order, prbs, symbols_from_bits
from .laser_dynamics import LaserDynamics

# extra port of a light source and of a receiver's face: into it goes light the part sends out by itself, out of it
# comes all light that arrives at the part
OUTSIDE = 'outside'
REPORTED, ACTS = 'reported', 'acts'      # choices of a laser's returning_light
_GAIN_OF_A_TABLE = 0.02                  # power gain of S-parameter data that is reported (noise of a solver: below)


@dataclass(frozen=True, eq=False)
class BuildContext:
    """What a component takes from the circuit around it."""
    frequency: float                     # carrier: the light's reference frequency [Hz]
    folder: str = ''                     # where relative file names start
    band: float = math.inf               # half width [Hz] around the carrier in which the light must be resolved
    model_check: object = SCRIPT_STRICT


@dataclass(frozen=True, eq=False)
class Part:
    """One built instance. component: its S matrix, a modulator's without a drive, a light source's and a receiver's
    their reflecting face with the port OUTSIDE; None for a part without optical ports. link_component: another form
    for the link (receiver: the face alone; tabulated data: interpolated for signals); table: (lowest, highest)
    frequency [Hz] of its data."""
    component: object = None
    link_component: object = None
    modulator: object = None             # .operator(drive, time_step, frequency) -> TwoWayFactor or TwoWayRing
    light: object = None                 # LightSource
    pattern: object = None               # BitPattern
    detector: object = None              # Detector
    table: tuple = None


# ---- modulators, light from both sides ----
@dataclass(frozen=True, eq=False)
class TwoWayFactor:
    """Two ports joined by a field factor (n,), the same in both directions. Waves are (ports, n)."""
    factor: np.ndarray

    def apply(self, waves) -> np.ndarray:
        """Waves out of the ports for the waves into them, in time."""
        return waves[::-1] * self.factor

    def average(self, offsets) -> np.ndarray:
        """(n, ports, ports) S matrix, at frequency offsets [Hz], of the nearest part that does not change in time."""
        mean = np.mean(self.factor)
        return np.broadcast_to(np.array([[0.0, mean], [mean, 0.0]]), (offsets.size, 2, 2))


@dataclass(frozen=True, eq=False)
class TwoWayRing:
    """Ring with the ports (in, out) or (in, through, add, drop); module header."""
    response: RingResponse
    couplings: tuple                     # sqrt(external), and -sqrt(drop) with a drop guide [1/sqrt(s)]

    def apply(self, waves) -> np.ndarray:
        """As TwoWayFactor."""
        result = np.empty_like(waves)
        for start in (0, 1):                               # the ports that feed one mode, their opposites its outputs
            fed, left = waves[start::2], result[1 - start::2]
            source = sum(coupling * wave for coupling, wave in zip(self.couplings, fed))
            stored = self.response.stored(source) if np.any(source) else source
            for index, coupling in enumerate(self.couplings):
                left[index] = fed[index] - coupling * stored
        return result

    def average(self, offsets) -> np.ndarray:
        """As TwoWayFactor."""
        stored = 1.0 / (2j * math.pi * offsets - self.response.mean_rate)
        couplings = np.array(self.couplings)
        block = np.eye(couplings.size) - stored[:, None, None] * (couplings[:, None] * couplings[None, :])
        matrix = np.zeros((offsets.size, 2 * couplings.size, 2 * couplings.size), dtype=np.complex128)
        matrix[:, 1::2, 0::2] = matrix[:, 0::2, 1::2] = block
        return matrix


@dataclass(frozen=True, eq=False)
class FactorModulator:
    """A modulator without memory in the light. transmission(drive (n,) [V], time_step) -> field factor (n,)."""
    transmission: object

    def operator(self, drive, time_step, frequency) -> TwoWayFactor:
        return TwoWayFactor(self.transmission(drive, time_step))

    def at_rest(self) -> complex:
        """Field factor without a drive."""
        return complex(self.transmission(np.zeros(2), 1.0)[0])


@dataclass(frozen=True, eq=False)
class ResonantModulator:
    """A ring (photonic_link.RingModulator) and the bias voltage added to its drive."""
    ring: object
    bias: float

    def operator(self, drive, time_step, frequency) -> TwoWayRing:
        couplings = (math.sqrt(self.ring.external_rate),)
        if self.ring.drop_rate > 0.0:
            couplings += (-math.sqrt(self.ring.drop_rate),)
        return TwoWayRing(self.ring.mode_response(self.bias + drive, time_step, frequency), couplings)


def _two_port(value, label) -> Component:
    """Ports ('in', 'out') joined by a complex field factor in both directions."""
    return _fixed([[0.0, value], [value, 0.0]], ('in', 'out'), label)


def _fixed(matrix, ports, label) -> Component:
    matrix = np.array(matrix, dtype=np.complex128)
    return Component(ports, lambda frequency: np.broadcast_to(matrix, (frequency.size,) + matrix.shape), label=label)


def _bandwidth(values):
    return None if values['bandwidth'] is None else first_order(values['bandwidth'])


def _phase_section(values, context) -> PhaseSection:
    """The voltage law of one phase section: V_pi, or a table of index change and loss along `length`."""
    if values['law'] == 'v_pi':
        return PhaseSection((0.0, math.pi / values['v_pi']), 0.0, _bandwidth(values), context.model_check)
    voltages, index, loss = np.array(values['table']).T
    length = values['length']
    return PhaseSection(voltage_table(voltages, 2.0 * math.pi * context.frequency / C0 * length * index,
                                      context.model_check),
                        voltage_table(voltages, length * loss, context.model_check), _bandwidth(values),
                        context.model_check)


def _drive_shares(values) -> tuple:
    """Of the drive voltage at the two arms of a Mach-Zehnder; one of a modulator with one junction."""
    return {'push_pull': (0.5, -0.5), 'single': (1.0, 0.0)}[values['drive']] if 'drive' in values else (1.0,)


def junction_span(values, drive, time_step) -> tuple:
    """(lowest, highest) voltage [V] at the junctions of a modulator under the drive (n,), behind its bandwidth."""
    reached = [filtered(values['bias'] + share * drive, time_step, _bandwidth(values))
               for share in _drive_shares(values)]
    return min(float(np.min(voltage)) for voltage in reached), max(float(np.max(voltage)) for voltage in reached)


def phase_modulator(values, context) -> Part:
    section, bias = _phase_section(values, context), values['bias']
    passive = 10.0 ** (-values['loss_db'] / 20.0) * np.exp(-1j * values['phase'])

    def transmission(drive, time_step):
        return passive * section.modulate(np.ones(drive.size), bias + drive, time_step)

    modulator = FactorModulator(transmission)
    return Part(_two_port(modulator.at_rest(), 'phase modulator'), modulator=modulator)


def mach_zehnder(values, context) -> Part:
    section, bias = _phase_section(values, context), values['bias']
    extinction = values['extinction_ratio']
    split = 0.5 if extinction is None else 0.5 * (1.0 + 10.0 ** (-extinction / 20.0))     # 1 / (2 s - 1)^2
    interferometer = MachZehnder(section, section, values['bias_phase'], split, split, values['loss_db'])
    shares = _drive_shares(values)

    def transmission(drive, time_step):
        return interferometer.modulate(np.ones(drive.size), bias + shares[0] * drive, bias + shares[1] * drive,
                                       time_step)

    modulator = FactorModulator(transmission)
    return Part(_two_port(modulator.at_rest(), 'Mach-Zehnder'), modulator=modulator)


# ---- rings ----
def ring_component(frequency, length, group_index, coupling, drop_coupling, loss_db_per_m, label,
                   model_check=SCRIPT_STRICT) -> Component:
    """All resonances of a ring that has one at `frequency` [Hz], on one guide, or two with a drop_coupling. The number
    of wavelengths round it is taken odd (module header)."""
    wavelength = C0 / frequency
    order = 2 * math.floor(group_index * length / (2.0 * wavelength)) + 1
    guide = dict(n_g=group_index, loss_db_per_m=loss_db_per_m, label=label, model_check=model_check)
    if drop_coupling is None:
        return ring_all_pass(length, order * wavelength / length, wavelength, coupling, **guide)
    return ring_add_drop(length, order * wavelength / length, wavelength, coupling, drop_coupling, **guide)


def ring_filter(values, context) -> Part:
    return Part(ring_component(C0 / values['resonance_wavelength'], values['length'], values['group_index'],
                               values['coupling'], values.get('drop_coupling'), values['loss_db_per_m'], 'ring',
                               context.model_check))


def _ring_laws(values, context) -> tuple:
    """(resonance without voltage [Hz], law of its shift [Hz], law of the loss [dB/m]) of a ring modulator."""
    resonance, group_index = C0 / values['resonance_wavelength'], values['group_index']
    if values['law'] == 'shift':
        return resonance, (0.0, values['shift_per_volt']), values['loss_db_per_m']
    voltages, index, losses = np.array(values['table']).T
    return (resonance, voltage_table(voltages, -resonance / group_index * index, context.model_check),
            voltage_table(voltages, losses, context.model_check))


def _at_bias(values, resonance, shift, loss) -> tuple:
    at_bias = np.asarray(values['bias'], dtype=np.float64)
    return resonance + float(law_values(shift, at_bias)), float(law_values(loss, at_bias))


def ring_modulator_at_bias(values, context) -> tuple:
    """(resonance [Hz], loss [dB/m]) of a ring modulator without a drive."""
    return _at_bias(values, *_ring_laws(values, context))


def ring_modulator_part(values, context) -> Part:
    resonance, shift, loss = _ring_laws(values, context)
    group_index, drop = values['group_index'], values.get('drop_coupling')
    ring = ring_modulator(resonance, shift, values['length'], group_index, values['coupling'], loss, drop or 0.0,
                          _bandwidth(values), context.model_check)
    at_rest, loss_at_rest = _at_bias(values, resonance, shift, loss)
    component = ring_component(at_rest, values['length'], group_index, values['coupling'], drop, loss_at_rest,
                               'ring modulator', context.model_check)
    return Part(component, modulator=ResonantModulator(ring, values['bias']))


# ---- sources, patterns, receivers ----
def _face(reflectance, port, label, sign=1.0) -> Component:
    """Reflecting face between a port and OUTSIDE. Its transmission is 1, not sqrt(1 - reflectance): the power of a
    source is given behind its face, and Detector takes off what its face reflects. sign: of its reflected wave."""
    return _fixed([[sign * math.sqrt(reflectance), 1.0], [1.0, 0.0]], (port, OUTSIDE), label)


def face_sign(values) -> float:
    """-1 for a laser that returning light acts on: it enters as +kappa r, so it is reflected as -r (laser_dynamics)."""
    return -1.0 if values.get('returning_light') == ACTS else 1.0


@dataclass(frozen=True, eq=False)
class LightSource:
    """Light at a fixed output, whatever returns to it (`reflectance` sends that part of it back), or, with dynamics,
    a laser that returning light acts on."""
    power: float                         # leaving the laser [W]
    linewidth: float                     # [Hz]
    intensity_noise: float               # one-sided relative intensity noise [1/Hz]
    frequency_offset: float              # from the carrier [Hz]
    feedback_limit: float                # returning over emitted power [dB] that is reported
    dynamics: object = None              # laser_dynamics.LaserDynamics


def light_source(values, context) -> Part:
    noise, dynamics = values['intensity_noise'], None
    if values['returning_light'] == ACTS:
        dynamics = LaserDynamics(**{name: values[name] for name in (
            'power', 'photon_lifetime', 'carrier_lifetime', 'relaxation_frequency', 'damping_factor',
            'linewidth_enhancement', 'output_share', 'linewidth')})
    return Part(_face(values['reflectance'], 'out', 'laser', face_sign(values)),
                light=LightSource(values['power'], values['linewidth'], 0.0 if noise is None else 10.0 ** (0.1 * noise),
                                  values['frequency_offset'], values['feedback_limit'], dynamics))


@dataclass(frozen=True, eq=False)
class BitPattern:
    """Drive voltages of a pseudo-random sequence."""
    levels: int
    low: float                           # [V]
    high: float
    rise: float                          # [symbol periods]
    shift: int                           # symbols the sequence starts later

    def symbols(self, order) -> np.ndarray:
        """2^order - 1 symbols; with four levels the sequence is sent twice, its bits taken in pairs."""
        bits = prbs(order)
        symbols = symbols_from_bits(bits if self.levels == 2 else np.tile(bits, 2), self.levels)
        return np.roll(symbols, self.shift)

    def drive(self, symbols, samples) -> np.ndarray:
        """Voltages (symbols x samples,)."""
        return drive_waveform(symbols, np.linspace(self.low, self.high, self.levels), samples, self.rise)


def bit_pattern(values, context) -> Part:
    return Part(pattern=BitPattern(values['levels'], values['low'], values['high'], values['rise'], values['shift']))


@dataclass(frozen=True, eq=False)
class Detector:
    """Receiver behind a reflecting input face."""
    responsivity: float
    bandwidth: float                     # [Hz]; None: 0.75 x the symbol rate
    dark_current: float
    noise_current: float
    reflectance: float

    def receiver(self, symbol_rate) -> Receiver:
        """For the light that enters, 1 - reflectance of the light that arrives."""
        bandwidth = 0.75 * symbol_rate if self.bandwidth is None else self.bandwidth
        return Receiver(self.responsivity, bessel_thomson(bandwidth), None, self.dark_current, self.noise_current)


def detector(values, context) -> Part:
    return Part(_face(values['reflectance'], 'in', 'receiver'),
                link_component=termination(math.sqrt(values['reflectance']), 'receiver'),
                detector=Detector(values['responsivity'], values['bandwidth'], values['dark_current'],
                                  values['noise_current'], values['reflectance']))


# ---- passive parts ----
def guide(values, context) -> Part:
    return Part(waveguide(values['length'], values['effective_index'], values['wavelength'], values['group_index'],
                          values['loss_db_per_m'], values['beta2'], model_check=context.model_check))


def coupler(values, context) -> Part:
    return Part(directional_coupler(values['coupling'], values['loss']))


def splitter(values, context) -> Part:
    return Part(y_splitter(values['loss']))


def fixed_phase(values, context) -> Part:
    return Part(phase_shifter(values['phase'], values['loss_db'], model_check=context.model_check))


def reflector(values, context) -> Part:
    return Part(partial_reflector(values['reflectance'], values['loss']))


def attenuator(values, context) -> Part:
    return Part(_two_port(10.0 ** (-values['attenuation'] / 20.0), 'attenuator'))


def isolator(values, context) -> Part:
    forward, backward = (10.0 ** (-values[name] / 20.0) for name in ('loss_db', 'isolation'))
    return Part(_fixed([[0.0, backward], [forward, 0.0]], ('in', 'out'), 'isolator'))


def end(values, context) -> Part:
    return Part(termination(math.sqrt(values['reflectance'])))


def fibre_part(values, context) -> Part:
    def evaluate(frequency):
        s = np.zeros((frequency.size, 2, 2), dtype=np.complex128)
        s[:, 0, 1] = s[:, 1, 0] = fibre_transmission(
            frequency, C0 / values['wavelength'], values['length'], values['loss_db_per_m'], values['dispersion'],
            values['dispersion_slope'], values['group_index'])
        return s
    return Part(Component(('in', 'out'), evaluate, label='fibre'))


# ---- rings that light warms ----
def ring_half_width(values) -> float:
    """Half width at half height of a resonance, as phase once round the ring [rad], for the smallest loss it has: half
    the energy lost in one round trip."""
    loss = min(row[2] for row in values['table']) if values.get('law') == 'table' else values['loss_db_per_m']
    return 0.5 * (math.log(10.0) / 10.0 * loss * values['length'] - math.log1p(-values['coupling'])
                  - math.log1p(-(values.get('drop_coupling') or 0.0)))


def own_half_width(values) -> float:
    """The part of ring_half_width that no light coming back to the ring can take away: that of its own loss."""
    return ring_half_width({**values, 'coupling': 0.0, 'drop_coupling': 0.0})


# ---- values at a temperature ----
@dataclass(frozen=True, eq=False)
class TemperatureResponse:
    """How the values of a component type follow its temperature, linearly. slopes: names of its changes per kelvin;
    while all are 0 the temperature does nothing. at(values, rise [K], carrier [Hz]) -> {name: value at the reference
    temperature + rise}, for numbers and arrays (runs,). phase(values): phase [rad/K] the light gains in one pass, or
    once round a ring; rise(values, target): the smallest rise [K], of either sign, that reaches a target of
    tuning.tune_heaters. Both None where light is not delayed."""
    slopes: tuple
    at: object
    phase: object = None
    rise: object = None


_RETUNED = 0.1                           # largest relative distance of a wanted resonance from the given one


def _guide_at(values, rise, carrier) -> dict:
    """The index changes at the wavelength it is given for, the group index stays: the phase added is the same at all
    frequencies."""
    return {'effective_index': values['effective_index'] + values['index_per_kelvin'] * rise}


def _guide_phase(values):
    return 2.0 * math.pi * values['length'] / values['wavelength'] * values['index_per_kelvin']


def _ring_at(values, rise, carrier) -> dict:
    """An index change dn at constant group index moves every resonance by -dn / n_g of the frequency of the given one,
    as in circuit.waveguide: lambda = lambda_0 / (1 - dn / n_g), d lambda / dT = lambda (dn/dT) / n_g."""
    return {'resonance_wavelength': values['resonance_wavelength']
            / (1.0 - values['index_per_kelvin'] * rise / values['group_index'])}


def _ring_phase(values):
    return 2.0 * math.pi * values['length'] / values['resonance_wavelength'] * values['index_per_kelvin']


def _ring_rise(values, wavelength):
    given = values['resonance_wavelength']
    if not abs(wavelength / given - 1.0) <= _RETUNED:
        raise ValueError(f'the target of a ring is its resonance wavelength [m], near the given {given:.6g} m; got '
                         f'{wavelength:.6g}')
    return values['group_index'] * (1.0 - given / wavelength) / values['index_per_kelvin']


def _phase_at(values, rise, carrier) -> dict:
    return {'phase': values['phase'] + values['phase_per_kelvin'] * rise}


def _light_at(values, rise, carrier) -> dict:
    """The line at wavelength + slope x rise, as a frequency offset; the power relative to the given one, and with it
    the relaxation frequency, as its square root (used only where returning light acts on the laser)."""
    frequency = carrier + values['frequency_offset']
    longer = values['wavelength_per_kelvin'] * rise * frequency / C0                               # relative
    result = {'frequency_offset': values['frequency_offset'] - frequency * longer / (1.0 + longer),
              'power': values['power'] * (1.0 + values['power_per_kelvin'] * rise)}
    if values['returning_light'] == ACTS:
        result['relaxation_frequency'] = values['relaxation_frequency'] * np.sqrt(
            np.maximum(1.0 + values['power_per_kelvin'] * rise, 0.0))
    return result


def _detector_at(values, rise, carrier) -> dict:
    return {'responsivity': values['responsivity'] * (1.0 + values['responsivity_per_kelvin'] * rise)}


GUIDE_TEMPERATURE = TemperatureResponse(('index_per_kelvin',), _guide_at, _guide_phase,
                                        lambda values, phase: phase / _guide_phase(values))
RING_TEMPERATURE = TemperatureResponse(('index_per_kelvin',), _ring_at, _ring_phase, _ring_rise)
PHASE_TEMPERATURE = TemperatureResponse(('phase_per_kelvin',), _phase_at, lambda values: values['phase_per_kelvin'],
                                        lambda values, phase: phase / values['phase_per_kelvin'])
LASER_TEMPERATURE = TemperatureResponse(('wavelength_per_kelvin', 'power_per_kelvin'), _light_at)
RECEIVER_TEMPERATURE = TemperatureResponse(('responsivity_per_kelvin',), _detector_at)


# ---- S-parameter files ----
def table_path(name, folder) -> Path:
    """A file name of a circuit: relative ones start at the circuit file's folder. ValueError for an empty one."""
    if not name.strip():
        raise ValueError('choose a file')
    return Path(folder, name)


def read_table(name, folder, opposite_sign) -> SParameters:
    """Power-normalised S parameters of a Touchstone file (kept until the file changes); opposite_sign: written for
    exp(-i omega t)."""
    path = table_path(name, folder)
    status = path.stat()
    return _read_table(str(path), status.st_mtime_ns, status.st_size, bool(opposite_sign))[0]


@lru_cache(maxsize=32)
def _read_table(path, modified, size, opposite_sign) -> tuple:
    """(SParameters, power gain above 1); modified and size only make a changed file a new entry."""
    sp = read_sparameters(path, 'power')
    ports = tuple(name.replace('.', '_') for name in sp.ports)               # '<instance>.<port>' splits at the point
    sp = SParameters(sp.frequency, sp.s.conj() if opposite_sign else sp.s, ports, sp.modes, sp.reference_planes,
                     sp.normalization, phase_reference=sp.phase_reference, source=sp.source)
    return sp, passivity_excess(sp.s)


def s_parameter_file(values, context) -> Part:
    path = table_path(values['file'], context.folder)
    sp = read_table(values['file'], context.folder, values['opposite_sign'])
    status = path.stat()
    gain = _read_table(str(path), status.st_mtime_ns, status.st_size, bool(values['opposite_sign']))[1]
    if gain > _GAIN_OF_A_TABLE:
        context.model_check.warn(f'{path.name}: the data give out up to {100.0 * gain:.2g} % more power than they '
                                 'receive', 'levels are too high, and light that goes round a loop may grow')
    return Part(tabulated(sp, label=path.name, model_check=context.model_check),
                link_component=_signal_component(sp, path.name, context),
                table=(float(sp.frequency[0]), float(sp.frequency[-1])))


def _signal_component(sp, label, context) -> Component:
    """The data for signals: cubic splines without the delay (photonic_link.propagation), no light outside the table.
    How much light that drops is known, and checked, once the circuit is solved."""
    def evaluate(frequency):
        if sp.frequency.size < LEAST_POINTS:
            raise ValueError(f'{label}: signals need data at {LEAST_POINTS} frequencies or more, got '
                             f'{sp.frequency.size}')
        margin = FREQUENCY_MATCH_RTOL * sp.frequency[-1]
        inside = (frequency >= sp.frequency[0] - margin) & (frequency <= sp.frequency[-1] + margin)
        offsets, table, largest = frequency - context.frequency, sp.frequency - context.frequency, np.max(np.abs(sp.s))
        s = np.empty((frequency.size, sp.n_ports, sp.n_ports), dtype=np.complex128)
        for i in range(sp.n_ports):
            for j in range(sp.n_ports):
                s[:, i, j] = tabulated_transmission(offsets, inside, table, sp.s[:, i, j], context.band, largest,
                                                    context.model_check, reflection=i == j)
        return s
    return Component(sp.ports, evaluate, sp.normalization, None, sp.modes, label)
