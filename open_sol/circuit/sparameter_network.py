"""Photonic circuits of S-parameter components on plain numbers (host numpy): components from Touchstone files or
in-memory core.sparameters data (interpolated onto the circuit's frequencies, not extrapolated) and compact models
(waveguide, directional coupler, Y / MMI splitter, phase shifter, partial reflector, isolator, termination, all-pass and
add-drop rings), a netlist of instances, connections and external ports, and its solve per frequency by sub-network
connection (vectorised over frequencies, reflections included) to the circuit's SParameters."""
# Convention (core.sparameters header): exp(+j omega t), S_ij = outgoing wave at port i per incident wave at port j,
# power-normalised mode amplitudes ('power': |S_ij|^2 = power transfer) unless every component is 'power_wave' data at
# real references (then connected ports must share their reference). A guide of length L adds exp(-j beta L) with
# beta(omega) = 2 pi n_eff / lambda0 + n_g (omega - omega0) / c + beta2 (omega - omega0)^2 / 2 (Taylor about the centre
# wavelength lambda0 = 2 pi c / omega0) and the amplitude exp(-alpha L / 2), alpha = loss_db_per_m ln(10) / 10 the
# power attenuation [1/m]. Couplers: field self-coupling t = sqrt(1 - kappa^2), cross-coupling -j kappa (kappa^2 = the
# power fraction crossing; symmetric lossless coupler, reciprocal and unitary).
# Solve: every instance's ports stacked into one block-diagonal S (f, N, N); a connection p <-> q sends the outgoing
# wave of p into q and back (a_I = G b_I, G the symmetric pair permutation of the internal ports I); the external
# ports E are what is left. With b = S a:
#   S_circuit = S_EE + S_EI (1 - G S_II)^-1 G S_IE
# (one linear solve per frequency, all frequencies as one stacked np.linalg.solve; the global form of the sub-network
# connection algorithm: every reflection and multiple pass is included). cond(1 - G S_II) above _CONDITION_LIMIT at a
# frequency means an undamped loop (a lossless resonator exactly on resonance with no coupling out): ValueError.
# Cost O(f n_I^3): fine up to a few hundred internal ports; nest larger circuits (Circuit.component) so each solve
# stays small. The waves a_I = (1 - G S_II)^-1 G S_IE a_E on the connections are the solved unknowns: solve_waves
# returns them.
# Tabulated data: interpolated per entry onto the solve frequencies, 'polar' (|S| and the unwrapped phase linear in
# frequency: the default, right for guides whose phase runs over many periods if the table samples it finer than pi per
# step) or 'linear' (Re / Im linear); a solve frequency outside the table (beyond FREQUENCY_MATCH_RTOL) goes to
# model_check.refuse (core.model_check: an error, or the table's end value with a warning), as gain (a loss < 0) does.
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT, reported_elsewhere
from ..core.sparameters import FREQUENCY_MATCH_RTOL, NORMALIZATIONS, SParameters

INTERPOLATIONS = ('polar', 'linear')
_CONDITION_LIMIT = 1e12   # cond(1 - G S_II) above this at a frequency: an undamped loop
_CHUNK_BYTES = 64 * 1024 ** 2   # of the stacked block-diagonal S solved at once
_GAIN_CONSEQUENCE = ('the component amplifies by a fixed factor, without saturation or noise; in a loop whose gain '
                     'exceeds its loss the solved state is not stable and its S parameters mean nothing')


def _finite(name, value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return value


def _fraction(name, value, closed_low=True) -> float:
    value = _finite(name, value)
    if not (0.0 <= value <= 1.0) or (not closed_low and value == 0.0):
        raise ValueError(f'{name} must lie in [0, 1], got {value!r}')
    return value


def _frequencies(frequency) -> np.ndarray:
    frequency = np.asarray(frequency, dtype=np.float64).reshape(-1)
    if frequency.size < 1 or not (np.all(np.isfinite(frequency)) and np.all(frequency > 0.0)):
        raise ValueError('frequencies must be finite and > 0 Hz')
    return frequency


def loss_amplitude(loss_db_per_m, length, model_check=SCRIPT_STRICT) -> float:
    """Field factor exp(-alpha L / 2) of a guide with power loss loss_db_per_m [dB/m] over length [m]; a gain (< 0)
    goes to model_check.refuse."""
    alpha = _finite('loss_db_per_m', loss_db_per_m) * math.log(10.0) / 10.0
    if alpha < 0.0:
        model_check.refuse(f'loss_db_per_m must be >= 0 (gain is not modelled), got {loss_db_per_m!r}',
                           _GAIN_CONSEQUENCE)
    return math.exp(-0.5 * alpha * _finite('length', length))


def propagation_phase(frequency, length, n_eff, center_wavelength, n_g=None, beta2=0.0) -> np.ndarray:
    """beta(omega) L [rad] (module header) at frequency (f,) [Hz]: n_eff and n_g at center_wavelength [m] (n_g None =
    n_eff, no dispersion of the phase index), beta2 [s^2/m]."""
    frequency = _frequencies(frequency)
    center = _finite('center_wavelength', center_wavelength)
    if center <= 0.0:
        raise ValueError(f'center_wavelength must be > 0 m, got {center_wavelength!r}')
    n_eff = _finite('n_eff', n_eff)
    n_g = n_eff if n_g is None else _finite('n_g', n_g)
    omega0 = 2.0 * math.pi * C0 / center
    detuning = 2.0 * math.pi * frequency - omega0
    beta = 2.0 * math.pi * n_eff / center + n_g * detuning / C0 + 0.5 * _finite('beta2', beta2) * detuning ** 2
    return beta * _finite('length', length)


# ---- components ----
@dataclass(frozen=True, eq=False)
class Component:
    """A circuit element: port names, evaluate(frequency (f,) [Hz]) -> S (f, n, n) complex128, normalization
    ('power' / 'power_wave' with real references (n,) [ohm]), mode numbers (n,) and a label for messages."""
    ports: tuple
    evaluate: object
    normalization: str = 'power'
    references: tuple = None
    modes: tuple = None
    label: str = ''
    matrix: np.ndarray = None    # (n, n): S where it is the same at every frequency
    band: tuple = None           # (lowest, highest) frequency [Hz] of the data behind it

    def __post_init__(self):
        ports = tuple(str(name) for name in self.ports)
        if not ports or len(set(ports)) != len(ports) or any('.' in name or not name for name in ports):
            raise ValueError(f"component {self.label!r}: unique non-empty port names without '.' needed, got {ports}")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f'component {self.label!r}: normalization must be one of {NORMALIZATIONS}')
        if self.normalization == 'power_wave':
            references = tuple(float(value) for value in np.broadcast_to(np.asarray(self.references, dtype=np.float64),
                                                                          (len(ports),)))
            if not all(math.isfinite(value) and value > 0.0 for value in references):
                raise ValueError(f'component {self.label!r}: references must be finite and > 0 ohm')
            object.__setattr__(self, 'references', references)
        modes = tuple(int(mode) for mode in (self.modes if self.modes is not None else (1,) * len(ports)))
        if len(modes) != len(ports):
            raise ValueError(f'component {self.label!r}: one mode number per port')
        object.__setattr__(self, 'ports', ports)
        object.__setattr__(self, 'modes', modes)

    def s(self, frequency) -> np.ndarray:
        """S (f, n, n) complex128 at frequency (f,) [Hz] (in the order given); ValueError on a wrong shape or a
        non-finite entry."""
        frequency = _frequencies(frequency)
        count = len(self.ports)
        s = np.asarray(self.evaluate(frequency), dtype=np.complex128)
        if s.shape != (frequency.size, count, count):
            raise ValueError(f'component {self.label!r}: S has shape {s.shape}, expected '
                             f'{(frequency.size, count, count)}')
        if not np.all(np.isfinite(s)):
            raise ValueError(f'component {self.label!r}: non-finite S entries')
        return s


def _constant(matrix, ports, label) -> Component:
    """Component with a frequency-independent S matrix."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    return Component(ports, lambda frequency: np.broadcast_to(matrix, (frequency.size,) + matrix.shape).copy(),
                     label=label, matrix=matrix)


def tabulated(sp, interpolation='polar', label='', model_check=SCRIPT_STRICT) -> Component:
    """Component of an SParameters table (complete: every column measured), interpolated onto the solve frequencies
    ('polar' / 'linear', module header); frequencies outside its range go to model_check.refuse at the solve."""
    if not isinstance(sp, SParameters):
        raise TypeError(f'tabulated needs core.sparameters.SParameters, got {type(sp).__name__}')
    if not sp.complete:
        missing = [name for name, flag in zip(sp.ports, sp.measured) if not flag]
        raise ValueError(f'tabulated {label or sp.source!r}: columns {", ".join(missing)} are not measured (a port '
                         'sweep joins them: core.sparameters.merge_columns)')
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f'interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}')
    table_frequency = sp.frequency
    flat = np.array(sp.s).reshape(table_frequency.size, -1)          # (f_table, n * n)
    magnitude, phase = np.abs(flat), np.unwrap(np.angle(flat), axis=0)
    low, high = float(table_frequency[0]), float(table_frequency[-1])
    count = sp.n_ports
    name = label or sp.source or 'table'

    def evaluate(frequency):
        tolerance = FREQUENCY_MATCH_RTOL * high
        if np.any(frequency < low - tolerance) or np.any(frequency > high + tolerance):
            model_check.refuse(
                f'component {name!r}: solve frequencies {frequency.min():.9g} .. {frequency.max():.9g} Hz leave its '
                f'data range {low:.9g} .. {high:.9g} Hz (no extrapolation)',
                'outside the range the component keeps the S parameters of the nearest end of its data, phase '
                'included, so delays and resonances there are wrong')
        clipped = np.clip(frequency, low, high)
        if table_frequency.size == 1:
            values = np.broadcast_to(flat, (frequency.size, flat.shape[1]))
        elif interpolation == 'linear':
            values = (_interpolate_columns(clipped, table_frequency, flat.real)
                      + 1j * _interpolate_columns(clipped, table_frequency, flat.imag))
        else:
            values = (_interpolate_columns(clipped, table_frequency, magnitude)
                      * np.exp(1j * _interpolate_columns(clipped, table_frequency, phase)))
        return np.asarray(values).reshape(frequency.size, count, count)

    return Component(sp.ports, evaluate, sp.normalization,
                     None if sp.normalization == 'power' else tuple(sp.references), sp.modes, name,
                     band=(low, high))


def _interpolate_columns(x, table_x, table_y) -> np.ndarray:
    """Piecewise-linear interpolation of every column of table_y (f_table, m) at x (f,) -> (f, m) (one searchsorted
    for all columns)."""
    index = np.clip(np.searchsorted(table_x, x, side='right') - 1, 0, table_x.size - 2)
    weight = ((x - table_x[index]) / (table_x[index + 1] - table_x[index]))[:, None]
    return table_y[index] * (1.0 - weight) + table_y[index + 1] * weight


def touchstone_component(path, normalization=None, interpolation='polar', label='',
                         model_check=SCRIPT_STRICT) -> Component:
    """tabulated(core.sparameters.read_sparameters(path, normalization), ..., model_check): a .sNp file as a component
    (port names from an open_sol file's comments, else '1'.. 'n')."""
    from ..core.sparameters import read_sparameters
    return tabulated(read_sparameters(path, normalization), interpolation, label or str(path), model_check)


def waveguide(length, n_eff, center_wavelength, n_g=None, loss_db_per_m=0.0, beta2=0.0, label='waveguide',
              model_check=SCRIPT_STRICT) -> Component:
    """Straight guide, ports ('in', 'out'): S21 = S12 = exp(-alpha L / 2) exp(-j beta L), no reflection; length [m],
    n_eff and n_g (None = n_eff) at center_wavelength [m], loss_db_per_m [dB/m] (power; model_check: loss_amplitude),
    beta2 [s^2/m]."""
    amplitude = loss_amplitude(loss_db_per_m, length, model_check)
    if _finite('length', length) < 0.0:
        raise ValueError(f'length must be >= 0 m, got {length!r}')

    def evaluate(frequency):
        transfer = amplitude * np.exp(-1j * propagation_phase(frequency, length, n_eff, center_wavelength, n_g, beta2))
        s = np.zeros((frequency.size, 2, 2), dtype=np.complex128)
        s[:, 0, 1] = s[:, 1, 0] = transfer
        return s

    return Component(('in', 'out'), evaluate, label=label)


def phase_shifter(phase, loss_db=0.0, label='phase_shifter', model_check=SCRIPT_STRICT) -> Component:
    """Two-port ('in', 'out') adding a frequency-independent phase [rad] (S21 = 10^(-loss_db / 20) exp(-j phase)),
    e.g. a heater; loss_db >= 0 the insertion loss [dB] (a gain, < 0, goes to model_check.refuse)."""
    if _finite('loss_db', loss_db) < 0.0:
        model_check.refuse(f'loss_db must be >= 0, got {loss_db!r}', _GAIN_CONSEQUENCE)
    transfer = 10.0 ** (-loss_db / 20.0) * complex(math.cos(_finite('phase', phase)), -math.sin(phase))
    return _constant([[0.0, transfer], [transfer, 0.0]], ('in', 'out'), label)


def directional_coupler(coupling, loss=0.0, label='coupler') -> Component:
    """Four-port ('in1', 'in2', 'out1', 'out2'): through t = sqrt(1 - coupling), cross -j sqrt(coupling) (coupling =
    power fraction crossing, 0.5 = 3 dB; a 2x2 MMI is coupling 0.5 up to a gauge), both scaled by sqrt(1 - loss)
    (excess power loss in [0, 1)); no reflections, reciprocal, unitary when lossless. in1 -> out1 is the through
    path."""
    kappa2 = _fraction('coupling', coupling)
    scale = math.sqrt(1.0 - _fraction('loss', loss))
    through, cross = scale * math.sqrt(1.0 - kappa2), -1j * scale * math.sqrt(kappa2)
    s = np.zeros((4, 4), dtype=np.complex128)
    s[2, 0] = s[0, 2] = s[3, 1] = s[1, 3] = through
    s[3, 0] = s[0, 3] = s[2, 1] = s[1, 2] = cross
    return _constant(s, ('in1', 'in2', 'out1', 'out2'), label)


def y_splitter(loss=0.0, label='y_splitter') -> Component:
    """Ideal 1x2 splitter / combiner (Y-branch, 1x2 MMI), ports ('in', 'out1', 'out2'): S_out,in = sqrt((1 - loss) /
    2), reciprocal, no reflection; passive but not unitary (the odd mode combined at 'in' is radiated: a 3-port cannot
    be lossless, matched and reciprocal)."""
    value = math.sqrt((1.0 - _fraction('loss', loss)) / 2.0)
    return _constant([[0.0, value, value], [value, 0.0, 0.0], [value, 0.0, 0.0]], ('in', 'out1', 'out2'), label)


def partial_reflector(reflectance, loss=0.0, label='reflector') -> Component:
    """Symmetric partial reflector (Bragg mirror, facet), ports ('in', 'out'): S11 = S22 = sqrt(R (1 - loss)), S21 =
    S12 = -j sqrt((1 - R) (1 - loss)) (R = power reflectance; lossless at loss 0: r t* + t r* = 0)."""
    r = _fraction('reflectance', reflectance)
    scale = 1.0 - _fraction('loss', loss)
    reflection, transmission = math.sqrt(r * scale), -1j * math.sqrt((1.0 - r) * scale)
    return _constant([[reflection, transmission], [transmission, reflection]], ('in', 'out'), label)


def termination(reflection=0.0, label='termination') -> Component:
    """One-port ('in',) with S11 = reflection (complex, |.| <= 1): 0 a matched absorber, -1 a perfect mirror."""
    reflection = complex(reflection)
    if not (math.isfinite(reflection.real) and math.isfinite(reflection.imag)) or abs(reflection) > 1.0:
        raise ValueError(f'termination reflection must be finite with |r| <= 1, got {reflection!r}')
    return _constant([[reflection]], ('in',), label)


def isolator(loss=0.0, leakage=0.0, label='isolator') -> Component:
    """One-way link (diode), ports ('in', 'out'): the wave from 'in' to 'out' passes, S_out,in = sqrt(1 - loss); what
    comes back into 'out' is absorbed but for the power fraction `leakage`, S_in,out = sqrt(leakage). No reflection.
    Ideal: it says nothing of what breaks the reciprocity (flow, modulation) or of its bandwidth."""
    forward, backward = math.sqrt(1.0 - _fraction('loss', loss)), math.sqrt(_fraction('leakage', leakage))
    return _constant([[0.0, backward], [forward, 0.0]], ('in', 'out'), label)


def ring_all_pass(length, n_eff, center_wavelength, coupling, n_g=None, loss_db_per_m=0.0, beta2=0.0,
                  label='ring', model_check=SCRIPT_STRICT) -> Component:
    """All-pass ring, ports ('in', 'out'): a directional_coupler(coupling) closing a waveguide of the round-trip
    length [m] (its parameters as waveguide). Built as a circuit, so S21 = (t - a e^{-j phi}) / (1 - t a e^{-j phi})
    (t = sqrt(1 - coupling), a = round-trip field factor, phi = beta L) follows from the solve, resonances at phi = 2 pi
    m."""
    circuit = Circuit(label)
    circuit.add('coupler', directional_coupler(coupling))
    circuit.add('loop', waveguide(length, n_eff, center_wavelength, n_g, loss_db_per_m, beta2,
                                  model_check=model_check))
    circuit.connect('coupler.out2', 'loop.in')
    circuit.connect('loop.out', 'coupler.in2')
    circuit.expose('coupler.in1', 'in')
    circuit.expose('coupler.out1', 'out')
    return circuit.component()


def ring_add_drop(length, n_eff, center_wavelength, coupling_in, coupling_drop, n_g=None, loss_db_per_m=0.0,
                  beta2=0.0, label='ring', model_check=SCRIPT_STRICT) -> Component:
    """Add-drop ring, ports ('in', 'through', 'add', 'drop'): two couplers (power couplings coupling_in at the input
    bus, coupling_drop at the drop bus) on a ring of round-trip length [m] split in two equal halves; drop = -kappa1
    kappa2 sqrt(a) e^{-j phi / 2} / (1 - t1 t2 a e^{-j phi}), through = (t1 - t2 a e^{-j phi}) / (1 - t1 t2 a e^{-j phi})."""
    half = 0.5 * _finite('length', length)
    circuit = Circuit(label)
    circuit.add('bus', directional_coupler(coupling_in))
    circuit.add('drop_bus', directional_coupler(coupling_drop))
    circuit.add('upper', waveguide(half, n_eff, center_wavelength, n_g, loss_db_per_m, beta2,
                                   model_check=model_check))
    circuit.add('lower', waveguide(half, n_eff, center_wavelength, n_g, loss_db_per_m, beta2,
                                   model_check=reported_elsewhere()))   # the upper half refused or reported it
    circuit.connect('bus.out2', 'upper.in')
    circuit.connect('upper.out', 'drop_bus.in2')
    circuit.connect('drop_bus.out2', 'lower.in')
    circuit.connect('lower.out', 'bus.in2')
    circuit.expose('bus.in1', 'in')
    circuit.expose('bus.out1', 'through')
    circuit.expose('drop_bus.in1', 'add')
    circuit.expose('drop_bus.out1', 'drop')
    return circuit.component()


# ---- netlist and solve ----
@dataclass(frozen=True, eq=False)
class CircuitWaves:
    """Waves of a solved circuit per unit wave into each external port, at ascending frequency (f,) [Hz]. The wave out
    of a connected port is the one into its partner."""
    frequency: np.ndarray
    external: tuple                      # (instance, port) of the external ports, in expose order
    connected: tuple                     # (instance, port) of the connected ports: 2 k and 2 k + 1 are connection k
    s: np.ndarray                        # (f, e, e) out of external port i per wave into external port j
    incoming: np.ndarray                 # (f, i, e) into connected port i per wave into external port j


def _split(reference) -> tuple:
    instance, separator, port = str(reference).partition('.')
    if not separator or not instance or not port:
        raise ValueError(f"port reference {reference!r}: write '<instance>.<port>'")
    return instance, port


class Circuit:
    """Netlist of named component instances, port-to-port connections and external ports (in expose order); solve
    (frequency) gives the circuit SParameters, component() the circuit as a component of a larger one."""

    def __init__(self, name='circuit'):
        self.name = str(name)
        self.instances = {}      # name -> Component
        self.connections = []    # [((instance, port), (instance, port))]
        self.external = []       # [(external name, (instance, port))]

    def add(self, name, component) -> str:
        """Add an instance; returns its name. ValueError for a taken name, '.' in it, or no Component."""
        name = str(name)
        if not name or '.' in name or name in self.instances:
            raise ValueError(f"instance name {name!r} is empty, holds '.' or is taken")
        if not isinstance(component, Component):
            raise TypeError(f'instance {name!r}: a Component is needed, got {type(component).__name__}')
        self.instances[name] = component
        return name

    def _port(self, reference) -> tuple:
        instance, port = _split(reference)
        if instance not in self.instances:
            raise KeyError(f'no instance {instance!r}; instances: {", ".join(self.instances)}')
        if port not in self.instances[instance].ports:
            raise KeyError(f"instance {instance!r} has no port {port!r}; ports: "
                           f"{', '.join(self.instances[instance].ports)}")
        return instance, port

    def _used(self) -> set:
        used = {port for pair in self.connections for port in pair}
        return used | {port for _, port in self.external}

    def connect(self, first, second):
        """Join two ports ('<instance>.<port>') both ways; ValueError for a port used twice or joined to itself."""
        first, second = self._port(first), self._port(second)
        used = self._used()
        if first == second or first in used or second in used:
            raise ValueError(f'connect {first} - {second}: each port is joined or exposed once, never to itself')
        self.connections.append((first, second))

    def expose(self, reference, name=None) -> str:
        """Make a port an external port of the circuit (named `name`, default '<instance>.<port>'), in call order."""
        port = self._port(reference)
        name = f'{port[0]}.{port[1]}' if name is None else str(name)
        if port in self._used() or name in [external for external, _ in self.external]:
            raise ValueError(f'expose {reference!r} as {name!r}: the port or the name is already used')
        self.external.append((name, port))
        return name

    def _layout(self) -> tuple:
        """(offsets {instance: first global port}, total ports, normalization, references (N,) or None)."""
        if not self.external:
            raise ValueError(f'circuit {self.name!r}: no external port (expose at least one)')
        offsets, total = {}, 0
        for name, component in self.instances.items():
            offsets[name] = total
            total += len(component.ports)
        loose = [f'{name}.{port}' for name, component in self.instances.items() for port in component.ports
                 if (name, port) not in self._used()]
        if loose:
            raise ValueError(f'circuit {self.name!r}: ports {", ".join(loose)} are neither connected nor exposed '
                             '(terminate them: termination())')
        normalizations = {component.normalization for component in self.instances.values()}
        if len(normalizations) != 1:
            raise ValueError(f"circuit {self.name!r}: components mix 'power' and 'power_wave' data")
        normalization = normalizations.pop()
        references = None
        if normalization == 'power_wave':
            references = np.concatenate([np.asarray(component.references, dtype=np.float64)
                                         for component in self.instances.values()])
            for first, second in self.connections:
                left = references[offsets[first[0]] + self.instances[first[0]].ports.index(first[1])]
                right = references[offsets[second[0]] + self.instances[second[0]].ports.index(second[1])]
                if not math.isclose(left, right, rel_tol=1e-12):
                    raise ValueError(f'circuit {self.name!r}: {first} ({left} ohm) and {second} ({right} ohm) have '
                                     'different reference impedances (renormalise first: core.touchstone.renormalize)')
        return offsets, total, normalization, references

    def _index(self, offsets, port) -> int:
        return offsets[port[0]] + self.instances[port[0]].ports.index(port[1])

    def solve(self, frequency) -> SParameters:
        """Circuit SParameters at frequency (f,) [Hz] (any order: sorted ascending, duplicates refused): every
        instance evaluated there (tabulated data interpolated, never extrapolated), then the connection formula of
        the module header. ValueError for an undamped loop (cond above 1e12) at some frequency."""
        frequency, normalization, references, _, s, _ = self._solved(frequency)
        names = tuple(name for name, _ in self.external)
        modes = tuple(self.instances[port[0]].modes[self.instances[port[0]].ports.index(port[1])]
                      for _, port in self.external)
        planes = tuple(f'{self.name} {port[0]}.{port[1]}' for _, port in self.external)
        return SParameters(frequency, s, names, modes, planes, normalization, references, None,
                           'phases as the components define them at their ports', f'circuit {self.name}')

    def solve_waves(self, frequency) -> 'CircuitWaves':
        """As solve, with the waves on every connection. The undamped-loop test takes the 1-norm condition number, an
        order of magnitude faster than solve's for the thousands of frequencies of a time record."""
        frequency, _, _, internal, s, incoming = self._solved(frequency, condition_order=1, keep=True)
        return CircuitWaves(frequency, tuple(port for _, port in self.external), internal, s, incoming)

    def _solved(self, frequency, condition_order=None, keep=False) -> tuple:
        """(ascending frequency, normalization, references of the external ports or None, connected ports, S (f, e, e),
        incoming waves (f, i, e) at the connected ports with keep, else None)."""
        frequency = np.sort(_frequencies(frequency))
        if np.any(np.diff(frequency) <= 0.0):
            raise ValueError('solve frequencies must be distinct')
        offsets, total, normalization, references = self._layout()
        blocks = [(offsets[name], component.s(frequency)) for name, component in self.instances.items()]
        external = np.array([self._index(offsets, port) for _, port in self.external], dtype=np.intp)
        connected = tuple(port for pair in self.connections for port in pair)
        internal = np.array([self._index(offsets, port) for port in connected], dtype=np.intp)
        partner = internal[np.arange(internal.size) ^ 1]                     # G: pairs stand next to each other
        s = np.empty((frequency.size, external.size, external.size), dtype=np.complex128)
        incoming = np.empty((frequency.size, internal.size, external.size), dtype=np.complex128) if keep else None
        step = max(1, _CHUNK_BYTES // (16 * total * total))
        for start in range(0, frequency.size, step):
            part = slice(start, start + step)
            big = np.zeros((frequency[part].size, total, total), dtype=np.complex128)
            for offset, block in blocks:
                end = offset + block.shape[1]
                big[:, offset:end, offset:end] = block[part]
            outer = big[:, external]
            s[part] = outer[:, :, external]
            if internal.size == 0:
                continue
            returned = big[:, partner]                                       # G S
            system = np.eye(internal.size)[None] - returned[:, :, internal]
            condition = np.linalg.cond(system, condition_order)
            bad = ~(condition <= _CONDITION_LIMIT)
            if np.any(bad):
                raise ValueError(f'circuit {self.name!r}: undamped loop at {frequency[part][bad][0]:.12g} Hz (cond '
                                 f'{condition[bad][0]:.3g}): a lossless resonance with no coupling out; add loss or '
                                 'move the frequency')
            waves = np.linalg.solve(system, returned[:, :, external])
            s[part] += outer[:, :, internal] @ waves
            if keep:
                incoming[part] = waves
        return (frequency, normalization, None if references is None else references[external], connected, s, incoming)

    def solve_wavelengths(self, wavelength) -> SParameters:
        """solve at the vacuum wavelengths [m] (f = C0 / lambda; the result is ascending in frequency)."""
        from ..core.sparameters import frequency_of_wavelength
        return self.solve(frequency_of_wavelength(wavelength))

    def component(self, label=None) -> Component:
        """This circuit as a component (its external ports, in expose order), solved at each frequency it is asked
        for; later edits of the netlist change it too."""
        offsets, _, normalization, references = self._layout()
        dotted = [name for name, _ in self.external if '.' in name]
        if dotted:
            raise ValueError(f'circuit {self.name!r}: external names {", ".join(dotted)} hold a dot: expose them under '
                             'plain names to nest the circuit')
        external = [self._index(offsets, port) for _, port in self.external]

        def evaluate(frequency):   # solve sorts ascending: hand S back in the order asked
            order = np.argsort(frequency, kind='stable')
            s = np.empty((frequency.size, len(external), len(external)), dtype=np.complex128)
            s[order] = self.solve(frequency[order]).s
            return s

        bands = [component.band for component in self.instances.values() if component.band is not None]
        return Component(tuple(name for name, _ in self.external), evaluate, normalization,
                         None if references is None else tuple(references[external]),
                         tuple(self.instances[port[0]].modes[self.instances[port[0]].ports.index(port[1])]
                               for _, port in self.external), label or self.name,
                         band=None if not bands else (max(low for low, _ in bands), min(high for _, high in bands)))
