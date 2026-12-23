"""Spectrum of a photonic circuit: the S matrix between its ports by open_sol.circuit, every reflection included.

Ports, in this order: the external ports, then every laser and every receiver under its instance name, so that a file
made for the link needs no change. S[i, j] is the light that comes out of port i per wave into port j. At a laser or
receiver `out` is all light that arrives there and `in` is light it sends out, both on the circuit's side of its
reflecting face: with a reflectance above 0 the matrix may exceed 1, as light passes the port several times.
Modulators stay at their bias.

A laser that returning light acts on stays a port here too. Beside the matrix the light it would get back at its own
frequency is judged: laser_dynamics.FeedbackEstimate."""
from dataclasses import dataclass, field

import numpy as np

from ..circuit import Circuit, termination
from ..core.constants import C0
from ..core.sparameters import SParameters
from .document import SPECTRUM
from .laser_dynamics import feedback_estimate
from .parts import OUTSIDE
from .validation import CircuitError, evaluated, issue_dict


@dataclass(frozen=True, eq=False)
class SpectrumResult:
    """sparameters: ascending frequency, power-normalised (core.sparameters: write_sparameters makes a Touchstone file
    of it, a component of another circuit). temperature: temperature.TemperatureReport, None where it does nothing.
    lasers {instance: laser_dynamics.FeedbackEstimate} of those that returning light acts on."""
    sparameters: SParameters
    issues: list
    temperature: object = None
    lasers: dict = field(default_factory=dict)
    analysis = SPECTRUM

    def transmission(self, output, source) -> np.ndarray:
        """Power fraction (f,) that comes out of port `output` per power into port `source`."""
        sp = self.sparameters
        return np.abs(sp.s[:, sp.port_index(output), sp.port_index(source)]) ** 2

    def arrays(self) -> dict:
        """{name: array} for a file."""
        sp = self.sparameters
        return {'frequency': sp.frequency, 'wavelength': C0 / sp.frequency, 's': sp.s}

    def to_dict(self) -> dict:
        """{'analysis', 'issues', 'ports': [name], 'frequency' (f,) [Hz], 'wavelength' (f,) [m], 's_real', 's_imag'
        (f, n, n), [:, i, j]: out of port i per wave into j}: numpy arrays and plain values; 'temperature'
        (TemperatureReport.to_dict) where there is one, 'laser_feedback': [{'name', and FeedbackEstimate.to_dict}] where
        a laser reacts."""
        sp = self.sparameters
        return {'analysis': SPECTRUM, 'issues': [issue_dict(issue) for issue in self.issues], 'ports': list(sp.ports),
                'frequency': sp.frequency, 'wavelength': C0 / sp.frequency, 's_real': sp.s.real, 's_imag': sp.s.imag,
                **({} if self.temperature is None else {'temperature': self.temperature.to_dict()}),
                **({} if not self.lasers else {'laser_feedback': [
                    {'name': name, **estimate.to_dict()} for name, estimate in self.lasers.items()]})}


def _at_bias(checked) -> dict:
    return {name: part.component for name, part in checked.parts.items() if part.component is not None}


def _circuit(checked, components) -> Circuit:
    """The circuit of `components` with the ports of the module header."""
    circuit = Circuit(checked.circuit.title or 'circuit')
    for name, component in components.items():
        circuit.add(name, component)
    for first, second in checked.connections:
        circuit.connect('.'.join(first), '.'.join(second))
    for index, port in enumerate(checked.loose):
        circuit.add(f'end {index}', termination())
        circuit.connect('.'.join(port), f'end {index}.in')
    for name, port in checked.external.items():
        circuit.expose('.'.join(port), name)
    for name in (*checked.of_kind('light'), *checked.of_kind('detector')):
        circuit.expose(f'{name}.{OUTSIDE}', name)
    return circuit


def run_spectrum(checked) -> SpectrumResult:
    """Of a validation.CheckedCircuit without errors."""
    settings = checked.settings
    frequency = np.sort(C0 / np.linspace(settings['start'], settings['stop'], settings['points']))
    circuit = _circuit(checked, evaluated(checked, _at_bias(checked), frequency))
    try:
        sparameters = circuit.solve(frequency)
    except ValueError as error:                                              # a loop without loss
        checked.add('error', ('analysis',), str(error))
        raise CircuitError(checked.issues) from error
    lasers = laser_estimates(checked)
    for name, estimate in lasers.items():
        if estimate.critical_level is not None and estimate.level > estimate.critical_level:
            checked.add('warning', ('instances', name),
                        f'light at {estimate.level:.1f} dB of its power comes back; above about '
                        f'{estimate.critical_level:.0f} dB this laser is expected to become unstable. The data link '
                        'follows it in time')
    return SpectrumResult(sparameters, checked.issues, checked.temperature, lasers)


def laser_estimates(checked) -> dict:
    """{laser: FeedbackEstimate} of the lasers that returning light acts on, all modulators at their bias, other lasers
    dark. One that cannot be made (data that do not reach the frequency of the laser) is a warning."""
    if not checked.reacting_lasers:
        return {}
    circuit, result = _circuit(checked, _at_bias(checked)), {}
    for name, light in checked.reacting_lasers.items():
        def reflection(frequency, name=name):
            sp = circuit.solve(frequency)
            port = sp.port_index(name)
            return sp.s[:, port, port]
        try:
            result[name] = feedback_estimate(light.dynamics, checked.frequency + light.frequency_offset, reflection)
        except ValueError as error:
            checked.add('warning', ('instances', name), f'no estimate of the feedback at this laser: {error}')
    return result
