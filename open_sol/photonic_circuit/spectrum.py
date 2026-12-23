"""Spectrum of a photonic circuit: the S matrix between its ports by open_sol.circuit, every reflection included.

Ports, in this order: the external ports, then every laser and every receiver under its instance name, so that a file
made for the link needs no change. S[i, j] is the light that comes out of port i per wave into port j. At a laser or
receiver `out` is all light that arrives there and `in` is light it sends out, both on the circuit's side of its
reflecting face: with a reflectance above 0 the matrix may exceed 1, as light passes the port several times.
Modulators stay at their bias."""
from dataclasses import dataclass

import numpy as np

from ..circuit import Circuit, termination
from ..core.constants import C0
from ..core.sparameters import SParameters
from .document import SPECTRUM
from .parts import OUTSIDE
from .validation import CircuitError, evaluated, issue_dict


@dataclass(frozen=True, eq=False)
class SpectrumResult:
    """sparameters: ascending frequency, power-normalised (core.sparameters: write_sparameters makes a Touchstone file
    of it, a component of another circuit). temperature: temperature.TemperatureReport, None where it does nothing."""
    sparameters: SParameters
    issues: list
    temperature: object = None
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
        (TemperatureReport.to_dict) where there is one."""
        sp = self.sparameters
        return {'analysis': SPECTRUM, 'issues': [issue_dict(issue) for issue in self.issues], 'ports': list(sp.ports),
                'frequency': sp.frequency, 'wavelength': C0 / sp.frequency, 's_real': sp.s.real, 's_imag': sp.s.imag,
                **({} if self.temperature is None else {'temperature': self.temperature.to_dict()})}


def run_spectrum(checked) -> SpectrumResult:
    """Of a validation.CheckedCircuit without errors."""
    settings = checked.settings
    frequency = np.sort(C0 / np.linspace(settings['start'], settings['stop'], settings['points']))
    components = {name: part.component for name, part in checked.parts.items() if part.component is not None}
    circuit = Circuit(checked.circuit.title or 'circuit')
    for name, component in evaluated(checked, components, frequency).items():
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
    try:
        return SpectrumResult(circuit.solve(frequency), checked.issues, checked.temperature)
    except ValueError as error:                                              # a loop without loss
        checked.add('error', ('analysis',), str(error))
        raise CircuitError(checked.issues) from error
