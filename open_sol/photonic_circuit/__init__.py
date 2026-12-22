"""Photonic circuits from a file: components, connections and analysis settings as one JSON document, checked as a whole
and run as a spectrum (S matrix over wavelength) or as a data link (bit patterns in time, light in both directions).

    from open_sol import api
    result = api.run_circuit('link.json')                    # the file's own analysis, or analysis='spectrum' / 'link'
    result.receivers['receiver'].estimate.ber
    api.check_circuit('link.json')                           # every problem, each with its place
    api.photonic_component_catalogue()                       # palette and forms as plain data

or in Python:
    circuit = CircuitSpec(instances=[InstanceSpec('laser', 'laser', {'power': 2e-3}), ...],
                          connections=[ConnectionSpec('laser.out', 'modulator.in'), ...])
    run(circuit, 'link')

Modules: document (file format), components (catalogue), parts (models), validation, spectrum, link."""
from .components import COMPONENT_TYPES, ComponentType, PortInfo, catalogue, port_dict
from .document import (AnalysisSpec, CircuitSpec, ConnectionSpec, ExternalPortSpec, InstanceSpec, as_circuit,
                       load_circuit, save_circuit)
from .link import LinkResult, run_link
from .spectrum import SpectrumResult, run_spectrum
from .validation import CheckedCircuit, CircuitError, check_circuit, issue_dict

__all__ = ['AnalysisSpec', 'COMPONENT_TYPES', 'CheckedCircuit', 'CircuitError', 'CircuitSpec', 'ComponentType',
           'ConnectionSpec', 'ExternalPortSpec', 'InstanceSpec', 'LinkResult', 'PortInfo', 'SpectrumResult',
           'as_circuit', 'catalogue', 'check_circuit', 'issue_dict', 'load_circuit', 'port_dict', 'run', 'run_link',
           'run_spectrum', 'save_circuit']


def run(circuit, analysis=None, light=None):
    """SpectrumResult or LinkResult of a circuit (CircuitSpec, dict of the file format or file path); analysis: other
    than the circuit's own choice; light: link.run_link. CircuitError (.issues: all problems) if it cannot run."""
    checked = check_circuit(as_circuit(circuit), analysis)
    checked.raise_errors()
    if checked.analysis == 'spectrum':
        if light:
            raise ValueError('light: only the link takes the envelope of a laser')
        return run_spectrum(checked)
    return run_link(checked, light)
