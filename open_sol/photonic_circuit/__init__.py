"""Photonic circuits from a file: components, connections and analysis settings as one JSON document, checked as a whole
and run as a spectrum (S matrix over wavelength) or as a data link (bit patterns in time, light in both directions).

    from open_sol import api
    result = api.run_circuit('link.json')                    # the file's own analysis, or analysis='spectrum' / 'link'
    result.receivers['receiver'].estimate.ber
    api.check_circuit('link.json')                           # every problem, each with its place
    api.photonic_component_catalogue()                       # palette and forms as plain data
    api.run_circuit_variation('link.json').report['yield']   # random chips and corners, by the file's 'variation'
    result.temperature                                       # of every component: chip, heaters, light in rings
    api.tune_circuit_heaters('link.json', {'ring': 1.55e-6})     # heater powers that put it there

or in Python:
    circuit = CircuitSpec(instances=[InstanceSpec('laser', 'laser', {'power': 2e-3}), ...],
                          connections=[ConnectionSpec('laser.out', 'modulator.in'), ...])
    run(circuit, 'link')

Modules: document (file format), components (catalogue), parts (models), temperature (heat between the parts),
self_heating (rings warmed by the light they absorb),
laser_dynamics (a laser that returning light acts on, its stationary states), feedback (such lasers followed in time),
validation, spectrum, link; tuning (heater powers for given phases); variation (random chips and corners), batch (their
spectra at once), measures (the numbers read from them)."""
from .components import COMPONENT_TYPES, ComponentType, PortInfo, catalogue, port_dict
from .document import (AnalysisSpec, CircuitSpec, ConnectionSpec, ExternalPortSpec, InstanceSpec, MeasureSpec,
                       ThermalNetworkSpec, ThermalPinsSpec, ThermalResistanceSpec, VariationSpec, VariedValueSpec,
                       as_circuit, load_circuit, save_circuit)
from .link import LinkResult, run_link
from .spectrum import SpectrumResult, run_spectrum
from .temperature import TemperatureReport, substrate_resistance
from .tuning import tune_heaters
from .validation import CheckedCircuit, CircuitError, check_circuit, issue_dict
from .variation import VariationResult, check_variation, run_variation

__all__ = ['AnalysisSpec', 'COMPONENT_TYPES', 'CheckedCircuit', 'CircuitError', 'CircuitSpec', 'ComponentType',
           'ConnectionSpec', 'ExternalPortSpec', 'InstanceSpec', 'LinkResult', 'MeasureSpec', 'PortInfo',
           'SpectrumResult', 'TemperatureReport', 'ThermalNetworkSpec', 'ThermalPinsSpec', 'ThermalResistanceSpec',
           'VariationResult', 'VariationSpec', 'VariedValueSpec', 'as_circuit', 'catalogue', 'check_circuit',
           'check_variation', 'issue_dict', 'load_circuit', 'port_dict', 'run', 'run_link', 'run_spectrum',
           'run_variation', 'save_circuit', 'substrate_resistance', 'tune_heaters']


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
