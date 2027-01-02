"""Photonic circuits from a script or a front end (open_sol.photonic_circuit): load_circuit / save_circuit,
check_circuit, run_circuit, run_circuit_variation (random chips, corners, grids and lists), tune_circuit_heaters,
save_circuit_result, photonic_component_catalogue. A circuit is a CircuitSpec, a dict of the file format or a file path.
The dataclasses of a circuit are importable from here for an editor (web.circuit_document)."""
from pathlib import Path

from ..io.results_io import write_json
from ..photonic_circuit import CircuitError, document, run, tuning, validation, variation
from ..photonic_circuit.components import catalogue, port_dict
from ..photonic_circuit.document import (CircuitSpec, ConnectionSpec, ExternalPortSpec,  # noqa: F401 (for editors: web)
                                         InstanceSpec)
from ..photonic_circuit.validation import issue_dict

RESULT_FILE = 'circuit_result.json'
VARIATION_FILE = 'circuit_variation.json'


def load_circuit(path):
    """photonic_circuit.CircuitSpec of a circuit file; ValueError for a file that is no circuit. One that cannot run
    loads: check_circuit says what is wrong with it."""
    return document.load_circuit(path)


def save_circuit(circuit, path):
    """Write a circuit (CircuitSpec or dict) as a circuit file; returns the Path."""
    return document.save_circuit(document.as_circuit(circuit), path)


def check_circuit(circuit, analysis=None, with_variation=False) -> dict:
    """Every problem of a circuit for an analysis ('spectrum' / 'link', default its own), without running it: {'ok',
    'analysis', 'issues': [{'level' (error | warning | info), 'path', 'place', 'message'}], 'ports': {instance:
    [port]}, 'parameters': {name: number}, 'temperature': of the components that follow it (TemperatureReport.to_dict)
    or None}. path names what to mark: photonic_circuit.validation; ports as in the catalogue, those of a component with
    an unknown port list missing. with_variation: judge also what run_circuit_variation needs; 'runs' then counts its
    runs, the nominal one included (None with an error)."""
    plan = None
    if with_variation:
        checked, plan = variation.check_variation(circuit, analysis)
        if plan is not None:
            plan.report_failures()                             # values out of range, known before the run
    else:
        checked = validation.check_circuit(document.as_circuit(circuit), analysis)
    return {'ok': not checked.errors, 'analysis': checked.analysis,
            'issues': [issue_dict(issue) for issue in checked.issues],
            'ports': {name: [port_dict(port) for port in ports.values()] for name, ports in checked.ports.items()},
            'parameters': checked.parameters, **({'runs': plan and plan.runs} if with_variation else {}),
            'temperature': None if checked.temperature is None else checked.temperature.to_dict()}


def run_circuit(circuit, analysis=None, light=None):
    """Run a circuit, blocking, on the CPU: photonic_circuit.SpectrumResult (.sparameters, .transmission(output,
    source), .lasers: estimated feedback of lasers that returning light acts on) or LinkResult (.receivers, .lasers,
    .leaving, .arriving; .lasers[name].reaction of such a laser: shift, power, settled or not). Both have .issues (the
    warnings), .temperature (None where the temperature does nothing), .arrays() and .to_dict(), plain values and real
    numpy arrays for a front end. light: {laser instance: envelope} for the link (photonic_circuit.link.run_link).
    CircuitError, a ValueError with .issues, when it cannot run."""
    return run(circuit, analysis, light)


def run_circuit_variation(circuit, analysis=None, samples=None, seed=None, progress=None):
    """Run a circuit as its 'variation' says, blocking, on the CPU: every combination of listed values (method 'grid'),
    one run per row of them ('list'), 'corners', or random chips: the spread of parameters, alike on a chip, correlated
    over distance and independent from part to part, to the spread and yield of the numbers measured.
    photonic_circuit.VariationResult: .report (statistics, yield, sensitivity, table; the form of a parameter study,
    model.surrogate_study.surrogate_from_report takes it), .envelope(output, source) (percentiles of a spectrum),
    .circuit(run) (the CircuitSpec of one run), .issues, .arrays(), .to_dict(). samples, seed: instead of the file's;
    progress(done, total) is called now and then. CircuitError when it cannot run."""
    circuit = document.as_circuit(circuit)
    if circuit.variation is not None:
        circuit.variation.samples = circuit.variation.samples if samples is None else samples
        circuit.variation.seed = circuit.variation.seed if seed is None else seed
    return variation.run_variation(circuit, analysis, progress)


def tune_circuit_heaters(circuit, targets):
    """Copy of a circuit whose heaters `targets` {component: target} have the powers that reach the targets at the
    circuit's chip temperature, with the heat between the parts included: phase [rad] added to the given values (0:
    restore them) for a phase shifter, waveguide or phase modulator, resonance wavelength [m] for a ring. Powers are >=
    0 and the lowest that do it up to whole turns. photonic_circuit.tuning."""
    return tuning.tune_heaters(circuit, targets)


def save_circuit_result(result, out_dir) -> list:
    """Write circuit_result.json (numbers; an array as its shape), circuit_result.npz (result.arrays()) and for a
    spectrum circuit.sNp (Touchstone; it can be an 's_parameter_file' of another circuit); of a variation
    circuit_variation.json and .npz. Returns the Paths."""
    import numpy as np
    from ..core.sparameters import write_sparameters
    from ..core.touchstone import touchstone_extension
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / (VARIATION_FILE if result.analysis == variation.VariationResult.analysis else RESULT_FILE)]
    paths.append(paths[0].with_suffix('.npz'))
    paths[0].unlink(missing_ok=True)                       # present only with the arrays it belongs to
    np.savez(paths[1], **result.arrays())
    if result.analysis == document.SPECTRUM:
        paths.append(folder / f'circuit{touchstone_extension(result.sparameters.n_ports)}')
        write_sparameters(paths[2], result.sparameters)
    write_json(paths[0], _without_arrays(result.to_dict()))
    return paths


def save_circuit_failure(error, analysis, out_dir, file=RESULT_FILE):
    """Write the result file of a CircuitError: {'analysis', 'failed': true, 'issues'}. Returns its dict."""
    if not isinstance(error, CircuitError):
        raise TypeError(f'expected a CircuitError, got {type(error).__name__}')
    record = {'analysis': analysis, 'failed': True, 'issues': [issue_dict(issue) for issue in error.issues]}
    write_json(Path(out_dir) / file, record)
    return record


def _without_arrays(value):
    """Arrays of up to 16 values stay, longer ones become {'shape': ...}."""
    if isinstance(value, dict):
        return {key: _without_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_arrays(item) for item in value]
    if hasattr(value, 'shape') and value.size > 16:
        return {'shape': list(value.shape)}
    return value


def photonic_component_catalogue() -> dict:
    """Every component type and analysis setting as plain data, enough to build a palette and its forms:
    {'groups', 'components', 'analyses', 'common_settings'} (photonic_circuit.components.catalogue)."""
    return catalogue()
