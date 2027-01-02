"""Self-test checks of the photonic circuits (CPU, no model run): file round trip and list of problems, spectra against
closed forms, light in both directions against the Airy formula and a sum over round trips, and a circuit without
reflections against the one-way chain of open_sol.photonic_link. The SelfTestCases that run them live in
model.selftests_analytic, which passes its SubChecks."""
import math
import tempfile
from pathlib import Path

import numpy as np

from ..core.constants import C0

# Tolerances and why (reasoned, not calibrated):
_EXACT = 1e-8            # solver residual 1e-10, times the few round trips light is stored for
_FILE = 1e-6             # 13 digits in the file, a spline through a constant once the delay is taken out
_CARRIER = C0 / 1.55e-6
_RATE, _SAMPLES, _SYMBOLS = 25e9, 16, 127
_STEP = 1.0 / (_RATE * _SAMPLES)


def _close(checks, name, value, expected, tolerance):
    """max |value - expected| / max |expected| within the tolerance."""
    value, expected = np.asarray(value), np.asarray(expected)
    checks.add_error(name, np.max(np.abs(value - expected)) / np.max(np.abs(expected)), tolerance)


def _circuit(instances, connections, external=(), analysis='link', **settings):
    """CircuitSpec of {name: (type, parameters)}, 'a.b c.d' texts and {external name: port}."""
    from .document import AnalysisSpec, CircuitSpec, ConnectionSpec, ExternalPortSpec, InstanceSpec
    return CircuitSpec(
        instances=[InstanceSpec(name, kind, dict(values)) for name, (kind, values) in instances.items()],
        connections=[ConnectionSpec(*text.split()) for text in connections],
        external_ports=[ExternalPortSpec(name, port) for name, port in dict(external).items()],
        analysis=AnalysisSpec(analysis, **{analysis: settings}))


def _drive():
    """Voltages of the pattern {'low': -1, 'high': 1, 'rise': 0.3} of 127 symbols."""
    from ..photonic_link import drive_waveform, prbs, symbols_from_bits
    symbols = symbols_from_bits(prbs(7))
    return symbols, drive_waveform(symbols, (-1.0, 1.0), _SAMPLES, 0.3)


_PATTERN = ('pattern', {'low': -1.0, 'high': 1.0, 'rise': 0.3})


# ---- file and validation ----
def check_circuit_file(checks):
    """Save, load, rename, expressions, relative S-parameter files, refused files, and every problem with its place."""
    from ..circuit import waveguide
    from ..core.sparameters import SParameters, write_sparameters
    from ..io.results_io import json_safe
    from ..model.spec import ParameterSpec
    from . import run
    from .components import catalogue
    from .document import CircuitSpec, load_circuit, save_circuit
    from .validation import check_circuit

    circuit = _circuit({'laser': ('laser', {}), 'pattern': _PATTERN, 'modulator': ('mach_zehnder_modulator', {}),
                        'guide': ('waveguide', {'length': '2*L', 'group_index': 4.2}), 'part': ('s_parameter_file', {
                            'file': 'part.s2p'}), 'receiver': ('receiver', {'pattern': 'pattern'})},
                       ['laser.out modulator.in', 'pattern.out modulator.drive', 'modulator.out guide.in',
                        'guide.out part.in', 'part.out receiver.in'], noise_repeats=2)
    circuit.parameters = [ParameterSpec('L', '0.5e-3', 'half length')]
    frequency = _CARRIER + np.linspace(-400e9, 400e9, 81)
    table = waveguide(1e-3, 2.35, 1.55e-6, 4.2)
    with tempfile.TemporaryDirectory() as folder:
        write_sparameters(Path(folder, 'part.s2p'), SParameters(frequency, table.s(frequency), table.ports))
        path = save_circuit(circuit, Path(folder, 'link.json'))
        loaded = load_circuit(path)
        checks.add('round_trip', loaded.to_dict() == circuit.to_dict())
        checks.add('no_problem', not check_circuit(loaded).issues,
                   value=[issue.message for issue in check_circuit(loaded).issues])
        result = run(path)
        json_safe(result.to_dict())
        # the file part is a second guide of 1 mm: the same light as one guide of 2 mm at the same phase
        direct = loaded.copy()
        direct.remove_instance('part')
        direct.instance('guide').parameters['length'] = '4*L'
        direct.connections.append(type(direct.connections[0])('guide.out', 'receiver.in'))
        _close(checks, 'file_as_guide', result.arriving['receiver.in'],
               run(direct).arriving['receiver.in'] * 10.0 ** (200.0 * 1e-3 / 20.0), _FILE)
        renamed = loaded.copy()
        renamed.rename_instance('pattern', 'bits')
        checks.add('rename', renamed.instance('receiver').parameters['pattern'] == 'bits'
                   and renamed.connections[1].first == 'bits.out' and not check_circuit(renamed).issues)
        Path(folder, 'part.s2p').unlink()
        checks.add('missing_file', [issue.path for issue in check_circuit(loaded).errors]
                   == [('instances', 'part', 'file')])

    json_safe(catalogue())
    plain = circuit.to_dict()
    for name, change in (('other_format', {'format': 'x'}), ('newer_version', {'version': 99}),
                         ('unknown_key', {'colour': 1}), ('wrong_type', {'instances': {}})):
        checks.add_raises(f'refused_{name}', lambda change=change: CircuitSpec.from_dict({**plain, **change}))

    broken = _circuit({'laser': ('laser', {'power': -1.0}), 'other': ('lazer', {}),
                       'guide': ('waveguide', {'width': 1}), 'pattern': _PATTERN, 'end': ('termination', {})},
                      ['laser.out guide.in', 'laser.out end.in', 'pattern.out guide.out', 'guide.side end.in'],
                      {'left': 'nobody.in'}, symbol_rate='rate')
    broken.parameters = [ParameterSpec('a', 'b'), ParameterSpec('b', 'a')]
    found = {issue.path for issue in check_circuit(broken).errors}
    expected = {('instances', 'laser', 'power'), ('instances', 'other'), ('instances', 'guide', 'width'),
                ('connections', 1), ('connections', 2), ('connections', 3), ('external_ports', 'left'),
                ('analysis', 'link', 'symbol_rate'), ('parameters', 'a'), ('parameters', 'b')}
    checks.add('all_problems', found == expected, value=sorted(map(str, found ^ expected)))


# ---- spectrum ----
def check_circuit_spectrum(checks):
    """Fabry-Perot and ring of a circuit against their closed forms; lasers and receivers as ports."""
    from . import run
    length, index, group, loss = 200e-6, 2.35, 4.2, 200.0
    cavity = _circuit({'first': ('reflector', {'reflectance': 0.3}), 'guide': ('waveguide', {'length': length}),
                       'second': ('reflector', {'reflectance': 0.6})},
                      ['first.out guide.in', 'guide.out second.in'], {'left': 'first.in', 'right': 'second.out'},
                      'spectrum', points=301)
    sp = run(cavity).sparameters
    beta = 2.0 * math.pi * (index / 1.55e-6 + group * (sp.frequency - _CARRIER) / C0)
    once = 10.0 ** (-loss * length / 20.0) * np.exp(-1j * beta * length)
    r, s = math.sqrt(0.3), math.sqrt(0.6)
    passed = -math.sqrt(0.7 * 0.4) * once / (1.0 - r * s * once ** 2)                          # (-j)^2 t1 t2
    _close(checks, 'fabry_perot_transmission', sp.s[:, 1, 0], passed, _EXACT)
    _close(checks, 'fabry_perot_reflection', sp.s[:, 0, 0], r - 0.7 * s * once ** 2 / (1.0 - r * s * once ** 2), _EXACT)

    ring = _circuit({'laser': ('laser', {}), 'ring': ('ring_filter', {'coupling': 0.05}), 'receiver': ('receiver', {})},
                    ['laser.out ring.in', 'ring.out receiver.in'], (), 'spectrum', start=1.549e-6, stop=1.551e-6,
                    points=201)
    result = run(ring)
    frequency = result.sparameters.frequency
    round_trip = 10.0 ** (-loss * 1e-4 / 20.0) * np.exp(-2j * math.pi * group * (frequency - _CARRIER) / C0 * 1e-4)
    t = math.sqrt(0.95)
    _close(checks, 'ring', result.transmission('receiver', 'laser'),
           np.abs((t - round_trip) / (1.0 - t * round_trip)) ** 2, _EXACT)


# ---- both directions ----
def check_circuit_reflections(checks):
    """Constant light between two reflectors (Airy), a phase and a ring modulator between two reflectors against the sum
    over round trips, and light returned through an isolator."""
    from ..photonic_link import ring_modulator
    from . import run
    first, second, loss = 0.3, 0.5, 200.0
    r, s = math.sqrt(first), math.sqrt(second)
    enter, leave = -1j * math.sqrt(1.0 - first), -1j * math.sqrt(1.0 - second)
    delay = 20                                                                                  # samples
    length = delay * _STEP * C0 / 4.2
    once = 10.0 ** (-loss * length / 20.0) * np.exp(-2j * math.pi * 2.35 * length / 1.55e-6)
    parts = {'laser': ('laser', {'power': 1e-3}), 'first': ('reflector', {'reflectance': first}),
             'guide': ('waveguide', {'length': length}), 'second': ('reflector', {'reflectance': second})}
    wires = ['laser.out first.in', 'guide.out second.in']
    out = {'out': 'second.out'}
    light = math.sqrt(1e-3)

    steady = run(_circuit(parts, wires + ['first.out guide.in'], out))
    around = 1.0 - r * s * once ** 2
    _close(checks, 'airy_transmission', steady.leaving['second.out'], light * enter * leave * once / around, _EXACT)
    _close(checks, 'airy_reflection', steady.arriving['laser.out'],
           light * (r + enter ** 2 * s * once ** 2 / around), _EXACT)

    symbols, voltage = _drive()
    driven = run(_circuit({**parts, 'pattern': _PATTERN, 'modulator': ('phase_modulator', {'v_pi': 4.0})},
                          wires + ['first.out modulator.in', 'modulator.out guide.in', 'pattern.out modulator.drive'],
                          out))
    factor = np.exp(-0.25j * math.pi * voltage)
    entering = np.zeros(voltage.size, dtype=np.complex128)
    for _ in range(40):                                                                         # (r s)^40 = 3e-17
        entering = enter * light + r * s * once ** 2 * factor * np.roll(factor * entering, 2 * delay)
    _close(checks, 'modulated_transmission', driven.leaving['second.out'],
           leave * once * np.roll(factor * entering, delay), _EXACT)
    _close(checks, 'modulated_reflection', driven.arriving['laser.out'],
           r * light + enter * (entering - enter * light) / r, _EXACT)
    checks.add_bound('steps', driven.iterations, 60)

    ring = ring_modulator(C0 / 1.5501e-6, (0.0, 5e9), 3.14e-5, 4.2, 0.02, 3000.0)
    both = run(_circuit({**parts, 'pattern': _PATTERN, 'modulator': ('ring_modulator', {
        'resonance_wavelength': 1.5501e-6})}, ['laser.out first.in', 'first.out modulator.in',
                                               'modulator.out second.in', 'pattern.out modulator.drive',
                                               'guide.in guide.out'], out))
    entering = np.zeros(voltage.size, dtype=np.complex128)
    for _ in range(40):
        behind = ring.modulate(entering, voltage, _STEP, _CARRIER)
        entering = enter * light + r * ring.modulate(s * behind, voltage, _STEP, _CARRIER)
    _close(checks, 'ring_between_reflectors', both.leaving['second.out'], leave * behind, _EXACT)

    isolated = run(_circuit({'laser': ('laser', {}), 'isolator': ('isolator', {'loss_db': 0.5, 'isolation': 30.0}),
                             'mirror': ('termination', {'reflectance': 1.0})},
                            ['laser.out isolator.in', 'isolator.out mirror.in']))
    checks.add_relative('returned_light', isolated.lasers['laser'].feedback, -30.5, _EXACT)
    checks.add('returned_light_reported', any(issue.path == ('instances', 'laser') and issue.level == 'warning'
                                              for issue in isolated.issues))


# ---- one way ----
def check_circuit_one_way(checks):
    """A link without reflections equals the chain of photonic_link: Mach-Zehnder, fibre and receiver, and a ring
    modulator with drop port from either side."""
    from .. import photonic_link as chain
    from . import run
    symbols, voltage = _drive()
    light = np.full(voltage.size, math.sqrt(1e-3), dtype=np.complex128)
    length, delay = 2e3, 100
    result = run(_circuit(
        {'laser': ('laser', {'power': 1e-3, 'intensity_noise': -145.0}), 'pattern': _PATTERN,
         'modulator': ('mach_zehnder_modulator', {'v_pi': 4.0, 'bandwidth': 30e9, 'loss_db': 3.0}),
         'fibre': ('fibre', {'length': length, 'group_index': delay * _STEP * C0 / length}),
         'receiver': ('receiver', {'responsivity': 0.8, 'noise_current': 15e-12})},
        ['laser.out modulator.in', 'pattern.out modulator.drive', 'modulator.out fibre.in', 'fibre.out receiver.in'],
        noise_repeats=5))
    arm = chain.PhaseSection((0.0, math.pi / 4.0), response=chain.first_order(30e9))
    interferometer = chain.MachZehnder(arm, arm, -0.5 * math.pi, loss_db=3.0)
    sent = interferometer.modulate(light, 0.5 * voltage, -0.5 * voltage, _STEP)
    received = np.roll(chain.fibre(sent, _STEP, _CARRIER, length, 2e-4, 17e-6, 60.0), delay)
    detected = chain.Receiver(0.8, chain.bessel_thomson(0.75 * _RATE), noise_current=15e-12).detect(
        received, _STEP, 10.0 ** -14.5)
    estimate = chain.estimate_ber(detected.signal, detected.noise, symbols, _SAMPLES)
    report = result.receivers['receiver']
    _close(checks, 'light', result.arriving['receiver.in'], received, _EXACT)
    _close(checks, 'signal', report.signal, detected.signal, _EXACT)
    _close(checks, 'noise', report.noise, detected.noise, _EXACT)
    checks.add_relative('error_rate', report.estimate.log10_ber, estimate.log10_ber, 1e-6)
    checks.add('counted_bits', report.count.bits == 5 * _SYMBOLS and int(report.eye.histogram.sum()) > 0)
    checks.add('one_step', result.iterations == 1, value=result.iterations)

    values = {'resonance_wavelength': 1.5501e-6, 'coupling': 0.05, 'drop_coupling': 0.04, 'bandwidth': 40e9}
    ring = chain.ring_modulator(C0 / 1.5501e-6, (0.0, 5e9), 3.14e-5, 4.2, 0.05, 3000.0, 0.04, chain.first_order(40e9))
    through, drop = ring.outputs(light, voltage, _STEP, _CARRIER)
    for entry, opposite, other, dark in (('in', 'through', 'drop', 'add'), ('through', 'in', 'add', 'drop')):
        turned = run(_circuit(
            {'laser': ('laser', {'power': 1e-3}), 'pattern': _PATTERN, 'ring': ('ring_modulator_add_drop', values)},
            [f'laser.out ring.{entry}', 'pattern.out ring.drive'],
            {'opposite': f'ring.{opposite}', 'other': f'ring.{other}', 'dark': f'ring.{dark}'}))
        _close(checks, f'ring_through_from_{entry}', turned.leaving[f'ring.{opposite}'], through, _EXACT)
        _close(checks, f'ring_drop_from_{entry}', turned.leaving[f'ring.{other}'], drop, _EXACT)
        checks.add(f'ring_dark_from_{entry}', not np.any(turned.leaving[f'ring.{dark}']))


# ---- rings on either side of their resonance ----
def check_circuit_ring_eye(checks):
    """A ring turns the eye over with the side of its resonance the light lies on; a receiver that expects one sign
    reads the other one wrong; a filtered drive that leaves the table of a modulator is found by the check."""
    from . import run
    from .measures import link_measure
    from .validation import check_circuit

    def link(side, **receiver):
        return _circuit({'laser': ('laser', {}), 'pattern': ('pattern', {'low': 0.0, 'high': 2.0}),
                         'ring': ('ring_modulator', {'resonance_wavelength': C0 / (_CARRIER + side * 10e9)}),
                         'receiver': ('receiver', {'noise_current': 300e-12, **receiver})},
                        ['laser.out ring.in', 'ring.out receiver.in', 'pattern.out ring.drive'], noise_repeats=0)

    rates = {}
    for side, upright in ((1.0, 'normal'), (-1.0, 'inverted')):              # a higher voltage raises the resonance
        either = run(link(side))
        rates[upright] = either.receivers['receiver'].estimate
        checks.add(f'sign_{upright}', link_measure(either, 'eye_inverted', 'receiver') == float(upright == 'inverted'))
        checks.add(f'no_sign_{upright}', link_measure(either, 'eye_amplitude', 'receiver') > 0.0
                   and link_measure(either, 'eye_extinction', 'receiver') > 0.0)
        for polarity in ('normal', 'inverted'):
            estimate = run(link(side, polarity=polarity)).receivers['receiver'].estimate
            expected = rates[upright].ber if polarity == upright else 1.0 - rates[upright].ber
            checks.add_error(f'{polarity}_of_{upright}', abs(estimate.ber - expected), 1e-12)
            checks.add(f'mirrored_{polarity}_of_{upright}', estimate.levels.mirrored == (polarity != upright))

    table = [[0.0, 0.0, 3000.0], [3.0, 1e-4, 2500.0], [6.0, 2e-4, 2000.0]]
    circuit = link(1.0)
    circuit.instance('pattern').parameters['high'] = 4.0
    ring = circuit.instance('ring').parameters
    ring.update(law='table', table=table, bandwidth=30e9)
    checks.add('undershoot', [issue.path for issue in check_circuit(circuit).errors]
               == [('instances', 'ring', 'table')])
    ring['bias'] = 0.1
    checks.add('with_bias', not check_circuit(circuit).errors)
