"""Self-test checks of the temperatures of photonic circuits (CPU, no model run): shifts of components and an
interferometer with a heater against closed forms, heat through the substrate against its two series and an image sum,
heater powers that restore a circuit, varied temperatures against single runs, files and refusals. The SelfTestCases
that run them live in model.selftests_analytic."""
import itertools
import json
import math

import numpy as np

from ..core.constants import C0
from .selftests import _circuit, _close
from .selftests_variation import _parameter, _vary

# Tolerances and why (reasoned, not calibrated):
_EXACT = 1e-8            # closed forms with up to 1e4 rad of phase in double precision
_SERIES = 1e-7           # image sum of 20000 terms with half the last one: about distance / (thickness terms^2)
_RESTORED = 1e-6         # powers to 1e-9 of a turn, times the steepness of the resonance
_ROUND_OFF = 1e-8        # dB: as selftests_variation
_SLOPE = 1.8e-4          # 1/K, index change
_WAVELENGTH = 1.55e-6


def _settings(circuit, **common):
    circuit.analysis.common.update(common)
    return circuit


def _pairs(circuit, *entries):
    from .document import ThermalResistanceSpec
    circuit.thermal_resistances = [ThermalResistanceSpec(*entry) for entry in entries]
    return circuit


def _heated(power, resistance=2000.0, **more):
    return {'heat_power': power, 'thermal_resistance': resistance, **more}


def _interferometer(first, second, **settings):
    """Two arms of 200 um, equal but for their heaters: T = cos^2 of half the difference of their phases."""
    arm = {'length': 200e-6, 'index_per_kelvin': _SLOPE, 'loss_db_per_m': 0.0}
    return _circuit({'split': ('splitter', {}), 'arm_1': ('waveguide', {**arm, **first}),
                     'arm_2': ('waveguide', {**arm, **second}), 'join': ('splitter', {})},
                    ['split.out1 arm_1.in', 'split.out2 arm_2.in', 'arm_1.out join.out1', 'arm_2.out join.out2'],
                    {'left': 'split.in', 'right': 'join.in'}, 'spectrum', points=11, **settings)


def _paths(circuit):
    from .validation import check_circuit
    return {issue.path for issue in check_circuit(circuit).errors}


# ---- what the temperature changes ----
def check_circuit_temperature_shift(checks):
    """Ring, guide, phase modulator, laser and receiver at another temperature; a heater in one arm of an interferometer
    with heat into the other."""
    from . import run
    from .validation import check_circuit
    rise, group, length = 20.0, 4.2, 1e-4
    values = {'coupling': 0.05, 'length': length, 'group_index': group, 'index_per_kelvin': _SLOPE}
    ring = _settings(_circuit({'ring': ('ring_filter', values)}, [], {'in': 'ring.in', 'out': 'ring.out'}, 'spectrum',
                              start=1.549e-6, stop=1.553e-6, points=401), chip_temperature=300.0 + rise)
    result = run(ring)
    frequency = result.sparameters.frequency
    resonance = C0 / _WAVELENGTH * (1.0 - _SLOPE * rise / group)
    round_trip = 10.0 ** (-200.0 * length / 20.0) * np.exp(
        -2j * math.pi * group * length / C0 * (frequency - resonance))
    t = math.sqrt(0.95)
    _close(checks, 'ring', result.sparameters.s[:, 1, 0], (t - round_trip) / (1.0 - t * round_trip), _EXACT)
    part = result.temperature.parts['ring']
    given, used = part.values['resonance_wavelength']
    checks.add_relative('ring_shift', used - given, given * _SLOPE * rise / group, 1e-3)        # the next order: 9e-4
    checks.add_relative('ring_phase', part.phase, 2.0 * math.pi * length * _SLOPE * rise / _WAVELENGTH, 1e-12)

    # heater of 10 mW in one arm, 2000 K/W itself, 300 K/W to the other: 17 K between them, whatever the chip has
    power, itself, between = 10e-3, 2000.0, 300.0
    circuit = _settings(_pairs(_interferometer(_heated(power, itself), {}), ('arm_1', 'arm_2', between)),
                        chip_temperature=310.0)
    result = run(circuit)
    difference = 2.0 * math.pi * 200e-6 * _SLOPE * (itself - between) * power / _WAVELENGTH
    _close(checks, 'interferometer', result.transmission('right', 'left'),
           np.full(11, math.cos(0.5 * difference) ** 2), _EXACT)
    parts = result.temperature.parts
    checks.add_error('temperatures', max(abs(parts['arm_1'].temperature - 330.0),
                                         abs(parts['arm_2'].temperature - 313.0)), 1e-9)
    checks.add_relative('two_pi_power', parts['arm_1'].two_pi_power, _WAVELENGTH / (200e-6 * _SLOPE * itself), 1e-12)
    checks.add_relative('total_heat', result.temperature.heat, power, 1e-12)

    link = _settings(_circuit(
        {'laser': ('laser', {'power': 1e-3, 'wavelength_per_kelvin': 1e-10, 'power_per_kelvin': -0.01,
                             **_heated(0.05, 40.0)}),
         'modulator': ('phase_modulator', {'phase': 0.3, 'phase_per_kelvin': 0.05}),
         'receiver': ('receiver', {'responsivity': 0.8, 'responsivity_per_kelvin': 2e-3})},
        ['laser.out modulator.in', 'modulator.out receiver.in'], noise_repeats=0),
        chip_temperature=304.0)
    result = run(link)                                                       # laser 306 K, the others 304 K
    laser = result.lasers['laser']
    line = 25e9 / 127
    checks.add_error('laser_line', abs(laser.frequency_offset - (C0 / (_WAVELENGTH + 6e-10) - C0 / _WAVELENGTH)) / line,
                     0.5 + 1e-6)
    checks.add_relative('laser_power', laser.emitted_power, 0.94e-3, _EXACT)
    checked = check_circuit(link)
    checks.add_relative('receiver', checked.parts['receiver'].detector.responsivity, 0.8 * 1.008, 1e-12)
    checks.add_relative('modulator', -np.angle(checked.parts['modulator'].component.s(np.array([2e14]))[0, 1, 0]), 0.5,
                        1e-12)


# ---- heat between parts ----
def check_circuit_temperature_network(checks):
    """The substrate against a half space, both series and the sum of images; three parts by hand; reciprocity; what no
    body can have and what is missing, each at its place."""
    from . import run
    from .temperature import substrate_resistance
    from .validation import check_circuit
    k, thickness = 130.0, 725e-6
    distance = np.array([1e-5, 1e-4, 3e-4, 1e-3])
    _close(checks, 'half_space', substrate_resistance(distance, k) * 2.0 * math.pi * k * distance, np.ones(4), 1e-14)
    order = np.arange(1, 20001)
    signs = np.where(order % 2 == 0, 2.0, -2.0)
    signs[-1] *= 0.5
    images = 1.0 / distance + (signs / np.sqrt(distance[:, None] ** 2 + (2.0 * order * thickness) ** 2)).sum(axis=1)
    _close(checks, 'images', substrate_resistance(distance, k, thickness) / (images / (2.0 * math.pi * k)), np.ones(4),
           _SERIES)
    joint = substrate_resistance(0.5 * thickness * np.array([1.0 - 1e-10, 1.0 + 1e-10]), k, thickness)
    checks.add_relative('series_meet', joint[0], joint[1], 1e-9)

    places = {'a': [0.0, 0.0], 'b': [30e-6, 40e-6], 'c': [0.0, '2*d']}
    part = ('phase_shifter', {'phase_per_kelvin': 0.1})
    three = _circuit({'a': ('phase_shifter', {**part[1], **_heated(0.02)}), 'b': ('phase_shifter', {
        **part[1], **_heated(0.01, 1500.0)}), 'c': part}, ['a.out b.in', 'b.out c.in'], {'in': 'a.in', 'out': 'c.out'},
        'spectrum', points=3)
    _parameter(three, 'd', 50e-6)
    for name, place in places.items():
        three.instance(name).chip_position = place
    _settings(three, thermal_crosstalk='substrate')
    result = run(three)

    def law(d):
        return float(substrate_resistance(d, k, thickness))
    expected = {'a': 300.0 + 2000.0 * 0.02 + law(50e-6) * 0.01, 'b': 300.0 + 1500.0 * 0.01 + law(50e-6) * 0.02,
                'c': 300.0 + law(1e-4) * 0.02 + law(math.hypot(30e-6, 60e-6)) * 0.01}
    found = {name: part.temperature for name, part in result.temperature.parts.items()}
    checks.add_error('three_parts', max(abs(found[name] - value) for name, value in expected.items()), 1e-9)
    matrix = np.nan_to_num(result.temperature.resistances)
    checks.add('reciprocal', np.array_equal(matrix, matrix.T))
    phase = 0.1 * (sum(expected.values()) - 900.0)
    _close(checks, 'three_phases', result.sparameters.s[:, 1, 0], np.full(3, np.exp(-1j * phase)), _EXACT)
    given = run(_pairs(three.copy(), ('a', 'b', 90.0), ('b', 'a', 110.0)))
    checks.add_relative('mean_of_both_orders', given.temperature.parts['b'].temperature, 300.0 + 15.0 + 100.0 * 0.02,
                        1e-12)
    checks.add('one_sided_reported', any(issue.level == 'warning' and 'reciprocal' in issue.message
                                         for issue in given.issues))

    def changed(name, pairs=(), place=None, settings=(), **values):
        circuit = _pairs(three.copy(), *pairs)
        circuit.instance(name).parameters.update(values)
        circuit.instance(name).chip_position = place or circuit.instance(name).chip_position
        return _settings(circuit, **dict(settings))
    no_place = three.copy()
    no_place.instance('c').chip_position = None
    for name, circuit, path in (
            ('no_resistance', changed('a', thermal_resistance=None), ('a', 'thermal_resistance')),
            ('no_place', no_place, ('c', 'chip_position')),
            ('same_place', changed('b', place=[0.0, 0.0]), ('b', 'chip_position')),
            ('warmer_than_the_source', changed('a', [('a', 'c', 2500.0)]), ('a', 'thermal_resistance')),
            ('given_twice', changed('a', [('a', 'b', 1.0), ('a', 'b', 1.0)]), ('a',)),
            ('unknown_part', changed('a', [('a', 'x', 1.0)]), ('a',)),
            ('negative', changed('a', [('a', 'b', -1.0)]), ('a',))):
        paths = _paths(circuit)
        checks.add(f'refused_{name}', paths == {('instances', *path)}, value=sorted(map(str, paths)))
    # each pair is possible, all three together are not: lowest eigenvalue 1000 - 900 sqrt(2) K/W
    impossible = changed('c', [('a', 'b', 900.0), ('b', 'c', 900.0), ('a', 'c', 0.0)], **_heated(0.01, 1000.0))
    for name in ('a', 'b'):
        impossible.instance(name).parameters['thermal_resistance'] = 1000.0
    checks.add('refused_matrix', _paths(impossible) == {('instances', 'a', 'thermal_resistance')})
    checks.add('override', not _paths(_settings(impossible, model_check='warning')))
    checks.add('nothing_responds', any(issue.level == 'warning' for issue in check_circuit(_settings(
        _circuit({'loss': ('attenuator', {})}, [], {'in': 'loss.in', 'out': 'loss.out'}, 'spectrum'),
        chip_temperature=310.0)).issues))
    far = _circuit({'guide': ('waveguide', {'index_per_kelvin': -0.05})}, [], {'in': 'guide.in', 'out': 'guide.out'},
                   'spectrum')
    checks.add('refused_out_of_range', _paths(_settings(far, chip_temperature=350.0))
               == {('instances', 'guide', 'effective_index')})


# ---- heater powers ----
def check_circuit_temperature_tuning(checks):
    """Powers that restore a ring and two phases on a warmer chip with a heater nobody tunes, against the lowest total
    power of all whole turns; the spectrum is the one at the reference temperature."""
    from . import run, tune_heaters
    phase = {'phase_per_kelvin': 0.12}
    parts = {'split': ('splitter', {}), 'one': ('phase_shifter', {'phase': 0.7, **phase, 'thermal_resistance': 1800.0}),
             'two': ('phase_shifter', {'phase': 0.1, **phase, 'thermal_resistance': 1500.0}), 'join': ('splitter', {}),
             'ring': ('ring_filter', {'resonance_wavelength': 1.5502e-6, 'length': 2e-4, 'index_per_kelvin': _SLOPE,
                                      'thermal_resistance': 900.0}),
             'other': ('waveguide', {'length': 0.0, **_heated(0.03, 700.0)})}
    wires = ['split.out1 one.in', 'split.out2 two.in', 'one.out join.out1', 'two.out join.out2', 'join.in ring.in',
             'ring.out other.in']
    circuit = _circuit(parts, wires, {'left': 'split.in', 'right': 'other.out'}, 'spectrum', start=1.549e-6,
                       stop=1.551e-6, points=201)
    cold = circuit.copy()
    cold.instance('other').parameters['heat_power'] = 0.0
    pairs = {('one', 'two'): 400.0, ('one', 'ring'): 150.0, ('two', 'ring'): 200.0, ('one', 'other'): 60.0,
             ('two', 'other'): 80.0, ('ring', 'other'): 120.0}
    _settings(_pairs(circuit, *((*pair, value) for pair, value in pairs.items())), chip_temperature=307.0)
    tuned = tune_heaters(circuit, {'one': 0.0, 'two': 0.0, 'ring': 1.5502e-6})
    names = ('one', 'two', 'ring')
    powers = np.array([tuned.instance(name).parameters['heat_power'] for name in names])
    checks.add('no_negative_power', bool(np.all(powers >= 0.0)), value=powers.tolist())
    checks.add('others_kept', tuned.instance('other').parameters['heat_power'] == 0.03
               and 'heat_power' not in circuit.instance('one').parameters)
    result = run(tuned)
    _close(checks, 'restored', result.transmission('right', 'left'), run(cold).transmission('right', 'left'), _RESTORED)

    # 9.5 K are asked of 'one', a little more than it has, but less than the others then add: it has to go a turn up
    matrix = np.array([[1800.0, 400.0, 150.0], [400.0, 1500.0, 200.0], [150.0, 200.0, 900.0]])
    turn = np.array([2.0 * math.pi / 0.12, 2.0 * math.pi / 0.12, 1.5502e-6 / (2e-4 * _SLOPE)])
    present = 7.0 + 0.03 * np.array([60.0, 80.0, 120.0])
    turns = np.array(list(itertools.product(range(6), repeat=3)))
    choices = np.linalg.solve(matrix, (np.array([9.5, 0.0, 0.0]) + turns * turn - present).T).T
    lowest = choices[np.all(choices >= 0.0, axis=1)].sum(axis=1).min()
    asked = tune_heaters(circuit, {'one': 0.12 * 9.5, 'two': 0.0, 'ring': 1.5502e-6})
    checks.add_relative('lowest_power', sum(asked.instance(name).parameters['heat_power'] for name in names), lowest,
                        1e-9)

    moved = tune_heaters(tuned, {'ring': 1.5512e-6, 'one': 1.0})
    parts = run(moved).temperature.parts
    away = (C0 / 1.5512e-6 - C0 / parts['ring'].values['resonance_wavelength'][1]) * 4.2 * 2e-4 / C0    # resonances
    checks.add_error('ring_on_target', abs(away - round(away)), 1e-6)
    checks.add_error('phase_on_target', abs(math.remainder(parts['one'].phase - 1.0, 2.0 * math.pi)), 1e-6)
    for name, targets in (('unknown', {'x': 0.0}), ('no_phase', {'split': 0.0}), ('no_target', {}),
                          ('no_length', {'other': 0.0}), ('no_wavelength', {'ring': 0.5})):
        checks.add_raises(f'refused_{name}', lambda targets=targets: tune_heaters(circuit, targets))


# ---- random chips, files ----
def check_circuit_temperature_variation(checks):
    """Chip temperature, a heater power, a thermal resistance and a change per kelvin varied together: all runs at once
    against single runs; an unchanged circuit, the file, renaming, refusals."""
    from . import run, run_variation
    from .document import CircuitSpec
    from .variation import check_variation
    parts = {
        'laser': ('laser', {}), 'one': ('ring_filter', {'index_per_kelvin': _SLOPE, **_heated('0.01*(1 + p)')}),
        'two': ('ring_modulator_add_drop', {'resonance_wavelength': 1.551e-6, 'index_per_kelvin': f'{_SLOPE}*(1 + p)'}),
        'three': ('phase_modulator', {'phase_per_kelvin': 0.1, **_heated(0.02, '1500*(1 + p)')}),
        'mirror': ('reflector', {'reflectance': 0.2}), 'guide': ('waveguide', {'index_per_kelvin': _SLOPE}),
        'receiver': ('receiver', {})}
    wires = ['laser.out one.in', 'one.out two.in', 'two.through three.in', 'three.out mirror.in', 'mirror.out guide.in',
             'guide.out receiver.in']
    circuit = _parameter(_parameter(_circuit(parts, wires, (), 'spectrum', start=1.549e-6, stop=1.553e-6, points=81),
                                    'dT'), 'p')
    for index, name in enumerate(('one', 'two', 'three', 'guide', 'laser', 'receiver')):
        circuit.instance(name).chip_position = [index * 60e-6, 0.0]
    _settings(_pairs(circuit, ('one', 'three', 100.0)), chip_temperature='305 + dT', thermal_crosstalk='substrate')
    ends = (('receiver', 'laser'), ('laser', 'laser'))
    measures = {f'{kind} {output}': (kind, output, source, {}) for output, source in ends
                for kind in ('lowest_transmission', 'highest_transmission')}
    spreads = {'dT': {'spread': 5.0}, 'p': {'spread': 0.05, 'local_spread': 0.05}}
    result = run_variation(_vary(circuit, spreads, measures, samples=6))
    checks.add('all_run', result.report['counts']['completed'] == 6, value=result.report['message'])
    error, curves = 0.0, 0.0
    for index in (0, 2, 6):
        alone = run(result.circuit(index))
        for output, source in ends:
            power = alone.transmission(output, source)
            found = [result.report['table']['derived'][f'{kind} {output}'][index]
                     for kind in ('lowest_transmission', 'highest_transmission')]
            error = max(error, float(np.max(np.abs(10.0 * np.log10([power.min(), power.max()]) - found))))
            curves = max(curves, float(np.max(np.abs(result.spectra[output, source][index] - power[::-1]))))
    checks.add_error('runs', error, _ROUND_OFF)
    checks.add_error('spectra', curves, 1e-6)                                                   # float32
    checks.add_bound('they_differ', np.ptp(result.report['table']['derived']['lowest_transmission receiver']), 1e-2,
                     at_least=True)
    alone = _vary(circuit.copy(), {'dT': {'spread': 5.0}}, measures, method='corners', corner_sigma=1.0)
    alone = run_variation(alone)
    checks.add_error('chip_temperature_alone', abs(alone.circuit(1).analysis.common['chip_temperature'] - 300.0), 1e-9)
    spread = {'dT': {'local_spread': 1.0}}
    checks.add('refused_two_chip_temperatures', {issue.path for issue in check_variation(_vary(
        circuit.copy(), spread, measures))[0].errors} == {('variation', 'parameters', 'dT')})

    # a thermal resistance that varies below the heat it gives the other arm: only that run fails
    weak = _pairs(_interferometer(_heated(0.01, 1000.0), {}), ('arm_1', 'arm_2', 960.0))
    weak = run_variation(_vary(weak, {'arm_1.thermal_resistance': {'spread': 50.0}},
                               {'power': ('transmission', 'right', 'left', {})}, method='corners', corner_sigma=1.0))
    checks.add('impossible_run_fails', weak.report['table']['status'][1:] == ['failed', 'completed'],
               value=weak.report['table']['message'])

    plain = _circuit({'guide': ('waveguide', {}), 'ring': ('ring_filter', {})}, ['guide.out ring.in'],
                     {'in': 'guide.in', 'out': 'ring.out'}, 'spectrum', points=51)
    data = plain.to_dict()
    checks.add('no_new_key', 'thermal_resistances' not in data and run(plain).temperature is None
               and 'temperature' not in run(plain).to_dict())
    warm = _settings(plain.copy(), chip_temperature=350.0, reference_temperature=350.0)
    for name in ('guide', 'ring'):
        warm.instance(name).parameters.update(index_per_kelvin=_SLOPE)
    checks.add('identical_at_the_reference', np.array_equal(run(warm).sparameters.s, run(plain).sparameters.s))
    data = json.loads(json.dumps(circuit.to_dict(), allow_nan=False))
    checks.add('round_trip', CircuitSpec.from_dict(data).to_dict() == circuit.to_dict())
    checks.add_raises('refused_unknown_key', lambda: CircuitSpec.from_dict(
        {**data, 'thermal_resistances': [{'first': 'one', 'second': 'two', 'resistance': 1.0, 'power': 1.0}]}))
    renamed = circuit.copy()
    renamed.rename_instance('three', 'heater')
    checks.add('rename', renamed.thermal_resistances[0].second == 'heater' and not _paths(renamed))
    renamed.remove_instance('heater')
    checks.add('remove', renamed.thermal_resistances == [])


# ---- a thermal network from a heat model ----
def check_circuit_temperature_network_file(checks):
    """The exported networks of a heat model (resistances, RC) against the same resistances typed in, with heater and
    core as different pins; renaming, removing, tuning, problems."""
    import tempfile
    from pathlib import Path

    from ..core.circuit_export import lumped_subckt
    from ..core.foster_network import FosterNetwork
    from . import run, tune_heaters
    from .document import CircuitSpec, ThermalNetworkSpec, ThermalPinsSpec
    pins = ('heater_1', 'core_1', 'heater_2', 'core_2')
    gains = np.array([[60.0, 20.0, 1.0], [35.0, 20.0, 1.0], [-1.0, 20.0, 50.0], [-1.0, 20.5, 30.0]])
    resistance = gains @ gains.T
    own, mutual = (resistance[1, 0], resistance[3, 2]), 0.5 * (resistance[1, 2] + resistance[3, 0])
    typed = _pairs(_interferometer(_heated(0.012, own[0]), _heated(0.002, own[1])), ('arm_1', 'arm_2', mutual))
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, 'steady.sub').write_text(lumped_subckt('steady', pins, 'node', resistance=resistance))
        Path(folder, 'rc.sub').write_text(FosterNetwork(pins, gains, np.array([1e-6, 1e-4, 1e-3])).subckt('rc', 'text'))
        Path(folder, 'no.sub').write_text('.subckt no a b\nR1 a b 1\n.ends no\n')

        def circuit(file='steady.sub', first=('core_1', 'heater_1'), second=('core_2', 'heater_2'), **more):
            spec = _interferometer({'heat_power': 0.012, **more}, {'heat_power': 0.002})
            spec.thermal_network = ThermalNetworkSpec(file, [ThermalPinsSpec('arm_1', *first),
                                                             ThermalPinsSpec('arm_2', *second)])
            spec.source_folder = folder
            return spec
        expected = run(typed)
        for name in ('steady.sub', 'rc.sub'):
            result = run(circuit(name))
            _close(checks, f'spectrum_{name[:-4]}', result.transmission('right', 'left'),
                   expected.transmission('right', 'left'), _EXACT)
            _close(checks, f'temperature_{name[:-4]}', result.temperature.parts['arm_2'].temperature,
                   expected.temperature.parts['arm_2'].temperature, _EXACT)
        plain, tuned = (tune_heaters(item, {'arm_1': 0.4, 'arm_2': 0.0}) for item in (typed, circuit()))
        powers = [[item.instance(name).parameters['heat_power'] for name in ('arm_1', 'arm_2')]
                  for item in (tuned, plain)]
        _close(checks, 'tuned', np.array(powers[0]), np.array(powers[1]), _EXACT)
        changed = circuit()
        checks.add('round_trip', CircuitSpec.from_dict(json.loads(json.dumps(changed.to_dict()))).to_dict()
                   == changed.to_dict() and 'thermal_network' not in typed.to_dict())
        changed.rename_instance('arm_2', 'other')
        checks.add('rename', changed.thermal_network.parts[1].component == 'other' and not _paths(changed))
        changed.remove_instance('other')
        checks.add('remove', [item.component for item in changed.thermal_network.parts] == ['arm_1'])
        arm = ('instances', 'arm_1')
        for name, spec, path in (
                ('value_twice', circuit(thermal_resistance=1000.0), arm),
                ('pair_twice', _pairs(circuit(), ('arm_2', 'arm_1', 10.0)), ('instances', 'arm_2')),
                ('no_pin', circuit(first=('core_9', 'heater_1')), arm),
                ('heater_twice', circuit(second=('core_2', 'heater_1')), ('instances', 'arm_2')),
                ('no_heat_pin', circuit(first=('core_1',)), arm),
                ('no_reference_pin', circuit('no.sub'), ('analysis',)),
                ('no_file', circuit('missing.sub'), ('analysis',))):
            found = _paths(spec)
            checks.add(f'refused_{name}', any(item[:len(path)] == path for item in found), value=str(sorted(found)))


# ---- rings that their light warms ----
def check_circuit_self_heating(checks):
    """A ring in steady light against p = a / (1 + (d - p)^2): its states just inside and outside both edges of the
    bistable range and around the least power that has one; the heat of a modulated ring against the light it loses, and
    its two states; refusals."""
    from . import run
    from .tuning import tune_heaters
    from .validation import check_circuit
    length, group, resistance, share, loss, coupling = 1e-4, 4.2, 5000.0, 0.5, 1000.0, 0.02
    passed = 10.0 ** (-0.1 * loss * length)                                  # power after one round trip
    round_trip = math.sqrt((1.0 - coupling) * passed)
    lost = (1.0 - passed) * coupling / (1.0 - round_trip) ** 2               # of the light, on resonance
    half = 2.0 * math.asin((1.0 - round_trip) / (2.0 * math.sqrt(round_trip)))                     # width [rad]
    per_watt = lost * share * resistance * 2.0 * math.pi * length * _SLOPE / _WAVELENGTH / half    # a of 1 W

    def states(a, d):
        frequency = C0 / _WAVELENGTH - d * half / (2.0 * math.pi) * C0 / (length * group)
        circuit = _circuit(
            {'laser': ('laser', {'power': a / per_watt}), 'receiver': ('receiver', {}),
             'ring': ('ring_filter', {'length': length, 'group_index': group, 'coupling': coupling,
                                      'loss_db_per_m': loss, 'index_per_kelvin': _SLOPE, 'absorbed_share': share,
                                      'thermal_resistance': resistance})},
            ['laser.out ring.in', 'ring.out receiver.in'], analysis='spectrum', points=1)
        return run(_settings(circuit, wavelength=C0 / frequency)).temperature.self_heating.states

    a = 3.0                                                                  # edges: (1 + x^2)^2 = 2 a x, x = d - p
    for name, x, inside in (('lower', 1.0, 1.0), ('upper', 0.0, -1.0)):
        for _ in range(60):
            x = math.sqrt(math.sqrt(2.0 * a * x) - 1.0) if name == 'lower' else (1.0 + x * x) ** 2 / (2.0 * a)
        edge = x + a / (1.0 + x * x)
        for side, count in ((inside, 3), (-inside, 1)):
            found = states(a, edge + side * 3e-3)                            # the ring is no exact Lorentz curve: 1e-3
            checks.add(f'{name}_edge_{count}', [state.stable for state in found] == [True, False, True][:count])
    least, middle = 8.0 / (3.0 * math.sqrt(3.0)), math.sqrt(3.0)
    for factor, count in ((0.99, 1), (1.02, 3)):                             # the range shifts by 2 / sqrt(3) per a
        place = middle + 0.75 * least * (factor - 1.0)
        checks.add(f'threshold_{factor:g}', max(len(states(factor * least, place + shift))
                                                for shift in (-1e-3, 0.0, 1e-3)) == count)

    ring = {'resonance_wavelength': 1.5499e-6, 'absorbed_share': 0.5,
            **_heated(0.0, 8000.0, index_per_kelvin=_SLOPE)}
    link = _settings(_circuit(
        {'laser': ('laser', {'power': 2e-3}), 'pattern': ('pattern', {'low': 0.0, 'high': 4.0}),
         'ring': ('ring_modulator', ring), 'receiver': ('receiver', {})},
        ['laser.out ring.in', 'ring.out receiver.in', 'pattern.out ring.drive'], noise_repeats=0), wavelength=1.5501e-6)
    for start in ('cold', 'hot'):
        result = run(_settings(link, thermal_start=start))
        part, found = result.temperature.parts['ring'], result.temperature.self_heating.states
        power = [float(np.mean(np.abs(wave) ** 2)) for wave in (result.arriving['ring.in'], result.leaving['ring.out'])]
        checks.add_relative(f'{start}_heat', part.absorbed, 0.5 * (power[0] - power[1]), 1e-6)
        checks.add_error(f'{start}_temperature', abs(part.temperature - 300.0 - 8000.0 * part.absorbed), 1e-9)
        checks.add(f'{start}_state', len(found) == 3 and found[0 if start == 'cold' else 2].used
                   and result.receivers['receiver'].estimate.levels.inverted == (start == 'hot')
                   and any(issue.path[-1] == 'thermal_start' for issue in result.issues))
    checks.add_raises('tuning', lambda: tune_heaters(link, {'ring': 1.55e-6}))
    checks.add('varied', ('instances', 'ring', 'absorbed_share') in _varied_errors(link))
    del link.instance('ring').parameters['thermal_resistance']
    checks.add('no_resistance', [issue.path for issue in check_circuit(link).errors]
               == [('instances', 'ring', 'thermal_resistance')])


def _varied_errors(circuit):
    from .variation import check_variation
    circuit = _vary(circuit.copy(), {'laser.power': {'spread': 1e-5}},
                    {'light': ('received_power', 'receiver', '', {})}, samples=5)
    return [issue.path for issue in check_variation(circuit)[0].errors]
