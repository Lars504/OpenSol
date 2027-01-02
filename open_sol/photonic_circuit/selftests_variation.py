"""Self-test checks of the random chips, corners and grids of photonic circuits (CPU, no model run): the correlated
variation of an interferometer against its closed form, vectorised spectra against single runs, a ring resonance, yield,
corners, failed runs, refusals and the file. The SelfTestCases that run them live in model.selftests_analytic."""
import copy
import math

import numpy as np

from ..core.constants import C0
from .selftests import _circuit, _PATTERN

# Tolerances and why (reasoned, not calibrated):
_ROUND_OFF = 1e-8        # dB or relative: the same S matrices, eliminated in another order
_VARIANCE = 0.12         # of 4000 random chips: relative standard error sqrt(2 / 4000) = 2.2 %
_COVARIANCE = 0.05       # of 20000 random chips: standard error up to sqrt(2 / 20000) = 1 % of the variance
_RESONANCE = 1e-3        # of a shift of 370 pm: a parabola through points 1 pm apart, line width about 27 pm


def _vary(circuit, parameters, measures, **settings):
    """The circuit with a variation of {name: spreads} and {name: (type, output, source, further settings)}."""
    from .document import MeasureSpec, VariationSpec, VariedValueSpec
    circuit.variation = VariationSpec(
        parameters=[VariedValueSpec(name, **spreads) for name, spreads in parameters.items()],
        measures=[MeasureSpec(name, kind, output, source, **more)
                  for name, (kind, output, source, more) in measures.items()], **settings)
    return circuit


def _parameter(circuit, name, value=0.0):
    from ..model.spec import ParameterSpec
    circuit.parameters.append(ParameterSpec(name, value))
    return circuit


def _interferometer(length, distance):
    """Two arms `distance` apart whose index follows dn, one with a quarter wave more: T = (1 + sin(phi_1 - phi_2)) / 2.
    """
    arm = ('waveguide', {'length': length, 'effective_index': '2.35 + dn', 'loss_db_per_m': 0.0})
    circuit = _circuit({'split': ('splitter', {}), 'arm_1': arm, 'arm_2': arm,
                        'quarter': ('phase_shifter', {'phase': 'pi/2'}), 'join': ('splitter', {})},
                       ['split.out1 arm_1.in', 'split.out2 arm_2.in', 'arm_1.out join.out1', 'arm_2.out quarter.in',
                        'quarter.out join.out2'], {'left': 'split.in', 'right': 'join.in'}, 'spectrum', points=3)
    circuit.instance('arm_1').chip_position, circuit.instance('arm_2').chip_position = [0.0, 0.0], [0.0, distance]
    return _parameter(circuit, 'dn')


# ---- correlation ----
def check_circuit_variation_correlation(checks):
    """Phase difference of two arms: 2 (k L)^2 (spatial^2 (1 - rho) + local^2), nothing from what they share; the field
    of four components against its covariance."""
    from . import run_variation
    from .variation import check_variation
    length, distance, scale = 100e-6, 200e-6, 400e-6
    phase = 2.0 * math.pi * length / 1.55e-6                                                    # per index change
    measures = {'power': ('transmission', 'right', 'left', {'wavelength': 1.55e-6})}
    for shape, correlation in (('gaussian', math.exp(-0.125)), ('exponential', math.exp(-0.5))):
        spreads = {'spread': 1e-3, 'spatial_spread': 2e-4, 'correlation_length': scale, 'local_spread': 1e-4}
        result = run_variation(_vary(_interferometer(length, distance), {'dn': spreads}, measures, samples=4000,
                                     correlation=shape))
        power = 10.0 ** (0.1 * np.array(result.report['table']['derived']['power'][1:]))
        difference = np.arcsin(np.clip(2.0 * power - 1.0, -1.0, 1.0))
        expected = 2.0 * phase ** 2 * (2e-4 ** 2 * (1.0 - correlation) + 1e-4 ** 2)
        checks.add_relative(f'phase_variance_{shape}', np.var(difference), expected, _VARIANCE)
    checks.add_relative('reported_correlation', result.report['correlations'][0][2],
                        2e-4 ** 2 * correlation / (2e-4 ** 2 + 1e-4 ** 2), 1e-12)
    alike = run_variation(_vary(_interferometer(length, distance), {'dn': {'spread': 1e-3}}, measures, samples=50))
    checks.add_error('alike_on_a_chip', np.ptp(alike.report['table']['derived']['power']), _ROUND_OFF)
    checks.add_bound('alike_does_vary', np.std(alike.report['table']['parameters']['dn']), 5e-4, at_least=True)

    places = np.array([[0.0, 0.0], [1e-4, 0.0], [0.0, 3e-4], [2e-3, 1e-3]])
    chain = _circuit({f'guide_{index}': ('waveguide', {'effective_index': '2.35 + dn'}) for index in range(4)},
                     [f'guide_{index}.out guide_{index + 1}.in' for index in range(3)],
                     {'left': 'guide_0.in', 'right': 'guide_3.out'}, 'spectrum', points=3)
    for index, place in enumerate(places):
        chain.instance(f'guide_{index}').chip_position = place.tolist()
    spreads = {'spread': 3e-3, 'spatial_spread': 2e-3, 'correlation_length': scale, 'local_spread': 1e-3}
    _, plan = check_variation(_vary(_parameter(chain, 'dn'), {'dn': spreads}, measures, samples=20000))
    values = np.stack([plan.values[f'guide_{index}']['effective_index'][1:] for index in range(4)])
    apart = np.linalg.norm(places[:, None] - places[None], axis=-1)
    expected = 9e-6 + 4e-6 * np.exp(-0.5 * (apart / scale) ** 2) + 1e-6 * np.eye(4)
    checks.add_error('covariance', np.max(np.abs(np.cov(values) - expected)) / 14e-6, _COVARIANCE)


# ---- all runs at once against single runs ----
def check_circuit_variation_runs(checks):
    """Every component type of a spectrum varied at once: measures of single runs of result.circuit(i) to round-off, in
    a circuit with loose, joined and external ports of varied parts."""
    from . import run, run_variation
    from .variation import check_variation
    table = [[-2.0, -1e-4, 100.0], [0.0, 0.0, 200.0], [2.0, 2e-4, 400.0]]

    def off(value):
        return f'{value}*(1 + e)'
    ring = {'resonance_wavelength': '1.55e-6*(1 + 1e-3*e)', 'coupling': off(0.05), 'length': off(1e-4)}
    varied = _circuit({
        'laser': ('laser', {'reflectance': off(0.05)}), 'mirror': ('reflector', {'reflectance': off(0.1),
                                                                                'loss': off(0.02)}),
        'guide': ('waveguide', {'length': off(5e-5), 'group_index': off(4.2), 'beta2': off(1e-24)}),
        'ring': ('ring_filter_add_drop', {**ring, 'drop_coupling': off(0.04)}),
        'coupler': ('directional_coupler', {'coupling': off(0.4), 'loss': off(0.05)}),
        'phase': ('phase_modulator', {'phase': off(0.7), 'bias': off(0.5)}),
        'receiver': ('receiver', {'reflectance': off(0.03)}), 'end': ('termination', {'reflectance': off(0.2)}),
        'isolator': ('isolator', {'loss_db': off(0.5), 'isolation': off(20.0)}),
        'weak': ('attenuator', {'attenuation': off(1.0)}), 'split': ('splitter', {'loss': off(0.1)}),
        'other': ('ring_filter', ring), 'modulator': ('ring_modulator', {
            **ring, 'law': 'table', 'table': table, 'bias': off(-1.0)}),
        'drop': ('ring_modulator_add_drop', {**ring, 'drop_coupling': off(0.03), 'bias': off(1.0)}),
        'shifter': ('phase_shifter', {'phase': off(0.3), 'loss_db': off(0.1)}),
        'interferometer': ('mach_zehnder_modulator', {'bias_phase': off(0.4)}),
        'fibre': ('fibre', {'length': off(0.1)}), 'fixed': ('waveguide', {'length': 2e-5}),
        'facet': ('reflector', {'reflectance': 0.05})},
        ['laser.out mirror.in', 'mirror.out guide.in', 'guide.out ring.in', 'ring.through coupler.in1',
         'ring.add end.in', 'coupler.out1 phase.in', 'phase.out fixed.in', 'fixed.out receiver.in',
         'coupler.out2 isolator.in', 'isolator.out weak.in', 'weak.out split.in', 'split.out1 other.in',
         'split.out2 modulator.in', 'modulator.out drop.in', 'drop.through shifter.in', 'shifter.out interferometer.in',
         'interferometer.out fibre.in', 'fibre.out facet.in'],
        {'drop_out': 'ring.drop', 'ring_out': 'other.out', 'far_out': 'facet.out'}, 'spectrum', start=1.548e-6,
        stop=1.552e-6, points=81)
    ends = (('receiver', 'laser'), ('laser', 'laser'), ('drop_out', 'laser'), ('ring_out', 'laser'),
            ('far_out', 'laser'), ('laser', 'far_out'))
    measures = {f'{kind} {output} {source}': (kind, output, source, {}) for output, source in ends
                for kind in ('transmission', 'lowest_transmission', 'highest_transmission')}
    result = run_variation(_vary(_parameter(varied, 'e'), {'e': {'local_spread': 0.05}}, measures, samples=6))
    checks.add('all_run', result.report['counts']['completed'] == 6, value=result.report['message'])
    errors = {end: 0.0 for end in ends}
    curves = 0.0
    for index in (0, 3, 6):
        alone = run(result.circuit(index))
        middle = np.argmin(np.abs(C0 / alone.sparameters.frequency - 1.55e-6))
        for output, source in ends:
            power = alone.transmission(output, source)
            expected = 10.0 * np.log10([power[middle], power.min(), power.max()])
            found = [result.report['table']['derived'][f'{kind} {output} {source}'][index]
                     for kind in ('transmission', 'lowest_transmission', 'highest_transmission')]
            errors[output, source] = max(errors[output, source], float(np.max(np.abs(expected - found))))
            curves = max(curves, float(np.max(np.abs(result.spectra[output, source][index] - power[::-1]))
                                       / np.max(power)))
    for (output, source), error in errors.items():
        checks.add_error(f'{output}_from_{source}', error, _ROUND_OFF)
    checks.add_error('spectra', curves, 1e-6)                                                   # float32

    # a grid: no spread, no nominal run, the last parameter fastest
    grid = _vary(_interferometer(1e-4, 2e-4), {'dn': {'values': [0.0, 1e-3]},
                                               'split.loss': {'values': [0.0, 0.1, 0.2]}},
                 {'power': ('transmission', 'right', 'left', {'lower': -4.0})}, method='grid')
    result = run_variation(grid)
    table = result.report['table']
    alone = [run(result.circuit(index)).transmission('right', 'left')[1] for index in range(6)]
    checks.add('grid_rows', table['parameters'] == {'dn': [0.0] * 3 + [1e-3] * 3, 'split.loss': [0.0, 0.1, 0.2] * 2}
               and table['kind'] == ['grid'] * 6 and result.report['planned_runs'] == 6, value=table['parameters'])
    checks.add_error('grid', np.max(np.abs(np.array(table['derived']['power']) - 10.0 * np.log10(alone))), _ROUND_OFF)
    ring = _circuit({'laser': ('laser', {'power': 1e-3}), 'receiver': ('receiver', {}), 'ring': ('ring_filter', {
        'coupling': 0.02, 'loss_db_per_m': 1000.0, 'index_per_kelvin': 1.8e-4, 'thermal_resistance': 2e4,
        'absorbed_share': 0.5})}, ['laser.out ring.in', 'ring.out receiver.in'], analysis='spectrum', start=1.549e-6,
        stop=1.551e-6, points=3)
    result = run_variation(_vary(ring, {'ring.resonance_wavelength': {'values': [1.5497e-6, 1.5502e-6]}},
                                 {'power': ('transmission', 'receiver', 'laser', {})}, method='grid'))
    alone = run(result.circuit(0))
    checks.add('warmed_ring_states', result.report['self_heating']['states'] == [3, 1],
               value=result.report['self_heating']['states'])
    checks.add_error('warmed_ring', abs(result.report['table']['derived']['power'][0]
                                        - 10.0 * np.log10(alone.transmission('receiver', 'laser')[1])), _ROUND_OFF)
    grid.variation.method = 'list'
    checks.add('list_needs_equal_lengths', bool(check_variation(grid)[0].errors))


# ---- resonance, yield, corners ----
def check_circuit_variation_statistics(checks):
    """Resonance of a ring made of a coupler and a guide, lambda / (1 - dn / n_g); the yield of a loss with a normal
    spread; corners and their labels; envelopes; a link over corners."""
    from ..model.sampling import normal_cdf
    from ..model.spec import CornerSpec
    from . import run_variation
    ring = _circuit({'coupler': ('directional_coupler', {'coupling': 0.05}), 'loop': ('waveguide', {
        'length': 300 * 1.55e-6 / 2.35, 'effective_index': '2.35 + dn'})},
        ['coupler.out2 loop.in', 'loop.out coupler.in2'], {'in': 'coupler.in1', 'out': 'coupler.out1'}, 'spectrum',
        start=1.549e-6, stop=1.551e-6, points=2001)
    result = run_variation(_vary(_parameter(ring, 'dn'), {'dn': {'spread': 3e-4, 'local_spread': 4e-4}},
                                 {'dip': ('dip_wavelength', 'out', 'in', {})}, method='corners', corner_sigma=2.0,
                                 corners=[CornerSpec('thick', {'dn': 8e-4}), CornerSpec('thin', {'dn': '-1 sigma'})]))
    table = result.report['table']
    checks.add('corner_labels', table['label'] == ['nominal', 'thick', 'thin', 'dn-', 'dn+'], value=table['label'])
    checks.add_error('corner_values', np.max(np.abs(np.array(table['parameters']['dn'])
                                                    - [0.0, 8e-4, -5e-4, -1e-3, 1e-3])), 1e-15)
    change = np.array(table['parameters']['dn'])
    shift = np.array(table['derived']['dip']) - table['derived']['dip'][0]
    expected = 1.55e-6 / (1.0 - change / 4.2) - 1.55e-6
    checks.add_error('ring_shift', np.max(np.abs(shift - expected)) / np.max(np.abs(expected)), _RESONANCE)
    checks.add('corners_have_no_interval', result.report['sensitivity'] is None
               and 'runs/out from in' in result.arrays())

    loss = _circuit({'loss': ('attenuator', {'attenuation': 3.0})}, [], {'in': 'loss.in', 'out': 'loss.out'},
                    'spectrum', points=11)
    loss = _vary(loss, {'loss.attenuation': {'spread': 0.5}},
                 {'level': ('transmission', 'out', 'in', {'lower': -3.5})}, method='latin_hypercube', samples=1000)
    result = run_variation(loss)
    record = result.report['yield']['results']['level']
    checks.add_error('yield', abs(record['fraction'] - float(normal_cdf(1.0))), 2e-3)           # one of 1000 strata
    checks.add('yield_interval', record['interval'][0] < float(normal_cdf(1.0)) < record['interval'][1])
    checks.add_error('sensitivity', abs(result.report['sensitivity']['level']['coefficients']['loss.attenuation'][
        'standardised'] + 1.0), 1e-9)
    checks.add_error('envelope', np.max(np.abs(10.0 * np.log10(result.envelope('out', 'in')['95'])
                                               + 3.0 - 0.5 * 1.6449)), 2e-2)         # samples 5e-3 dB apart there
    checks.add('repeatable', run_variation(loss).report['table'] == result.report['table'])

    link = _circuit({'laser': ('laser', {'power': 1e-3}), 'loss': ('attenuator', {'attenuation': 3.0}),
                     'pattern': _PATTERN, 'modulator': ('mach_zehnder_modulator', {}), 'receiver': ('receiver', {})},
                    ['laser.out modulator.in', 'pattern.out modulator.drive', 'modulator.out loss.in',
                     'loss.out receiver.in'])
    result = run_variation(_vary(link, {'loss.attenuation': {'spread': 1.0}}, {
        'power': ('received_power', 'receiver', '', {}), 'errors': ('log10_bit_error_rate', 'receiver', '', {})},
        method='corners', corner_sigma=1.0))
    power, errors = (np.array(result.report['table']['derived'][name]) for name in ('power', 'errors'))
    checks.add_error('link_power', np.max(np.abs(10.0 * np.log10(power / power[0]) - [0.0, 1.0, -1.0])), 1e-6)
    checks.add('link_errors', bool(errors[1] < errors[0] < errors[2]), value=errors.tolist())


# ---- file, failed runs, refusals ----
def check_circuit_variation_problems(checks):
    """The section survives the file and renaming; runs outside the range of a component are counted and named; what
    cannot vary is refused at its place."""
    import json
    from ..io.results_io import json_safe
    from ..model.spec import CornerSpec
    from . import CircuitError, run_variation
    from .document import CircuitSpec
    from .variation import check_variation

    plain = _interferometer(1e-4, 2e-4)
    checks.add('no_key_without_one', 'variation' not in plain.to_dict()
               and 'chip_position' not in plain.to_dict()['instances'][0])
    full = _vary(plain, {'dn': {'spatial_spread': 1e-4, 'correlation_length': '0.5*mm', 'relative': False},
                         'quarter.phase': {'spread': 0.1, 'distribution': 'truncated_normal', 'lower': '-2 sigma'}},
                 {'power': ('transmission', 'right', 'left', {'lower': -4.0})}, samples=20,
                 corners=[CornerSpec('late', {'quarter.phase': '1 sigma'})])
    data = json.loads(json.dumps(full.to_dict(), allow_nan=False))
    checks.add('round_trip', CircuitSpec.from_dict(data).to_dict() == full.to_dict())
    json_safe(run_variation(full).to_dict())
    renamed = full.copy()
    renamed.rename_instance('quarter', 'shift')
    checks.add('rename', renamed.variation.parameters[1].name == 'shift.phase'
               and list(renamed.variation.corners[0].values) == ['shift.phase']
               and not check_variation(renamed)[0].errors)
    for name, change in (('unknown_key', {'width': 1}), ('samples', {'samples': 1.5}), ('list', {'measures': {}})):
        broken = copy.deepcopy(data)
        broken['variation'].update(change)
        checks.add_raises(f'refused_{name}', lambda broken=broken: CircuitSpec.from_dict(broken))

    coupler = _circuit({'coupler': ('directional_coupler', {'coupling': 0.9})}, [],
                       {'in': 'coupler.in1', 'out': 'coupler.out2'}, 'spectrum', points=3)
    coupler = _vary(coupler, {'coupler.coupling': {'spread': 0.1}}, {'power': ('transmission', 'out', 'in', {
        'lower': -300.0})}, samples=200)
    result = run_variation(coupler)
    table = result.report['table']
    outside = int(np.count_nonzero(np.array(table['parameters']['coupler.coupling']) > 1.0))
    checks.add('failed_runs', 0 < outside == result.report['counts']['failed'] == result.report['failures'][0]['runs']
               == table['status'].count('failed'), value=outside)
    checks.add('failed_run_named', result.report['failures'][0]['place'] == 'coupler.coupling'
               and any(issue.path == ('instances', 'coupler', 'coupling') for issue in result.issues))
    checks.add_relative('failed_runs_lower_the_yield', result.report['yield']['all']['fraction'],
                        1.0 - outside / 200, 1e-12)

    def places(circuit):
        return {issue.path for issue in check_variation(circuit)[0].errors}

    measures = {'power': ('transmission', 'right', 'left', {})}
    away = _interferometer(1e-4, 2e-4)
    away.instance('arm_2').chip_position = None
    correlated = {'spatial_spread': 1e-4, 'correlation_length': 1e-3}
    checks.add('no_place', places(_vary(away, {'dn': correlated}, measures))
               == {('instances', 'arm_2', 'chip_position')})
    for name, spreads, wrong, path in (
            ('unknown', {'dx': {'spread': 1.0}}, measures, ('variation', 'parameters', 'dx')),
            ('no_spread', {'dn': {}}, measures, ('variation', 'parameters', 'dn')),
            ('no_length', {'dn': {'spatial_spread': 1e-4}}, measures, ('variation', 'parameters', 'dn')),
            ('field_of_one_value', {'arm_1.length': correlated}, measures, ('variation', 'parameters', 'arm_1.length')),
            ('two_for_one', {'dn': {'spread': 1e-4}, 'arm_1.effective_index': {'spread': 1e-4}}, measures,
             ('variation', 'parameters', 'arm_1.effective_index')),
            ('no_measure', {'dn': {'spread': 1e-4}}, {}, ('variation', 'measures')),
            ('no_port', {'dn': {'spread': 1e-4}}, {'power': ('transmission', 'up', 'left', {})},
             ('variation', 'measures', 'power'))):
        found = places(_vary(_interferometer(1e-4, 2e-4), spreads, wrong))
        checks.add(f'refused_{name}', found == {path}, value=sorted(map(str, found)))
    checks.add_raises('no_section', lambda: run_variation(_interferometer(1e-4, 2e-4)), CircuitError)
