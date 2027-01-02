"""Self-tests of contacts and gates on an external circuit (circuit_drive.CircuitDrive) on host 1D systems of 20 to 64
cells (no model run, cpu, seconds): the terminal conductance matrix against differences of solved currents, a diode
behind a resistor against Ohm's law and a voltage-driven solve, the frequency response of a photodiode with its load
and of a gate behind a resistor against the admittances of voltage-driven analyses, and transients of a bar (exact
exponential) and of a reverse-switched junction (charge balance); the features, settings, results and refusals once
through the model layer. Registered by definition._selftest_cases."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0
from ...model.schema import FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import DerivedValueSpec, FeatureSpec, StudySpec
from .selftests import _PHYSICS, _rectangle, _strip_model
from .selftests_small_signal import _HEIGHT, _MU_N, _MU_P, _N_I, _VT, _system
from .selftests_statistics import _scaled
from .selftests_transient import _contacts, _fixed_inputs, _integrator

_DEPTH = 1e-3          # device depth [m] in the circuits
_LOW_BIAS = 0.05       # [V] where the current of the diode is far below the round-off of the parts at its contacts
_CELLS, _DX, _DOPING = 40, 8e-9, 1e23   # the pn row: p on the left half, n on the right


def _diode(voltages=(0.0, 0.0), generation=0.0):
    """A pn row with contacts 'anode' (p, first cell) and 'cathode' (n, last cell), its inputs set (not solved)."""
    p_side = np.arange(_CELLS) < _CELLS // 2
    system, materials = _system(np.full(_CELLS, _DX), np.ones(_CELLS, dtype=bool), tolerance=1e-10)
    system.add_doping(np.where(p_side, 0.0, _DOPING), np.where(p_side, _DOPING, 0.0))
    _contacts(system, _CELLS, ('anode', 'cathode'), voltages)
    system.set_inputs(materials, np.full(_CELLS, generation), _VT)
    return system


def _connect(system, netlist, depth=_DEPTH):
    """The netlist (X elements naming contacts / gates of the system) on the system; its CircuitDrive."""
    from ...core.circuit import FieldCircuit
    from .circuit_drive import CircuitDrive
    circuit = FieldCircuit(netlist, 'circuit self-test', port_form='admittance')
    names = system.contact_names + system.gate_names
    drive = CircuitDrive(system, circuit, [names.index(name) for name in circuit.system.port_names])
    drive.scale[:] = depth
    system.circuit_drive = drive
    return drive


def _currents(system):
    return np.array([sum(system.contact_currents(k)) for k in range(len(system.contact_names))])


# ---- terminal conductance ----
def _check_conductance(results_by_name):
    """The forward diode (0.6 V, generation 1e27) linearised with only the anode on the circuit: dI / dV_anode, and the
    prescribed changes dV_cathode and dG, against central differences of the solved contact currents (dV 1e-4 V: error
    (dV / V_T)^2 / 6 = 2.5e-6; dG 1 %)."""
    voltages, generation, dv = (0.6, 0.0), 1e27, 1e-4
    system = _diode(voltages, generation)
    system.solve()
    drive = _connect(system, 'V1 a 0 0.6\nX1 a 0 anode')
    state, scaled = system._require_state(), system.generation / system.scale
    by_cathode = drive.linearise(state, scaled, 0.0, np.array([0.0, 1.0]), np.zeros(_CELLS))
    by_light = drive.linearise(state, scaled, 0.0, np.zeros(2), 0.01 * scaled)
    system.circuit_drive = None

    def solved(anode, cathode, factor=1.0):
        other = _diode((anode, cathode), generation * factor)
        other.solve()
        return _currents(other)

    anode = (solved(0.6 + dv, 0.0) - solved(0.6 - dv, 0.0)) / (2.0 * dv)
    cathode = (solved(0.6, dv) - solved(0.6, -dv)) / (2.0 * dv)
    light = 0.5 * (solved(0.6, 0.0, 1.01) - solved(0.6, 0.0, 0.99))

    def error(value, reference):
        return float(np.max(np.abs(value - reference)) / np.max(np.abs(reference)))

    errors = {'anode': error(by_cathode.conductance[:, 0], anode), 'cathode': error(by_cathode.base_currents, cathode),
              'generation': error(by_light.base_currents, light)}
    return _scaled(errors, {'anode': 1e-4, 'cathode': 1e-4, 'generation': 1e-4})


# ---- operating point ----
def _low_bias_diode(voltage):
    """The pn row with 1 nm cells growing away from both contacts: next to a contact the drift and diffusion parts of the
    majority carriers are ~1e16 times the current at _LOW_BIAS."""
    end = 1e-9 * 1.3 ** np.arange(8)
    widths = np.concatenate([end, np.full(_CELLS - 8, _DX), end[::-1]])
    p_side = np.arange(widths.size) < widths.size // 2
    system, materials = _system(widths, np.ones(widths.size, dtype=bool), tolerance=1e-10)
    system.add_doping(np.where(p_side, 0.0, _DOPING), np.where(p_side, _DOPING, 0.0))
    _contacts(system, widths.size, ('anode', 'cathode'), (voltage, 0.0))
    system.set_inputs(materials, np.zeros(widths.size), _VT)
    return system


def _collected_current(system):
    """Anode current [A/m] without a difference of large terms: the electrons that reach the p contact + the holes that
    reach the n contact + the pairs that recombine between them (row of cells, contacts in the end cells)."""
    electrons, holes = system._face_fluxes()
    state = system._state
    pairs, _, _ = system._recombination(state[:, 1], state[:, 2], terms=system._carrier_terms(state[:, 1], state[:, 2]))
    lost = float(np.sum((system.cell_area * pairs * system.scale)[1:-1]))
    return ELEMENTARY_CHARGE * (holes[-1] - electrons[0] + lost)


def _check_operating_point(results_by_name):
    """1 V through 1 kohm into the forward diode, solved cold: the resistor current (Ohm's law on the solved node
    voltage) against the diode's contact current x depth, that current against a voltage-driven diode at the node
    voltage, and the sum of both contact currents. Then a diode at _LOW_BIAS with fine contact cells: both contact
    currents and the low-frequency conductance (central difference over 2 mV: 2.5e-4) against _collected_current, and
    the voltage of that current from a current source."""
    from .small_signal import SmallSignalAnalysis
    resistance = 1e3
    system = _diode()
    drive = _connect(system, f'V1 in 0 1\nR1 in a {resistance}\nX1 a 0 anode')
    system.solve()
    currents, voltage = _currents(system), system.contact_voltages[0]
    ohm = (1.0 - voltage) / resistance
    circuit = drive.circuit.last
    reference = _diode((voltage, 0.0))
    reference.solve()
    held = _currents(reference)[0]
    errors = {'ohm': abs(currents[0] * _DEPTH - ohm) / ohm, 'circuit_current': abs(circuit['R1'][1].real - ohm) / ohm,
              'voltage_driven': abs(currents[0] - held) / abs(held), 'kirchhoff': abs(currents.sum()) / abs(held)}
    low, above, below, sourced = (_low_bias_diode(value)
                                  for value in (_LOW_BIAS, _LOW_BIAS + 1e-3, _LOW_BIAS - 1e-3, 0.0))
    for device in (low, above, below):
        device.solve()
    collected, currents = float(_collected_current(low)), _currents(low)
    slope = float(_collected_current(above) - _collected_current(below)) / 2e-3
    conductance = SmallSignalAnalysis(low, [1.0, 0.0], []).solve(1e-3).contact_currents[0].real
    _connect(sourced, f'I1 0 a {collected * _DEPTH!r}\nX1 a 0 anode')
    sourced.solve()
    errors.update(low_anode=abs(currents[0] / collected - 1.0), low_cathode=abs(currents[1] / collected + 1.0),
                  low_conductance=abs(conductance / slope - 1.0),
                  low_voltage=abs(sourced.contact_voltages[0] - _LOW_BIAS) / _VT,
                  low_warnings=float(len(low.runtime_warnings)))
    outcome = _scaled(errors, {'ohm': 1e-5, 'circuit_current': 1e-5, 'voltage_driven': 1e-6, 'kirchhoff': 1e-6,
                               'low_anode': 1e-4, 'low_cathode': 1e-4, 'low_conductance': 1e-3, 'low_voltage': 1e-3,
                               'low_warnings': 0.5})
    outcome['details'].update(node_voltage=voltage, rounds=drive.rounds, low_current=collected)
    return outcome


# ---- frequency response ----
def _check_photodiode(results_by_name):
    """The reverse-biased diode (1 V through R = 1 kohm) under uniform light, the light modulated: the node phasor
    against -R d I_ph / (1 + R d Y), d the depth, Y and the short-circuit photocurrent I_ph [A/m] of a voltage-driven
    analysis at the same operating point; Kirchhoff; the 3 dB bandwidth against 1 / (2 pi R d C)."""
    from .small_signal import SmallSignalAnalysis, bandwidth_3db
    resistance, generation = 1e3, 1e27
    system = _diode(generation=generation)
    drive = _connect(system, f'V1 in 0 -1\nR1 in a {resistance}\nX1 a 0 anode')
    system.solve()
    modulation = system.generation.copy()
    frequencies = np.geomspace(1e7, 1e10, 25)
    analysis = SmallSignalAnalysis(system, [0.0, 0.0], [], generation_ac=modulation, circuit_drive=drive)
    try:
        points = [analysis.solve(frequency) for frequency in frequencies]
    finally:
        analysis.release()
    node = drive.circuit.netlist.nodes.index('a')
    values = np.array([point.circuit.x[node] for point in points])
    held = _diode((system.contact_voltages[0], 0.0), generation)
    held.solve()
    electrical, optical = (SmallSignalAnalysis(held, [1.0, 0.0], []),
                           SmallSignalAnalysis(held, [0.0, 0.0], [], generation_ac=modulation))
    errors = {'node': 0.0, 'kirchhoff': 0.0}
    load = resistance * _DEPTH
    try:
        for k in (0, 12, 24):
            admittance = electrical.solve(frequencies[k]).contact_currents[0]
            photocurrent = optical.solve(frequencies[k]).contact_currents[0]
            expected = -load * photocurrent / (1.0 + load * admittance)
            errors['node'] = max(errors['node'], abs(values[k] - expected) / abs(expected))
            currents = points[k].contact_currents
            errors['kirchhoff'] = max(errors['kirchhoff'], abs(sum(currents)) / abs(photocurrent))
            if k == 0:
                capacitance = admittance.imag / (2.0 * math.pi * frequencies[0])
    finally:
        electrical.release()
        optical.release()
    limit = 1.0 / (2.0 * math.pi * load * capacitance)
    errors['bandwidth'] = abs(bandwidth_3db(frequencies, values) - limit) / limit
    return _scaled(errors, {'node': 1e-5, 'kirchhoff': 1e-6, 'bandwidth': 0.03})


def _check_gate(results_by_name):
    """The MOS stack of semiconductor_small_signal_mos (gate at 0.2 V) behind R = 100 ohm and an AC source of 1 V: the
    gate phasor at 1 GHz against 1 / (1 + R d Y), Y the admittance of the voltage-driven gate; no DC current, so the DC
    gate voltage is the source's."""
    from .small_signal import SmallSignalAnalysis
    oxide, silicon, dx, acceptors, resistance, frequency = 4, 60, 2e-9, 1e24, 100.0, 1e9
    cells = oxide + silicon
    semiconductor = np.arange(cells) >= oxide

    def stack(voltage):
        system, materials = _system(np.full(cells, dx), semiconductor, tolerance=1e-10)
        system.add_doping(np.zeros(cells), np.where(semiconductor, acceptors, 0.0))
        system.add_contact('body', np.arange(cells) == cells - 1, 0.0)
        system.add_gate('gate', np.arange(cells) == 0, voltage, 0.0)
        system.set_inputs(materials, np.zeros(cells), _VT)
        return system

    system = stack(0.0)
    drive = _connect(system, f'V1 in 0 0.2 AC 1\nR1 in g {resistance}\nX1 g 0 gate')
    system.solve()
    held = stack(0.2)
    held.solve()
    analyses = (SmallSignalAnalysis(system, [0.0], [0.0], circuit_drive=drive),
                SmallSignalAnalysis(held, [0.0], [1.0]))
    try:
        node = drive.circuit.netlist.nodes.index('g')
        value = analyses[0].solve(frequency).circuit.x[node]
        admittance = analyses[1].solve(frequency).gate_currents[0]
    finally:
        for analysis in analyses:
            analysis.release()
    expected = 1.0 / (1.0 + resistance * _DEPTH * admittance)
    errors = {'gate_voltage': abs(system.gate_voltages[0] - 0.2), 'gate_phasor': abs(value - expected) / abs(expected)}
    outcome = _scaled(errors, {'gate_voltage': 1e-9, 'gate_phasor': 1e-6})
    outcome['details']['divider'] = abs(expected)   # well below 1: the resistor matters
    return outcome


# ---- transients ----
def _check_bar_step(results_by_name):
    """A uniform n bar (N_D 1e19, exactly G parallel C, semiconductor_small_signal_resistor) behind R = 1 / (G d) with a
    capacitor C1 = C d from its node to ground, the source stepping from 0 to 1 V at t = 0: v(t) = (1 - exp(-t / tau)) /
    2, tau = (C d + C1) / (G d + 1 / R), at 60 fixed steps of tau / 50 by BDF2 and TR-BDF2 (first step backward Euler:
    error ~(h / tau)^2 = 4e-4 of the step), and Kirchhoff."""
    cells, dx, donors = 20, 10e-9, 1e19
    n0 = donors / 2.0 + math.sqrt(donors ** 2 / 4.0 + _N_I ** 2)
    length = (cells - 1) * dx
    conductance = ELEMENTARY_CHARGE * (_MU_N * n0 + _MU_P * _N_I ** 2 / n0) * _HEIGHT / length * _DEPTH
    capacitance = EPS0 * 11.7 * _HEIGHT / length * _DEPTH
    tau = capacitance / conductance   # 2 C d / (2 G d)
    netlist = (f'V1 in 0 PULSE(0 1 0 0 0 1 2)\nR1 in a {1.0 / conductance:.17g}\nC1 a 0 {capacitance:.17g}\n'
               'X1 a 0 right')
    errors = {}
    for scheme in ('bdf2', 'tr_bdf2'):
        system, materials = _system(np.full(cells, dx), np.ones(cells, dtype=bool), tolerance=1e-10)
        system.add_doping(np.full(cells, donors), np.zeros(cells))
        _contacts(system, cells)
        system.set_inputs(materials, np.zeros(cells), _VT)
        drive = _connect(system, netlist)
        drive.time = 0.0
        system.solve()
        integrator = _integrator(system, _fixed_inputs(system, (0.0, 0.0)), scheme, fixed_step=tau / 50.0,
                                 max_step=tau)
        integrator.advance(60 * tau / 50.0)
        times, values, _ = drive.circuit.series('V(a)')
        errors[f'node_{scheme}'] = float(np.max(np.abs(values - 0.5 * (1.0 - np.exp(-times / tau)))) / 0.5)
        errors[f'kirchhoff_{scheme}'] = integrator.record.kirchhoff()
    return _scaled(errors, {name: (1e-6 if name.startswith('kirchhoff') else 2e-3) for name in errors})


def _check_reverse_step(results_by_name):
    """The junction switched from 0 to -0.5 V through 1 kohm (adaptive BDF2, 20 ns, ~20 R C): the charge through the
    resistor against the integral of the depletion capacitance over the voltage (Im Y / omega at 1 MHz of voltage-driven
    analyses at 4 Gauss points; the leakage carries ~1e-6 of it), the final node voltage and Kirchhoff."""
    from .small_signal import SmallSignalAnalysis
    system = _diode()
    drive = _connect(system, 'V1 in 0 PULSE(0 -0.5 1n 0 0 1 2)\nR1 in a 1k\nX1 a 0 anode')
    drive.time = 0.0
    system.solve()
    integrator = _integrator(system, _fixed_inputs(system, (0.0, 0.0)), max_step=1e-9, tolerance=1e-3)
    integrator.advance(2.1e-8)
    times, currents, _ = drive.circuit.series('I(R1)')
    charge = float(np.sum(0.5 * (currents[1:] + currents[:-1]) * np.diff(times)))
    nodes, weights = np.polynomial.legendre.leggauss(4)
    expected = 0.0
    for position, weight in zip(nodes, weights):
        held = _diode((-0.25 + 0.25 * position, 0.0))
        held.solve()
        analysis = SmallSignalAnalysis(held, [1.0, 0.0], [])
        try:
            expected -= 0.25 * weight * analysis.solve(1e6).contact_currents[0].imag / (2.0 * math.pi * 1e6) * _DEPTH
        finally:
            analysis.release()
    _, voltages, _ = drive.circuit.series('V(a)')
    errors = {'charge': abs(charge - expected) / abs(expected), 'final_voltage': abs(voltages[-1] + 0.5) / 0.5,
              'kirchhoff': integrator.record.kirchhoff()}
    outcome = _scaled(errors, {'charge': 0.01, 'final_voltage': 1e-3, 'kirchhoff': 1e-6})
    outcome['details'].update(steps=integrator.accepted_steps, rejected=integrator.rejected_steps, rounds=drive.rounds)
    return outcome


_PN_TEXT = 'a silicon pn row (N_A = N_D = 1e23 1/m^3, 40 cells of 8 nm, 1 um high, 1 mm deep in the circuit)'
# ---- model layer ----
_LOAD, _MODEL_DEPTH, _BIAS = 1e3, 0.01, -1.0


def _photodiode_spec(study, light, source, settings=None):
    """The pn row (two cells high, contacts on the end cells) as a model: anode on `source` behind the load, cathode at
    0 V, uniform generation `light` [1/(m^3 s)], fully modulated."""
    length, height = _CELLS * _DX, 2.0 * _DX
    spec = _strip_model(
        'Self-test: photodiode with its load', (length, height), _DX,
        [_rectangle('p_side', 0.0, 0.5 * length, height), _rectangle('n_side', 0.5 * length, length, height),
         _rectangle('anode_pad', 0.0, _DX, height), _rectangle('cathode_pad', length - _DX, length, height)],
        [FeatureSpec('p_doping', 'doping', ['p_side'], {'acceptors': _DOPING}),
         FeatureSpec('n_doping', 'doping', ['n_side'], {'donors': _DOPING}),
         FeatureSpec('anode', 'ohmic_contact', ['anode_pad'], {'drive': 'circuit'}),
         FeatureSpec('cathode', 'ohmic_contact', ['cathode_pad'], {'voltage': 0.0}),
         FeatureSpec('light', 'generation', ['all'], {'rate': light, 'ac_factor': 1.0}),
         FeatureSpec('receiver', 'external_circuit', [], {'netlist': f'{source}\nRL in a {_LOAD}\nX1 a 0 anode'}),
         FeatureSpec('voltage', 'small_signal_response', [], {'quantity': 'V(a)'}),
         FeatureSpec('current', 'small_signal_response', [], {'quantity': 'anode'}),
         FeatureSpec('node', 'circuit_probe', [], {'quantity': 'V(a)'})],
        extra_settings={'thickness': _MODEL_DEPTH, **(settings or {})})
    return replace(spec, study=study, solver_defaults=cpu_defaults())


def _model_specs():
    response = _photodiode_spec(
        StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequency_start': 1e7, 'frequency_stop': 1e11,
                                                           'n_frequencies': 17, 'log_spacing': True}),
        1e27, f'V1 in 0 {_BIAS}')
    response.derived_values = [DerivedValueSpec('bandwidth', 'bandwidth_3db', [], 'last',
                                                source=f'{_PHYSICS}.voltage')]
    charge = _photodiode_spec(StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 2e-9, 'n_snapshots': 2}), 0.0,
                              f'V1 in 0 PWL(0 0 1p {_BIAS})', {'time_stepping': 'transient', 'time_step': 1e-10})
    return {'response': response, 'charge': charge}


def _check_model(results_by_name):
    """The photodiode model at -1 V behind 1 kohm: load voltage = R x depth x contact current per frequency, the
    bandwidth against 1 / (2 pi R d C) with C = eps h / W of the abrupt junction, as result and as derived value, the
    contact table at the circuit's DC voltage; the charging transient ends at the source voltage; the refusals."""
    from ...model.validate import validate
    checks = SubChecks()
    run = results_by_name['response']
    voltage, current = run.result(_PHYSICS, 'voltage'), run.result(_PHYSICS, 'current')
    phasors, currents = (np.asarray(item['series']['re']) + 1j * np.asarray(item['series']['im'])
                         for item in (voltage, current))
    load = _LOAD * _MODEL_DEPTH
    checks.add('load_line', float(np.max(np.abs(phasors + load * currents) / np.abs(phasors))) < 1e-9)
    built_in = 2.0 * _VT * math.asinh(_DOPING / (2.0 * _N_I))
    width = math.sqrt(4.0 * EPS0 * 11.7 * (built_in - _BIAS - 2.0 * _VT) / (ELEMENTARY_CHARGE * _DOPING))
    limit = width / (2.0 * math.pi * load * EPS0 * 11.7 * 2.0 * _DX)
    checks.add_relative('bandwidth', voltage['bandwidth_3db'], limit, 0.05)
    checks.add_relative('bandwidth_derived_value', float(run.summary()['derived']['bandwidth']),
                        voltage['bandwidth_3db'], 1e-9)
    anode = run.result(_PHYSICS, 'anode')
    expected = _BIAS - load * anode['current']
    checks.add_relative('dc_load_line', anode['voltage'], expected, 1e-6)
    node = results_by_name['charge'].result(_PHYSICS, 'node')
    values = np.asarray(node['values'], dtype=np.float64)
    checks.add('starts_unbiased', abs(values[0]) < 1e-6, float(values[0]))
    checks.add_relative('ends_at_the_source', float(values[-1]), _BIAS, 1e-3)

    def errors(name, change):
        spec = _model_specs()[name]
        change(spec.physics[0])
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    def renamed(physics):
        for feature in physics.features:
            if feature.name == 'receiver':
                feature.params['netlist'] = feature.params['netlist'].replace('X1 a 0 anode', 'X1 a 0 other')

    for name in ('response', 'charge'):
        messages = errors(name, lambda physics: None)
        checks.add(f'{name}_valid', not messages, messages)
    messages = errors('response', lambda physics: physics.settings.pop('thickness'))
    checks.add('no_thickness_refused', any('thickness' in text for text in messages), messages)
    messages = errors('charge', lambda physics: physics.settings.update(time_stepping='quasi_static'))
    checks.add('quasi_static_refused', any('time_stepping' in text for text in messages), messages)
    messages = errors('response', renamed)
    checks.add('unknown_terminal_refused', bool(messages), messages)
    return checks.result(bandwidth=voltage['bandwidth_3db'], closed_form=limit)


CIRCUIT_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_circuit_conductance',
        label='Drift-diffusion: terminal conductances for an external circuit',
        description=(f'CircuitDrive.linearise of {_PN_TEXT} at 0.6 V with generation 1e27 1/(m^3 s): the changes of '
                     'both contact currents per volt on the anode (a driven terminal), per volt on the cathode and for '
                     '1 % '
                     'more generation (prescribed changes) against central differences of solved currents (1e-4 each; '
                     'dV 1e-4 V); the largest error over its own tolerance, mapped onto 1e-9. Tolerances reasoned, not '
                     'calibrated.'),
        specs=lambda: {}, check=_check_conductance),
    SelfTestCase(
        name='semiconductor_circuit_operating_point',
        label='Drift-diffusion: diode behind a resistor',
        description=(f'1 V through 1 kohm into {_PN_TEXT} from a cold start: the diode current x depth against (1 '
                     'V - V_a) / R (1e-5) and the resistor current of the circuit solution (1e-5), the current against '
                     'a voltage-driven solve at V_a (1e-6), the sum of the contact currents (1e-6). '
                     'At 0.05 V with 1 nm cells at the contacts: both contact currents against the collected minority '
                     'carriers + recombination (1e-4), '
                     'the small-signal conductance at 1 mHz against its difference quotient (1e-3) and the voltage '
                     'that current takes from a current source (1e-3 V_T); mapped onto 1e-9. '
                     'Tolerances reasoned, not calibrated.'),
        specs=lambda: {}, check=_check_operating_point),
    SelfTestCase(
        name='semiconductor_circuit_photodiode_response',
        label='Drift-diffusion: photodiode with its load, frequency response',
        description=(f'{_PN_TEXT} at -1 V behind 1 kohm under uniform generation 1e27 1/(m^3 s), the generation '
                     'modulated: the node phasor at 10 MHz, 316 MHz and 10 GHz against -R d I_ph / (1 + R d Y) with Y '
                     'and I_ph of voltage-driven small-signal analyses (1e-5), Kirchhoff (1e-6) and the 3 dB bandwidth '
                     'against 1 / (2 pi R d C) (3 %: 25 frequencies, transit times neglected); mapped onto 1e-9. '
                     'Tolerances reasoned, not calibrated.'),
        specs=lambda: {}, check=_check_photodiode),
    SelfTestCase(
        name='semiconductor_circuit_gate_response',
        label='Drift-diffusion: gate behind a driver resistance',
        description=('A 1D MOS stack (6 nm oxide, 120 nm p silicon N_A 1e24 1/m^3) whose gate hangs on 0.2 V DC, 1 V '
                     'AC through 100 ohm: the gate phasor at 1 GHz against 1 / (1 + R d Y), Y of the voltage-driven '
                     'gate (1e-6), and the DC gate voltage (1e-9 V); mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_gate),
    SelfTestCase(
        name='semiconductor_circuit_rc_step',
        label='Drift-diffusion: transient of a bar in an RC circuit',
        description=('A uniform n bar (exactly G parallel C) with a parallel capacitor behind a resistor, the source '
                     'stepping at t = 0: the node voltage at 60 fixed steps of tau / 50 against its exponential, BDF2 '
                     'and TR-BDF2 (2e-3 of the final value), and Kirchhoff of the terminal currents (1e-6); mapped '
                     'onto 1e-9. Tolerances reasoned, not calibrated.'),
        specs=lambda: {}, check=_check_bar_step),
    SelfTestCase(
        name='semiconductor_circuit_reverse_step',
        label='Drift-diffusion: junction charged through a resistor',
        description=(f'{_PN_TEXT} switched from 0 to -0.5 V through 1 kohm, adaptive BDF2: the charge through the '
                     'resistor against the integral of the small-signal capacitance over the voltage (1 %), the final '
                     'voltage (1e-3) and Kirchhoff (1e-6); mapped onto 1e-9. Tolerances reasoned, not calibrated.'),
        specs=lambda: {}, check=_check_reverse_step),
    SelfTestCase(
        name='semiconductor_circuit_model',
        label='Drift-diffusion: photodiode with its load as a model',
        description=(f'Two model runs of {_PN_TEXT} (two cells high) on an external_circuit: the frequency_response of '
                     'modulated light behind 1 kohm (load line 1e-9; 3 dB bandwidth against 1 / (2 pi R d C) of the '
                     'abrupt junction, 5 %; the bandwidth as a derived value), the transient of its charging from 0 to '
                     '-1 V (end value 1e-3), and the validation errors (no thickness, quasi_static, unknown terminal). '
                     'error = number of failed sub-checks, tolerance 0. Tolerances reasoned, not calibrated.'),
        specs=_model_specs, check=_check_model),
)
