"""Self-tests of the reduced models of a FEM solid (reduced_model.py, reduced_model_export.py, craig_bampton.py;
definition / definition3d register them). The written SPICE text is read by the package's own circuit solver
(core.circuit_transient.ac_sweep), the Verilog-A text by the evaluator of the photonic parts
(photonic_link.selftests_verilog_a.VerilogModule): no circuit simulator takes part. References: the arrays the text was
written from, and exact rods (nu = 0) on a shaking base, under a traction, with piezoelectric electrodes, biased over a
gap, and free between two rigid ends."""
# Tolerances: from the estimates beside them, uncalibrated.
import json
import math
from dataclasses import replace

import numpy as np

from ...core.constants import EPS0
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import FeatureSpec, StudySpec
from . import selftests_electrostatic_bias as gap
from . import selftests_modal_response as rod
from . import selftests_piezo_triangles as piezo

_FEATURE, _COMPONENT = 'reduced_model', 'component_reduction'
_ZETA = 1e-6                 # next to no damping: the closed forms have none
_SLOW = 1e-3                 # x the first resonance: the dynamic part of the response is 1e-6 there


# ---- reading the files ----
def _pins(text) -> tuple:
    """(name, pins) of the one .subckt of the text."""
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith('.subckt'))
    tokens = lines[start].split()[1:]
    for line in lines[start + 1:]:
        if not line.startswith('+'):
            break
        tokens += line[1:].split()
    return tokens[0], tokens[1:]


def _spice(text, frequencies, **volts) -> tuple:
    """({output pin: complex volts (nf,)}, current into pin p (nf,) or None) for the input volts by name ('p': the
    electrode, n at node 0)."""
    from ...core.circuit_transient import ac_sweep
    name, pins = _pins(text)
    outputs = [pin for pin in pins if pin.startswith('u')]
    cards = [f"X1 {' '.join('0' if pin == 'n' else pin for pin in pins)} {name}"]
    cards += [f'R{pin} {pin} 0 1000.0' for pin in outputs]
    cards += [f'V{pin} {pin} 0 AC {float(volts.get(pin, 0.0))!r}' for pin in pins if pin != 'n' and pin not in outputs]
    sweep = ac_sweep(text + '\n'.join(cards) + '\n', np.asarray(frequencies, dtype=np.float64), label='reduced model')
    currents = {key.upper(): value for key, value in sweep['branch_currents'].items()}
    return ({pin: np.asarray(sweep['node_voltages'][pin]) for pin in outputs},
            -np.asarray(currents['I(VP)']) if 'p' in pins else None)


def _verilog(text, frequency, driven) -> tuple:
    """({output: complex volts}, current into the driven pin) per volt at the pin `driven`, every other input at 0."""
    from ...photonic_link.selftests_verilog_a import VerilogModule
    module = VerilogModule(text)
    held = {node: 0.0 for node, direction in module.directions.items() if direction != 'output'}
    volts, current = module.small_signal(module.solve(held), driven, frequency)
    return {node: volts[node] for node, direction in module.directions.items() if direction == 'output'}, current


def _worst(values, expected) -> float:
    values, expected = np.asarray(values), np.asarray(expected)
    return float(np.max(np.abs(values - expected)) / np.max(np.abs(expected)))


# ---- 1. solid_reduced_model_files (no model run): both texts against ReducedModel.response ----
_TEXT_TOLERANCE = 1e-8      # all digits written; the evaluator differentiates linear laws numerically
_TEXT_FREQUENCIES = (3e2, 1.0e5, 2.2e5)


def _model():
    """Two modes, two mechanical inputs, an electrode and two outputs with every coefficient different from 0."""
    from .reduced_model import ReducedModel
    return ReducedModel(
        numbers=np.array([1, 3]), omega=2.0 * math.pi * np.array([1e5, 2.4e5]), damping=np.array([0.01, 0.03]),
        masses=np.array([2e-11, 1.5e-11]), inputs=('acceleration', 'loads'),
        forces=np.array([[-2.2e-11, 3e-7], [0.9e-11, 2e-7]]),
        outputs=[('u1_x', 'x', (0.0, 0.0)), ('u1_y', 'y', (0.0, 0.0))], shapes=np.array([[0.7, -0.2], [0.1, 0.9]]),
        residual=np.array([[1e-14, 2e-9], [-3e-14, 4e-9]]),
        left_out={'acceleration': 7e5, 'loads': 6e5, 'voltage': 5e5},
        direction=(1.0, 0.0), charges=np.array([3e-8, -5e-8]), residual_voltage=np.array([2e-12, -1e-12]),
        residual_charge=np.array([4e-19, -6e-15]), static_capacitance=3.1e-15, capacitance=2.9e-15)


def _check_files(results_by_name):
    from .reduced_model_export import spice_subckt, verilog_a_module
    checks, model = SubChecks(), _model()
    metre, unit = 2e-9, 5.0
    spice = spice_subckt(model, 'plate', metre, unit)
    module = verilog_a_module(model, 'plate', metre, unit)
    checks.add('linear elements only', all(line[0] in 'RLCEFGVrlcefgv.*+' for line in spice.splitlines()))
    checks.add('ascii', spice.isascii() and module.isascii())
    a, b, c, d = model.state_space()
    for name, pin, size in (('acceleration', 'acceleration', unit), ('loads', 'loads', 1.0), ('voltage', 'p', 1.0)):
        exact = model.response(_TEXT_FREQUENCIES, **{name: size})
        volts, current = _spice(spice, _TEXT_FREQUENCIES, **{pin: 1.0})
        checks.add_error(f'spice, {name}: displacement',
                         _worst(np.stack([volts['u1_x'], volts['u1_y']], axis=1) * metre, exact['displacement']),
                         _TEXT_TOLERANCE)
        checks.add_error(f'spice, {name}: current', _worst(current, exact['current']), _TEXT_TOLERANCE)
        outputs, currents, states = [], [], []
        column = {'acceleration': 0, 'loads': 1, 'voltage': 2}[name]
        for frequency in _TEXT_FREQUENCIES:
            out, entering = _verilog(module, frequency, pin)
            outputs.append([out['u1_x'], out['u1_y']])
            currents.append(entering)
            states.append(size * (c @ np.linalg.solve(2j * math.pi * frequency * np.eye(4) - a, b) + d)[:, column])
        checks.add_error(f'verilog-a, {name}: displacement',
                         _worst(np.array(outputs) * metre, exact['displacement']), _TEXT_TOLERANCE)
        if name == 'voltage':   # the evaluator gives the current of the driven pin only
            checks.add_error('verilog-a: current', _worst(currents, exact['current']), _TEXT_TOLERANCE)
        states = np.array(states)
        checks.add_error(f'state space, {name}', max(_worst(states[:, :2], exact['displacement']),
                                                     _worst(states[:, 2], exact['charge'])), _TEXT_TOLERANCE)
    conductance = np.real(model.response(np.linspace(1e4, 5e5, 200), voltage=1.0)['current'])
    checks.add('passive port', bool(np.all(conductance >= 0.0)), value=float(conductance.min()))
    checks.add_raises('a word of the language as a name', lambda: verilog_a_module(model, 'transition'))
    checks.add_raises('a node as a name', lambda: verilog_a_module(model, 'y1'))
    checks.add_raises('a coefficient that is not finite',
                      lambda: spice_subckt(replace(model, capacitance=math.nan), 'plate'))
    checks.add_raises('an input the model lacks', lambda: model.response([1.0], torque=1.0))
    return checks.result()


# ---- 2. solid_reduced_model_bar: the rod of selftests_modal_response, two modes kept ----
# Tip relative to the base: -a / w^2 (1 / cos(k L) - 1), at rest -rho a L^2 / (2 E); under the traction T: T tan(k L) /
# (E k), at rest T L / E. Two modes alone would miss 10 % of the traction's static value. At half the first resonance
# the left-out modes (from 5 f1 on) are off by (0.5 / 5)^2 of these 10 %: 1e-3; for the base (shares 1 / n^3) 1e-4.
_TRACTION, _METRE, _DEPTH = 1e6, 1e-9, 2e-3
_STATIC_TOLERANCE = 1e-5
_DYNAMIC_TOLERANCE = 2e-3
_SHARES = (_SLOW, 0.5)


def _along(axis):
    return {f'direction_{name}': float(name == axis) for name in 'xy'}


def _bar_specs():
    common = {'damping_ratio': _ZETA, 'use_loads': True, 'points': [list(rod._BAR_TIP)], 'displacement_scale': _METRE,
              'depth': _DEPTH, **_along('y')}
    return {'run': rod._bar_spec('reduced model of a bar', [
        FeatureSpec('push', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _TRACTION}),
        FeatureSpec('chip', _FEATURE, [], common),
        FeatureSpec('chip_va', _FEATURE, [], {**common, 'file_format': 'verilog_a'})],
        EIGENFREQUENCY_STUDY, {'n_resonances': 2})}


def _check_bar(results_by_name):
    checks, results = SubChecks(), results_by_name['run']
    table, module = results.result(rod._PHYSICS, 'chip'), results.result(rod._PHYSICS, 'chip_va')
    checks.add_relative('modal mass', table['rows'][0][3], 0.5 * rod._BAR_MASS * _DEPTH, 1e-4)
    checks.add_relative('participation factor', abs(table['rows'][0][5]), 4.0 / math.pi, 1e-4)
    checks.add('file names', (table['export_file'], module['export_file']) == ('chip.sub', 'chip_va.va'))
    checks.add('the left-out modes start at 5 f1', table['left_out_frequency'] >= 0.99 * 5.0 * rod._BAR_F1,
               value=float(table['left_out_frequency']))
    frequencies = np.array(_SHARES) * rod._BAR_F1
    omega = 2.0 * math.pi * frequencies
    phase = omega * rod._BAR_LENGTH / rod._SPEED
    exact = {'acceleration': -(1.0 / np.cos(phase) - 1.0) / omega ** 2,
             'loads': _TRACTION * rod._BAR_LENGTH * np.tan(phase) / (phase * rod._YOUNGS)}
    exact['acceleration'][0] = -rod._DENSITY * rod._BAR_LENGTH ** 2 / (2.0 * rod._YOUNGS)   # no digits in 1 / cos - 1
    for name, expected in exact.items():
        tip = _spice(table['export_text'], frequencies, **{name: 1.0})[0]['u1_y'] * _METRE
        written = [_verilog(module['export_text'], frequency, name)[0]['u1_y'] * _METRE for frequency in frequencies]
        for index, tolerance in enumerate((_STATIC_TOLERANCE, _DYNAMIC_TOLERANCE)):
            where = f'{name} at {_SHARES[index]:g} f1'
            checks.add_error(f'spice, {where}', abs(tip[index] / expected[index] - 1.0), tolerance,
                             value=float(tip[index].real), expected=float(expected[index]))
            checks.add_error(f'verilog-a, {where}', abs(written[index] / expected[index] - 1.0), tolerance)
    return checks.result()


# ---- 3. solid_reduced_model_piezo: the bar of selftests_piezo_triangles, two modes kept ----
# Bar fixed at x = 0, voltage at x = L: C(w) = (eps W / L) / (1 - k_t^2 tan(x) / x), x = w L / v_D, at rest (eps + e^2 /
# c) W / L; at rest the tip moves by -e / c per volt, and the shorted bar on a base with the acceleration a carries Q =
# e rho a L W / (2 c). The left-out modes hold a few per cent of the motional part: 1e-3 at 0.4 of the first resonance.
_PIEZO_STATIC, _PIEZO_DYNAMIC = 1e-5, 1e-3


def _piezo_specs():
    return {'run': piezo._bar_spec(
        'reduced model of a piezoelectric bar', StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}),
        [FeatureSpec('anchor', 'roller', ['x_lo']), piezo._electrode('ground', 'x_lo'),
         piezo._electrode('drive', 'x_hi'), FeatureSpec(piezo._TABLE, 'resonance_table'),
         FeatureSpec('chip', _FEATURE, [], {
             'damping_ratio': _ZETA, 'electrode': 'drive', 'displacement_scale': _METRE,
             'points': [[piezo._LENGTH, 0.5 * piezo._WIDTH]], **_along('x')})])}


def _check_piezo(results_by_name):
    checks, table = SubChecks(), results_by_name['run'].result(piezo._SOLID, 'chip')
    first = float(table['rows'][0][1])
    frequencies = np.array([_SLOW, 0.4]) * first
    root = 2.0 * math.pi * frequencies * piezo._LENGTH / piezo._SPEED
    capacitance = piezo._EPS * piezo._WIDTH / piezo._LENGTH / (1.0 - piezo._COUPLING * np.tan(root) / root)
    checks.add_relative('static capacitance', table['static_capacitance'],
                        (piezo._EPS + piezo._PIEZO ** 2 / piezo._YOUNGS) * piezo._WIDTH / piezo._LENGTH, _PIEZO_STATIC)
    volts, current = _spice(table['export_text'], frequencies, p=1.0)
    for index, tolerance in enumerate((_PIEZO_STATIC, _PIEZO_DYNAMIC)):
        measured = current[index] / (2j * math.pi * frequencies[index])
        checks.add_error(f'capacitance at {frequencies[index]:.4g} Hz', abs(measured / capacitance[index] - 1.0),
                         tolerance, value=float(measured.real), expected=float(capacitance[index]))
    checks.add_relative('tip per volt at rest', volts['u1_x'][0].real * _METRE, -piezo._PIEZO / piezo._YOUNGS,
                        _PIEZO_STATIC)
    volts, current = _spice(table['export_text'], frequencies, acceleration=1.0)
    charge = piezo._PIEZO * piezo._DENSITY * piezo._LENGTH * piezo._WIDTH / (2.0 * piezo._YOUNGS)
    checks.add_relative('charge per base acceleration', (current[0] / (2j * math.pi * frequencies[0])).real, charge,
                        _PIEZO_STATIC)
    return checks.result()


# ---- 4. solid_reduced_model_transducer: the biased slab of selftests_electrostatic_bias, one mode kept ----
# Y / (j w) = W (C_0 + eta^2 / (E kappa cot(kappa h) - K_e)), kappa = w sqrt(rho / E). At a third of the resonance the
# modes from three times its frequency on, a tenth of the motional part, are off by about 1 % of their share.
_BIAS_STATIC, _BIAS_DYNAMIC = 1e-4, 2e-3   # static: the equilibrium of the bias


def _transducer_specs():
    spec = gap._eigen_spec('reduced model of a biased slab', 'constant_voltage')
    solid = next(physics for physics in spec.physics if physics.name == gap._SOLID)
    solid.features = [*solid.features, FeatureSpec('chip', _FEATURE, [], {
        'damping_ratio': _ZETA, 'electrode': 'electrode', 'base_acceleration': False})]
    return {'run': spec}


def _check_transducer(results_by_name):
    checks, table = SubChecks(), results_by_name['run'].result(gap._SOLID, 'chip')
    eta, softening, capacitance = gap._branch(gap._VOLTAGE)
    frequencies = np.array([_SLOW, 1.0 / 3.0]) * float(table['rows'][0][1])
    kappa = 2.0 * math.pi * frequencies * math.sqrt(gap._DENSITY / gap._YOUNGS)
    dynamic = gap._YOUNGS * kappa / np.tan(kappa * gap._HEIGHT) - softening
    expected = gap._WIDTH * (capacitance + eta ** 2 / dynamic)
    _, current = _spice(table['export_text'], frequencies, p=1.0)
    for index, tolerance in enumerate((_BIAS_STATIC, _BIAS_DYNAMIC)):
        measured = current[index] / (2j * math.pi * frequencies[index])
        checks.add_error(f'capacitance at {frequencies[index]:.4g} Hz', abs(measured / expected[index] - 1.0),
                         tolerance, value=float(measured.real), expected=float(expected[index]))
    checks.add_bound('residual capacitance above that of the held slab', table['residual_capacitance'],
                     gap._WIDTH * capacitance * (1.0 - _BIAS_STATIC), at_least=True)
    checks.add('plain gap below the biased one', EPS0 / gap._GAP < capacitance)
    return checks.result()


# ---- 5. / 6. component reduction of a free rod between two rigid ends ----
# Static stiffness between the ends E A / L (a linear field), no force under any rigid motion of both ends together, the
# mass rho V along the axis, the first free longitudinal frequency c / (2 L). The longitudinal part of the basis is a
# linear field and sines: with the sines up to the sixth, all below 1.5 MHz and among the 20 lowest fixed-interface
# modes of the 2D bar (counted by hand), the frequency is 4e-4 too high (computed), with the fourth 1e-3.
_EXACT = 1e-6
_ROD_TOLERANCE = 1.5e-3
_MODES_TOLERANCE = 1e-2     # bending modes: rigid ends and truncation, a guess
_MATCH = 0.99
_BOX = (1e-3, 1e-3, 5e-3)


def _component_spec():
    return {'run': rod._spec('component reduction of a free bar', 2, rod._BAR, [
        FeatureSpec('part', _COMPONENT, ['y_lo', 'y_hi'], {'n_modes': 20, 'points': [[0.0, 0.5 * rod._BAR_LENGTH]]})],
        0.5 * rod._BAR[0], EIGENFREQUENCY_STUDY, {'n_resonances': 3}, {'target_frequency': 2.0 * rod._BAR_F1 * 0.98})}


def _component_spec_3d():
    return {'run': rod._spec('component reduction of a free box', 3, _BOX, [
        FeatureSpec('part', _COMPONENT, ['z_lo', 'z_hi'], {'n_modes': 12})],
        _BOX[0], EIGENFREQUENCY_STUDY, {'n_resonances': 2}, {'target_frequency': 2e5})}


def _check_component(results, axis, area, length) -> SubChecks:
    """The checks both rods share; `axis` along the rod."""
    checks, table = SubChecks(), results.result(rod._PHYSICS, 'part')
    data = json.loads(table['export_text'])
    stiffness, mass, names = np.array(data['stiffness']), np.array(data['mass']), data['dofs']
    ends = [names.index(f'{axis}_{side}_{axis}') for side in ('lo', 'hi')]
    checks.add_error('E A / L between the ends', _worst(stiffness[np.ix_(ends, ends)],
                                                       rod._YOUNGS * area / length * np.array([[1, -1], [-1, 1]])),
                     _EXACT)
    checks.add_relative('mass along the rod', mass[np.ix_(ends, ends)].sum(), rod._DENSITY * area * length, _EXACT)
    # rigid motions: a turn about the lower end's centre moves the upper centre by e x r, r = L along the rod
    letters = 'xyz' if axis == 'z' else 'xy'
    along = np.array([float(letter == axis) for letter in 'xyz'])
    motions = []
    for letter in letters:
        motion = np.zeros(len(names))
        motion[[names.index(f'{axis}_{side}_{letter}') for side in ('lo', 'hi')]] = 1.0
        motions.append(motion)
    for turn in (letters if axis == 'z' else 'z'):
        motion = np.zeros(len(names))
        motion[[names.index(f'{axis}_{side}_r{turn}') for side in ('lo', 'hi')]] = 1.0
        shift = np.cross(np.array([float(letter == turn) for letter in 'xyz']), length * along)
        for letter in letters:
            motion[names.index(f'{axis}_hi_{letter}')] += shift['xyz'.index(letter)]
        motions.append(motion)
    motions = np.array(motions).T
    # against sqrt(K_ii) sum_j sqrt(K_jj) |m_j|, the bound of a positive matrix: rows that vanish by symmetry hold
    # round-off only and have no scale of their own
    scale = np.sqrt(np.diag(stiffness))
    force = np.abs(stiffness @ motions) / np.outer(scale, scale @ np.abs(motions))
    checks.add_error('no force under rigid motions', np.max(force), _EXACT)
    differences = np.array([[row[3], row[4]] for row in table['rows']], dtype=np.float64)
    checks.add_error('modes of the study', np.max(np.abs(differences[:, 0])), _MODES_TOLERANCE)
    checks.add_bound('shapes of the study', differences[:, 1].min(), _MATCH, at_least=True)
    return checks


def _check_component_2d(results_by_name):
    checks = _check_component(results_by_name['run'], 'y', rod._BAR[0], rod._BAR_LENGTH)
    table = results_by_name['run'].result(rod._PHYSICS, 'part')
    exact = rod._SPEED / (2.0 * rod._BAR_LENGTH)
    row = min(table['rows'], key=lambda entry: abs(entry[1] / exact - 1.0))
    checks.add_relative('free longitudinal frequency', row[2], exact, _ROD_TOLERANCE)
    data = json.loads(table['export_text'])
    middle = np.array(data['recovery'])[1, [data['dofs'].index(name) for name in ('y_lo_y', 'y_hi_y')]]
    checks.add_error('recovery at the middle', np.max(np.abs(middle - 0.5)), _EXACT)
    return checks.result()


def _check_component_3d(results_by_name):
    return _check_component(results_by_name['run'], 'z', _BOX[0] * _BOX[1], _BOX[2]).result()


REDUCED_MODEL_CASES_2D = (
    SelfTestCase(
        'solid_reduced_model_files', 'Reduced model: SPICE and Verilog-A text',
        'No model run: a two-mode model with two mechanical inputs and an electrode, written as a SPICE subcircuit and '
        'as a Verilog-A module, read back by the own circuit solver and the own small evaluator (no circuit '
        'simulator): displacements and electrode current of every input at three frequencies equal the closed '
        'frequency response and the state-space matrices (1e-8); reserved names and non-finite values are refused.',
        specs=no_runs, check=_check_files),
    SelfTestCase(
        'solid_reduced_model_bar', 'Reduced model of a bar on a shaking base and under a traction',
        'Two modes and the static part of the others of a 1D rod: both files give the exact tip displacement at rest '
        '(1e-5; two modes alone miss 10 % under the traction) and at half the first resonance (2e-3). Tolerances '
        'reasoned, not calibrated.',
        specs=_bar_specs, check=_check_bar),
    SelfTestCase(
        'solid_reduced_model_piezo', 'Reduced model of a piezoelectric bar: capacitance of the port',
        'Two modes of a piezoelectric rod: static capacitance (eps + e^2 / c) W / L, capacitance at 0.4 of the first '
        'resonance (eps W / L) / (1 - k_t^2 tan x / x), tip displacement per volt and charge per base acceleration, '
        'read from the SPICE file. Tolerances reasoned, not calibrated.',
        specs=_piezo_specs, check=_check_piezo),
    SelfTestCase(
        'solid_reduced_model_transducer', 'Reduced model of a biased slab over a gap',
        'One mode of the slab about its bias voltage: capacitance of the electrode at rest and at a third of the '
        'softened resonance against C_0 + eta^2 / dynamic stiffness, read from the SPICE file. Tolerances reasoned, '
        'not calibrated.',
        specs=_transducer_specs, check=_check_transducer),
    SelfTestCase(
        'solid_component_reduction_bar', 'Craig-Bampton matrices of a free bar (2D)',
        'Bar free but for two rigid interface ends: stiffness E A / L, no force under rigid motions, mass, the first '
        'free longitudinal frequency c / (2 L) (1.5e-3) and the modes of the study near it. Tolerances reasoned, not '
        'calibrated.',
        specs=_component_spec, check=_check_component_2d))
REDUCED_MODEL_CASES_3D = (
    SelfTestCase(
        'solid_fem3d_component_reduction_box', 'Craig-Bampton matrices of a free box (3D)',
        'Box a x a x 5 a on tetrahedra (one P2 cell across) with two rigid ends: stiffness E A / L, no force under the '
        'six rigid motions, mass, and the two lowest modes of the study near the target against the reduced ones '
        '(1 %). Tolerances reasoned, not calibrated.',
        specs=_component_spec_3d, check=_check_component_3d),)
