"""Self-tests of the winding capacitance (winding_capacitance.py, features winding_capacitance and
winding_capacitance_matrix of magnetic_fields_ac_3d) on builtin Kuhn tetrahedra: a two-layer square ring around a
conducting square core, both as high as the window (no end effects), so that the part of the outside energy that depends
on the reference potential is the plate capacitor of a square annulus; and that ring around a one-layer ring in place of
the core, around a smaller core. Specs built fresh; registered by definition_ac3d."""
import math

import numpy as np

from ...core.constants import EPS0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_3d import _box
from .selftests_ac_fem3d import _ac_spec, complex_result, result_impedance

_MAGNETIC = 'magnetic'
_CELL = 1e-3                # m, Kuhn cubes: the core gap, the winding build and the air around it are one cell each
_CORE_CELLS = 8             # side of the core of the closed-form runs
_SMALL_CORE_CELLS = 2       # ... of the half / full pair
_FREQUENCY = 3e7            # Hz: about a third of the self-resonance
_CORE_SIGMA = 10.0          # S/m: an equipotential (sigma / (omega eps0) ~ 6e3), skin depth 29 mm
_LAYERS, _TURNS_PER_LAYER = 2, 4      # turns per layer and cell of height
_WIRE = {'wire_diameter': 2e-4, 'insulation_thickness': 2e-5, 'insulation_permittivity': 3.5,
         'layer_insulation': 1e-4, 'layer_insulation_permittivity': 3.0}
_POTTING = 2.0              # eps_dc of the winding object: between the wires
_NETLIST = 'V1 a 0 AC 1\nR1 a b 50\nX1 b 0 coil'
_SERIES = 50.0              # Ohm, R1
# A square corner of the gap counts 1 - 2 ln 2 / pi = 0.559 squares (conformal map), one quadratic cell somewhat more:
# the four corners are 6.5 % of the total, a bilinear corner (1 square each) would be 5 % too high
_PLATE_TOLERANCE = 4e-2
_INSIDE_TOLERANCE = 1e-6    # closed form against a fine midpoint sum of the same flux tubes, exact flat-sided areas
_IDENTITY_TOLERANCE = 1e-8  # one linear system twice, circuit and terminal algebra
_HALF_TOLERANCE = 3e-2      # half vs full winding: other tetrahedra
_SECOND_CORE_CELLS = 4      # core inside the one-layer ring (hole 6 cells wide, gap one cell)
_SECOND_TURNS = 4
_PAIR_NETLIST = 'V1 a 0 AC 1\nR1 a b 50\nX1 b 0 coil\nX2 c d secondary\nR2 c d 50'   # c, d: no ground of their own


def _spec(surroundings, terminal='start', core_cells=_CORE_CELLS, height=1, half=False, circuit=False, matrix=False):
    """The ring (core, gap 1, winding 1, air 1 cells) in a window `height` cells high; half: the upper half of a
    winding of twice the height, symmetry on z_lo; circuit: driven through _NETLIST; matrix: with the capacitance matrix
    of its two terminals."""
    side = core_cells + 6

    def block(name, margin):
        return _box(name, (margin * _CELL, margin * _CELL, 0.0),
                    ((side - margin) * _CELL, (side - margin) * _CELL, height * _CELL))

    features = [
        FeatureSpec('capacitor', 'winding_capacitance', [],
                    {'coil': 'coil', 'layers': _LAYERS, 'surroundings': surroundings, 'grounded_terminal': terminal,
                     **_WIRE}),
        FeatureSpec('coil', 'coil', ['winding'], {'axis': 'z', 'turns': _LAYERS * _TURNS_PER_LAYER * height,
                                                  'drive': 'circuit' if circuit else 'current'}),
        FeatureSpec('ends', 'perfect_magnetic_conductor', ['z_hi'] if half else ['z_lo', 'z_hi'])]
    if half:
        features.append(FeatureSpec('middle', 'symmetry', ['z_lo']))
    if circuit:
        features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _NETLIST}))
    if matrix:
        features.append(FeatureSpec('matrix', 'winding_capacitance_matrix', [], {'surroundings': surroundings}))
    return _ac_spec(f'3D winding capacitance: two-layer ring, core {surroundings}', (side * _CELL, side * _CELL,
                                                                                    height * _CELL),
                    features, _CELL,
                    materials=[MaterialSpec('core', properties={'sigma_dc': _CORE_SIGMA}, selection=['core']),
                               MaterialSpec('potting', properties={'eps_dc': _POTTING}, selection=['winding'])],
                    geometry=[block('core', 3), block('outer', 1), block('inner', 2),
                              GeometrySpec('winding', 'difference', {'base': 'outer', 'subtract': ['inner']})],
                    settings={'discretization': 'quadratic', 'frequency': _FREQUENCY})


def _runs():
    return {'start': _spec('grounded', 'start'), 'end': _spec('grounded', 'end'), 'none': _spec('grounded', 'none'),
            'circuit': _spec('floating', circuit=True),
            'full': _spec('grounded', core_cells=_SMALL_CORE_CELLS, height=2),
            'half': _spec('grounded', core_cells=_SMALL_CORE_CELLS, half=True)}


def _pair_spec(circuit):
    """The two-layer ring 'coil' around the one-layer ring 'secondary' (from the core's outline inwards) around a
    conducting core, one cell high, each gap and build one cell; the matrices of both coils with the core floating
    ('floating', the one a circuit takes) and grounded; circuit: driven through _PAIR_NETLIST, else 1 A each and the
    impedance matrix. The secondary's current enters at the end of its wire."""
    side = _CORE_CELLS + 6

    def block(name, margin):
        return _box(name, (margin * _CELL, margin * _CELL, 0.0), ((side - margin) * _CELL, (side - margin) * _CELL,
                                                                  _CELL))

    drive = 'circuit' if circuit else 'current'
    features = [
        FeatureSpec('capacitor', 'winding_capacitance', [],
                    {'coil': 'coil', 'layers': _LAYERS, 'surroundings': 'grounded', **_WIRE}),
        FeatureSpec('second', 'winding_capacitance', [],
                    {'coil': 'secondary', 'layers': 1, 'positive_terminal': 'end', **_WIRE}),
        FeatureSpec('floating', 'winding_capacitance_matrix', [], {}),
        FeatureSpec('grounded', 'winding_capacitance_matrix', [], {'surroundings': 'grounded', 'in_circuit': False}),
        FeatureSpec('coil', 'coil', ['winding'], {'axis': 'z', 'turns': _LAYERS * _TURNS_PER_LAYER, 'drive': drive}),
        FeatureSpec('secondary', 'coil', ['ring'], {'axis': 'z', 'turns': _SECOND_TURNS, 'drive': drive}),
        FeatureSpec('ends', 'perfect_magnetic_conductor', ['z_lo', 'z_hi']),
        FeatureSpec('circuit', 'external_circuit', [], {'netlist': _PAIR_NETLIST}) if circuit else
        FeatureSpec('impedance', 'impedance_matrix', [], {})]
    return _ac_spec(f"3D winding capacitance matrix: two rings, drive {drive}", (side * _CELL, side * _CELL, _CELL),
                    features, _CELL,
                    materials=[MaterialSpec('core', properties={'sigma_dc': _CORE_SIGMA}, selection=['core']),
                               MaterialSpec('potting', properties={'eps_dc': _POTTING}, selection=['winding'])],
                    geometry=[block('core', (side - _SECOND_CORE_CELLS) // 2), block('outer', 1), block('inner', 2),
                              GeometrySpec('winding', 'difference', {'base': 'outer', 'subtract': ['inner']}),
                              block('ring_outer', 3), block('ring_inner', 4),
                              GeometrySpec('ring', 'difference', {'base': 'ring_outer', 'subtract': ['ring_inner']})],
                    settings={'discretization': 'quadratic', 'frequency': _FREQUENCY})


def _matrix_runs():
    return {'pair': _pair_spec(False), 'transformer': _pair_spec(True),
            'half': _spec('grounded', core_cells=_SMALL_CORE_CELLS, half=True, matrix=True)}


def _facing(spacing_excess):
    """Capacitance per length of two facing wires: the flux tubes over +-45 deg summed (midpoint rule), each through
    the length D (1 - cos theta) + spacing_excess of potting and both enamels; spacing_excess [m] of potting."""
    diameter = _WIRE['wire_diameter']
    outer = diameter + 2.0 * _WIRE['insulation_thickness']
    count = 2000
    step = 0.5 * math.pi / count
    total = 0.0
    for index in range(count):
        angle = -0.25 * math.pi + (index + 0.5) * step
        potting = (outer * (1.0 - math.cos(angle)) + spacing_excess) / (_POTTING * 0.5 * outer * step)
        enamel = 2.0 * math.log(outer / diameter) / (_WIRE['insulation_permittivity'] * step)
        total += EPS0 / (potting + enamel)
    return total


def _inside(core_cells, height):
    """C between the turns of the ring of `height` cells: per layer height x _TURNS_PER_LAYER - 1 turn gaps at 1 /
    turns^2 and the two layers' facing turns at the mean square 1 / 3 of a voltage rising from 0 to 1."""
    outer = _WIRE['wire_diameter'] + 2.0 * _WIRE['insulation_thickness']
    per_layer = _TURNS_PER_LAYER * height
    lengths = [4.0 * (core_cells + 2 + 2.0 * depth) * _CELL for depth in (0.25, 0.5, 0.75)]   # of a turn at the depth
    turn = _facing(_CELL / _TURNS_PER_LAYER - outer) * (lengths[0] + lengths[2]) * (per_layer - 1) / (
        _LAYERS * per_layer) ** 2
    film = _WIRE['layer_insulation']
    excess = _CELL / _LAYERS - outer - film + film * _POTTING / _WIRE['layer_insulation_permittivity']
    return turn + _facing(excess) * lengths[1] * per_layer / 3.0


def _plate(core_cells):
    """Capacitance [F] of the gap of one cell around a square of core_cells, one cell high."""
    return EPS0 * _CELL * (4.0 * core_cells + 4.0 * (1.0 - 2.0 * math.log(2.0) / math.pi))


def _check(results_by_name):
    """The inside part against the flux-tube sum; the outside energy as a function of the reference potential, D c^2 / 2
    about the free one, D the annulus' plate capacitance: the inner layer's mean voltage is 1 / 4 (start at 0) or - 3 /
    4 (end at 0) of V; no net charge on the winding = none on the core; terminal quantities, the circuit and the half
    model."""
    checks = SubChecks()
    results = {run: item.result(_MAGNETIC, 'capacitor') for run, item in results_by_name.items()}
    coils = {run: item.result(_MAGNETIC, 'coil') for run, item in results_by_name.items()}
    outside = {run: float(result['outside_capacitance']) for run, result in results.items()}
    checks.add_relative('inside', results['start']['inside_capacitance'], _inside(_CORE_CELLS, 1), _INSIDE_TOLERANCE)
    plate = _plate(_CORE_CELLS)
    checks.add_relative('start_grounded', outside['start'] - outside['none'], plate / 16.0, _PLATE_TOLERANCE)
    checks.add_relative('end_grounded', outside['end'] - outside['none'], plate * 9.0 / 16.0, _PLATE_TOLERANCE)
    checks.add_relative('floating_core', outside['circuit'], outside['none'], _IDENTITY_TOLERANCE)
    # terminals: the winding impedance with C in parallel
    omega = 2.0 * math.pi * _FREQUENCY
    capacitance = float(results['none']['capacitance'])
    winding = result_impedance(coils['none'])
    terminal = complex(float(results['none']['terminal_resistance']),
                       omega * float(results['none']['terminal_inductance']))
    expected = winding / (1.0 + 1j * omega * capacitance * winding)
    checks.add_error('terminal_impedance', abs(terminal - expected) / abs(expected), _IDENTITY_TOLERANCE)
    checks.add_relative('self_resonance', results['none']['self_resonance'],
                        1.0 / (2.0 * math.pi * math.sqrt(winding.imag / omega * capacitance)), _IDENTITY_TOLERANCE)
    # circuit: 1 V through R1 into the same terminals; the X element carries the winding's share
    source = 1.0 / (_SERIES + expected)
    for name, value, wanted in (('circuit_terminal_current', complex_result(results['circuit'], 'terminal_current'),
                                 source),
                                ('circuit_winding_current', complex_result(coils['circuit'], 'current'),
                                 source * expected / winding)):
        checks.add_error(name, abs(value - wanted) / abs(wanted), _IDENTITY_TOLERANCE)
    # half model
    checks.add_relative('half_inside', results['half']['inside_capacitance'], _inside(_SMALL_CORE_CELLS, 2),
                        _INSIDE_TOLERANCE)
    checks.add_relative('half_outside', outside['half'], outside['full'], _HALF_TOLERANCE)
    checks.add_relative('half_self_resonance', results['half']['self_resonance'], results['full']['self_resonance'],
                        _HALF_TOLERANCE)
    return checks.result(capacitances={run: float(result['capacitance']) for run, result in results.items()},
                         self_resonance=float(results['none']['self_resonance']))


def _pair_currents(matrix, impedance):
    """(I_coil, I_secondary) of _PAIR_NETLIST from the Maxwell matrix [F] (coil start / end, secondary start / end) and
    the impedance matrix [Ohm] of the two windings: Kirchhoff at b, c, d and the two windings' voltages; b = coil start
    (its end at 0), c = secondary end, d = its start."""
    admittance = 2j * math.pi * _FREQUENCY * matrix[[0, 3, 2]][:, [0, 3, 2]]
    system = np.zeros((5, 5), dtype=np.complex128)   # v_b, v_c, v_d, I_coil, I_secondary
    system[:3, :3] = admittance
    system[0, 0] += 1.0 / _SERIES
    system[1:3, 1:3] += np.array([[1.0, -1.0], [-1.0, 1.0]]) / _SERIES
    system[:3, 3:] = [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    system[3:, :3] = system[:3, 3:].T
    system[3:, 3:] = -impedance
    return np.linalg.solve(system, np.array([1.0 / _SERIES, 0.0, 0.0, 0.0, 0.0]))[3:]


def _check_matrix(results_by_name):
    """Symmetry, row sums and shielding; the gap capacitors; the share of each end of the two-layer coil (its inner
    layer lies at 1 / 4 of the voltage on average); the self capacitances and the half model from the matrices; the
    network in the circuit against Kirchhoff's laws written out."""
    checks = SubChecks()
    pair = results_by_name['pair']
    results = {name: pair.result(_MAGNETIC, name) for name in ('floating', 'grounded', 'capacitor', 'second',
                                                               'impedance')}
    floating, grounded = (np.asarray(results[name]['capacitance_matrix'], dtype=np.float64)
                          for name in ('floating', 'grounded'))
    scale = float(np.abs(floating).max())
    checks.add_error('symmetry', max(np.abs(matrix - matrix.T).max() for matrix in (floating, grounded)) / scale,
                     _IDENTITY_TOLERANCE)
    checks.add_error('floating_row_sums', np.abs(floating.sum(axis=1)).max() / scale, _IDENTITY_TOLERANCE)
    plate = _plate(_CORE_CELLS)
    checks.add_error('shielded_from_core', abs(float(results['grounded']['coil_ground'])) / plate, _IDENTITY_TOLERANCE)
    checks.add_relative('coil_to_secondary', results['floating']['coil_secondary'], plate, _PLATE_TOLERANCE)
    checks.add_relative('secondary_to_core', results['grounded']['secondary_ground'], _plate(_SECOND_CORE_CELLS),
                        _PLATE_TOLERANCE)
    checks.add_relative('coil_start_share', -floating[0, 2:].sum(), 0.75 * plate, _PLATE_TOLERANCE)
    checks.add_relative('coil_end_share', -floating[1, 2:].sum(), 0.25 * plate, _PLATE_TOLERANCE)
    ends = np.array([-1.0, 1.0])
    alignment = -float(ends @ floating[:2, 2:] @ ends)
    checks.add('same_ends_face', alignment > 0.0, alignment)   # both wound upwards in the facing layers
    # the self capacitances: the other winding at 0 V, or free of charge at one potential
    checks.add_relative('grounded_self', grounded[1, 1], results['capacitor']['capacitance'], _IDENTITY_TOLERANCE)
    coupling, joined = float(floating[3, :2].sum()), float(floating[:2, :2].sum())
    checks.add_relative('floating_self', floating[3, 3] - coupling ** 2 / joined, results['second']['capacitance'],
                        _IDENTITY_TOLERANCE)
    half = results_by_name['half']
    checks.add_relative('half_self', np.asarray(half.result(_MAGNETIC, 'matrix')['capacitance_matrix'])[1][1],
                        half.result(_MAGNETIC, 'capacitor')['capacitance'], _IDENTITY_TOLERANCE)
    # the circuit
    order = [list(results['impedance']['names']).index(name) for name in ('coil', 'secondary')]
    impedance = (np.asarray(results['impedance']['resistance'], dtype=np.float64)
                 + 2j * math.pi * _FREQUENCY * np.asarray(results['impedance']['inductance'], dtype=np.float64))
    expected = _pair_currents(floating, impedance[np.ix_(order, order)])
    transformer = results_by_name['transformer']
    for name, wanted in zip(('coil', 'secondary'), expected):
        value = complex_result(transformer.result(_MAGNETIC, name), 'current')
        checks.add_error(f'circuit_{name}_current', abs(value - wanted) / abs(wanted), _IDENTITY_TOLERANCE)
    capacitors = [row[0] for row in transformer.result(_MAGNETIC, 'circuit')['rows'] if str(row[0]).startswith('C_')]
    checks.add('circuit_branches', len(capacitors) == 6, capacitors)   # every pair of terminals once
    return checks.result(matrix=floating.tolist())


WINDING_CAPACITANCE_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_winding_capacitance',
        label='Magnetic fields AC 3D: winding capacitance and self-resonance',
        description=(f'A square two-layer ring around z ({_LAYERS * _TURNS_PER_LAYER} turns wound back and forth in a '
                     f'potting of eps_dc {_POTTING:g}) around a conducting square core of {_CORE_CELLS} cells, gap, '
                     f'build and outer air one {_CELL * 1e3:g} mm Kuhn cube each, all one cell high between perfect '
                     f'magnetic conductor faces, quadratic, {_FREQUENCY:g} Hz, with a winding_capacitance. Its inside '
                     'part against the summed flux tubes between round insulated wires (turn to turn, and layer to '
                     f'layer at a third of the full voltage squared; {_INSIDE_TOLERANCE:g}). Outside: with the core '
                     'and the start / the end of the winding grounded, against the winding free of net charge, the '
                     'energy rises by 1 / 16 and 9 / 16 of the plate capacitance eps0 h (4 a / g + 4 (1 - 2 ln 2 / '
                     f'pi)) of the square gap ({_PLATE_TOLERANCE:g}); a floating core gives the same as the free '
                     f'winding ({_IDENTITY_TOLERANCE:g}). Terminal impedance Z / (1 + j omega C Z), 1 / (2 pi sqrt(L '
                     'C)), and the same winding in an external_circuit behind 50 Ohm: terminal and winding current '
                     f'({_IDENTITY_TOLERANCE:g}). A winding of twice the height around a {_SMALL_CORE_CELLS}-cell core '
                     'and its upper half on a symmetry plane: outside part and self-resonance agree '
                     f'({_HALF_TOLERANCE:g}).'),
        specs=_runs, check=_check),
    SelfTestCase(
        name='magnetic_ac_3d_winding_capacitance_matrix',
        label='Magnetic fields AC 3D: capacitance matrix of two windings',
        description=(f'The two-layer square ring of magnetic_ac_3d_winding_capacitance around a one-layer ring of '
                     f'{_SECOND_TURNS} turns ({_CORE_CELLS} cells wide) around a conducting core of '
                     f'{_SECOND_CORE_CELLS} cells, every gap and build one {_CELL * 1e3:g} mm Kuhn cube, all one cell '
                     'high, with a winding_capacitance_matrix whose core floats and one whose core is grounded. '
                     f'Identities ({_IDENTITY_TOLERANCE:g}): symmetry, zero row sums when floating, no capacitance '
                     'from the shielded outer winding to the core, the winding_capacitance results recovered with the '
                     'other winding at 0 V or free of charge (also of the half winding on a symmetry plane). Closed '
                     f'forms ({_PLATE_TOLERANCE:g}): winding to winding and inner winding to core are the plate '
                     'capacitors eps0 h (4 a / g + 4 (1 - 2 ln 2 / pi)) of the square gaps, of which the start and the '
                     'end of the two-layer winding take 3 / 4 and 1 / 4; ends at the same height couple more strongly '
                     'than opposite ones. As a transformer behind 50 Ohm with an ungrounded 50 Ohm load in an '
                     'external_circuit: both winding currents against Kirchhoff\'s laws written out with the two '
                     f'matrices ({_IDENTITY_TOLERANCE:g}).'),
        specs=_matrix_runs, check=_check_matrix),
)
