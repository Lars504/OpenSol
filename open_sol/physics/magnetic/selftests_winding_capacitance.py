"""Self-test of the winding capacitance (winding_capacitance.py, feature winding_capacitance of magnetic_fields_ac_3d)
on builtin Kuhn tetrahedra: a two-layer square ring around a conducting square core, both as high as the window (no end
effects), so that the part of the outside energy that depends on the reference potential is the plate capacitor of a
square annulus. Specs built fresh; registered by definition_ac3d."""
import math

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


def _spec(surroundings, terminal='start', core_cells=_CORE_CELLS, height=1, half=False, circuit=False):
    """The ring (core, gap 1, winding 1, air 1 cells) in a window `height` cells high; half: the upper half of a
    winding of twice the height, symmetry on z_lo; circuit: driven through _NETLIST."""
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
    plate = EPS0 * _CELL * (4.0 * _CORE_CELLS + 4.0 * (1.0 - 2.0 * math.log(2.0) / math.pi))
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
)
