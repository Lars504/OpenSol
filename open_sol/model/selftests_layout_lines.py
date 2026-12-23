"""Self-test of layout_lines: sections of a layout under a process stack against closed forms, the conductors found in
them, and the line parameters of a wide strip over a metal plane."""
import math

import numpy as np

from ..core.constants import EPS0, MU0
from .schema import SelfTestCase
from .selftest_helpers import SubChecks, cpu_defaults, float32_value, raises

_UM = 1e-6
_SIGMA, _EPS = 4e7, 3.9          # metal [S/m], oxide
_METAL, _OXIDE, _CUT = 0.5, 1.0, 4.0      # um: thickness of plane and strip, gap, length of the solved cut
_FREQUENCY = 1e6                 # Hz: skin depth 80 um, uniform current


def _stack():
    from .process_stack import ProcessStack
    metal = {'properties': {'sigma_dc': _SIGMA}}
    return ProcessStack.from_dict({
        'format': 'process_stack', 'version': 1, 'length_unit': 'um', 'background': 'oxide',
        'materials': {'metal': metal, 'oxide': {'properties': {'eps_dc': _EPS}}},
        'layers': [
            {'name': 'plane', 'mask': None, 'material': 'metal', 'z': -_METAL, 'thickness': _METAL},
            {'name': 'strip', 'mask': '1/0', 'material': 'metal', 'z': _OXIDE, 'thickness': _METAL,
             'sidewall_angle': 10.0},
            {'name': 'via', 'mask': '2/0', 'material': 'metal', 'z': _OXIDE + _METAL, 'thickness': 0.5},
            {'name': 'top', 'mask': '3/0', 'material': 'metal', 'z': _OXIDE + _METAL + 0.5, 'thickness': 0.5}]})


def _layout():
    """1/0: strips of width 6, 2 and 2 um along the direction 30 deg from y; 2/0 and 3/0: a via and a wider strip on the
    last one."""
    from .fab_layout import Layout, LayoutLayer
    angle = math.radians(30.0)
    turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])

    def strips(*sides):
        return tuple(np.array([[a, -20.0], [b, -20.0], [b, 20.0], [a, 20.0]]) @ turn * _UM for a, b in sides)
    return Layout((LayoutLayer('1/0', strips((0.0, 6.0), (10.0, 12.0), (15.0, 17.0))),
                   LayoutLayer('2/0', strips((15.5, 16.5))), LayoutLayer('3/0', strips((14.0, 18.0)))), (), solid=False)


def _at(distance) -> tuple:
    """Layout point [m] at a distance [um] along the cut perpendicular to the strips."""
    angle = math.radians(30.0)
    return distance * _UM * math.cos(angle), distance * _UM * math.sin(angle)


def _solved_spec():
    from .layout_lines import lines_model
    middle = 3.0                                               # inside the wide strip: everything varies with y only
    model = lines_model(_layout(), _stack(), _at(middle - 0.5 * _CUT), _at(middle + 0.5 * _CUT), 'plane', margin=0.0,
                        frequency_start=_FREQUENCY, n_frequencies=1, frequency_stop=2.0 * _FREQUENCY)
    model.spec.solver_defaults = cpu_defaults()
    return model.spec


def _crossing_model():
    from .layout_lines import lines_model
    model = lines_model(_layout(), _stack(), _at(-3.0), _at(21.0), ground=('plane', 'strip_2'), floating='strip_1',
                        margin=2e-6, n_frequencies=1, frequency_start=1e9)
    model.spec.solver_defaults = cpu_defaults()
    return model


def _printed_sections() -> tuple:
    """(largest edge error, entries of the pieces) of a cut through the strips blurred by 0.8 um at threshold 0.6 and a
    layer around them ('not' mask) of the same lithography, against the blurred image of endless strips."""
    from scipy.optimize import brentq
    from scipy.special import ndtr
    from .layout_lines import stack_section
    from .process_stack import ProcessStack
    blur, threshold = 0.8, 0.6
    stack = _stack().to_dict()
    printing = {'material': 'metal', 'z': _OXIDE, 'thickness': _METAL, 'blur': blur, 'threshold': threshold}
    stack['layers'] = [{'name': 'strip', 'mask': '1/0', **printing}, {'name': 'field', 'mask': 'not 1/0', **printing}]
    _, pieces, _, _ = stack_section(_layout(), ProcessStack.from_dict(stack), _at(-3.0), _at(21.0), 2e-6, 'ignore')
    sides = (0.0, 6.0, 10.0, 12.0, 15.0, 17.0)

    def edges(level):
        def image(x):
            return sum((-1) ** k * ndtr((x - side) / blur) for k, side in enumerate(sides)) - level
        return 3.0 + np.array([brentq(image, side - 1.0, side + 1.0, xtol=1e-12) for side in sides])
    found = {name: np.sort([x / _UM for piece in pieces if piece.entry == name for x in piece.bottom])
             for name in ('strip', 'field')}
    if [len(found['strip']), len(found['field'])] != [6, 8]:   # the field also ends far outside, on both sides
        return math.inf, [piece.entry for piece in pieces]
    return max(float(np.max(np.abs(found['strip'] - edges(threshold)))),
               float(np.max(np.abs(found['field'][1:-1] - edges(1.0 - threshold))))) / blur, len(pieces)


def _check(results_by_name):
    from .layout_lines import lines_model
    from .process_stack import ProcessStack
    checks = SubChecks()
    model = _crossing_model()
    found = {item['name']: item for item in model.conductors}
    roles = {name: item['role'] for name, item in found.items()}
    # the largest piece of the last conductor is the upper strip
    checks.add('conductors', roles == {'plane': 'ground', 'strip_1': 'floating', 'strip_2': 'ground', 'top': 'line'},
               roles)
    checks.add('joined', sorted(found['top']['layers']) == ['strip', 'top', 'via'], found['top']['layers'])
    geometry = {item.name: item for item in model.spec.geometry}
    points = np.array(geometry['strip_2'].params['points'])
    retreat = _METAL * math.tan(math.radians(10.0))
    expected = np.array([[13.0, 1.5], [15.0, 1.5], [15.0 - retreat, 2.0], [13.0 + retreat, 2.0]]) * _UM
    error = float(np.max(np.abs(points - expected))) / _UM
    checks.add('tilted_section', points.shape == (4, 2) and error <= 1e-9, error)
    error, sections = _printed_sections()
    checks.add('printed_width', error <= 1e-5, [error, sections])
    size = model.spec.domain.size_x, model.spec.domain.size_y
    checks.add('window', math.isclose(size[0], 24e-6, rel_tol=1e-12) and math.isclose(size[1], 5e-6, rel_tol=1e-12),
               size)                                         # the bottom entry is a film: no margin below it
    checks.add('refused_unknown_ground', raises(lambda: lines_model(_layout(), _stack(), _at(-3.0), _at(21.0), 'gnd')))
    steep = _stack().to_dict()
    steep['layers'][1]['sidewall_angle'] = 70.0              # 2 x 0.5 tan 70 = 2.7 > 2 um: closes before the top
    checks.add('refused_collapsing_walls', raises(lambda: lines_model(
        _layout(), ProcessStack.from_dict(steep), _at(-3.0), _at(21.0), 'plane')))

    result, width = results_by_name['wide'].result('currents', 'line_parameters'), _CUT * _UM
    checks.add_relative('capacitance', result['capacitance'][0, 0, 0],
                        EPS0 * float32_value(_EPS) * width / (_OXIDE * _UM), 1e-6)
    checks.add_relative('resistance', result['resistance'][0, 0, 0],
                        2.0 / (float32_value(_SIGMA) * _METAL * _UM * width), 1e-6)

    result = results_by_name['crossing'].result('currents', 'line_parameters')      # one insulator: L_ext C = mu eps
    checks.add('line', list(result['names']) == ['top'], list(result['names']))
    checks.add_relative('velocity', result['external_inductance'][0, 0] * result['capacitance'][0, 0, 0],
                        MU0 * EPS0 * float32_value(_EPS), 1e-9)
    checks.add('inductance_above_external', result['external_inductance'][0, 0] < result['inductance'][0, 0, 0]
               < result['dc_inductance'][0, 0], [result['inductance'][0, 0, 0], result['dc_inductance'][0, 0]])
    return checks.result()


LAYOUT_LINES_SELFTEST_CASES = (
    SelfTestCase(
        name='layout_lines',
        label='Line parameters from a layout: sections, conductors and a wide strip over a plane',
        description=('model.layout_lines on an in-memory layout of strips turned by 30 deg. A cut across them: '
                     'window, the trapezoid of a strip with 10 deg walls, the printed width of blurred strips and of '
                     'the openings of a "not" mask (1e-5 of the blur), the conductors (a strip joined to the one '
                     'above it by a via; ground, floating, line), the refusals, and its solution (L_ext C = mu eps '
                     'with one insulator). A cut inside a 6 um wide strip over a metal plane, solved '
                     f'at {_FREQUENCY:g} Hz: C = eps w / h and R = 2 / (sigma t w), relative 1e-6.'),
        specs=lambda: {'wide': _solved_spec(), 'crossing': _crossing_model().spec}, check=_check),
)
