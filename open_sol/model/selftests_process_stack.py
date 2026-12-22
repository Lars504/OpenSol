"""Self-test of process stacks (CPU, specs() empty, check({}) directly): a stack written and read back equal, an
in-memory layout (a waveguide, an etch layer, a frame with a hole) with films built into a 3D model without files, and
the refusals. References are closed forms: point membership, section widths and prismatoid volumes."""
import math

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, raises
from .spec import DomainSpec, MaterialSpec, ModelSpec

_UM = 1e-6
_ROUND = 1e-9    # relative: float64 geometry of a 10 um layout (uncalibrated; round-off is ~1e-13)
_SECTION = 1e-6  # relative: geometry takes section heights as float32 (~1e-13 m of 1 um; uncalibrated)
_ANGLE = 8.0     # [deg] wall tilt
_WIDTH, _LENGTH, _HEIGHT = 0.5, 6.0, 0.4   # [um] the waveguide on layer 1/0


def _stack_data(**changes):
    """A full stack as its file's object: cladding film, slab + rib from an etch layer, a framed metal, a cap film."""
    data = {'format': 'process_stack', 'version': 1, 'title': 'Self-test process', 'length_unit': 'um',
            'margin': [1.0, 1.5], 'z_window': [-1.0, 2.0], 'background': 'air',
            'materials': {'metal': {'library': 'gold', 'properties': {'k': 100.0}}},
            'ignore_layers': ['99/0'],
            'layers': [
                {'name': 'oxide', 'mask': None, 'material': 'silica', 'z': -5.0, 'thickness': 6.5},
                {'name': 'slab', 'mask': '1/0 or 2/0', 'material': 'silicon', 'z': 0.0, 'thickness': 0.1},
                {'name': 'rib', 'mask': '1/0 and not 2/0', 'material': 'silicon', 'z': 0.1, 'thickness': _HEIGHT,
                 'sidewall_angle': _ANGLE},
                {'name': 'ring', 'mask': '3/0', 'material': 'metal', 'z': 1.0, 'thickness': 0.2,
                 'sidewall_angle': _ANGLE, 'width_at': 'top', 'bias': 0.05},
                {'name': 'cap', 'mask': None, 'material': 'silica', 'z': 1.5, 'thickness': 0.25}]}
    data.update(changes)
    return data


def _layout():
    """1/0: a 6 x 0.5 um waveguide; 2/0: the etch layer, its upper half in x; 3/0: a square frame above it; 99/0."""
    from .fab_layout import Layout, LayoutLayer
    from .polygon_booleans import boolean, box_ring, loops

    def boxes(*corners):
        return tuple(loops(boolean([[box_ring(*(value * _UM for value in box)) for box in corners]])))

    return Layout((LayoutLayer('1/0', boxes((0.0, 0.0, _LENGTH, _WIDTH))),
                   LayoutLayer('2/0', boxes((3.0, -1.0, _LENGTH, 1.5))),
                   LayoutLayer('3/0', boxes((0.0, 2.0, 2.0, 4.0), (0.5, 2.5, 1.5, 3.5))),
                   LayoutLayer('99/0', boxes((-50.0, -50.0, 50.0, 50.0)))), (), solid=False)


def _material_at(spec, points):
    """Name of the material painted at each (x, y, z) [m] ('' = none)."""
    from .geometry import contains_points_3d, material_paint_order, material_selections, resolve_geometry

    resolved, selections = resolve_geometry(spec, {}), material_selections(spec)
    x, y, z = np.array(points, dtype=np.float64).T
    names = np.full(len(x), '', dtype=object)
    for index in material_paint_order(selections):
        for entity in selections[index]:
            inside = np.ones(len(x), dtype=bool) if entity == 'all' else contains_points_3d(entity, resolved, x, y, z)
            names[inside] = spec.materials[index].name
    return names.tolist()


def _section_box(spec, name, z):
    """(x0, y0, x1, y1) of the outline of an object at height z [m]."""
    from .geometry import outline, resolve_geometry

    points = np.concatenate(outline(name, resolve_geometry(spec, {}), z=z))
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _build_checks(add, checks):
    from .process_stack import ProcessStack, process_stack_model

    stack = ProcessStack.from_dict(_stack_data())
    spec, records, notes = process_stack_model(_layout(), stack)
    by_name = {record['layer']: record for record in records}
    geometry = {item.name: item for item in spec.geometry}
    add('all_layers_built', [record['layer'] for record in records] == ['oxide', 'slab', 'rib', 'ring', 'cap']
        and not notes, {'records': records, 'notes': notes})
    # used shapes: x 0 .. 6 um, y -1 .. 4 um; the layer 99/0 is ignored
    size = [spec.domain.size_x, spec.domain.size_y, spec.domain.size_z]
    add('window', np.allclose(size, [8.0 * _UM, 8.0 * _UM, 3.0 * _UM], rtol=_ROUND), size)
    # the bottom of the window (stack height -1 um) is z = 0; the oxide is cut there, touching layers share a height
    ranges = [by_name[name][key] for name in ('oxide', 'slab', 'rib', 'cap') for key in ('z0', 'z1')]
    add('z_ranges', np.allclose(ranges, np.array([-4.0, 2.5, 1.0, 1.1, 1.1, 1.5, 2.5, 2.75]) * _UM, rtol=_ROUND)
        and by_name['slab']['z1'] == by_name['rib']['z0'] and geometry['oxide'].params['z0'] == 0.0
        and by_name['oxide']['z1'] == by_name['cap']['z0'], ranges)

    # materials at points (layout um + margins (1, 2.5)); the core, etched slab, oxide beside, metal, its hole, air
    points = [(2.0, 2.75, 1.3), (6.0, 2.75, 1.05), (6.0, 2.75, 1.3), (2.0, 3.9, 1.3), (1.2, 5.0, 2.1), (2.0, 5.5, 2.1),
              (2.0, 2.75, 2.9), (2.0, 2.75, 0.1)]
    found = _material_at(spec, np.array(points) * _UM)
    add('materials_at_points', found == ['silicon', 'silicon', 'silica', 'silica', 'metal', 'silica', 'background',
                                         'silica'], found)
    add('material_definitions', {(item.name, item.library) for item in spec.materials} == {
        ('background', 'air'), ('silica', 'silica'), ('silicon', 'silicon'), ('metal', 'gold')}
        and spec.material('metal').properties == {'k': 100.0},
        [(item.name, item.library, item.properties) for item in spec.materials])

    # rib: width(t) = drawn - 2 t tan(angle), drawn size at the bottom
    slope = math.tan(math.radians(_ANGLE))
    rib = spec.material('silicon').selection[-1]
    widths, expected = [], []
    for fraction in (0.01, 0.5, 0.99):
        box = _section_box(spec, rib, 1.1 * _UM + fraction * _HEIGHT * _UM)
        widths.append((box[3] - box[1]) / _UM)
        expected.append(_WIDTH - 2.0 * fraction * _HEIGHT * slope)
    checks.add_error('tapered_widths', np.max(np.abs(np.array(widths) - expected)) / _WIDTH, _SECTION, widths=widths,
                     expected=expected)

    # ring: 0.05 um bias per edge, drawn (biased) size at the top; the hole tapers the other way
    ring = geometry[spec.material('metal').selection[0]]
    grown = 0.05 + 0.2 * slope   # every edge outward at the bottom
    outer = _section_box(spec, ring.params['base'], 2.0 * _UM + 1e-4 * _UM) / _UM
    hole = _section_box(spec, ring.params['subtract'][0], 2.2 * _UM - 1e-4 * _UM) / _UM
    near = 2e-4   # [um] the sections lie 1e-4 um inside the ends
    add('bias_and_width_at_top', abs(outer[2] - outer[0] - (2.0 + 2.0 * grown)) <= near
        and abs(hole[2] - hole[0] - (1.0 - 2.0 * 0.05)) <= near, {'outer_bottom': outer.tolist(),
                                                                  'hole_top': hole.tolist(), 'growth': grown})

    # volumes from the regions: Simpson is exact for sections quadratic in height
    from .polygon_booleans import box_ring, rings_area
    from .polygon_offset import offset_region
    base_ring = [box_ring(0.0, 0.0, 3.0 * _UM, _WIDTH * _UM)]
    areas = [rings_area(offset_region(base_ring, -fraction * _HEIGHT * slope * _UM)) for fraction in (0.0, 0.5, 1.0)]
    volume = _HEIGHT * _UM * (areas[0] + 4.0 * areas[1] + areas[2]) / 6.0
    retreat = _HEIGHT * slope
    exact = (3.0 * _WIDTH * _HEIGHT - (3.0 + _WIDTH) * retreat * _HEIGHT + 4.0 / 3.0 * retreat ** 2 * _HEIGHT)
    checks.add_relative('tapered_volume', volume, exact * _UM ** 3, _ROUND)

    # a staircase: every step the offset at its mid-height, the drawn width in the middle
    data = _stack_data()
    data['layers'][2].update(steps=4, width_at='middle')
    spec, _, _ = process_stack_model(_layout(), ProcessStack.from_dict(data))
    steps = [np.array(item.params['points']) for item in spec.geometry if item.name.startswith('rib')]
    widths = [np.ptp(points[:, 1]) / _UM for points in steps]
    add('staircase', len(steps) == 4 and np.allclose(widths, [
        _WIDTH + 2.0 * (0.5 - (index + 0.5) / 4) * _HEIGHT * slope for index in range(4)], rtol=_ROUND), widths)

    # a film etched where 3/0 is drawn ('not 3/0'), its walls tilted: still material at the window's edge
    data = _stack_data(layers=[{'name': 'film', 'mask': 'not 3/0', 'material': 'silicon', 'z': 0.0, 'thickness': 0.4,
                                'sidewall_angle': 20.0}], background=None)
    spec, _, _ = process_stack_model(_layout(), ProcessStack.from_dict(data), unlisted='ignore')
    found = _material_at(spec, np.array([(0.001, 0.001, 1.39), (1.05, 2.5, 1.2), (2.0, 2.5, 1.2)]) * _UM)
    add('etched_film', found == ['silicon', '', 'silicon'], found)   # window = 3/0 plus margins (1, 1.5)

    # paint order: oxide - core - oxide over it needs a second oxide material
    data = _stack_data(background=None)
    data['layers'][4].update(z=0.4, thickness=1.1)
    spec, _, _ = process_stack_model(_layout(), ProcessStack.from_dict(data))
    found = _material_at(spec, np.array([(2.0, 2.75, 1.3), (2.0, 2.75, 1.45)]) * _UM)
    add('paint_order_split', found == ['silicon', 'silica_2'], found)

    # added to a model: its materials stay, the stack's come after them, moved by the offset
    base = ModelSpec(title='base', domain=DomainSpec(size_x=10 * _UM, size_y=10 * _UM, size_z=4 * _UM),
                     materials=[MaterialSpec('silicon', library='silicon', selection=['all'])])
    spec, records, _ = process_stack_model(_layout(), stack, base=base, offset=(_UM, 2 * _UM, _UM))
    add('into_model', [item.name for item in spec.materials][0] == 'silicon' and len(base.materials) == 1
        and records[1]['material'] == 'silicon_2' and abs(records[1]['z0'] - _UM) <= _ROUND * _UM
        and spec.domain.size_x == 10 * _UM, [item.name for item in spec.materials])


def _offset_checks(checks):
    """offset_region: a gap that closes, a detail that vanishes, areas of mitred offsets of an L shape."""
    from .polygon_booleans import boolean, box_ring, loops, rings_area
    from .polygon_offset import offset_region

    pair = loops(boolean([[box_ring(0.0, 0.0, 1.0, 1.0)], [box_ring(1.2, 0.0, 2.2, 1.0)]]))
    checks.add_relative('offset_closes_gap', rings_area(offset_region(pair, 0.15)), 2.5 * 1.3, _ROUND)
    checks.add_relative('offset_drops_detail', rings_area(offset_region(loops(boolean(
        [[box_ring(0.0, 0.0, 1.0, 1.0)], [box_ring(1.0, 0.4, 2.0, 0.6)]])), -0.15)), 0.7 * 0.7, _ROUND)
    corner = loops(boolean([[box_ring(0.0, 0.0, 2.0, 2.0)]], [[box_ring(1.0, 1.0, 3.0, 3.0)]]))
    for distance in (0.1, -0.1):   # area + perimeter d + (5 convex - 1 reflex corners) d^2
        checks.add_relative(f'offset_corners_{distance:g}', rings_area(offset_region(corner, distance)),
                            3.0 + 8.0 * distance + 4.0 * distance ** 2, _ROUND)


def _mask_checks(add):
    from .process_stack import layer_reference, parse_mask

    a, b, c = (('layer', name) for name in ('1/0', '2/0', 'wide layer'))
    add('mask_grammar', parse_mask("1/0 or 2/0 and not 'wide layer'") == ('or', a, ('and', b, ('not', c)))
        and parse_mask('(1/0 or 2/0) and not "wide layer"') == ('and', ('or', a, b), ('not', c))
        and parse_mask(layer_reference('and')) == ('layer', 'and'))
    add('mask_refused', all(raises(lambda text=text: parse_mask(text)) for text in (
        '', '1/0 and', 'or 1/0', '(1/0', '1/0)', 'wide layer', "'open", 7)))


def _file_checks(add, folder):
    from ..io.stack_io import read_stack, write_stack
    from .process_stack import ProcessStack, process_stack_model, stack_of_layers

    stack = ProcessStack.from_dict(_stack_data())
    path = folder / 'stack.json'
    write_stack(stack, path)
    add('written_read_equal', read_stack(path) == stack and read_stack(path).to_dict() == stack.to_dict(),
        path.read_text(encoding='utf-8'))
    made, undefined = stack_of_layers([('1/0', 'silicon', 1e-6, 1.22e-6, 5.0), ('3/0', 'own', 2e-6, 2.5e-6, 0.0)],
                                      ignore_layers=['2/0'])
    write_stack(made, path)
    add('stack_of_answers', read_stack(path) == made and undefined == ['own'] and made.layers[0].z == 1.0
        and made.layers[0].thickness == 0.22, made.to_dict())

    layers = _stack_data()['layers']
    wrong = {'unknown_key': _stack_data(layers=[{**layers[0], 'colour': 'red'}]),
             'unknown_top_key': _stack_data(colour='red'),
             'unknown_material': _stack_data(layers=[{**layers[0], 'material': 'unobtainium'}]),
             'no_unit': {key: value for key, value in _stack_data().items() if key != 'length_unit'},
             'film_with_angle': _stack_data(layers=[{**layers[0], 'sidewall_angle': 5.0}]),
             'same_name': _stack_data(layers=[layers[0], layers[0]]),
             'no_thickness': _stack_data(layers=[{**layers[0], 'thickness': 0.0}]),
             'other_file': ModelSpec().to_dict()}
    for name, data in wrong.items():
        add(f'refused_{name}', raises(lambda data=data: ProcessStack.from_dict(data)))
    path.write_text('{"format": "process_stack", "format": "process_stack"}', encoding='utf-8')
    add('refused_repeated_key', raises(lambda: read_stack(path)))

    missing = _stack_data(layers=[{**layers[1], 'mask': '7/0'}])
    add('refused_no_common_layer', raises(lambda: process_stack_model(_layout(), ProcessStack.from_dict(missing))))
    known = ProcessStack.from_dict(_stack_data(ignore_layers=[]))
    add('refused_unlisted', raises(lambda: process_stack_model(_layout(), known, unlisted='error')))
    _, _, notes = process_stack_model(_layout(), known)
    add('unlisted_noted', any('99/0' in note for note in notes), notes)
    some = _stack_data()
    some['layers'][3]['mask'] = '7/0'
    _, records, notes = process_stack_model(_layout(), ProcessStack.from_dict(some), unlisted='ignore')
    add('missing_layer_noted', any('7/0' in note for note in notes)
        and 'ring' not in [record['layer'] for record in records], notes)
    steep = _stack_data()
    steep['layers'][2]['sidewall_angle'] = 40.0   # 2 x 0.4 tan 40 = 0.67 > the 0.5 um width: closes before the top
    add('refused_collapsing_walls', raises(lambda: process_stack_model(_layout(), ProcessStack.from_dict(steep))))
    steep['layers'][2]['steps'] = 4               # the staircase ends where the walls meet
    spec, _, _ = process_stack_model(_layout(), ProcessStack.from_dict(steep))
    add('staircase_closes', sum(item.name.startswith('rib') for item in spec.geometry) == 3,
        [item.name for item in spec.geometry])


def _check_process_stack(results_by_name):
    import tempfile
    from pathlib import Path

    checks = SubChecks()
    _mask_checks(checks.add)
    _offset_checks(checks)
    _build_checks(checks.add, checks)
    with tempfile.TemporaryDirectory(prefix='open_sol_process_stack_') as folder:
        _file_checks(checks.add, Path(folder))
    return checks.result()


PROCESS_STACK_SELFTEST_CASES = (
    SelfTestCase(
        name='process_stack',
        label='Process stacks: layout layers and a stack file built into a 3D model',
        description=(
            'CPU checks of model.process_stack without a solve. Layer masks (and / or / not, brackets, quoted names, '
            'the refusals). Region offsets (a gap closing, a thin detail vanishing, the mitred area of an L shape: '
            'area + perimeter d + 4 d^2). An in-memory layout (a waveguide, an etch layer, a square frame, an '
            'ignored layer) with a stack of two films, a slab, a rib etched by the etch layer and a biased metal '
            'frame: window, z ranges, the material at eight points, the width of the 8 degree walls at three heights, '
            'the hole tapering the other way, the volume against its closed form, a four-step staircase, a film '
            'etched by a drawn layer, a material split to keep the paint order, the same stack added to a model. '
            f'Lengths and areas within {_ROUND:g} relative (section widths {_SECTION:g}: float32 heights). '
            'A stack written and read back equal, a stack made of '
            'per-layer answers, unknown keys / materials / layers and collapsing walls refused, layers missing on '
            'either side noted. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_process_stack,
        max_wall_time=60.0),
)
