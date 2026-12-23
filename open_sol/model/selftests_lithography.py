"""Self-test of printed shapes (CPU, specs() empty, check({}) directly): the blurred image of polygons and its outline
against products of normal distributions, the `printed` geometry kind in 2D and 3D models up to a triangle mesh, and the
blur of a process stack layer, and the canvas action."""
import math

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .spec import DomainSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec

_BLUR = 20e-9                  # [m]
_WIDE = (0.0, 0.0, 1e-6, 5e-7)   # box whose sides are far from each other (25 blur)
_ON_CURVE = 0.01               # image at outline vertices and chords: tolerance / (sqrt(2 pi) blur) = 0.008 at most
_ROUND = 1e-9                  # relative: straight sides and areas in float64


def _box_image(box, blur, x, y):
    from scipy.special import ndtr

    x0, y0, x1, y1 = box
    return (ndtr((x - x0) / blur) - ndtr((x - x1) / blur)) * (ndtr((y - y0) / blur) - ndtr((y - y1) / blur))


def _bounds(rings):
    points = np.concatenate(rings)
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _image_checks(checks):
    from ..core.blurred_mask import blurred_image, outside_distance
    from .lithography import printed_region
    from .polygon_booleans import box_ring, ring_area
    from .polygon_offset import offset_region
    from scipy.special import erf, ndtri

    blur, box = _BLUR, _WIDE
    ring = box_ring(*box)
    # points everywhere, on edges and at a corner; turned by 0.3 rad the image is the same
    x, y = np.random.default_rng(1).uniform(-0.1e-6, 1.1e-6, (2, 400))
    x[:20], y[20:40], x[40], y[40] = 0.0, box[3], 0.0, 0.0
    exact = _box_image(box, blur, x, y)
    checks.add_error('image_of_a_box', np.abs(blurred_image([ring], blur, x, y) - exact).max(), 1e-13)
    turn = np.array([[math.cos(0.3), math.sin(0.3)], [-math.sin(0.3), math.cos(0.3)]])
    turned = np.column_stack([x, y]) @ turn
    checks.add_error('image_turned', np.abs(blurred_image([ring @ turn], blur, *turned.T) - exact).max(), 1e-12)
    checks.add_error('distance', abs(float(outside_distance([ring], -3e-9, box[3] + 4e-9)) - 5e-9) / 5e-9
                     + float(outside_distance([ring], 1e-7, 1e-7)), _ROUND)

    for threshold in (0.5, 0.4):
        region = printed_region([ring], blur, threshold)
        shift = -blur * ndtri(threshold)
        sides = np.array(box) + np.array([-1.0, -1.0, 1.0, 1.0]) * shift
        checks.add_error(f'straight_edges_{threshold}', np.abs(_bounds(region) - sides).max() / box[2],
                         0.0 if threshold == 0.5 else _ROUND, shift=shift)
        points = np.concatenate([region[0], 0.5 * (region[0] + np.roll(region[0], -1, axis=0))])
        checks.add_error(f'outline_on_curve_{threshold}',
                         np.abs(_box_image(box, blur, *points.T) - threshold).max(), _ON_CURVE)
    # lines: the end pulls back by blur ndtri(threshold / peak) and the line is gone below the threshold
    width = 2.0 * blur
    peak = erf(width / (2.0 * math.sqrt(2.0) * blur))
    line = printed_region([box_ring(0.0, 0.0, 1e-6, width)], blur, tolerance=1e-3 * blur)
    checks.add_error('line_end', abs(_bounds(line)[0] - blur * ndtri(0.5 / peak)) / blur, 2e-3,
                     pullback=blur * ndtri(0.5 / peak))
    counts = [len(printed_region([box_ring(0.0, 0.0, 1e-6, factor * blur)], blur)) for factor in (1.3, 1.4)]
    checks.add('line_vanishes', counts == [0, 1], counts)
    gaps = [len(printed_region([box_ring(0.0, 0.0, 3e-7, 3e-7), box_ring(3e-7 + factor * blur, 0.0, 6e-7, 3e-7)], blur))
            for factor in (1.3, 1.4)]
    checks.add('gap_closes', gaps == [1, 2], gaps)
    # turned with cos(90 deg) = 6e-17: a symmetric outline has chords that miss an axis by round-off
    turned = box_ring(0.0, 0.0, 1e-6, 2e-7) @ np.array([[6e-17, 1.0], [-1.0, 6e-17]])
    shrunk = offset_region(printed_region([turned], blur), -1e-8)
    checks.add('turned_outline_offsets', len(shrunk) == 1, len(shrunk))
    frame = printed_region([ring, box_ring(2e-7, 1.7e-7, 8e-7, 3.3e-7)[::-1]], blur, bias=1e-8)
    # walls and hole are 8 blur wide: corners and neighbours move a side by 1e-4 blur, far below the tolerance
    holes = [item for item in frame if ring_area(item) < 0.0]
    outward = 1e-8 * np.array([-1.0, -1.0, 1.0, 1.0])
    checks.add_error('biased_frame', max(np.abs(_bounds(frame) - np.array(box) - outward).max(),
                                         np.abs(_bounds(holes) - [2.1e-7, 1.8e-7, 7.9e-7, 3.2e-7]).max()) / box[2],
                     _ROUND, rings=len(frame))


def _model(size_z=None, **printed):
    ends = {'z0': 1e-7, 'z1': 3e-7} if size_z else {}
    geometry = [GeometrySpec('drawn', 'rectangle', {'x0': 3e-7, 'y0': 3e-7, 'x1': 9e-7, 'y1': 7e-7, **ends}),
                GeometrySpec('cut', 'rectangle', {'x0': 5e-7, 'y0': 4e-7, 'x1': 7e-7, 'y1': 6e-7}),
                GeometrySpec('frame', 'difference', {'base': 'drawn', 'subtract': ['cut']}),
                GeometrySpec('resist', 'printed', {'inputs': ['frame'], 'blur': _BLUR, **printed})]
    return ModelSpec(title='printed', domain=DomainSpec(size_x=2e-6, size_y=1e-6, size_z=size_z), geometry=geometry,
                     materials=[MaterialSpec('film', properties={'eps_r': 2.0}, selection=['resist'])])


def _model_checks(checks):
    from .fab_layout import plane_layout
    from .geometry import consumed_objects, contains_points_3d, resolve_geometry
    from .meshing import element_mesh
    from .polygon_booleans import rings_area

    spec = _model()
    shapes = resolve_geometry(spec, {})
    checks.add('mask_left_out', list(shapes) == ['resist', 'resist[1]outer', 'resist[1]hole1', 'resist[1]']
               and shapes['resist'].kind == 'union' and set(resolve_geometry(spec, {}, masks=True)) >= {'drawn', 'cut'}
               and consumed_objects(spec) == {'drawn', 'cut', 'frame'}, list(shapes))
    area = rings_area(plane_layout(spec, {}).layers[0].loops)
    spec.meshes = [MeshSpec(name='fem', kind='triangles', mode='uniform', dx=5e-8)]
    mesh, _ = element_mesh(spec, {})
    inside = mesh.region >= 0
    checks.add_relative('mesh_area', float(mesh.areas()[inside].sum()), area, _ROUND)

    spec = _model()
    spec.geometry.append(GeometrySpec('row', 'array', {'base': 'resist', 'nx': 2, 'ny': 1, 'pitch_x': 8e-7,
                                                       'pitch_y': 1e-6}))
    spec.materials[0].selection = ['row']
    checks.add_relative('array_area', rings_area(plane_layout(spec, {}).layers[0].loops), 2.0 * area, _ROUND)

    spec = _model(size_z=5e-7)
    shapes = resolve_geometry(spec, {})
    held = contains_points_3d('resist', shapes, np.array([4e-7, 4e-7, 6e-7, 3.02e-7]),
                              np.array([5e-7, 5e-7, 5e-7, 3.02e-7]), np.array([2e-7, 4e-7, 2e-7, 2e-7]))
    checks.add('prism', list(held) == [True, False, False, False], list(map(bool, held)))   # rail, above, hole, corner
    spec.geometry[1].params.update(z0=2e-7, z1=3e-7)
    checks.add_raises('refused_two_layers', lambda: resolve_geometry(spec, {}))
    checks.add_raises('refused_nothing_prints', lambda: resolve_geometry(_model(blur=1e-6), {}))
    checks.add_raises('refused_tolerance', lambda: resolve_geometry(_model(tolerance=_BLUR), {}))


def _stack_checks(checks):
    from scipy.special import ndtri

    from .fab_layout import Layout, LayoutLayer
    from .geometry import resolve_geometry
    from .polygon_booleans import box_ring
    from .process_stack import ProcessStack, process_stack_model

    layout = Layout((LayoutLayer('1/0', (box_ring(*_WIDE),)),), (), solid=False)
    layer = {'mask': '1/0', 'material': 'silicon', 'z': 0.0, 'thickness': 0.2, 'blur': 0.02, 'threshold': 0.4}
    stack = ProcessStack.from_dict({'format': 'process_stack', 'version': 1, 'length_unit': 'um', 'margin': 0.2,
                                    'layers': [{'name': 'core', **layer},
                                               {'name': 'mould', **layer, 'mask': 'not 1/0', 'z': 0.2}]})
    checks.add('stack_written_and_read', ProcessStack.from_dict(stack.to_dict()) == stack)
    spec, _, _ = process_stack_model(layout, stack)
    shapes = resolve_geometry(spec, {})
    widths = {}
    for name, sign in (('core', 1.0), ('mould_1_hole1', -1.0)):   # material grows by the shift: its opening shrinks
        found = next(item for item in shapes if item.startswith(name))
        box = _bounds([np.array(shapes[found].values['points'])])
        widths[found] = float(box[2] - box[0])
        checks.add_relative(f'stack_{name}', widths[found], 1e-6 - sign * 2.0 * _BLUR * ndtri(0.4), _ROUND)


def _app_checks(checks):
    from ..app_state.canvas_model import evaluate, evaluation_inputs
    from ..app_state.canvas_transform import edit_menu, run_edit
    from ..app_state.document import ModelDocument
    from .geometry import resolve_geometry
    from .schema import get_registry

    spec = _model()
    del spec.geometry[1:]
    spec.materials[0].selection = ['drawn']
    document = ModelDocument(get_registry(), spec)
    document.select(('geometry', 'drawn'))
    canvas = evaluate(evaluation_inputs(document, None, None, None, copy_spec=True))
    fields = {field['key']: field['value'] for field in edit_menu(document, canvas)['ops']['printed']['fields']}
    checks.add('canvas_defaults', set(fields) == {'blur', 'bias'} and 0.0 < fields['blur'] <= 0.1 * 4e-7, fields)
    run_edit(document, canvas, 'printed', fields)
    name = document.spec.geometry[-1].name
    canvas = evaluate(evaluation_inputs(document, None, None, None, copy_spec=True))
    checks.add('canvas_prints', document.spec.materials[0].selection == [name] and 'drawn' in canvas.shapes
               and canvas.outlines['drawn'] and canvas.outlines[f'{name}[1]'] and not canvas.problems, canvas.problems)
    document.undo()
    combined = document.spec.geometry_object(document.combine_geometry('printed', ['drawn']))
    checks.add('tree_prints', combined.params['inputs'] == ['drawn'] and combined.params['blur'] > 0.0
               and combined.name in resolve_geometry(document.spec, {}), combined.params)


def _check_lithography(results_by_name):
    checks = SubChecks()
    _image_checks(checks)
    _model_checks(checks)
    _stack_checks(checks)
    _app_checks(checks)
    return checks.result()


LITHOGRAPHY_SELFTEST_CASES = (
    SelfTestCase(
        name='lithography',
        label='Printed shapes: Gaussian blur and threshold of mask polygons',
        description=(
            'CPU checks without a solve. The image of a box (core.blurred_mask) equals the product of the normal '
            'distributions of its sides to round-off, also turned by 0.3 rad. Its outline: the sides of a wide box '
            'stay exactly in place at threshold 0.5 and move by -blur ndtri(threshold) at 0.4, vertices and chord '
            f'middles lie on the curve (image within {_ON_CURVE:g}); the end of a line of width w = 2 blur pulls '
            'back by blur ndtri(threshold / erf(w / (2 sqrt(2) blur))); lines and gaps vanish below 1.349 blur; the'
            ' bias moves both sides of a frame. Models: the mask shapes are no part of the resolved device, the '
            'triangle mesh follows the printed polygons (area), arrays repeat them, 3D prisms keep the heights, '
            'masks of two layers and too coarse tolerances are refused. A process stack layer with blur and its '
            'complement (mask not 1/0) move the shared edge by the closed form. The canvas and tree actions replace a '
            'shape by its print and hand its material over. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_lithography,
        max_wall_time=60.0),
)
