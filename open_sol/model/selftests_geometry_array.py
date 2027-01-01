"""Self-tests of the array geometry kind (CPU, specs() empty, check({}) directly): resolved copies, bucketed rasters
against the union of the copies, copies that vary with their index, validation messages, 3D copies, and
a 3 x 2 array of circles meshed like the same six circles written out (same mesh digest)."""
import math

import numpy as np

from .schema import SelfTestCase, get_registry
from .selftest_helpers import SubChecks
from .spec import DomainSpec, GeometrySpec, ModelSpec, ParameterSpec

_UM = 1e-6
_WINDOW = (2.0 * _UM, 1.4 * _UM)
_HOLE = {'cx': 0.4 * _UM, 'cy': 0.45 * _UM, 'r': 0.17 * _UM}
_PITCH = (0.6 * _UM, 0.5 * _UM)     # 3 x 2 holes at x 0.4 / 1.0 / 1.6 um, y 0.45 / 0.95 um
_HOLE_ARRAY = {'base': 'hole', 'nx': 3, 'ny': 2, 'pitch_x': _PITCH[0], 'pitch_y': _PITCH[1]}
_H = 0.08 * _UM                     # triangle mesh h_max [m]
_RASTER_PIXEL = 1e-8                # raster checks: centres (k + 0.37) pixel
_DOMAIN_3D = (1.2 * _UM, 1.0 * _UM, 0.8 * _UM)
_SECTION_MISMATCH = 1e-3            # rasterize_box (float32 centres) vs contains_points_3d (float64), share of cells
_AREA_RTOL = 1e-12                  # array vs written-out circles: the same elements


def _spec(objects, size=_WINDOW, size_z=None) -> ModelSpec:
    spec = ModelSpec(title='Self-test: geometry array',
                     domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size_z))
    spec.geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in objects]
    return spec


def _shapes(objects, size=_WINDOW, size_z=None):
    from .geometry import resolve_geometry

    return resolve_geometry(_spec(objects, size, size_z), {})


def _union_of_copies(name, shapes, test):
    """OR of test(copy) over the array's resolved copies (the generic union the fast paths must equal)."""
    result = None
    for copy in shapes[name].values['inputs']:
        mask = np.asarray(test(copy), dtype=bool)
        result = mask if result is None else result | mask
    return result


# ---- resolution ----
def _resolve_checks(add):
    """Copy names / order / exact moved values, entities, bounding box, a composite base and a nested array."""
    from .geometry import bounding_box, consumed_objects, domain_entities, rasterize

    objects = [('hole', 'circle', _HOLE), ('holes', 'array', _HOLE_ARRAY)]
    spec = _spec(objects)
    shapes = _shapes(objects)
    expected = ['hole'] + [f'holes[{i},{j}]' for j in range(2) for i in range(3) if (i, j) != (0, 0)]
    add('copy_names', shapes['holes'].values['inputs'] == expected, shapes['holes'].values['inputs'])
    add('resolved_order', list(shapes) == ['hole', 'holes'] + expected[1:], list(shapes))
    moved = all(shapes[f'holes[{i},{j}]'].values['cx'] == _HOLE['cx'] + i * _PITCH[0]
                and shapes[f'holes[{i},{j}]'].values['cy'] == _HOLE['cy'] + j * _PITCH[1]
                and shapes[f'holes[{i},{j}]'].values['r'] == _HOLE['r']
                for j in range(2) for i in range(3) if (i, j) != (0, 0))
    add('copies_moved_exactly', moved)
    add('entities', domain_entities(spec) == ['all', 'holes'] and consumed_objects(spec) == {'hole'},
        {'domain': domain_entities(spec), 'consumed': sorted(consumed_objects(spec))})
    boxes = np.array([bounding_box(copy, shapes) for copy in expected])
    union_box = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
    add('bounding_box', tuple(bounding_box('holes', shapes)) == tuple(union_box), list(bounding_box('holes', shapes)))
    um = _UM
    nested_objects = [('disc', 'circle', {'cx': 0.2 * um, 'cy': 0.2 * um, 'r': 0.15 * um}),
                      ('core', 'circle', {'cx': 0.2 * um, 'cy': 0.2 * um, 'r': 0.07 * um}),
                      ('ring', 'difference', {'base': 'disc', 'subtract': ['core']}),
                      ('rings', 'array', {'base': 'ring', 'nx': 2, 'ny': 2, 'pitch_x': 0.4 * um, 'pitch_y': 0.4 * um}),
                      ('blocks', 'array', {'base': 'rings', 'nx': 2, 'ny': 1, 'pitch_x': 0.9 * um,
                                           'pitch_y': 1.0 * um})]
    nested = _shapes(nested_objects)
    corner = nested.get('disc@rings[1,1]@blocks[1,0]')
    add('nested_copy_moved', corner is not None and nested['blocks[1,0]'].kind == 'array'
        and corner.values['cx'] == (0.2 * um + 1 * (0.4 * um)) + 1 * (0.9 * um)
        and nested['rings[1,1]@blocks[1,0]'].values['subtract'] == ['core@rings[1,1]@blocks[1,0]'],
        None if corner is None else corner.values['cx'])
    x = (np.arange(400) + 0.37) * (_WINDOW[0] / 400)
    y = (np.arange(280) + 0.37) * (_WINDOW[1] / 280)
    X, Y = np.meshgrid(x, y, indexing='ij')
    expected_mask = np.zeros(X.shape, dtype=bool)
    for shift_x in (0.0, 0.4 * um, 0.9 * um, 1.3 * um):
        for shift_y in (0.0, 0.4 * um):
            distance_squared = (X - (0.2 * um + shift_x)) ** 2 + (Y - (0.2 * um + shift_y)) ** 2
            expected_mask |= (distance_squared <= (0.15 * um) ** 2) & (distance_squared > (0.07 * um) ** 2)
    nested_mask = np.asarray(rasterize('blocks', nested, X, Y, np), dtype=bool)
    mismatched = int((nested_mask != expected_mask).sum())
    add('nested_raster_closed_form', mismatched <= 4 and nested_mask.any(), mismatched)   # rounding at the rims only


# ---- bucketed rasters ----
def _raster_checks(add):
    """_array_mask (per-copy tests near each point) equals the union of the copies exactly on float64 and float32
    centres for rounded rectangles, rotated ellipses whose boxes overlap, and polygons; rasterize_window and
    triangle_meshing.contained agree; the overlap warning."""
    from .geometry import _array_mask, rasterize, rasterize_window
    from .shape_contact import array_overlap
    from .triangle_meshing import contained

    um = _UM
    size = (2.0 * um, 1.0 * um)
    objects = [('pad', 'rounded_rectangle', {'x0': 0.02 * um, 'y0': 0.03 * um, 'x1': 0.07 * um, 'y1': 0.06 * um,
                                             'r': 0.01 * um}),
               ('pads', 'array', {'base': 'pad', 'nx': 30, 'ny': 20, 'pitch_x': 0.065 * um, 'pitch_y': 0.045 * um}),
               ('grain', 'ellipse', {'cx': 0.1 * um, 'cy': 0.1 * um, 'a': 0.09 * um, 'b': 0.03 * um, 'angle': 30.0}),
               ('grains', 'array', {'base': 'grain', 'nx': 12, 'ny': 9, 'pitch_x': 0.15 * um, 'pitch_y': 0.1 * um}),
               ('tooth', 'polygon', {'points': [(0.01 * um, 0.01 * um), (0.2 * um, 0.02 * um),
                                                (0.05 * um, 0.1 * um)]}),
               ('teeth', 'array', {'base': 'tooth', 'nx': 8, 'ny': 8, 'pitch_x': 0.24 * um, 'pitch_y': 0.12 * um})]
    shapes = _shapes(objects, size=size)
    names = ('pads', 'grains', 'teeth')
    for dtype in (np.float64, np.float32):
        x = ((np.arange(int(round(size[0] / _RASTER_PIXEL))) + 0.37) * _RASTER_PIXEL).astype(dtype)
        y = ((np.arange(int(round(size[1] / _RASTER_PIXEL))) + 0.37) * _RASTER_PIXEL).astype(dtype)
        X, Y = np.meshgrid(x, y, indexing='ij')
        for name in names:
            label = f'{name}_{np.dtype(dtype).name}'
            union = _union_of_copies(name, shapes, lambda copy: rasterize(copy, shapes, X, Y, np))
            bucketed = _array_mask(shapes[name], shapes, X, Y, np)
            add(f'{label}_bucketed_equals_copies', bucketed is not None and union.any()
                and np.array_equal(bucketed, union), None if bucketed is None else int((bucketed != union).sum()))
            window, cropped = rasterize_window(name, shapes, x, y, np)
            windowed = np.zeros(X.shape, dtype=bool)
            windowed[window] = cropped
            add(f'{label}_window_equals_copies', np.array_equal(windowed, union), int((windowed != union).sum()))
    points = np.random.default_rng(3).uniform((0.0, 0.0), size, size=(20000, 2))
    for name in names:
        union = _union_of_copies(name, shapes, lambda copy: rasterize(copy, shapes, points[:, 0], points[:, 1], np))
        direct = np.asarray(rasterize(name, shapes, points[:, 0], points[:, 1], np), dtype=bool)
        add(f'{name}_contained_equals_copies', np.array_equal(contained(name, shapes, points), union)
            and np.array_equal(direct, union), int(union.sum()))
    warnings = {name: array_overlap(name, shapes) for name in names}
    tight = _shapes([objects[2], ('grains', 'array', {**objects[3][2], 'pitch_x': 0.1 * um})], size=size)
    warnings['tight'] = array_overlap('grains', tight) or ''   # chord of a grain along x: 0.104 um
    add('overlap_warning', 'overlap along x' in warnings.pop('tight') and not any(warnings.values()), warnings)


def _contact_checks(add):
    """shape_contact.contact of pairs whose bounding boxes meet, by their closed-form distance: interleaved fingers,
    discs on a diagonal, a disc in the hole of a plate, a ball in a hollow one, one post on another."""
    from .shape_contact import contact

    def kind(first, second, *others, levels=None):
        shapes = _shapes([('one', *first), ('two', *second), *others], size_z=None if levels is None else levels[1])
        met = contact(['one'], ['two'], shapes, (0.0, 0.0, *_WINDOW), levels)
        return 'apart' if met is None else met.kind

    def disc(x, y, r, **extra):
        return 'circle', {'cx': x * _UM, 'cy': y * _UM, 'r': r * _UM, **extra}

    def ball(r, z=0.5):
        return 'sphere', {'cx': 0.5 * _UM, 'cy': 0.5 * _UM, 'cz': z * _UM, 'r': r * _UM}

    def comb(finger):
        return 'array', {'base': finger, 'nx': 4, 'ny': 1, 'pitch_x': 0.4 * _UM}
    fingers = [(name, 'rectangle', {'x0': x0 * _UM, 'y0': 0.2 * _UM, 'x1': x1 * _UM, 'y1': 1.0 * _UM})
               for name, x0, x1 in (('left', 0.1, 0.2), ('right', 0.3, 0.4), ('wide', 0.2, 0.4))]
    plate = ('difference', {'base': 'sheet', 'subtract': ['hole']})
    holed = [('sheet', *disc(0.7, 0.7, 0.6)), ('hole', *disc(0.7, 0.7, 0.3))]
    shell = [('sheet', *ball(0.45)), ('hole', *ball(0.3))]
    diagonal = 0.2 * math.sqrt(2.0)   # shift along x and y that puts two discs of radius 0.2 in contact
    solid = (0.0, 1.0 * _UM)
    found = {
        'fingers': (kind(comb('left'), comb('right'), *fingers), 'apart'),
        'fingers_touch': (kind(comb('left'), comb('wide'), *fingers), 'touch'),
        **{f'discs_{want}': (kind(disc(0.4, 0.4, 0.2), disc(0.4 + step * diagonal, 0.4 + step * diagonal, 0.2)), want)
           for step, want in ((1.001, 'apart'), (1.0, 'touch'), (0.999, 'overlap'))},
        'disc_in_hole': (kind(disc(0.7, 0.7, 0.2), plate, *holed), 'apart'),
        'disc_over_hole': (kind(disc(0.85, 0.7, 0.2), plate, *holed), 'overlap'),
        'ball_in_shell': (kind(ball(0.28), plate, *shell, levels=solid), 'apart'),
        'ball_over_shell': (kind(ball(0.28, 0.55), plate, *shell, levels=solid), 'overlap'),
        'posts_stacked': (kind(disc(0.4, 0.4, 0.2, z0=0.0, z1=0.5 * _UM),
                               disc(0.6, 0.4, 0.2, z0=0.5 * _UM, z1=0.8 * _UM), levels=solid), 'touch')}
    add('shape_contact', all(got == want for got, want in found.values()), found)


# ---- copies that vary with their index ----
def _varied_checks(add):
    """An array of varying copies of a ring against the circles its formulas give (places by cells side by side counted
    from the centre, one copy left out): masks, the region of a part, renames, and what is refused."""
    from .geometry import rasterize, resolve_geometry, resolve_parts
    from .shape_contact import array_overlap, varied_overlap
    from .validate import validate

    um = _UM
    ring = [('disc', 'circle', {'cx': 1.0 * um, 'cy': 'mid', 'r': 'r0*(1 + 0.1*s)'}),
            ('core', 'circle', {'cx': 1.0 * um, 'cy': 'mid', 'r': 0.03 * um}),
            ('ring', 'difference', {'base': 'disc', 'subtract': ['core']})]
    row = {'base': 'ring', 'nx': 10, 'pitch_x': 'pitch + 0.01e-6*s', 'count_from': 'centre',
           'define': 's = abs(i)', 'leave_out': 'i == 0.5'}
    parameters = {'mid': 0.7 * um, 'r0': 0.05 * um, 'pitch': 0.17 * um}

    def resolved(objects, errors=None, values=parameters):
        return resolve_geometry(_spec(objects), values, errors=errors)
    shapes = resolved([*ring, ('row', 'varied_array', row)])
    # cells 0.17 + 0.01 |i|: neighbours at |i| and |i| + 1 are 0.175 + 0.01 |i| apart, the middle two 0.175
    places = {0.5: 0.0875, 1.5: 0.2675, 2.5: 0.4575, 3.5: 0.6575, 4.5: 0.8675}
    x, y = np.random.default_rng(3).uniform((0.0, 0.5 * um), (2.0 * um, 0.9 * um), size=(20000, 2)).T
    discs, cores = np.zeros((2, x.size), dtype=bool)
    for index in (sign * step for step in places for sign in (-1, 1)):
        if index != 0.5:
            distance = np.hypot(x - (1.0 + math.copysign(places[abs(index)], index)) * um, y - 0.7 * um)
            discs |= distance <= 0.05 * um * (1 + 0.1 * abs(index))
            cores |= distance <= 0.03 * um
    inside = rasterize('row', shapes, x, y, np)
    add('varied_copies_closed_form', np.array_equal(inside, discs & ~cores) and inside.any(), int(inside.sum()))
    copies = shapes['row'].values['inputs']
    add('varied_copy_names', copies[:2] == ['ring', 'row[-3.5,0]'] and 'row[0.5,0]' not in copies and len(copies) == 9,
        copies)
    spec = _spec([*ring, ('row', 'varied_array', row)])
    part = rasterize('row.core', {**shapes, **resolve_parts(spec, shapes, ['row.core'])}, x, y, np)
    add('varied_part', np.array_equal(part, cores))
    spec.parameters = [ParameterSpec(name, value) for name, value in parameters.items()]
    spec.rename_parameter('pitch', 'cell', get_registry())
    spec.geometry[-1].params['define'] = 's = abs(i)*cell/cell'
    spec.rename_parameter('cell', 'a_cell', get_registry())
    settings = spec.geometry[-1].params
    add('varied_renamed', settings['define'] == 's = abs(i)*a_cell/a_cell' and 'a_cell' in settings['pitch_x'], settings)
    levels = [(issue.level, issue.message) for issue in validate(spec)
              if issue.level != 'info' and issue.path[0] == 'geometry']
    add('varied_valid', not levels, levels)
    plain = {'nx': 3, 'ny': 2, 'pitch_x': _PITCH[0], 'pitch_y': _PITCH[1]}
    one, other = (resolved([('hole', 'circle', _HOLE), ('holes', kind, {'base': 'hole', **plain})])
                  for kind in ('array', 'varied_array'))
    add('varied_constant_is_plain', [(shape.name, shape.values) for shape in one.values() if shape.kind == 'circle']
        == [(shape.name, shape.values) for shape in other.values() if shape.kind == 'circle'])
    close = resolved([('hole', 'circle', _HOLE),
                      ('holes', 'varied_array', {**plain, 'base': 'hole', 'pitch_x': 0.3 * um})])
    add('varied_overlap', varied_overlap('holes', close) is not None and varied_overlap('holes', other) is None
        and array_overlap('holes', one) is None)
    hole = {'cx': 0.4 * um, 'cy': 0.45 * um, 'r': '0.1e-6*(3 - i)'}
    for name, objects, values, at, text in (
            ('failing_copy', [('holes', 'varied_array', {'base': 'hole', 'nx': 5, 'pitch_x': 1e-6})], {}, 'hole',
             "copy (3, 0) of 'holes': r: must be > 0"),
            ('parameter_i', [('holes', 'varied_array', {'base': 'hole', 'nx': 2})], {'i': 1.0}, 'holes', "called 'i'"),
            ('nested', [('row', 'varied_array', {'base': 'hole', 'nx': 2, 'pitch_x': 1e-6}),
                        ('holes', 'varied_array', {'base': 'row', 'nx': 2, 'pitch_x': 1e-6})], {}, 'holes', 'two meanings'),
            ('same_place', [('spot', 'circle', _HOLE), ('holes', 'varied_array', {'base': 'spot', 'nx': 2})], {}, 'holes',
             'same shape in the same place')):
        errors = {}
        resolved([('hole', 'circle', hole), *objects], errors, values)
        add(f'varied_{name}_refused', text in errors.get(at, ''), errors)


# ---- validation ----
def _validation_checks(add):
    """Errors for nx 0, pitch 0, no base, a point base, nz in 2D, a base used twice; a warning for overlapping copies;
    nothing at a good array; nz > 1 without pitch_z refused at resolve (3D)."""
    from .validate import validate

    circle = dict(_HOLE)
    objects = [('b_good', 'circle', circle), ('good', 'array', dict(_HOLE_ARRAY, base='b_good')),
               ('b_close', 'circle', circle), ('close', 'array', dict(_HOLE_ARRAY, base='b_close', pitch_x=0.3 * _UM)),
               ('b_count', 'circle', circle), ('zero_count', 'array', dict(_HOLE_ARRAY, base='b_count', nx=0)),
               ('b_pitch', 'circle', circle), ('zero_pitch', 'array', dict(_HOLE_ARRAY, base='b_pitch', pitch_y=0.0)),
               ('no_base', 'array', dict(_HOLE_ARRAY, base='')),
               ('spot', 'point', {'x': 0.5 * _UM, 'y': 0.5 * _UM}),
               ('point_base', 'array', dict(_HOLE_ARRAY, base='spot')),
               ('b_z', 'circle', circle), ('stacked', 'array', dict(_HOLE_ARRAY, base='b_z', nz=2, pitch_z=0.1 * _UM)),
               ('b_twice', 'circle', circle), ('first', 'array', dict(_HOLE_ARRAY, base='b_twice')),
               ('second', 'array', dict(_HOLE_ARRAY, base='b_twice'))]
    issues = {}
    for issue in validate(_spec(objects)):
        if len(issue.path) == 2 and issue.path[0] == 'geometry':
            issues.setdefault(issue.path[1], []).append((issue.level, issue.message))

    def has(name, level, text):
        return any(found_level == level and text in message for found_level, message in issues.get(name, []))

    add('good_array_clean', 'good' not in issues, issues.get('good'))
    add('overlap_warned', has('close', 'warning', 'overlap'), issues.get('close'))
    add('zero_count_refused', has('zero_count', 'error', 'nx'), issues.get('zero_count'))
    add('zero_pitch_refused', has('zero_pitch', 'error', 'pitch_y'), issues.get('zero_pitch'))
    add('missing_base_refused', has('no_base', 'error', 'base'), issues.get('no_base'))
    add('point_base_refused', has('point_base', 'error', 'not a domain object'), issues.get('point_base'))
    add('nz_in_2d_refused', has('stacked', 'error', 'nz'), issues.get('stacked'))
    add('base_used_twice_refused', has('second', 'error', 'already an input'), issues.get('second'))
    try:
        _shapes([('post', 'circle', dict(_HOLE, z0=0.1 * _UM, z1=0.3 * _UM)),
                 ('posts', 'array', dict(_HOLE_ARRAY, base='post', nz=2))], size=_DOMAIN_3D[:2], size_z=_DOMAIN_3D[2])
        add('nz_without_pitch_z_refused', False, 'no error')
    except ValueError as exc:
        add('nz_without_pitch_z_refused', 'pitch_z' in str(exc), str(exc))


# ---- parts of composites ----
def _part_checks(add):
    """'<composite>.<part>': every part at any depth, its region (closed form) in every copy, no extra shape while none is
    selected, renamed and removed with its objects, what stays refused."""
    from .geometry import PRINTED_KIND, object_parts, rasterize, resolve_geometry
    from .spec import MaterialSpec
    from .validate import validate

    um = _UM
    spec = _spec([('disc', 'circle', {'cx': 0.2 * um, 'cy': 0.2 * um, 'r': 0.15 * um}),
                  ('core', 'circle', {'cx': 0.2 * um, 'cy': 0.2 * um, 'r': 0.07 * um}),
                  ('ring', 'difference', {'base': 'disc', 'subtract': ['core']}),
                  ('rings', 'array', {'base': 'ring', 'nx': 2, 'ny': 2, 'pitch_x': 0.4 * um, 'pitch_y': 0.4 * um}),
                  ('blocks', 'array', {'base': 'rings', 'nx': 2, 'ny': 1, 'pitch_x': 0.9 * um, 'pitch_y': 1.0 * um}),
                  ('drawn', 'rectangle', {'x0': 0.2 * um, 'y0': 1.0 * um, 'x1': 0.8 * um, 'y1': 1.3 * um}),
                  ('line', PRINTED_KIND, {'inputs': ['drawn'], 'blur': 0.02 * um})])
    add('parts', sorted(object_parts(spec)) == ['blocks.core', 'blocks.disc', 'blocks.ring', 'blocks.rings'],
        sorted(object_parts(spec)))
    add('unselected_parts_unresolved', not any('.' in name for name in resolve_geometry(spec, {})))
    spec.materials = [MaterialSpec('m_disc', selection=['blocks.disc']), MaterialSpec('m_core', selection=['blocks.core']),
                      MaterialSpec('m_rings', selection=['blocks.rings'])]
    shapes = resolve_geometry(spec, {})
    x, y = np.random.default_rng(3).uniform((0.0, 0.0), _WINDOW, size=(20000, 2)).T
    radius = np.min([np.hypot(x - (0.2 + 0.4 * i + 0.9 * k) * um, y - (0.2 + 0.4 * j) * um)
                     for i in range(2) for j in range(2) for k in range(2)], axis=0)
    for name, expected in (('blocks.disc', radius <= 0.15 * um), ('blocks.core', radius <= 0.07 * um),
                           ('blocks.rings', (radius <= 0.15 * um) & (radius > 0.07 * um))):
        add(f'{name}_in_every_copy', np.array_equal(rasterize(name, shapes, x, y, np), expected))

    def messages(*selection):
        spec.materials[0].selection = list(selection)
        return [issue.message for issue in validate(spec) if issue.level == 'error' and issue.path == ('material', 'm_disc')]
    add('part_accepted', not messages('blocks.disc'), messages('blocks.disc'))
    for name, text in (('core', "'blocks.core' selects"), ('ring.core', "write 'blocks.core'"), ('blocks.disk', 'no object'),
                       ('drawn', 'on a mask'), ('line.drawn', 'on a mask')):
        found = messages(name)
        add(f'{name}_refused', len(found) == 1 and text in found[0], found)
    spec.materials[0].selection = ['blocks.disc']
    spec.rename_geometry('blocks', 'field', get_registry())
    spec.rename_geometry('core', 'hole', get_registry())
    names = [material.selection for material in spec.materials]
    add('renamed', names == [['field.disc'], ['field.hole'], ['field.rings']], names)
    spec.remove_geometry('hole', get_registry())
    names = [material.selection for material in spec.materials]
    add('removed', names == [['field.disc'], [], ['field.rings']], names)


# ---- 3D ----
def _three_d_checks(add):
    """z copies: names, z extent, contains_points_3d (bucketed along z, and an open-ended base bucketed in xy) equal to
    the union of the copies, rasterize_box vs the point tests, one gmsh solid per copy."""
    from .geometry import contains_points_3d, rasterize_box, z_extent
    from .meshing import TetrahedronSizing
    from .tetrahedral_meshing import model_solids

    um = _UM
    # every post end on a 0.02 um cell edge (pitch_z 0.36): an end on a centre flips a whole layer between the float32
    # section compare and the float64 point test
    objects = [('post', 'circle', {'cx': 0.15 * um, 'cy': 0.15 * um, 'r': 0.08 * um, 'z0': 0.1 * um, 'z1': 0.3 * um}),
               ('posts', 'array', {'base': 'post', 'nx': 3, 'ny': 3, 'nz': 2, 'pitch_x': 0.35 * um,
                                   'pitch_y': 0.3 * um, 'pitch_z': 0.36 * um}),
               ('bar', 'rectangle', {'x0': 0.05 * um, 'y0': 0.7 * um, 'x1': 0.2 * um, 'y1': 0.75 * um}),
               ('bars', 'array', {'base': 'bar', 'nx': 4, 'ny': 3, 'pitch_x': 0.28 * um, 'pitch_y': 0.09 * um})]
    shapes = _shapes(objects, size=_DOMAIN_3D[:2], size_z=_DOMAIN_3D[2])
    inputs = shapes['posts'].values['inputs']
    add('z_copy_names', len(inputs) == 18 and inputs[9] == 'posts[0,0,1]' and inputs[-1] == 'posts[2,2,1]',
        inputs[9:11])
    extent = z_extent('posts', shapes)
    add('z_extent', extent == (0.1 * um, 0.3 * um + 1 * (0.36 * um)), list(extent))
    points = np.random.default_rng(5).uniform((0.0, 0.0, 0.0), _DOMAIN_3D, size=(30000, 3))
    for name in ('posts', 'bars'):
        union = _union_of_copies(name, shapes, lambda copy: contains_points_3d(copy, shapes, *points.T))
        inside = contains_points_3d(name, shapes, *points.T)
        add(f'{name}_points_equal_copies', np.array_equal(inside, union) and union.any(), int(union.sum()))
    centres = [((np.arange(int(round(length / (0.02 * um)))) + 0.5) * (0.02 * um)).astype(np.float32)
               for length in _DOMAIN_3D]
    X, Y, Z = np.meshgrid(*(axis.astype(np.float64) for axis in centres), indexing='ij')
    window, cropped = rasterize_box('posts', shapes, *centres, np)
    sections = np.zeros(X.shape, dtype=bool)
    sections[window] = cropped
    point_mask = contains_points_3d('posts', shapes, X.ravel(), Y.ravel(), Z.ravel()).reshape(X.shape)
    share = float((sections != point_mask).mean())
    add('sections_match_points', share <= _SECTION_MISMATCH and point_mask.any(), share)
    sizing = TetrahedronSizing(h_max=0.1 * um, h_min=0.001 * um, growth=1.3, curvature_factor=0.3, object_sizes={},
                               pml_widths={face: 0.0 for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')},
                               pml_layers=8, mesher='gmsh')
    solids = model_solids(shapes, sizing, np.zeros(3), np.array(_DOMAIN_3D))
    kinds = {}
    for solid in solids:
        owner = 'posts' if solid.name == 'post' or solid.name.startswith('posts[') else 'bars'
        kinds.setdefault(owner, []).append(solid.kind)
    add('one_solid_per_copy', kinds.get('posts') == ['cylinder'] * 18 and kinds.get('bars') == ['box'] * 12,
        {owner: len(found) for owner, found in kinds.items()})


def _check_geometry(results_by_name):
    checks = SubChecks()
    add = checks.add
    _resolve_checks(add)
    _raster_checks(add)
    _contact_checks(add)
    _varied_checks(add)
    _validation_checks(add)
    _part_checks(add)
    _three_d_checks(add)
    return checks.result()


# ---- triangle mesh: array vs the same circles written out ----
def _sizing():
    from .meshing import TriangleSizing

    return TriangleSizing(h_max=_H, h_min=_H / 100.0, growth=1.3, curvature_factor=0.3, object_sizes={},
                          pml_widths={face: 0.0 for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}, pml_layers=4,
                          mesher='builtin')


def _check_triangle_mesh(results_by_name):
    from .triangle_meshing import element_masks, triangulate

    checks = SubChecks()
    add = checks.add
    written_names = [f'c{i}{j}' for j in range(2) for i in range(3)]
    written = [(f'c{i}{j}', 'circle', dict(_HOLE, cx=_HOLE['cx'] + i * _PITCH[0], cy=_HOLE['cy'] + j * _PITCH[1]))
               for j in range(2) for i in range(3)]
    written_spec = _spec(written)
    array_spec = _spec([('hole', 'circle', _HOLE), ('holes', 'array', _HOLE_ARRAY)])
    written_mesh = triangulate(written_spec, {}, sizing=_sizing())
    array_mesh = triangulate(array_spec, {}, sizing=_sizing())
    add('same_mesh_digest', written_mesh.digest == array_mesh.digest,
        {'written_elements': int(written_mesh.n_elements), 'array_elements': int(array_mesh.n_elements)})
    add('array_is_one_region', list(array_mesh.region_names) == ['holes'], list(array_mesh.region_names))
    areas = np.abs(array_mesh.areas())
    array_area = float(areas[array_mesh.region == 0].sum())
    written_member = np.isin(written_mesh.region, [written_mesh.region_names.index(name) for name in written_names])
    written_area = float(np.abs(written_mesh.areas())[written_member].sum())
    exact = 6.0 * math.pi * _HOLE['r'] ** 2
    add('same_area', abs(array_area - written_area) <= _AREA_RTOL * exact and 0.95 * exact < array_area < exact,
        {'array': array_area, 'written': written_area, 'exact': exact})
    n_array_edges = len(array_mesh.edge_tags.get('holes', ()))
    n_written_edges = sum(len(written_mesh.edge_tags.get(name, ())) for name in written_names)
    add('outline_edges', n_array_edges == n_written_edges > 0, {'array': n_array_edges, 'written': n_written_edges})
    add('six_curves', len(array_mesh.curves) == 6, len(array_mesh.curves))
    window = (0.0, 0.0, *_WINDOW)
    centroids = array_mesh.points[array_mesh.triangles].mean(axis=1)
    array_masks = element_masks(_shapes([('hole', 'circle', _HOLE), ('holes', 'array', _HOLE_ARRAY)]), ['holes'],
                                window, centroids)
    written_masks = element_masks(_shapes(written), written_names, window, centroids)
    add('element_masks', np.array_equal(array_masks['holes'], np.logical_or.reduce(list(written_masks.values()))))
    _check_part_mesh(add)
    return checks.result(elements=int(array_mesh.n_elements))


def _check_part_mesh(add):
    """The hole of an array of rings painted by its part name: the same elements and outline edges as a second array drawn
    over the holes, on the mesh the rings have without it."""
    from .geometry import resolve_geometry
    from .spec import MaterialSpec
    from .triangle_meshing import element_masks, triangulate

    core = dict(_HOLE, r=0.08 * _UM)
    rings = [('hole', 'circle', _HOLE), ('core', 'circle', core),
             ('ring', 'difference', {'base': 'hole', 'subtract': ['core']}),
             ('rings', 'array', dict(_HOLE_ARRAY, base='ring'))]
    drawn = _spec(rings + [('again', 'circle', core), ('cores', 'array', dict(_HOLE_ARRAY, base='again'))])
    named, plain = _spec(rings), _spec(rings)
    named.materials = [MaterialSpec('fill', selection=['rings.core'])]
    meshes = [triangulate(spec, {}, sizing=_sizing()) for spec in (named, drawn, plain)]
    add('part_adds_nothing_to_the_mesh', np.array_equal(meshes[0].points, meshes[2].points)
        and np.array_equal(meshes[0].triangles, meshes[2].triangles))
    masks = [element_masks(resolve_geometry(spec, {}), [name], (0.0, 0.0, *_WINDOW),
                           mesh.points[mesh.triangles].mean(axis=1))[name]
             for spec, name, mesh in ((named, 'rings.core', meshes[0]), (drawn, 'cores', meshes[1]))]
    areas = [float(np.abs(mesh.areas())[mask].sum()) for mesh, mask in zip(meshes, masks)]
    exact = 6.0 * math.pi * core['r'] ** 2
    add('part_area', abs(areas[0] - areas[1]) <= 1e-9 * exact and 0.9 * exact < areas[0] < exact,
        {'part': areas[0], 'drawn_again': areas[1], 'exact': exact})
    edges = [len(mesh.edge_tags.get(name, ())) for mesh, name in zip(meshes, ('rings.core', 'cores'))]
    add('part_outline_edges', edges[0] == edges[1] > 0, edges)


GEOMETRY_ARRAY_SELFTEST_CASES = (
    SelfTestCase(
        name='geometry_array',
        label='Array geometry: copies, rasters, validation, 3D',
        description=(
            'CPU checks of the array kind (model.geometry): a 3 x 2 array of circles resolves into copies named '
            "'holes[i,j]' (base first, i fastest) moved by exactly i pitch_x / j pitch_y, listed right after the "
            'array; only the array is a domain entity (the base consumed); its bounding box is that of the copies; a '
            'difference base and a nested array are copied whole (raster vs the closed-form annuli). The bucketed '
            'raster (each copy tested only near its points) equals the union of the copies exactly on float64 and '
            'float32 centres for 30 x 20 rounded rectangles, 12 x 9 rotated ellipses and 8 x 8 '
            'polygons, as do rasterize_window and triangle_meshing.contained; the overlap warning and shape_contact '
            'against closed-form distances (comb fingers, discs, a holed plate, a hollow ball, stacked posts). An '
            'array of varying '
            'copies (kind varied_array) of a ring: places, radii, a missing copy and the region of a part against closed '
            'forms, renamed parameters, constant settings equal to the plain array, four refusals. validate: nx 0, '
            'pitch 0, no base, a point base, nz in 2D, a base used twice refused, overlapping copies warned. Parts '
            "('<composite>.<part>') of an array of arrays of rings against the closed form, their refusals, renamed and "
            'removed with their objects. 3D: a '
            '3 x 3 x 2 post array (z extent, point tests bucketed along z equal the copies, rasterize_box vs '
            f'contains_points_3d share <= {_SECTION_MISMATCH:g}) and an open-ended bar array; one gmsh solid per '
            'copy. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_geometry,
        max_wall_time=300.0),
    SelfTestCase(
        name='fem_array_triangle_mesh',
        label='Array triangle mesh: same mesh as the copies written out',
        description=(
            'CPU: triangulate (h 0.08 um, built-in mesher, no ring) of a 3 x 2 array of circles and of the same six '
            'circles written out: the same mesh digest (the meshers see every copy outline in the same order), the '
            'array is one region whose element area equals the six circle regions, as many outline edges, six '
            'curves, element masks equal. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_triangle_mesh,
        max_wall_time=300.0),
)
