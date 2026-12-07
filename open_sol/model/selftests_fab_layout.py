"""Self-tests of the fab exports (CPU, specs() empty, check({}) directly): exact polygon booleans (model.polygon_booleans)
against closed-form areas, loop orientation and vertex counts, keyholes and bisection, watertight extrusions; layouts
of models (model.fab_layout: paint order, composites, arrays, mirror unfolding, 3D slices and drawn shells); and the
files of io.fab_export read back (GDSII records and reals, DXF entities, SVG paths, Gerber regions, STL triangles)."""
import math
import struct

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .spec import DomainSpec, GeometrySpec, MaterialSpec, ModelSpec, PhysicsSpec

_EXACT = 1e-12          # relative: areas / volumes of booleans with exact inputs (only rounding of crossings)
_SQRT3 = math.sqrt(3.0)
_N_CIRCLE = 64          # circle outlines of the boolean checks: vertices on the axes


def _square(x0, y0, size):
    return [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]


def _circle(cx, cy, radius, n=_N_CIRCLE):
    angles = np.linspace(0.0, 2.0 * math.pi, n + 1)[:-1]
    return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])


def _ngon_area(radius, n):
    return 0.5 * n * radius * radius * math.sin(2.0 * math.pi / n)


def _signed_areas(rings):
    from .polygon_booleans import ring_area

    return sorted(ring_area(ring) for ring in rings)


def _relative(value, expected):
    return abs(value - expected) / abs(expected)


# ---- booleans ----
def _boolean_checks(add):
    """Touching squares, a square hole, corner contact, a plus sign, a hexagram (crossing edges), circles, a nearly
    horizontal crossing."""
    from .polygon_booleans import boolean, loops

    union = boolean([[_square(0, 0, 1)], [_square(1, 0, 1)]])
    rings = loops(union)
    add('touching_union', union.area() == 2.0 and len(rings) == 1 and len(rings[0]) == 4,
        {'area': union.area(), 'vertices': [len(ring) for ring in rings]})

    framed = boolean([[_square(0, 0, 3)]], [[_square(1, 1, 1)]])
    add('square_hole', framed.area() == 8.0 and _signed_areas(loops(framed)) == [-1.0, 9.0],
        {'area': framed.area(), 'loop_areas': _signed_areas(loops(framed))})
    even_odd = boolean([[_square(0, 0, 3), _square(1, 1, 1)]])
    add('even_odd_operand', even_odd.area() == 8.0, even_odd.area())

    corner = boolean([[_square(0, 0, 1)], [_square(1, 1, 1)]])
    add('corner_contact', corner.area() == 2.0 and _signed_areas(loops(corner)) == [1.0, 1.0],
        _signed_areas(loops(corner)))

    bar_x = [(0, 1), (3, 1), (3, 2), (0, 2)]
    bar_y = [(1, 0), (2, 0), (2, 3), (1, 3)]
    plus = boolean([[bar_x], [bar_y]])
    plus_rings = loops(plus)
    add('plus_union', plus.area() == 5.0 and len(plus_rings) == 1 and len(plus_rings[0]) == 12,
        {'area': plus.area(), 'vertices': [len(ring) for ring in plus_rings]})
    add('plus_intersection', boolean([[bar_x], [bar_y]], mode='all').area() == 1.0)
    arms = boolean([[bar_x]], [[bar_y]])
    add('plus_difference', arms.area() == 2.0 and len(loops(arms)) == 2, len(loops(arms)))

    up = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.5 * _SQRT3)]
    down = [(0.0, _SQRT3 / 3.0), (1.0, _SQRT3 / 3.0), (0.5, -_SQRT3 / 6.0)]
    star = boolean([[up], [down]])
    star_rings = loops(star)
    add('hexagram_union', _relative(star.area(), _SQRT3 / 3.0) <= _EXACT and len(star_rings) == 1
        and len(star_rings[0]) == 12, {'area': star.area(), 'vertices': [len(ring) for ring in star_rings]})
    hexagon = boolean([[up], [down]], mode='all')
    add('hexagram_intersection', _relative(hexagon.area(), _SQRT3 / 6.0) <= _EXACT
        and [len(ring) for ring in loops(hexagon)] == [6], hexagon.area())

    disc = boolean([[_circle(0.0, 0.0, 1.0)]])
    add('circle_area', _relative(disc.area(), _ngon_area(1.0, _N_CIRCLE)) <= _EXACT
        and [len(ring) for ring in loops(disc)] == [_N_CIRCLE], disc.area())
    ring = boolean([[_circle(0.0, 0.0, 1.0)]], [[_circle(0.0, 0.0, 0.5)]])
    add('annulus', _relative(ring.area(), _ngon_area(1.0, _N_CIRCLE) - _ngon_area(0.5, _N_CIRCLE)) <= _EXACT
        and [len(loop) for loop in loops(ring)] == [_N_CIRCLE, _N_CIRCLE], ring.area())
    lens = boolean([[_circle(0.0, 0.0, 1.0)], [_circle(1.0, 0.0, 1.0)]], mode='all')
    exact_lens = 2.0 * math.acos(0.5) - 0.5 * _SQRT3   # two unit circles at distance 1
    add('lens_area', _relative(lens.area(), exact_lens) <= 3e-3, {'area': lens.area(), 'circles': exact_lens})
    same = boolean([[_square(0, 0, 1)], [_square(0, 0, 1)]])
    add('identical_copies', same.area() == 1.0 and len(loops(same)) == 1)
    add('empty_intersection', boolean([[_square(0, 0, 1)], [_square(2, 0, 1)]], mode='all').empty)
    # a nearly horizontal edge (dx / dy = 1.5e5) crossing a vertical one: both take one crossing x
    shallow = [(0.5, 0.5), (2.0, 0.50001), (2.0, 0.6), (0.5, 0.6)]
    notched = boolean([[_square(0, 0, 1)]], [[shallow]])
    expected = 1.0 - 0.05 + 1e-5 / 1.5 * 0.125
    try:
        notch_loops = len(loops(notched))
    except RuntimeError as exc:
        notch_loops = str(exc)
    add('shallow_crossing', notch_loops == 1 and _relative(notched.area(), expected) <= 1e-9,
        {'loops': notch_loops, 'area': notched.area(), 'expected': expected})


def _keyhole_checks(add):
    """Keyholed polygons: one polygon per outer loop, the area kept; bisection below max_points."""
    from .polygon_booleans import boolean, hole_free_polygons, keyholed, loops, ring_area

    framed = keyholed(loops(boolean([[_square(0, 0, 3)]], [[_square(1, 1, 1)], [_square(0.25, 0.25, 0.5)]])))
    add('keyhole_one_polygon', len(framed) == 1 and ring_area(framed[0]) == 9.0 - 1.0 - 0.25,
        {'polygons': len(framed), 'area': [ring_area(polygon) for polygon in framed]})
    frame = loops(boolean([[_square(0, 0, 5)]], [[_square(1, 1, 3)]]))
    islands = keyholed(loops(boolean([frame, [_square(2, 2, 1)]])))
    add('island_in_hole', sorted(ring_area(polygon) for polygon in islands) == [1.0, 16.0],
        sorted(ring_area(polygon) for polygon in islands))
    pieces = hole_free_polygons([_circle(0.0, 0.0, 1.0), _circle(0.0, 0.0, 0.5)], max_points=20)
    total = sum(ring_area(piece) for piece in pieces)
    add('bisected_annulus', max(len(piece) for piece in pieces) <= 20 and len(pieces) > 1
        and _relative(total, _ngon_area(1.0, _N_CIRCLE) - _ngon_area(0.5, _N_CIRCLE)) <= _EXACT,
        {'pieces': len(pieces), 'largest': max(len(piece) for piece in pieces), 'area': total})


def _watertight(triangles) -> tuple:
    """(every directed edge has exactly one reverse and no twin, enclosed volume) of (t, 3, 3) triangles."""
    edges = {}
    for triangle in np.asarray(triangles).tolist():
        corners = [tuple(point) for point in triangle]
        for start, end in zip(corners, corners[1:] + corners[:1]):
            edges[(start, end)] = edges.get((start, end), 0) + 1
    closed = all(count == 1 and edges.get((end, start)) == 1 for (start, end), count in edges.items())
    triangles = np.asarray(triangles, dtype=np.float64)
    volume = float(np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0)
    return closed, volume


def _extrusion_checks(add):
    """Extrusions of a framed square and of a crescent (crossing circles) are closed, outward and of exact volume;
    ear clipping past a straight-through vertex."""
    from .polygon_booleans import boolean, ear_clipped, extrusion

    framed = boolean([[_square(0, 0, 3)]], [[_square(1, 1, 1)]])
    closed, volume = _watertight(extrusion(framed, 0.0, 2.0))
    add('extruded_frame', closed and volume == 16.0, {'closed': closed, 'volume': volume})
    crescent = boolean([[_circle(0.0, 0.0, 1.0)]], [[_circle(0.4, 0.3, 0.8)]])
    closed, volume = _watertight(extrusion(crescent, -0.5, 0.25))
    add('extruded_crescent', closed and _relative(volume, 0.75 * crescent.area()) <= _EXACT,
        {'closed': closed, 'volume': volume, 'expected': 0.75 * crescent.area()})
    straight = np.array([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)])   # a straight-through vertex
    caps = straight[ear_clipped(straight)]
    first, second = caps[:, 1] - caps[:, 0], caps[:, 2] - caps[:, 0]
    cap_areas = 0.5 * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    add('cap_straight_vertex', len(caps) == 3 and bool(np.all(cap_areas > 0.0)) and cap_areas.sum() == 2.0,
        cap_areas.tolist())


# ---- layouts of models ----
_UM = 1e-6


def _spec_2d(objects, materials, size=(4 * _UM, 3 * _UM), physics=()):
    spec = ModelSpec(title='Self-test: fab layout', domain=DomainSpec(size_x=size[0], size_y=size[1]))
    spec.geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in objects]
    spec.materials = [MaterialSpec(name, selection=list(selection)) for name, selection in materials]
    spec.physics = list(physics)
    return spec


def _layer_area(layout, name):
    from .polygon_booleans import rings_area

    layer = next((layer for layer in layout.layers if layer.name == name), None)
    return None if layer is None else rings_area(list(layer.loops))


def _plane_checks(add):
    """A slab with an array of holes painted over by a later material, a ring (difference), object layers, the
    background, mirror unfolding with a cut-off half."""
    from .fab_layout import arc_segments, plane_layout

    tolerance = 1e-9
    radius = 0.2 * _UM
    objects = [('slab', 'rectangle', {'x0': 0.5 * _UM, 'y0': 0.5 * _UM, 'x1': 3.5 * _UM, 'y1': 1.5 * _UM}),
               ('hole', 'circle', {'cx': 1.0 * _UM, 'cy': 1.0 * _UM, 'r': radius}),
               ('holes', 'array', {'base': 'hole', 'nx': 3, 'ny': 1, 'pitch_x': 1.0 * _UM, 'pitch_y': 1.0 * _UM}),
               ('outer', 'circle', {'cx': 2.0 * _UM, 'cy': 2.3 * _UM, 'r': 0.5 * _UM}),
               ('inner', 'circle', {'cx': 2.0 * _UM, 'cy': 2.3 * _UM, 'r': 0.3 * _UM}),
               ('ring', 'difference', {'base': 'outer', 'subtract': ['inner']})]
    spec = _spec_2d(objects, [('air', ['all']), ('si', ['slab', 'ring']), ('oxide', ['holes'])])
    hole_area = _ngon_area(radius, arc_segments(radius, tolerance))
    ring_area = (_ngon_area(0.5 * _UM, arc_segments(0.5 * _UM, tolerance))
                 - _ngon_area(0.3 * _UM, arc_segments(0.3 * _UM, tolerance)))
    layout = plane_layout(spec, {}, tolerance=tolerance)
    add('material_layers', [layer.name for layer in layout.layers] == ['si', 'oxide'],
        [layer.name for layer in layout.layers])
    add('painted_over', _relative(_layer_area(layout, 'si'), 3e-12 - 3 * hole_area + ring_area) <= 1e-9,
        {'area': _layer_area(layout, 'si'), 'expected': 3e-12 - 3 * hole_area + ring_area})
    add('array_layer', _relative(_layer_area(layout, 'oxide'), 3 * hole_area) <= 1e-9, _layer_area(layout, 'oxide'))
    with_background = plane_layout(spec, {}, tolerance=tolerance, background=True)
    expected_air = 12e-12 - 3e-12 - ring_area
    add('background_layer', _relative(_layer_area(with_background, 'air'), expected_air) <= 1e-9,
        {'area': _layer_area(with_background, 'air'), 'expected': expected_air})
    objects_layout = plane_layout(spec, {}, layers='object', tolerance=tolerance)
    add('object_layers', [layer.name for layer in objects_layout.layers] == ['slab', 'holes', 'ring']
        and _relative(_layer_area(objects_layout, 'slab'), 3e-12) <= 1e-12,
        [layer.name for layer in objects_layout.layers])
    clipped = plane_layout(_spec_2d([('wide', 'rectangle', {'x0': -1 * _UM, 'y0': 1 * _UM, 'x1': 5 * _UM,
                                                            'y1': 2 * _UM})], [('si', ['wide'])]), {}, clip=True)
    add('clipped', _relative(_layer_area(clipped, 'si'), 4e-12) <= 1e-12, _layer_area(clipped, 'si'))

    mirror = [PhysicsSpec('em', 'em_fdtd_ez', settings={'bc_x_lo': 'symmetric'})]
    objects = [('strip', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 1 * _UM, 'y1': 0.5 * _UM}),
               ('dot', 'circle', {'cx': 0.0, 'cy': 2 * _UM, 'r': 0.5 * _UM}),
               ('beyond', 'rectangle', {'x0': -2 * _UM, 'y0': 1 * _UM, 'x1': -1 * _UM, 'y1': 1.5 * _UM})]
    spec = _spec_2d(objects, [('si', ['strip', 'dot', 'beyond'])], physics=mirror)
    dot_area = _ngon_area(0.5 * _UM, arc_segments(0.5 * _UM, tolerance))
    unfolded = plane_layout(spec, {}, tolerance=tolerance)
    add('unfolded', _relative(_layer_area(unfolded, 'si'), 1e-12 + dot_area) <= 1e-9,
        {'area': _layer_area(unfolded, 'si'), 'expected': 1e-12 + dot_area})
    as_drawn = plane_layout(spec, {}, tolerance=tolerance, unfold=False)
    add('not_unfolded', _relative(_layer_area(as_drawn, 'si'), 0.5e-12 + dot_area + 0.5e-12) <= 1e-9,
        _layer_area(as_drawn, 'si'))


def _solid_checks(add):
    """2D extrusion; a 3D stack: substrate box, z prism pillar, a slab with array holes painted over, a tapered
    rectangle and a sphere as drawn shells, the z cut of a plane layout; drawn shells on a mirror plane."""
    from .fab_layout import arc_segments, plane_layout, solid_layout

    tolerance = 1e-9
    spec = _spec_2d([('bar', 'rectangle', {'x0': 1 * _UM, 'y0': 1 * _UM, 'x1': 3 * _UM, 'y1': 2 * _UM})],
                    [('si', ['bar'])])
    layout = solid_layout(spec, {}, thickness=0.5 * _UM, tolerance=tolerance)
    closed, volume = _watertight(layout.layers[0].triangles)
    add('extruded_2d', closed and _relative(volume, 1e-18) <= 1e-12, {'closed': closed, 'volume': volume})
    add('needs_thickness', _raises(lambda: solid_layout(spec, {})))

    radius = 0.3 * _UM
    objects = [('substrate', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': 4 * _UM, 'y1': 4 * _UM, 'z1': 1 * _UM}),
               ('pillar', 'circle', {'cx': 1 * _UM, 'cy': 1 * _UM, 'r': radius, 'z0': 1 * _UM, 'z1': 1.5 * _UM}),
               ('membrane', 'rectangle', {'x0': 2 * _UM, 'y0': 0.5 * _UM, 'x1': 3.5 * _UM, 'y1': 3.5 * _UM,
                                          'z0': 1 * _UM, 'z1': 1.5 * _UM}),
               ('hole', 'circle', {'cx': 2.4 * _UM, 'cy': 1 * _UM, 'r': radius, 'z0': 1 * _UM, 'z1': 1.5 * _UM}),
               ('holes', 'array', {'base': 'hole', 'nx': 2, 'ny': 3, 'pitch_x': 0.7 * _UM, 'pitch_y': 1 * _UM}),
               ('ridge', 'rectangle', {'x0': 0.5 * _UM, 'y0': 2.5 * _UM, 'x1': 1.5 * _UM, 'y1': 3.5 * _UM,
                                       'z0': 1 * _UM, 'z1': 1.4 * _UM, 'sidewall_angle': 20.0}),
               ('ball', 'sphere', {'cx': 3 * _UM, 'cy': 3 * _UM, 'cz': 2.5 * _UM, 'r': 0.4 * _UM})]
    spec = ModelSpec(title='Self-test: fab layout 3D', domain=DomainSpec(size_x=4 * _UM, size_y=4 * _UM,
                                                                         size_z=3 * _UM))
    spec.geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in objects]
    spec.materials = [MaterialSpec('air', selection=['all']), MaterialSpec('si', selection=['substrate', 'pillar',
                                                                                             'membrane', 'ridge']),
                      MaterialSpec('gold', selection=['ball']), MaterialSpec('oxide', selection=['holes'])]
    layout = solid_layout(spec, {}, tolerance=tolerance)
    names = [layer.name for layer in layout.layers]
    add('solid_layers', names == ['si', 'gold', 'oxide'], names)
    hole_area = _ngon_area(radius, arc_segments(radius, tolerance))
    tan = math.tan(math.radians(20.0))
    widths = [1e-6 - 2.0 * tan * height for height in (0.0, 0.2e-6, 0.4e-6)]
    ridge = 0.4e-6 / 6.0 * (widths[0] ** 2 + 4 * widths[1] ** 2 + widths[2] ** 2)   # prismatoid: exact here
    expected_si = 16e-18 + (hole_area + 1.5e-12 * 3.0 - 6 * hole_area) * 0.5e-6 + ridge   # pillar: hole_area too
    closed, volume = _watertight(layout.layers[0].triangles)
    add('solid_si', closed and _relative(volume, expected_si) <= 1e-9,
        {'closed': closed, 'volume': volume, 'expected': expected_si})
    closed, volume = _watertight(layout.layers[2].triangles)
    add('solid_holes', closed and _relative(volume, 6 * hole_area * 0.5e-6) <= 1e-9, {'closed': closed,
                                                                                       'volume': volume})
    closed, volume = _watertight(layout.layers[1].triangles)
    add('solid_sphere', closed and 0.97 < volume / (4.0 / 3.0 * math.pi * 0.4e-6 ** 3) < 1.0,
        {'closed': closed, 'volume': volume})
    add('drawn_note', any("'ridge'" in note for note in layout.notes), list(layout.notes))
    cut = plane_layout(spec, {}, z=1.25 * _UM, tolerance=tolerance)
    expected_cut = hole_area + (1.5e-12 * 3.0 - 6 * hole_area)
    tapered = (1e-6 - 2.0 * tan * 0.25e-6) ** 2
    add('cut_at_z', _relative(_layer_area(cut, 'si'), expected_cut + tapered) <= 1e-6,
        {'area': _layer_area(cut, 'si'), 'expected': expected_cut + tapered})
    add('cut_needs_z', _raises(lambda: plane_layout(spec, {})))
    spec.geometry.append(GeometrySpec('carved', 'difference', {'base': 'ball', 'subtract': ['pillar']}))
    spec.materials.append(MaterialSpec('metal', selection=['carved']))
    add('3d_boolean_refused', _raises(lambda: solid_layout(spec, {}, tolerance=tolerance)))

    # drawn shells on a mirror plane: a sphere centred on it is its own image, one beside it gains a copy
    mirrored = ModelSpec(title='Self-test: fab layout mirror', domain=DomainSpec(size_x=2 * _UM, size_y=2 * _UM,
                                                                                 size_z=2 * _UM))
    mirrored.geometry = [GeometrySpec('centred', 'sphere', {'cx': 0.0, 'cy': 1 * _UM, 'cz': 1 * _UM, 'r': 0.4 * _UM}),
                         GeometrySpec('beside', 'sphere', {'cx': 1.2 * _UM, 'cy': 1 * _UM, 'cz': 1 * _UM,
                                                           'r': 0.4 * _UM})]
    mirrored.materials = [MaterialSpec('gold', selection=['centred']), MaterialSpec('silver', selection=['beside'])]
    mirrored.physics = [PhysicsSpec('em', 'em_fdtd_ez', settings={'bc_x_lo': 'symmetric'})]
    layout = solid_layout(mirrored, {}, tolerance=tolerance)
    volumes = [_watertight(layer.triangles)[1] / (4.0 / 3.0 * math.pi * 0.4e-6 ** 3) for layer in layout.layers]
    add('mirrored_shells', len(volumes) == 2 and 0.97 < volumes[0] < 1.0 and 1.94 < volumes[1] < 2.0, volumes)
    mirrored.geometry[0].params['cx'] = 0.1 * _UM
    add('straddling_shell_refused', _raises(lambda: solid_layout(mirrored, {}, tolerance=tolerance)))


def _raises(call) -> bool:
    try:
        call()
    except ValueError:
        return True
    return False


# ---- files ----
def _gds_records(data) -> list:
    """[(record type, payload bytes)] of a GDSII stream."""
    records, offset = [], 0
    while offset < len(data):
        length, record_type = struct.unpack('>HH', data[offset:offset + 4])
        records.append((record_type, data[offset + 4:offset + length]))
        offset += length
    return records


def _gds_real(payload) -> float:
    sign = -1.0 if payload[0] & 0x80 else 1.0
    return sign * int.from_bytes(payload[1:8], 'big') / 2.0 ** 56 * 16.0 ** ((payload[0] & 0x7F) - 64)


def _file_checks(add, folder):
    """Every writer on a two-layer layout (a framed square, a disc), the files read back."""
    from pathlib import Path

    from ..io.fab_export import _gds_real8, write_layout
    from .fab_layout import Layout, LayoutLayer
    from .polygon_booleans import boolean, extrusion, loops

    reals = (1e-3, 1e-9, 1.0, 0.1, 2.5e-7, 123456.789)
    add('gds_real8', all(_gds_real(_gds_real8(value)) == value for value in reals),
        [_gds_real(_gds_real8(value)) for value in reals])
    framed = boolean([[_square(0.0, 0.0, 3e-6)]], [[_square(1e-6, 1e-6, 1e-6)]])
    disc = boolean([[_circle(5e-6, 1.5e-6, 1e-6)]])
    plane = Layout((LayoutLayer('frame', loops=tuple(loops(framed))), LayoutLayer('disc', loops=tuple(loops(disc)))),
                   (), solid=False)
    folder = Path(folder)

    records = write_layout(plane, folder / 'chip.gds', layer_numbers={'disc': (7, 2)})
    gds = _gds_records((folder / 'chip.gds').read_bytes())
    types = [record_type for record_type, _ in gds]
    units = next(payload for record_type, payload in gds if record_type == 0x0305)
    xy = [np.frombuffer(payload, dtype='>i4').reshape(-1, 2) for record_type, payload in gds if record_type == 0x1003]
    layers = [struct.unpack('>h', payload)[0] for record_type, payload in gds if record_type == 0x0D02]
    add('gds_structure', types[0] == 0x0002 and types[-1] == 0x0400 and types.count(0x0800) == 2
        and all(len(payload) % 2 == 0 for _, payload in gds), [hex(record_type) for record_type in types[:8]])
    add('gds_units', (_gds_real(units[:8]), _gds_real(units[8:])) == (1e-9 / 1e-6, 1e-9),
        (_gds_real(units[:8]), _gds_real(units[8:])))
    add('gds_closed_keyhole', all(np.array_equal(points[0], points[-1]) for points in xy) and len(xy[0]) == 12
        and layers == [1, 7] and records[1]['gds_layer'] == (7, 2), {'points': [len(points) for points in xy],
                                                                     'layers': layers})
    frame_points = xy[0][:-1].astype(np.float64)
    following = np.roll(frame_points, -1, axis=0)
    area = 0.5 * np.sum(frame_points[:, 0] * following[:, 1] - following[:, 0] * frame_points[:, 1])
    add('gds_frame_area', area == 8e6, area)   # 3 um frame minus 1 um hole on a 1 nm grid

    write_layout(plane, folder / 'chip.dxf')
    dxf = (folder / 'chip.dxf').read_text(encoding='ascii').split('\n')
    pairs = list(zip(dxf[0::2], dxf[1::2]))
    add('dxf_entities', sum(1 for code, value in pairs if code.strip() == '0' and value == 'POLYLINE') == 3
        and ('  0', 'EOF') in pairs and ('  2', 'FRAME') in pairs and ('  2', 'DISC') in pairs)

    write_layout(plane, folder / 'chip.svg')
    from xml.etree import ElementTree

    paths = ElementTree.parse(folder / 'chip.svg').getroot().findall('.//{http://www.w3.org/2000/svg}path')
    add('svg_paths', len(paths) == 2 and paths[0].get('d').count('Z') == 2, len(paths))

    gerber_records = write_layout(plane, folder / 'chip.gbr')
    gerber_files = [Path(record['file']) for record in gerber_records]
    texts = [path.read_text(encoding='ascii') for path in gerber_files]
    add('gerber_files', [path.name for path in gerber_files] == ['chip_frame.gbr', 'chip_disc.gbr']
        and all(text.count('G36*') == 1 and text.rstrip().endswith('M02*') and '%MOMM*%' in text for text in texts),
        [path.name for path in gerber_files])

    solid = Layout((LayoutLayer('frame', triangles=extrusion(framed, 0.0, 1e-6)),), (), solid=True)
    write_layout(solid, folder / 'chip.stl')
    data = (folder / 'chip.stl').read_bytes()
    count = struct.unpack('<I', data[80:84])[0]
    vertices = np.frombuffer(data[84:], dtype=np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)),
                                                        ('attribute', '<u2')]))['vertices']
    closed, volume = _watertight(vertices.astype(np.float64))
    add('stl_read_back', count == len(vertices) == len(solid.layers[0].triangles) and closed
        and _relative(volume, 8.0) <= 1e-6, {'triangles': count, 'closed': closed, 'volume': volume})
    add('stl_refuses_loops', _raises(lambda: write_layout(plane, folder / 'chip2.stl')))


def _check_fab_layout(results_by_name):
    import tempfile

    checks = SubChecks()
    add = checks.add
    _boolean_checks(add)
    _keyhole_checks(add)
    _extrusion_checks(add)
    _plane_checks(add)
    _solid_checks(add)
    with tempfile.TemporaryDirectory(prefix='open_sol_fab_') as folder:
        _file_checks(add, folder)
    return checks.result()


FAB_LAYOUT_SELFTEST_CASES = (
    SelfTestCase(
        name='fab_layout',
        label='Fab exports: polygon booleans, layouts, GDSII / DXF / SVG / Gerber / STL files',
        description=(
            'CPU checks of the fab exports. Booleans (model.polygon_booleans) against closed forms: touching squares '
            'merge into one 4-vertex loop, a framed square (area 8, loops 9 / -1), corner contact gives two loops, a '
            'plus sign (union 5 with 12 vertices, intersection 1, difference two arms), a hexagram of crossing '
            f'triangles (union sqrt(3) / 3 with 12 vertices, hexagon sqrt(3) / 6, relative {_EXACT:g}), {_N_CIRCLE}-gon '
            'circles and an annulus (exact polygon areas), the lens of two unit circles (3e-3 of the circle value), '
            'identical copies, a nearly horizontal edge crossing a vertical one (one closed loop, exact area); '
            'keyholed polygons keep the area, an island in a hole stays apart, bisection keeps '
            'each piece <= 20 vertices; extrusions are closed (every directed edge has one reverse) with exact '
            'volumes; a cap with a straight-through vertex has no zero-area triangle. Layouts (model.fab_layout): material paint order (array holes painted over a slab, a ring '
            'difference, the background), object layers, clipping, mirror unfolding on a symmetric x_lo face (a '
            'half cut off, the rest mirrored); solids: a 2D extrusion, a 3D stack in slices (box, z cylinder, slab '
            'with an array of holes) plus a tapered ridge (prismatoid volume) and a sphere (within 3 % below the '
            'ball) as drawn shells, all '
            'closed, the cut at a height, a 3D difference with a sphere refused; on a symmetric x_lo face a sphere '
            'centred on it is not doubled, one beside it gains a copy, one crossing it off-centre is refused. Files (io.fab_export) read back: '
            'GDSII records, real8 values, units, closed keyholed boundaries and layer numbers, the frame area on the '
            '1 nm grid; DXF polylines and layers; SVG paths; one Gerber file per layer with one region each; the STL '
            'triangles closed with the volume. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_fab_layout,
        max_wall_time=300.0),
)
