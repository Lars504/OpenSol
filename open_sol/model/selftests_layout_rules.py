"""Self-tests of the design-rule check of layouts (CPU, specs() empty, check({}) directly): model.layout_rules and
model.polygon_spacing against closed forms on drawn shapes, on GDS files with placed cells, and against a direct search
over all edges and over rays."""
import json
import math
import struct

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .selftests_layout_import import _gds_record, _xy

_NM = 1e-9
_EXACT = 1e-9          # relative: round-off of coordinates ~1e-16 x position over a length, 1e-12 with the boolean snap
_N_RING = 2000         # edges of the ring outlines (a multiple of 4: a corner at the lowest point)
_RING_OUTER, _RING_INNER, _RING_GAP = 10500.0, 10000.0, 200.0   # [nm]


def _box(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.float64)


def _circle(radius, n, turn=0.0):
    angles = 2.0 * math.pi * (np.arange(n) + turn) / n
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _turned(ring, degrees):
    angle = math.radians(degrees)
    return ring @ np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])


def _layout(**layers):
    """Layout of {layer: (shapes united, shapes cut out)} or {layer: shapes united}, rings in nm."""
    from .fab_layout import Layout, LayoutLayer
    from .polygon_booleans import boolean, loops

    result = []
    for name, shapes in layers.items():
        drawn, cut = shapes if isinstance(shapes, tuple) else (shapes, [])
        region = loops(boolean([[ring] for ring in drawn], [[ring] for ring in cut]))
        result.append(LayoutLayer(name, tuple(ring * _NM for ring in region)))
    return Layout(tuple(result), (), solid=False)


def _checked(layout, rule, minimum, layer='a', other=None):
    """The result of one rule, minimum in nm (angle: deg)."""
    from .layout_rules import check_rules

    scale = 1.0 if rule == 'angle' else _NM
    entry = {'rule': rule, 'layer': layer, 'minimum': minimum * scale}
    return check_rules(layout, [entry if other is None else {**entry, 'other': other}])


def _expect(add, name, result, count, smallest=None, kinds=None):
    """count violations, the smallest measured value [nm; deg], and the set of their kinds."""
    measured = [entry['measured'] / (1.0 if entry['unit'] == 'deg' else _NM) for entry in result['violations']]
    good = result['n_violations'] == count and result['passed'] == (count == 0)
    if smallest is not None and count:
        good = good and abs(measured[0] - smallest) <= _EXACT * max(smallest, 1.0)
    if kinds is not None:
        good = good and {entry['kind'] for entry in result['violations']} == kinds
    add(name, good, {'n': result['n_violations'], 'measured': measured[:5], 'expected_n': count,
                     'expected': smallest, 'kinds': sorted({entry['kind'] for entry in result['violations']})})


# ---- one layer ----
def _straight_checks(add, folder):
    from ..io.fab_export import write_layout
    from ..io.fab_import import read_layout

    bars = [_box(0, 0, 200, 2000), _box(350, 0, 550, 2000)]
    write_layout(_layout(a=bars), folder / 'bars.gds')
    layouts = {'bars': (read_layout(folder / 'bars.gds')[0], '1/0'),
               'slanted': (_layout(a=[_turned(ring, 30.0) for ring in bars]), 'a')}
    for name, (layout, layer) in layouts.items():
        _expect(add, f'{name}_width_at_limit', _checked(layout, 'width', 200, layer), 0)
        _expect(add, f'{name}_width', _checked(layout, 'width', 201, layer), 2, 200.0, {'width'})
        _expect(add, f'{name}_gap_at_limit', _checked(layout, 'gap', 150, layer), 0)
        _expect(add, f'{name}_gap', _checked(layout, 'gap', 151, layer), 1, 150.0, {'gap'})

    length = 200.0 / math.tan(math.radians(10.0))   # a taper of 100 to 500 nm, each wall 10 deg off the axis
    taper = _layout(a=[np.array([(0.0, -50.0), (length, -250.0), (length, 250.0), (0.0, 50.0)])])
    _expect(add, 'taper_tip_at_limit', _checked(taper, 'width', 100), 0)
    _expect(add, 'taper_tip', _checked(taper, 'width', 120), 1, 100.0)

    slab = _layout(a=([_box(0, 0, 1000, 1000)], [_box(425, 400, 575, 1100)]))
    _expect(add, 'notch_at_limit', _checked(slab, 'gap', 150), 0)
    _expect(add, 'notch', _checked(slab, 'gap', 160), 1, 150.0, {'notch'})
    _expect(add, 'notch_arms', _checked(slab, 'width', 400), 0)   # 425 beside the notch, 400 below it


def _corner_checks(add):
    angle_l = _layout(a=[_box(0, 0, 200, 1000), _box(0, 0, 1000, 200)])
    _expect(add, 'square_corners_width', _checked(angle_l, 'width', 200), 0)
    _expect(add, 'square_corners_gap', _checked(angle_l, 'gap', 700), 0)
    triangle = _layout(a=[np.array([(0.0, 0.0), (1000.0, 0.0), (500.0, 500.0 * math.sqrt(3.0))])])
    _expect(add, 'corners_of_60_deg', _checked(triangle, 'width', 500), 0)
    half = math.radians(15.0)
    wedge = _layout(a=[2000.0 * np.array([(0.0, 0.0), (math.cos(half), -math.sin(half)), (math.cos(half),
                                                                                        math.sin(half))])])
    _expect(add, 'sharp_tip', _checked(wedge, 'width', 100), 1, 0.0)
    _expect(add, 'corner_angle', _checked(wedge, 'angle', 45), 1, 30.0, {'corner'})
    _expect(add, 'corner_angle_at_limit', _checked(wedge, 'angle', 30), 0)


def _union_checks(add):
    joined = _layout(a=[_box(0, 0, 500, 300), _box(400, 0, 900, 300), _box(900, 0, 1400, 300)])
    _expect(add, 'overlapping_and_abutting', _checked(joined, 'gap', 400), 0)
    corners = _layout(a=[_box(0, 0, 500, 500), _box(500, 500, 1000, 1000)])
    _expect(add, 'corner_contact', _checked(corners, 'gap', 100), 1, 0.0, {'gap'})


def _curve_checks(add):
    """A disc, and a ring beside a straight guide: the outlines are polygons with their corners on the circles."""
    disc = _layout(a=[_circle(100.0, 64)])
    across = 200.0 * math.cos(math.pi / 64)          # between opposite edges
    _expect(add, 'disc_at_limit', _checked(disc, 'width', across), 0)
    _expect(add, 'disc', _checked(disc, 'width', 200), 1, across)

    inset = 1.0 - math.cos(math.pi / _N_RING)         # chord error / radius
    width = (_RING_OUTER - _RING_INNER) * (1.0 - inset)
    top = -(_RING_OUTER + _RING_GAP)
    for name, turn, gap in (('corner_down', 0.0, _RING_GAP), ('edge_down', 0.5, _RING_GAP + _RING_OUTER * inset)):
        layout = _layout(a=([_circle(_RING_OUTER, _N_RING, turn), _box(-20000, top - 600, 20000, top)],
                            [_circle(_RING_INNER, _N_RING, turn)]))
        _expect(add, f'ring_width_at_limit_{name}', _checked(layout, 'width', width), 0)
        _expect(add, f'ring_width_{name}', _checked(layout, 'width', 501), 1, width, {'width'})
        _expect(add, f'ring_gap_at_limit_{name}', _checked(layout, 'gap', gap), 0)
        result = _checked(layout, 'gap', 201)
        _expect(add, f'ring_gap_{name}', result, 1, gap, {'gap'})
        if result['violations']:   # the outer circle is closer than 201 nm over sqrt(2 R 1 nm) to either side
            (x0, _), (x1, _) = result['violations'][0]['points']
            box = result['violations'][0]['box']
            reach = 1.1 * math.sqrt(2.0 * _RING_OUTER) + 2.0 * math.pi * _RING_OUTER / _N_RING
            add(f'ring_gap_place_{name}', max(abs(x0), abs(x1)) <= 20.0 * _NM
                and max(abs(box[0]), abs(box[2])) <= reach * _NM, {'points': [x0, x1], 'box': box})


def _area_checks(add):
    from .layout_rules import check_rules

    layout = _layout(a=([_box(0, 0, 100, 100), _box(200, 0, 300, 100)], [_box(220, 20, 280, 80)]),
                     b=[_box(0, 0, 100, 100)])
    layout = type(layout)((*layout.layers, type(layout.layers[0])(
        'c', (*layout.layers[0].loops, _box(240, 40, 260, 60) * _NM))), (), solid=False)   # an island in the hole
    for layer, areas in (('a', [6400.0]), ('b', []), ('c', [400.0, 6400.0])):
        result = check_rules(layout, {'rule': 'area', 'layer': layer, 'minimum': 1e4 * _NM ** 2})
        measured = [entry['measured'] / _NM ** 2 for entry in result['violations']]
        add(f'area_{layer}', len(measured) == len(areas) and np.allclose(measured, areas, rtol=_EXACT, atol=0.0),
            {'measured': measured, 'expected': areas})


# ---- two layers ----
def _two_layer_checks(add):
    via = [_box(0, 0, 100, 100)]
    metals = {'around': [_box(-30, -40, 130, 140)], 'beside': [_box(300, 0, 500, 100)],
              'part': [_box(50, -200, 400, 300)], 'holed': ([_box(-500, -500, 600, 600)], [_box(40, 40, 60, 60)]),
              'diagonal': [_box(130, 140, 230, 240)],
              'ring': ([_box(-500, -500, 600, 600)], [_box(-60, -60, 160, 160)])}
    layout = _layout(via=via, **metals)

    def checked(rule, minimum, other):
        return _checked(layout, rule, minimum, 'via', other)

    _expect(add, 'enclosure_at_limit', checked('enclosure', 30, 'around'), 0)
    _expect(add, 'enclosure', checked('enclosure', 31, 'around'), 2, 30.0, {'enclosure'})
    _expect(add, 'enclosure_beside', checked('enclosure', 10, 'beside'), 1, 0.0, {'not covered'})
    _expect(add, 'enclosure_hole', checked('enclosure', 10, 'holed'), 1, 0.0, {'not covered'})
    part = checked('enclosure', 10, 'part')
    add('enclosure_part', not part['passed'] and part['violations'][0]['kind'] == 'not covered', part['n_violations'])
    _expect(add, 'separation_at_limit', checked('separation', 50, 'diagonal'), 0)
    _expect(add, 'separation', checked('separation', 51, 'diagonal'), 1, 50.0, {'separation'})
    _expect(add, 'separation_overlap', checked('separation', 10, 'around'), 1, 0.0, {'overlap'})
    _expect(add, 'separation_in_hole', checked('separation', 60, 'ring'), 0)


# ---- placed cells ----
def _cell_checks(add, folder):
    """BAR: 100 x 1000 nm. TOP: three in a row (pitch 250 nm) and one turned by 90 deg and twice as large."""
    from ..io.fab_export import _gds_real8
    from ..io.fab_import import read_layout

    stamp = bytes(24)
    data = (_gds_record('HEADER', struct.pack('>h', 600)) + _gds_record('BGNLIB', stamp)
            + _gds_record('UNITS', _gds_real8(1e-3) + _gds_real8(1e-9))
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'BAR')
            + _gds_record('BOUNDARY') + _gds_record('LAYER', struct.pack('>h', 5))
            + _gds_record('DATATYPE', struct.pack('>h', 0))
            + _xy([(0, 0), (100, 0), (100, 1000), (0, 1000), (0, 0)]) + _gds_record('ENDEL') + _gds_record('ENDSTR')
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'TOP')
            + _gds_record('AREF') + _gds_record('SNAME', b'BAR') + _gds_record('COLROW', struct.pack('>hh', 3, 1))
            + _xy([(0, 0), (750, 0), (0, 2000)]) + _gds_record('ENDEL')
            + _gds_record('SREF') + _gds_record('SNAME', b'BAR') + _gds_record('STRANS', struct.pack('>H', 0))
            + _gds_record('MAG', _gds_real8(2.0)) + _gds_record('ANGLE', _gds_real8(90.0)) + _xy([(10000, 0)])
            + _gds_record('ENDEL') + _gds_record('ENDSTR') + _gds_record('ENDLIB'))
    (folder / 'cells.gds').write_bytes(data)
    layout, _ = read_layout(folder / 'cells.gds')
    _expect(add, 'cells_width', _checked(layout, 'width', 150, '5/0'), 3, 100.0)
    _expect(add, 'cells_width_magnified', _checked(layout, 'width', 201, '5/0'), 4, 100.0)
    _expect(add, 'cells_gap_at_limit', _checked(layout, 'gap', 150, '5/0'), 0)
    _expect(add, 'cells_gap', _checked(layout, 'gap', 151, '5/0'), 2, 150.0)


# ---- against direct searches ----
def _nearest(ring_a, ring_b):
    """Distance of two disjoint convex polygons: every corner of one to every edge of the other."""
    shortest = math.inf
    for corners, ring in ((ring_a, ring_b), (ring_b, ring_a)):
        edges = np.roll(ring, -1, axis=0) - ring
        offset = corners[:, None, :] - ring[None, :, :]
        share = np.clip(np.sum(offset * edges, axis=2) / np.sum(edges * edges, axis=1), 0.0, 1.0)
        shortest = min(shortest, float(np.linalg.norm(offset - share[:, :, None] * edges, axis=2).min()))
    return shortest


def _all_pairs_checks(add):
    """12 x 12 squares turned and shifted at random and a long bar below them: all gaps below 1.2, by either way of
    binning the long edges."""
    from .polygon_spacing import facing_spots, region_spots

    rng = np.random.default_rng(7)
    shapes = [_turned(_box(-1, -1, 1, 1) * rng.uniform(0.8, 1.0) / math.sqrt(2.0), rng.uniform(0.0, 90.0))
              + 3.0 * np.array([i, j]) + rng.uniform(-0.2, 0.2, 2) for i in range(12) for j in range(12)]
    shapes.append(_box(-2, -3, 36, -2))
    centres = np.array([ring.mean(axis=0) for ring in shapes])
    bar = len(shapes) - 1
    expected = {}
    for a in range(bar):
        for b in range(a + 1, len(shapes)):
            if b == bar or np.abs(centres[a] - centres[b]).max() < 3.7:
                distance = _nearest(shapes[a], shapes[b])
                if distance < 1.2:
                    expected[a, b] = distance
    for name, max_pieces in (('split', None), ('long', 1)):
        found = {}
        for spot in facing_spots(shapes, 1.2, 1e-12, inside=False, max_pieces=max_pieces):
            found.setdefault(tuple(sorted(spot.rings)), spot.distance)   # shortest first
        errors = [abs(found[pair] - distance) for pair, distance in expected.items() if pair in found]
        add(f'all_gaps_{name}', found.keys() == expected.keys() and max(errors) <= 1e-9,
            {'found': len(found), 'expected': len(expected), 'error': max(errors, default=None)})
        found = {}
        for spot in region_spots(shapes[:bar], shapes[bar:], 1.2, 1e-12, max_pieces=max_pieces):
            found.setdefault(tuple(sorted(spot.rings)), spot.distance)
        wanted = {pair: distance for pair, distance in expected.items() if pair[1] == bar}
        add(f'all_separations_{name}', found.keys() == wanted.keys()
            and all(abs(found[pair] - wanted[pair]) <= 1e-9 for pair in wanted),
            {'found': len(found), 'expected': len(wanted)})


def _shortest_ray(ring, n_points=40):
    """Shortest of the rays square on the edges of ring (inside on the left) to the first edge they meet, where the two
    edges face each other within the angle of polygon_spacing; inf for none."""
    from .polygon_spacing import _FACING

    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / lengths[:, None]
    share = (np.arange(n_points) + 0.5) / n_points
    shortest = math.inf
    for start, edge, normal in zip(ring, edges, normals):
        points = start + share[:, None] * edge
        across = normal[0] * edges[:, 1] - normal[1] * edges[:, 0]
        offset = ring[None, :, :] - points[:, None, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = (offset[..., 0] * edges[:, 1] - offset[..., 1] * edges[:, 0]) / across
            along = (offset[..., 0] * normal[1] - offset[..., 1] * normal[0]) / across
        distance = np.where((distance > 1e-9) & (along >= 0.0) & (along <= 1.0), distance, math.inf)
        first = distance.argmin(axis=1)
        nearest = distance[np.arange(n_points), first]
        facing = np.isfinite(nearest) & (normals[first] @ normal <= -_FACING)
        shortest = min(shortest, float(nearest[facing].min(initial=math.inf)))
    return shortest


def _random_shapes(rng, tries=400):
    """Star polygons of 8 corners without one below 48 deg (its width 0 would hide every other place)."""
    for _ in range(tries):
        angles = 2.0 * math.pi * (np.arange(8) + rng.uniform(0.0, 0.7, 8)) / 8
        ring = rng.uniform(0.4, 1.0, 8)[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        behind, ahead = np.roll(ring, 1, axis=0) - ring, np.roll(ring, -1, axis=0) - ring
        cosines = np.sum(behind * ahead, axis=1) / (np.linalg.norm(behind, axis=1) * np.linalg.norm(ahead, axis=1))
        if cosines.max() < math.cos(math.radians(48.0)):
            yield ring


def _ray_checks(add):
    """Random polygons: no ray finds a narrower place than the check, and what the check reports is a free chord
    through the measured side (or an edge that cuts off a tip)."""
    from .polygon_spacing import _contained, facing_spots

    missed, wrong, narrow = [], [], 0
    for index, ring in enumerate(_random_shapes(np.random.default_rng(11))):
        corners = ring[:, 0] + 1j * ring[:, 1]
        following = np.roll(corners, -1)
        for inside in (True, False):
            sampled = _shortest_ray(ring if inside else ring[::-1])
            spots = facing_spots([ring], 1.0, 1e-12, inside=inside)
            if sampled < 1.0:
                narrow += 1
                if not spots or spots[0].distance > sampled + 1e-9:
                    missed.append([index, inside, sampled, spots[0].distance if spots else None])
            for spot in spots:
                p, q = (complex(*point) for point in spot.points)
                edge = np.minimum(np.abs(p - corners) + np.abs(q - following),
                                  np.abs(q - corners) + np.abs(p - following)).min() < 1e-9
                samples = np.array([p + part * (q - p) for part in (0.01, 0.5, 0.99)])
                free = edge or np.all(_contained(samples, corners, following) == inside)
                if not free or abs(abs(q - p) - spot.distance) > 1e-9 or not spot.distance > 0.0:
                    wrong.append([index, inside, spot.distance])
    add('rays_none_missed', not missed and narrow >= 10, {'missed': missed[:5], 'narrow_places': narrow})
    add('chords_through_the_side', not wrong, wrong[:5])


# ---- rules ----
def _refusal_checks(checks):
    from .fab_layout import Layout, LayoutLayer
    from .layout_rules import LayoutRule, check_rules, rule_of_text, violation_text

    layout = _layout(a=[_box(0, 0, 100, 100)], b=[_box(300, 0, 400, 100)])
    solid = Layout((LayoutLayer('s', triangles=np.zeros((4, 3, 3))),), (), solid=True)
    good = {'rule': 'width', 'layer': 'a', 'minimum': 5e-8}
    for name, target, rules in (
            ('no_rules', layout, []), ('unknown_layer', layout, {**good, 'layer': 'c'}),
            ('unknown_other', layout, {**good, 'rule': 'separation', 'other': 'c'}),
            ('missing_other', layout, {**good, 'rule': 'enclosure'}), ('stray_other', layout, {**good, 'other': 'b'}),
            ('same_layer', layout, {**good, 'rule': 'separation', 'other': 'a'}),
            ('negative', layout, {**good, 'minimum': -1e-9}), ('not_a_number', layout, {**good, 'minimum': '50nm'}),
            ('unknown_rule', layout, {**good, 'rule': 'density'}), ('unknown_key', layout, {**good, 'units': 'nm'}),
            ('below_round_off', layout, {**good, 'minimum': 1e-12}), ('solid', solid, {**good, 'layer': 's'})):
        checks.add_raises(f'refused_{name}', lambda target=target, rules=rules: check_rules(target, rules))
    checks.add_raises('refused_text', lambda: rule_of_text('gap:1/0'))
    checks.add('rule_text', rule_of_text('enclosure:2/0, 1/0=1e-7') == LayoutRule('enclosure', '2/0', 1e-7, '1/0')
               and rule_of_text('gap:1/0=2e-7') == LayoutRule('gap', '1/0', 2e-7))
    result = check_rules(layout, [good, {'rule': 'width', 'layer': 'a', 'minimum': 1.5e-7}])
    checks.add('report', json.loads(json.dumps(result))['n_violations'] == 1 and result['unchecked_layers'] == ['b']
               and [entry['passed'] for entry in result['rules']] == [True, False]
               and '100 nm' in violation_text(result['violations'][0]), violation_text(result['violations'][0]))


def _check_layout_rules(results_by_name):
    import tempfile
    from pathlib import Path

    checks = SubChecks()
    add = checks.add
    with tempfile.TemporaryDirectory(prefix='open_sol_layout_rules_') as folder:
        _straight_checks(add, Path(folder))
        _cell_checks(add, Path(folder))
    _corner_checks(add)
    _union_checks(add)
    _curve_checks(add)
    _area_checks(add)
    _two_layer_checks(add)
    _all_pairs_checks(add)
    _ray_checks(add)
    _refusal_checks(checks)
    return checks.result()


LAYOUT_RULES_SELFTEST_CASES = (
    SelfTestCase(
        name='layout_rules',
        label='Design rules of a layout: width, gap, separation, enclosure, area, corner angle',
        description=(
            'CPU checks of model.layout_rules on exact outlines. Two bars of 200 nm with a 150 nm gap, read from a '
            'GDS file and turned by 30 deg: a limit equal to the width or gap passes, 1 nm more gives one violation '
            'per bar or gap with the drawn value. A taper of 10 deg per wall is as wide as its cut tip (100 nm); a '
            '150 nm slot is a notch; square and 60 deg corners are no violation, a 30 deg corner is (width 0, angle '
            '30 deg); overlapping and abutting shapes have no gap, squares that touch in a corner have gap 0. A '
            '64-gon disc is 2 R cos(pi / n) wide. A ring of two 2000-gons beside a straight guide: width (R_o - R_i) '
            'cos(pi / n), gap g with a corner and g + R_o (1 - cos(pi / n)) with an edge at the lowest point (g plus '
            'the chord error), one violation each at the right place and none at the limit along the whole bend. '
            'Areas with a hole and an island; enclosure and separation of rectangles (corners 30, 40 apart: 50 nm; '
            'uncovered, partly covered, a hole over the via, overlap, inside a ring); placed, turned and magnified '
            'GDS cells. Against direct searches: 144 turned squares and a long bar (every pair closer than the limit '
            'found with its distance, 1e-9), random star polygons (no ray square on an edge finds a narrower place, '
            'inside or outside; every reported chord runs through the measured side). Refusals. Lengths relative '
            '1e-9 (round-off, uncalibrated). error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_layout_rules,
        max_wall_time=300.0),
)
