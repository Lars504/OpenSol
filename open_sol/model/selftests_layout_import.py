"""Self-tests of the fab imports (CPU, specs() empty, check({}) directly): every fab export read back by io.fab_import
(areas, layers, holes), hand-written files of each format exercising the readers (GDS references, arrays and paths;
DXF bulges, blocks and units; SVG fill rules, transforms, arcs and units; Gerber regions, polarity, draws and step
and repeat; ASCII STL), nonzero booleans, and the model geometry of model.layout_import (polygons and differences,
materials, the new domain, 3D stacks and STL slices, the refusals)."""
import math
import struct

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .selftests_layout_cell import LAYOUT_CELL_SELFTEST_CASES
from .selftests_layout_lines import LAYOUT_LINES_SELFTEST_CASES
from .selftests_process_stack import PROCESS_STACK_SELFTEST_CASES
from .spec import DomainSpec, GeometrySpec, MaterialSpec, ModelSpec

_UM = 1e-6
_GRID = 2e-3     # relative: areas after the 1 nm GDS / Gerber grid (perimeter x half a step over the area)
_SAMPLED = 3e-3  # relative: areas of circles of radius 1 file unit sampled at the default chord error (1e-3 units)


def _relative(value, expected):
    return abs(value - expected) / abs(expected)


def _areas(layout) -> dict:
    from .polygon_booleans import rings_area

    return {layer.name: rings_area(list(layer.loops)) for layer in layout.layers if layer.triangles is None}


def _raises(call) -> bool:
    try:
        call()
    except ValueError:
        return True
    return False


# ---- round trips ----
def _exported_model():
    """A 2D model: a framed rectangle (a ring: rectangle minus disc) in si, a disc inside the hole in gold."""
    spec = ModelSpec(title='Self-test: layout import', domain=DomainSpec(size_x=4 * _UM, size_y=3 * _UM))
    spec.geometry = [GeometrySpec('frame', 'rectangle', {'x0': 0.5 * _UM, 'y0': 0.5 * _UM, 'x1': 3.5 * _UM,
                                                         'y1': 2.5 * _UM}),
                     GeometrySpec('hole', 'circle', {'cx': 2 * _UM, 'cy': 1.5 * _UM, 'r': 0.5 * _UM}),
                     GeometrySpec('ring', 'difference', {'base': 'frame', 'subtract': ['hole']}),
                     GeometrySpec('dot', 'circle', {'cx': 2 * _UM, 'cy': 1.5 * _UM, 'r': 0.2 * _UM})]
    spec.materials = [MaterialSpec('si', selection=['ring']), MaterialSpec('gold', selection=['dot'])]
    return spec


def _round_trip_checks(add, folder):
    from ..io.fab_export import write_layout
    from ..io.fab_import import read_layout
    from .fab_layout import plane_layout, solid_layout
    from .layout_import import layout_model

    layout = plane_layout(_exported_model(), {}, tolerance=1e-9)
    expected = _areas(layout)
    names = {'.gds': {'si': '1/0', 'gold': '2/0'}, '.dxf': {'si': 'SI', 'gold': 'GOLD'}}
    for suffix, tolerance in (('.gds', _GRID), ('.dxf', 1e-12), ('.svg', 1e-12), ('.gbr', _GRID)):
        files = sorted({record['file'] for record in write_layout(layout, folder / f'chip{suffix}')})
        imported, _ = read_layout(files)
        areas = _areas(imported)
        renamed = names.get(suffix, {'si': 'si', 'gold': 'gold'})
        errors = {name: _relative(areas.get(renamed[name], 0.0), area) for name, area in expected.items()}
        holes = sum(1 for layer in imported.layers for ring in layer.loops if _signed(ring) < 0.0)
        add(f'round_trip{suffix.replace(".", "_")}', max(errors.values()) <= tolerance and holes == 1
            and not imported.notes, {'errors': errors, 'holes': holes, 'notes': list(imported.notes)})
        if suffix == '.svg':
            spec, records, _ = layout_model(imported)
            kinds = sorted(item.kind for item in spec.geometry)
            materials = [(item.name, item.selection) for item in spec.materials]
            pad = 0.1 * 3 * _UM   # a tenth of the 3 um layout width on every side
            add('model_of_layout', kinds == ['difference', 'polygon', 'polygon', 'polygon']
                and materials == [('si', ['si_1']), ('gold', ['gold_1'])]
                and _relative(spec.domain.size_x, 3 * _UM + 2 * pad) <= 1e-12 and spec.domain.size_z is None
                and [record['objects'] for record in records] == [1, 1],
                {'kinds': kinds, 'materials': materials, 'size_x': spec.domain.size_x})

    spec = ModelSpec(title='Self-test: layout import 3D', domain=DomainSpec(size_x=4 * _UM, size_y=4 * _UM,
                                                                            size_z=3 * _UM))
    spec.geometry = [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': 4 * _UM, 'y1': 4 * _UM,
                                                  'z1': 1 * _UM}),
                     GeometrySpec('pillar', 'circle', {'cx': 2 * _UM, 'cy': 2 * _UM, 'r': 0.5 * _UM,
                                                       'z0': 1 * _UM, 'z1': 2 * _UM}),
                     GeometrySpec('ball', 'sphere', {'cx': 1 * _UM, 'cy': 1 * _UM, 'cz': 2.2 * _UM, 'r': 0.4 * _UM})]
    spec.materials = [MaterialSpec('si', selection=['slab', 'pillar']), MaterialSpec('au', selection=['ball'])]
    solid = solid_layout(spec, {}, tolerance=1e-9)
    files = [record['file'] for record in write_layout(solid, folder / 'part.stl')]
    imported, _ = read_layout(files)
    add('stl_layers', [layer.name for layer in imported.layers] == ['si', 'au'],
        [layer.name for layer in imported.layers])
    add('stl_curved_needs_slices', _raises(lambda: layout_model(imported)))
    model, records, _ = layout_model(imported, materials={'au': None}, offset=(0.0, 0.0, 0.0))
    prisms = sorted((round(item.params['z0'] / _UM, 6), round(item.params['z1'] / _UM, 6)) for item in model.geometry)
    add('stl_exact_slices', prisms == [(0.0, 1.0), (1.0, 2.0)] and records[0]['objects'] == 2, prisms)
    model, records, _ = layout_model(imported, slices=8)
    add('stl_staircase', records[1]['objects'] >= 6 and model.domain.size_z is not None,
        [record['objects'] for record in records])


def _signed(ring):
    from .polygon_booleans import ring_area

    return ring_area(ring)


# ---- hand-written files ----
def _gds_record(name, payload=b''):
    codes = {'HEADER': 0x0002, 'BGNLIB': 0x0102, 'UNITS': 0x0305, 'ENDLIB': 0x0400, 'BGNSTR': 0x0502,
             'STRNAME': 0x0606, 'ENDSTR': 0x0700, 'BOUNDARY': 0x0800, 'PATH': 0x0900, 'SREF': 0x0A00,
             'AREF': 0x0B00, 'LAYER': 0x0D02, 'DATATYPE': 0x0E02, 'WIDTH': 0x0F03, 'XY': 0x1003, 'ENDEL': 0x1100,
             'SNAME': 0x1206, 'COLROW': 0x1302, 'STRANS': 0x1A01, 'MAG': 0x1B05, 'ANGLE': 0x1C05, 'PATHTYPE': 0x2102}
    if len(payload) % 2:
        payload += b'\0'
    return struct.pack('>HH', len(payload) + 4, codes[name]) + payload


def _xy(points):
    return _gds_record('XY', np.asarray(points, dtype='>i4').tobytes())


def _gds_file(path):
    """Database unit 1 nm. UNIT: a 1 um square on layer 5. TOP: a 3 x 2 array of UNIT (pitch 2 um), UNIT placed
    reflected, turned 90 degrees and magnified 2 at (20, 0) um, and an L-shaped path (width 0.2 um, type 2)."""
    from ..io.fab_export import _gds_real8

    stamp = bytes(24)
    square = [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]
    data = (_gds_record('HEADER', struct.pack('>h', 600)) + _gds_record('BGNLIB', stamp)
            + _gds_record('UNITS', _gds_real8(1e-3) + _gds_real8(1e-9))
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'UNIT')
            + _gds_record('BOUNDARY') + _gds_record('LAYER', struct.pack('>h', 5))
            + _gds_record('DATATYPE', struct.pack('>h', 0)) + _xy(square) + _gds_record('ENDEL')
            + _gds_record('ENDSTR')
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'TOP')
            + _gds_record('AREF') + _gds_record('SNAME', b'UNIT') + _gds_record('COLROW', struct.pack('>hh', 3, 2))
            + _xy([(0, 0), (6000, 0), (0, 4000)]) + _gds_record('ENDEL')
            + _gds_record('SREF') + _gds_record('SNAME', b'UNIT') + _gds_record('STRANS', struct.pack('>H', 0x8000))
            + _gds_record('MAG', _gds_real8(2.0)) + _gds_record('ANGLE', _gds_real8(90.0)) + _xy([(20000, 0)])
            + _gds_record('ENDEL')
            + _gds_record('PATH') + _gds_record('LAYER', struct.pack('>h', 9))
            + _gds_record('DATATYPE', struct.pack('>h', 0)) + _gds_record('PATHTYPE', struct.pack('>h', 2))
            + _gds_record('WIDTH', struct.pack('>i', 200)) + _xy([(0, 10000), (4000, 10000), (4000, 14000)])
            + _gds_record('ENDEL') + _gds_record('ENDSTR') + _gds_record('ENDLIB'))
    path.write_bytes(data)


_DXF = """0
SECTION
2
HEADER
9
$INSUNITS
70
13
0
ENDSEC
0
SECTION
2
BLOCKS
0
BLOCK
8
0
2
PAD
70
0
10
0.0
20
0.0
0
LWPOLYLINE
8
0
90
4
70
1
10
0.0
20
0.0
10
2.0
20
0.0
10
2.0
20
1.0
10
0.0
20
1.0
0
ENDBLK
0
ENDSEC
0
SECTION
2
ENTITIES
0
LWPOLYLINE
8
DISC
90
2
70
1
10
-1.0
20
0.0
42
1.0
10
1.0
20
0.0
42
1.0
0
INSERT
8
PADS
2
PAD
10
10.0
20
0.0
50
90.0
70
2
44
3.0
0
TEXT
8
PADS
10
0.0
20
0.0
1
label
0
ENDSEC
0
EOF
"""

_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="10mm" height="10mm" viewBox="0 0 10 10">
  <g id="layer-union"><path d="M0,0 H4 V4 H0 Z M2,2 H6 V6 H2 Z"/></g>
  <g id="layer-xor" fill-rule="evenodd"><path d="M0,0 H4 V4 H0 Z M2,2 H6 V6 H2 Z"/></g>
  <g><title>scaled</title><rect x="0" y="0" width="2" height="1" transform="translate(1,1) scale(2)"/>
     <circle cx="5" cy="5" r="1" fill="none" stroke="black"/></g>
  <g id="arc"><path d="M 0 0 A 1 1 0 0 1 2 0 Z"/></g>
</svg>
"""

_GERBER = """G04 self-test*
%FSLAX46Y46*%
%MOMM*%
%TF.FileFunction,Other,pads*%
%ADD10C,0.5*%
%ADD11R,1X2*%
%LPD*%
G01*
G36*
X0Y0D02*
X2000000Y0D01*
X2000000Y2000000D01*
X0Y2000000D01*
X0Y0D01*
G37*
%LPC*%
D10*
X1000000Y1000000D03*
%LPD*%
X5000000Y0D02*
X7000000Y0D01*
%SRX3Y1I3J0*%
D11*
X0Y10000000D03*
%SR*%
M02*
"""

_STL = """solid cube
facet normal 0 0 -1
outer loop
vertex 0 0 0
vertex 0 1 0
vertex 1 1 0
endloop
endfacet
facet normal 0 0 -1
outer loop
vertex 0 0 0
vertex 1 1 0
vertex 1 0 0
endloop
endfacet
facet normal 0 0 1
outer loop
vertex 0 0 1
vertex 1 0 1
vertex 1 1 1
endloop
endfacet
facet normal 0 0 1
outer loop
vertex 0 0 1
vertex 1 1 1
vertex 0 1 1
endloop
endfacet
facet normal 0 -1 0
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 1 0 1
endloop
endfacet
facet normal 0 -1 0
outer loop
vertex 0 0 0
vertex 1 0 1
vertex 0 0 1
endloop
endfacet
facet normal 1 0 0
outer loop
vertex 1 0 0
vertex 1 1 0
vertex 1 1 1
endloop
endfacet
facet normal 1 0 0
outer loop
vertex 1 0 0
vertex 1 1 1
vertex 1 0 1
endloop
endfacet
facet normal 0 1 0
outer loop
vertex 1 1 0
vertex 0 1 0
vertex 0 1 1
endloop
endfacet
facet normal 0 1 0
outer loop
vertex 1 1 0
vertex 0 1 1
vertex 1 1 1
endloop
endfacet
facet normal -1 0 0
outer loop
vertex 0 1 0
vertex 0 0 0
vertex 0 0 1
endloop
endfacet
facet normal -1 0 0
outer loop
vertex 0 1 0
vertex 0 0 1
vertex 0 1 1
endloop
endfacet
endsolid cube
"""


def _reader_checks(add, folder):
    from ..io.fab_import import read_layout
    from .layout_import import layout_model

    _gds_file(folder / 'refs.gds')
    layout, _ = read_layout(folder / 'refs.gds')
    areas = _areas(layout)
    add('gds_references', _relative(areas.get('5/0', 0.0), (6.0 + 4.0) * _UM ** 2) <= 1e-12,
        {'area': areas.get('5/0'), 'expected': 10e-12})
    placed = [ring for layer in layout.layers if layer.name == '5/0' for ring in layer.loops
              if ring[:, 0].min() > 10 * _UM]   # the reflected, turned, magnified copy: [20, 22] x [0, 2] um
    bounds = np.concatenate([placed[0].min(axis=0), placed[0].max(axis=0)]) if len(placed) == 1 else None
    add('gds_reflected_turned', bounds is not None and np.allclose(bounds, [20 * _UM, 0.0, 22 * _UM, 2 * _UM],
                                                                   atol=1e-15),
        None if bounds is None else bounds.tolist())
    add('gds_path', _relative(areas.get('9/0', 0.0), 1.64 * _UM ** 2) <= 1e-12,
        {'area': areas.get('9/0'), 'expected': 1.64e-12})   # 4.2 x 0.2 twice minus the 0.2 x 0.2 corner

    (folder / 'pads.dxf').write_text(_DXF, encoding='ascii')
    layout, _ = read_layout(folder / 'pads.dxf')
    areas = _areas(layout)
    add('dxf_bulge_circle', _relative(areas.get('DISC', 0.0), math.pi * _UM ** 2) <= _SAMPLED,
        {'area': areas.get('DISC'), 'expected': math.pi * 1e-12})
    pads = np.concatenate(next(layer.loops for layer in layout.layers if layer.name == 'PADS'))
    add('dxf_block_insert', _relative(areas.get('PADS', 0.0), 4.0 * _UM ** 2) <= 1e-12
        and np.allclose(pads.min(axis=0), [9 * _UM, 0.0], atol=1e-15) and any('TEXT' in note for note in layout.notes),
        {'area': areas.get('PADS'), 'lower': pads.min(axis=0).tolist(), 'notes': list(layout.notes)})
    add('dxf_needs_unit', _raises(lambda: read_layout(_write(folder / 'bare.dxf', _DXF.replace('$INSUNITS\n70\n13',
                                                                                                '$INSUNITS\n70\n0')))))

    (folder / 'shapes.svg').write_text(_SVG, encoding='utf-8')
    layout, _ = read_layout(folder / 'shapes.svg')
    areas = _areas(layout)
    mm2 = 1e-6
    add('svg_nonzero', _relative(areas.get('union', 0.0), 28 * mm2) <= 1e-12, areas.get('union'))
    add('svg_evenodd', _relative(areas.get('xor', 0.0), 24 * mm2) <= 1e-12, areas.get('xor'))
    add('svg_transform', _relative(areas.get('scaled', 0.0), 8 * mm2) <= 1e-12
        and any('without fill' in note for note in layout.notes), {'area': areas.get('scaled'),
                                                                   'notes': list(layout.notes)})
    add('svg_arc', _relative(areas.get('arc', 0.0), 0.5 * math.pi * mm2) <= _SAMPLED, areas.get('arc'))

    (folder / 'pads.gbr').write_text(_GERBER, encoding='ascii')
    layout, _ = read_layout(folder / 'pads.gbr')
    areas = _areas(layout)
    add('gerber_regions', list(areas) == ['pads'] and _relative(areas['pads'], 11.0 * mm2) <= 1e-4,
        {'areas': areas, 'expected': 11e-6})   # 2 x 2 minus a hole, a 2 x 0.5 draw with round ends, 3 pads 1 x 2

    (folder / 'cube.stl').write_text(_STL, encoding='ascii')
    add('stl_needs_unit', _raises(lambda: read_layout(folder / 'cube.stl')))
    layout, _ = read_layout(folder / 'cube.stl', unit=1e-6)
    model, records, _ = layout_model(layout, offset=(0.0, 0.0, 0.0), margin=0.0)
    item = model.geometry[0] if len(model.geometry) == 1 else None
    add('stl_cube', item is not None and item.params['z1'] - item.params['z0'] == 1e-6
        and model.domain.size_z == 1e-6 and records[0]['layer'] == 'cube', [g.params for g in model.geometry])


def _write(path, text):
    path.write_text(text, encoding='ascii')
    return path


def _model_checks(add, folder):
    from ..io.fab_import import read_layout
    from .layout_import import layout_model

    layout, _ = read_layout(folder / 'shapes.svg')
    add('3d_needs_stack', _raises(lambda: layout_model(layout, stack={'union': (0.0, 1e-7)})))
    stack = {name: (0.0, 2e-7) for name in ('union', 'xor', 'scaled', 'arc')}
    model, _, _ = layout_model(layout, stack=stack, materials={'xor': None})
    zs = {(item.params.get('z0'), item.params.get('z1')) for item in model.geometry if item.kind == 'polygon'}
    add('3d_stack', model.domain.size_z is not None and len(zs) == 1 and [m.name for m in model.materials]
        == ['union', 'scaled', 'arc'], {'z': sorted(zs), 'materials': [m.name for m in model.materials]})
    base = ModelSpec(title='base', domain=DomainSpec(size_x=1e-2, size_y=1e-2))
    base.geometry = [GeometrySpec('union_1', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 1e-3, 'y1': 1e-3})]
    base.materials = [MaterialSpec('union', selection=['union_1'])]
    model, _, notes = layout_model(layout, base=base, materials={'xor': None, 'scaled': None, 'arc': None})
    union = next(item for item in model.materials if item.name == 'union')
    add('into_model', union.selection == ['union_1', 'union_1_2'] and model.domain.size_x == 1e-2
        and any('reach outside' in note for note in notes), {'selection': union.selection, 'notes': notes})
    add('unknown_layer_refused', _raises(lambda: layout_model(layout, materials={'nothing': 'x'})))


# ---- review regressions ----
def _dxf_text(*entities):
    return '0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n13\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n' + ''.join(
        '\n'.join(f'{code}\n{value}' for code, value in entity) + '\n' for entity in entities) + \
        '0\nENDSEC\n0\nEOF\n'


_GERBER_CONTOURS = """%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.5*%
G01*
G36*
X0Y0D02*
X1000000Y0D01*
X1000000Y1000000D01*
X0Y1000000D01*
X0Y0D01*
X500000Y500000D02*
X1500000Y500000D01*
X1500000Y1500000D01*
X500000Y1500000D01*
X500000Y500000D01*
G37*
D10*
X5000000Y0D03*
X7000000Y0*
M02*
"""

_GERBER_ARC = """%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.1*%
D10*
X0Y0D02*
G03*
X1000000Y1000000I1000000J0D01*
M02*
"""

_SVG_CSS = """<svg xmlns="http://www.w3.org/2000/svg" width="10mm" height="10mm" viewBox="0 0 10 10">
  <style>/* fills by class */ .outline { fill: none; stroke: #000 } rect.solid { fill: #f00 }
    @media print { .solid { fill: none } }</style>
  <g id="layer-css"><rect class="outline" width="10" height="10"/><rect class="solid" x="1" y="1" width="2" height="2"/>
  </g>
</svg>
"""


def _box(x0, y0, z0, x1, y1, z1):
    """Triangles (12, 3, 3) of a box, counter-clockwise seen from outside."""
    def c(i, j, k):
        return ((x0, x1)[i], (y0, y1)[j], (z0, z1)[k])

    quads = ((c(0, 0, 0), c(0, 1, 0), c(1, 1, 0), c(1, 0, 0)), (c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)),
             (c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)), (c(0, 1, 0), c(0, 1, 1), c(1, 1, 1), c(1, 1, 0)),
             (c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)), (c(1, 0, 0), c(1, 1, 0), c(1, 1, 1), c(1, 0, 1)))
    return [triangle for a, b, d, e in quads for triangle in ((a, b, d), (a, d, e))]


def _review_checks(add, folder):
    from ..io.fab_import import read_layout
    from .fab_layout import Layout, LayoutLayer
    from .layout_import import layout_model
    from .polygon_booleans import boolean, loops, ring_area

    # a ring with an island in its hole: the hole belongs to the ring, the island stays an island
    def square(a, b):
        return [(a * _UM, a * _UM), (b * _UM, a * _UM), (b * _UM, b * _UM), (a * _UM, b * _UM)]

    rings = loops(boolean([[square(0, 10), square(1, 9), square(2, 8)]]))
    model, _, _ = layout_model(Layout((LayoutLayer('cu', tuple(rings)),), (), False), offset=(0.0, 0.0), margin=0.0)
    by_name = {item.name: item for item in model.geometry}
    tops = [by_name[name] for name in model.materials[0].selection]
    area = {name: round(abs(ring_area(item.params['points'])) / _UM ** 2, 9) for name, item in by_name.items()
            if item.kind == 'polygon'}
    pieces = sorted((item.kind, area.get(item.name) or area[item.params['base']],
                     [area[name] for name in item.params.get('subtract', [])]) for item in tops)
    add('island_in_hole', pieces == [('difference', 100.0, [64.0]), ('polygon', 36.0, [])], pieces)

    # STL: a 0.05 um layer under a 0.8 um block keeps its own slice
    triangles = _box(0, 0, 0, 10, 10, 0.05) + _box(2, 2, 0.05, 8, 8, 0.85)
    data = bytearray(80) + struct.pack('<I', len(triangles))
    for triangle in triangles:
        data += struct.pack('<12fH', 0.0, 0.0, 0.0, *(value for point in triangle for value in point), 0)
    (folder / 'thin.stl').write_bytes(bytes(data))
    layout, _ = read_layout(folder / 'thin.stl', unit=1e-6, tolerance=1e-6)
    model, _, _ = layout_model(layout, offset=(0.0, 0.0, 0.0), margin=0.0)
    prisms = sorted((item.params['z0'] / _UM, item.params['z1'] / _UM) for item in model.geometry)
    add('stl_thin_layer', len(prisms) == 2 and np.allclose(prisms, [(0.0, 0.05), (0.05, 0.85)], rtol=1e-6), prisms)

    # Gerber: the contours of one region unite; coordinates without D code repeat the last operation (a flash)
    layout, _ = read_layout(_write(folder / 'contours.gbr', _GERBER_CONTOURS))
    region = list(layout.layers[0].loops)
    expected = (1.75 + 2.0 * math.pi * 0.25 ** 2) * 1e-6
    add('gerber_contours_unite', len(region) == 3 and _relative(_areas(layout)['contours'], expected) <= 5e-3,
        {'loops': len(region), 'area': _areas(layout), 'expected': expected})
    add('gerber_arc_needs_g75', _raises(lambda: read_layout(_write(folder / 'arc.gbr', _GERBER_ARC))))

    # DXF: a mirrored-OCS ellipse stays in world coordinates; a three-corner SOLID; paper space left out
    text = _dxf_text(((0, 'ELLIPSE'), (8, 'E'), (10, 5.0), (20, 0.0), (30, 0.0), (11, 1.0), (21, 0.0), (31, 0.0),
                      (40, 0.5), (41, 0.0), (42, 6.283185), (230, -1.0)),
                     ((0, 'SOLID'), (8, 'T'), (10, 1.0), (20, 1.0), (11, 3.0), (21, 1.0), (12, 2.0), (22, 3.0)),
                     ((0, 'CIRCLE'), (8, 'P'), (67, 1), (10, 0.0), (20, 0.0), (40, 1.0)))
    layout, _ = read_layout(_write(folder / 'review.dxf', text))
    areas = _areas(layout)
    ellipse = next((np.concatenate(layer.loops) for layer in layout.layers if layer.name == 'E'), None)
    add('dxf_ellipse_world', ellipse is not None and np.allclose([ellipse[:, 0].min(), ellipse[:, 0].max()],
                                                                 [4 * _UM, 6 * _UM], atol=1e-9 * _UM)
        and _relative(areas['E'], 0.5 * math.pi * _UM ** 2) <= _SAMPLED,
        None if ellipse is None else {'x': [ellipse[:, 0].min(), ellipse[:, 0].max()], 'area': areas['E']})
    add('dxf_three_corner_solid', _relative(areas.get('T', 0.0), 2.0 * _UM ** 2) <= 1e-12, areas.get('T'))
    add('dxf_paper_space', 'P' not in areas and any('paper-space' in note for note in layout.notes),
        {'layers': list(areas), 'notes': list(layout.notes)})

    # SVG: class fills of a style sheet; percentages refused
    layout, _ = read_layout(_write(folder / 'css.svg', _SVG_CSS))
    add('svg_style_sheet', _relative(_areas(layout).get('css', 0.0), 4e-6) <= 1e-12
        and any('without fill' in note for note in layout.notes), {'areas': _areas(layout),
                                                                    'notes': list(layout.notes)})
    add('svg_percent_refused', _raises(lambda: read_layout(_write(
        folder / 'pct.svg', _SVG_CSS.replace('width="2"', 'width="50%"')))))


_GERBER_ARC_DRAW = """%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.5*%
D10*
G75*
X0Y0D02*
G02*
X10000000Y0I5000000J0D01*
M02*
"""

_GERBER_POLARITY = """%FSLAX46Y46*%
%MOMM*%
%ADD10R,10X10*%
%ADD11R,8X8*%
%ADD12R,6X6*%
%ADD13R,4X4*%
%ADD14R,2X2*%
%ADD15R,10X1*%
%LPD*%
D10*
X5000000Y5000000D03*
%LPC*%
D11*
X5000000Y5000000D03*
%LPD*%
D12*
X5000000Y5000000D03*
%LPC*%
D13*
X5000000Y5000000D03*
%LPD*%
D14*
X5000000Y5000000D03*
%LPC*%
D15*
X5000000Y5000000D03*
%LPD*%
D14*
X5000000Y5000000D03*
M02*
"""


def _scaling_checks(add, folder):
    """Curves of magnified GDS cells, Gerber arc draws and many polarity switches, unsigned GDS layer numbers."""
    from ..io.fab_export import _gds_real8
    from ..io.fab_import import read_layout

    stamp = bytes(24)
    data = (_gds_record('HEADER', struct.pack('>h', 600)) + _gds_record('BGNLIB', stamp)
            + _gds_record('UNITS', _gds_real8(1e-3) + _gds_real8(1e-9))
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'ROUND')
            + _gds_record('PATH') + _gds_record('LAYER', struct.pack('>H', 7))
            + _gds_record('DATATYPE', struct.pack('>H', 0)) + _gds_record('PATHTYPE', struct.pack('>h', 1))
            + _gds_record('WIDTH', struct.pack('>i', 200)) + _xy([(0, 0), (1000, 0)]) + _gds_record('ENDEL')
            + _gds_record('ENDSTR')
            + _gds_record('BGNSTR', stamp) + _gds_record('STRNAME', b'TOP')
            + _gds_record('SREF') + _gds_record('SNAME', b'ROUND') + _gds_record('MAG', _gds_real8(100.0))
            + _xy([(0, 0)]) + _gds_record('ENDEL')
            + _gds_record('BOUNDARY') + _gds_record('LAYER', struct.pack('>H', 40000))
            + _gds_record('DATATYPE', struct.pack('>H', 0)) + _xy([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
            + _gds_record('ENDEL') + _gds_record('ENDSTR') + _gds_record('ENDLIB'))
    (folder / 'magnified.gds').write_bytes(data)
    layout, _ = read_layout(folder / 'magnified.gds')
    areas = _areas(layout)
    expected = 100.0 ** 2 * (200 * 1000 + math.pi * 100 ** 2) * 1e-18   # chord error 1 nm at the 10 um radius
    add('gds_magnified_round_ends', _relative(areas.get('7/0', 0.0), expected) <= 2e-4 and '40000/0' in areas,
        {'area': areas.get('7/0'), 'expected': expected, 'layers': list(areas)})

    layout, _ = read_layout(_write(folder / 'arc_draw.gbr', _GERBER_ARC_DRAW))
    expected = (2.0 * math.pi * 5.0 * 0.25 + math.pi * 0.25 ** 2) * 1e-6   # half annulus + two half discs
    add('gerber_arc_draw', len(layout.layers[0].loops) == 1
        and _relative(_areas(layout)['arc_draw'], expected) <= 1e-3, {'area': _areas(layout), 'expected': expected})
    layout, _ = read_layout(_write(folder / 'polarity.gbr', _GERBER_POLARITY))
    add('gerber_polarity_runs', _relative(_areas(layout)['polarity'], 56e-6) <= 1e-12, _areas(layout))


def _nonzero_checks(add):
    from .polygon_booleans import boolean

    outer = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    same = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
    add('nonzero_same_direction', boolean([[outer, same]], nonzero=[0]).area() == 16.0)
    add('nonzero_opposite_hole', boolean([[outer, same[::-1]]], nonzero=[0]).area() == 12.0)
    add('evenodd_hole', boolean([[outer, same]]).area() == 12.0)


def _check_layout_import(results_by_name):
    import tempfile
    from pathlib import Path

    checks = SubChecks()
    add = checks.add
    _nonzero_checks(add)
    with tempfile.TemporaryDirectory(prefix='open_sol_layout_import_') as folder:
        _round_trip_checks(add, Path(folder))
        _reader_checks(add, Path(folder))
        _model_checks(add, Path(folder))
        _review_checks(add, Path(folder))
        _scaling_checks(add, Path(folder))
    return checks.result()


LAYOUT_IMPORT_SELFTEST_CASES = (
    SelfTestCase(
        name='layout_import',
        label='Fab imports: GDSII / DXF / SVG / Gerber / STL read into model geometry',
        description=(
            'CPU checks of the fab imports. Nonzero booleans (a ring inside a ring: same direction united, opposite '
            'a hole). Round trips (io.fab_export -> io.fab_import) of a ring with a disc in its hole: areas back '
            f'within {_GRID:g} on the GDS / Gerber 1 nm grid and exact for DXF / SVG, one hole each; the model of the '
            'SVG import (a difference and three polygons, one material per layer, the domain a tenth of the layout '
            'wider on each side). STL of a 3D stack: the z-extruded layer sliced exactly (two prisms), a sphere '
            'refused without slices and staircased with them. Hand-written files: GDS (a 3 x 2 array, a reflected, '
            'turned and magnified reference, a type 2 path: exact areas and placement), DXF (a bulge circle, a '
            'rotated block array, a TEXT noted, no unit refused), SVG (nonzero and even-odd subpaths, a scaled rect, '
            'an unfilled circle noted, an arc), Gerber (a region with a cleared flash, a round draw, step and '
            'repeat: 11 mm2), ASCII STL cube (no unit refused, one prism). Models: a 3D stack, layers left out, '
            'adding to a given model (its material extended, a note for shapes outside its domain), unknown layers '
            'refused. Regressions: a ring with an island in its hole (the hole stays with the ring), a 0.05 um STL layer '
            '(its own slice), the contours of one Gerber region united and a modal flash, an arc before G75 refused, a '
            'DXF ellipse with a mirrored OCS, a three-corner SOLID, paper space left out, SVG class fills of a style '
            'sheet, percentages refused. A round-ended GDS path in a cell magnified 100 times (sampled for its magnified '
            'size), GDS layer 40000, a Gerber arc drawn with a round aperture, seven alternating dark / clear runs '
            '(56 mm2). error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_layout_import,
        max_wall_time=300.0),
    *PROCESS_STACK_SELFTEST_CASES,
    *LAYOUT_CELL_SELFTEST_CASES,
    *LAYOUT_LINES_SELFTEST_CASES,
)
