"""Fabrication files read into model.fab_layout Layouts (CPU, stdlib + numpy): GDSII stream (.gds), DXF (.dxf), SVG
(.svg), Gerber RS-274X (.gbr / .ger, one layer per file) and STL (.stl, binary or ASCII, one solid layer per file),
lengths in metres, every plane layer one region of exact boundary loops (outer counter-clockwise, holes clockwise).

Region rules: a GDS layer (layer / datatype) is the union of its boundaries, boxes and paths, cell references
flattened; a DXF layer is the even-odd region of its closed outlines (a polyline inside another is a hole: the
export's convention), blocks inserted; an SVG layer (a top-level group) is the union of its filled shapes, each by its
fill-rule; a Gerber file is its regions, flashes and draws with the polarity applied in order. What a reader cannot
represent (text, open lines, ...) is listed in the notes, never dropped silently; what it cannot read correctly (a flash
of a Gerber aperture macro, ...) raises ValueError. Curves are sampled within the chord tolerance."""
import math
import re
import struct
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..model.fab_layout import Layout, LayoutLayer, arc_segments
from ..model.polygon_booleans import boolean, loops

GDS_SUFFIXES = ('.gds', '.gdsii', '.gds2')
DXF_SUFFIXES = ('.dxf',)
SVG_SUFFIXES = ('.svg',)
GERBER_SUFFIXES = ('.gbr', '.ger')
STL_SUFFIXES = ('.stl',)
IMPORT_SUFFIXES = GDS_SUFFIXES + DXF_SUFFIXES + SVG_SUFFIXES + GERBER_SUFFIXES + STL_SUFFIXES
UNITLESS_SUFFIXES = DXF_SUFFIXES + SVG_SUFFIXES + STL_SUFFIXES   # unit= applies (GDS / Gerber carry theirs)
UNIT_HINT = 'give unit'   # the advice of messages that need the unit= option (a GUI puts its own words in its place)
CELL_HINT = 'give cell'   # ... the cell= option
_CSS_PIXEL = 0.0254 / 96.0     # [m]
_MAX_CURVE_SEGMENTS = 4096
_GERBER_TOLERANCE = 1e-6   # [m] default chord error of Gerber arcs and round apertures
_FULL_TURN = 1e-6          # [rad] a DXF ellipse whose parameters span 2 pi within this is closed


def import_format(path) -> str:
    """'gds' | 'dxf' | 'svg' | 'gerber' | 'stl' by the suffix of path; ValueError for another suffix."""
    suffix = Path(path).suffix.lower()
    for kind, suffixes in (('gds', GDS_SUFFIXES), ('dxf', DXF_SUFFIXES), ('svg', SVG_SUFFIXES),
                           ('gerber', GERBER_SUFFIXES), ('stl', STL_SUFFIXES)):
        if suffix in suffixes:
            return kind
    raise ValueError(f"cannot import {Path(path).name}: use a file ending in {', '.join(IMPORT_SUFFIXES)}")


def read_layout(paths, unit=None, cell=None, tolerance=None) -> tuple:
    """(Layout, sources {layer: file}) of the files at paths (one path or a list): plane layers (loops) and solid
    layers (triangles; Layout.solid only when every layer is one); layers of the same name in several files are
    merged. unit [m] = one file unit of DXF / SVG / STL files (overrides the file's own unit; required when the file
    names none); cell = the GDS top cell (default: the one cell no other references that draws shapes, KLayout's
    $$$CONTEXT_INFO$$$ skipped); tolerance [m] = chord error of
    sampled curves (default: the GDS database unit, 1 um for Gerber, 1e-3 file units for DXF / SVG). ValueError for a
    file a reader cannot read correctly."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not paths:
        raise ValueError('give at least one file to import')
    if tolerance is not None and not tolerance > 0.0:
        raise ValueError(f'tolerance must be > 0 m, got {tolerance!r}')
    kinds = [import_format(path) for path in paths]
    if unit is not None:
        if not unit > 0.0:
            raise ValueError(f'unit must be > 0 m, got {unit!r}')
        if not any(kind in ('dxf', 'svg', 'stl') for kind in kinds):
            raise ValueError('unit sets the length unit of DXF, SVG and STL files; GDS and Gerber files carry their own')
    if cell is not None and 'gds' not in kinds:
        raise ValueError('cell picks the top cell of a GDS file: no GDS file is imported')
    readers = {'gds': lambda path, notes: _read_gds(path, cell, tolerance, notes),
               'dxf': lambda path, notes: _read_dxf(path, unit, tolerance, notes),
               'svg': lambda path, notes: _read_svg(path, unit, tolerance, notes),
               'gerber': lambda path, notes: _read_gerber(path, tolerance, notes),
               'stl': lambda path, notes: _read_stl(path, unit, notes)}
    planes, solids, sources, notes = {}, {}, {}, []
    for path, kind in zip(paths, kinds):
        file_notes = []
        for name, content in readers[kind](Path(path), file_notes):
            if isinstance(content, np.ndarray):
                if name in planes:
                    raise ValueError(f"layer '{name}' is a solid in {Path(path).name} and a plane elsewhere")
                solids.setdefault(name, []).append(content)
            else:
                if name in solids:
                    raise ValueError(f"layer '{name}' is a plane in {Path(path).name} and a solid elsewhere")
                planes.setdefault(name, []).append(content)
            sources.setdefault(name, []).append(str(path))
        notes += [f'{Path(path).name}: {note}' for note in dict.fromkeys(file_notes)]
    layers = []
    for name in sources:
        if name in solids:
            layers.append(LayoutLayer(name, triangles=np.concatenate(solids[name])))
            continue
        parts = [rings for rings in planes[name] if rings]
        if len(parts) > 1:   # the same layer in several files: their union
            parts = [loops(boolean([list(rings) for rings in parts]))]
        if not parts or not parts[0]:
            notes.append(f"layer '{name}' is empty: not imported")
            continue
        layers.append(LayoutLayer(name, loops=tuple(parts[0])))
    if not layers:
        raise ValueError('nothing to import: ' + ('; '.join(notes) if notes else 'the files hold no shapes'))
    solid = all(layer.triangles is not None for layer in layers)
    return (Layout(tuple(layers), tuple(notes), solid=solid),
            {layer.name: ', '.join(dict.fromkeys(sources[layer.name])) for layer in layers})


# ---- shared geometry ----
def _region(operands, nonzero=()) -> list:
    """Boundary loops of the union of operands (lists of rings, even-odd unless indexed in nonzero)."""
    operands = [[ring for ring in rings if len(ring) >= 3] for rings in operands]
    keep = [index for index, rings in enumerate(operands) if rings]
    if not keep:
        return []
    position = {index: kept for kept, index in enumerate(keep)}
    return loops(boolean([operands[index] for index in keep],
                         nonzero=[position[index] for index in nonzero if index in position]))


def _circle_ring(cx, cy, radius, tolerance) -> np.ndarray:
    count = arc_segments(radius, tolerance)
    angles = (2.0 * math.pi / count) * np.arange(count)
    return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])


def _arc_points(cx, cy, radius_start, radius_end, angle_start, sweep, tolerance) -> np.ndarray:
    """Points of an arc about (cx, cy) from angle_start through sweep [rad] (end point included, start excluded),
    the radius running linearly from radius_start to radius_end."""
    radius = max(radius_start, radius_end)
    count = max(1, math.ceil(abs(sweep) / (2.0 * math.pi) * arc_segments(radius, tolerance)))
    fraction = np.arange(1, count + 1) / count
    angles = angle_start + sweep * fraction
    radii = radius_start + (radius_end - radius_start) * fraction
    return np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)])


def _transformed(ring, matrix) -> np.ndarray:
    """ring (n, 2) through the affine 2 x 3 matrix."""
    return ring @ matrix[:, :2].T + matrix[:, 2]


def _rotation(degrees) -> tuple:
    """(cos, sin) of an angle in degrees, exact at multiples of 90."""
    quarter = degrees / 90.0
    if quarter == round(quarter):
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(round(quarter)) % 4]
    radians = math.radians(degrees)
    return math.cos(radians), math.sin(radians)


def _clean_ring(points) -> np.ndarray:
    """points without consecutive repeats and the closing repeat of the first point."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) > 1:
        points = points[np.r_[True, np.any(points[1:] != points[:-1], axis=1)]]
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    return points


# ---- GDSII ----
_GDS_TYPES = {0x00: 'HEADER', 0x01: 'BGNLIB', 0x02: 'LIBNAME', 0x03: 'UNITS', 0x04: 'ENDLIB', 0x05: 'BGNSTR',
              0x06: 'STRNAME', 0x07: 'ENDSTR', 0x08: 'BOUNDARY', 0x09: 'PATH', 0x0A: 'SREF', 0x0B: 'AREF',
              0x0C: 'TEXT', 0x0D: 'LAYER', 0x0E: 'DATATYPE', 0x0F: 'WIDTH', 0x10: 'XY', 0x11: 'ENDEL', 0x12: 'SNAME',
              0x13: 'COLROW', 0x15: 'NODE', 0x16: 'TEXTTYPE', 0x1A: 'STRANS', 0x1B: 'MAG', 0x1C: 'ANGLE',
              0x21: 'PATHTYPE', 0x2A: 'NODETYPE', 0x2D: 'BOX', 0x2E: 'BOXTYPE', 0x30: 'BGNEXTN', 0x31: 'ENDEXTN'}
_GDS_ELEMENTS = ('BOUNDARY', 'PATH', 'SREF', 'AREF', 'TEXT', 'NODE', 'BOX')
GDS_META_CELLS = ('$$$CONTEXT_INFO$$$',)   # KLayout's PCell / library bookkeeping cell: skipped silently as a top


def _gds_real8(payload) -> float:
    sign = -1.0 if payload[0] & 0x80 else 1.0
    return sign * int.from_bytes(payload[1:8], 'big') / 2.0 ** 56 * 16.0 ** ((payload[0] & 0x7F) - 64)


def _gds_structures(data) -> tuple:
    """(database unit [m], {cell: [element dicts]}, cell names in file order) of a GDSII stream."""
    structures, order, cell, element, database_unit = {}, [], None, None, None
    offset = 0
    while offset + 4 <= len(data):
        length, kind = struct.unpack_from('>HH', data, offset)
        if length == 0 and not any(data[offset:]):
            break   # zero padding after ENDLIB
        if length < 4 or offset + length > len(data):
            raise ValueError(f'not a GDSII stream: broken record at byte {offset}')
        payload = data[offset + 4:offset + length]
        offset += length
        name = _GDS_TYPES.get(kind >> 8)
        if name == 'ENDLIB':
            break
        if name == 'UNITS':
            database_unit = _gds_real8(payload[8:16])
        elif name == 'BGNSTR':
            cell = []
        elif name == 'STRNAME':
            title = payload.rstrip(b'\0').decode('ascii', 'replace')
            if title in structures:
                raise ValueError(f"GDS cell '{title}' is defined twice")
            structures[title] = cell
            order.append(title)
        elif name == 'ENDSTR':
            cell = None
        elif name in _GDS_ELEMENTS:
            if cell is None:
                raise ValueError(f'not a GDSII stream: {name} outside a cell')
            element = {'kind': name}
        elif name == 'ENDEL':
            if element is not None:
                cell.append(element)
            element = None
        elif element is not None:
            if name in ('LAYER', 'DATATYPE', 'BOXTYPE', 'TEXTTYPE', 'NODETYPE', 'PATHTYPE'):
                element['datatype' if name.endswith('TYPE') and name != 'PATHTYPE' else name.lower()] = \
                    struct.unpack('>H', payload[:2])[0]   # unsigned: layer numbers up to 65535
            elif name in ('WIDTH', 'BGNEXTN', 'ENDEXTN'):
                element[name.lower()] = struct.unpack('>i', payload[:4])[0]
            elif name == 'XY':
                element['xy'] = np.frombuffer(payload, dtype='>i4').reshape(-1, 2).astype(np.float64)
            elif name == 'SNAME':
                element['sname'] = payload.rstrip(b'\0').decode('ascii', 'replace')
            elif name == 'STRANS':
                element['strans'] = struct.unpack('>H', payload[:2])[0]
            elif name in ('MAG', 'ANGLE'):
                element[name.lower()] = _gds_real8(payload[:8])
            elif name == 'COLROW':
                element['colrow'] = struct.unpack('>hh', payload[:4])
    if database_unit is None:
        raise ValueError('not a GDSII stream: no UNITS record')
    return database_unit, structures, order


def _read_gds(path, cell, tolerance, notes) -> list:
    database_unit, structures, order = _gds_structures(path.read_bytes())
    if not structures:
        raise ValueError('the GDS file holds no cells')
    referenced = {element['sname'] for elements in structures.values() for element in elements
                  if element['kind'] in ('SREF', 'AREF')}
    if cell is None:
        tops = [name for name in order if name not in referenced]
        drawing = {}
        layout_tops = [name for name in tops
                       if name not in GDS_META_CELLS and _gds_draws_shapes(name, structures, drawing, set())]
        if len(layout_tops) != 1:
            raise ValueError(f"the GDS file has {len(tops)} top cells ({', '.join(tops) or 'a reference cycle'}): "
                             f'{CELL_HINT}')
        cell = layout_tops[0]
        empty_tops = [name for name in tops if name != cell and name not in GDS_META_CELLS]   # metadata: silent
        if empty_tops:
            notes.append(f"GDS top cell '{cell}' imported; skipped the top cells that draw no shapes: "
                         f"{', '.join(empty_tops)}")
    elif cell not in structures:
        raise ValueError(f"no GDS cell '{cell}'; cells: {', '.join(order)}")
    tolerance = database_unit if tolerance is None else tolerance
    tolerances = {name: tolerance / database_unit / largest if largest > 0.0 else tolerance / database_unit
                  for name, largest in _gds_magnifications(cell, structures).items()}
    shapes = _gds_cell(cell, structures, {}, set(), tolerances, notes)
    result = []
    for (layer, datatype), rings in sorted(shapes.items()):
        region = _region([[ring] for ring in rings])
        result.append((f'{layer}/{datatype}', [ring * database_unit for ring in region]))
    return result


def _gds_draws_shapes(name, structures, memo, active) -> bool:
    """True when the cell, or a cell it places, holds a BOUNDARY / PATH / BOX (memo: {cell: answer}; cycles and
    missing cells count as drawing nothing here: _gds_cell refuses them when imported)."""
    if name in memo:
        return memo[name]
    if name in active or name not in structures:
        return False
    active.add(name)
    answer = any(element['kind'] in ('BOUNDARY', 'PATH', 'BOX')
                 or (element['kind'] in ('SREF', 'AREF')
                     and _gds_draws_shapes(element['sname'], structures, memo, active))
                 for element in structures[name])
    active.discard(name)
    memo[name] = answer
    return answer


def _gds_magnifications(top, structures) -> dict:
    """{cell: the largest magnification it is drawn at, references multiplied down from top} of the cells top places
    (a cell's curves are sampled once, finely enough for its largest copy). Missing cells and cycles are left to
    _gds_cell, which refuses them."""
    order, seen = [], set()

    def visit(name, active):
        if name in seen or name in active or name not in structures:
            return
        active.add(name)
        for element in structures[name]:
            if element['kind'] in ('SREF', 'AREF'):
                visit(element['sname'], active)
        active.discard(name)
        seen.add(name)
        order.append(name)

    visit(top, set())
    largest = {top: 1.0}
    for name in reversed(order):   # every cell before the cells it places
        for element in structures[name]:
            if element['kind'] in ('SREF', 'AREF') and element['sname'] in seen:
                child = element['sname']
                largest[child] = max(largest.get(child, 0.0), largest[name] * abs(element.get('mag', 1.0)))
    return largest


def _gds_cell(name, structures, memo, active, tolerances, notes) -> dict:
    """{(layer, datatype): [rings in database units]} of a cell with its references flattened; tolerances {cell:
    chord error in its own database units}."""
    if name in memo:
        return memo[name]
    if name not in structures:
        raise ValueError(f"the GDS file references a missing cell '{name}'")
    if name in active:
        raise ValueError(f"GDS cell '{name}' references itself")
    active.add(name)
    shapes = {}
    for element in structures[name]:
        kind = element['kind']
        key = (element.get('layer', 0), element.get('datatype', 0))
        if kind in ('BOUNDARY', 'BOX'):
            ring = _clean_ring(element['xy'])
            if len(ring) >= 3:
                shapes.setdefault(key, []).append(ring)
        elif kind == 'PATH':
            shapes.setdefault(key, []).extend(_gds_path(element, tolerances[name], notes))
        elif kind in ('SREF', 'AREF'):
            child = _gds_cell(element['sname'], structures, memo, active, tolerances, notes)
            for matrix in _gds_placements(element):
                for child_key, rings in child.items():
                    shapes.setdefault(child_key, []).extend(_transformed(ring, matrix) for ring in rings)
        else:
            notes.append(f'{kind} elements (no area) are not imported')
    active.discard(name)
    memo[name] = shapes
    return shapes


def _gds_placements(element) -> list:
    """Affine 2 x 3 matrices of an SREF (one) or AREF (columns x rows) placement."""
    flags = element.get('strans', 0)
    if flags & 0x0006:
        raise ValueError(f"a reference to '{element['sname']}' uses absolute magnification / angle: not supported")
    cos, sin = _rotation(element.get('angle', 0.0))
    magnification = element.get('mag', 1.0)
    reflect = -1.0 if flags & 0x8000 else 1.0   # about the x axis, before the rotation
    linear = magnification * np.array([[cos, -sin * reflect], [sin, cos * reflect]])
    xy = element['xy']
    if element['kind'] == 'SREF':
        origins = xy[:1]
    else:
        columns, rows = element.get('colrow', (1, 1))
        if columns < 1 or rows < 1 or len(xy) < 3:
            raise ValueError(f"an array reference to '{element['sname']}' has no valid COLROW / XY")
        column_step, row_step = (xy[1] - xy[0]) / columns, (xy[2] - xy[0]) / rows
        column, row = np.meshgrid(np.arange(columns), np.arange(rows), indexing='ij')
        origins = xy[0] + column.reshape(-1, 1) * column_step + row.reshape(-1, 1) * row_step
    return [np.column_stack([linear, origin]) for origin in origins]


def _gds_path(element, tolerance, notes) -> list:
    """Rings (database units) covering a GDS path: one quad per segment, miter (bevel past 138 degrees) joins, the
    end extensions of its path type (0 flush, 1 round, 2 half width, 4 BGNEXTN / ENDEXTN)."""
    points = element['xy']
    points = points[np.r_[True, np.any(points[1:] != points[:-1], axis=1)]] if len(points) > 1 else points
    half = 0.5 * abs(element.get('width', 0))
    if half == 0.0 or len(points) < 2:
        notes.append('paths of zero width or a single point (no area) are not imported')
        return []
    if element.get('width', 0) < 0:
        notes.append('absolute path widths are taken as plain widths')
    path_type = element.get('pathtype', 0)
    extensions = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (half, half),
                  4: (float(element.get('bgnextn', 0)), float(element.get('endextn', 0)))}
    if path_type not in extensions:
        raise ValueError(f'GDS path type {path_type} is not supported (0, 1, 2 and 4 are)')
    points = np.asarray(points, dtype=np.float64).copy()
    directions = np.diff(points, axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    begin, end = extensions[path_type]
    points[0] -= begin * directions[0]
    points[-1] += end * directions[-1]
    normals = half * np.column_stack([-directions[:, 1], directions[:, 0]])
    rings = [np.array([a - normal, b - normal, b + normal, a + normal])
             for a, b, normal in zip(points[:-1], points[1:], normals)]
    for vertex, d1, d2, n1, n2 in zip(points[1:-1], directions[:-1], directions[1:], normals[:-1], normals[1:]):
        turn = d1[0] * d2[1] - d1[1] * d2[0]
        if turn == 0.0:
            continue
        side = -1.0 if turn > 0.0 else 1.0   # the outer side: right of a left turn
        corner_in, corner_out = vertex + side * n1, vertex + side * n2
        cosine = float(d1 @ d2)
        if 1.0 + cosine > 0.25:
            rings.append(np.array([vertex, corner_in, vertex + side * (n1 + n2) / (1.0 + cosine), corner_out]))
        else:
            rings.append(np.array([vertex, corner_in, corner_out]))
    if path_type == 1:
        rings += [_circle_ring(x, y, half, tolerance) for x, y in (points[0], points[-1])]
    return rings


# ---- DXF ----
_DXF_UNITS = {1: 0.0254, 2: 0.3048, 3: 1609.344, 4: 1e-3, 5: 1e-2, 6: 1.0, 7: 1e3, 8: 2.54e-8, 9: 2.54e-5,
              10: 0.9144, 11: 1e-10, 12: 1e-9, 13: 1e-6, 14: 0.1, 15: 10.0, 16: 100.0}


def _dxf_pairs(path) -> list:
    data = path.read_bytes()
    if data.startswith(b'AutoCAD Binary DXF'):
        raise ValueError('binary DXF is not supported: save the drawing as ASCII DXF')
    lines = data.decode('utf-8', 'replace').splitlines()
    pairs = []
    for index in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[index].strip())
        except ValueError:
            raise ValueError(f'not a DXF file: line {index + 1} is no group code') from None
        pairs.append((code, lines[index + 1].strip()))
    return pairs


def _dxf_entities(pairs, start) -> tuple:
    """([(type, [(code, value)])], index after ENDSEC / ENDBLK) of the entities from pairs[start] on; a POLYLINE
    carries its VERTEX entities as ('VERTEX', pairs) items of its own list under the key code -1."""
    entities, index = [], start
    while index < len(pairs):
        code, value = pairs[index]
        if code != 0:
            index += 1
            continue
        if value in ('ENDSEC', 'ENDBLK', 'EOF'):
            return entities, index
        entity, index = [], index + 1
        while index < len(pairs) and pairs[index][0] != 0:
            entity.append(pairs[index])
            index += 1
        if value == 'SEQEND' and entities and entities[-1][0] in ('POLYLINE', 'INSERT'):
            continue
        if value in ('VERTEX', 'ATTRIB') and entities and entities[-1][0] in ('POLYLINE', 'INSERT'):
            entities[-1][1].append((-1, (value, entity)))
            continue
        entities.append((value, entity))
    return entities, index


def _dxf_value(entity, code, default=None, kind=float):
    for item_code, value in entity:
        if item_code == code:
            return kind(value)
    return default


def _read_dxf(path, unit, tolerance, notes) -> list:
    pairs = _dxf_pairs(path)
    file_unit, entities, blocks, index = None, [], {}, 0
    while index < len(pairs):
        code, value = pairs[index]
        if (code, value) == (9, '$INSUNITS') and index + 1 < len(pairs):
            file_unit = _DXF_UNITS.get(int(pairs[index + 1][1]))
        if code == 2 and value == 'ENTITIES' and index and pairs[index - 1] == (0, 'SECTION'):
            entities, index = _dxf_entities(pairs, index + 1)
        elif code == 0 and value == 'BLOCK':
            header, index = [], index + 1
            while index < len(pairs) and pairs[index][0] != 0:
                header.append(pairs[index])
                index += 1
            items, index = _dxf_entities(pairs, index)
            blocks[_dxf_value(header, 2, '', str)] = (np.array([_dxf_value(header, 10, 0.0),
                                                                _dxf_value(header, 20, 0.0)]), items)
        index += 1
    scale = unit if unit is not None else file_unit
    if scale is None:
        raise ValueError(f'the DXF file names no length unit ($INSUNITS): {UNIT_HINT}')
    tolerance = 1e-3 * scale if tolerance is None else tolerance
    rings = {}
    _dxf_rings(entities, blocks, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), None, tolerance / scale, rings,
               notes, set())
    return [(layer, [ring * scale for ring in _region([layer_rings])]) for layer, layer_rings in rings.items()]


def _dxf_rings(entities, blocks, matrix, block_layer, tolerance, rings, notes, active):
    """Add the closed outlines of entities (drawing units, through matrix) to rings {layer: [rings]}; entities on
    layer '0' inside a block take the inserting entity's layer."""
    for kind, entity in entities:
        if _dxf_value(entity, 67, 0, int) == 1:
            notes.append('paper-space entities (title blocks, frames) are not imported')
            continue
        layer = _dxf_value(entity, 8, '0', str)
        if block_layer is not None and layer == '0':
            layer = block_layer
        extrusion = _dxf_value(entity, 230, 1.0)
        if abs(_dxf_value(entity, 210, 0.0)) > 1e-12 or abs(_dxf_value(entity, 220, 0.0)) > 1e-12:
            notes.append(f'{kind} entities not in the x-y plane are not imported')
            continue
        mirror = np.diag([-1.0, 1.0]) if extrusion < 0.0 else np.eye(2)   # OCS of extrusion (0, 0, -1)
        ring = None
        if kind == 'LWPOLYLINE':
            vertices, bulges = [], []
            for code, value in entity:
                if code == 10:
                    vertices.append([float(value), 0.0])
                    bulges.append(0.0)
                elif code == 20 and vertices:
                    vertices[-1][1] = float(value)
                elif code == 42 and vertices:
                    bulges[-1] = float(value)
            if any(code in (40, 41, 43) and float(value) != 0.0 for code, value in entity):
                notes.append('polyline widths are not imported: a closed polyline is imported as the area inside '
                             'its centre line')
            ring = _dxf_outline(vertices, bulges, _dxf_value(entity, 70, 0, int) & 1, tolerance, notes, kind)
        elif kind == 'POLYLINE':
            flags = _dxf_value(entity, 70, 0, int)
            if flags & (8 | 16 | 64):
                notes.append('3D polylines and polygon meshes are not imported')
                continue
            vertices, bulges = [], []
            for code, value in entity:
                if code == -1 and value[0] == 'VERTEX':
                    if _dxf_value(value[1], 70, 0, int) & 16:
                        continue   # spline frame control point
                    vertices.append([_dxf_value(value[1], 10, 0.0), _dxf_value(value[1], 20, 0.0)])
                    bulges.append(_dxf_value(value[1], 42, 0.0))
                    if _dxf_value(value[1], 40, 0.0) != 0.0 or _dxf_value(value[1], 41, 0.0) != 0.0:
                        notes.append('polyline widths are not imported: a closed polyline is imported as the area '
                                     'inside its centre line')
            if _dxf_value(entity, 40, 0.0) != 0.0 or _dxf_value(entity, 41, 0.0) != 0.0:
                notes.append('polyline widths are not imported: a closed polyline is imported as the area inside '
                             'its centre line')
            ring = _dxf_outline(vertices, bulges, flags & 1, tolerance, notes, kind)
        elif kind == 'CIRCLE':
            ring = _circle_ring(_dxf_value(entity, 10, 0.0), _dxf_value(entity, 20, 0.0), _dxf_value(entity, 40, 0.0),
                                tolerance)
        elif kind == 'ELLIPSE':
            start, stop = _dxf_value(entity, 41, 0.0), _dxf_value(entity, 42, 2.0 * math.pi)
            if abs(stop - start - 2.0 * math.pi) > _FULL_TURN:
                notes.append('elliptical arcs (open) are not imported')
                continue
            mirror = np.eye(2)   # an ellipse's centre and major axis are in world coordinates, not the OCS
            centre = np.array([_dxf_value(entity, 10, 0.0), _dxf_value(entity, 20, 0.0)])
            major = np.array([_dxf_value(entity, 11, 1.0), _dxf_value(entity, 21, 0.0)])
            minor = _dxf_value(entity, 40, 1.0) * np.array([-major[1], major[0]])
            count = arc_segments(float(np.linalg.norm(major)), tolerance)
            angles = (2.0 * math.pi / count) * np.arange(count)[:, None]
            ring = centre + np.cos(angles) * major + np.sin(angles) * minor
        elif kind in ('SOLID', 'TRACE'):
            corners = [[_dxf_value(entity, 10 + k, 0.0), _dxf_value(entity, 20 + k, 0.0)] for k in (0, 1, 2)]
            corners.insert(2, [_dxf_value(entity, 13, corners[2][0]), _dxf_value(entity, 23, corners[2][1])])
            # (a missing fourth corner is the third: a triangle)
            ring = _clean_ring(corners)
        elif kind == 'INSERT':
            name = _dxf_value(entity, 2, '', str)
            if name not in blocks:
                raise ValueError(f"the DXF file inserts a missing block '{name}'")
            if name in active:
                raise ValueError(f"DXF block '{name}' inserts itself")
            base, items = blocks[name]
            cos, sin = _rotation(_dxf_value(entity, 50, 0.0))
            scale = np.diag([_dxf_value(entity, 41, 1.0), _dxf_value(entity, 42, 1.0)])
            rotation = np.array([[cos, -sin], [sin, cos]])
            insertion = np.array([_dxf_value(entity, 10, 0.0), _dxf_value(entity, 20, 0.0)])
            columns, rows = _dxf_value(entity, 70, 1, int), _dxf_value(entity, 71, 1, int)
            spacing = np.array([_dxf_value(entity, 44, 0.0), _dxf_value(entity, 45, 0.0)])
            largest = max(abs(scale[0, 0]), abs(scale[1, 1]))
            inner_tolerance = tolerance / largest if largest > 0.0 else tolerance   # chord error in block units
            active.add(name)
            for column in range(max(columns, 1)):
                for row in range(max(rows, 1)):
                    linear = mirror @ rotation @ scale
                    offset = mirror @ (insertion + rotation @ (spacing * (column, row))) - linear @ base
                    inner = np.column_stack([linear, offset])
                    combined = np.column_stack([matrix[:, :2] @ inner[:, :2], matrix[:, :2] @ inner[:, 2]
                                                + matrix[:, 2]])
                    _dxf_rings(items, blocks, combined, layer, inner_tolerance, rings, notes, active)
            active.discard(name)
            continue
        else:
            notes.append(f'{kind} entities are not imported (only closed outlines: closed polylines, circles, '
                         'ellipses, solids)')
            continue
        if ring is None or len(ring) < 3:
            continue
        ring = np.asarray(ring, dtype=np.float64) @ mirror.T
        rings.setdefault(layer, []).append(_transformed(ring, matrix))


def _dxf_outline(vertices, bulges, closed, tolerance, notes, kind):
    """The ring of a polyline's vertices with its bulge arcs sampled; None (noted) for an open one."""
    points = np.array(vertices, dtype=np.float64).reshape(-1, 2)
    if not closed and not (len(points) > 2 and np.array_equal(points[0], points[-1])):
        notes.append(f'open {kind} entities (no area) are not imported')
        return None
    if not closed:
        points, bulges = points[:-1], bulges[:-1]
    ring = []
    for index, (point, bulge) in enumerate(zip(points, bulges)):
        ring.append(point)
        if bulge != 0.0:
            following = points[(index + 1) % len(points)]
            ring.extend(_bulge_points(point, following, bulge, tolerance)[:-1])
    return _clean_ring(ring)


def _bulge_points(start, end, bulge, tolerance) -> np.ndarray:
    """Arc from start to end of a DXF bulge (tan of a quarter of the included angle, > 0 counter-clockwise), end
    included."""
    chord = end - start
    length = float(np.hypot(*chord))
    if length == 0.0:
        return end[None, :]
    sweep = 4.0 * math.atan(bulge)
    offset = 0.5 * length * (1.0 - bulge * bulge) / (2.0 * bulge)   # chord midpoint -> centre, along the left normal
    centre = 0.5 * (start + end) + offset * np.array([-chord[1], chord[0]]) / length
    radius = float(np.hypot(*(start - centre)))
    angle = math.atan2(start[1] - centre[1], start[0] - centre[0])
    points = _arc_points(centre[0], centre[1], radius, radius, angle, sweep, tolerance)
    points[-1] = end
    return points


# ---- SVG ----
_SVG_UNITS = {'mm': 1e-3, 'cm': 1e-2, 'in': 0.0254, 'pt': 0.0254 / 72.0, 'pc': 0.0254 / 6.0, 'px': _CSS_PIXEL,
              'q': 2.5e-4, 'um': 1e-6, 'm': 1.0}
_SVG_SKIPPED = ('defs', 'clipPath', 'mask', 'symbol', 'marker', 'pattern', 'style', 'metadata', 'title', 'desc',
                'linearGradient', 'radialGradient', 'filter', 'script')
_SVG_STYLE_KEYS = ('fill', 'fill-rule', 'display', 'visibility', 'stroke', 'stroke-width')
_INKSCAPE_LABEL = '{http://www.inkscape.org/namespaces/inkscape}label'
_NUMBER = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'


def _svg_length(text):
    """(value, unit or '') of an SVG length; None for a percentage or nothing."""
    match = re.fullmatch(rf'\s*({_NUMBER})\s*([a-zA-Z]*)\s*', text or '')
    return None if match is None else (float(match.group(1)), match.group(2).lower())


def _svg_tag(element) -> str:
    return element.tag.rsplit('}', 1)[-1] if isinstance(element.tag, str) else ''


def _svg_scale(root, unit, notes) -> float:
    """Metres per SVG user unit."""
    if unit is not None:
        return float(unit)
    view_box = [float(value) for value in re.findall(_NUMBER, root.get('viewBox', ''))]
    width = _svg_length(root.get('width'))
    if width is None or width[1] not in _SVG_UNITS and width[1] != '':
        notes.append(f'the drawing has no physical width: 1 user unit is taken as 1 CSS px (0.2646 mm); {UNIT_HINT} '
                     'to set it')
        return _CSS_PIXEL
    width_m = width[0] * _SVG_UNITS.get(width[1] or 'px')
    if len(view_box) != 4 or not view_box[2] > 0.0:
        return _CSS_PIXEL
    scale = width_m / view_box[2]
    height = _svg_length(root.get('height'))
    if height is not None and (height[1] in _SVG_UNITS or height[1] == '') and view_box[3] > 0.0:
        height_scale = height[0] * _SVG_UNITS.get(height[1] or 'px') / view_box[3]
        if not math.isclose(height_scale, scale, rel_tol=1e-6):
            if (root.get('preserveAspectRatio') or '').split()[:1] == ['none']:
                raise ValueError('the SVG drawing is stretched unevenly (preserveAspectRatio="none" with width '
                                 f'/ height not in the viewBox proportions): {UNIT_HINT}')
            notes.append('the drawing\'s width / height do not match its viewBox proportions: the smaller scale '
                         'is used (shapes keep their proportions; their position is not centred)')
            scale = min(scale, height_scale)
    return scale


def _svg_declarations(text) -> dict:
    """{key: value} of the style keys a CSS declaration list sets ('inherit' left out)."""
    found = {}
    for item in text.split(';'):
        if ':' in item:
            key, value = (part.strip() for part in item.split(':', 1))
            value = re.sub(r'\s*!important$', '', value)
            if key in _SVG_STYLE_KEYS and value != 'inherit':
                found[key] = value
    return found


def _svg_sheet(root, notes) -> list:
    """The rules of the drawing's <style> sheets that set a style key: [(specificity, order, tag or None, classes,
    id or None, {key: value})], ascending in precedence. Simple selectors only (tag, .class, #id, compounds of them,
    *); any other selector that sets a style key raises ValueError."""
    rules = []
    for element in root.iter():
        if _svg_tag(element) != 'style':
            continue
        text = re.sub(r'/\*.*?\*/', '', ''.join(element.itertext()), flags=re.S)
        text = re.sub(r'@[^{};]*;', '', text)
        while True:   # @media / @font-face / ... blocks (one level of nested rules)
            match = re.search(r'@[^{}]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}', text)
            if match is None:
                break
            if any(_svg_declarations(body) for body in re.findall(r'\{([^{}]*)\}', match.group(0))):
                notes.append('style sheet @-rules (@media, ...) are not applied')
            text = text[:match.start()] + text[match.end():]
        for selectors, body in re.findall(r'([^{}]+)\{([^{}]*)\}', text):
            declarations = _svg_declarations(body)
            if not declarations:
                continue
            for selector in (part.strip() for part in selectors.split(',')):
                match = re.fullmatch(r'([A-Za-z][\w-]*|\*)?((?:[.#][\w-]+)*)', selector)
                if match is None or not selector:
                    raise ValueError(f'SVG style rule {selector!r} sets {", ".join(declarations)}: only simple '
                                     'selectors (element, .class, #id, *) are supported')
                parts = re.findall(r'([.#])([\w-]+)', match.group(2))
                classes = frozenset(name for mark, name in parts if mark == '.')
                ids = [name for mark, name in parts if mark == '#']
                tag = None if match.group(1) in (None, '*') else match.group(1)
                specificity = (len(ids), len(classes), int(tag is not None))
                rules.append((specificity, len(rules), tag, classes, ids[0] if ids else None, declarations))
    return sorted(rules, key=lambda rule: rule[:2])


def _svg_style(element, inherited, sheet) -> dict:
    """The element's style: inherited, its presentation attributes, the style sheet's rules, its style attribute."""
    style = dict(inherited)
    for key in _SVG_STYLE_KEYS:
        if element.get(key) is not None and element.get(key).strip() != 'inherit':
            style[key] = element.get(key).strip()
    if sheet:
        tag, classes, name = _svg_tag(element), set((element.get('class') or '').split()), element.get('id')
        for _, _, rule_tag, rule_classes, rule_id, declarations in sheet:
            if (rule_tag in (None, tag) and rule_classes <= classes and rule_id in (None, name)):
                style.update(declarations)
    style.update(_svg_declarations(element.get('style') or ''))
    return style


def _svg_transform(text) -> np.ndarray:
    """The 2 x 3 matrix of an SVG transform list."""
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for name, arguments in re.findall(r'(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)', text or ''):
        values = [float(value) for value in re.findall(_NUMBER, arguments)]
        if name == 'matrix' and len(values) == 6:
            a, b, c, d, e, f = values
            step = np.array([[a, c, e], [b, d, f]])
        elif name == 'translate':
            step = np.array([[1.0, 0.0, values[0]], [0.0, 1.0, values[1] if len(values) > 1 else 0.0]])
        elif name == 'scale':
            sy = values[1] if len(values) > 1 else values[0]
            step = np.array([[values[0], 0.0, 0.0], [0.0, sy, 0.0]])
        elif name == 'rotate':
            cos, sin = _rotation(values[0])
            cx, cy = (values[1], values[2]) if len(values) == 3 else (0.0, 0.0)
            step = np.array([[cos, -sin, cx - cos * cx + sin * cy], [sin, cos, cy - sin * cx - cos * cy]])
        elif name == 'skewX':
            step = np.array([[1.0, math.tan(math.radians(values[0])), 0.0], [0.0, 1.0, 0.0]])
        elif name == 'skewY':
            step = np.array([[1.0, 0.0, 0.0], [math.tan(math.radians(values[0])), 1.0, 0.0]])
        else:
            raise ValueError(f'SVG transform {name}({arguments}) has the wrong number of values')
        matrix = _compose(matrix, step)
    return matrix




def _compose(outer, inner) -> np.ndarray:
    """The 2 x 3 matrix of inner followed by outer."""
    return np.column_stack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]])


def _read_svg(path, unit, tolerance, notes) -> list:
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as exc:
        raise ValueError(f'not an SVG file: {exc}') from None
    if _svg_tag(root) != 'svg':
        raise ValueError('not an SVG file: the root element is no <svg>')
    scale = _svg_scale(root, unit, notes)
    tolerance = 1e-3 * scale if tolerance is None else tolerance
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    sheet = _svg_sheet(root, notes)
    style = _svg_style(root, {'fill': 'black', 'fill-rule': 'nonzero'}, sheet)
    layers = {}   # layer -> [(rings in user units, nonzero)]
    for index, child in enumerate(root):
        if _svg_tag(child) == 'g':
            title = next((item.text.strip() for item in child if _svg_tag(item) == 'title' and item.text), None)
            name = (child.get(_INKSCAPE_LABEL) or title or (child.get('id') or '').removeprefix('layer-')
                    or f'group{index + 1}')
        else:
            name = path.stem
        _svg_shapes(child, identity, style, sheet, tolerance / scale, layers.setdefault(name, []), notes)
    result = []
    for name, shapes in layers.items():
        if shapes:   # SVG y runs down: the model's y is -y
            rings = [[np.column_stack([ring[:, 0], -ring[:, 1]]) * scale for ring in shape] for shape, _ in shapes]
            result.append((name, _region(rings, [index for index, (_, nonzero) in enumerate(shapes) if nonzero])))
    return result


def _svg_shapes(element, matrix, style, sheet, tolerance, shapes, notes):
    """Append (rings in root user units, nonzero) of the filled shapes of element and its children to shapes."""
    tag = _svg_tag(element)
    if tag in _SVG_SKIPPED or not tag:
        return
    style = _svg_style(element, style, sheet)
    if style.get('display') == 'none' or style.get('visibility') in ('hidden', 'collapse'):
        return
    if element.get('transform'):
        matrix = _compose(matrix, _svg_transform(element.get('transform')))
    if tag in ('g', 'a', 'switch'):
        children = [child for child in element if _svg_tag(child) and _svg_tag(child) not in _SVG_SKIPPED]
        if tag == 'switch' and len(children) > 1:   # its first child is the one a viewer draws
            notes.append('<switch> elements: only their first child is imported')
            children = children[:1]
        for child in children:
            _svg_shapes(child, matrix, style, sheet, tolerance, shapes, notes)
        return
    if tag not in ('rect', 'circle', 'ellipse', 'polygon', 'polyline', 'path'):
        notes.append(f'<{tag}> elements are not imported' + (' (no area)' if tag == 'line' else ''))
        return
    if style.get('fill', 'black').lower() in ('none', 'transparent'):
        notes.append('shapes without fill (outlines only) are not imported')
        return
    if style.get('stroke', 'none').lower() not in ('none', 'transparent') and style.get('stroke-width') not in (
            '0', '0px', '0.0'):
        notes.append('strokes (outlines drawn around filled shapes) are not imported: only the fills')
    determinant = abs(float(np.linalg.det(matrix[:, :2])))
    if determinant == 0.0:
        return
    rings = [_transformed(ring, matrix) for ring in _svg_rings(element, tag, tolerance / math.sqrt(determinant))
             if len(ring) >= 3]
    if rings:
        shapes.append((rings, style.get('fill-rule', 'nonzero') != 'evenodd'))


def _svg_number(element, name, default=0.0) -> float:
    if '%' in (element.get(name) or ''):
        raise ValueError(f'SVG {name}="{element.get(name)}": percentage lengths are not supported')
    value = _svg_length(element.get(name))
    if value is None:
        return default
    if value[1] not in ('', 'px'):
        raise ValueError(f'SVG {name}="{element.get(name)}": lengths inside the drawing must be in user units')
    return value[0]


def _svg_rings(element, tag, tolerance) -> list:
    """Rings (element user units) of one SVG shape element."""
    if tag == 'rect':
        x, y = _svg_number(element, 'x'), _svg_number(element, 'y')
        width, height = _svg_number(element, 'width'), _svg_number(element, 'height')
        if width <= 0.0 or height <= 0.0:
            return []
        rx, ry = _svg_number(element, 'rx', None), _svg_number(element, 'ry', None)
        rx = ry if rx is None else rx
        ry = rx if ry is None else ry
        rx, ry = min(rx or 0.0, 0.5 * width), min(ry or 0.0, 0.5 * height)
        if rx <= 0.0 or ry <= 0.0:
            return [np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])]
        corners = ((x + width - rx, y + ry, -0.5 * math.pi), (x + width - rx, y + height - ry, 0.0),
                   (x + rx, y + height - ry, 0.5 * math.pi), (x + rx, y + ry, math.pi))
        parts = []
        for cx, cy, start in corners:
            arc = _arc_points(0.0, 0.0, 1.0, 1.0, start, 0.5 * math.pi, tolerance / max(rx, ry))
            parts.append(np.vstack([[cx + rx * math.cos(start), cy + ry * math.sin(start)],
                                    np.column_stack([cx + rx * arc[:, 0], cy + ry * arc[:, 1]])]))
        return [_clean_ring(np.vstack(parts))]
    if tag == 'circle':
        radius = _svg_number(element, 'r')
        return [_circle_ring(_svg_number(element, 'cx'), _svg_number(element, 'cy'), radius, tolerance)] \
            if radius > 0.0 else []
    if tag == 'ellipse':
        rx, ry = _svg_number(element, 'rx'), _svg_number(element, 'ry')
        if rx <= 0.0 or ry <= 0.0:
            return []
        count = arc_segments(max(rx, ry), tolerance)
        angles = (2.0 * math.pi / count) * np.arange(count)
        return [np.column_stack([_svg_number(element, 'cx') + rx * np.cos(angles),
                                 _svg_number(element, 'cy') + ry * np.sin(angles)])]
    if tag in ('polygon', 'polyline'):
        values = [float(value) for value in re.findall(_NUMBER, element.get('points', ''))]
        return [_clean_ring(np.array(values[:len(values) // 2 * 2]))]
    return _svg_path_rings(element.get('d', ''), tolerance)


def _svg_path_rings(text, tolerance) -> list:
    """Rings of SVG path data: every subpath closed (as filling does), curves and arcs sampled."""
    number_pattern, length = re.compile(_NUMBER), len(text)
    rings, current = [], []
    state = {'position': 0}
    x = y = start_x = start_y = 0.0
    command, previous, control = None, '', None

    def skip():
        while state['position'] < length and text[state['position']] in ' \t\r\n,':
            state['position'] += 1

    def number():
        skip()
        match = number_pattern.match(text, state['position'])
        if match is None:
            raise ValueError(f"SVG path data: a number expected at {text[state['position']:state['position'] + 20]!r}")
        state['position'] = match.end()
        return float(match.group())

    def flag():
        skip()
        if state['position'] >= length or text[state['position']] not in '01':
            raise ValueError('SVG path data: an arc flag (0 or 1) expected')
        state['position'] += 1
        return text[state['position'] - 1] == '1'

    def finish():
        if len(current) >= 3:
            rings.append(_clean_ring(current))
        current.clear()

    while True:
        skip()
        if state['position'] >= length:
            break
        char = text[state['position']]
        if char.isalpha():
            if char not in 'MmLlHhVvCcSsQqTtAaZz':
                raise ValueError(f'SVG path data: unknown command {char!r}')
            command = char
            state['position'] += 1
        elif command is None or command in 'Zz':
            raise ValueError('SVG path data: numbers without a command')
        relative = command.islower()
        origin = (x, y) if relative else (0.0, 0.0)
        upper = command.upper()
        if upper == 'Z':
            finish()
            x, y = start_x, start_y
            previous, control = 'Z', None
            continue
        if upper == 'M':
            finish()
            x, y = origin[0] + number(), origin[1] + number()
            start_x, start_y = x, y
            current.append((x, y))
            command = 'l' if relative else 'L'   # further pairs are lines
            previous, control = 'M', None
            continue
        if not current:
            current.append((x, y))
        here = np.array([x, y])
        if upper == 'L':
            x, y = origin[0] + number(), origin[1] + number()
            current.append((x, y))
        elif upper == 'H':
            x = origin[0] + number()
            current.append((x, y))
        elif upper == 'V':
            y = origin[1] + number()
            current.append((x, y))
        elif upper in 'CS':
            if upper == 'C':
                first = np.array([origin[0] + number(), origin[1] + number()])
            else:
                first = 2.0 * here - control if previous in ('C', 'S') and control is not None else here
            second = np.array([origin[0] + number(), origin[1] + number()])
            end = np.array([origin[0] + number(), origin[1] + number()])
            current.extend(map(tuple, _cubic(here, first, second, end, tolerance)))
            control = second
            x, y = end
        elif upper in 'QT':
            if upper == 'Q':
                handle = np.array([origin[0] + number(), origin[1] + number()])
            else:
                handle = 2.0 * here - control if previous in ('Q', 'T') and control is not None else here
            end = np.array([origin[0] + number(), origin[1] + number()])
            current.extend(map(tuple, _quadratic(here, handle, end, tolerance)))
            control = handle
            x, y = end
        else:   # A
            rx, ry, rotation = number(), number(), number()
            large, sweep = flag(), flag()
            end = np.array([origin[0] + number(), origin[1] + number()])
            current.extend(map(tuple, _svg_arc(here, rx, ry, rotation, large, sweep, end, tolerance)))
            x, y = end
        previous = upper
    finish()
    return rings


def _cubic(p0, p1, p2, p3, tolerance) -> np.ndarray:
    """Points of a cubic Bezier curve (end included) within tolerance: max |B''| / (8 n^2) <= tolerance."""
    bend = max(float(np.hypot(*(p0 - 2 * p1 + p2))), float(np.hypot(*(p1 - 2 * p2 + p3))))
    count = int(min(max(math.ceil(math.sqrt(0.75 * bend / tolerance)), 1), _MAX_CURVE_SEGMENTS))
    t = (np.arange(1, count + 1) / count)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _quadratic(p0, p1, p2, tolerance) -> np.ndarray:
    bend = float(np.hypot(*(p0 - 2 * p1 + p2)))
    count = int(min(max(math.ceil(math.sqrt(0.25 * bend / tolerance)), 1), _MAX_CURVE_SEGMENTS))
    t = (np.arange(1, count + 1) / count)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def _svg_arc(start, rx, ry, rotation, large, sweep, end, tolerance) -> np.ndarray:
    """Points of an SVG elliptical arc (SVG 1.1 F.6.5 endpoint to centre conversion), end included."""
    if np.array_equal(start, end):
        return np.zeros((0, 2))
    rx, ry = abs(rx), abs(ry)
    if rx == 0.0 or ry == 0.0:
        return end[None, :]
    cos, sin = _rotation(rotation)
    half = 0.5 * (start - end)
    x1, y1 = cos * half[0] + sin * half[1], -sin * half[0] + cos * half[1]
    stretch = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if stretch > 1.0:
        rx, ry = rx * math.sqrt(stretch), ry * math.sqrt(stretch)
    numerator = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    denominator = rx * rx * y1 * y1 + ry * ry * x1 * x1
    factor = math.sqrt(max(numerator, 0.0) / denominator) * (-1.0 if large == sweep else 1.0)
    cx1, cy1 = factor * rx * y1 / ry, -factor * ry * x1 / rx
    middle = 0.5 * (start + end)
    cx, cy = cos * cx1 - sin * cy1 + middle[0], sin * cx1 + cos * cy1 + middle[1]

    def angle(u, v):
        return math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])

    theta = angle((1.0, 0.0), ((x1 - cx1) / rx, (y1 - cy1) / ry))
    delta = angle(((x1 - cx1) / rx, (y1 - cy1) / ry), ((-x1 - cx1) / rx, (-y1 - cy1) / ry))
    if not sweep and delta > 0.0:
        delta -= 2.0 * math.pi
    elif sweep and delta < 0.0:
        delta += 2.0 * math.pi
    count = max(1, math.ceil(abs(delta) / (2.0 * math.pi) * arc_segments(max(rx, ry), tolerance)))
    t = theta + delta * np.arange(1, count + 1) / count
    points = np.column_stack([cx + rx * np.cos(t) * cos - ry * np.sin(t) * sin,
                              cy + rx * np.cos(t) * sin + ry * np.sin(t) * cos])
    points[-1] = end
    return points


# ---- Gerber RS-274X ----
class _Gerber:
    """Reader state of one Gerber file: objects [(polarity 'D' | 'C', operands)] in file order, metres."""

    def __init__(self, tolerance, notes):
        self.tolerance, self.notes = tolerance, notes
        self.digits, self.zeros, self.unit = None, 'L', None
        self.apertures, self.macros, self.aperture = {}, set(), None
        self.x = self.y = 0.0
        self.mode, self.multi_quadrant, self.last_operation = 'G01', None, None   # None: no G74 / G75 / D01-3 yet
        self.region, self.contour, self.contours = False, [], []
        self.polarity, self.objects, self.repeat, self.name = 'D', [], None, None

    # -- parameters (%...%) --
    def extended(self, block):
        commands = [command for command in block.split('*') if command]
        if commands and commands[0].startswith('AM'):
            self.macros.add(commands[0][2:])
            return
        for command in commands:
            self.parameter(command)

    def parameter(self, command):
        head = command[:2]
        if head == 'FS':
            match = re.fullmatch(r'FS([LTD]?)([AI])X(\d)(\d)Y(\d)(\d)', command)
            if match is None or match.group(2) == 'I' or match.group(3, 4) != match.group(5, 6):
                raise ValueError(f'Gerber format %{command}% is not supported (absolute, equal X / Y digits only)')
            self.zeros = match.group(1) or 'L'
            self.digits = (int(match.group(3)), int(match.group(4)))
        elif head == 'MO':
            self.unit = {'MOMM': 1e-3, 'MOIN': 0.0254}.get(command)
            if self.unit is None:
                raise ValueError(f'Gerber unit %{command}% is unknown')
        elif head == 'AD':
            match = re.fullmatch(r'ADD(\d+)([A-Za-z_.$][\w.$]*)(?:,(.*))?', command)
            if match is None:
                raise ValueError(f'Gerber aperture %{command}% cannot be read')
            values = [float(value) for value in match.group(3).split('X')] if match.group(3) else []
            self.apertures[int(match.group(1))] = (match.group(2), values)
        elif head == 'LP':
            if command not in ('LPD', 'LPC'):
                raise ValueError(f'Gerber polarity %{command}% is unknown')
            self.polarity = command[2]
        elif head in ('LM', 'LR', 'LS'):
            if command not in ('LMN', 'LR0', 'LR0.0', 'LS1', 'LS1.0'):
                raise ValueError(f'Gerber aperture transformation %{command}% is not supported')
        elif head == 'SR':
            self.close_repeat()
            match = re.fullmatch(rf'SRX(\d+)Y(\d+)I({_NUMBER})J({_NUMBER})', command)
            if match is not None and (int(match.group(1)), int(match.group(2))) != (1, 1):
                step = self.unit_value()
                self.repeat = (int(match.group(1)), int(match.group(2)), float(match.group(3)) * step,
                               float(match.group(4)) * step, len(self.objects))
        elif head == 'TF':
            parts = command[3:].split(',')
            if parts[0] == 'FileFunction' and len(parts) > 1:
                self.name = parts[2] if parts[1] == 'Other' and len(parts) > 2 else '_'.join(parts[1:])
        elif head == 'IP':
            if command != 'IPPOS':
                raise ValueError('a negative Gerber image (%IPNEG%) is not supported')
        elif head in ('OF', 'SF', 'MI', 'IR'):
            if not re.fullmatch(r'OF(A0(\.0*)?)?(B0(\.0*)?)?|SF(A1(\.0*)?)?(B1(\.0*)?)?|MI(A0)?(B0)?|IR0', command):
                raise ValueError(f'the deprecated Gerber image parameter %{command}% is not supported')
        elif head == 'AB':
            raise ValueError('Gerber block apertures (%AB%) are not supported')
        elif head not in ('TA', 'TO', 'TD', 'IN', 'LN', 'AS'):
            self.notes.append(f'Gerber parameter %{head}...% is ignored')

    def unit_value(self) -> float:
        if self.unit is None:
            raise ValueError('the Gerber file sets no unit (%MOMM% / %MOIN%) before its first coordinate')
        return self.unit

    def coordinate(self, text) -> float:
        if self.digits is None:
            raise ValueError('the Gerber file sets no coordinate format (%FS...%) before its first coordinate')
        integer, decimal = self.digits
        sign = -1.0 if text.startswith('-') else 1.0
        digits = text.lstrip('+-')
        if self.zeros == 'T':
            digits = digits.ljust(integer + decimal, '0')
        return sign * int(digits) / 10 ** decimal * self.unit_value()

    # -- operations --
    def word(self, command):
        if re.match(r'G0?4(\D|$)', command) or not command:
            return
        codes = re.findall(r'([GDMXYIJ])([+-]?\d+)', command)
        if ''.join(letter + value for letter, value in codes) != command.replace(' ', ''):
            raise ValueError(f'Gerber command {command!r} cannot be read')
        target, offset, operation = [self.x, self.y], [0.0, 0.0], None
        for letter, value in codes:
            if letter == 'G':
                self.g_code(int(value))
            elif letter == 'M':
                if int(value) not in (0, 1, 2):
                    raise ValueError(f'Gerber code M{value} is unknown')
            elif letter == 'D':
                code = int(value)
                if code >= 10:
                    if code not in self.apertures:
                        raise ValueError(f'Gerber aperture D{code} is used but not defined')
                    self.aperture = code
                elif code in (1, 2, 3):
                    operation = code
                else:
                    raise ValueError(f'Gerber code D{value} is unknown')
            else:
                position = {'X': (target, 0), 'Y': (target, 1), 'I': (offset, 0), 'J': (offset, 1)}[letter]
                position[0][position[1]] = self.coordinate(value)
        if operation is None and any(letter in 'XYIJ' for letter, _ in codes):
            if self.last_operation is None:
                raise ValueError(f'Gerber coordinates without an operation (D01 / D02 / D03): {command!r}')
            operation = self.last_operation   # deprecated: the operation code is modal
        if operation is not None:
            self.last_operation = operation
            self.operate(operation, np.array(target), np.array(offset))

    def g_code(self, code):
        if code in (1, 2, 3):
            self.mode = f'G0{code}'
        elif code == 36:
            self.region, self.contour, self.contours = True, [], []
        elif code == 37:
            self.close_contour()
            if self.contours:
                self.objects.append((self.polarity, [[contour] for contour in self.contours]))   # contours unite
            self.region, self.contours = False, []
        elif code in (74, 75):
            self.multi_quadrant = code == 75
        elif code in (70, 71):
            self.unit = 0.0254 if code == 70 else 1e-3
        elif code == 91:
            raise ValueError('incremental Gerber coordinates (G91) are not supported')
        elif code not in (54, 55, 90):
            raise ValueError(f'Gerber code G{code:02d} is unknown')

    def operate(self, operation, target, offset):
        here = np.array([self.x, self.y])
        if operation == 2:
            if self.region:
                self.close_contour()
                self.contour = [target]
        elif operation == 3:
            if self.region:
                raise ValueError('a Gerber flash (D03) inside a region')
            self.objects.append((self.polarity, [[ring + target for ring in self.flash()]]))
        else:
            points = self.interpolated(here, target, offset)
            if self.region:
                if not self.contour:
                    self.contour = [here]
                self.contour.extend(points)
            else:
                self.objects.append((self.polarity, self.stroke(np.vstack([here, points]))))
        self.x, self.y = float(target[0]), float(target[1])

    def interpolated(self, here, target, offset) -> np.ndarray:
        """Points from here (excluded) to target (included) along the current interpolation."""
        if self.mode == 'G01':
            return target[None, :]
        if self.multi_quadrant is None:
            raise ValueError('a Gerber arc before the quadrant mode is set: G75 (multi quadrant) must come before '
                             'the first arc')
        if not self.multi_quadrant:
            raise ValueError('single-quadrant Gerber arcs (G74) are not supported')
        centre = here + offset
        start = math.atan2(here[1] - centre[1], here[0] - centre[0])
        stop = math.atan2(target[1] - centre[1], target[0] - centre[0])
        sweep = stop - start
        if self.mode == 'G03':
            sweep = sweep if sweep > 0.0 else sweep + 2.0 * math.pi
        else:
            sweep = sweep if sweep < 0.0 else sweep - 2.0 * math.pi
        points = _arc_points(centre[0], centre[1], float(np.hypot(*(here - centre))),
                             float(np.hypot(*(target - centre))), start, sweep, self.tolerance)
        points[-1] = target
        return points

    def flash(self) -> list:
        """Rings of the current aperture about the origin (a hole as a second ring: even-odd)."""
        if self.aperture is None:
            raise ValueError('a Gerber flash or draw before any aperture is selected')
        template, values = self.apertures[self.aperture]
        unit = self.unit_value()
        values = [value * unit for value in values]
        if template in self.macros:
            raise ValueError(f'Gerber aperture macro {template} is not supported')
        if template == 'C' and values:
            rings, rest = [_circle_ring(0.0, 0.0, 0.5 * values[0], self.tolerance)], values[1:]
        elif template == 'R' and len(values) >= 2:
            w, h = 0.5 * values[0], 0.5 * values[1]
            rings, rest = [np.array([[-w, -h], [w, -h], [w, h], [-w, h]])], values[2:]
        elif template == 'O' and len(values) >= 2:
            rings, rest = [_obround(values[0], values[1], self.tolerance)], values[2:]
        elif template == 'P' and len(values) >= 2:
            count = int(round(values[1] / unit))
            rotation = math.radians(values[2] / unit) if len(values) > 2 else 0.0
            angles = rotation + 2.0 * math.pi * np.arange(count) / count
            rings = [0.5 * values[0] * np.column_stack([np.cos(angles), np.sin(angles)])]
            rest = values[3:]
        else:
            raise ValueError(f'Gerber aperture template {template} with {len(values)} values is not supported')
        if len(rest) > 1:
            raise ValueError(f'Gerber aperture D{self.aperture}: rectangular holes are not supported')
        if rest and rest[0] > 0.0:
            rings.append(_circle_ring(0.0, 0.0, 0.5 * rest[0], self.tolerance))
        return rings

    def stroke(self, points) -> list:
        """Operands covering a draw along points with the current aperture (circles: a quad per segment, a round
        wedge on the outer side of each bend and a circle at each end; rectangles: the hull of the rectangle swept
        along each straight segment)."""
        template, values = self.apertures[self.aperture] if self.aperture is not None else (None, [])
        if template == 'C':
            radius = 0.5 * values[0] * self.unit_value()
            if radius == 0.0:
                self.notes.append('draws with a zero-size aperture (no area) are not imported')
                return []
            points = points[np.r_[True, np.any(points[1:] != points[:-1], axis=1)]]
            ends = points[[0, -1]] if len(points) > 1 else points[:1]
            operands = [[_circle_ring(x, y, radius, self.tolerance)] for x, y in ends]
            directions = np.diff(points, axis=0)
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            normals = radius * np.column_stack([-directions[:, 1], directions[:, 0]])
            operands += [[np.array([a - normal, b - normal, b + normal, a + normal])]
                         for a, b, normal in zip(points[:-1], points[1:], normals)]
            for vertex, d1, d2, n1, n2 in zip(points[1:-1], directions[:-1], directions[1:], normals[:-1],
                                              normals[1:]):
                turn, along = d1[0] * d2[1] - d1[1] * d2[0], float(d1 @ d2)
                if turn == 0.0:
                    if along < 0.0:   # a reversal: the round end in front
                        operands.append([_circle_ring(vertex[0], vertex[1], radius, self.tolerance)])
                    continue
                side = -1.0 if turn > 0.0 else 1.0   # the outer side: right of a left turn
                first, second = side * n1, side * n2
                sweep = math.atan2(first[0] * second[1] - first[1] * second[0], float(first @ second))
                arc = _arc_points(vertex[0], vertex[1], radius, radius, math.atan2(first[1], first[0]), sweep,
                                  self.tolerance)
                operands.append([np.vstack([vertex, vertex + first, arc])])
            return operands
        if template == 'R' and len(points) == 2:
            w, h = 0.5 * values[0] * self.unit_value(), 0.5 * values[1] * self.unit_value()
            corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
            return [[_convex_hull(np.vstack([corners + points[0], corners + points[1]]))]]
        raise ValueError('Gerber draws are supported with circular apertures (and straight rectangle draws) only')

    def close_contour(self):
        if self.contour and not np.allclose(self.contour[0], self.contour[-1], rtol=0.0, atol=self.tolerance):
            self.notes.append('an open region contour was closed by a straight line')
        if len(self.contour) >= 3:
            ring = _clean_ring(self.contour)
            if len(ring) >= 3:
                self.contours.append(ring)
        self.contour = []

    def close_repeat(self):
        if self.repeat is None:
            return
        columns, rows, dx, dy, first = self.repeat
        block = self.objects[first:]
        for column in range(columns):
            for row in range(rows):
                if column or row:
                    shift = np.array([column * dx, row * dy])
                    self.objects.extend((polarity, [[ring + shift for ring in operand] for operand in operands])
                                        for polarity, operands in block)
        self.repeat = None

    def region_loops(self) -> list:
        """The image: each point dark when the last object covering it is dark. Runs of one polarity are united,
        then the runs combined pairwise in a balanced tree (cost ~ n log n in the switches, not n^2): a run sequence
        is (dark, clear) = the points it last paints dark / clear, and S then T is (dark_T + dark_S - clear_T,
        clear_T + clear_S - dark_T) (dark_T and clear_T are disjoint)."""
        self.close_repeat()
        runs = []
        for polarity, operands in self.objects:
            if runs and runs[-1][0] == polarity:
                runs[-1][1].extend(operands)
            else:
                runs.append((polarity, list(operands)))
        pieces = [(_region(group), []) if polarity == 'D' else ([], _region(group)) for polarity, group in runs]

        def paint(positive, negative):
            positive, negative = [rings for rings in positive if rings], [rings for rings in negative if rings]
            return loops(boolean(positive, negative)) if positive else []

        while len(pieces) > 1:
            merged = []
            for index in range(0, len(pieces) - 1, 2):
                (dark_s, clear_s), (dark_t, clear_t) = pieces[index], pieces[index + 1]
                merged.append((paint([dark_s, dark_t], [clear_t]), paint([clear_s, clear_t], [dark_t])))
            if len(pieces) % 2:
                merged.append(pieces[-1])
            pieces = merged
        return pieces[0][0] if pieces else []


def _obround(width, height, tolerance) -> np.ndarray:
    """Stadium of the bounding box width x height about the origin."""
    radius = 0.5 * min(width, height)
    reach = 0.5 * abs(width - height)
    along = np.array([1.0, 0.0]) if width >= height else np.array([0.0, 1.0])
    start = -0.5 * math.pi if width >= height else 0.0
    first = _arc_points(0.0, 0.0, radius, radius, start, math.pi, tolerance)
    second = _arc_points(0.0, 0.0, radius, radius, start + math.pi, math.pi, tolerance)
    begin = radius * np.array([math.cos(start), math.sin(start)])
    return _clean_ring(np.vstack([begin + reach * along, first + reach * along, second - reach * along]))


def _convex_hull(points) -> np.ndarray:
    """Counter-clockwise convex hull (monotone chain)."""
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) < 3:
        return points

    def half(sequence):
        chain = []
        for point in sequence:
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (point[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (point[0] - chain[-2][0])) <= 0.0:
                chain.pop()
            chain.append(point)
        return chain

    lower, upper = half(points), half(points[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _read_gerber(path, tolerance, notes) -> list:
    text = path.read_text(encoding='latin-1').replace('\r', '').replace('\n', '')
    reader = _Gerber(_GERBER_TOLERANCE if tolerance is None else tolerance, notes)
    for token in re.findall(r'%[^%]*%|[^%*]*\*', text):
        if token.startswith('%'):
            reader.extended(token[1:-1])
        else:
            reader.word(token[:-1].strip())
    if reader.region:
        raise ValueError('the Gerber file ends inside a region (G36 without G37)')
    return [(reader.name or path.stem, reader.region_loops())]


# ---- STL ----
def _read_stl(path, unit, notes) -> list:
    data = path.read_bytes()
    header_unit, name = None, path.stem
    if len(data) >= 84 and 84 + 50 * struct.unpack_from('<I', data, 80)[0] == len(data):
        count = struct.unpack_from('<I', data, 80)[0]
        table = np.frombuffer(data, dtype=np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)),
                                                    ('attribute', '<u2')]), count=count, offset=84)
        triangles = table['vertices'].astype(np.float64)
        header = data[:80].decode('ascii', 'replace')
        match = re.match(r'open_sol layout (\S+), 1 unit = (\S+) m', header)
        if match is not None:
            name, header_unit = match.group(1), float(match.group(2))
    else:
        text = data.decode('ascii', 'replace')
        if not text.lstrip().startswith('solid'):
            raise ValueError('not an STL file (neither binary nor ASCII "solid")')
        values = re.findall(rf'vertex\s+({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})', text)
        if len(values) % 3:
            raise ValueError('the ASCII STL file has a facet without three vertices')
        triangles = np.array(values, dtype=np.float64).reshape(-1, 3, 3)
        match = re.match(r'\s*solid[ \t]+(\S+)', text)
        if match is not None:
            name = match.group(1)
    scale = unit if unit is not None else header_unit
    if scale is None:
        raise ValueError(f'STL files carry no length unit: {UNIT_HINT}')
    if not len(triangles):
        notes.append('the STL file holds no triangles')
        return []
    return [(name, triangles * scale)]
