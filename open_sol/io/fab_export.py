"""Fabrication files of model.fab_layout Layouts (CPU, stdlib + numpy): GDSII stream (.gds), DXF R12 (.dxf), SVG
(.svg), Gerber RS-274X with X2 file attributes (.gbr, one file per layer) and binary STL (.stl, one file per layer).
Plane formats take loops, STL takes triangles; every file is written through '<file>.partial' + replace."""
import datetime
import math
import re
import struct
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from ..model.polygon_booleans import hole_free_polygons
from .model_io import _write_atomic

PLANE_FORMATS = ('.gds', '.dxf', '.svg', '.gbr')
SOLID_FORMATS = ('.stl',)
FAB_FORMATS = PLANE_FORMATS + SOLID_FORMATS
DEFAULT_UNIT = 1e-6            # [m] of one file length unit (GDS user unit, DXF / SVG / STL coordinates): micrometres
GDS_DATABASE_UNIT = 1e-9       # [m] default GDS grid: coordinates are int32 multiples of it
GDS_MAX_POINTS = 8190          # vertices of one GDS boundary (+ the closing point: 8191 = a full XY record)
GERBER_UNIT = 1e-3             # [m] Gerber coordinates are millimetres
_GERBER_RESOLUTION = 1e-9      # [m] %FSLAX46Y46%: 6 decimals of a millimetre
_GERBER_LIMIT = 10 ** 10       # |coordinate| < 10^4 mm in steps of 1e-6 mm (4 integer digits)
_INT32_LIMIT = 2 ** 31 - 1
_GDS_LAYER_LIMIT = 32767
# DXF $INSUNITS codes of the units a reader knows (others: 0, unitless)
_DXF_NAME_LENGTH = 31   # R12 layer names
_DXF_UNIT_CODES = ((1e-9, 12), (1e-6, 13), (1e-3, 4), (1e-2, 5), (1e-1, 14), (1.0, 6), (0.0254, 1), (0.3048, 2))
_PALETTE = ('#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3', '#937860', '#da8bc3', '#8c8c8c', '#ccb974',
            '#64b5cd')

# GDSII record types (record type << 8 | data type)
_HEADER, _BGNLIB, _LIBNAME, _UNITS, _ENDLIB = 0x0002, 0x0102, 0x0206, 0x0305, 0x0400
_BGNSTR, _STRNAME, _ENDSTR = 0x0502, 0x0606, 0x0700
_BOUNDARY, _LAYER, _DATATYPE, _XY, _ENDEL = 0x0800, 0x0D02, 0x0E02, 0x1003, 0x1100


def fab_format(path) -> str:
    """The fab format of path by its suffix (lower case); ValueError for any other suffix."""
    suffix = Path(path).suffix.lower()
    if suffix not in FAB_FORMATS:
        raise ValueError(f"unsupported fab format {Path(path).suffix!r} ({Path(path).name}); use "
                         f"{', '.join(FAB_FORMATS)}")
    return suffix


def write_layout(layout, path, unit=None, database_unit=GDS_DATABASE_UNIT, layer_numbers=None, cell='TOP',
                 max_points=GDS_MAX_POINTS) -> list:
    """Write layout to path in the format of its suffix -> [{'layer', 'file', 'items' (polygons, loops or
    triangles), 'collapsed' (GDS / Gerber: polygons with no area left on the grid, not written), 'gds_layer'
    ((number, datatype), GDS only)}] per layer. unit [m] = one file length unit (default
    DEFAULT_UNIT; Gerber is always millimetres); GDS: database_unit [m], layer_numbers {layer: number or (number,
    datatype)} (others numbered from 1 up, skipping taken numbers), cell = structure name, max_points per boundary
    (larger polygons halved; a layer_numbers name the layout has no layer of is refused). Creates the parent
    directory; ValueError for a format the layout does not fit."""
    path = Path(path)
    suffix = fab_format(path)
    if layout.solid != (suffix in SOLID_FORMATS):
        kind = 'solid (triangles)' if layout.solid else 'plane (loops)'
        raise ValueError(f'a {kind} layout cannot be written as {suffix}')
    if not layout.layers:
        raise ValueError('the layout has no layers: nothing to write' + (
            ' (' + '; '.join(layout.notes) + ')' if layout.notes else ''))
    if suffix == '.gbr':
        if unit is not None and not math.isclose(unit, GERBER_UNIT):
            raise ValueError(f'Gerber files are in millimetres: unit must be {GERBER_UNIT:g} m or unset, got {unit:g}')
    elif unit is None:
        unit = DEFAULT_UNIT
    elif not unit > 0.0:
        raise ValueError(f'unit must be > 0 m, got {unit!r}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == '.gds':
        return _write_gds(layout, path, unit, database_unit, layer_numbers, cell, max_points)
    if suffix == '.dxf':
        return _write_dxf(layout, path, unit)
    if suffix == '.svg':
        return _write_svg(layout, path, unit)
    if suffix == '.gbr':
        return _write_gerber(layout, path)
    return _write_stl(layout, path, unit)


# ---- GDSII ----
def _write_gds(layout, path, unit, database_unit, layer_numbers, cell, max_points) -> list:
    if not 0.0 < database_unit <= unit:
        raise ValueError(f'GDS needs 0 < database_unit <= unit, got {database_unit:g} m and {unit:g} m')
    if not 4 <= int(max_points) <= GDS_MAX_POINTS:
        raise ValueError(f'max_points must be 4 .. {GDS_MAX_POINTS}, got {max_points}')
    numbers = _gds_layer_numbers(layout, layer_numbers or {})
    stamp = _gds_time()
    stream = bytearray()
    stream += _gds_record(_HEADER, struct.pack('>h', 600))
    stream += _gds_record(_BGNLIB, stamp + stamp)
    stream += _gds_record(_LIBNAME, _gds_text('OPEN_SOL.DB'))
    stream += _gds_record(_UNITS, _gds_real8(database_unit / unit) + _gds_real8(database_unit))
    stream += _gds_record(_BGNSTR, stamp + stamp)
    stream += _gds_record(_STRNAME, _gds_text(_gds_name(cell)))
    records = []
    for layer in layout.layers:
        number, datatype = numbers[layer.name]
        written = collapsed = 0
        for polygon in hole_free_polygons(list(layer.loops), int(max_points)):
            points = _grid_points(polygon, database_unit, _INT32_LIMIT, 'GDS database_unit')
            if points is None:
                collapsed += 1
                continue
            closed = np.concatenate([points, points[:1]]).astype('>i4')
            stream += _gds_record(_BOUNDARY, b'')
            stream += _gds_record(_LAYER, struct.pack('>h', number))
            stream += _gds_record(_DATATYPE, struct.pack('>h', datatype))
            stream += _gds_record(_XY, closed.tobytes())
            stream += _gds_record(_ENDEL, b'')
            written += 1
        records.append({'layer': layer.name, 'file': str(path), 'items': written, 'collapsed': collapsed,
                        'gds_layer': (number, datatype)})
    stream += _gds_record(_ENDSTR, b'')
    stream += _gds_record(_ENDLIB, b'')
    _write_atomic(path, lambda partial: partial.write_bytes(bytes(stream)))
    return records


def _gds_layer_numbers(layout, layer_numbers) -> dict:
    """{layer name: (number, datatype)}: the given ones, the rest numbered 1, 2, ... past the taken numbers."""
    unknown = sorted(set(layer_numbers) - {layer.name for layer in layout.layers})
    if unknown:
        raise ValueError(f"GDS layer numbers given for {', '.join(map(repr, unknown))}, which the layout has no layer "
                         f"of (its layers: {', '.join(repr(layer.name) for layer in layout.layers) or 'none'})")
    numbers = {}
    for name, value in layer_numbers.items():
        number, datatype = (value, 0) if isinstance(value, (int, np.integer)) else tuple(value)
        if not (0 <= int(number) <= _GDS_LAYER_LIMIT and 0 <= int(datatype) <= _GDS_LAYER_LIMIT):
            raise ValueError(f"GDS layer of '{name}' must be 0 .. {_GDS_LAYER_LIMIT} (datatype too), got {value!r}")
        numbers[name] = (int(number), int(datatype))
    taken = {number for number, _ in numbers.values()}
    next_number = 1
    for layer in layout.layers:
        if layer.name in numbers:
            continue
        while next_number in taken:
            next_number += 1
        if next_number > _GDS_LAYER_LIMIT:
            raise ValueError(f'more layers than GDS layer numbers ({_GDS_LAYER_LIMIT})')
        numbers[layer.name] = (next_number, 0)
        taken.add(next_number)
    return numbers


def _gds_record(record_type, data) -> bytes:
    if len(data) % 2:
        raise ValueError('GDS record data must have an even length')
    if len(data) + 4 > 0xFFFF:
        raise ValueError(f'GDS record of {len(data)} bytes exceeds the 65535-byte record limit')
    return struct.pack('>HH', len(data) + 4, record_type) + data


def _gds_text(text) -> bytes:
    data = text.encode('ascii')
    return data + b'\0' if len(data) % 2 else data


def _gds_name(name) -> str:
    """A GDS structure name: letters, digits, '_', '?' and '$', at most 32 characters ('TOP' when nothing is left)."""
    cleaned = re.sub(r'[^A-Za-z0-9_?$]', '_', str(name))[:32]
    return cleaned or 'TOP'


def _gds_time() -> bytes:
    now = datetime.datetime.now()
    return struct.pack('>6h', now.year, now.month, now.day, now.hour, now.minute, now.second)


def _gds_real8(value) -> bytes:
    """8-byte GDSII real: sign bit, 7-bit excess-64 exponent of 16, 56-bit mantissa (exact for float64 values)."""
    if value == 0.0:
        return bytes(8)
    sign = 0x80 if value < 0.0 else 0x00
    mantissa, exponent = math.frexp(abs(value))   # abs(value) = mantissa 2^exponent, 0.5 <= mantissa < 1
    exponent_16 = -(-exponent // 4)                 # ceil(exponent / 4): fraction in [1/16, 1)
    fraction = int(math.ldexp(mantissa, 56 + exponent - 4 * exponent_16))
    if not 0 <= exponent_16 + 64 <= 127:
        raise ValueError(f'{value!r} is outside the GDSII real range')
    return bytes([sign | (exponent_16 + 64)]) + fraction.to_bytes(7, 'big')


def _grid_points(polygon, step, limit, what):
    """int64 (n, 2) polygon on the grid step [m] (consecutive repeats dropped), None when fewer than 3 points or no
    area stay; ValueError beyond +-limit steps."""
    points = np.rint(np.asarray(polygon) / step)
    if np.abs(points).max() > limit:
        raise ValueError(f'a coordinate of {np.abs(polygon).max():g} m exceeds the range of the {what} grid of '
                         f'{step:g} m: choose a larger one')
    points = points.astype(np.int64)
    points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
    if len(points) < 3:
        return None
    following = np.roll(points, -1, axis=0)
    terms = points[:, 0].astype(np.float64) * following[:, 1] - following[:, 0].astype(np.float64) * points[:, 1]
    if abs(float(terms.sum())) > 1e-9 * float(np.abs(terms).sum()):
        return points
    # (nearly) no area in floats: decide exactly (int64 products overflow beyond 2^31 steps)
    xs, ys = points[:, 0].tolist(), points[:, 1].tolist()
    twice_area = sum(x * y_next - x_next * y for x, y, x_next, y_next in zip(xs, ys, xs[1:] + xs[:1], ys[1:] + ys[:1]))
    return points if twice_area != 0 else None


# ---- DXF (R12, ASCII) ----
def _write_dxf(layout, path, unit) -> list:
    names = _unique_names([layer.name for layer in layout.layers], r'[^A-Za-z0-9_$-]', upper=True,
                          max_length=_DXF_NAME_LENGTH)
    code = next((dxf_code for length, dxf_code in _DXF_UNIT_CODES if math.isclose(unit, length, rel_tol=1e-9)), 0)
    corners = np.concatenate([ring for layer in layout.layers for ring in layer.loops]) / unit
    lines = []

    def tag(group, value):
        lines.append(f'{group:>3}')
        lines.append(value if isinstance(value, str) else _number(value))

    for group, value in ((0, 'SECTION'), (2, 'HEADER'), (9, '$ACADVER'), (1, 'AC1009'), (9, '$INSUNITS'),
                         (70, str(code)), (9, '$EXTMIN'), (10, corners[:, 0].min()), (20, corners[:, 1].min()),
                         (30, 0.0), (9, '$EXTMAX'), (10, corners[:, 0].max()), (20, corners[:, 1].max()), (30, 0.0),
                         (0, 'ENDSEC'), (0, 'SECTION'), (2, 'TABLES'), (0, 'TABLE'), (2, 'LTYPE'), (70, '1'),
                         (0, 'LTYPE'), (2, 'CONTINUOUS'), (70, '0'), (3, 'Solid line'), (72, '65'), (73, '0'),
                         (40, 0.0), (0, 'ENDTAB'), (0, 'TABLE'), (2, 'LAYER'), (70, str(len(names)))):
        tag(group, value)
    for index, name in enumerate(names):
        for group, value in ((0, 'LAYER'), (2, name), (70, '0'), (62, str(1 + index % 7)), (6, 'CONTINUOUS')):
            tag(group, value)
    for group, value in ((0, 'ENDTAB'), (0, 'ENDSEC'), (0, 'SECTION'), (2, 'ENTITIES')):
        tag(group, value)
    records = []
    for layer, name in zip(layout.layers, names):
        for ring in layer.loops:
            for group, value in ((0, 'POLYLINE'), (8, name), (66, '1'), (70, '1'), (10, 0.0), (20, 0.0), (30, 0.0)):
                tag(group, value)
            for x, y in (np.asarray(ring) / unit).tolist():
                for group, value in ((0, 'VERTEX'), (8, name), (10, x), (20, y), (30, 0.0)):
                    tag(group, value)
            tag(0, 'SEQEND')
            tag(8, name)
        records.append({'layer': layer.name, 'file': str(path), 'items': len(layer.loops)})
    tag(0, 'ENDSEC')
    tag(0, 'EOF')
    _write_atomic(path, lambda partial: partial.write_text('\n'.join(lines) + '\n', encoding='ascii'))
    return records


def _number(value) -> str:
    """Shortest round-trip text of a float (Python float: never a numpy scalar repr)."""
    return repr(float(value))


# ---- SVG ----
def _write_svg(layout, path, unit) -> list:
    corners = np.concatenate([ring for layer in layout.layers for ring in layer.loops]) / unit
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    width, height = max(x1 - x0, 1e-300), max(y1 - y0, 1e-300)
    millimetres = unit / 1e-3
    ids = _unique_names([layer.name for layer in layout.layers], r'[^A-Za-z0-9_.-]')
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" width="{_number(width * millimetres)}mm" '
             f'height="{_number(height * millimetres)}mm" viewBox="{_number(x0)} {_number(-y1)} {_number(width)} '
             f'{_number(height)}">',
             f'<desc>open_sol layout, 1 user unit = {unit:g} m, y up (stored as -y)</desc>']
    records = []
    for index, (layer, layer_id) in enumerate(zip(layout.layers, ids)):
        steps = []
        for ring in layer.loops:
            points = (np.asarray(ring) / unit).tolist()
            steps.append('M' + ' L'.join(f'{_number(x)},{_number(-y)}' for x, y in points) + ' Z')
        lines.append(f'<g id={quoteattr("layer-" + layer_id)} fill="{_PALETTE[index % len(_PALETTE)]}" '
                     f'fill-rule="evenodd" stroke="none"><title>{escape(layer.name)}</title>')
        lines.append(f'<path d="{" ".join(steps)}"/>')
        lines.append('</g>')
        records.append({'layer': layer.name, 'file': str(path), 'items': len(layer.loops)})
    lines.append('</svg>')
    _write_atomic(path, lambda partial: partial.write_text('\n'.join(lines) + '\n', encoding='utf-8'))
    return records


# ---- Gerber RS-274X (X2 attributes) ----
def _write_gerber(layout, path) -> list:
    names = _unique_names([layer.name for layer in layout.layers], r'[^A-Za-z0-9_.-]')
    records = []
    for layer, name, target in zip(layout.layers, names, _layer_paths(path, names)):
        lines = [f'G04 open_sol layout, layer {name}*', f'%TF.FileFunction,Other,{name}*%',
                 '%TF.FilePolarity,Positive*%', '%FSLAX46Y46*%', '%MOMM*%', '%LPD*%', 'G01*']
        written = collapsed = 0
        for polygon in hole_free_polygons(list(layer.loops)):
            points = _grid_points(polygon, _GERBER_RESOLUTION, _GERBER_LIMIT, 'Gerber')
            if points is None:
                collapsed += 1
                continue
            lines.append('G36*')
            lines.append(f'X{points[0, 0]}Y{points[0, 1]}D02*')
            lines.extend(f'X{x}Y{y}D01*' for x, y in points[1:].tolist())
            lines.append(f'X{points[0, 0]}Y{points[0, 1]}D01*')
            lines.append('G37*')
            written += 1
        lines.append('M02*')
        _write_atomic(target, lambda partial, text='\n'.join(lines) + '\n': partial.write_text(text, encoding='ascii'))
        records.append({'layer': layer.name, 'file': str(target), 'items': written, 'collapsed': collapsed})
    return records


# ---- STL (binary) ----
_STL_TRIANGLE = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])


def _write_stl(layout, path, unit) -> list:
    names = _unique_names([layer.name for layer in layout.layers], r'[^A-Za-z0-9_.-]')
    records = []
    for layer, name, target in zip(layout.layers, names, _layer_paths(path, names)):
        vertices = (layer.triangles / unit).astype(np.float32)
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]).astype(np.float64)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0.0)
        table = np.zeros(len(vertices), dtype=_STL_TRIANGLE)
        table['normal'] = normals
        table['vertices'] = vertices
        header = f'open_sol layout {name}, 1 unit = {unit:g} m'.encode('ascii', 'replace')[:80].ljust(80, b' ')
        data = header + struct.pack('<I', len(table)) + table.tobytes()
        _write_atomic(target, lambda partial, data=data: partial.write_bytes(data))
        records.append({'layer': layer.name, 'file': str(target), 'items': len(table)})
    return records


# ---- shared ----
def _unique_names(names, forbidden, upper=False, max_length=None) -> list:
    """names with every character matching the forbidden pattern replaced by '_' (upper case for upper), cut to
    max_length, made unique by a numeric suffix (within max_length); an empty name becomes 'layer'."""
    result, seen = [], set()
    for name in names:
        cleaned = re.sub(forbidden, '_', str(name)) or 'layer'
        if upper:
            cleaned = cleaned.upper()
        candidate, count = cleaned[:max_length], 1
        while candidate in seen:
            count += 1
            suffix = f'_{count}'
            candidate = (cleaned if max_length is None else cleaned[:max_length - len(suffix)]) + suffix
        seen.add(candidate)
        result.append(candidate)
    return result


def _layer_paths(path, names) -> list:
    """One file per layer: path itself for a single layer, else '<stem>_<layer><suffix>' beside it."""
    if len(names) == 1:
        return [path]
    return [path.with_name(f'{path.stem}_{name}{path.suffix}') for name in names]
