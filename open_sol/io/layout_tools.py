"""Cells of layout programs read in memory (CPU, no files): a klayout.db Cell or Layout, a kfactory cell or a gdsfactory
Component flattened into a model.fab_layout Layout (metres; every layer one region on the exact database grid) and its
ports as model.layout_cell.LayoutPorts, the input of model.layout_cell.cell_model. klayout (which kfactory and
gdsfactory are built on) is optional and imported when a cell is read; cells and ports are used by what they offer, so
no other package is imported."""
import os
from dataclasses import fields, replace

import numpy as np

from ..model.fab_layout import Layout, LayoutLayer
from ..model.layout_cell import LayoutPort
from ..model.polygon_booleans import boolean, loops
from .fab_import import read_layout

_MICROMETRE = 1e-6   # the length unit of kfactory's d... values and of klayout's dbu
_PORT_FIELDS = tuple(item.name for item in fields(LayoutPort))


def read_cell(cell, ports=None, port_type='optical', port_layer=None, top_cell=None) -> tuple:
    """(Layout, ports, absorbed ports) of a layout cell: a gdsfactory Component, a kfactory cell, a klayout.db Cell or
    Layout, a model.fab_layout Layout, or the path of a fab file (io.fab_import).
    ports: None = the cell's own ports of kind port_type (None: of every kind); a list of names = those of them, the
    rest being absorbed (their guides run out of the window, without a row in S); or a table for a cell without ports:
    LayoutPorts or {'name', 'position': (x, y) [m], 'direction' [deg], 'width' [m], 'layer'} dicts. port_layer: the
    layout layer ('1/0') the port guides are drawn on, in place of the ports' own (ports on a marker layer).
    top_cell: which top cell of a klayout Layout or GDS file. ValueError / TypeError for what cannot be read."""
    layout = read_shapes(cell, top_cell)
    own = getattr(cell, 'ports', None)
    chosen, absorbed = _chosen_ports(own, ports, port_type)
    if port_layer is not None:
        chosen, absorbed = (tuple(replace(port, layer=str(port_layer)) for port in group)
                            for group in (chosen, absorbed))
    return layout, chosen, absorbed


# ---- shapes ----
def read_shapes(cell, top_cell=None) -> Layout:
    """The Layout of a layout cell (what read_cell takes), its ports left aside."""
    if isinstance(cell, Layout):
        return cell
    if isinstance(cell, (str, os.PathLike)):
        return read_layout(cell, cell=top_cell)[0]
    return cell_layout(_database_cell(cell, top_cell))


def _database_cell(cell, top_cell):
    """The klayout.db Cell behind a cell object."""
    cell = getattr(cell, 'kdb_cell', cell)   # kfactory / gdsfactory wrap one
    if hasattr(cell, 'begin_shapes_rec') and hasattr(cell, 'layout'):
        return cell
    if hasattr(cell, 'top_cells') and hasattr(cell, 'layer_indexes'):   # a klayout Layout
        tops = {item.name: item for item in cell.top_cells()}
        if top_cell is not None:
            if top_cell not in tops:
                raise ValueError(f"no top cell '{top_cell}' in the layout; top cells: {', '.join(tops) or 'none'}")
            return tops[top_cell]
        if len(tops) != 1:
            raise ValueError(f"the layout has {len(tops)} top cells ({', '.join(tops) or 'none'}): give the cell "
                             'itself, or its name as top_cell')
        return next(iter(tops.values()))
    raise TypeError(f'{type(cell).__name__} is no layout cell: give a gdsfactory Component, a kfactory cell, a '
                    'klayout.db Cell or Layout, or the path of a GDS file (a virtual kfactory cell has no shapes of '
                    'its own on the grid: place it in a real cell first)')


def _region_class():
    try:
        from klayout.db import Region
    except ImportError as exc:
        raise ImportError('reading a layout cell needs the klayout Python package (pip install klayout); a GDS file '
                          'path works without it') from exc
    return Region


def layer_name(info) -> str:
    """The layout layer name of a klayout LayerInfo: 'layer/datatype' as in the GDS import, else its own name."""
    return f'{info.layer}/{info.datatype}' if info.layer >= 0 else str(info.name)


def cell_layout(cell, region_class=None) -> Layout:
    """Layout of a klayout.db Cell with everything it places: per layer / datatype the union of its polygons, boxes and
    paths (texts have no area) as boundary loops on the database grid [m]; empty layers left out. region_class: a
    stand-in for klayout.db.Region (self-tests)."""
    region_class = region_class or _region_class()
    database = cell.layout()
    scale = float(database.dbu) * _MICROMETRE
    regions = {}
    for index in database.layer_indexes():
        region, name = region_class(cell.begin_shapes_rec(index)), layer_name(database.get_info(index))
        regions[name] = regions[name] + region if name in regions else region
    layers = []
    for name, region in regions.items():
        region.merge()
        rings = []
        for polygon in region.each():
            contours = [polygon.each_point_hull(), *(polygon.each_point_hole(hole) for hole in range(polygon.holes()))]
            rings += [np.array([(point.x, point.y) for point in points], dtype=np.float64) for points in contours]
        if rings:   # klayout joins loops that touch in a point: the booleans keep them apart (whole numbers: exact)
            rings = loops(boolean([rings]))
        if rings:
            layers.append(LayoutLayer(name, tuple(ring * scale for ring in rings)))
    if not layers:
        raise ValueError(f"the layout cell '{getattr(cell, 'name', '')}' draws no shapes")
    return Layout(tuple(layers), (), solid=False)


# ---- ports ----
def _tool_port(port) -> LayoutPort:
    """LayoutPort of a kfactory / gdsfactory port, in database units or micrometres alike (its d... values are in
    micrometres in both)."""
    x, y = port.dcenter
    info = getattr(port, 'layer_info', None)
    return LayoutPort(str(port.name), (float(x) * _MICROMETRE, float(y) * _MICROMETRE),
                      float(port.orientation) % 360.0, float(port.dwidth) * _MICROMETRE,
                      None if info is None else layer_name(info))


def _table_port(entry) -> LayoutPort:
    if isinstance(entry, LayoutPort):
        return entry
    if not isinstance(entry, dict):
        raise TypeError(f'ports: expected port names, LayoutPorts or dicts, got {type(entry).__name__}')
    unknown = sorted(set(entry) - set(_PORT_FIELDS))
    missing = sorted({'name', 'position', 'direction'} - set(entry))
    if unknown or missing:
        raise ValueError(f'ports: a port has name, position (x, y) [m], direction [deg] and, if needed, width [m] and '
                         f"layer; unknown: {', '.join(unknown) or 'none'}, missing: {', '.join(missing) or 'none'}")
    return LayoutPort(**entry)


def _chosen_ports(own, ports, port_type) -> tuple:
    """(ports, absorbed ports) of the ports argument of read_cell and the cell's own port collection (or None)."""
    if isinstance(ports, (str, dict)):
        ports = [ports]
    ports = None if ports is None else list(ports)
    if ports is not None and not all(isinstance(item, str) for item in ports):
        return tuple(map(_table_port, ports)), ()
    if own is None:
        raise ValueError('this layout has no ports of its own: give them as ports=[{...}] with name, position (x, y) '
                         '[m], direction [deg, pointing out of the device] and optionally width [m] and layer')
    own = list(own)
    kind = [port for port in own if port_type is None or port.port_type == port_type]
    listing = ', '.join(f'{port.name} ({port.port_type})' for port in own) or 'none'
    if ports is None:
        if not kind:
            raise ValueError(f"the cell has no port of the type {port_type!r}; its ports: {listing}")
        return tuple(map(_tool_port, kind)), ()
    unknown = sorted(set(ports) - {str(port.name) for port in own})
    if unknown or not ports:
        raise ValueError(f"no port {', '.join(map(repr, unknown)) or 'chosen'}; the cell's ports: {listing}")
    chosen = [port for name in dict.fromkeys(ports) for port in own if str(port.name) == name]
    return (tuple(map(_tool_port, chosen)),
            tuple(_tool_port(port) for port in kind if str(port.name) not in ports))
