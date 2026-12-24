"""Self-contained HTML page of a helium film (film_scene.FilmScene): the free surface as a lit translucent liquid on its
solid, coloured by thickness, by the moving wave or by the speed of the flow, with vortices, persistent currents and
particles that drift with the flow.

`write_film_viewer` packs a scene into `film_viewer.html` (hand-written WebGL2, no network); `film_viewer_from_results`
reads it from an api.Results, saved or live. What the page exaggerates or adds as a symbol it says in
the picture and in its 'About this picture' list."""
import base64
import math

import numpy as np

from .film_scene import (BULK_COLOR, MASS_NOTE, SPEED_COLORS, THICKNESS_COLORS, VORTEX_COLORS, VORTEX_SHAPES,
                         VORTEX_TURNS, WAVE_COLORS, FilmScene)
from .mode_player import length_scale
from .page_common import figure_rules, figure_settings, render_page, write_page

TEMPLATE_FILE = 'film_viewer.html'
DATA_MARKER = '/*__FILM_DATA__*/null'
FORMAT = 'open_sol.film_viewer'
FORMAT_VERSION = 1
FILM_VIEW_KIND = 'film_view'
# Plot settings of page_common this page offers (colour limits in the unit of what is shown: m, or m/s)
FILM_FIGURE_KEYS = ('font_size', 'title_size', 'title', 'color_min', 'color_max', 'colorbar', 'colorbar_length',
                    'background', 'export_scale')
VIEW_KEY = 'view'                      # figure['view']: what the page opens on (its Copy settings writes it)
VIEW_CHOICES = {'show': ('thickness', 'wave', 'speed'), 'print': (8, 17)}   # print: width of the saved PNG [cm]
VIEW_RANGES = {'wave': (1, 1e6), 'azimuth': (-360.0, 360.0), 'elevation': (-89.0, 89.0), 'zoom': (0.05, 50.0),
               'film_height': (1.0, 1e12), 'wave_height': (0.0, 1.0), 'cut': (0.0, 270.0), 'time': (0.0, 1e6),
               'phase': (0.0, 360.0)}
VIEW_SWITCHES = ('vortices', 'flow', 'mirror', 'solid', 'axes', 'contours', 'corner', 'playing')
MAX_FILM_NODES = 40_000                # larger films and bodies are thinned to about this many nodes
MAX_DATA_BYTES = 40e6                  # of waves and snapshots before base64; more is thinned, with a note
CIRCULATION_QUANTUM = 9.969e-8         # [m^2/s], h / mass of a helium-4 atom
_INT16_MAX = 32767


# ---- packing ----
def _b64(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode('ascii')


def _scaled(values):
    """{'data': base64 int16, 'scale'}: values = data x scale / 32767."""
    values = np.where(np.isfinite(values), values, 0.0)
    scale = float(np.abs(values).max()) if values.size else 0.0
    return {'data': _b64(np.round(values * (_INT16_MAX / scale if scale > 0.0 else 0.0)), '<i2'), 'scale': scale}


def _thinned(positions, cells, normals, limit):
    """(kept nodes, cells of them, kept cells) of a triangle surface with at most about `limit` nodes: the nodes of one
    box of a grid that face the same way become the one nearest their middle, rim nodes apart (the rim stays a line).
    Values stay those of real nodes."""
    if len(positions) <= limit:
        return np.arange(len(positions)), cells, np.arange(len(cells))
    span, low = np.ptp(positions, axis=0), positions.min(axis=0)
    facing = np.argmax(np.abs(normals), axis=1) * 2 + (np.take_along_axis(
        normals, np.argmax(np.abs(normals), axis=1)[:, None], axis=1)[:, 0] > 0.0)
    pairs = np.sort(np.asarray(cells, dtype=np.int64)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, first, count = np.unique(pairs[:, 0] * len(positions) + pairs[:, 1], return_index=True, return_counts=True)
    facing[np.unique(pairs[first[count == 1]])] += 6                                     # a rim edge has one cell
    box = float(span.max()) / math.sqrt(limit)
    while True:
        index = np.floor((positions - low) / box).astype(np.int64)
        extent = index.max(axis=0) + 1
        key = (facing * extent[0] + index[:, 0]) * extent[1] * extent[2] + index[:, 1] * extent[2] + index[:, 2]
        _, group, count = np.unique(key, return_inverse=True, return_counts=True)
        if len(count) <= limit:
            break
        box *= 1.2
    middle = np.stack([np.bincount(group, positions[:, axis]) for axis in range(3)], axis=1) / count[:, None]
    order = np.lexsort((np.sum((positions - middle[group]) ** 2, axis=1), group))
    kept = order[np.r_[True, np.diff(group[order]) > 0]]
    cells = group[cells]
    good = (cells[:, 0] != cells[:, 1]) & (cells[:, 1] != cells[:, 2]) & (cells[:, 2] != cells[:, 0])
    return kept, cells[good], np.flatnonzero(good)


def _cell_normals(positions, cells):
    """(n, 3) area-weighted normals of a triangle surface."""
    corners = positions[cells]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(out, cells[:, corner], face)
    return out


def _body(body, scale):
    """Page entry of a FilmBody; a large 3D surface is thinned like the film."""
    positions, cells, edges = body.positions, np.asarray(body.cells), np.asarray(body.edges).reshape(-1, 2)
    if cells.shape[1] == 3 and len(positions) > MAX_FILM_NODES:
        kept, cells, _ = _thinned(positions, cells, _cell_normals(positions, cells), MAX_FILM_NODES)
        positions, edges = positions[kept], edges[:0]                          # the page finds the sharp edges again
    return {'name': body.name, 'material': body.material, 'color': body.color, 'helium': body.kind == 'helium',
            'coated': bool(body.coated), 'corners': int(cells.shape[1]), 'positions': _b64(positions / scale, '<f4'),
            'cells': _b64(cells, '<u4'), 'edges': _b64(edges, '<u4')}


def _finite(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def _vector(values, scale=1.0):
    return [_finite(value / scale) for value in np.asarray(values, dtype=np.float64)]


def _view_settings(view):
    """Checked figure['view'] (VIEW_CHOICES / _RANGES / _SWITCHES); ValueError for anything else."""
    checked = {}
    for key, value in dict(view or {}).items():
        if value is None:
            continue
        if key in VIEW_CHOICES:
            good = value in VIEW_CHOICES[key]
        elif key in VIEW_SWITCHES:
            good = isinstance(value, bool)
        elif key in VIEW_RANGES:
            good = (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and VIEW_RANGES[key][0] <= value <= VIEW_RANGES[key][1])
        else:
            raise ValueError(f'unknown view setting {key!r}; the film page takes: '
                             f"{', '.join((*VIEW_CHOICES, *VIEW_RANGES, *VIEW_SWITCHES))}")
        if not good:
            raise ValueError(f'view setting {key} = {value!r} is not one of '
                             f'{VIEW_CHOICES.get(key) or VIEW_RANGES.get(key) or (True, False)}')
        checked[key] = value
    return checked


def _view_fits(view, scene):
    """ValueError when the scene does not hold what the page shall open on."""
    numbers = [int(wave.number) for wave in scene.waves]
    if 'wave' in view and view['wave'] not in numbers:
        raise ValueError(f"view setting wave = {view['wave']!r}: the film has waves {numbers}")
    run = scene.snapshots is not None or any(vortex.path is not None for vortex in scene.vortices)
    if 'time' in view and not run:
        raise ValueError('view setting time: the film has no run in time')
    if view.get('show') == 'wave' and not (numbers or scene.snapshots is not None):
        raise ValueError("view setting show = 'wave': the film has no waves")
    flows = scene.flow is not None or scene.moving_flow is not None or (
        scene.snapshots is not None and scene.snapshots.velocity is not None)
    if view.get('show') == 'speed' and not flows:
        raise ValueError("view setting show = 'speed': the film has no flow")


def film_figure(figure) -> dict:
    """Checked figure= of the film page: the Plot settings FILM_FIGURE_KEYS and 'view'."""
    figure = dict(figure or {})
    view = _view_settings(figure.pop(VIEW_KEY, None))
    return {**figure_settings(figure, FILM_FIGURE_KEYS), **({VIEW_KEY: view} if view else {})}


# ---- the page ----
def film_page_data(scene, title=None, subtitle='', figure=None) -> dict:
    """The JSON-able data of the page (module docstring) of a FilmScene. Lengths of the geometry in `length_unit`,
    heights and radii in m."""
    figure = film_figure(figure)
    _view_fits(figure.get(VIEW_KEY, {}), scene)
    scale, unit = length_scale(scene.size())
    nodes, cells, kept_cells = np.arange(len(scene.positions)), scene.cells, np.arange(len(scene.cells))
    notes = [str(note) for note in scene.notes]
    if cells.shape[1] == 3 and len(nodes) > MAX_FILM_NODES:
        nodes, cells, kept_cells = _thinned(scene.positions, cells, scene.normals, MAX_FILM_NODES)
        notes.append(f'Drawn on {len(nodes)} of the {len(scene.positions)} film nodes.')
    n = len(nodes)
    data = {
        'format': FORMAT, 'version': FORMAT_VERSION, 'title': title or scene.title or 'Helium film',
        'subtitle': subtitle, 'kind': scene.kind, 'order': int(scene.azimuthal_order), 'length_unit': unit,
        'length_scale': scale,
        'critical_speed': _finite(scene.critical_speed), 'notes': notes, 'mass_note': MASS_NOTE,
        'middle': None if scene.middle is None else _vector(scene.middle, scale),
        'colors': {'thickness': THICKNESS_COLORS, 'wave': WAVE_COLORS, 'speed': SPEED_COLORS, 'bulk': BULK_COLOR,
                   'vortex': [VORTEX_COLORS[1], VORTEX_COLORS[-1]], 'shape': [VORTEX_SHAPES[1], VORTEX_SHAPES[-1]],
                   'turn': [VORTEX_TURNS[1], VORTEX_TURNS[-1]]},
        'film': {'positions': _b64(scene.positions[nodes] / scale, '<f4'), 'cells': _b64(cells, '<u4'),
                 'corners': int(cells.shape[1]), 'normals': _b64(scene.normals[nodes], '<f4'),
                 'thickness': _b64(scene.thickness[nodes], '<f4'),
                 'mouth': _b64(np.asarray(scene.free_surface)[kept_cells], '<u1')},
        'bodies': [_body(body, scale) for body in scene.bodies],
        'mirrors': [{'axis': 'xyz'[mirror.axis], 'position': float(mirror.position) / scale, 'sign': 1}
                    for mirror in scene.mirrors],
        'flow': None if scene.flow is None else _b64(scene.flow[nodes], '<f4'),
        'vortices': [_vortex(vortex, scale) for vortex in scene.vortices],
        'pins': [{'position': _vector(pin.position, scale), 'radius': float(pin.radius) / scale, 'label': pin.label}
                 for pin in scene.pins],
        'currents': [{'text': current.text, 'quanta': float(current.quanta), 'circulation': float(current.circulation),
                      'center': _vector(current.center, scale), 'radius': float(current.radius) / scale}
                     for current in scene.currents],
        'corners': [{'line': _b64(np.asarray(corner.line) / scale, '<f4'), 'radius': _b64(corner.radius, '<f4'),
                     'foot': _b64(corner.foot, '<f4'), 'sides': _b64(corner.sides, '<f4'),
                     'depth': _b64(corner.depth, '<f4'), 'closed': bool(corner.closed), 'rise': _rise(corner)}
                    for corner in scene.corners],
        'figure_rules': figure_rules(FILM_FIGURE_KEYS), 'figure': figure,
    }
    room = MAX_DATA_BYTES
    data['moving_flow'], used = _moving_flow(scene, nodes, room / 3, notes)
    room -= used
    data['snapshots'], used = _snapshots(scene, nodes, room / 2 if scene.waves else room, notes)
    count = max(1, min(len(scene.waves), int((room - used) // (4 * n))))
    if count < len(scene.waves):
        notes.append(f'The page holds the first {count} of {len(scene.waves)} waves.')
    data['waves'] = [_wave(wave, nodes) for wave in scene.waves[:count]]
    return data


def _rise(corner):
    """base64 (waves, points, 2) of FilmCorner.rise, or None without waves."""
    if corner.rise is None:
        return None
    rise = np.asarray(corner.rise)
    return _b64(np.stack([rise.real, rise.imag], axis=-1), '<f4')


def _vortex(vortex, scale):
    entry = {'position': _vector(vortex.position, scale), 'normal': _vector(vortex.normal),
             'quanta': int(vortex.quanta), 'pinned': bool(vortex.pinned), 'hole': vortex.hole, 'label': vortex.label,
             'path': None, 'held': None}
    if vortex.path is not None:
        entry['path'] = [_vector(point, scale) for point in vortex.path]
        entry['times'] = [float(time) for time in vortex.path_times]
        if vortex.path_held is not None:
            entry['held'] = [int(state) for state in vortex.path_held]
    return entry


def _wave(wave, nodes):
    eta = np.asarray(wave.eta)[nodes]
    parts = _scaled(np.stack([eta.real, eta.imag], axis=1).astype(np.float64))
    return {'number': int(wave.number), 'label': wave.label, 'frequency': float(wave.frequency),
            'q_factor': _finite(wave.q_factor), 'effective_mass': _finite(wave.effective_mass), 'g0': _finite(wave.g0),
            'pattern': wave.pattern, 'direction': int(wave.direction), 'direction_text': wave.direction_text,
            'amplitude': _finite(wave.amplitude), 'amplitude_text': wave.amplitude_text,
            'eta': parts}


def _spread(total, room, each, notes, what):
    """Indices of the stored times that fit into `room` bytes: all, or an even choice with the first and the last."""
    count = max(2, min(total, int(room // each)))
    if count >= total:
        return np.arange(total)
    kept = np.unique(np.round(np.linspace(0, total - 1, count)).astype(int))
    notes.append(f'{len(kept)} of the {total} stored times of {what} are on the page.')
    return kept


def _moving_flow(scene, nodes, room, notes):
    """(page entry or None, bytes) of the flow while vortices move. The page takes the 1/r flow of every vortex
    (`circulation`) out, interpolates the rest in time and adds that flow back where the vortex is."""
    flow = scene.moving_flow
    if flow is None or (scene.snapshots is not None and scene.snapshots.velocity is not None):
        return None, 0
    each = 6 * len(nodes)
    kept = _spread(len(flow.times), room, each, notes, 'the flow')
    return {'times': [float(time) for time in np.asarray(flow.times)[kept]], 'circulation': CIRCULATION_QUANTUM,
            'velocity': _scaled(np.asarray(flow.velocity, dtype=np.float64)[kept][:, nodes]),
            'positions': [[_vector(place) for place in row] for row in
                          np.asarray(flow.positions)[kept] / length_scale(scene.size())[0]],
            'current_quanta': np.asarray(flow.current_quanta)[kept].astype(int).tolist()}, each * len(kept)


def _snapshots(scene, nodes, room, notes):
    """(page entry or None, bytes): the change of thickness from rest, so that int16 keeps the smallest wave."""
    snapshots = scene.snapshots
    if snapshots is None or not len(snapshots.times):
        return None, 0
    moving = snapshots.velocity is not None
    each = len(nodes) * (8 if moving else 2)
    kept = _spread(len(snapshots.times), room, each, notes, 'the film')
    change = np.asarray(snapshots.thickness, dtype=np.float64)[kept][:, nodes] - np.asarray(scene.thickness)[nodes]
    entry = {'times': [float(time) for time in np.asarray(snapshots.times)[kept]], 'change': _scaled(change),
             'velocity': None}
    if moving:
        entry['velocity'] = _scaled(np.asarray(snapshots.velocity, dtype=np.float64)[kept][:, nodes])
    return entry, each * len(kept)


def write_film_viewer(path, scene, title=None, subtitle='', figure=None) -> str:
    """Write the page of a FilmScene; returns the path (.html added when missing). figure: film_figure's."""
    return write_page(path, render_page(TEMPLATE_FILE, DATA_MARKER, film_page_data(scene, title, subtitle, figure)))


def film_viewer_from_results(results, path, key, title=None, figure=None) -> str:
    """Write the page of the film_view result `key` ('physics.film_view') of a Results, live or loaded."""
    film_figure(figure)              # a wrong setting before the scene is made
    result = results.result(key)
    if result.get('kind') != FILM_VIEW_KIND:
        raise KeyError(f'{key!r} is not a {FILM_VIEW_KIND} result')
    return write_film_viewer(path, FilmScene.from_arrays(result['scene']), title=title,
                             subtitle=f"{key.partition('.')[0]} (open_sol)", figure=figure)
