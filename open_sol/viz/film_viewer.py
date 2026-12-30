"""Self-contained HTML page of a helium film (film_scene.FilmScene): the free surface as a lit translucent liquid on its
solid, coloured by thickness, by the moving wave or by the speed of the flow, with vortices, persistent currents and
particles that drift with the flow.

`write_film_viewer` packs a scene into `film_viewer.html` (hand-written WebGL2, no network); `film_viewer_from_results`
reads it from an api.Results, saved or live. What the page exaggerates or adds as a symbol it says in
the picture and in its 'About this picture' list."""
import base64
import math

import numpy as np

from ..core.constants import K_B
from .film_figure import BRIGHT, SHORT_WAY, TRAP_RANGE
from .film_scene import (BULK_COLOR, ENERGY_BELOW, ENERGY_COLORS, LIGHT_COLOR, MASS_NOTE, SPEED_COLORS,
                         THICKNESS_COLORS, VORTEX_COLORS, VORTEX_SHAPES, VORTEX_TURNS, WARMTH_COLORS, WAVE_COLORS,
                         FilmScene)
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
VIEW_CHOICES = {'show': ('thickness', 'wave', 'speed', 'energy', 'temperature', 'signal'),
                'print': (8, 17)}      # PNG width [cm]
VIEW_RANGES = {'wave': (1, 1e6), 'azimuth': (-360.0, 360.0), 'elevation': (-89.0, 89.0), 'zoom': (0.05, 50.0),
               'film_height': (1.0, 1e12), 'wave_height': (0.0, 1.0), 'cut': (0.0, 270.0), 'time': (0.0, 1e6),
               'phase': (0.0, 360.0), 'trap': (0, 1e6)}     # trap: its row in FilmScene.traps from 1; 0: the whole film
VIEW_SWITCHES = ('vortices', 'flow', 'mirror', 'solid', 'axes', 'contours', 'corner', 'traps', 'playing')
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
    if cells.shape[1] == 3 and len(positions) > MAX_FILM_NODES and not body.whole:
        kept, cells, _ = _thinned(positions, cells, _cell_normals(positions, cells), MAX_FILM_NODES)
        positions, edges = positions[kept], edges[:0]                          # the page finds the sharp edges again
    return {'name': body.name, 'material': body.material, 'color': body.color, 'helium': body.kind == 'helium',
            'coated': bool(body.coated), 'whole': bool(body.whole), 'corners': int(cells.shape[1]),
            'positions': _b64(positions / scale, '<f4'),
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
    if view.get('show') == 'temperature' and (scene.snapshots is None or scene.snapshots.temperature is None):
        raise ValueError("view setting show = 'temperature': the film has no run in time with a heat_signal")
    if view.get('show') == 'energy' and not scene.traps:
        raise ValueError("view setting show = 'energy': the film has no traps for vortices")
    if view.get('show') == 'signal' and not any(
            'wave' not in view or view['wave'] in signal.waves for signal in scene.vortex_signals):
        raise ValueError("view setting show = 'signal': the film has no vortex_signal" + (
            f" of wave {view['wave']}" if scene.vortex_signals else ' (planar films with a vortex_splitting feature)'))
    if view.get('trap', 0) > len(scene.traps) or view.get('trap', 0) != int(view.get('trap', 0)):
        raise ValueError(f"view setting trap = {view['trap']!r}: the film has {len(scene.traps)} traps")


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
        'colors': {'thickness': THICKNESS_COLORS, 'wave': WAVE_COLORS, 'speed': SPEED_COLORS,
                   'temperature': WARMTH_COLORS, 'signal': WAVE_COLORS, 'bulk': BULK_COLOR,
                   'vortex': [VORTEX_COLORS[1], VORTEX_COLORS[-1]], 'shape': [VORTEX_SHAPES[1], VORTEX_SHAPES[-1]],
                   'turn': [VORTEX_TURNS[1], VORTEX_TURNS[-1]], 'energy': ENERGY_COLORS,
                   'energy_below': ENERGY_BELOW, 'light': LIGHT_COLOR},
        'film': {'positions': _b64(scene.positions[nodes] / scale, '<f4'), 'cells': _b64(cells, '<u4'),
                 'corners': int(cells.shape[1]), 'normals': _b64(scene.normals[nodes], '<f4'),
                 'thickness': _b64(scene.thickness[nodes], '<f4'),
                 'mouth': _b64(np.asarray(scene.free_surface)[kept_cells], '<u1')},
        'bodies': [_body(body, scale) for body in scene.bodies], 'solid': _solid(scene, nodes),
        'mirrors': [{'axis': 'xyz'[mirror.axis], 'position': float(mirror.position) / scale, 'sign': 1}
                    for mirror in scene.mirrors],
        'flow': None if scene.flow is None else _b64(scene.flow[nodes], '<f4'),
        'vortices': [_vortex(vortex, scene, scale) for vortex in scene.vortices],
        'pins': [{'position': _vector(pin.position, scale), 'radius': float(pin.radius) / scale, 'label': pin.label,
                  'normal': None if pin.normal is None else _vector(pin.normal)}
                 for pin in scene.pins],
        'currents': [{'text': current.text, 'quanta': float(current.quanta), 'circulation': float(current.circulation),
                      'center': _vector(current.center, scale), 'radius': float(current.radius) / scale}
                     for current in scene.currents],
        'corners': [{'line': _b64(np.asarray(corner.line) / scale, '<f4'), 'radius': _b64(corner.radius, '<f4'),
                     'foot': _b64(corner.foot, '<f4'), 'sides': _b64(corner.sides, '<f4'),
                     'depth': _b64(corner.depth, '<f4'), 'closed': bool(corner.closed), 'rise': _rise(corner)}
                    for corner in scene.corners],
        **_traps(scene, nodes, scale), 'signals': [
            {'waves': [int(number) for number in signal.waves], 'frequency': float(signal.frequency),
             'hertz': _b64(np.asarray(signal.splitting)[nodes], '<f4')} for signal in scene.vortex_signals],
        'window': _window(scene, scale),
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
    if data['solid'] is not None:
        sizes = _solid_sizes(scene)
        for entry, wave in zip(data['waves'], scene.waves):
            moved = np.asarray(wave.solid_amplitudes) * sizes
            entry['solid'] = [moved.real.tolist(), moved.imag.tolist()]
    return data


def _rise(corner):
    """base64 (waves, points, 2) of FilmCorner.rise, or None without waves."""
    if corner.rise is None:
        return None
    rise = np.asarray(corner.rise)
    return _b64(np.stack([rise.real, rise.imag], axis=-1), '<f4')


def _traps(scene, nodes, scale):
    """Entries 'energies' (a map per sense: energy of a vortex over its place [K] above that in the deepest trap),
    'traps', 'light' (|E|^2 over its largest value) and what goes with them; empty without traps."""
    maps, energies, places = [], [], scene.positions
    for energy in scene.vortex_energies:
        own = [trap for trap in scene.traps if trap.sense == energy.sense]
        if not own:
            continue
        kelvin = (np.asarray(energy.energy, dtype=np.float64) - energy.bottom) / K_B
        depth, lowest = max(trap.depth_kelvin for trap in own), 0.0
        for trap in own:                       # a trap of the map may lie a little below the one of the table
            away = np.linalg.norm(places - trap.position, axis=1)
            near = kelvin[away <= max(0.5 * np.linalg.norm(trap.pass_position - trap.position), away.min())]
            lowest = np.fmin(lowest, np.fmin.reduce(near))
        maps.append(energy)
        energies.append({'sense': int(energy.sense), 'kelvin': _b64(np.nan_to_num(kelvin[nodes], nan=-1e9), '<f4'),
                         'limits': [float(lowest) - 0.02 * depth, TRAP_RANGE * depth],
                         'known': bool(np.isfinite(kelvin).all()),
                         'notes': [note for note in energy.notes if 'listed' not in note]})       # the page marks all
    traps = []
    for trap in scene.traps:
        energy, heat = scene.energy_of(trap), trap.depth_over_heat
        traps.append({'position': _vector(trap.position, scale), 'pass': _vector(trap.pass_position, scale),
                      'depth': trap.depth_kelvin, 'over_heat': _finite(heat), 'temperature': float(trap.temperature),
                      'sense': int(trap.sense), 'number': int(trap.number), 'way_out': trap.way_out,
                      'text': scene.holding_text(trap), 'map': next(i for i, own in enumerate(maps) if own is energy),
                      'pass_level': (scene.pass_energy(trap) - energy.bottom) / K_B})
    return {'energies': energies, 'traps': traps, 'bright': BRIGHT,
            'light': None if scene.light is None or not traps else _b64(np.asarray(scene.light)[nodes], '<f4'),
            'light_heating_left_out': bool(scene.light_heating_left_out)}


def _window(scene, scale):
    """{'middle', 'half'} of the part of a planar film in which its vortices move, with the traps they end in; None when
    they go far (SHORT_WAY)."""
    ways = [(vortex, np.asarray(vortex.path)) for vortex in scene.vortices if vortex.path is not None]
    ways = [(vortex, way[np.isfinite(way).all(axis=1)]) for vortex, way in ways]
    shown = [way for _, way in ways if len(way)]
    if scene.kind != 'planar' or not shown:
        return None
    for vortex, way in ways:
        trap = scene.trap_holding(way[-1], vortex.quanta) if len(way) else None
        if trap is not None:
            shown.append(np.stack([trap.position, trap.pass_position]))
    shown = np.concatenate(shown)
    half = 0.8 * float(np.ptp(shown, axis=0).max())
    if not 0.0 < half < 0.5 * SHORT_WAY * scene.size():
        return None
    return {'middle': _vector(0.5 * (shown.min(axis=0) + shown.max(axis=0)), scale), 'half': half / scale}


def _vortex(vortex, scene, scale):
    """A free vortex says which trap it is in: 'trap' at rest, 'traps' along its path (row of the traps or None)."""
    def trap_at(place):
        trap = scene.trap_holding(place, vortex.quanta) if scene.traps else None
        return next((row for row, own in enumerate(scene.traps) if own is trap), None)

    entry = {'position': _vector(vortex.position, scale), 'normal': _vector(vortex.normal),
             'quanta': int(vortex.quanta), 'pinned': bool(vortex.pinned), 'hole': vortex.hole, 'label': vortex.label,
             'path': None, 'held': None, 'gap': None, 'trap': trap_at(vortex.position)}
    if vortex.path is not None:
        entry['path'] = [_vector(point, scale) for point in vortex.path]
        entry['times'] = [float(time) for time in vortex.path_times]
        entry['traps'] = [trap_at(point) for point in vortex.path] if scene.traps else None
        if vortex.path_held is not None:
            entry['held'] = [int(state) for state in vortex.path_held]
        if vortex.path_gap is not None:
            entry['gap'] = [int(gap) for gap in vortex.path_gap]
    return entry


def _solid_sizes(scene) -> np.ndarray:
    """(s,) largest displacement of every solid_shapes per unit amplitude."""
    return np.maximum(np.linalg.norm(scene.solid_shapes, axis=2).max(axis=1), 1e-300)


def _solid(scene, nodes):
    """The vibrations of a solid that moves with the film, each with the largest displacement 1: 'shapes' (modes, film
    nodes and then nodes of the whole bodies, 3); None where it does not move."""
    if scene.solid_shapes is None:
        return None
    shapes = np.asarray(scene.solid_shapes, dtype=np.float64) / _solid_sizes(scene)[:, None, None]
    kept = np.concatenate([nodes, np.arange(len(scene.positions), shapes.shape[1])])
    return {'modes': len(shapes), 'shapes': _scaled(shapes[:, kept])}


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
    moving, warm = snapshots.velocity is not None, snapshots.temperature is not None
    each = len(nodes) * (2 + 6 * moving + 2 * warm)
    kept = _spread(len(snapshots.times), room, each, notes, 'the film')
    change = np.asarray(snapshots.thickness, dtype=np.float64)[kept][:, nodes] - np.asarray(scene.thickness)[nodes]
    entry = {'times': [float(time) for time in np.asarray(snapshots.times)[kept]], 'change': _scaled(change),
             'velocity': None, 'temperature': None, 'solid': None if scene.solid_shapes is None else
             (np.asarray(snapshots.solid_amplitudes)[kept] * _solid_sizes(scene)).tolist()}
    if moving:
        entry['velocity'] = _scaled(np.asarray(snapshots.velocity, dtype=np.float64)[kept][:, nodes])
    if warm:
        entry['temperature'] = _scaled(np.asarray(snapshots.temperature, dtype=np.float64)[kept][:, nodes])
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
