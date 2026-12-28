"""The vortices and hole currents that one run leaves and another one starts from: the text of the file a vortex_motion
writes into its run folder, how it is read and checked, and how it is laid onto a flat film with another mesh, onto the
top of a round body or onto a flat face of a 3D one. Host numpy."""
# File <feature>.vortices.json, all in SI units and places of the drawing [m]:
#   format, format_version, title, physics, feature, study: of the run that left them;  time [s]: when
#   film      box [x0, y0, x1, y1], area, temperature [K] of the setting, thickness (its mean, at rest without the flow)
#   edges     every closed edge line: kind 'hole' | 'outer_edge', x, y (middle), area, for a hole number and quanta
#   vortices  number, x, y, quantum_number, held 'free' | 'surface' | 'site', site [x, y] of the last, edge: position in
#             `edges` (from 0) of the line that released it, null for others
#   instants  times, edge_quanta (one number per edge line), vortices (rows number, x, y, quantum_number, held, edge as
#             above, a site as its position in `sites`), sites; left_out: how many recorded instants are missing between
#   taken_from  file, sha256;  asked_time: the one wanted of it (absent: the end). Only in the copy that the run which
#             starts from it keeps (<feature>.start.json), which has no instants
# Files written before instants, temperature and thickness were added lack them.
# The numbers of holes, edges and sites follow the mesh and the order of features: only places tell which is which.
# A file without taken_from counts only beside the summary.json of its run, which says whether the run got to its end.
# Not in the file: the waves, the energies booked, the state of random numbers, the rests of vortices shaken on sites.
import hashlib
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from .vortex_pinning import FREE, SURFACE

FORMAT, FORMAT_VERSION = 'open_sol.vortices', 1
LEFT_SUFFIX, COPY_SUFFIX = '.vortices.json', '.start.json'
SUMMARY = 'summary.json'
HELD_FREE, HELD_SURFACE, HELD_SITE = 'free', 'surface', 'site'
SAME_AREA, SAME_PLACE = 0.1, 0.1       # relative: areas inside edge lines, places over the radius of such a disk
SAME_FILM = 0.05                       # relative: area of the film, its box over its own size; its mean thickness
SAME_AXIS = 0.01                       # x the radius: axis of a round body from the middle of the flat film
SAME_TEMPERATURE = 0.01                # relative
KEPT_ROWS = 20_000                     # vortices of all instants together: beyond, every 2nd, 4th .. instant is kept


@dataclass(eq=False)
class VortexStart:
    """A read file: path, digest (sha256 of its bytes), state (the file as a dict), positions (n, 2) [m], quanta (n,)
    and numbers (n,) there, taken_from: what a copy says of its source (None: a file of the run itself)."""
    path: str
    digest: str
    state: dict
    positions: np.ndarray
    quanta: np.ndarray
    numbers: list
    taken_from: dict | None

    def text(self) -> str:
        """What is taken from where, in one sentence."""
        state = self.state
        around = [edge['quanta'] for edge in state['edges'] if edge['kind'] == 'hole' and edge['quanta']]
        currents = (f'currents around {len(around)} hole(s) with {sum(around):+d} quanta together' if around else
                    'no current around a hole')
        asked = state.get('asked_time')
        when = ('' if asked is None or asked == state['time'] else
                f', the recorded instant nearest to the {asked:.6g} s asked for')
        return (f"{len(self.quanta)} vortices with {int(self.quanta.sum()):+d} quanta together and {currents}, as "
                f"'{state['title']}' left them after {state['time']:.6g} s{when} ({self.path}, sha256 "
                f'{self.digest[:12]})')

    def copy_text(self) -> str:
        """Text of the copy a run keeps of its start."""
        return _dumped({**self.state, 'taken_from': self.source})

    @property
    def source(self) -> dict:
        """file and sha256 of the first file, which the run itself wrote."""
        return self.taken_from or {'file': self.path, 'sha256': self.digest}


class _NoInstant(ValueError):
    """The time asked for is not in the file."""


def _dumped(state) -> str:
    return json.dumps(state, indent=1, allow_nan=False) + '\n'


# ---- write ----
def _instants(history, edges, sites) -> dict:
    """Header; history: a VortexHistory."""
    step, total = 1, sum(history.numbers)
    while total > KEPT_ROWS * step:
        step *= 2
    count = len(history.times)
    kept = list(range(count - 1, -1, -step))[::-1]                      # the end is one of them
    holes = [int(hole) for hole in edges.hole_of_loop]
    states = {FREE: HELD_FREE, SURFACE: HELD_SURFACE}
    rows = []
    for index in kept:
        places, held, quanta = history.positions[index], history.held[index], history.quanta_at(history.times[index])
        rows.append([[number + 1, *places[number].tolist(), int(quanta[number]),
                      states.get(int(held[number]), int(held[number])), history.edge_of.get(number + 1)]
                     for number in np.flatnonzero(np.isfinite(places[:, 0])).tolist()])
    return {'times': [history.times[index] for index in kept], 'left_out': count - len(kept),
            'edge_quanta': [[0 if hole < 0 else int(history.hole_quanta[index][hole]) for hole in holes]
                            for index in kept],
            'vortices': rows, 'sites': [] if sites is None else sites.positions.tolist()}


def left_text(vortices, edges, sites, time, *, temperature=None, thickness=None, history=None, **run) -> str:
    """Text of the file for a VortexArray at a time [s] on the film of FilmEdges; sites: PinSites or None; temperature
    [K] and mean thickness [m] of the film; history: the VortexHistory that led there; run: title, physics, feature,
    study."""
    lines = []
    for loop, (middle, area) in enumerate(zip(edges.loop_middles(), edges.areas)):
        hole = int(edges.hole_of_loop[loop])
        lines.append({'kind': 'outer_edge' if hole < 0 else 'hole', 'x': float(middle[0]), 'y': float(middle[1]),
                      'area': abs(float(area)), 'number': None if hole < 0 else hole + 1,
                      'quanta': 0 if hole < 0 else int(vortices.hole_quanta[hole])})
    rows = []
    for index, held in enumerate(vortices.held.tolist()):
        origin = int(vortices.origins[index])
        rows.append({'number': int(vortices.numbers[index]), 'x': float(vortices.positions[index, 0]),
                     'y': float(vortices.positions[index, 1]), 'quantum_number': int(vortices.quanta[index]),
                     'held': {FREE: HELD_FREE, SURFACE: HELD_SURFACE}.get(held, HELD_SITE),
                     'site': sites.positions[held].tolist() if held >= 0 else None,
                     'edge': None if origin < 0 else origin})
    points = edges.space.dof_points
    film = {'box': [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()], 'area': float(edges.space.area),
            'temperature': temperature, 'thickness': thickness}
    text = _dumped({'format': FORMAT, 'format_version': FORMAT_VERSION, **run, 'time': float(time), 'film': film,
                    'edges': lines, 'vortices': rows})
    if history is None:
        return text
    kept = json.dumps(_instants(history, edges, sites), separators=(',', ':'), allow_nan=False)       # one line
    return f'{text.rstrip()[:-1].rstrip()},\n "instants": {kept}\n}}\n'


# ---- read ----
def _summary_problem(folder, file) -> str:
    """Why a run folder (its file, None: any) gives no start; '' for nothing."""
    path = os.path.join(folder, SUMMARY)
    if not os.path.isfile(path):
        return (f'{folder} has no {SUMMARY}: that run has not finished, or this is no run folder. Give the folder of a '
                'completed run (a file copied out of it loses the proof that the run finished)')
    try:
        with open(path, encoding='utf-8') as stream:
            summary = json.load(stream)
        status, listed = summary.get('status'), (summary.get('files') or {}).get('exports') or []
    except (OSError, ValueError, AttributeError) as error:
        return f'{path} cannot be read: {error}'
    if status != 'completed':
        return (f"the run in {folder} ended as '{status}', not 'completed': where its vortices are is not the state it "
                'was meant to reach. Run it to its end')
    if summary.get('sweep') or summary.get('parameter_study'):
        return (f'{folder} holds a sweep or a parameter study, whose file belongs to one of its values only: run the '
                'value you want by itself')
    if file is not None and file not in listed:
        return f'{file} is not among the files that the run in {folder} wrote: run that model again'
    return ''


def _file_in(folder) -> str:
    """The vortices file of a run folder."""
    problem = _summary_problem(folder, None)
    if problem:
        raise ValueError(problem)
    with open(os.path.join(folder, SUMMARY), encoding='utf-8') as stream:
        found = [name for name in json.load(stream)['files'].get('exports') or [] if name.endswith(LEFT_SUFFIX)]
    if not found:
        raise ValueError(f'the run in {folder} left no vortices: only a run with a vortex_motion feature on a planar '
                         f'film writes them (<feature>{LEFT_SUFFIX})')
    if len(found) > 1:
        raise ValueError(f"the run in {folder} moved the vortices of {len(found)} films: give one of the files "
                         f"{', '.join(found)} instead of the folder")
    return os.path.join(folder, found[0])


def _state_at(state, time) -> dict:
    """The content of a file without its instants: at a time [s] of that run (None: as it ended); _NoInstant."""
    kept, state = state.get('instants'), {name: value for name, value in state.items() if name != 'instants'}
    if state.get('taken_from') is not None:                      # a copy: made for one time
        if time == state.get('asked_time') or time in (None, state['time']):
            return state
        raise _NoInstant(f"it is the copy a run kept of its start and holds the state after {state['time']:.6g} s "
                         f"only: leave time empty, or give the folder of '{state['title']}' itself")
    if time is None or time == state['time']:
        return state
    if not kept:
        raise _NoInstant(f"it holds the end after {state['time']:.6g} s only: an earlier version of the program wrote "
                         'it. Run that model again, or leave time empty')
    times = np.array(kept['times'], dtype=np.float64)
    if not times[0] <= time <= times[-1]:
        raise _NoInstant(f'that run recorded its vortices from {times[0]:.6g} to {times[-1]:.6g} s, not at '
                         f'{time:.6g} s: give a time between, or leave it empty for the end')
    index = int(np.argmin(np.abs(times - time)))
    rows = [{'number': number, 'x': x, 'y': y, 'quantum_number': quanta,
             'held': held if isinstance(held, str) else HELD_SITE,
             'site': None if isinstance(held, str) else kept['sites'][held], 'edge': edge}
            for number, x, y, quanta, held, edge in kept['vortices'][index]]
    return {**state, 'time': float(times[index]), 'asked_time': float(time), 'vortices': rows,
            'edges': [{**line, 'quanta': quanta}
                      for line, quanta in zip(state['edges'], kept['edge_quanta'][index], strict=True)]}


def read_start(path, time=None) -> VortexStart:
    """The start in a run folder or file, at the recorded instant nearest to a time [s] of that run (None: its end);
    ValueError that says what is wrong with it."""
    if not os.path.exists(path):
        raise ValueError(f'{path} does not exist: give the folder of an earlier run')
    path = _file_in(path) if os.path.isdir(path) else path
    try:
        with open(path, 'rb') as stream:
            data = stream.read()
        state = json.loads(data.decode('utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'{path} cannot be read as a file of vortices: {error}') from error
    if not isinstance(state, dict) or state.get('format') != FORMAT:
        raise ValueError(f'{path} is no file of vortices: give the folder of a run with a vortex_motion feature, or '
                         f'the file <feature>{LEFT_SUFFIX} in it')
    if state.get('format_version') != FORMAT_VERSION:
        raise ValueError(f"{path} has the format version {state.get('format_version')}, this program reads "
                         f'{FORMAT_VERSION}: run that model again')
    if not state.get('taken_from'):
        problem = _summary_problem(os.path.dirname(path), os.path.basename(path))
        if problem:
            raise ValueError(problem)
    try:
        state = _state_at(state, None if time is None else float(time))
        rows = state['vortices']
        positions = np.array([[row['x'], row['y']] for row in rows], dtype=np.float64).reshape(-1, 2)
        start = VortexStart(path, hashlib.sha256(data).hexdigest(), state, positions,
                            np.array([row['quantum_number'] for row in rows], dtype=np.int64),
                            [int(row['number']) for row in rows], state.get('taken_from'))
        for edge in state['edges']:
            float(edge['x'] + edge['y'] + edge['area']), int(edge['quanta']), edge['kind']
        for row in rows:
            if row['held'] not in (HELD_FREE, HELD_SURFACE, HELD_SITE) or (row['held'] == HELD_SITE
                                                                           and len(row['site']) != 2):
                raise ValueError(f"vortex {row['number']} is held by {row['held']!r}")
            if row['edge'] is not None and not 0 <= row['edge'] < len(state['edges']):
                raise ValueError(f"vortex {row['number']} comes from an edge that is not listed")
        if not np.isfinite(positions).all() or not start.quanta.all():
            raise ValueError('a vortex without a place or without quanta')
        float(state['film']['area']), [float(value) for value in state['film']['box']], start.text()
    except _NoInstant as error:
        raise ValueError(f'{path}, time {time:.6g} s: {error}' if time is not None else f'{path}: {error}') from None
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError(f'{path} is damaged ({type(error).__name__}: {error}): run that model again') from error
    return start


# ---- lay onto a film ----
def film_mismatch(start, temperature, thickness, whole=None) -> str:
    """How the film [K, mean m] differs from that of the earlier run; '' where it fits or the file does not say.
    whole: mean [m] over all of a film whose `thickness` is that of the face on which the flat one lies."""
    film, parts = start.state['film'], []
    there = film.get('temperature')
    if there is not None and abs(temperature - there) > SAME_TEMPERATURE * there:
        parts.append(f'its helium had {there:.6g} K, this one has {temperature:.6g} K')
    there = film.get('thickness')
    if there is not None and abs(thickness - there) > SAME_FILM * there:
        here = f'this one is {thickness:.4g} m' if whole is None else (
            f'on the face of the same shape this one is {thickness:.4g} m. mean_thickness counts the whole surface, '
            f'{whole:.4g} m here, and a sharp edge is thinner than a face: about {whole * there / thickness:.3g} m '
            'gives both faces the same')
        parts.append(f'its film was {there:.4g} m thick on average, {here}')
    return ' and '.join(parts)


def film_note(start) -> list:
    """What nobody could compare."""
    film = start.state['film']
    missing = [name for name in ('temperature', 'thickness') if film.get(name) is None]
    return [] if not missing else [f"the file does not say the {' and the '.join(missing)} of its film (an earlier "
                                   'version of the program wrote it): they were not compared with this model']


def free_note(start) -> list:
    """What holds the vortices, for a model that keeps them where they are; that there are none."""
    if not len(start.quanta):
        return ['that run left no vortex' + ('' if any(line['quanta'] for line in start.state['edges']) else
                                             ' and no current: this film is at rest')]
    free = sum(row['held'] == HELD_FREE for row in start.state['vortices'])
    return [f'{free} of {len(start.quanta)} vortices were held by nothing then. Here all stay where they were at that '
            'instant'] if free else []


@dataclass(frozen=True, eq=False)
class RoundStart:
    """A flat round film seen from its axis: radii (n,) [m] of its vortices, outer and inner radius [m] (0: no hole),
    quanta around the hole, axis (2,) [m] in its drawing."""
    radii: np.ndarray
    outer: float
    inner: float
    hole_quanta: int
    axis: np.ndarray


def round_start(start, axis_position, name) -> RoundStart:
    """A VortexStart as a round body sees it; axis_position: (x, y) [m] of the axis in the flat drawing (None: the
    middle of its outer edge). ValueError naming `name` where that film is not round about it."""
    source, lines = f"the film of '{start.state['title']}'", start.state['edges']
    rims = [line for line in lines if line['kind'] == 'outer_edge']
    if len(rims) != 1:
        raise ValueError(f'{name}: {source} has {len(rims)} separate parts, a round body has one round face: '
                         'use superfluid_film_3d')
    middle, outer = np.array([rims[0]['x'], rims[0]['y']]), math.sqrt(rims[0]['area'] / math.pi)
    box = np.array(start.state['film']['box'])
    reach = np.abs(np.concatenate([middle - box[:2], box[2:] - middle]) - outer).max()
    if reach > SAME_FILM * outer:
        raise ValueError(f'{name}: {source} is not round: its outer edge lies up to {reach:.3g} m off a circle of the '
                         f'radius {outer:.4g} m with the same area (half a disk counts too: draw the whole one). Use '
                         'superfluid_film_3d for other shapes')
    axis = middle if axis_position is None else np.asarray(axis_position, dtype=np.float64)
    if np.linalg.norm(axis - middle) > SAME_AXIS * outer:
        raise ValueError(f'{name}: axis_position ({axis[0]:.6g}, {axis[1]:.6g}) m is not the middle of {source}, '
                         f'({middle[0]:.6g}, {middle[1]:.6g}) m: give that, or leave it empty')
    holes, inner, quanta = [line for line in lines if line['kind'] == 'hole'], 0.0, 0
    for line in holes:
        radius = math.sqrt(line['area'] / math.pi)
        away = math.hypot(line['x'] - axis[0], line['y'] - axis[1])
        if len(holes) > 1 or away > SAME_PLACE * radius:
            raise ValueError(f"{name}: {source} has a hole at ({line['x']:.6g}, {line['y']:.6g}) m, {away:.3g} m from "
                             'the axis: such a film is not round. Use superfluid_film_3d')
        inner, quanta = radius, int(line['quanta'])
    return RoundStart(np.linalg.norm(start.positions - axis, axis=1), outer, inner, quanta, axis)


def same_place(line, middle, area) -> bool:
    """Whether a hole with this middle (2,) and area is the one of a line of the file."""
    radius = math.sqrt(line['area'] / math.pi)
    return (math.hypot(line['x'] - middle[0], line['y'] - middle[1]) < SAME_PLACE * radius
            and abs(area / line['area'] - 1.0) < SAME_AREA)


def place_start(start, edges, name) -> tuple:
    """(quanta of the holes (h,), number of the edge line of the film for every line of the file) of a VortexStart on
    FilmEdges; ValueError naming `name` where the film is another one."""
    film, points, source = start.state['film'], edges.space.dof_points, f"the film of '{start.state['title']}'"
    box, own = np.array(film['box']), np.concatenate([points.min(axis=0), points.max(axis=0)])
    size = float(max(own[2] - own[0], own[3] - own[1]))
    miss = float(np.abs(box - own).max())
    if miss > SAME_FILM * size or abs(film['area'] - edges.space.area) > SAME_FILM * edges.space.area:
        raise ValueError(f'{name}: this film is not {source}: area {edges.space.area:.4g} m^2 against '
                         f"{film['area']:.4g} m^2, outer limits up to {miss:.3g} m apart. The mesh may differ, not the "
                         'drawing: give both models the same film')
    lines, kinds = start.state['edges'], np.where(edges.hole_of_loop >= 0, 'hole', 'outer_edge')
    middles, areas, places = edges.loop_middles(), np.abs(edges.areas), np.full(len(lines), -1)
    for kind in ('hole', 'outer_edge'):
        there, here = [index for index, line in enumerate(lines) if line['kind'] == kind], np.flatnonzero(kinds == kind)
        what = 'hole(s)' if kind == 'hole' else 'separate film part(s)'
        if len(there) != len(here):
            raise ValueError(f'{name}: {source} has {len(there)} {what}, this one {len(here)}: give both models the '
                             'same drawing')
        for index in there:
            line = lines[index]
            radius = math.sqrt(line['area'] / math.pi)
            away = np.linalg.norm(middles[here] - [line['x'], line['y']], axis=1) / radius
            fits = here[(away < SAME_PLACE) & (np.abs(areas[here] / line['area'] - 1.0) < SAME_AREA)]
            if len(fits) != 1:
                raise ValueError(f"{name}: no {'hole' if kind == 'hole' else 'outer edge'} of this film lies where "
                                 f"{source} has one, around ({line['x']:.6g}, {line['y']:.6g}) m with "
                                 f"{line['area']:.4g} m^2 inside: "
                                 'give both models the same drawing')
            places[index] = fits[0]
    hole_quanta = np.zeros(len(edges.holes), dtype=np.int64)
    for line, loop in zip(lines, places):
        if line['kind'] == 'hole':
            hole_quanta[edges.hole_of_loop[loop]] = line['quanta']
    off = np.flatnonzero(edges.locate(start.positions)[0] < 0) if len(start.quanta) else ()
    if len(off):
        x, y = start.positions[off[0]]
        raise ValueError(f'{name}: vortex {start.numbers[off[0]]} of {source} at ({x:.6g}, {y:.6g}) m does not lie on '
                         'this film: give both models the same drawing; at a round edge finer elements help too')
    return hole_quanta, places


def held_states(start, sites, rough, name, moving) -> tuple:
    """((n,) FREE, SURFACE or the position in `sites` (.position, .radius) that holds each vortex of a VortexStart,
    notes); rough: this film has a rough surface. What held a vortex and is missing here: ValueError naming `name` when the
    vortices are moving, else a note."""
    held, users, missing = np.full(len(start.quanta), FREE, dtype=np.int64), {}, []
    title = start.state['title']
    for index, row in enumerate(start.state['vortices']):
        if row['held'] == HELD_SURFACE:
            if rough:
                held[index] = SURFACE
            else:
                missing.append((row['number'], 'a rough surface', 'surface_pinning feature'))
        elif row['held'] == HELD_SITE:
            x, y = row['site']
            fits = [number for number, site in enumerate(sites)
                    if np.linalg.norm(site.position - [x, y]) < SAME_PLACE * site.radius]
            if not fits:
                missing.append((row['number'], f'a pinning site at ({x:.6g}, {y:.6g}) m', 'pin_site features'))
                continue
            if fits[0] in users:
                raise ValueError(f"{name}: one pinning site would hold the vortices {users[fits[0]]} and "
                                 f"{row['number']} of '{title}': draw the sites as in that model")
            held[index], users[fits[0]] = fits[0], row['number']
    if not missing:
        return held, []
    number, what, feature = missing[0]
    more = f' ({len(missing)} vortices are concerned)' if missing[1:] else ''
    text = (f"{what} held vortex {number} of '{title}'{more}"
            ', and this film has none there')
    if moving:
        raise ValueError(f'{name}: {text}: add the {feature} of that model')
    return held, [f'{text}. Nothing moves here, so this changes nothing']
