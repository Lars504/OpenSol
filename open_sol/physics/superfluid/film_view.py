"""The picture of a solved film: core.film_scene.FilmScene of any film solver (strip, plane, outline, faces of a 3D
solid) with its thickness, waves, stored states of a run in time, flow, vortices, helium in corners and holes, and the
solid. Host numpy; nothing is solved here."""
# Places are the film's own dofs, a quadratic element in halves (curves) or four triangles. An outline goes from the
# drawing (x, y) to (r, 0, z) with r = x - axis, its arc components (s, phi) to (radial, azimuthal, axial). Lift
# directions v solve n_i . v = 1 for the faces i around a dof (least squares with the shares N^2 dA of the faces): the
# surfaces lifted by h on both sides of an edge then meet. Directions that the faces hardly tell apart are left out. A
# dof on a mirror plane counts the images of its faces too.
# Velocities are averages of v_s = grad phi around each dof (FilmSpace.nodal_average); on the rim of a full hole of
# the faces.
import math
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.constants import K_B
from ...core.film_scene import (ABSENT, NOT_DRAWN, NOT_JOINED, ROUGH, ROUGH_ROUND, FilmBody, FilmCorner, FilmCurrent,
                                FilmMirror, FilmMovingFlow, FilmPin, FilmScene, FilmSnapshots, FilmTrap, FilmVortex, FilmVortexEnergy, FilmVortexSignal,
                                FilmWave,
                                wave_direction)
from ...core.solver_base import ResultNotSolved
from .laws import CIRCULATION_QUANTUM
from .vortex_motion_surface import RIM_HELD
from .vortex_pinning import FREE, SURFACE

KINDS = {'line': 'strip', 'planar': 'planar', 'outline': 'outline', 'surface': 'surface'}
MAX_BYTES = 64e6               # of waves, and of the stored states of a run in time; what is left out: a note
FEWEST_STATES, MOST_STATES = 24, 240
PATH_POINTS = 400              # kept places along the path of one vortex ..
TURN_POINTS, MOST_POINTS = 8, 4000       # .. more where it circles: per turn, and at most of all vortices together
ARC_STEP = math.pi / 18.0      # [rad] around the axis between two drawn places on a round body
WIDEST_TURN = 0.5 * math.pi    # [rad] of a vortex between two drawn places: beyond it no line joins them
SHORT_STEP = 0.01              # x the size of the model: steps that are joined up to half a turn
MOVING_BYTES = 24e6            # of the flow while vortices move, kept at
FEWEST_FLOWS, MOST_FLOWS = 4, 32
LONGEST_LIFT = 2.0             # length of a lift direction (a corner of three walls: 3^(1/2))
SAME_FACE = 0.02               # eigenvalue of sum n n^T against the largest: below, the faces are one (16 deg)
SHARP_EDGE = 30.0              # [deg] turn between two faces of a body that is drawn as an edge
_AROUND = 96                                 # pieces of a solid of a planar film that is turned around its axis
SOLID_COLORS = ('#b9b4ab', '#cfc8b8', '#9c978f', '#d9d4ca', '#a8a294')
HELIUM_COLOR = '#a9cdf5'


# ---- frames ----
def _axis(solver) -> float:
    return float(solver.mesh.window[0]) if solver.static_space.kind == 'outline' else 0.0


def _placed(kind, points, axis=0.0) -> np.ndarray:
    """(.., 3) scene places of drawing places (.., d)."""
    result = np.zeros(points.shape[:-1] + (3,))
    if kind == 'outline':
        result[..., 0], result[..., 2] = points[..., 0] - axis, points[..., 1]
    else:
        result[..., :points.shape[-1]] = points
    return result


def _directions(space, vectors) -> np.ndarray:
    """(m, q, 3) of vectors (m, q, c) in the components gradient_names."""
    if space.kind == 'outline':                          # arc direction t = (-n_z, n_r) for the outward n
        along, normals = vectors[..., 0], space.normals
        return np.stack([-normals[..., 1] * along, vectors[..., 1], normals[..., 0] * along], axis=-1)
    result = np.zeros(vectors.shape[:-1] + (3,), dtype=vectors.dtype)
    result[..., :vectors.shape[-1]] = vectors
    return result


def film_cells(solver) -> tuple:
    """(cells, free_surface per cell) of the scene."""
    space = solver.static_space
    local, pieces = space.element_dofs, 1 if space.order == 1 else (2 if space.kind in ('line', 'outline') else 4)
    if space.kind in ('line', 'outline'):
        first = np.where(space.forward, local[:, 0], local[:, 1])
        last = np.where(space.forward, local[:, 1], local[:, 0])
        cells = [(first, last)] if pieces == 1 else [(first, local[:, 2]), (local[:, 2], last)]
    elif space.kind == 'planar':                         # local 3, 4, 5: the edges opposite to the corners 0, 1, 2
        cells = ([tuple(local.T)] if pieces == 1 else
                 [tuple(local[:, k] for k in corners) for corners in ((0, 5, 4), (5, 1, 3), (4, 3, 2), (3, 4, 5))])
    else:
        return solver.surface_geometry()['triangles'], np.tile(space.free_surface, pieces)
    return np.concatenate([np.stack(cell, axis=1) for cell in cells]), np.tile(space.free_surface, pieces)


def _nodal(space, density) -> np.ndarray:
    """(n,) average around each dof over the film proper, on mouths alone over the mouth."""
    film = ~space.free_surface
    values = space.nodal_average(density, film)
    if not film.all():
        lone = ~space.film_dofs
        values[lone] = space.nodal_average(density, ~film)[lone]
    return values


def nodal_vectors(space, vectors) -> np.ndarray:
    """(n, 3) of vectors (m, q, c) at the quadrature points."""
    vectors = _directions(space, vectors)
    return np.stack([_nodal(space, vectors[..., axis]) for axis in range(3)], axis=-1)


def lift_directions(solver, positions, mirrors=()) -> np.ndarray:
    """(n, 3) module header."""
    space = solver.static_space
    if space.kind in ('line', 'planar'):
        return np.tile([0.0, 0.0, 1.0], (space.n_dofs, 1))
    normals = _placed(space.kind, space.normals)
    right = np.stack([_nodal(space, normals[..., a]) for a in range(3)], axis=-1)
    matrix = np.empty((space.n_dofs, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            matrix[:, a, b] = matrix[:, b, a] = _nodal(space, normals[..., a] * normals[..., b])
    near = 1e-9 * np.ptp(positions, axis=0).max()
    planes = [(mirror.axis, np.abs(positions[:, mirror.axis] - mirror.position) <= near) for mirror in mirrors]
    if space.kind == 'outline':
        planes.append((0, np.abs(positions[:, 0]) <= near))                     # the axis: the other side of the body
    for axis, on in planes:                                                     # with the image: odd parts cancel
        right[on, axis] = 0.0
        for other in range(3):
            if other != axis:
                matrix[on, axis, other] = matrix[on, other, axis] = 0.0
    sizes, frames = np.linalg.eigh(matrix)
    kept = sizes > SAME_FACE * sizes[:, -1:]
    parts = np.einsum('nki,nk->ni', frames, right) * kept / np.where(kept, sizes, 1.0)
    result = np.einsum('nki,ni->nk', frames, parts)
    length = np.linalg.norm(result, axis=1)
    return result / np.maximum(length / LONGEST_LIFT, 1.0)[:, None]


# ---- bodies ----
def _compact(cells, points) -> tuple:
    used, inverse = np.unique(cells, return_inverse=True)
    return points[used], np.asarray(inverse).reshape(cells.shape).astype(np.int32), used


def _flat_body(mesh, elements, axis, kind, planes) -> dict:
    """Cross-section of mesh elements (bool): triangles in four, so that curved edges follow the film; planes: (axis,
    position) where the body goes on, no edge of it."""
    corners = mesh.triangles[elements].astype(np.int64)
    middles = mesh.n_points + mesh.element_edges[elements].astype(np.int64)     # opposite to the corners 0, 1, 2
    cells = np.concatenate([np.stack(entry, axis=1) for entry in (
        (corners[:, 0], middles[:, 2], middles[:, 1]), (middles[:, 2], corners[:, 1], middles[:, 0]),
        (middles[:, 1], middles[:, 0], corners[:, 2]), (middles[:, 0], middles[:, 1], middles[:, 2]))])
    pairs = mesh.edge_elements
    rim = np.flatnonzero(elements[pairs[:, 0]] != (elements[pairs[:, 1]] & (pairs[:, 1] >= 0)))
    ends, middle = mesh.edges[rim].astype(np.int64), mesh.n_points + rim
    edges = np.concatenate([np.stack([ends[:, 0], middle], axis=1), np.stack([middle, ends[:, 1]], axis=1)])
    places = _placed(kind, np.concatenate([mesh.points, mesh.midside_points]), axis)
    for across, position in planes:
        on = np.abs(places[:, across] - position) <= 1e-9 * np.ptp(places, axis=0).max()
        edges = edges[~on[edges].all(axis=1)]
    points, cells, used = _compact(cells, places)
    return {'positions': points, 'cells': cells, 'edges': np.searchsorted(used, edges).astype(np.int32)}


def _solid_body(mesh, elements, order, sides) -> dict:
    """Surface of mesh elements (bool) of a tetrahedron mesh, triangles counter-clockwise seen from outside; sides:
    names of the outer faces that are cuts of the drawing (mirror planes), left open."""
    from ...fem.dofs3d import face_entities
    pairs = mesh.face_elements
    first, second = elements[pairs[:, 0]], elements[pairs[:, 1]] & (pairs[:, 1] >= 0)
    chosen = first != second
    for side in sides:
        chosen[mesh.face_tags[side]] = False
    faces = np.flatnonzero(chosen)
    inner = np.where(first[faces], pairs[faces, 0], pairs[faces, 1])
    corners = mesh.points[mesh.faces[faces]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = np.einsum('fc,fc->f', normals, corners[:, 0] - mesh.centroids(inner)) < 0.0
    normals *= (np.where(flip, -1.0, 1.0) / np.linalg.norm(normals, axis=1))[:, None]
    curved = order == 2 and mesh.edge_midpoints is not None
    local = face_entities(mesh, 2 if curved else 1, faces)
    a, b, c = local[:, 0], np.where(flip, local[:, 2], local[:, 1]), np.where(flip, local[:, 1], local[:, 2])
    if curved:
        ab, ca, bc = np.where(flip, local[:, 4], local[:, 3]), np.where(flip, local[:, 3], local[:, 4]), local[:, 5]
        cells = np.concatenate([np.stack(entry, axis=1)
                                for entry in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        points = np.concatenate([mesh.points, mesh.edge_midpoints])
    else:
        cells, points = np.stack([a, b, c], axis=1), mesh.points
    nodes = mesh.faces[faces].astype(np.int64)                                  # sharp edges: two faces that turn
    ends = np.concatenate([nodes[:, [0, 1]], nodes[:, [0, 2]], nodes[:, [1, 2]]])
    keys = ends[:, 0] * mesh.n_points + ends[:, 1]
    order_of, owners = np.argsort(keys, kind='stable'), np.tile(np.arange(len(faces)), 3)
    ranked = keys[order_of]
    twice = np.flatnonzero(ranked[1:] == ranked[:-1])
    one, two = owners[order_of[twice]], owners[order_of[twice + 1]]
    sharp = np.einsum('ec,ec->e', normals[one], normals[two]) < math.cos(math.radians(SHARP_EDGE))
    edges = ends[order_of[twice[sharp]]]
    positions, cells, used = _compact(cells, points)
    return {'positions': positions, 'cells': cells, 'edges': np.searchsorted(used, edges).astype(np.int32)}


def _strip_body(solver, cells) -> dict:
    """Runs of masked cells of a 1D model, as intervals along x."""
    padded = np.concatenate([[False], cells, [False]]).astype(np.int8)
    steps = np.diff(padded)
    ends = np.stack([np.flatnonzero(steps > 0), np.flatnonzero(steps < 0)], axis=1)
    return {'positions': _placed('line', solver.edges[ends].reshape(-1, 1)),
            'cells': np.arange(ends.size, dtype=np.int32).reshape(-1, 2)}


def _round_bodies(solver) -> tuple:
    """([FilmBody], displacement (modes, b, 3) of their nodes or None without modes) of the solid under a planar film
    that is drawn as a section beside it: turned around its axis, true to scale, down to a film's width below the
    film."""
    face, mesh = solver.solid_face, solver.mesh
    size, pairs, inside = 2.0 * face.film_radius, mesh.edge_elements, face.elements
    rim = np.flatnonzero(inside[pairs[:, 0]] != (inside[pairs[:, 1]] & (pairs[:, 1] >= 0)))
    ends = mesh.points[mesh.edges[rim]]                                                                      # (e, 2, 2)
    rim = rim[(ends[..., 0] > 1e-9 * size).any(axis=1) & (ends[..., 1] >= face.height - size).all(axis=1)]
    owner = np.where(inside[pairs[rim, 0]], pairs[rim, 0], pairs[rim, 1])
    azimuths, bodies, shapes = 2.0 * math.pi * np.arange(_AROUND) / _AROUND, [], []
    for number, (name, mask, _) in enumerate(solver.view_materials):
        edges, nodes, segments, count = mesh.edges[rim[mask[owner]]].astype(np.int64), [], [], 0
        while len(edges):
            line, used, closed = _walk(edges)
            edges = np.delete(edges, used, axis=0)
            line = line[_plain_line(mesh.points[line], size / 40.0)]
            nodes.append(line)
            segments.append(count + np.stack([np.arange(len(line) - 1), np.arange(1, len(line))], axis=1))
            count += len(line)
        if not count:
            continue
        nodes, segments = np.concatenate(nodes), np.concatenate(segments)
        places, steps = mesh.points[nodes], np.arange(_AROUND)[:, None]
        round_ = np.stack([face.axis[0] + places[:, 0] * np.cos(azimuths)[:, None],
                           face.axis[1] + places[:, 0] * np.sin(azimuths)[:, None],
                           np.broadcast_to(places[:, 1] - face.height, (_AROUND, count))], axis=-1)
        a, b = (steps * count + segments[:, end] for end in (0, 1))
        c, d = ((steps + 1) % _AROUND * count + segments[:, end] for end in (1, 0))
        cells = np.concatenate([np.stack([a, b, c], axis=-1), np.stack([a, c, d], axis=-1)]).reshape(-1, 3)
        bodies.append(FilmBody(name=name, positions=round_.reshape(-1, 3), cells=cells.astype(np.int32), material=name,
                               color=SOLID_COLORS[number % len(SOLID_COLORS)], whole=True))
        if getattr(solver.solid_modes, 'body', None) is not None:
            own = face.shapes_around(solver.solid_modes.body, nodes, azimuths)
            shapes.append(own.reshape(len(own), -1, 3))
    return bodies, np.concatenate(shapes, axis=1) if shapes else None


def _plain_line(points, longest) -> np.ndarray:
    """Numbers of the points (n, 2) of a line that keep its corners and pieces of about `longest` [m]."""
    kept = [0]
    for at in range(1, len(points) - 1):
        come, go = points[at] - points[kept[-1]], points[at + 1] - points[at]
        bend = abs(come[0] * go[1] - come[1] * go[0]) > 0.02 * np.hypot(*come) * np.hypot(*go)
        if bend or np.hypot(*(points[at + 1] - points[kept[-1]])) > longest:
            kept.append(at)
    return np.array([*kept, len(points) - 1])


def film_bodies(solver, mirrors) -> list:
    """FilmBody of every material that is a solid or carries the film, and of every full hole."""
    kind = solver.static_space.kind
    window = True if kind == 'line' else np.asarray(to_host(solver.domain.window_elements()), dtype=bool)
    taken = np.zeros(solver.n_grid_elements, dtype=bool)
    if solver.filled is not None:
        taken[solver.filled.bulk.elements] = True
    sides = solver.mirror_sides if mirrors else ()

    def shape(elements):
        if kind == 'line':
            return _strip_body(solver, elements)
        if kind == 'surface':
            return _solid_body(solver.mesh, elements, solver.order, sides)
        planes = [(mirror.axis, mirror.position) for mirror in mirrors] + ([(0, 0.0)] if kind == 'outline' else [])
        return _flat_body(solver.mesh, elements, _axis(solver), kind, planes)
    bodies, seen = [], []
    for name, mask, solid in solver.view_materials:
        coated = solver.region_mask & mask
        elements = (mask if solid else coated) & window & ~taken
        if elements.any():
            if name not in seen:
                seen.append(name)
            bodies.append(FilmBody(name=name, material=name, color=SOLID_COLORS[seen.index(name) % len(SOLID_COLORS)],
                                   coated=bool(coated.any()), **shape(elements)))
    if solver.filled is not None:
        bulk = solver.filled.bulk
        body_of = bulk.body_of_dof[bulk.element_dofs[:, 0]]
        for number, name in enumerate(solver.filled.names):
            elements = np.zeros(solver.n_grid_elements, dtype=bool)
            elements[bulk.elements[body_of == number]] = True
            bodies.append(FilmBody(name=f'helium in {name}', material='helium', color=HELIUM_COLOR, kind='helium',
                                   coated=False, **shape(elements)))
    return bodies


# ---- waves ----
def _light(solver) -> tuple:
    """({resonance number: g0 / 2 pi [Hz]}, stands: the light sees standing waves)."""
    rates, standing = {}, False
    for coupling in solver.optomechanical_couplings:
        table = coupling.table
        if table is None:
            continue
        names = list(table['columns'])
        number, rate = names.index('mechanical_mode'), names.index(table.get('rate_column', 'g0'))
        for row in table['rows']:
            value = row[rate]
            if value is not None and math.isfinite(abs(value)):
                rates.setdefault(int(row[number]), float(abs(value)))
        standing |= table.get('film_wave') == 'standing'
    if solver.light_coupling is not None and solver.eigen_solve is not None:      # an eigenfrequency study: first light
        from .optomechanics import RATE_COLUMN
        table = solver.light_coupling.table()
        for row in table['rows']:
            found = dict(zip(table['columns'], row))
            size = next((abs(value) for value in (found['g0'], found.get(RATE_COLUMN, math.nan))
                         if math.isfinite(value)), None)
            if size is not None and found['light'] == table['rows'][0][table['columns'].index('light')]:
                rates.setdefault(int(found['resonance_number']), float(size))
    return rates, standing


def _wave(space, number, frequency, eta, potential, label, velocities, **more) -> FilmWave:
    peak = float(np.abs(eta).max())
    velocity = None
    if velocities:
        velocity = (nodal_vectors(space, space.gradients_at_quadrature(potential)) / peak).astype(np.complex64)
    return FilmWave(number=int(number), frequency=float(frequency), eta=(eta / peak).astype(np.complex128), label=label,
                    velocity=velocity, **more)


def film_waves(solver, notes) -> tuple:
    """([FilmWave] of every resonance of the last eigen solve and of the driven response, the change of the helium in
    corners in each as film_corners takes it)."""
    space, resonances = solver.space, [] if solver.eigen_solve is None else list(solver.eigen_solve.resonances)
    driven = solver.response if solver.response is not None and np.abs(solver.response.eta).max() > 0.0 else None
    size, total = 8.0 * space.n_dofs, len(resonances) + (driven is not None)
    room = max(int(MAX_BYTES / size), 1)
    if total > room:
        notes.append(f'The {room} of {total} film waves nearest the wanted frequency are kept (large film)')
        resonances = resonances[:room - (driven is not None)]
    kept = len(resonances) + (driven is not None)
    moving = int((MAX_BYTES - kept * size) / (3.0 * size))
    if 0 <= moving < kept:
        notes.append(f'The velocity of {max(moving, 0)} of {kept} film waves is kept (large film)')
    rates, standing = _light(solver)
    pattern = 'standing' if standing else 'travelling'
    drawn_solid = getattr(solver.solid_modes, 'body', None) is not None          # not of a driven solid: no modes
    whole, strip, waves, changes = solver.mirror_factor, space.kind == 'line', [], []
    if driven is not None:
        size = float(np.abs(driven.eta).max())
        frequency = driven.omega / (2.0 * math.pi)
        waves.append(_wave(space, 1, frequency, driven.eta, driven.velocity_potential, 'driven wave', moving > 0,
                           amplitude=size, amplitude_text='driven'))
        changes.append(driven.extra['corner'] / size if 'corner' in driven.extra else None)
    for resonance in resonances:
        mode = resonance.mode
        peak = float(np.abs(mode.eta).max())
        if not peak > 0.0:
            notes.append(f'Mode {resonance.number} moves the solid alone: no wave to draw')
            continue
        mass, quality = mode.effective_mass(peak) * whole, resonance.q_factor
        waves.append(_wave(
            space, resonance.number, resonance.frequency, mode.eta, mode.velocity_potential, f'wave {resonance.number}',
            len(waves) < moving, q_factor=float(quality) if math.isfinite(quality) else None,
            effective_mass=float(mass), g0=rates.get(resonance.number), pattern=pattern,
            amplitude=None if strip else float(mode.zero_point_thickness(peak) / math.sqrt(whole)),
            amplitude_text='' if strip else 'zero-point motion',
            solid_amplitudes=np.asarray(mode.extra['solid']) / peak if drawn_solid else None))
        changes.append(mode.extra['corner'] / peak if 'corner' in mode.extra else None)
    if not drawn_solid and any(resonance.mode.solid_share > 0.0 for resonance in resonances):
        notes.append('The solid vibrates with these waves; its own motion is not drawn')
    if strip and waves:
        notes.append('Effective masses are per metre across the strip')
    return waves, changes


# ---- runs in time ----
class FilmStates:
    """States of a run in time, a record of nonlinear.FilmTimeStepper: changes of the height, velocities and changes of
    the temperature (None: no heat), float32, of at most MOST_STATES moments; when full, every second one goes and the
    stride doubles."""

    def __init__(self):
        self._clear()

    def _clear(self) -> None:
        self.times, self.changes, self.velocity, self.warmth, self.solid = [], [], [], [], []
        self.stride, self._waiting = 1, 0

    def sample(self, stepper, time) -> None:
        if self.times and time <= self.times[-1] and self.times[-1] > 0.0:      # the run starts again or goes back
            self._drop(time)
        self._waiting -= 1
        if self._waiting >= 0:
            return
        self._waiting = self.stride - 1
        self._add(stepper, time)
        most = int(np.clip(MAX_BYTES / (16.0 * len(self.changes[-1])), FEWEST_STATES, MOST_STATES))
        if len(self.times) > most:
            self.stride, self._waiting = 2 * self.stride, 2 * self.stride - 1
            for kept in (self.times, self.changes, self.velocity, self.warmth, self.solid):
                del kept[1::2]

    def _drop(self, time) -> None:
        count = int(np.searchsorted(self.times, time))
        if not count:
            self._clear()
        for kept in (self.times, self.changes, self.velocity, self.warmth, self.solid):
            del kept[count:]

    def _add(self, stepper, time) -> None:
        self.times.append(float(time))
        self.changes.append(stepper.thickness_change.astype(np.float32))
        self.velocity.append(self.speeds(stepper).astype(np.float32))
        warmth = stepper.temperature_change
        self.warmth.append(None if warmth is None else warmth.astype(np.float32))
        wall = stepper.wall
        given = wall is None or wall.columns > wall.count                       # displacements of the foot: not drawn
        self.solid.append(None if given else wall.amplitude.copy())

    @staticmethod
    def speeds(stepper) -> np.ndarray:
        space = stepper.solver.static_space
        total = space.gradients_at_quadrature(stepper.velocity_potential)
        if stepper.background_velocity is not None:
            total = total + stepper.background_velocity
        return nodal_vectors(space, total)

    def snapshots(self, stepper):
        """FilmSnapshots with the state now as the last one; None before the first step."""
        if not self.times:
            return None
        if stepper.time > self.times[-1]:
            self._add(stepper, stepper.time)
        changes = np.array(self.changes, dtype=np.float64)
        return FilmSnapshots(np.array(self.times), stepper.solver.profile.thickness + changes, np.array(self.velocity),
                             None if any(own is None for own in self.warmth) else np.array(self.warmth),
                             None if any(own is None for own in self.solid) else np.array(self.solid))


# ---- vortices and currents ----
def _turned(history) -> np.ndarray:
    """(t, v) [rad] by which the way of every vortex has turned since the start: as the motion followed it, in a run in
    time (every step recorded) from the places."""
    turned = np.array(history.turned)
    ways = np.diff(np.array(history.positions) @ [1.0, 1j], axis=0)                      # as complex numbers
    ways[ways == 0.0] = np.nan
    bends = np.nan_to_num(np.angle(ways[1:] * np.conj(ways[:-1])))
    from_places = np.concatenate([np.zeros((min(len(turned), 2), history.count)), np.cumsum(bends, axis=0)])
    return np.where(np.isnan(turned), from_places, turned)


def _round_trips(places) -> float:
    """Times that a way (t, 2) goes round its own middle; what goes to and fro does not count."""
    places = places[np.isfinite(places).all(axis=1)] @ [1.0, 1j]
    away = places - places.mean()
    angle = np.unwrap(np.angle(away[away != 0.0]))
    return float(abs(angle[-1] - angle[0])) / (2.0 * math.pi) if len(angle) else 0.0


def _gaps(turned) -> np.ndarray:
    """(k, ..) bool: more than WIDEST_TURN since the place before."""
    return np.concatenate([np.zeros((1, *turned.shape[1:]), dtype=bool),
                           np.abs(np.diff(turned, axis=0)) > WIDEST_TURN])


def _kept_moments(history, turned) -> np.ndarray:
    """Indices of the records drawn: PATH_POINTS spread evenly, more where vortices circle, and those around a change
    (_changes)."""
    total = len(history.times)
    turns = float(np.abs(np.diff(turned, axis=0)).sum(axis=0).max(initial=0.0)) / (2.0 * math.pi)
    wanted = int(np.clip(TURN_POINTS * turns, PATH_POINTS, max(PATH_POINTS, MOST_POINTS // max(history.count, 1))))
    even = np.linspace(0, total - 1, min(total, wanted)).round().astype(int)
    changes = _changes(history, np.arange(total))
    return np.unique(np.concatenate([even, changes[:PATH_POINTS]]))


def _states(history, moments) -> tuple:
    """(places (k, v, 2), held (k, v)) of all vortices that ever were at records `moments`."""
    places, held = np.array([history.positions[k] for k in moments]), np.array([history.held[k] for k in moments])
    return places, np.where(np.isfinite(places[..., 0]), np.where(held == SURFACE, ROUGH, held), ABSENT)


def _changes(history, moments) -> np.ndarray:
    """Those of the records `moments` next to a change: a vortex caught, let go, new or gone, other quanta in a hole."""
    held = _states(history, moments)[1]
    quanta = np.array([history.hole_quanta[k] for k in moments]).reshape(len(moments), -1)
    changed = np.flatnonzero((held[1:] != held[:-1]).any(axis=1) | (quanta[1:] != quanta[:-1]).any(axis=1))
    return moments[np.unique(np.concatenate([changed, changed + 1]))]


def _flow_moments(history, moments, most) -> np.ndarray:
    """At most about `most` of the records `moments` for the flow: first, last, those at changes, the others at equal
    steps of the way of the vortices (the farthest at each step)."""
    places, _ = _states(history, moments)
    ways = np.linalg.norm(np.diff(places, axis=0), axis=-1)
    way = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(ways), ways, 0.0).max(axis=1))])
    changes = _changes(history, moments)
    if len(changes) > most // 2:
        changes = changes[np.linspace(0, len(changes) - 1, most // 2).round().astype(int)]
    steps = np.linspace(0.0, way[-1], most - len(changes))
    return np.unique(np.concatenate([moments[np.searchsorted(way, steps * (1.0 - 1e-12))], moments[[0, -1]], changes]))


def _moving_flow(solver, history, moments, holes, kept, notes) -> FilmMovingFlow:
    """The flow at a few of the records `moments`: one back-solve each with the factor at hand. holes: those of the
    scene's currents, kept: indices of the scene's vortices in the history."""
    vortices, space = solver.vortices, solver.static_space
    most = int(np.clip(MOVING_BYTES / (12.0 * space.n_dofs), FEWEST_FLOWS, MOST_FLOWS))
    chosen = _flow_moments(history, moments, most)
    if len(chosen) < len(history.times):
        notes.append(f'The flow is kept at {len(chosen)} of {len(history.times)} moments of the moving vortices')
    places, held = _states(history, chosen)
    velocity, count = np.empty((len(chosen), space.n_dofs, 3), dtype=np.float32), vortices.flow.n_solves
    for row, moment in enumerate(chosen):
        there = held[row] != ABSENT
        solution = vortices.flow.solve(places[row, there], history.quanta_at(history.times[moment])[there],
                                       CIRCULATION_QUANTUM * history.hole_quanta[moment])
        if solution is None:
            raise RuntimeError(f'{solver.label}: a recorded place of a vortex lies off the film')
        velocity[row] = nodal_vectors(space, solution.velocity(vortices._cores(solution.elements, solution.quanta)))
    vortices.flow.n_solves = count                                              # of the run, not of its picture
    around = np.array([history.hole_quanta[moment] for moment in chosen]).reshape(len(chosen), -1)[:, holes]
    return FilmMovingFlow(np.array(history.times)[chosen], velocity, _placed('planar', places[:, kept]), held[:, kept],
                          around)


def _pin_names(sites) -> list:
    """The feature of every site, numbered where it has several."""
    names = [site.feature for site in sites]
    return [f'{name} {names[:index].count(name) + 1}' if names.count(name) > 1 else name
            for index, name in enumerate(names)]


def _planar_vortices(solver, history, notes) -> tuple:
    """(vortices, pins, currents, FilmMovingFlow | None) of a planar film."""
    vortices, present = solver.vortices, solver.vortices.present
    if present is None:
        return [], [], [], None
    if history is not None and len(history.times) < 2:
        history = None
    names, now = _pin_names(vortices._sites), {int(number): index for index, number in enumerate(present.numbers)}
    pins = [FilmPin(_placed('planar', site.position), float(site.radius), name)
            for site, name in zip(vortices._sites, names)]
    quanta_of = {**present.quanta_of, **({} if history is None else history.quanta_of)}
    quanta_of.update(zip(present.numbers.tolist(), present.quanta.tolist()))
    if history is not None:
        turned, every_step = _turned(history), bool(np.isnan(np.array(history.turned)).all())    # a run in time
        moments = _kept_moments(history, turned)
        places, states = _states(history, moments)
        gaps = _gaps(turned[moments])
        steps = np.linalg.norm(np.diff(places, axis=0, prepend=places[:1]), axis=-1)
        bends = np.abs(np.diff(turned[moments], axis=0, prepend=turned[moments][:1]))
        short = SHORT_STEP * np.ptp(solver.mesh.points, axis=0).max()
        if every_step:                             # its true way between the moments, as a wave shakes it
            ways = np.linalg.norm(np.diff(np.array(history.positions), axis=0), axis=-1)
            ways = np.concatenate([np.zeros((1, history.count)), np.cumsum(np.nan_to_num(ways), axis=0)])[moments]
            steps, bends = np.diff(ways, axis=0, prepend=ways[:1]), 0.0
        gaps &= ~((steps < short) & (bends <= math.pi))                         # a line this short hides nothing
        times = np.array(history.times)[moments]
    result, kept, moves, open_ways = [], [], False, []
    for number, quanta in sorted(quanta_of.items()):
        index, path = now.get(number), {}
        if history is not None and number <= history.count:
            own, state = places[:, number - 1], states[:, number - 1]
            there = own[state != ABSENT]
            if len(there) and (np.ptp(there, axis=0).max() > 0.0 or len(there) < len(own)):
                path = {'path': _placed('planar', own), 'path_times': times, 'path_held': state}
                moves, gap = True, gaps[:, number - 1] & (state != ABSENT)
                if gap.any():
                    path['path_gap'] = gap.astype(np.int32)
                    open_ways.append((number, _round_trips(np.array(history.positions)[:, number - 1]) if every_step
                                      else float(np.abs(np.diff(turned[:, number - 1])).sum()) / (2.0 * math.pi)))
        if index is None and not path:
            continue
        held = FREE if index is None else int(present.held[index])
        hole = '' if held == FREE else 'rough surface' if held == SURFACE else names[held]
        result.append(FilmVortex(
            position=np.full(3, np.nan) if index is None else _placed('planar', present.positions[index]),
            quanta=int(quanta), pinned=held != FREE, hole=hole, label=f'vortex {number}', **path))
        kept.append(number - 1)
    if open_ways:
        notes += [_open_note(own) for own in ([way for way in open_ways if way[1] >= 1.0],
                                              [way for way in open_ways if way[1] < 1.0]) if own]
    currents, edges, holes = [], vortices.edges, []
    ever = present.hole_quanta != 0
    if history is not None:
        ever = ever | (np.array(history.hole_quanta).reshape(len(history.times), -1) != 0).any(axis=0)
    for hole in np.flatnonzero(ever).tolist():
        quanta, loop = int(present.hole_quanta[hole]), edges.holes[hole]
        rim = edges.rim_points[edges.loop_of_edge == loop]
        currents.append(FilmCurrent(
            f'{_quanta(quanta)} around hole {hole + 1}', quanta, quanta * CIRCULATION_QUANTUM,
            _placed('planar', 0.5 * (rim.min(axis=0) + rim.max(axis=0))),
            math.sqrt(abs(float(edges.areas[loop])) / math.pi)))
        holes.append(hole)
    moving = _moving_flow(solver, history, moments, holes, kept, notes) if moves and max(kept) < history.count else None
    return result, pins, currents, moving


def _surface_ways(history) -> tuple:
    """({index of a vortex: {path: .., ..} of its FilmVortex} of a vortex_motion_surface.SurfaceHistory, longest step [m] of
    those thinned out, 0: none). A vortex that ever moved, appeared or left has a way."""
    ways, begin, longest = {}, history.path[0][0], 0.0
    times, numbers, places, held = (np.concatenate(own) for own in zip(*(
        (np.full(len(numbers), time), numbers, places, held) for time, numbers, places, held in history.path)))
    held = np.where(held == RIM_HELD, ROUGH, np.where(held == SURFACE, ROUGH_ROUND, held))
    moments = np.array([time for time, *_ in history.path])
    most = max(MOST_POINTS // max(history.count, 1), PATH_POINTS)
    for index in range(history.count):
        own = np.flatnonzero(numbers == index)
        if not len(own):
            continue
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(places[own], axis=0), axis=1))])
        if len(own) > most:                                       # equal steps of the way, and every change
            changes = np.flatnonzero(np.diff(held[own]))
            kept = np.searchsorted(way, np.linspace(0.0, way[-1] * (1.0 - 1e-12), most))
            kept = np.unique(np.concatenate([kept, [0, len(own) - 1], changes, changes + 1]))
            longest, own = max(longest, way[-1] / most), own[kept]
        time, place, state = times[own], places[own], held[own]
        first, last = time[0] > begin, time[-1] < moments[-1]
        if not (first or last or way[-1] > 0.0):
            continue
        gone = np.full((1, 3), np.nan)
        if first:
            before = moments[np.searchsorted(moments, time[0]) - 1]
            time, place = np.append(before, time), np.concatenate([gone, place])
            state = np.append(ABSENT, state)
        if last:
            after = moments[np.searchsorted(moments, time[-1], side='right')]
            time, place = np.append(time, after), np.concatenate([place, gone])
            state = np.append(state, ABSENT)
        ways[index] = {'path': place, 'path_times': time, 'path_held': state}
    return ways, longest


def _surface_vortices(solver, history, notes) -> tuple:
    """(vortices, pins, currents) of a film on a 3D solid at the places drawn, with their ways (history: SurfaceHistory or
    None); arrows show the currents around z only."""
    vortices = solver.vortices
    ways, longest = ({}, 0.0) if history is None or not history.path else _surface_ways(history)
    names = _pin_names(vortices._sites)
    pins = [FilmPin(site.position.copy(), float(site.radius), name, vortices.normal_at(element))
            for site, name, (element, _) in zip(vortices._sites, names, vortices._site_spots)]
    result = [FilmVortex(position=place.copy(), quanta=int(quanta), normal=normal.copy(), label=f'vortex {number}',
                         pinned=bool(held != FREE), hole='' if held == FREE else names[held], **ways.pop(number - 1, {}))
              for number, (place, normal, quanta, held) in enumerate(
                  zip(vortices.flow.positions, vortices.flow.normals, vortices.quanta, vortices.held), 1)]
    for index, way in sorted(ways.items()):                                   # that an edge let go
        first = way['path'][np.isfinite(way['path'][:, 0])][0]
        result.append(FilmVortex(position=np.full(3, np.nan), quanta=history.quanta_of[index + 1], label=f'vortex {index + 1}',
                                 normal=vortices.normal_at(vortices.loops.locate(first)[1]), **way))
    if any(vortex.path is not None for vortex in result):
        notes.append('The vortices are drawn where they start, with the arrows of the flow then')
    if longest > np.median(solver.element_sizes):
        notes.append(f'The ways of the vortices are long: drawn with straight pieces of up to {1e6 * longest:.2g} um, which cut '
                     'through a bent solid')
    currents, others = [], []
    for number, centre, axis, quanta, radius in vortices.drawn_currents():
        if axis != 2:
            others.append(f"{_quanta(quanta)} around {'xyz'[axis]} (line {number})")
            continue
        currents.append(FilmCurrent(f'{_quanta(quanta)} around line {number} of the vortex_table', quanta,
                                    quanta * CIRCULATION_QUANTUM, centre.copy(), radius))
    if others:
        notes.append(f"Currents without an arrow: {', '.join(others)}")
    return result, pins, currents


def _quanta(count) -> str:
    return f"{abs(count)} {'quantum' if abs(count) == 1 else 'quanta'}"


def _turns_of(turns) -> tuple:
    """('Vortex 1', 's', '58 times') or ('Vortices 1 and 3', '', '44 to 58 times') of [(number, turns)]."""
    numbers = [str(number) for number, _ in turns]
    low, high = (f'{float(f"{value:.2g}"):,.0f}' for value in (min(own for _, own in turns),
                                                               max(own for _, own in turns)))
    who = f'{len(numbers)} vortices' if len(numbers) > 4 else 'Vortex ' + numbers[0] if len(numbers) == 1 else (
        f"Vortices {', '.join(numbers[:-1])} and {numbers[-1]}")
    often = 'once' if low == high == '1' else f"{low if low == high else f'{low} to {high}'} times"
    return who, 's' * (len(numbers) == 1), often


def _open_note(turns) -> str:
    who, ending, often = _turns_of(turns)
    motion = f'turn{ending} round {often}' if turns[0][1] >= 1.0 else f'move{ending} to and fro on the way'
    return (f'{who} {motion}, in places more than a quarter turn between two recorded times: there '
            f'the recorded places are dots, {NOT_JOINED}')


def _drawn_way(places, turned, alone, on_site) -> tuple:
    """The way of a vortex over a round body from its records (k, 4) (RoundVortices.places): (angles (k,) [rad] to draw
    it at, _gaps, turns around the axis that are left out). Where the records are more than WIDEST_TURN around the axis
    apart, a turn in all at least, lines between them show a way that never was: up to the last of these the way along
    the outline is drawn at one angle, that at which it goes on; alone at the angle of the start, as then no angle
    matters. on_site (k,): held by a site, whose angle does matter: then nothing is left out before it."""
    angle, gaps = np.radians(places[:, 2]), _gaps(turned)
    steps = np.abs(np.diff(angle, prepend=angle[0]))
    wide = steps > WIDEST_TURN                                                             # NaN: not there
    if steps[wide].sum() < 2.0 * math.pi:
        return angle, gaps | wide, 0.0
    last = int(np.flatnonzero(wide)[-1])
    if on_site[:last].any():
        return angle, gaps | wide, 0.0
    drawn = np.where(np.arange(len(angle)) < last, angle[last], angle)
    return drawn + (angle[0] - angle[last] if alone else 0.0), gaps, float(steps[:last + 1].sum()) / (2.0 * math.pi)


def _along_arcs(times, x, y, angle, held, gaps) -> tuple:
    """The records (k,) of a way around the axis with places between them, ARC_STEP apart at most, so that its lines
    run on the body and not through it."""
    steps = np.abs(np.diff(angle))
    parts = np.where(np.isfinite(steps) & ~gaps[1:], np.ceil(np.nan_to_num(steps) / ARC_STEP - 1e-9), 1.0)
    at = np.concatenate([[0.0], np.concatenate([k + np.arange(1, n + 1) / n for k, n in
                                                enumerate(np.maximum(parts, 1.0).astype(int))])])
    before, after = np.floor(at).astype(int), np.ceil(at).astype(int)
    share = at - before
    between = [np.where(share > 0.0, (1.0 - share) * own[before] + share * own[after], own[after])
               for own in (times, x, y, angle)]
    return *between, np.where(held[before] == held[after], held[after], FREE), gaps[after] & (share == 0.0)


def _outline_vortices(solver, history, notes) -> tuple:
    """(FilmVortex of the single vortices on a round body, with their way over it (history: vortex_outline_motion
    .RoundHistory or None), FilmPin of its pinning sites)."""
    vortices, result, left_out, open_ways = solver.vortices, [], [], []

    def around(x, y, angle):
        r = np.asarray(x) - vortices._axis
        return np.stack([r * np.cos(angle), r * np.sin(angle), np.asarray(y)], axis=-1)

    def outwards(place):
        across = vortices._tangent(vortices.film(place.part), place.arc)
        return around(across[1] + vortices._axis, -across[0], place.angle)
    names = _pin_names(vortices._sites)
    pins = [FilmPin(around(*site.position, site.angle), float(site.radius), name, outwards(site))
            for site, name in zip(vortices._sites, names)]
    parts, later = vortices._moving_parts(), {}                                       # vortices that an edge let go
    for event in () if history is None else history.events:
        if event['kind'] in ('hole_release', 'nucleation'):
            later[event['vortex'] - 1] = SimpleNamespace(
                part=parts[(event['edge'] - 1) // 2], arc=event['distance'], angle=math.radians(event['angle']),
                place=np.full(2, np.nan), quanta=event['quantum_number'], site=FREE)
    for index, single in {**vortices.singles, **later}.items():
        path = {} if single.site < 0 else {'pinned': True, 'hole': names[single.site]}
        there = None if history is None else history.places[np.isfinite(history.places[:, index, 0]), index, 2:]
        if index in later and len(there) < 2:
            continue
        if history is not None and np.ptp(there, axis=0).any():
            (x, y, *_), sites = history.places[:, index].T, history.sites[:, index]
            angle, gaps, turns = _drawn_way(history.places[:, index], history.turned[:, index],
                                            len(vortices.singles) == 1 and not pins and not later, sites >= 0)
            held = np.where(sites == SURFACE, ROUGH_ROUND, np.where(sites == FREE, np.where(
                history.held[:, index], ROUGH, FREE), sites))
            held = np.where(np.isnan(x), ABSENT, held)
            times, x, y, angle, held, gaps = _along_arcs(np.array(history.times), x, y, angle, held, gaps)
            path |= {'path': around(x, y, angle), 'path_times': times, 'path_held': held}
            if turns:
                left_out.append((index + 1, turns))
            if gaps.any():
                path['path_gap'] = gaps.astype(np.int32)
                around_axis = float(np.abs(np.nan_to_num(np.diff(history.places[:, index, 2]))).sum()) / 360.0
                beside_it = float(np.abs(np.diff(history.turned[:, index])).sum()) / (2.0 * math.pi)
                open_ways.append((index + 1, max(around_axis, beside_it)))
        result.append(FilmVortex(
            position=around(*single.place, single.angle), quanta=single.quanta, label=f'vortex {index + 1}',
            normal=outwards(single), **path))
    if left_out:
        who, ending, often = _turns_of(left_out)
        notes.append(f'{who} circle{ending} the axis {often} on this way: {NOT_DRAWN}, only the slow drift, at one '
                     'angle')
    if open_ways:
        notes.append(_open_note(open_ways))
    return result, pins


def _ring_currents(solver, positions) -> list:
    """FilmCurrent of the currents and the vortices spread around the axis of an outline."""
    vortices, space = solver.vortices, solver.static_space
    result = []
    for index, ((_, quanta, radii, part), middle) in enumerate(zip(vortices._rings, vortices.rings.radii)):
        if index in vortices.singles:
            continue
        own = positions[space.component_of_dof == part - 1]
        if radii is None:
            radius, text = float(own[:, 0].min()), f'{_quanta(quanta)} around the axis'
        else:
            low, high = (f'{1e6 * float(value):.4g}' for value in radii)
            radius = float(middle)
            text = (f'{_quanta(quanta)} of vortices spread '
                    + (f'around r = {low} um' if low == high else f'over r = {low} to {high} um'))
        near = np.abs(own[:, 0] - radius) <= 0.05 * own[:, 0].max()
        height = float(own[near, 2].max()) if near.any() else float(own[:, 2].max())
        result.append(FilmCurrent(text, int(quanta), quanta * CIRCULATION_QUANTUM, np.array([0.0, 0.0, height]),
                                  radius))
    return result


# ---- helium in corners ----
def _walk(pairs) -> tuple:
    """(nodes in order, elements in order, closed) of line elements (first, second node) that form one line."""
    at = {}
    for element, ends in enumerate(pairs.tolist()):
        for node in ends:
            at.setdefault(node, []).append(element)
    loose = [node for node, elements in at.items() if len(elements) == 1]
    node = min(loose) if loose else int(pairs[0, 0])
    nodes, elements, used = [node], [], set()
    while True:
        following = [element for element in at[node] if element not in used]
        if not following:
            return np.array(nodes), np.array(elements), not loose
        used.add(following[0])
        elements.append(following[0])
        first, second = pairs[following[0]]
        node = int(second if node == first else first)
        nodes.append(node)


def film_corners(solver, positions, changes=()) -> list:
    """FilmCorner of every inner corner that holds helium; along a line in 3D the values of both elements at a node are
    averaged. changes: per wave the change (corner dofs,) [m^2] of its cross-section, per metre of the largest height
    of the film."""
    helium = solver.corner_helium()
    if helium is None:
        return []
    lines, fillet, kind = helium.lines, helium.fillet, solver.static_space.kind
    first, second = lines.normals[:, 0], lines.normals[:, 1]
    turn = (first * second).sum(axis=1)[:, None]
    sides = np.stack([second - turn * first, first - turn * second], axis=1)
    sides = _placed(kind, sides / np.linalg.norm(sides, axis=-1, keepdims=True))                      # (e, 2, 3)
    radius, foot = fillet.radius.mean(axis=1), fillet.foot.mean(axis=(1, 2))
    arc = radius * (np.pi - lines.opening)                                      # length of the round surface

    def rise(dofs, length):
        return np.stack([change[dofs] / length for change in changes]) if len(changes) else None
    if kind == 'outline':
        return [FilmCorner(place[None], radius[e:e + 1], foot[e:e + 1], sides[e:e + 1],
                           rise=rise(lines.local[e, :1], arc[e:e + 1]))
                for e, place in enumerate(positions[lines.dofs[lines.local[:, 0]]])]
    result, ends = [], lines.local[:, :2]
    for number in range(lines.count):
        own = np.flatnonzero(lines.line == number)
        nodes, order, closed = _walk(ends[own])
        order = own[order]
        before = np.concatenate([order[-1:] if closed else order[:1], order])                  # elements at both sides
        after = np.concatenate([order, order[:1] if closed else order[-1:]])
        walls = sides[order]
        for k in range(1, len(order)):                                          # the same wall first all along
            if (walls[k, 0] * walls[k - 1, 0]).sum() < (walls[k, 1] * walls[k - 1, 0]).sum():
                walls[k] = walls[k, ::-1]
        own_sides = np.concatenate([walls[:1], walls, walls[-1:]])
        own_sides = own_sides[:-1] + own_sides[1:]
        own_sides /= np.linalg.norm(own_sides, axis=-1, keepdims=True)
        result.append(FilmCorner(positions[lines.dofs[nodes]], 0.5 * (radius[before] + radius[after]),
                                 0.5 * (foot[before] + foot[after]), own_sides, closed,
                                 rise(nodes, 0.5 * (arc[before] + arc[after]))))
    return result


# ---- the scene ----
# ---- traps ----
def _bottom(points, energy, place, reach) -> np.ndarray:
    """(2,) minimum of a quadratic fitted to the energy (n,) at the points (n, 2) round the lowest node `place`: those
    within 0.3 of the way `reach` to the pass, 12 at least. The node itself where the fit has no minimum among them."""
    away = np.linalg.norm(points - place, axis=1)
    radius = max(0.3 * reach, np.partition(away, 11)[11])
    used = away <= radius
    x, y = ((points[used] - place) / radius).T
    xx, xy, yy, *slope = np.linalg.lstsq(np.stack([0.5 * x * x, x * y, 0.5 * y * y, x, y, np.ones_like(x)], axis=1),
                                         energy[used] / K_B, rcond=None)[0][:5]
    bend = np.array([[xx, xy], [xy, yy]])
    if np.linalg.eigvalsh(bend)[0] <= 0.0:
        return place
    step = -np.linalg.solve(bend, slope)
    return place + radius * step if np.linalg.norm(step) < 1.0 else place


def film_traps(solver) -> tuple:
    """([FilmTrap], [FilmVortexEnergy]) of the solver's trap_table, from the search it keeps: the traps of the table
    and, without times, the others of the energy map."""
    traps, energies, rows = [], [], {}
    table = solver.vortex_traps
    if table is None or solver.static_space.kind in ('outline', 'surface'):      # the trap_table lists them
        return traps, energies
    from .vortex_traps import COLUMNS, film_temperature
    points, friction = solver.static_space.dof_points, table.friction()[0]
    senses = {'either': 0, 'counter_clockwise': 1, 'clockwise': -1}
    for row in table.table()[0]:
        row = dict(zip((name for name, _ in COLUMNS), row))
        rows.setdefault(senses[row['sense']], []).append(row)
    for sense, found in table.analyses().items():
        places, lows = found.on_map[:, :2], found.on_map[:, 2]
        reach = 0.5 * np.linalg.norm(found.on_map[:, 3:5] - places, axis=1)
        single, bottom = np.arange(len(places)) >= table.largest_number, math.nan  # the others: refined, or not found
        for row in rows.get(sense, []):
            place = np.array([row['x'], row['y']])
            away = np.linalg.norm(places - place, axis=1)
            single &= away > reach
            if row['trap'] == 1:
                bottom = float(lows[away.argmin()])
            traps.append(FilmTrap(
                _placed('planar', place), _placed('planar', np.array([row['pass_x'], row['pass_y']])), row['depth'],
                row['temperature'], sense, row['way_out'], row['trap'], row['time_held'], row['held_at_least'],
                row['escape'], friction))
        warm = film_temperature(solver) if single.any() else None
        for x, y, low, pass_x, pass_y, high in found.on_map[single]:
            node = np.linalg.norm(points - (x, y), axis=1).argmin()
            place = _bottom(points, found.energy_map, np.array([x, y]), math.hypot(pass_x - x, pass_y - y))
            traps.append(FilmTrap(_placed('planar', place), _placed('planar', np.array([pass_x, pass_y])),
                                  float(high - low), float(warm[node]), sense))
        energies.append(FilmVortexEnergy(sense, found.energy_map, bottom, list(found.notes)))
    return sorted(traps, key=lambda trap: (not trap.number, -trap.depth)), energies


def film_signals(solver) -> list:
    """[FilmVortexSignal] of the pairs of the last resonance solve: the field vortex_signal of their waves."""
    record, response = solver.splitting_record, None if solver.vortices is None else solver.vortices.response
    if record is None or response is None or solver.eigen_solve is None or record.solve is not solver.eigen_solve:
        return []
    pairs = {}                                 # number at rest -> its waves
    for resonance in solver.eigen_solve.resonances:
        if resonance.number in record.pairs:
            pairs.setdefault(record.pairs[resonance.number][0], []).append(resonance)
    return [FilmVortexSignal([int(own.number) for own in waves], float(np.mean([own.frequency for own in waves])),
                             response.pair_map(at_rest)) for at_rest, waves in pairs.items()]


def film_light(space, patterns) -> np.ndarray | None:
    """(n,) light of all light_pattern.LightPattern on the film over its largest value; None without one."""
    if not patterns:
        return None
    light = _nodal(space, sum(pattern.strength(space) * pattern.shape(space)[0] for pattern in patterns))
    return np.maximum(light, 0.0) / light.max()


def film_scene(solver, title='', vortex_history=None, light_patterns=()) -> FilmScene:
    """FilmScene of a solved film solver; vortex_history: the vortex_motion.VortexHistory to draw paths from (None: that
    of a run in time); light_patterns: the LightPattern on the film. ResultNotSolved before a solve."""
    if solver._profile is None:
        raise ResultNotSolved(f'{solver.label}: the picture of the film needs a solve first')
    space, notes = solver.static_space, []
    kind, axis = space.kind, _axis(solver)
    positions = _placed(kind, space.dof_points, axis)
    mirrors = []
    if solver.mirror_axes:
        low, high = (_placed(kind, reach(solver.mesh.points, axis=0), axis) for reach in (np.min, np.max))
        for side in solver.mirror_sides:
            across = 'xzy'.index(side[0]) if kind == 'outline' else 'xyz'.index(side[0])
            mirrors.append(FilmMirror(across, float((low if side.endswith('_lo') else high)[across])))
    cells, free = film_cells(solver)
    stepper, waves, changes, snapshots, moving = solver.time_stepper, [], [], None, None
    if stepper is None:
        waves, changes = film_waves(solver, notes)
    elif solver.view_states is not None:
        snapshots = solver.view_states.snapshots(stepper)
        if snapshots is not None and solver.view_states.stride > 1:
            notes.append(f'{len(snapshots.times)} moments of the run are kept')
    background = solver.background_velocity(space)
    flow = None if background is None else nodal_vectors(space, background)
    vortices, pins, currents = [], [], []
    if solver.vortices is not None and kind == 'outline':
        currents = _ring_currents(solver, positions)
        vortices, pins = _outline_vortices(solver, vortex_history, notes)
        if vortices:
            notes.append('The flow is drawn averaged around the axis, as the waves feel it')
        if any(radii is not None and index not in solver.vortices.singles
               for index, (_, _, radii, _) in enumerate(solver.vortices._rings)):
            notes.append('An axisymmetric model spreads its vortices evenly around the axis')
    elif solver.vortices is not None and kind == 'surface':
        history = vortex_history
        if history is None and stepper is not None:
            history = solver.vortices.history
        vortices, pins, currents = _surface_vortices(solver, history, notes)
    elif solver.vortices is not None:
        history = vortex_history
        if history is None and stepper is not None:
            history = solver.vortices.history
        vortices, pins, currents, moving = _planar_vortices(solver, history, notes)
    if solver.solid_face is None:
        bodies, shapes = film_bodies(solver, mirrors), None
    else:
        bodies, shapes = _round_bodies(solver)
        lowest = min(float(own.positions[:, 2].min()) for own in bodies)
        if solver.mesh.points[np.unique(solver.mesh.triangles[solver.solid_face.elements]), 1].min() < (
                solver.solid_face.height + 1.01 * lowest):
            notes.append(f'The solid goes on below: only its upper {-1e6 * lowest:.3g} um are drawn')
        if shapes is not None and (waves or snapshots is not None):
            under = solver.solid_modes.at_entities(solver.mesh, space.dof_entities)[0]
            shapes = np.concatenate([np.moveaxis(under, 2, 0), shapes], axis=1)
            if any(wave.solid_amplitudes is None for wave in waves) or (
                    snapshots is not None and snapshots.solid_amplitudes is None):
                shapes = None
        else:
            shapes = None
        if shapes is None and (waves or snapshots is not None):
            notes.append('The solid vibrates too; its own motion is not drawn')
    if kind == 'surface' and solver.vortex_traps is not None:
        notes.append('The traps for vortices are not drawn here: the trap_table has their places, the field vortex_energy the '
                     'energy of a vortex over the film')
    corners = film_corners(solver, positions, changes)
    traps, vortex_energies = film_traps(solver)
    speeds = np.asarray(solver.sound_speed())[~space.free_surface]
    scene = FilmScene(
        kind=KINDS[kind], positions=positions, cells=cells, free_surface=free,
        normals=lift_directions(solver, positions, mirrors), thickness=solver.profile.thickness,
        azimuthal_order=int(solver.azimuthal_order), bodies=bodies, waves=waves,
        snapshots=snapshots, flow=flow, moving_flow=moving,
        critical_speed=float(speeds.min()), vortices=vortices, pins=pins,
        currents=currents, traps=traps, vortex_energies=vortex_energies,
        vortex_signals=film_signals(solver), light=film_light(space, light_patterns),
        light_heating_left_out=bool(light_patterns) and solver.film_heat.surface_temperature is None,
        corners=corners, mirrors=mirrors, solid_shapes=shapes, title=title, notes=notes)
    for wave in scene.waves:
        wave.direction, wave.direction_text = wave_direction(scene, wave)
    return scene

