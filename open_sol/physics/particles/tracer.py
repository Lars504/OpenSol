"""Charged-particle push in static electric and magnetic fields (relativistic Lorentz force du/dt = (q / m) (E + v x B),
u = gamma v the momentum per mass) for many particles at once: the Boris pusher at a fixed step or Dormand-Prince 5(4)
with an adaptive step per particle, wall crossings found by bisection along the step, stop / specular / diffuse walls,
decimated trajectories and the time each particle spends per element. Host numpy; the fields come through a
ParticleFields object (module header)."""
# Frames: positions and velocities are 3D Cartesian always. 'planar' (a 2D model uniform along z): the drawn plane is
# (x, y) and z is free (no field depends on z; E_z = 0 from V(x, y), B_z = 0 from A_z), so a particle may drift along z
# (E x B, gyration about an in-plane B) and only its (x, y) meets walls. 'axisymmetric' (an (r, z) drawing rotated about
# its left edge): space (X, Y, Z) with Z the axis, plane point (hypot(X, Y), Z), plane vectors (F_r, F_z) -> (F_r X / r,
# F_r Y / r, F_z) (no azimuthal E or B), the azimuth is free (canonical angular momentum is conserved by the field, to
# the step accuracy by the push). '3d': plane = space.
# ParticleFields contract: frame, dimensions (d of the plane), n_elements, length_scale [m], element_height
#   (n_elements,) [m] (the smallest height of each element: limits the adaptive step);
#   locate(plane (n, d)) -> located set with .element (n,) int64 (-1 outside), .free (n,) bool, .take(index) and
#   .replaced(rows, other); sample(located, plane) -> (E (n, d), B (n, d), V (n,)) plane components (0 where absent or
#   outside); wall(element (k,), plane (k, d)) -> (wall index (k,) int64, unit normal (k, d) out of the free region) of
#   the face of the free element `element` that a crossing point lies on: the normal of the surface locate() ends the
#   free region at, in that point (on a curved wall a chord's normal can send a grazing particle back into the wall),
#   called once per batch of recorded hits, in their order; walk (optional, residence.ElementWalk; None: the dwell time
#   of a step is booked whole on one element, as below; with a walk it is split exactly at the faces it crosses).
# Boris (fixed step): x at whole steps, u at half steps (u^-1/2 from a backward half push, the end u from a forward
# one), the magnetic rotation with t = (q dt / 2 m gamma-) B, s = 2 t / (1 + t^2): |u| is exact in a pure B (energy to
# round-off), the rotation angle per step 2 atan(omega dt / 2) (gyro-phase error (omega dt)^3 / 12 per step, radius
# (omega dt)^2 / 8), E x B drift exact.
# A step whose end leaves the free region is bisected on its straight segment (x is linear in a leapfrog step) to
# CROSSING_TOLERANCE x length_scale; the hit's u is u^n+1/2 + (q / m) E (s - 1/2) dt (exact in a uniform E). A specular
# wall mirrors the step end through the wall plane (no lost time), a diffuse one restarts the particle at the last free
# point with a Lambert direction; a step that jumps a wall thinner than its length is not seen (keep steps short: the
# automatic step does). Dwell time of a reflected step: up to the hit on the first element, the rest on the end element.
# Adaptive (Dormand-Prince 5(4) on (x, u), FSAL): error per step max(|dx| / (tolerance L), |du| / (tolerance (|u| +
# speed_scale))) <= 1; a step with a stage outside the free region is halved, and at min_step a straight probe of 2
# min_step finds the wall (or moves on). Energy is not exact in a pure B (drifts with the tolerance). A step moves at
# most TRANSIT_FRACTION of the particle's element height (_transit_step): the error test cannot see a wall between the
# stages (field-free steps would grow without bound), and the dwell time of a step is booked on its first element.
# steps counts accepted steps, wall contacts and probes.
# launched False: a particle that is not traced (status not_emitted: the emitter's field holds it back).
# Sticking: STALL_CONTACTS reflections in successive steps that leave the particle in place mark it as stuck (counter
# 'stuck_particles'): a corner narrower than the step, or a force pressing it on the wall. Boris carries on (it may come
# free); an adaptive particle ends (step_underflow), as its time hardly advances.
from dataclasses import dataclass
import math

import numpy as np

from ...core.constants import C0
from ...core.field_lines import DORMAND_PRINCE_A, DORMAND_PRINCE_ERROR
from .residence import accelerated_time_fraction

PLANAR, AXISYMMETRIC, SPACE = 'planar', 'axisymmetric', '3d'
FRAMES = (PLANAR, AXISYMMETRIC, SPACE)
METHODS = ('boris', 'adaptive')
INTERACTIONS = ('stop', 'specular', 'diffuse')
STOP, SPECULAR, DIFFUSE = range(len(INTERACTIONS))
STATUS_NAMES = ('flying', 'stopped', 'max_steps', 'invalid_start', 'step_underflow', 'not_emitted')
FLYING, STOPPED, MAX_STEPS, INVALID_START, STEP_UNDERFLOW, NOT_EMITTED = range(len(STATUS_NAMES))
CROSSING_TOLERANCE = 1e-10   # x length_scale: bisection of a wall crossing ends below this segment length
MAX_BISECTIONS = 64
DWELL_CHUNK = 1 << 20        # (element, duration) entries buffered before one bincount
_SAFETY = 0.9
_GROWTH_LIMITS = (0.2, 5.0)
_ITERATIONS_PER_STEP = 8     # adaptive loop guard: iterations per allowed step (rejections included)
_REGROW_STEPS = 16.0         # x min_step: the step after a wall event or probe
_MIN_STEP_FRACTION = 1e-6    # default min_step: x the shorter of the first step and the shortest start _transit_step
TRANSIT_FRACTION = 0.25      # at most this fraction of an element crossed per adaptive (and automatic Boris) step
STALL_CONTACTS = 100         # successive reflections without moving: stuck
_STALL_LENGTHS = 10.0        # x the crossing tolerance: 'without moving'
_C2 = C0 * C0


# ---- frames ----
def to_plane(frame, position) -> np.ndarray:
    """(n, d) drawn-plane points of (n, 3) space positions (module header)."""
    if frame == PLANAR:
        return np.ascontiguousarray(position[:, :2])
    if frame == AXISYMMETRIC:
        return np.column_stack([np.hypot(position[:, 0], position[:, 1]), position[:, 2]])
    return np.ascontiguousarray(position)


def to_space(frame, position, vectors) -> np.ndarray:
    """(n, 3) space vectors of (n, d) plane vectors at (n, 3) space positions."""
    if frame == PLANAR:
        return np.column_stack([vectors[:, 0], vectors[:, 1], np.zeros(len(vectors))])
    if frame == AXISYMMETRIC:
        radius = np.hypot(position[:, 0], position[:, 1])
        on_axis = radius <= 0.0
        cosine = np.where(on_axis, 1.0, position[:, 0] / np.where(on_axis, 1.0, radius))
        sine = np.where(on_axis, 0.0, position[:, 1] / np.where(on_axis, 1.0, radius))
        return np.column_stack([vectors[:, 0] * cosine, vectors[:, 0] * sine, vectors[:, 1]])
    return np.asarray(vectors, dtype=np.float64)


def plane_to_space(frame, plane) -> np.ndarray:
    """(n, 3) space positions of drawn-plane points (planar: z = 0; axisymmetric: azimuth 0, X = r)."""
    plane = np.asarray(plane, dtype=np.float64)
    if frame == PLANAR:
        return np.column_stack([plane[:, 0], plane[:, 1], np.zeros(len(plane))])
    if frame == AXISYMMETRIC:
        return np.column_stack([plane[:, 0], np.zeros(len(plane)), plane[:, 1]])
    return plane.copy()


def azimuth(position) -> np.ndarray:
    """Azimuth atan2(Y, X) [rad] of axisymmetric space positions."""
    return np.arctan2(position[:, 1], position[:, 0])


# ---- kinematics ----
def lorentz_gamma(u) -> np.ndarray:
    return np.sqrt(1.0 + np.einsum('nc,nc->n', u, u) / _C2)


def kinetic_energy(u, mass) -> np.ndarray:
    """(gamma - 1) m c^2 [J] of momenta per mass u (n, 3) [m/s], written m |u|^2 / (gamma + 1) (no cancellation)."""
    return mass * np.einsum('nc,nc->n', u, u) / (lorentz_gamma(u) + 1.0)


def momentum_per_mass(energy, mass) -> np.ndarray:
    """|u| = gamma v [m/s] of kinetic energies [J]: sqrt(K (K + 2 m c^2)) / (m c)."""
    energy = np.asarray(energy, dtype=np.float64)
    return np.sqrt(energy * (energy + 2.0 * mass * _C2)) / (mass * C0)


def boris_push(u, E, B, charge_mass, dt) -> np.ndarray:
    """u after one Boris step dt (half electric kick, magnetic rotation at gamma of the kicked u, half kick)."""
    half = 0.5 * charge_mass * dt
    minus = u + half * E
    t = (half / lorentz_gamma(minus))[:, None] * B
    s = 2.0 * t / (1.0 + np.einsum('nc,nc->n', t, t))[:, None]
    prime = minus + np.cross(minus, t)
    return minus + np.cross(prime, s) + half * E


def _rhs(u, E, B, charge_mass) -> tuple:
    """(dx/dt, du/dt) = (u / gamma, (q / m) (E + u / gamma x B))."""
    velocity = u / lorentz_gamma(u)[:, None]
    return velocity, charge_mass * (E + np.cross(velocity, B))


def _norm(vectors) -> np.ndarray:
    return np.sqrt(np.einsum('nc,nc->n', vectors, vectors))


def around_axis(axis, cosine, rng) -> np.ndarray:
    """(n, 3) unit vectors at polar angles acos(cosine (n,)) about unit axes (n, 3), azimuths uniform from rng."""
    helper = np.where((np.abs(axis[:, 0]) > 0.9)[:, None], np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    first = np.cross(axis, helper)
    first /= _norm(first)[:, None]
    second = np.cross(axis, first)
    sine = np.sqrt(np.maximum(1.0 - cosine * cosine, 0.0))
    angle = 2.0 * math.pi * rng.random(len(axis))
    return (cosine[:, None] * axis + (sine * np.cos(angle))[:, None] * first
            + (sine * np.sin(angle))[:, None] * second)


# ---- records ----
class Trajectories:
    """Decimated polylines in the drawn plane: at most `points` (even) recorded points per particle plus its end point;
    a full row keeps every second point and doubles its stride, so a long flight keeps an even coverage."""

    def __init__(self, count, points, dimensions):
        self.points = max(2, int(points) + (int(points) % 2))
        self.buffer = np.zeros((count, self.points + 1, dimensions))
        self.count = np.zeros(count, dtype=np.int64)
        self.stride = np.ones(count, dtype=np.int64)
        self.skipped = np.zeros(count, dtype=np.int64)

    def start(self, index, plane) -> None:
        self.buffer[index, 0] = plane
        self.count[index] = 1

    def record(self, index, plane) -> None:
        """One step of particles `index` ending at plane points (k, d)."""
        self.skipped[index] += 1
        due = self.skipped[index] >= self.stride[index]
        if not due.any():
            return
        rows, plane = index[due], plane[due]
        self.skipped[rows] = 0
        full = rows[self.count[rows] >= self.points]
        if full.size:
            half = self.points // 2
            self.buffer[full, :half] = self.buffer[full, 0:self.points:2]
            self.count[full] = half
            self.stride[full] *= 2
        self.buffer[rows, self.count[rows]] = plane
        self.count[rows] += 1

    def finish(self, index, plane) -> None:
        """The end point of particles `index` (always kept, in the reserved last slot)."""
        last = np.minimum(self.count[index], self.points)
        self.buffer[index, last] = plane
        self.count[index] = last + 1

    def polylines(self) -> tuple:
        """(points (m, d), start (n + 1,) offsets per particle)."""
        start = np.zeros(len(self.count) + 1, dtype=np.int64)
        np.cumsum(self.count, out=start[1:])
        keep = np.arange(self.buffer.shape[1])[None, :] < self.count[:, None]
        return self.buffer[keep], start

    @property
    def nbytes(self) -> int:
        return int(self.buffer.nbytes + 3 * self.count.nbytes)


class DwellTime:
    """Time [s] spent per element, summed over particles, and the same weighted by each particle's charge flow [A]
    (-> charge [C]): (element, duration, weight) entries buffered, one bincount per DWELL_CHUNK."""

    def __init__(self, n_elements):
        self.n_elements = int(n_elements)
        self.time = np.zeros(self.n_elements)
        self.charge = np.zeros(self.n_elements)
        self._entries = []
        self._size = 0

    def add(self, element, duration, weight) -> None:
        """Particles in elements (k,) for durations [s] with charge flows [A] (scalars or (k,)); -1 elements skipped."""
        element = np.array(element, dtype=np.int64)
        duration = np.broadcast_to(np.asarray(duration, dtype=np.float64), element.shape)
        weight = np.broadcast_to(np.asarray(weight, dtype=np.float64), element.shape)
        inside = element >= 0
        if not inside.all():
            element, duration, weight = element[inside], duration[inside], weight[inside]
        self._entries.append((element, np.array(duration), weight * duration))
        self._size += element.size
        if self._size >= DWELL_CHUNK:
            self.flush()

    def flush(self) -> None:
        if not self._entries:
            return
        element = np.concatenate([entry[0] for entry in self._entries])
        self.time += np.bincount(element, weights=np.concatenate([entry[1] for entry in self._entries]),
                                 minlength=self.n_elements)
        self.charge += np.bincount(element, weights=np.concatenate([entry[2] for entry in self._entries]),
                                   minlength=self.n_elements)
        self._entries, self._size = [], 0


@dataclass(frozen=True, eq=False)
class ParticleTrace:
    """One trace: per particle status (n,) int8 (STATUS_NAMES), steps (n,), end space position (n, 3) [m], end plane
    point (n, d), end momentum per mass u (n, 3) [m/s], end time (n,) [s], start / end kinetic energy (n,) [J], total
    energy change (n,) [J] (kinetic + q V: 0 in exact static fields), wall (n,) int64 of a stopped particle (-1 else);
    hits (every wall contact, absorbed or reflected): particle, wall, time, plane point (h, d), kinetic energy [J],
    reflected; trajectories (points (m, d), start (n + 1,)); dwell time [s] and charge-flow x time [C] per element;
    counters."""
    status: np.ndarray
    steps: np.ndarray
    end_position: np.ndarray
    end_plane: np.ndarray
    end_momentum: np.ndarray
    end_time: np.ndarray
    start_energy: np.ndarray
    end_energy: np.ndarray
    energy_change: np.ndarray
    wall: np.ndarray
    hit_particle: np.ndarray
    hit_wall: np.ndarray
    hit_time: np.ndarray
    hit_plane: np.ndarray
    hit_energy: np.ndarray
    hit_reflected: np.ndarray
    points: np.ndarray
    line_start: np.ndarray
    dwell_time: np.ndarray
    dwell_charge: np.ndarray
    counters: dict

    @property
    def n_particles(self) -> int:
        return len(self.status)


class _Run:
    """State shared by both integrators: fields, species, records, the wall table and the counters."""

    def __init__(self, fields, charge, mass, weight, interactions, seed, trajectory_points):
        self.fields = fields
        self.frame = fields.frame
        self.walk = getattr(fields, 'walk', None)
        self.charge, self.mass = float(charge), float(mass)
        self.charge_mass = self.charge / self.mass
        self.weight = np.asarray(weight, dtype=np.float64)
        self.interactions = np.asarray(interactions, dtype=np.int64)
        self.rng = np.random.default_rng([int(seed), 1])
        self.tolerance = CROSSING_TOLERANCE * float(fields.length_scale)
        count = len(self.weight)
        self.trajectories = Trajectories(count, trajectory_points, fields.dimensions)
        self.dwell = DwellTime(fields.n_elements)
        self.status = np.full(count, INVALID_START, dtype=np.int8)
        self.steps = np.zeros(count, dtype=np.int64)
        self.end_position = np.full((count, 3), np.nan)
        self.end_momentum = np.full((count, 3), np.nan)
        self.end_time = np.zeros(count)
        self.end_potential = np.zeros(count)
        self.wall = np.full(count, -1, dtype=np.int64)
        self.stalls = np.zeros(count, dtype=np.int64)            # successive reflections without moving
        self.stall_step = np.full(count, -2, dtype=np.int64)     # steps at the latest of them
        self.stuck = np.zeros(count, dtype=bool)
        self.hits = []
        self.counters = {'iterations': 0, 'located_points': 0, 'sampled_points': 0, 'bisections': 0,
                         'wall_hits': 0, 'reflections': 0}   # iterations: rounds of the integrator loop

    # -- fields --
    def locate(self, position):
        self.counters['located_points'] += len(position)
        return self.fields.locate(to_plane(self.frame, position))

    def sample(self, located, position) -> tuple:
        """(E (n, 3), B (n, 3), V (n,)) in space components."""
        self.counters['sampled_points'] += len(position)
        E, B, V = self.fields.sample(located, to_plane(self.frame, position))
        return to_space(self.frame, position, E), to_space(self.frame, position, B), V

    # -- dwell time --
    def book(self, particles, element, duration, start, end, end_element, velocity=None, whole=None) -> None:
        """Residence of `particles` that moved from start (k, 3) in `element` to end (k, 3) in `end_element` within
        `duration` (k,) [s]. Without a walk the whole time goes to `whole` (default `element`); with one it is split at
        the faces of the straight move: linear in time, or from `velocity` (k, 3) at its start under constant
        acceleration (residence module header)."""
        weight = self.weight[particles]
        if self.walk is None:
            self.dwell.add(element if whole is None else whole, duration, weight)
            return
        duration = np.broadcast_to(np.asarray(duration, dtype=np.float64), np.shape(element))
        moved = element != end_element
        stayed = ~moved
        self.dwell.add(element[stayed], duration[stayed], weight[stayed])
        if not moved.any():
            return
        start, end, duration, weight = start[moved], end[moved], duration[moved], weight[moved]
        row, cell, low, high, _ = self.walk.pieces(element[moved], to_plane(self.frame, start),
                                                   to_plane(self.frame, end))
        if velocity is not None:
            chord, velocity = end - start, velocity[moved]
            if self.frame == PLANAR:   # z crosses nothing
                chord, velocity = chord[:, :2], velocity[:, :2]
            length = np.einsum('kc,kc->k', chord, chord)
            share = np.clip(duration * np.einsum('kc,kc->k', velocity, chord) / np.maximum(length, 1e-300), 0.0, 2.0)
            low, high = (accelerated_time_fraction(fraction, share[row]) for fraction in (low, high))
        self.dwell.add(cell, (high - low) * duration[row], weight[row])

    # -- walls --
    def cross(self, start, end, element) -> tuple:
        """(fraction s (k,), crossing point (k, 3), last free point (k, 3), its element (k,)) of the segments start ->
        end (start free, end not), bisected until shorter than the tolerance."""
        start, end, element = start.copy(), end.copy(), element.copy()
        low, high = np.zeros(len(start)), np.ones(len(start))
        for _ in range(MAX_BISECTIONS):
            if not len(start) or float(_norm(end - start).max()) <= self.tolerance:
                break
            self.counters['bisections'] += 1
            middle = 0.5 * (start + end)
            fraction = 0.5 * (low + high)
            located = self.locate(middle)
            free = located.free
            start = np.where(free[:, None], middle, start)
            end = np.where(free[:, None], end, middle)
            low, high = np.where(free, fraction, low), np.where(free, high, fraction)
            element = np.where(free, located.element, element)
        return 0.5 * (low + high), 0.5 * (start + end), start, element

    def wall_of(self, element, crossing) -> tuple:
        """(wall index (k,), unit space normal (k, 3) out of the free region) at crossing points (k, 3)."""
        wall, normal = self.fields.wall(element, to_plane(self.frame, crossing))
        normal = to_space(self.frame, crossing, normal)
        return np.asarray(wall, dtype=np.int64), normal / np.maximum(_norm(normal), 1e-300)[:, None]

    def record_hits(self, particles, wall, time, crossing, momentum, reflected) -> None:
        self.counters['wall_hits'] += len(particles)
        self.counters['reflections'] += int(np.count_nonzero(reflected))
        self.hits.append((particles, wall, time, to_plane(self.frame, crossing), kinetic_energy(momentum, self.mass),
                          reflected))

    def note_reflections(self, particles, moved) -> None:
        """Reflected particles that moved by `moved` (k,) [m] in this step (steps not yet counted up): marks those
        stuck after STALL_CONTACTS successive steps without moving."""
        still = moved <= _STALL_LENGTHS * self.tolerance
        successive = self.stall_step[particles] == self.steps[particles] - 1
        stalls = np.where(still, np.where(successive, self.stalls[particles], 0) + 1, 0)
        self.stalls[particles] = stalls
        self.stall_step[particles] = np.where(still, self.steps[particles], -2)
        self.stuck[particles[stalls >= STALL_CONTACTS]] = True

    def lambert(self, momentum, normal) -> np.ndarray:
        """Momenta of the same size in cosine-law directions about -normal (into the free region)."""
        cosine = np.sqrt(self.rng.random(len(momentum)))
        return _norm(momentum)[:, None] * around_axis(-normal, cosine, self.rng)

    def finish(self, particles, position, momentum, time, status, located=None, potential=None, wall=None) -> None:
        """End records of particles (the potential at the end from `potential` or a sample at `located`)."""
        if potential is None:
            potential = self.sample(located, position)[2] if len(particles) else np.zeros(0)
        self.status[particles] = status
        self.end_position[particles] = position
        self.end_momentum[particles] = momentum
        self.end_time[particles] = time
        self.end_potential[particles] = potential
        if wall is not None:
            self.wall[particles] = wall
        self.trajectories.finish(particles, to_plane(self.frame, position))

    def result(self, start_energy, start_potential) -> ParticleTrace:
        self.dwell.flush()
        end_energy = np.where(np.isfinite(self.end_momentum).all(axis=1),
                              kinetic_energy(np.nan_to_num(self.end_momentum), self.mass), np.nan)
        change = end_energy + self.charge * self.end_potential - start_energy - self.charge * start_potential
        hits = [np.concatenate(column) for column in zip(*self.hits)] if self.hits else None
        dims = self.fields.dimensions
        if hits is None:
            hits = [np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, dims)),
                    np.zeros(0), np.zeros(0, dtype=bool)]
        points, line_start = self.trajectories.polylines()
        self.counters['stuck_particles'] = int(np.count_nonzero(self.stuck))
        end_plane = np.full((len(self.status), dims), np.nan)
        ended = np.isfinite(self.end_position).all(axis=1)
        end_plane[ended] = to_plane(self.frame, self.end_position[ended])
        return ParticleTrace(self.status, self.steps, self.end_position, end_plane, self.end_momentum, self.end_time,
                             np.asarray(start_energy, dtype=np.float64), end_energy, change, self.wall, *hits, points,
                             line_start, self.dwell.time, self.dwell.charge, dict(self.counters))


# ---- the trace ----
def trace_particles(fields, charge, mass, start, momentum, weight, *, max_time, time_step, max_steps, interactions,
                    method='boris', seed=1, tolerance=1e-6, speed_scale=0.0, min_step=None,
                    trajectory_points=500, launched=None) -> ParticleTrace:
    """Push every particle from its start (n, 3) space positions [m] with momenta per mass u = gamma v (n, 3) [m/s]
    through `fields` (module header) until max_time [s], max_steps, or a stopping wall. charge [C], mass [kg] > 0;
    weight (n,) [A]: the charge flow each particle stands for (dwell charge). interactions: per wall index of
    fields.wall, one of STOP / SPECULAR / DIFFUSE. method 'boris': fixed time_step [s]; 'adaptive': Dormand-Prince
    5(4) from time_step, error tolerance (relative to length_scale and |u| + speed_scale [m/s]), each step at most
    TRANSIT_FRACTION of an element, min_step [s] (None: _MIN_STEP_FRACTION). seed: the diffuse-wall draws. launched
    (n,) bool: particles that fly (None: all); the others end at their start with status not_emitted."""
    if method not in METHODS:
        raise ValueError(f"trace_particles: method must be one of {', '.join(METHODS)}, got {method!r}")
    if fields.frame not in FRAMES:
        raise ValueError(f'trace_particles: unknown frame {fields.frame!r}')
    if not (mass > 0.0 and math.isfinite(mass)):
        raise ValueError(f'trace_particles: mass must be > 0, got {mass!r}')
    if not (max_time > 0.0 and time_step > 0.0 and int(max_steps) >= 1):
        raise ValueError(f'trace_particles: need max_time > 0, time_step > 0 and max_steps >= 1, got {max_time!r}, '
                         f'{time_step!r}, {max_steps!r}')
    start = np.asarray(start, dtype=np.float64).reshape(-1, 3)
    momentum = np.asarray(momentum, dtype=np.float64).reshape(-1, 3)
    if momentum.shape != start.shape or np.shape(weight) != (len(start),):
        raise ValueError('trace_particles: start, momentum (n, 3) and weight (n,) must agree')
    run = _Run(fields, charge, mass, weight, interactions, seed, trajectory_points)
    located = run.locate(start)
    E, B, potential = run.sample(located, start)
    start_energy = kinetic_energy(momentum, mass)
    flying = located.free
    if launched is not None:
        flying = flying & launched
        run.status[~launched] = NOT_EMITTED
    start_potential = np.where(flying, potential, 0.0)
    ids = np.flatnonzero(flying)
    run.trajectories.start(ids, to_plane(run.frame, start[ids]))
    if len(ids) < len(start):   # never traced: end where they started
        outside = np.flatnonzero(~flying)
        run.end_position[outside] = start[outside]
        run.end_momentum[outside] = momentum[outside]
    if ids.size:
        state = (ids, start[ids], momentum[ids], located.take(ids), E[ids], B[ids])
        if method == 'boris':
            _boris(run, state, float(max_time), float(time_step), int(max_steps))
        else:
            _adaptive(run, state, float(max_time), float(time_step), int(max_steps), float(tolerance),
                      float(speed_scale), min_step)
    return run.result(start_energy, start_potential)


def _boris(run, state, max_time, dt, max_steps) -> None:
    """Fixed-step leapfrog over the running particles (module header)."""
    ids, x, u, located, E, B = state
    charge_mass = run.charge_mass
    needed = max(1, math.ceil(max_time / dt * (1.0 - 1e-12)))
    n_steps = min(needed, max_steps)
    u = boris_push(u, E, B, charge_mass, -0.5 * dt)   # u^-1/2
    time = 0.0
    for step in range(n_steps):
        if not ids.size:
            break
        run.counters['iterations'] += 1
        if step:
            E, B, _ = run.sample(located, x)
        u_new = boris_push(u, E, B, charge_mass, dt)
        x_new = x + dt * (u_new / lorentz_gamma(u_new)[:, None])
        located_new = run.locate(x_new)
        duration = np.full(len(ids), dt)
        blocked = np.flatnonzero(~located_new.free)
        stopped = np.zeros(len(ids), dtype=bool)
        reached, reached_element = x_new, located_new.element   # end of each particle's first free move (run.book)
        if blocked.size:
            fraction, crossing, inside, element = run.cross(x[blocked], x_new[blocked], located.element[blocked])
            duration[blocked] = fraction * dt
            if run.walk is not None:   # x_new is mirrored in place below
                reached, reached_element = x_new.copy(), located_new.element.copy()
                reached[blocked], reached_element[blocked] = inside, element
            wall, normal = run.wall_of(element, crossing)
            kind = run.interactions[wall]
            hit_u = u_new[blocked] + charge_mass * E[blocked] * ((fraction - 0.5) * dt)[:, None]
            run.record_hits(ids[blocked], wall, time + fraction * dt, crossing, hit_u, kind != STOP)
            stop = kind == STOP
            if stop.any():
                rows = blocked[stop]
                stopped[rows] = True
                run.finish(ids[rows], crossing[stop], hit_u[stop], time + fraction[stop] * dt, STOPPED,
                           located=run.locate(inside[stop]), wall=wall[stop])
                run.steps[ids[rows]] += 1
            moved = []
            specular = kind == SPECULAR
            if specular.any():
                rows, n = blocked[specular], normal[specular]
                outward = np.maximum(np.einsum('kc,kc->k', u_new[rows], n), 0.0)
                u_new[rows] -= 2.0 * outward[:, None] * n
                beyond = np.maximum(np.einsum('kc,kc->k', x_new[rows] - crossing[specular], n), 0.0)
                x_new[rows] -= 2.0 * beyond[:, None] * n
                moved.append((rows, inside[specular]))
            diffuse = kind == DIFFUSE
            if diffuse.any():
                rows = blocked[diffuse]
                u_new[rows] = run.lambert(u_new[rows], normal[diffuse])
                x_new[rows] = inside[diffuse]
                moved.append((rows, inside[diffuse]))
            for rows, fallback in moved:   # a mirrored end beyond another wall (a corner): the last free point
                relocated = run.locate(x_new[rows])
                lost = ~relocated.free
                if lost.any():
                    x_new[rows[lost]] = fallback[lost]
                    relocated = run.locate(x_new[rows])
                located_new = located_new.replaced(rows, relocated)
                run.note_reflections(ids[rows], _norm(x_new[rows] - x[rows]))
            reflected = blocked[~stop]   # their clock runs on to the step end
            if reflected.size:
                after = located_new.element[reflected]
                run.book(ids[reflected], element[~stop], (1.0 - fraction[~stop]) * dt, inside[~stop], x_new[reflected],
                         after, whole=after)
        run.book(ids, located.element, duration, x, reached, reached_element)
        time = (step + 1) * dt
        if stopped.any():
            keep = ~stopped
            ids, x_new, u_new, located_new = ids[keep], x_new[keep], u_new[keep], located_new.take(np.flatnonzero(keep))
        x, u, located = x_new, u_new, located_new
        run.steps[ids] += 1
        run.trajectories.record(ids, to_plane(run.frame, x))
    if ids.size:   # u^N-1/2 -> u^N: a half Boris push (half kick, half rotation)
        E, B, potential = run.sample(located, x)
        run.finish(ids, x, boris_push(u, E, B, charge_mass, 0.5 * dt), time,
                   FLYING if n_steps == needed else MAX_STEPS, potential=potential)


def _transit_step(run, element, velocity, acceleration) -> np.ndarray:
    """Longest step [s] (n,) that moves a particle at most TRANSIT_FRACTION of its element's height: v h + a h^2 / 2 =
    d with a = |du/dt| (>= |dv/dt|), solved without cancellation (from rest sqrt(2 d / a); inf without speed and
    force). Planar: v in the plane only (z meets nothing)."""
    distance = TRANSIT_FRACTION * run.fields.element_height[element]
    speed = _norm(velocity[:, :2] if run.frame == PLANAR else velocity)
    rate = speed + np.sqrt(speed * speed + 2.0 * _norm(acceleration) * distance)
    return np.where(rate > 0.0, 2.0 * distance / np.maximum(rate, 1e-300), np.inf)


def _adaptive(run, state, max_time, initial_step, max_steps, tolerance, speed_scale, min_step) -> None:
    """Dormand-Prince 5(4) per particle (module header)."""
    ids, x, u, located, E, B = state
    charge_mass = run.charge_mass
    position_scale = tolerance * float(run.fields.length_scale)
    kx, ku = _rhs(u, E, B, charge_mass)
    time = np.zeros(len(ids))
    h = np.full(len(ids), min(initial_step, max_time))
    transit = _transit_step(run, located.element, kx, ku)
    if min_step is None:
        min_step = _MIN_STEP_FRACTION * min(initial_step, float(transit.min()))
    if not 0.0 < min_step < initial_step:
        raise ValueError(f'trace_particles: need 0 < min_step ({min_step:g}) < time_step ({initial_step:g})')
    for _ in range((max_steps + 4) * _ITERATIONS_PER_STEP):
        if not ids.size:
            break
        run.counters['iterations'] += 1
        h = np.minimum(np.minimum(h, transit), np.maximum(max_time - time, min_step))
        stages_x, stages_u = [kx], [ku]
        blocked = np.zeros(len(ids), dtype=bool)
        for row in DORMAND_PRINCE_A[1:]:
            point_x = x + h[:, None] * sum(a * stage for a, stage in zip(row, stages_x) if a != 0.0)
            point_u = u + h[:, None] * sum(a * stage for a, stage in zip(row, stages_u) if a != 0.0)
            point_located = run.locate(point_x)
            blocked |= ~point_located.free
            E, B, _ = run.sample(point_located, point_x)
            stage_x, stage_u = _rhs(point_u, E, B, charge_mass)
            stages_x.append(stage_x)
            stages_u.append(stage_u)
        delta_x = h[:, None] * sum(e * stage for e, stage in zip(DORMAND_PRINCE_ERROR, stages_x) if e != 0.0)
        delta_u = h[:, None] * sum(e * stage for e, stage in zip(DORMAND_PRINCE_ERROR, stages_u) if e != 0.0)
        error = np.maximum(_norm(delta_x) / position_scale,
                           _norm(delta_u) / (tolerance * (_norm(u) + speed_scale) + 1e-300))
        accept = ~blocked & (error <= 1.0)
        factor = np.clip(_SAFETY * np.maximum(error, 1e-10) ** -0.2, *_GROWTH_LIMITS)
        h_next = np.where(blocked, 0.5 * h, h * factor)
        ended = np.full(len(ids), -1, dtype=np.int8)
        if accept.any():
            rows = np.flatnonzero(accept)
            run.book(ids[rows], located.element[rows], h[rows], x[rows], point_x[rows], point_located.element[rows],
                     velocity=kx[rows])
            x[rows], u[rows] = point_x[rows], point_u[rows]
            kx[rows], ku[rows] = stages_x[-1][rows], stages_u[-1][rows]
            located = located.replaced(rows, point_located.take(rows))
            time[rows] += h[rows]
            run.steps[ids[rows]] += 1
            run.trajectories.record(ids[rows], to_plane(run.frame, x[rows]))
            ended[rows[time[rows] >= max_time * (1.0 - 1e-12)]] = FLYING
            ended[rows[(run.steps[ids[rows]] >= max_steps) & (ended[rows] < 0)]] = MAX_STEPS
        small = ~accept & (h <= min_step)
        ended[small & ~blocked & (ended < 0)] = STEP_UNDERFLOW
        probe = np.flatnonzero(small & blocked)
        if probe.size:
            stopped = _probe_walls(run, ids, probe, x, u, kx, ku, time, located, 2.0 * min_step)
            run.steps[ids[probe]] += 1
            ended[probe[stopped]] = STOPPED
            refreshed = probe[~stopped]
            if refreshed.size:   # moved, reflected or restarted: the new state's derivative
                particles = ids[refreshed]
                ended[refreshed[run.steps[particles] >= max_steps]] = MAX_STEPS
                ended[refreshed[run.stuck[particles]]] = STEP_UNDERFLOW
                ended[refreshed[time[refreshed] >= max_time * (1.0 - 1e-12)]] = FLYING
                fresh = run.locate(x[refreshed])
                located = located.replaced(refreshed, fresh)
                E, B, _ = run.sample(fresh, x[refreshed])
                kx[refreshed], ku[refreshed] = _rhs(u[refreshed], E, B, charge_mass)
                run.trajectories.record(ids[refreshed], to_plane(run.frame, x[refreshed]))
            h_next[probe] = _REGROW_STEPS * min_step
        done = ended >= 0
        finishing = np.flatnonzero(done & (ended != STOPPED))
        if finishing.size:
            E, _, potential = run.sample(located.take(finishing), x[finishing])
            for code in (FLYING, MAX_STEPS, STEP_UNDERFLOW):
                rows = finishing[ended[finishing] == code]
                if rows.size:
                    keep_rows = np.searchsorted(finishing, rows)
                    run.finish(ids[rows], x[rows], u[rows], time[rows], code, potential=potential[keep_rows])
        if done.any():
            keep = np.flatnonzero(~done)
            ids, x, u, kx, ku, time, h_next = ids[keep], x[keep], u[keep], kx[keep], ku[keep], time[keep], h_next[keep]
            located = located.take(keep)
        h = h_next
        transit = _transit_step(run, located.element, kx, ku)
    if ids.size:   # loop guard: rejections without end
        run.finish(ids, x, u, time, MAX_STEPS, located=located)


def _probe_walls(run, ids, rows, x, u, kx, ku, time, located, length) -> np.ndarray:
    """Particles `rows` whose step shrank to min_step against a wall: a straight probe of `length` [s] along their
    velocity either stays free (an Euler move) or crosses the wall (bisected): stop (end records), specular (u
    mirrored, restart at the last free point) or diffuse; x, u, time updated in place for the survivors. Returns bool
    per row: stopped."""
    end = x[rows] + length * kx[rows]
    probed = run.locate(end)
    stopped = np.zeros(rows.size, dtype=bool)
    free = probed.free
    if free.any():
        moved = rows[free]
        run.book(ids[moved], located.element[moved], length, x[moved], end[free], probed.element[free])
        x[moved] = end[free]
        u[moved] = u[moved] + length * ku[moved]
        time[moved] += length
    hit = np.flatnonzero(~free)
    if not hit.size:
        return stopped
    blocked = rows[hit]
    fraction, crossing, inside, element = run.cross(x[blocked], end[hit], located.element[blocked])
    run.book(ids[blocked], located.element[blocked], fraction * length, x[blocked], inside, element)
    wall, normal = run.wall_of(element, crossing)
    kind = run.interactions[wall]
    hit_u = u[blocked] + (fraction * length)[:, None] * ku[blocked]
    hit_time = time[blocked] + fraction * length
    run.record_hits(ids[blocked], wall, hit_time, crossing, hit_u, kind != STOP)
    stop = kind == STOP
    if stop.any():
        run.finish(ids[blocked[stop]], crossing[stop], hit_u[stop], hit_time[stop], STOPPED,
                   located=run.locate(inside[stop]), wall=wall[stop])
        stopped[hit[stop]] = True
    bounce = ~stop
    if bounce.any():
        targets = blocked[bounce]
        n = normal[bounce]
        reflected = hit_u[bounce] - 2.0 * np.maximum(np.einsum('kc,kc->k', hit_u[bounce], n), 0.0)[:, None] * n
        diffuse = kind[bounce] == DIFFUSE
        if diffuse.any():
            reflected[diffuse] = run.lambert(hit_u[bounce][diffuse], n[diffuse])
        u[targets] = reflected
        run.note_reflections(ids[targets], _norm(inside[bounce] - x[targets]))
        x[targets] = inside[bounce]
        time[targets] = hit_time[bounce]
    return stopped
