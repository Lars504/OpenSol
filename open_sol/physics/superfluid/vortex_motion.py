"""Motion of point vortices on a planar superfluid film: carried by the local superfluid velocity, slowed by mutual
friction with the resting normal fluid, held by pins, released by holes and edges, born in pairs where the flow is fast,
removed when opposite vortices meet or one reaches an edge. Host numpy."""
# Vortex i moves with the velocity c_i = v_i that vortex_flow.FlowSolution.vortex_velocities gives (all others, the
# images in the edges, the currents around holes, the slope of the film) + g_i of the waves at its place + u_i of a
# pinning site around it (vortex_pinning.py). With the normal fluid clamped (v_n = 0) and the friction coefficients a,
# a' (rho_n B / (2 rho) and rho_n B' / (2 rho) of Hall and Vinen, both 0 at zero temperature), s = the sign of n_i:
#   x_i' = (1 - a') c_i - a s z x c_i,      x_i' = 0 of a vortex that a pin holds.
# Removal at the capture distance: an opposite pair annihilates (unequal quantum numbers leave the rest at the place of
# the larger one, held if that one was); at the outer edge a vortex is gone; at a hole it adds its quanta to the current
# around that hole, so the circulation far away does not jump. The sound a moving vortex sends out is not here.
#
# Energy H = the energy of the flow + that of the sites (grad_i H = kappa n_i D_i z x (c_i - g_i)). The ledger books
#   friction_loss = int a sum_i kappa |n_i| D_i c_i^2 dt,  work = -int sum_i kappa n_i D_i (z x g_i) . x_i' dt  (waves)
# (with the weights of the steps) and the jumps capture_loss (a site catches a vortex and moves it to its centre),
# removal_loss (vortices vanish), release_work (vortices appear at an edge or as a pair), each from the energies before
# and after, so that
#   H + friction_loss + capture_loss + removal_loss - release_work - work = const   (VortexHistory.balance: the check).
# H does not hold the waves: release_work is what the flow of the vortices gained, whoever paid for it, and in a run in
# time the waves lose nothing for a new vortex.
#
# A film that moves (vortex_drift.FilmNow, runs in time): g_i holds its waves, what light and heat push, and the drift on
# the slope that the film has on top of the one at rest, all at the end of the film's step. Steps resolve the waves, so
# vortices ride on the film as it is and nothing needs a mean over a wave.
# With a friction_law a is a(T0) law(T) / law(T0) at the film temperature T beside each vortex.
#
# Over a film at rest `_correct` keeps H + losses - release_work at its value by small steps back (vortex_energy.py says why).
# A film in motion takes no such steps: what its waves do to the vortices is known to 1e-3 of itself only.
#
# shaking_loss (vortex_pinning.Pinning.shake) is a report outside this sum. Without pins and release no energy is
# computed at a removal (one more solve): removal_loss is NaN from the first one on.
#
# Release (only with a release_velocity v_r): when the speed v along an edge line of a hole (edge_nucleation: of the
# outer line too) exceeds v_r, one quantum appears beside the fastest place, of the sense that slows the flow there.
# The hole loses the quantum; at an outer line the circulation of the film changes. Its place: RELEASE_MARGIN x s* into
# the film (s* = vortex_pinning.release_distance, the top of the barrier at a straight wall under an even flow), or
# RELEASE_GROWTH^k x that, the first one where the flow outdoes the pull of the vortex's own image RELEASE_PULL times:
# round a hole the flow falls with the distance and the image pulls less far. A vortex nearer the wall would fall back,
# and be released again for ever. With N quanta round a hole of radius b the flow wins beyond r^2 = b^2 N / (N - 1):
# the last quantum is never carried off by its own flow, however fast that is; no place found: no release.
# A vortex near its hole leaves the speed on the far side as it was (image), and turns that beside it around: this must
# not count as a reason for the next one. So the speed along a line, less what the vortices it released can add to it at
# most, kappa |n| / (pi x distance) each (vortex and image at a straight wall), has to exceed v_r. A real edge decides
# v_r: without roughness s* is a core radius only at tens of m/s, far above the speed of third sound.
#
# Pairs inside the film (only with a pair_velocity): vortex_pairs.py, after pins and edges.
#
# Order: pins and edges act at the start of `advance` and after every accepted step, never inside one; `held` is fixed
# in the stages. Each vortex changes its state at most once per step.
#
# Time steps: Dormand - Prince 5(4), the error of each vortex measured against its distance to the nearest vortex or
# edge (POSITION_TOLERANCE x that distance per step), near a site also against Pinning.room. Over a film in motion an
# error of FILM_TOLERANCE x the way that g_i carries the vortex in the step is allowed as well: g_i is read to 1e-3 of
# itself at best (vortex_drift.py), a finer path would follow the errors of the fit. A step that leaves the film is
# repeated shorter. Every stage is one solve with the same factor. No step is longer than Pinning.step_limit,
# which keeps a vortex from jumping over a site.
import math
from dataclasses import dataclass

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_drift import FilmNow
from .vortex_energy import LARGEST, book, steps_back
from .vortex_flow import turned
from .vortex_pairs import (MOST_PAIRS, RELEASE_GROWTH, RELEASE_MARGIN, RELEASE_PULL, RELEASE_REACH, RELEASE_TRIES,
                           PairNucleation)
from .vortex_pinning import FREE, new_ledger, release_distance

POSITION_TOLERANCE = 1e-7      # error of a step / distance to the nearest vortex or edge
FILM_TOLERANCE = 1e-4          # .. or, over a film in motion, / the way it carries the vortex, which is known to 1e-3
MAX_STEPS = 200000             # tried steps of one advance
FIRST_STEP = 0.05              # x distance / speed
STUCK_STEP = 1e-6              # x distance / speed: a shorter step cannot leave the film
RECORD_LIMIT = 4096            # recorded instants: beyond, every second one is dropped and the spacing doubles
CORRECT_EVERY = 8              # steps between two steps back to the energy
_NODES = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
          (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
          (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
          (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_ERROR = np.array([71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40])


class VortexArray:
    """The vortices at one instant: positions (n, 2) [m], quanta (n,) int != 0, numbers (n,) (1-based, ascending, kept
    when others vanish), held (n,) int (vortex_pinning: FREE, SURFACE or the site that holds it), origins (n,) edge line
    that released it (-1: drawn), rests (n, 2) [m] Pinning.shake's last places of rest; hole_quanta (h,) int circulation
    around each hole; next_number of the next new vortex; quanta_of {number: quanta} of every one that ever was. lost:
    [(time, 'pair' | 'edge' | 'hole', numbers)]. events: all changes, [{'time' [s],
    'kind': 'capture' | 'release' | 'hole_release' | 'nucleation' | 'pair_nucleation' | 'pair' | 'edge' | 'hole',
    'vortex': number, 'quantum_number', 'x', 'y' [m]: of this vortex, just before the change (new ones: after), of the
    two of a pair also 'partner', 'partner_quantum_number', 'partner_x', 'partner_y'; 'site' or 'hole': 1-based (no
    site: held by the rough surface)}]."""
    _ROWS = ('positions', 'quanta', 'numbers', 'held', 'origins', 'rests')

    def __init__(self, positions, quanta, hole_quanta=()):
        self.positions = np.array(positions, dtype=np.float64).reshape(-1, 2)
        self.quanta = np.array(quanta, dtype=np.int64).reshape(-1)
        count = len(self.quanta)
        self.numbers = np.arange(1, count + 1)
        self.held = np.full(count, FREE, dtype=np.int64)
        self.origins = np.full(count, -1, dtype=np.int64)
        self.rests = np.full((count, 2), np.nan)
        self.hole_quanta = np.array(hole_quanta, dtype=np.int64).reshape(-1)
        self.next_number = count + 1
        self.quanta_of = dict(zip(self.numbers.tolist(), self.quanta.tolist()))
        self.lost, self.events = [], []

    def copy(self) -> 'VortexArray':
        other = VortexArray(self.positions, self.quanta, self.hole_quanta)
        for name in self._ROWS:
            setattr(other, name, getattr(self, name).copy())
        other.next_number, other.quanta_of, other.lost = self.next_number, dict(self.quanta_of), list(self.lost)
        other.events = [dict(event) for event in self.events]
        return other

    def add(self, position, quantum, origin=-1) -> int:
        """Number of a new free vortex."""
        number, self.next_number = self.next_number, self.next_number + 1
        self.quanta_of[number] = int(quantum)
        for name, value in zip(self._ROWS, (position, quantum, number, FREE, origin, (np.nan, np.nan))):
            old = getattr(self, name)
            setattr(self, name, np.concatenate([old, np.array([value], dtype=old.dtype)]))
        return number

    def event(self, time, kind, index, partner=None, **more) -> dict:
        """The entry of `events` for the vortex in row `index` (and `partner`) as they are now."""
        result = {'time': float(time), 'kind': kind}
        for name, row in (('', index), ('partner_', partner)):
            if row is not None:
                x, y = self.positions[row].tolist()
                result.update({name[:-1] or 'vortex': int(self.numbers[row]),
                               f'{name}quantum_number': int(self.quanta[row]), f'{name}x': x, f'{name}y': y})
        return {**result, **more}

    def __len__(self) -> int:
        return len(self.quanta)

    def solve(self, flow, positions=None):
        """FlowSolution of a FilmFlow (None: a vortex off the film) at these or other positions."""
        return flow.solve(self.positions if positions is None else positions, self.quanta,
                          CIRCULATION_QUANTUM * self.hole_quanta)

    def _drop(self, kept) -> None:
        for name in self._ROWS:
            setattr(self, name, getattr(self, name)[kept])

    def separations(self) -> np.ndarray:
        """(n, n) distances [m], inf on the diagonal."""
        apart = np.linalg.norm(self.positions[:, None] - self.positions, axis=-1)
        np.fill_diagonal(apart, np.inf)
        return apart

    def remove_close(self, edges, distance, time) -> bool:
        """Remove opposite pairs and vortices at an edge closer than `distance` [m]; whether anything was removed."""
        before = len(self.lost)
        while len(self) > 1:
            apart = np.where(self.quanta[:, None] * self.quanta < 0, self.separations(), np.inf)
            first, second = np.unravel_index(int(np.argmin(apart)), apart.shape)
            if not apart[first, second] < distance:
                break
            rest = int(self.quanta[first] + self.quanta[second])
            numbers = tuple(int(self.numbers[k]) for k in (first, second))
            self.lost.append((time, 'pair', numbers))
            self.events.append(self.event(time, 'pair', first, second))
            kept = np.ones(len(self), dtype=bool)
            large, small = (first, second) if abs(self.quanta[first]) >= abs(self.quanta[second]) else (second, first)
            kept[small] = False
            self.quanta[large] = rest
            kept[large] = rest != 0
            self._drop(kept)
        if len(self):
            away, _, loop, _ = edges.nearest(self.positions)
            reach = max(distance, 2.0 * edges.mismatch)        # nearer than that the mesh may end before the drawn edge
            gone = np.flatnonzero(away < reach)
            for index in gone:
                hole = int(edges.hole_of_loop[loop[index]])
                number, kind = int(self.numbers[index]), 'edge' if hole < 0 else 'hole'
                self.lost.append((time, kind, (number,)))
                self.events.append(self.event(time, kind, index, **({} if hole < 0 else {'hole': hole + 1})))
                if hole >= 0:
                    self.hole_quanta[hole] += self.quanta[index]
            if len(gone):
                self._drop(away >= reach)
        return len(self.lost) > before


@dataclass(eq=False)
class _Instant:
    """What the mover knows of vortices at one place: solution (FlowSolution), carried (n, 2) superfluid velocity
    without the pins, waves (n, 2) its part of the film in motion (None: none), mass (n,) D; velocity (n, 2) x_i',
    friction and work [W] (module header); drag (n,) as FilmNow.at_vortices, losses (n,) [W] friction of each."""
    solution: object
    carried: np.ndarray
    waves: np.ndarray | None
    mass: np.ndarray
    velocity: np.ndarray = None
    friction: float = 0.0
    work: float = 0.0
    drag: np.ndarray | None = None
    losses: np.ndarray | None = None


class VortexMotion:
    """Mover of a VortexArray on a FilmFlow: friction a >= 0 and transverse_friction a' (module header), core_radius a0
    [m], capture_distance [m] (None: 2 a0). pinning: a vortex_pinning.Pinning (None: no pins), may be set later;
    release_velocity [m/s] (None: holes keep their quanta), edge_nucleation: outer edges release vortices too;
    pair_velocity [m/s] (None: no pairs inside the film), most_pairs (vortex_pairs.PairNucleation: `pairs`)."""

    def __init__(self, friction=0.0, transverse_friction=0.0, core_radius=1e-10, capture_distance=None,
                 name='superfluid film', pinning=None, release_velocity=None, edge_nucleation=False,
                 pair_velocity=None, most_pairs=MOST_PAIRS):
        self.friction, self.transverse, self.core_radius = float(friction), float(transverse_friction), float(core_radius)
        self.capture = 2.0 * self.core_radius if capture_distance is None else float(capture_distance)
        if not (self.friction >= 0.0 and self.core_radius > 0.0 and self.capture > 0.0):
            raise ValueError(f'{name}: vortex motion needs a friction coefficient >= 0 and a core radius and capture '
                             'distance > 0')
        self.release_velocity = None if release_velocity is None else float(release_velocity)
        self.edge_nucleation = bool(edge_nucleation)
        if self.release_velocity is not None and not 0.0 < self.release_velocity < math.inf:
            raise ValueError(f'{name}: the release velocity of vortices must be > 0, got {release_velocity!r}')
        if self.edge_nucleation and self.release_velocity is None:
            raise ValueError(f'{name}: vortices from the outer edges need a release velocity')
        self.pairs = None if pair_velocity is None else PairNucleation(pair_velocity, most_pairs, self.capture, name)
        self.name, self.next_step, self.steps = name, None, 0
        self.pinning, self._own_ledger = pinning, new_ledger()
        self.friction_law = None               # f(T [K]): friction ~ f(T), friction itself is that at the setting
        self.heat = None                       # (m,) [J] friction left in each film element, where somebody collects it
        self.watch = None                      # vortex_areas.AreaClock

    @property
    def ledger(self) -> dict:
        """Energies [J] booked since the start (module header): that of the pinning, if there is one."""
        return self._own_ledger if self.pinning is None else self.pinning.ledger

    @property
    def makes_vortices(self) -> bool:
        return self.release_velocity is not None or self.pairs is not None

    def making_speeds(self) -> list:
        """(name, speed [m/s]) of the set thresholds."""
        speeds = [('release_velocity', self.release_velocity),
                  ('pair_velocity', None if self.pairs is None else self.pairs.velocity)]
        return [(name, speed) for name, speed in speeds if speed is not None]

    @property
    def tracked(self) -> bool:
        """Pins, edges or pairs act: energies are booked, and a single vortex is not followed on a fit."""
        return self.pinning is not None or self.makes_vortices

    def reset(self) -> None:
        """Back to the start of a run: step length, ledger, random numbers."""
        self.next_step, self.steps, self._own_ledger = None, 0, new_ledger()
        if self.pinning is not None:
            self.pinning.reset()
        if self.watch is not None:
            self.watch.reset()

    def solution_state(self) -> dict:
        return {'watch': None if self.watch is None else self.watch.state(),
                'next_step': self.next_step, 'steps': self.steps, 'ledger': dict(self._own_ledger),
                'pinning': None if self.pinning is None else self.pinning.solution_state()}

    def restore_solution(self, state) -> None:
        self.next_step, self.steps, self._own_ledger = state['next_step'], state['steps'], dict(state['ledger'])
        if self.pinning is not None:
            self.pinning.restore_solution(state['pinning'])
        if self.watch is not None:
            self.watch.restore(state['watch'])

    # ---- velocities ----
    def _read(self, vortices, flow, drive=None, positions=None) -> _Instant | None:
        """Instant without its velocities; None: a vortex off the film."""
        solution = vortices.solve(flow, positions)
        if solution is None:
            return None
        carried, waves, drag = solution.vortex_velocities(self.core_radius), None, None
        if isinstance(drive, FilmNow):
            waves, drag = drive.at_vortices(solution.positions, vortices.quanta, vortices.numbers, solution.elements,
                                            solution.reference)
        elif drive is not None:
            waves = drive(solution.elements, solution.reference)
        if waves is not None:
            carried = carried + waves
        return _Instant(solution, carried, waves,
                        flow.interpolate(flow.mass_thickness, solution.elements, solution.reference), drag=drag)

    def _moving(self, vortices, now) -> _Instant:
        """The instant with the velocities of vortices that are `held` as they are now."""
        total, quanta, drag = now.carried, vortices.quanta, now.drag
        rate = self.friction if drag is None else self.friction * drag
        if self.pinning is not None:
            total = total + self.pinning.pin_velocity(vortices, now.mass, now.solution.positions)
        if self.friction == 0.0 and self.transverse == 0.0:
            velocity = total
        else:
            velocity = (1.0 - self.transverse) * total - (rate * np.sign(quanta))[:, None] * turned(total)
        held = vortices.held != FREE
        if held.any():
            velocity = np.where(held[:, None], 0.0, velocity)
        friction, work, losses = 0.0, 0.0, None
        if self.friction:
            losses = np.abs(quanta) * now.mass * (total ** 2).sum(axis=1)
            if drag is not None:
                losses = losses * drag
            friction = self.friction * CIRCULATION_QUANTUM * float(losses[~held].sum())
            losses = np.where(held, 0.0, self.friction * CIRCULATION_QUANTUM * losses)
        if now.waves is not None:
            work = -CIRCULATION_QUANTUM * float((quanta * now.mass * (turned(now.waves) * velocity).sum(axis=1)).sum())
        return _Instant(now.solution, now.carried, now.waves, now.mass, velocity, friction, work, drag, losses)

    def _instant(self, vortices, flow, drive=None, positions=None) -> _Instant | None:
        now = self._read(vortices, flow, drive, positions)
        return None if now is None else self._moving(vortices, now)

    def _smooth(self, still, vortices, positions=None) -> _Instant | None:
        """Instant of a single vortex from a vortex_orbits.StillFlow, without its solution; None: outside of that."""
        found = still.read(vortices.positions if positions is None else positions)
        return None if found is None else self._moving(vortices, _Instant(None, found[0], None, found[1]))

    def _here(self, vortices, flow, drive) -> _Instant:
        """Instant at the present positions; RuntimeError when one of them is off the film."""
        now = self._instant(vortices, flow, drive)
        if now is None:
            raise RuntimeError(f'{self.name}: a vortex left the film without reaching its edge')
        return now

    def carried(self, vortices, flow, drive=None, positions=None) -> tuple | None:
        """(superfluid velocity (n, 2) [m/s] at the vortices without that of the pins, D (n,) [kg/m^2]); drive: a
        FilmNow, None: a film at rest. None: a vortex off the film."""
        now = self._read(vortices, flow, drive, positions)
        return None if now is None else (now.carried, now.mass)

    def velocities(self, vortices, flow, drive=None, positions=None):
        """(n, 2) [m/s] of the vortices, 0 where one is held; drive as in `carried`; None: a vortex off the film."""
        now = self._instant(vortices, flow, drive, positions)
        return None if now is None else now.velocity

    def at_rest(self, vortices, flow) -> _Instant:
        """Instant of the vortices on the film at rest: without waves, friction as typed."""
        return self._here(vortices, flow, None)

    def _energy(self, now) -> float:
        """H [J]."""
        energy = now.solution.energy(self.core_radius)
        if self.pinning is None:
            return energy
        return energy + float(self.pinning.energies(now.solution.positions, now.solution.quanta).sum())

    def _room(self, vortices, edges) -> np.ndarray:
        """(n,) [m] distance to the nearest vortex or edge, not more than the length over which a pinning site
        varies."""
        room = edges.nearest(vortices.positions)[0]
        if self.pinning is not None:
            room = np.minimum(room, self.pinning.room(vortices.positions))
        return np.minimum(room, vortices.separations().min(axis=1)) if len(vortices) > 1 else room

    # ---- motion ----
    def advance(self, vortices, flow, start, duration, drive=None, rim=None, orbits=None) -> None:
        """Move the vortices (in place) from time start [s] over a duration [s] > 0: hold and tear off, release and
        remove them (module header). rim (k, 2) [m/s]: velocity of the waves at the FilmEdges.rim_points (None: from
        drive). orbits: a vortex_orbits.OrbitLog that follows the turns (only without drive)."""
        if rim is None and drive is not None and self.release_velocity is not None:
            rim = drive(flow.edges.rim_elements, flow.edges.rim_reference)
        inside = None if self.pairs is None else self.pairs.waves(flow.edges, drive)
        now = self._follow(vortices, flow, start, duration, drive, (rim, inside), orbits)
        if self.pinning is not None and now is not None and len(vortices):
            self.pinning.shake(vortices, now.carried, now.mass, duration,
                               self.friction if now.drag is None else self.friction * now.drag)

    def _follow(self, vortices, flow, start, duration, drive, waves, orbits=None) -> _Instant | None:
        """`advance`; the instant at the end (None: not computed, only without pins). waves: velocities (or None) at the
        rim points and at the places of `pairs`."""
        edges, passed, room, level, since, begun = flow.edges, 0.0, None, None, 0, 0.0
        now = self._remove(vortices, flow, drive, start, None)
        if self.tracked:
            now = self._change(vortices, flow, drive, waves, now, start, np.zeros(len(vortices)), duration, first=True)
        for _ in range(MAX_STEPS):
            remaining = duration - passed
            if not len(vortices) or remaining <= 1e-13 * duration:
                return now
            still = None if orbits is None else orbits.still
            if still is not None and still.read(vortices.positions) is None:                   # left the turns behind
                now = still = orbits.still = None
            if now is None:
                now = self._here(vortices, flow, drive) if still is None else self._smooth(still, vortices)
            if room is None:
                room = self._room(vortices, edges) if still is None else np.array([still.room])
            if level is None and drive is None and still is None:
                level, since, begun = self._energy(now) + self.ledger['friction_loss'], 0, passed
            first = now.velocity
            speed = float((np.linalg.norm(first, axis=1) / room).max())
            if speed == 0.0:
                return now
            if self.next_step is None:
                self.next_step = FIRST_STEP / speed
            step = min(self.next_step, remaining)
            if self.pinning is not None:
                step = min(step, self.pinning.step_limit(vortices.positions, first))
            stages, positions = [now], None
            for weights in _NODES[1:]:
                positions = vortices.positions + step * sum(weight * stage.velocity
                                                            for weight, stage in zip(weights, stages) if weight)
                stage = None if still is None else self._smooth(still, vortices, positions)
                stage = self._instant(vortices, flow, drive, positions) if stage is None else stage
                if stage is None:
                    break
                stages.append(stage)
            if len(stages) < len(_NODES):                    # a stage lay off the film
                if step * speed < STUCK_STEP:
                    raise RuntimeError(f'{self.name}: a vortex at the edge of the film cannot move on without leaving the '
                                       'mesh: raise capture_distance')
                self.next_step = 0.25 * step
                continue
            slopes = np.array([stage.velocity for stage in stages])
            miss = np.linalg.norm(step * np.tensordot(_ERROR, slopes, axes=1), axis=1)
            allowed = POSITION_TOLERANCE * room
            if isinstance(drive, FilmNow):
                allowed = np.maximum(allowed, FILM_TOLERANCE * step * np.linalg.norm(now.waves, axis=1))
            error = float((miss / allowed).max())
            factor = 5.0 if error == 0.0 else min(5.0, max(0.2, 0.9 * error ** -0.2))
            if not math.isfinite(error) or error > 1.0:
                self.next_step = step * (factor if math.isfinite(error) else 0.2)
                continue
            self.steps += 1
            cut = step == remaining or step < self.next_step
            self.next_step = max(self.next_step, step * factor) if cut else step * factor
            ledger = self.ledger
            ledger['friction_loss'] += step * sum(weight * stage.friction for weight, stage in zip(_NODES[-1], stages))
            ledger['work'] += step * sum(weight * stage.work for weight, stage in zip(_NODES[-1], stages))
            if self.heat is not None and stages[0].losses is not None:
                np.add.at(self.heat, stages[-1].solution.elements,
                          step * sum(weight * stage.losses for weight, stage in zip(_NODES[-1], stages)))
            before, paths = vortices.positions, np.linalg.norm(positions - vortices.positions, axis=1)
            vortices.positions, passed, numbers = positions, passed + step, vortices.numbers
            if self.watch is not None:
                self.watch.step(numbers, start + passed - step, start + passed, before, positions, first, stages[-1].velocity)
            if orbits is not None:
                turn = orbits.step(vortices, start + passed - step, start + passed, before, first, stages[-1].velocity)
                if turn is not None and not self.tracked:
                    orbits.smooth(vortices, flow, self.core_radius, max(self.capture, 2.0 * edges.mismatch), turn)
                if orbits.still is not still:
                    now = room = None
                    continue
                if still is not None:                          # within its ellipse no edge is near
                    now = stages[-1]
                    continue
            now, room = self._remove(vortices, flow, drive, start + passed, stages[-1]), None
            if self.tracked:
                paths = paths[np.isin(numbers, vortices.numbers)]
                now = self._change(vortices, flow, drive, waves, now, start + passed, paths, duration - passed)
            since += 1
            if level is None or now is not stages[-1]:
                level = None                                   # what happened has its own entry in the ledger
            elif since >= CORRECT_EVERY or duration - passed <= 1e-13 * duration:
                now = self._correct(vortices, flow, now, level, passed - begun)
                since, begun = 0, passed
        cause = 'two of them circle closely or crawl towards an edge. Raise capture_distance or shorten the time'
        if self.pinning is not None and self.pinning.sites is not None and len(vortices):
            site, distance = self.pinning.sites.nearest(vortices.positions)
            inside = np.flatnonzero((vortices.held == FREE) & (distance < self.pinning.sites.radii[site]))
            if len(inside):
                cause = (f'vortex {int(vortices.numbers[inside[0]])} circles in the pinning site '
                         f"'{self.pinning.sites.names[site[inside[0]]]}'. Let the site hold it (capture at the radius "
                         'of the site), shorten the time, or take a wider or shallower site')
        raise RuntimeError(f'{self.name}: the vortices needed more than {MAX_STEPS} steps for {duration:.3g} s (now at '
                           f'{passed:.3g} s): {cause}')

    def _correct(self, vortices, flow, now, level, span) -> _Instant:
        """The free vortices back to where the energy is what friction left of `level`; the instant there, `now` where they
        stay. span [s]: since the last time."""
        total, ledger, energy = now.carried, self.ledger, self._energy(now)
        if self.pinning is not None:
            total = total + self.pinning.pin_velocity(vortices, now.mass, now.solution.positions)
        gradient = (CIRCULATION_QUANTUM * vortices.quanta * now.mass * (vortices.held == FREE))[:, None] * turned(total)
        ledger['turnover'] += span * float((np.linalg.norm(gradient, axis=1) * np.linalg.norm(total, axis=1)).sum())
        steps, size = steps_back(gradient, energy + ledger['friction_loss'] - level, self._room(vortices, flow.edges))
        if not POSITION_TOLERANCE < size < LARGEST:
            return now
        positions = vortices.positions + steps
        if self.pinning is not None and self.pinning.sites is not None:
            sites = self.pinning.sites
            before, after = (away < sites.radii[site] for site, away in map(sites.nearest, (vortices.positions, positions)))
            if (before != after).any():
                return now
        after = self._instant(vortices, flow, None, positions)
        if after is None:
            return now
        vortices.positions = positions
        book(ledger, self._energy(after) - energy)
        return after

    # ---- changes between the steps ----
    def _remove(self, vortices, flow, drive, time, now) -> _Instant | None:
        """Remove what met; the instant after it (None: not computed)."""
        first = VortexArray(vortices.positions, vortices.quanta, vortices.hole_quanta) if self.tracked else None
        if not vortices.remove_close(flow.edges, self.capture, time):
            return now
        self.next_step = None
        if not self.tracked:
            self.ledger['removal_loss'] = math.nan
            return None
        now = self._here(first, flow, drive) if now is None else now
        after = self._here(vortices, flow, drive)
        self.ledger['removal_loss'] += self._energy(now) - self._energy(after)
        return after

    def _change(self, vortices, flow, drive, waves, now, time, paths, remaining, first=False) -> _Instant | None:
        """Let pins, edges and fast flow act after a way paths (n,) [m]; the instant after it. remaining [s], first: of
        `advance`."""
        if not len(vortices) and not self.makes_vortices:
            return now
        now = self._here(vortices, flow, drive) if now is None else now
        changed = first
        if self.pinning is not None and len(vortices):
            events = self.pinning.transitions(vortices, now.carried, now.mass, time, paths)
            if events:
                now, events = self._hold(vortices, flow, drive, now, events)
                vortices.events += events
                changed, self.next_step = True, None
        if self.release_velocity is not None and self._release(vortices, now, time, drive, waves[0]):
            after = self._here(vortices, flow, drive)
            self.ledger['release_work'] += self._energy(after) - self._energy(now)
            now, changed, self.next_step = after, True, None
        if self.pairs is not None:
            after = self._make_pairs(vortices, flow, now, time, drive, waves[1])
            if after is not now:
                now, changed, self.next_step = after, True, None
        if changed and self.pinning is not None and len(vortices):
            self.pinning.refuse_orbits(vortices, now.carried, now.mass, remaining, MAX_STEPS, self.name)
        return now

    def _hold(self, vortices, flow, drive, now, events) -> tuple:
        """(instant, events) after Pinning.transitions: books the energy of the vortices that sites caught. One that the
        flow at the centre would tear off again (faster there than at its place) stays free where it was."""
        caught = [event for event in events if event['kind'] == 'capture' and 'site' in event]
        while caught:
            after = self._here(vortices, flow, drive)
            rows = np.searchsorted(vortices.numbers, [event['vortex'] for event in caught])
            limit = self.pinning.sites.critical_speed(vortices.held[rows], vortices.quanta[rows], after.mass[rows])
            torn = np.linalg.norm(after.carried[rows], axis=1) > limit
            if not torn.any():
                self.ledger['capture_loss'] += self._energy(now) - self._energy(after)
                return after, events
            positions = vortices.positions.copy()
            positions[rows[torn]] = now.solution.positions[rows[torn]]
            vortices.positions, vortices.held[rows[torn]] = positions, FREE
            dropped = [event for event, back in zip(caught, torn) if back]
            caught = [event for event, back in zip(caught, torn) if not back]
            events = [event for event in events if not any(event is other for other in dropped)]
        return self._moving(vortices, now), events             # only labels changed: the flow is the same

    def _make_pairs(self, vortices, flow, now, time, drive, waves) -> _Instant:
        """Add pairs one by one until the flow makes no more (vortex_pairs.py); the instant after them."""
        pairs, before = self.pairs, vortices.next_number
        while (found := pairs.find(now.solution, vortices, drive, waves)) is not None:
            places, speed, apart = found
            middle = places.mean(axis=0)
            pairs.count(vortices, speed, middle, time)
            pairs.judge(middle, vortices.positions[vortices.numbers >= before], speed, apart, flow.space.order)
            for place, quantum in zip(places, (1, -1)):
                vortices.add(place, quantum)
            vortices.events.append(vortices.event(time, 'pair_nucleation', len(vortices) - 2, len(vortices) - 1))
            after = self._here(vortices, flow, drive)
            self.ledger['release_work'] += self._energy(after) - self._energy(now)
            now = after
        return now

    def _release(self, vortices, now, time, drive, rim) -> bool:
        """Let every edge line with a flow above release_velocity send out one vortex (module header); whether one
        did."""
        edges, along = now.solution.flow.edges, now.solution.rim_flow(rim)
        fastest = edges.rim_fastest(along)
        speeds, released = np.abs(along[fastest]), False
        due = speeds > self.release_velocity
        if not self.edge_nucleation:
            due &= edges.hole_of_loop >= 0
        for loop in np.flatnonzero(due):
            own = np.flatnonzero(vortices.origins == loop)
            if len(own):
                line = edges.rim_points[edges.loop_of_edge == loop]
                away = np.linalg.norm(vortices.positions[own][:, None] - line, axis=-1).min(axis=1)
                flows = CIRCULATION_QUANTUM * np.abs(vortices.quanta[own]) / (math.pi * away)
                due[loop] = speeds[loop] - flows.sum() > self.release_velocity
        loops = np.flatnonzero(due)
        if not len(loops):
            return False
        quanta = np.where(along[fastest[loops]] > 0.0, -1, 1)
        places = self._release_places(now, drive, loops, fastest[loops], speeds[loops], quanta)
        for loop, quantum, place in zip(loops, quanta.tolist(), places):
            if not np.isfinite(place).all():
                continue
            hole = int(edges.hole_of_loop[loop])
            vortices.add(place, quantum, loop)
            if hole >= 0:
                vortices.hole_quanta[hole] -= quantum
            vortices.events.append(vortices.event(time, 'nucleation' if hole < 0 else 'hole_release', len(vortices) - 1,
                                                  **({} if hole < 0 else {'hole': hole + 1})))
            released = True
        return released

    def _release_places(self, now, drive, loops, edge_numbers, speeds, quanta) -> np.ndarray:
        """(k, 2) [m] where vortices of quanta (k,) appear beside edges (k,) of edge lines loops (k,), passed at speeds
        (k,) [m/s]; NaN where the flow carries none off (module header "Release")."""
        edges = now.solution.flow.edges
        reach = max(self.capture, 2.0 * edges.mismatch)        # as VortexArray.remove_close
        least = RELEASE_MARGIN * np.maximum(release_distance(speeds), RELEASE_REACH * reach)
        distances = (least[:, None] * RELEASE_GROWTH ** np.arange(RELEASE_TRIES)).ravel()               # (k tries,)
        rows = np.repeat(np.arange(len(loops)), RELEASE_TRIES)
        tangents = edges.rim_tangents[edge_numbers][rows]
        places = edges.rim_points[edge_numbers][rows] + distances[:, None] * turned(tangents)
        elements, reference = edges.locate(places)
        near = edges.nearest(places)
        good = (elements >= 0) & (near[0] > reach)
        for row in np.flatnonzero(~good[::RELEASE_TRIES]):
            hole, place = int(edges.hole_of_loop[loops[row]]), places[row * RELEASE_TRIES]
            what = 'the outer edge' if hole < 0 else f'hole {hole + 1}'
            raise RuntimeError(f'{self.name}: {what} releases a vortex at {speeds[row]:.3g} m/s, but its place '
                               f'{least[row]:.3g} m beside the edge, ({place[0]:.6g}, {place[1]:.6g}) m, is not on '
                               'the film or at another edge: the film is too narrow there for release_velocity; raise '
                               'it or leave it empty')
        usable, images, _ = edges.images(places)
        images = np.where(usable[:, None], images, 2.0 * near[1] - places)                # else a straight wall
        apart = places - images
        pull = turned(apart) * (CIRCULATION_QUANTUM / (2.0 * math.pi) * quanta[rows]
                                / np.maximum((apart ** 2).sum(axis=1), 1e-300))[:, None]     # what outdoes the image
        flow = np.zeros_like(places)
        flow[good] = now.solution.velocity_at(places[good], elements[good], reference[good])
        if drive is not None:
            flow[good] += drive(elements[good], reference[good])
        sense = -quanta[rows]                                      # of the flow at the wall along the tangent
        good &= (flow * tangents).sum(axis=1) * sense > RELEASE_PULL * (pull * tangents).sum(axis=1) * sense
        table = good.reshape(-1, RELEASE_TRIES)
        table &= np.logical_and.accumulate((elements >= 0).reshape(table.shape), axis=1)       # not across another edge
        found = places[np.arange(len(loops)) * RELEASE_TRIES + table.argmax(axis=1)]
        return np.where(table.any(axis=1)[:, None], found, np.nan)


def quanta_at(history, time) -> np.ndarray:
    """(count,) quanta of all vortices of a history (of any film type) at a time, 0 of numbers that no vortex has: a pair
    of unequal ones leaves the stronger with the rest."""
    quanta = np.array([history.quanta_of.get(number, 0) for number in range(1, history.count + 1)], dtype=np.int64)
    for event in history.events:
        if event['kind'] == 'pair' and event['time'] <= time * (1.0 + 1e-12):
            pair = sorted((event['vortex'] - 1, event['partner'] - 1), key=lambda index: -abs(quanta[index]))
            quanta[pair] = quanta[pair].sum(), 0
    return quanta


class VortexHistory:
    """Recorded motion: times [s]; positions (count, 2) and held (count,) of every vortex that ever was (NaN and FREE
    while it is not there; earlier records grow with new vortices), numbers: how many there are; energies [J] of the
    flow, pin_energies [J], momenta [kg m^2/s], hole_quanta (h,), ledgers (VortexMotion.ledger); lost, events and
    quanta_of as in VortexArray, up to the last record; edge_of {number: edge line that released it}; turned (count,) as
    OrbitLog.turned, NaN in a run in time. Over a film at rest: holds [vortex_orbits.Hold], areas (rows of AreaClock), smooth (the
    StillFlow a single vortex was followed on at the end, None: every place was solved), left: the VortexArray at the
    end."""
    _OWN = ('times', 'positions', 'held', 'energies', 'pin_energies', 'momenta', 'numbers', 'hole_quanta', 'ledgers',
            'turned')

    def __init__(self, count):
        self.count, self.stride, self._skipped = int(count), 1, 0
        self.lost, self.events, self.quanta_of, self.edge_of = [], [], {}, {}
        self.holds, self.smooth, self.left, self.areas = [], None, None, []
        for name in self._OWN:
            setattr(self, name, [])

    def copy(self) -> 'VortexHistory':
        other = VortexHistory(self.count)
        other.stride, other._skipped, other.lost = self.stride, self._skipped, list(self.lost)
        other.events, other.quanta_of = [dict(event) for event in self.events], dict(self.quanta_of)
        other.edge_of = dict(self.edge_of)
        for name in self._OWN:                                 # the entries are never changed in place
            setattr(other, name, list(getattr(self, name)))
        return other

    def quanta_at(self, time) -> np.ndarray:
        """`quanta_at` of this history."""
        return quanta_at(self, time)

    def _grow(self, count) -> None:
        more = count - self.count
        self.positions = [np.concatenate([old, np.full((more, 2), np.nan)]) for old in self.positions]
        self.held = [np.concatenate([old, np.full(more, FREE, dtype=np.int64)]) for old in self.held]
        self.turned = [np.concatenate([old, np.full(more, np.nan)]) for old in self.turned]
        self.count = count

    def record(self, time, vortices, flow, core_radius, last=False, motion=None, turned=None) -> None:
        """One instant; every stride-th call counts (last: always). turned: that of the OrbitLog. motion: the
        VortexMotion, for the energy of the pins and the ledger; without it only vortices that no pin holds can be
        recorded."""
        if motion is None and (vortices.held != FREE).any():
            raise ValueError(f'{flow.name}: a history of pinned vortices needs the VortexMotion with their pins')
        self.lost, self.events, self.quanta_of = vortices.lost, vortices.events, vortices.quanta_of
        released = vortices.origins >= 0
        self.edge_of.update(zip(vortices.numbers[released].tolist(), vortices.origins[released].tolist()))
        if self.times and not last:
            self._skipped += 1
            if self._skipped < self.stride:
                return
        self._skipped = 0
        solution = vortices.solve(flow)
        if solution is None:
            raise RuntimeError(f'{flow.name}: a vortex lies off the film')
        if vortices.next_number - 1 > self.count:
            self._grow(vortices.next_number - 1)
        places, held = np.full((self.count, 2), np.nan), np.full(self.count, FREE, dtype=np.int64)
        places[vortices.numbers - 1], held[vortices.numbers - 1] = vortices.positions, vortices.held
        pinning = None if motion is None else motion.pinning
        self.times.append(float(time))
        self.positions.append(places)
        self.held.append(held)
        self.energies.append(solution.energy(core_radius))
        self.pin_energies.append(0.0 if pinning is None else
                                 float(pinning.energies(vortices.positions, vortices.quanta).sum()))
        self.momenta.append(solution.angular_momentum())
        self.numbers.append(len(vortices))
        self.hole_quanta.append(vortices.hole_quanta.copy())
        self.turned.append(np.array([math.nan if turned is None else turned.get(number, 0.0)
                                     for number in range(1, self.count + 1)]))
        self.ledgers.append(new_ledger() if motion is None else dict(motion.ledger))
        if len(self.times) >= RECORD_LIMIT:
            self.stride *= 2
            for name in self._OWN:
                del getattr(self, name)[1::2]

    def booked(self, name) -> np.ndarray:
        """(t,) [J] one entry of the ledger."""
        return np.array([ledger[name] for ledger in self.ledgers])

    def balance(self) -> np.ndarray:
        """(t,) [J] the sum that stays constant (header of this module); NaN once vortices vanished without its being
        booked. What it drifts by is the error of the flow on the mesh and of the steps."""
        return (np.array(self.energies) + np.array(self.pin_energies) + self.booked('friction_loss')
                + self.booked('capture_loss') + self.booked('removal_loss') - self.booked('release_work')
                - self.booked('work'))
