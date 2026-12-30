"""RoundMotion: single vortices that drift over the whole film of a round body, over its rims, and stay where a rim, a
pinning site or a rough surface holds them. Host numpy."""
# Law of motion: vortex_motion.py, with the energy of vortex_outline.RoundFilm: v = superfluid velocity that carries the
# vortex, x' = (1 - a') v - a sign(n) N x v, N the outward normal; friction takes a kappa |n| D v^2.
#
# Coordinates u, phi of the RoundFilm: they turn every shape into a plane. A single vortex keeps a smooth u however
# often it circles, so its steps are as long as its drift allows. Near a pole, with others around, the plane exp(-+u + j
# phi) is used, in which nothing happens at the pole.
#
# A sharp bend is a kink of the film, so the velocity jumps there. A step ends on it exactly (every stage reads the face
# the vortex comes from, continued smoothly). Then
#   both sides push towards it   the vortex is held: it stays on the bend (event 'capture') and moves only along it, with
#                                the mean of both velocities that has no part across (Filippov); alone it comes to rest,
#                                since nothing round pulls it along; with others it follows their flow;
#   both push the same way       it goes on over the bend,
#   the pushes of the others win it leaves again (event 'release').
# A rounded rim is a smooth valley, whose bottom a vortex nears for ever: from one film thickness on it counts as held
# (the place means nothing below that); alone it stays there.
#
# Turns. The angle phi is summed up over all turns around the axis. Vortices that circle one another beside the axis do
# not show there: how far their way in the plane u, phi has turned is summed up too (`turned`), for the pictures, which
# join two places only where both say less than a quarter turn.
#
# Lost are only vortices that reach an edge line of the film (a post: event 'edge') or one of the opposite sense
# ('pair'): the flow around the post changes then.
#
# Release (only with a release_velocity): the rules of vortex_motion.py, "Release". An edge line is an end of the outline:
# one from which the film widens (a post) is taken as that of a hole, one to which it widens as an outer edge. The
# speed along it is the largest one over its angles. A new vortex counts in the flow around
# the first edge line by itself (its circulation is current + all quanta); at the last one it takes its quanta out of
# the current through the film.
#
# Pins (vortex_pinning.py has the rules, vortex_outline_pinning.py the distances). A site is far smaller than a step, so
# the path is followed without it and looked through for the first moment within its radius (`_meeting`); there the
# step ends and a new one begins, now with the force of the site, until the vortex is caught or outside again. The
# rough surface holds a free vortex where it is while the flow past it is slow; one that a sharp rim holds already it
# holds against the push along the rim. With a mean free path L the way that a vortex goes in slow flow is drawn from
# exp(-x / L) once, and counted along the path. A vortex at rest on a rim or in a valley and one on a site or stuck on
# the surface are both `held` in the history; `sites` tells them apart, and the key held_by of the events.
#
# Steps. Vortices held on one rim answer to each other faster than all else moves (the less friction, the faster: along
# the bend it is the push across that has to give way), so the solver is one that changes to an implicit rule by itself
# (LSODA). It runs from one change to the next; changes are found on its interpolation.
import math
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_motion import MAX_STEPS
from .vortex_pairs import RELEASE_GROWTH, RELEASE_MARGIN, RELEASE_PULL, RELEASE_REACH, RELEASE_TRIES
from .vortex_pinning import FREE, REPIN, SURFACE, release_distance

POLE_ZONE = 0.05               # x the largest radius: nearer to a pole the plane around it is used
REACH, RELEASED = 1.0, 3.0     # film thicknesses from the bottom of a valley: held from the first on, free again beyond
#                                the second (a vortex that swings around a rim is one capture, not many)
_AT_CREASE = 1e-12             # u: closer to a crease is on it
TOLERANCE = 1e-8               # error of a step in u and phi, less where another vortex or an edge is near
NEAR_POLE = 0.1                # x the distance to its neighbours: what a step near the axis is measured by at least
LEFT_SITE = 1e-6               # x its radius beyond the rim of a site: it is outside again
FIRST_LOOK, LOOK = 17, 9       # places looked at along a step for a site on the way, and between two of them
RIM, SITE, ROUGH_SURFACE = 'rim', 'site', 'rough_surface'      # held_by of the events
_BESIDE = 1e-6                 # u from an edge line at which the flow along it is read
EDGE_ANGLES = 48               # around an edge line, besides those of the vortices, at which its flow is looked at
SITE_STEP = 0.125              # x the radius: way between two places from which on it counts as straight


class RoundVortices:
    """Vortices on a RoundFilm at one instant, each (n,): u, angle, quanta, numbers (1-based, they keep theirs), face
    the smooth stretch of the outline it is on, on the crease it is on (FREE: none), kept (bool) held by a rim or
    valley, held by a pin (vortex_pinning: FREE, SURFACE or the site), inside the site whose force it feels (FREE:
    none), way [m] it goes on in slow flow until the rough surface holds it, origin edge line (0, 1) that released it
    (-1: drawn). current: quanta of the current through the whole part. next_number (default: one more than the
    largest) of the next new vortex, quanta_of {number: quanta} of every one that ever was. lost, events as in
    vortex_motion.VortexArray, an event also with its place as in `places`."""
    _ROWS = ('u', 'angle', 'quanta', 'numbers', 'face', 'on', 'kept', 'held', 'inside', 'way', 'origin')

    def __init__(self, film, u, angle, quanta, numbers, current=0, held=None, next_number=None):
        self.film, self.current = film, int(current)
        self.u, self.angle = np.array(u, dtype=np.float64), np.array(angle, dtype=np.float64)
        self.quanta, self.numbers = np.array(quanta, dtype=np.int64), np.array(numbers, dtype=np.int64)
        borders = film.u[film.crease_knots]
        for value in borders:
            self.u[np.abs(self.u - value) < 1e-9] = value
        self.face = np.searchsorted(borders, self.u, side='right')
        self.on, self.kept = np.full(len(self.u), FREE, dtype=np.int64), np.zeros(len(self.u), dtype=bool)
        self.held = self.on.copy() if held is None else np.array(held, dtype=np.int64)
        self.inside, self.way = np.maximum(self.held, FREE), np.zeros(len(self.u))
        self.origin = np.full(len(self.u), -1, dtype=np.int64)
        self.next_number = int(self.numbers.max(initial=0)) + 1 if next_number is None else int(next_number)
        self.quanta_of = dict(zip(self.numbers.tolist(), self.quanta.tolist()))
        self.lost, self.events = [], []

    def __len__(self) -> int:
        return len(self.u)

    def positions(self) -> np.ndarray:
        """(n, 3) x, y (from the axis, seen from above), z [m]."""
        r, z = self.film.points(self.u)
        return np.stack([r * np.cos(self.angle), r * np.sin(self.angle), z], axis=1)

    def places(self) -> np.ndarray:
        """(n, 4) x, y on the drawing [m], angle [deg], distance along the outline [m]."""
        r, z = self.film.points(self.u)
        return np.stack([r + self.film.axis, z, np.degrees(self.angle), self.film.arc(self.u)], axis=1)

    def drop(self, kept) -> None:
        for name in self._ROWS:
            setattr(self, name, getattr(self, name)[kept])

    def add(self, u, angle, quanta, edge) -> None:
        """A free vortex that edge line `edge` lets go."""
        face = int(np.searchsorted(self.film.u[self.film.crease_knots], u, side='right'))
        new = dict(u=u, angle=angle, quanta=quanta, numbers=self.next_number, face=face, on=FREE, kept=False, held=FREE,
                   inside=FREE, way=0.0, origin=edge)
        for name in self._ROWS:
            old = getattr(self, name)
            setattr(self, name, np.append(old, np.array([new[name]], dtype=old.dtype)))
        if edge == 1 and not self.film.poles[0]:
            self.current -= quanta
        self.quanta_of[self.next_number] = quanta
        self.next_number += 1

    def tell(self, time, kind, index, **more) -> None:
        x, y, angle, distance = (float(value) for value in self.places()[index])
        self.events.append({'time': float(time), 'kind': kind, 'vortex': int(self.numbers[index]),
                            'quantum_number': int(self.quanta[index]), 'x': x, 'y': y, 'angle': angle,
                            'distance': distance, **more})

    def around_edges(self) -> list:
        """Circulation quanta along the first and the last edge line of the film (0 at a pole)."""
        starts, ends = self.film.poles
        total = int(self.quanta.sum())
        return [0 if starts else self.current + total, 0 if ends else self.current - (total if starts else 0)]


class RoundMotion:
    """Mover of RoundVortices; the parameters as in vortex_motion.VortexMotion. rings: {sense: [vortex_outline.Ring]}
    the valleys that count as holding a vortex. pinning: a vortex_pinning.Pinning whose sites are RoundSites of this
    film (None: no pins). release_velocity [m/s] (None: posts keep their quanta), edge_nucleation: outer edges
    release vortices too; first_edge: number of edge lines of the film parts before this one, for the events."""

    def __init__(self, film, friction, transverse, core, capture, rings, name='superfluid film', pinning=None,
                 release_velocity=None, edge_nucleation=False, first_edge=0):
        self.film, self.friction, self.transverse, self.core, self.capture = film, friction, transverse, core, capture
        self.name, self.rows = name, []
        self._turned = np.zeros(0)                             # [rad] (n,) header, 'Turns'
        self.valleys, self.pinning = rings, pinning
        self._sites, self._surface = (None, None) if pinning is None else (pinning.sites, pinning.surface)
        self.friction_loss = self.removal_loss = self.capture_loss = self.release_work = 0.0
        self.release_velocity, self.first_edge = release_velocity, int(first_edge)
        self._posts = [film.widens_from(end) for end in (0, 1)]
        self._shedding = [] if release_velocity is None else [
            end for end, pole in enumerate(film.poles) if not pole and (self._posts[end] or edge_nucleation)]
        self._borders = np.array(film._stretches)
        r = np.exp(film._table[3, :, 2])
        wide = np.flatnonzero(r > POLE_ZONE * r.max())
        self._zones = (film.u[wide[0]] if film.poles[0] else -math.inf, film.u[wide[-1]] if film.poles[1] else math.inf)

    # ---- velocities ----
    def _states(self, vortices, u, angle, behind, pins=True) -> list:
        """One RoundState per entry of behind, with every vortex read on its own face; those on a crease on the face
        behind (True) or before it. pins: with the force of the sites they are in."""
        film, cells, at = self.film, [], self.film.cell_of(u)
        for side in behind:
            first, last = self._borders[np.where((vortices.on >= 0) & ~side, vortices.face - 1, vortices.face)].T
            cells.append(np.clip(at, first, last - 1))
        states = film.states(u, angle, vortices.quanta, self.core, vortices.current, cells)
        if pins and self._sites is not None and (vortices.inside != FREE).any():
            forces = [self._sites.force(film.marks(u, angle, cell), vortices.quanta) * (vortices.inside != FREE)[:, None]
                      for cell in cells]
            states = [replace(state, along=state.along - force[:, 1], around=state.around - force[:, 0])
                      for state, force in zip(states, forces)]
        return states

    def _drift(self, vortices, state) -> tuple:
        """((n, 2) velocity along s and phi, (n,) power friction takes)."""
        flow, sense = state.flow(vortices.quanta), np.sign(vortices.quanta)
        turned = np.stack([flow[:, 1], -flow[:, 0]], axis=1)                                      # N x v
        velocity = (1.0 - self.transverse) * flow - self.friction * sense[:, None] * turned
        power = self.friction * CIRCULATION_QUANTUM * np.abs(vortices.quanta) * state.mass * (flow ** 2).sum(axis=1)
        return velocity, power

    def _rates(self, vortices, u, angle) -> tuple:
        """(du/dt, dphi/dt, friction power [W], state, whether each one on a crease is still held there, speed [m/s] of the
        superflow against which a rough surface has to hold each)."""
        on = np.flatnonzero(vortices.on >= 0)
        after, *before = self._states(vortices, u, angle, (True, False) if len(on) else (True,))
        velocity, power = self._drift(vortices, after)
        stays, passing = np.ones(len(vortices), dtype=bool), np.linalg.norm(after.flow(vortices.quanta), axis=1)
        if len(on):
            ahead = before[0]
            before, _ = self._drift(vortices, ahead)
            goes_on = velocity[on, 0] > 0.0
            stays[on] = (before[on, 0] >= 0.0) & (velocity[on, 0] <= 0.0)
            room = before[on, 0] - velocity[on, 0]
            share = np.where(room > 0.0, before[on, 0] / np.where(room > 0.0, room, 1.0), 0.5)
            around = (1.0 - share) * before[on, 1] + share * velocity[on, 1]
            around[room <= 0.0] = 0.0                                                             # no friction, alone
            velocity[on] = np.stack([np.zeros(len(on)), around], axis=1)
            power[on] = -after.around[on] * around
            push = np.abs(after.flow(vortices.quanta)[on, 0])                                         # along the bend
            passing[on] = np.where(stays[on], push, np.where(
                goes_on, passing[on], np.linalg.norm(ahead.flow(vortices.quanta)[on], axis=1)))
        stuck = vortices.held != FREE
        if stuck.any():
            velocity[stuck], power[stuck] = 0.0, 0.0
        return velocity[:, 0] / after.r, velocity[:, 1] / after.r, float(power.sum()), after, stays, passing

    def _room(self, vortices, positions) -> np.ndarray:
        """(n,) [m] to the nearest vortex or edge line."""
        s, film = self.film.arc(vortices.u), self.film
        room = np.full(len(s), film.length)
        if not film.poles[0]:
            room = np.minimum(room, s - self._line(0))
        if not film.poles[1]:
            room = np.minimum(room, self._line(-1) - s)
        if len(s) > 1:
            apart = np.linalg.norm(positions[:, None] - positions, axis=-1)
            np.fill_diagonal(apart, np.inf)
            room = np.minimum(room, apart.min(axis=1))
        if (vortices.inside != FREE).any():
            room = np.where(vortices.inside != FREE, np.minimum(room, self.pinning.room(self._marks(vortices))), room)
        return np.maximum(room, 1e-300)

    def _marks(self, vortices, u=None, angle=None) -> np.ndarray:
        """RoundFilm.marks of the vortices, there or at other places of theirs."""
        return self.film.marks(vortices.u if u is None else u, vortices.angle if angle is None else angle)

    def _line(self, end) -> float:
        return 0.0 if end == 0 else self.film.length

    # ---- motion ----
    def run(self, vortices, times) -> None:
        """Move the vortices (in place) through the times [s] (rising, the first one is their start) and keep a row of
        `rows` for each."""
        self._turned, self._end = np.zeros(int(vortices.numbers.max(initial=0))), float(times[-1])
        if self.pinning is not None:
            self.pinning.reset()
            vortices.way = self._ways(len(vortices))
        self._start(vortices, times[0])
        self.rows = [self._row(vortices)]
        now, steps = float(times[0]), 0
        while len(self.rows) < len(times):
            if self._at_rest(vortices):
                self.rows += [self._row(vortices)] * (len(times) - len(self.rows))
                return
            now, used = self._segment(vortices, now, times)
            steps += used
            if steps > MAX_STEPS:
                raise RuntimeError(f'{self.name}: the vortices needed more than {MAX_STEPS} steps (now at {now:.3g} s '
                                   f'of {times[-1]:.3g} s): two of them circle closely, or one circles in the groove '
                                   'of a rim without friction. Raise capture_distance or shorten the time')

    def _at_rest(self, vortices) -> bool:
        if not (vortices.held == FREE).any():
            return True
        if len(vortices) == 1:
            u_rate, turn, *_ = self._rates(vortices, vortices.u, vortices.angle)
            return bool(vortices.kept[0] and vortices.inside[0] == FREE) or not u_rate.any() and not turn.any()
        return False

    def _row(self, vortices) -> tuple:
        """One record: numbers, places (n, 4), held, quanta around the edge lines,
        energy of the flow, angular momentum, energies taken by friction and with lost vortices, turned (header), energy
        of the pins, energy taken by the capture at sites, what pin holds each: 0-based number of the site in the whole
        film, SURFACE or FREE."""
        sites = vortices.held.copy()
        if self._sites is not None:
            sites[sites >= 0] = self._sites.numbers[sites[sites >= 0]] - 1
        return (vortices.numbers - 1, vortices.places(), vortices.kept | (vortices.held != FREE), vortices.around_edges(),
                self._flow_energy(vortices), vortices.film.momentum(vortices.u, vortices.quanta, vortices.current),
                self.friction_loss, self.removal_loss, self._turned[vortices.numbers - 1], self._pin_energy(vortices),
                self.capture_loss, sites, self.release_work)

    def _segment(self, vortices, now, times) -> tuple:
        """Follow the vortices until something changes; (time, steps)."""
        from scipy.integrate import LSODA
        film, count, wide = self.film, len(vortices), self._limits(vortices)
        zone = self._zone(vortices)
        near, origin = zone != 0.0, np.where(zone > 0.0, film.u[-1], film.u[0])
        plane = np.exp(zone * (origin - vortices.u) + 1j * vortices.angle)
        turns = vortices.angle.copy()
        counted = self._surface is not None and self._surface.mean_free_path is not None              # ways in slow flow
        limit = self._surface.critical_velocity * np.abs(vortices.quanta) if counted else None

        def read(y) -> tuple:
            """(u, phi, points of the planes) of a state; not nearer to a pole than its last knot."""
            first, second = y[:count], y[count:2 * count]
            if not near.any():
                return np.clip(first, *wide), second, plane
            now = np.where(near, first + 1j * second, 1.0)
            now = np.where(np.abs(now) < 1.0, np.exp(1j * np.angle(now)), now)
            angle = turns + np.angle(now * np.exp(-1j * turns))
            return (np.clip(np.where(near, origin - zone * np.log(np.abs(now)), first), *wide),
                    np.where(near, angle, second), now)

        def rates(time, y) -> np.ndarray:
            u, angle, now = read(y)
            u_rate, turn, power, state, _, passing = self._rates(vortices, u, angle)
            ways = (state.r * np.hypot(u_rate, turn) * (passing < REPIN * limit) / film.length if counted else
                    np.zeros(0))
            if near.any():
                own = now * (-zone * u_rate + 1j * turn)
                u_rate, turn = np.where(near, own.real, u_rate), np.where(near, own.imag, turn)
            return np.concatenate([u_rate, turn, ways, [power / scale]])

        def changes(y) -> float:
            u, angle, _ = read(y)
            return self._change(vortices, u, angle, film.length * y[2 * count:-1])

        def put(y, onto) -> None:
            onto.u, onto.angle, _ = read(y)
            onto.u = np.where((onto.on >= 0) | (onto.held != FREE), vortices.u, onto.u)

        booked, r = self.friction_loss, np.exp(film._read(vortices.u, film.cell_of(vortices.u))[0][:, 2])
        scale = abs(self.energy(vortices)) or 1.0
        room = self._room(vortices, vortices.positions()) / np.maximum(r, 1e-300)
        fine = TOLERANCE * np.minimum(1.0, room)
        # near the axis its distance from there (1e-11 m for one drawn on it) is no measure for a vortex
        fine = np.where(near, TOLERANCE * np.abs(plane) * np.maximum(1.0, NEAR_POLE * room), fine)
        start = np.concatenate([np.where(near, plane.real, vortices.u), np.where(near, plane.imag, vortices.angle),
                                np.zeros(count * counted + 1)])
        solver = LSODA(rates, now, start, float(times[-1]), rtol=1e-12,
                       atol=np.concatenate([fine, fine, np.full(count * counted + 1, TOLERANCE)]))
        way = None
        for steps in range(1, MAX_STEPS + 1):
            before, here = solver.t, vortices.u + 1j * vortices.angle
            message = solver.step()
            if solver.status == 'failed' or not np.isfinite(solver.y).all():
                raise RuntimeError(f'{self.name}: the motion of the vortices could not be followed beyond {before:.6g} '
                                   f's ({message}): raise capture_distance or shorten the time')
            path, end, at_end = solver.dense_output(), solver.t, solver.y
            arrival = None if self._sites is None else self._meeting(
                vortices, lambda time: read(path(time)), before, end)
            if arrival is not None:
                end, at_end = arrival, path(arrival)
            changed = changes(at_end) > 0.0
            if changed:
                end = self._moment(lambda time: changes(path(time)), before, end)
                at_end = path(end)
            while len(self.rows) < len(times) and times[len(self.rows)] <= end:
                y = path(times[len(self.rows)])
                shown = copy(vortices)
                put(y, shown)
                self.friction_loss = booked + scale * float(y[-1])
                self.rows.append(self._row(shown))
            put(at_end, vortices)
            way = self._turn(vortices, way, vortices.u + 1j * vortices.angle - here)
            self.friction_loss = booked + scale * float(at_end[-1])
            turns = vortices.angle.copy()
            if changed or arrival is not None:
                vortices.way = vortices.way - (film.length * at_end[2 * count:-1] if counted else 0.0)
                self._happen(vortices, end)
                return end, steps
            if counted and (solver.status == 'finished' or (self._zone(vortices, zone) != zone).any()):
                vortices.way = vortices.way - film.length * at_end[2 * count:-1]
            if solver.status == 'finished' or (self._zone(vortices, zone) != zone).any():
                return end, steps
        return solver.t, steps

    def _turn(self, vortices, before, way) -> np.ndarray:
        """Add the angle between two steps (complex du + j dphi) to `_turned`; the second one."""
        if before is not None and len(vortices) > 1:
            free = (vortices.on < 0) & ~vortices.kept & (before != 0.0) & (way != 0.0)
            self._turned[vortices.numbers[free] - 1] += np.angle(way[free] / before[free])
        return way

    @staticmethod
    def _moment(function, low, high) -> float:
        """The first time after a sign change of a function (< 0 at low, > 0 at high) at which it is > 0."""
        from scipy.optimize import brentq
        if function(low) > 0.0:
            return low
        found = brentq(function, low, high, xtol=1e-14 * high, rtol=1e-14)
        step = 1e-14 * high
        while found < high and not function(found) > 0.0:
            found, step = min(found + step, high), 4.0 * step
        return found

    def _zone(self, vortices, present=None) -> np.ndarray:
        """(n,) +1 or -1 for vortices in the plane around the last or first pole; present: the zones now, left only well
        outside."""
        if len(vortices) == 1 and vortices.inside[0] == FREE:     # alone, its turns do not matter
            return np.zeros(1)
        low, high = self._zones
        found = np.where(vortices.u > high, 1.0, 0.0) - np.where(vortices.u < low, 1.0, 0.0)
        if present is None:
            return found
        stays = (present > 0.0) & (vortices.u > high - 0.5) | (present < 0.0) & (vortices.u < low + 0.5)
        return np.where(stays, present, found)

    def _limits(self, vortices) -> tuple:
        """(lowest, highest) u (n,) at which each may be read: its face and the last cell of it once more."""
        first, last = np.array(self.film._stretches)[vortices.face].T
        u, width, count = self.film.u, self.film.width, len(self.film.width)
        low = np.where(first > 0, u[first] - width[first], u[0] + (0.0 if self.film.poles[0] else 1e-9))
        high = np.where(last < count, u[last] + width[last - 1], u[-1] - (0.0 if self.film.poles[1] else 1e-9))
        return low, high

    def _change(self, vortices, u, angle, ways) -> float:
        """> 0 once a vortex is beyond its face, tears loose, is about to be lost, enters or leaves a valley, or a pin
        holds it or lets it go; ways (n,) [m]: gone in slow flow in this segment (empty: not counted)."""
        film, found = self.film, [float(self._beyond(vortices, u).max()) - _AT_CREASE]
        s, (r, z) = film.arc(u), film.points(u)
        for end, pole in enumerate(film.poles):
            if not pole:
                found.append((self.capture - float((s if end == 0 else film.length - s).min())) / film.length)
        if len(u) > 1:
            places = np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)
            apart = np.linalg.norm(places[:, None] - places, axis=-1)[vortices.quanta[:, None] * vortices.quanta < 0]
            if len(apart):
                found.append((self.capture - float(apart.min())) / film.length)
        found += [away - RELEASED if vortices.kept[index] else REACH - away
                  for index, away in self._valley_distances(vortices, s)]
        if (vortices.on >= 0).any():
            found.append(self._loose(vortices, u, angle).max())
        if self.pinning is not None:
            found += self._pin_changes(vortices, u, angle, ways)
        found += [self._due(vortices, u, angle, end)[0] for end in self._shedding]
        return max(found)

    def _valley_distances(self, vortices, s) -> list:
        """[(index, distance / film thickness there to the bottom of the nearest valley)] of vortices on no crease;
        those not held yet: of the smooth valleys only, a crease takes them when they reach it."""
        if not self.friction:
            return []
        result = []
        for index in np.flatnonzero((vortices.on == FREE) & (vortices.held == FREE)):
            away = [abs(float(s[index]) - ring.arc) / ring.thickness
                    for ring in self.valleys.get(int(np.sign(vortices.quanta[index])), ())
                    if ring.turn is None or vortices.kept[index]]
            if away or vortices.kept[index]:
                result.append((int(index), min(away, default=2.0 * RELEASED)))
        return result

    def _loose(self, vortices, u, angle) -> np.ndarray:
        """(n,) > 0 where a vortex on a crease is no longer pushed onto it from both sides, relative to those pushes."""
        if not (vortices.on >= 0).any():
            return np.full(len(vortices), -1.0)
        after, before = (self._drift(vortices, state)[0][:, 0]
                         for state in self._states(vortices, u, angle, (True, False)))
        size = np.maximum(np.abs(after) + np.abs(before), 1e-300)
        return np.where((vortices.on >= 0) & (vortices.held == FREE), np.maximum(after, -before) / size - 1e-12, -1.0)

    def _happen(self, vortices, time) -> None:
        """What `_change` announced."""
        self._remove(vortices, time)
        self._shed(vortices, time)
        if not len(vortices):
            return
        over = self._beyond(vortices, vortices.u)
        for index in np.flatnonzero(over > 0.0):
            self._arrive(vortices, int(index), time)
        for index in np.flatnonzero(self._loose(vortices, vortices.u, vortices.angle) > 0.0):
            self._leave(vortices, int(index))
        self._pin(vortices, time)
        self._settle(vortices, time)

    def _beyond(self, vortices, u) -> np.ndarray:
        """(n,) how far in u each vortex lies beyond its face."""
        first, last = np.array(self.film._stretches)[vortices.face].T
        over = np.maximum(np.where(first > 0, self.film.u[first] - u, -1.0),
                          np.where(last < len(self.film.width), u - self.film.u[last], -1.0))
        return np.where(vortices.on >= 0, -1.0, over)

    def _arrive(self, vortices, index, time) -> None:
        """A vortex on a crease: held there, or on to the other side."""
        film = self.film
        first, last = film._stretches[vortices.face[index]]
        ahead = abs(vortices.u[index] - film.u[last]) < abs(vortices.u[index] - film.u[first])
        crease = int(vortices.face[index]) - (0 if ahead else 1)
        self._on_crease(vortices, index, crease, time, 1 if ahead else -1)

    def _on_crease(self, vortices, index, crease, time, way) -> None:
        """Put a vortex that comes the way +1 (rising s), -1 or 0 (it starts there) on a crease."""
        vortices.u[index] = self.film.u[self.film.crease_knots[crease]]
        vortices.on[index], vortices.face[index] = crease, crease + 1
        if self._rates(vortices, vortices.u, vortices.angle)[4][index]:
            if not vortices.kept[index]:
                vortices.kept[index] = True
                vortices.tell(time, 'capture', index, held_by=RIM)
            return
        self._leave(vortices, index, way)

    def _leave(self, vortices, index, way=0) -> None:
        crease = int(vortices.on[index])
        after, before = (self._drift(vortices, state)[0][index, 0]
                         for state in self._states(vortices, vortices.u, vortices.angle, (True, False)))
        onward = after > 0.0 if not way else after > 0.0 if way > 0 else not before < 0.0
        vortices.on[index], vortices.face[index] = FREE, crease + 1 if onward else crease

    def _start(self, vortices, time) -> None:
        """Hold what is drawn on a crease."""
        self._remove(vortices, time)
        self._shed(vortices, time)
        for index in range(len(vortices)):
            crease = self.film.crease_at(vortices.u[index])
            if crease is not None:
                self._on_crease(vortices, index, crease, time, 0)
        self._pin(vortices, time)
        self._settle(vortices, time)

    def _settle(self, vortices, time) -> None:
        """Vortices that came to the bottom of a smooth valley, and those that left a rim or valley."""
        for index, away in self._valley_distances(vortices, self.film.arc(vortices.u)):
            if away > RELEASED if vortices.kept[index] else away < REACH:
                vortices.kept[index] = not vortices.kept[index]
                vortices.tell(time, 'capture' if vortices.kept[index] else 'release', index, held_by=RIM)

    def _remove(self, vortices, time) -> None:
        """Opposite vortices that met, and those at an edge line."""
        def energy() -> float:
            return self.energy(vortices)
        while len(vortices) > 1:
            places = vortices.positions()
            apart = np.linalg.norm(places[:, None] - places, axis=-1)
            apart[vortices.quanta[:, None] * vortices.quanta >= 0] = np.inf
            first, second = np.unravel_index(int(np.argmin(apart)), apart.shape)
            if not apart[first, second] < self.capture:
                break
            before = energy()
            numbers = tuple(int(vortices.numbers[k]) for k in (first, second))
            x, y, angle, distance = vortices.places()[second].tolist()
            vortices.tell(time, 'pair', first, partner=numbers[1], partner_quantum_number=int(vortices.quanta[second]),
                          partner_x=x, partner_y=y, partner_angle=angle, partner_distance=distance)
            vortices.lost.append((float(time), 'pair', numbers))
            smaller = abs(vortices.quanta[first]) < abs(vortices.quanta[second])
            large, small = (second, first) if smaller else (first, second)
            vortices.quanta[large] += vortices.quanta[small]
            kept = np.ones(len(vortices), dtype=bool)
            kept[small], kept[large] = False, vortices.quanta[large] != 0
            vortices.drop(kept)
            self.removal_loss += before - energy()
        if not len(vortices):
            return
        s = self.film.arc(vortices.u)
        for end, pole in enumerate(self.film.poles):
            if pole:
                continue
            away = s if end == 0 else self.film.length - s
            for number in vortices.numbers[away < self.capture]:
                index, before = int(np.flatnonzero(vortices.numbers == number)[0]), energy()
                vortices.tell(time, 'edge', index, edge=self.first_edge + end + 1)
                vortices.lost.append((float(time), 'edge', (int(number),)))
                if end == 1 and not self.film.poles[0]:                            # joins the flow around that edge
                    vortices.current += int(vortices.quanta[index])
                vortices.drop(np.arange(len(vortices)) != index)
                self.removal_loss += before - energy()
            s = self.film.arc(vortices.u)

    # ---- edge lines ----
    def _due(self, vortices, u, angle, end) -> tuple:
        """(how far edge line `end` is beyond the release of a vortex, <= 0: it keeps its quanta; the place u and the
        angle where the next one appears, its quantum)."""
        film, threshold = self.film, self.release_velocity
        angles = np.concatenate([2.0 * math.pi / EDGE_ANGLES * np.arange(EDGE_ANGLES), angle])
        beside = film.u[-1] - _BESIDE if end else film.u[0] + _BESIDE
        along = film.flow_along(beside, EDGE_ANGLES, angle, u, angle, vortices.quanta, vortices.current)
        best = int(np.argmax(np.abs(along)))
        speed, sense = abs(float(along[best])), 1 if along[best] > 0.0 else -1
        own, excess = np.flatnonzero(vortices.origin == end), speed
        if len(own):
            (r, z), (edge, height) = film.points(u[own]), film.points(film.u[-1 if end else 0])
            excess -= CIRCULATION_QUANTUM / math.pi * float((np.abs(vortices.quanta[own]) / np.hypot(
                r - edge, z - height)).sum())
        excess = excess / threshold - 1.0
        if excess <= 0.0:
            return excess, None, None, None
        least = RELEASE_MARGIN * max(release_distance(speed), RELEASE_REACH * self.capture)
        if least > film.length - 2.0 * self.capture:
            raise RuntimeError(f'{self.name}: edge {self.first_edge + end + 1} of the film releases a vortex at '
                               f'{speed:.3g} m/s, {least:.3g} m beside it, but the film is only {film.length:.3g} m wide: '
                               'raise release_velocity or leave it empty')
        quantum, away = sense if end else -sense, least * RELEASE_GROWTH ** np.arange(RELEASE_TRIES)
        places = np.array([film.at_arc(film.length - own if end else own)
                           for own in away[away <= film.length - 2.0 * self.capture]])
        flow = sense * film.flow_past(places, np.full(len(places), angles[best]), u, angle, vortices.quanta,
                                      vortices.current)
        pull = -sense * quantum * film.own_flow(places, self.core, -1 if end and not film.poles[0] else 0)
        margins = (flow - RELEASE_PULL * pull) / threshold                                  # pull: of its own image
        found = int(np.argmax(margins > 0.0))
        if not margins[found] > 0.0:
            return float(margins.max()), None, None, None
        return min(excess, float(margins[found])), float(places[found]), float(angles[best]), quantum

    def _shed(self, vortices, time) -> None:
        """Vortices that edge lines let go now."""
        for end in self._shedding:
            while (found := self._due(vortices, vortices.u, vortices.angle, end))[1] is not None:
                before = self.energy(vortices)
                vortices.add(*found[1:], end)
                vortices.way[-1] = self._ways(1)[0]
                self._turned = np.append(self._turned, np.zeros(vortices.next_number - 1 - len(self._turned)))
                self.release_work += self.energy(vortices) - before
                vortices.tell(time, 'hole_release' if self._posts[end] else 'nucleation', len(vortices) - 1,
                              edge=self.first_edge + end + 1)

    # ---- pins ----
    def _ways(self, count) -> np.ndarray:
        """(count,) [m] new random ways in slow flow."""
        length = None if self._surface is None else self._surface.mean_free_path
        return np.zeros(count) if length is None else self.pinning.random.exponential(length, count)

    def _carried(self, vortices, u, angle) -> tuple:
        """(velocity (n, 2) [m/s] without the sites, around and along; mass (n,); load (n,) of those on a site, else
        0)."""
        state, = self._states(vortices, u, angle, (True,), pins=False)
        flow, loads, on_site = state.flow(vortices.quanta)[:, ::-1], np.zeros(len(vortices)), vortices.held >= 0
        if on_site.any():
            loads[on_site] = np.linalg.norm(flow[on_site], axis=1) / self._sites.critical_speed(
                vortices.held[on_site], vortices.quanta[on_site], state.mass[on_site])
        return flow, state.mass, loads

    def _own_distances(self, vortices, u, angle) -> tuple:
        """(rows (k,) of the free vortices inside a site, their distances / radius of it (k,))."""
        rows = np.flatnonzero((vortices.inside != FREE) & (vortices.held == FREE))
        site = vortices.inside[rows]
        return rows, np.sqrt(self._sites._offset(self.film.marks(u[rows], angle[rows]), site)[1]) / self._sites.radii[site]

    def _pin_changes(self, vortices, u, angle, ways) -> list:
        """Entries of `_change` for the pins."""
        found, held, free = [], vortices.held, vortices.held == FREE
        if (held >= 0).any():
            found.append(float(self._carried(vortices, u, angle)[2].max()) - 1.0)
        if self._sites is not None and (free & (vortices.inside != FREE)).any():
            found.append(float(self._own_distances(vortices, u, angle)[1].max()) - 1.0 - LEFT_SITE)
            found.append(1.0 if self._caught(vortices, u, angle) else -1.0)
        if self._surface is not None:
            slow = self._rates(vortices, u, angle)[5] / (self._surface.critical_velocity * np.abs(vortices.quanta))
            if (held == SURFACE).any():
                found.append(float(slow[held == SURFACE].max()) - 1.0)
            if free.any():
                found.append(float((ways - vortices.way)[free].max()) / self.film.length if len(ways) else
                             REPIN - float(slow[free].min()))
        return found

    def _caught(self, vortices, u, angle) -> list:
        """[(row, site)] of the free vortices that a site catches here (Pinning._capture) and holds against the flow at
        its centre."""
        if not self.pinning.capture:
            return []
        flow, mass, _ = self._carried(vortices, u, angle)
        found = []
        self.pinning._capture(SimpleNamespace(held=vortices.held.copy(), quanta=vortices.quanta,
                                              positions=self.film.marks(u, angle)),
                              flow, mass, vortices.held, lambda kind, row, site: found.append((int(row), int(site))))
        while found:
            there = copy(vortices)
            there.u, there.angle, there.held = u, angle, vortices.held.copy()
            self._put_on(there, found)
            loads = self._carried(there, there.u, there.angle)[2]
            torn = [own for own in found if loads[own[0]] > 1.0]
            if not torn:
                break
            found = [own for own in found if own not in torn]
        return found

    def _put_on(self, vortices, found) -> None:
        """Vortices at the centres of sites [(row, site)], held there (new arrays u and angle)."""
        vortices.u, vortices.angle = vortices.u.copy(), vortices.angle.copy()
        for row, site in found:
            turn = self._sites.positions[site, 1] - vortices.angle[row]
            vortices.u[row], vortices.held[row] = self._sites.u[site], site
            vortices.angle[row] += math.remainder(turn, 2.0 * math.pi)

    def _pin(self, vortices, time) -> None:
        """What `_pin_changes` announced."""
        if self.pinning is None or not len(vortices):
            return
        surface, released = self._surface, np.zeros(len(vortices), dtype=bool)
        if self._sites is not None:
            for row in np.flatnonzero(self._carried(vortices, vortices.u, vortices.angle)[2] > 1.0):
                self._tell_pin(vortices, time, 'release', row)
                vortices.held[row], released[row] = FREE, True
            site, away = self._sites.nearest(self._marks(vortices))
            radii = self._sites.radii[site] * np.where(vortices.inside == site, 1.0 + LEFT_SITE, 1.0)
            vortices.inside = np.where((away < radii) | (vortices.held == site), site, FREE)
            vortices.inside[vortices.on != FREE] = FREE
            found = self._caught(vortices, vortices.u, vortices.angle)
            if found:
                before, places = self.energy(vortices), copy(vortices)
                self._put_on(vortices, found)
                for row, site in found:                              # told with the places before
                    places.held[row] = site
                    self._tell_pin(places, time, 'capture', row)
                    vortices.kept[row], vortices.inside[row] = False, site
                self.capture_loss += before - self.energy(vortices)
        if surface is not None:
            slow = self._rates(vortices, vortices.u, vortices.angle)[5] / (
                surface.critical_velocity * np.abs(vortices.quanta))
            for row in np.flatnonzero((vortices.held == SURFACE) & (slow > 1.0)):
                self._tell_pin(vortices, time, 'release', row)
                vortices.held[row], released[row] = FREE, True
            stops = (vortices.held == FREE) & ~released & (slow < REPIN)
            if surface.mean_free_path is not None:
                stops &= vortices.way < 0.0
            for row in np.flatnonzero(stops):
                vortices.held[row], vortices.way[row] = SURFACE, self._ways(1)[0]
                self._tell_pin(vortices, time, 'capture', row)
        if self._sites is not None and (vortices.inside != FREE).any():
            flow, mass, _ = self._carried(vortices, vortices.u, vortices.angle)
            self.pinning.refuse_orbits(SimpleNamespace(held=vortices.held, positions=self._marks(vortices),
                                                       quanta=vortices.quanta, numbers=vortices.numbers),
                                       flow, mass, self._end - time, MAX_STEPS, self.name)

    def _tell_pin(self, vortices, time, kind, row) -> None:
        site = int(vortices.held[row])
        vortices.tell(time, kind, row, **({'held_by': ROUGH_SURFACE} if site == SURFACE else {
            'held_by': SITE, 'site': int(self._sites.numbers[site])}))

    def _meeting(self, vortices, read, before, end) -> float | None:
        """First time in (before, end] at which a free vortex comes within the radius of a site, or, inside one, within
        its capture radius; None: never. read(time) -> (u, angle, ..)."""
        sites, free = self._sites, (vortices.held == FREE) & (vortices.on == FREE)
        rows, own = np.nonzero((free & (vortices.inside == FREE))[:, None] & np.ones(len(sites), dtype=bool))
        reach = sites.radii[own]
        if self.pinning.capture:
            inner, away = self._own_distances(vortices, vortices.u, vortices.angle)
            capture = sites.capture_radii[vortices.inside[inner]]
            inner = inner[(away * sites.radii[vortices.inside[inner]] > capture)
                          & (capture < sites.radii[vortices.inside[inner]])]
            rows, own = np.concatenate([rows, inner]), np.concatenate([own, vortices.inside[inner]])
            reach = np.concatenate([reach, sites.capture_radii[vortices.inside[inner]]])
        if not len(rows):
            return None
        low, high = sites.band[:, own]
        middle, half, widest = sites.positions[own, 1], sites.half_angle[own], sites.widest[own]

        def ways(u, angle, chosen) -> tuple:
            return sites._offset(self.film.marks(u[rows[chosen]], angle[rows[chosen]]), own[chosen])

        def look(first, last, count) -> float | None:
            times = np.linspace(first, last, count)
            u, angle = (np.stack(values)[:, rows] for values in zip(*(read(time)[:2] for time in times)))  # (count, k)
            (u_low, u_high), (turn_low, turn_high) = (
                (np.minimum(values[:-1], values[1:]), np.maximum(values[:-1], values[1:])) for values in (u, angle))
            wide, turned = 0.25 * (u_high - u_low), 0.25 * (turn_high - turn_low)
            near = (u_high + wide >= low) & (u_low - wide <= high) & (
                np.ceil((turn_low - turned - half - middle) / (2.0 * math.pi))
                <= np.floor((turn_high + turned + half - middle) / (2.0 * math.pi)))
            way = widest * np.hypot(u_high - u_low, turn_high - turn_low)
            for k in np.flatnonzero(near.any(axis=1)):
                chosen = np.flatnonzero(near[k])
                found = (cross(chosen, times[k], times[k + 1]) if (way[k, chosen] < SITE_STEP * reach[chosen]).all() else
                         look(times[k], times[k + 1], LOOK))
                if found is not None:
                    return found
            return None

        def cross(chosen, first, last) -> float | None:
            """The same on a way that is straight."""
            start, stop = (ways(*read(time)[:2], chosen)[0] for time in (first, last))
            step = stop - start
            share = np.clip(-(start * step).sum(axis=1) / np.maximum((step ** 2).sum(axis=1), 1e-300), 0.0, 1.0)
            found = []
            for target, part in zip(chosen, share):
                def gap(time):
                    return 1.0 - 1e-9 - float(ways(*read(time)[:2], np.array([target]))[1][0]) / reach[target] ** 2
                for time in (first + part * (last - first), last):
                    if gap(time) > 0.0:
                        found.append(self._moment(gap, first, time))
                        break
            return min(found, default=None)
        return look(before, end, FIRST_LOOK)

    # ---- energies ----
    def _flow_energy(self, vortices) -> float:
        return self.film.state(vortices.u, vortices.angle, vortices.quanta, self.core, vortices.current).energy

    def _pin_energy(self, vortices) -> float:
        if self._sites is None or not len(vortices):
            return 0.0
        return float(self.pinning.energies(self._marks(vortices), vortices.quanta).sum())

    def energy(self, vortices) -> float:
        """[J] of the flow and the sites."""
        return self._flow_energy(vortices) + self._pin_energy(vortices)


class RoundHistory:
    """Recorded motion of all film parts together: times (t,) [s]; places (t, count, 4) as in
    RoundVortices.places (NaN once a vortex is gone), held (t, count) bool, edge_quanta (t, 2 x parts), energies,
    momenta, friction_loss, removal_loss (t,), turned (t, count) [rad] (header), parts (count,) the mover of each, pin_energies, capture_loss (t,), sites
    (t, count) the pin that holds each (RoundMotion._row), release_work (t,); quanta_of {number: quanta}; lost, events
    in the order of time."""

    def __init__(self, times, count, movers):
        self.times, self.count = np.asarray(times), int(count)
        self.places = np.full((len(times), self.count, 4), np.nan)
        self.held, self.turned = np.zeros((len(times), self.count), dtype=bool), np.zeros((len(times), self.count))
        self.edge_quanta = np.array([sum((motion.rows[k][3] for motion, _ in movers), []) for k in range(len(times))])
        self.sites = np.full((len(times), self.count), FREE, dtype=np.int64)
        for motion, _ in movers:
            for k, (own, places, held, *_, turned, _, _, sites, _) in enumerate(motion.rows):
                self.places[k, own], self.held[k, own], self.turned[k, own] = places, held, turned
                self.sites[k, own] = sites
        (self.energies, self.momenta, self.friction_loss, self.removal_loss, self.pin_energies, self.capture_loss,
         self.release_work) = (np.array([sum(motion.rows[k][entry] for motion, _ in movers) for k in range(len(times))],
                                        dtype=np.float64) for entry in (4, 5, 6, 7, 9, 10, 12))
        self.quanta_of = {number: quanta for _, vortices in movers for number, quanta in vortices.quanta_of.items()}
        self.parts = np.full(self.count, -1, dtype=np.int64)
        for index, (_, vortices) in enumerate(movers):
            self.parts[np.array(list(vortices.quanta_of), dtype=np.int64) - 1] = index
        self.events = sorted((event for _, vortices in movers for event in vortices.events),
                             key=lambda event: event['time'])
        self.lost = sorted(entry for _, vortices in movers for entry in vortices.lost)
