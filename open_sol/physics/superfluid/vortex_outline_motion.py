"""RoundMotion: single vortices that drift over the whole film of a round body, over its rims, and stay where a rim
holds them. Host numpy."""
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
# Steps. Vortices held on one rim answer to each other faster than all else moves (the less friction, the faster: along
# the bend it is the push across that has to give way), so the solver is one that changes to an implicit rule by itself
# (LSODA). It runs from one change to the next; changes are found on its interpolation.
import math
from copy import copy

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_motion import MAX_STEPS

POLE_ZONE = 0.05               # x the largest radius: nearer to a pole the plane around it is used
FREE = -1                      # RoundVortices.on: on no crease
REACH, RELEASED = 1.0, 3.0     # film thicknesses from the bottom of a valley: held from the first on, free again beyond
#                                the second (a vortex that swings around a rim is one capture, not many)
_AT_CREASE = 1e-12             # u: closer to a crease is on it
TOLERANCE = 1e-8               # error of a step in u and phi, less where another vortex or an edge is near


class RoundVortices:
    """Vortices on a RoundFilm at one instant, each (n,): u, angle, quanta, numbers (1-based, they keep theirs), face
    the smooth stretch of the outline it is on, on the crease it is on (FREE: none), kept (bool) held by a rim or
    valley. current: quanta of the current through the whole part. lost, events as in vortex_motion.VortexArray, an
    event also with its place as in `places`."""
    _ROWS = ('u', 'angle', 'quanta', 'numbers', 'face', 'on', 'kept')

    def __init__(self, film, u, angle, quanta, numbers, current=0):
        self.film, self.current = film, int(current)
        self.u, self.angle = np.array(u, dtype=np.float64), np.array(angle, dtype=np.float64)
        self.quanta, self.numbers = np.array(quanta, dtype=np.int64), np.array(numbers, dtype=np.int64)
        borders = film.u[film.crease_knots]
        for value in borders:
            self.u[np.abs(self.u - value) < 1e-9] = value
        self.face = np.searchsorted(borders, self.u, side='right')
        self.on, self.kept = np.full(len(self.u), FREE, dtype=np.int64), np.zeros(len(self.u), dtype=bool)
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
    the valleys that count as holding a vortex."""

    def __init__(self, film, friction, transverse, core, capture, rings, name='superfluid film'):
        self.film, self.friction, self.transverse, self.core, self.capture = film, friction, transverse, core, capture
        self.name, self.rows = name, []
        self._turned = np.zeros(0)                             # [rad] (n,) header, 'Turns'
        self.valleys = rings
        self.friction_loss = self.removal_loss = 0.0
        r = np.exp(film._table[3, :, 2])
        wide = np.flatnonzero(r > POLE_ZONE * r.max())
        self._zones = (film.u[wide[0]] if film.poles[0] else -math.inf, film.u[wide[-1]] if film.poles[1] else math.inf)

    # ---- velocities ----
    def _state(self, vortices, u, angle, behind):
        """RoundState with every vortex read on its own face; held ones on the face behind or before their crease."""
        film = self.film
        face = np.where((vortices.on >= 0) & ~behind, vortices.face - 1, vortices.face) if vortices.on.max() >= 0 else (
            vortices.face)
        first, last = np.array(film._stretches)[face].T
        cell = np.clip(film.cell_of(u), first, last - 1)
        return film.state(u, angle, vortices.quanta, self.core, vortices.current, cell)

    def _drift(self, vortices, state) -> tuple:
        """((n, 2) velocity along s and phi, (n,) power friction takes)."""
        flow, sense = state.flow(vortices.quanta), np.sign(vortices.quanta)
        turned = np.stack([flow[:, 1], -flow[:, 0]], axis=1)                                      # N x v
        velocity = (1.0 - self.transverse) * flow - self.friction * sense[:, None] * turned
        power = self.friction * CIRCULATION_QUANTUM * np.abs(vortices.quanta) * state.mass * (flow ** 2).sum(axis=1)
        return velocity, power

    def _rates(self, vortices, u, angle) -> tuple:
        """(du/dt, dphi/dt, friction power [W], state, whether each held one is still held)."""
        after = self._state(vortices, u, angle, True)
        velocity, power = self._drift(vortices, after)
        on = np.flatnonzero(vortices.on >= 0)
        stays = np.ones(len(vortices), dtype=bool)
        if len(on):
            before, _ = self._drift(vortices, self._state(vortices, u, angle, False))
            stays[on] = (before[on, 0] >= 0.0) & (velocity[on, 0] <= 0.0)
            room = before[on, 0] - velocity[on, 0]
            share = np.where(room > 0.0, before[on, 0] / np.where(room > 0.0, room, 1.0), 0.5)
            around = (1.0 - share) * before[on, 1] + share * velocity[on, 1]
            around[room <= 0.0] = 0.0                                                             # no friction, alone
            velocity[on] = np.stack([np.zeros(len(on)), around], axis=1)
            power[on] = -after.around[on] * around
        return velocity[:, 0] / after.r, velocity[:, 1] / after.r, float(power.sum()), after, stays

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
        return np.maximum(room, 1e-300)

    def _line(self, end) -> float:
        return 0.0 if end == 0 else self.film.length

    # ---- motion ----
    def run(self, vortices, times) -> None:
        """Move the vortices (in place) through the times [s] (rising, the first one is their start) and keep a row of
        `rows` for each."""
        self._turned = np.zeros(int(vortices.numbers.max(initial=0)))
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
        if not len(vortices):
            return True
        if len(vortices) == 1:
            u_rate, turn, *_ = self._rates(vortices, vortices.u, vortices.angle)
            return bool(vortices.kept[0]) or not u_rate.any() and not turn.any()
        return False

    def _row(self, vortices) -> tuple:
        """One record: numbers, places (n, 4), held, quanta around the edge lines,
        energy, angular momentum, energies taken by friction and with lost vortices, turned (header)."""
        return (vortices.numbers - 1, vortices.places(), vortices.kept.copy(), vortices.around_edges(),
                self.energy(vortices), vortices.film.momentum(vortices.u, vortices.quanta, vortices.current),
                self.friction_loss, self.removal_loss, self._turned[vortices.numbers - 1])

    def _segment(self, vortices, now, times) -> tuple:
        """Follow the vortices until something changes; (time, steps)."""
        from scipy.integrate import LSODA
        film, count, wide = self.film, len(vortices), self._limits(vortices)
        zone = self._zone(vortices)
        near, origin = zone != 0.0, np.where(zone > 0.0, film.u[-1], film.u[0])
        plane = np.exp(zone * (origin - vortices.u) + 1j * vortices.angle)
        turns = vortices.angle.copy()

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
            u_rate, turn, power, _, _ = self._rates(vortices, u, angle)
            if near.any():
                own = now * (-zone * u_rate + 1j * turn)
                u_rate, turn = np.where(near, own.real, u_rate), np.where(near, own.imag, turn)
            return np.concatenate([u_rate, turn, [power / scale]])

        def changes(y) -> float:
            u, angle, _ = read(y)
            return self._change(vortices, u, angle)

        def put(y, onto) -> None:
            onto.u, onto.angle, _ = read(y)
            onto.u = np.where(onto.on >= 0, vortices.u, onto.u)

        booked, r = self.friction_loss, np.exp(film._read(vortices.u, film.cell_of(vortices.u))[0][:, 2])
        scale = abs(self.energy(vortices)) or 1.0
        fine = TOLERANCE * np.minimum(1.0, self._room(vortices, vortices.positions()) / np.maximum(r, 1e-300))
        fine = np.where(near, TOLERANCE * np.abs(plane), fine)
        start = np.concatenate([np.where(near, plane.real, vortices.u), np.where(near, plane.imag, vortices.angle),
                                [0.0]])
        solver = LSODA(rates, now, start, float(times[-1]), rtol=1e-12, atol=np.concatenate([fine, fine, [TOLERANCE]]))
        way = None
        for steps in range(1, MAX_STEPS + 1):
            before, here = solver.t, vortices.u + 1j * vortices.angle
            message = solver.step()
            if solver.status == 'failed' or not np.isfinite(solver.y).all():
                raise RuntimeError(f'{self.name}: the motion of the vortices could not be followed beyond {before:.6g} '
                                   f's ({message}): raise capture_distance or shorten the time')
            path, end = solver.dense_output(), solver.t
            changed = changes(solver.y) > 0.0
            if changed:
                end = self._moment(lambda time: changes(path(time)), before, end)
            at_end = path(end) if changed else solver.y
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
            if changed:
                self._happen(vortices, end)
                return end, steps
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
        if len(vortices) == 1:                                    # alone, its turns do not matter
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

    def _change(self, vortices, u, angle) -> float:
        """> 0 once a vortex is beyond its face, tears loose, is about to be lost, or enters or leaves a valley."""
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
        return max(found)

    def _valley_distances(self, vortices, s) -> list:
        """[(index, distance / film thickness there to the bottom of the nearest valley)] of vortices on no crease;
        those not held yet: of the smooth valleys only, a crease takes them when they reach it."""
        if not self.friction:
            return []
        result = []
        for index in np.flatnonzero(vortices.on == FREE):
            away = [abs(float(s[index]) - ring.arc) / ring.thickness
                    for ring in self.valleys.get(int(np.sign(vortices.quanta[index])), ())
                    if ring.turn is None or vortices.kept[index]]
            if away or vortices.kept[index]:
                result.append((int(index), min(away, default=2.0 * RELEASED)))
        return result

    def _loose(self, vortices, u, angle) -> np.ndarray:
        """(n,) > 0 where a vortex on a crease is no longer pushed onto it from both sides, relative to those pushes."""
        after, before = (self._drift(vortices, self._state(vortices, u, angle, behind))[0][:, 0]
                         for behind in (True, False))
        size = np.maximum(np.abs(after) + np.abs(before), 1e-300)
        return np.where(vortices.on >= 0, np.maximum(after, -before) / size - 1e-12, -1.0)

    def _happen(self, vortices, time) -> None:
        """What `_change` announced."""
        self._remove(vortices, time)
        if not len(vortices):
            return
        over = self._beyond(vortices, vortices.u)
        for index in np.flatnonzero(over > 0.0):
            self._arrive(vortices, int(index), time)
        for index in np.flatnonzero(self._loose(vortices, vortices.u, vortices.angle) > 0.0):
            self._leave(vortices, int(index))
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
                vortices.tell(time, 'capture', index)
            return
        self._leave(vortices, index, way)

    def _leave(self, vortices, index, way=0) -> None:
        crease = int(vortices.on[index])
        before = self._drift(vortices, self._state(vortices, vortices.u, vortices.angle, False))[0][index, 0]
        after = self._drift(vortices, self._state(vortices, vortices.u, vortices.angle, True))[0][index, 0]
        onward = after > 0.0 if not way else after > 0.0 if way > 0 else not before < 0.0
        vortices.on[index], vortices.face[index] = FREE, crease + 1 if onward else crease

    def _start(self, vortices, time) -> None:
        """Hold what is drawn on a crease."""
        self._remove(vortices, time)
        for index in range(len(vortices)):
            crease = self.film.crease_at(vortices.u[index])
            if crease is not None:
                self._on_crease(vortices, index, crease, time, 0)
        self._settle(vortices, time)

    def _settle(self, vortices, time) -> None:
        """Vortices that came to the bottom of a smooth valley, and those that left a rim or valley."""
        for index, away in self._valley_distances(vortices, self.film.arc(vortices.u)):
            if away > RELEASED if vortices.kept[index] else away < REACH:
                vortices.kept[index] = not vortices.kept[index]
                vortices.tell(time, 'capture' if vortices.kept[index] else 'release', index)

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
                vortices.tell(time, 'edge', index, edge=end + 1)
                vortices.lost.append((float(time), 'edge', (int(number),)))
                if end == 1 and not self.film.poles[0]:                            # joins the flow around that edge
                    vortices.current += int(vortices.quanta[index])
                vortices.drop(np.arange(len(vortices)) != index)
                self.removal_loss += before - energy()
            s = self.film.arc(vortices.u)

    def energy(self, vortices) -> float:
        return self.film.state(vortices.u, vortices.angle, vortices.quanta, self.core, vortices.current).energy


class RoundHistory:
    """Recorded motion of all film parts together: times (t,) [s]; places (t, count, 4) as in
    RoundVortices.places (NaN once a vortex is gone), held (t, count) bool, edge_quanta (t, 2 x parts), energies,
    momenta, friction_loss, removal_loss (t,), turned (t, count) [rad] (header); lost, events in the order of time."""

    def __init__(self, times, count, movers):
        self.times, self.count = np.asarray(times), int(count)
        self.places = np.full((len(times), self.count, 4), np.nan)
        self.held, self.turned = np.zeros((len(times), self.count), dtype=bool), np.zeros((len(times), self.count))
        self.edge_quanta = np.array([sum((motion.rows[k][3] for motion, _ in movers), []) for k in range(len(times))])
        for motion, _ in movers:
            for k, (own, places, held, *_, turned) in enumerate(motion.rows):
                self.places[k, own], self.held[k, own], self.turned[k, own] = places, held, turned
        self.energies, self.momenta, self.friction_loss, self.removal_loss = (
            np.array([sum(motion.rows[k][entry] for motion, _ in movers) for k in range(len(times))])
            for entry in range(4, 8))
        self.events = sorted((event for _, vortices in movers for event in vortices.events),
                             key=lambda event: event['time'])
        self.lost = sorted(entry for _, vortices in movers for entry in vortices.lost)
