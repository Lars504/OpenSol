"""SurfaceMotion: single vortices that drift over the film on the faces of a 3D solid, over its edges, and stay where a sharp
edge, a pinning site or a rough surface holds them. Host numpy, scipy inside functions."""
# Law of motion: vortex_motion.py with N the outward normal: x' = (1 - a') v - a sign(n) N x v, v the superfluid velocity that
# carries the vortex; friction takes a kappa |n| D v^2. The flow is that of vortex_flow_charts.ChartFlow: places are w in its
# charts, where N x is a product with j and a length is |dw| / |dw/dx|. The film is at rest and does not change.
#
# Steps. Between two changes of a chart or of what holds a vortex the way is one of scipy's one-step rules (RK45), in the
# charts the vortices are in, with an error per step against the way to the next vortex or edge. Charts change between whole
# steps only: the flow there goes on to 1e-6 of its speed (uneven film: 1e-4), not exactly. A step that leads out of a chart
# is taken again, shorter (ChartFlow raises, `rates` answers NaN, the rule halves).
#
# Sharp bends (vortex_outline_motion.py says why): a vortex is read on its own smooth face, also a little beyond its end; a
# step ends on the bend exactly. Both sides push towards it: held on it, `kept`, moving only along it with the mean of both
# velocities that has no part across (event 'capture', held_by rim); both the same way: over it; the pushes of the others
# win: it leaves (event 'release'). The less friction, the faster this mean answers to the others: with a vortex on a bend
# the rule is an implicit one (Radau), but without the ripple of the mesh (below), where RK45 takes a quarter of the solves.
# Where three bends meet nothing is known of the flow in reach of the thin film: an error. A rounded edge needs none of this:
# the thinner film there draws the vortex in, and it comes to rest in its middle.
#
# Energy (vortex_energy.py). Where a stretch of the way ends (at a change of chart, or once the energy asks for a step of
# DRIFT x the room) `_correct` takes the vortices back to it; on a bend they move along it only.
#
# Along a sharp edge under an uneven film the energy goes up and down once per mesh edge: the film there is a dip some 10 nm
# wide, and the mesh resolves neither its thickness nor the flow through it. Film of 10 nm on a disk of 3 um, edges of 50 nm,
# in kappa^2 D / (4 pi), D at the edge: height 0.35, slope 30 per um, where a vortex 1 um away pulls with 2. Measured, all
# not enough: edges of 25 nm 0.2 and 34; D smoothed along the edge 0.12 and 12 (25 nm: 0.05 and 11), D of the distance to
# the edge alone 0.10 and 11, rows of 3 or 10 nm along the edge 0.27 and 25 to 27, cubic elements 0.33 and 24. Nearly all
# of it is the vortex's own energy, a function of its place alone. So that ripple (vortex_crease.py) is taken out of the force
# along the edge (`_along_crease`) and out of the energy (`_flow_energy`) alike, for vortices on an edge; not for free ones: an
# edge lets go only where both with and without the ripple nothing holds the vortex (`_loose`), else the ripple just beside the
# edge would bring it back at once. What the energy changes by when an edge takes hold of a vortex or lets it go is
# booked apart (`crease_change`). `_along_edge` measures at every capture what is left and says it (`doubts`).
# Not so for friction below SLIDES: an edge then hardly holds a vortex that is pulled along it, and just beside the edge the
# ripple, there in full, leads it back in circles of some nm (friction 0.005: 1e4 of them in the time in which it should go
# around the disk). The mesh holds it on the edge then, and `_along_edge` says so.
#
# Lost are vortices that reach an edge line of the film ('edge') or one of the opposite sense ('pair'). The circulation of
# the line, counted with the film on its left, falls by the quanta that leave over it and grows by those it releases; one that
# passes a loop around a handle changes the quanta of that loop (ChartFlow.step).
#
# Release (only with a release_velocity): the rules of vortex_motion.py, "Release", at every hole and post, with
# edge_nucleation at the longest line of a film part too. Pins: the rules of vortex_pinning.py, as in
# vortex_outline_motion.py, "Pins"; SurfaceSites has the distances. Pairs inside the film: vortex_pairs_surface.py, after pins
# and edges.
import math
from copy import copy
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .surface_loops import place_of
from .vortex_crease import CreaseRipple
from .vortex_energy import LARGEST, book, mesh_share, steps_back
from .vortex_flow_charts import Places
from .vortex_outline_motion import LEFT_SITE, RIM, ROUGH_SURFACE, SITE
from .vortex_pairs import RELEASE_GROWTH, RELEASE_MARGIN, RELEASE_PULL, RELEASE_REACH, RELEASE_TRIES
from .vortex_pinning import FREE, OVERLAP, REPIN, SURFACE, PinSites, release_distance

TOLERANCE = 1e-5               # error of a step x the way to the next vortex, edge line, or across two film elements
LOSS = 1e-6                    # and of the energy that friction takes, x the energy of the flow
LOOSEST = 0.01                 # both are more by 1 / friction on a bend, where the way along it is so much less exact
RIPPLED = 10.0                 # and by this under an uneven film: what the mesh leaves of its ripple is 5 % of the pull there
CLEARLY = 0.1                  # push off such a bend / the pushes of both sides, with the ripple, from which on it lets go
SLIDES = 0.02                  # friction from which on a vortex on such a bend goes without the ripple
FIRST_STEP = 0.02              # x that way, at the speed there
JACOBIAN_STEP = 2e-3           # x the way to the next vortex or edge
MAX_STEPS = 50000              # of a run: hours
SLOW_STEPS = 500               # as often the pace is looked at: slow are more than SLOW_PACE of these steps per record
SLOW_PACE = 50
LOOKS = 9                      # places along a step at which a site is looked for, and again between two of them
STRAIGHT = 0.125               # x the radius of a site: way between two of these that counts as straight
STILL = 1e-9                   # x the size of the film: a vortex that would go less than this to the end is at rest
AWAY = 1e-7                    # elements: beyond a bend
EDGE_PLACES = 9                # over a mesh edge, at which the pull along it on a vortex held there is compared
DRIFT = 1e-4                   # x the way to the next vortex or edge: a step back to the energy that ends a stretch
KEPT, MOST_BETWEEN = 0.5, 12   # elements between places kept along the ways, and how many within one step
PATH_LIMIT = 40000             # places kept along the ways of all vortices together
RIM_HELD = -3                  # beside FREE, SURFACE and the sites in records: held by a sharp edge


class SurfaceSites(PinSites):
    """Sites at places (p, 3) [m] on the faces of a solid. A vortex: a row x (3), e1 (3), e2 (3) with e1, e2, N a
    right-handed frame in which all vectors are; its distance to a site is the straight one, on a flat face the way on the
    film, on one of bending radius R short of it by (d / R)^2 / 24."""

    def __init__(self, positions, radii, depths, capture_radii=None, names=None):
        self.places = np.array(positions, dtype=np.float64).reshape(-1, 3)
        self.positions = np.pad(self.places, ((0, 0), (0, 6)))                    # rows like those of the vortices
        self._take(radii, depths, capture_radii, names)
        self._refuse_overlap(None)

    def _refuse_overlap(self, size) -> None:
        for second in range(1, len(self)):
            apart = np.linalg.norm(self.places[:second] - self.places[second], axis=1)
            bad = np.flatnonzero(apart < (self.radii[:second] + self.radii[second]) * (1.0 - OVERLAP))
            if len(bad):
                first = int(bad[0])
                raise ValueError(f"vortex pinning: the sites '{self.names[first]}' at {place_of(self.places[first])} and "
                                 f"'{self.names[second]}' at {place_of(self.places[second])} overlap: move them apart, or "
                                 'draw one site for both')

    def nearest(self, points) -> tuple:
        places = np.asarray(points, dtype=np.float64).reshape(-1, 9)[:, :3]
        away = np.linalg.norm(places[:, None] - self.places, axis=-1)
        site = np.argmin(away - self.radii, axis=1)
        return site, away[np.arange(len(places)), site]

    def _offset(self, points, site) -> tuple:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 9)
        away = points[:, :3] - self.places[site]
        return np.einsum('nac,nc->na', points[:, 3:].reshape(-1, 2, 3), away), (away ** 2).sum(axis=1)


class MovingVortices:
    """Vortices on a ChartFlow at one instant: places (Places); each (n,): quanta, numbers (1-based, they keep theirs), face
    the smooth face it is on, bend the mesh edge of the sharp bend that holds it (-1: none), held by a pin (vortex_pinning:
    FREE, SURFACE or the site), inside the site whose force it feels (FREE: none), way [m] it goes on in slow flow until the
    rough surface holds it, origin edge line that released it (-1: drawn). line_quanta: around every edge line, film on the
    left; loop_quanta: around the loops of the handles; core: radius a0 [m]. quanta_of {number: quanta} of every one that ever
    was; lost, events as
    in vortex_motion.VortexArray, with x, y, z."""
    _ROWS = ('quanta', 'numbers', 'face', 'bend', 'held', 'inside', 'way', 'origin')

    def __init__(self, flow, places, quanta, line_quanta, loop_quanta, core, held=None):
        count = len(quanta)
        self.flow, self.places, self.core = flow, places, float(core)
        self.quanta, self.numbers = np.array(quanta, dtype=np.int64), np.arange(1, count + 1)
        self.face = flow.faces.face_numbers[places.element]
        self.bend = np.full(count, -1, dtype=np.int64)
        self.held = np.full(count, FREE, dtype=np.int64) if held is None else np.array(held, dtype=np.int64)
        self.inside, self.way = np.maximum(self.held, FREE), np.zeros(count)
        self.origin = np.full(count, -1, dtype=np.int64)
        self.line_quanta, self.loop_quanta = np.array(line_quanta, dtype=np.int64), np.array(loop_quanta, dtype=np.int64)
        self.quanta_of = dict(zip(self.numbers.tolist(), self.quanta.tolist()))
        self.next_number, self.lost, self.events = count + 1, [], []

    def __len__(self) -> int:
        return len(self.quanta)

    def copy(self) -> 'MovingVortices':
        other = copy(self)
        for name, value in vars(self).items():
            if name not in ('flow', 'places'):
                setattr(other, name, value.copy() if hasattr(value, 'copy') else value)
        return other

    @property
    def positions(self) -> np.ndarray:
        """(n, 3) [m]."""
        return self.flow.points(self.places)

    @property
    def stays(self) -> np.ndarray:
        """(n,) bool: held by an edge or a pin."""
        return (self.held != FREE) | (self.bend >= 0)

    def drop(self, kept) -> None:
        self.places = self.places.take(kept)
        for name in self._ROWS:
            setattr(self, name, getattr(self, name)[kept])

    def add(self, places, quantum, line=-1, crossed=0) -> None:
        """A free vortex at `places` (one) that an edge line lets go (-1: that the film makes); crossed: ChartFlow.step, of
        its way from where it comes from."""
        old = self.places
        self.places = Places(*(np.concatenate([getattr(old, name), getattr(places, name)])
                               for name in ('chart', 'w', 'element', 'shares')))
        new = dict(quanta=quantum, numbers=self.next_number, face=self.flow.faces.face_numbers[places.element[0]], bend=-1,
                   held=FREE, inside=FREE, way=0.0, origin=line)
        for name in self._ROWS:
            own = getattr(self, name)
            setattr(self, name, np.append(own, np.array([new[name]], dtype=own.dtype)))
        if line >= 0:
            self.line_quanta[line] += quantum
        self.loop_quanta = self.loop_quanta + np.rint(crossed * quantum * np.ones(len(self.loop_quanta))).astype(np.int64)
        self.quanta_of[self.next_number] = int(quantum)
        self.next_number += 1

    def tell(self, time, kind, index, **more) -> None:
        x, y, z = self.positions[index].tolist()
        self.events.append({'time': float(time), 'kind': kind, 'vortex': int(self.numbers[index]),
                            'quantum_number': int(self.quanta[index]), 'x': x, 'y': y, 'z': z, **more})


class _Look:
    """The flow at some places of the vortices: solution, on the other side of their bend `behind` (None: nobody is on
    one), scales (n,) |dw/dx|, mass (n,) D, bare and flow (n,) complex: the velocity [m/s] that carries each in its chart
    without and with the sites; beside (k,), (k,): of those on a bend, what carries them just off it on their own side and
    behind, with the ripple of the mesh. energy [J]: of the flow, for vortices on a sharp edge under an uneven film without the
    ripple (vortex_crease.py)."""


class SurfaceMotion:
    """Mover of MovingVortices; the parameters as in vortex_motion.VortexMotion. pinning: a vortex_pinning.Pinning whose sites
    are SurfaceSites (None: no pins); pairs: vortex_pairs_surface.SurfacePairs or None; outer: per edge line whether it is the
    outer edge of its film part; warn(key, text): told at once what is in doubt or slow, kept in `doubts` too."""

    def __init__(self, flow, friction, transverse, core, capture, *, pinning=None, release_velocity=None,
                 edge_nucleation=False, outer=(), pairs=None, end=math.inf, warn=None):
        self.flow, self.friction, self.transverse, self.core = flow, friction, transverse, core
        self.capture, self.name, self.pinning, self.end = capture, flow.name, pinning, end
        self._sites, self._surface = (None, None) if pinning is None else (pinning.sites, pinning.surface)
        self.release_velocity, self.pairs = release_velocity, pairs
        self._shedding = [] if release_velocity is None else [
            line for line, own in enumerate(outer) if edge_nucleation or not own]
        self._outer, self._size = list(outer), math.sqrt(flow.film.area)
        self.losses = dict.fromkeys(('friction_loss', 'capture_loss', 'removal_loss', 'release_work', 'mesh_work',
                                     'mesh_work_sum', 'mesh_work_largest', 'turnover', 'crease_change'), 0.0)
        self._level, self._ready = None, None        # what the energy + losses have to be; the flow at the start of a stretch
        self.steps, self._step, self._length, self.path = 0, None, 0, []
        self.doubts, self._warn, self._pace = {}, warn, None
        smallest = 2.0 * float(flow.faces.sizes.min())
        if capture > 0.5 * smallest:
            raise ValueError(f'{self.name}: capture_distance {capture:.3g} m is not small against the elements of the film '
                             f'(the smallest: {0.5 * smallest:.3g} m), in which it is measured: lower it')
        loops = flow.loops
        ends = np.bincount(loops.edges[loops.creases].ravel(), minlength=flow.film.n_dofs)
        self._creases = None
        if not flow.uniform and loops.creases.any() and friction >= SLIDES:
            self._creases = CreaseRipple(flow, core)
        self._corners = flow.film.dof_points[(ends != 0) & (ends != 2) & (loops.line_of_node < 0)]

    # ---- flow and velocities ----
    def _look(self, vortices, places, loop_quanta, sites=True) -> _Look:
        flow, look, quanta = self.flow, _Look(), vortices.quanta
        look.solution = solution = flow.solve(places, quanta, CIRCULATION_QUANTUM * vortices.line_quanta, loop_quanta)
        look.scales, look.mass = solution.scales, solution.roots ** 2
        look.bare = solution.rates(self.core) / look.scales
        look.push = np.zeros(len(quanta), dtype=complex)
        if sites and self._sites is not None and (vortices.inside != FREE).any():
            force = self._sites.force(self._marks(places, look.scales), quanta) @ [1.0, 1j]
            look.push = np.where(vortices.inside != FREE, 1j * force / (CIRCULATION_QUANTUM * quanta * look.mass), 0.0)
        look.flow, look.behind, look.rows = look.bare + look.push, None, np.flatnonzero(vortices.bend >= 0)
        ripple = 0.0
        if len(look.rows):
            edges = np.array([self._bend_edge(places, row, vortices) for row in look.rows], dtype=np.int64)
            beyond, look.across = flow.beyond_bend(places, look.rows, edges)
            other = solution.behind(beyond)
            look.behind = (other.rates(self.core) / other.scales)[look.rows] + look.push[look.rows]
            look.beside = look.flow[look.rows], look.behind.copy()
            if self._creases is not None:
                ripple = self._along_crease(look, places, quanta, edges)
        look.energy = solution.energy(self.core) - ripple
        return look

    def _along_crease(self, look, places, quanta, edges) -> float:
        """Takes the ripple of the mesh out of the force along its edge on every vortex on one, and out of its D; what it adds
        to the energy [J]."""
        ripple = 0.0
        for index, (row, edge) in enumerate(zip(look.rows, edges)):
            chart, across = self.flow.charts[places.chart[row]], look.across[index]
            number = int(np.flatnonzero(chart.bends == edge)[0])
            ends = chart.bend_w[number, [0, -1]]
            sense = np.sign((1j * across * (ends[1] - ends[0]).conjugate()).real)
            own, too_much, mass = self._creases.at(places, row, edge, slope=True)
            ripple += float(quanta[row]) ** 2 * own
            wanted = (((look.bare[row] * across.conjugate()).real * look.mass[row]
                       - sense * quanta[row] * too_much / CIRCULATION_QUANTUM) / mass
                      + (look.push[row] * across.conjugate()).real)
            look.mass[row] = mass
            for flow, at in ((look.flow, row), (look.behind, index)):
                flow[at] += (wanted - (flow[at] * across.conjugate()).real) * across
        return ripple

    def _flow_energy(self, vortices, solution) -> float:
        """[J] of the flow (`_Look.energy`)."""
        return solution.energy(self.core) - self._ripple(vortices, solution.places)

    def _ripple(self, vortices, places) -> float:
        """[J] what the mesh alone adds for the vortices on sharp edges."""
        if self._creases is None:
            return 0.0
        return sum(float(vortices.quanta[row]) ** 2 * self._creases.at(places, row, self._bend_edge(places, row, vortices))[0]
                   for row in np.flatnonzero(vortices.bend >= 0))

    def _bend_edge(self, places, row, vortices) -> int:
        """The mesh edge of its bend on which a vortex lies now."""
        edges = self.flow.loops.element_edges[places.element[row]]
        shares = places.shares[row][[2, 1, 0]]                               # that of the corner opposite to ab, ac, bc
        kept = np.where(self.flow.loops.creases[edges], np.abs(shares), np.inf)
        return int(edges[np.argmin(kept)])

    def _marks(self, places, scales=None) -> np.ndarray:
        """(n, 9) rows of SurfaceSites."""
        flow = self.flow
        if scales is None:
            scales = np.ones(len(places))
        first = flow.vectors(places, scales.astype(complex))
        second = flow.vectors(places, 1j * scales)
        first /= np.linalg.norm(first, axis=1)[:, None]
        second -= (second * first).sum(axis=1)[:, None] * first
        return np.concatenate([flow.points(places), first, second / np.linalg.norm(second, axis=1)[:, None]], axis=1)

    def _drift(self, flow, quanta) -> np.ndarray:
        return (1.0 - self.transverse - 1j * self.friction * np.sign(quanta)) * flow

    def _rates(self, vortices, look) -> tuple:
        """((n,) complex velocities [m/s] of the vortices in their charts, power friction takes [W], (n,) bool: a vortex on a
        bend is still held there, (n,) speed [m/s] of the superflow against which a rough surface has to hold each)."""
        quanta = vortices.quanta
        velocity = self._drift(look.flow, quanta)
        power = self.friction * CIRCULATION_QUANTUM * np.abs(quanta) * look.mass * np.abs(look.flow) ** 2
        stays, passing = np.ones(len(vortices), dtype=bool), np.abs(look.flow)
        if len(look.rows):
            on, across = look.rows, look.across
            along = 1j * across
            before, after = velocity[on], self._drift(look.behind, quanta[on])
            towards, away = (before * across.conj()).real, (after * across.conj()).real
            stays[on] = self._loose(vortices, look) <= 0.0
            room = towards - away
            share = np.where(room > 0.0, towards / np.where(room > 0.0, room, 1.0), 0.5)
            mean = (1.0 - share) * (before * along.conj()).real + share * (after * along.conj()).real
            mean[room <= 0.0] = 0.0                                          # no friction, nobody pushes
            velocity[on] = mean * along
            # force along the bend: kappa n D (part of the flow across it, the same on both sides)
            pull = 0.5 * ((look.flow[on] + look.behind) * across.conj()).real
            power[on] = -CIRCULATION_QUANTUM * quanta[on] * look.mass[on] * pull * mean
            passing[on] = np.where(stays[on], np.abs(pull), np.where(away > 0.0, np.abs(look.behind), passing[on]))
        stuck = vortices.held != FREE
        velocity[stuck], power[stuck] = 0.0, 0.0
        return velocity, float(power.sum()), stays, passing

    def _room(self, vortices, places) -> np.ndarray:
        """(n,) [m] to the nearest vortex or edge line, two elements at most."""
        apart, edge = self.flow.distances(places)
        room = np.minimum(np.minimum(edge, apart.min(axis=1, initial=np.inf)), 2.0 * self.flow.faces.sizes[places.element])
        if (vortices.inside != FREE).any():
            room = np.where(vortices.inside != FREE, np.minimum(room, self.pinning.room(self._marks(places))), room)
        return np.maximum(room, 1e-15)

    # ---- motion ----
    def start(self, vortices, time) -> None:
        """Hold and lose what the drawing says; before the first `advance`."""
        if self.pinning is not None:
            self.pinning.reset()
            vortices.way = self._ways(len(vortices))
        vortices.places = self.flow.settle(vortices.places)
        self._happen(vortices, time)
        self._level = self.energy(vortices) + self._taken()
        self._keep(vortices, time)

    def record(self, history, vortices, time, look=None) -> None:
        """The state now into a SurfaceHistory."""
        look = look or self._look(vortices, vortices.places, vortices.loop_quanta)
        history.record(time, vortices, look, self.losses, self.pin_energy(vortices))

    def solution_state(self) -> dict:
        return {'losses': dict(self.losses), 'steps': self.steps, 'step': self._step, 'path': list(self.path),
                'doubts': dict(self.doubts), 'level': self._level,
                'pinning': None if self.pinning is None else self.pinning.solution_state()}

    def restore_solution(self, state) -> None:
        self.losses, self.steps, self._step = dict(state['losses']), state['steps'], state['step']
        self.path, self._level, self._ready = list(state['path']), state['level'], None
        self.doubts, self._pace = dict(state['doubts']), None
        self._length = sum(len(own[1]) + 1 for own in self.path)
        if self.pinning is not None:
            self.pinning.restore_solution(state['pinning'])

    def advance(self, vortices, times, history=None) -> None:
        """Move the vortices (in place) from times[0] to times[-1] [s]; a SurfaceHistory gets a record at every time but the
        first."""
        def record(time, vortices, look):
            if history is not None:
                self.record(history, vortices, time, look)
        now, left = float(times[0]), list(map(float, times[1:]))
        while left:
            if self._at_rest(vortices, times[-1] - now):
                look = self._look(vortices, vortices.places, vortices.loop_quanta)
                self._keep(vortices, left[-1])
                for time in left:
                    record(time, vortices, look)
                return
            now = self._segment(vortices, now, float(times[-1]), left, record)
            if history is not None:
                history.doubts = self.doubts
            self._look_at_pace(vortices, now, (float(times[-1]) - float(times[0])) / (len(times) - 1))
            if self.steps > MAX_STEPS:
                raise RuntimeError(f'{self.name}: the vortices needed more than {MAX_STEPS} steps (now at {now:.3g} s'
                                   f'{f" of {self.end:.3g} s" if math.isfinite(self.end) else ""}): '
                                   f'{self._slowest(vortices)}. Or shorten the time')

    def _look_at_pace(self, vortices, now, interval) -> None:
        """Says once per vortex that the run has become slow, which one makes it so and why; interval [s]: of the records."""
        if self._pace is None:
            self._pace = self.steps, now, perf_counter()
        steps, begin, clock = self._pace
        if self.steps - steps < SLOW_STEPS:
            return
        self._pace = self.steps, now, perf_counter()
        if now - begin < interval * (self.steps - steps) / SLOW_PACE and len(vortices):
            self._doubt(f'slow {self._least_room(vortices)[0]}', (
                f'the motion of the vortices is slow: the last {self.steps - steps} steps took {perf_counter() - clock:.0f} s '
                f'and followed them for {now - begin:.3g} s only, up to {now:.6g} s: {self._slowest(vortices)}. Or stop '
                'the run here'))

    def _doubt(self, key, text) -> None:
        if key not in self.doubts:
            self.doubts[key] = text
            if self._warn is not None:
                self._warn(key, text)

    def _least_room(self, vortices) -> tuple:
        """(number of the vortex that crosses the way to the next vortex, edge line or sharp edge soonest, that way [m], what is
        there: the number of the other vortex, 'the edge of the film' or 'a sharp edge', its place)."""
        look = self._look(vortices, vortices.places, vortices.loop_quanta)
        speeds, points = np.abs(self._rates(vortices, look)[0]), vortices.positions
        apart, line = self.flow.distances(vortices.places)
        bend, ends = np.full(len(vortices), np.inf), self.flow.film.dof_points[self.flow.loops.edges[self.flow.loops.creases]]
        if len(ends):
            way = ends[:, 1] - ends[:, 0]
            along = ((points[:, None] - ends[:, 0]) * way).sum(axis=2) / (way ** 2).sum(axis=1)
            bend = np.linalg.norm(points[:, None] - ends[:, 0] - np.clip(along, 0.0, 1.0)[..., None] * way, axis=2).min(axis=1)
            bend[vortices.bend >= 0] = np.inf                               # there already
        ways = np.concatenate([apart, line[:, None], bend[:, None]], axis=1)
        nearest = ways.argmin(axis=1)
        room = ways[np.arange(len(ways)), nearest]
        with np.errstate(divide='ignore', invalid='ignore'):
            index = int(np.argmin(np.where(speeds > 0.0, room / speeds, np.inf)))
        what = [*vortices.numbers.tolist(), 'the edge of the film', 'a sharp edge'][nearest[index]]
        return int(vortices.numbers[index]), float(room[index]), what, points[index]

    def _slowest(self, vortices) -> str:
        """Which vortex asks for the shortest steps, why, and what helps."""
        number, room, what, point = self._least_room(vortices)
        text = f'vortex {number} at {place_of(point)} asks for the shortest steps'
        if not math.isfinite(room):
            return f'{text}. Record fewer times (samples)'
        if isinstance(what, str):
            return (f'{text}, {room:.2g} m from {what}, and the pull on it changes within that distance. '
                    + ('Raise capture_distance, at which it is lost there' if what == 'the edge of the film' else
                       'Once the edge holds it the steps are longer; if it comes to rest beside the edge they stay short'))
        opposite = vortices.quanta_of[number] * vortices.quanta_of[what] < 0
        return (f'{text}, {room:.2g} m from vortex {what}: '
                + ('they are lost once they are capture_distance apart. Raise it' if opposite else
                   'two of one sense that close circle each other quickly and go on doing so. Draw them as one vortex of '
                   'more quanta'))

    def _along_edge(self, vortices, index) -> None:
        """How strongly the mesh alone still pulls a vortex to and fro along the sharp edge that holds it: said where another
        vortex on the same film would have to be closer than its size to pull as strongly (module header)."""
        flow, places = self.flow, vortices.places
        chart = flow.charts[places.chart[index]]
        # over two mesh edges, where there are: within one of them its up and down looks like a smooth change
        own = int(np.flatnonzero(chart.bends == vortices.bend[index])[0])
        ends = flow.loops.edges[chart.bends]
        alike = (np.sort(chart.bend_faces, axis=1) == np.sort(chart.bend_faces[own])).all(axis=1)
        way = [(own, False)]
        for end in (1, 0):
            after = np.flatnonzero(alike & (ends == ends[own, end]).any(axis=1) & (chart.bends != chart.bends[own]))
            if len(after):
                way = [(own, end == 0), (int(after[0]), ends[after[0], 1] == ends[own, end])]
                break
        shares = np.linspace(0.0, 1.0, EDGE_PLACES)
        track = [(1.0 - shares if back else shares)[:, None] ** np.arange(chart.bend_powers.shape[0])
                 @ (chart.bend_w[row] @ chart.bend_powers) for row, back in way]
        energies, points, steps = [], [], np.zeros(len(vortices), dtype=complex)
        for w in np.concatenate([track[0], *(one[1:] for one in track[1:])]):
            steps[index] = w - places.w[index]
            there, crossed = flow.step(places, steps, vortices.face, vortices.bend)
            loops = vortices.loop_quanta + np.rint(crossed @ vortices.quanta).astype(np.int64)
            solution = flow.solve(there, vortices.quanta, CIRCULATION_QUANTUM * vortices.line_quanta, loops)
            energies.append(self._flow_energy(vortices, solution))
            points.append(flow.points(there)[index])
        ways = np.linalg.norm(np.diff(points, axis=0), axis=1)
        pulls, at = np.diff(energies) / ways, np.cumsum(ways) - 0.5 * ways
        wild = float(np.abs(pulls - np.polyval(np.polyfit(at, pulls, 1), at)).max())          # beside a smooth change
        mass = float(solution.roots[index] ** 2)
        rival = CIRCULATION_QUANTUM ** 2 * abs(float(vortices.quanta[index])) * mass / (2.0 * math.pi)
        if wild * self._size <= rival:
            return
        what = f'vortex {vortices.numbers[index]} is held by the sharp edge at {place_of(vortices.positions[index])}, and the '
        better = 'On a round body the axisymmetric film (superfluid_film_axisymmetric) has no such error'
        if self._creases is None:
            text = (f'{what}mesh holds it at its place along that edge too: it does not resolve the narrow dip of the film '
                    f'there, so the energy goes up and down with every element ({ways.sum() / len(way):.2g} m), which '
                    f'pulls the vortex to and fro as strongly as another one {rival / wild:.2g} m away. Weaker pulls do not move '
                    'it along the edge, though they would on a real film. When it got to the edge is not touched by this; where '
                    'it is along the edge later, and with that how the other vortices move from then on, is not to be '
                    'trusted. Elements half as long pull as strongly. '
                    f'With a friction of {SLIDES:g} or more this pull is taken out. {better}')
        else:
            text = (f'{what}mesh still pulls it to and fro along that edge, since it does not resolve the narrow dip of the film '
                    f'there: as strongly as another vortex {rival / wild:.2g} m away, though the up and down of its own energy '
                    'is taken out. Weaker pulls may not move it along the edge, and the other vortices then move wrongly too. '
                    f'When it got to the edge is not touched by this. {better}')
        self._doubt(f'along an edge {vortices.numbers[index]}', text)

    def _at_rest(self, vortices, span) -> bool:
        if not (vortices.held == FREE).any():                      # what makes vortices did so at the last change
            return True
        look = self._look(vortices, vortices.places, vortices.loop_quanta)
        return bool((np.abs(self._rates(vortices, look)[0]) * span < STILL * self._size).all())

    def _keep(self, vortices, time) -> None:
        """Add the places now to the ways drawn; half of them go when there are many."""
        self.path.append((float(time), vortices.numbers - 1, vortices.positions,
                          np.where(vortices.held != FREE, vortices.held, np.where(vortices.bend >= 0, RIM_HELD, FREE))))
        self._length += len(vortices) + 1
        if self._length > PATH_LIMIT:
            del self.path[1:-1:2]
            self._length = sum(len(own[1]) + 1 for own in self.path)

    def _keep_between(self, vortices, read, here, before, at) -> None:
        """Places on the way from `before` to `here` at the time `at`, for steps longer than KEPT elements."""
        _, numbers, places, held = self.path[-1]
        if len(numbers) != len(here):
            return
        far = np.linalg.norm(self.flow.points(here) - places, axis=1) / self.flow.faces.sizes[here.element]
        count = min(math.ceil(float(far.max(initial=0.0)) / KEPT), MOST_BETWEEN)
        for time in np.linspace(before, at, count + 1)[1:-1]:
            self.path.append((float(time), numbers, self.flow.points(read(time)), held))
            self._length += len(numbers) + 1

    def _segment(self, vortices, now, end, left, record) -> float:
        """Follow the vortices until something changes, at most to `end`; the time then."""
        from scipy.integrate import RK45, Radau
        flow, count, begin = self.flow, len(vortices), vortices.places
        surface = self._surface
        counted = surface is not None and surface.mean_free_path is not None                  # ways in slow flow
        limit = surface.critical_velocity * np.abs(vortices.quanta) if counted else None
        still = vortices.held != FREE
        ready, self._ready = self._ready, None
        start = ready[1] if ready is not None and ready[0] is begin else self._look(vortices, begin, vortices.loop_quanta)
        scale = abs(start.solution.energy(self.core)) or 1.0
        known = [np.zeros(2 * count + count * counted + 1), begin, vortices.loop_quanta, start]

        def read(y) -> tuple:
            """(places, loop quanta) of a state; ValueError outside the charts."""
            steps = y[:count] + 1j * y[count:2 * count]
            steps = np.where(still, 0.0, steps)
            if not np.isfinite(steps).all():
                raise ValueError('a stage of this step led nowhere')
            places, crossed = flow.step(begin, steps, vortices.face, np.where(still, -1, vortices.bend))
            if (places.element < 0).any():
                raise ValueError('over an edge line')
            return places, vortices.loop_quanta + np.rint(crossed @ vortices.quanta).astype(np.int64)

        def look_at(y) -> tuple:
            if not np.array_equal(known[0], y):
                places, loops = read(y)
                known[:] = y.copy(), places, loops, self._look(vortices, places, loops)
            return tuple(known[1:])

        def rates(time, y) -> np.ndarray:
            try:
                _, _, look = look_at(y)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return np.full(len(y), np.nan)
            velocity, power, _, passing = self._rates(vortices, look)
            steps = velocity * look.scales
            ways = np.abs(velocity) * (passing < REPIN * limit) if counted else np.zeros(0)
            return np.concatenate([steps.real, steps.imag, ways / self._size, [power / scale]])

        def slopes(time, y) -> np.ndarray:
            """d rates / d y for the implicit rule, over a way in which the flow of the mesh is smooth."""
            here, result = rates(time, y), np.zeros((len(y), len(y)))
            for column in np.flatnonzero(np.tile(~still, 2)):
                step = JACOBIAN_STEP * room[column % count]
                for ahead in (step, -step):                                         # the other way where a chart ends
                    there = y.copy()
                    there[column] += ahead
                    result[:, column] = (rates(time, there) - here) / ahead
                    if np.isfinite(result[:, column]).all():
                        break
            return result

        def changes(y) -> float:
            try:
                places, loops, look = look_at(y)
            except ValueError:
                return 1.0
            return self._change(vortices, places, loops, look, self._size * y[2 * count:-1])

        room = self._room(vortices, begin) * start.scales
        on_bend = vortices.bend >= 0
        loose = self._looseness() if on_bend.any() else 1.0
        near = TOLERANCE * room * np.where(on_bend, loose, 1.0)
        fine = np.concatenate([near, near, np.full(count * counted, 1e-8), [LOSS * loose]])
        speeds = np.abs(self._rates(vortices, start)[0]) * start.scales
        moving = speeds > 0.0
        first = float((FIRST_STEP * room[moving] / speeds[moving]).min()) if moving.any() else end - now
        first = min(first if self._step is None else self._step, end - now)
        if not now + first > now:
            return end
        # atol says all; Radau solves its equations to 10 x 2.2e-16 / rtol of it
        implicit = on_bend.any() and self._creases is None
        rule, more = (Radau, {'jac': slopes, 'rtol': 1e-13}) if implicit else (RK45, {'rtol': 1e-12})
        solver = rule(rates, now, known[0].copy(), end, atol=fine, first_step=first, **more)
        booked, turned, before = self.losses['friction_loss'], self.losses['turnover'], now
        strength = CIRCULATION_QUANTUM * np.abs(vortices.quanta) * (~still & ~on_bend)

        def turnover(time) -> float:
            return turned + (time - now) * float(strength @ (start.mass * np.abs(start.flow) ** 2))

        def put(y, onto) -> None:
            onto.places, onto.loop_quanta = read(y)
            if (vortices.bend >= 0).any():
                onto.bend = np.array([self._bend_edge(onto.places, row, vortices) if bend >= 0 else -1
                                      for row, bend in enumerate(vortices.bend)], dtype=np.int64)
        while True:
            message = solver.step()
            if solver.status == 'failed':
                raise RuntimeError(f'{self.name}: the motion of the vortices could not be followed beyond {before:.6g} s '
                                   f'({message}): two of them circle closely, or one is in a place narrower than the film '
                                   'mesh resolves. Raise capture_distance, refine the mesh there, or shorten the time')
            self.steps += 1
            at, y = solver.t, solver.y
            path = None
            arrival = None
            if self._sites is not None:
                path = solver.dense_output()
                arrival = self._meeting(vortices, lambda time: read(path(time))[0], before, at)
            if arrival is not None:
                at, y = arrival, path(arrival)
            changed = changes(y) > 0.0
            if changed:
                path = path or solver.dense_output()
                at = self._moment(lambda time: changes(path(time)), before, at)
                y = path(at)
            while left and left[0] <= at:
                time = left.pop(0)
                own = y if time == at else (path or solver.dense_output())(time)
                shown = copy(vortices)
                put(own, shown)
                self.losses['friction_loss'] = booked + scale * float(own[-1])
                record(time, shown, look_at(own)[2])
            self._step = solver.h_abs if arrival is None and not changed else None
            stop = changed or arrival is not None or solver.status == 'finished'
            here = read(y)[0]
            self._keep_between(vortices, lambda time: read((path or solver.dense_output())(time))[0], here, before, at)
            settled = None if stop else flow.settle(here)
            if not stop and np.array_equal(settled.chart, here.chart) and not self._drifted(
                    vortices, here, look_at(y)[2], booked + scale * float(y[-1])):
                shown = copy(vortices)
                put(y, shown)
                self._keep(shown, at)
                before = at
                continue
            put(y, vortices)
            self.losses['friction_loss'], self.losses['turnover'] = booked + scale * float(y[-1]), turnover(at)
            if counted:
                vortices.way = vortices.way - self._size * y[2 * count:-1]
            if changed or arrival is not None:
                self._happen(vortices, at)
            vortices.places = flow.settle(vortices.places)
            self._correct(vortices)
            self._keep(vortices, at)
            return at

    # ---- energy (module header) ----
    def _taken(self) -> float:
        """[J] that the energy has lost so far."""
        losses = self.losses
        return (losses['friction_loss'] + losses['capture_loss'] + losses['removal_loss'] - losses['release_work']
                - losses['crease_change'])

    def _steps_back(self, vortices, places, look, missing) -> tuple:
        """vortex_energy.steps_back, complex in the charts."""
        gradient = 1j * CIRCULATION_QUANTUM * vortices.quanta * look.mass * look.flow
        if len(look.rows):
            on, across = look.rows, look.across
            pull = 0.5 * ((look.flow[on] + look.behind) * across.conj()).real
            gradient[on] = CIRCULATION_QUANTUM * vortices.quanta[on] * look.mass[on] * pull * 1j * across
        gradient[vortices.held != FREE] = 0.0
        if self._creases is None or not len(look.rows):
            return steps_back(gradient, missing, self._room(vortices, places))
        # the place along a sharp edge is so much less exact, and so is the energy there: the step is mostly that vortex's
        share = np.where(vortices.bend >= 0, RIPPLED, 1.0)
        steps, size = steps_back(gradient * share, missing, self._room(vortices, places))
        return None if steps is None else steps * share, size

    def _looseness(self) -> float:
        """How many times less exactly than that of a free vortex the place along a sharp edge is followed."""
        return (1.0 if self._creases is None else RIPPLED) / min(1.0, max(self.friction, LOOSEST))

    def _drifted(self, vortices, places, look, friction_loss) -> bool:
        """Whether the energy asks for a step back that is worth a new start here; with a vortex on a bend, where the way is an
        implicit rule, a start costs too much."""
        if len(look.rows):
            return False
        missing = (look.energy + self._pin_energy_at(places, vortices) + self._taken()
                   + friction_loss - self.losses['friction_loss'] - self._level)
        return DRIFT < self._steps_back(vortices, places, look, missing)[1] < LARGEST

    def _correct(self, vortices) -> None:
        """The free vortices back to where the energy is what the losses left of it; not where that takes a step that is not
        tiny, or one over an edge, a bend or the border of a site: it stays in the balance then."""
        if not len(vortices):
            return
        places, loops = vortices.places, vortices.loop_quanta
        look = self._look(vortices, places, loops)
        self._ready = places, look
        energy = look.energy + self.pin_energy(vortices)
        steps, size = self._steps_back(vortices, places, look, energy + self._taken() - self._level)
        if not TOLERANCE < size < LARGEST:
            return
        moved = copy(vortices)
        try:
            moved.places, crossed = self.flow.step(places, steps * look.scales, vortices.face, np.where(
                vortices.held != FREE, -1, vortices.bend))
            if (moved.places.element < 0).any():
                return
            moved.loop_quanta = loops + np.rint(crossed @ vortices.quanta).astype(np.int64)
            after = self._look(moved, moved.places, moved.loop_quanta)
        except ValueError:
            return
        counted = self._surface is not None and self._surface.mean_free_path is not None
        if self._change(moved, moved.places, moved.loop_quanta, after, np.zeros(len(vortices) * counted)) > 0.0 or (
                self._sites is not None and self._entered(moved)):
            return
        book(self.losses, after.energy + self.pin_energy(moved) - energy)
        vortices.places, vortices.loop_quanta = moved.places, moved.loop_quanta
        if len(look.rows):
            vortices.bend = np.array([self._bend_edge(vortices.places, row, vortices) if bend >= 0 else -1
                                      for row, bend in enumerate(vortices.bend)], dtype=np.int64)
        self._ready = vortices.places, after

    def _entered(self, vortices) -> bool:
        """Whether a vortex that no site holds or draws lies within the radius of one."""
        site, away = self._sites.nearest(self._marks(vortices.places))
        return bool(((vortices.inside == FREE) & (away < self._sites.radii[site])).any())

    @staticmethod
    def _moment(function, low, high) -> float:
        """The first time after a sign change of a function (< 0 at low, > 0 at high) at which it is > 0."""
        from scipy.optimize import brentq
        if function(low) > 0.0:
            return low
        found = brentq(function, low, high, xtol=1e-13 * (high - low) + 4e-16 * high, rtol=1e-14)
        step = 1e-12 * (high - low) + 1e-15 * high
        while found < high and not function(found) > 0.0:
            found, step = min(found + step, high), 4.0 * step
        return found

    # ---- changes ----
    def _change(self, vortices, places, loops, look, ways) -> float:
        """> 0 once a vortex is beyond its face, tears loose, is about to be lost, or a pin holds it or lets it go; ways (n,)
        [m]: gone in slow flow in this segment (empty: not counted)."""
        apart, edge = self.flow.distances(places)
        opposite = np.outer(vortices.quanta, vortices.quanta) < 0
        found = [(self.capture - float(edge.min(initial=np.inf))) / self._size,
                 (self.capture - float(apart[opposite].min(initial=np.inf))) / self._size,
                 float(self._beyond(vortices, places).max(initial=-1.0)) - AWAY]
        found = [max(value, -1.0) for value in found]
        if len(look.rows):
            found.append(float(self._loose(vortices, look).max()))
        if self.pinning is not None:
            found += self._pin_changes(vortices, places, look, ways)
        found += [self._due(vortices, places, look, line)[0] for line in self._shedding]
        if self.pairs is not None:
            found.append(self.pairs.find(look.solution, vortices, places)[0])
        return max(found)

    def _beyond(self, vortices, places) -> np.ndarray:
        """(n,) distance beyond the nearest sharp bend of its face, in elements; < 0 before it, -1 far from any."""
        result = np.full(len(places), -1.0)
        for index in np.flatnonzero((vortices.bend < 0) & (vortices.held == FREE)):
            chart = self.flow.charts[places.chart[index]]
            place = self.flow.bend_place(chart, places.w[index], vortices.face[index])
            if place[0] < 0:
                continue
            row = chart.position[places.element[index]]
            sides = chart.chart.w[chart.chart.space.dofs[row, :3]]
            size = abs(places.w[index] - place[2]) / np.abs(sides - np.roll(sides, 1)).max()
            result[index] = min(size, 1.0) if places.shares[index].min() < 0.0 else -min(size, 1.0)
        return result

    def _loose(self, vortices, look) -> np.ndarray:
        """(k,) > 0 where a vortex on a bend is no longer pushed onto it from both sides, relative to those pushes. Without
        the ripple of the mesh and, clearly, with it: beside the bend that is there, and would bring the vortex back at once."""
        on, found = look.rows, []
        for flows in ((look.flow[on], look.behind), look.beside):
            before, after = ((self._drift(flow, vortices.quanta[on]) * look.across.conj()).real for flow in flows)
            found.append(np.maximum(after, -before) / np.maximum(np.abs(after) + np.abs(before), 1e-300) - 1e-12)
        return np.where(vortices.held[on] == FREE, np.minimum(
            found[0], found[1] - (0.0 if self._creases is None else CLEARLY)), -1.0)

    def _happen(self, vortices, time) -> None:
        """What `_change` announced."""
        self._remove(vortices, time)
        self._shed(vortices, time)
        if not len(vortices):
            self._make_pairs(vortices, time)
            return
        for index in np.flatnonzero(self._beyond(vortices, vortices.places) > -AWAY):
            self._arrive(vortices, int(index), time)
        if (vortices.bend >= 0).any():
            look = self._look(vortices, vortices.places, vortices.loop_quanta)
            loose = self._loose(vortices, look) > 0.0
            for index, across, behind in zip(look.rows[loose], look.across[loose], look.beside[1][loose]):
                onward = (self._drift(behind, vortices.quanta[index]) * np.conj(across)).real > 0.0
                self._change_crease(vortices, index, self._bend_edge(vortices.places, index, vortices), -1.0)
                self._leave(vortices, int(index), onward)
                if vortices.held[index] == FREE:
                    vortices.tell(time, 'release', index, held_by=RIM)
        self._pin(vortices, time)
        self._make_pairs(vortices, time)

    def _set_place(self, vortices, index, element, shares, w) -> None:
        places = vortices.places
        elements, own, points = places.element.copy(), places.shares.copy(), places.w.copy()
        elements[index], own[index], points[index] = element, shares, w
        vortices.places = Places(places.chart, points, elements, own)

    def _arrive(self, vortices, index, time) -> None:
        """A vortex on a sharp bend: held there, or on to the other side."""
        flow, places = self.flow, vortices.places
        element, shares, w, _, edge = flow.bend_place(flow.charts[places.chart[index]], places.w[index], vortices.face[index])
        self._set_place(vortices, index, element, shares, w)
        point = vortices.positions[index]
        near = np.linalg.norm(self._corners - point, axis=1).min(initial=np.inf)
        if near < 0.5 * flow.faces.sizes[element]:
            raise RuntimeError(f'{self.name}: vortex {vortices.numbers[index]} came at {time:.6g} s to a corner of the solid '
                               f'where three sharp edges meet, near {place_of(point)}: how the film holds it there is not '
                               'known. Shorten the time to before that, or round the corner in the drawing')
        vortices.bend[index] = edge
        look = self._look(vortices, vortices.places, vortices.loop_quanta)
        if self._rates(vortices, look)[2][index]:
            vortices.tell(time, 'capture', index, held_by=RIM)
            self._change_crease(vortices, index, edge, 1.0)
            if not flow.uniform:
                self._along_edge(vortices, index)
            return
        row = np.flatnonzero(look.rows == index)[0]
        self._leave(vortices, index, (self._drift(look.beside[0][row], vortices.quanta[index]) * np.conj(
            look.across[row])).real >= 0.0)

    def _change_crease(self, vortices, index, edge, sense) -> None:
        """Books what the energy changes by when a sharp edge takes hold of a vortex (sense 1) or lets it go (-1): only
        while held it is without the ripple of the mesh."""
        if self._creases is None:
            return
        self.losses['crease_change'] -= sense * float(vortices.quanta[index]) ** 2 * self._creases.at(
            vortices.places, index, edge)[0]

    def _leave(self, vortices, index, onward) -> None:
        """From a bend onto the face behind it (onward) or its own."""
        if onward:
            places, row = vortices.places, np.array([index])
            beyond, _ = self.flow.beyond_bend(places, row, [self._bend_edge(places, index, vortices)])
            vortices.places = beyond
            vortices.face[index] = self.flow.faces.face_numbers[beyond.element[index]]
        vortices.bend[index] = -1

    def _remove(self, vortices, time) -> None:
        """Opposite vortices that met, and those at an edge line."""
        while len(vortices):
            apart, edge = self.flow.distances(vortices.places)
            if edge.min() <= self.capture * (1.0 + 1e-6):
                index, before = int(np.argmin(edge)), self.energy(vortices)
                chart = self.flow.charts[vortices.places.chart[index]]
                line = int(self.flow.line_of_node[chart.nodes[chart.wall_at]])
                vortices.tell(time, 'edge', index, edge=line + 1)
                vortices.lost.append((float(time), 'edge', (int(vortices.numbers[index]),)))
                vortices.line_quanta[line] -= vortices.quanta[index]
                vortices.drop(np.arange(len(vortices)) != index)
                self.losses['removal_loss'] += before - self.energy(vortices)
                continue
            apart[np.outer(vortices.quanta, vortices.quanta) >= 0] = np.inf
            first, second = (int(own) for own in np.unravel_index(int(np.argmin(apart)), apart.shape))
            if not apart[first, second] <= self.capture * (1.0 + 1e-6):
                return
            before, numbers = self.energy(vortices), tuple(int(vortices.numbers[k]) for k in (first, second))
            x, y, z = vortices.positions[second].tolist()
            vortices.tell(time, 'pair', first, partner=numbers[1], partner_quantum_number=int(vortices.quanta[second]),
                          partner_x=x, partner_y=y, partner_z=z)
            vortices.lost.append((float(time), 'pair', numbers))
            smaller = abs(vortices.quanta[first]) < abs(vortices.quanta[second])
            large, small = (second, first) if smaller else (first, second)
            vortices.quanta[large] += vortices.quanta[small]
            kept = np.ones(len(vortices), dtype=bool)
            kept[small], kept[large] = False, vortices.quanta[large] != 0
            vortices.drop(kept)
            self.losses['removal_loss'] += before - self.energy(vortices)

    def _make_pairs(self, vortices, time) -> None:
        """Pairs, one after another until the flow makes no more."""
        first = vortices.next_number
        while self.pairs is not None:
            look = self._look(vortices, vortices.places, vortices.loop_quanta)
            _, found = self.pairs.find(look.solution, vortices, vortices.places)
            if found is None:
                return
            middle, steps, speed, element = found
            self.pairs.count(vortices, speed, element, time)
            self.pairs.judge(vortices.positions[vortices.numbers >= first], speed, element)
            before, (places, crossed) = self.energy(vortices), self.flow.step(middle, steps)
            for index, quantum in enumerate((1, -1)):
                vortices.add(places.take([index]), quantum, crossed=crossed[:, index])
                vortices.way[-1] = self._ways(1)[0]
            self.losses['release_work'] += self.energy(vortices) - before
            x, y, z = vortices.positions[-1].tolist()
            vortices.tell(time, 'pair_nucleation', len(vortices) - 2, partner=int(vortices.numbers[-1]),
                          partner_quantum_number=-1, partner_x=x, partner_y=y, partner_z=z)

    # ---- edge lines ----
    def _due(self, vortices, places, look, line) -> tuple:
        """(how far an edge line is beyond the release of a vortex, <= 0: it keeps its quanta; the Places of the next one,
        its quantum, what it crossed on the way from the edge)."""
        flow, threshold = self.flow, self.release_velocity
        elements, shares, lines, tangents, _ = flow.edges_beside()
        chosen = np.flatnonzero(lines == line)
        along = look.solution.edge_speeds()[chosen]
        best = int(np.argmax(np.abs(along)))
        speed, sense = abs(float(along[best])), 1 if along[best] > 0.0 else -1
        own, excess = np.flatnonzero(vortices.origin == line), speed
        if len(own):
            points = flow.points(places.take(own))
            rim = np.einsum('en,enc->ec', _middle_functions(shares[chosen]), flow.faces.nodes[elements[chosen]])
            away = np.linalg.norm(points[:, None] - rim, axis=-1).min(axis=1)
            excess -= CIRCULATION_QUANTUM / math.pi * float((np.abs(vortices.quanta[own]) / away).sum())
        excess = excess / threshold - 1.0
        if excess <= 0.0:
            return max(excess, -1.0), None, None, 0
        quantum, least = -sense, RELEASE_MARGIN * max(release_distance(speed), RELEASE_REACH * self.capture)
        element, share = int(elements[chosen[best]]), shares[chosen[best]]
        beside = flow._places(np.array([element]), share[None])
        chart = flow.charts[beside.chart[0]]
        scale = math.exp(chart.read_map(element, share)[2][0])
        distances = least * RELEASE_GROWTH ** np.arange(RELEASE_TRIES)
        w = beside.w[0].real + 1j * distances * scale
        fits = chart.readable(w) & (chart.find(w)[0] >= 0)
        if not (chart.walled and fits[0]):
            raise RuntimeError(f'{self.name}: edge {line + 1} of the film releases a vortex at {speed:.3g} m/s, '
                               f'{least:.3g} m beside it near {place_of(flow.points(beside)[0])}, but the film mesh is too '
                               'coarse or the film too narrow there: refine it, raise release_velocity or leave it empty')
        margins = []
        for place in w[:int(np.argmin(np.append(fits, False)))]:
            after = vortices.copy()
            one = Places(beside.chart, np.array([place]), *chart.find(np.array([place])))
            after.places = places
            after.add(one, quantum, line, flow.step(beside, one.w - beside.w)[1][:, 0])
            quanta = after.quanta.copy()
            quanta[-1] = 0
            still = flow.solve(after.places, quanta, CIRCULATION_QUANTUM * vortices.line_quanta, after.loop_quanta)
            carried = flow.solve(after.places, after.quanta, CIRCULATION_QUANTUM * after.line_quanta, after.loop_quanta)
            # along the edge with the film on the left is d w > 0; the pull is that of its own image and lost quantum
            here, whole = (sense * float((own.rates(self.core) / own.scales)[-1].real) for own in (still, carried))
            margins.append((here - RELEASE_PULL * (here - whole)) / threshold)
            if margins[-1] > 0.0:
                return min(excess, margins[-1]), one, quantum, flow.step(beside, one.w - beside.w)[1][:, 0]
        return min(max(margins), 0.0), None, None, 0

    def _shed(self, vortices, time) -> None:
        """Vortices that edge lines let go now."""
        for line in self._shedding:
            while True:
                look = self._look(vortices, vortices.places, vortices.loop_quanta)
                _, place, quantum, crossed = self._due(vortices, vortices.places, look, line)
                if place is None:
                    break
                before = self.energy(vortices)
                vortices.add(place, quantum, line, crossed)
                vortices.way[-1] = self._ways(1)[0]
                self.losses['release_work'] += self.energy(vortices) - before
                vortices.tell(time, 'nucleation' if self._outer[line] else 'hole_release', len(vortices) - 1, edge=line + 1)

    # ---- pins ----
    def _ways(self, count) -> np.ndarray:
        """(count,) [m] new random ways in slow flow."""
        length = None if self._surface is None else self._surface.mean_free_path
        return np.zeros(count) if length is None else self.pinning.random.exponential(length, count)

    def _loads(self, vortices, look) -> np.ndarray:
        """(n,) speed / critical speed of the vortices on sites, 0 for others."""
        loads, on_site = np.zeros(len(vortices)), vortices.held >= 0
        if on_site.any():
            loads[on_site] = np.abs(look.bare[on_site]) / self._sites.critical_speed(
                vortices.held[on_site], vortices.quanta[on_site], look.mass[on_site])
        return loads

    def _inner(self, vortices, positions) -> tuple:
        """(rows (k,) of the free vortices inside a site, their distances / radius of it (k,))."""
        rows = np.flatnonzero((vortices.inside != FREE) & (vortices.held == FREE))
        site = vortices.inside[rows]
        return rows, np.linalg.norm(positions[rows] - self._sites.places[site], axis=1) / self._sites.radii[site]

    def _pin_changes(self, vortices, places, look, ways) -> list:
        """Entries of `_change` for the pins."""
        found, held, free = [], vortices.held, vortices.held == FREE
        if (held >= 0).any():
            found.append(float(self._loads(vortices, look).max()) - 1.0)
        if self._sites is not None and (free & (vortices.inside != FREE)).any():
            found.append(float(self._inner(vortices, self.flow.points(places))[1].max()) - 1.0 - LEFT_SITE)
            found.append(1.0 if self._caught(vortices, places, look) else -1.0)
        if self._surface is not None:
            slow = self._rates(vortices, look)[3] / (self._surface.critical_velocity * np.abs(vortices.quanta))
            if (held == SURFACE).any():
                found.append(float(slow[held == SURFACE].max()) - 1.0)
            if free.any():
                found.append(float((ways - vortices.way)[free].max()) / self._size if len(ways) else
                             REPIN - float(slow[free].min()))
        return found

    def _caught(self, vortices, places, look) -> list:
        """[(row, site)] of the free vortices that a site catches here (Pinning._capture) and holds against the flow at its
        centre."""
        if not self.pinning.capture:
            return []
        found, flow = [], np.stack([look.bare.real, look.bare.imag], axis=1)
        self.pinning._capture(SimpleNamespace(held=vortices.held.copy(), quanta=vortices.quanta,
                                              positions=self._marks(places, look.scales)),
                              flow, look.mass, np.where(vortices.bend >= 0, SURFACE, vortices.held),
                              lambda kind, row, site: found.append((int(row), int(site))))
        while found:
            there = self._put_on(vortices, places, found)
            loads = self._loads(there, self._look(there, there.places, there.loop_quanta, sites=False))
            torn = [own for own in found if loads[own[0]] > 1.0]
            if not torn:
                break
            found = [own for own in found if own not in torn]
        return found

    def _put_on(self, vortices, places, found) -> MovingVortices:
        """The vortices with those of [(row, site)] at the centres of their sites, held there."""
        there = vortices.copy()
        there.places = places
        for row, site in found:
            place = self.flow.locate(self._sites.places[site][None])
            numbers, w = there.places.chart.copy(), there.places.w.copy()
            element, shares = there.places.element.copy(), there.places.shares.copy()
            numbers[row], w[row], element[row], shares[row] = place.chart[0], place.w[0], place.element[0], place.shares[0]
            there.places = Places(numbers, w, element, shares)
            there.held[row], there.inside[row] = site, site
            there.face[row] = self.flow.faces.face_numbers[element[row]]
        return there

    def _pin(self, vortices, time) -> None:
        """What `_pin_changes` announced."""
        if self.pinning is None or not len(vortices):
            return
        surface, released = self._surface, np.zeros(len(vortices), dtype=bool)
        if self._sites is not None:
            look = self._look(vortices, vortices.places, vortices.loop_quanta)
            for row in np.flatnonzero(self._loads(vortices, look) > 1.0):
                self._tell_pin(vortices, time, 'release', row)
                vortices.held[row], released[row] = FREE, True
            site, away = self._sites.nearest(self._marks(vortices.places))
            radii = self._sites.radii[site] * np.where(vortices.inside == site, 1.0 + LEFT_SITE, 1.0)
            vortices.inside = np.where((away < radii) | (vortices.held == site), site, FREE)
            vortices.inside[vortices.bend >= 0] = FREE
            found = self._caught(vortices, vortices.places, look)
            if found:
                before = self.energy(vortices)
                for row, site in found:                                               # told with the places before
                    vortices.held[row] = site
                    self._tell_pin(vortices, time, 'capture', row)
                there = self._put_on(vortices, vortices.places, found)
                vortices.places, vortices.face, vortices.inside = there.places, there.face, there.inside
                self.losses['capture_loss'] += before - self.energy(vortices)
        if surface is not None:
            look = self._look(vortices, vortices.places, vortices.loop_quanta)
            slow = self._rates(vortices, look)[3] / (surface.critical_velocity * np.abs(vortices.quanta))
            for row in np.flatnonzero((vortices.held == SURFACE) & (slow > 1.0)):
                self._tell_pin(vortices, time, 'release', row)
                vortices.held[row], released[row] = FREE, True
            stops = (vortices.held == FREE) & ~released & (slow < REPIN)
            if surface.mean_free_path is not None:
                stops &= vortices.way < 0.0
            for row in np.flatnonzero(stops):
                vortices.held[row], vortices.way[row] = SURFACE, self._ways(1)[0]
                self._tell_pin(vortices, time, 'capture', row)
        if self._sites is not None and (vortices.inside != FREE).any() and math.isfinite(self.end):
            look = self._look(vortices, vortices.places, vortices.loop_quanta, sites=False)
            self.pinning.refuse_orbits(
                SimpleNamespace(held=vortices.held, positions=self._marks(vortices.places, look.scales),
                                quanta=vortices.quanta, numbers=vortices.numbers),
                np.stack([look.bare.real, look.bare.imag], axis=1), look.mass, self.end - time, MAX_STEPS, self.name)

    def _tell_pin(self, vortices, time, kind, row) -> None:
        site = int(vortices.held[row])
        vortices.tell(time, kind, row, **({'held_by': ROUGH_SURFACE} if site == SURFACE else {
            'held_by': SITE, 'site': site + 1}))

    def _meeting(self, vortices, read, before, end) -> float | None:
        """First time in (before, end] at which a free vortex comes within the radius of a site, or, inside one, within its
        capture radius; None: never. read(time) -> Places."""
        sites, free = self._sites, (vortices.held == FREE) & (vortices.bend < 0)
        rows, own = np.nonzero((free & (vortices.inside == FREE))[:, None] & np.ones(len(sites), dtype=bool))
        reach = sites.radii[own]
        inner, away = self._inner(vortices, vortices.positions)
        inner, away = inner[free[inner]], away[free[inner]]
        if self.pinning.capture and len(inner):
            capture = sites.capture_radii[vortices.inside[inner]]
            inner = inner[(away * sites.radii[vortices.inside[inner]] > capture)
                          & (capture < sites.radii[vortices.inside[inner]])]
            rows, own = np.concatenate([rows, inner]), np.concatenate([own, vortices.inside[inner]])
            reach = np.concatenate([reach, sites.capture_radii[vortices.inside[inner]]])
        if not len(rows):
            return None
        centres = sites.places[own]

        def places(time) -> np.ndarray:
            return self.flow.points(read(time))

        def look(first, last, chosen, start, stop) -> float | None:
            times = np.linspace(first, last, LOOKS)
            points = np.stack([start, *(places(time) for time in times[1:-1]), stop])[:, rows[chosen]]
            step = np.diff(points, axis=0)
            length = np.linalg.norm(step, axis=-1)
            share = np.clip(((centres[chosen] - points[:-1]) * step).sum(axis=-1) / np.maximum(length ** 2, 1e-300), 0.0, 1.0)
            least = np.linalg.norm(points[:-1] + share[..., None] * step - centres[chosen], axis=-1)
            near = least < reach[chosen] + 0.25 * length
            for k in np.flatnonzero(near.any(axis=1)):
                here = np.flatnonzero(near[k])
                if (length[k, here] < STRAIGHT * reach[chosen[here]]).all():
                    found = [cross(chosen[own], times[k], times[k + 1], share[k, own]) for own in here]
                    found = min((own for own in found if own is not None), default=None)
                else:
                    ends = places(times[k]), places(times[k + 1])
                    found = look(times[k], times[k + 1], chosen[here], *ends)
                if found is not None:
                    return found
            return None

        def cross(target, first, last, part) -> float | None:
            """The same on a way that is straight."""
            def gap(time):
                return 1.0 - 1e-9 - float(((places(time)[rows[target]] - centres[target]) ** 2).sum()) / reach[target] ** 2
            for time in (first + part * (last - first), last):
                if gap(time) > 0.0:
                    return self._moment(gap, first, time)
            return None
        return look(before, end, np.arange(len(rows)), places(before), places(end))

    # ---- energies ----
    def pin_energy(self, vortices) -> float:
        return self._pin_energy_at(vortices.places, vortices)

    def _pin_energy_at(self, places, vortices) -> float:
        if self._sites is None or not len(vortices):
            return 0.0
        return float(self.pinning.energies(self._marks(places), vortices.quanta).sum())

    def energy(self, vortices) -> float:
        """[J] of the flow and the sites."""
        flow = self.flow.solve(vortices.places, vortices.quanta, CIRCULATION_QUANTUM * vortices.line_quanta,
                               vortices.loop_quanta)
        return self._flow_energy(vortices, flow) + self.pin_energy(vortices)


class SurfaceHistory:
    """Recorded motion on a 3D film, one entry per time in lists: times [s]; positions (count, 3) [m] and held (count,) of every
    vortex that ever was (NaN and FREE while it is not there; earlier entries grow with new vortices; held: RIM_HELD, SURFACE,
    or the site), numbers how many there are, energies of the flow and pin_energies [J], momenta (3,) [kg m^2/s],
    line_quanta (film on the left), loop_quanta, losses {name: [J]}; path: SurfaceMotion.path; lost, events, quanta_of as in
    MovingVortices, up to the last entry; doubts: as in SurfaceMotion."""
    _OWN = ('times', 'positions', 'held', 'energies', 'pin_energies', 'momenta', 'numbers', 'line_quanta', 'loop_quanta',
            'losses')

    def __init__(self, count):
        self.count, self.path, self.lost, self.events, self.quanta_of = int(count), [], [], [], {}
        self.doubts = {}
        for name in self._OWN:
            setattr(self, name, [])

    def copy(self) -> 'SurfaceHistory':
        other = SurfaceHistory(self.count)
        for name in (*self._OWN, 'path', 'lost', 'events'):
            setattr(other, name, list(getattr(self, name)))
        other.quanta_of, other.doubts = dict(self.quanta_of), dict(self.doubts)
        return other

    def record(self, time, vortices, look, losses, pin_energy) -> None:
        count = vortices.next_number - 1
        if count > self.count:
            more = count - self.count
            self.positions = [np.concatenate([old, np.full((more, 3), np.nan)]) for old in self.positions]
            self.held = [np.concatenate([old, np.full(more, FREE)]) for old in self.held]
            self.count = count
        places, held, own = np.full((count, 3), np.nan), np.full(count, FREE, dtype=np.int64), vortices.numbers - 1
        if len(vortices):
            places[own] = vortices.positions
        held[own] = np.where(vortices.held != FREE, vortices.held, np.where(vortices.bend >= 0, RIM_HELD, FREE))
        self.times.append(float(time))
        self.positions.append(places)
        self.held.append(held)
        self.energies.append(look.energy)
        self.pin_energies.append(float(pin_energy))
        self.momenta.append(look.solution.angular_momentum())
        self.numbers.append(len(vortices))
        self.line_quanta.append(vortices.line_quanta.copy())
        self.loop_quanta.append(np.array(vortices.loop_quanta))
        self.losses.append(dict(losses))
        self.lost, self.events = list(vortices.lost), list(vortices.events)
        self.quanta_of = dict(vortices.quanta_of)

    def booked(self, name) -> np.ndarray:
        """(t,) [J] of `losses`."""
        return np.array([own[name] for own in self.losses])

    def balance(self) -> np.ndarray:
        """(t,) [J] what stays constant."""
        return (np.array(self.energies) + np.array(self.pin_energies) + self.booked('friction_loss')
                + self.booked('capture_loss') + self.booked('removal_loss') - self.booked('release_work')
                - self.booked('crease_change'))

    def mesh_error(self) -> float:
        """What the mesh got wrong / the energies of the run: the steps back to the energy, and what they left in the
        balance."""
        balance, last = self.balance(), self.losses[-1]
        scale = max(abs(self.energies[0]), *(abs(last[name]) for name in ('friction_loss', 'capture_loss', 'removal_loss',
                                                                          'release_work')))
        return mesh_share(last, scale) + (float(np.ptp(balance)) / scale if scale else 0.0)


def _middle_functions(shares) -> np.ndarray:
    from .film_charts import QUADRATIC
    return QUADRATIC.read(shares)[0]
