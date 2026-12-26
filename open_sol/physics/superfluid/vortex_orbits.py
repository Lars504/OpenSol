"""Vortices that circle in a trap on a film at rest: OrbitLog finds their turns, since when they are held, how fast they
circle and how the orbit shrinks; StillFlow is the velocity of a single one as a smooth function of its place. Host
numpy."""
# Trap. Where the energy W of a vortex has a minimum the vortex circles against its own sense, around a maximum with it
# (vortex_traps.py "Motion law"). So a vortex is held from the start of the first turn of its velocity, by 2 pi against
# its sense, on; turns around a hole of the film or around another vortex do not count. The angle is summed from its
# lowest value on: ways and turns in the other sense before do not delay it.
#
# Smooth flow. On a film at rest the velocity of a single vortex depends on its place alone, x' = -z x grad W /
# (kappa n D) (vortex_flow.py), but a solve gives it with a scatter of about 1 %, new at every place: the logarithm
# passes the quadrature points. The steps of vortex_motion resolve this scatter, 80 and more to a turn, 6 solves each.
# After half a turn W and its slope from SAMPLES solves within the ellipse of the turn give a polynomial of W (least
# squares, the degree with the least generalised cross-validation, not above STIFFEST), and D another one: the scatter
# averages out (0.4 % left where single solves miss a mesh twice as fine by 1.2 %), and as the velocity comes from a
# potential W, turns without friction close. With friction the turns shrink within the ellipse. Outside it, and for
# several vortices, waves, pins or edges that release vortices, every place is solved.
import math
from dataclasses import dataclass

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_flow import turned

SAMPLES, MASS_SAMPLES = 150, 600               # flow solves behind a StillFlow, reads of D
DEGREES = 4, 6, 8, 10, 12
VALUE_WEIGHT = 30.0                            # of W against its slope: their scatters are as 1 : 30
MARGIN, SLIMMEST = 1.15, 0.3                   # the ellipse x the turn, least ratio of its axes
SCATTER = 0.05                                 # rms misfit of the slope / largest slope: above, no StillFlow
SHRUNK = 0.3                                   # x the ellipse: a turn this small gets an ellipse of its own ..
LEAST_ELEMENTS = 2.0                           # .. but none smaller than this x the element size
STIFFEST = 2.0, 2.5                            # largest degree: first + second x smallest axis / element size (a higher
#                                                one follows the scatter: 5 % in the frequency of small orbits, not 0.5)
TRY_AGAIN = 0.5                                # x the turn that found no StillFlow
UNRESOLVED = 1.0                               # [rad] turn of the velocity in one step: the orbit is as small as the
#                                                tolerance of the steps, the vortex rests in the trap
SETTLING_TURNS, ALIKE = 4, 0.03                # turns behind a settling time: one pair of small ones misses it by 4 %
STEADY = 1e-3                                  # shrinking of the orbit per turn that is told as settling
PAUSE = 2.0                                    # x the last turn: a longer time without a turn ends the hold
MOST_SAMPLES = 4000                            # of a vortex_motion feature
TURN_SAMPLES = 8, 12                           # recorded times per turn: fewest that draw it, and what a note asks for


@dataclass(eq=False)
class Hold:
    """One stay of a vortex (number, 1-based) in a trap: turns [(start, end [s], radius [m]: rms distance from
    its middle)], centre (2,) [m] of the last one; end [s] of the stay, ended False: it was still there when the run
    ended."""
    number: int
    turns: list
    centre: np.ndarray
    end: float
    ended: bool = True

    @property
    def start(self) -> float:
        return self.turns[0][0]

    @property
    def period(self) -> float:
        """[s] of the last turn."""
        return self.turns[-1][1] - self.turns[-1][0]

    @property
    def quickest(self) -> float:
        """[s] shortest turn."""
        return min(end - start for start, end, _ in self.turns)

    @property
    def settling_time(self) -> float | None:
        """[s] in which the radius falls to 1 / e, from the last SETTLING_TURNS as quick as the last one within
        ALIKE, two at least; None: it does not fall."""
        if len(self.turns) < 2:
            return None
        last = self.turns[-SETTLING_TURNS:]
        first = next((turn for turn in last[:-2] if abs((turn[1] - turn[0]) / self.period - 1.0) < ALIKE), last[-2])
        (*_, before, wide), (*_, after, narrow) = first, last[-1]
        rate = math.log(wide / narrow) / (after - before) if narrow > 0.0 and wide > 0.0 else 0.0
        return float(1.0 / rate) if rate * self.period > STEADY else None

    def along(self, times) -> tuple:
        """(turns per second, radius [m]) (t,) at times (t,) [s], 0 outside the stay."""
        times, starts = np.asarray(times), np.array([start for start, _, _ in self.turns])
        own = np.maximum(np.searchsorted(starts, times, side='right') - 1, 0)
        there = (times >= self.start) & (times <= self.end)
        rates, radii = np.array([(1.0 / (end - start), radius) for start, end, radius in self.turns])[own].T
        return np.where(there, rates, 0.0), np.where(there, radii, 0.0)


class _Turn:
    """The turn a vortex is on: angle [rad] so far, start [s], sums over time [s] of its place and square distance
    from its first place, box, places."""

    def __init__(self, angle, start, place):
        self.angle, self.start, self.time = angle, start, 0.0
        self.sum, self.square = np.zeros(2), 0.0
        self.low, self.high, self.places = place.copy(), place.copy(), [place]

    def add(self, span, before, after) -> None:
        """A step of `span` [s] between two places."""
        ways = before - self.places[0], after - self.places[0]
        self.time += span
        self.sum += 0.5 * span * (ways[0] + ways[1])
        self.square += 0.5 * span * float(ways[0] @ ways[0] + ways[1] @ ways[1])
        np.minimum(self.low, after, out=self.low)
        np.maximum(self.high, after, out=self.high)

    @property
    def centre(self) -> np.ndarray:
        return self.places[0] + self.sum / self.time

    @property
    def radius(self) -> float:
        """Rms distance [m] from the centre: other than the extent, coarse steps do not cut it."""
        mean = self.sum / self.time
        return math.sqrt(max(self.square / self.time - float(mean @ mean), 0.0))


class OrbitLog:
    """Reads the accepted steps of vortices over a film at rest (`step`); `still`: the StillFlow of a single vortex, set
    by the caller. holds: [Hold] in the order of their starts; turned {number: [rad]} by which the velocity of a vortex
    has turned in all, against its sense > 0 (without the steps of one at rest in a trap)."""

    def __init__(self, edges, sizes):
        self.edges, self._sizes = edges, sizes                 # FilmEdges, longest edge [m] of every film element
        self.holds, self.still, self.failed = [], None, math.inf
        self._turns, self._open, self._resting, self.turned = {}, {}, set(), {}
        self._holes = [edges.space.dof_points[edges.dofs[loop]] for loop in edges.holes]
        self._holes = [(points.min(axis=0), points.max(axis=0)) for points in self._holes]

    def step(self, vortices, start, end, before, first, last) -> np.ndarray | None:
        """A step from the positions before to those of vortices, with the velocities first and last at its ends (n, 2).
        A single vortex that closed a turn in a trap: the places of the turn (k, 2) [m]; before there is a `still` the
        first half and its image count as one."""
        closed = None
        signs, crossed = -np.sign(vortices.quanta), first[:, 0] * last[:, 1] - first[:, 1] * last[:, 0]
        angles = signs * np.arctan2(crossed, (first * last).sum(axis=1))
        for index, number in enumerate(vortices.numbers.tolist()):
            place, angle = vortices.positions[index], float(angles[index])
            self.turned[number] = self.turned.get(number, 0.0) + (angle if abs(angle) <= UNRESOLVED else 0.0)
            if number in self._resting:
                hold = self._open[number]
                if np.linalg.norm(place - hold.centre) <= PAUSE * max(radius for _, _, radius in hold.turns):
                    continue
                hold.end = start                               # pushed out by the others
                self._resting.discard(number)
                del self._open[number], self._turns[number]
            turn = self._turns.get(number)
            if turn is None:
                turn = self._turns[number] = _Turn(0.0, start, before[index])
            if abs(angle) > UNRESOLVED and number in self._open:
                self._resting.add(number)
                continue
            turn.angle += angle
            if turn.angle <= 0.0:
                self._turns[number] = _Turn(0.0, end, place)
                continue
            turn.add(end - start, before[index], place)
            if len(vortices) == 1:
                turn.places.append(place)
                if self.still is None and turn.angle >= math.pi > turn.angle - angle:
                    half = np.array(turn.places)               # the tangents at its ends are parallel: a diameter
                    closed = np.concatenate([half, half[0] + half[-1] - half])
            if turn.angle >= 2.0 * math.pi:
                over = min((turn.angle - 2.0 * math.pi) / angle, 1.0)                           # share of this step
                moment = end - over * (end - start)
                self._turns[number] = _Turn(turn.angle - 2.0 * math.pi, moment, place)
                if self._around_nothing(turn, vortices.positions, index):
                    self._book(number, turn, moment)
                    closed = np.array(turn.places)
        return closed if len(vortices) == 1 else None

    def _around_nothing(self, turn, positions, index) -> bool:
        """No hole of the film and no other vortex lies within the box of a turn."""
        low, high = turn.low, turn.high
        if any((inner >= low).all() and (outer <= high).all() for inner, outer in self._holes):
            return False
        inside = ((positions >= low) & (positions <= high)).all(axis=1)
        inside[index] = False
        return not inside.any()

    def _book(self, number, turn, moment) -> None:
        own, hold = (turn.start, moment, turn.radius), self._open.get(number)
        if hold is None or turn.start - hold.end > PAUSE * hold.period:
            hold = self._open[number] = Hold(number, [], turn.centre, moment)
            self.holds.append(hold)
        hold.turns.append(own)
        hold.end, hold.centre = moment, turn.centre

    def finish(self, vortices, time) -> list:
        """[Hold] at the end of the run."""
        for number, hold in self._open.items():
            hold.ended = not (number in vortices.numbers
                              and (number in self._resting or time - hold.end <= PAUSE * hold.period))
            if not hold.ended:
                hold.end = float(time)
        return self.holds

    # ---- a single vortex ----
    def smooth(self, vortices, flow, core_radius, reach, places) -> None:
        """Set `still` after a turn through places (k, 2), where that is worth it. reach [m]: edges this near end a
        way."""
        size = 0.5 * float(np.ptp(places, axis=0).max())
        if self.still is None:
            wanted = size < TRY_AGAIN * self.failed
        else:
            wanted = (self.still.share(places) < SHRUNK
                      and self.still.smallest > 2.0 * LEAST_ELEMENTS * self._element(places))
        if not wanted:
            return
        found = StillFlow.around(vortices, flow, core_radius, reach, places, self._element(places))
        if found is not None:
            self.still = found
        elif self.still is None:
            self.failed = size

    def _element(self, places) -> float:
        return float(self._sizes[self.edges.locate(places[-1:])[0][0]])


def spread_points(count) -> np.ndarray:
    """(count, 2) even over the unit disk."""
    number = np.arange(count) + 0.5
    radius, angle = np.sqrt(number / count), math.pi * (3.0 - math.sqrt(5.0)) * number
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def _tables(points, degree) -> tuple:
    """(values, d / du, d / dv) (n, k) of the products of Chebyshev polynomials up to a degree at points (n, 2); their
    two orders (k,)."""
    from numpy.polynomial import chebyshev
    first, second = (np.array(own) for own in zip(*((i, j) for i in range(degree + 1) for j in range(degree + 1 - i))))
    slopes = np.zeros((degree + 1, degree + 1))                 # T_k' in the T_j
    for order in range(1, degree + 1):
        slopes[:order, order] = chebyshev.chebder(np.eye(degree + 1)[order])[:order]
    (u, v), (du, dv) = zip(*((own, own @ slopes) for own in (chebyshev.chebvander(points[:, axis], degree)
                                                             for axis in (0, 1))))
    return u[:, first] * v[:, second], du[:, first] * v[:, second], u[:, first] * dv[:, second], first, second


def powers(coefficients, first, second, degree) -> np.ndarray:
    """(degree + 1, degree + 1) coefficients of u^i v^j."""
    from numpy.polynomial import chebyshev
    table, change = np.zeros((degree + 1, degree + 1)), np.zeros((degree + 1, degree + 1))
    table[first, second] = coefficients
    for order in range(degree + 1):
        own = chebyshev.cheb2poly(np.eye(degree + 1)[order])
        change[:len(own), order] = own
    return change @ table @ change.T


def smooth_energy(spots, energies, slopes, degrees) -> tuple:
    """(coefficients (Joule) of a polynomial of the energy at spots (n, 2) of the unit disk, their orders first, second,
    degree, rms misfit of the slopes / the largest one, relative covariance (k, k) of the coefficients). energies (n,)
    [J], slopes (n, 2) [J] by the coordinates of the disk; of degrees the one with the least generalised
    cross-validation. None: no slope at all."""
    scale, best = float(np.linalg.norm(slopes, axis=1).max()), None
    if scale == 0.0:
        return None
    wanted = np.concatenate([VALUE_WEIGHT * (energies - energies.mean()), slopes[:, 0], slopes[:, 1]]) / scale
    for degree in degrees:
        values, along, across, first, second = _tables(spots, degree)
        matrix = np.concatenate([VALUE_WEIGHT * values, along, across])
        found = np.linalg.lstsq(matrix, wanted, rcond=None)[0]
        misfit = matrix @ found - wanted
        score = float(misfit @ misfit) / (1.0 - len(first) / len(wanted)) ** 2
        if best is None or score < best[0]:
            best = score, degree, found, misfit, matrix, first, second
    _, degree, found, misfit, matrix, first, second = best
    spread = float(misfit @ misfit) / (len(wanted) - len(found)) * np.linalg.inv(matrix.T @ matrix)
    return (scale * found, first, second, degree,
            math.sqrt(float((misfit[len(spots):] ** 2).sum()) / len(spots)), scale ** 2 * spread)


@dataclass(frozen=True, eq=False)
class StillFlow:
    """Module header "Smooth flow", within |frame (x - centre)| <= 1. energy (Joule) and mass (kg/m^2): coefficients of
    powers of the two scaled coordinates; quanta of the vortex; room [m]: least distance to an edge; smallest [m] axis
    of the ellipse; scatter: rms of (slope from a solve - this one) / largest slope."""
    centre: np.ndarray
    frame: np.ndarray
    energy: np.ndarray
    mass: np.ndarray
    quanta: int
    room: float
    smallest: float
    scatter: float

    @classmethod
    def around(cls, vortices, flow, core_radius, reach, places, element) -> 'StillFlow | None':
        """For the single vortex of a VortexArray around its turn through places (k, 2) [m]; None where W is no smooth
        function there, or an edge is near. element [m]: size of the mesh."""
        middle = places.mean(axis=0)
        axes = np.linalg.eigh((places - middle).T @ (places - middle))[1].T
        ways = (places - middle) @ axes.T
        low, high = ways.min(axis=0), ways.max(axis=0)
        centre, half = middle + 0.5 * (low + high) @ axes, np.maximum(0.5 * (high - low), 1e-300)
        half = half * MARGIN * np.linalg.norm((ways - 0.5 * (low + high)) / half, axis=1).max()
        half = np.maximum(np.maximum(half, SLIMMEST * half.max()), LEAST_ELEMENTS * element)
        frame = axes / half[:, None]
        angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
        rim = centre + (np.stack([np.cos(angles), np.sin(angles)], axis=1) * half) @ axes
        room = float(flow.edges.nearest(rim)[0].min())
        spots, dense = spread_points(SAMPLES), spread_points(MASS_SAMPLES)
        elements, reference = flow.edges.locate(centre + (dense * half) @ axes)
        if room <= 2.0 * reach or (elements < 0).any() or (flow.edges.locate(rim)[0] < 0).any():
            return None
        masses = flow.at_points(elements, reference)[0]
        energies, slopes, quanta = np.empty(SAMPLES), np.empty((SAMPLES, 2)), int(vortices.quanta[0])
        for index, place in enumerate(centre + (spots * half) @ axes):
            solution = vortices.solve(flow, place[None])
            if solution is None:
                return None
            mass = flow.at_points(solution.elements, solution.reference)[0][0]
            energies[index] = solution.energy(core_radius)
            slopes[index] = CIRCULATION_QUANTUM * quanta * mass * turned(solution.vortex_velocities(core_radius)[0])
        slopes = slopes @ axes.T * half                        # by the scaled coordinates
        highest = STIFFEST[0] + STIFFEST[1] * half.min() / element
        fitted = smooth_energy(spots, energies, slopes, [own for own in DEGREES if own <= highest])
        if fitted is None or fitted[4] > SCATTER:
            return None
        found, first, second, degree, scatter, _ = fitted
        values = _tables(dense, degree)[0]
        thick = np.linalg.lstsq(values, masses, rcond=None)[0]
        return cls(centre, frame, powers(found, first, second, degree), powers(thick, first, second, degree),
                   quanta, room, float(half.min()), scatter)

    def share(self, places) -> float:
        """Largest |frame (x - centre)| of places (k, 2)."""
        return float(np.linalg.norm((places - self.centre) @ self.frame.T, axis=1).max())

    def read(self, positions) -> tuple | None:
        """(velocity (1, 2) [m/s], D (1,)) of the vortex at positions (1, 2); None outside the ellipse."""
        u, v = (self.frame @ (positions[0] - self.centre)).tolist()
        if u * u + v * v > 1.0:
            return None
        order = np.arange(len(self.energy))
        first, second = u ** order, v ** order
        along = float((order[1:] * first[:-1]) @ self.energy[1:] @ second)
        across = float(first @ self.energy[:, 1:] @ (order[1:] * second[:-1]))
        mass = float(first @ self.mass @ second)
        slope = (along * self.frame[0] + across * self.frame[1]) / (CIRCULATION_QUANTUM * self.quanta * mass)
        return np.array([[slope[1], -slope[0]]]), np.array([mass])


def held_rows(history, traps=None) -> list:
    """Dicts of the stays in traps of a VortexHistory: one per Hold; with the vortex_traps.VortexTraps of the film also
    'trap', the number in its table (point traps: the one around whose bottom the last turn lies, None: not listed), and
    one per vortex that ends within a ring trap, from the first record on after which it stays there."""
    rows, listed = [], []
    if traps is not None:
        listed = [(sense, number, trap) for sense, found in traps.analyses().items()
                  for number, trap in enumerate(found.traps, 1)]

    def of_vortex(number, ring):
        sign = np.sign(history.quanta_of[number])
        return [(own, trap) for sense, own, trap in listed if sense in (0, sign) and (trap.valley is not None) == ring]
    for hold in history.holds:
        rows.append({'vortex': hold.number, 'start': float(hold.start), 'end': float(hold.end),
                     'at_the_end': not hold.ended, 'shape': 'point', 'x': float(hold.centre[0]),
                     'y': float(hold.centre[1]), 'turns': len(hold.turns), 'orbit_frequency': 1.0 / float(hold.period),
                     'first_radius': hold.turns[0][2], 'last_radius': hold.turns[-1][2],
                     'settling_time': hold.settling_time})
        if traps is not None:
            near = [(float(np.linalg.norm(trap.place - hold.centre)), own, trap.distance)
                    for own, trap in of_vortex(hold.number, False)]
            near = [entry for entry in near if entry[0] < entry[2]]
            rows[-1]['trap'] = min(near)[1] if near else None
    circling = {row['vortex'] for row in rows if row['at_the_end']}
    places = np.array(history.positions)                                                        # (t, n, 2)
    for number in range(1, history.count + 1):
        path = places[:, number - 1]
        if number in circling or not np.isfinite(path[-1]).all():
            continue
        for own, trap in of_vortex(number, True):
            line = np.array([trap.valley.place(index) for index in range(len(trap.valley.radius))])
            outside = np.array([not np.linalg.norm(line - place, axis=1).min() < trap.width for place in path])
            if not outside[-1]:
                start = history.times[int(np.flatnonzero(outside).max(initial=-1)) + 1]
                rows.append({'vortex': number, 'start': start, 'end': history.times[-1], 'at_the_end': True,
                             'shape': 'ring', 'x': float(path[-1, 0]), 'y': float(path[-1, 1]), 'turns': 0,
                             'orbit_frequency': None, 'first_radius': None, 'last_radius': None, 'settling_time': None,
                             'trap': own})
                break
    return rows


def orbit_notes(history, rows, duration, samples) -> list:
    """Texts on `held_rows`: where and how long vortices were held, how one was followed, and recorded times too far
    apart to show the turns."""
    notes, fastest = [], min((hold.quickest for hold in history.holds), default=math.inf)
    for row in rows:
        name = f" (number {row['trap']} of the trap_table)" if row.get('trap') is not None else ''
        until = 'to the end' if row['at_the_end'] else f"until {row['end']:.4g} s"
        text = (f"vortex {row['vortex']} is held in a {row['shape']} trap{name} from {row['start']:.3g} s {until}, "
                f"{'at last' if row['shape'] == 'ring' else 'around'} ({row['x']:.5g}, {row['y']:.5g}) m")
        if row['turns']:
            settling = '' if row['settling_time'] is None else f", settling in {row['settling_time']:.3g} s"
            text += (f": {row['orbit_frequency']:.4g} turns per second, radius of the first turn "
                     f"{row['first_radius']:.3g} m, of the last one resolved {row['last_radius']:.3g} m{settling}")
        notes.append(text)
    if history.smooth is not None:
        notes.append(f'vortex {history.holds[-1].number if history.holds else 1} was followed through its turns on a '
                     'smooth fit of its energy: single solves of the flow scatter by '
                     f'{100.0 * history.smooth.scatter:.2g} % of its largest speed around it, less on a finer mesh')
    if duration / samples > fastest / TURN_SAMPLES[0]:
        wanted = math.ceil(TURN_SAMPLES[1] * duration / fastest)
        short = f'{TURN_SAMPLES[1] ** 2} samples over a duration of {TURN_SAMPLES[1] * fastest:.2g} s'
        notes.append(f'the {samples} recorded times are {duration / samples:.3g} s apart, a turn in the trap takes '
                     f'{fastest:.3g} s: the drawn path skips turns (every one was followed). To see them take '
                     + (f'samples = {wanted}, or {short}' if wanted <= MOST_SAMPLES else short))
    return notes
