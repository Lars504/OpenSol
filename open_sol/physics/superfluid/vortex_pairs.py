"""Pairs of opposite vortices that appear inside a planar superfluid film where the flow is faster than a given speed:
where, how far apart and how many (PairNucleation). Host numpy; vortex_motion.py adds them and books their energy."""
# Balance. A pair across an even flow v at the distance s, the counter-clockwise one on the right of the flow (between
# the two it is then slower), has the energy kappa^2 D ln(s / a0) / (2 pi) - kappa D v s: top at s* = kappa / (2 pi
# v), 32 nm at 0.5 m/s, height kappa^2 D (ln(s* / a0) - 1) / (2 pi). Friction drives a wider pair apart and a closer
# one together. So a pair appears, as a vortex at an edge does (vortex_motion.py "Release"), RELEASE_MARGIN x s* wide,
# or RELEASE_GROWTH^k x that, the first width at which the flow at both ends outdoes the pull of the partner, kappa /
# (2 pi s), RELEASE_PULL times; no width found: no pair there. s* does not depend on D = rho_s d: on an uneven film it
# holds with the local flow, and the energy booked comes from two solves with the local D.
#
# Where. At the mesh points of the film, the one with the fastest v = v0 + waves first. What counts is |v| less the
# most that any one vortex adds there, kappa |n| / (2 pi r): the flow of a vortex alone never makes a pair (else it
# would hop through the film, new pair by new pair), and a pair is no reason for the next one (outside of itself it
# adds less than its nearer vortex alone, between its two it takes away). Many vortices together do count. The middle
# keeps PAIR_ROOM widths from every edge and vortex: nearer to an edge a single vortex enters, which is
# release_velocity.
#
# How many. One after another at the same instant until no place is left, so that the flow decides and not the number
# of steps. Pairs of one instant are then at least kappa / (2 pi (v - pair_velocity)) apart. A real film has a rate
# per area instead, which nobody knows: far above pair_velocity over a wide region the number is that of this rule,
# not a law.
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_flow import turned

RELEASE_MARGIN = 1.5           # x the width at the top of the barrier: the narrowest new pair (at an edge: distance)
RELEASE_GROWTH, RELEASE_TRIES = 1.3, 6         # factor from one width tried to the next, and how many (up to 5.6 s*)
RELEASE_PULL = 1.2             # least ratio of the flow to the pull of the partner (at an edge: of the image)
RELEASE_REACH = 2.0            # x the distance at which two vortices (or one and an edge) vanish: least of new ones
PAIR_ROOM = 2.0                # x the width: from the middle of a new pair to the next edge or vortex
MOST_PAIRS = 200               # default of the pairs a run may make
_BATCH = 32                    # places tried together
_NEIGHBOURS = 1.5              # x the distance of mesh points: pairs of one instant this close fill the mesh
_TURN = CIRCULATION_QUANTUM / (2.0 * math.pi)


def pair_width(speed):
    """s* [m] at which a pair across a flow `speed` [m/s] > 0 neither closes nor opens."""
    return _TURN / speed


def _local_points(order) -> np.ndarray:
    corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    return np.array(corners + [[0.5, 0.5], [0.0, 0.5], [0.5, 0.0]] if order == 2 else corners)


class PairNucleation:
    """velocity [m/s] above which pairs appear, most: pairs of one run, beyond which it stops, capture [m]: distance at
    which opposite vortices vanish. doubts {key: text}: warnings for the user."""

    def __init__(self, velocity, most=MOST_PAIRS, capture=0.0, name='superfluid film'):
        self.velocity, self.most, self.capture, self.name = float(velocity), int(most), float(capture), name
        if not (0.0 < self.velocity < math.inf and self.most > 0):
            raise ValueError(f'{name}: pairs of vortices need a pair_velocity and a most_pairs > 0, got {velocity!r} '
                             f'and {most!r}')
        self._edges, self.doubts = None, {}

    def _look_at(self, edges) -> None:
        """The mesh points inside the film of the FilmEdges, once."""
        if self._edges is edges:
            return
        space, widest = edges.space, RELEASE_MARGIN * pair_width(self.velocity)
        inside = np.ones(space.n_dofs, dtype=bool)
        inside[np.concatenate(edges.dofs)] = False
        self.dofs = np.flatnonzero(inside)
        self.points = space.dof_points[self.dofs]
        self.away = edges.nearest(self.points)[0] if len(self.dofs) else np.empty(0)
        places = np.unique(space.element_dofs.ravel(), return_index=True)[1][self.dofs]
        self.elements, local = np.divmod(places, space.element_dofs.shape[1])
        self.reference = _local_points(space.order)[local]
        # distance of the mesh points of an even triangle of that area
        self.apart = np.sqrt(4.0 / math.sqrt(3.0) * space.element_areas[self.elements]) / space.order
        wide = np.zeros(space.n_components, dtype=bool)
        wide[space.component_of_dof[self.dofs[self.away >= PAIR_ROOM * widest]]] = True
        text = (f'no point of the mesh lies {PAIR_ROOM * widest:.3g} m inside its edges, the room of a pair '
                f'{widest:.3g} m wide, as pair_velocity {self.velocity:.3g} m/s makes them')
        if not wide.any():
            raise ValueError(f'{self.name}: {text}. Refine the mesh if the film is wider than twice that, or leave '
                             'pair_velocity empty: into a narrower film vortices come from its edges '
                             '(release_velocity)')
        for part in np.flatnonzero(~wide):
            self.doubts[f'narrow part {part}'] = f'film part {part + 1} gets no pairs of vortices: {text}'
        self._edges = edges

    def waves(self, edges, drive):
        """Velocity of the waves (drive as in VortexMotion.advance) at the places looked at; None without waves."""
        self._look_at(edges)
        return None if drive is None else drive(self.elements, self.reference)

    def find(self, solution, vortices, drive, waves) -> tuple | None:
        """(places (2, 2) [m] of the counter-clockwise and the clockwise vortex, speed there [m/s], distance of the mesh
        points there [m]) of the next pair in a FlowSolution of a VortexArray with waves; None: nowhere."""
        edges = solution.flow.edges
        self._look_at(edges)
        velocity = solution.velocity_at_dofs(self.dofs)
        if waves is not None:
            velocity = velocity + waves
        speed = np.sqrt((velocity ** 2).sum(axis=1))
        fast = np.flatnonzero(speed > self.velocity)
        room, excess = self.away[fast], speed[fast] - self.velocity
        if len(vortices) and len(fast):
            apart = np.linalg.norm(self.points[fast][:, None] - vortices.positions, axis=-1)
            room = np.minimum(room, apart.min(axis=1))
            excess = excess - (_TURN * np.abs(vortices.quanta) / np.maximum(apart, 1e-300)).max(axis=1)
        width = RELEASE_MARGIN * pair_width(speed[fast])
        here = np.flatnonzero((room >= PAIR_ROOM * width) & (excess > 0.0))
        here = here[np.argsort(-excess[here], kind='stable')]
        for start in range(0, len(here), _BATCH):
            own = here[start:start + _BATCH]
            spots, widths = fast[own], width[own][:, None] * RELEASE_GROWTH ** np.arange(RELEASE_TRIES)         # (k, t)
            if widths[0, 0] < RELEASE_REACH * self.capture:
                raise RuntimeError(
                    f'{self.name}: a pair of vortices appears {widths[0, 0]:.3g} m wide (the flow there: '
                    f'{speed[spots[0]]:.3g} m/s), too close to capture_distance ({self.capture:.3g} m), at which it '
                    f'would vanish at once: lower capture_distance to {0.9 * widths[0, 0] / RELEASE_REACH:.2g} m or '
                    'less')
            along = velocity[spots] / speed[spots][:, None]
            offsets = -0.5 * widths[..., None] * turned(along)[:, None]                         # to the right
            middle = self.points[spots][:, None]
            ends = np.stack([middle + offsets, middle - offsets])                                   # (2, k, t, 2)
            good = np.zeros(ends.shape[:3], dtype=bool)
            good[:] = room[own][:, None] >= PAIR_ROOM * widths
            elements, reference = edges.locate(ends[good])
            good[good] = found = elements >= 0
            elements, reference = elements[found], reference[found]
            flow = solution.velocity_at(ends[good], elements, reference)
            if drive is not None:
                flow = flow + drive(elements, reference)
            _, rows, tries = np.nonzero(good)
            good[good] = (flow * along[rows]).sum(axis=1) > RELEASE_PULL * _TURN / widths[rows, tries]
            both = good.all(axis=0)
            rows = np.flatnonzero(both.any(axis=1))
            if len(rows):
                row = rows[0]
                spot, column = spots[row], both[row].argmax()
                return ends[:, row, column], float(speed[spot]), float(self.apart[spot])
        return None

    def count(self, vortices, speed, place, time) -> None:
        """RuntimeError where one more pair is more than `most`."""
        made = sum(event['kind'] == 'pair_nucleation' for event in vortices.events)
        if made >= self.most:
            raise RuntimeError(
                f'{self.name}: {made} pairs of vortices have appeared up to {time:.3g} s, as many as most_pairs '
                f'allows, and the flow at ({place[0]:.6g}, {place[1]:.6g}) m is still {speed:.3g} m/s, pair_velocity '
                f'is {self.velocity:.3g} m/s. Weaken the drive or the current, shorten the time or raise '
                'pair_velocity; raise most_pairs where so many are meant (every vortex makes the steps slower)')

    def judge(self, middle, earlier, speed, apart, order) -> None:
        """A doubt where the mesh and not the flow sets how close pairs of one instant are; earlier (k, 2) [m]: the
        vortices that appeared at this instant before the pair around `middle`."""
        excess = speed - self.velocity
        if len(earlier) and np.linalg.norm(earlier - middle, axis=1).min() < _NEIGHBOURS * apart:
            self.doubts.setdefault('pairs on mesh', (
                f'pairs of vortices appear on neighbouring mesh points near ({middle[0]:.6g}, {middle[1]:.6g}) m: the '
                f'flow is so far above pair_velocity ({excess:.2g} m/s) that the mesh limits their number. Use '
                f'elements of {0.5 * order * pair_width(excess):.2g} m there, a weaker drive or a higher '
                'pair_velocity'))
