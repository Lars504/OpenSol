"""Pairs of opposite vortices that appear inside a film on the faces of a 3D solid where the flow is faster than a given speed
(SurfacePairs). Host numpy, scipy inside functions; vortex_motion_surface.py adds them and books their energy."""
# The rule of vortex_pairs.py (its header says why), with these differences. Places looked at are the middles of the film
# elements, where the nodal stream function gives the speed for the price of a product; the flow at the two places of a new pair
# is that of the charts, read by vortices of 0 quanta. Within MESH_ROOM element sizes of a vortex the nodes do not tell the
# speed: no pair there. A pair lies on one smooth face: sharp edges of the solid keep it away like the ends of the film.
import math

import numpy as np

from .film_charts import QUADRATIC
from .laws import CIRCULATION_QUANTUM
from .surface_loops import place_of
from .vortex_flow_charts import Places
from .vortex_pairs import (_TURN, MOST_PAIRS, PAIR_ROOM, RELEASE_GROWTH, RELEASE_MARGIN, RELEASE_PULL, RELEASE_REACH,
                           RELEASE_TRIES, pair_width)

MESH_ROOM = 2.0                # sizes of the element: from the middle of a new pair to the next vortex
MOST_TRIED = 8                 # places at which a fit is looked for at one instant, the fastest first
_NEIGHBOURS = 1.5              # x MESH_ROOM sizes: pairs of one instant this close fill the mesh
_ALONG = 9                     # places along a mesh edge from which distances are measured


class SurfacePairs:
    """velocity [m/s] above which pairs appear on a ChartFlow, most of them in a run, capture [m]: distance at which opposite
    vortices vanish. doubts {key: text}: warnings for the user."""

    def __init__(self, flow, velocity, most=MOST_PAIRS, capture=0.0):
        from scipy.spatial import cKDTree
        self.flow, self.velocity, self.most, self.capture = flow, float(velocity), int(most), float(capture)
        self.name, self.doubts, faces, loops = flow.name, {}, flow.faces, flow.loops
        if not (0.0 < self.velocity < math.inf and self.most > 0):
            raise ValueError(f'{self.name}: pairs of vortices need a pair_velocity and a most_pairs > 0, got {velocity!r} and '
                             f'{most!r}')
        self._middle = np.full((1, 3), 1.0 / 3.0)
        values, by = (own[0] for own in QUADRATIC.read(self._middle))
        self.points = np.einsum('n,mnc->mc', values, faces.nodes)
        tangents = np.einsum('na,mnc->mac', by, faces.nodes)
        metric = np.linalg.inv(np.einsum('mac,mbc->mab', tangents, tangents))
        self._slopes = np.einsum('ia,mab,mbc->mci', flow.space.shape.read(self._middle)[1][0], metric, tangents)
        self._mass = flow.mass_field[flow.film.element_dofs] @ values
        self.away, ends = np.full(len(self.points), np.inf), loops.rims | loops.creases
        if ends.any():
            element, local = loops.edge_elements[ends, 0], loops._local[ends, 0]
            shares = np.concatenate([faces.edge_shares(int(own), np.linspace(0.0, 1.0, _ALONG)) for own in range(3)])
            shares = shares.reshape(3, _ALONG, 3)
            along = np.concatenate([np.einsum('qn,enc->eqc', QUADRATIC.read(shares[own])[0], faces.nodes[element[local == own]])
                                    .reshape(-1, 3) for own in range(3)])
            self.away = cKDTree(along).query(self.points)[0]
        widest = RELEASE_MARGIN * pair_width(self.velocity)
        wide = np.zeros(int(loops.part_of_element.max()) + 1, dtype=bool)
        wide[loops.part_of_element[self.away >= PAIR_ROOM * widest]] = True
        text = (f'no element of the film mesh lies {PAIR_ROOM * widest:.3g} m from its ends and the sharp edges of '
                f'the solid, the '
                f'room of a pair {widest:.3g} m wide, as pair_velocity {self.velocity:.3g} m/s makes them')
        if not wide.any():
            raise ValueError(f'{self.name}: {text}. Refine the mesh if the faces are wider than twice that, or leave '
                             'pair_velocity empty')
        for part in np.flatnonzero(~wide):
            self.doubts[f'narrow part {part}'] = f'film part {part + 1} gets no pairs of vortices: {text}'

    def find(self, solution, vortices, places) -> tuple:
        """(how far the film is beyond a new pair, relative, <= 0: none; None or (Places of the pair at its middle, twice,
        steps (2,) d w from there to the counter-clockwise and the clockwise vortex, speed there [m/s], element))."""
        flow, nodal = self.flow, solution._stream()[self.flow.space.dofs]
        for flux, (rows, values) in zip(solution.fluxes, flow.strips):
            nodal[rows] += flux * values
        speed = np.linalg.norm(np.einsum('mci,mi->mc', self._slopes, nodal), axis=1) / self._mass
        room, excess, free = self.away, speed - self.velocity, np.ones(len(speed), dtype=bool)
        width = RELEASE_MARGIN * _TURN / np.maximum(speed, 1e-300)
        if len(vortices):
            apart = np.linalg.norm(self.points[:, None] - flow.points(places), axis=-1)
            nearest = apart.min(axis=1)
            room, free = np.minimum(room, nearest), nearest >= MESH_ROOM * flow.faces.sizes
            excess = excess - (_TURN * np.abs(vortices.quanta) / np.maximum(apart, 1e-300)).max(axis=1)
        excess = np.where(free & (room >= PAIR_ROOM * width), excess, -self.velocity) / self.velocity
        order = np.argsort(-excess, kind='stable')[:MOST_TRIED]
        order = order[excess[order] > 0.0]
        if not len(order):
            return float(excess.max()), None
        if width[order[0]] < RELEASE_REACH * self.capture:
            raise RuntimeError(
                f'{self.name}: a pair of vortices appears {width[order[0]]:.3g} m wide (the flow there: '
                f'{speed[order[0]]:.3g} m/s), too close to capture_distance ({self.capture:.3g} m), at which it would vanish at '
                f'once: lower capture_distance to {0.9 * width[order[0]] / RELEASE_REACH:.2g} m or less')
        best = -1.0
        for element in order:
            margin, steps, middle = self._fit(solution, vortices, places, int(element), float(width[element]), room[element])
            if margin > 0.0:
                return min(margin, float(excess[element])), (middle, steps, float(speed[element]), int(element))
            best = max(best, margin)
        return min(best, 0.0), None

    def _with_ghosts(self, solution, vortices, places, middle, w) -> np.ndarray:
        """Complex velocities [m/s] of the flow at places w (k,) in the chart of `middle`; NaN outside it."""
        chart, result = self.flow.charts[middle.chart[0]], np.full(len(w), np.nan + 0j)
        elements, shares = chart.find(w)
        fits = (elements >= 0) & chart.readable(w)
        if not fits.any():
            return result
        ghosts = Places(np.full(int(fits.sum()), middle.chart[0]), w[fits], elements[fits], shares[fits])
        joined = Places(*(np.concatenate([getattr(places, name), getattr(ghosts, name)])
                          for name in ('chart', 'w', 'element', 'shares')))
        found = self.flow.solve(joined, np.append(vortices.quanta, np.zeros(len(ghosts))), solution.circulations,
                                solution.loop_quanta)
        result[fits] = (found.rates(1.0) / found.scales)[len(places):]                    # 1.0: 0 quanta have no core
        return result

    def _fit(self, solution, vortices, places, element, narrowest, room) -> tuple:
        """(margin of the flow over the pull of the partner, relative, <= 0: no width fits; steps (2,) d w; middle, twice)."""
        flow = self.flow
        middle = flow._places(np.array([element]), self._middle)
        chart = flow.charts[middle.chart[0]]
        scale = math.exp(chart.read_map(middle.element, middle.shares)[2][0])
        here = self._with_ghosts(solution, vortices, places, middle, middle.w)[0]
        if not abs(here) > 0.0:
            return -1.0, None, None
        along = here / abs(here)
        widths = narrowest * RELEASE_GROWTH ** np.arange(RELEASE_TRIES)
        widths = widths[PAIR_ROOM * widths <= room]
        steps = np.outer([-0.5j, 0.5j], widths * scale) * along                               # counter-clockwise: right
        ends = self._with_ghosts(solution, vortices, places, middle, (middle.w[0] + steps).ravel()).reshape(2, -1)
        margins = ((ends * np.conj(along)).real - RELEASE_PULL * _TURN / widths).min(axis=0) / self.velocity
        margins = np.nan_to_num(margins, nan=-1.0)
        good = np.flatnonzero(margins > 0.0)
        if not len(good):
            return float(margins.max(initial=-1.0)), None, None
        return float(margins[good[0]]), steps[:, good[0]], middle.take([0, 0])

    def count(self, vortices, speed, element, time) -> None:
        """RuntimeError where one more pair is more than `most`."""
        made = sum(event['kind'] == 'pair_nucleation' for event in vortices.events)
        if made >= self.most:
            raise RuntimeError(
                f'{self.name}: {made} pairs of vortices have appeared up to {time:.3g} s, as many as most_pairs allows, and the '
                f'flow at {place_of(self.points[element])} is still {speed:.3g} m/s, pair_velocity is {self.velocity:.3g} m/s. '
                'Weaken the current, shorten the time or raise pair_velocity; raise most_pairs where so many are meant (every '
                'vortex makes the steps slower)')

    def judge(self, earlier, speed, element) -> None:
        """A doubt where the mesh and not the flow sets how close pairs of one instant are; earlier (k, 3) [m]: the vortices
        that appeared at this instant before the one in the middle of `element`."""
        size = float(self.flow.faces.sizes[element])
        if len(earlier) and np.linalg.norm(earlier - self.points[element], axis=1).min() < _NEIGHBOURS * MESH_ROOM * size:
            excess = max(speed - self.velocity, 1e-300)
            self.doubts.setdefault('pairs on mesh', (
                f'pairs of vortices appear as close to each other as the mesh allows near {place_of(self.points[element])}: '
                f'the flow is so far above pair_velocity ({excess:.2g} m/s) that the mesh limits their number. Use elements of '
                f'{CIRCULATION_QUANTUM / (2.0 * math.pi * excess) / (2.0 * MESH_ROOM):.2g} m there, a weaker current or a higher '
                'pair_velocity'))
