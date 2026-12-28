"""CreaseRipple: what the mesh alone adds to the energy of a vortex that a sharp edge holds. Host numpy."""
# Why: vortex_motion_surface, "Along a sharp edge". The energy of the mesh goes up and down there once per mesh edge, and
# nothing real of that length is resolved. Nearly all of it is the vortex's own energy, a function of its place alone. With
# E1 the energy of one quantum alone on the film (no currents, on a closed film with an opposite one at a far place), the
# ripple is
#     R(u) = E1(u) - M(u),     M(u) = 1 / h^2 int_(-h)^h (h - |w|) E1(u + w) dw,     h = WINDOW:
# M is the mean over WINDOW mesh edges, taken twice; u counts the mesh edges along the crease: k + g_k(t) in edge k, t its own
# coordinate, g_k the cubic with d u / d s = 2 / (L_(k-1) + L_k) at the node between two edges of the lengths L, so that the
# window grows and shrinks smoothly with them. The motion has E - sum n_k^2 R(u_k) and the slope of that, so energy and force
# belong together. Near an end of the crease (an edge line, a corner of the solid) h shrinks with ENDS x the distance to it,
# and R down to 0: the ripple comes back there. E1 and its slope at the place of the vortex are solved, one more solve per
# flow and vortex on an edge: E1 bends sharply within 0.1 % of a mesh edge at its nodes, where the slope of D jumps, and the
# integrals around a vortex leave steps of 1e-3 U = 1e-3 kappa^2 D / (4 pi), so a table of R pulls with 0.12 U per um, solved
# in the same chart both drop out. M is made from PLACES places per mesh edge, where a vortex comes to, and kept: polynomials
# in x with t = (1 + sin(pi x / 2)) / 2. D goes up and down likewise, and with it the friction: it is taken as the same mean.
# What it leaves, as a pull per um in U, film of 10 nm on a disk of 3 um, edges of 50 nm: of the vortex's own energy 0.03
# (without the table 30 to 38; one mean over 1, 2, 4, 8, 12 edges 1.7, 0.7, 0.25, 0.12, 0.04: with 1 it still holds a vortex in
# a hollow against one 3 um away, with 4 where that pulls with less than 0.2); of the energy with another vortex 0.5 / 1 / 2 um
# away 0.4 to 0.9 / 0.1 to 0.2 / 0.05 to 0.1, where that one pulls with 12 to 22 / 6 to 11 / 3 to 5.
import math

import numpy as np

from .film_charts import QUADRATIC, gauss_line
from .laws import CIRCULATION_QUANTUM
from .vortex_flow_charts import Places

WINDOW = 4                     # mesh edges, whole: only then what repeats with every edge drops out; the mean taken twice reaches
                               # so far to both sides
ENDS = 0.8
PLACES = 8                     # of E1 per mesh edge
FINE = 24                      # of the integrals over E1 and D per mesh edge


def crease_notes(history) -> list:
    """What a run says of vortices that sharp edges held; history: SurfaceHistory."""
    change = history.losses[-1]['crease_change']
    if not change:
        return []
    return ['the energy and the way of a vortex on a sharp edge are without the up and down of its own energy from mesh edge to '
            f'mesh edge, which is an error of the mesh (it does not resolve the narrow dip of the film there): {WINDOW} mesh '
            f'edges along the solid are averaged, twice. When an edge took hold of or let go a vortex kinetic_energy changed by '
            f'that, {change:.2g} J in all: this is taken out of energy_balance']


class CreaseRipple:
    """Of the sharp edges of a ChartFlow; core: radius a0 [m]. Places on them are (mesh edge, its count g from the lower to
    the higher film dof)."""

    def __init__(self, flow, core):
        self.flow, self.core = flow, core
        loops = flow.loops
        self.edges = np.flatnonzero(loops.creases)
        row = np.full(len(loops.edges), -1, dtype=np.int64)
        row[self.edges] = np.arange(len(self.edges))
        self._row, ends = row, loops.edges[self.edges]
        self._nodes = np.stack([QUADRATIC.read(flow.faces.edge_shares(int(loops._local[edge, 0]), np.array([0.0, 0.5, 1.0])))[0]
                                @ flow.faces.nodes[loops.edge_elements[edge, 0]] for edge in self.edges]).reshape(-1, 3, 3)
        t, weights = gauss_line(4)
        self.lengths = np.array([self._speeds(index, t) @ weights for index in range(len(self.edges))])
        # the next mesh edge over each end and the end at which it is entered; -1: the crease ends
        self.after = np.full((len(self.edges), 2, 2), -1, dtype=np.int64)
        at_node = {}
        for index, pair in enumerate(ends.tolist()):
            for end, node in enumerate(pair):
                at_node.setdefault(node, []).append((index, end))
        for node, own in at_node.items():
            if len(own) == 2 and loops.line_of_node[node] < 0:
                self.after[own[0]], self.after[own[1]] = own[1], own[0]
        beside = self.lengths[self.after[..., 0]]
        self.slopes = np.where(self.after[..., 0] >= 0, 2.0 * self.lengths[:, None] / (self.lengths[:, None] + beside), 1.0)
        self._cells, self._partners = {}, {}                                       # {row of the edge: _cell}, {film part: ..}
        self._spots, self._fine = (np.cos(math.pi * (np.arange(number) + 0.5) / number) for number in (PLACES, FINE))

    def _speeds(self, index, t) -> np.ndarray:
        """|dx / dt| [m] on a mesh edge."""
        t = np.asarray(t)[..., None]
        first, middle, last = self._nodes[index]
        return np.linalg.norm((4.0 * t - 3.0) * first + (4.0 - 8.0 * t) * middle + (4.0 * t - 1.0) * last, axis=-1)

    # ---- counting along the crease ----
    def _powers(self, index) -> np.ndarray:
        """(4,) g of an edge as powers of t."""
        first, last = self.slopes[index]
        return np.array([0.0, first, 3.0 - 2.0 * first - last, first + last - 2.0])

    def _share(self, index, count) -> float:
        """t at which g is `count`."""
        powers, low, high, t = self._powers(index), 0.0, 1.0, min(max(count, 0.0), 1.0)
        for _ in range(60):
            off = np.polynomial.polynomial.polyval(t, powers) - count
            low, high = (low, t) if off > 0.0 else (t, high)
            step = off / max(powers[1] + t * (2.0 * powers[2] + 3.0 * t * powers[3]), 1e-3)
            t, before = t - step, t
            if not low <= t <= high:
                t = 0.5 * (low + high)
            if abs(t - before) < 1e-15:
                break
        return t

    def moved(self, index, count, way) -> tuple:
        """(edge row, count from its lower end) of the place `way` mesh edges further towards the higher end of the edge, and
        whether that is towards the higher end there too (1, else -1)."""
        end, left = (1, way) if way >= 0.0 else (0, -way)
        room = 1.0 - count if end else count
        while left > room:
            index, entered = self.after[index, end]
            left, room, end = left - room, 1.0, 1 - entered
            count = 0.0 if end else 1.0
        return int(index), count + left if end else count - left, 1.0 if end == (way >= 0.0) else -1.0

    def _ends(self, index, count) -> tuple:
        """(distance to the nearest end of the crease in mesh edges, at most WINDOW / ENDS counted, its change with the count)."""
        best = WINDOW / ENDS, 0.0
        for end, change in ((1, -1.0), (0, 1.0)):
            row, going, room = index, end, 1.0 - count if end else count
            while room < best[0]:
                row, entered = self.after[row, going]
                if row < 0:
                    best = room, change
                    break
                room, going = room + 1.0, 1 - entered
        return best

    def _place(self, places, vortex, edge) -> tuple:
        """(row of its mesh edge, side of it the vortex is read on, t, count)."""
        loops, index = self.flow.loops, int(self._row[edge])
        side = int(loops.edge_elements[edge, 0] != places.element[vortex])
        t = float(places.shares[vortex][[1, 2, 2][int(loops._local[edge, side])]])
        t = min(max(t, 0.0), 1.0)
        return index, side, t, float(np.polynomial.polynomial.polyval(t, self._powers(index)))

    def _reach(self, index, count) -> tuple:
        """(h, its change with the count)."""
        room, change = self._ends(index, count)
        return (WINDOW, 0.0) if ENDS * room >= WINDOW else (ENDS * room, ENDS * change)

    # ---- the table ----
    def _alone(self, places, edge) -> tuple:
        """(solution with one quantum alone at the place in `places`, its energy E1 [J])."""
        flow, partner = self.flow, self._partner(edge)
        lines, counts, quanta = np.zeros(len(flow.loops.lines)), np.zeros(len(flow.strips)), np.array([1.0])
        if partner is not None:
            places, quanta = Places(*(np.concatenate(pair) for pair in zip(
                (places.chart, places.w, places.element, places.shares), partner))), np.array([1.0, -1.0])
        solution = flow.solve(places, quanta, lines, counts)
        if len(counts):              # without a current around the handles: with whole quanta E1 would jump around a handle
            more = np.linalg.solve(flow._loop_inverse, solution.fluxes) / CIRCULATION_QUANTUM
            solution = flow.solve(places, quanta, lines, counts + more)
        return solution, solution.energy(self.core)

    def _partner(self, edge):
        """On a closed film, where no vortex is alone: the opposite one, far from this crease (chart, w, element, shares)."""
        flow, loops = self.flow, self.flow.loops
        part = int(loops.part_of_element[loops.edge_elements[edge, 0]])
        if flow.free_lines[part] >= 0:
            return None
        if part not in self._partners:
            own = np.flatnonzero(loops.part_of_element == part)
            middles = flow.faces.nodes[own].mean(axis=1)
            creases = self._nodes[loops.part_of_element[loops.edge_elements[self.edges, 0]] == part][:, 1]
            away = np.min([np.linalg.norm(middles - place, axis=1) for place in creases], axis=0)
            places = flow._places(own[[int(np.argmax(away))]], np.full((1, 3), 1.0 / 3.0))
            self._partners[part] = places.chart, places.w, places.element, places.shares
        return self._partners[part]

    @staticmethod
    def _bent(x) -> np.ndarray:
        """t of x (header)."""
        return 0.5 * (1.0 + np.sin(0.5 * math.pi * x))

    def _cell(self, index) -> np.ndarray:
        """Of a mesh edge, (FINE + 1, 4) Chebyshev coefficients in x of the integrals over g of E1, g E1, D and g D."""
        if index not in self._cells:
            series, flow, powers, edge = np.polynomial.chebyshev, self.flow, self._powers(index), int(self.edges[index])
            t, energies = self._bent(self._fine), []
            for own in self._bent(self._spots):
                element, shares = flow._edge_place(edge, 0, own)
                energies.append(self._alone(flow._places(np.array([element]), shares[None]), edge)[1])
            energies = series.chebval(self._fine, series.chebfit(self._spots, energies, PLACES - 1))
            element, local = (int(own[edge, 0]) for own in (flow.loops.edge_elements, flow.loops._local))
            masses = (flow.space.shape.read(flow.faces.edge_shares(local, t))[0] @ flow.roots[flow.space.dofs[element]]) ** 2
            step = (powers[1] + t * (2.0 * powers[2] + 3.0 * t * powers[3])) * 0.25 * math.pi * np.cos(0.5 * math.pi * self._fine)
            counts = np.polynomial.polynomial.polyval(t, powers)
            values = np.stack([energies, counts * energies, masses, counts * masses], axis=1) * step[:, None]
            self._cells[index] = series.chebint(series.chebfit(self._fine, values, FINE - 1))
        return self._cells[index]

    def _spot(self, index, count) -> float:
        """x of a place."""
        return 2.0 / math.pi * math.asin(min(max(2.0 * self._share(index, count) - 1.0, -1.0), 1.0))

    def _mean(self, index, count) -> tuple:
        """(M of E1 [J], its change with the count, M of D [kg/m^2])."""
        reach, change = self._reach(index, count)
        if not reach > 1e-6:
            raise ValueError(f'{self.flow.name}: a vortex on a sharp edge is at the end of that edge')
        cuts = np.arange(math.ceil(count - reach), count + reach) - count
        cuts = np.unique(np.concatenate([[-reach, 0.0, reach], cuts[np.abs(cuts) < reach]]))
        sums = np.zeros((2, 2, 2))                                     # E1 or D; before or behind the place; int 1, |w| x it dw
        for low, high in zip(cuts[:-1], cuts[1:]):
            if high - low < 1e-12:
                continue
            row, middle, sense = self.moved(index, count, 0.5 * (low + high))
            ends = [self._spot(row, middle + 0.5 * (high - low) * way) for way in (-1.0, 1.0)]
            whole, first = np.diff(np.polynomial.chebyshev.chebval(ends, self._cell(row)), axis=1)[:, 0].reshape(2, 2).T
            behind = int(low >= 0.0)
            sums[:, behind, 0] += whole
            sums[:, behind, 1] += (1.0 if behind else -1.0) * ((0.5 * (low + high) - sense * middle) * whole + sense * first)
        means = (reach * sums[..., 0] - sums[..., 1]).sum(axis=1) / reach ** 2
        before, after = sums[0, :, 0]
        slope = (after - before + change * (after + before)) / reach ** 2 - 2.0 * change * means[0] / reach
        return float(means[0]), float(slope), float(means[1])

    def at(self, places, vortex, edge, slope=False) -> tuple:
        """For one quantum at the place of this vortex on the mesh edge `edge`: R [J], if `slope` what `rates` has too much as
        d E / d s [J/m] towards the higher film dof of the edge, the mean of D [kg/m^2]. With n quanta n^2 R."""
        flow = self.flow
        index, side, t, count = self._place(places, vortex, edge)
        mean, change, mass = self._mean(index, count)
        # in the same chart, so that the integrals around the vortex are the same to the last place
        solution, energy = self._alone(places.take([vortex]), edge)
        if not slope:
            return energy - mean, None, mass
        by = flow.charts[places.chart[vortex]].read_map(places.element[[vortex]], places.shares[[vortex]])[1][0]
        along = (by[0], by[1], by[1] - by[0])[int(flow.loops._local[edge, side])]                          # d w / d t
        pull = (1j * solution.rates(self.core)[0] / solution.scales[0] ** 2 * CIRCULATION_QUANTUM
                * float(solution.roots[0]) ** 2)
        powers = self._powers(index)
        step = powers[1] + t * (2.0 * powers[2] + 3.0 * t * powers[3])
        return energy - mean, float((pull.conjugate() * along).real - change * step) / float(self._speeds(index, t)), mass
