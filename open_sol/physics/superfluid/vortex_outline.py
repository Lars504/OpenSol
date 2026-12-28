"""RoundFilm: energy and velocity of single vortices anywhere on the film of a round body (top, rim, side, underside),
from one line equation per order around the axis, and the rings of the body that hold a vortex. Host numpy."""
# Stream function. As in vortex_flow.py, psi solves div(grad psi / D) = kappa sum n_i delta_i on the film, D = rho_s h
# [kg/m^2], psi constant on every edge line. On a round body u = int ds / r (s: arc length of the outline, r: distance
# from the axis) and the angle phi are conformal coordinates of the film, so with psi ~ cos(m phi) every order m is a
# line of its own whatever the shape:
#   d/du (1/D d psi / du) = (m^2 / D) psi.
# In a cell du with D ~ exp(2 b u) and w = sqrt(m^2 + b^2), y = (d psi / du) / (m psi) seen from an end goes on as
#   q = (m y - b) / w,   m y' = b + w (q + t) / (1 + q t),   t = tanh(w du),
# from 1 at a pole (film across the axis), infinite at an edge line (a post). Two sweeps give everything:
#   g_m(u, u) = D / (m (y_before + y_behind)),  and off the diagonal the products of the solutions from both ends.
# Order 0 is the mean flow, the circulation Gamma = kappa C(u) of vortex_flow.RingFlow: energy e0 int C^2 D du.
#
# Energy, e0 = kappa^2 / (4 pi), quanta n_i > 0 counter-clockwise seen against the outward normal:
#   E = e0 [sum n_i^2 W(u_i) + 2 sum_(i<j) n_i n_j G(u_i, u_j, phi_i - phi_j) + 2 c sum n_i C0(u_i) + c^2 int D du],
#   W = D ln(r / a0) + g_0 + sum_m (2 g_m - D / m),        G = g_0 + 2 sum_m g_m cos(m phi),
# c the quanta of a persistent current. The bare logarithms (the vortex, its images behind both ends) are summed in
# closed form, sqrt(D_i D_j) in front: what is left falls as 1/m^3 (W) and stays smooth where two vortices meet. For an
# even film on a disk (radius R) on a post: W = D ln[(b^2 - w^2)(r / w) / (b a0)], w = r on top, R exp(z / R) down the
# side, b = the value at the post; reproduced to 1e-8.
#
# Motion (vortex_motion.py): x' = (1 - a') v - a sign(n) N x v with v = -N x grad E / (kappa n D), N the outward normal.
#
# The film over a sharp convex rim is a few atomic layers thin (convex_edges.py), so W has a cusp there: the lowest
# place of the body away from the edges. Friction brings a vortex to it in a finite time, and it stays: a ring trap with
# the whole force of both slopes behind it. A rounded rim holds it in a smooth valley. What the number is worth: thin
# film theory at a sharp edge, with the superfluid fraction and the core of thick films in some 6 atomic layers.
#
# Escape by heat from a ring: friction alone drives the vortex across (the flow around it only turns it around the
# axis), so the radius is a walk in one dimension with the mobility a / (kappa D) and the room 2 pi r:
#   1 / k = int_valley 2 pi r exp(-W / kT) ds  x  int_pass exp(W / kT) / (2 pi r kT a / (kappa D)) ds,
# exact for a high pass whatever its form (a crease, a flat top); the ways to both sides add up.
#
# A body coated all round has no edge that could take a quantum back: a single vortex has its return flow spread evenly
# over the film there (as vortex_flow.RingFlow and 3D films have it); moving vortices must add up to 0.
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .convex_edges import SHARP_TURN
from .laws import CIRCULATION_QUANTUM

UNIT = CIRCULATION_QUANTUM ** 2 / (4.0 * math.pi)              # e0 [m^4/s^2]
PIECES = 2                     # cells between two points of the film
WIDEST = 0.1                   # largest cell in u
POLE_CELLS, POLE_RATIO = 24, math.sqrt(0.5)                    # cells towards a pole, each this x the last
SELF_ORDERS = 400, 4000        # least and most orders of W; 3 / (smallest cell) between them
PAIR_ORDERS = 384              # orders of the smooth part of G, faded out (`_faded`)
FADED = 40.0                   # orders beyond this / (distance in u) are left out: exp(-FADED) of the first
SHALLOW, LONGEST = 3.0, 690.0  # as vortex_traps: x kT, ln of the longest time given
HOLLOW = 1.0                   # x kT: a shallower ring is a part of its neighbour
RIPPLE = 1e-4                  # x the largest W: shallower rings are ripples of the mesh
_ORDERS_AT_ONCE = 1024
_D, _H, _LNR, _Z, _S, _REST, _J = range(7)                     # columns of RoundFilm._table


def _log_ring(ratio, cosine, sine) -> tuple:
    """L = ln(1 - 2 x cos + x^2) / 2 = -sum x^m cos(m phi) / m, with d/d ln x and d/d phi; x >= 0 any arrays."""
    square = np.maximum((1.0 - ratio) ** 2 + 2.0 * ratio * (1.0 - cosine), 1e-300)
    return 0.5 * np.log(square), ratio * (ratio - cosine) / square, ratio * sine / square


def _faded(share) -> np.ndarray:
    """1 at 0, 0 at 1, all slopes continuous. Next to a sharp rim the orders fall as 1 / m only: broken off, they would add
    a ripple of 20 % to the force between two vortices on the rim, every 2 pi / orders of their angle."""
    with np.errstate(over='ignore', divide='ignore'):
        return 1.0 / (1.0 + np.exp(1.0 / (1.0 - share) - 1.0 / share))


_ORDERS = np.arange(1, PAIR_ORDERS + 1, dtype=np.float64)
_FADES = _faded(_ORDERS / (PAIR_ORDERS + 1))


@lru_cache(maxsize=8)
def _even_waves(count, orders) -> np.ndarray:
    """exp(j m phi) (orders, count) at even angles."""
    return np.exp(2j * math.pi / count * np.outer(_ORDERS[:orders], np.arange(count)))


@lru_cache(maxsize=64)
def _all_pairs(count, ways) -> tuple:
    """Index pairs i < j of `count` vortices, in each of `ways` copies of them that stand one behind the other."""
    first, second = np.triu_indices(count, 1)
    shift = count * np.repeat(np.arange(ways), len(first))
    return np.tile(first, ways) + shift, np.tile(second, ways) + shift


class RoundFilm:
    """One connected film part of an OutlineFilmSpace (module header). chain: its space_curve.FilmChain; mass,
    thickness: nodal D [kg/m^2] and h [m] of the whole space; axis [m]: x of the axis. Places: u, and the cell of the
    table that holds it (a crease lies between two)."""

    def __init__(self, space, chain, mass, thickness, axis=0.0, name='superfluid film'):
        if chain.closed:
            raise ValueError(f'{name}: this film part closes on itself around the ring and has neither an edge nor a '
                             'pole: the energy of a vortex on it is not known. Use superfluid_film_3d')
        self.name, self.space, self.chain, self.axis = name, space, chain, float(axis)
        points = space.dof_points[chain.dofs]
        r, z = points[:, 0] - axis, points[:, 1]
        reach = 1e-9 * float(space.radius.max())
        self.poles = bool(r[0] <= reach), bool(r[-1] <= reach)
        self.creases_at, self.bends = self._creases(space, chain)
        self._grid(chain.arc_length, r, z, np.asarray(mass, dtype=np.float64)[chain.dofs],
                   np.asarray(thickness, dtype=np.float64)[chain.dofs])
        self._pairs = self._closed = self._inside = None

    # ---- the outline ----
    @staticmethod
    def _creases(space, chain) -> tuple:
        """(index in chain.dofs of every bend of SHARP_TURN or more, its turn [deg], > 0 convex)."""
        from .space_curve import end_tangents, signed_turn
        _, _, leaving, arriving = end_tangents(space)
        turn = signed_turn(arriving[chain.elements[:-1]], leaving[chain.elements[1:]])
        sharp = np.flatnonzero(np.abs(turn) >= SHARP_TURN * (1.0 - 1e-9))
        per_element = (len(chain.dofs) - 1) // len(chain.elements)
        return per_element * (sharp + 1), turn[sharp]

    def _grid(self, arc, r, z, mass, thickness) -> None:
        """Knots u with every quantity as a piecewise cubic between them, smooth but at creases."""
        from scipy.interpolate import CubicSpline
        borders = np.concatenate([[0], self.creases_at, [len(arc) - 1]])
        stretches = []
        for first, last in zip(borders[:-1], borders[1:]):
            own = slice(first, last + 1)
            s, values = arc[own], np.stack([mass[own], thickness[own], r[own], z[own]], axis=1)
            starts, ends = self.poles[0] and first == 0, self.poles[1] and last == len(arc) - 1
            if len(s) < 4:
                raise ValueError(f'{self.name}: a face of the film between two sharp bends has only one element: '
                                 'refine the mesh there')
            at_ends = [(1, np.array([0.0, 0.0, sign, 0.0])) if pole else 'not-a-knot'      # D, h, z are even at a pole
                       for pole, sign in ((starts, 1.0), (ends, -1.0))]
            read = CubicSpline(s, values, bc_type=tuple(at_ends))
            steps, parts = np.diff(s), [] if starts else [s[:1]]
            for k, step in enumerate(steps):
                away = step * POLE_RATIO ** np.arange(POLE_CELLS + 1)
                if starts and k == 0:
                    parts.append(s[0] + away[::-1])
                    continue
                if ends and k == len(steps) - 1:
                    parts.append(s[-1] - away[1:])
                    continue
                low, high = max(min(r[first + k], r[first + k + 1]), 1e-300), max(r[first + k], r[first + k + 1])
                spread = step / (high - low) * math.log(high / low) if high > low * (1.0 + 1e-9) else step / high
                count = max(PIECES, math.ceil(spread / WIDEST))
                parts.append(s[k] + step * np.arange(1, count + 1) / count)
            own_knots = np.concatenate(parts)
            stretches.append((own_knots, read(own_knots)))
        if not min(values[:, 0].min() for _, values in stretches) > 0.0:
            raise ValueError(f'{self.name}: the film is resolved too coarsely along the outline to follow a vortex '
                             'over it: make the elements smaller where the thickness changes fast')
        widths = []
        for s, values in stretches:
            one, two = values[:-1, 2], values[1:, 2]
            ratio = np.log(two / one)
            mean = np.where(np.abs(ratio) > 1e-6, (two - one) / np.where(ratio == 0.0, 1.0, ratio), 0.5 * (one + two))
            widths.append(np.diff(s) / mean)
        width = np.concatenate(widths)
        self.u = np.concatenate([[0.0], np.cumsum(width)])
        self.width = width
        counts = np.cumsum([0] + [len(s) - 1 for s, _ in stretches])
        self.crease_knots = counts[1:-1]
        self._stretches = list(zip(counts[:-1], counts[1:]))
        self.knot_mass = np.concatenate([values[:-1, 0] for _, values in stretches] + [stretches[-1][1][-1:, 0]])
        rest = self._smooth_part()
        blocks = []
        for (first, last), (s, values) in zip(self._stretches, stretches):
            u = self.u[first:last + 1]
            columns = np.stack([values[:, 0], values[:, 1], np.log(values[:, 2]), values[:, 3], s,
                                rest[first:last + 1]],
                               axis=1)
            blocks.append(self._cubic(u, columns))
        table = np.concatenate(blocks, axis=1)                                     # (4, cells, 6), highest power first
        quarter = table[:, :, _D] / np.array([4.0, 3.0, 2.0, 1.0])[:, None]
        grown = ((quarter[0] * width + quarter[1]) * width + quarter[2]) * width + quarter[3]
        self._j = np.concatenate([[0.0], np.cumsum(grown * width)])                 # int D du at the knots
        self._table = table
        self.whole = float(self._j[-1])
        self.length = float(arc[-1])

    @staticmethod
    def _cubic(u, values, ends=(None, None)) -> np.ndarray:
        """Spline coefficients; ends: the slopes at the first and last knot, where they are known."""
        from scipy.interpolate import CubicSpline
        if len(u) > 3:
            return CubicSpline(u, values, axis=0, bc_type=tuple('not-a-knot' if own is None else (1, own) for own in ends)).c
        slope = np.diff(values, axis=0) / np.diff(u).reshape((-1,) + (1,) * (values.ndim - 1))
        return np.stack([np.zeros_like(slope), np.zeros_like(slope), slope, values[:-1]])

    # ---- the lines ----
    def _sweeps(self, orders, grown=False) -> tuple:
        """(y before, y behind) (knots, orders) of the header, and with grown the logarithms of the solutions from both
        ends less +-m u and ln(D) / 2, up to one constant per order."""
        count, slope = len(self.width), 0.5 * np.diff(np.log(self.knot_mass)) / self.width
        sides, logs = np.empty((2, count + 1, len(orders))), np.zeros((2, count + 1, len(orders)))
        for side, (sign, cells) in enumerate(((1.0, range(count)), (-1.0, range(count - 1, -1, -1)))):
            line = not self.poles[side]
            near = 0 if side == 0 else count
            sides[side, near] = np.inf if line else 1.0
            for k in cells:
                far, b = near + (1 if side == 0 else -1), sign * slope[k]
                root = np.sqrt(orders ** 2 + b * b)
                fade = np.exp(-2.0 * root * self.width[k])
                if line and near in (0, count):
                    own = root * (1.0 + fade) / (1.0 - fade)
                    step = np.log(0.5 * (1.0 - fade))
                else:
                    own = (orders * sides[side, near] - b) / root
                    front, back = 1.0 + own, (1.0 - own) * fade
                    own, step = root * (front - back) / (front + back), np.log(0.5 * (front + back))
                sides[side, far] = (own + b) / orders
                if grown:
                    logs[side, far] = logs[side, near] + step + (root - orders) * self.width[k]
                near = far
        return (*sides, *logs) if grown else tuple(sides)

    def _images(self, u) -> tuple:
        """(p, q): exp(-2 x distance in u) to the first and the last edge line, 0 without a line."""
        return (np.zeros(np.shape(u)) if self.poles[0] else np.exp(-2.0 * (u - self.u[0])),
                np.zeros(np.shape(u)) if self.poles[1] else np.exp(-2.0 * (self.u[-1] - u)))

    def _smooth_part(self) -> np.ndarray:
        """W without g_0 and the closed logarithms at the knots."""
        inner = self.width[POLE_CELLS if self.poles[0] else 0:len(self.width) - (POLE_CELLS if self.poles[1] else 0)]
        total = int(min(max(SELF_ORDERS[0], math.ceil(3.0 / float(inner.min()))), SELF_ORDERS[1]))
        p, q = self._images(self.u)
        result, last = np.zeros(len(self.u)), None
        for start in range(1, total + 1, _ORDERS_AT_ONCE):
            m = np.arange(start, min(start + _ORDERS_AT_ONCE, total + 1), dtype=np.float64)
            before, behind = self._sweeps(m)
            images = (1.0 - p[:, None] ** m) * (1.0 - q[:, None] ** m)
            terms = (2.0 / (before + behind) - images) / m
            result += terms.sum(axis=1)
            last = terms[:, -1]
        return self.knot_mass * (result + total * last)         # they fall as 1 / m^2 beyond the size of a cell

    def _pair_tables(self) -> tuple:
        """Coefficients (4, cells, orders) of the smooth factors of the solutions from the first and from the last
        end."""
        if self._pairs is None:
            m = _ORDERS
            before, behind, *grown = self._sweeps(m, grown=True)
            count, factors, images = len(self.width), [], self._images(self.u)
            for side, logs in enumerate(grown):
                with np.errstate(divide='ignore', invalid='ignore'):
                    logs = logs - np.log(1.0 - images[side][:, None] ** m)
                if not self.poles[side]:                        # both 0 on the line itself
                    logs[-side] = logs[1 if side == 0 else count - 1]
                factors.append(np.exp(logs - logs[count // 2]))
            p, q = (image[count // 2] ** m for image in images)
            factors[1] *= 2.0 / (before[count // 2] + behind[count // 2]) / ((1.0 - p) * (1.0 - q))
            # Slopes at the creases from the lines themselves, d ln(psi / sqrt(D)) / du = +-m y - D' / (2 D): guessed by the
            # spline, the force between two vortices would jump where they swap their order beside a rim.
            def slope(side, knot, cell):
                values, slopes = self._read(self.u[knot:knot + 1], np.array([cell]))
                sign, power = (1.0, -1.0)[side], images[side][knot] ** m
                return factors[side][knot] * (sign * m * ((before, behind)[side][knot] - 1.0)
                                              - 0.5 * slopes[0, _D] / values[0, _D] - sign * 2.0 * m * power / (1.0 - power))
            self._pairs = tuple(np.concatenate([self._cubic(
                self.u[first:last + 1], factors[side][first:last + 1],
                (slope(side, first, first) if first else None, slope(side, last, last - 1) if last < count else None))
                for first, last in self._stretches], axis=1) for side in (0, 1))
        return self._pairs

    # ---- reading ----
    def cell_of(self, u, behind=True) -> np.ndarray:
        """Cell that holds u; at a knot the one behind it (else the one before)."""
        found = np.searchsorted(self.u, u, side='right' if behind else 'left') - 1
        return np.clip(found, 0, len(self.width) - 1)

    def _read(self, u, cell) -> tuple:
        """(values, slopes) (.., 7) of the columns _D .. _J."""
        x, c = np.asarray(u - self.u[cell])[..., None], self._table[:, cell]
        values = ((c[0] * x + c[1]) * x + c[2]) * x + c[3]
        slopes = (3.0 * c[0] * x + 2.0 * c[1]) * x + c[2]
        x, d = x[..., 0], c[..., _D]
        grown = self._j[cell] + (((d[0] * x / 4.0 + d[1] / 3.0) * x + d[2] / 2.0) * x + d[3]) * x
        return (np.concatenate([values, grown[..., None]], axis=-1),
                np.concatenate([slopes, values[..., _D][..., None]], axis=-1))

    def _mean_flow(self, u, values, single) -> tuple:
        """(g_0(u, u), its slope) / C0 = (energy of a quantum in the flow c, its slope): module header. single: a vortex
        alone (on a closed body with its return flow)."""
        j, d = values[..., _J], values[..., _D]
        if not self.poles[0]:
            return (j, d), (j, d)
        if not self.poles[1]:
            return (self.whole - j, -d), (j - self.whole, d)
        if not single:
            return (np.zeros_like(j), np.zeros_like(j)), (j, d)
        share, square = self._spread()
        before = np.interp(values[..., _S], *share)
        return (square(u), d * (2.0 * before - 1.0)), (j, d)

    def _spread(self) -> tuple:
        """Closed body, F the share of the film area before a place: ((s, F) at the knots, f(u) -> int F^2 D du before
        it + int (1 - F)^2 D du behind it)."""
        if self._closed is None:
            from scipy.interpolate import CubicHermiteSpline
            s, r = self._knot_values(_S), np.exp(self._knot_values(_LNR))
            area = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(s))])
            share, mass = area / area[-1], np.diff(self._j)
            below = np.cumsum((share[1:] ** 2 + share[1:] * share[:-1] + share[:-1] ** 2) / 3.0 * mass)
            rest = 1.0 - share
            above = np.cumsum(((rest[1:] ** 2 + rest[1:] * rest[:-1] + rest[:-1] ** 2) / 3.0 * mass)[::-1])[::-1]
            values = np.concatenate([[0.0], below]) + np.concatenate([above, [0.0]])
            self._closed = (s, share), CubicHermiteSpline(self.u, values, self._knot_values(_D) * (2.0 * share - 1.0))
        return self._closed

    def _knot_values(self, column) -> np.ndarray:
        ends = self._read(self.u[-1:], np.array([len(self.width) - 1]))[0][:, column]
        return np.concatenate([self._table[3, :, column], ends])

    def _own(self, u, cell, core, single) -> tuple:
        """(values, slopes, W / e0 with its slope, C0 with its slope)."""
        values, slopes = self._read(u, cell)
        (p, q), across = self._images(u), 0.0 if any(self.poles) else math.exp(-2.0 * (self.u[-1] - self.u[0]))
        with np.errstate(divide='ignore'):
            logs = (values[..., _LNR] - math.log(core) + np.log(-np.expm1(np.log(p)) if not self.poles[0] else 1.0)
                    + np.log(-np.expm1(np.log(q)) if not self.poles[1] else 1.0) - math.log1p(-across))
        slope = slopes[..., _LNR] + 2.0 * p / np.maximum(1.0 - p, 1e-300) - 2.0 * q / np.maximum(1.0 - q, 1e-300)
        (mean, tilt), current = self._mean_flow(u, values, single)
        mass = values[..., _D]
        return (values, slopes, mass * logs + values[..., _REST] + mean,
                slopes[..., _D] * logs + mass * slope + slopes[..., _REST] + tilt, current)

    def alone(self, u, core, current=0, sense=1, cell=None) -> tuple:
        """(E [J] of one quantum of this sense at u (k,), less that of the current alone; dE/ds [J/m]; the columns of
        the table there)."""
        u = np.asarray(u, dtype=np.float64)
        cell = self.cell_of(u) if cell is None else cell
        values, _, own, slope, (cross, tilt) = self._own(u, cell, core, True)
        factor = 2.0 * current * sense
        return (UNIT * (own + factor * cross), UNIT * (slope + factor * tilt) / np.exp(values[..., _LNR]), values)

    def _logarithms(self, low, high, cosine, sine) -> tuple:
        """The closed part of G / D between u = low and high >= low: the vortex and its images behind the first, the last
        and both ends; its slopes along low, high and the angle."""
        near, far = self.u[0], self.u[-1]
        parts = [(-1.0, _log_ring(np.exp(low - high), cosine, sine), 1.0, -1.0)]
        if not self.poles[0]:
            parts.append((1.0, _log_ring(np.exp(2.0 * near - low - high), cosine, sine), -1.0, -1.0))
        if not self.poles[1]:
            parts.append((1.0, _log_ring(np.exp(low + high - 2.0 * far), cosine, sine), 1.0, 1.0))
        if not any(self.poles):
            parts.append((-1.0, _log_ring(np.exp(2.0 * (near - far) + high - low), cosine, sine), -1.0, 1.0))
        return (sum(sign * own[0] for sign, own, _, _ in parts), sum(sign * own[1] * a for sign, own, a, _ in parts),
                sum(sign * own[1] * b for sign, own, _, b in parts), sum(sign * own[2] for sign, own, _, _ in parts))

    def _shares(self, u, cell, first, second) -> tuple:
        """What the changes of D add to G / D of pairs with u[first] <= u[second]: factors (pairs, orders) of
        exp(-m (u_second - u_first)) cos(m turn) in the value and in its slopes along the first and the second."""
        gap = float((u[second] - u[first]).min(initial=np.inf))
        count = PAIR_ORDERS if gap * PAIR_ORDERS <= FADED else max(int(math.ceil(FADED / gap)), 1)
        m, sides = _ORDERS[:count], []
        x, fade = (u - self.u[cell])[:, None], _FADES[:count]
        for table, image, pole, own in zip(self._pair_tables(), self._images(u), self.poles, (first, second)):
            c = [part[cell, :count] for part in table]
            value, slope = ((c[0] * x + c[1]) * x + c[2]) * x + c[3], (3.0 * c[0] * x + 2.0 * c[1]) * x + c[2]
            line = None if pole else np.exp(np.log(image)[:, None] * m)
            sides.append((value[own], slope[own], None if pole else line[own], None if pole else (1.0 - line)[own]))
        (rise, rise_slope, p_m, p_rest), (fall, fall_slope, q_m, q_rest) = sides
        still, over = (rise * fall - 1.0) * fade, _FADES[:count] / m
        for rest in (p_rest, q_rest):
            over = over if rest is None else over * rest
        left = still * m * over / fade
        low, high = left + rise_slope * fall * over, rise * fall_slope * over - left
        if p_m is not None:
            low += 2.0 * still * p_m * (1.0 if q_rest is None else q_rest)
        if q_m is not None:
            high -= 2.0 * still * q_m * (1.0 if p_rest is None else p_rest)
        return left / m, low, high

    def _together(self, u, angle, cell, values, slopes, pairs) -> tuple:
        """(G (pairs,), dG/du of the earlier and of the later one, dG/d(phi_i - phi_j), earlier, later) of index
        pairs. Two at the same u: the slopes on that side of it from which their cell reads (two on one crease)."""
        first, second = pairs
        same = u[first] == u[second]
        swap = (u[first] > u[second]) | same & (cell[first] > cell[second])
        first, second = np.where(swap, second, first), np.where(swap, first, second)
        turn = angle[first] - angle[second]
        cosine, sine = np.cos(turn), np.sin(turn)
        low, high = u[first], u[second]
        value, d_low, d_high, d_turn = self._logarithms(low, high, cosine, sine)
        # what the changes of D add
        share, share_low, share_high = self._shares(u, cell, first, second)
        waves = np.empty((len(first), share.shape[1]), dtype=np.complex128)
        waves[:] = np.exp(low - high + 1j * turn)[:, None]
        np.cumprod(waves, axis=1, out=waves)
        value += np.einsum('pm,pm->p', waves.real, share)
        d_low += np.einsum('pm,pm->p', waves.real, share_low)
        d_high += np.einsum('pm,pm->p', waves.real, share_high)
        d_turn -= np.einsum('pm,pm,m->p', waves.imag, share, _ORDERS[:share.shape[1]])
        mass = np.sqrt(values[first, _D] * values[second, _D])
        d_low = mass * (d_low + 0.5 * value * slopes[first, _D] / values[first, _D])
        d_high = mass * (d_high + 0.5 * value * slopes[second, _D] / values[second, _D])
        value, d_turn = mass * value, mass * d_turn
        j, d = values[:, _J], values[:, _D]
        if not self.poles[0]:
            value, d_low = value + j[first], d_low + d[first]
        elif not self.poles[1]:
            value, d_high = value + self.whole - j[second], d_high - d[second]
        else:
            value = value - 0.5 * (j[second] - j[first])
            d_low, d_high = d_low + 0.5 * d[first], d_high - 0.5 * d[second]
        same &= cell[first] == cell[second]
        if same.any():
            behind = same & (low == self.u[cell[first]])
            d_low, d_high = np.where(behind, d_high, d_low), np.where(same & ~behind, d_low, d_high)
        return value, d_low, d_high, d_turn, first, second

    def state(self, u, angle, quanta, core, current=0, cell=None) -> 'RoundState':
        """RoundState of vortices at u (n,), angle (n,) with quanta (n,); on a closed body they must add up to 0."""
        u = np.asarray(u, dtype=np.float64)
        return self.states(u, angle, quanta, core, current, [self.cell_of(u) if cell is None else cell])[0]

    def states(self, u, angle, quanta, core, current, cells) -> list:
        """One `state` per way to read the vortices: cells [(n,)], those of a crease differ. Together they cost little
        more than one."""
        ways, count = len(cells), len(u)
        u, angle, quanta, cell = np.tile(u, ways), np.tile(angle, ways), np.tile(quanta, ways), np.concatenate(cells)
        values, slopes, own, tilt, (cross, lean) = self._own(u, cell, core, False)
        energy = (quanta ** 2 * own + 2.0 * current * quanta * cross).reshape(ways, count).sum(axis=1)
        energy += current ** 2 * self._current_energy(core) if current else 0.0
        along, around = quanta ** 2 * tilt + 2.0 * current * quanta * lean, np.zeros(len(u))
        if count > 1:
            pairs = _all_pairs(count, ways)
            pair, d_low, d_high, d_turn, first, second = self._together(u, angle, cell, values, slopes, pairs)
            both = 2.0 * quanta[first] * quanta[second]
            energy += (both * pair).reshape(ways, -1).sum(axis=1)
            along += np.bincount(first, both * d_low, len(u)) + np.bincount(second, both * d_high, len(u))
            around += np.bincount(first, both * d_turn, len(u)) - np.bincount(second, both * d_turn, len(u))
        r = np.exp(values[:, _LNR])
        along, around = UNIT * along / r, UNIT * around / r
        return [RoundState(UNIT * float(energy[way]), along[own], around[own], r[own], values[own])
                for way in range(ways) for own in (slice(way * count, (way + 1) * count),)]

    def flow_past(self, places, angles, u, angle, quanta, current=0) -> np.ndarray:
        """(k,) [m/s] around the axis, at places, angles (k,), of the flow of vortices at u, angle (n,) and a current."""
        count, own = len(places), len(u)
        u, angle = np.concatenate([places, u]), np.concatenate([angles, angle])
        cell = self.cell_of(u)
        values, slopes = self._read(u, cell)
        lean = self._mean_flow(u[:count], values[:count], False)[1][1]
        along = 2.0 * current * lean
        if own:
            pairs = np.repeat(np.arange(count), own), count + np.tile(np.arange(own), count)
            _, d_low, d_high, _, first, _ = self._together(u, angle, cell, values, slopes, pairs)
            slope = np.where(first < count, d_low, d_high).reshape(count, own)
            along = along + 2.0 * slope @ np.asarray(quanta, dtype=np.float64)
        return UNIT * along / (np.exp(values[:count, _LNR]) * CIRCULATION_QUANTUM * values[:count, _D])

    def flow_along(self, place, count, angles, u, angle, quanta, current=0) -> np.ndarray:
        """`flow_past` at one place with all vortices on one side of it, at `count` even angles from 0 and at angles (k,);
        its sum over the orders is taken once for all angles."""
        own = len(u)
        both, turns = np.concatenate([[place], u]), np.concatenate([2.0 * math.pi / count * np.arange(count), angles])
        cell = self.cell_of(both)
        values, slopes = self._read(both, cell)
        lean = float(self._mean_flow(both[:1], values[:1], False)[1][1][0])
        along = np.full(len(turns), 2.0 * current * lean)
        if own:
            here, others = np.zeros(own, dtype=np.int64), np.arange(1, own + 1)
            before = bool(place <= u.min())
            first, second = (here, others) if before else (others, here)
            share, *leans = self._shares(both, cell, first, second)
            half = 0.5 * slopes[0, _D] / values[0, _D]
            weights = 2.0 * np.asarray(quanta) * np.sqrt(values[0, _D] * values[1:, _D])
            orders = _ORDERS[:share.shape[1]]
            waves = np.exp(-np.abs(u - place)[:, None] * orders - 1j * angle[:, None] * orders)
            total = np.einsum('n,nm,nm->m', weights, leans[0 if before else 1] + half * share, waves)
            along[:count] += (total @ _even_waves(count, len(orders))).real
            along[count:] += (np.exp(1j * np.asarray(angles)[:, None] * orders) @ total).real
            turn = turns[:, None] - angle
            low, high = (place, u) if before else (u, place)
            value, *slope = self._logarithms(low, high, np.cos(turn), np.sin(turn))[:3]
            along += (slope[0 if before else 1] + half * value) @ weights
            # g_0, as in _together
            first_line, last_line = not self.poles[0], not self.poles[1]
            mean = (1.0 if before else 0.0) if first_line else (0.0 if before else -1.0) if last_line else (
                0.5 if before else -0.5)
            along += 2.0 * mean * float(values[0, _D]) * float(np.sum(quanta))
        return UNIT * along / (np.exp(values[0, _LNR]) * CIRCULATION_QUANTUM * values[0, _D])

    def own_flow(self, places, core, current=0) -> np.ndarray:
        """(k,) [m/s] around the axis: the flow that carries one quantum alone at places (k,), and that of a current."""
        places = np.asarray(places, dtype=np.float64)
        values, _, _, tilt, (_, lean) = self._own(places, self.cell_of(places), core, False)
        return (UNIT * (tilt + 2.0 * current * lean)
                / (np.exp(values[:, _LNR]) * CIRCULATION_QUANTUM * values[:, _D]))

    def _current_energy(self, core) -> float:
        """int D du of a current, down to the core on a pole."""
        total = self.whole
        for pole, knot in zip(self.poles, (0, -1)):
            if pole:
                r = float(np.exp(self._knot_values(_LNR)[knot]))
                total += self.knot_mass[knot] * math.log(r / core)
        return total

    def momentum(self, u, quanta, current=0) -> float:
        """L_z [kg m^2/s] of the flow, > 0 counter-clockwise seen from above."""
        if self._inside is None:
            r = np.exp(self._knot_values(_LNR))
            self._inside = np.concatenate([[0.0], np.cumsum(np.diff(self._j) * (0.5 * (r[1:] + r[:-1])) ** 2)])
        inside = np.interp(u, self.u, self._inside)
        shift = self._inside[-1] if self.poles[0] and not self.poles[1] else 0.0
        return CIRCULATION_QUANTUM * float((np.asarray(quanta) * (inside - shift)).sum() + current * self._inside[-1])

    # ---- places ----
    def arc(self, u) -> np.ndarray:
        """Distance along the outline [m] at u."""
        return self._read(np.asarray(u, dtype=np.float64), self.cell_of(u))[0][..., _S]

    def thickness(self, u) -> np.ndarray:
        """h [m] of the film at u."""
        return self._read(np.asarray(u, dtype=np.float64), self.cell_of(u))[0][..., _H]

    def mass_at(self, u) -> np.ndarray:
        """D = rho_s d [kg/m^2] at u (n,)."""
        u = np.asarray(u, dtype=np.float64)
        return self._read(u, self.cell_of(u))[0][..., _D]

    def at_arc(self, s) -> float:
        """u at the distance s [m] along the outline."""
        knots = self._knot_values(_S)
        k = int(np.clip(np.searchsorted(knots, s) - 1, 0, len(self.width) - 1))
        low, high = self.u[k], self.u[k + 1]
        if s <= knots[0] or s >= knots[-1]:
            return float(self.u[0] if s <= knots[0] else self.u[-1])
        for _ in range(60):
            middle = 0.5 * (low + high)
            if float(self._read(np.array(middle), k)[0][_S]) < s:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    def points(self, u, cell=None) -> tuple:
        """(r, z) [m] at u."""
        values = self._read(np.asarray(u, dtype=np.float64), self.cell_of(u) if cell is None else cell)[0]
        return np.exp(values[..., _LNR]), values[..., _Z]

    def marks(self, u, angle, cell=None) -> np.ndarray:
        """(n, 4) distance along the outline s [m], angle, distance from the axis r [m], dr / ds of places (n,)."""
        u = np.asarray(u, dtype=np.float64)
        values, slopes = self._read(u, self.cell_of(u) if cell is None else cell)
        return np.stack([values[:, _S], np.asarray(angle, dtype=np.float64), np.exp(values[:, _LNR]),
                         slopes[:, _LNR]], axis=1)

    def widens_from(self, end) -> bool:
        """The film does not go inwards from its first (0) or last (1) edge line: it ends there around a post."""
        slope = self.marks(self.u[[-1 if end else 0]], [0.0])[0, 3]
        return bool((-slope if end else slope) > -1e-6)

    def crease_at(self, u) -> int | None:
        """Number of the crease at u, None beside them."""
        found = np.flatnonzero(self.u[self.crease_knots] == u)
        return int(found[0]) if len(found) else None

    # ---- rings that hold a vortex ----
    def curve(self, core, current=0, sense=1) -> dict:
        """Along the outline at the knots, both sides of a crease, without the edge lines: s, r, z, thickness, mass,
        energy [J], slope [J/m]."""
        first, last = (0 if self.poles[0] else 1), len(self.u) - (0 if self.poles[1] else 1)
        knots = np.arange(first, last)
        double = np.isin(knots, self.crease_knots)
        u = np.repeat(self.u[knots], 1 + double)
        cell = np.minimum(np.repeat(knots, 1 + double), len(self.width) - 1)
        starts = np.flatnonzero(np.diff(u, prepend=-1.0) == 0.0) - 1
        cell[starts] -= 1
        energy, slope, values = self.alone(u, core, current, sense, cell)
        return {'u': u, 'cell': cell, 's': values[:, _S], 'r': np.exp(values[:, _LNR]), 'z': values[:, _Z],
                'thickness': values[:, _H], 'mass': values[:, _D], 'energy': energy, 'slope': slope}

    def rings(self, core, heat, current=0, sense=1) -> list:
        """[Ring] of one sense, deepest first (module header); heat(u) -> k_B T [J] of the film there."""
        line = self.curve(core, current, sense)
        places = self._turning_points(line, core, current, sense)
        kinds, us = [kind for kind, _, _ in places], np.array([u for _, u, _ in places])
        heights = np.array([height for _, _, height in places])
        # merge what is shallower than a kT or a ripple of the mesh, the shallowest first
        while True:
            lows = [k for k, kind in enumerate(kinds) if kind == 'min']
            depths = []
            for k in lows:
                sides = [heights[k + step] - heights[k] for step in (-1, 1)
                         if 0 <= k + step < len(kinds) and (0 < k + step < len(kinds) - 1 or kinds[k + step] != 'max')]
                depths.append(min(sides, default=math.inf))
            if not lows:
                return []
            floor = RIPPLE * float(np.abs(line['energy']).max())
            if min(depths) == math.inf and heights.max() - heights.min() < max(HOLLOW * heat(us[lows[0]]), floor) and (
                    heights.min() > -math.inf):
                return []                                        # an even film on a sphere: alike everywhere
            weakest = int(np.argmin(depths))
            k = lows[weakest]
            if depths[weakest] >= max(HOLLOW * heat(us[k]), floor):
                break
            step = min((step for step in (-1, 1) if 0 <= k + step < len(kinds)), key=lambda step: heights[k + step])
            gone = sorted((k, k + step))
            kinds = [kind for i, kind in enumerate(kinds) if i not in gone]
            us, heights = np.delete(us, gone), np.delete(heights, gone)
        found = []
        for k in (k for k, kind in enumerate(kinds) if kind == 'min'):
            exits = []
            for step in (-1, 1):
                top, i = -math.inf, k + step
                while 0 <= i < len(kinds):
                    if kinds[i] == 'max':
                        top = max(top, heights[i]) if i not in (0, len(kinds) - 1) else math.inf  # pole: no way
                        if top == heights[i]:
                            at = us[i]
                    elif heights[i] <= heights[k]:
                        break
                    i += step
                if 0 <= i < len(kinds) and top < math.inf:
                    exits.append((top - heights[k], float(at), i))
            found.append(Ring(float(us[k]), float(heights[k]), exits, k))
        order = sorted(found, key=lambda ring: -ring.barrier)
        names = {ring.number: place + 1 for place, ring in enumerate(order)}
        for ring in order:
            self._describe(ring, kinds, names, line, core, current, sense)
        return order

    def _turning_points(self, line, core, current, sense) -> list:
        """[('min' | 'max' | 'edge', u, W)] along the outline, minima and the rest in turn, an end of the film first and
        last (an edge line: W = -inf)."""
        from scipy.optimize import brentq
        u, slope, result = line['u'], line['slope'], []
        if not self.poles[0]:
            result.append(('edge', float(self.u[0]), -math.inf))
        signs = np.sign(slope)
        if self.poles[0]:
            result.append(('max' if signs[1] < 0.0 else 'min', float(u[0]), float(line['energy'][0])))
            signs[0] = signs[1]
        if self.poles[1]:
            signs[-1] = signs[-2]
        for k in np.flatnonzero(signs[1:] != signs[:-1]):
            if u[k + 1] == u[k]:                       # a crease
                place, height = float(u[k]), float(line['energy'][k])
            else:
                cell = np.array(int(line['cell'][k]))
                place = brentq(lambda at: float(self.alone(np.array(at), core, current, sense, cell)[1]),
                               float(u[k]), float(u[k + 1]), xtol=1e-12)
                height = float(self.alone(np.array(place), core, current, sense, cell)[0])
            result.append(('min' if slope[k] < 0.0 else 'max', place, height))
        if self.poles[1]:
            result.append(('min' if signs[-1] < 0.0 else 'max', float(u[-1]), float(line['energy'][-1])))
        else:
            result.append(('edge', float(self.u[-1]), -math.inf))
        return result

    def _describe(self, ring, kinds, names, line, core, current, sense) -> None:
        """Fill in what the table says of a Ring."""
        values = self._read(np.array(ring.u), self.cell_of(np.array(ring.u)))[0]
        ring.radius, ring.height = float(np.exp(values[_LNR])), float(values[_Z])
        ring.arc, ring.thickness, ring.mass = (float(values[column]) for column in (_S, _H, _D))
        ring.point = (self.poles[0] and ring.u == self.u[0]) or (self.poles[1] and ring.u == self.u[-1])
        if ring.point:
            ring.radius = 0.0
        crease = self.crease_at(ring.u)
        ring.turn = None if crease is None else float(self.bends[crease])
        if crease is None:
            step = 1e-3 * min(1.0, float(self.u[-1] - ring.u) or 1.0, float(ring.u - self.u[0]) or 1.0)
            if not ring.point:
                ahead, behind = (float(self.alone(np.array(ring.u + side * step), core, current, sense)[1])
                                 for side in (1.0, -1.0))
                ring.curvature = (ahead - behind) / (2.0 * step * ring.radius)
            else:
                inside = np.argmin(np.abs(line['r'] - 1e-2 * line['r'].max()))
                ring.curvature = float(abs(line['slope'][inside]) / line['r'][inside])
        if not ring.exits:
            return
        depth, at, beyond = min(ring.exits)
        ring.pass_u = at
        ring.pass_radius, ring.pass_height = (float(value) for value in self.points(np.array(at)))
        ring.way_out = (f'trap {names[beyond]}' if kinds[beyond] == 'min' else f'edge {1 if beyond == 0 else 2}')
        low, high = sorted((ring.u, at))
        between = (line['u'] >= low) & (line['u'] <= high)
        ring.steepest = float(np.abs(line['slope'][between]).max())
        if crease is not None:
            ring.arrival = self._arrival(line, ring.u, at)

    def _arrival(self, line, bottom, top) -> float:
        """int ds D / |dE/ds| [kg s .. / friction kappa] from halfway to the pass down to the bottom of a crease
        valley."""
        middle = self.at_arc(0.5 * (float(self.arc(np.array(bottom))) + float(self.arc(np.array(top)))))
        low, high = sorted((bottom, middle))
        inside = np.flatnonzero((line['u'] >= low) & (line['u'] <= high))
        inside = inside[1:] if bottom < top else inside[:-1]             # a crease is there twice: the side of the way
        rate = line['mass'][inside] / np.maximum(np.abs(line['slope'][inside]), 1e-300)
        return float(np.trapezoid(rate, line['s'][inside]))

    def escape_time(self, ring, heat, friction, core, current=0, sense=1) -> float:
        """ln of the mean time [s] until heat lifts a vortex out of a ring (module header)."""
        line = self.curve(core, current, sense)
        u, s, w = line['u'], line['s'], (line['energy'] - ring.energy) / heat
        room, drift = 2.0 * math.pi * line['r'], heat * friction / (CIRCULATION_QUANTUM * line['mass'])
        tops = sorted(at for _, at, _ in ring.exits)
        low = max((at for at in tops if at < ring.u), default=-math.inf)
        high = min((at for at in tops if at > ring.u), default=math.inf)
        valley = (u >= low) & (u <= high)
        states = np.trapezoid((room * np.exp(-np.maximum(w, 0.0)))[valley], s[valley])
        rates = []
        for depth, at, _ in ring.exits:
            barrier = depth / heat
            if at < ring.u:
                way = u <= ring.u
                stop = np.flatnonzero(way & (u < at) & (w < 0.0))
                way &= u >= (u[stop[-1]] if len(stop) else -math.inf)
            else:
                way = u >= ring.u
                stop = np.flatnonzero(way & (u > at) & (w < 0.0))
                way &= u <= (u[stop[0]] if len(stop) else math.inf)
            resistance = np.trapezoid((np.exp(np.minimum(w - barrier, 0.0)) / (room * drift))[way], s[way])
            rates.append(-barrier - math.log(states * resistance))
        return -float(np.logaddexp.reduce(rates))


@dataclass(eq=False)
class RoundState:
    """Vortices at one instant: energy [J], along, around (n,) dE/ds and dE/(r dphi) [J/m] of each, r [m], values (n, 7)
    of the table."""
    energy: float
    along: np.ndarray
    around: np.ndarray
    r: np.ndarray
    values: np.ndarray

    @property
    def mass(self) -> np.ndarray:
        return self.values[:, _D]

    def flow(self, quanta) -> np.ndarray:
        """(n, 2) velocity [m/s] (along s, around phi) of the superfluid that carries each vortex (module header)."""
        return np.stack([-self.around, self.along], axis=1) / (CIRCULATION_QUANTUM * quanta * self.mass)[:, None]


@dataclass(eq=False)
class Ring:
    """A ring around the axis on which one vortex has its lowest energy: u, energy [J], exits [(barrier [J], u of the
    pass, turning point beyond)], number of its turning point; the rest as in the columns of the trap_table. curvature
    [J/m^2] across it, None at a crease with its turn [deg]; arrival: `RoundFilm._arrival`; point: it lies on the
    axis."""
    u: float
    energy: float
    exits: list
    number: int
    radius: float = math.nan
    height: float = math.nan
    arc: float = math.nan
    thickness: float = math.nan
    mass: float = math.nan
    turn: float = None
    curvature: float = None
    pass_u: float = math.nan
    pass_radius: float = math.nan
    pass_height: float = math.nan
    way_out: str = ''
    steepest: float = math.nan
    arrival: float = math.nan
    point: bool = False

    @property
    def barrier(self) -> float:
        return min((depth for depth, _, _ in self.exits), default=math.inf)

    def settling_time(self, friction) -> float | None:
        if not friction:
            return None
        if self.turn is not None:
            return CIRCULATION_QUANTUM * self.arrival / friction
        return CIRCULATION_QUANTUM * self.mass / (friction * self.curvature)

    def regime(self, heat, friction) -> str:
        """'' where a time can be given, else why not."""
        if not friction:
            return 'no_friction_given' if friction is None else 'no_friction'
        if not heat > 0.0:
            return 'no_temperature'
        return 'too_shallow' if self.barrier < SHALLOW * heat else ''
