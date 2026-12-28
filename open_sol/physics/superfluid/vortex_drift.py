"""Film in motion as its vortices feel it (runs in time): the velocity that waves, light and heat give each vortex, read
from the thickness and the velocity potential of the moment by a fit over several elements. Host numpy."""
# Vortex i on a film at rest: vortex_flow.py, with D_rest = rho_s d at rest and its slope. In a run in time the film has
# D = D_rest (1 + e) and the flow v0 + grad phi, v0 that of the vortices on the film at rest. As div(D_rest v0) = 0,
# what the film answers to v0 near a vortex (faster than any wave of that size) obeys
#   div(D grad phi) = -D_rest v0 . grad e,  that is  lap phi + grad ln D . grad phi = -v0 . g,  g = grad ln(D / D_rest):
# only the slope that the film has on top of the one at rest enters, nothing of grad D_rest counts twice. With
# q = kappa n_i / (4 pi), y = x - x_i and v0 = 2 q z x y / y^2 the solution is phi = phi_s + a smooth part r,
#   phi_s = q ln(|y| / l) (z x g) . y,   the mean of grad phi_s over a circle is q (ln(|y| / l) + 1/2) z x g.
# The energy of the flow outside a hollow core a0 changes by dE = (1/2) int D_rest e v0^2, and x_i' = -z x grad_i E /
# (kappa n_i D). In the middle of a disk of radius R with an even slope this is x_i' = q ln(a0 / R) z x g, while
# grad r = -q (ln(R / l) + 1) z x g. So, for any length l,
#   g_i = grad r(x_i) + q (ln(a0 / l) + 1) z x g.
# Beside an edge at the distance s, straight and closed for the flow, the same with the image -n_i at x_m, y' = x - x_m,
# w = z x g, t the unit vector z x (into the film):
#   phi_s = q [ln(|y| / l) w . y - ln(|y'| / l) w . y' - 2 s (w . t) angle(y')],
# lets no flow through the edge; its image part has the slope -q (ln(2 s / l) + 1) w at x_i, so that
#   g_i = grad r(x_i) + q ln(a0 / (2 s)) w.
# No mesh shows an image nearer than an element, so it is taken out too, by the share (1 - s^2 / b^2)^2 (b: reach of the
# fit below): far off it is smooth, the fit reads it. The same with every other vortex j within b of x_i, distance
# d: its phi_s, with n_j and image, is taken out of the fit where the film had it, by the share (1 - d^2 / b^2)^2, and
# put in where it is now. At the bisector of a sharp corner the nearest edge changes, and
# g_i jumps there. Not beside a line with a held_edge: it is open.
# A slope that stays pulls at a vortex by about -10 q z x g. In a wave of the number k this is about 10 kappa k / (4 pi
# c3) of the velocity of the liquid: 0.3 % for k = 1e5 1/m on a 10 nm film, more in shorter waves.
#
# What the mesh gives is phi_h with two faults.
# (1) The capped flow of FlowSolution.velocity has a divergence on the mesh. Where the film is thicker than at rest that
# is a source: phi_h has (1 - D_rest / D)(x_i) chi beside the vortex,
#   int D_rest grad chi . grad w = -int D_rest v0 . grad w for every w   (chi = 0 without a mesh),
# a slope of about kappa e / (2 pi h) at random, h the element: it grows on a finer mesh. chi is solved once per step of
# the film and taken out.
# (2) The core and the elements beside it change grad phi_s by h^2 / y^2 of it, with a zero mean over circles. Therefore
# grad r, g and D_rest / D are not read at the vortex but from a polynomial (DEGREES) fitted to their values at the
# quadrature points within the reach b, with the weights (1 - y^2 / b^2)^2 y^2 / (y^2 + (HOLLOW h)^2),
#   b = REACH h (l / (COARSE h))^(1/4),   l^2 = area of the film.
# h is a mean over the elements around the place (PlaceFit.size): with that of the element itself g_i would jump by 1 to
# 3 % at every element the vortex enters, and the mover (vortex_motion) needs 20 to 40 tries to get past.
# It shrinks with h, but slower: this fault, (h / b)^2, and what the polynomial misses, (k b)^5, both fall on a finer
# mesh.
# Points behind an edge line are left out. Beside an edge the fit is one-sided: where its weights would add up to more
# than MOST_WEIGHT (errors grow with that) the degree is lowered.
# Drift by a tilt, a wave and a spot 0.3 R wide against the energy integral on a disk and on a square, rms: 0.4..1 % at
# h = R / 7, 0.1..0.5 % at R / 14, 0.06..0.3 % at R / 28, also at 0.002 R from the edge (without the image 15..27 %
# there). Read at the vortex itself it is off by 2..3 % at R / 7 and 7..15 % at R / 30.
# Two vortices in the middle part of the disk, 0.05..2 elements apart, against the drift by the film: 0.4..0.9 % (same
# sense) and 0.6..2 % (opposite) at R / 7, 0.2..0.6 % and 0.3..1.4 % at R / 14, without the neighbour's part 13..39 % at
# 0.05 elements. That would be up to 0.14 |g| h of the speed kappa / (2 pi d) that they give each other.
#
# The dipole e = -v0 . grad phi / c3^2 that the drift makes in the film travels with the vortex: its slope has a zero
# mean over circles, it does not pull. The velocity g_i moves the vortex and is that of the work in the ledger
# (vortex_motion).
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_flow import turned

REACH, COARSE = 3.0, 10.0      # reach of the fit / element size at sqrt(film area) = COARSE elements
BLUR = 1.5                     # x element size: how far from its middle an element counts for the size at a place
HOLLOW = 0.5                   # x element size: the fit hardly sees what lies closer to a vortex
DEGREES = (4, 2, 1, 0)
MOST_WEIGHT = 6.0              # sum of |weights| of a fit


def _powers(places, degree) -> np.ndarray:
    """(n, terms) products of powers of places (n, 2) up to the degree, the constant first."""
    x, y = ([values ** power for power in range(degree + 1)] for values in places.T)
    return np.stack([x[total - own] * y[own] for total in range(degree + 1) for own in range(total + 1)], axis=1)


def _share(distances, reach) -> np.ndarray:
    """1 at 0, falls smoothly to 0 at the reach."""
    return np.maximum(1.0 - (distances / reach) ** 2, 0.0) ** 2


class PlaceFit:
    """Weights that turn values at the quadrature points of a film into the value of a fit at a place. sizes (m,) [m] of
    the elements; held (n_dofs,) bool: film dofs of held_edge features."""

    def __init__(self, edges, sizes, held):
        from scipy.spatial import cKDTree
        self.points = edges.space.points.reshape(-1, 2)
        self.length, self._edges = math.sqrt(float(edges.space.area)), edges
        self._open = np.array([held[own].any() for own in edges.dofs])
        self._tree, self._starts, self._ends = cKDTree(self.points), edges._starts, edges._ends
        self._sizes, self._middles = np.asarray(sizes, dtype=np.float64), edges.space.points.mean(axis=1)
        self._elements, self._widest = cKDTree(self._middles), BLUR * float(self._sizes.max())

    def walls(self, places) -> tuple:
        """((n,) [m] distance of places to the nearest edge, inf where that line is open, (n, 2) their images in it)."""
        distances, nearest, lines, _ = self._edges.nearest(places)
        return np.where(self._open[lines], math.inf, distances), 2.0 * nearest - places

    def size(self, place) -> float:
        """[m] element size at a place, a mean over the elements within BLUR x their size of it: no jump from one
        element to the next."""
        near = np.array(self._elements.query_ball_point(place, self._widest), dtype=np.int64)
        apart, sizes = ((self._middles[near] - place) ** 2).sum(axis=1), self._sizes[near]
        shares = np.maximum(1.0 - apart / (BLUR * sizes) ** 2, 0.0) ** 3
        return float(shares @ sizes / shares.sum())

    def _seen(self, place, near, reach) -> np.ndarray:
        """The points without an edge line between them and the place."""
        first, way = self._starts - place, self._ends - self._starts
        t = np.clip(-(first * way).sum(axis=1) / (way ** 2).sum(axis=1), 0.0, 1.0)
        close = ((first + t[:, None] * way) ** 2).sum(axis=1) < reach ** 2
        if not close.any():
            return near
        first, way, to = first[close], way[close], (self.points[near] - place)[:, None]
        across = to[..., 0] * way[:, 1] - to[..., 1] * way[:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            along = (first[:, 0] * way[:, 1] - first[:, 1] * way[:, 0]) / across                # share of the ray
        point, line = np.nonzero((along > 0.0) & (along < 1.0))                                   # few of them
        first, to, across = first[line], to[point, 0], across[point, line]
        beside = (first[:, 0] * to[:, 1] - first[:, 1] * to[:, 0]) / across                       # and of the segment
        behind = np.zeros(len(near), dtype=bool)
        behind[point[(beside >= 0.0) & (beside <= 1.0)]] = True
        return near[~behind]

    def weights(self, place, hollow) -> tuple:
        """(points (k,), weights (k,), reach [m]) for a place (2,) on the film; hollow (n, 2): vortices."""
        size = self.size(place)
        reach = REACH * size * (self.length / (COARSE * size)) ** 0.25
        near = self._seen(place, np.array(self._tree.query_ball_point(place, reach), dtype=np.int64), reach)
        apart = (self.points[near] - place) / reach
        shares = (1.0 - (apart ** 2).sum(axis=1)) ** 2
        for squares in ((self.points[near][:, None] - hollow) ** 2).sum(axis=-1).T:
            shares = shares * squares / (squares + (HOLLOW * size) ** 2)
        near, apart, shares = (own[shares > 0.0] for own in (near, apart, shares))              # not on top of a vortex
        for degree in DEGREES:
            values = _powers(apart, degree)
            if len(near) < 2 * values.shape[1]:
                continue
            values = values * np.sqrt(shares)[:, None]
            left, sizes, right = np.linalg.svd(values, full_matrices=False)
            if sizes[-1] < 1e-7 * sizes[0]:
                continue
            found = np.sqrt(shares) * (left @ (right[:, 0] / sizes))
            if np.abs(found).sum() <= MOST_WEIGHT:
                return near, found, reach
        raise RuntimeError(f'too few points of the film within {reach:.3g} m of a vortex to read its slope: refine the '
                           'mesh there')


class FlowDivergence:
    """grad chi of the module header, for one film at rest: mobile (m, q) D_rest [kg/m^2]."""

    def __init__(self, space, mobile):
        from ...solvers.sparse_direct import SparseDirectSolver
        parts, held = space.component_of_dof, space.held
        fixed = held.copy()
        for part in range(space.n_components):                      # chi is known up to a constant on a part without
            own = np.flatnonzero(parts == part)                     # held points
            if not held[own].any():
                fixed[own[0]] = True
        self.space, self.mobile, self._free = space, mobile, np.flatnonzero(~fixed)
        matrix = space.stiffness(mobile)[self._free][:, self._free].tocsr()
        self._factor = SparseDirectSolver(backend='cpu').factorize_host(matrix, real=True, symmetric=True,
                                                                        positive_definite=True)

    def slope(self, velocity) -> np.ndarray:
        """(m, q, 2) [m/s] for v0 (m, q, 2)."""
        load = -self.space.gradient_load(self.mobile[..., None] * velocity)
        found = np.zeros(self.space.n_dofs)
        found[self._free] = self._factor.solve_host(load[self._free])
        return self.space.gradients_at_quadrature(found)


class FilmNow:
    """Module header, for the VortexMotion of one step. flow: the FilmFlow at rest; phi (n_dofs,) [m^2/s]; change
    (n_dofs,): ln(D / D_rest); fit: PlaceFit; sources: (positions, quanta, numbers) of the vortices whose flow the film
    had in this step; unevenness (m, q, 2): FlowDivergence.slope of it; drag (n_dofs,): friction / that at rest or None;
    wall (n_dofs, 2) [m/s]: velocity of a solid that moves under the film (None: at rest): vortices and flow go against
    it. Called with (elements, reference) it gives grad phi - wall (n, 2) [m/s]
    away from vortices."""

    def __init__(self, flow, phi, change, fit, sources, unevenness, core_radius, drag=None, wall=None):
        space = flow.space
        self.flow, self._fit, self._drag, self._core = flow, fit, drag, core_radius
        self._wall = wall
        self._phi, self._slope = np.asarray(phi, dtype=np.float64), None
        self._moving = space.gradients_at_quadrature(self._phi).reshape(-1, 2)
        self._steeper = space.gradients_at_quadrature(change).reshape(-1, 2)
        self._thicker = -np.expm1(-space.values_at_quadrature(change)).ravel()                  # 1 - D_rest / D
        self._uneven = unevenness.reshape(-1, 2)
        self._places, self._quanta, numbers = sources
        self._places = np.asarray(self._places, dtype=np.float64).reshape(-1, 2)
        self._quanta = np.asarray(self._quanta, dtype=np.float64)
        self._mirrors = fit.walls(self._places)[1] if len(self._places) else self._places
        self._row = {int(number): row for row, number in enumerate(numbers)}

    def __call__(self, elements, reference) -> np.ndarray:
        if self._slope is None:
            self._slope = self.flow.nodal_slope(self._phi)
            if self._wall is not None:
                self._slope = self._slope - self._wall
        return self.flow.interpolate(self._slope, elements, reference)

    def _answer(self, points, places, mirrors, direct, image, slope) -> np.ndarray:
        """(k, 2) sum of the grad phi_s of the header at points (k, 2), slope: kappa w / (4 pi). Vortices at places
        (j, 2) count with `direct` (j,), their images at `mirrors` (j, 2) with `image` (j,)."""
        length, tiny = self._fit.length ** 2, np.finfo(np.float64).tiny                 # tiny: beside a factor 0
        apart, beyond = points[:, None] - places, points[:, None] - mirrors                             # (k, j, 2)
        squares = np.maximum((apart ** 2).sum(axis=-1), tiny)
        result = np.multiply.outer(0.5 * np.log(squares / length) @ direct, slope)
        result += np.einsum('kj,kjd->kd', (apart @ slope) / squares * direct, apart)
        if image.any():
            squares = np.maximum((beyond ** 2).sum(axis=-1), tiny)
            along = turned(places - mirrors) @ slope                                                      # 2 s (w . t)
            result -= np.multiply.outer(0.5 * np.log(squares / length) @ image, slope)
            result -= np.einsum('kj,kjd->kd', (beyond @ slope) / squares * image, beyond)
            result -= np.einsum('kj,kjd->kd', along / squares * image, turned(beyond))
        return result

    def at_vortices(self, positions, quanta, numbers, elements, reference) -> tuple:
        """((n, 2) [m/s] velocity that the film adds to vortices, (n,) friction / that at rest or None)."""
        velocity = np.empty((len(quanta), 2))
        rows = [self._row.get(int(number)) for number in numbers]        # None: born in this step, the film
        present = self._places.copy()                                                           # does not know it yet
        for index, row in enumerate(rows):
            if row is not None:
                present[row] = positions[index]
        walls, mirrors = self._fit.walls(present) if len(present) else (np.empty(0), present)
        for index, (place, row) in enumerate(zip(positions, rows)):
            near, weights, reach = self._fit.weights(place, self._places)
            slope = turned(weights @ self._steeper[near]) * CIRCULATION_QUANTUM / (4.0 * math.pi)
            read = weights @ self._moving[near] - (weights @ self._thicker[near]) * (weights @ self._uneven[near])
            direct = _share(np.linalg.norm(present - place, axis=1), reach) * self._quanta
            close = np.flatnonzero(direct)
            if len(close):                               # taken out where the film had them, put in where they are now
                direct, image = direct[close], direct[close] * _share(walls[close], reach) * (walls[close] > 0.0)
                there = self._places[close], self._mirrors[close]
                read = read - weights @ self._answer(self._fit.points[near], *there, direct, image, slope)
                others = direct if row is None else np.where(close == row, 0.0, direct)
                read = read + self._answer(place[None], present[close], mirrors[close], others, image, slope)[0]
            inside = math.log(self._core / self._fit.length) + (row is not None)
            velocity[index] = read + quanta[index] * inside * slope
        if self._wall is not None and len(quanta):
            velocity -= self.flow.interpolate(self._wall, elements, reference)
        return velocity, None if self._drag is None else self.flow.interpolate(self._drag, elements, reference)
