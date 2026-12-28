"""SurfaceFlow: the incompressible flow of point vortices, currents around edge lines and currents around handles on a film
over faces of a 3D solid (its stream function by finite elements, the logarithm at each vortex kept analytic). Host
numpy, scipy inside functions."""
# n the outward normal, D = rho_s d, quanta n_i > 0: counter-clockwise seen from outside, C_j the circulation along edge line j
# with the film on its left. The mass flux D v0 = n x G, G = grad_s psi + sum_l a_l Y_l, is free of divergence for any psi
# (Y_l: closed fields of the loops around handles, surface_loops), and
#   div_s(G / D) = kappa sum n_i delta_i,   psi constant on every edge line
# reads for test functions w that are constant (w_j) on the lines, and for the fields Y_l,
#   int (1/D) G . grad w dA = sum_j w_j C_j - kappa sum_i n_i w(x_i),
#   int (1/D) G . Y_l dA = P_l = -kappa q_l - kappa sum_i n_i (w_l(x_i) - [w_l(x_i) > 1/2]),
# q_l the quanta around loop l, w_l the function whose jump makes Y_l: 0 to 1 from the right to the left of the loop in the
# elements it passes, which lie half on either side of it. One symmetric positive definite system gives psi, its
# constants and a_l. Sum rule (w = 1 on a part): sum C_j = kappa sum n_i, so one line per part has psi = 0 and takes what is
# left; without a line sum n_i = 0 is needed (`solve(spread=True)`: the rest is spread evenly over the part).
#
# Logarithm. S_i = c_i sqrt(D) f(r / L_i) is taken out, c_i = kappa n_i sqrt(D_i) / (2 pi), r the distance in space, f(t) =
# ln t + (1 - u) / 2 + (1 - u)^2 / 4 + (1 - u)^3 / 6 with u = t^2 for t < 1, else 0 (three continuous derivatives). On a
# bent face r differs from the way on the surface by r^3 only, but not across an edge of the solid nor through a thin
# plate, so L_i ends before both: REACH x the distance to the nearest edge line, crease or face that turns away. Elements
# larger than FINENESS x max(L_i, distance) are halved (longest edge first, both sides of it) for the flow alone: image,
# creases and the far side of a plate need no formula of their own. int (1/D) grad S_i . grad w is summed over triangles
# that shrink towards x_i.
#
# Energy outside hollow cores a0, angular momentum and drift (vortex_flow header, with l = L_i exp(-11/12)):
#   E = (1/2) [sum_j psi_j C_j + sum_l a_l P_l - kappa sum_i n_i (psi - S_i + c_i sqrt(D) f(a0 / L_i))(x_i)]
#   L = int x x D v0 dA = -2 [int psi n dA - sum_j psi_j A_j] + sum_l a_l int x x (n x Y_l) dA,   A_j = (1/2) int x x dl
#   x_i' = n x grad (psi - S_i) / D_i + (kappa n_i / (4 pi)) ln(a0 / l) n x grad ln D.
# Slope of the regular part u = psi - sum S at x_i, by test functions instead of the slope in one triangle (that one is wrong by
# 0.5 % of c_i / L_i, whatever the mesh of the film: 0.2 mm/s 0.4 um from an edge, more than a vortex on a thin post drifts). With
# X_a the coordinates in the tangent plane, b_s(r) = 1 / r^2 continued smoothly to 0 inside s, and
#   w_a = X_a (b_t - b_T) / (2 pi):   int grad u . grad w_a dA = <d_a u>_t - <d_a u>_T   on a flat film,
# <..>_s the mean over the disk r < s with the weight (1 - r^2 / s^2)^2, T <= L_i, t = SOFT T. u obeys the equation above
# for w_a too, up to the logarithms' int (1/D) grad S_k . grad w_a (0 for its own on a flat even film), so with the solved u_h
#   d_a u(x_i) = <d_a u_h>_t + D_i [F(w_a) - int (1/D) grad u_h . grad w_a],   F the right-hand side:
# its error is that of u_h times that of a second smooth solution, about 100 x smaller and falling with the mesh. A smaller T
# has a larger error: the difference is velocity_error.
#
# Corners of the mesh. Where flat facets leave out the angle e the surface is the tip of a cone, which drives a vortex at the
# distance r around it with (kappa n / 4 pi) e / (2 pi - e) / r. The smooth body has the same turn spread evenly: along a
# rim with corners h apart sum_k 1 / (z - k h) - its mean = (pi / h) (cot(pi z / h) +- i) is false, z = (along, away from) the
# rim; elsewhere 1 / r - r / R^2 inside the disk pi R^2 that is the corner's share of the area. `corner_speeds`: the
# largest one of the corners around each vortex, times 1 - (1 - r^2 / t^2)^3 for r < t: the mean <..>_t of 1 / r that the slope
# above takes. It is an error, not taken off: only the drawing knows whether the
# corner is real.
# Sphere, quanta +1 and -1 at the angle g: psi = (kappa D / 2 pi) sum n_i ln|x - x_i|, E = (kappa^2 D / 2 pi) ln(2 R sin(g / 2) /
# a0), speed kappa cot(g / 2) / (4 pi R).
import math
from dataclasses import dataclass

import numpy as np

from ...fem.fixed_pattern import scatter_add
from .laws import CIRCULATION_QUANTUM
from .space import CURVED_RULE_DEGREE, FilmSpace
from .surface_loops import place_of
from .vortex_flow import UNIFORM_TOLERANCE

REACH = 0.8                    # L_i x the distance to the nearest edge line, crease or face that turns away
FINENESS = 0.25                # largest element x max(L_i, distance to the vortex)
TURNED = 0.5                   # n . n_i below, or height over the tangent plane above, this x the distance: turned away
MOST_ELEMENTS = 400_000        # of the halved mesh beyond the film's own
CLEAR = 0.8                    # largest test function of a slope x the distance to the next vortex
SUPPORTS, SOFT = (1.0, 0.7), 0.03              # its two sizes, soft core x size
SHRINKING = 24                 # halvings of the triangles around a vortex in the sum for its logarithm
_TWO_PI = 2.0 * math.pi
_TAIL = 11.0 / 12.0            # f(t) - ln t at t = 0
_HALF_CORNERS = np.array([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]], [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]],
                          [[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]], [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]])


def _basis(order, bary):
    from ...fem.assembly3d import _face_basis
    return _face_basis(order, bary.reshape(-1, 3)).reshape(bary.shape[:-1] + (3 * order,))


def _slopes(order, bary):
    from ...fem.assembly3d import _face_basis_derivatives
    values = _face_basis_derivatives(order, bary.reshape(-1, 3))
    return values.reshape(bary.shape[:-1] + values.shape[1:])


def _logarithm(squares) -> tuple:
    """(f, (df/dr) L^2 / r) of the module header at u = (r / L)^2 > 0."""
    rest = np.where(squares < 1.0, 1.0 - squares, 0.0)
    safe = np.where(squares < 1.0, squares, 1.0)
    return (0.5 * np.log(safe) + rest / 2.0 + rest ** 2 / 4.0 + rest ** 3 / 6.0,
            1.0 / safe - 1.0 - rest - rest ** 2)


class _FlowMesh:
    """Triangles of the film, those near vortices halved: parents (k,) film element and shares (k, 3, 3) barycentrics of the
    corners there, corners (k, 3) node numbers (>= n_dofs of the film: new ones)."""

    def __init__(self, loops):
        self.loops = loops
        self.parents = np.arange(loops.space.n_elements)
        self.shares = np.broadcast_to(np.eye(3), (len(self.parents), 3, 3)).copy()
        self.corners = loops.corner_dofs.copy()
        self.places = loops.nodes[:, :3].copy()
        self.n_nodes = loops.space.n_dofs

    def refine(self, positions, reaches) -> None:
        """Halve until every triangle is no larger than FINENESS x max(reach, distance) of every position."""
        from .solver_surface import _nearest_on_triangles
        own, lists = np.arange(len(self.parents)), None
        while len(own):
            places = self.places[own] if lists is None else np.array([lists[1][index] for index in own.tolist()])
            size = np.sqrt(((places - np.roll(places, 1, axis=1)) ** 2).sum(axis=-1)).max(axis=1)
            middles, too_large = places.mean(axis=1), np.zeros(len(own), dtype=bool)
            for position, reach in zip(positions, reaches):
                near = np.flatnonzero(~too_large & (size > FINENESS * np.maximum(
                    reach, np.linalg.norm(middles - position, axis=1) - size)))
                if len(near):
                    away = _nearest_on_triangles(position, places[near])[0]
                    too_large[near] = size[near] > FINENESS * np.maximum(reach, away)
            if not too_large.any():
                break
            if lists is None:
                lists = list(self.corners), list(self.places), list(self.shares), self.parents.tolist()
                edge_sides = {tuple(pair): [side for side in sides if side >= 0] for pair, sides in
                              zip(self.loops.edges.tolist(), self.loops.edge_elements.tolist())}
            own = self._halve(own[too_large], lists, edge_sides)
        if lists is not None:
            self.corners, self.places, self.shares, self.parents = map(np.array, lists)

    def _halve(self, chosen, lists, edge_sides) -> np.ndarray:
        """Halve these triangles, and what else keeps the mesh joined; returns the triangles that are new. lists: corners,
        places, shares, parents; edge_sides: node pair -> triangles."""
        limit = self.loops.space.n_elements + MOST_ELEMENTS
        corners, places, shares, parents = lists
        changed, nodes = set(), self.loops.nodes

        def longest(triangle) -> tuple:
            own = places[triangle]
            sides = [((own[(k + 1) % 3] - own[(k + 2) % 3]) ** 2).sum() for k in range(3)]
            k = max(range(3), key=lambda index: (round(sides[index] / max(sides), 9),
                                                 sorted((int(corners[triangle][(index + 1) % 3]),
                                                         int(corners[triangle][(index + 2) % 3])))))
            return k, tuple(sorted((int(corners[triangle][(k + 1) % 3]), int(corners[triangle][(k + 2) % 3]))))

        def cut(triangle, k, node) -> None:
            """Halve through corner k and the node in the middle of the side opposite to it."""
            i, j = (k + 1) % 3, (k + 2) % 3
            share = 0.5 * (shares[triangle][i] + shares[triangle][j])
            place = _basis(2, share) @ nodes[parents[triangle]]
            new = len(corners)
            for source in (corners, places, shares):
                source.append(source[triangle].copy())
                source[triangle] = source[triangle].copy()
            parents.append(parents[triangle])
            for own, corner in ((triangle, j), (new, i)):
                corners[own][corner], places[own][corner], shares[own][corner] = node, place, share
            a, b, c = (int(corners[new][j]), int(corners[triangle][i]), int(corners[new][k]))        # old j, old i, apex
            moved = edge_sides[tuple(sorted((a, c)))]
            moved[moved.index(triangle)] = new
            edge_sides.setdefault(tuple(sorted((a, node))), []).append(new)
            edge_sides.setdefault(tuple(sorted((b, node))), []).append(triangle)
            edge_sides[tuple(sorted((c, node)))] = [triangle, new]
            changed.update((triangle, new))
        for first in chosen.tolist():
            if first in changed:
                continue
            waiting = [first]
            while waiting:
                triangle = waiting[-1]
                k, side = longest(triangle)
                others = [other for other in edge_sides[side] if other != triangle]
                if others and longest(others[0])[1] != side:
                    waiting.append(others[0])
                    continue
                node, self.n_nodes = self.n_nodes, self.n_nodes + 1
                for other in [triangle, *others]:
                    cut(other, longest(other)[0], node)
                del edge_sides[side]
                if len(corners) > limit:
                    raise ValueError(f'{self.loops.name}: the flow near the vortices needs more than {MOST_ELEMENTS:,} further '
                                     'elements: move the vortices away from edges, or take fewer')
                waiting.pop()
        return np.array(sorted(changed), dtype=np.int64)

    def space(self) -> FilmSpace:
        """Quadratic FilmSpace of the triangles, the film's own geometry; dofs: `nodes` (corners), then edges."""
        from ...fem.quadrature3d import triangle_face_rule
        parent, nodes = self.loops.space, self.loops.nodes
        used, corners = np.unique(self.corners, return_inverse=True)
        corners = np.asarray(corners).reshape(-1, 3)
        pairs = np.sort(corners[:, [[0, 1], [0, 2], [1, 2]]], axis=2)
        codes, middles = np.unique(pairs[..., 0] * len(used) + pairs[..., 1], return_inverse=True)
        dofs = np.concatenate([corners, len(used) + np.asarray(middles).reshape(-1, 3)], axis=1)
        self.corner_nodes, self.edge_corners = used, np.stack([codes // len(used), codes % len(used)], axis=1)
        curved = bool(np.any(parent.curvatures))
        bary, rule = triangle_face_rule(CURVED_RULE_DEGREE if curved else 4)
        points, first, second = _mapped(nodes[self.parents], self.shares, bary[None])
        cross = np.cross(first, second)
        element = np.linalg.norm(cross, axis=-1)
        g11, g12, g22 = ((a * b).sum(axis=-1)[..., None] for a, b in ((first, first), (first, second), (second, second)))
        square = element[..., None] ** 2
        dual = np.stack([(g22 * first - g12 * second) / square, (g11 * second - g12 * first) / square], axis=2)
        local = np.concatenate([np.eye(3), 0.5 * (np.eye(3)[[0, 0, 1]] + np.eye(3)[[1, 2, 2]])])
        places = np.empty((len(used) + len(codes), 3))
        places[dofs] = _mapped(nodes[self.parents], self.shares, local[None])[0]
        # a halved triangle keeps the turning sense of its parent
        normals = cross / element[..., None] * self.loops.sides[self.parents][:, None, None]
        return FilmSpace(order=2, element_dofs=dofs, dof_entities=np.arange(len(places)), dof_points=places,
                         basis=_basis(2, bary), derivatives=_slopes(2, bary), weights=0.5 * element * rule, dual_vectors=dual,
                         points=points, normals=normals, reference_points=bary, element_entities=np.arange(len(dofs)),
                         parent_elements=self.parents)


def _softened(squares, size) -> tuple:
    """(b, db / d(r^2)) of b = 1 / r^2 at r^2 = squares, inside size continued to r = 0 with two continuous derivatives."""
    inside = squares < size ** 2
    u, safe = np.where(inside, squares / size ** 2, 1.0), np.where(inside, 1.0, squares)
    return (np.where(inside, (3.0 - 3.0 * u + u * u) / size ** 2, 1.0 / safe),
            np.where(inside, (2.0 * u - 3.0) / size ** 4, -1.0 / safe ** 2))


def _mapped(nodes, shares, bary) -> tuple:
    """(points, d/d b1, d/d b2), each (k, q, 3), of triangles (k, 6, 3) at barycentrics bary (1 | k, q, 3) of the parts whose
    corners have the barycentrics shares (k, 3, 3)."""
    inside = bary @ shares
    points = np.einsum('kqn,knc->kqc', _basis(2, inside), nodes)
    tangents = np.einsum('kqna,knc->kqac', _slopes(2, inside), nodes)                          # by (b1, b2) of the parent
    turn = np.stack([shares[:, 1] - shares[:, 0], shares[:, 2] - shares[:, 0]], axis=1)[:, :, 1:]      # (k, 2, 2)
    parts = np.einsum('kba,kqac->kqbc', turn, tangents)
    return points, parts[:, :, 0], parts[:, :, 1]


def _per_triangle(count, rows, local) -> np.ndarray:
    """(count, 6) sums of the values local (k, 6) of triangles rows (k,)."""
    return np.bincount((6 * rows[:, None] + np.arange(6)).ravel(), local.ravel(), minlength=6 * count).reshape(count, 6)


@dataclass(frozen=True, eq=False)
class SurfaceFlowSolution:
    """Flow of vortices of quanta (n,) with circulations (lines,) [m^2/s] along the edge lines (film on the left) and quanta
    loop_quanta (l,) around the loops of a SurfaceFlow; local (k, 6): psi - sum S + sum a_l w_l at the dofs of every triangle;
    constants (lines,) psi on the edge lines [kg/s]; fluxes (l,) a_l."""
    flow: object
    quanta: np.ndarray
    circulations: np.ndarray
    loop_quanta: np.ndarray
    rest: np.ndarray
    local: np.ndarray
    constants: np.ndarray
    fluxes: np.ndarray
    periods: np.ndarray           # P_l

    @property
    def elements(self) -> np.ndarray:
        """(n,) film elements of the vortices."""
        return self.flow.elements

    def velocity(self, cores) -> np.ndarray:
        """(m, q, 3) v0 [m/s] at the quadrature points of the film; within cores (n,) [m] of a vortex the flow falls as the
        square of the distance: a single vortex turns there like a solid body."""
        flow = self.flow
        gradient = flow.film_gradient(self.local)
        for index, (rows, values, slopes) in enumerate(flow.film_logarithms):
            gradient[rows] += self.quanta[index] * slopes
        velocity = np.cross(flow.space.normals.reshape(-1, 3), gradient) / flow.film_mass[:, None]
        for (rows, squares), core in zip(flow.film_distances(cores), cores):
            velocity[rows] *= np.minimum(squares / core ** 2, 1.0)[:, None]
        return velocity.reshape(flow.space.normals.shape)

    def _regular(self) -> np.ndarray:
        """psi - S_i at every vortex."""
        flow = self.flow
        values = (self.rest[flow.mesh_space.element_dofs[flow.home]] * flow.home_basis).sum(axis=1)
        return values + flow.mutual @ self.quanta

    def energy(self, core_radius) -> float:
        """Kinetic energy [J] outside hollow cores of radius a0 [m]."""
        flow, kappa = self.flow, CIRCULATION_QUANTUM
        own = kappa * self.quanta * flow.mass / _TWO_PI * _logarithm((core_radius / flow.reaches) ** 2)[0]
        return float(0.5 * (self.constants @ self.circulations + self.fluxes @ self.periods
                            - kappa * (self.quanta @ (self._regular() + own))))

    def angular_momentum(self) -> np.ndarray:
        """(3,) L [kg m^2/s], the same about every point."""
        flow, space = self.flow, self.flow.mesh_space
        psi = space.values_at_quadrature(self.rest)
        total = np.einsum('kq,kqc->c', space.weights * psi, space.normals) + self.quanta @ flow.log_moments
        if len(self.constants):
            total = total - self.constants @ np.array([line['area'] for line in flow.loops.lines])
        return -2.0 * total + self.fluxes @ flow.strip_moments

    def vortex_velocities(self, core_radius) -> tuple:
        """((n, 3) [m/s] with which the flow carries every vortex, were it free; (n,) [m/s] its error by the mesh around
        the vortex: what the smaller test functions change, and what corners of the mesh do (`corner_speeds`))."""
        flow, kappa = self.flow, CIRCULATION_QUANTUM
        surplus = kappa * np.bincount(flow.part, self.quanta, minlength=len(flow.free_lines)) / flow.part_areas
        surplus[np.array(flow.free_lines) >= 0] = 0.0                       # goes around the edge line, else spread evenly
        slopes = np.empty((len(SUPPORTS), len(self.quanta), 3))
        for index, (triangles, reads, sources, sizes, tangents) in enumerate(flow.slope_reads()):
            slopes[:, index] = (np.einsum('tkna,kn->ta', reads, self.local[triangles])
                                - np.einsum('tna,n->ta', sources, self.quanta) + surplus[flow.part[index]] * sizes) @ tangents
        slopes += np.einsum('ijc,j->ic', flow.mutual_slopes, self.quanta)
        lengths = np.log(core_radius / flow.reaches) + _TAIL
        slopes += (kappa / (2.0 * _TWO_PI) * self.quanta * lengths)[:, None] * flow.mass_slopes
        velocities = np.cross(flow.normals, slopes / flow.mass[:, None])
        return (velocities[0], np.linalg.norm(velocities[1] - velocities[0], axis=1)
                + np.abs(self.quanta) * flow.corner_speeds()[0])


class SurfaceFlow:
    """Module header: one factor for any quanta of vortices at fixed film points `spots` [(film element, barycentrics)],
    edge lines and handle loops [(elements, edges)]. mass_thickness D [kg/m^2]: film field; free_lines: per film part the edge
    line that takes what the others leave (-1: none)."""

    def __init__(self, loops, mass_thickness, spots, handles, free_lines, *, solver=None):
        self.loops, self.space, self.handles, self.free_lines = loops, loops.space, list(handles), list(free_lines)
        self.name, space = loops.name, loops.space
        thickness = np.asarray(mass_thickness, dtype=np.float64)
        if thickness.shape != (space.n_dofs,) or not (np.isfinite(thickness).all() and (thickness > 0.0).all()):
            raise ValueError(f'{self.name}: the superfluid mass per area must be > 0 at all {space.n_dofs} points of the film')
        if np.ptp(thickness) <= UNIFORM_TOLERANCE * thickness.max():
            thickness = np.full(space.n_dofs, float(thickness.mean()))
        self.film_field = thickness
        self.elements = np.array([element for element, _ in spots], dtype=np.int64)
        self.shares = np.array([share for _, share in spots]).reshape(-1, 3)
        self.positions = np.einsum('in,inc->ic', _basis(2, self.shares), loops.nodes[self.elements])
        self.part = loops.part_of_element[self.elements]
        self.normals = self._normals_at(self.elements, self.shares)
        self.reaches = np.array([self._reach(*own) for own in zip(self.elements, self.positions, self.normals)])
        self.mesh = _FlowMesh(loops)
        self.mesh.refine(self.positions, self.reaches)
        self.mesh_space = fine = self.mesh.space()
        self.n_elements = fine.n_elements
        # D and grad D at the vortices, D at the quadrature points
        self.mass, self.mass_slopes = self._mass_at(self.elements, self.shares)
        inside = fine.reference_points[None] @ self.mesh.shares
        self.root = np.sqrt(self._mass_at(np.repeat(self.mesh.parents, fine.n_points), inside.reshape(-1, 3),
                                          slopes=False)[0].reshape(fine.weights.shape))
        self.part_areas = np.bincount(loops.part_of_element, space.element_areas, minlength=space.n_components)
        self._slope_reads = self._corner_speeds = None
        self._find_homes()
        self._strips()
        self._loads()
        self._factorize(solver)
        self._read_at_film()

    def release(self) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self._factor)
        self._factor = None

    # ---- geometry ----
    def _duals(self, elements, shares) -> np.ndarray:
        """(s, 2, 3) dual vectors of film elements (s,) at barycentrics (s, 3)."""
        tangents = np.einsum('sna,snc->sac', _slopes(2, shares), self.loops.nodes[elements])
        first, second = tangents[:, 0], tangents[:, 1]
        g11, g12, g22 = ((a * b).sum(axis=1)[:, None] for a, b in ((first, first), (first, second), (second, second)))
        size = g11 * g22 - g12 ** 2
        return np.stack([(g22 * first - g12 * second) / size, (g11 * second - g12 * first) / size], axis=1)

    def _normals_at(self, elements, shares) -> np.ndarray:
        tangents = np.einsum('sna,snc->sac', _slopes(2, shares), self.loops.nodes[elements])
        cross = np.cross(tangents[:, 0], tangents[:, 1]) * self.loops.sides[elements][:, None]
        return cross / np.linalg.norm(cross, axis=1, keepdims=True)

    def _mass_at(self, elements, shares, slopes=True) -> tuple:
        """(D (s,), grad D (s, 3) or None) of film elements at barycentrics (s, 3)."""
        local = self.film_field[self.space.element_dofs[elements]]
        values = (_basis(self.space.order, shares) * local).sum(axis=1)
        if not slopes:
            return values, None
        parts = np.einsum('sna,sn->sa', _slopes(self.space.order, shares), local)
        return values, np.einsum('sa,sac->sc', parts, self._duals(elements, shares))

    def _reach(self, element, position, normal) -> float:
        """L_i of the module header."""
        from .solver_surface import _nearest_on_triangles
        loops, space = self.loops, self.space
        corners = loops.nodes[:, :3]
        apart = np.einsum('mn,mnc->mc', _basis(2, _nearest_on_triangles(position, corners)[1]), loops.nodes) - position
        distance = np.linalg.norm(apart, axis=1)
        # another sheet above or below; elements that touch the vortex's own belong to its own sheet
        beside = np.isin(loops.corner_dofs, loops.corner_dofs[element]).any(axis=1)
        turned = ((space.normals.mean(axis=1) @ normal < TURNED)
                  | ~beside & (np.abs(apart @ normal) > TURNED * distance))
        reach = min(distance[turned].min(initial=math.inf), 0.5 * math.sqrt(space.area))
        reach = min(reach, loops.distance_to(position, loops.creases), loops.distance_to(position, loops.rims))
        if not reach > 0.0:
            raise ValueError(f'{self.name}: a vortex lies exactly on an edge of the film or of the solid at {place_of(position)}: '
                             'move it')
        return REACH * reach

    def corner_speeds(self) -> tuple:
        """Per vortex of one quantum (false speed [m/s] by a corner of the mesh (module header), distance [m] of that corner,
        angle [rad] missing there)."""
        if self._corner_speeds is None:
            loops, found = self.loops, np.zeros((3, len(self.elements)))
            missing, areas, along = loops.corner_tips() if len(self.elements) else (None,) * 3
            supports = self._supports() if len(self.elements) else ()
            for index, (element, position) in enumerate(zip(self.elements, self.positions)):
                beside = np.isin(loops.corner_dofs, loops.corner_dofs[element]).any(axis=1)
                nodes = np.unique(loops.corner_dofs[beside])
                away = position - loops.space.dof_points[nodes]
                distance = np.maximum(np.linalg.norm(away, axis=1), 1e-30)
                spacing = np.linalg.norm(along[nodes], axis=1)
                fields = np.maximum(1.0 / distance - math.pi * distance / areas[nodes], 0.0)
                rim = spacing > 0.0
                x = (away[rim] * along[nodes[rim]]).sum(axis=1) / spacing[rim]
                z = math.pi / spacing[rim] * (x + 1j * np.sqrt(np.maximum(distance[rim] ** 2 - x * x, 0.0)))
                turn = np.exp(2j * z)                                                       # cot z + i = 2 i turn / (turn - 1)
                fields[rim] = np.minimum(2.0 * math.pi / spacing[rim] * np.abs(turn) / np.abs(turn - 1.0),
                                         1.0 / distance[rim])
                seen = 1.0 - np.maximum(1.0 - (distance / (SOFT * supports[index])) ** 2, 0.0) ** 3
                speeds = (CIRCULATION_QUANTUM / (2.0 * _TWO_PI) * fields * seen
                          * np.abs(missing[nodes] / (_TWO_PI - missing[nodes])))
                worst = int(np.argmax(speeds))
                found[:, index] = speeds[worst], distance[worst], missing[nodes[worst]]
            self._corner_speeds = tuple(found)
        return self._corner_speeds

    def _find_homes(self) -> None:
        """The triangle that holds every vortex and what a read there needs."""
        count = len(self.elements)
        self.home = np.empty(count, dtype=np.int64)
        shares = np.empty((count, 3))
        for index, (element, share) in enumerate(zip(self.elements, self.shares)):
            inside = np.flatnonzero(self.mesh.parents == element)
            own = np.linalg.solve(self.mesh.shares[inside].transpose(0, 2, 1), np.broadcast_to(share[:, None], (len(inside), 3, 1)))
            best = int(np.argmax(own[:, :, 0].min(axis=1)))
            self.home[index], shares[index] = inside[best], own[best, :, 0]
        self.home_basis = _basis(2, shares)

    def _slopes_in(self, triangles, shares, duals) -> np.ndarray:
        """(s, 6, 3) surface gradients of the shape functions of triangles (s,) at their barycentrics (s, 3), duals: those of
        the film elements there."""
        own = self.mesh.shares[triangles]
        turn = np.stack([own[:, 1] - own[:, 0], own[:, 2] - own[:, 0]], axis=1)[:, :, 1:]       # d (b1, b2)_film / d (b1, b2)
        a, b, c, d = turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1]
        inverse = np.stack([np.stack([d, -b], axis=1), np.stack([-c, a], axis=1)], axis=1) / (a * d - b * c)[:, None, None]
        return np.einsum('sna,sba,sbc->snc', _slopes(2, shares), inverse, duals)

    def _strips(self) -> None:
        """Per loop around a handle: its triangles and the values of w_l at their dofs, P_l per quantum of every vortex."""
        loops, shares, nodes = self.loops, self.mesh.shares, _basis(1, np.concatenate([
            np.eye(3), 0.5 * (np.eye(3)[[0, 0, 1]] + np.eye(3)[[1, 2, 2]])]))
        self.strips, self.strip_moments = [], np.zeros((len(self.handles), 3))
        self.passed = np.zeros((len(self.handles), len(self.elements)))
        fine = self.mesh_space
        children = np.argsort(self.mesh.parents, kind='stable')
        starts = np.searchsorted(self.mesh.parents[children], np.arange(self.space.n_elements + 1))
        for number, (elements, edges) in enumerate(self.handles):
            rows, values = [], []
            for element, entered, left in zip(elements.tolist(), np.roll(edges, 1).tolist(), edges.tolist()):
                ends = [set(loops.edges[edge].tolist()) for edge in (entered, left)]
                corner = int(np.flatnonzero(loops.corner_dofs[element] == (ends[0] & ends[1]).pop())[0])
                # y > 0 on the way out: its higher node lies on the left of the loop
                side = loops._left[left, 0 if loops.edge_elements[left, 0] == element else 1]
                on_left = (loops.edges[left, 1] == loops.corner_dofs[element, corner]) == (side > 0)
                own = children[starts[element]:starts[element + 1]]
                share = (nodes @ shares[own])[..., corner]                      # (children, 6)
                rows.append(own)
                values.append(share if on_left else 1.0 - share)
                for index in np.flatnonzero(self.elements == element):
                    there = self.shares[index, corner] if on_left else 1.0 - self.shares[index, corner]
                    self.passed[number, index] += there - (there > 0.5)
            rows, values = np.concatenate(rows), np.concatenate(values)
            self.strips.append((rows, values))
            gradient = np.einsum('kn,qna,kqac->kqc', values, fine._derivatives, fine._dual[rows])
            flux = np.cross(fine.normals[rows], gradient)
            self.strip_moments[number] = np.einsum('kq,kqc->c', fine.weights[rows], np.cross(fine.points[rows], flux))

    # ---- logarithms ----
    def _shrinking(self, index) -> tuple:
        """Triangles (triangle of the mesh, barycentrics (3, 3) of corners there) around vortex `index` within its reach,
        none larger than its distance except the last ones around the vortex."""
        from .solver_surface import _nearest_on_triangles
        position, places = self.positions[index], self.mesh.places
        size = np.sqrt(((places - np.roll(places, 1, axis=1)) ** 2).sum(axis=-1)).max(axis=1)
        rough = np.linalg.norm(places.mean(axis=1) - position, axis=1)
        own = np.flatnonzero(rough < 1.1 * self.reaches[index] + size)
        away = _nearest_on_triangles(position, places[own])[0]
        own = own[away < 1.1 * self.reaches[index]]
        shares = np.broadcast_to(np.eye(3), (len(own), 3, 3))
        done_rows, done_shares = [], []
        for level in range(SHRINKING + 1):
            corners = np.einsum('kpn,knc->kpc', _basis(2, shares @ self.mesh.shares[own]),
                                self.loops.nodes[self.mesh.parents[own]])
            size = np.sqrt(((corners - np.roll(corners, 1, axis=1)) ** 2).sum(axis=-1)).max(axis=1)
            near = size > _nearest_on_triangles(position, corners)[0]
            if level == SHRINKING:
                near[:] = False
            done_rows.append(own[~near])
            done_shares.append(shares[~near])
            if not near.any():
                break
            own = np.repeat(own[near], 4)
            shares = (_HALF_CORNERS[None] @ shares[near][:, None]).reshape(-1, 3, 3)
        return np.concatenate(done_rows), np.concatenate(done_shares)

    def _points_around(self, index) -> tuple:
        """Quadrature points of the shrinking triangles around vortex `index`: triangles (s,), barycentrics (s, 3) in them and
        in their film elements, places (s, 3) [m], weights (s,) [m^2], normals (s, 3)."""
        from ...fem.quadrature3d import triangle_face_rule
        bary, rule = triangle_face_rule(CURVED_RULE_DEGREE)
        rows, shares = self._shrinking(index)
        triangles, parents = np.repeat(rows, len(bary)), self.mesh.parents[rows]
        places, first, second = _mapped(self.loops.nodes[parents], shares @ self.mesh.shares[rows], bary[None])
        cross = np.cross(first, second)
        sizes = np.linalg.norm(cross, axis=-1)
        inner = (bary[None] @ shares).reshape(-1, 3)
        normals = cross / sizes[..., None] * self.loops.sides[parents][:, None, None]
        return (triangles, inner, np.einsum('sp,spn->sn', inner, self.mesh.shares[triangles]), places.reshape(-1, 3),
                (0.5 * sizes * rule).ravel(), normals.reshape(-1, 3))

    def _logarithm_at(self, index, elements, shares, places) -> tuple:
        """(S_i, grad_s S_i) per quantum at places (s, 3) in film elements (s,)."""
        apart = places - self.positions[index]
        squares = np.maximum((apart ** 2).sum(axis=1), 1e-30 * self.reaches[index] ** 2)
        value, slope = _logarithm(squares / self.reaches[index] ** 2)
        mass, mass_slope = self._mass_at(elements, shares)
        duals, root = self._duals(elements, shares), np.sqrt(mass)
        tangents = np.einsum('sna,snc->sac', _slopes(2, shares), self.loops.nodes[elements])
        along = np.einsum('sac,sc->sa', tangents, apart)                        # tangent part of x - x_i
        scale = CIRCULATION_QUANTUM * math.sqrt(self.mass[index]) / _TWO_PI
        gradient = ((root * slope / self.reaches[index] ** 2)[:, None] * np.einsum('sa,sac->sc', along, duals)
                    + (value / (2.0 * root))[:, None] * mass_slope)
        return scale * root * value, scale * gradient, mass

    def _loads(self) -> None:
        """Per vortex and quantum: triangles and int (1/D) grad S_i . grad N_n there, int S_i n dA; what the logarithms give
        at the other vortices."""
        count = len(self.elements)
        self.log_loads, self.log_moments = [], np.zeros((count, 3))
        self.mutual, self.mutual_slopes = np.zeros((count, count)), np.zeros((count, count, 3))
        for index in range(count):
            triangles, inner, outer, places, weights, normals = self._points_around(index)
            elements = self.mesh.parents[triangles]
            values, gradient, mass = self._logarithm_at(index, elements, outer, places)
            slopes = self._slopes_in(triangles, inner, self._duals(elements, outer))
            local = np.einsum('snc,sc->sn', slopes, gradient) * (weights / mass)[:, None]
            used, at = np.unique(triangles, return_inverse=True)
            self.log_loads.append((used, np.stack([np.bincount(at, local[:, n], minlength=len(used)) for n in range(6)], axis=1)))
            self.log_moments[index] = (values * weights) @ normals
            others = np.flatnonzero((np.arange(count) != index)
                                    & (np.linalg.norm(self.positions - self.positions[index], axis=1) < self.reaches[index]))
            if len(others):
                self.mutual[others, index], self.mutual_slopes[others, index], _ = self._logarithm_at(
                    index, self.elements[others], self.shares[others], self.positions[others])

    # ---- slopes at the vortices ----
    def _supports(self) -> np.ndarray:
        """(n,) [m] radius of the largest test function of the slope at every vortex."""
        apart = np.linalg.norm(self.positions[:, None] - self.positions, axis=-1)
        np.fill_diagonal(apart, np.inf)
        return np.minimum(self.reaches, CLEAR * apart.min(axis=1))

    def slope_reads(self) -> list:
        """Per vortex what gives grad (psi - sum S) there (module header "Slope") with test functions of the reaches
        SUPPORTS x the largest: triangles (k,), weights (2, k, 6, 2) of psi - sum S at their dofs, (2, n, 2) of the quanta
        behind the other terms, (2, 2) of an even source, tangents (2, 3)."""
        if self._slope_reads is None:
            self._slope_reads = [self._slope_read(index, reach) for index, reach in enumerate(
                self._supports() if len(self.elements) else ())]
        return self._slope_reads

    def _slope_read(self, index, reach) -> tuple:
        normal, apart = self.normals[index], np.linalg.norm(self.positions - self.positions[index], axis=1)
        tangents = np.linalg.svd(normal[None])[2][1:]
        around = self._points_around(index)
        near = ((around[3] - self.positions[index]) ** 2).sum(axis=1) < reach ** 2
        triangles, within, on_film, places, weights, facing = (values[near] for values in around)
        away = places - self.positions[index]
        elements, squares, along = self.mesh.parents[triangles], (away ** 2).sum(axis=1), away @ tangents.T
        slopes = self._slopes_in(triangles, within, self._duals(elements, on_film))
        scale = weights * self.mass[index] / self._mass_at(elements, on_film, slopes=False)[0]
        # the tangent plane: d x / d (its coordinates), area there
        upright = facing @ normal
        steps = tangents - (facing @ tangents.T / upright[:, None])[..., None] * normal
        level = weights * upright
        gradients = {other: self._logarithm_at(other, elements, on_film, places)[1] for other, far in enumerate(apart)
                     if other == index or far < reach + self.reaches[other]}
        # what a flat even film has at the same r and angle, but for the test function: r dr d(angle), d S_i / d r and cos, sin
        flat = np.linalg.norm(along, axis=1)
        even = (level * np.einsum('sc,sac,sa->s', away, steps, along) / flat ** 3 * np.sqrt(squares)
                * CIRCULATION_QUANTUM * self.mass[index] / _TWO_PI
                * _logarithm(squares / self.reaches[index] ** 2)[1] / self.reaches[index] ** 2)[:, None] * along
        used, at = np.unique(triangles, return_inverse=True)
        reads, sources, sizes = [], np.zeros((len(SUPPORTS), len(self.elements), 2)), []
        for number, outer in enumerate(reach * np.array(SUPPORTS)):
            inner = SOFT * outer
            (small, small_slope), (large, large_slope) = _softened(squares, inner), _softened(squares, outer)
            factor, factor_slope = (small - large) / _TWO_PI, (small_slope - large_slope) / _TWO_PI
            # grad w_a but for a part along the normal
            test = factor[:, None, None] * tangents + 2.0 * (factor_slope[:, None] * along)[..., None] * away[:, None]
            core = np.where(squares < inner ** 2, (1.0 - squares / inner ** 2) ** 2, 0.0) * level
            local = np.einsum('snc,sac->sna', slopes, steps * (core / core.sum())[:, None, None]
                              - test * scale[:, None, None])
            reads.append(np.stack([_per_triangle(len(used), at, local[..., a]) for a in range(2)], axis=-1))
            for other, gradient in gradients.items():
                sources[number, other] = np.einsum('s,sc,sac->a', scale, gradient, test)
            sources[number, index] -= (factor + 2.0 * squares * factor_slope) @ even              # the sum of this is 0
            sizes.append(self.mass[index] * (weights * factor) @ along)
        return used, np.stack(reads), sources, np.stack(sizes), tangents

    # ---- the system ----
    def _factorize(self, solver) -> None:
        import scipy.sparse
        from ...solvers.sparse_direct import SparseDirectSolver
        fine, loops, count = self.mesh_space, self.loops, self.mesh_space.n_dofs
        blocks = fine.stiffness_blocks(1.0 / self.root ** 2)
        self._blocks = blocks.reshape(-1, 6, 6)
        self.stiffness = fine._matrix(blocks)
        line, first = np.full(count, -1, dtype=np.int64), len(self.mesh.corner_nodes)
        given = self.mesh.corner_nodes
        old = given < self.space.n_dofs
        line[:first][old] = loops.line_of_node[given[old]]
        if loops.lines:
            self._lines_of_new_nodes(line, first)
        # one unknown per free dof, per edge line that is not at 0; a part without a line: one dof at 0
        unknown = np.full(count, -1, dtype=np.int64)
        free = line < 0
        for part in np.flatnonzero(np.array(self.free_lines) < 0):
            free[fine.element_dofs[np.flatnonzero(loops.part_of_element[self.mesh.parents] == part)[0], 0]] = False
        unknown[free] = np.arange(int(free.sum()))
        number = np.full(len(loops.lines), -1, dtype=np.int64)
        held = np.array([index not in self.free_lines for index in range(len(loops.lines))], dtype=bool)
        number[held] = int(free.sum()) + np.arange(int(held.sum()))
        self._line_unknowns = number
        on_line = line >= 0
        unknown[on_line] = number[line[on_line]]
        used, self._n_potential = np.flatnonzero(unknown >= 0), int(free.sum()) + int(held.sum())
        self._spread = scipy.sparse.csr_matrix((np.ones(len(used)), (used, unknown[used])), shape=(count, self._n_potential))
        reduced = (self._spread.T @ self.stiffness @ self._spread).tocsr()
        strip_columns = np.zeros((len(self.strips), count))
        gram = np.zeros((len(self.strips),) * 2)
        for index, (rows, values) in enumerate(self.strips):
            local = np.einsum('kij,kj->ki', self._blocks[rows], values)
            scatter_add(strip_columns[index], fine.element_dofs[rows], local)
            image = _per_triangle(fine.n_elements, rows, local)
            gram[:, index] = [float((image[own] * other).sum()) for own, other in self.strips]
        if self.strips:
            columns = scipy.sparse.csr_matrix(self._spread.T @ strip_columns.T)
            reduced = scipy.sparse.bmat([[reduced, columns], [columns.T, scipy.sparse.csr_matrix(gram)]], format='csr')
        reduced.sort_indices()
        solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        self._factor = solver.factorize_host(reduced, real=True, symmetric=True, positive_definite=True)
        self.n_solves = 0

    def _lines_of_new_nodes(self, line, first) -> None:
        """The edge line of new corners and of edge middles: an edge with one triangle lies on the line of its ends."""
        fine = self.mesh_space
        edges = fine.element_dofs[:, 3:]
        alone = np.flatnonzero(np.bincount(edges.ravel(), minlength=fine.n_dofs)[first:] == 1)
        ends = self.mesh.edge_corners[alone]
        while (line[ends] < 0).any():
            known = line[ends].max(axis=1)
            if (known < 0).all():
                raise RuntimeError(f'{self.name}: an edge line of the halved mesh is lost')
            for side in range(2):
                line[ends[known >= 0, side]] = known[known >= 0]
        line[first + alone] = line[ends[:, 0]]

    def solve(self, quanta, circulations, loop_quanta, spread=False) -> SurfaceFlowSolution:
        """Flow of the vortices with these quanta (n,), circulations (lines,) [m^2/s] along the edge lines, film on the left
        (those of free_lines follow from the sum rule), and quanta around the handle loops. spread: on a part
        without an edge line, whose quanta do not add up to 0, the rest is spread evenly over the part."""
        quanta, loop_quanta = np.asarray(quanta, dtype=np.float64), np.asarray(loop_quanta, dtype=np.float64)
        circulations, loops, fine = np.array(circulations, dtype=np.float64), self.loops, self.mesh_space
        kappa = CIRCULATION_QUANTUM
        rest = kappa * np.bincount(self.part, quanta, minlength=len(self.free_lines))
        rhs = np.zeros(fine.n_dofs)
        for part, line in enumerate(self.free_lines):
            if line >= 0:
                own = [number for number, entry in enumerate(loops.lines) if entry['part'] == part and number != line]
                circulations[line] = rest[part] - circulations[own].sum()
            elif abs(rest[part]) > 1e-9 * kappa:
                if not spread:
                    raise ValueError(f'{self.name}: the quanta of the vortices on film part {part + 1}, which has no edge, add up '
                                     f'to {rest[part] / kappa:+.6g}, not to 0')
                own = loops.part_of_element[self.mesh.parents] == part
                area = fine.weights[own].sum()
                rhs += rest[part] / area * fine.load(own.astype(np.float64))
        strips = -kappa * (loop_quanta + self.passed @ quanta)
        periods = strips.copy()
        for index, (triangles, local) in enumerate(self.log_loads):
            rhs[fine.element_dofs[self.home[index]]] -= kappa * quanta[index] * self.home_basis[index]
            scatter_add(rhs, fine.element_dofs[triangles], -quanta[index] * local)
            image = None
            for number, (rows, values) in enumerate(self.strips):
                if image is None:
                    image = _per_triangle(fine.n_elements, triangles, local)
                strips[number] -= quanta[index] * float((image[rows] * values).sum())
        right = self._spread.T @ rhs
        held = self._line_unknowns >= 0
        right[self._line_unknowns[held]] += circulations[held]
        solution = self._factor.solve_host(np.concatenate([right, strips]))
        self.n_solves += 1
        potential, fluxes = solution[:self._n_potential], solution[self._n_potential:]
        psi = self._spread @ potential
        local = psi[fine.element_dofs]
        for (rows, values), flux in zip(self.strips, fluxes):
            local += _per_triangle(fine.n_elements, rows, flux * values)
        constants = np.zeros(len(loops.lines))
        constants[held] = potential[self._line_unknowns[held]]
        return SurfaceFlowSolution(self, quanta, circulations, loop_quanta, psi, local, constants, fluxes, periods)

    # ---- reads at the quadrature points of the film ----
    def _read_at_film(self) -> None:
        """_whole (m,): the triangle that is a whole film element, else -1; of every quadrature point of the others: its
        number, triangle and the slopes of the shape functions; film_mass D at all points, film_logarithms per vortex: points
        within its reach, S_i and grad S_i."""
        space, mesh = self.space, self.mesh
        points, count = len(space.reference_points), space.n_elements
        order = np.argsort(mesh.parents, kind='stable')
        starts = np.searchsorted(mesh.parents[order], np.arange(count + 1))
        self._whole = np.where(np.diff(starts) == 1, order[starts[:-1]], -1)
        split = np.flatnonzero(self._whole < 0)
        triangles, shares = [np.empty(0, dtype=np.int64)], [np.empty((0, 3))]
        for parent in split:
            rows = order[starts[parent]:starts[parent + 1]]
            own = space.reference_points[None] @ np.linalg.inv(mesh.shares[rows])                # (triangles, q, 3)
            best = np.argmax(own.min(axis=2), axis=0)
            triangles.append(rows[best])
            shares.append(own[best, np.arange(points)])
        self._split_points = (split[:, None] * points + np.arange(points)).ravel()
        self._split_triangles = np.concatenate(triangles)
        elements, bary = np.repeat(np.arange(count), points), np.tile(space.reference_points, (count, 1))
        self._split_slopes = self._slopes_in(self._split_triangles, np.concatenate(shares), self._duals(
            elements[self._split_points], bary[self._split_points]))
        self.film_mass = self._mass_at(elements, bary, slopes=False)[0]
        places = space.points.reshape(-1, 3)
        self.film_logarithms = []
        for index, reach in enumerate(self.reaches):
            rows = np.flatnonzero(((places - self.positions[index]) ** 2).sum(axis=1) < reach ** 2)
            values, slopes, _ = self._logarithm_at(index, elements[rows], bary[rows], places[rows])
            self.film_logarithms.append((rows, values, slopes))

    def film_gradient(self, local) -> np.ndarray:
        """(m q, 3) surface gradient at the quadrature points of the film of values local (k, 6) at the dofs of every
        triangle."""
        space = self.space
        slopes = _slopes(2, space.reference_points)                             # (q, 6, 2)
        own = local[self._whole]
        result = sum((own @ slopes[:, :, a].T)[..., None] * space._dual[:, :, a] for a in range(2)).reshape(-1, 3)
        result[self._split_points] = np.einsum('sn,snc->sc', local[self._split_triangles], self._split_slopes)
        return result

    def film_distances(self, reaches):
        """Per vortex (rows, squared distances [m^2]) of the quadrature points within reaches (n,) [m] on its side of
        the solid."""
        places, normals = self.space.points.reshape(-1, 3), self.space.normals.reshape(-1, 3)
        for position, normal, reach in zip(self.positions, self.normals, reaches):
            squares = ((places - position) ** 2).sum(axis=1)
            rows = np.flatnonzero((squares < reach ** 2) & (normals @ normal > 0.0))
            yield rows, squares[rows]
