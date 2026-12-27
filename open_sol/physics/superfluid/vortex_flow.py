"""Incompressible flow of point vortices and persistent currents on a superfluid film at rest: FilmEdges (the closed edge
lines of a planar film), FilmFlow (its stream function by finite elements, the logarithms at the vortices kept analytic)
and RingFlow (the part of such a flow that is uniform around the axis, on an outline). Host numpy, scipy inside functions."""
# Planar film. v0 = z x grad psi / D, D = rho_s d [kg/m^2]: the mass flux D v0 = z x grad psi is free of divergence by
# construction, and curl v0 = kappa sum n_i delta(x - x_i) (kappa = h / m_4; n_i > 0: counter-clockwise) reads
#   div((1 / D) grad psi) = kappa sum_i n_i delta(x - x_i),   psi constant on every edge line (no flux across it),
# with psi = 0 on the outer line of every film part and an unknown constant c_h on the line of hole h, fixed by the
# circulation Gamma_h of the flow around that hole (counter-clockwise > 0). For every test function w that is 0 on the
# outer lines and constant (w_h) on each hole line, with the normal out of the film:
#   int (1/D) grad psi . grad w dA = -sum_h w_h Gamma_h - kappa sum_i n_i w(x_i).
# The circulation along the outer line is the sum of all: kappa sum n_i + sum Gamma_h.
#
# Analytic part. Near x_i, psi = c_i sqrt(D(x)) ln|x - x_i| + a function with a continuous gradient, c_i = kappa n_i
# sqrt(D_i) / (2 pi), D_i = D(x_i) (the factor sqrt(D(x)) takes the r ln r term of a sloping film). S_i = c_i sqrt(D)
# ln(r_i / l) (l = sqrt(film area)) is taken out, and so is the image of a vortex mirrored at its nearest edge, S'_i =
# -c_i sqrt(D) ln(r'_i / l) (on a round edge at the inverse point, which is the exact solution of a uniform disk): the rest
# rho = psi - sum S is smooth on the mesh also for a vortex much closer to an edge than an element. rho solves
#   int (1/D) grad rho . grad w = -sum_h w_h (Gamma_h + kappa sum_(images in h) n_i) - sum_p c_p int [(D^-1/2 - D_p^-1/2)
#   grad ln r_p - ln(r_p / l) grad D^-1/2] . grad w,      rho = c_h - sum S on the lines;
# the delta functions cancel, the integral is 0 on a uniform film. (A vortex on a film part that itself lies in hole h of
# another part counts there with -n_i: its logarithm turns around h too, its flow does not.)
#
# Kinetic energy of the film outside cores of radius a0 (hollow cores, no energy of their own):
#   E = -(1/2) sum_h c_h Gamma_h - (kappa / 2) sum_i n_i [kappa n_i D_i ln(a0 / l) / (2 pi) + psi_i],
# psi_i = value at x_i of psi without S_i. One vortex in the middle of a disk: kappa^2 n^2 D ln(R / a0) / (4 pi).
# Motion without friction: the force -grad_i E is balanced by the Magnus force, x_i' = -z x grad_i E / (kappa n_i D_i)
# (the energy at fixed Gamma_h is the Hamiltonian, C. C. Lin, Proc. Natl. Acad. Sci. 27 (1941) 570, here with a film that
# may slope). With grad_i of the vortex's own regular part = 2 x its gradient at fixed source (symmetric Green function):
#   x_i' = z x grad psi_i(x_i) / D_i + (kappa n_i / (4 pi)) ln(a0 / l) z x grad ln D(x_i),
# the local superfluid velocity without the vortex's own circular flow, plus a drift along lines of constant thickness.
# Angular momentum about any point: L = int D (x x v0)_z = -2 int psi dA - 2 sum_h c_h A_h (A_h: area of hole h), as the
# total momentum int D v0 of a flow inside closed edges is 0.
#
# Speed along an edge line. With t along the line, the film on its left, n = -z x t out of the film: t . v0 = (1/D) d
# psi / dn, and the equation above tested with the basis function w_j of an edge dof gives its mean weighted with w_j,
#   int w_j t . v0 dl = int (1/D) grad rho . grad w_j + sum_p c_p int [..] . grad w_j
#                     + sum_p (kappa n_p / (2 pi)) int w_j (d ln r_p / dn) dl,  n_p = n_i of a vortex, -n_i of the image.
# The first two are the residual of the solve in the rows it leaves out; divided by int w_j (Lobatto rule) and
# averaged over an edge they give the speed there more evenly than the one-sided gradient of rho, and their sum over a
# line is exactly its circulation. The logarithms are read at the middle of the edge.
import math
from dataclasses import dataclass

import numpy as np

from .laws import CIRCULATION_QUANTUM

UNIFORM_TOLERANCE = 1e-6       # relative variation of D below which the film counts as uniform
_EDGE_MIDDLES = np.array([[0.5, 0.5], [0.0, 0.5], [0.5, 0.0]])      # reference points, local edge k opposite corner k
EDGE_SEGMENTS = 8              # straight pieces per curved mesh edge in distance and inside tests
MIN_IMAGE_STRETCH = 0.05       # 1 - distance x curvature below this: the image lies far away and is left out
IMAGE_CLEARANCE = 0.5          # an image closer to the film than this x its distance to the mirroring edge is left out
CURVE_REACH = 0.1              # the exact curve corrects a nearest edge point by at most this x its edge length
POINT_CORE = 1e-9              # x l: keeps a quadrature point on top of a vortex finite
AXIS_REACH = 1e-9              # x the largest radius: an end of an outline film this close to the axis lies on it
_CHUNK = 2 ** 21               # point - source pairs per vectorised block
_BLOCK = 2 ** 14               # the same per block of the load of every solve: fits the processor cache
CELL_POINTS = 64               # points per cell in which the nearest edges are looked for together
_TWO_PI = 2.0 * np.pi


def turned(vectors) -> np.ndarray:
    """z x vectors (..., 2)."""
    return np.stack([-vectors[..., 1], vectors[..., 0]], axis=-1)


def _cross(first, second) -> np.ndarray:
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _times(factors) -> str:
    low, high = f'{factors.min():.2g}', f'{factors.max():.2g}'
    return f'{low} times' if low == high else f'{low} to {high} times'


class FilmEdges:
    """The closed edge lines ("loops") of a planar FilmSpace, every film part with one outer loop. edges (k,) mesh edges
    sorted by loop; loop_of_edge (k,); areas (loops,) [m^2] enclosed, > 0 outer, < 0 holes; holes (h,) loop numbers;
    hole_of_loop (loops,): position in holes, -1 for an outer loop; dofs: per loop its film dofs. Along the edges in the
    same order: rim_elements (k,) film element beside each edge, rim_reference (k, 2) and rim_points (k, 2) [m] its
    middle there and in the drawing, rim_tangents (k, 2) unit vectors with the film on the left."""

    def __init__(self, space, name='superfluid film'):
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        from ...fem.elements import edge_geometry
        if space.kind != 'planar':
            raise ValueError(f'{name}: point vortices need a film on a triangle mesh plane, this one is of the kind '
                             f"'{space.kind}'")
        mesh, dofs = space.mesh, space.dofs
        self.space, self.mesh, self.name = space, mesh, name
        edges = dofs.boundary_edges()
        nodes = mesh.edges[edges].astype(np.int64)
        graph = scipy.sparse.coo_matrix((np.ones(len(edges)), (nodes[:, 0], nodes[:, 1])),
                                        shape=(mesh.n_points, mesh.n_points))
        labels = connected_components(graph, directed=False)[1][nodes[:, 0]]
        loop = np.unique(labels, return_inverse=True)[1].reshape(-1)
        order = np.argsort(loop, kind='stable')
        self.edges, self.loop_of_edge = edges[order], loop[order]
        self.n_loops = int(loop.max()) + 1
        pairs = mesh.edge_elements[self.edges]
        beside = np.where(dofs.element_position[pairs[:, 0]] >= 0, pairs[:, 0], pairs[:, 1])
        local = np.argmax(mesh.element_edges[beside] == self.edges[:, None], axis=1)
        forward = mesh.edge_signs[beside, local] > 0                 # lower -> higher node: the film lies on the left

        def along(t):                                                # (k, len(t), 2) points, the film on the left
            points = edge_geometry(mesh, self.edges, t, dofs.geometry_order)[0]
            points[~forward] = points[~forward, ::-1]
            return points
        ends = along(np.array([0.0, 0.5, 1.0]))
        ends = ends - ends.mean(axis=(0, 1))
        first, middle, last = ends[:, 0], ends[:, 1], ends[:, 2]
        pieces = 0.5 * _cross(first, last) + (2.0 / 3.0) * _cross(middle - 0.5 * (first + last), last - first)
        self.areas = np.bincount(self.loop_of_edge, weights=pieces, minlength=self.n_loops)
        self._describe_rims(beside, local, forward)
        self.curved = (mesh.edge_curve[self.edges] >= 0) & (dofs.geometry_order == 2)
        count = EDGE_SEGMENTS if self.curved.any() else 1
        points = along(np.linspace(0.0, 1.0, count + 1))
        self._starts, self._ends = points[:, :-1].reshape(-1, 2), points[:, 1:].reshape(-1, 2)
        self.mismatch = 0.0           # [m] mesh edges against the drawn curves: a place this close to an edge may miss the mesh
        for number in np.unique(mesh.edge_curve[self.edges[self.curved]]):
            own = points[self.curved & (mesh.edge_curve[self.edges] == number)].reshape(-1, 2)
            apart = np.linalg.norm(own - mesh.curves[number].project(own), axis=1).max()
            self.mismatch = max(self.mismatch, float(apart))
        self._edge_of_segment = np.repeat(np.arange(len(self.edges)), count)
        self._loop_starts = np.searchsorted(self.loop_of_edge[self._edge_of_segment], np.arange(self.n_loops))
        self.dofs = [dofs.edge_dofs(self.edges[self.loop_of_edge == number]) for number in range(self.n_loops)]
        self.part_of_loop = np.array([space.component_of_dof[own[0]] for own in self.dofs])
        self.holes = np.flatnonzero(self.areas < 0.0)
        self.hole_of_loop = np.full(self.n_loops, -1, dtype=np.int64)
        self.hole_of_loop[self.holes] = np.arange(len(self.holes))
        outer = np.bincount(self.part_of_loop[self.areas > 0.0], minlength=space.n_components)
        if (outer != 1).any():
            raise ValueError(f'{name}: film part {int(np.argmax(outer != 1)) + 1} has {int(outer[outer != 1][0])} outer '
                             'edge lines, expected one (does the drawn film touch itself at a corner?)')

    def rim_note(self, places) -> list:
        """[text] that vortices at places (n, 2) see the drawn rim as a wall, and how much a film that goes on around it
        would change; [] without places. Rim of radius R, film underneath to a post of radius a: by the conformal map
        r -> R^2 / r of the underside the whole film is a flat disk of radius R^2 / a (a thin disk)."""
        places = np.asarray(places, dtype=np.float64).reshape(-1, 2)
        places = places[np.isfinite(places).all(axis=1)]
        if not len(places):
            return []
        share, size = np.full(len(places), np.nan), np.full(len(places), np.inf)            # r / R, R of the rim around each
        for loop in np.flatnonzero(self.areas > 0.0):
            points = self.rim_points[self.loop_of_edge == loop]
            centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
            away, radius = np.linalg.norm(points - centre, axis=1), math.sqrt(float(self.areas[loop]) / math.pi)
            if np.ptp(away) > 0.02 * radius:
                continue
            distance = np.linalg.norm(places - centre, axis=1)
            inside = (distance < radius) & (radius < size)
            share[inside], size[inside] = distance[inside] / radius, radius
        text = 'the outer edge of the drawn film counts as a wall, right only where the film really ends there. Where it '\
               'goes on around the rim, as on a coated disk on a post, the edge carries a vortex along far more slowly'
        share = share[np.isfinite(share)]
        if len(share):
            half, fifth = (_times((ratio ** 2 - share ** 2) / (1.0 - share ** 2)) for ratio in (2.0, 5.0))
            text += f' (here {half} with a post of half the radius of the disk, {fifth} with one of a fifth)'
        return [text + ', and it pulls less on it: energies differ and traps are deeper. Then use superfluid_film_3d, or for '
                'the vortices alone on a thin round disk draw it with the radius (disk radius)^2 / (post radius). If the '
                'film ends as drawn, or the disk is drawn that large: switch the setting film_ends_at_edge on, which '
                'only removes this note']

    def _describe_rims(self, beside, local, forward) -> None:
        from ...fem.elements import edge_geometry
        dofs, count = self.space.dofs, len(self.edges)
        points, lengths, tangents = edge_geometry(self.mesh, self.edges, np.array([0.0, 0.5, 1.0]), dofs.geometry_order)
        self.rim_elements = dofs.element_position[beside].astype(np.int64)
        self.rim_reference, self.rim_points = _EDGE_MIDDLES[local], points[:, 1]
        self.rim_tangents = np.where(forward[:, None], 1.0, -1.0) * tangents[:, 1]
        own, rows = self.space.element_dofs[self.rim_elements], np.arange(count)
        rim_dofs, share = [own[rows, (local + 1) % 3], own[rows, (local + 2) % 3]], [0.5, 0.5]
        if self.space.order == 2:                                    # Lobatto: 1/6, 4/6, 1/6 of the edge
            ends, middle = 0.5 * (lengths[:, 0] + lengths[:, 2]) / 6.0, 4.0 * lengths[:, 1] / 6.0
            rim_dofs, share = rim_dofs + [own[rows, 3 + local]], share + [1.0]
            weights = np.stack([ends, ends, middle], axis=1)
        else:
            weights = np.stack([0.5 * lengths[:, 1]] * 2, axis=1)
        self._rim_dofs, self._rim_share = np.stack(rim_dofs, axis=1), np.array(share)            # (k, 3) or (k, 2)
        around = np.bincount(self._rim_dofs.ravel(), weights.ravel(), minlength=self.space.n_dofs)
        self._rim_lengths = around[self._rim_dofs] @ self._rim_share

    def rim_means(self, residual) -> np.ndarray:
        """(k,) mean over each edge of a density whose integrals with the basis functions are residual (n_dofs,)."""
        return np.asarray(residual)[self._rim_dofs] @ self._rim_share / self._rim_lengths

    def rim_fastest(self, along) -> np.ndarray:
        """(loops,) edge with the largest |along| (k,) of each loop."""
        order = np.lexsort((-np.abs(along), self.loop_of_edge))
        return order[np.searchsorted(self.loop_of_edge, np.arange(self.n_loops))]

    @property
    def hole_areas(self) -> np.ndarray:
        """(h,) [m^2] > 0."""
        return -self.areas[self.holes]

    def loop_middles(self) -> np.ndarray:
        """(loops, 2) [m] centre of mass of every edge line."""
        along, loop = self._ends - self._starts, self.loop_of_edge[self._edge_of_segment]
        lengths = np.linalg.norm(along, axis=1)
        return np.stack([np.bincount(loop, weights=lengths * values) for values in (self._starts + 0.5 * along).T],
                        axis=1) / np.bincount(loop, weights=lengths)[:, None]

    def locate(self, points) -> tuple:
        """(film element (n,), -1 off the film; reference coordinates (n, 2)) of points (n, 2) [m]."""
        from ...fem.sampling import locator
        dofs = self.space.dofs
        found = locator(self.mesh, dofs.geometry_order).locate(points)
        return np.where(found.found, dofs.element_position[np.maximum(found.element, 0)], -1), found.reference

    def nearest(self, points) -> tuple:
        """(distance (n,) [m], nearest edge point (n, 2), loop (n,), signed curvature (n,) [1/m], > 0 where the edge
        bends around the film) of points (n, 2). Edges on a drawn curve use the exact curve."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        along = self._ends - self._starts
        lengths = (along ** 2).sum(axis=1)
        best = np.empty(len(points), dtype=np.int64)
        nearest = np.empty_like(points)
        for rows, near in self._close_segments(points):
            block, first, way = points[rows, None], self._starts[near], along[near]
            t = np.clip(((block - first) * way).sum(axis=-1) / lengths[near], 0.0, 1.0)
            closest = first + t[..., None] * way                                                # (b, segments, 2)
            index = ((block - closest) ** 2).sum(axis=-1).argmin(axis=1)
            best[rows] = self._edge_of_segment[near[index]]
            nearest[rows] = closest[np.arange(len(index)), index]
        curvature = np.zeros(len(points))
        ids = np.where(self.curved[best], self.mesh.edge_curve[self.edges[best]], -1)
        for number in np.unique(ids[ids >= 0]):
            curve, own = self.mesh.curves[number], np.flatnonzero(ids == number)
            exact = curve.project(points[own])
            reach = CURVE_REACH * np.sqrt(lengths[best[own] * (len(along) // len(self.edges))]) * EDGE_SEGMENTS
            near = np.linalg.norm(exact - nearest[own], axis=1) <= reach           # else past the end of an arc
            own, exact = own[near], exact[near]
            parameters = curve.parameters(exact)
            nearest[own] = exact
            u, v = curve.local(points[own])
            inside = (u / curve.a) ** 2 + (v / curve.b) ** 2 < 1.0
            curvature[own] = np.where(inside, 1.0, -1.0) / curve.curvature_radius(parameters)
        return np.linalg.norm(points - nearest, axis=1), nearest, self.loop_of_edge[best], curvature

    def _close_segments(self, points):
        """Blocks (rows of points, segments that can be the nearest of them): all segments for a few points, else per
        square cell of points those not farther from its middle than the nearest one + its diagonal."""
        every, size = np.arange(len(self._starts)), max(1, _CHUNK // len(self._starts))
        if len(points) <= CELL_POINTS:
            yield np.arange(len(points)), every
            return
        low = points.min(axis=0)
        side = math.sqrt(float(np.ptp(points, axis=0).max()) ** 2 * CELL_POINTS / len(points)) or 1.0
        cells = np.floor((points - low) / side).astype(np.int64)
        number = cells[:, 0] * (int(cells[:, 1].max()) + 1) + cells[:, 1]
        order = np.argsort(number, kind='stable')
        along = self._ends - self._starts
        lengths = (along ** 2).sum(axis=1)
        for rows in np.split(order, np.flatnonzero(np.diff(number[order])) + 1):
            apart = low + (cells[rows[0]] + 0.5) * side - self._starts
            t = np.clip((apart * along).sum(axis=1) / lengths, 0.0, 1.0)
            away = np.linalg.norm(apart - t[:, None] * along, axis=1)
            near = np.flatnonzero(away <= away.min() + 1.5 * side)                              # diagonal 1.42 sides
            for start in range(0, len(rows), size):
                yield rows[start:start + size], near

    def enclosing(self, points) -> np.ndarray:
        """Bool (n, loops): the point lies inside the closed line."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        result = np.empty((len(points), self.n_loops), dtype=bool)
        size = max(1, _CHUNK // len(self._starts))
        for start in range(0, len(points), size):
            block = points[start:start + size, None]
            first, second = self._starts - block, self._ends - block
            angles = np.arctan2(_cross(first, second), (first * second).sum(axis=-1))
            result[start:start + size] = np.abs(np.add.reduceat(angles, self._loop_starts, axis=1)) > np.pi
        return result

    def hole_around(self, points, what) -> int:
        """Number of the hole (position in holes) that all these points lie in, the innermost of several; ValueError
        naming `what`."""
        inside = self.enclosing(points)[:, self.holes]
        candidates = np.flatnonzero(inside.all(axis=0))
        if not len(candidates):
            raise ValueError(f'{self.name}: {what} does not lie in a hole of the film. A persistent current flows around a '
                             'hole: select an object without film that the film encloses (the film has '
                             f'{len(self.holes)} hole(s))')
        return int(candidates[np.argmin(self.hole_areas[candidates])])

    def images(self, points) -> tuple:
        """(usable (n,) bool, image points (n, 2), hole (n,) that holds the image, -1 outside the outer line) of points
        on the film mirrored at their nearest edge."""
        distance, nearest, loop, curvature = self.nearest(points)
        stretch = 1.0 - curvature * distance
        usable = (distance > 0.0) & (stretch > MIN_IMAGE_STRETCH)
        images = nearest + (nearest - points) / np.where(usable, stretch, 1.0)[:, None]
        inside = self.enclosing(images)[np.arange(len(images)), loop]
        clear = self.nearest(images)[0] >= IMAGE_CLEARANCE * np.linalg.norm(images - nearest, axis=1)
        hole = self.hole_of_loop[loop]
        usable &= clear & (inside == (hole >= 0)) & (self.locate(images)[0] < 0)
        return usable, images, hole


def nodal_gradient_matrices(space) -> tuple:
    """(X, Y) CSR (n_dofs, n_dofs): X u = d u / d x at every dof of a planar film space, the area-weighted mean over the
    elements around it: a continuous gradient, for reads at arbitrary points."""
    import scipy.sparse
    from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
    corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    reference = np.array(corners + [[0.5, 0.5], [0.0, 0.5], [0.5, 0.0]] if space.order == 2 else corners)
    dofs = space.dofs
    geometry = element_geometry(space.mesh, dofs.elements, reference, dofs.geometry_order)
    gradients = physical_gradients(lagrange_basis(space.order, reference)[1], geometry.inverse)   # (m, p, n, 2)
    count = dofs.n_local
    weights = np.repeat(space.element_areas, count)
    share = (weights / np.bincount(dofs.element_dofs.ravel(), weights, minlength=space.n_dofs)[dofs.element_dofs.ravel()])
    data = gradients * share.reshape(-1, count, 1, 1)
    rows = np.broadcast_to(dofs.element_dofs[:, :, None], data.shape[:3]).ravel()
    columns = np.broadcast_to(dofs.element_dofs[:, None, :], data.shape[:3]).ravel()
    return tuple(scipy.sparse.coo_matrix((data[..., axis].ravel(), (rows, columns)),
                                         shape=(space.n_dofs, space.n_dofs)).tocsr() for axis in (0, 1))


def _logarithms(points, sources, coefficients, length, cores) -> tuple:
    """(sum_p c_p ln(r_p / length) (n,), sum_p c_p grad ln r_p (n, 2)) at points (n, 2); within cores (p,) [m] of a source
    the logarithm is held at its edge value and the gradient falls linearly (rotation as a solid body)."""
    values, gradients = np.zeros(len(points)), np.zeros((len(points), 2))
    size = max(1, _CHUNK // max(len(points), 1))
    for start in range(0, len(sources), size):
        own = slice(start, start + size)
        apart = points[:, None] - sources[own]                                                  # (n, s, 2)
        squares = np.maximum((apart ** 2).sum(axis=-1), cores[own] ** 2)
        values += 0.5 * np.log(squares / length ** 2) @ coefficients[own]
        gradients += np.einsum('nsc,ns->nc', apart, coefficients[own] / squares)
    return values, gradients


@dataclass(frozen=True, eq=False)
class FlowSolution:
    """Flow of vortices at positions (n, 2) [m] with quantum numbers quanta (n,) and circulations (h,) [m^2/s] around
    the holes of a FilmFlow; constants (h,) psi on the hole lines [kg/s]; sources: vortices, then their images."""
    flow: object
    positions: np.ndarray
    quanta: np.ndarray
    circulations: np.ndarray
    constants: np.ndarray
    rest: np.ndarray              # rho of the module header, film field
    sources: np.ndarray           # (p, 2)
    coefficients: np.ndarray      # (p,) c_p
    owners: np.ndarray            # (p,) vortex each source belongs to
    elements: np.ndarray          # (n,) film element of each vortex
    reference: np.ndarray         # (n, 2)
    load: np.ndarray              # (n_dofs,) the sum over the sources of the equation for rho

    def _at_quadrature(self, cores) -> tuple:
        flow = self.flow
        points = flow.space.points.reshape(-1, 2)
        values, gradients = _logarithms(points, self.sources, self.coefficients, flow.length,
                                        np.broadcast_to(cores, self.quanta.shape)[self.owners])
        shape = flow.space.weights.shape
        return values.reshape(shape), gradients.reshape(shape + (2,))

    def velocity(self, cores) -> np.ndarray:
        """(m, q, 2) v0 [m/s] at the film's quadrature points; inside cores (n,) [m] around the vortices the liquid
        turns like a solid body."""
        flow = self.flow
        values, gradients = self._at_quadrature(cores)
        slope = (flow.space.gradients_at_quadrature(self.rest) + flow.root[..., None] * gradients
                 + values[..., None] * flow.root_slope)
        return turned(slope) / (flow.root ** 2)[..., None]

    def _others(self) -> tuple:
        """(values, gradients) at each vortex of the logarithms of all other sources (images included)."""
        count = len(self.quanta)
        apart = self.positions[:, None] - self.sources
        squares = (apart ** 2).sum(axis=-1)
        own = np.arange(len(self.sources)) == np.arange(count)[:, None]
        coefficients = np.where(own, 0.0, self.coefficients)
        squares = np.where(own, self.flow.length ** 2, squares)
        if not (squares > 0.0).all():
            raise ValueError(f'{self.flow.name}: two vortices lie at the same point')
        return ((coefficients * 0.5 * np.log(squares / self.flow.length ** 2)).sum(axis=1),
                ((coefficients / squares)[..., None] * apart).sum(axis=1))

    def vortex_velocities(self, core_radius) -> np.ndarray:
        """(n, 2) [m/s] superfluid velocity that carries each vortex (module header "Motion"), core radius a0 [m]."""
        flow = self.flow
        thickness, slope = flow.at_points(self.elements, self.reference)                        # D, grad D
        rest_slope = flow.slope_at(self.rest, self.elements, self.reference)
        values, gradients = self._others()
        root = np.sqrt(thickness)[:, None]
        slope_psi = rest_slope + root * gradients + values[:, None] * slope / (2.0 * root)
        drift = (CIRCULATION_QUANTUM / (2.0 * _TWO_PI) * np.log(core_radius / flow.length)
                 * self.quanta[:, None] * slope / thickness[:, None])
        return turned(slope_psi / thickness[:, None] + drift)

    def velocity_at(self, points, elements, reference) -> np.ndarray:
        """(n, 2) v0 [m/s] of the whole flow at points (n, 2) [m] in film elements (n,), reference coordinates (n, 2)
        (FilmEdges.locate); no core: not at a vortex."""
        flow = self.flow
        thickness, slope = flow.at_points(elements, reference)
        values, gradients = _logarithms(points, self.sources, self.coefficients, flow.length, np.zeros(len(self.sources)))
        root = np.sqrt(thickness)[:, None]
        slope_psi = (flow.slope_at(self.rest, elements, reference) + root * gradients
                     + values[:, None] * slope / (2.0 * root))
        return turned(slope_psi / thickness[:, None])

    def velocity_at_dofs(self, dofs) -> np.ndarray:
        """(n, 2) `velocity_at` the film dofs (n,); without a meaning on top of a vortex."""
        flow = self.flow
        thickness, slope = flow.mass_thickness[dofs], flow._thickness_slope[dofs]
        values, gradients = _logarithms(flow.space.dof_points[dofs], self.sources, self.coefficients, flow.length,
                                        np.full(len(self.sources), POINT_CORE * flow.length))
        root = np.sqrt(thickness)[:, None]
        slope_psi = flow.nodal_slope(self.rest)[dofs] + root * gradients + values[:, None] * slope / (2.0 * root)
        return turned(slope_psi / thickness[:, None])

    def energy(self, core_radius) -> float:
        """Kinetic energy [J] of the flow outside hollow cores of radius a0 [m]."""
        flow = self.flow
        thickness = flow.at_points(self.elements, self.reference)[0]
        regular = (flow.interpolate(self.rest, self.elements, self.reference)
                   + np.sqrt(thickness) * self._others()[0])
        own = CIRCULATION_QUANTUM * self.quanta * thickness / _TWO_PI * np.log(core_radius / flow.length)
        return float(-0.5 * (self.constants @ self.circulations)
                     - 0.5 * CIRCULATION_QUANTUM * (self.quanta @ (own + regular)))

    def rim_flow(self, wave_slope=None) -> np.ndarray:
        """(k,) [m/s] speed along every edge of the edge lines (FilmEdges.edges) at its middle, > 0 with the film on the
        left (outer lines: counter-clockwise, holes: clockwise). wave_slope (k, 2) [m/s]: further velocity there. A
        vortex much closer to an edge than the edge is long passes faster below its own place than this shows."""
        flow = self.flow
        edges = flow.edges
        along = edges.rim_means(flow.stiffness @ self.rest - self.load)
        if len(self.sources):
            turns = self.quanta[self.owners]
            turns[len(self.quanta):] *= -1.0                                                    # images
            swirl = _logarithms(edges.rim_points, self.sources, CIRCULATION_QUANTUM / _TWO_PI * turns, flow.length,
                                np.zeros(len(self.sources)))[1]
            along = along - (swirl * turned(edges.rim_tangents)).sum(axis=1)
        return along if wave_slope is None else along + (wave_slope * edges.rim_tangents).sum(axis=1)

    def rim_speeds(self, wave_slope=None) -> tuple:
        """(largest speed along each edge line (loops,) [m/s], the middle of the edge where it flows (loops, 2) [m],
        sign (loops,) of the flow against the direction with the film on the left): rim_flow."""
        along = self.rim_flow(wave_slope)
        fastest = self.flow.edges.rim_fastest(along)
        return np.abs(along[fastest]), self.flow.edges.rim_points[fastest], np.sign(along[fastest])

    def angular_momentum(self) -> float:
        """L_z [kg m^2/s], the same about every point."""
        flow = self.flow
        values = self._at_quadrature(POINT_CORE * flow.length)[0]
        psi = flow.space.values_at_quadrature(self.rest) + flow.root * values
        return float(-2.0 * flow.space.integral(psi) - 2.0 * (self.constants @ flow.edges.hole_areas))


class FilmFlow:
    """Stream-function solver of one film: a factor of the stiffness 1 / D that serves every arrangement of vortices.
    mass_thickness D = rho_s d [kg/m^2]: film field (n_dofs,); solver: a SparseDirectSolver (None: a host one); images
    False leaves the mirrored logarithms out (a check: the result is the same, less accurate near edges)."""

    def __init__(self, edges, mass_thickness, *, solver=None, images=True, name='superfluid film'):
        import scipy.sparse
        from ...solvers.sparse_direct import SparseDirectSolver
        space = edges.space
        self.edges, self.space, self.name, self.images = edges, space, name, bool(images)
        self.length = float(np.sqrt(space.area))
        thickness = np.asarray(mass_thickness, dtype=np.float64)
        if thickness.shape != (space.n_dofs,) or not (np.isfinite(thickness).all() and (thickness > 0.0).all()):
            raise ValueError(f'{name}: the superfluid mass per area must be > 0 at all {space.n_dofs} points of the film')
        self.uniform = bool(np.ptp(thickness) <= UNIFORM_TOLERANCE * thickness.max())
        if self.uniform:
            thickness = np.full(space.n_dofs, float(thickness.mean()))
        self.mass_thickness = thickness
        local = space.values_at_quadrature(thickness)
        self.root = np.sqrt(local)                                                              # sqrt(D) (m, q)
        self.root_slope = (np.zeros(local.shape + (2,)) if self.uniform else
                           space.gradients_at_quadrature(thickness) / (2.0 * self.root)[..., None])
        inverse, along = 1.0 / self.root, self.root_slope / local[..., None]
        self._tables = (space.points[..., 0].ravel(), space.points[..., 1].ravel(), inverse.ravel(),
                        along[..., 0].ravel(), along[..., 1].ravel())       # x, y, D^-1/2, -grad D^-1/2 of _slope_load
        self._gradients = nodal_gradient_matrices(space)
        self._thickness_slope = np.zeros((space.n_dofs, 2)) if self.uniform else self.nodal_slope(thickness)
        self.stiffness = space.stiffness(1.0 / local)

        column = np.zeros(space.n_dofs, dtype=np.int64)
        for number, dofs in enumerate(edges.dofs):
            column[dofs] = -1 - number
        free = column == 0
        self.n_free = int(free.sum())
        if not self.n_free:
            raise ValueError(f'{name}: every point of the film lies on its edge: refine the mesh for a flow')
        self._edge_dofs = np.flatnonzero(~free)
        hole = np.where(free, -1, edges.hole_of_loop[np.where(free, 0, -1 - column)])
        rows = np.concatenate([np.flatnonzero(free), np.flatnonzero(hole >= 0)])
        columns = np.concatenate([np.arange(self.n_free), self.n_free + hole[hole >= 0]])
        self._spread = scipy.sparse.csr_matrix((np.ones(len(rows)), (rows, columns)),
                                               shape=(space.n_dofs, self.n_free + len(edges.holes)))
        reduced = (self._spread.T @ self.stiffness @ self._spread).tocsr()
        reduced.sort_indices()
        solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        self._factor = solver.factorize_host(reduced, real=True, symmetric=True, positive_definite=True)
        self.n_solves = 0

    def release(self) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self._factor)
        self._factor = None

    # ---- reads at points ----
    turned = staticmethod(turned)

    @property
    def hole_points(self) -> list:
        """One film dof on the line of every hole."""
        return [self.edges.dofs[loop][0] for loop in self.edges.holes]

    def locate(self, points) -> tuple:
        """`FilmEdges.locate`."""
        return self.edges.locate(points)

    def interpolate(self, field, elements, reference) -> np.ndarray:
        """(n, ...) values of film fields (n_dofs, ...) at reference points (n, 2) of film elements (n,)."""
        from ...fem.elements import lagrange_values
        basis = lagrange_values(self.space.order, reference)                                    # (n, local)
        return np.einsum('pk,pk...->p...', basis, np.asarray(field)[self.space.element_dofs[elements]])

    def nodal_slope(self, field) -> np.ndarray:
        """(n_dofs, 2) continuous gradient of a film field."""
        return np.stack([matrix @ field for matrix in self._gradients], axis=1)

    def slope_at(self, field, elements, reference) -> np.ndarray:
        """(n, 2) `nodal_slope` of a film field at points, computed in their elements only."""
        from ...fem.elements import lagrange_values
        dofs, basis = self.space.element_dofs[elements], lagrange_values(self.space.order, reference)
        return np.stack([(basis * (matrix[dofs.ravel()] @ field).reshape(dofs.shape)).sum(axis=1)
                         for matrix in self._gradients], axis=1)

    def at_points(self, elements, reference) -> tuple:
        """(D (n,), grad D (n, 2)) at points."""
        return (self.interpolate(self.mass_thickness, elements, reference),
                self.interpolate(self._thickness_slope, elements, reference))

    # ---- solve ----
    def solve(self, positions, quanta, circulations=None) -> FlowSolution | None:
        """FlowSolution of vortices (positions (n, 2) [m], quanta (n,)) and hole circulations (h,) [m^2/s] (None: 0);
        None when a vortex does not lie on the film."""
        edges, space = self.edges, self.space
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        quanta = np.asarray(quanta, dtype=np.float64).reshape(-1)
        circulations = (np.zeros(len(edges.holes)) if circulations is None
                        else np.asarray(circulations, dtype=np.float64).reshape(-1))
        if len(quanta) != len(positions) or len(circulations) != len(edges.holes):
            raise ValueError(f'{self.name}: {len(positions)} vortex positions with {len(quanta)} quantum numbers, '
                             f'{len(circulations)} circulations for {len(edges.holes)} holes')
        if not np.isfinite(positions).all():
            return None
        elements, reference = edges.locate(positions)
        if (elements < 0).any():
            return None
        thickness = self.interpolate(self.mass_thickness, elements, reference)
        owners = np.arange(len(positions))
        sources, coefficients = positions, CIRCULATION_QUANTUM * quanta * np.sqrt(thickness) / _TWO_PI
        turns = quanta
        if self.images and len(positions):
            usable, mirrored, _ = edges.images(positions)
            sources = np.concatenate([sources, mirrored[usable]])
            coefficients = np.concatenate([coefficients, -coefficients[usable]])
            owners = np.concatenate([owners, np.flatnonzero(usable)])
            turns = np.concatenate([quanta, -quanta[usable]])
        held = circulations.copy()
        if len(edges.holes) and len(sources):       # logarithms in a hole: images, vortices of a film part inside it
            inside = edges.enclosing(sources)[:, edges.holes]
            part = space.component_of_dof[space.element_dofs[elements, 0]]                      # not in its own holes
            inside[:len(positions)] &= part[:, None] != edges.part_of_loop[edges.holes]
            held -= CIRCULATION_QUANTUM * (turns @ inside)
        no_core = np.zeros(len(sources))
        fixed, load = np.zeros(space.n_dofs), np.zeros(space.n_dofs)
        if len(sources):
            points = space.dof_points[self._edge_dofs]
            values = _logarithms(points, sources, coefficients, self.length, no_core)[0]
            fixed[self._edge_dofs] = -np.sqrt(self.mass_thickness[self._edge_dofs]) * values
            if not np.isfinite(fixed).all():
                raise ValueError(f'{self.name}: a vortex lies exactly on the edge of the film')
            if not self.uniform:
                load = self._slope_load(sources, coefficients, 1.0 / np.sqrt(thickness)[owners])
        rhs = self._spread.T @ (load - self.stiffness @ fixed)
        rhs[self.n_free:] -= held
        solution = self._factor.solve_host(rhs)
        self.n_solves += 1
        return FlowSolution(self, positions, quanta, circulations, solution[self.n_free:],
                            self._spread @ solution + fixed, sources, coefficients, owners, elements, reference, load)

    def adjoint(self, vector) -> np.ndarray:
        """(n_dofs,) chi, 0 on the outer lines and constant on every hole line, with int (1/D) grad chi . grad w =
        int vector . grad w for all such w; vector (m, q, 2)."""
        found = self._factor.solve_host(self._spread.T @ self.space.gradient_load(vector))
        self.n_solves += 1
        return self._spread @ found

    def _slope_load(self, sources, coefficients, roots) -> np.ndarray:
        """-sum_p c_p int [(D^-1/2 - D_p^-1/2) grad ln r_p - ln(r_p / l) grad D^-1/2] . grad w dA."""
        x, y, inverse, along_x, along_y = self._tables
        reach, count = (POINT_CORE * self.length) ** 2, len(sources)
        vector_x, vector_y = np.empty(len(x)), np.empty(len(x))
        size = max(256, _BLOCK // count)
        for start in range(0, len(x), size):
            own = slice(start, start + size)
            apart_x, apart_y = x[own] - sources[:, :1], y[own] - sources[:, 1:]                 # (s, n)
            squares = np.maximum(apart_x ** 2 + apart_y ** 2, reach)
            swirl = coefficients[:, None] * (inverse[own] - roots[:, None]) / squares
            values = 0.5 * (coefficients @ np.log(squares) - 2.0 * coefficients.sum() * np.log(self.length))
            vector_x[own] = (swirl * apart_x).sum(axis=0) + values * along_x[own]
            vector_y[own] = (swirl * apart_y).sum(axis=0) + values * along_y[own]
        return -self.space.gradient_load(np.stack([vector_x, vector_y], axis=-1).reshape(self.root_slope.shape))


# ---- outline: the part of a flow that is uniform around the axis ----
class RingFlow:
    """Azimuthal flow v_phi = Gamma(s) / (2 pi r) on an OutlineFilmSpace, Gamma(s) the circulation around the axis (seen
    from above, counter-clockwise > 0) at the place s of the film. Whatever the thickness, the average of the azimuthal
    velocity around a ring is Gamma / (2 pi r). add_current and add_vortices list the sources; `patterns` (sources, m,
    q): Gamma / kappa of each at quantum number 1, without the return flow of a film with two poles."""
    # The arc direction s has the solid on its left, so on every face that looks up r falls with s: the far (larger s)
    # side of a vortex on top is the inner one. Stokes: Gamma falls by kappa x its quanta where s passes a vortex, which
    # leaves one constant per film part. A film that ends on the axis (a pole) with Gamma != 0 has a vortex there (core
    # as a solid body), so vortices alone give Gamma = 0 at a pole, and an open end takes the rest:
    #   last end on the axis (disk on a post), or no end there: 1 on the rings before the vortex, 0 behind it: the outer
    #     top, the rim and the underside down to the open end carry its flow;
    #   first end on the axis (post on top): 0 before it, -1 behind: around the post, against the vortex;
    #   both (a free body coated all round): the quanta must add up to 0. One source alone gets its return flow spread
    #     evenly over the part, + (area before s) / area, as on 3D films; the shares cancel in the sum.
    # A current is the constant itself: on a pole it is a vortex there. A closed film (a torus) has no end: vortices on
    # it would have to add up to 0 (refused).

    def __init__(self, space, name='superfluid film'):
        if space.kind != 'outline':
            raise ValueError(f"{name}: a ring flow needs the film on an outline, this one is of the kind '{space.kind}'")
        self.space, self.name = space, name
        self.patterns, self.radii = [], []
        self._returning = []                    # per source its part (0-based) where the film has two poles, else -1
        self.order = np.empty(space.n_elements, dtype=np.int64)       # place of each film element along its chain
        self.part = np.empty(space.n_elements, dtype=np.int64)
        for chain in space.chains:
            self.order[chain.elements] = np.arange(len(chain.elements))
            self.part[chain.elements] = space.component_of_element[chain.elements[0]]
        self._chains = {int(self.part[chain.elements[0]]): chain for chain in space.chains}

    def _checked_part(self, part) -> int:
        if not 1 <= int(part) <= self.space.n_components:
            raise ValueError(f'{self.name}: film part {part} does not exist (there are {self.space.n_components})')
        return int(part) - 1

    def add_current(self, part) -> None:
        """A current around the axis along the whole of film part `part` (1-based)."""
        own = self.part == self._checked_part(part)
        self.patterns.append(np.where(own[:, None], np.ones(self.space.weights.shape), 0.0))
        self.radii.append(np.nan)
        self._returning.append(-1)

    def _ends(self) -> tuple:
        """(r at the first, r at the last end in arc direction) of every element."""
        space, axis = self.space, float(np.mean(self.space.points[..., 0] - self.space.radius))
        r = space.dof_points[space.element_dofs[:, :2], 0] - axis
        return np.where(space.forward, r[:, 0], r[:, 1]), np.where(space.forward, r[:, 1], r[:, 0])

    def axis_elements(self) -> np.ndarray:
        """Int film elements that touch the axis: up to two per film part."""
        return np.flatnonzero(np.min(self._ends(), axis=0) <= AXIS_REACH * self.space.radius.max())

    def _poles(self, part) -> tuple:
        """Whether the film part (0-based) starts, and whether it ends on the axis in arc direction."""
        elements, (start, end) = self._chains[part].elements, self._ends()
        reach = AXIS_REACH * self.space.radius.max()
        return bool(start[elements[0]] <= reach), bool(end[elements[-1]] <= reach)

    def _area_before(self, part) -> np.ndarray:
        """(m, q) share of the area of a film part (0-based) that lies before each point in arc direction, 0 off it."""
        space, elements, (start, end) = self.space, self._chains[part].elements, self._ends()
        areas = space.weights[elements].sum(axis=1)
        t = np.where(space.forward[elements, None], space.reference_points, 1.0 - space.reference_points)
        first, last = start[elements, None], end[elements, None]
        within = t * (2.0 * first + (last - first) * t) / (first + last)                         # of a straight edge
        result = np.zeros(space.weights.shape)
        result[elements] = ((np.cumsum(areas) - areas)[:, None] + areas[:, None] * within) / areas.sum()
        return result

    def _on_top(self, radius, part) -> int:
        """Film element of the highest upward face at this radius."""
        start, end = self._ends()
        upward = self.space.normals[..., 1].mean(axis=1) > 0.0
        found = np.flatnonzero((self.part == part) & upward & (np.minimum(start, end) <= radius)
                               & (radius <= np.maximum(start, end)))
        if not len(found):
            raise ValueError(f'{self.name}: no film faces up at the radius {radius:.6g} m where a vortex shall sit')
        return int(found[np.argmax(self.space.points[found, :, 1].mean(axis=1))])

    def add_vortices(self, inner_radius, outer_radius, part) -> None:
        """Vortices spread evenly over the ring inner_radius .. outer_radius [m] of the top face of a film part (equal
        radii: all at that radius)."""
        part = self._checked_part(part)
        first, last = self._on_top(float(outer_radius), part), self._on_top(float(inner_radius), part)
        place, own, space = self.order, self.part == part, self.space
        if self._chains[part].closed:
            raise ValueError(f'{self.name}: film part {part + 1} closes on itself around the ring: a vortex on it would '
                             'need a partner of the opposite sign on the same part; use persistent_current for its flow')
        pattern = np.where(own & (place < place[first]), 1.0, 0.0)[:, None] * np.ones(space.weights.shape)
        start, end = self._ends()
        if first == last:                                    # a narrow ring inside one element: exact on average
            middle = 0.5 * (float(inner_radius) + float(outer_radius))
            pattern[first] = np.clip((start[first] - middle) / (start[first] - end[first]), 0.0, 1.0)
        else:
            between = own & (place >= place[first]) & (place <= place[last])
            if (space.normals[between][..., 1] <= 0.0).any():
                raise ValueError(f'{self.name}: the ring of vortices from r = {inner_radius:.6g} to {outer_radius:.6g} m '
                                 'does not lie on one upward face')
            low, high = float(inner_radius) ** 2, float(outer_radius) ** 2
            pattern[between] = np.clip((space.radius[between] ** 2 - low) / (high - low), 0.0, 1.0)
        starts, ends = self._poles(part)
        if starts:                                           # no vortex there
            pattern[own] -= 1.0
        self.patterns.append(pattern)
        self.radii.append(0.5 * (float(inner_radius) + float(outer_radius)))
        self._returning.append(part if starts and ends else -1)

    def _left_over(self, quanta) -> list:
        """(part, sum of the quanta of its vortices) of every part with two poles where they do not add up to 0."""
        returning, quanta = np.array(self._returning, dtype=np.int64), np.asarray(quanta)
        sums = [(int(part), quanta[returning == part].sum()) for part in np.unique(returning[returning >= 0])]
        return [(part, rest) for part, rest in sums if rest]

    def require_balance(self, quanta) -> None:
        """ValueError where vortices with these quantum numbers have no flow (header)."""
        for part, rest in self._left_over(quanta):
            where = f'film part {part + 1}' if self.space.n_components > 1 else 'the film'
            raise ValueError(f'{self.name}: {where} covers the axis on top and below and has no edge, so the quanta of '
                             f'its vortices must add up to 0, not {rest:+d}: a ring around them all shrinks to a point '
                             f'on the other side. Add spread_vortices with {-rest:+d}, or let the film end at a post '
                             '(uncoated_solid) or at a face that is not coated')

    def circulation(self, quanta) -> np.ndarray:
        """(m, q) Gamma [m^2/s] of all sources with these quantum numbers."""
        if not self.patterns:
            return np.zeros(self.space.weights.shape)
        rings = np.tensordot(np.asarray(quanta, dtype=np.float64), np.array(self.patterns), axes=1)
        for part, rest in self._left_over(quanta):           # a source by itself
            rings += rest * self._area_before(part)
        return CIRCULATION_QUANTUM * rings

    def velocity(self, circulation, core) -> np.ndarray:
        """(m, q, 2) v0 [m/s] (components s, phi) of Gamma (m, q); solid-body rotation within core [m]
        (number or (m, 1)) of the axis."""
        radius = self.space.radius
        result = np.zeros(radius.shape + (2,))
        result[..., 1] = circulation / _TWO_PI * radius / np.maximum(radius, core) ** 2
        return result

    def energy(self, circulation, mass_thickness, core_radius) -> float:
        """Kinetic energy [J] of the mean flow outside a hollow core of core_radius [m] on the axis; mass_thickness D
        (m, q) [kg/m^2]. The energy in the flow around each single vortex is not part of it."""
        space = self.space
        start, end = self._ends()
        inner, outer = np.minimum(start, end), np.maximum(start, end)
        density = mass_thickness * circulation ** 2 / (2.0 * _TWO_PI ** 2 * space.radius ** 2)
        values = (space.weights * density).sum(axis=1)
        touching = inner <= AXIS_REACH * outer.max()
        mean = space.element_average(mass_thickness * circulation ** 2)
        values[touching] = mean[touching] / (2.0 * _TWO_PI) * np.log(outer[touching] / core_radius)
        return float(values.sum())

    def angular_momentum(self, circulation, mass_thickness) -> float:
        """L_z [kg m^2/s] of the mean flow."""
        return float(self.space.integral(mass_thickness * circulation / _TWO_PI))
