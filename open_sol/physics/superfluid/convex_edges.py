"""EdgeForce: the force of the liquid surface at convex edges of a coated solid that are sharp or rounded with a few nm,
in the film at rest and in its waves; the edges of an outline or of faces in 3D. Host numpy, scipy inside functions."""
# Why. U' = attraction of the wall, s = sigma / rho, m = mu_0 - V, kappa > 0 the bend of a CONVEX wall (here only; the
# space counts it < 0), x = kappa h, theta = angle by which the outward normal turns over an edge. The energy of a film
# of uniform thickness around an edge of radius R = 1 / kappa, per length and density, with the true volume (R + y)
# theta dy of a layer at the distance y from the wall:
#   E / theta = s (R + h) + int_0^h (U'(y) - m) (R + y) dy,      dE/dh = theta R (1 + x) [mu_law(h) - m],
# mu_law = U' + s kappa / (1 + x) that of laws.SurfaceLaw. The static equation of the film has the flat measure, theta R
# [mu_law - m]: on a wide bend the same solution, but its force fades as R / (R + h). What it lacks is theta R x
# (mu_law - m) = theta g(h),
#   g(h) = h (mu_law(h) - m)   -> R = 0:   g(h) = s + h (U'(h) - m).
# So there is a line force, s theta at a sharp edge whatever its radius: the liquid surface is longer than the wall by
# theta h. Energy theta [s h + W(h) - m h^2 / 2], W' = h U' = -alpha / h^2 (1 / h^3 law), W = alpha / h: the film does
# not tear, it thins to 1.5 (film of 3 nm) .. 1.9 nm (30 nm) at 90 deg, where U' h balances s; and
#   g'(h) = (mu_law - m) + h f(h) = 2 alpha / h^3 - m + s kappa / (1 + x)^2,
# < 0 only on thick films with m > 0 (bodies below some um).
# Checked against the whole liquid surface around a straight 90 deg edge (Young-Laplace in 2D, U' of the distance to the
# wall, no small slopes): thickness at the edge 1.84 against 1.64 nm on the bisector and 2.00 nm where the face begins,
# 0.3 % too thin one healing length from the edge (film of 10 nm on silica).
#
# One form for all: points with weights "turn x length" [m], the basis of a film element there, energy rho sum w e(h).
#   sharp edge: each of its two faces takes theta / 2, with its own alpha and V (V of its nearest quadrature point);
#               outline: a ring, length 2 pi r, one dof; 3D: Gauss points along the mesh edges of the crease
#   rounded:    the quadrature points of the bent elements, turn density kappa dA, times the share
#               w = 1 up to R = WHOLE a, 0 from R = NONE a on, smooth between;  a = sqrt(alpha / s), 1 nm on silica
# a sets the thickness at an edge for every film, so R / a tells where R / (R + h) matters. What is left out beyond
# NONE a is below 0.5 % of a splitting. w = 1 everywhere would be right for the film at rest, but in the waves the
# stiffness without the same factor in capacity, inertia and volume shifts the frequencies on round bodies the wrong
# way, by h / R.
# A bend counts by what it has over the other principal curvature: a small sphere has no edge, a thin wire has one.
#
# Which edges. Outline: turns of SHARP_TURN or more between two coated walls, but not the corners of arcs drawn as
# polygons (space_curve.drawn_bends; the solver warns where their bend counts). 3D: creases of SHARP_TURN or more where
# the mesh has curved elements, of FACET_TURN on flat facets, which may stand for a round wall (warning of the solver).
# None: where the film ends, at the rim of a full hole, on the axis, where more than two coated faces share a mesh edge
# (solids that touch). On a mirror plane a face forms an edge with its image: the drawn half has theta / 2.
#
# Newton. g has the part -m h, so the thickness at an edge pulls on mu_0: static_profile. A film at rest with g' < 0 at
# an edge is checked for stability there. Mesh: elements of the healing length at an edge give the frequencies of a disk
# of 0.5 um to 0.7 % (outline) and 2 % (3D), first order in their size; the solver warns from twice that length on.
#
# Left out. The helium in the wedge itself, theta h^2 / 2 per length, is in no volume, mass or capacity, as the flat
# measure has it: 3e-18 m^2 at 90 deg, 9e-4 of 10 nm on a disk of 0.5 um, less on wider bodies. Corners where creases
# meet in 3D (a solid angle x s h^2). The attraction near an edge, weaker than U' of the nearest wall. A vibration that
# changes theta.
from dataclasses import dataclass

import numpy as np

from .laws import SurfaceLaw, VanDerWaals

SHARP_TURN = 30.0              # [deg] smallest turn of an edge
WHOLE, NONE = 5.0, 20.0        # radius of an edge / sqrt(alpha / s) up to which it has the whole force, from which none
_STEP_POINTS, _STEP_WEIGHTS = (0.5 * (values + shift)
                               for values, shift in zip(np.polynomial.legendre.leggauss(8), (1.0, 0.0)))


@dataclass(frozen=True, eq=False)
class SharpEdges:
    """Points on the sharp edges, once for each face: element (p,) film element, basis (p, n) of its dofs, weights (p,)
    = half the turn x length [m], sample (p,) index of its nearest quadrature point in the flat (m, q)."""
    element: np.ndarray
    basis: np.ndarray
    weights: np.ndarray
    sample: np.ndarray


# ---- finding them ----
def sharp_edges_of(space, mirror_axes=()) -> SharpEdges:
    """The sharp convex edges of an outline or surface film space (module header)."""
    return (_rings if space.kind == 'outline' else _creases)(space, sorted(set(mirror_axes)))


def _rings(space, mirror_axes) -> SharpEdges:
    from .filling import FACET_TURN
    from .space_curve import chain_pairs, curve_basis, drawn_bends, end_tangents, signed_turn
    mesh, limit = space.mesh, SHARP_TURN * (1.0 - 1e-9)
    tail, head, leaving, arriving = end_tangents(space)
    first, second = chain_pairs(space)
    turn = signed_turn(arriving[first], leaving[second])
    walls, arcs = ~space.free_surface, drawn_bends(space, FACET_TURN) != 0.0
    keep = walls[first] & walls[second] & (turn >= np.where(arcs[first] | arcs[second], FACET_TURN, limit))
    found = [(first[keep], turn[keep], True), (second[keep], turn[keep], False)]              # True: at its head
    if 1 in mirror_axes:                                                                      # a face and its image
        near, flip = 1e-9 * np.ptp(mesh.points, axis=0).max(), np.array([-1.0, 1.0])
        for elements, at_head in ((np.setdiff1d(second, first), True), (np.setdiff1d(first, second), False)):
            heights = (head if at_head else tail)[elements, 1]
            along = (arriving if at_head else leaving)[elements]
            turn = signed_turn(along, along * flip) if at_head else signed_turn(along * flip, along)
            on_plane = np.minimum(np.abs(heights - mesh.window[1]), np.abs(heights - mesh.window[3])) < near
            keep = on_plane & walls[elements] & (turn >= limit)
            found.append((elements[keep], turn[keep], at_head))
    element, turn = (np.concatenate([entry[k] for entry in found]) for k in range(2))
    at_head = np.concatenate([np.full(len(entry[0]), entry[2]) for entry in found])
    radius = np.where(at_head, head[element, 0], tail[element, 0]) - float(mesh.window[0])
    t = np.where(space.forward[element] == at_head, 1.0, 0.0)                                 # reference coordinate
    return SharpEdges(element, curve_basis(space.order, t), np.pi * np.radians(turn) * radius,
                      element * space.n_points + np.where(t > 0.5, space.n_points - 1, 0))


def _creases(space, mirror_axes) -> SharpEdges:
    from ...fem.assembly3d import _face_basis
    from ...fem.dofs3d import face_entities
    from ...fem.quadrature import gauss_line
    from .filling import FACET_TURN, corner_ridges
    from .space_curve import curve_basis_slopes
    mesh = space.mesh
    limit = SHARP_TURN if mesh.curved else FACET_TURN
    pairs = corner_ridges(space, mirror_axes, 0.5 * limit, convex=True)           # by mean normals of the faces
    single = np.flatnonzero(~pairs.crowded)
    first, second, edges, mirrored = (getattr(pairs, name)[single] for name in ('first', 'second', 'edge', 'mirrored'))
    faces = np.stack([first, second], axis=1)
    side = np.argmax(face_entities(mesh, 2, space.element_entities[faces.ravel()])[:, 3:]
                     == mesh.n_points + np.repeat(edges, 2)[:, None], axis=1)      # ab, ac, bc of the face
    normals = _normals_at(space, faces.ravel(), side).reshape(-1, 2, 3)
    across = pairs.first_normal[single] - pairs.second_normal[single]              # along the axis of the mirror
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-300)
    image = normals[:, 0] - 2.0 * (normals[:, 0] * across).sum(axis=1)[:, None] * across
    other = np.where(mirrored[:, None], image, normals[:, 1])
    turn = np.degrees(np.arccos(np.clip((normals[:, 0] * other).sum(axis=1), -1.0, 1.0)))
    sharp = turn >= limit * (1.0 - 1e-9)
    kept = np.stack([sharp, sharp & ~mirrored], axis=1).ravel()                    # an image has no element of its own
    element, side, edge, turn = faces.ravel()[kept], side[kept], np.repeat(edges, 2)[kept], np.repeat(turn, 2)[kept]
    t, rule = gauss_line(5)
    ends = mesh.points[mesh.edges[edge]]                                                          # (e, 2, 3)
    curved = space.order == 2 and mesh.curved
    nodes = np.concatenate([ends, mesh.edge_midpoints[edge][:, None]], axis=1) if curved else ends
    speed = np.linalg.norm(np.einsum('qn,enc->eqc', curve_basis_slopes(2 if curved else 1, t), nodes), axis=-1)
    table = np.zeros((3, len(t), 3))                                               # barycentrics along ab, ac, bc
    for number, (low, high) in enumerate(((0, 1), (0, 2), (1, 2))):
        table[number, :, low], table[number, :, high] = 1.0 - t, t
    basis = np.stack([_face_basis(space.order, entry) for entry in table])[side]                   # (e, q, n)
    nearest = np.argmin(((table[:, :, None] - space.reference_points) ** 2).sum(axis=-1), axis=-1)[side]
    return SharpEdges(np.repeat(element, len(t)), basis.reshape(-1, basis.shape[-1]),
                      (0.5 * np.radians(turn)[:, None] * speed * rule).ravel(),
                      (element[:, None] * space.n_points + nearest).ravel())


def _normals_at(space, elements, side) -> np.ndarray:
    """(k, 3) unit outward normals at the middle of the mesh edge `side` (ab, ac, bc) of film elements in 3D."""
    from ...fem.assembly3d import _face_basis_derivatives
    from ...fem.dofs3d import face_entities
    mesh = space.mesh
    if not mesh.curved:
        return space.normals[elements, 0]
    entities = face_entities(mesh, 2, space.element_entities[elements])
    nodes = np.concatenate([mesh.points[entities[:, :3]], mesh.edge_midpoints[entities[:, 3:] - mesh.n_points]], axis=1)
    slopes = _face_basis_derivatives(2, np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]))[side]
    tangents = np.einsum('kna,knc->kac', slopes, nodes)
    normals = np.cross(tangents[:, 0], tangents[:, 1])
    normals *= np.sign((normals * space.normals[elements].mean(axis=1)).sum(axis=1))[:, None]
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


# ---- the force ----
def edge_force(space, sharp, law, tension):
    """EdgeForce of a film space with its SharpEdges, the film law and s = tension [m^3/s^2]; None without an edge."""
    if not tension > 0.0:
        return None
    alpha = np.broadcast_to(law.vdw.alpha, space.weights.shape).ravel()
    convex = np.where(space.free_surface[:, None, None], 0.0, np.maximum(-space.curvatures, 0.0))
    bend = convex[..., 0] - convex[..., 1]
    bend = (np.maximum(bend, 0.0) if space.kind == 'outline' else np.abs(bend)).ravel()      # an outline: along the arc
    ratio = bend * np.sqrt(alpha / tension)                                                       # a / R
    places = np.flatnonzero(ratio * NONE > 1.0)
    if not (len(sharp.element) or places.size):
        return None
    share = np.clip((NONE - 1.0 / ratio[places]) / (NONE - WHOLE), 0.0, 1.0)
    share = share ** 2 * (3.0 - 2.0 * share)
    sample = np.concatenate([sharp.sample, places])
    own = SurfaceLaw(VanDerWaals(alpha[sample], law.retardation_length), tension, 1.0,
                     np.asarray(space.curvatures).reshape(-1, 2)[sample])
    return EdgeForce(space=space, element=np.concatenate([sharp.element, places // space.n_points]), sample=sample,
                     basis=np.concatenate([sharp.basis, space._basis[places % space.n_points]]),
                     weights=np.concatenate([sharp.weights, space.weights.ravel()[places] * bend[places] * share]),
                     line=np.where(np.arange(len(sample)) < len(sharp.element), tension, 0.0), law=own)


@dataclass(frozen=True, eq=False)
class EdgeForce:
    """The points p of module header "One form for all": element, basis, sample as SharpEdges, weights w (p,) [m], law
    their film law, line = s at sharp edges, 0 on rounded ones. h, pull: thickness and m = mu_0 - V at the points."""
    space: object
    element: np.ndarray
    sample: np.ndarray
    basis: np.ndarray
    weights: np.ndarray
    line: np.ndarray
    law: object

    def values(self, field) -> np.ndarray:
        """(p,) of a film field (n_dofs,)."""
        return (np.asarray(field)[self.space.element_dofs[self.element]] * self.basis).sum(axis=1)

    def pull(self, chemical_potential, potential) -> np.ndarray:
        """(p,) m [m^2/s^2]; chemical_potential (parts,), potential (m, q)."""
        return (chemical_potential[self.space.component_of_element[self.element]]
                - np.asarray(potential).ravel()[self.sample])

    # ---- g and its derivatives by h ----
    def force(self, h, pull) -> np.ndarray:
        """g [m^3/s^2]."""
        return h * (self.law.chemical_potential(h) - pull) + self.line

    def slope(self, h, pull) -> np.ndarray:
        """g' [m^2/s^2]."""
        return self.law.chemical_potential(h) - pull + h * self.law.restoring(h)

    def second_slope(self, h) -> np.ndarray:
        """g'' [m/s^2]."""
        return 2.0 * self.law.restoring(h) + h * self.law.third_derivative(h)

    def third_slope(self, h) -> np.ndarray:
        """g''' [1/s^2]."""
        return 3.0 * self.law.third_derivative(h) + h * self.law.fourth_derivative(h)

    def mean_change(self, h, pull, first, last) -> tuple:
        """(D, dD/dlast), D [m^3/s^2] = mean of g(h + s) - g(h) over s from `first` to `last` (as
        laws.mean_potential_change)."""
        steps = first + _STEP_POINTS[:, None] * (last - first)
        change = self.force(h + steps, pull) - self.force(h, pull)
        return _STEP_WEIGHTS @ change, (_STEP_WEIGHTS * _STEP_POINTS) @ self.slope(h + steps, pull)

    def energy_remainder(self, h, pull, step) -> np.ndarray:
        """e(h + step) - e(h) - g(h) step [m^4/s^2], e' = g."""
        return step * self.mean_change(h, pull, 0.0, step)[0]

    # ---- integrals over the edges ----
    def integral(self, density):
        """sum w density."""
        return (self.weights * density).sum()[()]

    def load(self, density) -> np.ndarray:
        """(n_dofs,) sum w density v."""
        from ...fem.fixed_pattern import scatter_add
        result = np.zeros(self.space.n_dofs, dtype=np.asarray(density).dtype)
        scatter_add(result, self.space.element_dofs[self.element], (self.weights * density)[:, None] * self.basis)
        return result

    def blocks(self, density) -> np.ndarray:
        """(m, n^2) element blocks of sum w density u v."""
        count = self.basis.shape[1]
        result = np.zeros((self.space.n_elements, count * count))
        own = (self.weights * density)[:, None, None] * self.basis[:, :, None] * self.basis[:, None, :]
        np.add.at(result, self.element, own.reshape(len(own), -1))
        return result

    def matrix(self, density, space=None):
        """CSR of blocks on the pattern of `space` (None: the own one; one of another order has the same)."""
        return (self.space if space is None else space)._matrix(self.blocks(density))

    def at_rest(self, thickness, chemical_potential, potential, density):
        """EdgesAtRest at a thickness (n_dofs,)."""
        return EdgesAtRest(self, self.values(thickness), self.pull(chemical_potential, potential), float(density))


@dataclass(frozen=True, eq=False)
class EdgesAtRest:
    """EdgeForce about a film at rest: thickness and pull (p,), density rho [kg/m^3]."""
    points: EdgeForce
    thickness: np.ndarray
    pull: np.ndarray
    density: float

    @property
    def stiffness(self) -> np.ndarray:
        """(p,) rho g': second derivative of the energy per w."""
        return self.density * self.points.slope(self.thickness, self.pull)

    def matrix(self, space=None):
        """CSR of the stiffness, a part of LinearFilm.restoring_matrix."""
        return self.points.matrix(self.stiffness, space)

    def energy(self, change) -> float:
        """[J] above rest with a thickness change (n_dofs,) of any size: rho (E(d + eta) - E(d) - E'(d) eta)."""
        return self.density * float(self.points.integral(self.points.energy_remainder(self.thickness, self.pull,
                                                                                    self.points.values(change))))

    def energy_at_points(self, change) -> np.ndarray:
        """(m, q) [J] (1/2) stiffness |eta|^2 of a small phasor (n_dofs,), at the nearest quadrature points."""
        edges, shape = self.points, self.points.space.weights.shape
        energy = 0.5 * edges.weights * self.stiffness * np.abs(edges.values(change)) ** 2
        return np.bincount(edges.sample, energy, shape[0] * shape[1]).reshape(shape)

    def step_force(self, first, last) -> tuple:
        """(load (n_dofs,), its element blocks (m, n^2) by `last`) of the force of a time step between two thickness
        changes (n_dofs,) that keeps the energy (nonlinear.py)."""
        points = self.points
        mean, slope = points.mean_change(self.thickness, self.pull, points.values(first), points.values(last))
        return points.load(self.density * mean), points.blocks(self.density * slope)


def typical_thickness(space, local) -> float:
    """[m] exceeded on half of the film: that of its faces, not of the thin strips along edges. local (m, q)."""
    films = ~space.free_surface
    values, weights = local[films].ravel(), space.weights[films].ravel()
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(total, 0.5 * total[-1])]])
