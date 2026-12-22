"""Curved (second-order isoparametric) tetrahedra: analytic surfaces (spheres, cylinder mantles) of the gmsh solids,
mid-edge geometry nodes snapped onto them (TetrahedronMesh.edge_midpoints) with a validity check, the P2 element map
with per-point Jacobians, its Newton inverse, and the P2 face map (points, area elements, normals). Host numpy."""
# Geometry: an element maps the reference tetrahedron by the P2 Lagrange basis of elements3d (corners, then the
# midpoints of LOCAL_EDGES) on its 4 corner nodes and the 6 mesh.edge_midpoints of its edges; x(xi), J = dx / dxi per
# point. An edge of a boundary / interface face (surface_faces) whose three nodes lie on one analytic surface (within
# SURFACE_RTOL of its radius) takes the chord midpoint projected onto that surface (interior chords between surface
# nodes stay straight: bending them folds elements); every other edge keeps its chord midpoint, so its elements stay
# affine (TetrahedronMesh.curved_elements: the assemblers' straight fast path). Nedelec functions on a curved element
# map covariantly per point (W = J^-T W_ref, curl W = J curl_ref W / det J; fem.assembly3d, sampling3d,
# nedelec_faces3d).
# gmsh puts surface nodes on the CAD surface, so its sphere and cylinder nodes pass the surface test; the mid-edge nodes
# come from the exact surface here instead of gmsh's own second-order meshes (exact for the analytic primitives, no
# change of gmsh's output or cache). Prism lofts (arcs of tapered shapes) and CAD surfaces stay faceted (open).
# Validity: det J (cubic) at the CHECK_LATTICE lattice points (corners, edges, faces, inside) and the rule points of
# tetrahedron_rule(CHECK_DEGREE) of every curved element keeps the affine sign and at least MIN_JACOBIAN_RATIO of the
# affine |det J|: a folded element (det J <= 0) raises, those below the ratio are counted (mesh.thin_elements) and
# go to model_check.refuse (core.model_check: refuse_thin_elements, for every build, also on a kept mesh); refine near
# the surface. A sampled bound, not a Bernstein-coefficient proof.
import hashlib
from dataclasses import dataclass, replace

import numpy as np

from ..core.model_check import STRICT
from .elements3d import lagrange_basis_3d, tetrahedron_geometry
from .quadrature3d import tetrahedron_rule

SURFACE_RTOL = 1e-6        # x the radius: a node this close to an analytic surface lies on it
MIN_JACOBIAN_RATIO = 0.2   # curved det J / affine det J at the check points of every curved element (validity)
CHECK_DEGREE = 4           # tetrahedron_rule of the validity check (plus the lattice points)
CHECK_LATTICE = 6          # lattice degree of the validity check points (84 points: 5 per edge, 10 per face)
INTERSECTION_SWEEPS = 50   # alternating projections of an edge midpoint lying on two surfaces
NEWTON_STEPS = 20          # Newton iterations of the inverse P2 map
NEWTON_TOLERANCE = 1e-12   # |xi step| at which the inverse map stops
CHUNK_ELEMENTS = 4096      # elements per vectorised block
_FRAME_AXES = {2: (0, 1, 2), 0: (1, 2, 0), 1: (0, 2, 1)}   # gmsh3d.FRAME_AXES: axis -> (first, second, along)


@dataclass(frozen=True, eq=False)
class AnalyticSurface:
    """Sphere (centre (3,), radius) or cylinder mantle (centre (3,) on its axis at `start`, radius, axis 0 / 1 / 2,
    length along +axis) [m]."""
    kind: str
    centre: np.ndarray
    radius: float
    axis: int = 2
    length: float = 0.0

    def _radial(self, points):
        offsets = np.asarray(points, dtype=np.float64) - self.centre
        if self.kind == 'sphere':
            return offsets, np.ones(len(offsets), dtype=bool)
        along = offsets[:, self.axis].copy()
        offsets[:, self.axis] = 0.0
        slack = SURFACE_RTOL * self.radius
        return offsets, (along >= -slack) & (along <= self.length + slack)

    def distance(self, points) -> np.ndarray:
        """(n,) distance [m] of points (n, 3) from the sphere / the infinite cylinder mantle."""
        offsets, _ = self._radial(points)
        return np.abs(np.linalg.norm(offsets, axis=1) - self.radius)

    def on_surface(self, points) -> np.ndarray:
        """Bool per point (n, 3): on the sphere / on the cylinder mantle between its ends."""
        offsets, within = self._radial(points)
        return within & (np.abs(np.linalg.norm(offsets, axis=1) - self.radius) <= SURFACE_RTOL * self.radius)

    def project(self, points) -> np.ndarray:
        """(n, 3) radial projection onto the surface (sphere: from the centre; cylinder: from the axis)."""
        points = np.asarray(points, dtype=np.float64)
        offsets, _ = self._radial(points)
        distance = np.linalg.norm(offsets, axis=1, keepdims=True)
        if not (distance > 0.0).all():
            raise ValueError('curved geometry: a point lies on the centre / axis of its surface')
        return points + offsets * (self.radius / distance - 1.0)


def solid_surfaces(solids) -> tuple:
    """AnalyticSurfaces of fem.gmsh3d Solids: each sphere, each cylinder's mantle (boxes, prisms: none)."""
    surfaces = []
    for solid in solids:
        if solid.kind == 'sphere':
            cx, cy, cz, radius = solid.values
            surfaces.append(AnalyticSurface('sphere', np.array([cx, cy, cz], dtype=np.float64), float(radius)))
        elif solid.kind == 'cylinder':
            first, second, start, radius, length = solid.values
            axes = _FRAME_AXES[solid.axis]
            centre = np.zeros(3)
            centre[axes[0]], centre[axes[1]], centre[axes[2]] = first, second, start
            surfaces.append(AnalyticSurface('cylinder', centre, float(radius), axis=int(solid.axis),
                                            length=float(length)))
    return tuple(surfaces)


def surface_faces(mesh) -> np.ndarray:
    """Bool per mesh face: it can lie on a geometry surface, i.e. the outer boundary or an interface (the two elements
    differ in region or mesher volume). Faces inside one volume are excluded: a face (or edge) whose nodes all lie on a
    sphere can still cut through it (a chord), and bending it would fold its elements."""
    pairs = mesh.face_elements.astype(np.int64)
    inner = pairs[:, 1] >= 0
    first, second = pairs[:, 0], np.maximum(pairs[:, 1], 0)
    separates = mesh.region[first] != mesh.region[second]
    if mesh.entities is not None:
        separates |= mesh.entities[first] != mesh.entities[second]
    return ~inner | separates


def curved_mesh(mesh, surfaces, model_check=STRICT):
    """Copy of a TetrahedronMesh with edge_midpoints: edges of the surface_faces whose three nodes lie on one surface
    take the projected chord midpoint (on two surfaces: their intersection curve, _intersection_midpoints), the rest
    the chord midpoint (interior chords stay straight). Axis-aligned flat faces (cylinder caps, the box / window planes
    clipping a solid) are never curved, though all three nodes may sit on the rim. The mesh itself when nothing curves.
    Digest updated; validity check: check_curved_elements, refuse_thin_elements."""
    from .dofs3d import _face_edges
    ends = mesh.points[mesh.edges]                       # (n_edges, 2, 3)
    midpoints = ends.mean(axis=1)
    candidates = np.flatnonzero(surface_faces(mesh))
    corners = mesh.points[mesh.faces[candidates]]        # (k, 3, 3)
    candidate_edges = _face_edges(mesh, candidates)      # (k, 3)
    # a cap / clip-plane face with its three nodes on the rim is flat: its chords cross the disc (projecting them bends
    # the plane, or fails on the axis); a true surface face never has three nodes on one axis-aligned plane
    flat_spread = np.ptp(corners, axis=1).min(axis=1)    # (k,) smallest coordinate spread of each face [m]
    holders = np.zeros((len(surfaces), mesh.n_edges), dtype=bool)
    for index, surface in enumerate(surfaces):
        on_face = surface.on_surface(corners.reshape(-1, 3)).reshape(-1, 3).all(axis=1)
        on_face &= flat_spread > SURFACE_RTOL * surface.radius
        holders[index, candidate_edges[on_face].ravel()] = True
    holder_count = holders.sum(axis=0)
    if not holder_count.any():
        return mesh
    for index, surface in enumerate(surfaces):
        single = holders[index] & (holder_count == 1)
        if single.any():
            midpoints[single] = surface.project(midpoints[single])
    shared = np.flatnonzero(holder_count > 1)
    if shared.size:
        midpoints[shared] = _intersection_midpoints(midpoints[shared], surfaces, holders[:, shared])
    digest = hashlib.sha256((mesh.digest + 'p2').encode() + midpoints.tobytes()).hexdigest()
    curved = replace(mesh, edge_midpoints=midpoints, digest=digest)
    curved = replace(curved, thin_elements=check_curved_elements(curved))
    refuse_thin_elements(curved, model_check)
    return curved


def _intersection_midpoints(points, surfaces, holders) -> np.ndarray:
    """(k, 3) chord midpoints of edges on several surfaces (holders (n_surfaces, k) bool) moved onto their intersection
    curve by alternating projections; rows not within SURFACE_RTOL of every holder after INTERSECTION_SWEEPS keep the
    chord midpoint (a straight edge: projecting onto one surface alone pulls it off the other)."""
    current = np.array(points, dtype=np.float64)
    settled = np.zeros(len(current), dtype=bool)
    for _ in range(INTERSECTION_SWEEPS):
        for surface, held in zip(surfaces, holders):
            if held.any():
                current[held] = surface.project(current[held])
        gap = np.zeros(len(current))
        for surface, held in zip(surfaces, holders):
            if held.any():
                gap[held] = np.maximum(gap[held], surface.distance(current[held]) / surface.radius)
        settled = gap <= SURFACE_RTOL
        if settled.all():
            break
    return np.where(settled[:, None], current, points)


def _check_points() -> np.ndarray:
    """(84, 3) reference points of the validity check: the degree-CHECK_LATTICE lattice of the tetrahedron (corners,
    5 points per edge, 10 per face, 10 inside). det J is cubic on a P2 element and folds first next to a bent edge:
    interior rule points alone miss negative det J on the edges / faces."""
    steps = np.arange(CHECK_LATTICE + 1)
    i, j, k = np.meshgrid(steps, steps, steps, indexing='ij')
    keep = (i + j + k) <= CHECK_LATTICE
    return np.column_stack([i[keep], j[keep], k[keep]]).astype(np.float64) / CHECK_LATTICE


def p2_determinants(mesh, elements, reference) -> np.ndarray:
    """(m, q) signed det J of the P2 map of mesh elements (m,) at shared reference points (q, 3) (no inverse: a folded
    element's zero det J stays finite)."""
    nodes = p2_nodes(mesh, elements)                                       # (m, 10, 3)
    _, gradients = lagrange_basis_3d(2, np.asarray(reference, dtype=np.float64))
    jacobian = np.einsum('qnd,mnc->mqcd', gradients, nodes)
    column_0, column_1, column_2 = jacobian[..., :, 0], jacobian[..., :, 1], jacobian[..., :, 2]
    return np.einsum('...c,...c->...', column_0, np.cross(column_1, column_2))


_REFINE_ADVICE = 'refine the mesh near the curved surfaces (curvature_factor, a surface refinement)'


def refuse_thin_elements(mesh, model_check, label='') -> None:
    """model_check.refuse for a mesh with nearly folded curved elements (mesh.thin_elements)."""
    if mesh.thin_elements:
        model_check.refuse(f'{label}curved geometry: {mesh.thin_elements} curved tetrahedra nearly fold (det J below '
                           f'{MIN_JACOBIAN_RATIO:g} of the straight element); {_REFINE_ADVICE}',
                           'the elements are used as they are: fields in them are inaccurate and the solver may need '
                           'more iterations')


def check_curved_elements(mesh) -> int:
    """Number of curved elements whose det J drops below MIN_JACOBIAN_RATIO of the affine one at the
    degree-CHECK_LATTICE lattice points (corners, edges, faces, inside) or the CHECK_DEGREE rule points; ValueError
    when it vanishes or changes sign there."""
    elements = np.flatnonzero(mesh.curved_elements())
    points = np.concatenate([_check_points(), tetrahedron_rule(CHECK_DEGREE).points])
    folded = thin = 0
    for start in range(0, elements.size, CHUNK_ELEMENTS):
        chunk = elements[start:start + CHUNK_ELEMENTS]
        determinant = p2_determinants(mesh, chunk, points)
        affine = tetrahedron_geometry(mesh, chunk).determinant
        ratio = (determinant / affine[:, None]).min(axis=1)
        folded += int((~(ratio > 0.0)).sum())
        thin += int(((ratio > 0.0) & (ratio < MIN_JACOBIAN_RATIO)).sum())
    if folded:
        raise ValueError(f'curved geometry: {folded} curved tetrahedra fold (det J <= 0); {_REFINE_ADVICE}')
    return thin


def p2_nodes(mesh, elements) -> np.ndarray:
    """(m, 10, 3) geometry nodes of mesh elements: corners, then the edge midpoints in LOCAL_EDGES order."""
    elements = np.asarray(elements, dtype=np.int64)
    return np.concatenate([mesh.points[mesh.tets[elements]], mesh.edge_midpoints[mesh.element_edges[elements]]],
                          axis=1)


def _inverse_3x3(jacobian):
    """(determinant (...,), inverse (..., 3, 3)) of (..., 3, 3) matrices by cofactors (columns' cross products)."""
    column_0, column_1, column_2 = jacobian[..., :, 0], jacobian[..., :, 1], jacobian[..., :, 2]
    adjugate = np.stack([np.cross(column_1, column_2), np.cross(column_2, column_0), np.cross(column_0, column_1)],
                        axis=-2)   # rows
    determinant = np.einsum('...c,...c->...', column_0, adjugate[..., 0, :])
    return determinant, adjugate / determinant[..., None, None]


def p2_geometry(mesh, elements, reference) -> tuple:
    """(points (m, q, 3), Jacobians J[c, d] = dx_c / dxi_d (m, q, 3, 3), signed determinants (m, q), inverses (m, q, 3,
    3)) of the P2 map of mesh elements (m,) at reference points (q, 3) shared or (m, q, 3) per element."""
    reference = np.asarray(reference, dtype=np.float64)
    nodes = p2_nodes(mesh, elements)                                       # (m, 10, 3)
    values, gradients = lagrange_basis_3d(2, reference)                    # (..., 10), (..., 10, 3)
    if reference.ndim == 2:
        points = np.einsum('qn,mnc->mqc', values, nodes)
        jacobian = np.einsum('qnd,mnc->mqcd', gradients, nodes)
    else:
        points = np.einsum('mqn,mnc->mqc', values, nodes)
        jacobian = np.einsum('mqnd,mnc->mqcd', gradients, nodes)
    determinant, inverse = _inverse_3x3(jacobian)
    return points, jacobian, determinant, inverse


def p2_reference(mesh, elements, points, start, strict=True) -> np.ndarray:
    """(p, 3) reference coordinates of physical points (p, 3) in their elements (p,) under the P2 map (Newton from
    start (p, 3), e.g. the affine coordinates); unconverged after NEWTON_STEPS: ValueError, NaN rows when not strict
    (candidate tests of point location)."""
    elements = np.asarray(elements, dtype=np.int64)
    reference = np.array(start, dtype=np.float64).reshape(-1, 3)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    active = np.arange(len(points))
    for _ in range(NEWTON_STEPS):
        if active.size == 0:
            return reference
        mapped, _, _, inverse = p2_geometry(mesh, elements[active], reference[active][:, None, :])
        step = np.einsum('pij,pj->pi', inverse[:, 0], points[active] - mapped[:, 0])
        reference[active] += step
        active = active[~(np.linalg.norm(step, axis=1) <= NEWTON_TOLERANCE)]   # NaN steps stay active
    if active.size and strict:
        raise ValueError(f'curved geometry: the inverse P2 map did not converge for {active.size} points')
    reference[active] = np.nan
    return reference


def p2_face_geometry(mesh, face_nodes, face_edges, bary) -> tuple:
    """(points (k, q, 3), area element |x_xi x x_eta| (k, q), unit normals (k, q, 3) along x_xi x x_eta) of the P2
    triangle map of faces (corner nodes (k, 3) ascending a, b, c; mesh edges ab, ac, bc (k, 3)) at face barycentrics
    (q, 3) (xi = L_b, eta = L_c). Flat faces give the chord triangle (area element 2 x area)."""
    corners = mesh.points[face_nodes]                                     # (k, 3, 3)
    middles = mesh.edge_midpoints[face_edges]                             # (k, 3, 3): ab, ac, bc
    a, b, c = bary.T
    values = np.stack([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1), 4 * a * b, 4 * a * c, 4 * b * c], axis=1)
    # d / d xi (L_b up, L_a down) and d / d eta (L_c up, L_a down)
    d_xi = np.stack([-(4 * a - 1), 4 * b - 1, np.zeros_like(a), 4 * (a - b), -4 * c, 4 * c], axis=1)
    d_eta = np.stack([-(4 * a - 1), np.zeros_like(a), 4 * c - 1, -4 * b, 4 * (a - c), 4 * b], axis=1)
    nodes = np.concatenate([corners, middles], axis=1)                    # (k, 6, 3)
    points = np.einsum('qn,knc->kqc', values, nodes)
    tangent_xi = np.einsum('qn,knc->kqc', d_xi, nodes)
    tangent_eta = np.einsum('qn,knc->kqc', d_eta, nodes)
    normal = np.cross(tangent_xi, tangent_eta)
    length = np.linalg.norm(normal, axis=2)
    return points, length, normal / length[..., None]


# ---- estimates (uncalibrated first figures) ----
CURVED_ASSEMBLY_FACTOR = 3.0   # assembly work of a curved mesh / its straight twin (per-point maps on the curved share)
_CHUNK_POINTS = 24             # points of the largest rule the curved assembly chunk evaluates (degree 6: 24)


def curved_estimates(geometry_order, n_edges) -> tuple:
    """(host items ((label, bytes), ...), assembly work factor) of a tetrahedron mesh estimate's geometry order: the edge
    midpoints and one chunk of per-point P2 maps (points, J, J^-1, det) for order 2; ((), 1.0) for straight meshes."""
    if int(geometry_order) != 2:
        return (), 1.0
    chunk = CHUNK_ELEMENTS * _CHUNK_POINTS * (3 + 9 + 9 + 1) * 8
    return ((('curved geometry: edge midpoints (float64)', 24 * int(n_edges)),
             ('curved geometry: one assembly chunk of per-point P2 maps', chunk)), CURVED_ASSEMBLY_FACTOR)
