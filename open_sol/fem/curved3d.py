"""Curved (second-order isoparametric) tetrahedra: analytic surfaces (spheres, cylinder mantles, ruled mantles between
two parallel ellipses: elliptic cylinders, cone frusta, tapered rounded corners) of the fem.gmsh3d solids, mid-edge
geometry nodes snapped onto them (TetrahedronMesh.edge_midpoints) with a validity check, the P2 element map with
per-point Jacobians, its Newton inverse, and the P2 face map (points, area elements, normals). Host numpy."""
# Geometry: an element maps the reference tetrahedron by the P2 Lagrange basis of elements3d (corners, then the
# midpoints of LOCAL_EDGES) on its 4 corner nodes and the 6 mesh.edge_midpoints of its edges; x(xi), J = dx / dxi per
# point. An edge of a boundary / interface face (surface_faces) whose three nodes lie on one analytic surface (within
# its tolerance) takes the chord midpoint projected onto that surface (interior chords between surface
# nodes stay straight: bending them folds elements); every other edge keeps its chord midpoint, so its elements stay
# affine (TetrahedronMesh.curved_elements: the assemblers' straight fast path). Nedelec functions on a curved element
# map covariantly per point (W = J^-T W_ref, curl W = J curl_ref W / det J; fem.assembly3d, sampling3d,
# nedelec_faces3d); Lagrange functions of a DofMap3D with geometry_order 2 (the solid) keep their reference values and
# take grad N = J^-T grad_ref N per point (CurvedGeometry, fem.assembly3d.rule_chunks_3d).
# Three nodes on a surface do not make a facet of it: a cylinder cap or a plane cutting the solid has such faces too
# (its chords cross the disc). A facet between two elements separates the surface's inside from its outside (the
# centroids decide, whatever the facet's orientation; where the outer element is thinner than the bulge its fourth
# node); one on the outer boundary is a facet unless it is flat on an axis plane. Edges of axis-aligned plane faces
# (caps, window, symmetry and periodic planes) stay in their planes: the projection moves only their free coordinates.
# gmsh and the swept footprint put surface nodes on the exact surface, so they pass the surface test; the mid-edge nodes
# come from the exact surface here instead of gmsh's own second-order meshes (exact for the analytic primitives, no
# change of gmsh's output or cache). A tapered or elliptic side is the ruled mantle P = c(s) + a(s) cos t e1 +
# b(s) sin t e2 with c, a, b linear in the height fraction s (RuledMantle; gmsh3d prism arcs): projected onto the
# closest point of the ellipse at the point's own height, so caps and layer planes keep their height. CAD surfaces and
# splines and r(phi) curves (sampled polygons) stay faceted.
# Validity: det J (cubic) at the CHECK_LATTICE lattice points (corners, edges, faces, inside) and the rule points of
# tetrahedron_rule(CHECK_DEGREE) of every curved element keeps the affine sign and at least MIN_JACOBIAN_RATIO of the
# affine |det J| (an element with all four nodes on one surface cannot, once three edges at a corner bend: the few of
# a gmsh mesh stay straight, _straight_slivers): a folded element (det J <= 0) raises, those below the ratio are kept
# (mesh.thin_elements) and go to model_check.refuse (core.model_check: refuse_thin_elements, for every build, also on a
# kept mesh). A sampled bound, not a Bernstein-coefficient proof.
import hashlib
from dataclasses import dataclass, replace

import numpy as np

from ..core.model_check import STRICT
from .elements3d import lagrange_basis_3d, tetrahedron_geometry
from .mesh import element_places
from .mesh3d import plane_slack
from .quadrature3d import tetrahedron_rule

SURFACE_RTOL = 1e-6        # x the radius: a node this close to an analytic surface lies on it
RULED_RTOL = 1e-4          # the same for a ruled mantle (x its smallest semi-axis: CAD section curves are fitted)
MIN_JACOBIAN_RATIO = 0.2   # curved det J / affine det J at the check points of every curved element (validity)
SLIVER_SHARE = 0.01        # of the bent edges: most that may stay straight for flat elements (_straight_slivers)
CHECK_DEGREE = 4           # tetrahedron_rule of the validity check (plus the lattice points)
CHECK_LATTICE = 6          # lattice degree of the validity check points (84 points: 5 per edge, 10 per face)
INTERSECTION_SWEEPS = 50   # alternating projections of an edge midpoint lying on two surfaces
ELLIPSE_STEPS = 80         # bracketed Newton / bisection steps of the closest point on an ellipse (a few are typical)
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

    @property
    def tolerance(self) -> float:
        """Distance [m] within which a node lies on the surface."""
        return SURFACE_RTOL * self.radius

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

    def inside(self, points) -> np.ndarray:
        """Bool per point (n, 3): on the centre / axis side of the sphere / the infinite cylinder mantle."""
        offsets, _ = self._radial(points)
        return np.linalg.norm(offsets, axis=1) < self.radius

    def project(self, points, fixed=None) -> np.ndarray:
        """(n, 3) radial projection onto the surface (sphere: from the centre; cylinder: from the axis). fixed (n, 3)
        bool: coordinates kept (an edge in an axis plane), the free ones scaled onto the surface about the centre; a
        row the plane allows no such point for stays off the surface (callers test distance)."""
        points = np.asarray(points, dtype=np.float64)
        offsets, _ = self._radial(points)
        if fixed is not None:
            held = np.where(fixed, offsets, 0.0)
            free = offsets - held
            length = np.linalg.norm(free, axis=1, keepdims=True)
            wanted = self.radius ** 2 - np.sum(held ** 2, axis=1, keepdims=True)
            usable = (length > 0.0) & (wanted > 0.0)
            scale = np.sqrt(np.where(usable, wanted, 0.0)) / np.where(usable, length, 1.0)
            return points + free * np.where(usable, scale - 1.0, 0.0)
        distance = np.linalg.norm(offsets, axis=1, keepdims=True)
        if not (distance > 0.0).all():
            raise ValueError('curved geometry: a point lies on the centre / axis of its surface')
        return points + offsets * (self.radius / distance - 1.0)


def ellipse_angles(first, second, semi_first, semi_second) -> np.ndarray:
    """(n,) eccentric angle t in [0, pi / 2] of the point (a cos t, b sin t) of the ellipse closest to (u, v), u, v >=
    0 (first, second), semi-axes a, b (n,) > 0: the root of g(t) = -(a^2 - b^2) sin t cos t + u a sin t - v b cos t
    (half the derivative of the squared distance; g(0) <= 0 <= g(pi / 2)) by Newton steps from the angle of the scaled
    point, replaced by a bisection where they leave the bracket. A circle returns atan2(v, u)."""
    difference = semi_first ** 2 - semi_second ** 2
    along, across = first * semi_first, second * semi_second
    angle = np.arctan2(second * semi_first, first * semi_second)
    circle = semi_first == semi_second
    angle = np.where(circle, np.arctan2(second, first), angle)
    low, high = np.zeros_like(angle), np.full_like(angle, 0.5 * np.pi)
    for _ in range(ELLIPSE_STEPS):
        sine, cosine = np.sin(angle), np.cos(angle)
        value = -difference * sine * cosine + along * sine - across * cosine
        slope = -difference * (cosine ** 2 - sine ** 2) + along * cosine + across * sine
        low = np.where(value < 0.0, angle, low)
        high = np.where(value > 0.0, angle, high)
        newton = angle - value / np.where(slope > 0.0, slope, 1.0)
        usable = (slope > 0.0) & (newton >= low) & (newton <= high)
        following = np.where(value == 0.0, angle, np.where(usable, newton, 0.5 * (low + high)))
        step = np.abs(following - angle)
        angle = following
        if not (step > 1e-15).any():
            break
    return angle


@dataclass(frozen=True, eq=False)
class RuledMantle:
    """Ruled side between two parallel ellipses (or quarter ellipses: the first quadrant of e1, e2) of one orientation:
    along axis 0 / 1 / 2 from start over length [m]; in-plane frame (_FRAME_AXES) centres (2,), unit vectors e1, e2
    (2,) and semi-axes (a, b) [m] at both ends (each a (2, 2) array [end, component]), linear in between. Covers
    elliptic cylinders, circular and elliptic cone frusta and the tapered corners of rounded rectangles."""
    axis: int
    start: float
    length: float
    centres: np.ndarray
    directions: np.ndarray    # (2, 2): e1, e2 (perpendicular)
    semi_axes: np.ndarray     # (2, 2): (a, b) at start, at start + length
    quarter: bool = False
    kind: str = 'ruled'

    @property
    def radius(self) -> float:
        """Smallest semi-axis [m] (the length scale of the tolerances)."""
        return float(np.min(self.semi_axes))

    @property
    def tolerance(self) -> float:
        return RULED_RTOL * self.radius

    def _local(self, points) -> tuple:
        """(u, v along e1, e2 from the centre at the point's height, a, b there, bool: height within the ends)."""
        points = np.asarray(points, dtype=np.float64)
        axes = _FRAME_AXES[self.axis]
        height = points[:, axes[2]] - self.start
        fraction = np.clip(height / self.length, 0.0, 1.0)[:, None]
        centre = self.centres[0] + fraction * (self.centres[1] - self.centres[0])
        semi = self.semi_axes[0] + fraction * (self.semi_axes[1] - self.semi_axes[0])
        local = (points[:, list(axes[:2])] - centre) @ self.directions.T
        within = (height >= -self.tolerance) & (height <= self.length + self.tolerance)
        return local[:, 0], local[:, 1], semi[:, 0], semi[:, 1], within

    def distance(self, points) -> np.ndarray:
        """(n,) in-plane distance [m] of points (n, 3) from the ellipse at their height, to first order (|F| / |grad F|
        of F = u^2 / a^2 + v^2 / b^2 - 1; exact on it)."""
        u, v, a, b, _ = self._local(points)
        slope = 2.0 * np.hypot(u / a ** 2, v / b ** 2)
        return np.abs((u / a) ** 2 + (v / b) ** 2 - 1.0) / np.where(slope > 0.0, slope, 1.0 / self.radius)

    def on_surface(self, points) -> np.ndarray:
        """Bool per point (n, 3): on the mantle between its ends (a quarter: within its quadrant)."""
        u, v, _, _, within = self._local(points)
        if self.quarter:
            within &= (u >= -self.tolerance) & (v >= -self.tolerance)
        return within & (self.distance(points) <= self.tolerance)

    def inside(self, points) -> np.ndarray:
        """Bool per point (n, 3): inside the full ellipse at its height."""
        u, v, a, b, _ = self._local(points)
        return (u / a) ** 2 + (v / b) ** 2 < 1.0

    def project(self, points, fixed=None) -> np.ndarray:
        """(n, 3) closest point of the ellipse at each point's height (ellipse_angles). fixed (n, 3) bool: coordinates
        kept, by alternating with the projection (at most INTERSECTION_SWEEPS sweeps; callers test distance)."""
        points = np.asarray(points, dtype=np.float64)
        axes = _FRAME_AXES[self.axis]
        current = points.copy()
        for _ in range(1 if fixed is None else INTERSECTION_SWEEPS):
            u, v, a, b, _ = self._local(current)
            if not ((u != 0.0) | (v != 0.0)).all():
                raise ValueError('curved geometry: a point lies on the centre / axis of its surface')
            angle = ellipse_angles(np.abs(u), np.abs(v), a, b)
            shift = np.stack([np.copysign(a * np.cos(angle), u) - u, np.copysign(b * np.sin(angle), v) - v], axis=1)
            current[:, list(axes[:2])] += shift @ self.directions
            if fixed is None:
                break
            current = np.where(fixed, points, current)
            if (self.distance(current) <= 1e-3 * SURFACE_RTOL * self.radius).all():
                break
        return current


def _ruled_mantles(solid) -> list:
    """RuledMantles of the arc segments of a gmsh3d prism: one full mantle for a loop of four quarter arcs about one
    centre (circle, ellipse), else one quarter per arc; ValueError when the two ends of an arc are not parallel (the
    ruled side is then no family of ellipses)."""
    start, end = (float(value) for value in solid.values)
    bottom, top = solid.loops
    count = len(bottom)

    def arc(loop, index):   # centre (2,), radius vectors to the arc's two ends (2, 2)
        vertex, centre = loop[index]
        centre = np.asarray(centre, dtype=np.float64)
        return centre, np.array([np.asarray(vertex, dtype=np.float64) - centre,
                                 np.asarray(loop[(index + 1) % count][0], dtype=np.float64) - centre])
    arcs = [index for index in range(count) if bottom[index][1] is not None]
    full = len(arcs) == 4 == count and all(np.allclose(loop[index][1], loop[0][1], rtol=0.0,
                                                       atol=1e-12 * (abs(end - start) + np.ptp(
                                                           [vertex for vertex, _ in loop])))
                                           for loop in (bottom, top) for index in arcs)
    mantles = []
    for index in arcs[:1] if full else arcs:
        ends = [arc(loop, index) for loop in (bottom, top)]
        semi_axes = np.array([np.linalg.norm(radii, axis=1) for _, radii in ends])
        units = [radii / lengths[:, None] for (_, radii), lengths in zip(ends, semi_axes)]
        if np.abs(units[0] - units[1]).max() > 1e-9:
            raise ValueError(f"curved geometry: solid '{solid.name}': the radii of arc {index} turn between the two "
                             'ends of the prism; its side is no ruled mantle of parallel ellipses')
        mantles.append(RuledMantle(axis=int(solid.axis), start=start, length=end - start,
                                   centres=np.array([centre for centre, _ in ends]), directions=units[0],
                                   semi_axes=semi_axes, quarter=not full))
    return mantles


def solid_surfaces(solids) -> tuple:
    """Curved surfaces of fem.gmsh3d Solids: each sphere and cylinder mantle (AnalyticSurface), the arcs of each prism
    (RuledMantle); boxes and the straight sides of prisms have none."""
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
        elif solid.kind == 'prism':
            surfaces.extend(_ruled_mantles(solid))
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
    """Copy of a TetrahedronMesh with edge_midpoints: edges of the surface facets (_facets) take the projected chord
    midpoint (on two surfaces: their intersection curve, _intersection_midpoints; in an axis plane: within it), the
    rest the chord midpoint (interior chords stay straight). The mesh itself when nothing curves. Digest updated;
    validity check: check_curved_elements, refuse_thin_elements."""
    from .dofs3d import _face_edges
    chords = mesh.points[mesh.edges].mean(axis=1)        # (n_edges, 3)
    candidates = np.flatnonzero(surface_faces(mesh))
    corners = mesh.points[mesh.faces[candidates]]        # (k, 3, 3)
    candidate_edges = _face_edges(mesh, candidates)      # (k, 3)
    spread = np.ptp(corners, axis=1)                     # (k, 3) coordinate spreads of each face [m]
    sides = _sides(mesh, candidates)
    holders = np.zeros((len(surfaces), mesh.n_edges), dtype=bool)
    facets = np.zeros(len(candidates), dtype=bool)
    for index, surface in enumerate(surfaces):
        on_face = _facets(surface, corners, spread, *sides)
        holders[index, candidate_edges[on_face].ravel()] = True
        facets |= on_face
    holder_count = holders.sum(axis=0)
    if not holder_count.any():
        return mesh
    slack = plane_slack(mesh.bounds)
    pairs = mesh.face_elements[candidates]
    real = (pairs[:, 1] < 0) | (mesh.region[pairs[:, 0]] != mesh.region[np.maximum(pairs[:, 1], 0)])
    planes = np.zeros((mesh.n_edges, 3), dtype=bool)     # coordinates an edge keeps: it bounds a real face flat on them
    for axis in range(3):   # not the swept continuation of a mantle's facets above its object, flat by chance
        planes[candidate_edges[real & ~facets & (spread[:, axis] <= slack)].ravel(), axis] = True
    midpoints = chords.copy()
    for index, surface in enumerate(surfaces):
        single = np.flatnonzero(holders[index] & (holder_count == 1))
        if not single.size:
            continue
        midpoints[single] = surface.project(chords[single])
        left = single[(planes[single] & (np.abs(midpoints[single] - chords[single]) > slack)).any(axis=1)]
        if left.size:   # e.g. a sphere cut by a window plane beside its centre: along the cut circle
            moved = surface.project(chords[left], planes[left])
            reached = surface.distance(moved) <= SURFACE_RTOL * surface.radius
            midpoints[left] = np.where(reached[:, None], moved, chords[left])
    shared = np.flatnonzero(holder_count > 1)
    if shared.size:
        midpoints[shared] = _intersection_midpoints(chords[shared], surfaces, holders[:, shared], planes[shared])
    kept = _straight_slivers(mesh, midpoints, chords, surfaces)
    n_straight = int(np.count_nonzero((kept != midpoints).any(axis=1)))
    if n_straight:
        mesh = replace(mesh, straight_edges=(n_straight, int(np.count_nonzero((midpoints != chords).any(axis=1)))))
    return with_midpoints(mesh, kept, model_check)


def _straight_slivers(mesh, midpoints, chords, surfaces) -> np.ndarray:
    """midpoints with straight edges on the elements that fold because all four nodes lie on one surface: bent edges
    are tangent to it, so three of them at a corner span no volume. A mesher leaves a few (a flat element over an edge
    where two facets form a valley). Unchanged when that takes more than SLIVER_SHARE of the bent edges: the mesh is
    then refused."""
    bent = (midpoints != chords).any(axis=1)
    elements = np.flatnonzero(bent[mesh.element_edges].sum(axis=1) >= 3)
    on_one = np.zeros(len(elements), dtype=bool)
    nodes, where = np.unique(mesh.tets[elements], return_inverse=True)
    for surface in surfaces:
        on_one |= surface.on_surface(mesh.points[nodes])[where.reshape(-1, 4)].all(axis=1)
    elements = elements[on_one]
    if not elements.size:
        return midpoints
    folding = elements[_jacobian_ratios(replace(mesh, edge_midpoints=midpoints), elements) < MIN_JACOBIAN_RATIO]
    edges = np.unique(mesh.element_edges[folding])
    if np.count_nonzero(bent[edges]) > SLIVER_SHARE * np.count_nonzero(bent):
        return midpoints
    midpoints = midpoints.copy()
    midpoints[edges] = chords[edges]
    return midpoints


def with_midpoints(mesh, midpoints, model_check=STRICT, advice=None):
    """Copy of a TetrahedronMesh with the edge midpoints (n_edges, 3) [m], judged (check_curved_elements,
    refuse_thin_elements); digest updated. advice: the remedy a refusal names (default FOLD_ADVICE)."""
    digest = hashlib.sha256((mesh.digest + 'p2').encode() + midpoints.tobytes()).hexdigest()
    curved = replace(mesh, edge_midpoints=midpoints, digest=digest)
    curved = replace(curved, thin_elements=check_curved_elements(curved, advice))
    refuse_thin_elements(curved, model_check, advice=advice)
    return curved


def _sides(mesh, faces) -> tuple:
    """(centroids of the elements on both sides of mesh faces, their nodes off the face, each (k, 2, 3), bool (k,): two
    sides; else both are those of the one element)."""
    pairs = mesh.face_elements[faces].astype(np.int64)
    elements = np.where(pairs >= 0, pairs, pairs[:, :1])
    nodes = mesh.tets[elements].astype(np.int64).sum(axis=2) - mesh.faces[faces].astype(np.int64).sum(axis=1)[:, None]
    return mesh.centroids()[elements], mesh.points[nodes], pairs[:, 1] >= 0


def _facets(surface, corners, spread, centroids, opposite, inner) -> np.ndarray:
    """Bool per face (corners (k, 3, 3), coordinate spreads (k, 3), _sides): a facet of the surface. Its three nodes lie
    on it and it separates the surface's inside from its outside: the centroids of its two elements do, or, where the
    outer element is thinner than the bulge over the facet, its fourth node is outside; on the outer boundary (one
    side) it is not flat on an axis plane (the caps and the box planes clipping a solid)."""
    on_face = surface.on_surface(corners.reshape(-1, 3)).reshape(-1, 3).all(axis=1)
    rows = np.flatnonzero(on_face)
    inside = surface.inside(centroids[rows].reshape(-1, 3)).reshape(-1, 2)
    slanted = spread[rows].min(axis=1) > SURFACE_RTOL * surface.radius
    on_face[rows] = np.where(inner[rows], inside[:, 0] != inside[:, 1], slanted)
    unclear = rows[inner[rows] & inside.all(axis=1)]
    if unclear.size:
        middles = corners[unclear].mean(axis=1)
        outward = surface.project(middles) - middles
        normals = np.cross(corners[unclear, 1] - corners[unclear, 0], corners[unclear, 2] - corners[unclear, 0])
        along = np.abs(np.sum(normals * outward, axis=1))   # a cap has its outward direction in its own plane
        side = np.einsum('kpc,kc->kp', opposite[unclear] - middles[:, None], outward)
        outer = opposite[unclear, np.argmax(side, axis=1)]
        on_face[unclear] = ((along > 0.5 * np.linalg.norm(normals, axis=1) * np.linalg.norm(outward, axis=1))
                            & ~surface.inside(outer) & (surface.distance(outer) > surface.tolerance))
    return on_face


def _intersection_midpoints(points, surfaces, holders, planes) -> np.ndarray:
    """(k, 3) chord midpoints of edges on several surfaces (holders (n_surfaces, k) bool) moved onto their intersection
    curve by alternating projections, the planes coordinates (k, 3) bool kept; rows not within SURFACE_RTOL of every
    holder after INTERSECTION_SWEEPS keep the chord midpoint (a straight edge: projecting onto one surface alone pulls
    it off the other)."""
    current = np.array(points, dtype=np.float64)
    settled = np.zeros(len(current), dtype=bool)
    for _ in range(INTERSECTION_SWEEPS):
        for surface, held in zip(surfaces, holders):
            if held.any():
                current[held] = surface.project(current[held])
        current = np.where(planes, points, current)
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


STRAIGHT_REMEDY = ('or set geometry_order to 1: straight elements never fold, but round walls become polygons, so '
                   'frequencies and other results converge more slowly with the element size')
FOLD_ADVICE = ('their edges on a round wall bulge by more than the elements beside it are thick. Take smaller elements '
               'along that wall (gmsh: a refinement on its surface; swept layers: a refinement on the object, or a '
               f'smaller curvature_factor), {STRAIGHT_REMEDY}')


def refuse_thin_elements(mesh, model_check, label='', advice=None) -> None:
    """model_check.refuse for a mesh with nearly folded curved elements (mesh.thin_elements); advice: the remedy
    (default FOLD_ADVICE)."""
    if mesh.thin_elements:
        model_check.refuse(f'{label}curved geometry: {len(mesh.thin_elements)} curved tetrahedra nearly fold (det J '
                           f'below {MIN_JACOBIAN_RATIO:g} of the straight element) '
                           f'{element_places(mesh, mesh.thin_elements)}; {advice or FOLD_ADVICE}',
                           'the elements are used as they are: fields in them are inaccurate and the solver may need '
                           'more iterations')


def check_curved_elements(mesh, advice=None) -> tuple:
    """Indices of the curved elements whose det J drops below MIN_JACOBIAN_RATIO of the affine one at the
    degree-CHECK_LATTICE lattice points (corners, edges, faces, inside) or the CHECK_DEGREE rule points; ValueError
    (naming advice, default FOLD_ADVICE) when it vanishes or changes sign there."""
    elements = np.flatnonzero(mesh.curved_elements())
    ratios = _jacobian_ratios(mesh, elements)
    folded = elements[~(ratios > 0.0)].tolist()
    thin = elements[(ratios > 0.0) & (ratios < MIN_JACOBIAN_RATIO)].tolist()
    if folded:
        raise ValueError(f'curved geometry: {len(folded)} curved tetrahedra fold (det J <= 0) '
                         f'{element_places(mesh, folded)}; {advice or FOLD_ADVICE}')
    return tuple(thin)


def _jacobian_ratios(mesh, elements) -> np.ndarray:
    """(m,) smallest det J / affine det J of the P2 map of mesh elements (m,) at the check points
    (check_curved_elements)."""
    points = np.concatenate([_check_points(), tetrahedron_rule(CHECK_DEGREE).points])
    ratios = np.empty(len(elements))
    for start in range(0, len(elements), CHUNK_ELEMENTS):
        chunk = elements[start:start + CHUNK_ELEMENTS]
        affine = tetrahedron_geometry(mesh, chunk).determinant
        ratios[start:start + CHUNK_ELEMENTS] = (p2_determinants(mesh, chunk, points) / affine[:, None]).min(axis=1)
    return ratios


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


@dataclass(frozen=True, eq=False)
class CurvedGeometry:
    """P2 map of m elements at the q shared reference points it was built for: positions (m, q, 3), Jacobians (m, q, 3,
    3), signed determinants (m, q), inverses (m, q, 3, 3); the per-point twin of elements3d.TetrahedronGeometry
    (elements3d.piola_vectors_3d and fem.assembly3d's weights take both)."""
    reference: np.ndarray
    positions: np.ndarray
    jacobian: np.ndarray
    determinant: np.ndarray
    inverse: np.ndarray

    def points(self, reference_points) -> np.ndarray:
        """(m, q, 3) physical points; only of the reference points the geometry was built for (ValueError)."""
        if reference_points is not self.reference and not np.array_equal(reference_points, self.reference):
            raise ValueError('CurvedGeometry: its points are those of the rule it was built for')
        return self.positions


def curved_geometry(mesh, elements, reference) -> CurvedGeometry:
    """CurvedGeometry of mesh elements (m,) at reference points (q, 3)."""
    return CurvedGeometry(reference, *p2_geometry(mesh, elements, reference))


def p2_located(mesh, elements, reference) -> np.ndarray:
    """(p, 3) reference coordinates of located points (elements (p,), -1 none; reference (p, 3) affine coordinates, the
    contract of sampling3d.PointLocator3D) under each element's own map: P2 coordinates of the same physical point in
    curved elements, unchanged elsewhere (the input array itself on a straight mesh)."""
    if mesh.edge_midpoints is None:
        return reference
    curved = np.flatnonzero((elements >= 0) & mesh.curved_elements()[np.maximum(elements, 0)])
    if not curved.size:
        return reference
    geometry = tetrahedron_geometry(mesh, elements[curved])
    physical = geometry.origin + np.einsum('pcd,pd->pc', geometry.jacobian, reference[curved])
    reference = reference.copy()
    reference[curved] = p2_reference(mesh, elements[curved], physical, reference[curved])
    return reference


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
    """(host items ((label, bytes), ...), assembly work factor) of a tetrahedron mesh estimate's geometry order: the
    edge midpoints and one chunk of per-point P2 maps (points, J, J^-1, det) for order 2; ((), 1.0) for straight
    meshes."""
    if int(geometry_order) != 2:
        return (), 1.0
    chunk = CHUNK_ELEMENTS * _CHUNK_POINTS * (3 + 9 + 9 + 1) * 8
    return ((('curved geometry: edge midpoints (float64)', 24 * int(n_edges)),
             ('curved geometry: one assembly chunk of per-point P2 maps', chunk)), CURVED_ASSEMBLY_FACTOR)
