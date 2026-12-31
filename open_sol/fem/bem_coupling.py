"""FEM-BEM coupling of an unbounded homogeneous Laplace exterior to a triangle (planar 2D or axisymmetric (r, z))
or tetrahedron (3D) FEM model: the symmetric (Costabel) Steklov block on the trace dofs of selected window faces (the
exterior's Dirichlet-to-Neumann map, dense), the window faces it does not cover taken as infinite planes by images,
the plane check of an incident (applied uniform field) potential, the coupling of the trace to the normal curl of edge
elements (edge_flux_matrix), its size guards and estimates; host numpy / scipy (fem.bem_laplace kernels). The
potential FEM types and magnetostatics_3d add it to their operator (FEMDiffusionSystemCommon.set_exterior_block; the
bem_exterior features), magnetostatics on triangles (planar A_z; axisymmetric A_phi, the vector-potential form on
rings) to its Newton system (MagneticFEMSystem.set_bem_exterior), magnetic_fields_ac and magnetic_fields_transient the
same blocks to theirs,
magnetic_fields_ac_3d as a border of its edge-element operator (physics.magnetic.edge_exterior3d)."""
# Formulation (n the unit normal out of the FEM domain Omega on Gamma, t = du/dn the exterior normal derivative, G the
# Laplace kernel 1 / (4 pi r) in 3D, -ln r / (2 pi) in 2D, V / K / K' / W the single, double, adjoint double layer and
# hypersingular operators): the exterior Calderon identities V t = (K - 1/2) u (+ u_inf in 2D) and
# t = (1/2 - K') t - W u give -t = S u with the symmetric Steklov operator S = W + (1/2 - K') V^-1 (1/2 - K). The FEM
# weak form a(u, v) - c_e <t, v> = f then reads a(u, v) + c_e <S u, v> = f (c_e the exterior coefficient, eps0 eps_r or
# sigma): a symmetric positive (semi)definite dense block on the Gamma dofs, so the system stays SPD (Cholesky / PCG)
# and the boundary flux t is eliminated. Johnson-Nedelec would keep t as unknowns and break the symmetry; Costabel's
# symmetric form is chosen for the direct / PCG solvers that assume it.
# Galerkin: u P1 on flat panels (the FEM trace; P2 faces split at their edge midpoints, so the hats sit on the P2 dofs:
# a variational crime of the size of the P2 / P1 interpolation on the faces), t P0 per panel. With
# B = <tau, (1/2 - K) v> = M / 2 - K (P0 test, P1 trial) and W by the surface curls (Maue: <W u, v> = int int G curl u .
# curl v, fem.bem_laplace.surface_curls), the block is D = W + B^T V^-1 B (per unit c_e): V = U^T U by Cholesky,
# Z = U^-T B, D = W + Z^T Z.
# Planar 2D: the exterior potential tends to u_inf + (net flux) ln r; the gauge holds the net flux into the exterior at
# 0 (int t = 0, u_inf free): V^-1 becomes V^-1 - V^-1 a a^T V^-1 / (a^T V^-1 a) (a the panel lengths), which is
# unchanged by V + c a a^T, so the PD kernel ln(R0 / r) (R0 = bem_laplace.log_capacity_radius of every panel set) is
# factored; D 1 = 0 is then exact up to rounding and D is projected onto it (constants in its kernel: the block anchors
# nothing, the FEM needs its own voltage reference). 3D: u -> 0 at infinity (ground there: the block anchors).
# Planar 2D with a net flux Q = int t (out of the FEM domain through the own panels; magnetostatics A_z: Q = -mu0 I of
# the window's net current): the same two Calderon equations with a^T t = Q give -t = D u - Q e, e = B^T V~^-1 a /
# (a^T V~^-1 a) (ExteriorBlock.equilibrium: the charge distribution of the conductor Gamma tested with the trace,
# 1^T e = 1), so D stays and the weak form gains the load c_e Q e: exact in the Galerkin sense, no line source to place.
# The far potential is u_inf + n_sets Q ln(r) / (2 pi) (r in m; n_sets panel sets carry Q each) with u_inf = e . u +
# Q rho, rho = 1 / (a^T V~^-1 a) - n_sets ln(R0) / (2 pi) (ExteriorBlock.robin [1]: Robin's constant of Gamma for r in
# metres). Exterior energy: (c_e / 2) (u^T D u + Q^2 rho), out to r = 1 m when Q != 0 (it grows with ln r beyond).
# Planes: a window face outside Gamma is an infinite plane (one per axis at most: two opposite planes would need
# infinite images): insulating / mirror (Neumann 0: image sign +1) or grounded (Dirichlet 0: sign -1). Every product of
# their reflections adds an image panel set (corners reflected, the corner order reversed for an odd count so its
# computed normal is the reflected outward normal; its trace dofs those of the own panels); V, K and W sum the sets
# with their signs (the half-space Green's function: symmetric, the Maue identity holds on the closed union of the
# sets). A grounded plane makes the kernel decay in 2D too (no gauge; the block anchors: the plane is the reference).
# Axisymmetric (r, z) (ring panels, fem.bem_laplace module header): the 3D exterior restricted to axisymmetric traces,
# so the 3D formulation above as it is (G = 1 / (4 pi r), u -> 0 at infinity, the block anchors), every operator
# assembled on the rings. The W-free Steklov form V^-1 (K - 1/2) (Johnson-Nedelec) is not symmetric in Galerkin form,
# and the symmetric one contains W, so W is assembled, by Maue: the cos(phi) moment of the ring kernel between the
# meridional derivatives d/ds (the 3D surface curl of an axisymmetric trace is (du/ds) e_phi; Nedelec's formula has no
# normal-normal term for Laplace), at the cost of a second ring Galerkin pass beside V; K the ring double layer (the
# outer rule on the source ring, the analytic ring integral of the target), M of the ring corner moments. Gamma: the
# window faces r = r_hi and z = const (x_lo on the axis r = 0 is no surface: the discs close Gamma there; an x_lo
# face off the axis is an inner cylinder of Gamma); planes z = const only (images mirror z; an r plane is no surface
# of revolution). The block is per radian (/ 2 pi), as the axisymmetric FEM integrals are (fem.assembly x r).
# Axisymmetric vector potential (ExteriorSurface.vector_potential; u = A_phi [T m] of ring currents, the azimuthal mode
# 1 of the 3D kernel; fem.bem_laplace module header): curl curl (u e_phi) = 0 outside, whose Green's identity pairs u
# with t = (1 / r) d(r u)/dn (the tangential B, B_t = n_r B_z - n_z B_r) in place of du/dn: int_outside curl u . curl v
# = -int_Gamma t v dS. With G the cos(phi) moment, K u = int u (1 / r') d(r' G)/dn' and the same jumps, both Calderon
# identities and D = W + (1/2 - K') V^-1 (1/2 - K) hold as they stand, -t = D u; W is the single layer of the surface
# flux densities B_n(u) = (1 / r) d(r u)/ds with the PLAIN mean kernel (the kernels of V and W swap places against a
# scalar potential on rings). Check values: D = l / a on a sphere of radius a for u = P_l^1(cos theta) (the scalar mode
# 1 has (l + 1) / a: its du/dn = t - u n_r / r). u -> 0 at infinity like a dipole's (1 / R^2): every ring current
# closes on itself, so there is no net flux, gauge or level, the block anchors, and its energy (c_e / 2) u . D u per
# radian is that of all space beyond Gamma. A trace corner on the axis (u = 0) has a zero row and column. Planes z =
# const by images: sign -1 where u = 0 (B along the plane, opposite image currents), +1 where t = 0 (B normal to it,
# equal image currents). The FEM side must be per radian in the same curl form (its natural condition is t = 0).
# Bounded region (ExteriorSurface.bounded; fem.bem_regions: a dielectric body, an enclosed pocket): the same block with
# the panel normals pointing INTO the region (as they point into the exterior above) is the region's own Dirichlet-to-
# Neumann map: with m = -(outward normal), t = du/dm and K_m = -K, Green's identity inside reads V t = (K_m - 1/2) u and
# t = (1/2 - K_m') t - W u, the exterior's equations. Constants are then in its kernel in 3D and on rings too (K_m 1 =
# 1/2, so B 1 = 0; projected, unless a grounded plane bounds the region), and in planar 2D the gauge's zero net flux is
# an identity rather than a choice (V shifted alike; no equilibrium charge or far level).
# Incident potential (an applied uniform field: u_inc = offset - E0 . x, harmonic everywhere, not decaying): the
# exterior carries the scattered u - u_inc, so -t = S (u - u_inc) - t_inc and the weak form gains the load
# c_e (S u_inc + <t_inc, v>) on the right (FEMDiffusionSystemCommon.exterior_incident_load: D u_inc of the interpolated
# trace, t_inc = -E0 . n per window face through the FEM's own face load, so a homogeneous model reproduces u_inc
# exactly); the flux into the exterior is then c_e 1^T D u minus the load's sum. u_inc must obey the planes
# (incident_plane_problems): E0 parallel to an insulating plane, normal to a grounded one with u_inc = 0 on it.
import functools
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .bem_laplace import (AXIS_TOLERANCE, CHUNK_VALUES, FAR_FACTOR, FOUR_PI, NEAR_FACTOR, RING_RULE_POINTS,
                          TOUCH_FACTOR, LaplacePanels, double_layer_rows, galerkin_rows, laplace_panels, surface_curls,
                          trace_mass)

MAX_BOUNDARY_DOFS = 3000   # default limit of the trace dofs (dense block 72 MB; its fill in the factor ~ n^3 / 3 flops)
RING_ANGLE = 2.0 * math.pi   # whole rings: the ring operators integrate them, the axisymmetric FEM per radian
_AXES = 'xyz'
_FLOAT64 = 8
# flat pieces of a window face over its Lagrange entities (dofs3d.face_entities: nodes a, b, c, then the midpoints of
# ab, ac, bc), per FEM order; each keeps the face's orientation
_FACE_PIECES = {1: ((0, 1, 2),), 2: ((0, 3, 4), (3, 1, 5), (4, 5, 2), (3, 5, 4))}
_RING_ARRAYS = 20   # float64 arrays an inner ring integral streams per kernel point (as electrostatics_bem's estimate)


@dataclass(frozen=True, eq=False)
class ExteriorSurface:
    """Gamma as flat panels oriented out of the FEM domain: panels (fem.bem_laplace.LaplacePanels), corner_dofs (n, k)
    into the trace numbering 0 .. n_dofs - 1, full_ids (n_dofs,) ascending int64 full-mesh dof ids of the trace dofs;
    images: (LaplacePanels, corner_dofs, sign) of the plane reflections (own panel order); faces: the Gamma faces;
    planes: ((face, sign), ...) of the imaged window faces; vector_potential: ring panels whose trace is A_phi (module
    header), not a scalar potential; bounded: the normals point into a bounded region (module header), not into the
    unbounded exterior."""
    panels: LaplacePanels
    corner_dofs: np.ndarray
    full_ids: np.ndarray
    images: tuple
    faces: tuple
    planes: tuple
    vector_potential: bool = False
    bounded: bool = False

    @property
    def n_dofs(self) -> int:
        return int(self.full_ids.size)

    @property
    def dimensions(self) -> int:
        return self.panels.dimensions

    @property
    def axisymmetric(self) -> bool:
        """Ring panels (r, z): the 3D exterior of axisymmetric traces, the block per radian."""
        return self.panels.axisymmetric

    @property
    def neutral(self) -> bool:
        """Planar 2D with no grounded plane: the zero net flux gauge (module header)."""
        return self.dimensions == 2 and not self.axisymmetric and all(sign > 0.0 for _, _, sign in self.images)

    @property
    def anchors(self) -> bool:
        """The block fixes the potential level (3D: ground at infinity; a grounded plane)."""
        return not self.neutral


@dataclass(eq=False)
class ExteriorBlock:
    """Steklov block of an exterior: unit (n_dofs, n_dofs) float64 symmetric (per unit exterior coefficient;
    axisymmetric per radian) on the trace dofs full_ids (ascending full-mesh ids); the operator takes coefficient x
    unit. row_sums = unit 1: the flux leaving the FEM domain into the exterior is coefficient x row_sums . u_Gamma
    (outward_flux). anchors: the block fixes the potential level; neutral: the planar 2D zero net flux gauge. faces /
    planes as ExteriorSurface; panels, counts (listed pairs per tier) and seconds of the build; axisymmetric: ring
    panels (the block per radian). neutral blocks only (else None / nan): equilibrium (n_dofs,) e with 1^T e = 1 and
    robin rho, the load coefficient x Q e of a net flux Q and the far level u_inf = e . u + Q rho (module header)."""
    full_ids: np.ndarray
    unit: np.ndarray
    coefficient: float
    anchors: bool
    neutral: bool
    faces: tuple
    planes: tuple
    panels: int
    row_sums: np.ndarray = field(repr=False, default=None)
    counts: dict = field(default_factory=dict)
    seconds: float = 0.0
    axisymmetric: bool = False
    equilibrium: np.ndarray = field(repr=False, default=None)
    robin: float = math.nan

    def __post_init__(self):
        if self.row_sums is None:
            self.row_sums = self.unit.sum(axis=1)

    @property
    def n_dofs(self) -> int:
        return int(self.full_ids.size)

    def with_coefficient(self, coefficient) -> 'ExteriorBlock':
        """The same unit block at another exterior coefficient (> 0, finite)."""
        return ExteriorBlock(self.full_ids, self.unit, checked_coefficient(coefficient), self.anchors, self.neutral,
                             self.faces, self.planes, self.panels, self.row_sums, self.counts, self.seconds,
                             self.axisymmetric, self.equilibrium, self.robin)

    def outward_flux(self, values) -> float:
        """Flux leaving the FEM domain through Gamma into the exterior [c u; per m in planar 2D, per radian
        axisymmetric] of full-numbering values."""
        return float(self.coefficient * (self.row_sums @ np.asarray(values, dtype=np.float64)[self.full_ids]))

    def csr(self, positions, n_dofs):
        """coefficient x unit as a canonical CSR (n_dofs, n_dofs) with the trace dofs at rows / columns `positions`
        (int64, one per full_ids entry, distinct)."""
        from scipy.sparse import csr_matrix
        positions = np.asarray(positions, dtype=np.int64)
        order = np.argsort(positions)
        rows = positions[order]
        if rows.size > 1 and not (np.diff(rows) > 0).all():
            raise ValueError('exterior block: two trace dofs share one system dof')
        n = rows.size
        counts = np.zeros(int(n_dofs) + 1, dtype=np.int64)
        counts[rows + 1] = n
        data = self.unit[np.ix_(order, order)].ravel()
        data *= self.coefficient
        return csr_matrix((data, np.tile(rows, n), np.cumsum(counts)), shape=(int(n_dofs), int(n_dofs)))


def checked_coefficient(value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'the exterior coefficient must be finite and > 0, got {value!r}')
    return value


# ---- the surface ----
def _outward(face, dimensions) -> np.ndarray:
    normal = np.zeros(dimensions)
    normal[_AXES.index(face[0])] = 1.0 if face.endswith('hi') else -1.0
    return normal


def _sides_2d(mesh, order, face, edges) -> tuple:
    """(corners (n, 2, 2), full ids (n, 2)) of the window edges on `face`, P2 halved at the midpoints, ends ordered so
    the left normal points out."""
    ends = mesh.edges[edges].astype(np.int64)
    points = mesh.points[ends]
    if order == 2:
        middle = mesh.n_points + np.asarray(edges, dtype=np.int64)
        centre = points.mean(axis=1)
        ids = np.concatenate([np.stack([ends[:, 0], middle], axis=1), np.stack([middle, ends[:, 1]], axis=1)])
        corners = np.concatenate([np.stack([points[:, 0], centre], axis=1), np.stack([centre, points[:, 1]], axis=1)])
    else:
        ids, corners = ends, points
    side = corners[:, 1] - corners[:, 0]
    flip = (-side[:, 1] * _outward(face, 2)[0] + side[:, 0] * _outward(face, 2)[1]) < 0.0   # left normal . outward
    ids[flip] = ids[flip][:, ::-1]
    corners[flip] = corners[flip][:, ::-1]
    return corners, ids


def _sides_3d(mesh, order, face, faces) -> tuple:
    """(corners (n, 3, 3), full ids (n, 3)) of the window faces on `face`, P2 cut into four at the edge midpoints,
    corners ordered counter-clockwise about the outward normal."""
    from .dofs3d import face_entities
    entities = face_entities(mesh, order, faces)
    points = mesh.points[entities[:, :3]]
    if order == 2:
        a, b, c = points[:, 0], points[:, 1], points[:, 2]
        ab, ac, bc = 0.5 * (a + b), 0.5 * (a + c), 0.5 * (b + c)
        pieces = ((a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac))   # _FACE_PIECES[2]
        corners = np.concatenate([np.stack(piece, axis=1) for piece in pieces])
        ids = np.concatenate([entities[:, list(columns)] for columns in _FACE_PIECES[2]])
    else:
        corners, ids = points, entities
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = normal @ _outward(face, 3) < 0.0
    ids[flip] = ids[flip][:, (0, 2, 1)]
    corners[flip] = corners[flip][:, (0, 2, 1)]
    return corners, ids


def exterior_surface(mesh, order, sides, planes, label='exterior', axisymmetric=False,
                     vector_potential=False) -> ExteriorSurface:
    """ExteriorSurface of Gamma = the window edges (2D) / faces (3D) `sides` ({face: int64 mesh entities}, one entry
    per Gamma face) of a mesh with an axis-aligned window, FEM order 1 / 2; planes ((face, sign), ...): the imaged
    window faces (sign +1 insulating, -1 grounded; one per axis). axisymmetric: an (r, z) mesh, ring panels (module
    header): x_lo on the axis r = 0 is neither a side nor a plane, planes z = const only; vector_potential with it: the
    trace is the azimuthal vector potential A_phi of ring currents (module header). ValueError on an empty Gamma,
    two planes on one axis, an axisymmetric plane r = const or side on the axis."""
    dimensions = mesh.points.shape[1]
    window = tuple(float(value) for value in mesh.window)
    axes = [_AXES.index(face[0]) for face, _ in planes]
    if vector_potential and not axisymmetric:
        raise ValueError(f'{label}: the vector-potential form is that of A_phi on ring panels (axisymmetric only)')
    if len(set(axes)) != len(axes):
        raise ValueError(f'{label}: two opposite window faces outside the exterior boundary ({planes}) would need '
                         'infinitely many images: put one of them in the exterior boundary')
    if axisymmetric:
        if dimensions != 2:
            raise ValueError(f'{label}: an axisymmetric exterior needs an (r, z) triangle mesh')
        radial = [face for face, _ in planes if face[0] == 'x']
        if radial:
            raise ValueError(f"{label}: the window faces {', '.join(radial)} (r = const) lie outside the exterior "
                             'boundary: an axisymmetric exterior images planes z = const only (a mirror in r is no '
                             'surface of revolution); put them in the exterior boundary')
        if 'x_lo' in sides and on_axis(window):
            raise ValueError(f'{label}: x_lo lies on the axis r = 0, which is no surface (the faces z = const close '
                             'the exterior boundary there): leave it out of the exterior')
    parts = [(_sides_2d if dimensions == 2 else _sides_3d)(mesh, order, face, np.asarray(entities, dtype=np.int64))
             for face, entities in sides.items() if len(entities)]
    if not parts:
        raise ValueError(f'{label}: the exterior boundary has no window edge / face')
    corners = np.concatenate([part[0] for part in parts])
    full = np.concatenate([part[1] for part in parts])
    full_ids, inverse = np.unique(full, return_inverse=True)
    corner_dofs = inverse.reshape(full.shape).astype(np.int64)
    images = image_sets(corners, corner_dofs, planes, window, axisymmetric)
    return ExteriorSurface(laplace_panels(corners, axisymmetric), corner_dofs, full_ids, images, tuple(sides),
                           tuple(planes), bool(vector_potential))


def on_axis(window) -> bool:
    """True when an (r, z) window (x0, y0, x1, y1) starts on the axis r = 0 (bem_laplace.AXIS_TOLERANCE of its
    largest coordinate): its x_lo face is the axis, no surface."""
    scale = max(abs(float(value)) for value in window)
    return abs(float(window[0])) <= AXIS_TOLERANCE * scale


def image_sets(corners, corner_dofs, planes, window, axisymmetric=False) -> tuple:
    """((LaplacePanels, corner_dofs, sign), ...) of every product of the plane reflections ((face, sign), ...; window
    (lo..., hi...) places the faces) of oriented panels corners (n, k, d) with their trace dofs: corners reflected,
    the corner order reversed for an odd count (the computed normal is then the reflected outward one), sign the
    product of the planes' signs; axisymmetric: ring panels (planes z = const)."""
    dimensions = corners.shape[2]
    reverse = (0, 2, 1) if dimensions == 3 else (1, 0)
    images = []
    for count in range(1, len(planes) + 1):
        for subset in itertools.combinations(planes, count):
            image, sign = corners.copy(), 1.0
            for face, plane_sign in subset:
                axis = _AXES.index(face[0])
                position = float(window[axis + (dimensions if face.endswith('hi') else 0)])
                image[:, :, axis] = 2.0 * position - image[:, :, axis]
                sign *= float(plane_sign)
            dofs = corner_dofs
            if count % 2:
                image, dofs = image[:, reverse], corner_dofs[:, reverse]
            images.append((laplace_panels(image, axisymmetric), np.ascontiguousarray(dofs), sign))
    return tuple(images)


# ---- the Steklov block ----
def _scales(panels) -> tuple:
    """(single-layer, double-layer) factors of the unit kernels: G = I / (4 pi) (3D, ring panels) or -I / (2 pi)
    (planar 2D) of the 1 / r or ln r integrals, double layer 1 / (4 pi) or 1 / (2 pi) (fem.bem_laplace P1 comment)."""
    if panels.dimensions == 3 or panels.axisymmetric:
        return 1.0 / FOUR_PI, 1.0 / FOUR_PI
    return -0.5 / math.pi, 0.5 / math.pi


def steklov_unit(surface, counts=None) -> np.ndarray:
    """(n_dofs, n_dofs) float64 symmetric D = W + B^T V~^-1 B of an ExteriorSurface per unit exterior coefficient
    (module header; ring panels per radian), D 1 = 0 projected for the planar 2D gauge. counts (dict, updated): listed
    pairs per tier (ring panels: the hypersingular pass's pairs as 'w_<tier>'). Peak host memory ~ 8 (n_p^2 + n_p n_d +
    2 n_d^2) bytes (exterior_bytes); ValueError when V is not positive definite."""
    return _steklov(surface, counts)[0]


def steklov_fluxes(surface, counts=None) -> tuple:
    """(D, T, e) of an ExteriorSurface: D of steklov_unit, T (n_p, n_dofs) with -du/dn = T u per panel (the normal field
    leaving the panels into the region their normals point into; T = V~^-1 B, D = W + B^T T) and the equilibrium e of
    the planar 2D gauge (its far level is e . u; None otherwise and for a bounded region)."""
    fluxes = []
    unit, equilibrium, _ = _steklov(surface, counts, fluxes)
    return unit, fluxes[0], equilibrium


def _steklov(surface, counts=None, fluxes=None) -> tuple:
    """(D of steklov_unit, equilibrium e, robin rho) of an ExteriorSurface; (D, None, nan) when it is not neutral or
    bounded. fluxes (a list): T of steklov_fluxes is appended."""
    from scipy.linalg import LinAlgError, cho_factor, solve_triangular
    counts = {} if counts is None else counts
    own = surface.panels
    ring, vector = own.axisymmetric, surface.vector_potential
    dimensions, n_p, n_d = own.dimensions, own.count, surface.n_dofs
    single, double = _scales(own)
    curl_counts = {}
    sets = [(own, surface.corner_dofs, 1.0, True)] + [(panels, dofs, sign, False)
                                                       for panels, dofs, sign in surface.images]
    own_curls = surface_curls(own, surface.corner_dofs, n_d, vector)
    set_curls = [own_curls] + [surface_curls(panels, dofs, n_d, vector) for panels, dofs, _, _ in sets[1:]]
    single_layer = np.empty((n_p, n_p))
    operator = np.zeros((n_p, n_d), order='F')   # -K, then B = M / 2 - K, then Z = U^-T B in place
    hypersingular = np.zeros((n_d, n_d))
    rows_per_chunk = max(1, CHUNK_VALUES // max(n_p, 1))
    for low in range(0, n_p, rows_per_chunk):
        high = min(n_p, low + rows_per_chunk)
        single_layer[low:high] = 0.0
        touched = np.unique(surface.corner_dofs[low:high])
        test = [curl[low:high][:, touched].T.tocsr() for curl in own_curls]   # (|touched|, m) per component
        for (panels, dofs, sign, is_own), curls in zip(sets, set_curls):
            integrals = galerkin_rows(own, panels, low, high, own=is_own, counts=counts, cosine=vector,
                                      axis_moments=vector)   # (m, n_p) unit kernel
            single_layer[low:high] += (sign * single) * integrals
            if ring:   # W's kernel on rings: Maue's cos(phi) moment, the plain mean for A_phi (module header)
                del integrals
                integrals = galerkin_rows(own, panels, low, high, own=is_own, counts=curl_counts, cosine=not vector)
            block = np.zeros((touched.size, n_d))
            for test_curl, curl in zip(test, curls):
                block += test_curl @ np.asarray((curl.T @ integrals.T).T)   # C_own^T I C_set on the touched rows
            hypersingular[touched] += (sign * single) * block
            del integrals, block
            operator[low:high] -= (sign * double) * double_layer_rows(own, panels, dofs, n_d, low, high, own=is_own,
                                                                      counts=counts, vector_potential=vector)
    mass = trace_mass(own, surface.corner_dofs, n_d, vector).tocoo()
    operator[mass.row, mass.col] += 0.5 * mass.data   # a panel's corners are distinct dofs: unique entries
    neutral, equilibrium, robin = surface.neutral, None, math.nan
    if neutral:   # the 2D gauge: the PD kernel ln(R0 / r) of every set (module header)
        corners = np.concatenate([own.corners] + [panels.corners for panels, _, _ in surface.images])
        corners = corners.reshape(-1, dimensions)
        radius = 2.0 * float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))   # log_capacity_radius
        shift = len(sets) * math.log(radius) / (2.0 * math.pi)
        single_layer += shift * np.outer(own.measure, own.measure)
    try:
        factor, _ = cho_factor(single_layer.T, lower=False, overwrite_a=True, check_finite=False)
    except LinAlgError:
        raise ValueError('the exterior single-layer matrix is not positive definite (overlapping panels, or a '
                         'plane image meeting the exterior boundary)') from None
    del single_layer
    reduced = solve_triangular(factor, operator, trans='T', lower=False, overwrite_b=True, check_finite=False)
    hypersingular += reduced.T @ reduced
    if neutral:
        weights = solve_triangular(factor, own.measure, trans='T', lower=False, check_finite=False)
        projected = reduced.T @ weights
        capacity = float(weights @ weights)   # a^T V~^-1 a
        hypersingular -= np.outer(projected, projected) / capacity
        if not surface.bounded:   # bounded: B 1 = 0, no far level
            equilibrium = projected / projected.sum()   # sum = capacity up to rounding (B 1 = a): 1^T e = 1 exactly
            robin = 1.0 / capacity - shift
    constant_kernel = neutral or (surface.bounded and all(sign > 0.0 for _, _, sign in surface.images))
    if fluxes is not None:
        transfer = solve_triangular(factor, reduced, lower=False, overwrite_b=True, check_finite=False)   # V~^-1 B
        if neutral:
            transfer -= np.outer(solve_triangular(factor, weights, lower=False, check_finite=False),
                                 projected / capacity)
        if constant_kernel:   # T P of the projection below: constants carry no flux
            transfer -= transfer.mean(axis=1)[:, None]
        if not np.all(np.isfinite(transfer)):
            raise ValueError('the boundary-element flux map has non-finite entries')
        fluxes.append(transfer)
        del transfer
    del factor, reduced, operator
    hypersingular += hypersingular.T.copy()
    hypersingular *= 0.5 / RING_ANGLE if ring else 0.5   # rings: per radian (the FEM's x r integrals)
    counts.update({f'w_{tier}': count for tier, count in curl_counts.items()})
    if constant_kernel:   # constants in the kernel: P D P with P = I - 1 1^T / n
        hypersingular -= hypersingular.mean(axis=0)[None, :]
        hypersingular -= hypersingular.mean(axis=1)[:, None]
    if not np.all(np.isfinite(hypersingular)):
        raise ValueError('the exterior Steklov block has non-finite entries')
    return hypersingular, equilibrium, robin


def exterior_block(surface, coefficient, *, max_boundary_dofs=MAX_BOUNDARY_DOFS, label='exterior') -> ExteriorBlock:
    """ExteriorBlock of an ExteriorSurface at exterior coefficient c_e: refused (ValueError) above max_boundary_dofs
    trace dofs or when the build peak (exterior_bytes) exceeds the free host memory."""
    from ..core.host_memory import available_bytes
    from ..core.memory_shortage import MemoryRefusedError, host_shortage
    coefficient = checked_coefficient(coefficient)
    n_d, n_p = surface.n_dofs, surface.panels.count
    if n_d > int(max_boundary_dofs):
        raise ValueError(f'{label}: {n_d:,} boundary dofs on the exterior faces exceed max_boundary_dofs = '
                         f'{int(max_boundary_dofs):,} (dense block {_FLOAT64 * n_d * n_d / 1e6:.4g} MB, its factor '
                         f'fill ~ n^3 / 3 flops): coarsen the mesh on those faces, shrink the window or raise the '
                         'limit knowingly')
    needed = exterior_bytes(n_p, n_d)
    room = available_bytes()
    if room is not None and needed > room:
        raise MemoryRefusedError(f'{label}: the exterior block needs ~{needed / 1e9:.3g} GB of host memory, '
                                 f'{room / 1e9:.3g} GB are available: coarsen the mesh on the exterior faces',
                                 host_shortage(needed, room))
    counts = {}
    start = time.perf_counter()
    unit, equilibrium, robin = _steklov(surface, counts)
    return ExteriorBlock(surface.full_ids, unit, coefficient, surface.anchors, surface.neutral, surface.faces,
                         surface.planes, n_p, counts=counts, seconds=time.perf_counter() - start,
                         axisymmetric=surface.axisymmetric, equilibrium=equilibrium, robin=robin)


# ---- an incident (applied) potential ----
def incident_plane_problems(field, offset, planes, window) -> list:
    """Why an incident potential u_inc(x) = offset - field . x (field (d,), x the mesh coordinates) does not fit the
    image planes ((face, sign), ...; window (lo..., hi...) places them): the exterior carries u - u_inc, which obeys
    the planes only when u_inc does, so an insulating plane (+1) needs the field parallel to it and a grounded one
    (-1) u_inc = 0 on it (the field normal to it, offset = field_n x its position); [] when it fits. Relative
    tolerance 1e-12 of |field| (1e-9 of the offset scale)."""
    field = np.asarray(field, dtype=np.float64)
    dimensions = field.size
    size = max(abs(float(window[axis + dimensions]) - float(window[axis])) for axis in range(dimensions))
    magnitude = float(np.linalg.norm(field))
    problems = []
    for face, sign in planes:
        axis = _AXES.index(face[0])
        position = float(window[axis + (dimensions if face.endswith('hi') else 0)])
        if sign > 0.0:
            if abs(field[axis]) > 1e-12 * magnitude:
                problems.append(f'{face} is an insulating plane, so the applied field must be parallel to it '
                                f'({_AXES[axis]} component {field[axis]:g})')
            continue
        tangential = [other for other in range(dimensions) if other != axis
                      and abs(field[other]) > 1e-12 * magnitude]
        if tangential:
            problems.append(f'{face} is a grounded plane, so the applied field must be normal to it ('
                            + ', '.join(f'{_AXES[other]} component {field[other]:g}' for other in tangential) + ')')
        level = float(offset) - float(field[axis]) * position
        if abs(level) > 1e-9 * (abs(float(offset)) + magnitude * (size + abs(position))):
            problems.append(f'{face} is a grounded plane at the reference, so the applied potential must vanish on '
                            f'it: it is {level:g} there ({face[0]} = {position:g})')
    return problems


# ---- edge elements on the surface ----
@functools.lru_cache(maxsize=None)
def _edge_flux_table(degree) -> np.ndarray:
    """Read-only (3 | 6, 3 | 8) int_F phi_e n . curl W_I dS of a flat face F, n along N = (b - a) x (c - a) of its
    ascending nodes: phi_e the exterior's P1 hats on the face's pieces (_FACE_PIECES; e in dofs3d.face_entities order),
    W_I its face-local Nedelec functions of `degree` 1 / 2 (nedelec_faces3d order). n . curl W_I is c_I / area with
    c_I linear on F, so the area cancels: exact."""
    from .nedelec_faces3d import _normal_curl_coefficients
    from .quadrature3d import triangle_face_rule
    points, _ = triangle_face_rule(2)   # three points: they fix a linear function
    corner_values = np.linalg.solve(points, _normal_curl_coefficients(degree, 2))   # c_I at the nodes a, b, c
    nodes = np.eye(3)
    if degree == 2:
        nodes = np.concatenate([nodes, 0.5 * (nodes[[0, 0, 1]] + nodes[[1, 2, 2]])])   # ab, ac, bc
    pieces = _FACE_PIECES[degree]
    mass = (np.ones((3, 3)) + np.eye(3)) / (12.0 * len(pieces))   # int hat_i hat_j over a piece / area of F
    table = np.zeros((len(nodes), corner_values.shape[1]))
    for piece in pieces:
        table[list(piece)] += mass @ (nodes[list(piece)] @ corner_values)
    table.flags.writeable = False
    return table


def edge_flux_matrix(faces, dofs, full_ids):
    """scipy CSR (full_ids.size, dofs.n_dofs) of C_ij = int phi_i n . curl W_j dS over a FaceSet (nedelec_faces3d; flat
    faces, n its outward normals): W_j the Nedelec functions of dofs (degree 1 / 2), phi_i the P1 hats of an
    ExteriorSurface built at FEM order = that degree, full_ids its trace dofs (ascending). C a = the flux of curl A
    tested with the exterior potential."""
    from scipy.sparse import csr_matrix

    from .dofs3d import face_entities
    from .nedelec_faces3d import _require_flat, face_local_dofs
    _require_flat(faces, 'edge_flux_matrix')
    corners = faces.mesh.points[faces.nodes]
    turned = np.sign(np.einsum('kc,kc->k', np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                               faces.normals))   # +1 where the outward normal is N / |N|
    entities = face_entities(faces.mesh, dofs.order, faces.faces)
    rows = np.minimum(np.searchsorted(full_ids, entities), full_ids.size - 1)
    if not np.array_equal(full_ids[rows], entities):
        raise ValueError('edge_flux_matrix: the faces hold trace dofs that full_ids does not list')
    columns = face_local_dofs(faces, dofs)
    blocks = turned[:, None, None] * _edge_flux_table(dofs.order)
    matrix = csr_matrix((blocks.ravel(), (np.broadcast_to(rows[:, :, None], blocks.shape).ravel(),
                                          np.broadcast_to(columns[:, None, :], blocks.shape).ravel())),
                        shape=(full_ids.size, dofs.n_dofs))
    matrix.sum_duplicates()
    return matrix


# ---- estimates ----
def exterior_bytes(n_panels, n_dofs) -> int:
    """Host peak of steklov_unit: V (n_p^2), B / Z (n_p n_d), W and Z^T Z (2 n_d^2) float64, plus one chunk of pair
    temporaries (~10 float64 arrays of CHUNK_VALUES)."""
    n_p, n_d = float(n_panels), float(n_dofs)
    return int(_FLOAT64 * (n_p * n_p + n_p * n_d + 2.0 * n_d * n_d) + 10 * _FLOAT64 * CHUNK_VALUES)


def exterior_flops(n_panels, n_dofs, n_sets=1) -> float:
    """Dense flops of steklov_unit: Cholesky n_p^3 / 3, Z = U^-T B n_p^2 n_d, Z^T Z n_p n_d^2, the hypersingular
    products ~2 d n_p n_d per set (the pair integrals are HostStream work: exterior_pair_bytes)."""
    n_p, n_d = float(n_panels), float(n_dofs)
    return n_p ** 3 / 3.0 + n_p * n_p * n_d + n_p * n_d * n_d + 6.0 * n_sets * n_p * n_p


def exterior_pair_bytes(n_panels, n_sets=1, ring=False) -> float:
    """Streamed bytes of the pair integrals: ~20 float64 arrays per (target, source) pair and set (single layer, double
    layer, the curl products; listed near pairs of flat panels not counted); ring panels ~10 more per pair and set (the
    second Galerkin pass, of W) and ~_RING_ARRAYS per listed ring kernel point (_ring_listed_points)."""
    n_p = float(n_panels)
    if not ring:
        return 20.0 * _FLOAT64 * n_p * n_p * n_sets
    single, double = _ring_listed_points()
    return 30.0 * _FLOAT64 * n_p * n_p * n_sets + _RING_ARRAYS * _FLOAT64 * n_p * (2.0 * single + double)


def _ring_listed_points() -> tuple:
    """(single-layer, double-layer) ring kernel points of one own panel's listed pairs: full rows on a smooth meridian
    hold the panel itself, 2 TOUCH_FACTOR - 1 touching, 2 (NEAR_FACTOR - TOUCH_FACTOR) near and 2 (FAR_FACTOR -
    NEAR_FACTOR) product-rule pairs, at RING_RULE_POINTS each (the double layer's outer rules match: 'self', 'touch',
    and 'near' from TOUCH_FACTOR on); the image sets' few near pairs are not counted."""
    touch, near, middle = 2.0 * TOUCH_FACTOR - 1.0, 2.0 * (NEAR_FACTOR - TOUCH_FACTOR), 2.0 * (FAR_FACTOR - NEAR_FACTOR)
    points = RING_RULE_POINTS
    single = points['self'] + touch * points['touch'] + near * points['near'] + middle * points['middle']
    double = points['self'] + touch * points['touch'] + (near + middle) * points['near']
    return single, double


def exterior_ring_functions(n_panels, n_sets=1) -> float:
    """Complete elliptic integrals (scipy ellipkm1 / ellipe) of a ring-panel steklov_unit: per set the centroid entries
    of the plain kernel (K), the cosine kernel (K, E) and the double layer's field (K, E), 5 n_p^2; per own panel the
    listed points (_ring_listed_points): the plain kernel one, the others two each (V and W take one of the first two
    each, whichever potential the trace is)."""
    n_p = float(n_panels)
    single, double = _ring_listed_points()
    return 5.0 * n_sets * n_p * n_p + n_p * (3.0 * single + 2.0 * double)


def factor_fill_bytes(n_dofs) -> int:
    """Extra sparse-factor memory of the dense block: its n_d^2 / 2 lower entries (float64 + int index) and ~60 B per
    entry of the assembled CSR terms (pattern sum, reduced split, slot maps)."""
    n_d = float(n_dofs)
    return int(0.5 * n_d * n_d * 12 + 60.0 * n_d * n_d)


__all__ = ('MAX_BOUNDARY_DOFS', 'RING_ANGLE', 'ExteriorBlock', 'ExteriorSurface', 'checked_coefficient',
           'edge_flux_matrix', 'exterior_block', 'exterior_bytes', 'exterior_flops', 'exterior_pair_bytes',
           'exterior_ring_functions', 'exterior_surface', 'factor_fill_bytes', 'image_sets', 'incident_plane_problems',
           'on_axis', 'steklov_fluxes', 'steklov_unit')
