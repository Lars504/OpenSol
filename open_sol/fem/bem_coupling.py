"""FEM-BEM coupling of an unbounded homogeneous Laplace exterior to a triangle (planar 2D) or tetrahedron (3D) FEM
model: the symmetric (Costabel) Steklov block on the trace dofs of selected window faces (the exterior's
Dirichlet-to-Neumann map, dense), the window faces it does not cover taken as infinite planes by images, the plane
check of an incident (applied uniform field) potential, its size guards and estimates; host numpy / scipy
(fem.bem_laplace kernels). The potential FEM types add it to their operator
(FEMDiffusionSystemCommon.set_exterior_block; physics/potential bem_exterior)."""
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
# Planes: a window face outside Gamma is an infinite plane (one per axis at most: two opposite planes would need
# infinite images): insulating / mirror (Neumann 0: image sign +1) or grounded (Dirichlet 0: sign -1). Every product of
# their reflections adds an image panel set (corners reflected, the corner order reversed for an odd count so its
# computed normal is the reflected outward normal; its trace dofs those of the own panels); V, K and W sum the sets
# with their signs (the half-space Green's function: symmetric, the Maue identity holds on the closed union of the
# sets). A grounded plane makes the kernel decay in 2D too (no gauge; the block anchors: the plane is the reference).
# Incident potential (an applied uniform field: u_inc = offset - E0 . x, harmonic everywhere, not decaying): the
# exterior carries the scattered u - u_inc, so -t = S (u - u_inc) - t_inc and the weak form gains the load
# c_e (S u_inc + <t_inc, v>) on the right (FEMDiffusionSystemCommon.exterior_incident_load: D u_inc of the interpolated
# trace, t_inc = -E0 . n per window face through the FEM's own face load, so a homogeneous model reproduces u_inc
# exactly); the flux into the exterior is then c_e 1^T D u minus the load's sum. u_inc must obey the planes
# (incident_plane_problems): E0 parallel to an insulating plane, normal to a grounded one with u_inc = 0 on it.
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .bem_laplace import (CHUNK_VALUES, FOUR_PI, LaplacePanels, double_layer_rows, galerkin_rows, laplace_panels,
                          surface_curls, trace_mass)

MAX_BOUNDARY_DOFS = 3000   # default limit of the trace dofs (dense block 72 MB; its fill in the factor ~ n^3 / 3 flops)
_AXES = 'xyz'
_FLOAT64 = 8


@dataclass(frozen=True, eq=False)
class ExteriorSurface:
    """Gamma as flat panels oriented out of the FEM domain: panels (fem.bem_laplace.LaplacePanels), corner_dofs (n, k)
    into the trace numbering 0 .. n_dofs - 1, full_ids (n_dofs,) ascending int64 full-mesh dof ids of the trace dofs;
    images: (LaplacePanels, corner_dofs, sign) of the plane reflections (own panel order); faces: the Gamma faces;
    planes: ((face, sign), ...) of the imaged window faces."""
    panels: LaplacePanels
    corner_dofs: np.ndarray
    full_ids: np.ndarray
    images: tuple
    faces: tuple
    planes: tuple

    @property
    def n_dofs(self) -> int:
        return int(self.full_ids.size)

    @property
    def dimensions(self) -> int:
        return self.panels.dimensions

    @property
    def neutral(self) -> bool:
        """Planar 2D with no grounded plane: the zero net flux gauge (module header)."""
        return self.dimensions == 2 and all(sign > 0.0 for _, _, sign in self.images)

    @property
    def anchors(self) -> bool:
        """The block fixes the potential level (3D: ground at infinity; a grounded plane)."""
        return not self.neutral


@dataclass(eq=False)
class ExteriorBlock:
    """Steklov block of an exterior: unit (n_dofs, n_dofs) float64 symmetric (per unit exterior coefficient) on the
    trace dofs full_ids (ascending full-mesh ids); the operator takes coefficient x unit. row_sums = unit 1: the flux
    leaving the FEM domain into the exterior is coefficient x row_sums . u_Gamma (outward_flux). anchors: the block
    fixes the potential level; neutral: the planar 2D zero net flux gauge. faces / planes as ExteriorSurface; panels,
    counts (listed pairs per tier) and seconds of the build."""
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

    def __post_init__(self):
        if self.row_sums is None:
            self.row_sums = self.unit.sum(axis=1)

    @property
    def n_dofs(self) -> int:
        return int(self.full_ids.size)

    def with_coefficient(self, coefficient) -> 'ExteriorBlock':
        """The same unit block at another exterior coefficient (> 0, finite)."""
        return ExteriorBlock(self.full_ids, self.unit, checked_coefficient(coefficient), self.anchors, self.neutral,
                             self.faces, self.planes, self.panels, self.row_sums, self.counts, self.seconds)

    def outward_flux(self, values) -> float:
        """Flux leaving the FEM domain through Gamma into the exterior [c u per m in 2D] of full-numbering values."""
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
        pieces = ((a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac))   # each keeps the face's orientation
        local = ((0, 3, 4), (3, 1, 5), (4, 5, 2), (3, 5, 4))
        corners = np.concatenate([np.stack(piece, axis=1) for piece in pieces])
        ids = np.concatenate([entities[:, list(columns)] for columns in local])
    else:
        corners, ids = points, entities
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = normal @ _outward(face, 3) < 0.0
    ids[flip] = ids[flip][:, (0, 2, 1)]
    corners[flip] = corners[flip][:, (0, 2, 1)]
    return corners, ids


def exterior_surface(mesh, order, sides, planes, label='exterior') -> ExteriorSurface:
    """ExteriorSurface of Gamma = the window edges (2D) / faces (3D) `sides` ({face: int64 mesh entities}, one entry
    per Gamma face) of a mesh with an axis-aligned window, FEM order 1 / 2; planes ((face, sign), ...): the imaged
    window faces (sign +1 insulating, -1 grounded; one per axis). ValueError on an empty Gamma or two planes on one
    axis."""
    dimensions = mesh.points.shape[1]
    window = tuple(float(value) for value in mesh.window)
    axes = [_AXES.index(face[0]) for face, _ in planes]
    if len(set(axes)) != len(axes):
        raise ValueError(f'{label}: two opposite window faces outside the exterior boundary ({planes}) would need '
                         'infinitely many images: put one of them in the exterior boundary')
    parts = [(_sides_2d if dimensions == 2 else _sides_3d)(mesh, order, face, np.asarray(entities, dtype=np.int64))
             for face, entities in sides.items() if len(entities)]
    if not parts:
        raise ValueError(f'{label}: the exterior boundary has no window edge / face')
    corners = np.concatenate([part[0] for part in parts])
    full = np.concatenate([part[1] for part in parts])
    full_ids, inverse = np.unique(full, return_inverse=True)
    corner_dofs = inverse.reshape(full.shape).astype(np.int64)
    images = image_sets(corners, corner_dofs, planes, window)
    return ExteriorSurface(laplace_panels(corners), corner_dofs, full_ids, images, tuple(sides), tuple(planes))


def image_sets(corners, corner_dofs, planes, window) -> tuple:
    """((LaplacePanels, corner_dofs, sign), ...) of every product of the plane reflections ((face, sign), ...; window
    (lo..., hi...) places the faces) of oriented panels corners (n, k, d) with their trace dofs: corners reflected,
    the corner order reversed for an odd count (the computed normal is then the reflected outward one), sign the
    product of the planes' signs."""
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
            images.append((laplace_panels(image), np.ascontiguousarray(dofs), sign))
    return tuple(images)


# ---- the Steklov block ----
def _scales(dimensions) -> tuple:
    """(single-layer, double-layer) factors of the unit kernels: G = I / (4 pi) or -I / (2 pi) of the 1 / r or ln r
    integrals, double layer 1 / (4 pi) or 1 / (2 pi) (fem.bem_laplace P1 comment)."""
    return (1.0 / FOUR_PI, 1.0 / FOUR_PI) if dimensions == 3 else (-0.5 / math.pi, 0.5 / math.pi)


def steklov_unit(surface, counts=None) -> np.ndarray:
    """(n_dofs, n_dofs) float64 symmetric D = W + B^T V~^-1 B of an ExteriorSurface per unit exterior coefficient
    (module header), D 1 = 0 projected for the planar 2D gauge. counts (dict, updated): listed pairs per tier. Peak
    host memory ~ 8 (n_p^2 + n_p n_d + 2 n_d^2) bytes (exterior_bytes); ValueError when V is not positive
    definite."""
    from scipy.linalg import LinAlgError, cho_factor, solve_triangular
    counts = {} if counts is None else counts
    own = surface.panels
    dimensions, n_p, n_d = own.dimensions, own.count, surface.n_dofs
    single, double = _scales(dimensions)
    sets = [(own, surface.corner_dofs, 1.0, True)] + [(panels, dofs, sign, False)
                                                       for panels, dofs, sign in surface.images]
    own_curls = surface_curls(own, surface.corner_dofs, n_d)
    set_curls = [own_curls] + [surface_curls(panels, dofs, n_d) for panels, dofs, _, _ in sets[1:]]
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
            integrals = galerkin_rows(own, panels, low, high, own=is_own, counts=counts)   # (m, n_p) unit kernel
            single_layer[low:high] += (sign * single) * integrals
            block = np.zeros((touched.size, n_d))
            for test_curl, curl in zip(test, curls):
                block += test_curl @ np.asarray((curl.T @ integrals.T).T)   # C_own^T I C_set on the touched rows
            hypersingular[touched] += (sign * single) * block
            del integrals, block
            operator[low:high] -= (sign * double) * double_layer_rows(own, panels, dofs, n_d, low, high, own=is_own,
                                                                      counts=counts)
    mass = trace_mass(own, surface.corner_dofs, n_d).tocoo()
    operator[mass.row, mass.col] += 0.5 * mass.data   # a panel's corners are distinct dofs: unique entries
    neutral = surface.neutral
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
        hypersingular -= np.outer(projected, projected) / float(weights @ weights)
    del factor, reduced, operator
    hypersingular += hypersingular.T.copy()
    hypersingular *= 0.5
    if neutral:   # constants in the kernel: P D P with P = I - 1 1^T / n
        hypersingular -= hypersingular.mean(axis=0)[None, :]
        hypersingular -= hypersingular.mean(axis=1)[:, None]
    if not np.all(np.isfinite(hypersingular)):
        raise ValueError('the exterior Steklov block has non-finite entries')
    return hypersingular


def exterior_block(surface, coefficient, *, max_boundary_dofs=MAX_BOUNDARY_DOFS, label='exterior') -> ExteriorBlock:
    """ExteriorBlock of an ExteriorSurface at exterior coefficient c_e: refused (ValueError) above max_boundary_dofs
    trace dofs or when the build peak (exterior_bytes) exceeds the free host memory."""
    from ..core.host_memory import available_bytes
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
        raise ValueError(f'{label}: the exterior block needs ~{needed / 1e9:.3g} GB of host memory, '
                         f'{room / 1e9:.3g} GB are available: coarsen the mesh on the exterior faces')
    counts = {}
    start = time.perf_counter()
    unit = steklov_unit(surface, counts)
    return ExteriorBlock(surface.full_ids, unit, coefficient, surface.anchors, surface.neutral, surface.faces,
                         surface.planes, n_p, counts=counts, seconds=time.perf_counter() - start)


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


def exterior_pair_bytes(n_panels, n_sets=1) -> float:
    """Streamed bytes of the pair integrals: ~20 float64 arrays per (target, source) pair and set (single layer, double
    layer, the curl products; listed near pairs not counted)."""
    return 20.0 * _FLOAT64 * float(n_panels) ** 2 * n_sets


def factor_fill_bytes(n_dofs) -> int:
    """Extra sparse-factor memory of the dense block: its n_d^2 / 2 lower entries (float64 + int index) and ~60 B per
    entry of the assembled CSR terms (pattern sum, reduced split, slot maps)."""
    n_d = float(n_dofs)
    return int(0.5 * n_d * n_d * 12 + 60.0 * n_d * n_d)


__all__ = ('MAX_BOUNDARY_DOFS', 'ExteriorBlock', 'ExteriorSurface', 'checked_coefficient', 'exterior_block',
           'exterior_bytes', 'exterior_flops', 'exterior_pair_bytes', 'exterior_surface', 'factor_fill_bytes',
           'image_sets', 'incident_plane_problems', 'steklov_unit')
