"""Piecewise-homogeneous dielectrics around conductors by Laplace boundary elements, without a volume mesh of the
fields: the skeleton of flat panels between the regions of a triangle (planar or axisymmetric (r, z)) or tetrahedron
mesh (region_labels, mesh_skeleton), and the dense symmetric multi-region solve (dielectric_columns) on the Steklov
blocks of fem.bem_coupling. Host numpy / scipy; used by electrostatics_bem."""
# Formulation (symmetric multi-region Costabel / Steklov form). Every region R (one connected body of one permittivity
# eps_R; region 0 the unbounded background) carries the continuous P1 potential u of the skeleton and its own piecewise
# constant normal field. With m the panel normal pointing INTO R, fem.bem_coupling gives
#   -du/dm = T_R u,   T_R = V_R^-1 (M / 2 - K_R),   D_R = W_R + (M / 2 - K_R)^T T_R   (symmetric, >= 0),
# so eps_R T_R u is the normal D leaving the panel into R and eps_R D_R u its P1 moments. Continuity of normal D on a
# dielectric interface is sum_R eps_R D_R u = 0 at every dof off the conductors; u = V_k on the dofs of conductor k (the
# rims of the dielectrics standing on it included), u = 0 on dofs in a grounded / odd plane:
#   K = sum_R eps_R D_R reduced to (free dofs f, conductors c):  u_f = X v, X = -K_ff^-1 K_fc,  C = K_cc + K_cf X.
# K_ff is symmetric positive definite (Cholesky); C is symmetric, is the energy (v . C v / 2 = sum_R eps_R / 2 int
# |grad u|^2) and holds the FREE charge (D, not the total charge). D_R 1 = 0 is exact for every bounded region (and for
# the planar 2D gauge), so a body has no net polarisation charge to round-off whatever its permittivity.
# Why not the single layer of the total (free + polarisation) charge with the jump condition eps_1 E_1n = eps_2 E_2n
# (adjoint double layer): it is unsymmetric, finds the free charge as a small difference and loses accuracy like the
# permittivity ratio x the quadrature error on closed high-permittivity bodies. The equivalent charge is still what the
# field sums use: relative to the background sigma~ = eps_0 sum_R T_R u (eps_0 of region 0) on every panel, whose single
# layer in the homogeneous background is the potential everywhere (the double layers of the two sides of a panel cancel,
# a conductor's constant one vanishes outside it).
# Mirror / grounded planes: a region that has a face in a plane closes on its images there (the unbounded region: on
# every plane); a region that only comes near needs none. Nothing lying in a plane is a panel.
# Accuracy: capacitances ~ panel size^2 (lower at edges and triple lines, as any uniform mesh); the field INSIDE a body
# of permittivity ratio q is a difference of the outer sums ~ 1 / q of them, so its relative error is ~ q x theirs.
import time
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .bem_coupling import RING_ANGLE, ExteriorSurface, exterior_bytes, image_sets, steklov_fluxes
from .bem_laplace import laplace_panels

BACKGROUND = 0          # region index of the unbounded background
_FREE, _HELD = -1, -2   # RegionSkeleton.dof_conductor of an interface dof / a dof at 0 V in a grounded or odd plane
_REVERSED = {3: (0, 2, 1), 2: (1, 0)}   # corner order of the opposite normal
_AXES = 'xyz'


def conductor_side(index):
    """The side code of conductor `index` in RegionSkeleton.front / back (regions are >= 0)."""
    return -1 - index


@dataclass(eq=False)
class RegionSkeleton:
    """Panels between two different sides: corners (n, k, d) with corner_dofs (n, k) into the n_dofs skeleton points,
    front / back (n,) the side the corner-order normal points into / away from (a region >= 0 or conductor_side(k));
    permittivity: relative one per region (0: the background); planes: per region ((axis, position, sign), ...) of the
    planes it closes on (sign +1 mirror, -1 grounded or odd); dof_conductor (n_dofs,): the conductor holding a dof,
    _FREE, or _HELD at 0 V."""
    corners: np.ndarray
    corner_dofs: np.ndarray
    front: np.ndarray
    back: np.ndarray
    n_dofs: int
    dof_conductor: np.ndarray
    permittivity: tuple
    planes: tuple
    axisymmetric: bool = False

    @cached_property
    def panels(self):
        return laplace_panels(self.corners, self.axisymmetric)

    @property
    def n_free(self) -> int:
        return int(np.sum(self.dof_conductor == _FREE))

    def region_rows(self, region) -> tuple:
        """(panels whose normal points into the region, panels whose normal points out of it)."""
        return np.flatnonzero(self.front == region), np.flatnonzero(self.back == region)

    def region_surface(self, region) -> tuple:
        """(panel rows, ExteriorSurface with every normal pointing into the region) of one region."""
        inward, outward = self.region_rows(region)
        dimensions = self.corners.shape[2]
        reverse = _REVERSED[dimensions]
        corners = np.concatenate([self.corners[inward], self.corners[outward][:, reverse]])
        dofs = np.concatenate([self.corner_dofs[inward], self.corner_dofs[outward][:, reverse]])
        ids, local = np.unique(dofs, return_inverse=True)
        local = local.reshape(dofs.shape).astype(np.int64)
        positions = np.zeros(dimensions)   # image_sets places '<axis>_lo' at entry <axis> of its window
        for axis, position, _ in self.planes[region]:
            positions[axis] = position
        planes = tuple((f'{_AXES[axis]}_lo', sign) for axis, _, sign in self.planes[region])
        images = image_sets(corners, local, planes, positions, self.axisymmetric)
        surface = ExteriorSurface(laplace_panels(corners, self.axisymmetric), local, ids, images, (), planes,
                                  bounded=region != BACKGROUND)
        return np.concatenate([inward, outward]), surface

    def region_sizes(self) -> list:
        """[(panels, dofs)] per region."""
        sizes = []
        for region in range(len(self.permittivity)):
            rows = np.concatenate(self.region_rows(region))
            sizes.append((rows.size, np.unique(self.corner_dofs[rows]).size))
        return sizes

    def solve_bytes(self, n_conductors) -> float:
        """Host peak of dielectric_columns (region_solve_bytes of this skeleton)."""
        return region_solve_bytes(self.region_sizes(), self.n_free + n_conductors)


def region_solve_bytes(sizes, n_reduced) -> float:
    """Host peak [bytes] of dielectric_columns for regions of (panels, dofs) `sizes`: the kept flux maps, the reduced
    matrix with its factor, and the largest region's Steklov build (exterior_bytes and its flux map)."""
    kept = 8.0 * sum(float(n_p) * n_d for n_p, n_d in sizes)
    largest = max(exterior_bytes(n_p, n_d) + 8.0 * n_p * n_d for n_p, n_d in sizes)
    return kept + 2.0 * 8.0 * float(n_reduced) ** 2 + largest


@dataclass(eq=False)
class DielectricColumns:
    """Solution per volt of each conductor, vacuum permittivity 1 (multiply charges by eps0): capacitance (c, c) of the
    free charges, free (n, c) the free charge density on the conductor panels (0 on dielectric interfaces), equivalent
    (n, c) = sigma~ of the module header, potentials (n_dofs, c), infinity (c,) the potential at infinity of the planar
    2D gauge (else 0)."""
    capacitance: np.ndarray
    free: np.ndarray
    equivalent: np.ndarray
    potentials: np.ndarray
    infinity: np.ndarray


def dielectric_columns(skeleton, n_conductors, *, counts=None, timings=None) -> DielectricColumns:
    """The multi-region solve of the module header, one dense Steklov block per region. counts / timings (dicts,
    updated): listed pairs per tier over all regions; 'assembly' (the blocks with their factorisations) and 'factor'
    (the reduced matrix) seconds."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve
    from scipy.sparse import csr_matrix
    started = time.perf_counter()
    n_conductors = int(n_conductors)
    free = skeleton.dof_conductor == _FREE
    held = skeleton.dof_conductor >= 0
    n_free = int(free.sum())
    index = np.full(skeleton.n_dofs, -1, dtype=np.int64)
    index[free] = np.arange(n_free)
    index[held] = n_free + skeleton.dof_conductor[held]
    reduced = np.zeros((n_free + n_conductors, n_free + n_conductors))
    parts, level = [], None
    for region, permittivity in enumerate(skeleton.permittivity):
        rows, surface = skeleton.region_surface(region)
        region_counts = {}
        unit, transfer, equilibrium = steklov_fluxes(surface, region_counts)
        if counts is not None:
            for tier, count in region_counts.items():
                counts[tier] = counts.get(tier, 0) + count
        local = index[surface.full_ids]
        present = np.flatnonzero(local >= 0)
        targets, column = np.unique(local[present], return_inverse=True)
        gather = csr_matrix((np.ones(present.size), (column.reshape(-1), present)), shape=(targets.size, local.size))
        block = np.asarray(gather @ np.asarray(gather @ unit).T)   # P^T D P, D symmetric
        factor = permittivity * (RING_ANGLE if skeleton.axisymmetric else 1.0)   # ring blocks are per radian
        reduced[np.ix_(targets, targets)] += factor * block
        parts.append((rows, surface.full_ids, transfer, permittivity))
        if region == BACKGROUND:
            level = equilibrium
        del unit, block
    assembled = time.perf_counter()
    columns = np.zeros((n_free + n_conductors, n_conductors))
    columns[n_free:] = np.eye(n_conductors)
    if n_free:
        try:
            factorised = cho_factor(reduced[:n_free, :n_free], lower=True, check_finite=True)
        except (LinAlgError, ValueError):
            raise ValueError('the dielectric interface matrix is not positive definite (overlapping panels, or '
                             'non-finite entries)') from None
        columns[:n_free] = -cho_solve(factorised, reduced[:n_free, n_free:], check_finite=False)
    capacitance = reduced[n_free:] @ columns
    capacitance = 0.5 * (capacitance + capacitance.T)
    potentials = np.zeros((skeleton.n_dofs, n_conductors))
    potentials[index >= 0] = columns[index[index >= 0]]
    on_conductor = (skeleton.front < 0) | (skeleton.back < 0)
    n_panels = skeleton.corners.shape[0]
    free_density, equivalent = np.zeros((n_panels, n_conductors)), np.zeros((n_panels, n_conductors))
    background = skeleton.permittivity[BACKGROUND]
    for rows, ids, transfer, permittivity in parts:
        flux = transfer @ potentials[ids]
        equivalent[rows] += background * flux
        beside = on_conductor[rows]
        free_density[rows[beside]] = permittivity * flux[beside]
    infinity = np.zeros(n_conductors) if level is None else level @ potentials[parts[BACKGROUND][1]]
    if not all(np.all(np.isfinite(values)) for values in (capacitance, equivalent)):
        raise ValueError('the dielectric solve gave non-finite charges')
    if timings is not None:
        timings['assembly'] = assembled - started
        timings['factor'] = time.perf_counter() - assembled
    return DielectricColumns(capacitance, free_density, equivalent, potentials, infinity)


# ---- the skeleton of a mesh ----
def region_labels(pairs, permittivity, background, excluded, opening) -> tuple:
    """(region per element int64, -1 excluded; permittivity per region) of a mesh: connected bodies (through shared
    faces / edges) of equal permittivity (compared as given, (n,)) among the elements not `excluded` (conductors,
    elements below a ground plane). pairs (m, 2): the elements beside every face / edge, the second -1 on the outer
    boundary; opening (m,) bool: the outer ones beyond which space goes on. Region 0 is the unbounded background,
    joined by every body of the background permittivity that reaches an opening; other bodies of it are bounded
    regions."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pairs = np.asarray(pairs, dtype=np.int64)
    permittivity = np.asarray(permittivity)
    n = permittivity.size
    first, second = pairs[:, 0], pairs[:, 1]
    inner = second >= 0
    a, b = first[inner], second[inner]
    joined = ~excluded[a] & ~excluded[b] & (permittivity[a] == permittivity[b])
    graph = coo_matrix((np.ones(int(joined.sum()), dtype=np.int8), (a[joined], b[joined])), shape=(n, n))
    count, component = connected_components(graph, directed=False)
    value = np.empty(count, dtype=permittivity.dtype)
    value[component] = permittivity
    unbounded = np.zeros(count, dtype=bool)
    unbounded[component[first[np.asarray(opening, dtype=bool)]]] = True
    unbounded &= value == background
    used = np.zeros(count, dtype=bool)
    used[component[~excluded]] = True
    bodies = np.flatnonzero(used & ~unbounded)
    number = np.full(count, BACKGROUND, dtype=np.int64)
    number[bodies] = 1 + np.arange(bodies.size)
    labels = number[component]
    labels[excluded] = -1
    return labels, (float(background), *(float(item) for item in value[bodies]))


def lattice_ids(nodes, weights) -> tuple:
    """(ids (k, P), their count) numbering the points of the integer lattice weights (P, c) (rows summing to 2^level) on
    entities with ascending corner nodes (k, c): points on a shared node or edge get one id from the mesh topology
    (no coordinates compared)."""
    nodes = np.asarray(nodes, dtype=np.int64)
    weights = np.broadcast_to(np.asarray(weights, dtype=np.int64), (nodes.shape[0], *np.shape(weights)))
    names = np.where(weights > 0, nodes[:, None, :], -1)
    order = np.argsort(names, axis=2, kind='stable')
    keys = np.concatenate([np.take_along_axis(names, order, 2), np.take_along_axis(weights, order, 2)], axis=2)
    unique, inverse = np.unique(keys.reshape(-1, keys.shape[2]), axis=0, return_inverse=True)
    return inverse.reshape(weights.shape[:2]).astype(np.int64), len(unique)


def _panels_3d(mesh, faces, back_element, level) -> tuple:
    from .surface_triangles import lattice, surface_triangles
    surface = surface_triangles(mesh, faces, back_element, level)
    bary, triangles = lattice(level)
    ids, count = lattice_ids(mesh.faces[faces], np.rint(bary * 2 ** int(level)))
    ids = ids[:, triangles]                                           # (k, s, 3), the order of surface_triangles
    ids[surface.flipped] = ids[surface.flipped][:, :, _REVERSED[3]]
    return surface.corners, ids.reshape(-1, 3), count, surface.face_row


def _panels_2d(mesh, edges, back_element, level) -> tuple:
    from .elements import edge_geometry
    pieces = 2 ** int(level)
    points, _, _ = edge_geometry(mesh, edges, np.linspace(0.0, 1.0, pieces + 1), 2)   # (k, m + 1, 2)
    steps = np.arange(pieces + 1)
    ids, count = lattice_ids(mesh.edges[edges], np.stack([pieces - steps, steps], axis=1))
    corners = np.stack([points[:, :-1], points[:, 1:]], axis=2)       # (k, m, 2, 2)
    ids = np.stack([ids[:, :-1], ids[:, 1:]], axis=2)
    ends = mesh.points[mesh.edges[edges]]
    chord, middle = ends[:, 1] - ends[:, 0], ends.mean(axis=1)
    inside = mesh.points[mesh.triangles[back_element]].mean(axis=1) - middle
    flipped = -chord[:, 1] * inside[:, 0] + chord[:, 0] * inside[:, 1] > 0.0   # the left normal points to back_element
    corners[flipped] = corners[flipped][:, :, _REVERSED[2]]
    ids[flipped] = ids[flipped][:, :, _REVERSED[2]]
    return corners.reshape(-1, 2, 2), ids.reshape(-1, 2), count, np.repeat(np.arange(len(edges)), pieces)


def mesh_skeleton(mesh, entities, front, back, back_element, permittivity, region_planes, planes, *, level, tolerance,
                  axisymmetric=False) -> tuple:
    """(RegionSkeleton, row of the entity per panel) of mesh faces (3D) / edges (2D) `entities` (k,) split 4^level /
    2^level times on the curved entity: front / back (k,) side codes (the back one holds back_element (k,)),
    region_planes as RegionSkeleton.planes, planes ((axis, position, sign), ...) every plane of the model, corners
    within `tolerance` [m] of one put on it. ValueError when two conductors share a mesh point or a conductor meets a
    grounded / odd plane (a short); RuntimeError when corners of one number do not coincide."""
    entities = np.asarray(entities, dtype=np.int64)
    dimensions = mesh.points.shape[1]
    build = _panels_3d if dimensions == 3 else _panels_2d
    corners, corner_dofs, n_dofs, row = build(mesh, entities, np.asarray(back_element, dtype=np.int64), level)
    front, back = np.asarray(front, dtype=np.int64)[row], np.asarray(back, dtype=np.int64)[row]
    dof_conductor = np.full(n_dofs, _FREE, dtype=np.int64)
    for axis, position, sign in planes:
        near = np.abs(corners[:, :, axis] - position) <= tolerance
        corners[:, :, axis][near] = position
        if sign < 0:
            dof_conductor[corner_dofs[near]] = _HELD
    places = np.empty((n_dofs, dimensions))
    places[corner_dofs] = corners
    spread = float(np.abs(corners - places[corner_dofs]).max(initial=0.0))
    if spread > tolerance:
        raise RuntimeError(f'mesh_skeleton: panel corners {spread:.3g} m apart share a point number (the numbering of '
                           'lattice_ids and the panel corners are out of step)')
    for index in np.unique(-1 - np.concatenate([front[front < 0], back[back < 0]])):
        code = conductor_side(index)
        dofs = np.unique(corner_dofs[(front == code) | (back == code)])
        taken = dof_conductor[dofs]
        if np.any(taken == _HELD):
            raise ValueError('a conductor touches the grounded / antisymmetry plane (a short): it must lie strictly '
                             'off it')
        if np.any(taken >= 0):
            raise ValueError('two conductors share a mesh point: touching conductors are one conductor (one feature)')
        dof_conductor[dofs] = index
    skeleton = RegionSkeleton(corners, corner_dofs, front, back, n_dofs, dof_conductor, tuple(permittivity),
                              tuple(region_planes), bool(axisymmetric))
    return skeleton, row
