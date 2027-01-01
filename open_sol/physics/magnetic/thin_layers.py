"""Thin layers and surface impedances of the magnetic solvers on element meshes, so thin regions need no mesh: the
exact 1D through-thickness two-port of a conducting / magnetic sheet (gamma coth / csch of gamma d on doubled trace
dofs), the tangential reluctance of a thin low-permeability gap (single-valued A), the Leontovich surface impedance
of an unmeshed good conductor (Robin nu gamma), the triangle dof split along sheet edges, the tangential stiffness
of a thin magnetic sheet on tetrahedron faces (magnetostatics_3d, scalar potential) and the thin gap on interior
tetrahedron faces of the Nedelec A types (ThinGap3D). Host numpy, scipy inside functions."""
# Conventions (exp(+j omega t), peak phasors; 2D A formulation, B-space; per unit length planar, per radian axisym):
# - Sheet of thickness d, conductivity sigma, permeability mu0 mu_r: inside, A depends on the normal coordinate only,
#   nu A'' = j omega sigma A, gamma = sqrt(j omega mu0 mu_r sigma) = (1 + j) / delta. Galerkin with the exact shape
#   functions gives the per-length 2 x 2 matrix nu gamma [[coth, -csch], [-csch, coth]] (gamma d) on the two side traces
#   (a1, a2) (static / sigma = 0 limit (nu / d) [[1, -1], [-1, 1]]: tangential flux (a1 - a2) per depth through the
#   sheet); summed over the trace mass M_ij = int phi_i phi_j ds (x r axisymmetric). conj(a) . K a = int nu |A'|^2 +
#   j omega sigma int |A|^2 through the thickness, so the sheet loss is (omega / 2) Im(a^H K a) and its energy
#   Re(a^H K a) / 4, exact for the discrete traces. The tangential term nu d int dA/ds dv/ds of the sheet itself is left
#   out (it is the thin gap's term: O(d / h) for a sheet in air).
# - Superconducting film (London, london.py): the stiffness S = 1 / (mu0 lambda^2) joins the eddy term,
#       gamma^2 = mu (j omega sigma + S).
#   Then Re(a^H K a) / 4 holds the magnetic energy and the carriers' kinetic energy S int |A|^2 / 4, with
#       int |A|^2 = Im(a^H K a) / (omega sigma),
#   read at a vanishing sigma for a lossless film (kinetic_blocks).
# - Outer faces: one side; 'insulation' backing A = 0 behind (nu gamma coth), 'symmetry' backing H_t = 0 behind (the
#   Schur complement nu gamma tanh).
# - Thin gap of thickness d and mu_r: B_n continuous (A single-valued), the scalar potential jumps by H_n d, so its
#   energy is d nu int B_n^2 dS: the term d nu int b(A) b(v) ds with b(A) = dA/ds (+ t_r A / r axisymmetric, B_n =
#   (1 / r) d(r A)/ds). The drawn material runs through the gap line (its d / mu_side share is not removed).
#   Forces: the parts are drawn touching, so a part's stress is the gap's own at its side (gap_stress_faces).
# - 3D thin gap (Nedelec A, tetrahedra): the same term on interior faces, d nu int (n . curl A)(n . curl W) dS, on the
#   face-local dofs only (fem.nedelec_faces3d.normal_curl_blocks: flat faces, exact, face data only); real
#   symmetric, no loss; energy (1/4) Re a^H K a (harmonic, peak phasors) or (1/2) a^T K a (time domain).
# - Leontovich: E_t = Z_s n x H, Z_s = (1 + j) / (sigma delta) = gamma / sigma: the conductor side has A ~ exp(-gamma
#   x), so its natural term is the Robin nu_c gamma int A v ds; loss (omega / 2) Im(a^H R a) = int |H_t|^2 / (2 sigma
#   delta) ds, exact for the discrete traces. Valid for delta << the conductor's size and radius of curvature.
import cmath
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import MU0
from ...core.model_check import model_check_of
from ...fem.assembly import append_blocks
from ...fem.interface_layers import (edge_local_dofs, edge_positions, edge_trace_mass, edge_trace_rule, split_dof_map,
                                     split_interface)
from .london import MIN_LOSS_SHARE

SERIES_LIMIT = 1e-3        # |gamma d| below which gamma coth / gamma csch / gamma tanh use their Taylor series
ASYMPTOTIC_LIMIT = 40.0    # Re(gamma d) above which coth = tanh = 1 and csch = 2 exp(-gamma d) (no overflow)
LAYER_BACKINGS = ('insulation', 'symmetry')   # an outer-face layer: A = 0 or H_t = 0 behind it


# ---- 1D through-thickness coefficients ----
def propagation_constant(omega, sigma, mu_r, stiffness=0.0) -> complex:
    """gamma = sqrt(j omega mu0 mu_r sigma) = (1 + j) / delta [1/m] (0 for sigma = 0); a superconductor's London
    stiffness S [1/(H m)] adds mu0 mu_r S to gamma^2."""
    return cmath.sqrt(MU0 * float(mu_r) * complex(float(stiffness), float(omega) * float(sigma)))


def skin_depth(omega, sigma, mu_r) -> float:
    """delta = sqrt(2 / (omega mu0 mu_r sigma)) [m]; inf for sigma = 0."""
    product = float(omega) * MU0 * float(mu_r) * float(sigma)
    return math.inf if product <= 0.0 else math.sqrt(2.0 / product)


def layer_admittances(omega, sigma, mu_r, thickness, stiffness=0.0) -> tuple:
    """(nu gamma coth(gamma d), nu gamma csch(gamma d)) [1/H] of a sheet, nu = 1 / (mu0 mu_r): the self and mutual
    terms of its two-port; series below SERIES_LIMIT (static limit nu / d, nu / d), asymptotic above
    ASYMPTOTIC_LIMIT. stiffness: propagation_constant."""
    thickness = float(thickness)
    if not (math.isfinite(thickness) and thickness > 0.0 and float(mu_r) > 0.0 and float(sigma) >= 0.0):
        raise ValueError(f'thin layer: thickness > 0, mu_r > 0 and sigma >= 0 needed, got d = {thickness!r}, mu_r = '
                         f'{mu_r!r}, sigma = {sigma!r}')
    reluctivity = 1.0 / (MU0 * float(mu_r))
    gamma = propagation_constant(omega, sigma, mu_r, stiffness)
    x = gamma * thickness
    if abs(x) < SERIES_LIMIT:
        square = x * x
        own = (1.0 + square / 3.0 - square * square / 45.0) / thickness       # x coth x / d
        mutual = (1.0 - square / 6.0 + 7.0 * square * square / 360.0) / thickness   # x csch x / d
    elif x.real > ASYMPTOTIC_LIMIT:
        own, mutual = gamma, 2.0 * gamma * cmath.exp(-x)
    else:
        own, mutual = gamma / cmath.tanh(x), gamma / cmath.sinh(x)
    return reluctivity * own, reluctivity * mutual


def backed_admittance(omega, sigma, mu_r, thickness, backing, stiffness=0.0) -> complex:
    """One-sided sheet on an outer face: 'insulation' (A = 0 behind) nu gamma coth(gamma d); 'symmetry' (H_t = 0
    behind) nu gamma tanh(gamma d) (0 for sigma = 0)."""
    if backing not in LAYER_BACKINGS:
        raise ValueError(f"thin layer backing must be one of {', '.join(LAYER_BACKINGS)}, got {backing!r}")
    own, _ = layer_admittances(omega, sigma, mu_r, thickness, stiffness)
    if backing == 'insulation':
        return own
    reluctivity = 1.0 / (MU0 * float(mu_r))
    gamma = propagation_constant(omega, sigma, mu_r, stiffness)
    x = gamma * float(thickness)
    if abs(x) < SERIES_LIMIT:
        square = x * x
        return reluctivity * square * (1.0 - square / 3.0 + 2.0 * square * square / 15.0) / float(thickness)
    return reluctivity * (gamma if x.real > ASYMPTOTIC_LIMIT else gamma * cmath.tanh(x))


def surface_admittance(omega, sigma, mu_r) -> complex:
    """Leontovich Robin coefficient nu_c gamma = (1 + j) / (mu0 mu_r delta) [1/H] of a good conductor (sigma > 0)."""
    if not (float(sigma) > 0.0 and float(mu_r) > 0.0 and float(omega) > 0.0):
        raise ValueError(f'impedance boundary: sigma > 0, mu_r > 0 and a frequency > 0 needed, got sigma = {sigma!r}, '
                         f'mu_r = {mu_r!r}')
    return propagation_constant(omega, sigma, mu_r) / (MU0 * float(mu_r))


# ---- 2D runtime objects ----
@dataclass(frozen=True, eq=False)
class ThinLayer:
    """Conducting / magnetic sheet: interior mesh edges (two window elements: doubled dofs) and outer-face edges (one
    window element, `backing` behind), thickness [m], sigma [S/m], mu_r, London stiffness 1 / (mu0 lambda^2) [1/(H m)]
    of a superconducting film (0: normal)."""
    name: str
    edges: np.ndarray
    outer_edges: np.ndarray
    thickness: float
    sigma: float
    mu_r: float
    backing: str = 'insulation'
    stiffness: float = 0.0


@dataclass(frozen=True, eq=False)
class ThinGap:
    """Thin low-permeability gap on interior mesh edges: thickness [m], mu_r (A single-valued)."""
    name: str
    edges: np.ndarray
    thickness: float
    mu_r: float


@dataclass(frozen=True, eq=False)
class ThinGap3D:
    """Thin low-permeability gap on interior tetrahedron faces (Nedelec A types): faces the fem.nedelec_faces3d.FaceSet
    (owner: face_elements[:, 0], a window element), blocks (k, n, n) float64 d nu int (n . curl W_i)(n . curl W_j) dS
    (face data only: any dof map of the degree), thickness [m], mu_r. Build with thin_gap_3d; the solver keeps the
    face-local dofs `local` (k, n) of its current dof map."""
    name: str
    faces: object
    blocks: np.ndarray
    thickness: float
    mu_r: float

    def quadratic(self, local, values) -> float:
        """Re(a^H K a) of the gap term for a full-numbering potential (real or complex) on local (k, n) dofs."""
        face_values = values[local]
        return float(np.real(np.einsum('ki,kij,kj->', np.conj(face_values), self.blocks, face_values)))

    def change_work(self, local, values, previous) -> float:
        """(a - a_old)^T K a [J] of a real potential step on local (k, n) dofs (the gap's right-point work)."""
        face_values = values[local]
        return float(np.einsum('ki,kij,kj->', face_values - previous[local], self.blocks, face_values))

    def mean_normal_flux(self, dofs, values) -> float:
        """Area mean of |B_n| [T] over the gap faces (|.| of the complex amplitude for phasors)."""
        from ...fem.nedelec_faces3d import normal_curl_values
        flux, weights = normal_curl_values(self.faces, dofs, values)
        return float(np.einsum('kq,kq->', np.abs(flux), weights) / weights.sum())


def thin_gap_3d(name, mesh, faces, thickness, mu_r, degree) -> ThinGap3D:
    """ThinGap3D of interior mesh faces (k,) (owners face_elements[:, 0]) for Nedelec degree 1 / 2; ValueError for
    thickness or mu_r not finite and > 0, a face without two elements, or curved faces."""
    from ...fem.nedelec_faces3d import face_set, normal_curl_blocks
    thickness, mu_r = float(thickness), float(mu_r)
    if not (math.isfinite(thickness) and thickness > 0.0 and math.isfinite(mu_r) and mu_r > 0.0):
        raise ValueError(f"thin gap '{name}': thickness > 0 and mu_r > 0 needed, got d = {thickness!r}, mu_r = "
                         f'{mu_r!r}')
    owners = mesh.face_elements[faces].astype(np.int64)
    if (owners < 0).any():
        raise ValueError(f"thin gap '{name}': {int((owners[:, 1] < 0).sum())} faces lie on the mesh boundary")
    face_rows = face_set(mesh, faces, owners[:, 0])
    return ThinGap3D(name, face_rows, normal_curl_blocks(face_rows, degree, thickness / (MU0 * mu_r)), thickness,
                     mu_r)


_GAP_LISTS = ('gaps', '_gaps', '_layers')   # where the solvers with add_thin_gap keep their gaps (first one found)


def gap_stress_faces(solver) -> tuple | None:
    """(mesh edges / faces (k,) int64, mu0 mu_r (k,)) of a solver's thin gaps for the Maxwell-stress forces
    (core.maxwell_stress set_gaps: the drawn parts touch, the gap between them carries the stress); None without any
    (or on a type without thin gaps). TypeError when a solver with add_thin_gap keeps its gaps elsewhere (never a
    silent None). Two gaps of different mu_r on one face are refused (model_check; overridden: one gap of the
    thickness-weighted series mu_r, as the two add up in the solve)."""
    if not hasattr(solver, 'add_thin_gap'):
        return None
    items = next((getattr(solver, name) for name in _GAP_LISTS if hasattr(solver, name)), None)
    if items is None:
        raise TypeError(f'{type(solver).__name__} has thin gaps but none of the lists {_GAP_LISTS}: the forces beside '
                        'them cannot be evaluated')
    gaps = [item for item in items if isinstance(item, (ThinGap, ThinGap3D))]
    if not gaps:
        return None
    rows = [np.asarray(gap.faces.faces if isinstance(gap, ThinGap3D) else gap.edges, dtype=np.int64) for gap in gaps]
    constants = np.concatenate([np.full(row.size, MU0 * gap.mu_r) for row, gap in zip(rows, gaps)])
    faces, first, inverse = np.unique(np.concatenate(rows), return_index=True, return_inverse=True)
    if not np.array_equal(constants[first][inverse], constants):
        model_check_of(solver.domain).refuse(
            f"thin gaps {', '.join(repr(gap.name) for gap in gaps)}: two of different relative_permeability share a "
            'face, so the stress on the parts beside it is not defined; use one gap there',
            'the force there is that of one gap with the relative permeability of the two layers in series, although '
            'the pull on a part follows the layer that touches it')
        thickness = np.concatenate([np.full(row.size, gap.thickness) for row, gap in zip(rows, gaps)])
        return faces, np.bincount(inverse, thickness) / np.bincount(inverse, thickness / constants)
    return faces, constants[first]


@dataclass(frozen=True, eq=False)
class ImpedanceBoundary:
    """Leontovich surface of an unmeshed conductor (sigma [S/m], mu_r): mesh edges seen from the solved side; on object
    outlines `excluded` (host bool per element) are the conductor's elements, left out of the solve."""
    name: str
    edges: np.ndarray
    excluded: np.ndarray | None
    sigma: float
    mu_r: float


@dataclass(frozen=True, eq=False)
class SheetSplit:
    """Doubled trace dofs of the interior sheet edges of a window DofMap: the split element dofs (m, n) (one side's
    elements use the copies), n_dofs = n_original + copies, origin = the original dof of each copy (index n_original +
    i), and `dofs` the split DofMap (nodal averaging per side)."""
    element_dofs: np.ndarray
    n_original: int
    origin: np.ndarray
    dofs: object

    @property
    def n_dofs(self) -> int:
        return self.n_original + self.origin.size


# ---- edges of a selection ----
def window_edge_sides(mesh, edges, window) -> tuple:
    """(interior, outer) of mesh edges: both neighbours window elements, or exactly one (the window boundary); edges
    with none are dropped."""
    edges = np.unique(np.asarray(edges, dtype=np.int64))
    pairs = mesh.edge_elements[edges].astype(np.int64)
    inside = (pairs >= 0) & window[np.maximum(pairs, 0)]
    count = inside.sum(axis=1)
    return edges[count == 2], edges[count == 1]


def interface_edges(mesh, window, member) -> np.ndarray:
    """Sorted int64 mesh edges between a window element in `member` and a window element outside it."""
    pairs = mesh.edge_elements.astype(np.int64)
    both = (pairs >= 0).all(axis=1)
    pairs, edge_ids = pairs[both], np.flatnonzero(both)
    in_window = window[pairs].all(axis=1)
    inside = member[pairs]
    return edge_ids[in_window & (inside[:, 0] != inside[:, 1])]


def _one_side_positions(dofs, edges) -> np.ndarray:
    """The map position of the (first) window element of each edge."""
    first, second = edge_positions(dofs, edges, 0), edge_positions(dofs, edges, 1)
    return np.where(first >= 0, first, second)


# ---- trace integrals (edge_trace_mass / edge_trace_rule: fem.interface_layers) ----
def edge_normal_flux_stiffness(dofs, edges, axisymmetric, axis_tolerance) -> np.ndarray:
    """(k, n, n) int b_i b_j ds of b(phi) = d phi / ds (+ t_r phi / r axisymmetric: B_n of the trace), x r
    axisymmetric; an edge lying on the axis raises."""
    values, slopes, weights, points, tangents = edge_trace_rule(dofs, edges, axisymmetric, 0)
    normal_flux = slopes
    if axisymmetric:
        radius = points[..., 0]
        if (radius <= axis_tolerance).any():
            raise ValueError('thin gap: an edge lies on the symmetry axis (r = 0), where it carries no flux')
        normal_flux = slopes + (tangents[..., 0] / radius)[..., None] * values[None, :, :]
    return np.einsum('kqi,kqj,kq->kij', normal_flux, normal_flux, weights)


def _csr(rows, columns, values, n_dofs):
    """Canonical complex / real CSR (n_dofs, n_dofs) of append_blocks lists (duplicates summed, zeros kept)."""
    from scipy.sparse import coo_matrix
    if not values:
        return coo_matrix((n_dofs, n_dofs)).tocsr()
    data = np.concatenate([block.ravel() for block in values])
    return coo_matrix((data, (np.concatenate(rows), np.concatenate(columns))), shape=(n_dofs, n_dofs)).tocsr()


# ---- the dof split along sheet edges ----
def split_sheet_dofs(dofs, sheet_edges, label='thin layer') -> SheetSplit | None:
    """Doubled dofs along interior sheet edges (both neighbours map elements): fem.interface_layers.split_interface on
    the map's elements (a sheet end inside the window keeps its node shared, P2 mid nodes of sheet edges always split;
    sheets crossing or branching at a node raise: the two-port holds two sides only), the copies numbered after the
    map's dofs. None without edges."""
    sheet_edges = np.unique(np.asarray(sheet_edges, dtype=np.int64))
    if not sheet_edges.size:
        return None
    sides = np.stack([edge_positions(dofs, sheet_edges, side) for side in (0, 1)], axis=1)
    if (sides < 0).any():
        raise ValueError(f'{label}: a sheet edge has no window element on one side (sheets on outer faces are '
                         'one-sided terms)')
    split = split_interface(dofs.mesh, dofs.order, sheet_edges, dofs.element_position >= 0, junctions=False,
                            label=label)
    split_map = split_dof_map(dofs, split)   # originals keep their numbers, the copies follow (global ids past them)
    n_original = dofs.n_dofs
    origin = np.searchsorted(dofs.global_ids, split_map.copy_origin[split_map.global_ids[n_original:]
                                                                     - split.n_entities])
    return SheetSplit(split_map.element_dofs, n_original, origin.astype(np.int64), split_map)


def split_blocks(blocks, split) -> tuple:
    """CurlBlocks of the split map (element dofs replaced; quadrature, points and operators shared)."""
    if split is None:
        return tuple(blocks)
    position = split.dofs.element_position
    return tuple(replace(block, element_dofs=split.element_dofs[position[block.elements]]) for block in blocks)


# ---- 2D surface matrices ----
@dataclass(frozen=True, eq=False)
class SurfaceBlocks:
    """Edge blocks of one 2D surface term: local dofs (k, m) on the solve numbering, complex blocks (k, m, m) (their
    sum is the term's matrix) and per edge the two mesh elements that take half of its loss each as heat (k, 2): the
    window elements on both sides of an interior sheet edge, the element beside an outer face twice, the impedance
    conductor's own (excluded) element on an object outline; edges: the mesh edge of each block (k,)."""
    local: np.ndarray
    blocks: np.ndarray
    heated: np.ndarray
    edges: np.ndarray | None = None


def layer_blocks(dofs, split, layer, omega, axisymmetric) -> list:
    """SurfaceBlocks of a ThinLayer on the (split) map: the two-port on interior edges (side traces of the split
    element dofs), the backed one-sided term on outer edges."""
    element_dofs = dofs.element_dofs if split is None else split.element_dofs
    parts = []
    if layer.edges.size:
        own, mutual = layer_admittances(omega, layer.sigma, layer.mu_r, layer.thickness, layer.stiffness)
        mass = edge_trace_mass(dofs, layer.edges, axisymmetric)
        first = edge_local_dofs(dofs, element_dofs, layer.edges, edge_positions(dofs, layer.edges, 0))
        second = edge_local_dofs(dofs, element_dofs, layer.edges, edge_positions(dofs, layer.edges, 1))
        if (first == second).all(axis=1).any():
            raise ValueError(f"thin layer '{layer.name}': an interior edge kept one trace (its dofs were not split)")
        block = np.block([[own * mass, -mutual * mass], [-mutual * mass, own * mass]])
        parts.append(SurfaceBlocks(np.concatenate([first, second], axis=1), block,
                                   dofs.mesh.edge_elements[layer.edges].astype(np.int64), layer.edges))
    if layer.outer_edges.size:
        backed = backed_admittance(omega, layer.sigma, layer.mu_r, layer.thickness, layer.backing,
                                   layer.stiffness)
        positions = _one_side_positions(dofs, layer.outer_edges)
        local = edge_local_dofs(dofs, element_dofs, layer.outer_edges, positions)
        element = dofs.elements[positions].astype(np.int64)
        parts.append(SurfaceBlocks(local, backed * edge_trace_mass(dofs, layer.outer_edges,
                                                                    axisymmetric).astype(np.complex128),
                                   np.stack([element, element], axis=1), layer.outer_edges))
    return parts


def kinetic_blocks(dofs, split, layer, omega, axisymmetric) -> list:
    """SurfaceBlocks with real blocks S int phi_i phi_j through the thickness of a superconducting ThinLayer: a^H K a /
    4 is the kinetic energy of its supercurrent (module header)."""
    sigma = max(layer.sigma, MIN_LOSS_SHARE * layer.stiffness / float(omega))
    parts = layer_blocks(dofs, split, replace(layer, sigma=sigma), omega, axisymmetric)
    return [replace(part, blocks=layer.stiffness / (float(omega) * sigma) * part.blocks.imag) for part in parts]


def gap_matrix(dofs, element_dofs, n_dofs, gap, axisymmetric, axis_tolerance) -> object:
    """CSR (n, n) real d nu_gap int b(phi_i) b(phi_j) ds of a ThinGap on interior edges (one side's dofs: A is
    single-valued across a gap)."""
    stiffness = edge_normal_flux_stiffness(dofs, gap.edges, axisymmetric, axis_tolerance)
    local = edge_local_dofs(dofs, element_dofs, gap.edges, _one_side_positions(dofs, gap.edges))
    rows, columns, values = [], [], []
    append_blocks(rows, columns, values, local, gap.thickness / (MU0 * gap.mu_r) * stiffness)
    return _csr(rows, columns, values, n_dofs)


def impedance_blocks(dofs, element_dofs, boundary, omega, axisymmetric) -> list:
    """SurfaceBlocks of nu_c gamma int phi_i phi_j ds of an ImpedanceBoundary on its edges, from the solved side (the
    window element outside `excluded`); heated: the conductor element across an object outline (its skin), the
    solved element beside an outer face (the conductor lies beyond the window)."""
    edges = boundary.edges
    first, second = edge_positions(dofs, edges, 0), edge_positions(dofs, edges, 1)
    if boundary.excluded is not None:
        excluded_first = (first >= 0) & boundary.excluded[dofs.elements[np.maximum(first, 0)]]
        positions = np.where(excluded_first | (first < 0), second, first)
    else:
        positions = np.where(first >= 0, first, second)
    if (positions < 0).any():
        raise ValueError(f"impedance boundary '{boundary.name}': an edge has no solved window element beside it")
    local = edge_local_dofs(dofs, element_dofs, edges, positions)
    solved = dofs.elements[positions].astype(np.int64)
    heated = solved
    if boundary.excluded is not None:
        pairs = dofs.mesh.edge_elements[edges].astype(np.int64)
        other = np.where(pairs[:, 0] == solved, pairs[:, 1], pairs[:, 0])
        heated = np.where((other >= 0) & boundary.excluded[np.maximum(other, 0)], other, solved)
    return [SurfaceBlocks(local, surface_admittance(omega, boundary.sigma, boundary.mu_r)
                          * edge_trace_mass(dofs, edges, axisymmetric).astype(np.complex128),
                          np.stack([heated, heated], axis=1), edges)]


def blocks_matrix(parts, n_dofs) -> object:
    """CSR (n_dofs, n_dofs) complex: the sum of the SurfaceBlocks."""
    rows, columns, values = [], [], []
    for part in parts:
        append_blocks(rows, columns, values, part.local, part.blocks)
    return _csr(rows, columns, values, n_dofs)


def surface_heat(parts, potential, omega, n_elements) -> np.ndarray:
    """(n_elements,) float64 time-averaged loss [W/m planar, W per radian axisymmetric] of SurfaceBlocks per mesh
    element: per edge (omega / 2) Im(a^H K_e a) (the exact through-thickness loss of its traces, >= 0; the edges sum
    to surface_loss_and_energy's loss), half to each of its two heated elements."""
    power = np.zeros(int(n_elements))
    for part in parts:
        values = potential[part.local]
        loss = 0.5 * float(omega) * np.einsum('ki,kij,kj->k', values.conj(), part.blocks, values).imag
        power += np.bincount(part.heated.ravel(), weights=np.repeat(0.5 * loss, 2), minlength=power.size)
    return power


def extended_constraints(free, fixed, fixed_values, split, n_dofs, inactive=None) -> tuple:
    """(free, fixed, fixed values) on the split numbering: a copy is held where its original is (same value), dofs of
    `inactive` (bool per dof of the split numbering: touched by no solved element) are held at 0."""
    value = np.full(n_dofs, np.nan, dtype=np.result_type(np.asarray(fixed_values).dtype, np.float64))
    value[fixed] = fixed_values
    if split is not None and split.origin.size:
        value[split.n_original:] = value[split.origin]
    if inactive is not None:
        value[inactive & np.isnan(value)] = 0.0
    held = ~np.isnan(value)
    fixed = np.flatnonzero(held)
    return np.flatnonzero(~held), fixed, value[fixed]


def surface_loss_and_energy(matrix, potential, omega) -> tuple:
    """(time-averaged loss (omega / 2) Im(a^H K a), magnetic energy Re(a^H K a) / 4) of a surface term [W/m, J/m;
    per radian axisymmetric]."""
    product = complex(np.vdot(potential, matrix @ potential))
    return 0.5 * float(omega) * product.imag, 0.25 * product.real


# ---- 3D thin magnetic sheet (scalar potential) ----
def _face_value_slopes(order, bary):
    """(q, n, 3) d phi_n / d lambda_i of the face-local P1 / P2 basis (fem.assembly3d face order) at (q, 3)."""
    count = bary.shape[0]
    if order == 1:
        return np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    slopes = np.zeros((count, 6, 3))
    for vertex in range(3):
        slopes[:, vertex, vertex] = 4.0 * bary[:, vertex] - 1.0
    for slot, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        slopes[:, 3 + slot, a] = 4.0 * bary[:, b]
        slopes[:, 3 + slot, b] = 4.0 * bary[:, a]
    return slopes


def sheet_stiffness_3d(dofs, faces, coefficient) -> object:
    """CSR (n_dofs, n_dofs) of int_faces c grad_s phi_i . grad_s phi_j dA (flat faces) on a full-mesh Lagrange P1 / P2
    DofMap3D: the tangential flux of a thin magnetic sheet, c = mu_r d [m] for the scalar potential u = mu0 phi_m."""
    from ...fem.quadrature3d import triangle_face_rule
    faces = np.unique(np.asarray(faces, dtype=np.int64))
    mesh = dofs.mesh
    corners = mesh.points[mesh.faces[faces]]                      # (k, 3, 3)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    squared = np.einsum('kc,kc->k', normal, normal)
    if not (squared > 0.0).all():
        raise ValueError('thin layer: a degenerate sheet face (zero area)')
    opposite = np.stack([corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2], corners[:, 1] - corners[:, 0]],
                        axis=1)
    lambda_gradients = np.cross(normal[:, None, :], opposite) / squared[:, None, None]   # (k, 3 vertices, 3)
    bary, rule_weights = triangle_face_rule(2 * max(dofs.order - 1, 0) if dofs.order > 1 else 1)
    slopes = _face_value_slopes(dofs.order, np.asarray(bary))   # (q, n, 3)
    gradients = np.einsum('qni,kic->kqnc', slopes, lambda_gradients)
    weights = (0.5 * np.sqrt(squared) * float(coefficient))[:, None] * np.asarray(rule_weights)[None, :]
    local = np.einsum('kqnc,kqmc,kq->knm', gradients, gradients, weights)
    rows, columns, values = [], [], []
    append_blocks(rows, columns, values, dofs.face_local_dofs(faces), local)
    return _csr(rows, columns, values, dofs.n_dofs)
