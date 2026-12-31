"""Optomechanical g0 of a 3D solid (solid_mechanics_3d on tetrahedra) against an em_fdfd_3d resonance, on its
tetrahedral Nedelec field or its tensor Yee grid: moving-boundary interface samples, the full-tensor photoelastic volume
kernels, the solid sampled by point location and the g0 table (host numpy)."""
# Conventions (optomechanics.py header for the 2D version, optomechanics_fem.py for em_fdfd_bor). Fields are Cartesian
# peak phasors of one resonance ~ exp(+j omega t); the perturbation integrals are those of the other g0 paths:
#   moving boundary per interface sample, n the unit normal out of side 0, Delta = side 0 - side 1:
#     w eps0 [sum_c Delta eps_c |E_par,c|^2 - Delta(1 / eps_nn) |D_n / eps0|^2],  eps_nn = sum_c n_c^2 eps_c,
#   |E_par|^2 and |D_n / eps0|^2 = |n . (eps E)|^2 each the mean of the two sides' values (exact for isotropic eps;
#   a diagonal eps is taken per component); I_mb = sum q_n x weight;
#   photoelastic I_pe = sum_v K_v . Delta eps_v over volume samples with the real kernels K = w eps0 (|E_x|^2, |E_y|^2,
#   |E_z|^2, 2 Re(E_y* E_z), 2 Re(E_x* E_z), 2 Re(E_x* E_y)) paired with (Delta eps_xx, _yy, _zz, _yz, _xz, _xy) of
#   optomechanics.permittivity_changes (Nye Delta(1/eps)_I = p_IJ S_J, engineering shear; isotropic p11 / p12 / p44,
#   crystal regions their rotated (6, 6) p), eps the staircase / element diagonal eps of the sample;
#   g_om = -(omega / 2) Re(I / U), U = sum eps0 sum_c eps_c |E_c|^2 over the window (PML excluded).
# A resonance with a finite Q also gets the open-cavity form (optomechanics_open.py header: E_a* E_b -> E_a E_b, complex
# kernels, U the unconjugated norm with the PML), which the table then reports.
# Tetrahedra optics (FEMResonancePhysics3D): energy and volume samples on tetrahedron_rule(VOLUME_DEGREE) of the window,
# non-PEC elements (P2 map on curved ones), kept for the elements whose corner box meets the solid's padded box;
# interfaces = interior faces whose two usable elements differ in eps, side 0 = face_elements[:, 0], samples on
# triangle_face_rule(INTERFACE_DEGREE) (P2 faces on curved rows), each side's field from its own element; the side
# points lie SIDE_SHIFT x sqrt(2 area) off the face.
# Yee optics (FDFDPhysics3D, E_c on the +c face of a cell): U = eps0 sum mass |E|^2 x dual volume over the live window
# faces (half on an antisymmetric plane), the solve's energy; diagonal photoelastic kernels = the exact first-order
# change of that mass: a face's Delta eps is the face_shares mean of its two cells' Delta eps (a face touching one PEC
# cell: the other cell's alone, the PEC rule), so each cell collects
# lower_share x its +c face's eps0 |E|^2 W plus upper_share x its -c face's (mirror ghost cells folded onto their inner
# image: the diagonal strain of a mode even about the plane is even); shear kernels at the cell centres with the plain
# centre mean of each component, x the cell volume; volume samples = window cell centres in the solid's padded box.
# Interfaces = faces between two window, non-PEC cells whose staircase cell eps (complex_cell_materials, no subpixel
# smoothing) differ: D_n / eps0 = the solve's face eps x the normal E on the face itself, weight = face area; the
# tangential part sum_c Delta eps_c int |E_c|^2 dA takes the mean over the two cells of each cell's share of its two E_c
# faces' |E_c|^2 x link length along c (the same split as the diagonal kernels, so also the PEC rule: beside a PEC wall
# the cell owns the whole link up to the wall plane at the PEC cell's centre, as U does); the side points are the two
# cell centres (the cells the staircase was painted by). Periodic optics (Bloch) are refused.
# Solid (modal_overlap_data kind 'tetrahedra'): every point is located in the solid's own mesh (it may be another mesh
# of the same drawing). A side counts as solid when its side point lies in a stiff element; q_n = u . n at the sample
# point from the polynomial of that side's element (side 0 when solid, else side 1, else 0; a point just outside the
# element extrapolates its polynomial, on the solid's own map: P2 in the curved elements of a quadratic solid);
# strains at volume samples inside stiff elements (0 elsewhere). On two meshes the facets of one curved surface differ,
# so samples lie between them (mesh_gap.py): a sample of a body of the solid that no stiff element of this body holds
# takes the polynomial at the nearest point of its surface (Yee: at the sample point, as the others), one of a body the
# solid leaves out counts 0 also where the meshes overlap, and what remains is refused or warned of.
# Mirror planes (Symmetry features): the solid's modes are even about each plane, so g_om of the drawn part is that of
# the whole body and m_eff = mirror_factor x Q^T M Q (coupling.mirror_factor, 2 per model mirror plane). Rows as
# optomechanics_fem.coupling_row (Q = 1 at the peak dof; normalisation 'point' refused).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, TENSOR_MESH, TETRAHEDRON_MESH
from ...core.model_check import model_check_of
from ..em.eigenfrequency import resolved_q
from .mesh_gap import GapShares, LightBodies, SolidSurface, cell_media, node_sagittas, share_of
from .optomechanics import (OPTOMECHANICS_TABLE_COLUMNS, OPTOMECHANICS_TABLE_UNITS, displacement_resonances,
                            inverse_permittivity_changes,
                            permittivity_changes, shear_photoelastic_coefficient)
from .optomechanics_fem import SIDE_SHIFT, coupling_row, prescribed_rates
from .optomechanics_open import doubled_product, finish_table, nedelec_energy, open_energy, squared, yee_3d_energy

VOLUME_DEGREE = 5         # tetrahedron rule of the energy / photoelastic samples (|E|^2 of P2 Nedelec: degree 4)
INTERFACE_DEGREE = 6      # triangle_face_rule of the interface samples (its cap)
BOX_PAD = 0.02            # share of the solid's box diagonal the volume-sample box is padded by
_CHUNK_ELEMENTS = 4096    # optical elements per field-evaluation block
_CHUNK_POINTS = 1 << 16   # points per location / Nedelec evaluation block
_CACHE_BYTES = 1 << 28    # Lagrange bases (and physical gradients) of the located solid points kept across modes
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, eq=False)
class Overlap3D:
    """Optical side of g_om for one em_fdfd_3d resonance (module header): omega [rad/s], energy U, interface samples
    (points (k, 3) [m], unit normals (k, 3) out of side 0, side points (2, k, 3) [m] that decide which side is solid,
    complex moving-boundary weights (k,)), volume samples (points (v, 3) [m], diagonal eps (v, 3) complex, real kernels
    (v, 6)), the wavelength [m] at Re omega, Q and the optical mesh kind; open = the same samples in the open-cavity
    form (omega, energy and kernels complex; None: not used, open_reason why when wanted). mesh (None: Yee) with the
    interface faces (f,) and the volume elements (e,) the samples were taken from, the same number on each, in order;
    side_eps (2, k, 3): of the two cells of a Yee sample."""
    omega: float
    energy: complex
    points: np.ndarray
    normals: np.ndarray
    side_points: np.ndarray
    boundary_weights: np.ndarray
    volume_points: np.ndarray
    volume_eps: np.ndarray
    volume_kernels: np.ndarray
    wavelength: float
    q_factor: float
    mesh_kind: str
    open: object = None
    open_reason: str = ''
    mesh: object = None
    interface_faces: np.ndarray = None
    volume_elements: np.ndarray = None
    side_eps: np.ndarray = None

    def __post_init__(self):
        if not complex(self.energy) != 0.0:
            raise ValueError('the optical resonance field vanishes on the window: no perturbation formula')

    def moving_boundary(self, normal_displacements) -> complex:
        """I_mb = sum q_n x boundary weight of q_n (k,) [m] at the interface samples."""
        return complex(np.sum(np.asarray(normal_displacements) * self.boundary_weights))

    def photoelastic(self, changes, rows) -> complex:
        """I_pe of the Voigt-ordered Delta eps (r, 6) at the volume samples `rows` (int (r,); 0 at the others)."""
        return complex(np.sum(self.volume_kernels[rows] * changes))

    def complex_rate(self, integral) -> complex:
        """d omega / d alpha = -(omega / 2) I / U [rad/s/m] of an overlap integral I (I_mb, I_pe or their sum)."""
        return -0.5 * self.omega * complex(integral) / complex(self.energy)

    def rate(self, integral) -> float:
        """g_om = -(omega / 2) Re(I / U) [rad/s/m] of an overlap integral I (I_mb, I_pe or their sum)."""
        return float(self.complex_rate(integral).real)


def _with_open(resonance, energy, open_norm, open_reason, boundaries, kernels, mesh_kind, samples) -> Overlap3D:
    """The closed Overlap3D on `samples` (its remaining fields), with the open-cavity one as `open` when open_norm is
    given; boundaries / kernels = the (closed[, open]) weights and volume kernels."""
    omega = complex(resonance.omega)
    common = {'wavelength': _TWO_PI * C0 / omega.real, 'q_factor': resolved_q(resonance), 'mesh_kind': mesh_kind,
              **samples}
    opened = None if open_norm is None else Overlap3D(omega=omega, energy=open_norm, boundary_weights=boundaries[1],
                                                      volume_kernels=kernels[1], **common)
    return Overlap3D(omega=float(omega.real), energy=energy, boundary_weights=boundaries[0], volume_kernels=kernels[0],
                     open=opened, open_reason=open_reason, **common)


def _kernels(field, weights, conjugate=True) -> np.ndarray:
    """(..., 6) real photoelastic kernels w eps0 (|E_x|^2, |E_y|^2, |E_z|^2, 2 Re(E_y* E_z), 2 Re(E_x* E_z),
    2 Re(E_x* E_y)) of Cartesian fields (..., 3) and weights (...) [m^3]; conjugate False: complex, E_a E_b."""
    e_x, e_y, e_z = field[..., 0], field[..., 1], field[..., 2]
    scale = EPS0 * np.asarray(weights, dtype=np.float64)
    return scale[..., None] * np.stack([squared(e_x, conjugate), squared(e_y, conjugate), squared(e_z, conjugate),
                                        doubled_product(e_y, e_z, conjugate), doubled_product(e_x, e_z, conjugate),
                                        doubled_product(e_x, e_y, conjugate)], axis=-1)


def interface_bracket(normals, field_side0, field_side1, eps_side0, eps_side1, conjugate=True) -> np.ndarray:
    """Complex (...) sum_c Delta eps_c |E_par,c|^2 - Delta(1 / eps_nn) |D_n / eps0|^2 (module header) of unit normals
    (..., 3) out of side 0, each side's Cartesian field (..., 3) [V/m] and diagonal relative eps (..., 3); conjugate
    False: the open-cavity products E_par,c^2 and D_n^2."""
    normals = np.asarray(normals, dtype=np.float64)

    def parts(field, eps):
        field = np.asarray(field, dtype=np.complex128)
        normal = np.sum(normals * field, axis=-1)
        tangential = field - normal[..., None] * normals
        return squared(tangential, conjugate), squared(np.sum(normals * eps * field, axis=-1), conjugate)

    eps_side0 = np.asarray(eps_side0, dtype=np.complex128)
    eps_side1 = np.asarray(eps_side1, dtype=np.complex128)
    parallel_0, displacement_0 = parts(field_side0, eps_side0)
    parallel_1, displacement_1 = parts(field_side1, eps_side1)
    parallel = 0.5 * (parallel_0 + parallel_1)
    displacement = 0.5 * (displacement_0 + displacement_1)
    shares = normals ** 2
    normal_eps0, normal_eps1 = np.sum(shares * eps_side0, axis=-1), np.sum(shares * eps_side1, axis=-1)
    return (np.sum((eps_side0 - eps_side1) * parallel, axis=-1)
            - (1.0 / normal_eps0 - 1.0 / normal_eps1) * displacement)


def _padded_box(bounds) -> tuple:
    """(lower (3,), upper (3,)) of the solid's box padded by BOX_PAD x its diagonal."""
    lower, upper = (np.asarray(values, dtype=np.float64) for values in bounds)
    pad = BOX_PAD * float(np.linalg.norm(upper - lower))
    return lower - pad, upper + pad


def _resonance(optical, number):
    """Resonance `number` (1-based) of the optical physics' last eigen-solve; ValueError when missing."""
    solve = optical.eigen_solve
    if solve is None:
        raise ValueError(f"optical physics '{optical.name}' has no eigenfrequency solve")
    if not 1 <= number <= len(solve.resonances):
        raise ValueError(f"optical resonance {number} of '{optical.name}' does not exist: the eigen-solve found "
                         f'{len(solve.resonances)} (raise n_optical_resonances)')
    return solve.resonances[number - 1]


# ---- tetrahedra optics (FEMResonancePhysics3D) ----
def _element_samples(mesh, elements, rule) -> tuple:
    """(points (m, q, 3) [m], weights (m, q) [m^3]) of a tetrahedron rule on mesh elements (P2 map on curved ones)."""
    from ...fem.elements3d import tetrahedron_geometry
    geometry = tetrahedron_geometry(mesh, elements)
    points = geometry.points(rule.points)
    weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
    if mesh.curved:
        curved = np.flatnonzero(mesh.curved_elements()[elements])
        if curved.size:
            from ...fem.curved3d import p2_geometry
            curved_points, _, determinant, _ = p2_geometry(mesh, elements[curved], rule.points)
            points[curved] = curved_points
            weights[curved] = np.abs(determinant) * rule.weights[None, :]
    return points, weights


def _nedelec_at_points(dofs, coefficients, elements, points) -> np.ndarray:
    """Complex (p, 3) Nedelec field of the elements (p,) at physical points (p, 3) [m] (their faces or interiors;
    affine coordinates turned into P2 ones on curved elements by evaluate_nedelec_3d), in blocks."""
    from ...fem.elements3d import reference_coordinates, tetrahedron_geometry
    from ...fem.sampling3d import evaluate_nedelec_3d
    values = np.empty((len(elements), 3), dtype=np.complex128)
    for start in range(0, len(elements), _CHUNK_POINTS):
        block = slice(start, start + _CHUNK_POINTS)
        reference = reference_coordinates(tetrahedron_geometry(dofs.mesh, elements[block]), points[block])
        values[block] = evaluate_nedelec_3d(dofs, coefficients, elements[block], reference)[0]
    return values


def nedelec_overlap(optical, number, bounds, optical_normalisation='automatic') -> Overlap3D:
    """Overlap3D of resonance `number` of a solved em_fdfd_3d physics on tetrahedra (FEMResonancePhysics3D: `fem`),
    volume samples kept inside the solid's box bounds ((3,), (3,)) [m] padded by BOX_PAD; optical_normalisation
    (optomechanics_open.OPTICAL_NORMALISATIONS): whether it carries the open-cavity form."""
    from ...fem.nedelec_faces3d import face_set
    from ...fem.quadrature3d import tetrahedron_rule
    from ...fem.sampling3d import nedelec_at_reference
    fem = optical.fem
    resonance = _resonance(optical, number)
    if fem.bloch is not None:
        raise ValueError(f"optical physics '{optical.name}': the optomechanical overlap of a Bloch resonance "
                         '(periodic faces) is not modelled')
    system, dofs, mesh = fem.system, fem.dofs, fem.mesh
    if system.prolongation is not None:
        coefficients = np.asarray(system.prolongation @ resonance.field, dtype=np.complex128)
    else:
        coefficients = np.zeros(dofs.n_dofs, dtype=np.complex128)
        coefficients[system.free] = resonance.field
    if fem.element_tensors(fem.omega) is not None:
        model_check_of(fem).refuse(
            f"optical physics '{optical.name}': the optomechanical overlap knows a diagonal permittivity only, but a "
            'material has off-diagonal entries or a gyration',
            'the overlap integrals and the energy use the diagonal alone, so the coupling is off by about the ratio '
            'of the off-diagonal entries to the diagonal', key='optomechanics tensor permittivity')
    element_eps, _, pec = fem.element_materials(fem.omega)
    element_eps = np.asarray(element_eps, dtype=np.complex128)
    usable = np.asarray(mesh.window_elements(), dtype=bool) & ~np.asarray(pec, dtype=bool)
    elements = np.flatnonzero(usable)
    if not elements.size:
        raise ValueError(f"optical physics '{optical.name}': no window element outside PEC")
    open_norm, open_reason = open_energy(optical_normalisation, resolved_q(resonance),
                                         lambda: nedelec_energy(optical, number))
    forms = (True,) if open_norm is None else (True, False)   # conjugate: closed form, then the open one

    rule = tetrahedron_rule(VOLUME_DEGREE)
    lower, upper = _padded_box(bounds)
    corners = mesh.points[mesh.tets[elements]]
    near = np.flatnonzero((corners.max(axis=1) >= lower).all(axis=1) & (corners.min(axis=1) <= upper).all(axis=1))
    near_mask = np.zeros(len(elements), dtype=bool)
    near_mask[near] = True
    energy = 0.0j
    parts = {'points': [], 'eps': []}
    kernels = [[] for _ in forms]
    for start in range(0, len(elements), _CHUNK_ELEMENTS):
        chunk = elements[start:start + _CHUNK_ELEMENTS]
        points, weights = _element_samples(mesh, chunk, rule)
        count = len(rule.weights)
        repeated = np.repeat(chunk, count)
        reference = np.broadcast_to(rule.points, (len(chunk), count, 3)).reshape(-1, 3)
        field = nedelec_at_reference(dofs, coefficients, repeated, reference)[0].reshape(len(chunk), count, 3)
        eps = element_eps[chunk][:, None, :]
        energy += complex(np.sum(EPS0 * weights * np.sum(eps * np.abs(field) ** 2, axis=-1)))
        keep = near_mask[start:start + len(chunk)]
        if keep.any():
            parts['points'].append(points[keep].reshape(-1, 3))
            parts['eps'].append(np.broadcast_to(eps[keep], (int(keep.sum()), count, 3)).reshape(-1, 3))
            for blocks, form in zip(kernels, forms):
                blocks.append(_kernels(field[keep], weights[keep], form).reshape(-1, 6))
    volume = {name: (np.concatenate(values) if values else np.zeros((0, 3))) for name, values in parts.items()}
    kernels = [np.concatenate(blocks) if blocks else np.zeros((0, 6)) for blocks in kernels]
    volume['eps'] = volume['eps'].astype(np.complex128)

    pairs = mesh.face_elements.astype(np.int64)
    interior = np.flatnonzero(pairs[:, 1] >= 0)
    pairs = pairs[interior]
    first, second = element_eps[pairs[:, 0]], element_eps[pairs[:, 1]]
    differ = (np.abs(first - second) > 1e-12 * np.maximum(np.abs(first), np.abs(second))).any(axis=1)
    keep = differ & usable[pairs[:, 0]] & usable[pairs[:, 1]]
    interface_faces = interior[keep]
    if keep.any():
        faces = face_set(mesh, interface_faces, pairs[keep, 0])
        points, weights = faces.rule_points(INTERFACE_DEGREE)                       # (k, q, 3), (k, q)
        normals = faces.point_normals(INTERFACE_DEGREE)
        count = points.shape[1]
        flat_points, flat_normals = points.reshape(-1, 3), normals.reshape(-1, 3)
        sides = [np.repeat(pairs[keep, side], count) for side in (0, 1)]
        fields = [_nedelec_at_points(dofs, coefficients, side, flat_points) for side in sides]
        boundaries = [EPS0 * weights.reshape(-1) * interface_bracket(
            flat_normals, *fields, element_eps[sides[0]], element_eps[sides[1]], form) for form in forms]
        shift = np.repeat(SIDE_SHIFT * np.sqrt(2.0 * faces.areas), count)[:, None] * flat_normals
        side_points = np.stack([flat_points - shift, flat_points + shift])
    else:
        flat_points = flat_normals = np.zeros((0, 3))
        side_points = np.zeros((2, 0, 3))
        boundaries = [np.zeros(0, dtype=np.complex128) for _ in forms]
    return _with_open(resonance, energy, open_norm, open_reason, boundaries, kernels, TETRAHEDRON_MESH,
                      {'points': flat_points, 'normals': flat_normals, 'side_points': side_points,
                       'volume_points': volume['points'], 'volume_eps': volume['eps'], 'mesh': mesh,
                       'interface_faces': interface_faces, 'volume_elements': elements[near]})


# ---- Yee optics (FDFDPhysics3D) ----
def _shifted_down(values, axis):
    """values[k - 1] along axis (0 at k = 0): what each cell receives from its -axis neighbour."""
    result = np.zeros_like(values)
    target = [slice(None)] * values.ndim
    source = [slice(None)] * values.ndim
    target[axis], source[axis] = slice(1, None), slice(None, -1)
    result[tuple(target)] = values[tuple(source)]
    return result


def _centre_mean(faces, axis):
    """Per cell the plain mean of its +axis face value and its -axis one (cell 0: its own +face twice)."""
    from ..em.yee_grid import lower_face_partner
    return 0.5 * (faces + lower_face_partner(faces, axis, False))


def _yee_line_kernels(squares, volume_weights, links, pec, widths, mirrors) -> tuple:
    """(diagonal (3, nx, ny, nz), line_squares alike) of the face squares |E|^2 (or E^2, open form): the photoelastic
    kernels per cell (eps0 x volume_weights x squares split onto the two cells of a face, ghost cells folded onto their
    inner image: mirrors [(axis, ghost, inner)]) and per cell int |E_c|^2 dl along c [V^2/m] over its share of the
    links of its two E_c faces."""
    from ..em.yee_grid import face_partner, face_shares
    from ..em3d.boundaries3d import along
    diagonal = np.empty(squares.shape, dtype=squares.dtype)
    line_squares = np.empty(squares.shape, dtype=squares.dtype)
    for axis in range(3):
        lower_share, upper_share = face_shares(widths[axis], False, np.float64)
        share_shape = [1, 1, 1]
        share_shape[axis] = -1
        pec_upper = face_partner(pec, axis, False)
        # the PEC rule (kernels3d.pec_face_values): a face touching one PEC cell takes the other cell's eps alone
        lower_weight = np.where(pec, 0.0, np.where(pec_upper, 1.0, lower_share.reshape(share_shape)))
        upper_weight = np.where(pec_upper, 0.0, np.where(pec, 1.0, upper_share.reshape(share_shape)))
        face_energy = EPS0 * volume_weights[axis] * squares[axis]
        diagonal[axis] = lower_weight * face_energy + _shifted_down(upper_weight * face_energy, axis)
        face_squares = links[axis].reshape(share_shape) * squares[axis]
        line_squares[axis] = lower_weight * face_squares + _shifted_down(upper_weight * face_squares, axis)
    for axis, ghost, inner in mirrors:
        target = (slice(None),) + along(axis, inner)
        source = (slice(None),) + along(axis, ghost)
        diagonal[target] += diagonal[source]
        diagonal[source] = 0.0
    return diagonal, line_squares


def yee_overlap(optical, number, bounds, optical_normalisation='automatic') -> Overlap3D:
    """Overlap3D of resonance `number` of a solved em_fdfd_3d physics on a tensor grid (FDFDPhysics3D), volume samples
    at the window cell centres inside the solid's box bounds ((3,), (3,)) [m] padded by BOX_PAD; optical_normalisation
    (optomechanics_open.OPTICAL_NORMALISATIONS): whether it carries the open-cavity form."""
    from ..em.yee_grid import face_partner
    from ..em3d.boundaries3d import mirror_planes
    from ..em3d.operators3d import face_dual_volumes
    resonance = _resonance(optical, number)
    if any(optical.periodic):
        raise ValueError(f"optical physics '{optical.name}': the optomechanical overlap of a periodic (Bloch) grid is "
                         'not modelled')
    system = optical.system
    live = system.live
    shape = tuple(optical.shape)
    n_cells = math.prod(shape)
    widths = optical.widths
    window = optical.domain.physical_window()
    edges = optical.domain.cell_edges()
    centres = optical.domain.cell_centers()
    cell_eps, pec = optical.cell_permittivities()
    field = np.asarray(live.prolongation @ resonance.field, dtype=np.complex128).reshape((3,) + shape)
    mass = np.zeros(3 * n_cells, dtype=np.complex128)
    mass[live.full_index] = system.mass
    mass = mass.reshape((3,) + shape)
    dual = face_dual_volumes(widths, optical.periodic)
    weights = np.zeros(3 * n_cells)
    weights[live.full_index] = (dual[live.full_index] * np.where(live.plane_faces, 0.5, 1.0)
                                * np.asarray(system.in_window, dtype=np.float64))
    weights = weights.reshape((3,) + shape)
    energy = complex(np.sum(EPS0 * weights * np.abs(field) ** 2 * mass))   # eps0 W eps |E|^2 per live window face
    open_norm, open_reason = open_energy(optical_normalisation, resolved_q(resonance),
                                         lambda: yee_3d_energy(optical, number))
    forms = (True,) if open_norm is None else (True, False)   # conjugate: closed form, then the open one
    links = [0.5 * (axis_widths + face_partner(axis_widths, 0, False)) for axis_widths in widths]   # centre to centre
    mirrors = [(axis, ghost, inner)
               for axis, _, ghost, inner, _ in mirror_planes(optical.boundary_config, window)]
    lines = [_yee_line_kernels(squared(field, form), weights, links, pec, widths, mirrors) for form in forms]

    lower, upper = _padded_box(bounds)
    selected = []
    for axis in range(3):
        cells = np.arange(shape[axis])[window[axis]]
        position = centres[axis][cells]
        selected.append(cells[(position >= lower[axis]) & (position <= upper[axis])])
    grid = np.ix_(*selected)
    volume_points = np.stack(np.broadcast_arrays(*(centres[axis][selected[axis]].reshape(
        [-1 if other == axis else 1 for other in range(3)]) for axis in range(3))), axis=-1).reshape(-1, 3)
    centre_field = np.stack([_centre_mean(field[axis], axis)[grid] for axis in range(3)], axis=-1)
    volumes = (widths[0][selected[0]][:, None, None] * widths[1][selected[1]][None, :, None]
               * widths[2][selected[2]][None, None, :])
    volume_kernels = [np.concatenate([np.stack([diagonal[axis][grid] for axis in range(3)], axis=-1),
                                      _kernels(centre_field, volumes, form)[..., 3:]], axis=-1).reshape(-1, 6)
                      for form, (diagonal, _) in zip(forms, lines)]
    volume_eps = np.stack([cell_eps[axis][grid] for axis in range(3)], axis=-1).reshape(-1, 3)

    # interfaces between two window, non-PEC cells of different staircase eps
    parts = {name: [] for name in ('points', 'normals', 'sides', 'eps')}
    boundaries = [[] for _ in forms]
    for axis in range(3):
        start, stop = window[axis].start, window[axis].stop
        if stop - start < 2:
            continue
        low = list(window)
        high = list(window)
        low[axis], high[axis] = slice(start, stop - 1), slice(start + 1, stop)
        low, high = tuple(low), tuple(high)
        eps_low, eps_high = cell_eps[(slice(None),) + low], cell_eps[(slice(None),) + high]
        differ = (np.abs(eps_low - eps_high) > 1e-12 * np.maximum(np.abs(eps_low), np.abs(eps_high))).any(axis=0)
        keep = differ & ~pec[low] & ~pec[high]
        if not keep.any():
            continue
        local = np.nonzero(keep)
        cell_a = tuple(index + window[other].start for other, index in enumerate(local))
        cell_b = tuple(index + (1 if other == axis else 0) for other, index in enumerate(cell_a))
        others = [other for other in range(3) if other != axis]
        normal = np.zeros(3)
        normal[axis] = 1.0
        eps_a = np.stack([cell_eps[component][cell_a] for component in range(3)], axis=-1)
        eps_b = np.stack([cell_eps[component][cell_b] for component in range(3)], axis=-1)
        across = [widths[other][cell_a[other]] for other in others]
        for blocks, form, (_, line_squares) in zip(boundaries, forms, lines):
            displacement = squared(mass[axis][cell_a] * field[axis][cell_a], form)   # |D_n / eps0|^2 on the face itself
            parallel = sum((eps_a[:, other] - eps_b[:, other]) * breadth
                           * 0.5 * (line_squares[other][cell_a] + line_squares[other][cell_b])
                           for other, breadth in zip(others, reversed(across)))   # int dA [V^2]
            normal_part = (1.0 / eps_a[:, axis] - 1.0 / eps_b[:, axis]) * displacement * across[0] * across[1]
            blocks.append(EPS0 * (parallel - normal_part))
        point = np.stack([edges[other][cell_a[other] + 1] if other == axis else centres[other][cell_a[other]]
                          for other in range(3)], axis=-1)
        side_a = np.stack([centres[other][cell_a[other]] for other in range(3)], axis=-1)
        side_b = np.stack([centres[other][cell_b[other]] for other in range(3)], axis=-1)
        parts['points'].append(point)
        parts['normals'].append(np.broadcast_to(normal, point.shape))
        parts['sides'].append(np.stack([side_a, side_b]))
        parts['eps'].append(np.stack([eps_a, eps_b]))
    if parts['points']:
        points, normals = np.concatenate(parts['points']), np.concatenate(parts['normals'])
        side_points, side_eps = (np.concatenate(parts[name], axis=1) for name in ('sides', 'eps'))
        boundaries = [np.concatenate(blocks).astype(np.complex128) for blocks in boundaries]
    else:
        points = normals = np.zeros((0, 3))
        side_points = np.zeros((2, 0, 3))
        side_eps = np.zeros((2, 0, 3), dtype=np.complex128)
        boundaries = [np.zeros(0, dtype=np.complex128) for _ in forms]
    return _with_open(resonance, energy, open_norm, open_reason, boundaries, volume_kernels, TENSOR_MESH,
                      {'points': points, 'normals': normals, 'side_points': side_points, 'side_eps': side_eps,
                       'volume_points': volume_points, 'volume_eps': volume_eps})


def optical_overlap(optical, number, bounds, optical_normalisation='automatic') -> Overlap3D:
    """Overlap3D of an em_fdfd_3d physics on either mesh (FEMResonancePhysics3D: `fem`; FDFDPhysics3D: tensor)."""
    if getattr(optical, 'fem', None) is not None:
        return nedelec_overlap(optical, number, bounds, optical_normalisation)
    return yee_overlap(optical, number, bounds, optical_normalisation)


# ---- the solid side ----
class _LocatedLagrange:
    """Vector Lagrange fields (n_dofs, 3) of the solid at located points (elements (p,) >= 0, reference coordinates
    (p, 3)): per block the basis (and the physical gradients), kept up to _CACHE_BYTES across modes. The coordinates
    are affine ones (PointLocator3D); the last `mapped` rows are under the element's own map (mesh_gap)."""

    def __init__(self, dofs, elements, reference, gradient, mapped=0):
        self.dofs = dofs
        self.elements = np.asarray(elements, dtype=np.int64)
        self.reference = np.asarray(reference, dtype=np.float64)
        if dofs.isoparametric:
            from ...fem.curved3d import p2_located
            affine = len(self.elements) - mapped
            reference = p2_located(dofs.mesh, self.elements[:affine], self.reference[:affine])
            self.reference = np.concatenate([reference, self.reference[affine:]]) if mapped else reference
        self.gradient = bool(gradient)
        self.blocks = [(start, min(start + _CHUNK_POINTS, len(self.elements)))
                       for start in range(0, len(self.elements), _CHUNK_POINTS)]
        n_basis = int(dofs.element_dofs.shape[1])
        per_point = 8 * n_basis * (5 if self.gradient else 2)   # basis, local dofs (+ 3 gradients)
        budget = _CACHE_BYTES
        self._cache = {}
        for start, stop in self.blocks:
            cost = per_point * (stop - start)
            if cost > budget:
                break
            self._cache[start] = self._basis(start, stop)
            budget -= cost

    def _basis(self, start, stop):
        from ...fem.elements3d import lagrange_basis_3d
        from ...fem.sampling3d import lagrange_inverses_3d
        elements = self.elements[start:stop]
        basis, reference_gradients = lagrange_basis_3d(self.dofs.order, self.reference[start:stop], self.gradient)
        physical = None
        if self.gradient:
            inverse = lagrange_inverses_3d(self.dofs, elements, self.reference[start:stop])
            physical = np.einsum('pji,pnj->pni', inverse, reference_gradients)
        return np.array(basis), physical, self.dofs.element_dofs[elements]

    def values(self, mode) -> np.ndarray:
        """(p, 3) displacement [m] of a mode (n_dofs, 3)."""
        result = np.empty((len(self.elements), 3))
        for start, stop in self.blocks:
            basis, _, local = self._cache.get(start) or self._basis(start, stop)
            result[start:stop] = np.einsum('pn,pnc->pc', basis, mode[local])
        return result

    def gradients(self, mode) -> np.ndarray:
        """(p, 3, 3) [c, d] = d u_c / d x_d of a mode (n_dofs, 3)."""
        result = np.empty((len(self.elements), 3, 3))
        for start, stop in self.blocks:
            _, physical, local = self._cache.get(start) or self._basis(start, stop)
            result[start:stop] = np.einsum('pnc,pnd->pcd', mode[local], physical)
        return result


class _SolidSampler3D:
    """A tetrahedra solid (modal_overlap_data kind 'tetrahedra') located at the Overlap3D samples (module header):
    per side the rows whose side point lies in a stiff element with the polynomial of that element at the sample
    point, the volume samples inside stiff elements with their photoelastic tensors, and with light on another mesh
    the samples in the gap (`near` rows) and those that found no solid (`lost` rows)."""

    def __init__(self, data, overlap, crystal_regions=()):
        from ...fem.sampling3d import PointLocator3D
        self.dofs = dofs = data['dofs']
        self.mesh = mesh = dofs.mesh
        self.solid = solid = np.asarray(data['solid'], dtype=bool)
        if not solid.any():
            raise ValueError('the 3D solid has no element with stiffness')
        self._finder = PointLocator3D(mesh)
        self.overlap = overlap
        self.normals = overlap.normals
        self.n_interface = len(overlap.points)
        nothing = np.zeros(0, dtype=np.int64)
        self.near, self.lost, self.members = (nothing, None), nothing, None
        self.volume_lost, self.volume_members, self.volume_near = nothing, None, nothing
        self.widest, self._stiff_sides = 0.0, None
        found = [self._located(overlap.side_points[side]) for side in (0, 1)]
        inside = np.stack([held for _, _, held in found])
        elements, reference, held = self._located(overlap.volume_points)
        two_meshes = overlap.mesh is not mesh
        self._surface = self._bodies = self._light_sagittas = None
        if two_meshes:
            if overlap.mesh is None:
                self._match_cells(inside, held)
            else:
                self._bodies = LightBodies(overlap.mesh, mesh, solid, lambda points: self._located(points)[2])
                inside = self._match_faces(inside)
        self.inside = inside
        self.sides = []
        for (side_elements, _, _), side_inside in zip(found, inside):
            rows = np.flatnonzero(side_inside)
            self.sides.append((rows, _LocatedLagrange(dofs, side_elements[rows], self._at_samples(
                side_elements[rows], rows), gradient=False)))
        volume_rows, elements, reference = ((np.flatnonzero(held), elements, reference) if not two_meshes else
                                            self._match_volume(elements, reference, held))
        self.volume_rows = volume_rows
        rows_elements = elements[volume_rows]
        self.volume = _LocatedLagrange(dofs, rows_elements, reference[volume_rows], gradient=True,
                                       mapped=len(self.volume_near))
        self.p11 = np.asarray(data['p11'], dtype=np.float64)[rows_elements]
        self.p12 = np.asarray(data['p12'], dtype=np.float64)[rows_elements]
        p44 = None if data['p44'] is None else np.asarray(data['p44'], dtype=np.float64)[rows_elements]
        self.p44 = shear_photoelastic_coefficient(self.p11, self.p12, p44)
        self.crystal_regions = tuple((np.asarray(mask, dtype=bool)[rows_elements], tensor)
                                     for mask, tensor in crystal_regions)
        self.volume_eps = overlap.volume_eps[self.volume_rows]
        self._cells = overlap.side_points if two_meshes and overlap.mesh is None else None
        self.overlap = None                      # its arrays are not kept with the located solid

    def _located(self, points) -> tuple:
        """(elements (p,), -1 none, affine reference coordinates (p, 3), bool: in a stiff element) of points (p, 3)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        elements = np.full(len(points), -1, dtype=np.int64)
        reference = np.zeros((len(points), 3))
        for start in range(0, len(points), _CHUNK_POINTS):
            found, local = self._finder.locate(points[start:start + _CHUNK_POINTS])
            elements[start:start + _CHUNK_POINTS] = found
            reference[start:start + _CHUNK_POINTS] = np.nan_to_num(local)
        return elements, reference, (elements >= 0) & self.solid[np.maximum(elements, 0)]

    def _at_samples(self, elements, rows) -> np.ndarray:
        """Affine coordinates (r, 3) of the interface sample points `rows` in the elements (r,), also outside them."""
        from ...fem.elements3d import reference_coordinates, tetrahedron_geometry
        if not rows.size:
            return np.zeros((0, 3))
        return reference_coordinates(tetrahedron_geometry(self.mesh, elements), self.overlap.points[rows])

    # ---- light on another mesh (mesh_gap header) ----
    def _nearest(self, points, sagittas=None, sizes=None, labels=None):
        if self._surface is None:
            self._surface = SolidSurface(self.mesh, self.solid, self.dofs.isoparametric)
        nothing = np.zeros(len(points))
        return self._surface.nearest(points, nothing if sagittas is None else sagittas,
                                     nothing if sizes is None else sizes, labels)

    def _light_reach(self, nodes) -> tuple:
        """(sagittas, sizes) (m,) [m] of facets or elements of the optical mesh with the nodes (m, 3 or 4)."""
        light = self.overlap.mesh
        if self._light_sagittas is None:
            pairs = light.face_elements
            borders = (pairs[:, 1] >= 0) & (light.region[pairs[:, 0]] != light.region[pairs[:, 1]])
            borders[self.overlap.interface_faces] = True
            self._light_sagittas = node_sagittas(light.points, light.faces[borders])
        corners = light.points[nodes]
        return self._light_sagittas[nodes].max(axis=1), np.ptp(corners, axis=1).max(axis=1)

    def _note_gap(self, found, close) -> None:
        self.widest = max(self.widest, float(found.distance[close].max(initial=0.0)))

    def _match_faces(self, inside) -> np.ndarray:
        """Interface samples of tetrahedra optics: the sides (2, k) that take part, with `near`, `lost`, `members`."""
        overlap = self.overlap
        faces = overlap.interface_faces
        if not len(faces):
            self.members, self._stiff_sides = np.zeros(0, dtype=bool), inside
            return inside
        stiff, labels = self._bodies.of(overlap.mesh.face_elements[faces].T.reshape(-1).astype(np.int64))
        stiff, labels = stiff.reshape(2, -1), labels.reshape(2, -1)
        count = self.n_interface // len(faces)
        self.members = np.repeat(stiff.any(axis=0), count)
        self._stiff_sides = np.repeat(stiff, count, axis=1)
        beside = np.flatnonzero(self.members & ~inside.any(axis=0))
        if beside.size:
            own, back = np.unique(beside // count, return_inverse=True)
            sagittas, sizes = self._light_reach(overlap.mesh.faces[faces[own]])
            label = np.where(stiff[0], labels[0], labels[1])[own]
            found = self._nearest(overlap.points[beside], sagittas[back], sizes[back], label[back])
            close = found.close
            self._note_gap(found, close)
            self.near = (beside[close], _LocatedLagrange(self.dofs, found.elements[close], found.reference[close],
                                                         gradient=False, mapped=int(close.sum())))
            self.lost = beside[~close]
        return inside & self.members

    def _match_cells(self, inside, held) -> None:
        """Interface samples of a Yee grid (the side points are cell centres): `near`, `lost`, `members`; held: the
        volume samples in stiff elements."""
        self._stiff_sides = np.array(inside)
        possible, own_medium = cell_media(self.overlap.volume_eps, held, self.overlap.side_eps)
        beside = np.flatnonzero(~inside.any(axis=0) & possible.any(axis=0))
        possible, own_medium = possible[:, beside], own_medium[:, beside]
        found = [self._nearest(self.overlap.side_points[side][beside]) for side in (0, 1)]
        second = np.where(possible[1], found[1].distance, np.inf) < np.where(possible[0], found[0].distance, np.inf)
        close = np.where(second, found[1].close & possible[1], found[0].close & possible[0])
        for side, own in enumerate((close & ~second, close & second)):
            self._stiff_sides[side, beside[own]] = True
            self._note_gap(found[side], own)
        rows = beside[close]
        elements = np.where(second, found[1].elements, found[0].elements)[close]
        self.near = (rows, _LocatedLagrange(self.dofs, elements, self._at_samples(elements, rows), gradient=False))
        self.lost = beside[~close & np.where(second, found[1].unsure & own_medium[1], found[0].unsure & own_medium[0])]
        self.members = self._stiff_sides.any(axis=0)
        self.members[self.lost] = True

    def _match_volume(self, elements, reference, held) -> tuple:
        """(rows, elements, coordinates) of the volume samples in the solid, those in the gap last (`volume_near`)."""
        overlap = self.overlap
        count = len(elements)
        if overlap.mesh is None or not count:
            possible, own_medium = cell_media(overlap.volume_eps, held, overlap.volume_eps)
            beside = np.flatnonzero(~held & possible)
            found = self._nearest(overlap.volume_points[beside])
            keep, missing = held, found.unsure & own_medium[beside]
        else:
            each = count // len(overlap.volume_elements)
            stiff, labels = (np.repeat(values, each) for values in self._bodies.of(overlap.volume_elements))
            same = held & ((labels < -1) | (self.mesh.region[np.maximum(elements, 0)] == labels))
            beside = np.flatnonzero(stiff & ~same)
            own, back = np.unique(beside // each, return_inverse=True)
            sagittas, sizes = self._light_reach(overlap.mesh.tets[overlap.volume_elements[own]])
            found = self._nearest(overlap.volume_points[beside], sagittas[back], sizes[back], labels[beside])
            keep, missing = stiff & held, ~found.close & ~held[beside]   # another material of the solid: as located
        close = found.close
        self._note_gap(found, close)
        self.volume_near, self.volume_lost = beside[close], beside[missing]
        keep = np.array(keep)
        keep[self.volume_near] = False
        elements, reference = np.array(elements), np.array(reference)
        elements[self.volume_near], reference[self.volume_near] = found.elements[close], found.reference[close]
        rows = np.concatenate([np.flatnonzero(keep), self.volume_near])
        self.volume_members = np.zeros(count, dtype=bool)
        self.volume_members[rows] = True
        self.volume_members[self.volume_lost] = True
        return rows, elements, reference

    def gap_shares(self, overlap, surface=True, volume=True) -> GapShares:
        """GapShares of the light of a resonance on these samples: its surface and its volume part, where used."""
        found = {'widest': self.widest}
        if surface and self.members is not None:
            weights = np.abs(overlap.boundary_weights)
            found.update(surface_found=share_of(weights, self.near[0], self.members),
                         surface_lost=share_of(weights, self.lost, self.members))
        if volume and self.volume_members is not None:
            weights = np.sum(np.abs(overlap.volume_eps) ** 2 * np.abs(overlap.volume_kernels[:, :3]), axis=1)
            found.update(volume_found=share_of(weights, self.volume_near, self.volume_members),
                         volume_lost=share_of(weights, self.volume_lost, self.volume_members))
        return GapShares(**found)

    def solid_fractions(self) -> tuple:
        """(side 0, side 1) 1 / 0 per interface sample: that side lies in the solid (one mesh: its point lies in a
        stiff element; two meshes: also in the gap, and not where only the meshes overlap)."""
        sides = self.inside
        if self._stiff_sides is not None:
            sides = np.array(self._stiff_sides)
            sides[:, self.lost] = False
            both = np.flatnonzero(sides.all(axis=0))
            if self._cells is not None and both.size:   # a cell centre outside, but in a facet that cuts its hole
                found = [self._nearest(self._cells[side][both]) for side in (0, 1)]
                second = found[1].distance < found[0].distance
                for side, own in enumerate((found[0].close & ~second, found[1].close & second)):
                    sides[side, both[own]] = False
        return tuple(side.astype(np.float64) for side in sides)

    def nearest_dof(self, point) -> int:
        raise ValueError("normalisation 'point' is not available for a solid_mechanics_3d solid: use 'max'")

    def normal_displacements(self, mode) -> np.ndarray:
        """q_n (k,) [m] of a scaled mode (n_dofs, 3): side 0 where solid, else side 1, else the nearest point of the
        solid across the gap between two meshes, else 0."""
        result = np.zeros(self.n_interface)
        rows, values = self.near
        if rows.size:
            result[rows] = np.einsum('kc,kc->k', values.values(mode), self.normals[rows])
        for rows, values in reversed(self.sides):   # side 0 written last: it wins
            if rows.size:
                result[rows] = np.einsum('kc,kc->k', values.values(mode), self.normals[rows])
        return result

    def photoelastic(self, mode, overlaps) -> list:
        """I_pe per overlap (forms of one resonance, the same samples) of a scaled mode: Cartesian strains, Nye
        Delta(1/eps) and Delta eps at the volume samples in the solid."""
        if not self.volume_rows.size:
            return [0.0j] * len(overlaps)
        g = self.volume.gradients(mode)
        voigt = (g[:, 0, 0], g[:, 1, 1], g[:, 2, 2], g[:, 1, 2] + g[:, 2, 1], g[:, 0, 2] + g[:, 2, 0],
                 g[:, 0, 1] + g[:, 1, 0])   # engineering shear
        inverse = inverse_permittivity_changes(voigt, self.p11, self.p12, self.p44, self.crystal_regions)
        eps = self.volume_eps
        changes = np.stack(permittivity_changes(eps[:, 0], eps[:, 1], eps[:, 2], inverse), axis=-1)
        return [overlap.photoelastic(changes, self.volume_rows) for overlap in overlaps]


def coupling_table_3d(coupling, optical, solid, data) -> dict:
    """'table' of an OptomechanicalCoupling of a tetrahedra solid against an em_fdfd_3d resonance (either mesh): one row
    per mode of the solid's last eigen-solve and the prescribed q_n rate (module header)."""
    if coupling.backward or data.get('axial_wavenumber') is not None:
        raise ValueError(f"optomechanical_coupling '{coupling.name}': em_fdfd_3d optics take forward scattering of "
                         'standing vibration modes only (no guided k_z)')
    kind = data.get('kind', TENSOR_MESH)
    if kind != TETRAHEDRON_MESH:
        raise ValueError(f"optomechanical_coupling '{coupling.name}': em_fdfd_3d optics need a solid_mechanics_3d "
                         f'solid on a tetrahedra mesh, not a {kind} one')
    if coupling.reference_point is not None:
        raise ValueError(f"optomechanical_coupling '{coupling.name}': normalisation 'point' is not available for a "
                         "3D solid: use 'max'")
    mesh = data['dofs'].mesh
    nodes = mesh.points[np.unique(mesh.tets[np.asarray(data['solid'], dtype=bool)])]
    if not len(nodes):
        raise ValueError('the 3D solid has no element with stiffness')
    overlap = optical_overlap(optical, coupling.optical_mode, (nodes.min(axis=0), nodes.max(axis=0)),
                              coupling.optical_normalisation)
    sampler = coupling.solid_sampler(overlap.volume_points, lambda: _SolidSampler3D(
        data, overlap, coupling.crystal_regions if coupling.photoelastic else ()))
    rows = [coupling_row(number, resonance, overlap, sampler, data['mass'], int(data['components']), None,
                         coupling.moving_boundary, coupling.photoelastic, coupling.mirror_factor)
            for number, resonance in enumerate(displacement_resonances(solid, data), start=1)]
    prescribed = coupling.prescribed_normal_displacement
    prescribed_rate, prescribed_linewidth_rate = prescribed_rates(prescribed, sampler, overlap)
    gap = sampler.gap_shares(overlap, coupling.moving_boundary or prescribed is not None, coupling.photoelastic)
    gap_messages = gap.messages(f"optomechanical_coupling '{coupling.name}'", model_check_of(solid.domain))
    table = {'kind': 'table', 'columns': list(OPTOMECHANICS_TABLE_COLUMNS), 'units': list(OPTOMECHANICS_TABLE_UNITS),
            'rows': rows, 'optical_physics': coupling.optical_physics, 'optical_mode': coupling.optical_mode,
            'optical_frequency': overlap.omega / _TWO_PI, 'optical_wavelength': overlap.wavelength,
            'optical_mesh': overlap.mesh_kind,
            'n_eff': None, 'n_group': None, 'length': None, 'mirror_factor': coupling.mirror_factor,
            'scattering': 'forward', 'axial_wavenumber': None, 'normalisation': 'max', 'reference_node': None,
            'solid_mesh': kind, 'prescribed_normal_displacement': prescribed, 'prescribed_g_om': prescribed_rate,
            'prescribed_dkappa_dx': prescribed_linewidth_rate}
    finish_table(table, coupling, overlap, optical)
    coupling.messages.extend(gap_messages)
    table['notes'].extend(text for _, text in gap_messages)
    return table
