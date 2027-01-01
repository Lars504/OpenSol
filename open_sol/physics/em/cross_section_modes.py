"""Full-vector cross-section eigenmodes (A5): transverse-H finite differences on the projected 3D Yee cell, solved on
the host by scipy shift-invert (never cupy here) on a SuperLU factor or a given one (a solvers/line_block factor:
prepare_cross_section_modes / solve_prepared_modes / line_block_layout). xy = cross-section, fields ~ exp(j omega t - j
beta z), lossy Im n_eff < 0."""
# Layout (3D Yee cell projected; material sampled at E_z = the cell centre): E_z (i, j); H_x, E_y on the hi-y face
# (i, j+1/2); H_y, E_x on the hi-x face (i+1/2, j); H_z on the corner (i+1/2, j+1/2). Every derivative is an A1
# operator (operators.yee_operators): dx_h / dy_h centre -> hi face, dx_e / dy_e hi face -> centre, per axis.
# Generalised eigenproblem A h = beta^2 B h, h = eta0 [H_x; H_y] (Fallahkhair, Li, Murphy, JLT 2008), k0 = omega / C0,
# diagonal mu (mxx at H_x, myy at H_y, mzz at H_z):
#   A_xx = k0^2 mxx + Dy^h ezz^-1 Dy^e + eyy^-1 Dx^e mzz^-1 Dx^h mxx    A_xy = -Dy^h ezz^-1 Dx^e + eyy^-1 Dx^e mzz^-1 Dy^h myy
#   A_yx = -Dx^h ezz^-1 Dy^e + exx^-1 Dy^e mzz^-1 Dx^h mxx             A_yy = k0^2 myy + Dx^h ezz^-1 Dx^e + exx^-1 Dy^e mzz^-1 Dy^h myy
#   B = diag(eyy^-1 at the H_x points, exx^-1 at the H_y points). ezz and mu = cell values; exx / eyy = width-weighted
#   face means (yee_grid.face_average along x / y); eps^-1 = 0 on PEC cells / faces between two PEC cells (B singular: those
#   rows are constraints with infinite beta, theta = 0, never selected by which='LM').
# Recovery: h_z = (Dx^h mxx h_x + Dy^h myy h_y) / (j beta mzz) (discrete div B = 0; Dx^h, Dy^h commute), then
#   E_x = exx^-1 (Dy^e h_z + j beta h_y) / (j k0), E_y = eyy^-1 (-j beta h_x - Dx^e h_z) / (j k0),
#   E_z = ezz^-1 (Dx^e h_y - Dy^e h_x) / (j k0), H = h / eta0.
# In-plane off-diagonal permittivity (CrossSectionMaterials.in_plane: a crystal turned about z; the em_fdtd_3d ports):
# [E_x; E_y] = X [C_x; C_y] / (j k0) with C = curl h and X = diag(exx^-1, eyy^-1) + N, N sparse between the E_x and E_y
# points. z stays a principal axis, so the problem stays quadratic in beta (modes +-beta are mirror twins) and becomes
#   A += [[N_yy Dx^e - N_yx Dy^e], [N_xx Dy^e - N_xy Dx^e]] mzz^-1 [Dx^h mxx, Dy^h myy],
#   B += [[N_yy, -N_yx], [-N_xy, N_xx]],      E_t += N C / (j k0) in the recovery (h_z from div B = 0 as before).
# With V the areas of the E points V X is symmetric for a symmetric tensor, so modes of different beta^2 stay
# orthogonal under the unconjugated product sum (E_a x H_b).z dA. An eps between z and x or y makes the problem linear
# in beta with unlike modes at +beta and -beta: not covered, the callers refuse it.
# Bend about the y axis (symmetry 2.19), s = 1 + (x - x_ref) / R = r / R at each Yee point's own x: 'exact' = the
# straight guide of eps' = eps diag(s, s, 1/s), mu' = mu diag(s, s, 1/s) (transformation optics of (r, y, R phi));
# fields are the mapped components (E'_x = E_r, E'_y = E_y, E'_z = s E_phi, H alike), so power and overlaps keep the
# straight formulas and beta = nu / R. 'conformal' = eps x s^2 on all three components, mu untouched (approximate).
# Walls (pec / pmc / symmetric / antisymmetric): the plane is the inner face of the outermost cell, which is a ghost
# (its material is replaced by its inner neighbour's). Centre-indexed quantities along that axis (along x: h_x, E_y,
# E_z) obey ghost = s x inner neighbour (s = -1 pec / antisymmetric, +1 pmc / symmetric) through a column map on
# Dx^h / Dy^h; plane-face unknowns are free (s = -1) or zero (s = +1, dropped); faces beyond the plane are dropped.
# Half a cell off the FDTD ez pec / hz pmc walls. A natural (cpml) end drops its last face (the never-updated FDTD
# face: PMC half a cell beyond the outermost centres, as the A1 'e' row 0 at the lo end). Mirror images are exact only
# for mu uniform across the plane: H_y / H_z take the mu of their lower cell (not mirror symmetric).
# Bloch k on a periodic axis (em_modes, the em_fdtd_3d ports, conical): the operators phase their wrap entries, F(x + L)
# = F(x) e^{-j k L}; walls live only on non-periodic axes, so the column maps are unchanged; face-to-centre means across
# the wrap take bloch_wrap_factors. Callers that keep k = 0 refuse it themselves (EME: operators.check_zero_bloch).
# Conformal PEC (pec_cuts, solver_defaults.conformal_boundaries; Dey-Mittra on the projected Yee cell): only Faraday's
# Dx^h / Dy^h change. On E_z (-> H_y / H_x) a cut centre link uses its free length l = t d (E_z = 0 on the drawn wall);
# on E_y, mu h_x (-> H_z) and E_x, mu h_y the circulation takes the edges' free lengths over the dual cell's free area
# (Qx = A^-1 Dx^h diag(t_y), Qy = A^-1 Dy^h diag(t_x), A the free area fraction). Qx Pz_y = Qy Pz_x still holds, so
# the div B = 0 elimination of h_z and its recovery stay exact; Ampere (D^e, eps^-1, B) is unchanged.
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import C0, EPS0, ETA0, FACES
from .boundaries import MIRROR_TYPES, BCType, cpml_axis_profiles
from ...solvers.arpack_shift_invert import (ArpackShiftInvertSolver, arnoldi_basis_size, device_factor_matvec,
                                            guarded_start_vector, pattern_combination)
from ...solvers.direct_estimates import runtime_superlu_sized, size_issue
from ...solvers.wanted_pairs import judged_search_fits, search_answer
from .faint_loss import first_order_shifts
from .materials import LOSSLESS_TANGENT
from .operators import bloch_wrap_phases, pml_stretch, yee_operators
from .slab_modes import _transverse_wavenumber, peak_cell
from .yee_grid import face_average, face_partner, lower_face_partner, yee_inverse_spacings

# Image sign s of the centre-indexed fields about a wall plane (along x: h_x, E_y, E_z; module header "Walls"): ghost =
# s x inner neighbour, plane-face unknowns free (s -1) or dropped (s +1). Not boundaries.WALL_SIGNS (the 2D out-of-plane
# field's row per polarisation, 0 = pinned)
_CENTRE_IMAGE_SIGNS = {BCType.PEC: -1.0, BCType.ANTISYMMETRIC: -1.0, BCType.PMC: 1.0, BCType.SYMMETRIC: 1.0}
_SHIFT_RELATIVE_OFFSET = 1e-6   # sigma this far above (k0 n_guess)^2: never exactly on an eigenvalue (TEM modes)
_PML_MODE_FRACTION = 0.5        # modes with more of their |h|^2 dA energy on PML-stretched points are dropped
_POWER_FLOOR = 1e-6             # |power| below this share of sum |E||H| dA: bilinear (evanescent) normalisation
_RANK_DECIMALS = 12             # Re beta^2 / k0^2 equal to this many decimals ranks as a tie (then by Im)
_SPLIT_DEGENERATE_GAP = 1e-6    # |beta_a^2 - beta_b^2| / max |beta^2| below which the n_modes cut warns (split pair)
_THETA_FLOOR = 1e-13            # |theta| below this share of max |theta|: B-null (PEC) eigenvector, skipped
ROUNDING_RESIDUE_RTOL = 1e-12   # assemble_cross_section: operator entries below this share of their row max dropped
_START_VECTOR_SEED = 4          # ARPACK start vector when the caller gives none
_GROUP_MIN_OVERLAP = 0.9        # mode_group_indices: a tracked mode below this overlap gives n_group NaN
_GROUP_EXTRA_MODES = 2          # mode_group_indices: modes returned past the tracked ones (a rank swap over the step)
GROUP_RELATIVE_STEP = 1e-3      # mode_group_indices: solves at omega (1 +- step)
# Targeted group-index steps (mode_group_indices): shift-invert at the tracked modes themselves, sigma = (k0' n_eff)^2 at
# omega' = omega (1 +- step), a few 1e-3 of |beta^2| from the moved mode and ~|beta^2 - beta_other^2| from every other
# eigenvalue, so k = the shift's tracked modes converge in about one Arnoldi pass even at 1e-12 (silicon strip
# benchmark, CPML: the full search took ~700 / ~300 applications per step at 4.4e4 / 1.6e5 unknowns, widened to 16
# eigenpairs at the coarse mesh, where only TE0 is guided). Tracked modes within GROUP_SHIFT_CLUSTER relative |beta^2|
# of a cluster's first share its shift (degenerate / near pairs: k = their count).
GROUP_SHIFT_CLUSTER = 0.02
# Cost rule of a targeted step, in operator applications: per shift one factorisation (~GROUP_FACTOR_APPLICATIONS:
# SuperLU 11 - 16 on the strip benchmark, cuDSS ~12 on the 2D time-profile curves) plus ~GROUP_TARGETED_APPLICATIONS
# (scipy's basis 20, one pass). It runs when its shifts cost less than the main solve's own applications (the full
# search's predictor: it starts from the same modes), else the full search; the estimators follow group_targeted
GROUP_FACTOR_APPLICATIONS = 20
GROUP_TARGETED_APPLICATIONS = 25
# ARPACK tolerance floor of a solve that drops PML modes on a cross-section with CPML: those clustered, non-normal
# eigenvalues restart slowly at machine precision (em_modes_cpu_gpu: the 300-restart cap, 12 of 14 converged); a
# wanted mode keeps |d beta^2| <= floor |beta^2 - shift| (n_eff ~1e-12, n_group by +-GROUP_RELATIVE_STEP ~1e-9)
PML_ARPACK_TOLERANCE_FLOOR = 1e-12
# Arnoldi basis per wanted eigenpair of such a solve (as em3d's ARNOLDI_BASIS_PER_WANTED, fem_bor): scipy's 2 k + 1
# basis restarted ~85 applications per basis vector on the PML clusters (em_modes_cpu_gpu: 2479, the 300-restart cap)
PML_ARNOLDI_BASIS_PER_WANTED = 5
# Eigenpairs beyond n_modes of a solve whose default shift lies above the spectrum (default_shift_above_spectrum:
# lossless positive eps / mu, no bend, default guess): the nearest eigenvalues are the highest-ranked, so 2 n + 10 only
# widened the basis (analytic PEC guide: 41 -> 20) or, on CPML, made ARPACK converge the PML cluster it then drops
# (em_modes_cpu_gpu heated strip, n 2: 1782 -> 411 applications, 9.8 -> 1.5 s, n_eff equal to 2e-15; n + 6: 442,
# n + 8: 630). The margin keeps a degenerate partner at the cut; on CPML a solve whose dropped PML modes leave fewer than
# n_modes candidates is redone at 2 n + 10
ABOVE_SPECTRUM_EXTRA_EIGENPAIRS = 4
# with_faint_loss: ||y^T (A - l B)|| of the left vectors over || |y|^T |A - shift B| ||, above which they are not used
LEFT_VECTOR_TOLERANCE = 1e-7
# S3: the same narrow count for a solve that keeps its PML modes (EME, drop_pml_modes False): n + 6 (eme.md). Exact
# without a PML stretch (every beta^2 real below the shift); with one, a PML mode beyond the converged disk can rank
# above the n-th mode only with |Im beta^2| > sqrt(1 - f^2) x the disk radius, so the solve is redone at 2 n + 10 when
# the n-th ranked mode's shift - Re beta^2 exceeds f = KEPT_PML_CUT_FRACTION x the largest |beta^2 - shift| returned
KEPT_PML_EXTRA_EIGENPAIRS = 6
KEPT_PML_CUT_FRACTION = 0.5
# E3: ARPACK floor of em_modes' own solves (ModePhysics at the study wavelengths; no polish there): |d beta^2| <= floor
# |beta^2 - shift| (n_eff ~1e-11; round-2 sweep: 1e-10 saved 20 % of eigs). Solves feeding the group-index difference
# (mode_group_indices: error x 1 / (2 GROUP_RELATIVE_STEP); 1e-10 would leave n_g ~6e-8, too close to the slab
# self-test's tolerance; targeted steps take the PML floor on CPML), detached, port, EME and CPU solves keep machine
# precision
MODE_ARPACK_TOLERANCE_FLOOR = 1e-10
# The device Krylov-Schur basis of these solves (gpu backend, a cuDSS or host factor) stays complex128, never
# eigs(single_basis=True): a complex64 basis holds its Arnoldi relation only to ~1e-7, and every tolerance used here
# (this floor, PML_ARPACK_TOLERANCE_FLOOR, machine precision for group-index / detached / port / EME solves) lies below
# SINGLE_BASIS_MIN_TOLERANCE (1e-6), where eigs refuses it. Loosening them to 1e-6 as fem_modes / solve_resonances do
# needs a float64 polish of beta^2 second order in the vector error: the transverse-H pencil is not complex symmetric
# (B diagonal, A not), so the one-sided Rayleigh quotient is first order; a two-sided one needs the left eigenvector
# (Lorentz reciprocity may give it from the mode's own E_t without a transposed solve on a reciprocal k = 0 section:
# unverified on the discrete form with walls, conformal cuts and bends). Even then the vectors (fields, the
# mode_overlap tracking of mode_group_indices, warm starts, EME / port overlaps) would keep the ~1e-7 basis error, which
# no eigenvalue polish removes. A symmetric Yee form (em sub file "em_modes model layer": the mixed [E_t; E_z] pencil)
# would give the stationary quotient and the LDL^T.
LINE_BLOCK_BOTH_PERIODIC_TEXT = ('the line_block shifted solver cannot take two periodic axes (a periodic wrap along the '
                                 'line axis is not block-tridiagonal); use the sparse_direct solver (Automatic)')
_SIZE_REMEDY = ('coarsen the mesh or shrink the cross-section (a symmetric / antisymmetric mirror face halves it per '
                'symmetry plane)')
JUDGED_MODE_SEARCH = True       # False: every requested pair to the tolerance, as without PML (comparisons only)
BEND_MODELS = ('exact', 'conformal')   # bend = (radius, reference_x, x_edges, model): module header


@dataclass(frozen=True, eq=False)
class CrossSectionMaterials:
    """Host cell values at one omega: complex128 (nx, ny) relative eps_xx, eps_yy, eps_zz (MaterialGrid eps_r) and mu
    (sigma and poles included, Im < 0 lossy), bool (nx, ny) pec; eps_point_deltas = None or (nx, ny) real arrays added
    to the E_x face means, E_y face means and E_z cell values before the bend map (subpixel smoothing, igor 1.5);
    pec_cuts = None or core.cut_cells.dual_cell_cuts (link_x, link_y, area) float64 (nx, ny) (conformal PEC);
    in_plane = None or (N, largest): scipy sparse (2 nx ny, 2 nx ny) N of the module header over the [E_x; E_y] points
    and the largest principal permittivity of the turned crystals (neither a bend nor pec_cuts beside it)."""
    eps_xx: np.ndarray
    eps_yy: np.ndarray
    eps_zz: np.ndarray
    mu: np.ndarray
    pec: np.ndarray
    eps_point_deltas: tuple = None
    pec_cuts: tuple = None
    in_plane: tuple = None

    def __post_init__(self):
        shape = np.shape(self.eps_zz)
        if len(shape) != 2 or 0 in shape:
            raise ValueError(f"CrossSectionMaterials arrays must be non-empty (nx, ny), got eps_zz shape {shape}")
        if self.in_plane is not None:
            if self.pec_cuts is not None:
                raise ValueError('CrossSectionMaterials: in_plane (off-diagonal permittivity) and pec_cuts (conformal '
                                 'conductors) cannot be combined')
            if self.in_plane[0].shape != (2 * shape[0] * shape[1],) * 2 or not self.in_plane[1] > 0.0:
                raise ValueError(f'CrossSectionMaterials in_plane needs a sparse {2 * shape[0] * shape[1]}-square '
                                 'matrix and a positive largest permittivity')
        if self.eps_point_deltas is not None and (len(self.eps_point_deltas) != 3 or any(
                np.shape(delta) != shape for delta in self.eps_point_deltas)):
            raise ValueError(f"CrossSectionMaterials eps_point_deltas must be three {shape} arrays (E_x faces, E_y "
                             f"faces, E_z cells)")
        if self.pec_cuts is not None and (len(self.pec_cuts) != 3 or any(
                np.shape(cut) != shape or not np.all(np.asarray(cut) > 0.0) for cut in self.pec_cuts)):
            raise ValueError(f"CrossSectionMaterials pec_cuts must be three positive {shape} arrays (x links, y links, "
                             f"dual-cell areas)")
        for name in ('eps_xx', 'eps_yy', 'mu', 'pec'):
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"CrossSectionMaterials {name} shape {np.shape(getattr(self, name))} differs from "
                                 f"eps_zz shape {shape}")
        pec = np.asarray(self.pec)
        if pec.dtype != np.bool_:
            raise TypeError(f"CrossSectionMaterials pec must be a bool array, got dtype {pec.dtype}")
        for name in ('eps_xx', 'eps_yy', 'eps_zz', 'mu'):
            values = np.asarray(getattr(self, name))[~pec]
            if not (np.all(np.isfinite(values)) and np.all(values != 0)):
                raise ValueError(f"CrossSectionMaterials {name} must be finite and non-zero on non-PEC cells")


@dataclass(frozen=True, eq=False)
class CrossSectionMode:
    """One mode, fields ~ exp(-j beta z) as complex128 (nx, ny) on their Yee points (E [V/m], H [A/m]) carrying |power|
    = 1 W (the whole mode when mirrors cut the domain); ghost / beyond-wall points hold the mirror images."""
    beta: complex               # [1/m] at the bend reference x: Re > 0 when Re beta^2 > 0, else Im < 0
    n_eff: complex              # beta / k0
    omega: float                # [rad/s]
    ex: np.ndarray              # hi-x faces (i+1/2, j)
    ey: np.ndarray              # hi-y faces (i, j+1/2)
    ez: np.ndarray              # cell centres
    hx: np.ndarray              # hi-y faces
    hy: np.ndarray              # hi-x faces
    hz: np.ndarray              # corners (i+1/2, j+1/2)
    power: float                # 1/2 Re sum (E x H*).z dA [W] of the whole mode: +-1, ~0 when evanescent
    te_fraction: float          # sum |E_x|^2 dA / sum (|E_x|^2 + |E_y|^2) dA (the industry-standard convention)
    effective_area: float       # [m^2] (sum |E|^2 dA)^2 / sum |E|^4 dA at the cell centres, whole mode
    pml_fraction: float         # share of the |h|^2 dA energy on PML-stretched points
    x_face_area: np.ndarray     # (nx, ny) [m^2] dual area of the E_x / H_y points inside the walls (power sums)
    y_face_area: np.ndarray     # (nx, ny) [m^2] dual area of the E_y / H_x points inside the walls
    mirror_factor: float        # 2 per mirror face: the domain holds 1 / mirror_factor of the mode
    n_group: complex | None = None


@dataclass(frozen=True, eq=False)
class CrossSectionSolve:
    """Modes by descending Re beta^2 (fewer than asked may return) and solve info (sizes, timings, counts, warnings)."""
    modes: list
    info: dict


@dataclass(frozen=True, eq=False)
class AxisLayout:
    """Per-axis unknown set and integration lengths: centre / face rows active, lengths [m] times their share inside
    the walls, PML-stretched rows, wall signs (None = no wall) and the (n, n) column map of centre quantities."""
    periodic: bool
    lo_sign: float | None
    hi_sign: float | None
    centre_active: np.ndarray
    face_active: np.ndarray
    centre_length: np.ndarray
    face_length: np.ndarray
    stretched_centres: np.ndarray
    stretched_faces: np.ndarray
    image: object


@dataclass(frozen=True, eq=False)
class CrossSectionLayout:
    """Both axes plus the 2D masks / areas: active over [h_x; h_y] (2 nx ny), areas (nx, ny) [m^2] (x_face_area at
    the E_x / H_y points, y_face_area at E_y / H_x, centre_area at E_z), stretched_hx / _hy at E_y / E_x too;
    mirror_factor 2 per mirror face (power and areas count the unfolded mode)."""
    x: AxisLayout
    y: AxisLayout
    active: np.ndarray
    x_face_area: np.ndarray
    y_face_area: np.ndarray
    centre_area: np.ndarray
    stretched_hx: np.ndarray
    stretched_hy: np.ndarray
    mirror_factor: float


@dataclass(frozen=True, eq=False)
class CrossSectionSystem:
    """Assembled full-grid operators and material diagonals (flat i*ny + j) of one omega."""
    a_matrix: object
    b_diagonal: np.ndarray
    dx_e: object
    dy_e: object
    dx_h: object        # with the wall column map
    dy_h: object
    inv_exx: np.ndarray
    inv_eyy: np.ndarray
    inv_ezz: np.ndarray
    mu_x: np.ndarray    # at the H_x points (bend-mapped)
    mu_y: np.ndarray    # at the H_y points
    mu_z: np.ndarray    # at the H_z points
    k0: float
    wrap_factors: tuple = (1.0, 1.0)   # e^{+j k L} of the x / y Bloch wraps (lo-face partner of the first cell)
    in_plane: object = None            # csr N of the module header, None for a diagonal permittivity
    b_coupling: object = None          # csr part of B from N (added to b_diagonal)


@dataclass(frozen=True, eq=False)
class CrossSectionProblem:
    """One assembled shift-invert problem (prepare_cross_section_modes) before its factor: host scipy operator A - shift
    B and diagonal B on the active unknowns (active_index into [h_x; h_y]), the shift (k0 guess)^2 (1 + offset)."""
    omega: float
    system: CrossSectionSystem
    layout: CrossSectionLayout
    active_index: np.ndarray
    shape: tuple
    operator: object
    b_active: object
    shift: complex
    guess: complex
    warnings: tuple
    assembly_seconds: float
    # lossless positive eps / mu, no bend, default guess: the shift lies above the spectrum, so the nearest eigenvalues
    # are the highest-ranked (exactly without PML; with PML up to the dropped or, kept, beyond-the-cut PML modes:
    # mode_eigen_count, _kept_pml_near_cut). A new operator term that can put beta^2 above k0^2 max(eps mu) (beyond
    # what _lossless_positive tests: complex / negative eps^-1, mu, a bend, a guess) must clear it
    default_shift_above_spectrum: bool = False


def size_issue_for(nx, ny):
    """(level, text) of the host SuperLU size rule for 2 nx ny unknowns (direct_estimates.size_issue), None when fine;
    CPU."""
    return size_issue('scipy_splu', nx, ny, False, False, unknowns_per_cell=2, remedy=_SIZE_REMEDY)


def _axis_layout(boundary_config, axis, widths, face_widths, pml_dx):
    """AxisLayout of axis 'x' / 'y' from its boundary faces (module header rules); ValueError when the walls leave no
    cell between their planes."""
    import scipy.sparse
    n_cells = widths.size
    periodic = boundary_config.periodic_x if axis == 'x' else boundary_config.periodic_y
    profile = cpml_axis_profiles(boundary_config, n_cells, axis, pml_dx)
    centre_active = np.ones(n_cells, dtype=bool)
    face_active = np.ones(n_cells, dtype=bool)
    centre_share = np.ones(n_cells)
    face_share = np.ones(n_cells)
    image_columns = np.arange(n_cells)
    image_values = np.ones(n_cells)
    lo_sign = hi_sign = None
    if not periodic:
        lo_sign = _CENTRE_IMAGE_SIGNS.get(getattr(boundary_config, f'{axis}_lo'))
        hi_sign = _CENTRE_IMAGE_SIGNS.get(getattr(boundary_config, f'{axis}_hi'))
        n_ghosts = int(lo_sign is not None) + int(hi_sign is not None)
        if n_cells < n_ghosts + 1:
            raise ValueError(f"{axis} axis: {n_cells} cells leave no cell between the wall planes (the outermost cell "
                             f"of every pec / pmc / mirror face is a ghost outside its plane)")
        face_active[-1] = False             # beyond the hi plane, or the never-updated last face of a natural end
        face_share[-1] = 0.0
        if lo_sign is not None:
            centre_active[0], centre_share[0], face_share[0] = False, 0.0, 0.5
            face_active[0] = lo_sign < 0
            image_columns[0], image_values[0] = 1, lo_sign
        if hi_sign is not None:
            centre_active[-1], centre_share[-1], face_share[-2] = False, 0.0, 0.5
            face_active[-2] = hi_sign < 0
            image_columns[-1], image_values[-1] = n_cells - 2, hi_sign
    image = scipy.sparse.csr_matrix((image_values, (np.arange(n_cells), image_columns)), shape=(n_cells, n_cells))
    return AxisLayout(periodic=periodic, lo_sign=lo_sign, hi_sign=hi_sign, centre_active=centre_active,
                       face_active=face_active, centre_length=widths * centre_share,
                       face_length=face_widths * face_share, stretched_centres=profile.sigma_e > 0.0,
                       stretched_faces=profile.sigma_h > 0.0, image=image)


def cross_section_layout(cell_widths, boundary_config, pml_dx):
    """CrossSectionLayout of the grid and boundary faces (also the conical operator's)."""
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    spacings = yee_inverse_spacings(dx_cells, dy_cells)
    x_axis = _axis_layout(boundary_config, 'x', dx_cells, 1.0 / spacings.inv_dx_h, pml_dx)
    y_axis = _axis_layout(boundary_config, 'y', dy_cells, 1.0 / spacings.inv_dy_h, pml_dx)
    hx_active = np.outer(x_axis.centre_active, y_axis.face_active)     # h_x: x centre, y face
    hy_active = np.outer(x_axis.face_active, y_axis.centre_active)     # h_y: x face, y centre
    n_mirrors = sum(getattr(boundary_config, face) in MIRROR_TYPES for face in FACES)
    return CrossSectionLayout(
        x=x_axis, y=y_axis, active=np.concatenate((hx_active.ravel(), hy_active.ravel())),
        x_face_area=np.outer(x_axis.face_length, y_axis.centre_length),
        y_face_area=np.outer(x_axis.centre_length, y_axis.face_length),
        centre_area=np.outer(x_axis.centre_length, y_axis.centre_length),
        stretched_hx=x_axis.stretched_centres[:, None] | y_axis.stretched_faces[None, :],
        stretched_hy=x_axis.stretched_faces[:, None] | y_axis.stretched_centres[None, :],
        mirror_factor=float(2 ** n_mirrors))


def _ghost_filled(cell_array, layout, dtype):
    """Copy of a cell array whose wall ghost rows / columns take their inner neighbour's values."""
    array = np.array(cell_array, dtype=dtype, copy=True)
    for axis, axis_layout in ((0, layout.x), (1, layout.y)):
        view = np.moveaxis(array, axis, 0)
        if axis_layout.lo_sign is not None:
            view[0] = view[1]
        if axis_layout.hi_sign is not None:
            view[-1] = view[-2]
    return array


@dataclass(frozen=True, eq=False)
class _BendFactors:
    """(nx,) bend material factors (module header) at the cell centres / hi-x faces: transverse eps_xx / eps_yy,
    longitudinal eps_zz; maps_mu: mu_xx, mu_yy, mu_zz take the same factors (exact model)."""
    centre: np.ndarray
    face: np.ndarray
    z_centre: np.ndarray
    z_face: np.ndarray
    maps_mu: bool


def _x_cell_stretch(boundary_config, n_x, pml_dx, omega):
    """(nx,) complex128 CPML coordinate stretch of the x cells (their E rows; exactly 1 outside the layers), None when
    no x cell is stretched."""
    profile = cpml_axis_profiles(boundary_config, n_x, 'x', pml_dx)
    stretch = pml_stretch(profile.sigma_e, profile.kappa_e, profile.alpha_e, omega)
    return stretch if np.any(stretch != 1.0) else None


def _stretched_x_edges(x_edges, cell_stretch):
    """Complex stretched coordinate x~ = x + integral (s - 1) dx at the cell edges: the CPML layers integrate outward
    from their inner edge (a lo layer toward decreasing x), so x~ = x on the unstretched cells."""
    extra = (np.asarray(cell_stretch, dtype=np.complex128) - 1.0) * np.diff(x_edges)
    cumulative = np.concatenate(([0.0], np.cumsum(extra)))
    unstretched = np.flatnonzero(extra == 0.0)
    # anchor on the median unstretched cell: inside the window, never a layer's unstretched outermost E row
    anchor = int(np.median(unstretched)) if unstretched.size else 0
    return x_edges + cumulative - cumulative[anchor]


def _bend_factors(bend, n_x, cell_stretch=None):
    """_BendFactors of bend = None or (radius, reference_x, x_edges (nx + 1,), model in BEND_MODELS) (all 1 when
    straight or R = 0); ValueError when s = 1 + (x - x_ref) / R <= 0 anywhere on the grid. cell_stretch (nx,) complex
    (_x_cell_stretch): the factors are taken at the CPML-stretched coordinate x~ (analytic continuation, so the layer
    stays matched to the bend's growing index; complex inside the layers)."""
    ones = np.ones(n_x)
    if bend is None:
        return _BendFactors(ones, ones, ones, ones, False)
    if len(bend) != 4:
        raise ValueError(f"bend must be (radius, reference_x, x_edges, model), got {len(bend)} entries")
    radius, reference_x, x_edges, model = bend
    if model not in BEND_MODELS:
        raise ValueError(f"bend model must be one of {', '.join(BEND_MODELS)}, got {model!r}")
    radius, reference_x = float(radius), float(reference_x)
    if radius == 0.0:
        return _BendFactors(ones, ones, ones, ones, False)
    x_edges = np.asarray(x_edges, dtype=np.float64)
    if x_edges.shape != (n_x + 1,):
        raise ValueError(f"bend x_cell_edges must have nx + 1 = {n_x + 1} entries, got shape {x_edges.shape}")
    if not (math.isfinite(radius) and math.isfinite(reference_x)):
        raise ValueError(f"bend radius and reference x must be finite, got {radius!r}, {reference_x!r}")
    edge_scale = 1.0 + (x_edges - reference_x) / radius
    if np.any(edge_scale <= 0.0):
        bad_x = float(x_edges[np.argmin(edge_scale)])
        raise ValueError(f"bend radius {radius:g} m: the bend factor 1 + (x - x_ref)/R reaches "
                         f"{float(np.min(edge_scale)):.3g} <= 0 at x = {bad_x:g} m inside the grid (the centre of "
                         f"curvature x_ref - R = {reference_x - radius:g} m lies in it); use a larger |R|")
    if cell_stretch is not None:
        x_edges = _stretched_x_edges(x_edges, cell_stretch)
        edge_scale = 1.0 + (x_edges - reference_x) / radius
    centre_scale = 1.0 + (0.5 * (x_edges[:-1] + x_edges[1:]) - reference_x) / radius
    face_scale = edge_scale[1:]
    if model == 'conformal':
        return _BendFactors(centre_scale ** 2, face_scale ** 2, centre_scale ** 2, face_scale ** 2, False)
    return _BendFactors(centre_scale, face_scale, 1.0 / centre_scale, 1.0 / face_scale, True)


@dataclass(frozen=True, eq=False)
class ModePointMaterials:
    """The permittivity the solve's E points see (host complex128 (nx, ny)): ghost-filled cell eps_xx / eps_yy /
    eps_zz, E_x hi-x face / E_y hi-y face / E_z centre values (width-weighted face means times the bend factor), bend
    factors (nx,) of eps_xx / eps_yy and of eps_zz at the centres / hi-x faces (1 straight), cell widths and centre
    lengths inside the walls [m]."""
    cell_eps_xx: np.ndarray
    cell_eps_yy: np.ndarray
    cell_eps_zz: np.ndarray
    eps_x_faces: np.ndarray
    eps_y_faces: np.ndarray
    eps_z_centres: np.ndarray
    centre_factor: np.ndarray
    face_factor: np.ndarray
    z_centre_factor: np.ndarray
    z_face_factor: np.ndarray
    dx_cells: np.ndarray
    dy_cells: np.ndarray
    x_centre_length: np.ndarray
    y_centre_length: np.ndarray
    layout: object
    cell_mu: np.ndarray
    maps_mu: bool     # the exact bend: mu takes the factors of eps

    @property
    def periodic(self):
        """(periodic_x, periodic_y)."""
        return self.layout.x.periodic, self.layout.y.periodic

    @property
    def centre_area(self):
        """(nx, ny) [m^2] cell areas inside the walls (0 on wall ghost cells)."""
        return self.layout.centre_area

    def ghost_filled(self, cell_array):
        """Complex copy of a cell array whose wall ghost rows / columns take their inner neighbour's values."""
        return _ghost_filled(cell_array, self.layout, np.complex128)


def _point_materials(cell_widths, layout, materials, factors):
    """ModePointMaterials of CrossSectionMaterials on a CrossSectionLayout with _BendFactors (the eps half of
    assemble_cross_section)."""
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    eps_xx = _ghost_filled(materials.eps_xx, layout, np.complex128)
    eps_yy = _ghost_filled(materials.eps_yy, layout, np.complex128)
    eps_zz = _ghost_filled(materials.eps_zz, layout, np.complex128)
    eps_x_faces = face_average(eps_xx, 0, layout.x.periodic, dx_cells)
    eps_y_faces = face_average(eps_yy, 1, layout.y.periodic, dy_cells)
    eps_z_centres = eps_zz
    if materials.eps_point_deltas is not None:   # subpixel smoothing: averaged - standard eps of the E points
        delta_x, delta_y, delta_z = materials.eps_point_deltas
        eps_x_faces, eps_y_faces, eps_z_centres = eps_x_faces + delta_x, eps_y_faces + delta_y, eps_zz + delta_z
    return ModePointMaterials(
        cell_eps_xx=eps_xx, cell_eps_yy=eps_yy, cell_eps_zz=eps_zz,
        eps_x_faces=eps_x_faces * factors.face[:, None],   # E_x hi-x faces
        eps_y_faces=eps_y_faces * factors.centre[:, None],  # E_y hi-y faces
        eps_z_centres=eps_z_centres * factors.z_centre[:, None], centre_factor=factors.centre, face_factor=factors.face,
        z_centre_factor=factors.z_centre, z_face_factor=factors.z_face, dx_cells=dx_cells, dy_cells=dy_cells,
        x_centre_length=layout.x.centre_length, y_centre_length=layout.y.centre_length, layout=layout,
        cell_mu=_ghost_filled(materials.mu, layout, np.complex128), maps_mu=factors.maps_mu)


def mode_point_materials(cell_widths, boundary_config, pml_dx, materials, bend=None, omega=None):
    """ModePointMaterials the solve_cross_section_modes of these arguments assembles (same ghost fill, face means and
    bend map, the bend at the x-CPML-stretched coordinate of omega [rad/s], required with a bend): the permittivity of
    the E points for overlaps / perturbation integrals of its modes."""
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    layout = cross_section_layout((dx_cells, dy_cells), boundary_config, pml_dx)
    stretch = None
    if bend is not None:
        if omega is None:
            raise ValueError('mode_point_materials of a bent guide needs omega: the bend factors are taken at the '
                             'CPML-stretched x of the solve')
        stretch = _x_cell_stretch(boundary_config, dx_cells.size, pml_dx, float(omega))
    return _point_materials((dx_cells, dy_cells), layout, materials, _bend_factors(bend, dx_cells.size, stretch))


def _inverse_or_zero(values, zero_mask):
    """1 / values, 0 where zero_mask (PEC)."""
    inverse = np.zeros(values.shape, dtype=np.complex128)
    np.divide(1.0, values, out=inverse, where=~zero_mask)
    return inverse


def _row_scaled(matrix, values):
    """Host CSR diag(values) @ matrix as entry products (own index copies; explicit zeros kept)."""
    import scipy.sparse
    matrix = matrix.tocsr()
    data = matrix.data * np.repeat(values, np.diff(matrix.indptr))
    return scipy.sparse.csr_matrix((data, matrix.indices.copy(), matrix.indptr.copy()), shape=matrix.shape)


def _column_scaled(matrix, values):
    """Host CSR matrix @ diag(values) as entry products (own index copies; explicit zeros kept)."""
    import scipy.sparse
    matrix = matrix.tocsr()
    data = matrix.data * values[matrix.indices]
    return scipy.sparse.csr_matrix((data, matrix.indices.copy(), matrix.indptr.copy()), shape=matrix.shape)


def _wall_neutral_cuts(pec_cuts, layout):
    """Copies of the pec_cuts (link_x, link_y, area) with the links / dual cells crossing a wall plane or the grid end
    set to 1 (staircased there) and the links lying in a wall ghost row / column copied from its inner neighbour (the
    mirror image, so the wall column maps commute with the cut lengths)."""
    link_x, link_y, area = (np.array(cut, dtype=np.float64, copy=True) for cut in pec_cuts)
    for axis, axis_layout in ((0, layout.x), (1, layout.y)):
        along, across = (link_x, link_y) if axis == 0 else (link_y, link_x)
        along_view, across_view, area_view = (np.moveaxis(array, axis, 0) for array in (along, across, area))
        along_view[-1] = 1.0   # no in-grid link beyond the last cell (a periodic seam stays staircased)
        area_view[-1] = 1.0
        if axis_layout.lo_sign is not None:
            along_view[0] = area_view[0] = 1.0
            across_view[0] = across_view[1]
        if axis_layout.hi_sign is not None:
            along_view[-2] = area_view[-2] = 1.0
            across_view[-1] = across_view[-2]
    return link_x, link_y, area


def assemble_cross_section(cell_widths, boundary_config, pml_dx, materials, omega, bend, layout):
    """CrossSectionSystem of the module-header operator at omega (complex PML stretch), wall column maps folded into
    Dx^h / Dy^h (with pec_cuts the conformal Faraday operators of the module header); conical reuses its parts."""
    import scipy.sparse
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    nx, ny = dx_cells.size, dy_cells.size
    if bend is not None and materials.in_plane is not None:
        raise ValueError('assemble_cross_section: off-diagonal permittivity in a bend is not available')
    ops = yee_operators((dx_cells, dy_cells), boundary_config, pml_dx, omega)   # Bloch: phased wrap entries
    image_x = scipy.sparse.kron(layout.x.image, scipy.sparse.identity(ny), format='csr')
    image_y = scipy.sparse.kron(scipy.sparse.identity(nx), layout.y.image, format='csr')
    dx_h = (ops.dx_h @ image_x).tocsr()
    dy_h = (ops.dy_h @ image_y).tocsr()
    dx_h_centres, dy_h_centres = dx_h, dy_h   # Faraday on E_z (-> H_y / H_x); dx_h / dy_h act on E_y, h_x / E_x, h_y
    if materials.pec_cuts is not None:
        link_x, link_y, area = _wall_neutral_cuts(materials.pec_cuts, layout)
        inverse_area = scipy.sparse.diags(1.0 / area.ravel(), 0, format='csr')
        dx_h_centres = (scipy.sparse.diags(1.0 / link_x.ravel(), 0, format='csr') @ dx_h).tocsr()
        dy_h_centres = (scipy.sparse.diags(1.0 / link_y.ravel(), 0, format='csr') @ dy_h).tocsr()
        dx_h = (inverse_area @ ops.dx_h @ scipy.sparse.diags(link_y.ravel(), 0, format='csr') @ image_x).tocsr()
        dy_h = (inverse_area @ ops.dy_h @ scipy.sparse.diags(link_x.ravel(), 0, format='csr') @ image_y).tocsr()
    dx_e, dy_e = ops.dx_e, ops.dy_e
    pec = _ghost_filled(materials.pec, layout, bool)
    mu = _ghost_filled(materials.mu, layout, np.complex128)
    factors = _bend_factors(bend, nx, None if bend is None else _x_cell_stretch(boundary_config, nx, pml_dx, omega))
    points = _point_materials((dx_cells, dy_cells), layout, materials, factors)
    eps_x_faces, eps_y_faces, eps_zz = points.eps_x_faces, points.eps_y_faces, points.eps_z_centres
    if factors.maps_mu:   # H_x at the centres, H_y / H_z on the hi-x faces (x of each point)
        mu_x, mu_y, mu_z = (mu * factor[:, None] for factor in (factors.centre, factors.face, factors.z_face))
    else:
        mu_x = mu_y = mu_z = mu
    # E_x / E_y sit on faces normal to them: a face is PEC only inside the conductor (both cells), never yee_grid.face_pec
    # (either cell, the H_z engine's tangential rule), which would zero the normal E on a conductor surface (a parallel
    # plate of N gap cells would give n_eff^2 ~ eps (N + 1) / (N - 1)).
    inv_ezz = _inverse_or_zero(eps_zz, pec).ravel()
    inv_exx = _inverse_or_zero(eps_x_faces, pec & face_partner(pec, 0, layout.x.periodic)).ravel()
    inv_eyy = _inverse_or_zero(eps_y_faces, pec & face_partner(pec, 1, layout.y.periodic)).ravel()
    mu_x, mu_y, mu_z = (values.ravel() for values in (mu_x, mu_y, mu_z))
    k0 = float(omega) / C0
    inv_mu_z = 1.0 / mu_z
    # diagonal factors as entry products (same products in the same order as the diag SpGEMMs; their explicit zeros
    # go with eliminate_zeros below) and each curl / divergence prefix formed once: 8 SpGEMMs instead of 24
    curl_y = _column_scaled(dy_h_centres, inv_ezz)                           # Dy^h ezz^-1
    curl_x = _column_scaled(dx_h_centres, inv_ezz)                           # Dx^h ezz^-1
    divergence_x = _column_scaled(_row_scaled(dx_e, inv_eyy), inv_mu_z)      # eyy^-1 Dx^e mzz^-1
    divergence_y = _column_scaled(_row_scaled(dy_e, inv_exx), inv_mu_z)      # exx^-1 Dy^e mzz^-1
    mu_x_matrix = scipy.sparse.diags(mu_x, 0, format='csr')
    mu_y_matrix = scipy.sparse.diags(mu_y, 0, format='csr')
    a_xx = k0 ** 2 * mu_x_matrix + curl_y @ dy_e + _column_scaled(divergence_x @ dx_h, mu_x)
    a_xy = -(curl_y @ dx_e) + _column_scaled(divergence_x @ dy_h, mu_y)
    a_yx = -(curl_x @ dy_e) + _column_scaled(divergence_y @ dx_h, mu_x)
    a_yy = k0 ** 2 * mu_y_matrix + curl_x @ dx_e + _column_scaled(divergence_y @ dy_h, mu_y)
    a_matrix = scipy.sparse.bmat([[a_xx, a_xy], [a_yx, a_yy]], format='csr')
    in_plane = b_coupling = None
    if materials.in_plane is not None:   # the N terms of A and B
        in_plane = materials.in_plane[0].tocsr()
        quarter = scipy.sparse.bmat([[None, -scipy.sparse.identity(nx * ny)], [scipy.sparse.identity(nx * ny), None]],
                                    format='csr')   # Q [E_x; E_y] = [-E_y; E_x]: B = Q^T X Q
        turned = (quarter.T @ in_plane).tocsr()     # [N_y.; -N_x.]
        gradient = scipy.sparse.vstack((-dy_e, dx_e), format='csr')
        divergence = scipy.sparse.hstack((_column_scaled(dx_h, mu_x), _column_scaled(dy_h, mu_y)), format='csr')
        a_matrix = (a_matrix + _column_scaled(turned @ gradient, inv_mu_z) @ divergence).tocsr()
        b_coupling = (turned @ quarter).tocsr()
    # a_xy / a_yx vanish exactly where eps_yy = eps_zz and mu is uniform (x / y differences commute on a tensor grid),
    # but with dx != dy the two products round apart: ~1e-16 residue couples h_x, h_y everywhere and inflates the
    # SuperLU fill (graded rib: 1.6x fill per unknown); a real interface coupling is ~delta eps / eps relative
    row_max = np.asarray(abs(a_matrix).max(axis=1).todense()).ravel()
    entry_rows = np.repeat(np.arange(a_matrix.shape[0]), np.diff(a_matrix.indptr))
    a_matrix.data[np.abs(a_matrix.data) <= ROUNDING_RESIDUE_RTOL * row_max[entry_rows]] = 0.0
    a_matrix.eliminate_zeros()
    return CrossSectionSystem(a_matrix=a_matrix, b_diagonal=np.concatenate((inv_eyy, inv_exx)), dx_e=dx_e, dy_e=dy_e,
                   dx_h=dx_h, dy_h=dy_h, inv_exx=inv_exx, inv_eyy=inv_eyy, inv_ezz=inv_ezz, mu_x=mu_x, mu_y=mu_y,
                   mu_z=mu_z, k0=k0, wrap_factors=bloch_wrap_factors((dx_cells, dy_cells), boundary_config),
                   in_plane=in_plane, b_coupling=b_coupling)


def bloch_wrap_factors(cell_widths, boundary_config):
    """(e^{+j k_x L_x}, e^{+j k_y L_y}) complex: the phasor one period below index 0 over the stored last value (1 off
    the Bloch axes); the wrap_factor of to_centres / centre_fields."""
    phase_x, phase_y = bloch_wrap_phases(cell_widths, boundary_config)
    return complex(np.exp(1j * phase_x)), complex(np.exp(1j * phase_y))


def _default_index(materials):
    """max Re sqrt(eps mu) over the non-PEC cells and the three permittivity components (the straight structure); the
    largest principal permittivity of turned crystals counts with the largest mu (the smallest eigenvalue of X is at
    least 1 / that value, so the default shift stays above the spectrum)."""
    usable = ~np.asarray(materials.pec)
    if not np.any(usable):
        raise ValueError("solve_cross_section_modes: every cell is PEC")
    mu = np.asarray(materials.mu, dtype=np.complex128)[usable]
    index = max(float(np.max(np.real(np.sqrt(np.asarray(eps, dtype=np.complex128)[usable] * mu))))
                for eps in (materials.eps_xx, materials.eps_yy, materials.eps_zz))
    if materials.in_plane is not None:
        index = max(index, float(np.max(np.real(np.sqrt(materials.in_plane[1] * mu)))))
    return index


def _real_aligned(vector):
    """Real part of a complex vector turned so that its largest entry is real positive (an eigenvector of a real
    operator times a phase becomes real again; E1 start vectors)."""
    vector = np.asarray(vector)
    if not np.iscomplexobj(vector):
        return np.asarray(vector, dtype=np.float64)
    peak = vector.flat[int(np.argmax(np.abs(vector)))] if vector.size else 0.0
    return np.real(vector * (abs(peak) / peak)) if peak != 0 else np.real(vector)


def _start_vector(start_vector, active_index, shape, real=False):
    """ARPACK v0 on the active unknowns: None, a flat array of their count, or the summed eta0 [H_x; H_y] of a
    CrossSectionMode / sequence of them (None when that sum vanishes); real: float64, each mode (or the array) turned
    real by _real_aligned first."""
    if start_vector is None:
        return None
    if isinstance(start_vector, CrossSectionMode):
        start_vector = [start_vector]
    if isinstance(start_vector, (list, tuple)) and all(isinstance(mode, CrossSectionMode) for mode in start_vector):
        total = np.zeros(active_index.size, dtype=np.float64 if real else np.complex128)
        for mode in start_vector:
            if mode.hx.shape != shape:
                raise ValueError(f"start_vector mode shape {mode.hx.shape} differs from the grid {shape}")
            vector = ETA0 * np.concatenate((mode.hx.ravel(), mode.hy.ravel()))[active_index]
            total += _real_aligned(vector) if real else vector
        return total if np.any(total != 0) else None
    vector = np.asarray(start_vector, dtype=np.complex128).ravel()
    if vector.size != active_index.size:
        raise ValueError(f"start_vector needs {active_index.size} entries (info['n_unknowns']), got {vector.size}")
    return _real_aligned(vector) if real else vector


def fill_images(field, layout, x_centred, y_centred):
    """In place: wall ghost (centre-indexed) and beyond-plane (face-indexed) points take their mirror images."""
    for axis, axis_layout, centred in ((0, layout.x, x_centred), (1, layout.y, y_centred)):
        view = np.moveaxis(field, axis, 0)
        if centred:
            if axis_layout.lo_sign is not None:
                view[0] = axis_layout.lo_sign * view[1]
            if axis_layout.hi_sign is not None:
                view[-1] = axis_layout.hi_sign * view[-2]
        elif axis_layout.hi_sign is not None and view.shape[0] >= 3:
            view[-1] = -axis_layout.hi_sign * view[-3]   # face parity = -s (pec faces even, pmc faces odd)


def _pml_fraction(layout, hx, hy):
    """Share of sum |h|^2 dA on PML-stretched h_x / h_y points (1 for a vanishing vector)."""
    weight_x = np.abs(hx) ** 2 * layout.y_face_area
    weight_y = np.abs(hy) ** 2 * layout.x_face_area
    total = float(np.sum(weight_x) + np.sum(weight_y))
    if total <= 0.0:
        return 1.0
    return float(np.sum(weight_x[layout.stretched_hx]) + np.sum(weight_y[layout.stretched_hy])) / total


def to_centres(face_values, axis, periodic, wrap_factor=1.0):
    """Plain mean of each cell's hi and lo face values along axis (yee_grid.lower_face_partner convention; wrap_factor
    = e^{+j k L} on a Bloch axis)."""
    return 0.5 * (face_values + lower_face_partner(face_values, axis, periodic, wrap_factor=wrap_factor))


def _build_mode(system, layout, hx, hy, beta, omega, forward=False):
    """Normalised CrossSectionMode of the full-grid h_x, h_y (nx, ny) at beta: fields, images, 1 W, phase, metrics;
    forward: the sign of beta along which the mode carries power, whatever Im beta (forward_mode)."""
    shape = hx.shape
    hx_flat, hy_flat = hx.ravel(), hy.ravel()
    j_beta, j_k0 = 1j * beta, 1j * system.k0
    hz = (system.dx_h @ (system.mu_x * hx_flat) + system.dy_h @ (system.mu_y * hy_flat)) / (j_beta * system.mu_z)
    fields = {
        'ex': system.inv_exx * (system.dy_e @ hz + j_beta * hy_flat) / j_k0,
        'ey': system.inv_eyy * (-j_beta * hx_flat - system.dx_e @ hz) / j_k0,
        'ez': system.inv_ezz * (system.dx_e @ hy_flat - system.dy_e @ hx_flat) / j_k0,
        'hx': hx_flat / ETA0, 'hy': hy_flat / ETA0, 'hz': hz / ETA0}
    if system.in_plane is not None:
        curl = np.concatenate((system.dy_e @ hz + j_beta * hy_flat, -j_beta * hx_flat - system.dx_e @ hz))
        for name, part in zip(('ex', 'ey'), np.split(system.in_plane @ curl / j_k0, 2)):
            fields[name] = fields[name] + part
    # (x centred, y centred) of each component, for the ghost / beyond-wall images
    centring = {'ex': (False, True), 'ey': (True, False), 'ez': (True, True), 'hx': (True, False),
                'hy': (False, True), 'hz': (False, False)}
    for name in fields:
        fields[name] = np.array(fields[name].reshape(shape), dtype=np.complex128)
        fill_images(fields[name], layout, *centring[name])
    area_x, area_y, mirror = layout.x_face_area, layout.y_face_area, layout.mirror_factor

    def cross_power(conjugate):
        hx_values = np.conj(fields['hx']) if conjugate else fields['hx']
        hy_values = np.conj(fields['hy']) if conjugate else fields['hy']
        return 0.5 * mirror * complex(np.sum(fields['ex'] * hy_values * area_x - fields['ey'] * hx_values * area_y))

    power = cross_power(True).real
    magnitude_scale = 0.5 * mirror * float(np.sum(np.abs(fields['ex'] * fields['hy']) * area_x
                                                  + np.abs(fields['ey'] * fields['hx']) * area_y))
    norm = abs(power) if abs(power) >= _POWER_FLOOR * magnitude_scale else abs(cross_power(False))
    if norm > 0.0:
        scale = 1.0 / math.sqrt(norm)
    else:
        peak_e = max(float(np.max(np.abs(fields[name]))) for name in ('ex', 'ey', 'ez'))
        scale = 1.0 / peak_e if peak_e > 0.0 else 1.0
    energy_x = float(np.sum(np.abs(fields['ex']) ** 2 * area_x))
    energy_y = float(np.sum(np.abs(fields['ey']) ** 2 * area_y))
    reference, reference_area = (fields['ex'], area_x) if energy_x >= energy_y else (fields['ey'], area_y)
    masked = np.where(reference_area > 0.0, reference, 0.0).ravel()
    phase = 1.0
    if np.any(masked != 0):
        peak_value = masked[peak_cell(masked)]
        phase = np.conj(peak_value) / abs(peak_value)
    for name in fields:
        fields[name] *= scale * phase
    wrap_x, wrap_y = system.wrap_factors
    centre_intensity = (np.abs(to_centres(fields['ex'], 0, layout.x.periodic, wrap_x)) ** 2
                        + np.abs(to_centres(fields['ey'], 1, layout.y.periodic, wrap_y)) ** 2
                        + np.abs(fields['ez']) ** 2)
    quartic = float(np.sum(centre_intensity ** 2 * layout.centre_area))
    effective_area = (mirror * float(np.sum(centre_intensity * layout.centre_area)) ** 2 / quartic
                      if quartic > 0.0 else float('nan'))
    transverse_energy = energy_x + energy_y
    mode = CrossSectionMode(
        beta=complex(beta), n_eff=complex(beta / system.k0), omega=float(omega), power=cross_power(True).real,
        te_fraction=energy_x / transverse_energy if transverse_energy > 0.0 else 0.0,
        effective_area=effective_area, pml_fraction=_pml_fraction(layout, hx, hy), x_face_area=area_x,
        y_face_area=area_y, mirror_factor=mirror, **fields)
    return forward_mode(mode, ('ez', 'hx', 'hy')) if forward else mode


def forward_mode(mode, odd_fields):
    """The mode, or its mirror twin along z (beta -> -beta, odd_fields turned: E_t and H_z are even) where it carries its
    power backward. The branch of beta is the decaying one beyond a rounding width (slab_modes._transverse_wavenumber):
    right for a passive guide, but a mode that grows, by a gain medium or the error of a discretised layer, comes out
    running backward."""
    if not mode.power < -0.5:
        return mode
    return replace(mode, beta=-mode.beta, n_eff=-mode.n_eff, power=-mode.power,
                   **{name: -getattr(mode, name) for name in odd_fields})


def solve_cross_section_modes(cell_widths, boundary_config, pml_dx, materials, omega, n_modes, n_eff_guess=None,
                              bend=None, start_vector=None, eigen_solver=None, drop_pml_modes=True, warm_guard=False):
    """CrossSectionSolve of up to n_modes modes found by shift-invert near (k0 n_eff_guess)^2 (default max Re sqrt(eps
    mu)), ranked by descending Re beta^2, PML modes dropped unless drop_pml_modes is False (EME keeps them as
    radiation); cell_widths = (dx_cells, dy_cells) [m], pml_dx = CPML grading cell [m]; bend: None or (radius [m],
    reference_x [m], full-grid x edges, model in BEND_MODELS); eigen_solver: solvers.arpack_shift_invert runtime
    (None = default settings); warm_guard as solve_prepared_modes."""
    unknowns = 2 * len(cell_widths[0]) * len(cell_widths[1])
    problem = prepare_cross_section_modes(cell_widths, boundary_config, pml_dx, materials, omega,
                                          n_eff_guess=n_eff_guess, bend=bend,
                                          check_size=runtime_superlu_sized(eigen_solver, unknowns, symmetric=False))
    return solve_prepared_modes(problem, n_modes, start_vector=start_vector, eigen_solver=eigen_solver,
                                drop_pml_modes=drop_pml_modes, warm_guard=warm_guard)


def prepare_cross_section_modes(cell_widths, boundary_config, pml_dx, materials, omega, n_eff_guess=None, bend=None,
                                check_size=True):
    """CrossSectionProblem of solve_cross_section_modes (assembly, active unknowns, shifted operator) before any factor;
    check_size: the host SuperLU size rule (other factors have their own)."""
    started = time.perf_counter()
    import scipy.sparse
    omega = float(omega)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f"solve_cross_section_modes needs a finite angular frequency omega > 0 [rad/s], got {omega!r}")
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    shape = (dx_cells.size, dy_cells.size)
    if np.shape(materials.eps_zz) != shape:
        raise ValueError(f"materials shape {np.shape(materials.eps_zz)} does not match the {shape[0]} x {shape[1]} "
                         f"cell widths")
    warnings = []
    issue = size_issue_for(*shape) if check_size else None
    if issue is not None:
        if issue[0] == 'error':
            raise ValueError(issue[1])
        warnings.append(issue[1])
    layout = cross_section_layout((dx_cells, dy_cells), boundary_config, pml_dx)
    system = assemble_cross_section((dx_cells, dy_cells), boundary_config, pml_dx, materials, omega, bend, layout)
    active_index = np.flatnonzero(layout.active)
    n_unknowns = int(active_index.size)
    if n_unknowns < 4:
        raise ValueError(f"solve_cross_section_modes: only {n_unknowns} unknowns remain inside the walls")
    a_active = system.a_matrix[active_index][:, active_index]
    b_active = scipy.sparse.diags(system.b_diagonal[active_index], 0, format='csr')
    if system.b_coupling is not None:
        b_active = (b_active + system.b_coupling[active_index][:, active_index]).tocsr()
    guess = _default_index(materials) if n_eff_guess is None else _search_index(n_eff_guess)
    if not (np.isfinite(guess) and guess != 0):
        raise ValueError(f"n_eff_guess must be finite and non-zero, got {n_eff_guess!r}")
    shift = (system.k0 * guess) ** 2 * (1.0 + _SHIFT_RELATIVE_OFFSET)
    above_spectrum = n_eff_guess is None and bend is None and _lossless_positive(system)
    return CrossSectionProblem(omega=omega, system=system, layout=layout, active_index=active_index, shape=shape,
                               operator=(a_active - shift * b_active).tocsr(), b_active=b_active, shift=shift,
                               guess=guess, warnings=tuple(warnings), assembly_seconds=time.perf_counter() - started,
                               default_shift_above_spectrum=above_spectrum)


def _search_index(n_eff_guess):
    """complex index to search near, without the imaginary part of a faint loss (LOSSLESS_TANGENT): it would make a real
    operator complex and moves the search by nothing that counts."""
    guess = complex(n_eff_guess)
    return complex(guess.real) if abs(guess.imag) <= LOSSLESS_TANGENT * abs(guess.real) else guess


def _lossless_positive(system):
    """True when every eps^-1 of the operator is real >= 0 (0 on PEC) and every mu real > 0: beta^2 of the unstretched
    operator real and at most k0^2 max(eps mu), below the default shift. A loss tangent up to LOSSLESS_TANGENT (the
    absorption of transparent materials) moves beta^2 by as little and counts as none here."""
    def transparent(values):
        return bool(np.all(np.abs(values.imag) <= LOSSLESS_TANGENT * np.abs(values.real)))

    return (all(transparent(values) and bool(np.all(values.real >= 0.0))
                for values in (system.inv_exx, system.inv_eyy, system.inv_ezz))
            and all(transparent(values) and bool(np.all(values.real > 0.0))
                    for values in (system.mu_x, system.mu_y, system.mu_z)))


def faint_loss(problem):
    """Whether the operator of a CrossSectionProblem is complex only because of losses below LOSSLESS_TANGENT (no PML,
    no Bloch phase, real shift): its real part is then solved and with_faint_loss adds the losses."""
    system = problem.system
    if not np.any(problem.operator.data.imag) or complex(problem.shift).imag != 0.0:
        return False
    if any(np.iscomplexobj(matrix.data) and np.any(matrix.data.imag)
           for matrix in (system.dx_e, system.dy_e, system.dx_h, system.dy_h)):
        return False
    values = [system.inv_exx, system.inv_eyy, system.inv_ezz, system.mu_x, system.mu_y, system.mu_z]
    if system.in_plane is not None:
        coupling = system.in_plane.data
        if np.max(np.abs(coupling.imag), initial=0.0) > LOSSLESS_TANGENT * np.max(np.abs(coupling.real), initial=0.0):
            return False
    return all(bool(np.all(np.abs(diagonal.imag) <= LOSSLESS_TANGENT * np.abs(diagonal.real))) for diagonal in values)


def factor_operator(problem):
    """(A - shift B to factor, whether it is real): float64 without an imaginary part and under faint_loss, else
    complex128. A real one takes ~1/4 of the LU multiply-adds and half the bytes."""
    real = not np.any(problem.operator.data.imag) or faint_loss(problem)
    return (problem.operator.real if real else problem.operator), real


def with_faint_loss(problem, candidates):
    """The candidates (beta^2, beta, hx, hy) of the real part of a faint_loss problem with the losses in beta^2 to first
    order (faint_loss.first_order_shifts), None when the left vectors fail their check (LEFT_VECTOR_TOLERANCE): then
    only the complex problem will do. The left vectors need no solve: modes are orthogonal under sum (E_a x H_b).z dA
    and E_t = eps^-1 D_t with eps^-1 in B, so y = [-D_y area; D_x area], j beta D_x = Dy^e g - l h_y, -j beta D_y =
    Dx^e g - l h_x (constant factors left out) with g = (Dx^h mxx h_x + Dy^h myy h_y) / mzz."""
    if not candidates:
        return candidates
    system, layout, active = problem.system, problem.layout, problem.active_index
    right = np.stack([np.concatenate((hx.ravel(), hy.ravel())) for _, _, hx, hy in candidates], axis=1).real
    values = np.array([candidate[0].real for candidate in candidates])
    n_grid = right.shape[0] // 2
    hx, hy = right[:n_grid], right[n_grid:]
    gradient = (system.dx_h.real @ (system.mu_x.real[:, None] * hx)
                + system.dy_h.real @ (system.mu_y.real[:, None] * hy)) / system.mu_z.real[:, None]
    left = np.concatenate((layout.y_face_area.ravel()[:, None] * (system.dx_e.real @ gradient - values * hx),
                           layout.x_face_area.ravel()[:, None] * (system.dy_e.real @ gradient - values * hy)))[active]
    right = right[active]
    operator, mass, shift = problem.operator, problem.b_active, problem.shift.real
    image, weighted = operator.T.real @ left, mass.T.real @ left
    defect = np.linalg.norm(image - weighted * (values - shift), axis=0)
    scale = np.linalg.norm(abs(operator.T.real) @ np.abs(left), axis=0)
    if not (np.all(defect <= LEFT_VECTOR_TOLERANCE * scale) and np.all(np.einsum('ij,ij->j', weighted, right) != 0.0)):
        return None
    mass_loss = mass.imag @ right
    # y^T (dA - l dB) x of all pairs (row: left), operator = A - shift B
    change = 1j * (left.T @ (operator.imag @ right + shift * mass_loss) - (left.T @ mass_loss) * values)
    shifts, groups = first_order_shifts(values, left.T @ (mass.real @ right), change)
    fields = [list(candidate[2:]) for candidate in candidates]
    for group, mixing in groups:
        for column, weights in zip(group, mixing.T):
            fields[column] = [sum(weight * candidates[member][part] for weight, member in zip(weights, group))
                              for part in (2, 3)]
    squares = values + shifts
    return [(square, wavenumber, *field) for square, wavenumber, field
            in zip(squares, _transverse_wavenumber(squares), fields)]


def mode_eigen_count(n_modes, n_unknowns=None, narrow=False, keep_pml_modes=False):
    """Eigenpairs one cross-section solve asks ARPACK for (CPU, also the estimators: wide, they cannot see the
    materials): 2 n_modes + 10; narrow (default shift above the spectrum) n_modes + ABOVE_SPECTRUM_EXTRA_EIGENPAIRS, or
    + KEPT_PML_EXTRA_EIGENPAIRS when the PML modes are kept (EME); at most n_unknowns - 2 (None: uncapped)."""
    if narrow:
        extra = KEPT_PML_EXTRA_EIGENPAIRS if keep_pml_modes else ABOVE_SPECTRUM_EXTRA_EIGENPAIRS
    else:
        extra = int(n_modes) + 10
    count = int(n_modes) + extra
    return count if n_unknowns is None else min(count, int(n_unknowns) - 2)


def _rank_order(values, k0):
    """Candidate order of descending Re beta^2 (ties to _RANK_DECIMALS of beta^2 / k0^2 by descending Im), as
    slab_modes: Re n_eff would let evanescent modes outrank weakly guided ones."""
    return np.lexsort((-values.imag, -np.round(values.real / k0 ** 2, _RANK_DECIMALS)))


def _kept_pml_near_cut(candidates, shift, n_modes, k0):
    """S3 guard of a narrow solve that keeps its PML modes on a stretched cross-section: True when fewer than n_modes
    came back or the n_modes-th ranked one lies near the converged disk edge (KEPT_PML_CUT_FRACTION)."""
    if len(candidates) < int(n_modes):
        return True
    values = np.array([candidate[0] for candidate in candidates], dtype=np.complex128)
    radius = float(np.max(np.abs(values - shift)))
    nth = values[_rank_order(values, k0)[int(n_modes) - 1]]
    return float(np.real(shift) - nth.real) > KEPT_PML_CUT_FRACTION * radius


def _pml_grams(layout, active_index):
    """share_grams of solvers.wanted_pairs: vectors (n, k) on the active unknowns -> their (k, k) matrices of sum
    |h|^2 dA on the PML-stretched points and on all points (the diagonal ratio is _pml_fraction)."""
    weight = np.sqrt(np.concatenate((layout.y_face_area.ravel(), layout.x_face_area.ravel()))[active_index])
    stretched = np.concatenate((layout.stretched_hx.ravel(), layout.stretched_hy.ravel()))[active_index]

    def grams(vectors):
        weighted = weight[:, None] * vectors
        outside, inside = weighted[stretched], weighted[~stretched]
        outside = np.conj(outside.T) @ outside
        return outside, outside + np.conj(inside.T) @ inside
    return grams


def solve_prepared_modes(problem, n_modes, start_vector=None, eigen_solver=None, drop_pml_modes=True,
                         factorization=None, tolerance_floor=0.0, warm_guard=False, n_required=None, n_extra=0,
                         targeted=False, perturb_loss=True):
    """CrossSectionSolve of a CrossSectionProblem (solve_cross_section_modes' ranking and PML rule) on `factorization`
    of problem.operator (solve_host, host_bytes, description: e.g. a line-block factor; None = the eigen solver's own:
    SuperLU, cuDSS, MUMPS / PARDISO); ARPACK at machine precision or tolerance_floor (E3: MODE_ARPACK_TOLERANCE_FLOOR),
    at least PML_ARPACK_TOLERANCE_FLOOR on a cross-section with CPML when PML modes are dropped or targeted; warm_guard:
    a random share joins the start vector (E5); n_required: non-PML candidates below which a narrow CPML solve widens
    (None: n_modes; the widening resumes the narrow Krylov decomposition where the device Krylov-Schur ran it);
    n_extra: modes returned beyond n_modes when the search found them (it is sized by n_modes alone);
    targeted: the shift sits at known modes (mode_group_indices): exactly n_modes eigenpairs, PML modes kept, no
    widening; perturb_loss: a faint_loss problem on an own factor is solved without its losses, which with_faint_loss
    adds (False: the complex problem itself)."""
    if isinstance(n_modes, bool) or not isinstance(n_modes, (int, np.integer)) or n_modes < 1:
        raise ValueError(f"n_modes must be an integer >= 1, got {n_modes!r}")
    drop_pml_modes = drop_pml_modes and not targeted   # targeted: overlap tracking judges the pairs, not the PML rule
    started = time.perf_counter()
    eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
    system, layout, active_index, shape = problem.system, problem.layout, problem.active_index, problem.shape
    omega, shift, guess, b_active = problem.omega, problem.shift, problem.guess, problem.b_active
    n_unknowns = int(active_index.size)
    warnings = list(problem.warnings)
    own_factor = factorization is None
    real_operator = False
    if own_factor:   # host SuperLU, or the eigen solver's cuDSS factorization (description)
        # a real operator (walls, lossless or nearly so, no PML stretch / Bloch phase, real shift): a float64 factor;
        # host ARPACK then runs real (E1: dnaupd, one real solve per application)
        operator, real_operator = factor_operator(problem)
        if real_operator and not perturb_loss:
            operator, real_operator = problem.operator, not np.any(problem.operator.data.imag)
        factorization = eigen_solver.factorize_host(operator, real=real_operator)
    faint = real_operator and bool(np.any(problem.operator.data.imag))
    factor_kind = getattr(factorization, 'description', 'SuperLU' if own_factor else 'external')
    factorized = time.perf_counter()
    initial = _start_vector(start_vector, active_index, shape, real=real_operator)
    if initial is not None and warm_guard:
        initial = guarded_start_vector(initial, _START_VECTOR_SEED, real=real_operator)
    if initial is None:   # deterministic (reproducible solves and run times), not ARPACK's process-wide random state
        random = np.random.default_rng(_START_VECTOR_SEED)
        initial = (random.standard_normal(n_unknowns) if real_operator
                   else random.standard_normal(n_unknowns) + 1j * random.standard_normal(n_unknowns))
    stretched = bool(layout.stretched_hx.any() or layout.stretched_hy.any())
    pml_clusters = drop_pml_modes and stretched
    b_values = b_active.diagonal()   # B x as one elementwise product (same values as the diagonal CSR product)
    b_coupled = None if system.b_coupling is None else b_active   # off-diagonal permittivity: B is no diagonal
    if real_operator:
        b_values = np.ascontiguousarray(b_values.real)   # B real when A - shift B is (shift real)
        b_coupled = None if b_coupled is None else b_coupled.real
    device_matvec = device_factor_matvec(factorization, b_active.real if faint else b_active)
    floor = max(float(tolerance_floor), PML_ARPACK_TOLERANCE_FLOOR if stretched and (pml_clusters or targeted) else 0.0)

    wide = mode_eigen_count(n_modes, n_unknowns)
    judged = (pml_clusters and not real_operator
              and judged_mode_search(n_unknowns, wide, device_matvec is not None, eigen_solver.subspace_size))

    def matvec(vector):
        vector = np.ravel(vector)
        return factorization.solve_host(b_values * vector if b_coupled is None else b_coupled @ vector)

    reach = 0.0   # smallest |theta| of the last search: every eigenvalue within 1 / reach of the shift was seen

    def found_modes(theta, vectors):
        """(candidates (beta^2, beta, hx, hy), PML modes dropped) of Ritz pairs."""
        theta = np.asarray(theta, dtype=np.complex128)
        usable = np.isfinite(theta) & (np.abs(theta) > _THETA_FLOOR * float(np.max(np.abs(theta), initial=0.0)))
        beta_squared = shift + 1.0 / theta[usable]
        beta = _transverse_wavenumber(beta_squared)
        vectors = np.asarray(vectors)[:, usable]
        found, n_dropped = [], 0
        n_grid = shape[0] * shape[1]
        for column in range(beta.size):
            if beta[column] == 0:
                continue
            full = np.zeros(2 * n_grid, dtype=np.complex128)
            full[active_index] = vectors[:, column]
            hx, hy = full[:n_grid].reshape(shape), full[n_grid:].reshape(shape)
            if drop_pml_modes and _pml_fraction(layout, hx, hy) > _PML_MODE_FRACTION:
                n_dropped += 1
                continue
            found.append((beta_squared[column], beta[column], hx, hy))
        return found, n_dropped

    def candidates_of(n_wanted, resume=None, wider_basis=0):
        """(*found_modes, applications, converged, eigenvalues found, Krylov-Schur state or None); plain eigs unless a
        widening may follow (eigs_resumable)."""
        options = dict(tolerance_floor=floor, default_basis=mode_default_basis(n_wanted, pml_clusters),
                       device_matvec=device_matvec, real=real_operator)
        if wider_basis:   # a gpu runtime: the device Krylov-Schur, its rows reserved for the wide basis
            theta, vectors, applications, converged, state = eigen_solver.eigs_resumable(
                matvec, n_unknowns, n_wanted, initial, resume=resume, wider_basis=wider_basis, **options)
        else:   # a gpu runtime: the device Krylov-Schur
            theta, vectors, applications, converged = eigen_solver.eigs(matvec, n_unknowns, n_wanted, initial,
                                                                        **options)
            state = None
        nonlocal reach
        reach = float(np.min(np.abs(theta), initial=math.inf))
        return *found_modes(theta, vectors), applications, converged, int(np.size(theta)), state

    if targeted:   # one pass of scipy's basis: the tracked modes dominate theta by ~|beta^2 - beta_other^2| / |d beta^2|
        n_wanted = min(int(n_modes), n_unknowns - 2)
        candidates, n_pml_dropped, applications, converged, n_converged, _ = candidates_of(n_wanted)
    elif judged:
        k0 = system.k0
        found = search_answer(
            eigen_solver, matvec, initial, int(n_modes) + int(n_extra),
            lambda theta: np.real(shift + 1.0 / theta) / k0 ** 2, lambda theta: 1.0 / (np.abs(theta) * k0) ** 2,
            _pml_grams(layout, active_index), wide,
            narrow=mode_eigen_count(n_modes, n_unknowns, problem.default_shift_above_spectrum),
            n_required=int(n_modes if n_required is None else n_required), tolerance=max(eigen_solver.tolerance, floor),
            share_limit=_PML_MODE_FRACTION, rank_gap=_SPLIT_DEGENERATE_GAP, basis_of=pml_basis,
            seed=_START_VECTOR_SEED + 1)
        n_wanted, n_pml_dropped, applications = found.n_wanted, found.n_outside, found.applications
        reach = found.reach
        converged, n_converged = found.settled, found.n_accurate
        candidates, _ = found_modes(found.theta, found.vectors)
    else:
        # narrow: the default shift above the spectrum (em_modes n + 4, EME keeping its PML modes n + 6; estimators:
        # wide); a CPML narrow solve may widen, so its route and basis rows are those of the wide basis (resumed)
        # n_extra never sizes the search: a wider basis would not fit the pool block the main solve freed (both held)
        narrow = problem.default_shift_above_spectrum
        required = int(n_modes if n_required is None else n_required)
        n_wanted = mode_eigen_count(n_modes, n_unknowns, narrow, keep_pml_modes=not drop_pml_modes)
        may_widen = n_wanted < wide and stretched
        wide_basis = (arnoldi_basis_size(wide, n_unknowns, eigen_solver.subspace_size,
                                         mode_default_basis(wide, pml_clusters)) if may_widen else 0)
        candidates, n_pml_dropped, applications, converged, n_converged, state = candidates_of(n_wanted,
                                                                                              wider_basis=wide_basis)
        if may_widen and (
                len(candidates) < required if drop_pml_modes   # PML modes took the narrow slots
                else _kept_pml_near_cut(candidates, shift, n_modes, system.k0)):   # S3: a PML mode beyond the cut
            n_wanted = wide
            candidates, n_pml_dropped, wide_applications, converged, n_converged, _ = candidates_of(
                n_wanted, resume=state, wider_basis=wide_basis)
            applications += wide_applications
        del state   # the narrow decomposition (device rows) before the modes are built
    if not converged:
        warnings.append(f'the search converged {n_converged} of {n_wanted} eigenvalues near n_eff = {guess:.6g}; modes '
                        f'may be missing (set the effective index guess near the wanted mode)')
    if faint:   # the wanted ones (a degenerate partner may follow them): the last of a search are not converged
        ranked = _rank_order(np.array([candidate[0] for candidate in candidates], dtype=np.complex128), system.k0)
        wanted = ranked[:int(n_modes) + int(n_extra) + 1]
        lossy = with_faint_loss(problem, [candidates[index] for index in wanted])
        if lossy is None:
            return solve_prepared_modes(problem, n_modes, start_vector=start_vector, eigen_solver=eigen_solver,
                                        drop_pml_modes=drop_pml_modes, tolerance_floor=tolerance_floor,
                                        warm_guard=warm_guard, n_required=n_required, n_extra=n_extra,
                                        targeted=targeted, perturb_loss=False)
        candidates = lossy
    eigen_done = time.perf_counter()
    values = np.array([candidate[0] for candidate in candidates], dtype=np.complex128)
    ranked = _rank_order(values, system.k0)
    n_returned = int(n_modes) + int(n_extra)
    order = ranked[:n_returned]
    if len(ranked) > n_returned:   # the cut splits a degenerate pair: the kept partner is an arbitrary combination
        kept, cut = values[ranked[n_returned - 1]], values[ranked[n_returned]]
        if abs(kept - cut) <= _SPLIT_DEGENERATE_GAP * max(abs(kept), abs(cut)):
            warnings.append(f'mode {n_returned} is degenerate with mode {n_returned + 1} (n_eff '
                            f'{np.sqrt(complex(kept)) / system.k0:.6g}): n_modes cuts the pair, so the kept mode is '
                            f'an arbitrary mix of the two; raise n_modes by one')
    modes = [_build_mode(system, layout, candidates[index][2], candidates[index][3], candidates[index][1], omega,
                         forward=drop_pml_modes or targeted) for index in order]
    finished = time.perf_counter()
    info = {'n_unknowns': n_unknowns, 'factor_host_bytes': factorization.host_bytes or 0,
            'assembly_seconds': problem.assembly_seconds, 'factor_seconds': factorized - started,
            'eigen_seconds': eigen_done - factorized, 'seconds': problem.assembly_seconds + finished - started,
            'operator_applications': applications, 'eigenvalues_requested': n_wanted,
            'eigenvalues_converged': n_converged, 'pml_modes_dropped': n_pml_dropped,
            'shift_index': guess, 'shift': complex(shift), 'search_radius': 1.0 / max(reach, 1e-300), 'omega': omega,
            'factor_kind': factor_kind, 'arnoldi': eigen_solver.last_arnoldi,
            'warnings': warnings}
    return CrossSectionSolve(modes=modes, info=info)


def mode_default_basis(n_wanted, pml_clusters):
    """Arnoldi default_basis of a cross-section mode solve (CPU, also the estimators): PML_ARNOLDI_BASIS_PER_WANTED x
    n_wanted when PML modes are dropped on a CPML cross-section, else 0 (scipy's)."""
    return PML_ARNOLDI_BASIS_PER_WANTED * int(n_wanted) if pml_clusters else 0


def pml_basis(n_wanted):
    """mode_default_basis of a CPML cross-section whose PML modes are dropped."""
    return mode_default_basis(n_wanted, True)


def judged_mode_search(n_unknowns, n_wanted, on_device, subspace_size=0) -> bool:
    """Whether the search of a cross-section whose PML modes are dropped stops once the wanted modes are accurate and
    complete (solvers/wanted_pairs), not when all n_wanted pairs of the PML cluster are; on the host, also on a gpu
    runtime. A cuDSS factor (on_device) keeps the device search of all pairs. Fem_modes and the estimators too."""
    return (JUDGED_MODE_SEARCH and not on_device
            and judged_search_fits(n_unknowns, n_wanted, pml_basis(n_wanted), subspace_size))


def cpml_cross_section(settings_values):
    """True when an em_modes settings dict puts a cpml on any outer face (estimators: mode_default_basis)."""
    return any(settings_values.get(f'bc_{face}') == 'cpml' for face in FACES)


def line_block_layout(problem):
    """solvers.line_block LineBlockLayout of a problem's active [h_x; h_y] unknowns: blocks = grid rows j (block_axis
    0, x inside) or columns i (1); the periodic axis inside the blocks, else the cheaper n_blocks b^3; ValueError with
    two periodic axes (a wrap along the line axis is not block-tridiagonal)."""
    from ...solvers.line_block import LineBlockLayout
    nx, ny = problem.shape
    if problem.system.b_coupling is not None:
        raise ValueError('the line_block shifted solver has no off-diagonal permittivity; use the sparse_direct solver')
    column, row = np.divmod(problem.active_index % (nx * ny), ny)   # i (x), j (y) of every active unknown
    axis = line_block_axis(nx, ny, problem.layout.x.periodic, problem.layout.y.periodic)
    return LineBlockLayout(row if axis == 0 else column, block_axis=axis)


def line_block_axis(nx, ny, periodic_x, periodic_y):
    """Grid axis inside a cross-section line block: the periodic one, else the cheaper n_blocks b^3 (b = 2 x the cells
    across); ValueError for two periodic axes (CPU, also the estimators)."""
    if periodic_x and periodic_y:
        raise ValueError(LINE_BLOCK_BOTH_PERIODIC_TEXT)
    if periodic_x != periodic_y:
        return 0 if periodic_x else 1
    return 0 if ny * float(nx) ** 3 < nx * float(ny) ** 3 else 1


def line_block_bytes(nx, ny, periodic_x, periodic_y, precision, n_operators=1):
    """Device bytes of a factorize_operators batch of n_operators cross-section shift-invert operators (2 unknowns per
    cell, ~9 CSR entries per row; CPU, the memory estimate; two periodic axes: the cheaper axis)."""
    from ...solvers.line_block import operator_shift_bytes, shift_bytes
    nx, ny = int(nx), int(ny)
    axis = 1 if periodic_x and periodic_y else line_block_axis(nx, ny, periodic_x, periodic_y)
    n_blocks, block_size = (ny, 2 * nx) if axis == 0 else (nx, 2 * ny)
    n_unknowns = 2 * nx * ny
    per_operator = (operator_shift_bytes(n_blocks, block_size, n_unknowns, 9 * n_unknowns, precision)
                    + shift_bytes(n_blocks, block_size, n_unknowns, 1, precision, kept=True))
    return int(n_operators) * per_operator


def centre_fields(mode, periodic_x, periodic_y, wrap_factors=(1.0, 1.0)):
    """Dict ex, ey, ez, hx, hy, hz of the mode collocated to the cell centres (plain face means, complex128 (nx, ny));
    wrap_factors = bloch_wrap_factors of a Bloch mode."""
    wrap_x, wrap_y = wrap_factors
    return {'ex': to_centres(mode.ex, 0, periodic_x, wrap_x), 'ey': to_centres(mode.ey, 1, periodic_y, wrap_y),
            'ez': np.array(mode.ez, copy=True), 'hx': to_centres(mode.hx, 1, periodic_y, wrap_y),
            'hy': to_centres(mode.hy, 0, periodic_x, wrap_x),
            'hz': to_centres(to_centres(mode.hz, 0, periodic_x, wrap_x), 1, periodic_y, wrap_y)}


def nonreciprocal_shift(mode, point_materials, gyration_x=None, gyration_y=None, wrap_factors=(1.0, 1.0)):
    """beta_forward - beta_backward [rad/m] of a mode to first order in the gyration of a transverse magnetisation
    (gyration_x / gyration_y: float (nx, ny) cell arrays or None; eps_yz = j g_x, eps_zx = j g_y, exp(j omega t - j
    beta z)): -(omega eps0 / P) sum [g_x Im(conj(E_y) E_z) + g_y Im(conj(E_z) E_x)] dA over the cell centres, P the
    mode's power; mirror images counted by mirror_factor; point_materials = the solve's ModePointMaterials (the normal
    E_x / E_y reach the centres as D / eps: second order at interfaces); NaN for an evanescent mode (|P| < 1e-3 W)."""
    # Perturbation (Mizumoto / Shintaku): d beta = omega eps0 integral E* . d eps E dA / (4 P). The backward mode of the
    # unperturbed guide has the same E_t and -E_z, so the E_t-E_z cross terms of the antisymmetric j g entries flip:
    # E* . d eps E = j g_x (E_y* E_z - E_z* E_y) + j g_y (E_z* E_x - E_x* E_z) = -2 g_x Im(E_y* E_z) - 2 g_y Im(E_z* E_x)
    # (+ the E_x-E_y term of g_z, equal in both directions), and beta_f - beta_b = 2 d beta_f. E_x / E_y are normal to
    # the x / y interfaces: a plain face mean of E would be first order there, the mean of D = eps_face E over the
    # cell's eps is second order.
    if abs(mode.power) < 1e-3:
        return math.nan
    wrap_x, wrap_y = wrap_factors
    layout = point_materials.layout
    integrand = np.zeros(mode.ez.shape, dtype=np.float64)
    if gyration_x is not None:
        ey = (to_centres(point_materials.eps_y_faces * mode.ey, 1, layout.y.periodic, wrap_y)
              / point_materials.cell_eps_yy)
        integrand += np.asarray(gyration_x, dtype=np.float64) * np.imag(np.conj(ey) * mode.ez)
    if gyration_y is not None:
        ex = (to_centres(point_materials.eps_x_faces * mode.ex, 0, layout.x.periodic, wrap_x)
              / point_materials.cell_eps_xx)
        integrand += np.asarray(gyration_y, dtype=np.float64) * np.imag(np.conj(mode.ez) * ex)
    total = mode.mirror_factor * float(np.sum(integrand * layout.centre_area))
    return 0.0 if total == 0.0 else -float(mode.omega) * EPS0 * total / mode.power


def mode_overlap(mode_a, mode_b):
    """|c_ab c_ba| / |c_aa c_bb| with c_ab = 1/2 sum (E_a x H_b*).z dA: 1 for a mode with itself, ~0 between distinct
    lossless modes (power orthogonality), the power coupling fraction of normalised modes."""
    if mode_a.ex.shape != mode_b.ex.shape:
        raise ValueError(f"mode_overlap: grids differ ({mode_a.ex.shape} vs {mode_b.ex.shape})")
    area_x, area_y = mode_a.x_face_area, mode_a.y_face_area

    def cross(first, second):
        return complex(np.sum(first.ex * np.conj(second.hy) * area_x - first.ey * np.conj(second.hx) * area_y))

    denominator = abs(cross(mode_a, mode_a) * cross(mode_b, mode_b))
    if denominator == 0.0:
        return 0.0
    return abs(cross(mode_a, mode_b) * cross(mode_b, mode_a)) / denominator


def reshifted_problem(problem, n_eff_guess):
    """The CrossSectionProblem shifted to (k0 n_eff_guess)^2 (1 + _SHIFT_RELATIVE_OFFSET) on the same assembly: A - shift
    B + (old - new shift) B on the operator's pattern (B is diagonal; explicit zeros kept, so a kept ordering matches)."""
    guess = _search_index(n_eff_guess)
    if not (np.isfinite(guess) and guess != 0):
        raise ValueError(f"n_eff_guess must be finite and non-zero, got {n_eff_guess!r}")
    shift = (problem.system.k0 * guess) ** 2 * (1.0 + _SHIFT_RELATIVE_OFFSET)
    operator = pattern_combination([problem.operator, problem.b_active], [1.0, problem.shift - shift])
    return replace(problem, operator=operator, shift=shift, guess=guess, default_shift_above_spectrum=False)


def group_shift_clusters(modes):
    """Index lists of tracked modes sharing one targeted shift: in descending Re beta^2, a mode joins the current cluster
    while |beta^2 - beta_first^2| <= GROUP_SHIFT_CLUSTER |beta_first^2| (CPU)."""
    squared = [complex(mode.beta) ** 2 for mode in modes]
    clusters = []
    for index in sorted(range(len(modes)), key=lambda position: -squared[position].real):
        if clusters and abs(squared[index] - squared[clusters[-1][0]]) <= GROUP_SHIFT_CLUSTER * abs(
                squared[clusters[-1][0]]):
            clusters[-1].append(index)
        else:
            clusters.append([index])
    return clusters


def group_targeted(n_shifts, main_applications):
    """True when a targeted group-index step of n_shifts shifts (GROUP_FACTOR_APPLICATIONS + GROUP_TARGETED_APPLICATIONS
    each) costs fewer applications than main_applications, the main solve's count (None: always); CPU, estimators."""
    if main_applications is None:
        return True
    return int(n_shifts) * (GROUP_FACTOR_APPLICATIONS + GROUP_TARGETED_APPLICATIONS) < float(main_applications)


def tracked_betas(modes, omega, steps, full_search, targeted_search=None, lost_text='n_group NaN'):
    """(betas, solve infos, warnings): betas[s][m] = beta of modes[m] followed by mode_overlap (>= _GROUP_MIN_OVERLAP,
    else NaN plus a warning ending in lost_text) among the candidates at omega (1 + steps[s]); targeted_search(
    shifted_omega) -> iterable of (mode indices, CrossSectionSolve) first when given, full_search(shifted_omega) ->
    CrossSectionSolve for the modes still missing. Duck-typed modes (FEMMode too: mode_overlap attributes, beta, n_eff);
    CPU."""
    modes = list(modes)
    omega = float(omega)
    all_betas, solve_infos, warnings = [], [], []
    for step in steps:
        shifted_omega = omega * (1.0 + float(step))
        betas = [None] * len(modes)
        best_overlaps = [0.0] * len(modes)

        def track(indices, candidates):
            for index in indices:
                overlaps = [mode_overlap(modes[index], candidate) for candidate in candidates]
                best = int(np.argmax(overlaps)) if overlaps else -1
                if best >= 0 and overlaps[best] >= _GROUP_MIN_OVERLAP:
                    betas[index] = candidates[best].beta
                best_overlaps[index] = max(best_overlaps[index], max(overlaps, default=0.0))

        if targeted_search is not None:
            for indices, solve in targeted_search(shifted_omega):
                solve_infos.append(solve.info)
                track(indices, solve.modes)
        missing = [index for index, beta in enumerate(betas) if beta is None]
        if missing:   # not targeted, or a targeted shift missed a mode: the full search for the rest
            solve = full_search(shifted_omega)
            solve_infos.append(solve.info)
            track(missing, solve.modes)
        for index, mode in enumerate(modes):
            if betas[index] is None:
                warnings.append(f'mode {index + 1} (n_eff = {mode.n_eff:.6g}) not tracked at omega x {1 + step:g} '
                                f'(best overlap {best_overlaps[index]:.3g} < {_GROUP_MIN_OVERLAP}): {lost_text}')
                betas[index] = complex(float('nan'), float('nan'))
        all_betas.append(betas)
    return all_betas, solve_infos, warnings


def mode_step_betas(cell_widths, boundary_config, pml_dx, materials_at, omega, modes, steps, n_eff_guess=None,
                    bend=None, n_modes=None, eigen_solver=None, solve_at=None, prepare_at=None, targeted=True,
                    main_applications=None, lost_text='n_group NaN'):
    """(betas, info) of modes followed to omega (1 + step) per step (tracked_betas: betas[s][m], NaN where lost; info
    'solves', 'warnings', 'targeted'). Per step, when targeted and group_targeted(clusters, main_applications): one
    targeted solve per group_shift_clusters cluster on prepare_at(omega) -> CrossSectionProblem (default:
    prepare_cross_section_modes of materials_at(omega) -> CrossSectionMaterials), reshifted to the cluster's first
    n_eff; modes it misses, or every mode otherwise, come from the full search solve_at(omega, n_modes, start_vector,
    n_required, n_extra) -> CrossSectionSolve (default solve_prepared_modes; ModePhysics: line-block batches) sized by
    n_modes (the main solve's, so its basis rows fit the pool block that solve freed; None: len(modes)) with
    _GROUP_EXTRA_MODES more returned, the modes as v0, widened only below len(modes) candidates. The group index takes
    the steps (+-GROUP_RELATIVE_STEP), em_modes' dispersion mode_dispersion.DISPERSION_STEP_MULTIPLES x its step."""
    modes = list(modes)
    if not modes:
        return [[] for _ in steps], {'solves': [], 'warnings': [], 'targeted': False}
    n_solve = len(modes) if n_modes is None else max(len(modes), int(n_modes))
    if prepare_at is None:
        def prepare_at(shifted_omega):
            return prepare_cross_section_modes(cell_widths, boundary_config, pml_dx, materials_at(shifted_omega),
                                               shifted_omega, n_eff_guess=n_eff_guess, bend=bend)
    if solve_at is None:
        def solve_at(shifted_omega, count, start_vector, n_required, n_extra):
            return solve_prepared_modes(prepare_at(shifted_omega), count, start_vector=start_vector,
                                        eigen_solver=eigen_solver, n_required=n_required, n_extra=n_extra)
    clusters = group_shift_clusters(modes)
    targeted = bool(targeted) and group_targeted(len(clusters), main_applications)

    def targeted_search(shifted_omega):   # one assembly per step, released when the generator ends
        problem = prepare_at(shifted_omega)
        for cluster in clusters:
            yield cluster, solve_prepared_modes(reshifted_problem(problem, modes[cluster[0]].n_eff), len(cluster),
                                                start_vector=[modes[index] for index in cluster],
                                                eigen_solver=eigen_solver, targeted=True)

    betas, solve_infos, warnings = tracked_betas(
        modes, omega, steps,
        lambda shifted_omega: solve_at(shifted_omega, n_solve, modes, len(modes), _GROUP_EXTRA_MODES),
        targeted_search=targeted_search if targeted else None, lost_text=lost_text)
    return betas, {'solves': solve_infos, 'warnings': warnings, 'targeted': targeted}


def mode_group_indices(cell_widths, boundary_config, pml_dx, materials_at, omega, modes, n_eff_guess=None, bend=None,
                       relative_step=GROUP_RELATIVE_STEP, n_modes=None, eigen_solver=None, solve_at=None,
                       prepare_at=None, targeted=True, main_applications=None):
    """(copies of modes with n_group = C0 d beta / d omega, info): central difference over omega (1 +- step), every
    mode tracked by mode_overlap (NaN below 0.9) through mode_step_betas (targeted / full searches as there)."""
    relative_step = float(relative_step)
    if not 0.0 < relative_step < 1.0:
        raise ValueError(f"relative_step must be in (0, 1), got {relative_step!r}")
    modes = list(modes)
    if not modes:
        return [], {'solves': [], 'warnings': []}
    omega = float(omega)
    (betas_plus, betas_minus), info = mode_step_betas(
        cell_widths, boundary_config, pml_dx, materials_at, omega, modes, (relative_step, -relative_step),
        n_eff_guess=n_eff_guess, bend=bend, n_modes=n_modes, eigen_solver=eigen_solver, solve_at=solve_at,
        prepare_at=prepare_at, targeted=targeted, main_applications=main_applications)
    with_group = [replace(mode, n_group=complex(C0 * (beta_plus - beta_minus) / (2.0 * relative_step * omega)))
                  for mode, beta_plus, beta_minus in zip(modes, betas_plus, betas_minus)]
    return with_group, info
