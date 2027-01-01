"""A6 eigenfrequency solve of an assembled FDFD system (host numpy / scipy; with an own cuDSS factor the operator
applications and the Krylov-Schur basis run on the GPU, cupy inside the solver): shift-invert Arnoldi about the target
omega; dispersion and the PML stretch are frozen at the target, so resonances are accurate only near it."""
# Eigenproblem, dimension-free (2D FDFD cells, 3D em_fdfd_3d E faces): the operator assembled at the target omega_t
# is A = L + k_t^2 M on the caller's flat unknowns, k = omega / C0: L = the negated curl-curl part (face weights, image
# folds, PML stretch, all at omega_t), M = the complex mass diagonal at omega_t (eps, or mu for hz; sigma_e, poles),
# 0 on pinned identity rows (2D PEC / outermost wall cells), or a sparse mass matrix (tetrahedral Nedelec, em3d fem3d:
# _PencilMass; then the PML share splits Re(conj(u) W u) by rows). A resonance solves L u = -k^2 M u. With B = -M,
# (A^-1 B) u = theta u, theta = 1 / (k^2 - k_t^2) ('shift_invert'): ARPACK's largest |theta| are the k^2 nearest k_t^2;
# pinned unknowns give theta = 0 and are dropped. A curl-curl operator without identity rows (3D) has a gradient null
# space at k = 0 (theta = -1 / k_t^2, one per cell), which plain shift-invert ranks ahead of every k > sqrt(2) k_t:
# 'squared_cayley' (the BOR map, squared_cayley_roots) sends it to 0. omega = C0 sqrt(k^2), principal branch. In
# exp(+j omega t) a decaying (lossy or radiating) resonance has Im omega > 0 and Q = Re omega / (2 Im omega). Because M
# and the stretch belong to omega_t, the problem is linear in k^2 only by freezing them: exact for non-dispersive,
# PML-free models, otherwise accurate to first order in |omega / omega_t - 1|. An own factor shifts the spectral
# parameter only, k_t^2 -> sigma = k_t^2 (1 + SHIFT_RELATIVE_OFFSET) with A + (sigma - k_t^2) M (M, L stay frozen at
# omega_t: the same resonances), so a target on a lossless resonance is not singular; a caller's factorization (line
# block of A) keeps sigma = k_t^2. The size rule of the host factor is the caller's (its warnings join the solve's).
# Region energy fraction (as fem.harmonic_resonances): in_region flags the unknowns of a region
# (a resonance_table selection: cells, or the free dofs of its elements, element_region_rows); region_fraction = the
# in_region share of the per-row energies (the PML-share split), NaN without a region; below min_region_fraction the
# resonance is dropped like a PML mode (widenings count it), so table rows and snapshots stay numbered alike.
# Completeness. The n_wanted pairs of a pass hold every mode with |theta| > theta_min, their smallest |theta|, but the
# returned list is ranked by |omega - omega_t|: a mode nearer than the farthest one returned (distance R) can be absent.
# shift_invert ranks by |k^2 - k_t^2|, largest in the disc |omega - omega_t| < R at omega_t + R: only when PML modes use
# up the n_resonances + 10 spare pairs can a mode above omega_t be absent, and a warning says so (_high_edge).
# squared_cayley: |theta| = 1 / (4 |sinh ln(omega / omega_s)|^2) ranks by |ln omega| and is smallest in the disc at
# omega_t - R: nothing is missing when |theta(omega_t - R)| >= theta_min. Else, unless the pairs reach below
# LOW_SEARCH_FLOOR omega_t, a second search on a factor at the geometric mean of the gap (_low_gap) collects the rest:
# its pairs hold the gap as soon as one of them lies outside it. The first factor is freed before (never two), the
# pencil stays frozen at omega_t, and the few pairs beside the n kept vectors stay below the vectors of the first pass
# (memory estimates book one search for both cases).
# Accuracy of Q. Im omega of a high Q is a difference near the round-off of the solve. _decay_floors estimates the error
# of k^2 of each listed pair (mu = k_t^2 - k^2, r = A u - mu M u, left vector y: y^T A = mu y^T M) as the sum of
# - the first order |y^T r| / |y^T M u|; y = D u where D A is complex symmetric (then exact), else (Bloch phase,
#   gyration) conj(u) W: exact for a lossless pencil, right to the PML share for a high Q. A Rayleigh polish leaves 0;
# - polished pairs: the second order, sum over the other pairs i of the pass of c_i^2 / |mu - mu_i|, c_i the share of r
#   along pair i, plus the rest of r^2 over the distance to the pairs that were not found; if that leaves the decay
#   unresolved, the rest is r^T D (A - sigma M)^-1 r by one solve with the factor (far smaller for a rough residual);
# - the round-off of A, M and the products: eps x |y| (2 |diag A| + |mu diag M|) |u| summed as independent errors.
# FLOOR_SAFETY x this, as Im omega, is the floor: |Im omega| below it, of either sign, gives q_factor = q_limit = Re
# omega / (2 floor), a lower bound. A lossless pencil (_lossless_pencil, from the values) has a real spectrum: Q = inf.
# Closed form of a lossy cavity: em_q_floor. On disks of Q 1e1 to 1e16 against the same pencils solved in long double,
# the floor was 7 to 3e4 times the true error. Not in the floor, since no solve on one mesh knows them:
# the reflection of the absorbing layer, the mesh, outlines drawn as staircases or polygons.
import functools
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from ...core import run_log
from ...core.constants import C0
from ...core.gpu_memory import format_bytes
from ...core.run_log import modes_text
from ...core.solve_method import WidestSearch
from ...solvers.arpack_shift_invert import (LDLT_FACTORIZATIONS, ArpackShiftInvertSolver, arnoldi_basis_size,
                                            device_arnoldi_fits, mass_sizes)
from ...solvers.cudss_factor import is_cudss_factor
from ...solvers.device_matrices import host_product
from ...solvers.host_direct import is_host_direct_factor, library_solve_text
from .resonance_shifts import (FAR_FROM_SETTING, covered_fraction, covered_range, search_note, search_text,
                               wavelength_text)

PML_RESONANCE_FRACTION = 0.5    # resonances with a larger share of the |u|^2 energy weights in PML cells are dropped
PML_WARN_FRACTION = 1e-2        # a mode that is used (port, coupling) with a larger energy share in the PML warns
RESONANCE_TABLE_COLUMNS = ('resonance_number', 'wavelength', 'frequency', 'frequency_imag', 'q_factor', 'pml_fraction')
RESONANCE_TABLE_UNITS = ('1', 'm', 'Hz', 'Hz', '1', '1')
REGION_COLUMN = ('region_energy_fraction', '1')   # (name, unit) appended to the table when the solve had a region
Q_LIMIT_COLUMN = ('q_limit', '1')     # last one where a q_factor is a lower bound (with_q_limits)
SPECTRAL_MAPS = ('shift_invert', 'squared_cayley')
STATIC_RELATIVE_K2 = 1e-6       # squared_cayley: |k^2| below this times k_t^2 is a discrete gradient (static), dropped
# own factor: sigma = k_t^2 (1 + this) and A + (sigma - k_t^2) M (as conical.py): a lossless target exactly on a
# resonance made A singular (the 2D PEC box example targets its discrete (1, 1) mode: cuDSS probe residual 1.25e-7)
SHIFT_RELATIVE_OFFSET = 1e-4
# a mode next to the shift hides the others: eps x the largest |theta| is the rounding of every theta, and the squared
# Cayley map gives a mode under the target theta = 1e8 and one well away from it 0.1. Pairs whose |theta| that rounding
# moves by more than this take k^2 from the quotient of their vector (_rayleigh_shifts), which the vector's own error
# enters only squared; the others keep theirs
HIDDEN_PAIR_ROUNDING = 1e-10
_LEAST_QUOTIENT_NORM = 1e-8
LOW_SEARCH_FLOOR = 0.1           # of omega_t: down to here a search must reach where the target lies below all modes
LOW_SEARCH_PAIRS = 8             # eigenpairs of the second search (few modes), doubled while the gap is not covered
LOW_SEARCH_SUFFIX = ' (second search, if needed)'   # of its run-time items
_REACH_PHASE = 0.1              # |arg omega| up to which a reach in ln omega holds: modes of Q > 1 / (2 tan 0.1) = 5
_REACH_TOLERANCE = 1e-6         # relative, of |theta| at the edge of the range (polished against Krylov values)
SAME_MODE_FREQUENCY = 1e-4      # relative: modes of the two searches this near in omega are compared by their vectors
SAME_PAIR_DISTANCE = 1e-9       # of k_t^2: pairs of a pass this near in k^2 are one mode or a degenerate set (floors)
SAME_MODE_RESIDUAL = 1e-2       # a unit vector nearer than this to the span of the known ones is one of them
# relative residual of a mode of the second search above which its factor counts as inaccurate (RuntimeError): 1e-2 is
# still ~1e-4 of the frequency (symmetric pencil). Emulated mixed factor (complex64 LU, one refinement), re-entrant 3D
# cavity, 16^3 cells: 2e-7; a factor off by 1e-4 of its diagonal: 1e-3 (frequency right to 1e-8), by 1e-2: > 1
LOW_SEARCH_RESIDUAL = 1e-2
_THETA_FLOOR = 1e-12            # |theta| below this times the largest: pinned / PEC unknowns (infinite k^2)
_LOSSLESS_RELATIVE_IMAG = 1e-12   # |Im omega| below this times Re omega is round-off: Q = inf
FLOOR_SAFETY = 4.0              # floor of Im omega / estimated error (module header "Accuracy of Q")
_LEAST_FLOOR = 1e-30            # of Re omega: least floor (an estimate of exactly 0 came from underflow)
_LOSSLESS_ASYMMETRY = 1e-10     # of the largest entry: G A off its Hermitian transpose by less is assembly round-off
_LOSSLESS_DIAGONAL = 1e-15      # |Im| of a diagonal entry of G A below this x |entry|: a sum of conjugate phases
_NAMED_LOW_Q = 8                # left out resonances that a table names
_START_VECTOR_SEED = 6          # deterministic ARPACK start vector (no symmetry, so odd modes are reached too)
# mixed LDL^T of D A (cudss_mixed on the device, mumps_mixed / pardiso_mixed on the host): one float64 refinement step
# per solve (~3e-8 on the Mie eighth sphere, cuDSS) and ARPACK stopped above that noise; the Rayleigh quotients of the
# vectors then restore the eigenvalues to ~(1e-6)^2
# A double LDL^T of D A takes the same ARPACK floor and polish when the caller floored ARPACK already (an open model)
# and A is complex (PML / loss: Q finite, so the ~1e-12 imaginary round-off of a quotient is no lossless Q = inf): host
# ARPACK to 1e-10 dominated the PARDISO Mie run (39 ms solves, two per application, ~660 applications)
# E2: a caller that measured D A complex symmetric passes rayleigh_symmetrizer (2D FDFD, never with a Bloch phase): any
# factor of a complex A (SuperLU, line-block too) then takes the same floor and polish (DBR: ~124 applications at eps)
# A polished shift-invert search (mixed or double factor, E2) keeps its device Krylov-Schur basis complex64
# (eigs_device(single_basis=True), half the basis bytes; single_basis_search): ARPACK stops at this tolerance, at or
# above arpack_shift_invert.SINGLE_BASIS_MIN_TOLERANCE (the fp32 Arnoldi relation holds to ~1e-7 |H|; eigs_device
# refuses a lower one loudly), and the float64 Rayleigh quotients square the Ritz vector error into the eigenvalue.
# That holds only for pairs near |theta_max| (arpack_shift_invert SINGLE_BASIS_RELATION). The squared Cayley map
# (theta = mu (1 + mu), mu = k_t^2 / (k^2 - k_t^2)) squares the |theta| spread of the wanted pairs, so it keeps
# complex128. Measured on em_conical_fem_cudss (cudss_mixed): the complex64 basis put the 2nd and 5th nearest resonances
# 2.5e-2 / 3.8e-2 off, with a Rayleigh move of 3.1e3 x k^2 (bad vectors, not only bad Ritz values); complex128: 5.3e-10
SINGLE_BASIS_SPECTRAL_MAPS = ('shift_invert',)
# Real spectra: a polished search reads Q from the quotients' Im, but the unconjugated quotient of a complex Ritz vector
# of a REAL pencil keeps an imaginary leftover ~(1e-6)^2 x a gap ratio, at or above _LOSSLESS_RELATIVE_IMAG: a lossless
# closed model on a mixed factor got a finite Q. Polished pencils are symmetric, so a real (D A, D B) with D B definite
# has a real spectrum: _real_definite_pencil then keeps the real parts (definite_mass: the caller's word for a sparse B;
# a diagonal B is tested). Lossiness is read from the values, never the dtype; a caller whose A is complex only by a
# gauge (j k_z, j m) must solve in a real gauge (conical: G^-1 A G) or its lossless modes keep the leftover
MIXED_EIGS_REFINEMENTS = 1
MIXED_ARPACK_TOLERANCE = 1e-6
# Tried and removed (2026-11): eigs on unrefined complex64 solves (half the solves: Mie eigs 7.0 -> 4.8 s), accepted
# when the ARPACK -> Rayleigh move d of k^2 had d^2 below the lambda / 1/Q bound, else refined Rayleigh-Ritz sweeps or
# a refined rerun. d^2 underestimates the quotient error (~ d^2 / gap): em_bor_cudss came out 1.3e-7 off against 1e-9;
# the sweeps lost a resonance (em_bor_fem_cudss), and a rerun from other start vectors missed em_conical_fem_cudss 1e-8
# fewer than n_resonances left after the PML filter: eigs again with 2x the eigenpairs on the same factor, at most this
# often (4x; PML modes crowd the target of an open model), and not after a doubling that found none. Each host ARPACK
# pass costs ~ its eigenpairs squared on the host (basis 5 x wanted): nanobeam eighth, 4.2e5 unknowns, 30 -> 120
# eigenpairs took eigs from ~25 s to 315 s and found 3 more, low-Q resonances. S5a: with an own cuDSS factor the next
# pass resumes the device Krylov-Schur decomposition of the last one (its m vectors kept, expanded to the new basis);
# around a host-only factor the host Krylov-Schur twin (eigs_host) resumes alike (rows reserved as on the device). A
# search without a decomposition restarts from the random start plus the Ritz vectors found (_widened_start).
# Mie sphere example (6.5e4 unknowns): pass 2 from scratch found nothing new; before S5a/S5b the two passes took 663 applications / 30 s.
# The device pass reserves nothing (the reserve was half the basis item, 0.77 GiB on the nanobeam eighth model, held by
# runs that never widen). After every device pass the kept rows go to the host and the device basis is freed before the
# resonance filter runs beside the factor (_parked_decomposition; dropped when no widening can follow), so the Krylov
# phase and the filter phase never hold the basis together with the filter's uploads; a widening uploads the rows into
# the wider basis (_device_basis_for_widening: only when it fits the pool room; else no widening, with a warning). The
# memory estimate books the first pass only. The host twin still reserves (host RAM).
MAX_WIDENINGS = 2
WIDENING_BASIS_RESERVE = 2


def widest_search(unknowns, n_wanted, n_basis, subspace_size, basis_on_device, row_bytes):
    """What the last pass of a search takes on top of its first one (WidestSearch; None: too small to widen), counted
    as eigen_passes holds it. n_wanted / n_basis: of the first pass; row_bytes: of a number of the basis. Beside the
    wider basis the rows of the pass before stay alive (a device search: parked on the host), and the eigenvectors of
    both passes; a reserve is np.empty, which takes no memory until it is filled."""
    unknowns, wanted, basis = int(unknowns), int(n_wanted), int(n_basis)
    per_wanted = 0 if basis == arnoldi_basis_size(wanted, unknowns) else basis // wanted
    kept_rows = basis_on_device or device_arnoldi_fits(unknowns, basis)   # else nothing is resumed
    stored, passes, held = WIDENING_BASIS_RESERVE * basis, 1, 0
    while passes <= MAX_WIDENINGS and wanted < unknowns - 2:
        wider = min(2 * wanted, unknowns - 2)
        wider_basis = arnoldi_basis_size(wider, unknowns, subspace_size, per_wanted * wider)
        in_place = not basis_on_device and basis < wider_basis <= stored   # resumed in the reserved rows
        old_rows = int(row_bytes) * basis if kept_rows and not in_place else 0
        held = max(held, 16 * (wanted + wider) + old_rows + (0 if basis_on_device else int(row_bytes) * wider_basis))
        stored = stored if in_place else wider_basis
        wanted, basis, passes = wider, wider_basis, passes + 1
    if passes == 1:
        return None
    first = 16 * int(n_wanted) + (0 if basis_on_device else int(row_bytes) * int(n_basis))
    device = int(row_bytes) * max(basis - int(n_basis), 0) if basis_on_device else 0
    return WidestSearch(passes, wanted, max(held - first, 0) * unknowns, device * unknowns)


def _device_basis_for_widening(kept_decomposition, wider_basis):
    """(state, warning text, fits) before a device widening to wider_basis: storage that holds it is kept; else the kept
    rows go to the host when the wider basis fits gpu_memory.pool_room_bytes, and fits is False when it does not."""
    from ...core.gpu_memory import pool_room_bytes
    kept_basis, kept_hessenberg = kept_decomposition
    parked = isinstance(kept_basis, np.ndarray)   # _parked_decomposition: no device rows held
    if not parked and kept_basis.shape[0] >= wider_basis + 1:
        return kept_decomposition, '', True
    n_unknowns = int(kept_basis.shape[1])
    held_bytes = int(kept_basis.nbytes)
    device_held = 0 if parked else held_bytes
    wider_bytes = (int(wider_basis) + 1) * kept_basis.itemsize * n_unknowns   # complex64 rows: single_basis
    room = pool_room_bytes()   # None before a budget (scripts): the allocation itself decides
    growth = f'{format_bytes(held_bytes)} to {format_bytes(wider_bytes)} of GPU memory'
    if room is not None and wider_bytes > room + device_held:
        return kept_decomposition, (
            f'the search was not widened (twice the eigenpairs): its Krylov basis would grow from {growth}, but only '
            f'{format_bytes(room + device_held)} are free within the GPU memory budget; resonances may be missing. '
            'Reduce the cell count, set the eigen solver subspace_size lower, or move the target wavelength nearer '
            'the wanted resonances'), False
    if parked:
        host_rows = kept_basis
    else:
        host_rows = kept_basis[:kept_hessenberg.shape[1] + 1].get()
        del kept_basis, kept_decomposition   # the caller's tuple is replaced by the returned one: the device rows go
    return (host_rows, kept_hessenberg), (
        f'the search was widened (twice the eigenpairs) and its Krylov basis grew from {growth}, which the memory '
        'estimate does not book'), True


def _parked_decomposition(kept_decomposition, resumable):
    """A device Krylov-Schur state before the resonance filter runs beside the factor: its filled rows moved to the host
    (resumable: a widening may still resume it; _KrylovSchur uploads them into the wider storage), else None. Either
    way the device basis is freed (a host twin's state is returned as it is)."""
    if kept_decomposition is None or not resumable:
        return None
    kept_basis, kept_hessenberg = kept_decomposition
    if isinstance(kept_basis, np.ndarray):
        return kept_decomposition
    return kept_basis[:kept_hessenberg.shape[1] + 1].get(), kept_hessenberg
# Resonance filter (_ResonanceFilter): Ritz vectors per batched sparse product (A V, B V, W V of a column block); its
# scratch is ~4 blocks of n x this complex128. The per-column host csr_matvec loops it replaced took 2.4 s of an 8 s
# tetrahedral Mie run (44k Nedelec unknowns, 48 eigenpairs over two passes) and 1.0 s of the conical pipe (194k)
FILTER_BLOCK_COLUMNS = 16
# ... on the device, beside an own factor: narrower blocks (one cuSPARSE product reads the operator per block, ~ms)
# and one operator uploaded at a time; with the Krylov basis on the host meanwhile (_parked_decomposition) the filter
# held ~2.4 GiB less beside the factor than the 16-column blocks and kept A, B, W copies (690k Nedelec unknowns)
FILTER_DEVICE_BLOCK_COLUMNS = 4
# Device storage (solvers.device_matrices.device_matrix): a symmetric search (symmetric=True: A, B and a sparse W
# complex / real symmetric, probed on upload, ValueError otherwise) keeps every sparse operator as its strict lower
# triangle + diagonal (~0.27 GiB less for B than the full CSR on the 690k-unknown nanobeam eighth model) and applies it
# by untransposed L products (bilinear: two per measure, twice the full CSR's reads, in a filter that is a small part of
# eigs); real values stay float64 (12 of 20 B per stored entry: a lossless, PML-free B or A, and W unless Bloch phases
# make it complex Hermitian: P^H W P, full complex CSR, never lower-triangle storage), applied to complex operands
# through their float64 view, never as a complex128 copy (cuSPARSE casts a real CSR per product)
# label of the filter's run-time item (resonance_filter_time_item), named by the solve method's filter step
FILTER_ITEM = 'resonance filter (Rayleigh quotients, PML shares)'
# host B v of a sparse B (_PencilMass.times: two per squared-Cayley application) cut into row blocks on this many threads
# from this many stored entries: scipy's CSR kernel is serial but releases the GIL (tetrahedral Mie PARDISO profile,
# 44k Nedelec unknowns: 609 serial products took 2.3 s, ~10 % of the run)
HOST_MASS_THREADS = 8
HOST_MASS_THREAD_MIN_ENTRIES = 500_000
_MASS_POOL = []   # the ThreadPoolExecutor of _mass_pool, made on first use


def _mass_pool():
    """Process-wide thread pool of the threaded host B products (HOST_MASS_THREADS workers)."""
    if not _MASS_POOL:
        from concurrent.futures import ThreadPoolExecutor
        _MASS_POOL.append(ThreadPoolExecutor(max_workers=HOST_MASS_THREADS, thread_name_prefix='pencil_mass'))
    return _MASS_POOL[0]


@dataclass(frozen=True, eq=False)
class Resonance:
    """One resonance: complex omega [rad/s] (Im > 0 decays), vacuum wavelength 2 pi C0 / Re omega [m], Q, PML share of
    the |u|^2 energy weights, the field (the caller's field_of of the unknowns, 1 real at its peak |u|) and the region
    share of the same weights (NaN without a region). q_limit: the largest Q that the solve can tell from no decay (NaN:
    a lossless pencil, whose Q is inf, or no estimate); q_factor = q_limit is a lower bound."""
    omega: complex
    wavelength: float
    q_factor: float
    pml_fraction: float
    field: np.ndarray
    region_fraction: float = math.nan
    q_limit: float = math.nan

    def text(self):
        """'lambda = 1536.54 nm, Q = 1023' (Q = inf when lossless, 'Q > 3e+13' for a lower bound)."""
        return f'lambda = {self.wavelength * 1e9:.6g} nm, {q_text(self)}'


@dataclass(frozen=True, eq=False)
class EigenSolve:
    """Resonances of one solve, nearest the target first, and the solve info (timings, counts, warnings)."""
    resonances: list
    info: dict

    def summary(self):
        """The result, for the study log: the resonances found and how far down the list is complete."""
        info, searched = self.info, self.info.get('search')
        found = (f"{len(self.resonances)} of {info['n_requested']} resonances near lambda = "
                 f"{info['target_wavelength'] * 1e9:.6g} nm" if searched is None else
                 f'{len(self.resonances)} resonances {search_text(searched)}')
        return found + modes_text(self.resonances) + _completeness_text(info)

    def solver_summary(self):
        """How it was solved: unknowns, times, factor size, ARPACK counts, what was dropped, the second search."""
        info = self.info
        ordering = ' (nested dissection)' if info.get('nested_dissection') else ''
        factor = info.get('factor_text') or (f"SuperLU factorisation{ordering} {info['factor_seconds']:.3g} s, L + U "
                                             f"factors {info['factor_host_bytes'] / 2 ** 20:.4g} MiB of host memory")
        rayleigh = (f", Rayleigh quotients moved k^2 by up to {info['rayleigh_change']:.2g}"
                    if 'rayleigh_change' in info else '')
        widened = (f" in {info['widenings'] + 1} passes (too few non-PML resonances: eigenpairs doubled"
                   + (', basis kept)' if info.get('basis_kept') else ')') if info.get('widenings') else '')
        arnoldi = f" ({info['arnoldi']})" if info.get('arnoldi') else ''
        region = (f", {info.get('region_resonances_dropped', 0)} below the region energy fraction "
                  f"{info.get('min_region_fraction', 0.0):g} dropped" if info.get('region') else '')
        if info.get('min_q_factor'):
            region += f", {len(info['low_q_dropped'])} below Q = {info['min_q_factor']:g} left out"
        return (f"{info['n_unknowns']:,} unknowns ({factor}; "
                f"eigs{arnoldi} {info['eigen_seconds']:.3g} s{widened}, {info['operator_applications']} operator "
                f"applications, "
                f"{info['eigenvalues_converged']} of {info['eigenvalues_requested']} eigenvalues, "
                f"{info['pml_resonances_dropped']} PML resonances dropped{region}{rayleigh})"
                + _second_search_text(info))


def _own_size(matrix):
    """The CSR matrix on arrays of its own size: scipy's sum of two equal patterns stays a view of arrays with twice its
    entries, held beside the factor (0.5 GB at 690k edge unknowns)."""
    spare = matrix.indices.base
    return matrix.copy() if isinstance(spare, np.ndarray) and spare.size > 1.2 * matrix.indices.size else matrix


@dataclass(frozen=True, eq=False)
class _PencilMass:
    """B = -M of the pencil on flat unknowns: an (n,) complex128 diagonal (FDFD faces / cells) or a scipy CSR (FEM edge
    mass), float64 when M has no imaginary part (a lossless, PML-free mass: 12 B per stored entry instead of 20 on the
    host and the device, applied to complex vectors through their float64 view), else complex128; `free` = rows of B
    not all zero (pinned rows have none)."""
    diagonal: object   # (n,) or None
    matrix: object     # scipy CSR or None

    @classmethod
    def of_mass(cls, mass):
        """B = -mass for an (n,) M diagonal or a square scipy sparse M (a complex one without imaginary part: real)."""
        import scipy.sparse
        if scipy.sparse.issparse(mass):
            if mass.shape[0] != mass.shape[1]:
                raise ValueError(f'solve_resonances needs a square sparse mass matrix, got shape {mass.shape}')
            matrix = (-mass).tocsr()
            if np.iscomplexobj(matrix.data):
                if np.any(matrix.data.imag):
                    return cls(diagonal=None, matrix=matrix.astype(np.complex128, copy=False))
                matrix = matrix.real   # one O(nnz) scan: a real mass never becomes a complex128 copy
            return cls(diagonal=None, matrix=matrix.astype(np.float64, copy=False))
        return cls(diagonal=-np.asarray(mass, dtype=np.complex128).ravel(), matrix=None)   # a copy (unary minus)

    @property
    def size(self) -> int:
        return int(self.diagonal.size if self.matrix is None else self.matrix.shape[0])

    @property
    def free(self) -> np.ndarray:
        if self.matrix is None:
            return self.diagonal != 0
        rows = abs(self.matrix)
        return np.asarray(rows.sum(axis=1)).ravel() > 0.0

    def sparse(self):
        """Scipy sparse B."""
        import scipy.sparse
        return scipy.sparse.diags(self.diagonal) if self.matrix is None else self.matrix

    def scaled(self, row_scale):
        """D B for the (n,) diagonal D."""
        import scipy.sparse
        if self.matrix is None:
            return _PencilMass(diagonal=row_scale * self.diagonal, matrix=None)
        return _PencilMass(diagonal=None, matrix=(scipy.sparse.diags(row_scale) @ self.matrix).tocsr())

    @functools.cached_property
    def _row_blocks(self):
        """((start, stop, CSR rows sharing B's arrays), ...) of a sparse B cut at equal stored entries for the threaded
        host product; None for a diagonal B, below HOST_MASS_THREAD_MIN_ENTRIES or on one core."""
        import scipy.sparse
        threads = min(HOST_MASS_THREADS, os.cpu_count() or 1)
        if self.matrix is None or self.matrix.nnz < HOST_MASS_THREAD_MIN_ENTRIES or threads < 2:
            return None
        matrix = self.matrix
        n_rows, indptr = matrix.shape[0], matrix.indptr
        bounds = np.searchsorted(indptr, np.linspace(0, indptr[-1], threads + 1)).clip(0, n_rows)
        bounds[0], bounds[-1] = 0, n_rows
        blocks = []
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop > start:
                first, last = int(indptr[start]), int(indptr[stop])
                rows = scipy.sparse.csr_matrix((int(stop - start), n_rows), dtype=matrix.dtype)
                # set after: the constructor copies a view of less than half its array (scipy's _prune_array)
                rows.data, rows.indices = matrix.data[first:last], matrix.indices[first:last]
                rows.indptr = indptr[start:stop + 1] - first
                blocks.append((int(start), int(stop), rows))
        return tuple(blocks) if len(blocks) > 1 else None

    def times(self, vectors):
        """B @ vectors on the host, vectors (n,) or (n, k); a large sparse B by row blocks on _mass_pool threads; a real
        B through the float64 view of complex vectors (host_product)."""
        if self.matrix is not None:
            blocks = self._row_blocks
            if blocks is None:
                return host_product(self.matrix, vectors)
            vectors = np.asarray(vectors)
            out = np.empty((self.matrix.shape[0],) + vectors.shape[1:], dtype=np.result_type(self.matrix.dtype, vectors))

            def product(block):
                start, stop, rows = block
                out[start:stop] = host_product(rows, vectors)
            list(_mass_pool().map(product, blocks))   # list: a worker's exception raises here
            return out
        return self.diagonal.reshape((-1,) + (1,) * (np.ndim(vectors) - 1)) * vectors

    def device_matrix(self, symmetric=False):
        """Device copy of a sparse B (None for a diagonal B), one upload the device solves and the resonance filter
        share: solvers.device_matrices.device_matrix (float64 values of a real B; symmetric: B^T = B probed, its strict
        lower triangle + diagonal, ValueError for an unsymmetric B)."""
        if self.matrix is None:
            return None
        from ...solvers.device_matrices import device_matrix
        return device_matrix(self.matrix, symmetric=bool(symmetric), real=not np.iscomplexobj(self.matrix.data))

    def device_times(self, device_matrix=None, symmetric=False):
        """Callable v -> B v on cupy complex128 vectors (B uploaded once; device_matrix: a sparse B's device_matrix
        already uploaded, else uploaded here with `symmetric` storage)."""
        import cupy as cp
        if self.matrix is None:
            diagonal = cp.asarray(self.diagonal)
            return lambda vector: diagonal * vector
        matrix = self.device_matrix(symmetric) if device_matrix is None else device_matrix
        return lambda vector: matrix @ vector


def solve_resonances(host_operator, mass, omega_target, energy_weights, in_window, n_resonances, field_of=None,
                     spectral_map='shift_invert', warnings=(), eigen_solver=None, factorization=None, ordering=None,
                     tolerance_floor=0.0, basis_per_wanted=0, symmetrizer=None, symmetric=False, equilibration=None,
                     in_region=None, min_region_fraction=0.0, rayleigh_symmetrizer=None, definite_mass=None,
                     min_q_factor=0.0, left_symmetrizer=None, shift_request=None):
    """EigenSolve of up to n_resonances resonances nearest omega_target [rad/s] of the host operator A assembled there
    (module header) on flat unknowns: mass = complex M diagonal (0 = pinned row) or scipy sparse M (FEM; a pinned row
    is all zero), energy_weights = (n,) |u|^2 weights or a sparse real (Bloch: Hermitian) energy matrix W (per-row
    share Re(conj(u) W u)) and in_window the non-PML rows of the PML share; field_of(vector) -> Resonance.field (None: the vector itself);
    spectral_map of SPECTRAL_MAPS; warnings = the caller's size-rule notes; eigen_solver (solvers.arpack_shift_invert,
    None = default settings) on `factorization` of A (solve_host, host_bytes, description; None = the eigen solver's
    factorize_host: host SuperLU with the elimination `ordering` of the unknowns, None = SuperLU's minimum degree, or
    cuDSS / MUMPS / PARDISO with their own ordering); ARPACK tolerance at least
    tolerance_floor, basis basis_per_wanted x the wanted eigenpairs unless the node sets one (0 = scipy's default;
    MAX_WIDENINGS doublings of the wanted eigenpairs while the PML filter leaves fewer than n_resonances);
    completeness (module header): shift_invert warns where a nearer mode above the target can be missing;
    squared_cayley with an own factor searches once more at a lower frequency where one below it can be, and merges
    (info 'second_search', 'complete_text'; RuntimeError on an inaccurate second factor); a gap that remains: info
    'gap_warning', 'gap_side' and 'complete_distance', the |k^2 - k_t^2| up to which nothing is missing (else inf);
    symmetrizer (n,) diagonal D with D A complex symmetric: an own cuDSS / MUMPS / PARDISO factor is the LDL^T of D A
    (D B the mass); symmetric: A itself is complex symmetric (FEM, no symmetrizer: the same LDL^T; on the device A, a
    sparse B and a sparse W are stored as lower triangles, their symmetry probed: ValueError if not); equilibration (n,)
    > 0: the row scale of such a factor (None = its |diag|^-1/2); in_region (n,) bool rows of a region (None: none)
    and min_region_fraction in [0, 1] (module header); rayleigh_symmetrizer (n,) D with D A complex symmetric, checked
    by the caller: a complex A is polished (module header) on any factor, SuperLU and a given one too; definite_mass
    (module header "Real spectra"): True = the caller vouches a real sparse M definite (FEM masses of positive real
    eps), None = only a diagonal M of one sign on the free rows counts, False = never; min_q_factor: decaying
    resonances of a lower Q are left out and searched past like PML modes (info 'low_q_dropped' [(wavelength, Q)]);
    shift_request: search about its frequencies instead of omega_target (_solve_shifts; no factorization passed);
    left_symmetrizer: D as rayleigh_symmetrizer, for the error of Im omega alone (no polish). An own factor
    (factorization None) is released on return and on an exception (root "GPU memory and session lifetime":
    cuDSS / MUMPS / PARDISO memory is invisible to the pools, and a traceback would keep it alive)."""
    owned = []   # the own factor, once made
    try:
        return _solve_resonances(
            owned, host_operator, mass, omega_target, energy_weights, in_window, n_resonances, field_of=field_of,
            spectral_map=spectral_map, warnings=warnings, eigen_solver=eigen_solver, factorization=factorization,
            ordering=ordering, tolerance_floor=tolerance_floor, basis_per_wanted=basis_per_wanted,
            symmetrizer=symmetrizer, symmetric=symmetric, equilibration=equilibration, in_region=in_region,
            min_region_fraction=min_region_fraction, rayleigh_symmetrizer=rayleigh_symmetrizer,
            definite_mass=definite_mass, min_q_factor=float(min_q_factor), left_symmetrizer=left_symmetrizer,
            shift_request=shift_request)
    finally:
        _release_factors(owned)


def _solve_resonances(owned, host_operator, mass, omega_target, energy_weights, in_window, n_resonances, field_of,
                      spectral_map, warnings, eigen_solver, factorization, ordering, tolerance_floor, basis_per_wanted,
                      symmetrizer, symmetric, equilibration, in_region, min_region_fraction, rayleigh_symmetrizer,
                      definite_mass, min_q_factor, left_symmetrizer, shift_request):
    """solve_resonances; its own factor is appended to `owned` as soon as it exists (the caller releases it)."""
    started = time.perf_counter()
    eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
    omega_target = float(omega_target)
    if not (math.isfinite(omega_target) and omega_target > 0.0):
        raise ValueError(f'solve_resonances needs a finite target angular frequency > 0 [rad/s], got {omega_target!r}')
    if isinstance(n_resonances, bool) or int(n_resonances) != n_resonances or n_resonances < 1:
        raise ValueError(f'n_resonances must be an integer >= 1, got {n_resonances!r}')
    if spectral_map not in SPECTRAL_MAPS:
        raise ValueError(f"spectral_map must be one of {', '.join(SPECTRAL_MAPS)}, got {spectral_map!r}")
    n_resonances = int(n_resonances)
    b_mass = _PencilMass.of_mass(mass)
    n_unknowns = b_mass.size
    energy_weights = _energy_weights(energy_weights, n_unknowns)
    in_window = np.asarray(in_window, dtype=bool).ravel()
    if in_window.size != n_unknowns:
        raise ValueError(f'solve_resonances needs one window flag per unknown ({n_unknowns}), got {in_window.size}')
    in_region, min_region_fraction = region_filter(in_region, min_region_fraction, n_unknowns)
    warnings = list(warnings)
    free = b_mass.free
    n_free = int(np.count_nonzero(free))
    if n_free < 4:
        raise ValueError(f'solve_resonances: only {n_free} free unknowns remain outside the PEC / wall cells')
    target_squared = (omega_target / C0) ** 2
    target_wavelength = 2.0 * math.pi * C0 / omega_target
    # left vectors of the error estimate and the metric in which a lossless pencil is Hermitian (header "Accuracy of Q")
    left_scale = next((np.asarray(scale).ravel() for scale in (symmetrizer, rayleigh_symmetrizer, left_symmetrizer)
                       if scale is not None), np.ones(n_unknowns) if symmetric else None)
    left_weights = energy_weights if b_mass.matrix is None else np.ones(n_unknowns)
    lossless = _lossless_pencil(host_operator, b_mass, left_weights if left_scale is None else left_scale, free,
                                left_scale is not None)
    random = np.random.default_rng(_START_VECTOR_SEED)
    start_vector = (random.standard_normal(n_unknowns) + 1j * random.standard_normal(n_unknowns))
    start_vector[~free] = 0.0

    def search(shift, factorization, n_wanted, enough, name='', near=omega_target, n_kept=n_resonances):
        """_ShiftSearch of n_wanted eigenpairs about the spectral parameter `shift` on `factorization` (None: an own one
        of A + (shift - k_t^2) M, released before the return), the eigenpairs doubled until enough(candidates, theta,
        candidates of the last pass or -1) (MAX_WIDENINGS); name: prefix of its warnings; near: omega that ranks
        the candidates, the first n_kept of which get their floor of Im omega."""
        search_started = time.perf_counter()
        operator = host_operator
        factor_text = None if factorization is None else f"{factorization.description} factor of the linear solver"
        if factorization is None:
            import scipy.sparse
            # complex128 also for a real A and B (the factor solves the complex Krylov vectors)
            operator = _own_size((host_operator - (shift - target_squared) * b_mass.sparse()).tocsr()).astype(
                np.complex128, copy=False)
        on_device = False   # an own cuDSS factor: each application runs on the GPU, one vector transfer each way
        polish = False   # LDL^T of D A: ARPACK to MIXED_ARPACK_TOLERANCE, then a float64 Rayleigh quotient per vector
        refine = False      # a mixed polished factor: MIXED_EIGS_REFINEMENTS float64 steps per solve
        scaled_b = b_mass   # (D A)^-1 (D B) = A^-1 B: same theta and vectors
        factor_operator = operator
        factor_scale = 1.0  # the factor is that of diag(factor_scale) (A + (shift - k_t^2) M)
        row_scale = None    # D of an own symmetrized factor (the Rayleigh quotients use D A and D B)
        floor = tolerance_floor
        if factorization is None:
            # cuDSS / MUMPS / PARDISO factor the LDL^T of D A (SuperLU: A itself, the symmetrizer unused)
            eigen_solver.hint_unknowns(operator.shape[0], symmetric=symmetrizer is not None or bool(symmetric))
            symmetrized = symmetrizer is not None and eigen_solver.factorization in LDLT_FACTORIZATIONS
            if symmetrized:
                row_scale = np.asarray(symmetrizer, dtype=np.complex128).ravel()
                scaled_b, factor_scale = b_mass.scaled(row_scale), row_scale
                factor_operator = (scipy.sparse.diags(row_scale) @ operator).tocsr()
            factorization = eigen_solver.factorize_host(factor_operator, ordering=ordering,
                                                        symmetric=symmetrized or bool(symmetric),
                                                        row_scale=equilibration)
            owned.append(factorization)
            on_device = is_cudss_factor(factorization)
            # a mixed LDL^T: cuDSS on the device, MUMPS / PARDISO on the host (factor_precision 'double' after a
            # fallback); a double one of a complex A whose caller floored ARPACK (module constants)
            mixed = getattr(factorization, 'factor_precision', 'double') == 'mixed'
            polish = bool(getattr(factorization, 'symmetric', False)) and (
                mixed or (float(floor) > 0.0 and _is_complex(operator)))
            refine = polish and mixed
            if polish:
                floor = max(float(floor), MIXED_ARPACK_TOLERANCE)
        if rayleigh_symmetrizer is not None and not polish and _is_complex(operator):
            # E2: D A complex symmetric (the caller measured it): any factor of A (SuperLU, line-block, double LDL^T)
            # takes ARPACK to MIXED_ARPACK_TOLERANCE and the float64 Rayleigh quotients of D A, D B; a real A keeps
            # machine precision
            polish = True
            row_scale = np.asarray(rayleigh_symmetrizer, dtype=np.complex128).ravel()
            floor = max(float(floor), MIXED_ARPACK_TOLERANCE)
        # a polished real symmetric-definite pencil: its quotients' imaginary parts are round-off (module header)
        real_spectrum = polish and _real_definite_pencil(operator, b_mass, row_scale, free, definite_mass)
        factorized = time.perf_counter()
        shift_wavelength = target_wavelength * math.sqrt(target_squared / shift)
        # a sparse B (FEM) goes to the device once: the device solves and the resonance filter read the same copy (two
        # copies held ~0.58 GB beside the factor on the 690k-unknown nanobeam eighth model); symmetric: its lower
        # triangle, a real B float64 (FILTER_DEVICE_BLOCK_COLUMNS comment)
        device_mass = (b_mass.device_matrix(symmetric=bool(symmetric)) if on_device and scaled_b is b_mass else None)
        if on_device:
            b_times = scaled_b.device_times(device_mass)
            solves_before = (factorization.n_solves, factorization.solve_seconds)

            def solve(vector):   # cudss_mixed: MIXED_EIGS_REFINEMENTS steps when polished, else to full accuracy
                return factorization.solve(vector, refinement_steps=MIXED_EIGS_REFINEMENTS if refine else None)
        else:
            b_times = scaled_b.times
            if refine:   # host mixed LDL^T (mumps_mixed / pardiso_mixed): MIXED_EIGS_REFINEMENTS steps per solve
                def solve(vector):
                    return factorization.solve_host(vector, refinement_steps=MIXED_EIGS_REFINEMENTS)
            else:
                solve = factorization.solve_host

        def mapped(solve):
            if spectral_map == 'shift_invert':
                return lambda vectors: solve(b_times(vectors))

            def squared_cayley(vectors):   # squared_cayley_roots: two solves per application
                scaled = shift * solve(b_times(vectors))   # k_t^2 v / (k^2 - k_t^2)
                return scaled + shift * solve(b_times(scaled))
            return squared_cayley
        apply_on_backend = mapped(solve)
        # several vectors in one solve (solvers/block_krylov): not the corrected solves of a mixed factor
        solve_block = getattr(factorization, 'solve_host_block', None)   # a line-block factor has none
        apply_block = None if on_device or refine or solve_block is None else mapped(solve_block)
        sizes = mass_sizes(b_mass.diagonal if b_mass.matrix is None else b_mass.matrix)   # of a host search
        resonance_filter = _ResonanceFilter(operator, b_mass, energy_weights, in_window, in_region,
                                            row_scale if polish else None,
                                            on_gpu=on_device or eigen_solver.device_arnoldi,
                                            quotients=spectral_map != 'shift_invert' or polish, device_mass=device_mass,
                                            symmetric=bool(symmetric))

        def eigen_passes(n_wanted, start_vector):
            """_EigenPasses of eigs on the current solves from n_wanted eigenpairs, doubled until `enough`
            (MAX_WIDENINGS; a device / host Krylov-Schur widening resumes its decomposition)."""
            applications, widenings, previous_count, basis_kept, host_device = 0, 0, -1, False, False
            kept_decomposition = None   # device Krylov-Schur: the last pass's, resumed by a widening (S5a)
            while True:   # PML modes crowding the target: eigs again with twice the eigenpairs on the same factor
                default_basis = int(basis_per_wanted) * n_wanted
                basis = arnoldi_basis_size(n_wanted, n_unknowns, eigen_solver.subspace_size, default_basis)
                # S5b: the device Krylov-Schur on an own cuDSS factor (no transfers), and around a host factor on a gpu
                # runtime where eigs would run it too (device_arnoldi_fits): then a widening resumes it there as well.
                # The first pass decides: a decomposition begun on the host stays there though its wider basis passes
                # the size rule (complex128 rows, a single_basis device search takes complex64 ones only)
                host_device = (not on_device and eigen_solver.device_arnoldi and (widenings == 0 or host_device)
                               and device_arnoldi_fits(n_unknowns, basis, host_matvec=True))
                reserve_basis = WIDENING_BASIS_RESERVE * basis if MAX_WIDENINGS and widenings == 0 else 0   # host twin
                eigs_host = getattr(eigen_solver, 'eigs_host', None)   # host Krylov-Schur: a host widening resumes too
                if on_device or host_device:   # no device reserve: a widening allocates its basis when it happens
                    basis_kept = basis_kept or kept_decomposition is not None
                    theta, vectors, pass_applications, converged, kept_decomposition = eigen_solver.eigs_device(
                        apply_on_backend, n_unknowns, n_wanted, start_vector, tolerance_floor=floor,
                        default_basis=default_basis, resume=kept_decomposition, matvec_on_host=host_device,
                        single_basis=single_basis_search(polish, spectral_map))   # MIXED_ARPACK_TOLERANCE comment
                    # the filter runs beside the factor without the device basis: its rows wait on the host for a
                    # widening
                    kept_decomposition = _parked_decomposition(
                        kept_decomposition, widenings < MAX_WIDENINGS and n_wanted < n_free - 2)
                elif eigs_host is not None:
                    basis_kept = basis_kept or kept_decomposition is not None
                    theta, vectors, pass_applications, converged, kept_decomposition = eigs_host(
                        apply_on_backend, n_unknowns, n_wanted, start_vector, tolerance_floor=floor,
                        default_basis=default_basis, resume=kept_decomposition, reserve_basis=reserve_basis,
                        factor=factorization, block_matvec=apply_block, sizes=sizes)
                else:
                    theta, vectors, pass_applications, converged = eigen_solver.eigs(
                        apply_on_backend, n_unknowns, n_wanted, start_vector, tolerance_floor=floor,
                        default_basis=default_basis)
                    kept_decomposition = None
                applications += pass_applications
                theta = np.asarray(theta, dtype=np.complex128)
                candidates, dropped, rayleigh_change = _filtered_candidates(
                    theta, vectors, spectral_map, shift, resonance_filter, near, polish, min_region_fraction,
                    real_spectrum=real_spectrum, min_q_factor=min_q_factor,
                    quotients=lambda found: target_squared - _rayleigh_shifts(host_operator, b_mass, found, left_scale,
                                                                              left_weights))
                # stop when enough, or at the limit
                if enough(candidates, theta, previous_count) or widenings == MAX_WIDENINGS or n_wanted >= n_free - 2:
                    break
                wider_wanted = min(2 * n_wanted, n_free - 2)
                wider_basis = arnoldi_basis_size(wider_wanted, n_unknowns, eigen_solver.subspace_size,
                                                 int(basis_per_wanted) * wider_wanted)
                if kept_decomposition is not None and (on_device or host_device):
                    kept_decomposition, note, fits = _device_basis_for_widening(kept_decomposition, wider_basis)
                    if note:
                        warnings.append(name + (
                            '' if name else f'{len(candidates)} of {n_resonances} resonances after the PML filter: ')
                            + note)
                    if not fits:
                        break
                    if note:   # the freed basis blocks go back to the device when it is the tighter bound (once)
                        from ...core.gpu_memory import pool_room_bytes
                        pool_room_bytes(release_cached=True)
                widenings += 1
                number_bytes = 8 if (on_device or host_device) and single_basis_search(polish, spectral_map) else 16
                run_log.tell('info', f'{eigen_solver.label()}: {name}{len(candidates)} resonances kept of '
                                     f'{np.size(theta)} eigenvalues, the search goes on for {wider_wanted} (widening '
                                     f'{widenings} of at most {MAX_WIDENINGS}): its basis grows from {basis} to '
                                     f'{wider_basis} vectors, '
                                     f'{format_bytes(number_bytes * wider_basis * n_unknowns)}')
                previous_count = len(candidates)
                n_wanted = wider_wanted
                if kept_decomposition is None:   # the random start + the Ritz vectors
                    start_vector = _widened_start(start_vector, vectors, free)
            return _EigenPasses(theta=theta, vectors=np.asarray(vectors), candidates=candidates, dropped=dropped,
                                rayleigh_change=rayleigh_change, applications=applications, widenings=widenings,
                                n_wanted=n_wanted, converged=converged, basis_kept=basis_kept)

        passes = eigen_passes(n_wanted, start_vector)   # the decomposition is freed on return
        resonance_filter = None   # frees the device copies before the fields are built
        if not lossless:
            floors = _decay_floors(host_operator, b_mass, target_squared, passes.candidates[:n_kept],
                                   passes.vectors if polish else None, left_scale, left_weights,
                                   lambda residual: factorization.solve_host(factor_scale * residual))
            passes.candidates[:n_kept] = [candidate[:4] + (floor,) + candidate[5:]
                                                for candidate, floor in zip(passes.candidates, floors)]
        if not passes.converged:
            warnings.append(f'{name}the search converged {np.size(passes.theta)} of {passes.n_wanted} eigenvalues near '
                            f'lambda = {shift_wavelength * 1e9:.6g} nm; resonances may be missing')
        eigen_done = time.perf_counter()
        if on_device:
            factor_text = _cudss_factor_text(factorization, factorization.n_solves - solves_before[0],
                                             factorization.solve_seconds - solves_before[1], polish)
        elif factor_text is None and is_host_direct_factor(factorization):   # an own MUMPS / PARDISO factor
            factor_text = _host_direct_factor_text(factorization, factorized - search_started, polish)
        found = _ShiftSearch(passes=passes, arnoldi=eigen_solver.last_arnoldi, host_bytes=factorization.host_bytes,
                             factor_text=factor_text, factor_seconds=factorized - search_started,
                             eigen_seconds=eigen_done - factorized, shift=shift)
        _release_factors(owned)
        return found

    if shift_request is not None:
        if factorization is not None:
            raise ValueError('a search about several shifts makes its own factors: pass no factorization')
        return _solve_shifts(search, shift_request, target_wavelength, n_free, spectral_map == 'squared_cayley',
                             lossless, field_of, min_q_factor, warnings, started,
                             {'n_unknowns': n_unknowns, 'nested_dissection': ordering is not None,
                              'region': in_region is not None, 'min_region_fraction': min_region_fraction})
    line_factor = factorization is not None   # a caller's: it stays alive, no second factor beside it
    # own factor of A + (sigma - k_t^2) M, sigma = k_t^2 (1 + SHIFT_RELATIVE_OFFSET): never exactly on a resonance
    first_shift = target_squared if line_factor else target_squared * (1.0 + SHIFT_RELATIVE_OFFSET)
    # stop when enough resonances are left, or when the last doubling found no new one (only PML modes near)
    first = search(
        first_shift, factorization, min(2 * n_resonances + 10, n_free - 2),
        lambda candidates, theta, previous: len(candidates) >= n_resonances or len(candidates) == previous)
    passes = first.passes
    n_wanted, dropped, widenings, basis_kept = passes.n_wanted, passes.dropped, passes.widenings, passes.basis_kept
    n_converged, rayleigh_change, applications = int(passes.theta.size), passes.rayleigh_change, passes.applications
    candidates, second_info, complete_text = passes.candidates[:n_resonances], None, ''
    # |k^2 - k_t^2| from which on a mode nearer than the farthest listed one can be missing, on which side, and the text
    complete_distance, gap_side, gap_warning = math.inf, '', ''
    high_edge = (_high_edge(omega_target, candidates, first_shift, passes.theta)
                 if spectral_map == 'shift_invert' and candidates else None)
    if high_edge is not None:
        complete_distance, gap_side = high_edge[0], 'above'
        gap_warning = _gap_warning(high_edge[1], 'above', False)
        warnings.append(gap_warning)
    if spectral_map == 'squared_cayley' and candidates:
        complete_from = _reach_below(first.shift, passes.theta)   # omega
        low_gap = _low_gap(omega_target, candidates, first.shift, passes.theta)
        if low_gap is not None and not line_factor:
            low_shift = (low_gap[0] / C0) * (low_gap[1] / C0)
            half_width = 0.5 * math.log(low_gap[1] / low_gap[0])
            theta_needed = 0.25 / (math.sinh(half_width) ** 2 + math.sin(_REACH_PHASE) ** 2)   # _log_reach = half_width
            # the first pass's other vectors go before the second factor (views: copies of the n kept ones)
            candidates = [candidate[:-1] + (candidate[-1].copy(),) for candidate in candidates]
            passes = first.passes = None
            second = search(low_shift, None, min(LOW_SEARCH_PAIRS, n_free - 2),
                            lambda found, theta, previous: _log_reach(theta) >= half_width,
                            name='second search, below the target: ')
            _check_low_search(host_operator, b_mass, target_squared, second.passes, theta_needed,
                              eigen_solver.factorization, low_shift)
            dropped['low_q'] += [omega for omega in second.passes.dropped['low_q']
                                 if all(abs(omega - known) > 1e-6 * abs(omega) for known in dropped['low_q'])]
            new = _new_modes(candidates, second.passes.candidates, n_resonances)
            candidates = sorted(candidates + new, key=lambda candidate: candidate[0])[:n_resonances]
            covered = _log_reach(second.passes.theta) >= half_width
            if covered:
                complete_from, low_gap = _reach_below(low_shift, second.passes.theta), None
            elif abs(candidates[-1][1] - omega_target) <= omega_target - low_gap[1]:   # the new modes closed the range
                low_gap = None
            second_info = {'target_wavelength': 2.0 * math.pi / math.sqrt(low_shift), 'added': len(new),
                           'factor_seconds': second.factor_seconds, 'eigen_seconds': second.eigen_seconds,
                           'operator_applications': second.passes.applications,
                           'eigenvalues_requested': second.passes.n_wanted, 'widenings': second.passes.widenings}
            first.host_bytes = max(first.host_bytes or 0, second.host_bytes or 0)
            second = None
        if low_gap is not None:
            complete_from = low_gap[1]
            complete_distance, gap_side = target_squared - (complete_from / C0) ** 2, 'below'
            gap_warning = _gap_warning(complete_from, 'below', line_factor)
            warnings.append(gap_warning)
        finite_q = not lossless
        if second_info is not None or low_gap is not None or complete_from > omega_target - candidates[-1][0]:
            complete_text = (f'complete down to {_frequency_text(complete_from)}'
                             + (' for modes of Q > 5' if finite_q else ''))
    if not lossless:
        warnings.extend(unknown_accuracy_warning((candidate[1], candidate[4]) for candidate in candidates))
    resonances = [_resonance(omega, pml_fraction, vector if field_of is None else field_of(vector), region_fraction,
                             floor, lossless)
                  for _, omega, pml_fraction, region_fraction, floor, vector in candidates]
    if len(resonances) < n_resonances:
        region_text = (f" and {dropped['region']} below the region energy fraction {min_region_fraction:g}"
                       if in_region is not None else '')
        if min_q_factor > 0.0:
            region_text += f" and {len(dropped['low_q'])} below min_q_factor {min_q_factor:g}"
        warnings.append(f'{len(resonances)} of {n_resonances} resonances found near lambda = '
                        f"{target_wavelength * 1e9:.6g} nm ({dropped['pml']} PML resonances{region_text} dropped among "
                        f'the {n_wanted} eigenvalues nearest it): set the wavelength nearer the resonance (a coarse '
                        'mesh shifts it), raise n_resonances, or resolve the cladding and PML better (PML modes crowd '
                        'a coarse one)' + (', or lower min_region_fraction' if dropped['region'] else '')
                        + (', or lower min_q_factor' if dropped['low_q'] else '')
                        + _searched_text(passes.theta if passes is not None else None, first.shift, spectral_map))
    info = {'n_unknowns': n_unknowns, 'n_requested': n_resonances, 'target_wavelength': target_wavelength,
            'factor_host_bytes': first.host_bytes, 'factor_seconds': first.factor_seconds,
            'eigen_seconds': first.eigen_seconds, 'seconds': time.perf_counter() - started,
            'operator_applications': applications, 'eigenvalues_requested': n_wanted, 'widenings': widenings,
            'eigenvalues_converged': n_converged, 'pml_resonances_dropped': dropped['pml'], 'warnings': warnings,
            'nested_dissection': first.factor_text is None and ordering is not None, 'region': in_region is not None,
            'region_resonances_dropped': dropped['region'], 'min_region_fraction': min_region_fraction}
    if min_q_factor > 0.0:
        info.update(min_q_factor=min_q_factor, low_q_dropped=[
            (2.0 * math.pi * C0 / omega.real, omega.real / (2.0 * omega.imag)) for omega in dropped['low_q']])
    if first.factor_text is not None:
        info['factor_text'] = first.factor_text
    if first.arnoldi.startswith(('device Krylov-Schur', 'host Krylov-Schur')):
        info['arnoldi'] = first.arnoldi
    info['basis_kept'] = basis_kept
    if rayleigh_change is not None:
        info['rayleigh_change'] = rayleigh_change
    # the numbers above are the first search's
    info.update(second_search=second_info, complete_text=complete_text, complete_distance=complete_distance,
                gap_side=gap_side, gap_warning=gap_warning)
    return EigenSolve(resonances=resonances, info=info)


@dataclass(frozen=True, eq=False)
class _ShiftMode:
    """A candidate (_filtered_candidates) of one of several shifts, as fem.resonance_search merges them."""
    omega: complex
    field: np.ndarray   # its own copy of the vector
    candidate: tuple


@dataclass(frozen=True, eq=False)
class _ShiftSolve:
    """One shift of _solve_shifts: its modes, counts and seconds, and covered_range."""
    resonances: list
    info: dict
    covered: tuple


def _solve_shifts(search, request, setting_wavelength, n_free, cayley, lossless, field_of, min_q_factor, warnings,
                  started, info):
    """EigenSolve (frequency order) of a resonance_shifts.ShiftRequest: `search` of _solve_resonances once per target,
    or until the band is covered (fem.resonance_search), one factor alive at a time; info 'search': targets, band,
    shifts, shift_frequencies, unsearched [(low, high)] [Hz], complete_above_q, setting_wavelength."""
    from ...fem.resonance_search import solve_resonances_at_targets, solve_resonances_in_band
    in_band = request.band is not None
    low_q, solves, windows = [], [], []
    band = tuple(2.0 * math.pi * edge for edge in request.band) if in_band else None

    def enough(candidates, theta, previous):   # band: what was dropped is met by a further shift, not by a wider pass
        return in_band or len(candidates) >= request.n_resonances or len(candidates) == previous

    def solve_at(frequency, n_resonances):
        omega = 2.0 * math.pi * frequency
        request.tell(covered_fraction(windows, band) if in_band else len(solves) / len(request.targets), len(solves),
                     frequency)
        name = f'near {wavelength_text(frequency)}: '
        shift = (omega / C0) ** 2 * (1.0 + SHIFT_RELATIVE_OFFSET)
        n_kept = n_free if in_band else n_resonances
        found = search(shift, None, min(2 * n_resonances + 10, n_free - 2), enough, name=name, near=omega,
                       n_kept=n_kept)
        passes = found.passes
        kept = [candidate for candidate in passes.candidates[:n_kept]
                if not in_band or band[0] <= candidate[1].real < band[1]]
        _join_omegas(low_q, [low for low in passes.dropped['low_q'] if not in_band or band[0] <= low.real < band[1]])
        if not in_band:
            if len(kept) < n_resonances:
                warnings.append(f"{name}{len(kept)} of {n_resonances} resonances found ({passes.dropped['pml']} PML "
                                f"resonances and {len(passes.dropped['low_q'])} below min_q_factor dropped): search "
                                "'band' goes on past them")
            elif cayley and (gap := _low_gap(omega, kept, shift, passes.theta)) is not None:
                warnings.append(f'{name}resonances below {_frequency_text(gap[1])} can be missing although they lie '
                                "nearer than the farthest one listed: search 'band' covers such a range")
            elif not cayley and (edge := _high_edge(omega, kept, shift, passes.theta)) is not None:
                warnings.append(f'{name}resonances above {_frequency_text(edge[1])} can be missing although they lie '
                                "nearer than the farthest one listed: search 'band' covers such a range")
        modes = []
        for candidate in kept:
            vector = candidate[-1].copy()   # a view would keep the whole block of the pass
            modes.append(_ShiftMode(candidate[1], vector, candidate[:-1]))
        covered = covered_range(passes.theta, shift, cayley)
        windows.append(covered[:2])
        solves.append(_ShiftSolve(modes, {
            'warnings': [], 'factor_seconds': found.factor_seconds, 'eigen_seconds': found.eigen_seconds,
            'operator_applications': passes.applications, 'eigenvalues_requested': passes.n_wanted,
            'eigenvalues_converged': int(passes.theta.size), 'widenings': passes.widenings,
            'pml_resonances_dropped': passes.dropped['pml'], 'region_resonances_dropped': passes.dropped['region'],
            'factor_host_bytes': found.host_bytes or 0, 'factor_text': found.factor_text, 'arnoldi': found.arnoldi},
            covered))
        return solves[-1]

    same = 2.0 * SAME_MODE_FREQUENCY, SAME_MODE_RESIDUAL   # of omega^2
    if in_band:
        merged = solve_resonances_in_band(solve_at, *request.band, request.n_resonances, request.max_resonances,
                                          covered=lambda solve: solve.covered[:2], frequency_text=wavelength_text,
                                          same=same)
    else:
        merged = solve_resonances_at_targets(solve_at, request.targets, request.n_resonances, same=same)
    warnings.extend(merged.info['warnings'])
    modes = merged.resonances
    if not modes:
        dropped = f'{len(low_q)} below min_q_factor {min_q_factor:g} and ' if min_q_factor > 0.0 else ''
        warnings.append(f"no resonance found; {dropped}{merged.info['pml_resonances_dropped']} PML resonances left out")
    if not lossless:
        warnings.extend(unknown_accuracy_warning((mode.omega, mode.candidate[4]) for mode in modes))
        setting = 2.0 * math.pi * C0 / setting_wavelength
        far = [f'{2.0e9 * math.pi * C0 / mode.omega.real:.6g}' for mode in modes
               if abs(mode.omega.real / setting - 1.0) > FAR_FROM_SETTING]
        if far:
            warnings.append(f"resonance at {', '.join(far)} nm: more than {FAR_FROM_SETTING:.0%} from the frequency of "
                            f'the wavelength setting ({1e9 * setting_wavelength:.6g} nm), whose absorbing layers and '
                            'losses were used. Set the wavelength nearer to them and search again')
    resonances = [_resonance(mode.omega, mode.candidate[2], mode.field if field_of is None else field_of(mode.field),
                             mode.candidate[3], mode.candidate[4], lossless) for mode in modes]
    first = solves[0].info
    n_requested = request.max_resonances if in_band else request.n_resonances * len(request.targets)
    info.update({key: merged.info[key] for key in (
        'factor_seconds', 'eigen_seconds', 'operator_applications', 'eigenvalues_requested', 'eigenvalues_converged',
        'widenings', 'pml_resonances_dropped', 'region_resonances_dropped', 'factor_host_bytes')})
    info.update(n_requested=n_requested, target_wavelength=math.nan, seconds=time.perf_counter() - started,
                warnings=warnings, basis_kept=False, second_search=None, complete_text='', complete_distance=math.inf,
                gap_side='', gap_warning='')
    if min_q_factor > 0.0:
        low_q.sort(key=lambda omega: omega.real)
        info.update(min_q_factor=min_q_factor, low_q_dropped=[
            (2.0 * math.pi * C0 / omega.real, omega.real / (2.0 * omega.imag)) for omega in low_q])
    if first['factor_text'] is not None:
        info.update(factor_text=first['factor_text'], nested_dissection=False)
    if first['arnoldi'].startswith(('device Krylov-Schur', 'host Krylov-Schur')):
        info['arnoldi'] = first['arnoldi']
    info['search'] = {'targets': list(request.targets) or None, 'band': list(request.band) if in_band else None,
                      'shifts': len(solves), 'shift_frequencies': merged.info.get('shift_frequencies',
                                                                                  list(request.targets)),
                      'unsearched': merged.info.get('unsearched', []),
                      'complete_above_q': 0.0 if lossless else max(solve.covered[2] for solve in solves),
                      'setting_wavelength': setting_wavelength}
    return EigenSolve(resonances=resonances, info=info)


def _join_omegas(known, found) -> None:
    """Add to `known` the omegas `found` by one shift that it lacks (within 1e-6): equal ones of one shift are the
    members of a degenerate set and each count."""
    waiting = list(known)
    for omega in found:
        same = next((other for other in waiting if abs(omega - other) <= 1e-6 * abs(omega)), None)
        if same is None:
            known.append(omega)
        else:
            waiting.remove(same)


def _searched_text(theta, shift, spectral_map) -> str:
    """End of the warning of a short list: the range that the pairs `theta` cover and the search that goes past it."""
    low, high = (0.0, 0.0) if theta is None else covered_range(theta, shift, spectral_map == 'squared_cayley')[:2]
    return ((f'. Looked at: {_frequency_text(low)} to {_frequency_text(high)}' if 0.0 < low < high < math.inf else '')
            + ". To search farther, use search 'band' of the eigenfrequency study: what is left out does not end it")


def _release_factors(owned):
    """Release and forget the own factors in `owned` (GPU library memory is invisible to the pools)."""
    while owned:
        release = getattr(owned.pop(), 'release', None)   # a host SuperLU Factorization has none (numpy memory)
        if release is not None:
            release()


# ---- completeness of a search (module header) ----
def _completeness_text(info) -> str:
    """End of EigenSolve.summary(): the frequency down to which the list is complete."""
    return _text_per_order(info, lambda part: f"; {part['complete_text']}" if part.get('complete_text') else '')


def _text_per_order(info, text_of) -> str:
    """text_of(info), or of every azimuthal order (body_of_revolution.merge_order_solves) with its number."""
    if not info.get('per_order'):
        return text_of(info)
    texts = [(part['azimuthal_order'], text_of(part)) for part in info['per_order']]
    return ''.join(f'; m = {order}: {text[2:]}' for order, text in texts if text)


def _second_search_text(info) -> str:
    """End of EigenSolve.solver_summary(): the second search."""
    return _text_per_order(info, _one_second_search_text)


def _one_second_search_text(info) -> str:
    second = info.get('second_search')
    return '' if second is None else (
        f"; second search near lambda = {second['target_wavelength'] * 1e9:.6g} nm, because modes below the target "
        f"could be missing: {second['added']} added (factorisation {second['factor_seconds']:.3g} s, eigs "
        f"{second['eigen_seconds']:.3g} s, {second['operator_applications']} operator applications)")


def _theta_at(omega, shift) -> float:
    """|theta| of a real omega [rad/s] > 0 on the squared Cayley map about `shift` (k^2)."""
    return 0.25 / max(math.sinh(math.log(omega / (C0 * math.sqrt(shift)))) ** 2, 1e-300)


def _log_reach(theta) -> float:
    """Largest u so that the pairs `theta` hold every mode with |ln |omega / omega_s|| < u and |arg omega| <=
    _REACH_PHASE (inf: the whole spectrum was found)."""
    smallest = float(np.min(np.abs(theta), initial=math.inf))
    if smallest <= 0.0:
        return math.inf
    squared = 0.25 / smallest - math.sin(_REACH_PHASE) ** 2   # |sinh(u + i v)|^2 = sinh(u)^2 + sin(v)^2
    return math.asinh(math.sqrt(squared)) if squared > 0.0 else 0.0


def _high_edge(omega_target, candidates, shift, theta):
    """(|k^2 - k_t^2| up to which the shift-invert pairs `theta` about `shift` hold every mode, omega [rad/s] above
    which one of |arg omega| <= _REACH_PHASE can be missing) when a mode nearer omega_target than the farthest of
    `candidates` (nearest first) can be, else None."""
    smallest = float(np.min(np.abs(theta), initial=math.inf))
    radius = math.inf if smallest <= 0.0 else 1.0 / smallest   # about the shift
    if ((omega_target + candidates[-1][0]) / C0) ** 2 <= shift + radius * (1.0 + _REACH_TOLERANCE):
        return None
    # |k^2 - shift| = radius at k = |k| exp(i phase): |k|^4 - 2 cos(2 phase) shift |k|^2 + shift^2 = radius^2
    half = math.cos(2.0 * _REACH_PHASE) * shift
    edge = half + math.sqrt(max(half ** 2 - shift ** 2 + radius ** 2, 0.0))
    return (radius - abs(shift - (omega_target / C0) ** 2),
            max(C0 * math.sqrt(edge) * math.cos(_REACH_PHASE), omega_target))


def _reach_below(shift, theta) -> float:
    """omega [rad/s] down to which the pairs `theta` about `shift` hold every mode (_log_reach)."""
    return C0 * math.sqrt(shift) * math.exp(-_log_reach(theta))


def _low_gap(omega_target, candidates, shift, theta):
    """(low, high) omega [rad/s] between which a mode nearer omega_target than the farthest of `candidates` (nearest
    first) can be missing from the pairs `theta` about `shift`, None when none can or when only omega below
    LOW_SEARCH_FLOOR omega_target were not searched."""
    lowest = omega_target - candidates[-1][0]
    smallest = float(np.min(np.abs(theta), initial=math.inf))
    if lowest > 0.0 and _theta_at(lowest, shift) >= smallest * (1.0 - _REACH_TOLERANCE):
        return None
    low, high = max(lowest, LOW_SEARCH_FLOOR * omega_target), _reach_below(shift, theta)
    return (low, high) if high > low else None


def _new_modes(known, found, n_resonances) -> list:
    """The candidates `found` by a second search that belong in the list of the n_resonances nearest: nearer than the
    farthest of a full list `known`, and no mode of it. Modes of almost one omega are compared by their vectors: of a
    degenerate set whose first member is known, the vector farthest from the span of the known ones is taken, then the
    next one, so that every member enters once."""
    limit = known[-1][0] * (1.0 - _REACH_TOLERANCE) if len(known) >= n_resonances else math.inf
    waiting = [candidate for candidate in found if candidate[0] < limit]
    new = []
    while waiting:
        omega = waiting[0][1]
        group = [candidate for candidate in waiting if abs(candidate[1] - omega) <= SAME_MODE_FREQUENCY * abs(omega)]
        waiting = [candidate for candidate in waiting if not any(candidate is member for member in group)]
        basis = [candidate[-1] for candidate in known if abs(candidate[1] - omega)
                 <= 2.0 * SAME_MODE_FREQUENCY * abs(omega)]
        while group:
            remainders = [_distance_to_span(candidate[-1], basis) for candidate in group]
            farthest = int(np.argmax(remainders))
            if remainders[farthest] <= SAME_MODE_RESIDUAL:
                break
            candidate = group.pop(farthest)
            basis.append(candidate[-1])
            new.append(candidate[:-1] + (candidate[-1].copy(),))
    return new


def _distance_to_span(vector, basis) -> float:
    """Norm of what is left of the unit vector along `vector` outside the span of the vectors `basis`."""
    vector = vector / np.linalg.norm(vector)
    if not basis:
        return 1.0
    orthonormal = np.linalg.qr(np.stack(basis, axis=1))[0]
    return float(np.linalg.norm(vector - orthonormal @ (orthonormal.conj().T @ vector)))


def _frequency_text(omega) -> str:
    """'f = 4.51e+13 Hz (lambda = 6647 nm)' of a real omega [rad/s]."""
    return f'f = {omega / (2.0 * math.pi):.4g} Hz (lambda = {2.0e9 * math.pi * C0 / omega:.4g} nm)'


def _gap_warning(omega, side, line_factor) -> str:
    """Warning that modes 'below' / 'above' (side) omega [rad/s] can be missing (line_factor: no second search beside
    it)."""
    return (f'resonances {side} {_frequency_text(omega)} can be missing although they lie nearer the target than the '
            'farthest one listed: '
            + ('the second search that looks for them needs a factorisation of its own, which is not made beside the '
               "factors of a line_block 'shifted' solver. Set that role to Automatic, or ask" if line_factor else
               'too many candidates of the absorbing layers lie there. Ask')
            + ' for fewer resonances; to see what is missing, search with the target wavelength there')


def _check_low_search(host_operator, b_mass, target_squared, passes, theta_needed, factorization, low_shift):
    """RuntimeError when the second search ran on an inaccurate factor: one of its modes misses L u + k^2 M u = 0 (on
    the host operator L + k_t^2 M) by more than LOW_SEARCH_RESIDUAL of |k^2 M u|, or a static field, which an exact
    factor maps to theta = 0, ranks inside the gap (|theta| > theta_needed)."""
    error = 0.0
    for _, omega, *_, vector in passes.candidates:
        k_squared = (omega / C0) ** 2
        weighted = b_mass.times(vector)   # B u = -M u
        remainder = host_product(host_operator, vector) + (target_squared - k_squared) * weighted
        error = max(error, float(np.linalg.norm(remainder) / np.linalg.norm(k_squared * weighted)))
    if error <= LOW_SEARCH_RESIDUAL and passes.dropped['static_theta'] <= theta_needed:
        return
    reason = (f'one of its modes misses the equation by {error:.2g} (limit {LOW_SEARCH_RESIDUAL:g})'
              if not error <= LOW_SEARCH_RESIDUAL else 'static fields appear among its modes')
    raise RuntimeError(
        f'the second search near lambda = {2.0e9 * math.pi / math.sqrt(low_shift):.6g} nm, for modes below the target, '
        f"is not accurate enough: {reason}. Set 'factorization' of the eigen solver to a double precision one (now "
        f'{factorization}), or ask for fewer resonances so that no second search is needed')


def single_basis_search(polished, spectral_map) -> bool:
    """Whether solve_resonances keeps a complex64 device Krylov basis: a polished search on a map of
    SINGLE_BASIS_SPECTRAL_MAPS (the memory / time estimators ask the same)."""
    if spectral_map not in SPECTRAL_MAPS:
        raise ValueError(f"spectral_map must be one of {', '.join(SPECTRAL_MAPS)}, got {spectral_map!r}")
    return bool(polished) and spectral_map in SINGLE_BASIS_SPECTRAL_MAPS


def _is_complex(host_operator) -> bool:
    """Whether a scipy sparse operator has a non-zero imaginary entry (PML, loss)."""
    return bool(np.any(host_operator.data.imag)) if np.iscomplexobj(host_operator.data) else False


def _real_definite_pencil(host_operator, b_mass, row_scale, free, definite_mass) -> bool:
    """Whether a polished search's pencil (D A, D B) is real symmetric with D B definite, so every eigenvalue is real
    (module header "Real spectra"): A, B and D without imaginary part, and D B of one sign on the free rows for a
    diagonal B, definite_mass True (the caller's word) for a sparse one; definite_mass False: never. Only the values
    decide: a gauge-complex A (j k_z, j m entries) or a complex Bloch phase reads as complex (no change)."""
    if definite_mass is False or _is_complex(host_operator):
        return False
    if row_scale is not None and np.any(np.asarray(row_scale).imag):
        return False
    if b_mass.matrix is not None:
        return bool(definite_mass) and not _is_complex(b_mass.matrix)
    diagonal = b_mass.diagonal if row_scale is None else np.asarray(row_scale) * b_mass.diagonal
    if np.any(diagonal.imag):
        return False
    values = diagonal.real[free]
    return bool(values.size) and bool(np.all(values > 0.0) or np.all(values < 0.0))


def _lossless_pencil(host_operator, b_mass, metric, free, symmetric) -> bool:
    """Whether G A and G M (G = diag(metric), real) are Hermitian on the free rows: the model has no absorbing layer,
    loss or gain, and every k^2 of a mode with u^H G M u != 0 is real. symmetric: G A is complex symmetric, so it has to
    be real; else up to round-off, and the diagonal decides for almost every lossy model, so that only lossless ones pay
    for a transpose."""
    import scipy.sparse
    metric = np.asarray(metric)
    if np.any(metric.imag[free] != 0.0):
        return False
    metric = metric.real

    def hermitian(matrix):
        if not np.iscomplexobj(matrix.data):
            return True   # symmetric in G, or a real mass
        diagonal = matrix.diagonal()[free]
        n_imaginary = int(np.count_nonzero(matrix.data.imag))
        # nothing but the diagonal has imaginary parts: no phases that could leave round-off there
        if n_imaginary == int(np.count_nonzero(matrix.diagonal().imag)) or symmetric:
            return n_imaginary == 0
        if np.any(np.abs(diagonal.imag) > _LOSSLESS_DIAGONAL * np.abs(diagonal)):
            return False
        scaled = (scipy.sparse.diags(metric) @ matrix).tocsr()
        largest = float(np.max(np.abs(scaled.data), initial=0.0))
        difference = (scaled - scaled.conj().T).tocsr()
        difference.data[np.repeat(~free, np.diff(difference.indptr)) | ~free[difference.indices]] = 0.0   # pinned rows
        return float(np.max(np.abs(difference.data), initial=0.0)) <= _LOSSLESS_ASYMMETRY * largest
    mass_real = not np.any(b_mass.diagonal.imag) if b_mass.matrix is None else hermitian(b_mass.matrix)
    return mass_real and hermitian(host_operator)


def _rayleigh_shifts(host_operator, b_mass, vectors, left_scale, left_weights) -> np.ndarray:
    """mu = k_t^2 - k^2 of A u = mu M u per column of host vectors (n, k), as quotients with the left vectors of
    _decay_floors; NaN where a left vector and M u are nearly orthogonal (no quotient)."""
    left = left_scale[:, None] * vectors if left_scale is not None else np.conj(vectors) * left_weights[:, None]
    weighted = -b_mass.times(vectors)   # M u
    norms = np.sum(left * weighted, axis=0)
    clear = np.abs(norms) > _LEAST_QUOTIENT_NORM * np.linalg.norm(left, axis=0) * np.linalg.norm(weighted, axis=0)
    products = np.sum(left * host_product(host_operator, vectors), axis=0)
    return np.where(clear, products / np.where(clear, norms, 1.0), np.nan)


def _decay_floors(host_operator, b_mass, target_squared, candidates, pass_vectors, left_scale, left_weights,
                  inverse) -> list:
    """Floor of |Im omega| [rad/s] of each candidate (module header "Accuracy of Q"): pass_vectors (n, k) of a polished
    pass (second order), None else; left_scale (n,) D of the left vectors D u, None: conj(u) left_weights; inverse(r):
    a solve with the factor of the search, once per candidate that the cheap bound leaves unresolved."""
    if not candidates:
        return []
    operator_diagonal = np.abs(host_operator.diagonal())
    mass_diagonal = np.abs(b_mass.diagonal if b_mass.matrix is None else b_mass.matrix.diagonal())
    floors, others = [], None
    if pass_vectors is not None and left_scale is not None:
        norms, products = np.empty((2, pass_vectors.shape[1]), dtype=np.complex128)
        for column in range(norms.size):   # one at a time: no second copy of the block
            vector = pass_vectors[:, column]
            left = left_scale * vector
            norms[column], products[column] = -left @ b_mass.times(vector), left @ host_product(host_operator, vector)
        others = np.abs(norms) > 0.0
        shifts = np.where(others, products, 0.0) / np.where(others, norms, 1.0)   # mu_i, their Rayleigh quotients
        reach = float(np.max(np.abs(shifts[others]), initial=0.0))
    for _, omega, _, _, _, vector in candidates:
        shift = target_squared - (omega / C0) ** 2   # mu
        weighted = -b_mass.times(vector)             # M u
        residual = host_product(host_operator, vector) - shift * weighted
        left = left_scale * vector if left_scale is not None else vector.conj() * left_weights
        norm = abs(complex(left @ weighted))
        if not norm > 0.0:
            floors.append(math.inf)
            continue
        size = np.abs(left) * (2.0 * operator_diagonal + abs(shift) * mass_diagonal) * np.abs(vector)
        error = (abs(complex(left @ residual)) + float(np.finfo(np.float64).eps) * float(np.linalg.norm(size))) / norm
        if others is not None:
            scaled = left_scale * residual
            shares = np.abs(scaled @ pass_vectors) ** 2 / np.where(others, np.abs(norms), math.inf)
            distances = np.abs(shifts - shift)
            own = distances <= SAME_PAIR_DISTANCE * abs(target_squared)
            found = float(np.sum(np.where(own, 0.0, shares / np.where(own, 1.0, distances))))
            massive = mass_diagonal > 0.0
            whole = float(np.sum(np.abs(scaled[massive] * residual[massive]) / mass_diagonal[massive]))
            rest = whole / max(reach - abs(shift), 1e-3 * reach)   # as if all of it were just beyond the found pairs
            to_floor = FLOOR_SAFETY * C0 ** 2 / (2.0 * omega.real)
            if to_floor * (error + (found + rest) / norm) >= abs(omega.imag):
                rest = min(rest, abs(complex(scaled @ np.asarray(inverse(residual)))))   # sum c_i^2 / (mu_i - mu)
            error += (found + rest) / norm
        floors.append(FLOOR_SAFETY * error * C0 ** 2 / (2.0 * omega.real))
    return floors


@dataclass(eq=False)
class _ShiftSearch:
    """One search of solve_resonances about the spectral parameter `shift`: its _EigenPasses (None once dropped), the
    Arnoldi kind, and the bytes, text and seconds of its factor, which is released."""
    passes: object
    arnoldi: object
    host_bytes: object
    factor_text: object
    factor_seconds: float
    eigen_seconds: float
    shift: float


@dataclass(frozen=True, eq=False)
class _EigenPasses:
    """The eigs passes of solve_resonances: the last pass's theta, host vectors, candidates (_filtered_candidates),
    dropped counts and Rayleigh change; applications / widenings of all passes, final eigenpairs wanted, converged."""
    theta: np.ndarray
    vectors: np.ndarray
    candidates: list
    dropped: dict
    rayleigh_change: object   # float or None
    applications: int
    widenings: int
    n_wanted: int
    converged: bool
    basis_kept: bool


def _widened_start(start_vector, vectors, free):
    """Start vector of a widening without a kept decomposition (S5a): the earlier random start plus the earlier
    pass's unit Ritz vectors, each part of equal norm (the found directions enter the new Krylov
    space at once, the random part keeps every other direction reachable), pinned rows 0."""
    vectors = np.asarray(vectors)
    if not vectors.size:
        return start_vector
    found = np.sum(vectors / np.maximum(np.linalg.norm(vectors, axis=0), 1e-300), axis=1)
    found_norm = float(np.linalg.norm(found))
    if not found_norm > 0.0:
        return start_vector
    widened = start_vector / np.linalg.norm(start_vector) + found / found_norm
    widened[~free] = 0.0
    return widened


def _energy_weights(energy_weights, n_unknowns):
    """(n,) float64 weights or a scipy CSR energy matrix of n_unknowns rows: float64 when real (also a complex one
    without imaginary part), else complex128 (Hermitian: Bloch P^H W P); ValueError otherwise."""
    import scipy.sparse
    if scipy.sparse.issparse(energy_weights):
        if energy_weights.shape != (n_unknowns, n_unknowns):
            raise ValueError(f'solve_resonances needs an ({n_unknowns}, {n_unknowns}) energy matrix, got shape '
                             f'{energy_weights.shape}')
        energy_weights = energy_weights.tocsr()
        if np.iscomplexobj(energy_weights.data):
            if np.any(energy_weights.data.imag != 0.0):   # Bloch phases: the filter's complex product
                return energy_weights.astype(np.complex128, copy=False)
            energy_weights = energy_weights.real   # real: the filter's float64 products of Re v and Im v
        return energy_weights.astype(np.float64, copy=False)
    energy_weights = np.asarray(energy_weights, dtype=np.float64).ravel()
    if energy_weights.size != n_unknowns:
        raise ValueError(f'solve_resonances needs one energy weight per unknown ({n_unknowns}), got '
                         f'{energy_weights.size}')
    return energy_weights


class _ResonanceFilter:
    """A, B = -M, the energy weights W, the window / region rows and the polish row scale D of solve_resonances:
    per-column measures of a pass's Ritz vectors, one sparse operator at a time over column blocks. On the device
    (on_gpu) the sparse operators stay on the host between passes: each measures call returns the pool's cached blocks,
    uploads one operator (solvers.device_matrices: float64 when real; symmetric: lower triangle + diagonal, probed;
    a complex Hermitian W of Bloch phases full complex128), applies it to every block of FILTER_DEVICE_BLOCK_COLUMNS and frees it before the next (beside an own factor
    the filter never holds two; device_mass: the solves' device copy of a sparse B, read instead). On the host: blocks
    of FILTER_BLOCK_COLUMNS. quotients False (plain shift-invert, no polish): A and B are neither kept nor applied, their
    measures are 0."""
    _MEASURES = ('mass', 'operator', 'scaled_operator', 'scaled_mass', 'energy', 'window', 'region')

    def __init__(self, host_operator, b_mass, energy_weights, in_window, in_region, row_scale, on_gpu,
                 quotients=True, device_mass=None, symmetric=False):
        if on_gpu:
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        self.on_gpu = bool(on_gpu)
        self.symmetric = bool(symmetric)   # device storage of A, a sparse B / W: lower triangle + diagonal
        self.quotients = bool(quotients)
        self.operator = host_operator.tocsr() if self.quotients else None   # host; uploaded per measures call
        self.mass_diagonal = b_mass.matrix is None
        self.mass = (None if not self.quotients else
                     xp.asarray(b_mass.diagonal)[:, None] if self.mass_diagonal else b_mass.matrix)
        self.device_mass = device_mass if self.on_gpu else None
        self.weights_diagonal = isinstance(energy_weights, np.ndarray)
        # float32 rows (kept for the whole search): the 0 / 1 window and region exactly, diagonal energy weights to 6e-8
        # relative, which only moves the PML / region fractions the filter compares with its thresholds (energies
        # themselves are summed in float64: |v|^2 float64 x float32 promotes); B and D stay complex128 (Rayleigh polish)
        self.weights = (xp.asarray(energy_weights, dtype=np.float32)[:, None] if self.weights_diagonal
                        else energy_weights.tocsr())
        # a complex sparse W is Hermitian (Bloch P^H W P), never complex symmetric: full storage, complex product
        self.weights_real = self.weights_diagonal or not np.iscomplexobj(self.weights.data)
        self.window = xp.asarray(in_window, dtype=np.float32)[:, None]
        self.region = None if in_region is None else xp.asarray(in_region, dtype=np.float32)[:, None]
        self.row_scale = None if row_scale is None else xp.asarray(row_scale)[:, None]

    def _applied_form(self, matrix, diagonal, kept=None, real=None, symmetric=None):
        """The operator measures applies: a diagonal column as stored, a sparse one on the host as is, on the device
        `kept` (an uploaded copy the caller holds) or a fresh device_matrix upload the caller frees after use (real:
        float64 storage, None: float64 when the values are real; symmetric storage when the search is, unless
        `symmetric` says otherwise)."""
        if diagonal or not self.on_gpu:
            return matrix
        if kept is not None:
            return kept
        from ...solvers.device_matrices import device_matrix
        return device_matrix(matrix, symmetric=self.symmetric if symmetric is None else symmetric, real=real)

    def measures(self, vectors) -> dict:
        """Host (k,) arrays per column v of host vectors (n, k): mass v^H B v, operator v^H A v, scaled_operator
        v^T D A v, scaled_mass v^T D B v (D = 1 without a row scale), energy / window / region sums of the row energies
        |v|^2 w or Re(conj(v) (W v)) (all rows / in_window / in_region; region 0 without one)."""
        xp = self.xp
        n_columns = vectors.shape[1]
        width = FILTER_DEVICE_BLOCK_COLUMNS if self.on_gpu else FILTER_BLOCK_COLUMNS
        blocks = [slice(start, min(start + width, n_columns)) for start in range(0, n_columns, width)]
        result = {name: np.zeros(n_columns, dtype=np.complex128) for name in self._MEASURES}
        if self.on_gpu:   # the solves' cached vectors go back to the device before the uploads (factor beside them)
            from ...core.gpu_memory import release_cached_blocks
            release_cached_blocks()

        def columns_of(block):
            return xp.asarray(np.ascontiguousarray(vectors[:, block]), dtype=np.complex128)

        def to_host(parts):   # one read per block and operator
            return parts.get() if xp is not np else parts
        weights = self._applied_form(self.weights, self.weights_diagonal, real=self.weights_real,
                                     symmetric=None if self.weights_real else False)
        for block in blocks:
            columns = columns_of(block)
            if self.weights_diagonal:
                energies = xp.abs(columns) ** 2 * weights
            elif not self.weights_real:   # Hermitian W (Bloch): Re(conj(v) (W v)) per row, one complex product
                energies = xp.real(xp.conj(columns) * (weights @ columns))
            else:   # W real: Re(conj(v) W v) = Re v W Re v + Im v W Im v, one real product (no complex copy of W)
                n_block = columns.shape[1]
                parts = xp.concatenate((columns.real, columns.imag), axis=1)
                products = weights @ parts
                energies = parts[:, :n_block] * products[:, :n_block] + parts[:, n_block:] * products[:, n_block:]
                del parts, products
            del columns
            region = (xp.zeros(energies.shape[1], dtype=np.float64) if self.region is None
                      else xp.sum(energies * self.region, axis=0))
            parts = to_host(xp.stack((xp.sum(energies, axis=0), xp.sum(energies * self.window, axis=0), region)))
            del energies
            result['energy'][block], result['window'][block], result['region'][block] = parts
        del weights
        if self.quotients:
            for names, matrix, diagonal, kept in ((('operator', 'scaled_operator'), self.operator, False, None),
                                                  (('mass', 'scaled_mass'), self.mass, self.mass_diagonal,
                                                   self.device_mass)):
                applied_by = self._applied_form(matrix, diagonal, kept)
                for block in blocks:
                    columns = columns_of(block)
                    scaled = columns if self.row_scale is None else self.row_scale * columns   # D v (v^T D = (D v)^T)
                    if self.on_gpu and self.symmetric and not diagonal:   # untransposed L products (bilinear)
                        parts = to_host(xp.stack((applied_by.bilinear(xp.conj(columns), columns),
                                                  applied_by.bilinear(scaled, columns))))
                    else:
                        applied = (applied_by * columns if diagonal else applied_by @ columns if self.on_gpu
                                   else host_product(applied_by, columns))
                        parts = to_host(xp.stack((xp.sum(xp.conj(columns) * applied, axis=0),
                                                  xp.sum(scaled * applied, axis=0))))
                        del applied
                    del columns, scaled
                    result[names[0]][block], result[names[1]][block] = parts
                del applied_by
        return result


def region_filter(in_region, min_region_fraction, n_unknowns):
    """(bool (n,) region rows or None, min_region_fraction as float) checked: ValueError for a wrong size, a fraction
    outside [0, 1] or a fraction > 0 without a region."""
    min_region_fraction = float(min_region_fraction)
    if not 0.0 <= min_region_fraction <= 1.0:
        raise ValueError(f'min_region_fraction must lie in [0, 1], got {min_region_fraction!r}')
    if in_region is None:
        if min_region_fraction > 0.0:
            raise ValueError(f'min_region_fraction {min_region_fraction:g} needs a region (in_region)')
        return None, min_region_fraction
    in_region = np.asarray(in_region, dtype=bool).ravel()
    if in_region.size != n_unknowns:
        raise ValueError(f'solve_resonances needs one region flag per unknown ({n_unknowns}), got {in_region.size}')
    return in_region, min_region_fraction


def element_region_rows(dofs, free, element_mask) -> np.ndarray:
    """Bool per free unknown (dofs indices `free`) of a fem DofMap (element_position, element_dofs, n_dofs): the dofs of
    the elements in element_mask (bool per mesh element; elements outside the map are skipped)."""
    positions = dofs.element_position[np.asarray(element_mask, dtype=bool)]
    rows = np.zeros(int(dofs.n_dofs), dtype=bool)
    rows[dofs.element_dofs[positions[positions >= 0]].ravel()] = True
    return rows[np.asarray(free)]


def resonance_filter_time_item(backend, unknowns, filter_entries, eigenpairs, symmetric=False, single_basis=False):
    """Run-time TimeItem of the resonance filter per eigenpair of a pass (_ResonanceFilter; filter_entries = stored
    entries of A and a sparse B / W): on the gpu the column uploaded once per operator (3), the pass's operator uploads
    shared by its eigenpairs, the sparse products and ~14 vector passes; on the cpu the batched host product (matrix
    read once per FILTER_BLOCK_COLUMNS). symmetric (solve_resonances(symmetric=True)): device lower triangles, half the
    upload bytes, the quotient measures read them twice (bilinear); single_basis: the parked basis rows are complex64.
    Count: the first pass, a guess up to the widenings."""
    from ...core import time_estimate as te
    from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES
    vector_bytes = COMPLEX128_BYTES * float(unknowns)
    if backend == 'gpu':
        storage = 0.5 if symmetric else 1.0   # lower triangle + diagonal (real values: 12 of 20 B, not counted)
        uploads = storage * COMPLEX128_CSR_ENTRY_BYTES * float(filter_entries) / max(float(eigenpairs), 1.0)
        # + the Krylov basis parked on the host (_parked_decomposition): ~5 rows per eigenpair (basis 5 x wanted),
        # complex64 rows on a single_basis_search
        parked_rows = 5.0 * vector_bytes * (0.5 if single_basis else 1.0)
        ops = (te.Transfer(3.0 * vector_bytes + uploads + parked_rows),
               te.Spmv(float(unknowns), (2.0 if symmetric else 1.0) * float(filter_entries), COMPLEX128_BYTES),
               te.Elementwise(12.0 * vector_bytes, 2.0 * vector_bytes, launches=2), te.PythonCalls(2))
    else:
        ops = (te.HostStream(COMPLEX128_CSR_ENTRY_BYTES * float(filter_entries) / FILTER_BLOCK_COLUMNS
                             + COMPLEX128_BYTES * float(filter_entries) + 14.0 * vector_bytes), te.PythonCalls(2))
    passes = 2 ** (MAX_WIDENINGS + 1) - 1   # eigenpairs doubled per widening
    return te.TimeItem(FILTER_ITEM, 'eigenpair', float(eigenpairs), 'guess',
                       ops, limit=float(eigenpairs) * passes)


def _filtered_candidates(theta, vectors, spectral_map, shift, resonance_filter, omega_target, polish,
                         min_region_fraction=0.0, real_spectrum=False, min_q_factor=0.0, quotients=None):
    """(candidates (|omega - omega_t|, omega, pml_fraction, region_fraction, floor of Im omega (NaN: not estimated yet),
    vector) nearest first, dropped counts {'pml', 'region'}, 'low_q' (omegas of the decaying ones below min_q_factor,
    nearest first) and 'static_theta', the largest |theta| of a static one, largest relative k^2 move of the polish or
    None) of one ARPACK pass, measures from resonance_filter (a _ResonanceFilter); polish: float64 Rayleigh quotients
    of D A, D B; min_region_fraction: region; real_spectrum (_real_definite_pencil): the polished k^2 keep their real
    parts (module header "Real spectra"); quotients(vectors) -> k^2, taken without a polish for the pairs that a mode
    next to the shift hides (HIDDEN_PAIR_ROUNDING)."""
    usable = np.isfinite(theta) & (np.abs(theta) > _THETA_FLOOR * float(np.max(np.abs(theta), initial=0.0)))
    vectors = np.asarray(vectors)[:, usable]
    measures = resonance_filter.measures(vectors)
    if spectral_map == 'shift_invert':
        k_squared = shift + 1.0 / theta[usable]
    else:
        k_squared = shift * squared_cayley_roots(theta[usable], measures['operator'], measures['mass'], shift)
    rayleigh_change = None
    if polish:   # D A complex symmetric: u^T D A u / u^T D M u is stationary, error ~ (vector error)^2
        numerators = measures['scaled_operator']
        denominators = -measures['scaled_mass']   # D M = -D B
        polished = shift - numerators / denominators   # A u = (k_t^2 - k^2) M u
        if real_spectrum:   # the ~(1e-6)^2 x gap-ratio imaginary leftover of a complex Ritz vector is no loss
            polished = polished.real.astype(np.complex128)
        rayleigh_change = float(np.max(np.abs(polished - k_squared) / np.abs(k_squared), initial=0.0))
        k_squared = polished
    elif quotients is not None and theta.size:
        sizes = np.abs(theta[usable])
        hidden = np.flatnonzero(np.finfo(np.float64).eps * float(sizes.max()) > HIDDEN_PAIR_ROUNDING * sizes)
        if hidden.size:
            found = quotients(vectors[:, hidden])
            k_squared[hidden] = np.where(np.isfinite(found), found, k_squared[hidden])
    static = (np.zeros(k_squared.shape, dtype=bool) if spectral_map == 'shift_invert'
              else np.abs(k_squared) <= STATIC_RELATIVE_K2 * shift)   # discrete gradient: no resonance
    omegas = C0 * np.sqrt(k_squared)   # principal branch: Re >= 0
    candidates = []
    dropped = {'pml': 0, 'region': 0, 'low_q': [],
               'static_theta': float(np.max(np.abs(theta[usable][static]), initial=0.0))}
    totals, windows, regions = measures['energy'].real, measures['window'].real, measures['region'].real
    for column, omega in enumerate(omegas):
        if static[column] or not omega.real > 1e-6 * omega_target:   # static (hz Neumann constant) or spurious
            continue
        total = float(totals[column])
        pml_fraction = 1.0 - float(windows[column]) / total if total > 0.0 else 1.0
        if pml_fraction > PML_RESONANCE_FRACTION:
            dropped['pml'] += 1
            continue
        region_fraction = math.nan
        if resonance_filter.region is not None:
            region_fraction = float(regions[column]) / total if total > 0.0 else 0.0
            if region_fraction < min_region_fraction:
                dropped['region'] += 1
                continue
        if omega.imag > 0.0 and omega.real < 2.0 * min_q_factor * omega.imag:
            dropped['low_q'].append(complex(omega))
            continue
        candidates.append((abs(omega - omega_target), complex(omega), pml_fraction, region_fraction, math.nan,
                           vectors[:, column]))
    candidates.sort(key=lambda candidate: candidate[0])
    dropped['low_q'].sort(key=lambda omega: abs(omega - omega_target))
    return candidates, dropped, rayleigh_change


def _cudss_factor_text(factor, n_solves, solve_seconds, polish):
    """Study-log text of an own cuDSS factor: plan / factorise times, device memory, refinement, the device solves
    inside eigs (the rest of eigs: the device Krylov-Schur)."""
    if factor.factor_precision == 'mixed':
        steps = (f'{MIXED_EIGS_REFINEMENTS} float64 refinement step(s) per solve, ARPACK to '
                 f'{MIXED_ARPACK_TOLERANCE:g}, Rayleigh quotients' if polish
                 else f'float64 refinement to {factor.refinement_steps} step(s) per solve')
        refinement = f', unrefined residual {factor.single_residual:.2g}, {steps}'
    else:
        refinement = f', {factor.refinement_steps} refinement steps per solve' if factor.refinement_steps else ''
        if polish:
            refinement += f', ARPACK to {MIXED_ARPACK_TOLERANCE:g}, Rayleigh quotients'
    kind = factor.description if factor.asymmetry is None else (
        f'{factor.description} (scaled operator asymmetry {factor.asymmetry:.2g})')
    return (f'{kind} on the GPU: plan {factor.plan_seconds:.3g} s + factorise {factor.factorize_seconds:.3g} s, '
            f'factor + operator {factor.device_bytes / 2 ** 20:.4g} MiB of device memory{refinement}; {n_solves} '
            f'device solves {solve_seconds:.3g} s of the eigs time')


def _host_direct_factor_text(factor, factor_seconds, polish):
    """Study-log text of an own MUMPS / PARDISO factor (solvers.host_direct): kind, factorise time (analysis
    included), the library's factor bytes of host memory, refinement."""
    if factor.factor_precision == 'mixed':
        steps = (f'{MIXED_EIGS_REFINEMENTS} float64 refinement step(s) per solve, ARPACK to '
                 f'{MIXED_ARPACK_TOLERANCE:g}, Rayleigh quotients' if polish else 'float64 refinement per solve')
        single = getattr(factor, 'single_residual', None)
        refinement = (f', unrefined residual {single:.2g}' if single is not None else '') + f', {steps}'
    else:   # a double factor whose probe missed: float64 GMRES on its own factor (refinement_steps: the probe's)
        steps = getattr(factor, 'refinement_steps', 0)
        refinement = f', refined solves (probe: {steps} float64 GMRES steps)' if steps else ''
        if polish:
            refinement += f', ARPACK to {MIXED_ARPACK_TOLERANCE:g}, Rayleigh quotients'
    asymmetry = getattr(factor, 'asymmetry', None)
    kind = factor.description if asymmetry is None else (
        f'{factor.description} (scaled operator asymmetry {asymmetry:.2g})')
    return (f'{kind} on the host: factorise {factor_seconds:.3g} s, factor {(factor.host_bytes or 0) / 2 ** 20:.4g} '
            f'MiB of host memory{refinement}{library_solve_text(factor)}')


def _resonance(omega, pml_fraction, field, region_fraction, floor, lossless):
    """Resonance of a complex omega (floor, lossless: resolved_q_factor) with its field scaled to 1 (real) at the first
    cell of largest |u|."""
    peak_index = int(np.argmax(np.abs(field)))
    field = field / field.flat[peak_index]
    q_factor, q_limit = resolved_q_factor(omega, floor, lossless)
    return Resonance(omega=omega, wavelength=2.0 * math.pi * C0 / omega.real, q_factor=q_factor,
                     pml_fraction=pml_fraction, field=field, region_fraction=float(region_fraction), q_limit=q_limit)


def q_is_bound(resonance) -> bool:
    """Whether the q_factor of a resonance is a lower bound (its decay rate is lost in the error of the solve)."""
    return getattr(resonance, 'q_factor', None) == getattr(resonance, 'q_limit', math.nan)


def resolved_q(resonance) -> float:
    """Q for a consumer that needs the decay itself: inf (no decay found) where q_factor is only a lower bound."""
    return math.inf if q_is_bound(resonance) else float(resonance.q_factor)


def q_text(resonance) -> str:
    """'Q = 1023', 'Q = inf' or, for a lower bound, 'Q > 3e+13'."""
    return f'Q > {resonance.q_factor:.2g}' if q_is_bound(resonance) else f'Q = {resonance.q_factor:.4g}'


def resolved_q_factor(omega, floor, lossless):
    """(q_factor, q_limit) of a complex resonance omega [rad/s] whose |Im| is known to `floor` [rad/s] (module header
    "Accuracy of Q"): (inf, NaN) without a loss mechanism, else q_limit = Re / (2 floor), which is q_factor too where
    |Im| <= floor. A floor that is not finite (unknown_accuracy_warning) says nothing: (the plain Q, NaN)."""
    omega = complex(omega)
    if lossless:
        return math.inf, math.nan
    if not math.isfinite(floor):
        return (omega.real / (2.0 * omega.imag) if omega.imag else math.inf), math.nan
    limit = omega.real / (2.0 * max(floor, _LEAST_FLOOR * omega.real))
    return (limit if abs(omega.imag) <= omega.real / (2.0 * limit) else omega.real / (2.0 * omega.imag)), limit


def unknown_accuracy_warning(omegas_and_floors) -> list:
    """[warning] naming the resonances (pairs omega, floor [rad/s]) whose floor is not finite, else []."""
    named = ', '.join(f'lambda = {2.0 * math.pi * C0 / complex(omega).real * 1e9:.6g} nm'
                      for omega, floor in omegas_and_floors if not math.isfinite(floor))
    return [f'the accuracy of the decay rate could not be estimated for the resonance at {named}: its left and right '
            'eigenvectors are orthogonal (two resonances about to merge), so do not rely on its Q'] if named else []


def q_factor_of(omega):
    """Q = Re omega / (2 Im omega) of a complex resonance omega [rad/s] without an error estimate; inf when |Im| is
    round-off (lossless)."""
    omega = complex(omega)
    if abs(omega.imag) <= _LOSSLESS_RELATIVE_IMAG * omega.real:
        return math.inf
    return omega.real / (2.0 * omega.imag)


def squared_cayley_roots(theta, operator_products, mass_products, target_squared):
    """k^2 / k_t^2 of each squared-Cayley theta (theta x^2 - (2 theta + 1) x + theta = 0: roots x and 1 / x), the root
    nearer the Rayleigh quotient 1 + v^H A v / (k_t^2 v^H B v) of its eigenvector v (operator_products = v^H A v,
    mass_products = v^H B v per theta); 0 if B-null."""
    # The map A^-1 M k_t^2 (I + A^-1 M k_t^2) with A = K - k_t^2 M (K = the curl-curl part): theta = k_t^2 k^2 / (k^2 -
    # k_t^2)^2 sends the gradient null space (k = 0) and massless rows (k = inf) to 0, and |theta| is equal at k and
    # k_t^2 / k, so the 'LM' slots go to the resonances nearest the target in |ln(k / k_t)| on both sides. The quotient
    # is invariant under negating A and M together (the FDFD A = L + k_t^2 M, B = -M of solve_resonances). Why not the
    # simpler maps (BOR): plain shift-invert let the static cluster take a rounding-dependent number of ARPACK slots
    # (non-reproducible resonances above sqrt(2) k_t); the plain Cayley map ranked every k > k_t ahead of k < k_t /
    # sqrt(2) (it lost a cavity's TM010).
    theta = np.asarray(theta, dtype=np.complex128)
    mass_products = np.asarray(mass_products, dtype=np.complex128)
    roots = np.zeros(theta.shape, dtype=np.complex128)
    massive = mass_products != 0.0
    value = theta[massive]
    root_term = np.sqrt(4.0 * value + 1.0)
    plus, minus = 2.0 * value + 1.0 + root_term, 2.0 * value + 1.0 - root_term
    large_root = np.where(np.abs(plus) >= np.abs(minus), plus, minus) / (2.0 * value)   # |x| >= 1 (no cancellation)
    quotient = 1.0 + np.asarray(operator_products, dtype=np.complex128)[massive] / (target_squared
                                                                                    * mass_products[massive])
    roots[massive] = np.where(np.abs(large_root - quotient) <= np.abs(1.0 / large_root - quotient), large_root,
                              1.0 / large_root)
    return roots


# ---- resonance_table feature (reads the solver's last EigenSolve) ----
@dataclass(frozen=True, eq=False)
class ResonanceRegion:
    """Region of a resonance_table feature: host bool per full-grid cell (2D / 3D tensor) or per mesh element
    (triangles, tetrahedra) and the min_region_fraction below which a resonance is dropped."""
    cells: np.ndarray
    min_fraction: float = 0.0


class ResonanceTable:
    """Marker object of a resonance_table feature (its ResonanceRegion or None): its result reads
    FDFDPhysics.eigen_solve."""

    def __init__(self, region=None):
        self.region = region


def resonance_table_result(table, physics) -> dict:
    """'table' of the last eigenfrequency solve of `physics` (RESONANCE_TABLE_COLUMNS, + REGION_COLUMN when the solve
    had a region; nearest the target first); extras target_wavelength [m], selected_resonance; ValueError before such
    a solve."""
    solve = physics.eigen_solve
    if solve is None:
        raise ValueError('not solved yet: the resonance table needs an eigenfrequency study')
    with_region = bool(solve.info.get('region'))
    rows = []
    for number, resonance in enumerate(solve.resonances, start=1):
        row = [number, resonance.wavelength, resonance.omega.real / (2.0 * math.pi),
               resonance.omega.imag / (2.0 * math.pi), resonance.q_factor, resonance.pml_fraction]
        if with_region:
            row.append(float(getattr(resonance, 'region_fraction', math.nan)))
        rows.append(row)
    columns = RESONANCE_TABLE_COLUMNS + ((REGION_COLUMN[0],) if with_region else ())
    units = RESONANCE_TABLE_UNITS + ((REGION_COLUMN[1],) if with_region else ())
    result = {'kind': 'table', 'columns': list(columns), 'units': list(units), 'rows': rows,
              'target_wavelength': float(solve.info['target_wavelength']),
              'selected_resonance': physics.selected_resonance, 'warnings': list(solve.info['warnings'])}
    searched = solve.info.get('search')
    if searched is not None:
        result.update(targets=searched['targets'], band=searched['band'], expected_count=None,
                      unsearched=[list(part) for part in searched['unsearched']], notes=[search_note(searched)])
    low = solve.info.get('low_q_dropped')
    if low:
        named = ', '.join(f'{wavelength * 1e9:.6g} nm (Q = {quality:.3g})'
                          for wavelength, quality in low[:_NAMED_LOW_Q])
        order = 'nearest first' if searched is None else 'by frequency'
        result.setdefault('notes', []).append(
            f"{len(low)} resonances below min_q_factor {solve.info['min_q_factor']:g} were found and left out, "
            f"{order}: {named}{', ...' if len(low) > _NAMED_LOW_Q else ''}")
    return result


def with_q_limits(result, resonances) -> dict:
    """The 'table' `result` (one row per resonance) of a resonance_table; where a q_factor is a lower bound: also the
    last column Q_LIMIT_COLUMN, 'lower_bounds' {'q_factor': rows from 0} and a note."""
    bounds = [row for row, resonance in enumerate(resonances) if q_is_bound(resonance)]
    if not bounds:
        return result
    numbers = ', '.join(str(row + 1) for row in bounds)
    note = (f'the decay of resonance {numbers} is slower than this solve can resolve: q_factor is there a lower bound '
            '(= q_limit), which follows from the rounding of the numbers, not from a computed loss')
    return {**result, 'columns': [*result['columns'], Q_LIMIT_COLUMN[0]],
            'units': [*result['units'], Q_LIMIT_COLUMN[1]],
            'rows': [[*row, resonance.q_limit] for row, resonance in zip(result['rows'], resonances)],
            'lower_bounds': {'q_factor': bounds}, 'notes': [*result.get('notes', ()), note]}
