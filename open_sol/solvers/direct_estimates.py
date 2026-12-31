"""Size, memory, fill and run-time rules of the sparse direct back ends: the host size limits and the cusolver_qr
workspace (validation and solver refusals), DevicePencil and cuDSS pool / factor bytes, the box nested-dissection fill
count and the sparse_direct run-time recipe. numpy only at module level."""
# Apart from the runtimes they size (sparse_direct, cudss_factor) because core.time_profile hashes those two files: a
# rule refitted here never outdates the stored machine profiles.
import itertools
import math
from functools import lru_cache

import numpy as np

from ..core.memory_estimate import superlu_host_bytes
from . import cudss_factor
from .cudss_factor import GMRES_RESTART
from .host_direct import HOST_DIRECT_BACK_ENDS, factor_label, host_library_remedy
from .sparse_direct import (CUDSS_BACK_ENDS, HOST_FACTOR_BACK_ENDS, ND_LEAF_CELLS, expected_back_end,
                            qr_band_order, scipy_available)

# Size guards (validation errors and solver refusals alike). An overrun does not fail cleanly: the cusolver_qr workspace
# bypasses the cupy pool budget, and overrunning the device freezes the display (Windows pages the desktop's GPU memory
# out) and can crash the driver; oversized SuperLU factors swap the host. So these sizes are refused, never attempted.
# They hold for SuperLU and cusolver_qr, which start blind. cuDSS and MUMPS / PARDISO (LDL^T, nested dissection: other
# sizes) estimate their factor after the analysis and refuse by it (cudss_factor, host_direct), and validation books
# their factor bytes: no size rule for them. Judge the back end that will run: an 'auto' by its size
# (model.definition_helpers.superlu_sized at validation, runtime_superlu_sized in a solver).
SELF_GUARDED_BACK_ENDS = CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS   # eigen factorizations have the same names
SPLU_WARN_UNKNOWNS = 1_000_000        # nx * ny incl. PML
SPLU_LIMIT_UNKNOWNS = 2_000_000       # L + U of order 10 GB of host memory
# Real 3D 7-point diffusion systems (DiffusionDirectSolver): fill ~ n^(4/3) (core.memory_estimate.host_real_lu_bytes),
# so SuperLU stops paying off far earlier than in 2D; above these Jacobi-PCG / multigrid is the faster solver
SPLU_3D_WARN_UNKNOWNS = 100_000
SPLU_3D_LIMIT_UNKNOWNS = 400_000
# Complex 3D curl-curl systems (em_fdfd_3d, E on the live Yee faces, 13 entries per row): no iterative alternative yet,
# so the limits follow the factor memory only; first values, to lower from measured factors
SPLU_VECTOR_3D_WARN_UNKNOWNS = 1_000_000
SPLU_VECTOR_3D_LIMIT_UNKNOWNS = 4_000_000
_TO_PCG = ("assign a pcg solver node as the physics' linear solver (preconditioner multigrid on graded or strongly "
           "contrasting meshes), or coarsen the mesh")
_SMALLER_3D_MODEL = ('coarsen the mesh, shrink the padding or the PML, or halve the model by mirror planes (each mirror '
                     'face halves the unknowns)')
QR_WARN_BYTES = 512 * 2 ** 20         # estimated QR workspace: solves take tens of seconds or more
QR_LIMIT_BYTES = 2 * 2 ** 30          # QR time ~ nx ny band^2: ~2 min per solve here on an RTX 3050 (extrapolated)
# Assumed fill of the sparse QR in index order (qr_band_order) per row and band column: R (2 b) + Householder vectors
# (b), complex128 values + int32 indices. By it the 36,100-unknown Hankel self-test (~0.4 GB) solves in ~15 s on an RTX 3050, and the
# 333k-unknown TFLN ring (~12 GB) froze that machine.
_QR_BYTES_PER_BAND_ENTRY = 64
_QR_DEVICE_FRACTION = 0.5             # largest share of the free device memory the QR workspace may claim
_SMALLER_MODEL = ('coarsen the mesh or shrink the domain (large models: em_fdtd_ez / em_fdtd_hz in a time_dependent '
                  'study, DFT-based monitors)')
# run-time recipe of the mixed host direct back ends: the SuperLU items (HostLU / HostSolve on the cpu profile) times
# these (uncalibrated; the double ones have profile curves), and solves of a *_mixed factor x
# HOST_DIRECT_MIXED_FULL_SOLVES (low-precision solves + refinement, as CUDSS_MIXED_FULL_SOLVES; uncalibrated)
HOST_DIRECT_FACTOR_TIME = 1.0
HOST_DIRECT_SOLVE_TIME = 1.0
HOST_DIRECT_MIXED_FULL_SOLVES = 4.0
# run-time recipe of the cuDSS back ends (2D: the profile's complex 5-point cudss curves; 3D: the arpack_shift_invert
# fit of complex 3D curl-curl factors), scaled for real operators by these value-size / flop ratios (uncalibrated
# guesses: scalar 7-point and FEM fills differ from the curl-curl one), and (3D only; the 2D mixed solve curve holds its
# refinement) complex64 / float32 solves per full-accuracy cudss_mixed solve (~3 refinement steps from an unrefined
# 1e-4 at ~3e3 per step; uncalibrated)
CUDSS_REAL_BYTES = 0.5
CUDSS_REAL_FLOPS = 0.25
CUDSS_MIXED_FULL_SOLVES = 4.0
CUDSS_FIT_MIN_UNKNOWNS = 1.4e5        # smallest factor of the 3D fit (arpack_shift_invert CUDSS_* note)
FLOP_CUBE = 64_000.0   # 40^3, the largest cube of the profile's PARDISO / MUMPS curves (HOST_DIRECT_GRIDS)
# A plan that finds a kept ordering (cudss_factor "Ordering reuse": no host reordering, symbolic phase and upload only)
# over a fresh plan: romero2019 E2a 0.26 / 4.79 s, hirsch2025 E5 (R1a, upload included) 1.05 / 4.5 s; the larger share
# kept (uncalibrated: two cases)
CUDSS_KEPT_ORDERING_PLAN_FRACTION = 0.25
# DevicePencil pool bytes per stored entry of the full pattern beside its term values: the factor's device index maps
# (refactorize_device_values: rows, columns, lower take, the lower triangle's rows / indices; a lower-stored pencil's
# refactorize_device_lower: the lower triangle's rows / indices alone) and one frequency's transient (the combined
# values in the stored layout, DevicePencil.combined: complex128, each term added in place by
# sparse_direct._pencil_axpy_kernel)
DEVICE_PENCIL_MAP_BYTES = 14
DEVICE_PENCIL_TRANSIENT_BYTES = 16
LOWER_STORED_FRACTION = 0.55   # lower triangle + diagonal / all entries of a symmetric FEM pattern (rounded up)
DEVICE_PENCIL_LOWER_MAP_BYTES = 8 * LOWER_STORED_FRACTION


def qr_workspace_bytes(nx, ny, periodic_x, periodic_y) -> int:
    """Estimated cusolver_qr device workspace [bytes] of an nx * ny system: band fill of a QR in the qr_band_order
    index order (cuSOLVER's device QR is believed not to reorder)."""
    band, _column_major = qr_band_order(nx, ny, periodic_x, periodic_y)
    return _QR_BYTES_PER_BAND_ENTRY * int(nx) * int(ny) * band


def _format_bytes(n) -> str:
    from ..core.gpu_memory import format_bytes   # core.gpu_memory imports cupy
    return format_bytes(n)


def size_issue(back_end, nx, ny, periodic_x, periodic_y, unknowns_per_cell=1, remedy=_SMALLER_MODEL):
    """(level, text) for a system of unknowns_per_cell * nx * ny unknowns (PML included) that `back_end` refuses
    ('error': validation and the solver alike) or that is close to its limit ('warning'); None otherwise (always for
    SELF_GUARDED_BACK_ENDS); 'auto' / 'superlu' / None take the SuperLU rule (host_size_back_end). CPU only."""
    back_end = host_size_back_end(back_end)
    if back_end in SELF_GUARDED_BACK_ENDS:
        return None
    if back_end not in ('scipy_splu', 'cusolver_qr'):
        raise ValueError(f'size_issue: unknown sparse_direct back end {back_end!r}')
    n_unknowns = int(unknowns_per_cell) * int(nx) * int(ny)
    scalar = unknowns_per_cell == 1
    components = '' if scalar else f' x {unknowns_per_cell} field components'
    cells = f'{n_unknowns:,} unknowns ({nx} x {ny} cells{components}, PML included)'
    if back_end == 'scipy_splu':
        solver_text = "the sparse_direct back end 'scipy_splu'" if scalar else 'the host SuperLU solver'
        if n_unknowns > SPLU_LIMIT_UNKNOWNS:
            return 'error', (f'{cells} exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of {solver_text}: its L + U factors '
                             f'would fill the host memory and swap the machine to a halt; {remedy}; or '
                             f'take {host_library_remedy()}')
        if n_unknowns > SPLU_WARN_UNKNOWNS:
            return 'warning', (f'{cells} exceed ~{SPLU_WARN_UNKNOWNS:,}, the practical size of {solver_text} (host '
                               f'memory for the SuperLU factors grows faster than the unknowns); {remedy}; or '
                               f'take {host_library_remedy()}')
        return None
    if unknowns_per_cell != 1:
        raise ValueError(f"size_issue: back end {back_end!r} sizes scalar (one unknown per cell) systems only")
    workspace = qr_workspace_bytes(nx, ny, periodic_x, periodic_y)
    if workspace <= QR_WARN_BYTES:
        return None
    estimate = (f"{cells} need an estimated {_format_bytes(workspace)} of GPU workspace with the sparse_direct back end "
                f"'cusolver_qr'")
    if workspace > QR_LIMIT_BYTES:
        return 'error', (f'{estimate}, over its {_format_bytes(QR_LIMIT_BYTES)} limit: the workspace bypasses the GPU '
                         f'memory budget, and overrunning the device freezes the display or crashes the driver; '
                         f'{_to_superlu_text()}, or {_SMALLER_MODEL}')
    return 'warning', (f'{estimate}, refactorised in every solve (tens of seconds or more per solve); '
                       f'{_to_superlu_text()}, or {_SMALLER_MODEL}')


def host_size_back_end(name) -> str:
    """The sparse_direct back end whose size rule applies to a back end / eigen factorization name: 'superlu', 'auto'
    and None -> 'scipy_splu' (host SuperLU), every other name itself (SELF_GUARDED_BACK_ENDS have no size rule)."""
    return 'scipy_splu' if name in (None, 'auto', 'superlu') else name


def runtime_superlu_sized(runtime, n_unknowns, **hint) -> bool:
    """Whether a SuperLU size rule holds for the operator of n_unknowns that `runtime` (a SparseDirectSolver or
    ArpackShiftInvertSolver; None: SuperLU) will factorise: not on SELF_GUARDED_BACK_ENDS. An undecided 'auto' decides
    here (hint: `symmetric` of an eigen runtime's hint_unknowns), so ask only above a limit."""
    if runtime is None:
        return True
    if hasattr(runtime, 'hint_unknowns'):
        runtime.hint_unknowns(n_unknowns, **hint)
    name = runtime.factorization if hasattr(runtime, 'factorization') else runtime.back_end
    return name not in SELF_GUARDED_BACK_ENDS


def runtime_size_issue(issue, runtime, n_unknowns, **hint):
    """A SuperLU size rule's `issue` ((level, text) or None), None where runtime_superlu_sized is False."""
    return issue if issue is not None and runtime_superlu_sized(runtime, n_unknowns, **hint) else None


def diffusion_size_issue(n_unknowns, dimensions=2, back_end='scipy_splu', unknowns_label=None):
    """(level, text) for a real SPD system of n_unknowns window cells (3D: voxels; unknowns_label names other unknowns,
    e.g. the 2D solid's 'displacement unknowns') on host SuperLU (the sparse_direct 'linear' solver of heat / potential
    / magnetostatics / solid_mechanics) near ('warning') or over ('error') its size rule; None otherwise (always for
    SELF_GUARDED_BACK_ENDS). CPU only."""
    if back_end in SELF_GUARDED_BACK_ENDS:
        return None
    n_unknowns = int(n_unknowns)
    warn, limit = ((SPLU_3D_WARN_UNKNOWNS, SPLU_3D_LIMIT_UNKNOWNS) if dimensions == 3
                   else (SPLU_WARN_UNKNOWNS, SPLU_LIMIT_UNKNOWNS))
    unknowns_text = unknowns_label or f"window {'voxels' if dimensions == 3 else 'cells'}"
    cells = f'{n_unknowns:,} {unknowns_text}'
    if n_unknowns > limit:
        return 'error', (f'{cells} exceed the {limit:,} limit of the sparse_direct linear solver (host SuperLU, the '
                         'Automatic choice on the cpu backend): its L + U factors would fill the host memory; '
                         f'{_TO_PCG}, or take {host_library_remedy()}')
    if n_unknowns > warn:
        return 'warning', (f'{cells} exceed ~{warn:,}, the practical size of the sparse_direct linear solver (host '
                           f'SuperLU): factor memory and time grow faster than the cells; {_TO_PCG}, '
                           f'or take {host_library_remedy()}')
    return None


def vector_3d_size_issue(n_unknowns):
    """(level, text) for a complex 3D curl-curl system of n_unknowns E unknowns on host SuperLU (em_fdfd_3d) near
    ('warning') or over ('error') SPLU_VECTOR_3D_*; None otherwise. CPU only."""
    n_unknowns = int(n_unknowns)
    unknowns = f'{n_unknowns:,} E unknowns'
    if n_unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
        return 'error', (f'{unknowns} exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host SuperLU '
                         f'factor of the 3D curl-curl system: its L + U factors would fill the host memory; '
                         f'{_SMALLER_3D_MODEL}, or take {host_library_remedy()}')
    if n_unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
        return 'warning', (f'{unknowns} exceed ~{SPLU_VECTOR_3D_WARN_UNKNOWNS:,}: the host SuperLU factor of the 3D '
                           f'curl-curl system grows ~ n^(4/3) (tens of GB and minutes here); {_SMALLER_3D_MODEL}, or '
                           f'take {host_library_remedy()}')
    return None


def check_solver_size(back_end, nx, ny, periodic_x, periodic_y) -> None:
    """ValueError for a system size_issue refuses, or (cusolver_qr) whose estimated workspace exceeds half the free
    device memory; only above QR_WARN_BYTES, measured after freeing the cupy pool's cached blocks."""
    issue = size_issue(back_end, nx, ny, periodic_x, periodic_y)
    if issue is not None and issue[0] == 'error':
        raise ValueError(issue[1])
    if back_end != 'cusolver_qr':
        return
    workspace = qr_workspace_bytes(nx, ny, periodic_x, periodic_y)
    if workspace <= QR_WARN_BYTES:
        return
    from ..core.gpu_memory import memory_status, release_cached_blocks
    release_cached_blocks()   # e.g. the previous omega's dropped system, an earlier FDTD run
    device_free = memory_status().device_free
    if workspace > _QR_DEVICE_FRACTION * device_free:
        raise ValueError(f"the sparse_direct back end 'cusolver_qr' needs an estimated {_format_bytes(workspace)} of "
                         f'GPU workspace for {nx} x {ny} cells, over half the free device memory '
                         f'({_format_bytes(device_free)}): refused before it could overrun the device and freeze the '
                         f'display; {_to_superlu_text()}, or {_SMALLER_MODEL}')


def _to_superlu_text():
    """Remedy text pointing a cusolver_qr model to scipy_splu (installing scipy when it is missing)."""
    if scipy_available():
        return "use Automatic or a sparse_direct node with back_end 'auto' or 'scipy_splu' (host SuperLU, ~1e6 unknowns)"
    return "pip install scipy so that back_end 'auto' uses 'scipy_splu' (host SuperLU, ~1e6 unknowns)"


def device_pencil_bytes(entries, term_value_bytes, symmetric=False) -> int:
    """Estimated pool bytes of a DevicePencil of `entries` stored entries whose terms take term_value_bytes (one value
    size per term, e.g. (16, 8) for complex K and real M: ShiftPencil keeps real terms float64) plus its factor's maps
    and per-frequency transient; a symmetric pencil keeps its terms on the lower triangle only (R4), its factor the
    lower triangle's maps and combines the lower triangle's values."""
    fraction = LOWER_STORED_FRACTION if symmetric else 1.0
    term_bytes = sum(int(size) for size in term_value_bytes) * fraction
    map_bytes = DEVICE_PENCIL_LOWER_MAP_BYTES if symmetric else DEVICE_PENCIL_MAP_BYTES
    return int(math.ceil(int(entries) * (term_bytes + map_bytes + DEVICE_PENCIL_TRANSIENT_BYTES * fraction)))


CUDSS_SOLVE_PHASE = 'cuDSS solve'   # transient phase of one solve or probe: solve_peak_bytes
CUDSS_REFACTOR_PHASE = 'cuDSS refactorisation'   # transient phase of a refactorisation on the plan: refresh_peak_bytes
CUDSS_DOUBLE_SOLVE_VECTORS = 4      # rhs copy, equilibrated rhs, cuDSS's solution, the rescaled one returned
CUDSS_MIXED_SOLVE_VECTORS = 2 * GMRES_RESTART + 10   # + the GMRES basis and directions, residual, product temporaries


def operator_copy_bytes(n_unknowns, entries, value_bytes=16, symmetric=True, mixed=False) -> int:
    """Pool bytes of the CSR copies a CudssFactorization keeps per plan (_plan: value dtype, the lower triangle +
    diagonal when symmetric; mixed: + the half-size factor values on the same int32 index arrays) of `entries` stored
    entries; the rhs buffer and row scale: solve_buffer_bytes, a solve's vectors: solve_peak_bytes."""
    n_unknowns, entries = int(n_unknowns), int(entries)
    stored = (entries + n_unknowns) // 2 if symmetric else entries
    values = value_bytes + (value_bytes // 2 if mixed else 0)
    diagonal = value_bytes * n_unknowns if symmetric else 0
    return (values + 4) * stored + 4 * (n_unknowns + 1) + diagonal


def solve_buffer_bytes(n_unknowns, value_bytes=16, mixed=False) -> int:
    """Pool bytes a plan keeps beside its CSR copies: the factor-dtype rhs buffer cuDSS reads (with RAW_SOLVE also the
    kept solution buffer it writes) and the float64 row scale."""
    buffers = 2 if cudss_factor.RAW_SOLVE else 1
    return (buffers * (int(value_bytes) // 2 if mixed else int(value_bytes)) + 8) * int(n_unknowns)


def solve_peak_bytes(n_unknowns, value_bytes=16, mixed=False) -> int:
    """Transient pool bytes of one solve or probe (CUDSS_SOLVE_PHASE): CUDSS_DOUBLE_SOLVE_VECTORS, mixed
    CUDSS_MIXED_SOLVE_VECTORS (GMRES-IR) value-dtype vectors, the returned solution among them."""
    vectors = CUDSS_MIXED_SOLVE_VECTORS if mixed else CUDSS_DOUBLE_SOLVE_VECTORS
    return vectors * int(value_bytes) * int(n_unknowns)


def index_map_bytes(n_unknowns, entries, symmetry_check=True, lower_only=False, symmetric=True) -> int:
    """Pool bytes of the index maps a device refactorisation keeps per plan (rows, columns, lower take, its rows /
    indices, diagonal slots; symmetry_check: the transpose map): a run item once the first refresh made them.
    _DeviceIndexMaps uploads per key: lower_only (refactorize_device_lower, a lower-stored DevicePencil) = the lower
    triangle's rows / indices / indptr, its diagonal slots and has_diagonal alone; symmetric False (a general LU) = no
    lower-triangle arrays."""
    n_unknowns, entries = int(n_unknowns), int(entries)
    lower = (entries + n_unknowns) // 2
    if lower_only:
        return 8 * lower + 13 * n_unknowns + 4
    transpose = 4 * entries if symmetry_check else 0
    if not symmetric:
        return 8 * entries + 13 * n_unknowns + 4 + transpose
    return 8 * entries + 12 * lower + 29 * n_unknowns + transpose


def refresh_peak_bytes(entries, value_bytes=16, symmetry_check=True, n_unknowns=0, mixed=False) -> int:
    """Transient pool bytes of one refresh on the planned pattern (uploaded and equilibrated values, the float64
    row-scale gathers; symmetry_check: the int64 keys of the transpose map), freed when it returns; n_unknowns: or the
    uploaded and equilibrated values held through the factorisation's probe solve (solve_peak_bytes), if larger.
    Without symmetry_check a refresh on the reused plan (K2, _fused_refresh) holds only the uploaded values: the count
    is the first plan from device values (same item), which holds both."""
    value_bytes, entries = int(value_bytes), int(entries)
    refresh = (2 * value_bytes + 32 if symmetry_check else max(2 * value_bytes + 8, value_bytes + 24)) * entries
    probe = 2 * value_bytes * entries + solve_peak_bytes(n_unknowns, value_bytes, mixed) if n_unknowns else 0
    return max(refresh, probe)


def fused_index_map_bytes(n_unknowns, entries) -> int:
    """Pool bytes of the index maps the fused refresh of a symmetric kind reads (cudss_factor._fused_refresh, K2: a
    host operator refactorised with symmetric_known on a plan of the host route): the lower take, its rows and
    indices (int32 per lower entry), the int64 diagonal slots and has_diagonal; a run item once the first refresh made
    them."""
    n_unknowns, entries = int(n_unknowns), int(entries)
    return 12 * ((entries + n_unknowns) // 2) + 9 * n_unknowns


def fused_refresh_peak_bytes(entries, n_unknowns, value_bytes=16, mixed=False) -> int:
    """Transient pool bytes of a fused refresh (K2) and its probe: the uploaded full-pattern values stay referenced
    through the probe solve (solve_peak_bytes), beside the checked float64 row scale."""
    return (int(value_bytes) * int(entries) + 8 * int(n_unknowns)
            + solve_peak_bytes(n_unknowns, value_bytes, mixed))


# cuDSS factor size rule (outside the cupy pool: permanent_device_memory of the plan), fitted on one RTX 3050 to the
# selftest counters cudss_factor_device_bytes / eigen_factor_device_bytes (2026-11): 2D complex symmetric 5-point FDFD
# (900 .. 115,600 unknowns) ~ 54 B x n log2 n, 3D em_fdfd_3d curl-curl (13 per row, 1,440 .. 73,167 unknowns) ~ 95 B x
# n^(4/3), the 2D P2 heat triangles (~19 per row, real) within 10 % with the square-root row scaling; BOR (6.3 / 8.9
# per row) +3 / -23 % (2026-11 profile). Open, to settle from cudss_lu_entries (summary.json solvers counters, the
# vram profiler's plan table): the fit is in bytes, so it books real values at half the complex bytes although the
# index part does not halve, and it lumps cuDSS's per-row part (~300 B / row in the BOR plans) into the fill constant
# (BOR m = 0 predicts 1.7x its lu entries, m >= 1 within 3 %). Known double count: those counters are device_bytes =
# permanent + the in-pool operator copies, rhs, scales and index maps, which the estimators also book as pool items
# (cudss_permanent_bytes / device_bytes 0.77 .. 0.89 on the 2D FDFD runs); the rule is to be rebuilt as factor entries
# x the bytes each entry stores (no rescaling to measured bytes: hides an extra copy instead of showing it). The growth
# law is the other open point: n^(4/3) holds for a mesh that is thick in all three directions; a film of a few swept
# prism layers has line separators (a 2D mesh of node columns) and fills far less (sin_square_membrane_modes_3d, 2
# quadratic layers, 355,555 unknowns, 73 entries per row: 138.5e6 factor entries where the rule counts 369e6;
# float64 LDL^T permanent bytes / factor entry 10.5).
# CUDSS_FILL_3D reads the 3D tensor-grid factors 48 % (mixed) / 76 % (double) low (em3d_fdfd): a 3D tensor caller
# passes FactorFill(box_dissection_entries(window shape, unknowns per cell)) instead (A5: the box
# nested-dissection count, no refit to measured entries); the law stays for callers without a grid shape. The Yee
# curl-curl passes yee_faces=True: cuDSS orders unknowns, not cells, and a plane's two tangential E components separate
# the grid (the cell-wise count booked the 240 x 33 x 29 nanobeam eighth model 5.74 GiB, cuDSS held 3.72 GiB).
CUDSS_FILL_2D = 3.4                   # factor values per n log2 n at CUDSS_REFERENCE_ROWS[2] stored entries per row
CUDSS_FILL_3D = 6.0                   # factor values per n^(4/3) at CUDSS_REFERENCE_ROWS[3] entries per row
CUDSS_REFERENCE_ROWS = {2: 5.0, 3: 13.0}
CUDSS_FIXED_BYTES = 256 * 1024        # per factor, any size (workspace, plan data)
CUDSS_PEAK_RATIO = 1.0                # peak_device_memory / permanent_device_memory: equal in every 2026-11 selftest run
CUDSS_LU_OVER_LDLT = 2.0              # a general LU stores L and U: twice the entries of one triangle
CUDSS_INDEX_BYTES = 8                 # per factor entry beyond its value (BOR plans: double - mixed = the value bytes alone)
# Counted rule (a FactorFill in place of the growth law): permanent = factor entries x the factor's value bytes + the
# matrix copy cuDSS keeps as given (lower triangle of a symmetric kind; factor value bytes + int32 column per stored
# entry) + CUDSS_ROW_BYTES per row (index lists, permutations, solve workspace). The first two are what the plan
# stores; the row part is what cudss_permanent_bytes leaves beyond them: 458 / 374 B on the 110^2 / 190^2 complex
# 5-point FDFD grids, 560 B on the 355,555-unknown float64 film (hankel cudss - cudss_mixed = 8 B x (factor entries +
# stored lower entries) exactly: values and matrix copy halve, nothing else does).
CUDSS_ROW_BYTES = 450


class FactorFill:
    """Counted fill for factor_device_bytes, given in place of `dimensions`: entries of one triangle of the factor
    (diagonal included) in unknowns, e.g. fem.dissection node pairs x (dofs per node)^2 on a built element mesh."""

    def __init__(self, entries):
        self.entries = float(entries)


def factor_device_bytes(n_unknowns, entries, value_bytes=16, dimensions=2, mixed=False, symmetric=True) -> tuple:
    """(permanent, peak extra) estimated device bytes of a cuDSS factor outside the cupy pool: n_unknowns rows,
    `entries` stored operator entries (full pattern), value_bytes of the operator values (mixed: half-size values, the
    CUDSS_INDEX_BYTES unchanged); dimensions 2 (n log2 n fill: tensor 2D, triangles, BOR) or 3 (n^(4/3): 3D grids,
    tetrahedra), or a FactorFill: its counted entries x the factor value bytes + the kept matrix copy + CUDSS_ROW_BYTES
    per row (no growth law, no fitted fill); symmetric False: a general LU (CUDSS_LU_OVER_LDLT x the fit's entries, its
    per-row part once). Fit: module notes."""
    if isinstance(dimensions, FactorFill):
        n_unknowns, entries = max(int(n_unknowns), 2), int(entries)
        factor_value_bytes = int(value_bytes) // 2 if mixed else int(value_bytes)
        stored = (entries + n_unknowns) // 2 if symmetric else entries
        factor_entries = max(dimensions.entries * (1.0 if symmetric else CUDSS_LU_OVER_LDLT), float(stored))
        permanent = int(CUDSS_FIXED_BYTES + factor_value_bytes * factor_entries
                        + (factor_value_bytes + 4) * stored + CUDSS_ROW_BYTES * n_unknowns)
        return permanent, int((CUDSS_PEAK_RATIO - 1.0) * permanent)
    n_unknowns = max(int(n_unknowns), 2)
    dimensions = 3 if dimensions == 3 else 2
    rows = max(float(entries) / n_unknowns, 1.0)
    growth = n_unknowns ** (4.0 / 3.0) if dimensions == 3 else n_unknowns * math.log2(n_unknowns)
    fill = (CUDSS_FILL_3D if dimensions == 3 else CUDSS_FILL_2D) * math.sqrt(rows / CUDSS_REFERENCE_ROWS[dimensions])
    stored_value_bytes = int(value_bytes) / 2 if mixed else int(value_bytes)
    if symmetric:
        precision = (stored_value_bytes + CUDSS_INDEX_BYTES) / (int(value_bytes) + CUDSS_INDEX_BYTES)
        permanent = int(CUDSS_FIXED_BYTES + fill * growth * int(value_bytes) * precision)
    else:   # L and U double the factor entries, not the per-row part lumped into the complex128 fit
        triangle_entries = max(fill * growth - CUDSS_ROW_BYTES * n_unknowns / 16.0, 0.5 * float(entries))
        permanent = int(CUDSS_FIXED_BYTES + CUDSS_LU_OVER_LDLT * triangle_entries * stored_value_bytes
                        + CUDSS_ROW_BYTES * n_unknowns)
    return permanent, int((CUDSS_PEAK_RATIO - 1.0) * permanent)


def box_dissection_entries(shape, unknowns_per_cell=1.0, leaf_cells=ND_LEAF_CELLS, yee_faces=False,
                           periodic=(), ordered_leaves=False) -> float:
    """Counted factor entries of one triangle (diagonal included, in unknowns) of a structured-grid operator of
    +-1 cell coupling eliminated in grid_nested_dissection order (A5: FactorFill for 3D tensor cuDSS
    factors in place of CUDSS_FILL_3D's growth law): a box's separator plane S (or a leaf box) holds a dense
    triangle plus a full coupling to the ancestor-separator cells on the box's faces, s (s + 1) / 2 + s b with
    s = |S| and b = those face cells, each cell unknowns_per_cell unknowns (e.g. live Yee unknowns / cells).
    yee_faces (3D Yee curl-curl, a solver ordering the unknowns itself: cuDSS): a plane's separator is its two
    tangential E components only (module note below), the normal one joins the hi half. periodic (one bool per axis):
    the axis closes on itself, so its first cut only opens the ring and a second one halves it. ordered_leaves: a leaf
    box is eliminated in index order (_leaf_entries: SuperLU stores no more), not dense (what MUMPS / PARDISO / cuDSS
    merge into one front)."""
    # yee_faces: E_a of cell i (on its +a face) couples to the tangential components of planes i and i + 1 and to no
    # E_a along a, so the tangential components of plane m alone separate the grid and E_a of plane m belongs to the
    # hi half. A box of cells [start, stop) per axis therefore holds component c on [start_c - 1, stop_c) along c when
    # its lo c-face is a separator (every 3 N component-cell is eliminated once); a plane normal to a holds, per
    # tangential component c, (extent_c + lo_c) x extent_d sites (d the third axis). Sites carry unknowns_per_cell / 3.
    shape = tuple(int(count) for count in shape)
    periodic = tuple(bool(wraps) for wraps in periodic) or (False,) * len(shape)
    if yee_faces and len(shape) != 3:
        raise ValueError(f'box_dissection_entries: yee_faces needs a 3D grid shape, got {shape}')
    if len(periodic) != len(shape) or (yee_faces and (any(periodic) or ordered_leaves)):
        raise ValueError(f'box_dissection_entries: periodic {periodic} needs one flag per axis of {shape}; no '
                         'periodic axis or ordered_leaves with yee_faces')
    per_cell = float(unknowns_per_cell) / 3.0 if yee_faces else float(unknowns_per_cell)
    box = tuple((count, False, False, wraps) for count, wraps in zip(shape, periodic))
    return _box_counts(box, per_cell, int(leaf_cells), bool(yee_faces), bool(ordered_leaves))[0]


def grid_factor_entries(n_unknowns, dimensions=2, ordered_leaves=False, periodic=False) -> float:
    """box_dissection_entries of a scalar +-1 cell operator on a square / cube of n_unknowns cells, the shape of a
    given size that fills most: the factor where only the size is known (ordered_leaves: of SuperLU; periodic: one
    axis closes on itself)."""
    side = max(int(round(max(float(n_unknowns), 1.0) ** (1.0 / dimensions))), 2)
    growth = 4.0 / 3.0 if dimensions == 3 else 1.0   # of the rounding of the side
    return (box_dissection_entries((side,) * dimensions, ordered_leaves=ordered_leaves,
                                   periodic=(periodic,) + (False,) * (dimensions - 1))
            * (float(n_unknowns) / side ** dimensions) ** growth)


def grid_fill(unknowns, name, components=1) -> float:
    """grid_factor_entries of `components` unknowns per cell for the host back end `name`: MUMPS / PARDISO, else
    SuperLU (its leaves in index order)."""
    return components ** 2 * grid_factor_entries(float(unknowns) / components,
                                                 ordered_leaves=name not in HOST_DIRECT_BACK_ENDS)


# unknown sites a layer of element faces (triangles: of edges) holds per vertex of the layer, one component: a planar
# triangulation has 3 edges and 2 triangles per vertex. Lagrange orders 1 / 2 hold vertices (+ edges), Nedelec degrees
# 1 / 2 edges (+ 2 dofs per edge and per face; triangles: the edges of the line). 'penalty' (elements that share an edge
# couple too, dissection.penalty_cliques): the line, the edges that leave it on one side and the vertices they reach
_LAYER_UNKNOWNS = {('lagrange', 1): {2: 1.0, 3: 1.0}, ('lagrange', 2): {2: 2.0, 3: 4.0}, ('penalty', 2): {2: 5.0},
                   ('nedelec', 1): {2: 1.0, 3: 3.0}, ('nedelec', 2): {2: 2.0, 3: 10.0}}


def _box_factor_entries(vertices, lengths) -> float:
    """grid_factor_entries of a box with these side lengths: a grid of `vertices` nodes at one spacing h, L / h + 1 per
    side (a thin plate fills far less than a cube of as many); between whole numbers of nodes interpolated in the
    logarithm."""
    low, high = 0.0, max(lengths) ** -1.0 * float(vertices)   # 1 / h: the product grows with it
    for _ in range(60):
        middle = 0.5 * (low + high)
        if math.prod(length * middle + 1.0 for length in lengths) < vertices:
            low = middle
        else:
            high = middle
    logarithm = 0.0
    sides = [length * high + 1.0 for length in lengths]
    for corner in itertools.product((0, 1), repeat=len(sides)):
        weight = math.prod((side % 1.0) if up else 1.0 - side % 1.0 for side, up in zip(sides, corner))
        if weight > 0.0:
            logarithm += weight * math.log(box_dissection_entries([int(side) + up for side, up in zip(sides, corner)]))
    return math.exp(logarithm)


def size_factor_entries(vertices, order, components=1, element='lagrange', dimensions=2, lengths=()) -> float:
    """grid_factor_entries of a finite element operator on a square / cube, or a box of these side `lengths`, of so many
    mesh vertices: its separators are layers of element faces (_LAYER_UNKNOWNS)."""
    layer = _LAYER_UNKNOWNS[element, 2 if int(order) == 2 else 1][dimensions] * components
    vertices = max(float(vertices), 1.0)
    entries = _box_factor_entries(vertices, lengths) if lengths else grid_factor_entries(vertices, dimensions)
    return entries * layer ** 2


def mesh_factor_entries(mesh, order, unknowns, components=1, element='lagrange', periodic=(),
                        part=None) -> float:
    """Entries of one factor triangle (diagonal included) of a finite element operator of `unknowns` factorised dofs on
    a triangle / tetrahedron MeshEstimate, components per Lagrange node ('penalty': dissection.penalty_cliques) or a
    'nedelec' field of degree `order`: counted on the built mesh (MeshEstimate.dissection: site pairs x dofs per site^2
    x the factored share of its dofs), before the build size_factor_entries of its vertices in the box it fills. part:
    the elements that carry the operator where these are not all (definition_helpers.material_part): counted on them
    alone, before the build on a square / cube of the vertices of so many unknowns. periodic: a bool per axis, True for
    one closed on itself: counted with the sites of both ends as one, else by periodic_fill_ratio (a part that does not
    reach both is open)."""
    order = 2 if int(order) == 2 else 1
    dissection = getattr(mesh, 'dissection', None)
    # (None: a GUI's, not counted yet)
    counted = None if dissection is None else dissection.count(element, order, part, periodic)
    tied = counted is not None and counted.tied
    if counted is None:
        full = _mesh_dofs(mesh, order, components, element)
        extent, vertices, share = mesh.extent, float(mesh.n_nodes), min(float(unknowns) / max(full, 1), 1.0)
        if part is not None:
            vertices, share = vertices * share, 1.0
        lengths = [float(high) - float(low) for low, high in zip(extent[0::2], extent[1::2])] if part is None else ()
        entries = size_factor_entries(vertices, order, components, element, len(extent) // 2, lengths)
    else:
        per_site = order if element == 'nedelec' else components
        entries, extent, vertices = per_site ** 2 * counted.pairs, counted.extent, counted.vertices
        share = min(float(unknowns) / max(per_site * counted.sites, 1), 1.0)
    closed = tuple(wraps and part_reaches(extent, mesh.extent, axis) for axis, wraps in enumerate(periodic))
    ratio = periodic_fill_ratio(extent, vertices, closed) if any(closed) and not tied else 1.0
    return max(entries * share * ratio, float(unknowns))


# entries of a SuperLU in its own (minimum degree) order over the count on tetrahedra, for the operators that are handed
# no order (dissection.expect_order: the others): 1.48 .. 2.50 measured on solids of 6e3 .. 9e4 unknowns, the largest
# taken
MINIMUM_DEGREE_FILL_3D = 2.5


def joined_entries(*parts) -> float:
    """At most the entries of one factor triangle of an operator that couples several fields on the same mesh, from
    those of each field alone: a front of a + b unknowns holds (a + b)^2 / 2, and the root of a sum of such squares is
    at most the sum of the roots (Minkowski)."""
    return sum(math.sqrt(max(float(part), 0.0)) for part in parts) ** 2


def mesh_superlu_bytes(mesh, order, unknowns, entries, components=1, element='lagrange', periodic=(), part=None,
                       complex_values=False) -> int:
    """core.memory_estimate.superlu_host_bytes of a finite element operator (`unknowns` rows, `entries` stored) at its
    mesh_factor_entries."""
    return superlu_host_bytes(mesh_factor_entries(mesh, order, unknowns, components, element, periodic, part), unknowns,
                              entries, complex_values)


def part_reaches(extent, mesh_extent, axis) -> bool:
    """Whether elements of `extent` (lo, hi per axis [m]; () = none) reach both ends of the mesh along an axis."""
    if not extent:
        return False
    low, high = mesh_extent[2 * axis:2 * axis + 2]
    margin = 1e-6 * (high - low)
    return extent[2 * axis] <= low + margin and extent[2 * axis + 1] >= high - margin


def _mesh_dofs(mesh, order, components, element) -> int:
    """Dofs of the whole mesh estimate (mesh_factor_entries)."""
    if element == 'nedelec':
        inner = getattr(mesh, 'n_faces', 0) or mesh.n_elements
        return mesh.n_edges if order == 1 else 2 * (mesh.n_edges + inner)
    return components * (mesh.n_nodes + (mesh.n_edges if order == 2 else 0))


def grid_factor_flops(n_unknowns, dimensions) -> float:
    """Flops (real, LDL^T) of the factor of the host curves' operator, one unknown per cell of a square / cube, counted
    on box_dissection_entries' elimination order: a column of c entries updates c^2 / 2 entries, 2 flops each."""
    side = max(int(round(max(float(n_unknowns), 1.0) ** (1.0 / dimensions))), 2)
    counted = _box_counts(((side, False, False, False),) * dimensions, 1.0, ND_LEAF_CELLS, False)[1]
    # the rounding of the side, by the growth of the flops: n^(3/2) in 2D, n^2 in 3D
    return counted * (float(n_unknowns) / side ** dimensions) ** (2.0 if dimensions == 3 else 1.5)


@lru_cache(maxsize=4096)
def _leaf_entries(box) -> int:
    """Pairs of cells (a diagonal one included) in the factor columns of a leaf box eliminated in index order, longest
    axis slowest: a column reaches no further than one layer on (+ its diagonal neighbours), a cell on a bordering
    separator fills its row from its first neighbour in the box on."""
    box = sorted(box, key=lambda axis: -axis[0])
    extents = [axis[0] for axis in box]
    size = math.prod(extents)
    strides = [math.prod(extents[position + 1:]) for position in range(len(extents))]
    reach = size - 1 if any(wraps for *_, wraps in box) else sum(strides)
    pairs = sum(min(reach, size - 1 - position) + 1 for position in range(size))
    for axis, (extent, lo, hi, _wraps) in enumerate(box):
        others = [position for position in range(len(box)) if position != axis]
        for present, layer in ((lo, 0), (hi, extent - 1)):
            if present:
                for site in itertools.product(*(range(extents[other]) for other in others)):
                    first = layer * strides[axis] + sum(max(index - 1, 0) * strides[other]
                                                        for index, other in zip(site, others))
                    pairs += size - first
    return pairs


@lru_cache(maxsize=65536)
def _box_counts(box, per_cell, leaf_cells, yee_faces, ordered_leaves=False) -> tuple:
    """(factor entries, flops) of one box and everything inside it: per axis (cells, its lo / hi face is an ancestor
    separator, an uncut periodic axis); cached, since a level has only a few distinct boxes."""
    extents = [extent for extent, *_ in box]
    if yee_faces:
        component_extents = [extent + lo for extent, lo, _hi, _wraps in box]

        def plane_sites(normal):   # tangential component sites of a plane normal to this axis, across the box
            return sum(component_extents[component] * extents[3 - normal - component]
                       for component in range(3) if component != normal)
    else:
        def plane_sites(normal):
            return math.prod(extents[:normal] + extents[normal + 1:])
    # sites just outside the box's faces (ancestor separators; none on the grid boundary)
    boundary = sum(plane_sites(axis) * (lo + hi) for axis, (_extent, lo, hi, _wraps) in enumerate(box))
    # an uncut periodic axis needs two planes to halve it: it is cut only when twice as long as the others
    axis = int(np.argmax([extent / (2 if wraps else 1) for extent, _lo, _hi, wraps in box]))
    entries = flops = 0.0
    leaf = math.prod(extents) <= leaf_cells or extents[axis] < 3
    if leaf:
        eliminated = (sum(component_extents[component] * math.prod(extents) // extents[component]
                          for component in range(3)) if yee_faces else math.prod(extents))
    else:
        eliminated = plane_sites(axis)
        extent, lo, hi, wraps = box[axis]
        if wraps:   # the ring opened by one plane: both ends of what is left border it
            parts = ((extent - 1, True, True, False),)
        else:       # the middle plane
            middle = extent // 2
            parts = ((middle, lo, True, False), (extent - middle - 1, True, hi, False))
        for part in parts:
            if part[0] > 0:
                part_entries, part_flops = _box_counts(box[:axis] + (part,) + box[axis + 1:], per_cell, leaf_cells,
                                                       yee_faces, ordered_leaves)
                entries, flops = entries + part_entries, flops + part_flops
    unknowns, coupled = per_cell * eliminated, per_cell * boundary
    # the separator's columns hold c = coupled + 1 .. coupled + unknowns entries: the sums of c and of c^2
    if leaf and ordered_leaves:   # (its flops stay those of a dense one)
        entries += per_cell ** 2 * _leaf_entries(box)
    else:
        entries += 0.5 * unknowns * (unknowns + 1.0) + unknowns * coupled
    flops += unknowns ** 3 / 3.0 + unknowns ** 2 * coupled + unknowns * coupled ** 2
    return entries, flops


def factor_time_scales(entries, n_unknowns, dimensions=3) -> tuple:
    """(factor, solve) scales of the host factor curves for a factor of `entries` counted entries of one triangle at
    n_unknowns rows: r = entries over those of the curves' operator (one unknown per cell of a square / cube) at equal
    unknowns; a solve streams the factor (r), separators r^1/2 wider take r^3/2 the flops."""
    n_unknowns = max(float(n_unknowns), 1.0)
    side = max(int(round(n_unknowns ** (1.0 / dimensions))), 2)
    # the rounding of the side, by the growth of the fill: n log n in 2D, n^(4/3) in 3D
    rounding = (n_unknowns / side ** dimensions) ** (4.0 / 3.0 if dimensions == 3 else 1.0)
    ratio = float(entries) / (box_dissection_entries((side,) * dimensions) * rounding)
    return ratio ** 1.5, ratio


def host_curve_library(back_end) -> str:
    """HostLU / HostSolve library of a host back end: 'pardiso' / 'mumps' (double) on their own profile curves, else
    'superlu'."""
    return back_end if back_end in ('pardiso', 'mumps') else 'superlu'


def host_direct_factor_ops(library, n_unknowns, dimensions, complex_values, factor_scale, analysis_share=1.0) -> tuple:
    """HostLU ops of one factorisation on the profile's curves of `library` whose flops are factor_scale x the curve
    operator's. SuperLU: the curve x factor_scale. PARDISO / MUMPS: the slower of two bounds (te.Slowest): its rows (the
    analysis curve at equal unknowns, unscaled: PARDISO is row-bound up to ~1e6 unknowns in 2D) or its flops (all of
    them on the 3D refactorisation curve, the flop-bound one, at the cube that takes as many, + the analysis share at
    equal unknowns)."""
    from ..core import time_estimate as te
    n_unknowns, factor_scale = float(n_unknowns), float(factor_scale)
    if library == 'superlu':
        return (te.HostLU(n_unknowns, dimensions, complex_values, scale=factor_scale),)
    curve = te.HostLU(n_unknowns, dimensions, complex_values, scale=min(factor_scale, 1.0), library=library,
                      analysis_share=analysis_share)
    if factor_scale <= 1.0:
        return (curve,)
    flops = factor_scale * grid_factor_flops(n_unknowns, dimensions) * (4.0 if complex_values else 1.0)
    cube = FLOP_CUBE * math.sqrt(flops / grid_factor_flops(FLOP_CUBE, 3))   # flops ~ n^2
    flop_bound = (te.HostLU(cube, 3, library=library, analysis_share=0.0),)
    if analysis_share > 0.0:   # analysis_share x the analysis curve
        flop_bound += (te.HostLU(n_unknowns, dimensions, complex_values, scale=float(analysis_share),
                                 library=library, analysis_share=1.0),)
    return (te.Slowest(((curve,), flop_bound)),)


def cudss_2d_scale(entries_per_row) -> float:
    """Factor and solve scale of a 2D cuDSS factor with this many stored operator entries per row on the 5-point
    cudss curves: the fill law of factor_device_bytes (cuDSS orders the unknowns of a grid point apart, so the b^1.5
    flops of a host factor with b unknowns per point do not apply)."""
    return math.sqrt(max(float(entries_per_row), 1.0) / CUDSS_REFERENCE_ROWS[2])


def _entries_per_row(work) -> float:
    """Stored operator entries per row of a cuDSS SolverWork; ValueError without them (the fill follows from them)."""
    if not work.nnz > 0.0:
        raise ValueError(f"cuDSS time recipe of physics '{work.physics}', role '{work.role}': SolverWork.nnz is missing")
    return float(work.nnz) / max(float(work.unknowns), 1.0)


def cudss_3d_small_ops(mixed, work) -> tuple:
    """(share, factorisation op, solve op) of a 3D cuDSS factor below the sizes the 3D recipe was fitted on: the 2D
    curves at equal factor entries (factor_device_bytes' growth laws), which hold the launches, host preparation and
    index work that bound a small factor. share falls from 1 to 0 at CUDSS_FIT_MIN_UNKNOWNS, where the fit holds them:
    share x the factorisation adds to the fit's flops, share x the solve replaces that share of the fit's."""
    from ..core import time_estimate as te
    n_unknowns = max(float(work.unknowns), 2.0)
    share = max(1.0 - n_unknowns / CUDSS_FIT_MIN_UNKNOWNS, 0.0)
    fill = (CUDSS_FILL_3D * math.sqrt(_entries_per_row(work) / CUDSS_REFERENCE_ROWS[3]) * n_unknowns ** (4.0 / 3.0)
            / CUDSS_FILL_2D)
    equal_fill = max(fill, 4.0)   # n of n log2 n = fill: a contracting fixed point
    for _ in range(20):
        equal_fill = max(fill / math.log2(equal_fill), 4.0)
    return (share, te.DeviceFactor(equal_fill, 2, mixed, device_values=work.device_values),
            te.DeviceSolve(equal_fill, 2, mixed))


def periodic_fill_ratio(extent, n_nodes, periodic) -> float:
    """Factor entries of a periodic cell over those of the open one, counted on the grid of n_nodes equal cells filling
    extent (lo, hi per axis [m]): an element mesh's own count (fem.dissection) is of the open mesh; 1 without periodic
    axes."""
    if not any(periodic):
        return 1.0
    lengths = [float(high) - float(low) for low, high in zip(extent[0::2], extent[1::2])]
    spacing = (math.prod(lengths) / max(float(n_nodes), 1.0)) ** (1.0 / len(lengths))
    shape = tuple(max(int(round(length / spacing)), 1) for length in lengths)
    return box_dissection_entries(shape, periodic=tuple(periodic)) / box_dissection_entries(shape)


CUDSS_PLANS_ITEM = 'cuDSS plans'
CUDSS_CHECKS_ITEM = 'cuDSS deferred accuracy checks'


def time_item_labels(back_end) -> dict:
    """Labels of time_estimate's items for a resolved back end (the solve methods name them): 'factorisations' and
    'solves' (always priced) and 'factor_extras' (plans, checks, operator transfers: priced in some runs only)."""
    library = factor_label(back_end)
    extras = ((CUDSS_PLANS_ITEM, CUDSS_CHECKS_ITEM) if back_end in CUDSS_BACK_ENDS
              else (f'{library} operator transfers',))
    return {'factorisations': f'{library} factorisations', 'solves': f'{library} solves', 'factor_extras': extras}


def time_estimate(values, work):
    """Run-time recipe of a sparse_direct role (core.time_estimate.SolverWork): host SuperLU factorisations (+ the
    CSR transfer on the gpu) and triangular solves (+ rhs / solution transfers), the grid curves times
    work.factor_scale (flops) / solve_scale (fill); cuDSS by _cudss_time_items from work.nnz, without those two; 'auto'
    as the runtime decides it (expected_back_end: PARDISO / MUMPS on the cpu from AUTO_HOST_MIN_UNKNOWNS
    work.auto_unknowns); PARDISO and MUMPS (double) on their own profile curves (one analysis per sweep of
    factorizations, the rest refactors; factor_scale by host_direct_factor_ops); the mixed host back ends by the SuperLU
    items x HOST_DIRECT_FACTOR_TIME / HOST_DIRECT_SOLVE_TIME (mixed solves x HOST_DIRECT_MIXED_FULL_SOLVES;
    uncalibrated); cusolver_qr is not estimated."""
    from ..core import time_estimate as te
    back_end = expected_back_end(values.get('back_end', 'auto'), work.backend,
                                 n_unknowns=work.auto_unknowns or work.unknowns)
    if back_end in CUDSS_BACK_ENDS and work.dimensions in (2, 3):
        return te.TimeEstimate(_cudss_time_items(back_end, work))
    if back_end not in HOST_FACTOR_BACK_ENDS:
        return te.TimeEstimate(not_estimated=(f"sparse_direct back_end '{back_end}' ({work.dimensions}D)",))
    library = host_curve_library(back_end)
    mixed = back_end in HOST_DIRECT_BACK_ENDS and library == 'superlu'
    label = factor_label(back_end)   # 'SuperLU' for scipy_splu
    factor_scale = work.factor_scale * (HOST_DIRECT_FACTOR_TIME if mixed else 1.0)
    solve_scale = work.solve_scale * (HOST_DIRECT_SOLVE_TIME * HOST_DIRECT_MIXED_FULL_SOLVES if mixed else 1.0)
    gpu = work.backend == 'gpu'
    solve = (te.HostSolve(work.unknowns, work.dimensions, work.complex, work.rhs, scale=solve_scale,
                          library=library),) + (
        (te.Transfer(2.0 * work.unknowns * work.value_bytes * work.rhs),) if gpu else ())
    factor = host_direct_factor_ops(library, work.unknowns, work.dimensions, work.complex, factor_scale,
                                    analysis_share=1.0 / max(float(work.factorizations), 1.0))
    labels = time_item_labels(back_end)
    items = [te.TimeItem(labels['factorisations'], 'factorisation', float(work.factorizations),
                         work.factorizations_kind, factor,
                         per_step=work.factor_per_step, counter=work.counter('factorizations'),
                         seconds_counter=work.counter('factor_seconds')),   # timed around the factorisation only
             te.TimeItem(labels['solves'], 'solve', float(work.solves), work.solves_kind, solve,
                         per_step=work.per_step)]
    if gpu:
        items.append(te.TimeItem(f'{label} operator transfers', 'factorisation', float(work.factorizations),
                                 work.factorizations_kind, (te.Transfer(work.nnz * (work.value_bytes + 4)),),
                                 per_step=work.factor_per_step))
    return te.TimeEstimate(tuple(items))


def cudss_plan_fraction(work) -> float:
    """Share of a fresh plan the work's plan costs: CUDSS_KEPT_ORDERING_PLAN_FRACTION when the caller marks it as
    finding a kept ordering (SolverWork.ordering_kept, R1c: a sweep's later runs on one mesh, an eigen role after a
    driven role of the same pattern), else 1."""
    return CUDSS_KEPT_ORDERING_PLAN_FRACTION if getattr(work, 'ordering_kept', False) else 1.0


def cudss_2d_ops(mixed, work) -> tuple:
    """(plan, factorisation, solve) ops of a 2D cuDSS factor on the profile's 5-point cudss curves (the device
    refactorisation curve with work.device_values), scaled by cudss_2d_scale of the stored entries per row (never by
    work.factor_scale / solve_scale, a host factor's) and, for a real operator, CUDSS_REAL_FLOPS / CUDSS_REAL_BYTES; the
    plan by cudss_plan_fraction too."""
    from ..core import time_estimate as te
    n_unknowns, fill_scale = float(work.unknowns), cudss_2d_scale(_entries_per_row(work))
    real_flops, real_bytes = (1.0, 1.0) if work.complex else (CUDSS_REAL_FLOPS, CUDSS_REAL_BYTES)
    return (te.DevicePlan(n_unknowns, 2, scale=fill_scale * cudss_plan_fraction(work)),
            te.DeviceFactor(n_unknowns, 2, mixed, scale=fill_scale * real_flops, device_values=work.device_values),
            te.DeviceSolve(n_unknowns, 2, mixed, scale=fill_scale * real_bytes))


def _cudss_time_items(back_end, work):
    """TimeItems of a cuDSS back end: work.plans host plans, one by default (later factorisations reuse it while the
    pattern holds: previous=; on a kept ordering: cudss_plan_fraction), device factorisations and solves (+ R3's
    deferred check of each refreshed double factor from device values: one product and two norms); 2D on the profile
    curves (cudss_2d_ops: the refactorisation curve holds the host route's preparation, or the device one with
    work.device_values; the mixed solve curve its refinement), 3D on the arpack_shift_invert fit scaled by CUDSS_REAL_*
    for real operators and CUDSS_MIXED_FULL_SOLVES (module constants), the values moved per refactorisation by its
    route, with cudss_3d_small_ops below the fitted sizes; work.factor_scale / solve_scale are a host factor's: unused."""
    from ..core import time_estimate as te
    from . import arpack_shift_invert as fit
    n_unknowns = float(work.unknowns)
    mixed = back_end == 'cudss_mixed'
    factorizations = float(work.factorizations)
    plans = float(work.plans) if factorizations else 0.0
    checks = ()
    if work.device_values and not mixed and factorizations > 1.0:   # R3: a refreshed double factor's first solve
        checks = (te.TimeItem(CUDSS_CHECKS_ITEM, 'factorisation', factorizations - 1.0,
                              work.factorizations_kind, (te.Spmv(n_unknowns, work.nnz, work.value_bytes),
                                                         (2.0, te.Reduction(n_unknowns, work.value_bytes, True))),
                              per_step=work.factor_per_step),)
    if work.dimensions == 2:
        plan, factor, solve = cudss_2d_ops(mixed, work)
        return (te.TimeItem(CUDSS_PLANS_ITEM, 'plan', plans, 'guess', (plan,), per_step=work.plans_per_step,
                            counter=work.counter('cudss_plans'), seconds_counter=work.counter('factor_seconds')),
                te.TimeItem('cuDSS factorisations', 'factorisation', factorizations, work.factorizations_kind,
                            (factor,), per_step=work.factor_per_step, counter=work.counter('factorizations'),
                            seconds_counter=work.counter('factor_seconds')),
                te.TimeItem('cuDSS solves', 'solve', float(work.solves) * float(work.rhs), work.solves_kind,
                            (solve,), per_step=work.per_step)) + checks
    real_bytes, real_flops = (1.0, 1.0) if work.complex else (CUDSS_REAL_BYTES, CUDSS_REAL_FLOPS)
    device_bytes = (fit.CUDSS_BYTES_PER_UNKNOWN * n_unknowns * (n_unknowns / fit.CUDSS_REFERENCE_UNKNOWNS)
                    ** fit.CUDSS_BYTES_GROWTH * (1.0 if mixed else fit.CUDSS_DOUBLE_BYTES) * real_bytes)
    flops = (fit.CUDSS_FACTOR_FLOPS * (n_unknowns / fit.CUDSS_REFERENCE_UNKNOWNS) ** fit.CUDSS_FACTOR_GROWTH
             * (1.0 if mixed else fit.CUDSS_DOUBLE_FACTOR_TIME) * real_flops)
    small_share, small_factor, small_solve = cudss_3d_small_ops(mixed, work)
    fitted = 1.0 - small_share
    single_solve = te.Elementwise(fit.CUDSS_SOLVE_READS * device_bytes, work.value_bytes * n_unknowns)
    solve = ((small_share, small_solve),) + (
        ((fitted * CUDSS_MIXED_FULL_SOLVES, single_solve),
         (fitted * (CUDSS_MIXED_FULL_SOLVES - 1.0), te.Spmv(n_unknowns, work.nnz, work.value_bytes))) if mixed
        else ((fitted, single_solve),))
    # a refactorisation moves the values only: none from device values (DevicePencil, device CSR), one upload on the
    # host route's planned pattern (H1); the plan's full upload is in the plan item
    upload = () if work.device_values else (te.Transfer(work.nnz * work.value_bytes),)
    return (te.TimeItem(CUDSS_PLANS_ITEM, 'plan', plans, 'guess',
                        (te.HostStream(fit.CUDSS_PLAN_HOST_BYTES * n_unknowns * cudss_plan_fraction(work)),
                         te.Transfer(work.nnz * (work.value_bytes + 4))), per_step=work.plans_per_step,
                        counter=work.counter('cudss_plans'),
                        seconds_counter=work.counter('factor_seconds')),   # factor_seconds includes the plans
            te.TimeItem('cuDSS factorisations', 'factorisation', factorizations, work.factorizations_kind,
                        (te.DenseFlops(flops), (small_share, small_factor), *upload), per_step=work.factor_per_step,
                        counter=work.counter('factorizations'), seconds_counter=work.counter('factor_seconds')),
            te.TimeItem('cuDSS solves', 'solve', float(work.solves) * float(work.rhs), work.solves_kind, solve,
                        per_step=work.per_step)) + checks
