"""Memory / run-time estimate pieces both FEM solid estimators share (definition.py triangles, definition3d.py
tetrahedra): the 'linear' K_ff / tangent factor items and their fill, the ModalPencil basis counts and cuDSS phases, the
kept HarmonicSystem's cuDSS pencil items, the MUMPS / PARDISO host factor items, the host assembly prices and the
pattern_sum stream; imported by both definitions at module level (mechanics sub file "Memory estimates")."""
from ...core import time_estimate as te
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, EIGEN_SOLVE_PHASE, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, host_counted_lu_bytes, superlu_copy_bytes,
                                     superlu_host_bytes)
from ...model.definition_helpers import (eigen_factorization, eigen_search_counts, eigen_search_rows,
                                         eigen_subspace_size)
from ...model.schema import EIGENFREQUENCY_STUDY, solver_backend
from ...solvers.arpack_shift_invert import (CUDSS_FACTORIZATIONS, DEVICE_PENCIL_MIN_ENTRIES, MIXED_EIGEN_MIN_UNKNOWNS,
                                            SINGLE_BASIS_MIN_TOLERANCE, arnoldi_basis_bytes, arnoldi_basis_size)
from ...solvers.host_direct import (HOST_DIRECT_BACK_ENDS, double_of, factor_label, host_direct_precision,
                                    solver_host_bytes, superlu_bytes_scale)
from ...solvers.sparse_direct import AUTO_BACK_END_KEY
from .definition_common import modal_resonance_count, vibration_search, vibration_shifts
from .modal import EXTRA_EIGENVALUES

# FEM host assembly price of the run-time recipes (solver_fem / solver_fem3d, host float64; uncalibrated: compare with
# the time split of the solid_fem_* selftests): host bytes per COO entry of one assembly (element B^T C B by
# quadrature, COO -> CSR, dof maps, the rigid-mode graph) and its numpy / scipy calls
FEM_ASSEMBLY_BYTES_PER_COO = 300
FEM_ASSEMBLY_CALLS = 200
# host CSR passes of fem.assembly.pattern_sum / pattern_combination (read + write of the entry bytes each), counted from
# the code: tocoo of each part, the concatenation, the COO -> CSR counting sort, its index sort and the duplicate sum
CSR_REBUILD_PASSES = 5


# system_fem.periodic_layout: the prolongation of a periodic cell at phase 1 and its reduced stiffness
PERIODIC_STATIC_ITEM = 'periodic cell of the static solve: P and K_r = P^T K P (float64 CSR)'
LINEAR_STATIC_STATE_PHASE = 'static state'   # the 'linear' factor solve_static_state releases before the pencils
# labels of the linear_factor_items one solve holds (the rest belong to the factor): split_linear_items
_LINEAR_SOLUTION_ITEM = 'linear free-dof solution vector (float64)'
_LINEAR_SOLVE_VECTORS_ITEM = 'linear cuDSS solve vectors (mixed: the GMRES basis)'


def split_linear_items(items, factors=()) -> tuple:
    """(factor labels, solve labels) of linear_factor_items' run / transient items and cuDSS factors, each label once:
    a solve holds the solution vector and the cuDSS solve vectors, the factorisation the rest."""
    factor, solve = [], []
    for item in (*items, *factors):
        label = item[1] if len(item) == 3 else item[0]
        target = solve if label in (_LINEAR_SOLUTION_ITEM, _LINEAR_SOLVE_VECTORS_ITEM) else factor
        if label not in target:
            target.append(label)
    return tuple(factor), tuple(solve)


def factor_fill(mesh, order, unknowns, components, periodic_axes=(), part=None):
    """The direct_estimates.FactorFill (fill of factor_device_bytes, host_factor_items) of a Lagrange operator of
    `unknowns` dofs, components per node, on an element mesh: direct_estimates.mesh_factor_entries, counted on the
    built mesh, before it on a square / box of its vertices. periodic_axes: names of the axes closed on themselves;
    part: the elements of the solid (definition_common.solid_part)."""
    from ...solvers.direct_estimates import FactorFill, mesh_factor_entries
    periodic = tuple(axis in periodic_axes for axis in 'xyz'[:len(mesh.extent) // 2])
    return FactorFill(mesh_factor_entries(mesh, order, unknowns, components, periodic=periodic, part=part))


def linear_factor_items(dofs, entries, back_end, on_gpu, dimensions, kept=True, refreshed=False) -> tuple:
    """(run items, transient items, cuDSS factors) of system_fem.DirectElasticSystem's 'linear' K_ff / tangent factor;
    kept False: solve_static_state releases it before the pencils (phase 'static state'); refreshed: host Newton
    tangents refactorise it on its pattern (the device value refresh)."""
    if not on_gpu:
        return [], [], []
    from ...solvers.direct_estimates import (CUDSS_SOLVE_PHASE, index_map_bytes, operator_copy_bytes,
                                             refresh_peak_bytes, solve_buffer_bytes, solve_peak_bytes)
    from ...solvers.sparse_direct import CUDSS_BACK_ENDS
    phase = 'static factorisation' if kept else LINEAR_STATIC_STATE_PHASE
    solution = (_LINEAR_SOLUTION_ITEM, FLOAT64_BYTES * dofs)
    if back_end not in CUDSS_BACK_ENDS:   # host SuperLU of a downloaded copy: _solve_free uploads the reduced K_ff CSR
        csr = ('reduced K_ff CSR uploaded for the factor (float64)',   # for the factorize call only
               FLOAT64_BYTES * entries + INT32_BYTES * (entries + dofs + 1))
        return ([solution], [(phase, *csr)], []) if kept else ([], [(phase, *csr), (phase, *solution)], [])
    # CudssFactorization kept by the DiffusionDirectSolver until the next assembly, planned from the host K_ff
    # (_solve_free -> factorize_host_operator(symmetric_known=True): equilibration and lower-triangle take on the
    # host), so the pool holds its equilibrated lower-triangle CSR and diagonal (mixed: + the float32 factor copy), the
    # rhs buffer and row scale, and a solve's vectors: no device CSR of K_ff, index maps or symmetry check.
    # refreshed (CudssFactorization.refactorize on the planned pattern = the device value refresh): its index maps
    # stay, its uploaded and equilibrated values are a phase. A re-assembled K_ff on an unchanged free set refreshes
    # the same way (not booked: no setting tells it; the run ledger shows it as unaccounted).
    mixed = back_end == 'cudss_mixed'
    values = ('linear cuDSS equilibrated lower-triangle CSR, diagonal, rhs buffer and row scale',
              operator_copy_bytes(dofs, entries, FLOAT64_BYTES, symmetric=True, mixed=mixed)
              + solve_buffer_bytes(dofs, FLOAT64_BYTES, mixed))
    solving = (_LINEAR_SOLVE_VECTORS_ITEM, solve_peak_bytes(dofs, FLOAT64_BYTES, mixed))
    maps = ('linear cuDSS index maps of the refreshed pattern', index_map_bytes(dofs, entries, symmetry_check=False))
    refresh = ('linear cuDSS refactorisation (uploaded and equilibrated values)',
               refresh_peak_bytes(entries, FLOAT64_BYTES, symmetry_check=False, n_unknowns=dofs, mixed=mixed))
    factors = [('linear cuDSS factor of K_ff', dofs, entries, FLOAT64_BYTES, dimensions, mixed)]
    if kept:   # a solve's vectors (and a refresh's values) are phases of their own
        held = [solution, values] + ([maps] if refreshed else [])
        return held, [(CUDSS_SOLVE_PHASE, *solving)] + ([(phase, *refresh)] if refreshed else []), factors
    # released before the pencils: its whole life is one phase
    group = [values, solving, solution] + ([maps, refresh] if refreshed else [])
    return [], [(phase, label, size) for label, size in group], factors



def eigen_basis_counts(context, dofs, rigid_motions=0, pml=False, factored=True) -> tuple:
    """(n_wanted, n_basis) of one modal.ModalPencil shift solve: n_resonances + EXTRA_EIGENVALUES + rigid motions (+
    n_resonances again with an elastic PML shell, ModalPencil._n_wanted) and the eigs / eigsh basis, with a processor
    factor the vectors of a search that solves several together where that is more (a pencil with loss or a PML at the
    larger count of a real one); factored False: the inner solves of a matrix-free stiffness."""
    n_resonances = modal_resonance_count(context)
    n_wanted = max(min(n_resonances * (2 if pml else 1) + EXTRA_EIGENVALUES + int(rigid_motions), dofs - 1), 1)
    if factored:
        return n_wanted, max(eigen_search_rows(context.solvers, n_wanted, dofs, kind=kind)
                             for kind in ('self-adjoint', 'complex symmetric'))
    return n_wanted, arnoldi_basis_size(n_wanted, dofs, eigen_subspace_size(context.solvers))


# DevicePencil set-up transients per stored entry beside the term uploads and the int64 lower take
# (sparse_direct.DevicePencil.__init__): the device symmetry check (int64 rows, columns, keys and argsort permutation)
_SYMMETRY_CHECK_BYTES = 32


# Transient phases of a modal pencil (ModalPencil.release() after each solve / search), in the order the code runs
# them (arpack_shift_invert eigsh_shifted / eigs_shifted): the DevicePencil upload before the factor is planned; eigs
# only: the factorisation, before ShiftPencil.device_mass and the Arnoldi basis exist (eigsh uploads M before it); the
# Arnoldi solve with the factor, the mass product and (eigs) the device Krylov-Schur basis
EIGEN_SETUP_PHASE = 'eigen pencil set-up'
EIGEN_FACTOR_PHASE = 'eigen factorisation'
EIGEN_PHASE = EIGEN_SOLVE_PHASE
# labels of the eigen_device_items held by one operator application (the rest belong to the factor): split_eigen_items
_SOLVE_VECTORS_ITEM = "eigen cuDSS one solve's vectors"
_MASS_PRODUCT_ITEM = 'eigen device mass product (M on its own pattern, device_matrix; product vectors)'
_DEVICE_BASIS_ITEM = 'eigen device Krylov-Schur basis ({n_basis} + 3 x {dtype})'   # dtype: complex64 / complex128


def split_eigen_items(transient_items) -> tuple:
    """(factor labels, application labels) of eigen_device_items' transient items, each label once: one operator
    application holds the solve vectors, the device mass product and the device Krylov-Schur basis, the factor the
    rest (pencil terms, uploads, index maps, values, buffers, CSR copies)."""
    factor, applied = [], []
    for _, label, _ in transient_items:
        target = (applied if label in (_SOLVE_VECTORS_ITEM, _MASS_PRODUCT_ITEM)
                  or label.startswith(_DEVICE_BASIS_ITEM.split('(')[0]) else factor)
        if label not in target:
            target.append(label)
    return tuple(factor), tuple(applied)


def eigen_device_items(context, dofs, entries, value_bytes, terms=2, term_bytes=None, symmetric=True, checked=False,
                       dimensions=2, complex_eigs=False, n_basis=0, mass_entries=None, mass_bytes=None) -> tuple:
    """(transient items by phase, host items, cuDSS factors, {factor label: its phases}, basis_on_device) of the eigen
    ShiftPencil (modal.ModalPencil) on a cuDSS factorization; ((), (), (), {}, False) on SuperLU. complex_eigs: the
    eigs_shifted path (a complex pencil: PML, loss, loaded electrodes; else eigsh_shifted), whose device matvec runs the
    device Krylov-Schur on n_basis vectors when device_arnoldi_fits; mass_entries: stored entries of M itself (None:
    the pencil's, an upper bound; a vector Lagrange mass: entries / components); term_bytes: value bytes of each
    stiffness term (None: value_bytes), mass_bytes: of the M term (None: term_bytes; ShiftPencil keeps a real M float64
    in a complex pencil, a loss-only pencil: 8)."""
    from ...solvers.device_matrices import device_matrix_bytes, device_product_bytes
    from ...solvers.direct_estimates import index_map_bytes, operator_copy_bytes, solve_buffer_bytes, solve_peak_bytes
    factorization = eigen_factorization(context.solvers)
    if factorization not in CUDSS_FACTORIZATIONS:
        return (), (), (), {}, False
    term_bytes = value_bytes if term_bytes is None else term_bytes
    mass_bytes = term_bytes if mass_bytes is None else mass_bytes
    term_total = (terms - 1) * term_bytes + mass_bytes   # value bytes of every stored term together
    # S5c (ArpackShiftInvertSolver.factorization_for): a small cudss_mixed pencil factors in double on the host route
    switched = factorization == 'cudss_mixed' and dofs < MIXED_EIGEN_MIN_UNKNOWNS
    mixed = factorization == 'cudss_mixed' and not switched
    buffers = ('eigen cuDSS rhs buffer and row scale', solve_buffer_bytes(dofs, value_bytes, mixed))
    solve_vectors = (_SOLVE_VECTORS_ITEM, solve_peak_bytes(dofs, value_bytes, mixed))
    factor_label = 'eigen cuDSS factor of K - sigma M'
    factors = ((factor_label, dofs, entries, value_bytes, dimensions, mixed),)
    host_items = (('eigen shift pencil term values and diagonals', term_total * (entries + dofs)),)
    if not (entries >= DEVICE_PENCIL_MIN_ENTRIES and not switched):
        # a factor of the host K - sigma M: its lower-triangle (LU: full) CSR copies in the pool; host ARPACK
        copies = ('eigen cuDSS lower-triangle CSR copies',
                  operator_copy_bytes(dofs, entries, value_bytes, symmetric=symmetric, mixed=mixed))
        items = tuple((EIGEN_PHASE, label, size) for label, size in (buffers, solve_vectors, copies))
        return items, host_items, factors, {factor_label: EIGEN_PHASE}, False
    # DevicePencil (terms of term_bytes, R4: a symmetric one keeps the lower triangle with its diagonal, (entries +
    # dofs) / 2 values per term), counted array by array; DevicePencil.__init__ takes the lower triangle of a vouched
    # symmetric pencil on the host (nothing beyond the stored terms), else it holds the full terms, the int64 lower
    # take and the new lower terms together
    lower = (entries + dofs) // 2 if symmetric else entries
    stored = ('eigen DevicePencil stored terms', term_total * lower)
    upload = ('eigen DevicePencil upload transients (full terms, lower take, symmetry check)',
              0 if symmetric and not checked else
              term_total * entries + (8 * lower if symmetric else 0)
              + (int((_SYMMETRY_CHECK_BYTES + 2 * term_bytes) * entries) if checked else 0))
    # the CudssFactorization planned from the pencil's device values (refactorize_device_lower: the lower triangle's
    # index maps alone; refactorize_device_values of a full-pattern pencil: rows, columns and diagonal slots; the
    # planned CSR shares their index arrays: no CSR copies on top), the equilibrated values (symmetric: lower triangle
    # + diagonal; mixed: + the half-size factor copy)
    maps = ('eigen cuDSS index maps of the pencil pattern',
            index_map_bytes(dofs, entries, symmetry_check=False, lower_only=symmetric, symmetric=symmetric))
    values = ('eigen cuDSS equilibrated values (symmetric: lower triangle and diagonal)',
              (value_bytes + (value_bytes // 2 if mixed else 0)) * lower + (value_bytes * dofs if symmetric else 0))
    # factorize_pencil keeps the combined pencil values until the new factor is probed (a full-pattern pencil: or the
    # float64 row-scale gathers and their product of its equilibration, if larger)
    combined = ('eigen combined pencil values of one factorisation',
                value_bytes * lower if symmetric else max(value_bytes, 3 * FLOAT64_BYTES) * entries)
    # ShiftPencil.device_mass: the host M uploaded on its own pattern by device_matrices.device_matrix (float64 when
    # real, also in a complex pencil; on a symmetric DevicePencil its strict lower triangle + diagonal); the product's
    # vectors (eigs: complex operands; eigsh: the pencil dtype) and the solve input
    mass_entries = entries if mass_entries is None else int(mass_entries)
    real_mass = mass_bytes == FLOAT64_BYTES
    mass = (_MASS_PRODUCT_ITEM,
            device_matrix_bytes(dofs, mass_entries, symmetric, real_mass)
            + device_product_bytes(dofs, symmetric=symmetric, real=real_mass,
                                   complex_operand=complex_eigs or value_bytes > FLOAT64_BYTES)
            + value_bytes * dofs)
    # modal.ModalPencil._shift_solve: a complex64 basis on a node tolerance >= SINGLE_BASIS_MIN_TOLERANCE and a
    # symmetric pencil (eigs_shifted refuses it on a general one: no stationary float64 polish there)
    eigen = (context.solvers or {}).get('eigen')
    tolerance = float(eigen.values.get('tolerance', 0.0)) if eigen is not None else 0.0
    single_basis = tolerance >= SINGLE_BASIS_MIN_TOLERANCE and bool(symmetric)
    basis_on_device, basis_bytes = (arnoldi_basis_bytes(dofs, n_basis, solver_backend(context.spec),
                                                        device_matvec=True, single_basis=single_basis)
                                    if complex_eigs else (False, 0))
    basis = (_DEVICE_BASIS_ITEM.format(n_basis=n_basis, dtype='complex64' if single_basis else 'complex128'),
             basis_bytes if basis_on_device else 0)
    phases = {EIGEN_SETUP_PHASE: [stored, upload],
              EIGEN_PHASE: [stored, maps, values, buffers, solve_vectors, mass, basis]}
    factor_phases = [EIGEN_PHASE]
    if complex_eigs:   # eigs: the factor is planned and probed before device_mass() and the Arnoldi basis exist
        phases[EIGEN_FACTOR_PHASE] = [stored, maps, values, buffers, solve_vectors, combined]
        factor_phases.append(EIGEN_FACTOR_PHASE)
    else:   # eigsh: the factorisation runs with the mass product already uploaded
        phases[EIGEN_PHASE].append(combined)
    items = tuple((phase, label, size) for phase, group in phases.items() for label, size in group)
    return items, host_items, factors, {factor_label: tuple(factor_phases)}, basis_on_device


def harmonic_pencil_items(dofs, entries, back_end, term_value_bytes) -> list:
    """Pool run items of the kept frequency_response.HarmonicSystem on a cuDSS 'linear' runtime (DevicePencil, solve
    vectors, kept solution; no CSR copies: see eigen_device_items)."""
    from ...solvers.direct_estimates import solve_buffer_bytes, solve_peak_bytes
    from ...solvers.direct_estimates import device_pencil_bytes
    mixed = back_end == 'cudss_mixed'
    return [('frequency response cuDSS rhs buffer, row scale and one solve\'s vectors (complex)',
             solve_buffer_bytes(dofs, 16, mixed) + solve_peak_bytes(dofs, 16, mixed)),
            ('frequency response DevicePencil terms, index maps and per-frequency transients',
             device_pencil_bytes(entries, term_value_bytes, symmetric=True)),
            ('frequency response kept device solution (complex)', 16 * dofs)]


def pattern_sum_stream(parts, value_bytes, entries):
    """HostStream of a pattern_sum / pattern_combination of `parts` CSR operators of `entries` each (COO int32 rows and
    columns, CSR_REBUILD_PASSES read + write passes)."""
    return te.HostStream(2 * CSR_REBUILD_PASSES * parts * (value_bytes + 2 * INT32_BYTES) * entries)


def host_factor_items(name, superlu_label, n_unknowns, entries, symmetric=True, complex_values=False, *,
                      fill) -> tuple:
    """Host items of a factor of n_unknowns rows and `entries` stored operator entries at its counted fill (a
    direct_estimates.FactorFill: factor_fill of a mesh): ((superlu_label, core.memory_estimate.superlu_host_bytes),) for
    any name but a MUMPS / PARDISO back end / factorization (host_direct.HOST_DIRECT_BACK_ENDS; eigen names through
    eigen_host_direct first), which gets its values (host_direct.superlu_bytes_scale) with the library's factor kind in
    place of 'SuperLU L + U' in the label, plus what is kept beside them (host_direct.solver_host_bytes: equilibrated
    operator, row scale, the library's index arrays; mixed: GMRES vectors), as fem_system_estimate books them."""
    if name not in HOST_DIRECT_BACK_ENDS:
        return ((superlu_label, superlu_host_bytes(fill.entries, n_unknowns, entries, complex_values)),)
    library = factor_label(name)
    kind = f"{library} {'LDL^T' if symmetric else 'LU'}"
    label = superlu_label.replace('SuperLU L + U', kind).replace('SuperLU', kind)
    superlu_bytes = host_counted_lu_bytes(fill.entries, n_unknowns)   # complex128 L + U of the counted triangle
    if not complex_values:
        superlu_bytes = superlu_bytes * FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
    return ((label,
             int(superlu_bytes * superlu_bytes_scale(name, symmetric=symmetric, complex_values=complex_values))),
            (f'{library} solver copies (equilibrated operator, row scale; mixed: GMRES vectors)',
             solver_host_bytes(n_unknowns, entries, complex_values=complex_values, symmetric=symmetric, library=name,
                               mixed=host_direct_precision(name) == 'mixed')))


def eigen_host_direct(solvers, unknowns, symmetric=True):
    """The MUMPS / PARDISO factorization the 'eigen' runtime factors a pencil of `unknowns` with (an 'auto' as the run
    decides it: eigen_factorization; S5c, ArpackShiftInvertSolver.factorization_for: a *_mixed one below
    MIXED_EIGEN_MIN_UNKNOWNS factors in double), else None."""
    name = eigen_factorization(solvers, unknowns, symmetric)
    if name not in HOST_DIRECT_BACK_ENDS:
        return None
    if host_direct_precision(name) == 'mixed' and int(unknowns) < MIXED_EIGEN_MIN_UNKNOWNS:
        return double_of(name)
    return name


def counts_vibrations(context, settings_values, undamped=True) -> bool:
    """The modal solve counts the eigenvalues below its shifts: to number the bands, or to check a band search (a
    'symmetric' modal.ModalPencil only)."""
    return undamped and (vibration_search(context.spec) == 'band' or numbers_bands(context, settings_values))


def numbers_bands(context, settings_values, undamped=True) -> bool:
    """The modal solve numbers its bands (modal.ModalPencil.numbered: a Bloch cell or a guided wave), which takes a
    count: a lossless pencil without absorbing layers."""
    guided = context.spec.study.type == EIGENFREQUENCY_STUDY and settings_values.get('axial_wavenumber') is not None
    return undamped and (guided or any(settings_values.get(f'periodic_{axis}') for axis in 'xyz'))


def shift_count_items(context, unknowns, entries, symmetric, complex_values, first, fill) -> tuple:
    """Host items of the counts of counts_vibrations beside `first`, the items of the pencil's factor
    (host_factor_items; () on cuDSS); fill: its counted FactorFill. SuperLU
    tells its pivots only with copies of L and U, kept with it. A library tells the signs of a real factor, not of a
    Hermitian (Bloch) one, so it factorises the real symmetric [[A, -B], [B, A]] of twice the rows and 4 x the entries
    (arpack_shift_invert.HermitianFactor, in double): in place of the complex factor in a band search, once that one is
    released for the numbers of the bands (own_count). Booked is what it holds beyond the complex one. cuDSS chosen by
    'auto' in a band search: a counting SuperLU at the ends of the band, before the first factor."""
    name = eigen_factorization(context.solvers, unknowns, symmetric)
    if name == 'superlu':
        return (('copies of L and U read for the counts of modes',
                 superlu_copy_bytes(fill.entries, unknowns, complex_values)),)
    if symmetric:
        return ()
    if vibration_search(context.spec) == 'band' and name in CUDSS_FACTORIZATIONS:
        if not context.solvers['eigen'].values.get(AUTO_BACK_END_KEY):
            return ()   # no count there
        return (('counting SuperLU L + U factors with their copies (complex128)',
                 superlu_host_bytes(fill.entries, unknowns, entries) + superlu_copy_bytes(fill.entries, unknowns)),)
    doubled = COMPLEX128_CSR_ENTRY_BYTES * entries + FLOAT64_CSR_ENTRY_BYTES * 4 * entries   # K - sigma M, doubled
    if name in HOST_DIRECT_BACK_ENDS:
        second = host_factor_items(double_of(name), 'SuperLU factor', 2 * unknowns, 4 * entries,
                                   fill=type(fill)(4 * fill.entries))
        doubled += sum(size for _, size in second) - sum(size for _, size in first)
    return (('real operator of twice the rows for the counts of modes, beyond the complex factor',
             max(int(doubled), 0)),)


def earlier_shift_items(context, n_wanted, vector_bytes) -> tuple:
    """Host item of the eigenvectors that a search at several shifts holds until its end (modal._Candidate: views of
    the n_wanted vectors of their shift), but for the shift booked with the basis; a band: at the expected shifts."""
    shifts = vibration_shifts(context)
    if shifts < 2:
        return ()
    return ((f'eigenvectors of the other shifts ({shifts - 1} x {n_wanted} vectors)',
             (shifts - 1) * n_wanted * vector_bytes),)


def band_number_factorizations(context, settings_values, unknowns, symmetric, undamped=True) -> float:
    """Factorisations beside those of the shifts: one per shift of a Hermitian (Bloch) pencil on a library. A band
    search counts with its factors, and at its ends (search_counts)."""
    if symmetric or vibration_search(context.spec) == 'band' or not numbers_bands(context, settings_values, undamped):
        return 0.0
    if eigen_factorization(context.solvers, unknowns, symmetric) == 'superlu':
        return 0.0
    return eigen_search_counts(context)[0]['solves']
