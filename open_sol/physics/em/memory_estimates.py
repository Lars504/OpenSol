"""CPU memory estimators (E8) of the EM physics types and their allocating features, counted from the engines'
allocations: fields, coefficients, CPML psi slabs, poles on their boxes, loss accumulators, DFT / line spectra, point
traces, harmonic FDTD accumulators, the FDFD system and the host (eigen) factorisations. GUI-thread safe."""
import math
from functools import lru_cache

from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES,
                                     EIGEN_SOLVE_PHASE, FLOAT32_BYTES, FLOAT64_BYTES, INT32_BYTES, MemoryEstimate,
                                     host_lu_bytes, phase_before_items, solver_item, solver_items, window_cell_count)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.definition_helpers import (eigen_factorization, eigen_subspace_size, host_direct_back_end,
                                         linear_solver_cudss, resolved_back_end, resolved_stepper_precision,
                                         spec_merged_materials)
from ...model.definition_resonance import point_trace_items
from ...model.schema import OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY, resolve_values, solver_backend
from ...solvers.arpack_shift_invert import (APPLICATIONS_ITEM, CUDSS_FACTORIZATIONS, FACTORISATIONS_ITEM,
                                            LDLT_FACTORIZATIONS, MIXED_EIGEN_MIN_UNKNOWNS, MIXED_FACTORIZATIONS,
                                            arnoldi_basis_bytes, arnoldi_basis_size, device_arnoldi_fits)
from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, FactorFill, factor_device_bytes,
                                         index_map_bytes, operator_copy_bytes, refresh_peak_bytes, solve_buffer_bytes,
                                         solve_peak_bytes)
from ...solvers.host_direct import (HOST_DIRECT_FACTORIZATIONS, factor_label, host_direct_precision, solver_host_bytes,
                                    superlu_bytes_scale)
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_FACTOR_BACK_ENDS
from .bor_focused_beam import CHUNK_VALUES as _DEBYE_CHUNK_VALUES, QUADRATURE_BYTES_PER_VALUE
from .definition_bloch import bloch_active_axes
from .definition_common import (FREQUENCY_DOMAIN_STUDY, _q_accum_referenced, _study_wavelengths, brillouin_reads,
                                brillouin_scan_solves, eigen_solved)
from .eigenfrequency import (FILTER_BLOCK_COLUMNS, FILTER_ITEM, MAX_WIDENINGS, MIXED_ARPACK_TOLERANCE,
                             PML_RESONANCE_FRACTION)
from .fdtd_solve_methods import YEE_2D_STEP_ITEM, fdtd_solve_method
from .focused_beam import wave_count
from .materials import GYRATION_Z
from .mode_methods import (CONICAL_ASSEMBLY_ITEM, FEM_CONICAL_ASSEMBLY_ITEM, FEM_MODE_ASSEMBLY_ITEM,
                           MODE_ASSEMBLY_ITEM, conical_driven_method, conical_resonance_method,
                           cross_section_mode_method, eigen_back_end, resonance_search_sizes, study_wavelengths)
from .solve_methods_fdfd import (FEM_HELMHOLTZ_ASSEMBLY_ITEM, HELMHOLTZ_ASSEMBLY_ITEM, BOR_ASSEMBLY_ITEM,
                                 BOR_FOCUSED_BEAM_ITEM, BOR_PORT_MODES_ITEM, driven_direct_method, factorised_when)

# FDFD kept Helmholtz term plan (operators._HelmholtzPlan): per cell 9 terms (4 per x / y product + the cell term) into
# 5 operator entries; kept int32: 3 per product term, the first term of each entry, (entry, term) of the other terms
# and the pattern (indices + indptr)
_FDFD_PLAN_TERMS, _FDFD_OPERATOR_ROW, _FDFD_PRODUCT_TERMS = 9, 5, 8
_INT64_BYTES = 8
_FDFD_PLAN_BYTES = INT32_BYTES * (3 * _FDFD_PRODUCT_TERMS + _FDFD_OPERATOR_ROW
                                  + 2 * (_FDFD_PLAN_TERMS - _FDFD_OPERATOR_ROW) + _FDFD_OPERATOR_ROW + 1)
# assembly peak per cell: the plan build's sort (int32 rows / columns, int64 order + argsort result, the gathered rows
# per term; first assembly) over a later omega's term buffer (complex128 per term + one gathered 4-per-row factor)
_FDFD_ASSEMBLY_BYTES = max(_FDFD_PLAN_TERMS * (3 * INT32_BYTES + 2 * _INT64_BYTES),
                           (_FDFD_PLAN_TERMS + 4) * COMPLEX128_BYTES)
# Run phases (MemoryEstimate.transient_items) of the frequency-domain engines; never alive at the same time
ASSEMBLY_PHASE = 'assembly'                 # operator assembly temporaries (the system itself is a run item)
SOLVE_PHASE = 'solve'                       # one solve's material temporaries, an own (not kept) factor's copies
EIGEN_PHASE = EIGEN_SOLVE_PHASE             # solve_resonances / a mode solve: own factor copies, Krylov basis, filter
REFACTOR_PHASE = CUDSS_REFACTOR_PHASE        # refactorize on the planned pattern (a later frequency / order / iteration)
# fdtd_memory_estimate item names (the label before ' (') the cpu numba Yee twins stream (definition_fdtd prices only
# these as numba): fields, update coefficients and the Bloch imaginary set (its bulk is fields)
FDTD_FIELDS_ITEM, FDTD_COEFFICIENTS_ITEM, FDTD_BLOCH_ITEM = 'fields', 'update coefficients', 'Bloch imaginary field set'
FDTD_NUMBA_STREAMED_ITEMS = (FDTD_FIELDS_ITEM, FDTD_COEFFICIENTS_ITEM, FDTD_BLOCH_ITEM)
_REDUCED_PHASE = 'reduced solve'          # one reduced try of a reduced wavelength sweep: A V, Q, R
ADJOINT_PHASE = 'adjoint solve'             # one eps_sensitivity: transposed-solve temporaries and the gradients
FOCUSED_BEAM_RHS_PHASE = 'focused beam right-hand side'   # one TFSF rhs of a focused beam (FocusedBeamPhasor)
BRILLOUIN_SCAN_PHASE = 'Brillouin scan solve'   # one scan position of brillouin_scattering: moved-beam solve + fields
# _ResonanceFilter.measures: device column blocks alive at once (columns, conjugate, A v, B v and one product
# temporary; + D v with a row scale)
_FILTER_BLOCKS = 5
_DFT_SPECTRA = {'ez': 1, 'hz': 3}   # complex64 (n_wavelengths, mx, my) spectra of a DFTMonitor (monitors.py)
# FieldProbe users (core.monitors: growable float32 device trace + float64 host times); counted by the FDTD physics
# estimator because a FeatureType estimator does not see the study duration
_POINT_TRACE_FEATURES = ('field_probe', 'resonance_monitor')
_EIGEN_HOST_VECTORS = 6   # solve_resonances: mass, b_diagonal, start vector (+ rng parts), energy weights / window
# coupling types that write the em_fdfd_hz eps_xy_update slot (coupling/definitions_acoustics, definitions_pockels)
# -> material properties without which they inject nothing (None: always data)
_OFF_DIAGONAL_WRITERS = {'acoustics_em_acousto_optic': None,
                         'electrostatics_em_pockels': ('pockels_r61', 'pockels_r62')}
_OFF_DIAGONAL_EXTRA_FILL = 0.5   # SuperLU L + U of the 9-point eps_xy operator over the 5-point heuristic (rough;
# booked at SuperLU size for a MUMPS / PARDISO factor too)


def _bor_entries_per_row(largest_order) -> float:
    """Full-pattern entries per interior row of the tensor BOR operator C^T W C - k0^2 M (diagonal eps): m = 0 keeps u
    (5: itself, 4 neighbours) apart from E_r / E_z (7: 3 own, 4 of the other via a_phi); |m| >= 1 (the m / r curl
    entries) couples all three, every row 9. Wall rows have fewer: a slight upper bound."""
    return 9.0 if largest_order else 19.0 / 3.0


@lru_cache(maxsize=16)
def _bor_factor_entries(nr, nz, coupled) -> int:
    """Factor entries of one triangle of the tensor BOR operator on an (nr, nz) grid (the full unknown set): the
    fem.dissection count on its cliques, one per curl point (body_of_revolution a_phi: 2 E_r + 2 E_z, a_r: 2 u + E_z,
    a_z: 2 u + E_r; C^T W C couples exactly the unknowns one point differences); coupled False (m = 0): the u block
    and the E_r / E_z block apart, added. Cached per grid (seconds above ~1e6 cells). The n log2 n growth law it
    replaced has no per-row part and read 27 % low (em_bor_cpu_gpu ports, 19,200 unknowns: 13.0 MB of 25.6 MB
    permanent were factor entries); the conical, modes and 2D FDFD cuDSS estimators still use that law."""
    import numpy as np
    from ...fem.dissection import element_dissection_pairs
    n_radial, n_cells = (nr + 1) * nz, nr * nz
    radial_edge, radial_row = np.divmod(np.arange(n_radial), nz)          # E_r on (edge k, centre j)
    cell_column, cell_row = np.divmod(np.arange(n_cells), nz)             # u on (centre i, centre j)
    axial_column, axial_edge = np.divmod(np.arange(nr * (nz + 1)), nz + 1)   # E_z on (centre i, edge l)
    points = np.concatenate((np.stack((radial_edge, radial_row + 0.5), axis=1),
                             np.stack((cell_column + 0.5, cell_row + 0.5), axis=1),
                             np.stack((axial_column + 0.5, axial_edge), axis=1))).astype(np.float64)

    def e_r(edge, row):
        return edge * nz + row

    def u(column, row):
        return n_radial + column * nz + row

    def e_z(column, edge):
        return n_radial + n_cells + column * (nz + 1) + edge

    # a point on the grid's rim misses a neighbour: the index is clipped onto the one it has (a repeated member)
    edge_k, edge_l = (index.ravel() for index in np.meshgrid(np.arange(nr + 1), np.arange(nz + 1), indexing='ij'))
    a_phi = np.stack((e_r(edge_k, np.clip(edge_l - 1, 0, nz - 1)), e_r(edge_k, np.clip(edge_l, 0, nz - 1)),
                      e_z(np.clip(edge_k - 1, 0, nr - 1), edge_l), e_z(np.clip(edge_k, 0, nr - 1), edge_l)), axis=1)
    centre_i, edge_l = (index.ravel() for index in np.meshgrid(np.arange(nr), np.arange(nz + 1), indexing='ij'))
    a_r = np.stack((u(centre_i, np.clip(edge_l - 1, 0, nz - 1)), u(centre_i, np.clip(edge_l, 0, nz - 1)),
                    e_z(centre_i, edge_l)), axis=1)
    edge_k, centre_j = (index.ravel() for index in np.meshgrid(np.arange(nr + 1), np.arange(nz), indexing='ij'))
    a_z = np.stack((u(np.clip(edge_k - 1, 0, nr - 1), centre_j), u(np.clip(edge_k, 0, nr - 1), centre_j),
                    e_r(edge_k, centre_j)), axis=1)
    if coupled:
        cliques = np.vstack((a_phi, a_r[:, [0, 1, 2, 2]], a_z[:, [0, 1, 2, 2]]))
        return element_dissection_pairs(cliques, points)
    return (element_dissection_pairs(a_phi, points)
            + element_dissection_pairs(np.vstack((a_r[:, :2], a_z[:, :2])), points))


def _arnoldi_item(host_items, transient_items, unknowns, basis, context, device_matvec, real=False):
    """Append an eigs caller's Arnoldi basis (the 'eigen' job's): a device EIGEN_PHASE item where the gpu backend runs
    the device Krylov-Schur (arpack_shift_invert.arnoldi_basis_bytes; device_matvec: a cuDSS factor), else a host item
    (real: the float64 basis of real ARPACK)."""
    on_device, basis_bytes = arnoldi_basis_bytes(unknowns, basis, solver_backend(context.spec),
                                                 device_matvec=device_matvec, real=real)
    if on_device:
        transient_items.append((EIGEN_PHASE, solver_item('eigen', f'device Krylov-Schur basis ({basis + 1} complex128 '
                                                                  'rows + 2 work vectors)'), basis_bytes))
    else:
        host_items.append((solver_item('eigen', f'Arnoldi basis ({basis} {"float64" if real else "complex128"} '
                                                'vectors)'), basis_bytes))


def real_cross_section_operator(settings_values, context):
    """True when em_modes' cross-section operator has no imaginary part (estimators, Memory / TimeContext; the solve
    tests the assembled operator): no cpml face, no Bloch phase, no sigma_e / sigma_m and no Drude / Lorentz poles."""
    from .cross_section_modes import cpml_cross_section
    if cpml_cross_section(settings_values) or bloch_active_axes(settings_values):
        return False
    if context.material_sets('sigma_e') or context.material_sets('sigma_m'):
        return False
    return not any(poles for _, _, poles in spec_merged_materials(context.spec))   # None: reported by validate


def resonance_search_items(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block=None):
    """(host items, EIGEN_PHASE transient items) of eigenfrequency.solve_resonances: the device Krylov-Schur basis
    (first pass; no widening reserve) or ARPACK's host basis, the host eigenvectors (those three the 'eigen' job's), on
    the gpu the resonance filter's copies (scaled_block: the D v block of a polished search, None = own_cudss)."""
    parts = resonance_search_parts(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block)
    host_items = [parts['eigenvectors']]
    transient_items = []
    if parts['basis_on_device']:
        transient_items.append((EIGEN_PHASE, *parts['basis']))
    else:
        host_items.append(parts['basis'])
    if parts['filter'] is not None:
        transient_items.append((EIGEN_PHASE, *parts['filter']))
    return host_items, transient_items


def resonance_search_parts(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block=None) -> dict:
    """The (label, bytes) items of resonance_search_items by what they are (the solve method names them):
    'eigenvectors' (host), 'basis' (device EIGEN_PHASE when 'basis_on_device', else host) and 'filter' (device
    EIGEN_PHASE; None on the cpu backend)."""
    gpu = backend == 'gpu'
    vector_bytes = COMPLEX128_BYTES * int(unknowns)
    parts = {'eigenvectors': (solver_item('eigen', f'eigenvectors ({n_wanted} x complex128)'), n_wanted * vector_bytes),
             'basis_on_device': gpu and device_arnoldi_fits(unknowns, n_basis, host_matvec=not own_cudss),
             'filter': None}
    if parts['basis_on_device']:
        rows = int(n_basis) + 1   # the first pass only: a widening is checked against the pool room when it happens
        parts['basis'] = (solver_item('eigen', f'device Krylov-Schur basis ({rows} complex128 rows + 2 work vectors; a '
                                               'widened search needs about twice as much)'), (rows + 2) * vector_bytes)
    else:
        parts['basis'] = (solver_item('eigen', f'Arnoldi basis ({n_basis} vectors)'), n_basis * vector_bytes)
    if gpu:   # sparse A, B / W copies; column blocks of at most n_wanted Ritz vectors (+ D v of an own cuDSS factor)
        columns = min(FILTER_BLOCK_COLUMNS, max(int(n_wanted), 1))
        blocks = _FILTER_BLOCKS + (1 if (own_cudss if scaled_block is None else scaled_block) else 0)
        parts['filter'] = (f'resonance filter: device operator copies (sparse complex128) and {blocks} column blocks',
                           int(filter_entries) * COMPLEX128_CSR_ENTRY_BYTES + blocks * columns * vector_bytes)
    return parts


def resonance_search_method(*, unknowns, unknowns_text, row_entries, target_wavelength, n_resonances, n_wanted,
                            n_basis, basis_setting, tolerance_setting, tolerance_floor, factorization, general,
                            spectral_map, search, assembled, assembly_work, factor, applied, kept_vectors, shown=(),
                            operator_term='curl_curl', polished=None, field='electric field') -> SolveMethod:
    """SolveMethod of an eigenfrequency.solve_resonances search with its own factor, mirroring that function's
    branches: unknowns of the operator (unknowns_text: where the field's numbers sit on the mesh, completing 'The
    electric field is ...'; row_entries: stored entries per matrix row), target_wavelength [m], the resonances asked
    for, the eigenpairs wanted and the basis of the first pass, the eigen node's subspace_size / tolerance (0 = auto)
    and the caller's tolerance_floor, the eigen factorization (general: an LU, no symmetric form), spectral_map
    (eigenfrequency.SPECTRAL_MAPS), search = resonance_search_parts, and the labels of the memory items the estimate
    books for the assembly (assembled; assembly_work: its run-time item labels), the factor, one operator application
    (applied), the kept resonance vectors and showing a resonance (shown); operator_term None: no TERMS entry for the
    matrix; polished: the caller's Rayleigh polish (None = an own LDL^T's rule below); field: what the unknowns are."""
    mixed = factorization in MIXED_FACTORIZATIONS and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS
    symmetric = factorization in LDLT_FACTORIZATIONS and not general
    if polished is None:   # solve_resonances: polish (a complex A)
        polished = symmetric and (mixed or float(tolerance_floor) > 0.0)
    cayley = spectral_map == 'squared_cayley'
    quotients = cayley or polished
    tolerance = (max(float(tolerance_setting), MIXED_ARPACK_TOLERANCE if polished else float(tolerance_floor))
                 or 2.220446049250313e-16)
    on_device = factorization in CUDSS_FACTORIZATIONS
    library = factor_label(factorization)
    where = 'on the graphics card' if on_device else 'on the processor'
    kind = 'LDL^T' if symmetric else 'LU'
    krylov_schur = search['basis_on_device'] or device_arnoldi_fits(unknowns, n_basis)
    basis_where = 'on the graphics card' if search['basis_on_device'] else 'on the processor'
    wavelength = f'{float(target_wavelength) * 1e9:.6g} nm'
    # texts: one or two short sentences on what happens to the model, with its numbers; the names are TERMS
    searched = f'A resonance is a field the matrix only rescales. Asked for: the {n_resonances} nearest {wavelength}.'
    if int(n_wanted) > int(n_resonances):
        searched += (f' The solver looks for {n_wanted} candidates, because the absorbing layers add false ones that '
                     'are sorted out afterwards.')
    checked = ('The frequency of each candidate is recomputed accurately from its field. ' if quotients else '')
    checked += (f'Candidates with more than {PML_RESONANCE_FRACTION:.0%} of their energy in the absorbing layers are '
                f'dropped. If fewer than {n_resonances} are left, the search continues with twice as many candidates '
                f'(at most {MAX_WIDENINGS} times).')
    last = 'filter'
    steps = (
        MethodStep('assemble', 'Turn the equations into one matrix',
                   f"Maxwell's equations link each of the {int(unknowns):,} unknowns to its neighbours, which gives "
                   f'one large, mostly empty matrix (about {row_entries} entries per row), filled with the material '
                   f'values at {wavelength}.',
                   terms=() if operator_term is None else (operator_term,), creates=tuple(assembled),
                   work=tuple(assembly_work)),
        MethodStep('transform', f'What is searched: resonances near {wavelength}', searched, role='eigen',
                   terms=('eigenvector', 'shift_invert') + (('squared_cayley',) if cayley else ())),
        MethodStep('factorise', f'Factorise the matrix once ({kind}, {library})',
                   f'The matrix is split into triangular factors {where}, so that every later solve is quick. The '
                   'factors are the largest object of the solve.',
                   role='eigen',
                   terms=('ldlt' if symmetric else 'lu',) + (('nested_dissection',) if on_device else ())
                   + (('mixed_precision',) if mixed else ()),
                   creates=tuple(HeldObject(label, until=last) for label in factor), work=(FACTORISATIONS_ITEM,)),
        MethodStep('iterate', ('Iterate towards the resonances (Krylov-Schur)' if krylov_schur
                               else 'Iterate towards the resonances (Arnoldi, ARPACK)'),
                   'Start from a random field and solve with the factors, again and again '
                   f"({'two solves' if cayley else 'one solve'} per round): each round brings the resonances out more "
                   f'clearly. Up to {n_basis} fields are kept {basis_where} as the basis. It stops when the '
                   f'{n_wanted} candidates are accurate to {tolerance:.3g}.',
                   role='eigen', terms=('krylov_schur' if krylov_schur else 'arnoldi',),
                   creates=tuple(HeldObject(label, until=last) for label in (*applied, search['basis'][0])),
                   work=(APPLICATIONS_ITEM,)),
        MethodStep('filter', 'Check the candidates', checked, role='eigen',
                   terms=(('rayleigh_quotient',) if quotients else ()) + ('pml',),
                   creates=((() if search['filter'] is None else
                             (HeldObject(search['filter'][0], until=last, since='iterate'),))
                            + (HeldObject(search['eigenvectors'][0], until='fields'),)),
                   work=(FILTER_ITEM,)),
        MethodStep('fields', 'Write the fields back to the mesh',
                   'The chosen resonance becomes the electric and magnetic field on the mesh: the result you plot. '
                   'Choosing another resonance repeats only this step.',
                   creates=(HeldObject(kept_vectors),) + tuple(HeldObject(label, until='fields') for label in shown)),
    )
    resolved = []
    if not int(basis_setting):
        resolved.append(('eigen', 'subspace_size', f'{n_basis} vectors for the {n_wanted} eigenpairs asked for'))
    if not float(tolerance_setting):
        resolved.append(('eigen', 'tolerance', f'{tolerance:.3g}'
                         + (', then a Rayleigh quotient per eigenvalue' if polished else '')))
    set_up = (f'The {field} is {unknowns_text}: {int(unknowns):,} unknowns. No matrix is built yet: that is '
              'the first step of the study.')
    return SolveMethod(steps, resolved=tuple(resolved), set_up=set_up)


def _resonance_search(context, n_resonances, unknowns, own_cudss, filter_entries, basis_per_wanted=0,
                      scaled_block=None):
    """resonance_search_items on the run backend of a search for n_resonances (mode_methods.resonance_search_sizes)."""
    n_wanted, n_basis = resonance_search_sizes(context, n_resonances, unknowns, basis_per_wanted)
    return resonance_search_items(solver_backend(context.spec), unknowns, n_wanted, n_basis, own_cudss=own_cudss,
                                  filter_entries=filter_entries, scaled_block=scaled_block)


def cudss_factor_items(label, n_unknowns, entries, dimensions=2, mixed=False, general=False, value_bytes=16, *, role):
    """(external items, external extra) of one cuDSS factor of the solver job `role` (direct_estimates.factor_device_bytes
    on the full pattern; general: an LU, direct_estimates.CUDSS_LU_OVER_LDLT x the symmetric fit)."""
    permanent, extra = factor_device_bytes(n_unknowns, entries, value_bytes, dimensions, mixed, symmetric=not general)
    kind = 'LU' if general else 'LDL^T'
    precision = 'mixed' if mixed else 'double'
    return [(solver_item(role, f'cuDSS factor of {label} ({kind}, {precision})'), permanent)], extra


def cudss_kept_bytes(n_unknowns, entries, mixed=False, symmetric=True, value_bytes=COMPLEX128_BYTES) -> int:
    """Pool bytes one complex cuDSS plan keeps: its CSR copies (direct_estimates.operator_copy_bytes), rhs buffer and
    row scale (solve_buffer_bytes)."""
    return (operator_copy_bytes(n_unknowns, entries, value_bytes, symmetric, mixed)
            + solve_buffer_bytes(n_unknowns, value_bytes, mixed))


def cudss_own_factor_bytes(n_unknowns, entries, mixed=False, symmetric=True) -> int:
    """Pool bytes of an own (not kept) cuDSS factor inside one phase: cudss_kept_bytes + one solve's vectors."""
    return (cudss_kept_bytes(n_unknowns, entries, mixed, symmetric)
            + solve_peak_bytes(n_unknowns, COMPLEX128_BYTES, mixed))


def kept_cudss_items(run_items, transient_items, n_unknowns, entries, mixed, refactorises, *, role):
    """Append a kept (driven) cuDSS factor's pool items, the solver job `role`'s: its copies (run), one solve
    (CUDSS_SOLVE_PHASE) and, when it refactorises on the planned pattern, its index maps (run) and refresh peak
    (REFACTOR_PHASE)."""
    run_items.append((solver_item(role, 'cuDSS operator copies, rhs buffer and row scale'),
                      cudss_kept_bytes(n_unknowns, entries, mixed)))
    transient_items.append((CUDSS_SOLVE_PHASE, solver_item(role, 'cuDSS solve vectors (one solve or probe)'),
                            solve_peak_bytes(n_unknowns, COMPLEX128_BYTES, mixed)))
    if refactorises:
        run_items.append((solver_item(role, 'cuDSS index maps of the refactorisations'),
                          index_map_bytes(n_unknowns, entries)))
        transient_items.append((REFACTOR_PHASE, solver_item(role, 'cuDSS refactorisation on the planned pattern '
                                                                  '(refresh peak)'),
                                refresh_peak_bytes(entries, n_unknowns=n_unknowns, mixed=mixed)))


def eigen_mixed(factorization, unknowns) -> bool:
    """Whether an eigen runtime's own cuDSS factor of `unknowns` rows is mixed (ArpackShiftInvertSolver.factorization_for:
    a cudss_mixed request below MIXED_EIGEN_MIN_UNKNOWNS factors in double)."""
    return factorization == 'cudss_mixed' and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS


def host_factorization(solvers, eigen) -> str:
    """Factorization of a host-matrix FD physics (FDFD on triangles, conical, BOR): the eigen one when eigen-solved,
    else the cuDSS / MUMPS / PARDISO linear back end, else 'superlu'."""
    return (eigen_factorization(solvers) if eigen
            else resolved_back_end(solvers) if linear_solver_cudss(solvers) or host_direct_back_end(solvers)
            else 'superlu')


def host_factor_items(name, superlu_label, superlu_bytes, unknowns, entries, symmetric=True, eigen=False, *,
                      role) -> list:
    """Host items of a factor booked at a SuperLU heuristic: [(superlu_label, superlu_bytes)] unless `name` (the
    resolved back end or eigen factorization) is a host_direct one; then the MUMPS / PARDISO factor = that heuristic x
    host_direct.superlu_bytes_scale (symmetric: an LDL^T of D A / of the complex symmetric pencil; complex64 values when
    mixed, an eigen mixed request below MIXED_EIGEN_MIN_UNKNOWNS factors in double; uncalibrated) + its solver copies
    (host_direct.solver_host_bytes). The 'eigen' prefix of superlu_label is kept. role: the solver job holding the
    factor (solver_item tag), None when no one job does (left untagged)."""
    return _tagged(role, _host_factor_items(name, superlu_label, superlu_bytes, unknowns, entries, symmetric, eigen))


def _tagged(role, items) -> list:
    """items tagged as the solver job `role`'s (core.memory_estimate.solver_items), unchanged for role None."""
    return list(items) if role is None else solver_items(role, items)


def _host_factor_items(name, superlu_label, superlu_bytes, unknowns, entries, symmetric, eigen) -> list:
    if name not in HOST_DIRECT_FACTORIZATIONS:
        return [(superlu_label, int(superlu_bytes))]
    if eigen and host_direct_precision(name) == 'mixed' and int(unknowns) < MIXED_EIGEN_MIN_UNKNOWNS:
        name = name.removesuffix('_mixed')   # ArpackShiftInvertSolver.factorization_for (S5c)
    mixed = host_direct_precision(name) == 'mixed'
    prefix = 'eigen ' if superlu_label.startswith('eigen ') else ''
    library, kind = factor_label(name), 'LDL^T' if symmetric else 'LU'
    return [(f"{prefix}{library} {kind} factor ({'complex64' if mixed else 'complex128'}, SuperLU heuristic scaled, "
             'uncalibrated)', int(superlu_bytes * superlu_bytes_scale(name, symmetric=symmetric, complex_values=True))),
            (f'{prefix}{library} solver copies (equilibrated operator, row scale; mixed: GMRES vectors)',
             int(solver_host_bytes(unknowns, entries, complex_values=True, mixed=mixed, symmetric=symmetric)))]


def later_factorisations(context) -> bool:
    """Whether the study factorises the operator again after its first solve (refactorize on the planned pattern):
    more than one study wavelength, an optimization, a time-dependent study or a reused sweep build."""
    study = context.spec.study
    sweep = getattr(study, 'sweep', None)
    if sweep is not None and getattr(sweep, 'reuse_build', False):
        return True
    if study.type == FREQUENCY_DOMAIN_STUDY:
        return _harmonic_wavelength_count(context) > 1
    return study.type in (OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY)


def _off_diagonal_items(context, n_cells, sparse_row):
    """em_fdfd_hz with eps_xy (a material sets it or a coupling writes eps_xy_update) or a material gyration_z: (run
    items, host items) of the coupled change array (eps_xy) / the assembled gyration, the two face couplings, the 4
    extra operator entries per row and the larger factor."""
    def writes_xy(coupling):
        if not (coupling.enabled and coupling.type in _OFF_DIAGONAL_WRITERS
                and coupling.target == context.physics_spec.name):
            return False
        needed = _OFF_DIAGONAL_WRITERS[coupling.type]
        return needed is None or any(context.material_sets(name) for name in needed)
    off_diagonal = context.material_sets('eps_xy') or any(writes_xy(coupling) for coupling in context.spec.couplings)
    gyrotropic = context.material_sets(GYRATION_Z)   # magneto-optic: the same couplings, eta_xy != eta_yx
    if not (off_diagonal or gyrotropic):
        return [], []
    run_items = [('eps_xy coupled change (float32)', FLOAT32_BYTES * n_cells)] if off_diagonal else []
    if gyrotropic:
        run_items.append(('assembled gyration_z kept on the system (float64)', FLOAT64_BYTES * n_cells))
    run_items += [('eps_xy face couplings (2 sparse complex128, 4 entries per row)',
                  2 * (4 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells),
                 ('eps_xy operator entries (4 per row) and eta transients (3 x complex128)',
                  (4 * COMPLEX128_CSR_ENTRY_BYTES + 3 * COMPLEX128_BYTES) * n_cells),
                 ('assembled eps_xy kept on the system (float64)', FLOAT64_BYTES * n_cells)]
    host_items = [('SuperLU fill of the 9-point eps_xy operator (heuristic)',
                   int(_OFF_DIAGONAL_EXTRA_FILL * host_lu_bytes(n_cells)))]
    return run_items, host_items


def _study_values(context):
    """Resolved settings of the model's study (defaults filled), {} when they do not resolve (validate reports)."""
    study = context.spec.study
    try:
        params = context.registry.study_type(study.type).params
        return resolve_values(params, study.settings if isinstance(study.settings, dict) else {}, context.parameters)
    except (KeyError, ValueError, TypeError):
        return {}


def _harmonic_wavelength_count(context):
    """Study wavelengths of a frequency_domain study (0 in other studies or when they do not resolve)."""
    if context.spec.study.type != FREQUENCY_DOMAIN_STUDY:
        return 0
    try:
        return len(_study_wavelengths(context.spec, context.parameters, context.registry))
    except (KeyError, ValueError, TypeError):
        return 0


def _point_trace_items(context, mesh):
    """(build items, run items, host items) of the FieldProbe traces of the enabled field_probe / resonance_monitor
    features (model.definition_resonance.point_trace_items in EM steps)."""
    return point_trace_items(context, mesh, _POINT_TRACE_FEATURES)


def _cpml_psi_bytes(mesh, settings_values, value_bytes=FLOAT32_BYTES):
    """Two psi slabs (e and h rows, value_bytes per entry: float32, float64 for the double stepper) of npml x the other
    axis per CPML side (boundaries.CPMLSided; a mirror face's padding is its ghost cell, no layer)."""
    sides = mesh.npml_sides
    total = 0
    for side, npml in sides.items():
        if settings_values.get(f'bc_{side}', 'cpml') != 'cpml':
            continue
        other_axis = int(mesh.ny) if side.startswith('x') else int(mesh.nx)
        total += 2 * int(npml) * other_axis * value_bytes
    return total


def _pole_regions(context):
    """[(box cells, n_drude, n_lorentz)] of the material regions with poles."""
    return [(region.box_cells, region.n_drude, region.n_lorentz) for region in context.material_regions
            if region.n_drude or region.n_lorentz]


def fdtd_memory_estimate(polarization):
    """PhysicsType.memory_estimate of em_fdtd_<polarization> (fdtd_ez_2d / fdtd_hz_2d, fdtd_2d_base, boundaries): the
    field-side arrays (fields, coefficients, CPML psi, pole buffers, jz_total, hz pole power totals) in the resolved
    stepper precision (float32 single, float64 double); q_accum, PEC keeps and masks stay float32 / bool."""
    def estimate(settings_values, mesh, context):
        n_cells = int(mesh.n_cells)
        double = resolved_stepper_precision(context.solvers) == 'double'
        real_bytes, real_name = (FLOAT64_BYTES, 'float64') if double else (FLOAT32_BYTES, 'float32')
        regions = _pole_regions(context)
        any_drude = any(n_drude for _, n_drude, _ in regions)
        q_accum = bool(settings_values.get('track_absorption')) or _q_accum_referenced(
            context.spec, context.physics_spec.name, context.registry)
        n_coefficients = 4 if polarization == 'ez' else 8   # da, db + ca, cb (ez) / ca, cb, eps per face set (hz)
        items = [(f'{FDTD_FIELDS_ITEM} (3 x {real_name})', 3 * real_bytes * n_cells),
                 (f'{FDTD_COEFFICIENTS_ITEM} ({n_coefficients} x {real_name})',
                  n_coefficients * real_bytes * n_cells),
                 ('CPML psi slabs', _cpml_psi_bytes(mesh, settings_values, real_bytes))]
        # C5 nonlinear_medium (its own arrays: the feature estimator): hz adds its cells to the pole cell mask and its
        # power to the pole power totals
        nonlinear = any(feature.enabled and feature.type == 'nonlinear_medium'
                        for feature in context.physics_spec.features)
        if q_accum:   # float32 q_accum (+ hz pole power totals while a pole or nonlinear medium exists)
            pole_totals = 2 if polarization == 'hz' and (regions or nonlinear) else 0
            items.append((f'absorption accumulator (float32 + {pole_totals} x {real_name})',
                          (FLOAT32_BYTES + pole_totals * real_bytes) * n_cells))
        pole_bytes = 0
        for box_cells, n_drude, n_lorentz in regions:
            masks = (n_drude + n_lorentz) * BOOL_BYTES * box_cells   # dispersive_regions cropped masks
            if polarization == 'ez':   # drive + j per Drude, drive + p + dp per Lorentz, on the box
                pole_bytes += masks + (2 * n_drude + 3 * n_lorentz) * real_bytes * box_cells
            else:   # two face sets: shared weights, j per Drude, p + dp per Lorentz
                pole_bytes += masks + 2 * (1 + n_drude + 2 * n_lorentz) * real_bytes * box_cells
        if regions:
            pole_bytes += (real_bytes if polarization == 'ez' and any_drude else 0) * n_cells   # jz_total
        if regions or nonlinear:
            pole_bytes += (BOOL_BYTES if polarization == 'hz' else 0) * n_cells                 # pole cell mask
        items.append(('dispersive poles', pole_bytes))
        if bloch_active_axes(settings_values):   # Bloch k != 0: imaginary fields, CPML psi and pole buffers
            imaginary_pole_bytes = sum((1 if polarization == 'ez' else 2) * (n_drude + 2 * n_lorentz) * real_bytes
                                       * box_cells for box_cells, n_drude, n_lorentz in regions)
            if polarization == 'ez' and any_drude:
                imaginary_pole_bytes += real_bytes * n_cells   # imaginary jz_total
            items.append((FDTD_BLOCH_ITEM, 3 * real_bytes * n_cells
                          + _cpml_psi_bytes(mesh, settings_values, real_bytes) + imaginary_pole_bytes))
        trace_items, run_items, host_items = _point_trace_items(context, mesh)
        traces = ([label for label, _ in run_items], [label for label, _ in host_items])   # the solve method's
        transient_items, absorption, harmonic = [], ('', ''), ''
        if q_accum:   # fdtd_2d_base: reset_q_accum keeps last_q_accum (lazy); take_absorbed_power returns a new array
            absorption = ('last absorption window (last_q_accum, float32)',
                          'mean power density of one transfer (float32)')
            run_items.append((absorption[0], FLOAT32_BYTES * n_cells))
            transient_items.append(('absorbed power transfer', absorption[1], FLOAT32_BYTES * n_cells))
        n_wavelengths = _harmonic_wavelength_count(context)
        if n_wavelengths:   # harmonic_fdtd.HarmonicAccumulator (attach_harmonic in the study): a window DFTMonitor
            n_spectra = _DFT_SPECTRA[polarization]
            harmonic = f'harmonic accumulators ({n_spectra} x {n_wavelengths} wavelengths x complex64)'
            run_items.append((harmonic, n_spectra * n_wavelengths * COMPLEX64_BYTES * window_cell_count(mesh)))
        method = fdtd_solve_method(
            context, settings_values, mesh, study_values=_study_values(context), step_item=YEE_2D_STEP_ITEM,
            coefficients_text='computes the update coefficients of every cell from its materials', traces=traces,
            absorption=absorption, harmonic=harmonic, poles=bool(regions),
            bloch=bool(bloch_active_axes(settings_values)))
        # finalize's float32 Courant check (requirement, ratio; hz min(eps)) and two pole weight temporaries (field
        # dtype: the cell weight and its face average)
        return MemoryEstimate.from_items(items + trace_items,
                                         build_extra=(3 * FLOAT32_BYTES + 2 * real_bytes) * n_cells,
                                         host_items=host_items, run_items=run_items, transient_items=transient_items,
                                         methods=(method,))
    return estimate


def fdfd_memory_estimate(polarization):
    """PhysicsType.memory_estimate of em_fdfd_<polarization> (solvers/fdfd_2d, harmonic, operators; the resolved
    sparse_direct back end of context.solvers): the system and solution are run items, its assembly an ASSEMBLY_PHASE
    item; a cuDSS factor (+ the transpose's LU of an adjoint solve with a Bloch phase) is external. Triangles:
    _fdfd_fem_memory_estimate."""
    def estimate(settings_values, mesh, context):
        if mesh.kind == TRIANGLE_MESH:
            return _fdfd_fem_memory_estimate(settings_values, mesh, context)
        n_cells = int(mesh.n_cells)
        sparse_row = INT32_BYTES   # CSR indptr entry per row
        n_system_arrays = 4 if polarization == 'ez' else 7   # complex128 cell / face eps, mu and face weights
        items = [('state re / im / q_abs (3 x float32)', 3 * FLOAT32_BYTES * n_cells),
                 ('dispersive pole masks', sum((n_drude + n_lorentz) * BOOL_BYTES * box_cells
                                               for box_cells, n_drude, n_lorentz in _pole_regions(context)))]
        solution_bytes = 3 * COMPLEX128_BYTES * n_cells
        solution_item = ('solution and face fields (3 x complex128)', solution_bytes)
        system_items = [('Yee operators (4 sparse complex128) and their kept kron entry maps (int32)',
                         4 * (2 * (COMPLEX128_CSR_ENTRY_BYTES + INT32_BYTES) + sparse_row) * n_cells),
                        ('kept Helmholtz term plan (int32; polar grids have none)', _FDFD_PLAN_BYTES * n_cells),
                        ('Helmholtz operator (sparse complex128)',
                         (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells),
                        (f'system arrays ({n_system_arrays} x complex128)',
                         n_system_arrays * COMPLEX128_BYTES * n_cells)]
        run_items = [solution_item, *system_items]
        # the solve method's labels per step (_fdfd_method): factor, one solve, a transposed (adjoint) factor
        factor_labels, solve_labels, adjoint_labels, eigen_parts = [], [], [], None
        # _assemble: the old system is dropped first; a single solve assembles before its solution and factor exist
        assembly_bytes = _FDFD_ASSEMBLY_BYTES * n_cells
        single_solve = not later_factorisations(context)
        later_bytes = solution_bytes   # run items made after a single solve's assembly
        transient_items = []
        external_items, external_extra = [], 0
        host_items = []
        off_diagonal_run, off_diagonal_host = (_off_diagonal_items(context, n_cells, sparse_row)
                                               if polarization == 'hz' else ([], []))
        entries = (9 if off_diagonal_run else 5) * n_cells   # eps_xy: 4 more entries per row
        line_block_items = _line_block_run_items(settings_values, mesh, context, polarization)
        operator_copy = (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells
        back_end = resolved_back_end(context.solvers)
        superlu_host = False   # host items with a SuperLU factor: the eps_xy fill below adds to them
        if eigen_solved(context.spec, context.physics_spec.name):   # no driven solve: the shift-invert factor instead
            host_items, eigen_transient, external_items, external_extra, eigen_parts = _eigen_items(
                context, n_cells, sparse_row, superlu=not line_block_items)
            superlu_host = not line_block_items and eigen_factorization(context.solvers) not in CUDSS_FACTORIZATIONS
            transient_items += eigen_transient
            run_items += line_block_items
        elif back_end in HOST_FACTOR_BACK_ENDS:
            # MUMPS / PARDISO: the LDL^T of D A (an LU with a Bloch phase), recyclable like SuperLU (one kept factor)
            host_items = [*host_factor_items(back_end, 'SuperLU L + U factors (heuristic)', host_lu_bytes(n_cells),
                                             n_cells, entries, symmetric=not bloch_active_axes(settings_values),
                                             role='linear'),
                          ('host operator copy', operator_copy)]
            factor_labels = [label for label, _ in host_items]
            superlu_host = True
        elif back_end in CUDSS_BACK_ENDS:   # kept between solves (_factorization, _cudss_previous)
            mixed = back_end == 'cudss_mixed'
            # no symmetrizer with a Bloch phase: an LU, and an adjoint solve its transpose's LU; with eps_xy D A passes
            # the asymmetry check (an LDL^T, one plan: em_fdfd_adjoint_cpu_gpu xy runs, 2026-11)
            general = bool(bloch_active_axes(settings_values))
            kept = cudss_kept_bytes(n_cells, entries, mixed, symmetric=not general)
            kept_item = (solver_item('linear', 'cuDSS operator copies, rhs buffer and row scale'), kept)
            run_items.append(kept_item)
            later_bytes += kept
            solve_item = (CUDSS_SOLVE_PHASE, solver_item('linear', 'cuDSS solve vectors (one solve or probe)'),
                          solve_peak_bytes(n_cells, COMPLEX128_BYTES, mixed))
            transient_items.append(solve_item)
            solve_labels = [HeldObject(solve_item[1], until='solve')]
            external_items, external_extra = cudss_factor_items('the Helmholtz operator', n_cells, entries,
                                                                mixed=mixed, general=general, role='linear')
            factor_labels = [kept_item[0]] + [label for label, _ in external_items]
            if general and _has_adjoint_objective(context):   # _transposed_solve: a second factor, kept per system
                transposed_kept = cudss_kept_bytes(n_cells, entries, mixed, symmetric=False)
                transposed_item = (solver_item('linear', 'cuDSS operator copies of the transposed (adjoint) LU'),
                                   transposed_kept)
                run_items.append(transposed_item)
                later_bytes += transposed_kept
                transposed, _ = cudss_factor_items('the transposed operator (adjoint)', n_cells, entries, mixed=mixed,
                                                   general=True, role='linear')
                external_items += transposed
                adjoint_labels = [transposed_item[0]] + [label for label, _ in transposed]
            if not single_solve:   # _cudss_previous refactorised in place at the next system
                maps_item = (solver_item('linear', 'cuDSS index maps of the refactorisations'),
                             index_map_bytes(n_cells, entries))
                refresh_item = (REFACTOR_PHASE, solver_item('linear', 'cuDSS refactorisation on the planned pattern '
                                                                      '(refresh peak)'),
                                refresh_peak_bytes(entries, n_unknowns=n_cells, mixed=mixed))
                run_items.append(maps_item)
                transient_items.append(refresh_item)
                factor_labels += [maps_item[0], HeldObject(refresh_item[1], until='factorise')]
            host_items = [(solver_item('linear', 'host operator copies of the cuDSS factorisation (equilibration, '
                                                 'symmetry check)'), 2 * operator_copy)]
            factor_labels += [label for label, _ in host_items]
        else:
            run_items += line_block_items
        run_items += off_diagonal_run
        host_items += off_diagonal_host if superlu_host else []
        # brillouin_scattering scan solves (solve_moved_beam: rhs = zeros + 3 TFSF temporaries; hz drive fields: the 2
        # face arrays of face_fields (their window copies with the lower edge face are the host item); ez: the subpixel
        # deltas and their difference)
        drive_host, drive_transient = brillouin_drive_items(
            context, n_cells, window_cell_count(mesh), 1 if polarization == 'ez' else 2,
            solve_vector_bytes=(solve_peak_bytes(n_cells, COMPLEX128_BYTES, back_end == 'cudss_mixed')
                                if back_end in CUDSS_BACK_ENDS else 0),
            rhs_vectors=4, drive_field_vectors=2)
        host_items += drive_host
        transient_items += drive_transient
        assembly_item = (ASSEMBLY_PHASE, 'Helmholtz assembly (term plan build sort / term buffer)'
                         + (' before the solution and factor exist' if single_solve else ''),
                         phase_before_items(assembly_bytes, later_bytes if single_solve else 0))
        transient_items.append(assembly_item)
        reduced = _reduced_sweep_bytes(context, n_cells)
        reduced_labels = []
        if reduced is not None:   # solvers.reduced_basis: kept columns, and per tried wavelength A V, Q, R, vectors
            basis_item = ('reduced wavelength sweep basis (complex128 columns)', reduced['basis'])
            tries_item = (_REDUCED_PHASE, 'reduced solve temporaries (A V, Q: complex128)', reduced['solve'])
            run_items.append(basis_item)
            transient_items.append(tries_item)
            reduced_labels = [basis_item[0], HeldObject(tries_item[1], until='reduced')]
        methods = ()
        if context.physics_spec.type == f'em_fdfd_{polarization}' and not line_block_items:   # nlfd reuses it: none
            labels = {'system': [label for label, _ in system_items + off_diagonal_run],
                      'assembly': HeldObject(assembly_item[1], until='assemble'), 'solution': solution_item[0],
                      'factor': factor_labels + ([label for label, _ in off_diagonal_host] if superlu_host else []),
                      'off_diagonal': bool(off_diagonal_run),
                      'solve': solve_labels, 'adjoint': adjoint_labels, 'reduced': reduced_labels,
                      'scan': [label for label, _ in drive_host]
                      + [HeldObject(label, until='scan') for _, label, _ in drive_transient]}
            method = _fdfd_method(settings_values, context, polarization, n_cells, entries // n_cells, back_end,
                                  labels, eigen_parts)
            methods = () if method is None else (method,)
        return MemoryEstimate.from_items(items, host_items=host_items, run_items=run_items,
                                         transient_items=transient_items, external_items=external_items,
                                         external_extra=external_extra, methods=methods)
    return estimate


def _fdfd_complex_operator(settings_values, context) -> bool:
    """Whether em_fdfd's Helmholtz operator has an imaginary part (a cpml face, a Bloch phase, sigma_e / sigma_m or a
    dispersion pole): the eigen solve then Rayleigh-polishes a symmetrizable one (fdfd_2d.solve_eigenfrequencies)."""
    if any(value == 'cpml' for name, value in settings_values.items() if name.startswith('bc_')):
        return True
    if bloch_active_axes(settings_values) or context.material_sets('sigma_e') or context.material_sets('sigma_m'):
        return True
    return any(poles for _, _, poles in spec_merged_materials(context.spec))


def _fdfd_method(settings_values, context, polarization, n_cells, row_entries, back_end, labels, eigen_parts):
    """SolveMethod of a tensor em_fdfd_<polarization> solve over the estimate's labels (fdfd_memory_estimate): the
    eigen search (eigen_parts of _eigen_items: resonance_search_method as solve_eigenfrequencies calls
    solve_resonances) or the driven solve on the 'linear' sparse direct factor; None for another linear solver."""
    field = 'electric field E_z' if polarization == 'ez' else 'magnetic field H_z'
    # no D makes D A symmetric with a Bloch phase or gyration_z (FDFDPhysics._symmetrizer): a general LU
    general = bool(bloch_active_axes(settings_values)) or bool(context.material_sets(GYRATION_Z))
    assembled = labels['system'] + [labels['assembly']]
    if eigen_parts is not None:
        factorization = eigen_parts['factorization']
        symmetric = factorization in LDLT_FACTORIZATIONS and not general
        mixed = eigen_mixed(factorization, n_cells)
        # E2: an off-diagonal-free (no eps_xy), non-general D A gets the Rayleigh polish on any factor when A is complex
        rayleigh = not general and not labels['off_diagonal'] and _fdfd_complex_operator(settings_values, context)
        eigen = (context.solvers or {}).get('eigen')
        return resonance_search_method(
            unknowns=n_cells, unknowns_text='one number per cell', row_entries=5,
            target_wavelength=settings_values['wavelength'], n_resonances=eigen_parts['n_resonances'],
            n_wanted=eigen_parts['n_wanted'], n_basis=eigen_parts['n_basis'],
            basis_setting=eigen_subspace_size(context.solvers),
            tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
            tolerance_floor=0.0, factorization=factorization, general=general, spectral_map='shift_invert',
            search=eigen_parts['search'], assembled=assembled, assembly_work=(HELMHOLTZ_ASSEMBLY_ITEM,),
            factor=eigen_parts['factor'] + labels['factor'], applied=eigen_parts['applied'],
            kept_vectors=eigen_parts['kept'],
            shown=(labels['solution'],), operator_term=None, polished=(symmetric and mixed) or rayleigh, field=field)
    if back_end not in HOST_FACTOR_BACK_ENDS + CUDSS_BACK_ENDS:
        return None
    wavelengths = study_wavelengths(settings_values, context)
    adjoint = labels['adjoint'] if _has_adjoint_objective(context) else None
    return driven_direct_method(
        field=field, unknowns=n_cells, unknowns_text='one number per cell', row_entries=row_entries,
        wavelengths=wavelengths, factorised=factorised_when(context, len(wavelengths), bool(labels['reduced'])),
        role='linear', back_end=back_end, symmetric=not general, assembled=assembled, factor=labels['factor'],
        solve=labels['solve'], solution=(labels['solution'],), assembly_work=(HELMHOLTZ_ASSEMBLY_ITEM,),
        reduced=labels['reduced'], reduced_basis=int(_study_values(context).get('rom_max_basis') or 20),
        adjoint=adjoint, adjoint_factored=bool(labels['adjoint']), scan=labels['scan'])


def _reduced_sweep_bytes(context, n_cells):
    """solvers.reduced_basis.reduced_basis_bytes of a frequency_domain study with sweep_method 'reduced' (None
    otherwise or when the study values do not resolve)."""
    if context.spec.study.type != FREQUENCY_DOMAIN_STUDY:
        return None
    values = _study_values(context)
    if values.get('sweep_method') != 'reduced':
        return None
    from ...solvers.reduced_basis import reduced_basis_bytes
    return reduced_basis_bytes(n_cells, int(values.get('rom_max_basis') or 20))


def _has_adjoint_objective(context) -> bool:
    """Whether the physics has an enabled adjoint_objective feature (an eps_sensitivity solve follows the driven one)."""
    return any(feature.enabled and feature.type == 'adjoint_objective' for feature in context.physics_spec.features)


def _fdfd_fem_memory_estimate(settings_values, mesh, context):
    """em_fdfd_* on a triangles mesh (solvers/fdfd_2d_fem, fem_fdfd): 3 float32 per-element state fields; the host
    SuperLU factor (or a cuDSS one: external, pool copies kept / eigen phase), host blocks, vectors, eigen Arnoldi work."""
    from .fem_fdfd import FEM_FDFD_ENTRIES_PER_ROW, fem_fdfd_lu_bytes, scalar_unknowns
    from .fem_modes import DISCRETIZATION_ORDERS
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    n_elements = int(mesh.n_elements)
    unknowns = scalar_unknowns(int(mesh.n_nodes), int(mesh.n_edges), order)
    entries = FEM_FDFD_ENTRIES_PER_ROW[order] * unknowns
    eigen = eigen_solved(context.spec, context.physics_spec.name)
    factorization = host_factorization(context.solvers, eigen)
    on_device = factorization in CUDSS_FACTORIZATIONS
    vector_bytes = COMPLEX128_BYTES * unknowns
    # MUMPS / PARDISO: the LDL^T of the complex symmetric pencil (driven: kept and refactorised in place, one factor)
    role = 'eigen' if eigen else 'linear'
    factor_items = [] if on_device else host_factor_items(
        factorization, 'SuperLU L + U factors (scalar FEM fill, heuristic)', fem_fdfd_lu_bytes(unknowns, order),
        unknowns, entries, symmetric=True, eigen=eigen, role=role)
    blocks_item = ('assembled K, M, energy matrix and operator (sparse, rough)',
                   4 * entries * COMPLEX128_CSR_ENTRY_BYTES)
    shown_items = [('solution, rhs and dof vectors (complex128)', 4 * vector_bytes),
                   ('nodal display fields (3 complex128 + float64 parts)', 8 * FLOAT64_BYTES * unknowns)]
    host_items = factor_items + [blocks_item, *shown_items]
    transient_items, eigen_items = [], {}
    if eigen:   # eigenfrequency.solve_resonances
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        search_host, transient_items = _resonance_search(context, n_resonances, unknowns, on_device,
                                                         3 * entries)   # A, B, W
        eigen_items = {'n_resonances': n_resonances,
                       'vectors': (f'resonance vectors ({n_resonances} x complex128)', n_resonances * vector_bytes),
                       'shifted': ('shifted operator copy (sparse complex128)', entries * COMPLEX128_CSR_ENTRY_BYTES)}
        host_items += [*search_host, eigen_items['vectors'], eigen_items['shifted']]
    run_items, external_items, external_extra = [], [], 0
    own_items = []
    if on_device:   # cuDSS LDL^T: the lower-triangle CSR copies, solve vectors; the factor outside the pool
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        if eigen:   # solve_resonances' own factor lives for the eigen solve
            own_items = [(EIGEN_PHASE, solver_item('eigen', 'cuDSS operator copies and solve vectors'),
                          cudss_own_factor_bytes(unknowns, entries, mixed))]
            transient_items += own_items
        else:       # the driven factor is kept and refactorised in place (fdfd_2d_fem previous=)
            kept_cudss_items(run_items, transient_items, unknowns, entries, mixed, later_factorisations(context),
                             role='linear')
        external_items, external_extra = cudss_factor_items('the FEM operator', unknowns, entries, mixed=mixed,
                                                            role=role)
    methods = ()
    if context.physics_spec.type in ('em_fdfd_ez', 'em_fdfd_hz'):   # nlfd channels reuse this estimate: none
        # the factor (host, or cuDSS: its pool copies and the factor outside the pool) as the estimate books it
        factor = ([label for label, _ in factor_items + run_items + external_items]
                  + [label for _, label, _ in own_items])
        methods = (_fdfd_fem_method(settings_values, context, order, unknowns, factorization, blocks_item[0],
                                    [label for label, _ in shown_items], factor, transient_items, eigen_items),)
    return MemoryEstimate.from_items((('state re / im / q_abs (3 x float32 per element)',
                                       3 * FLOAT32_BYTES * n_elements),), host_items=host_items, run_items=run_items,
                                     transient_items=transient_items, external_items=external_items,
                                     external_extra=external_extra, methods=methods)


def _fdfd_fem_method(settings_values, context, order, unknowns, factorization, assembled, shown, factor,
                     transient_items, eigen_items):
    """SolveMethod of em_fdfd_* on triangles over _fdfd_fem_memory_estimate's labels: the driven solve on the 'linear'
    factor (kept, refactorised in place) or, with eigen_items, the eigen search (fem_fdfd.solve_fem_resonances:
    solve_resonances of the complex symmetric pencil, its own LDL^T)."""
    from .fem_fdfd import FEM_FDFD_ENTRIES_PER_ROW
    field = 'electric field E_z' if context.physics_spec.type == 'em_fdfd_ez' else 'magnetic field H_z'
    where = 'one number per mesh node' + (' and per edge' if order == 2 else '')
    row_entries = FEM_FDFD_ENTRIES_PER_ROW[order]
    if not eigen_items:
        wavelengths = study_wavelengths(settings_values, context)
        return driven_direct_method(
            field=field, unknowns=unknowns, unknowns_text=where, row_entries=row_entries, wavelengths=wavelengths,
            factorised=factorised_when(context, len(wavelengths)), role='linear', back_end=factorization,
            symmetric=True, assembled=(assembled,),
            factor=factor + [HeldObject(label, until='factorise') for phase, label, _ in transient_items
                             if phase == REFACTOR_PHASE],
            solve=[HeldObject(label, until='solve') for phase, label, _ in transient_items
                   if phase == CUDSS_SOLVE_PHASE],
            solution=tuple(shown), assembly_work=(FEM_HELMHOLTZ_ASSEMBLY_ITEM,),
            assembly_lead="Maxwell's equations on the triangles link",
            solve_text=f'The sources give the right-hand side: one solve gives the {field} at every node.')
    n_resonances = eigen_items['n_resonances']
    n_wanted, n_basis = resonance_search_sizes(context, n_resonances, unknowns)
    search = resonance_search_parts(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                                    factorization in CUDSS_FACTORIZATIONS, 3 * row_entries * unknowns)
    eigen = (context.solvers or {}).get('eigen')
    return resonance_search_method(
        unknowns=unknowns, unknowns_text=where, row_entries=row_entries,
        target_wavelength=settings_values['wavelength'], n_resonances=n_resonances, n_wanted=n_wanted,
        n_basis=n_basis, basis_setting=eigen_subspace_size(context.solvers),
        tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)), tolerance_floor=0.0,
        factorization=factorization, general=False, spectral_map='shift_invert', search=search,
        assembled=(assembled,), assembly_work=(FEM_HELMHOLTZ_ASSEMBLY_ITEM,),
        factor=[eigen_items['shifted'][0]] + factor, applied=(), kept_vectors=eigen_items['vectors'][0],
        shown=tuple(shown), operator_term=None, field=field)


def _line_block_run_items(settings_values, mesh, context, polarization):
    """Run items of a line_block 'linear' solver (fdfd_line_block): the bound operator and one kept factor; [] for any
    other solver. A rejected or adjoint solve's host SuperLU is not counted, nor a frequency_domain wavelength batch
    (it takes only what line_block.MEMORY_FRACTION of the free memory holds at run time)."""
    resolved = (context.solvers or {}).get('linear')
    if resolved is None or resolved.solver_type.name != 'line_block':
        return []
    from .fdfd_line_block import fdfd_line_block_bytes
    precision = resolved.values.get('precision', 'mixed')
    operator, factor = fdfd_line_block_bytes(mesh.nx, mesh.ny, settings_values['bc_x_lo'] == 'periodic',
                                             settings_values['bc_y_lo'] == 'periodic', precision,
                                             entries_per_row=9 if polarization == 'hz' else 5)
    return solver_items('linear', [(f'line-block operator ({precision})', operator),
                                   (f'line-block factor ({precision})', factor)])


def _eigen_items(context, n_cells, sparse_row, superlu=True):
    """(host items, EIGEN_PHASE items, external items, external extra, parts) of eigenfrequency.solve_resonances: its
    own factor (superlu: no line_block solver; SuperLU on the host, a cudss eigen factorization outside the pool with
    its pool copies), the operator copy, the Arnoldi work (resonance_search_items), the resonance fields and vectors;
    parts: what resonance_search_method takes (sizes, factorization, resonance_search_parts and the item labels)."""
    values = _study_values(context)
    n_resonances = int(values.get('n_resonances', values.get('n_optical_resonances')) or 1)
    vector_bytes = COMPLEX128_BYTES * n_cells
    factorization = eigen_factorization(context.solvers)
    own_cudss = superlu and factorization in CUDSS_FACTORIZATIONS   # a symmetrized LDL^T of D A, freed after the solve
    # MUMPS / PARDISO: the symmetrized LDL^T of D A on the host (an LU with a Bloch phase or eps_xy: booked as LDL^T)
    factor = (host_factor_items(factorization, 'eigen SuperLU L + U factors (heuristic)', host_lu_bytes(n_cells),
                                n_cells, 5 * n_cells, symmetric=True, eigen=True, role='eigen')
              if superlu and not own_cudss else [])
    # any factor may be Rayleigh-polished (E2: a complex A with a measured symmetrizer): the D v block booked always
    search_host, transient_items = _resonance_search(context, n_resonances, n_cells, own_cudss, 5 * n_cells,
                                                     scaled_block=True)
    n_wanted, n_basis = resonance_search_sizes(context, n_resonances, n_cells)
    external_items, external_extra = [], 0
    own_items = []
    if own_cudss:
        mixed = eigen_mixed(factorization, n_cells)
        own_items = [(EIGEN_PHASE, solver_item('eigen', 'eigen cuDSS operator copies and solve vectors'),
                      cudss_own_factor_bytes(n_cells, 5 * n_cells, mixed))]
        transient_items += own_items
        external_items, external_extra = cudss_factor_items('the shifted operator (eigen)', n_cells, 5 * n_cells,
                                                            mixed=mixed, role='eigen')
    operator_item = ('eigen host operator copy', (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells)
    vectors_item = (f'resonance fields ({n_resonances} x complex128)', n_resonances * vector_bytes)
    work_item = ('eigen solve vectors', _EIGEN_HOST_VECTORS * vector_bytes)
    host_items = factor + [operator_item, *search_host, vectors_item, work_item]
    # the shifted operator copy and the factor live through the search; mass, start vector and weights per round
    parts = {'factorization': factorization, 'n_resonances': n_resonances, 'n_wanted': n_wanted, 'n_basis': n_basis,
             'search': resonance_search_parts(solver_backend(context.spec), n_cells, n_wanted, n_basis, own_cudss,
                                              5 * n_cells, scaled_block=True),
             'factor': [operator_item[0]] + [label for label, _ in factor] + [label for _, label, _ in own_items]
             + [label for label, _ in external_items],
             'applied': [work_item[0]], 'kept': vectors_item[0]}
    return host_items, transient_items, external_items, external_extra, parts


def modes_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_modes (solvers/modes_2d, cross_section_modes): 9 float32 mode fields; host
    SuperLU, operators, Arnoldi basis, modes; a line_block batch or a per-solve cuDSS LU (external) instead of SuperLU."""
    if mesh.kind == TRIANGLE_MESH:
        return _modes_fem_memory_estimate(settings_values, mesh, context)
    n_cells = int(mesh.n_cells)
    unknowns = 2 * n_cells   # mirrors halve it: an upper figure
    n_modes = int(settings_values.get('n_modes', 4))
    from .cross_section_modes import cpml_cross_section, mode_default_basis, mode_eigen_count
    n_eigen = max(mode_eigen_count(n_modes, unknowns), 1)   # wide, an upper figure: lossless solves ask n_modes + 4
    arnoldi_vectors = arnoldi_basis_size(n_eigen, unknowns, eigen_subspace_size(context.solvers),
                                         mode_default_basis(n_eigen, cpml_cross_section(settings_values)))
    factorization = eigen_factorization(context.solvers)
    on_device = factorization in CUDSS_FACTORIZATIONS
    operator_bytes = 2 * 9 * COMPLEX128_CSR_ENTRY_BYTES * unknowns
    operators_item = ('operators A, B (sparse complex128)', operator_bytes)
    modes_item = (f'mode fields ({n_modes} modes x 6 components)', 6 * n_modes * COMPLEX128_BYTES * n_cells)
    host_items = [operators_item, modes_item]
    run_items, external_items, external_extra = [], [], 0
    # ModePhysics._cross_section_materials: device eps / mu cells per solve before to_host (BOR books the same); the
    # mode solve after them (Krylov basis, an own cuDSS factor) never overlaps
    transient_items = [(SOLVE_PHASE, 'material temporaries per solve (one eps component at a time, mu: 3 x '
                                     'complex128)', 3 * COMPLEX128_BYTES * n_cells)]
    shifted = (context.solvers or {}).get('shifted')
    line_block = shifted is not None and shifted.solver_type.name == 'line_block'
    # E1: an own factor of a real operator is float64 and host ARPACK runs real (float64 basis)
    real = not line_block and real_cross_section_operator(settings_values, context)
    n_transient = len(transient_items)
    _arnoldi_item(host_items, transient_items, unknowns, arnoldi_vectors, context, on_device, real=real)
    basis_on_device = len(transient_items) > n_transient
    basis_label = transient_items[-1][1] if basis_on_device else host_items[-1][0]
    factor_labels = []
    if on_device:   # cross_section_modes.solve_prepared_modes: an own LU per solve (no plan reuse), dropped after it
        mixed = eigen_mixed(factorization, unknowns)
        transient_items.append((EIGEN_PHASE, solver_item('eigen', 'cuDSS operator copy and solve vectors'),
                                cudss_own_factor_bytes(unknowns, 9 * unknowns, mixed, symmetric=False)))
        external_items, external_extra = cudss_factor_items('the shifted mode operator', unknowns, 9 * unknowns,
                                                            mixed=mixed, general=True, role='eigen')
        factor_labels += [transient_items[-1][1]] + [label for label, _ in external_items]
    if line_block:   # ModePhysics line-block batches
        from .cross_section_modes import line_block_bytes
        from .fdfd_line_block import MAX_BATCH_WAVELENGTHS
        per_solve = 3 if settings_values.get('group_index') else 1
        n_operators = min(MAX_BATCH_WAVELENGTHS, per_solve * max(_harmonic_wavelength_count(context), 1))
        precision = shifted.values.get('precision', 'mixed')
        run_items.append((solver_item('shifted', f'line-block batch ({n_operators} shift-invert operators, '
                                                 f'{precision}; sized to the free memory at run time)'),
                          line_block_bytes(mesh.nx, mesh.ny, settings_values['bc_x_lo'] == 'periodic',
                                           settings_values['bc_y_lo'] == 'periodic', precision, n_operators)))
        host_items.append((solver_item('shifted', f'kept problems of the batch ({n_operators} x operators A - shift '
                                                  'B, A)'), (n_operators - 1) * operator_bytes))
        factor_labels += [run_items[-1][0], host_items[-1][0]]
    elif not on_device:   # MUMPS / PARDISO: an LU (the Yee cross-section operator is not complex symmetric)
        from ...core.memory_estimate import host_real_lu_bytes
        real_superlu = real and factorization not in HOST_DIRECT_FACTORIZATIONS   # host direct: kept complex (scaled)
        factor_items = host_factor_items(factorization, 'SuperLU L + U factors (float64, heuristic)' if real_superlu
                                         else 'SuperLU L + U factors (heuristic)',
                                         host_real_lu_bytes(unknowns) if real_superlu else host_lu_bytes(unknowns),
                                         unknowns, 9 * unknowns, symmetric=False, eigen=True, role='eigen')
        host_items[:0] = factor_items
        factor_labels += [label for label, _ in factor_items]
    from .cross_section_modes import GROUP_RELATIVE_STEP, MODE_ARPACK_TOLERANCE_FLOOR
    eigen = (context.solvers or {}).get('eigen')
    detached = any(feature.enabled and feature.type in ('shg_overlap', 'bend_overlap')
                   for feature in context.physics_spec.features)
    method = cross_section_mode_method(
        unknowns=unknowns, unknowns_text='two numbers per cell (the magnetic field across the guide, H_x and H_y)',
        row_entries=9, wavelengths=study_wavelengths(settings_values, context), n_modes=n_modes,
        mode_index=settings_values.get('mode_index', 1), n_wanted=n_eigen, n_basis=arnoldi_vectors,
        basis_setting=eigen_subspace_size(context.solvers),
        tolerance=max(0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
                      MODE_ARPACK_TOLERANCE_FLOOR),
        n_eff_guess=settings_values.get('n_eff_guess'), factorization=factorization, symmetric=False,
        krylov_schur=basis_on_device, basis_on_device=basis_on_device,
        assembled=[HeldObject(transient_items[0][1], until='assemble'), operators_item[0]],
        assembly_work=(MODE_ASSEMBLY_ITEM,), factor=factor_labels, basis=basis_label, candidates=[modes_item[0]],
        group_index=bool(settings_values.get('group_index')), group_step=GROUP_RELATIVE_STEP,
        real=real and not on_device and factorization not in HOST_DIRECT_FACTORIZATIONS,   # the float64 SuperLU
        line_block=(precision, n_operators) if line_block else None, detached=detached)
    return MemoryEstimate.from_items((('mode fields (9 x float32)', 9 * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,))


def _modes_fem_memory_estimate(settings_values, mesh, context):
    """em_modes on a triangles mesh (solvers/modes_fem, fem_modes): 2 float32 per-element state fields; host SuperLU
    (or a per-solve cuDSS LDL^T: external), blocks, Arnoldi basis, sample bases, mode candidates, display fields."""
    from .fem_modes import (DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, SAMPLE_POINTS, cudss_operator_bytes,
                            estimated_unknowns, fem_lu_bytes, operator_bytes, sample_basis_bytes)
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    n_elements = int(mesh.n_elements)
    unknowns = estimated_unknowns(n_elements, int(mesh.n_edges), int(mesh.n_nodes), order)
    n_modes = int(settings_values.get('n_modes', 4))
    from .cross_section_modes import GROUP_RELATIVE_STEP, mode_eigen_count
    n_eigen = max(mode_eigen_count(n_modes, unknowns), 1)   # fem_modes.solve_fem_modes asks the wide 2 n + 10 too
    arnoldi_vectors = arnoldi_basis_size(n_eigen, unknowns, eigen_subspace_size(context.solvers))
    # candidates of one solve are built as modes before the PML / rank selection: coefficients + 4 sample fields
    mode_bytes = COMPLEX128_BYTES * (unknowns + 4 * SAMPLE_POINTS * n_elements)
    factorization = eigen_factorization(context.solvers)
    on_device = factorization in CUDSS_FACTORIZATIONS
    factor_items = [] if on_device else host_factor_items(   # MUMPS / PARDISO: LDL^T of the complex symmetric pencil
        factorization, 'SuperLU L + U factors (FEM fill, heuristic)', fem_lu_bytes(unknowns), unknowns,
        FEM_ENTRIES_PER_ROW[order] * unknowns, symmetric=True, eigen=True, role='eigen')
    mixed = eigen_mixed(factorization, unknowns)
    # fem_modes.solve_fem_modes: an own LDL^T per solve (no plan reuse), dropped after it
    transient_items = ([(EIGEN_PHASE, solver_item('eigen', 'cuDSS operator copies and solve vectors'),
                         cudss_operator_bytes(unknowns, order, mixed))] if on_device else [])
    external_items, external_extra = (cudss_factor_items('the shifted mode operator', unknowns,
                                                         FEM_ENTRIES_PER_ROW[order] * unknowns, mixed=mixed,
                                                         role='eigen')
                                      if on_device else ([], 0))
    blocks_item = ('assembled blocks and shifted operator (sparse complex128)', operator_bytes(unknowns, order))
    bases_item = ('quadrature-point bases', sample_basis_bytes(n_elements, order))   # the layout's, kept
    candidates_item = (f'mode candidates ({n_eigen})', n_eigen * mode_bytes)
    display_item = ('nodal display fields (10 x float64)',
                    10 * FLOAT64_BYTES * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)))
    host_items = factor_items + [blocks_item, bases_item, candidates_item, display_item]
    n_transient = len(transient_items)
    _arnoldi_item(host_items, transient_items, unknowns, arnoldi_vectors, context, on_device)
    basis_on_device = len(transient_items) > n_transient
    eigen = (context.solvers or {}).get('eigen')
    polish = eigen_back_end(factorization, unknowns) in MIXED_FACTORIZATIONS   # fem_modes.solve_fem_modes
    method = cross_section_mode_method(
        unknowns=unknowns, row_entries=FEM_ENTRIES_PER_ROW[order],
        unknowns_text='numbers on the edges and nodes of the triangles (E across and along the guide)',
        wavelengths=study_wavelengths(settings_values, context), n_modes=n_modes,
        mode_index=settings_values.get('mode_index', 1), n_wanted=n_eigen, n_basis=arnoldi_vectors,
        basis_setting=eigen_subspace_size(context.solvers),
        tolerance=max(0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
                      MIXED_ARPACK_TOLERANCE if polish else 0.0),
        n_eff_guess=settings_values.get('n_eff_guess'), factorization=factorization, symmetric=True,
        krylov_schur=basis_on_device, basis_on_device=basis_on_device,
        assembled=[blocks_item[0], HeldObject(bases_item[0])], assembly_work=(FEM_MODE_ASSEMBLY_ITEM,),
        factor=[label for label, _ in factor_items] + [label for _, label, _ in transient_items[:n_transient]]
        + [label for label, _ in external_items],
        basis=transient_items[-1][1] if basis_on_device else host_items[-1][0], candidates=[candidates_item[0]],
        shown=[display_item[0]], group_index=bool(settings_values.get('group_index')),
        group_step=GROUP_RELATIVE_STEP, triangles=True)
    return MemoryEstimate.from_items((('mode state fields (2 x float32 per element)', 2 * FLOAT32_BYTES * n_elements),),
                                     host_items=host_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,))


# ---- features ----
def dft_monitor_memory_estimate(polarization):
    """FeatureType.memory_estimate of an FDTD dft_monitor: complex64 (n_wavelengths, box / downsample^2) spectra
    (monitors.DFTMonitor; the stride division assumes a box at least downsample cells wide on each axis)."""
    n_spectra = _DFT_SPECTRA[polarization]

    def estimate(values, n_selected_cells, mesh):
        n_wavelengths = int(values['n_wavelengths'])
        recorded_cells = -(-int(n_selected_cells) // int(values['downsample']) ** 2)
        return MemoryEstimate.from_items(((f'DFT spectra ({n_spectra} x {n_wavelengths} wavelengths x complex64)',
                                           n_spectra * n_wavelengths * COMPLEX64_BYTES * recorded_cells),))
    return estimate


def line_spectra_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDTD flux / mode monitor: E and H complex128 line spectra (monitors._LineSpectra)."""
    n_wavelengths = int(values['n_wavelengths'])
    return MemoryEstimate.from_items(((f'line spectra (2 x {n_wavelengths} wavelengths x complex128)',
                                       2 * n_wavelengths * COMPLEX128_BYTES * int(n_selected_cells)),))


def far_field_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDTD far_field: E and H complex128 spectra on the box outline
    (monitors.NearToFarField); the outline is taken as that of a square box of n_selected_cells."""
    n_wavelengths = int(values['n_wavelengths'])
    side = math.sqrt(max(int(n_selected_cells), 1))
    outline_samples = int(4 * (side + 1))
    return MemoryEstimate.from_items(((f'outline spectra (2 x {n_wavelengths} wavelengths x complex128, approximate)',
                                       2 * n_wavelengths * COMPLEX128_BYTES * outline_samples),))


def adjoint_objective_memory_estimate(polarization):
    """FeatureType.memory_estimate of an FDFD adjoint_objective (adjoint.eps_sensitivity): ADJOINT_PHASE items of the
    one transposed solve all objectives share (its own phase per feature, so the largest counts once)."""
    n_gradients, n_densities, n_temporaries = (1, 1, 6) if polarization == 'ez' else (2, 2, 18)
    n_mean_maps = 0 if polarization == 'ez' else 4   # adjoint._eta_cotangent: 2 entries per row each

    def estimate(values, n_selected_cells, mesh):
        n_cells = int(mesh.n_cells)
        # the EpsSensitivity (gradients + densities) stays cached until the next solve; small beside the temporaries
        items = [(ADJOINT_PHASE, f'adjoint sensitivity cache ({n_gradients} x float64 + {n_densities} x float32)',
                  (n_gradients * FLOAT64_BYTES + n_densities * FLOAT32_BYTES) * n_cells),
                 (ADJOINT_PHASE, f'adjoint solve temporaries ({n_temporaries} x complex128)',
                  n_temporaries * COMPLEX128_BYTES * n_cells)]
        if n_mean_maps:
            items.append((ADJOINT_PHASE, f'eps_xy chain-rule mean maps ({n_mean_maps} sparse complex128)',
                          n_mean_maps * (2 * COMPLEX128_CSR_ENTRY_BYTES + INT32_BYTES) * n_cells))
        return MemoryEstimate.from_items(transient_items=tuple(items))
    return estimate


def design_region_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDFD design_region (design_density.DesignRegion): the cropped bool mask kept
    (bounding-box cells); the fresh full-grid domain_mask and the float32 box eps values as the extra."""
    box_cells = int(n_selected_cells)
    return MemoryEstimate.from_items((('design region mask (bool, box)', BOOL_BYTES * box_cells),),
                                     build_extra=BOOL_BYTES * int(mesh.n_cells) + FLOAT32_BYTES * box_cells)


def focused_beam_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDFD focused_beam (fdfd_sources.FocusedBeamPhasor; n_selected_cells = the
    line's cells): its two incident rows (complex128) kept on the run backend, the host wave table of each right-hand
    side (focused_beam.wave_count: an upper bound, the NA and medium cuts unknown here) and the right-hand side's
    full-grid temporaries (fdfd_sources.one_sided_tfsf_rhs: incident vector and two operator products, complex128)."""
    n_along = max(int(n_selected_cells), 1)
    spacing = float(max(max(mesh.dx_cells), max(mesh.dy_cells)))   # the widest cell: the most waves
    n_waves = min(wave_count(n_along, spacing, float(values.get('waist') or spacing)), 4 * n_along + 1)
    return MemoryEstimate.from_items(
        host_items=(('focused beam wave table (along-line phases x waves, complex128, per right-hand side)',
                     COMPLEX128_BYTES * (n_along + 8) * n_waves),),
        run_items=(('focused beam incident rows (2 x complex128)', 2 * COMPLEX128_BYTES * n_along),),
        transient_items=((FOCUSED_BEAM_RHS_PHASE, 'incident vector and two operator products (3 x complex128)',
                          3 * COMPLEX128_BYTES * int(mesh.n_cells)),))


def bor_focused_beam_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an em_fdfd_bor focused_beam (bor_focused_beam.BORFocusedBeam; n_selected_cells =
    the line's r cells), all on the host (the BOR solves there): the kept unit slices (2 slices x (3 n + 1) keys of
    complex128 values, the int64 codes / indices) and their int64 active positions in the system, one Debye quadrature
    block (bor_focused_beam.CHUNK_VALUES point x angle values at QUADRATURE_BYTES_PER_VALUE: an upper bound, smaller
    lines use fewer) and the int64 inverse map (full E vector) a key-position lookup builds once per system; the
    right-hand side vectors themselves are the physics' items."""
    n_line = max(int(n_selected_cells), 1)
    keys = 3 * n_line + 1
    full_vector = 3 * int(mesh.n_cells) + int(mesh.nx) + int(mesh.ny)   # (nr + 1) nz + nr nz + nr (nz + 1)
    return MemoryEstimate.from_items(host_items=(
        ('focused beam unit slices (2 x complex128 values per key, int64 codes, indices and 2 positions)',
         2 * keys * (COMPLEX128_BYTES + 2 * _INT64_BYTES)),
        ('focused beam Debye quadrature block (point x angle values, upper bound)',
         _DEBYE_CHUNK_VALUES * QUADRATURE_BYTES_PER_VALUE),
        ('focused beam key-position lookup (int64 inverse map of the full E vector)', _INT64_BYTES * full_vector)))


def brillouin_drive_items(context, n_unknowns, window_cells, field_components, solve_vector_bytes=0, rhs_vectors=1,
                          drive_field_vectors=0, on_host=False):
    """(host items, transient items) of what brillouin_scattering features (definition_common.brillouin_reads /
    brillouin_scan_solves) ask of this optical physics: the host DriveFields of one position (field_components window
    phasors and permittivities, complex128, + the PEC mask); with scan solves one position at a time (phase
    BRILLOUIN_SCAN_PHASE; on_host: a host item, for the host-solved types) the largest of its right-hand side build
    (rhs_vectors unknown-sized complex128 vectors), its solve (solution + rhs + solve_vector_bytes of the factor) and
    its drive fields (solution + drive_field_vectors temporaries). ([], []) when nothing reads the physics."""
    if not brillouin_reads(context.spec, context.physics_spec.name):
        return [], []
    window_cells = int(window_cells)
    host_items = [('Brillouin drive fields of one position (host window phasors and permittivities, complex128)',
                   2 * int(field_components) * COMPLEX128_BYTES * window_cells + BOOL_BYTES * window_cells)]
    scan = brillouin_scan_solves(context.spec, context.physics_spec.name)
    if not scan:
        return host_items, []
    vector = COMPLEX128_BYTES * int(n_unknowns)
    peak = max(int(rhs_vectors) * vector, 2 * vector + int(solve_vector_bytes),
               (1 + int(drive_field_vectors)) * vector)
    label = (f'moved-beam right-hand side, solution and drive-field temporaries ({scan} scan solve(s), one position at '
             'a time)')
    if on_host:
        return host_items + [(label, peak)], []
    return host_items, [(BRILLOUIN_SCAN_PHASE, label, peak)]


def pec_memory_estimate(keep_arrays):
    """FeatureType.memory_estimate of a pec_domain: `keep_arrays` float32 full-grid keep masks of the engine (FDTD ez
    1, hz 2, FDFD / em_modes 0) plus the bool union PEC mask; counted per feature, allocated by the first only."""
    def estimate(values, n_selected_cells, mesh):
        return MemoryEstimate.from_items(
            (('PEC masks', (keep_arrays * FLOAT32_BYTES + BOOL_BYTES) * int(mesh.n_cells)),),
            build_extra=BOOL_BYTES * int(mesh.n_cells))   # the fresh domain_mask
    return estimate


def conical_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_fdfd_conical (solvers/fdfd_conical, conical): 16 float32 centre fields, a
    solve's material temporaries; host SuperLU of 3 unknowns per cell (or a cuDSS LDL^T: external), operators, materials,
    eigen Arnoldi work; a triangles mesh: _conical_fem_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _conical_fem_memory_estimate(settings_values, mesh, context)
    n_cells = int(mesh.n_cells)
    unknowns = 3 * n_cells
    eigen = eigen_solved(context.spec, context.physics_spec.name)
    factorization = host_factorization(context.solvers, eigen)
    on_device = factorization in CUDSS_FACTORIZATIONS
    role = 'eigen' if eigen else 'linear'
    # MUMPS / PARDISO: the LDL^T of D A (an LU with a Bloch phase) at the SuperLU heuristic x superlu_bytes_scale
    general = bool(bloch_active_axes(settings_values))
    host_items = ([] if on_device else
                  host_factor_items(factorization, 'SuperLU L + U factors (heuristic, x2 for the curl-curl fill)',
                                    2 * host_lu_bytes(unknowns), unknowns, 13 * unknowns,
                                    symmetric=not general, eigen=eigen, role=role))
    factor_labels = [label for label, _ in host_items]
    assembled_items = [('curl E, curl H, curl-curl and system matrix (sparse complex128, rough)',
                        30 * COMPLEX128_CSR_ENTRY_BYTES * unknowns),
                       ('cross-section operator parts of the assembly (sparse complex128, rough)',
                        36 * COMPLEX128_CSR_ENTRY_BYTES * n_cells),
                       ('kept materials (eps_xx, eps_yy, eps_zz, mu complex128, pec), Yee fields and centre phasors',
                        (4 + 6 + 6) * COMPLEX128_BYTES * n_cells + n_cells)]
    # the driven solve's vectors (ConicalPhysics._solve); an eigen study never runs a driven solve
    solution_items = [] if eigen else [('solution and rhs (complex128)', 2 * COMPLEX128_BYTES * unknowns)]
    host_items += assembled_items + solution_items
    transient_items = [(SOLVE_PHASE, 'material temporaries per solve (one eps component at a time, mu: 3 x '
                                     'complex128)', 3 * COMPLEX128_BYTES * n_cells)]
    assembled = [HeldObject(transient_items[0][1], until='assemble')] + [label for label, _ in assembled_items]
    if eigen:   # conical.solve_conical_resonances
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        search_host, search_transient = _resonance_search(context, n_resonances, unknowns, on_device, 13 * unknowns)
        transient_items += search_transient
        vectors_item = (f'resonance fields ({n_resonances} x 6 components complex128)',
                        6 * n_resonances * COMPLEX128_BYTES * n_cells)
        copies_item = ('shifted / symmetrized operator copies (sparse complex128, rough)',
                       2 * 13 * COMPLEX128_CSR_ENTRY_BYTES * unknowns)
        host_items += [*search_host, vectors_item, copies_item]
        factor_labels.append(copies_item[0])
    run_items, external_items, external_extra = [], [], 0
    solve_labels = [label for label, _ in solution_items]
    if on_device:   # cuDSS LDL^T (~13 entries per row): the lower-triangle CSR copies, vectors
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        if eigen:   # the resonance search's own factor
            transient_items.append((EIGEN_PHASE, solver_item('eigen', 'cuDSS lower-triangle copies and solve vectors'),
                                    cudss_own_factor_bytes(unknowns, 13 * unknowns, mixed)))
            factor_labels.append(transient_items[-1][1])
        else:       # host_fdfd keeps the driven factor (_cudss_previous) and refactorises it in place
            n_run, n_transient = len(run_items), len(transient_items)
            kept_cudss_items(run_items, transient_items, unknowns, 13 * unknowns, mixed, later_factorisations(context),
                             role='linear')
            factor_labels += [label for label, _ in run_items[n_run:]] + [
                label for phase, label, _ in transient_items[n_transient:] if phase != CUDSS_SOLVE_PHASE]
            solve_labels += [label for phase, label, _ in transient_items[n_transient:] if phase == CUDSS_SOLVE_PHASE]
        external_items, external_extra = cudss_factor_items('the conical curl-curl operator', unknowns, 13 * unknowns,
                                                            mixed=mixed, role=role)
        factor_labels += [label for label, _ in external_items]
    if eigen:
        from .conical import _ARPACK_TOLERANCE_FLOOR as conical_tolerance_floor   # solve_conical_resonances' floor
        n_wanted, n_basis = resonance_search_sizes(context, n_resonances, unknowns)
        method = conical_resonance_method(
            settings_values, context, unknowns=unknowns, unknowns_text='three numbers per cell (E_x, E_y, E_z)',
            row_entries=13, n_resonances=n_resonances, tolerance_floor=conical_tolerance_floor,
            general=general, assembly_work=(CONICAL_ASSEMBLY_ITEM,), factorization=factorization, n_wanted=n_wanted,
            n_basis=n_basis, search=resonance_search_parts(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                                                           on_device, 13 * unknowns),
            assembled=assembled, factor=factor_labels, kept_vectors=vectors_item[0])
    else:   # the 'linear' recipe's back end (cpu: host matrix on either backend), as definition_conical prices it
        from ...solvers.sparse_direct import expected_back_end
        linear = (context.solvers or {}).get('linear')
        method = conical_driven_method(
            unknowns=unknowns, row_entries=13, wavelengths=study_wavelengths(settings_values, context),
            k_z=settings_values['k_z'], symmetric=not general,
            back_end=expected_back_end(linear.values.get('back_end', 'auto') if linear is not None else 'auto', 'cpu',
                                       n_unknowns=unknowns),
            assembled=assembled, assembly_work=(CONICAL_ASSEMBLY_ITEM,), factor=factor_labels, solve=solve_labels,
            shown=())
    return MemoryEstimate.from_items((('centre fields (16 x float32)', 16 * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,))


def _conical_fem_memory_estimate(settings_values, mesh, context):
    """em_fdfd_conical on a triangles mesh (solvers/fdfd_conical_fem, fem_conical; eigenfrequency):
    _fem_resonance_memory_estimate of one search (the resonance search's own cuDSS factor) with the quadrature-point
    bases."""
    from .fem_modes import FEM_ENTRIES_PER_ROW
    n_resonances = int(_study_values(context).get('n_resonances') or 1)

    def method(*, unknowns, order, **parts):   # fem_conical.solve_fem_conical_resonances: complex symmetric, no floor
        return conical_resonance_method(
            settings_values, context, unknowns=unknowns, row_entries=FEM_ENTRIES_PER_ROW[order],
            unknowns_text='numbers on the edges and nodes of the triangles (E across and along the guide)',
            n_resonances=n_resonances, tolerance_floor=0.0, general=False, assembly_work=(FEM_CONICAL_ASSEMBLY_ITEM,),
            **parts)
    return _fem_resonance_memory_estimate(settings_values, mesh, context, n_resonances, None,
                                          'assembled blocks K / M / W and the restricted operator (sparse, rough)',
                                          'the conical FEM operator', sample_bases=True, method=method)


def _fem_resonance_memory_estimate(settings_values, mesh, context, n_resonances, n_orders, blocks_label,
                                   operator_label, basis_per_wanted=0, sample_bases=False, method=None):
    """Eigen-solved FEM type on a triangles mesh (fem_modes unknowns; em_fdfd_conical, em_fdfd_bor): 2 float32 state
    fields per element; host SuperLU (or a cuDSS LDL^T: external), blocks, Arnoldi work, resonance vectors (n_orders
    x n_resonances; None: one search, unlabelled), the quadrature-point bases (sample_bases), display fields; one
    order's search and its own factor at a time. method(**parts) -> SolveMethod of the search (None: none): parts =
    unknowns, order, factorization, n_wanted, n_basis, search (resonance_search_parts) and the labels of the items
    as booked (assembled, factor, kept_vectors, shown)."""
    from .fem_modes import (DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, cudss_operator_bytes, estimated_unknowns,
                            fem_lu_bytes, operator_bytes, sample_basis_bytes)
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    n_elements = int(mesh.n_elements)
    unknowns = estimated_unknowns(n_elements, int(mesh.n_edges), int(mesh.n_nodes), order)
    factorization = eigen_factorization(context.solvers)
    on_device = factorization in CUDSS_FACTORIZATIONS
    search_host, search_transient = _resonance_search(   # the filter's A, B and W: one operator's entries each
        context, n_resonances, unknowns, on_device, 3 * operator_bytes(unknowns, order) // COMPLEX128_CSR_ENTRY_BYTES,
        basis_per_wanted)
    vectors_label, n_vectors = (f'{n_resonances}', n_resonances) if n_orders is None else (
        f'{n_orders} x {n_resonances}', n_orders * n_resonances)
    factor_items = [] if on_device else host_factor_items(
        factorization, 'SuperLU L + U factors (FEM fill, heuristic)', fem_lu_bytes(unknowns), unknowns,
        FEM_ENTRIES_PER_ROW[order] * unknowns, symmetric=True, eigen=True, role='eigen')
    blocks_item = (blocks_label, 2 * operator_bytes(unknowns, order))
    vectors_item = (f'resonance vectors ({vectors_label} x complex128)', n_vectors * COMPLEX128_BYTES * unknowns)
    bases_items = [('quadrature-point bases', sample_basis_bytes(n_elements, order))] if sample_bases else []
    display_item = ('nodal display fields (6 complex128 + 16 float64)',
                    28 * FLOAT64_BYTES * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)))
    host_items = factor_items + [blocks_item, *search_host, vectors_item, *bases_items, display_item]
    transient_items = [(SOLVE_PHASE, 'material temporaries per solve (one eps component at a time, mu: 3 x '
                                     'complex128 per element)', 3 * COMPLEX128_BYTES * n_elements), *search_transient]
    external_items, external_extra = [], 0
    factor_labels = [label for label, _ in factor_items]
    if on_device:
        mixed = eigen_mixed(factorization, unknowns)
        transient_items.append((EIGEN_PHASE, solver_item('eigen', 'cuDSS operator copies and solve vectors'),
                                cudss_operator_bytes(unknowns, order, mixed)))
        external_items, external_extra = cudss_factor_items(operator_label, unknowns,
                                                            FEM_ENTRIES_PER_ROW[order] * unknowns, mixed=mixed,
                                                            role='eigen')
        factor_labels += [transient_items[-1][1]] + [label for label, _ in external_items]
    methods = ()
    if method is not None:
        n_wanted, n_basis = resonance_search_sizes(context, n_resonances, unknowns, basis_per_wanted)
        methods = (method(
            unknowns=unknowns, order=order, factorization=factorization, n_wanted=n_wanted, n_basis=n_basis,
            search=resonance_search_parts(solver_backend(context.spec), unknowns, n_wanted, n_basis, on_device,
                                          3 * operator_bytes(unknowns, order) // COMPLEX128_CSR_ENTRY_BYTES),
            assembled=[HeldObject(transient_items[0][1], until='assemble'), blocks_item[0]]
            + [label for label, _ in bases_items],
            factor=factor_labels, kept_vectors=vectors_item[0], shown=(display_item[0],)),)
    return MemoryEstimate.from_items((('resonance state fields (2 x float32 per element)',
                                       2 * FLOAT32_BYTES * n_elements),), host_items=host_items,
                                     transient_items=transient_items, external_items=external_items,
                                     external_extra=external_extra, methods=methods)


def bor_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_fdfd_bor (solvers/fdfd_bor, body_of_revolution): 15 float32 centre fields, a
    solve's material temporaries; host SuperLU of 3 unknowns per cell (or a cuDSS LDL^T: external, or line_block
    factors), operators, vectors, eigen Arnoldi work, order-sum terms; a triangles mesh: _bor_fem_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _bor_fem_memory_estimate(settings_values, mesh, context)
    n_cells = int(mesh.n_cells)
    unknowns = 3 * n_cells
    eigen = eigen_solved(context.spec, context.physics_spec.name)   # the create's test (definition_bor._create)
    shifted = (context.solvers or {}).get('shifted')
    line_block = shifted is not None and shifted.solver_type.name == 'line_block'
    factorization = host_factorization(context.solvers, eigen)
    on_device = not line_block and factorization in CUDSS_FACTORIZATIONS
    orders = [abs(int(order)) for order in settings_values.get('azimuthal_orders') or ()] or [
        abs(int(settings_values.get('azimuthal_order') or 0))]
    entries = int(math.ceil(_bor_entries_per_row(max(orders)) * unknowns))   # the largest order's pattern
    # MUMPS / PARDISO (not under a line_block shifted solver): the LDL^T of the complex symmetric operator; under
    # line_block the SuperLU heuristic is no one job's factor (untagged)
    role = 'eigen' if eigen else 'linear'
    factor_items = ([] if on_device else
                    host_factor_items(factorization if not line_block else 'superlu',
                                      'SuperLU L + U factors (heuristic, x2 for the curl-curl fill)',
                                      2 * host_lu_bytes(unknowns), unknowns, entries, symmetric=True, eigen=eigen,
                                      role=None if line_block else role))
    assembled_items = [('curl, operator and assembly transients (sparse complex128, rough)',
                        30 * COMPLEX128_CSR_ENTRY_BYTES * unknowns),
                       ('kept BORAssembly (curl split C0 / C1, K0 / K1 / K2 of the axis class; sparse complex128, '
                        'rough)', 40 * COMPLEX128_CSR_ENTRY_BYTES * unknowns)]
    solution_item = ('solution, rhs and centre phasors (complex128)', (4 * 3 + 6) * COMPLEX128_BYTES * n_cells)
    materials_item = ('kept materials (eps_rr, eps_phiphi, eps_zz, mu complex128, pec) and Yee fields of the driven '
                      'solve', (4 + 6) * COMPLEX128_BYTES * n_cells + n_cells)
    host_items = factor_items + assembled_items + [solution_item, materials_item]
    # brillouin_scattering reads / scan solves (fdfd_bor solve_moved_beam, all on the host): the rhs sum and a focused
    # beam's TFSF temporaries (bor_ports.slice_tfsf_rhs: incident vector, two operator products, the masked product and
    # the difference); drive_fields of a moved solution: its E on the Yee points (yee_e_fields: the full E vector and
    # the E_phi copy, ~2 unknown vectors)
    drive_host, _ = brillouin_drive_items(context, unknowns, window_cell_count(mesh), 3, rhs_vectors=6,
                                          drive_field_vectors=2, on_host=True)
    host_items += drive_host
    n_listed = len(settings_values.get('azimuthal_orders') or ())
    order_sum = bool(n_listed) and not eigen   # the driven order sum (also as a background physics)
    n_orders = max(n_listed, 1) if eigen or order_sum else 1
    order_sum_items = []
    if order_sum:   # solvers/fdfd_bor._solve_order_sum: one order's factor at a time (the item above)
        order_sum_items = [('driven order sum: Yee fields of the +m / -m terms and their phi = 0 sum (complex128), '
                            'phi-mean |E|^2 (float64)', 3 * 6 * COMPLEX128_BYTES * n_cells + 3 * 8 * n_cells)]
        host_items += order_sum_items
    temporaries_item = (SOLVE_PHASE, 'material temporaries per solve (one eps component at a time, mu: 3 x '
                                     'complex128)', 3 * COMPLEX128_BYTES * n_cells)
    transient_items = [temporaries_item]
    if eigen:   # body_of_revolution.solve_bor_resonances, one per order of azimuthal_orders
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        search_host, search_transient = _resonance_search(   # one order's search at a time
            context, n_resonances, unknowns, on_device, entries)
        transient_items += search_transient
        host_items += [*search_host,
                       (f'resonance fields ({n_orders} x {n_resonances} x complex128)',
                        n_orders * n_resonances * COMPLEX128_BYTES * unknowns)]
    run_items, external_items, external_extra = [], [], 0
    if on_device:   # cuDSS LDL^T (_bor_entries_per_row): the lower-triangle CSR copies, vectors
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        if eigen:   # each order's resonance search factors on its own
            transient_items.append((EIGEN_PHASE, solver_item('eigen', 'cuDSS lower-triangle copies and solve vectors'),
                                    cudss_own_factor_bytes(unknowns, entries, mixed)))
        else:       # host_fdfd keeps the driven factor and refactorises it at the next order / wavelength
            kept_cudss_items(run_items, transient_items, unknowns, entries, mixed,
                             later_factorisations(context) or (order_sum and n_listed > 1), role='linear')
        fill = FactorFill(_bor_factor_entries(int(mesh.nx), int(mesh.ny), bool(max(orders))))
        external_items, external_extra = cudss_factor_items('the BOR curl-curl operator', unknowns, entries,
                                                            dimensions=fill, mixed=mixed, role=role)
    if line_block and (eigen or order_sum):   # bor_line_block.order_factorizations: the bound order family, its factors
        from .bor_line_block import line_block_bytes
        from ...solvers.line_block import MAX_CHUNK_SHIFTS
        operator, factors = line_block_bytes((int(mesh.nx), int(mesh.ny)), shifted.values['precision'],
                                             min(n_orders, MAX_CHUNK_SHIFTS))
        run_items += solver_items('shifted', [
            ('line-block operator caches (K0 - k0^2 M, K1, K2)', operator),
            (f'line-block kept factors ({min(n_orders, MAX_CHUNK_SHIFTS)} orders, chunked to the budget)', factors)])
    elif line_block:   # fdfd_bor._solve_line_block: whole operators, no order family (K1 / K2 caches) bound
        from .bor_line_block import driven_line_block_bytes
        from .fdfd_line_block import MAX_BATCH_WAVELENGTHS
        n_operators = max(min(_harmonic_wavelength_count(context), MAX_BATCH_WAVELENGTHS), 1)
        label = (f'line-block wavelength batch ({n_operators} operators: block caches, residual CSRs, factors; sized '
                 'to the free memory at run time)' if n_operators > 1 else 'line-block bound operator and its factor')
        run_items.append((solver_item('shifted', label),
                          driven_line_block_bytes((int(mesh.nx), int(mesh.ny)), shifted.values['precision'],
                                                  n_operators, entries)))
    methods = ()
    if not eigen and not line_block:   # the driven solve on the 'linear' factor (fdfd_bor._solve, _solve_order_sum)
        factor = ([label for label, _ in factor_items + run_items + external_items]
                  + [HeldObject(label, until='factorise') for phase, label, _ in transient_items
                     if phase == REFACTOR_PHASE])
        assembled = ([label for label, _ in assembled_items]
                     + [materials_item[0], HeldObject(temporaries_item[1], until='assemble')])
        methods = (_bor_driven_method(
            settings_values, context, unknowns, entries / unknowns, factorization,
            sorted(set(orders)) if n_listed else None, assembled=assembled, factor=factor,
            solve=[HeldObject(label, until='solve') for phase, label, _ in transient_items
                   if phase == CUDSS_SOLVE_PHASE],
            solution=[solution_item[0]] + [label for label, _ in order_sum_items],
            scan=[label for label, _ in drive_host]),)
    return MemoryEstimate.from_items((('centre fields (15 x float32)', 15 * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=methods)


def _bor_driven_method(settings_values, context, unknowns, row_entries, factorization, summed_orders, *, assembled,
                       factor, solve, solution, scan):
    """SolveMethod of em_fdfd_bor's driven solve over bor_memory_estimate's labels: one azimuthal order, or the order
    sum of summed_orders (one factor per order, the +m / -m terms of each source, summed at phi = 0)."""
    wavelengths = study_wavelengths(settings_values, context)
    if summed_orders:
        orders = ', '.join(str(order) for order in summed_orders)
        lead = f"For each azimuthal order ({orders}), Maxwell's equations link"
        factorised = 'once per azimuthal order' + (' and wavelength' if len(wavelengths) > 1 else '')
        solve_text = ("Per order, one solve per sign of the order (+m and -m) gives that order's electric field in "
                      'every cell.')
        fields_text = ('The orders are added into the field at the drawn plane (phi = 0), and the absorbed power is '
                       'averaged around the axis: the result you plot.')
    else:
        order = abs(int(settings_values.get('azimuthal_order') or 0))
        lead = f"For azimuthal order {order}, Maxwell's equations link"
        factorised = factorised_when(context, len(wavelengths))
        solve_text, fields_text = '', ''
    return driven_direct_method(
        field='electric field', unknowns=unknowns,
        unknowns_text='three numbers per cell (its radial, azimuthal and axial parts)',
        row_entries=round(row_entries, 1), wavelengths=wavelengths, factorised=factorised, role='linear',
        back_end=factorization, symmetric=True,
        assembled=assembled, factor=factor, solve=solve, solution=solution, assembly_work=(BOR_ASSEMBLY_ITEM,),
        assembly_extra=(BOR_PORT_MODES_ITEM, BOR_FOCUSED_BEAM_ITEM), assembly_lead=lead,
        assembly_terms=('azimuthal_order',), scan=scan, solve_text=solve_text, fields_text=fields_text)


def _bor_fem_memory_estimate(settings_values, mesh, context):
    """em_fdfd_bor on a triangles mesh (solvers/fdfd_bor_fem, fem_bor; eigenfrequency): _fem_resonance_memory_estimate
    per listed order (one order's resonance search and its own cuDSS factor at a time)."""
    from .fem_bor import FEM_BOR_ARNOLDI_BASIS_PER_WANTED
    values = _study_values(context)   # eigenfrequency n_resonances, optomechanics n_optical_resonances
    return _fem_resonance_memory_estimate(
        settings_values, mesh, context, int(values.get('n_resonances') or values.get('n_optical_resonances') or 1),
        max(len(settings_values.get('azimuthal_orders') or ()), 1),
        'assembled blocks K0 / K1 / K2 / M / W and the restricted operator (sparse, rough)', 'the BOR FEM operator',
        basis_per_wanted=FEM_BOR_ARNOLDI_BASIS_PER_WANTED)


def _fdtd_bor_members(settings_values, physics_spec):
    """(orders, steppers) of em_fdtd_bor: one stepper, or per listed order of a driven order sum one per source family
    (fdtd_bor.order_sum_families of the enabled point_source components)."""
    from .fdtd_bor import order_sum_families
    orders = [abs(int(order)) for order in settings_values.get('azimuthal_orders') or ()]
    if not orders:
        return [abs(int(settings_values.get('azimuthal_order') or 0))], 1
    components = {(feature.params or {}).get('component', 'z') for feature in physics_spec.features
                  if feature.enabled and feature.type == 'point_source'}
    return orders, sum(len(order_sum_families(order, components)) for order in orders)


def fdtd_bor_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_fdtd_bor (fdtd_bor.BORTimeStepper per order-sum member): float32 fields,
    coefficients, z CPML psi, r_hi layer rows and CSR curl products (fdtd_bor.stepper_bytes), pole buffers on the E
    points of their cells, the other members' monitor spectra, point traces, the harmonic accumulator (run item:
    complex64 of every E and H point per study wavelength and member); on the host the kept real-metric assembly."""
    from .fdtd_bor import layout_sizes, stepper_bytes
    shape = (int(mesh.nx), int(mesh.ny))
    orders, n_members = _fdtd_bor_members(settings_values, context.physics_spec)
    order = max(orders)
    npml = int(settings_values.get('pml_cells') or 0)
    z_pml_rows = 0   # E + a rows of the z CPML layers: ~4 per layer cell
    for face in ('y_lo', 'y_hi'):
        if settings_values.get(f'bc_{face}') == 'cpml':
            z_pml_rows += 4 * npml * (shape[0] + 1)
    radial_rows = 6 * npml * (shape[1] + 1) if settings_values.get('bc_x_hi') == 'cpml' else 0   # ~6 per layer cell
    device, host = stepper_bytes(shape, order, z_pml_rows, radial_rows)
    items = [(f'stepper fields, coefficients, CPML psi and curl products ({n_members} stepper(s))', n_members * device)]
    pole_bytes = mask_bytes = 0   # per pole ~3 E points per box cell: J (+ dP), drive, correction float32, int64 index
    for box_cells, n_drude, n_lorentz in _pole_regions(context):
        pole_bytes += 3 * box_cells * (n_drude * (3 * FLOAT32_BYTES + 8) + n_lorentz * (4 * FLOAT32_BYTES + 8))
        mask_bytes += (n_drude + n_lorentz) * BOOL_BYTES * box_cells   # dispersive_regions cropped masks
    if pole_bytes:
        items.append((f'dispersive poles ({n_members} stepper(s), E points of their cells; region masks)',
                      n_members * pole_bytes + mask_bytes))
    if n_members > 1:   # the flux / far-field feature estimates count one member's spectra
        monitor_bytes = 0
        for feature in context.physics_spec.features:
            if feature.enabled and feature.type in ('flux_monitor', 'far_field'):
                points = (4 if feature.type == 'flux_monitor' else 12) * (shape[0] + shape[1] + 2)
                count = (feature.params or {}).get('n_wavelengths', 100)
                count = int(count) if isinstance(count, (int, float)) else 100   # an expression: the flux default
                monitor_bytes += points * count * COMPLEX128_BYTES
        items.append((f'monitor spectra of the other {n_members - 1} order-sum steppers (rough)',
                      (n_members - 1) * monitor_bytes))
    # point traces: the BOR step is ~ the 2D one x sqrt(2) / (|m| + 1) for |m| >= 1 (the m / r terms near the axis)
    dt = mesh.dt * min(1.0, math.sqrt(2.0) / (order + 1)) if mesh.dt else None
    trace_items, run_items, host_items = point_trace_items(context, mesh, _POINT_TRACE_FEATURES, dt=dt)
    n_wavelengths = _harmonic_wavelength_count(context)
    if n_wavelengths:   # solvers/fdtd_bor.BORHarmonic
        n_points = sum(sum(sizes) for sizes in layout_sizes(shape))
        run_items.append((f'harmonic accumulator ({n_wavelengths} wavelengths x complex64, every E and H point, '
                          f'{n_members} stepper(s))', n_members * n_wavelengths * COMPLEX64_BYTES * n_points))
    return MemoryEstimate.from_items(items + trace_items, host_items=[('kept real-metric assembly (rough)', host)]
                                     + host_items, run_items=run_items)


def fdtd_bor_flux_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an em_fdtd_bor flux_monitor: complex128 spectra of its ~4 (n + 1) E / H points."""
    n_wavelengths = int(values['n_wavelengths'])
    return MemoryEstimate.from_items(((f'line spectra ({n_wavelengths} wavelengths x complex128)',
                                       4 * (int(n_selected_cells) + 1) * n_wavelengths * COMPLEX128_BYTES),))


def fdtd_bor_mode_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an em_fdtd_bor mode_monitor: complex128 spectra of the E_r / u / E_z points of
    its two slices (~6 (n + 1) points)."""
    n_wavelengths = int(values['n_wavelengths'])
    return MemoryEstimate.from_items(((f'slice spectra ({n_wavelengths} wavelengths x complex128)',
                                       6 * (int(n_selected_cells) + 1) * n_wavelengths * COMPLEX128_BYTES),))


def fdtd_bor_far_field_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an em_fdtd_bor far_field: complex128 spectra of the E / H bands of its faces
    (whole grid rows / columns, ~6 points per cell and face, at most two z and two r faces)."""
    n_wavelengths = int(values['n_wavelengths'])
    n_points = 12 * (int(mesh.nx) + int(mesh.ny) + 2)
    return MemoryEstimate.from_items(((f'face band spectra ({n_wavelengths} wavelengths x complex128)',
                                       n_points * n_wavelengths * COMPLEX128_BYTES),))
