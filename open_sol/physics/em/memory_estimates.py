"""CPU memory estimators (E8) of the EM physics types and their allocating features, counted from the engines'
allocations: fields, coefficients, CPML psi slabs, poles on their boxes, loss accumulators, DFT / line spectra, point
traces, harmonic FDTD accumulators, the FDFD system and the host (eigen) factorisations. GUI-thread safe."""
import math
from dataclasses import replace
from functools import lru_cache

from ...core.constants import C0, EPS0, TRIANGLE_MESH
from ...core.design_density import OBJECTIVE_FEATURE_TYPES
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES,
                                     EIGEN_SOLVE_PHASE, FLOAT32_BYTES, FLOAT64_BYTES, INT32_BYTES, MemoryEstimate,
                                     RoomSized, host_counted_lu_bytes, phase_before_items, solver_item, solver_items,
                                     superlu_host_bytes, window_cell_count)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.definition_helpers import (eigen_factorization, eigen_search, eigen_subspace_size,
                                         linear_back_end_at, resolved_stepper_precision,
                                         reused_sweep, spec_merged_materials)
from ...model.definition_resonance import point_trace_items
from ...model.schema import (OPTIMIZATION_STUDY, PERMITTIVITY_PROPERTY_NAMES, TIME_DEPENDENT_STUDY, resolve_values,
                             solver_backend)
from ...solvers.arpack_shift_invert import (APPLICATIONS_ITEM, CUDSS_FACTORIZATIONS, EIGSH_SHIFT_RELATIVE_OFFSET,
                                            FACTORISATIONS_ITEM, LDLT_FACTORIZATIONS, MIXED_EIGEN_MIN_UNKNOWNS,
                                            MIXED_FACTORIZATIONS, PLAN_ITEM, arnoldi_basis_bytes, arnoldi_basis_size,
                                            device_arnoldi_fits)
from ...solvers.bloch_basis import bloch_basis_bytes
from ...solvers.device_matrices import device_matrix_bytes
from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, FactorFill, factor_device_bytes,
                                         fused_index_map_bytes, fused_refresh_peak_bytes, grid_fill,
                                         index_map_bytes, joined_entries, mesh_factor_entries,
                                         operator_copy_bytes, refresh_peak_bytes, solve_buffer_bytes, solve_peak_bytes)
from ...solvers.host_direct import (HOST_DIRECT_BACK_ENDS, HOST_DIRECT_FACTORIZATIONS, factor_label,
                                    host_direct_precision, solver_host_bytes,
                                    superlu_bytes_scale)
from ...solvers.line_block import MAX_CHUNK_SHIFTS, MEMORY_FRACTION as LINE_BLOCK_MEMORY_FRACTION
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_FACTOR_BACK_ENDS
from .bor_focused_beam import CHUNK_VALUES as _DEBYE_CHUNK_VALUES, QUADRATURE_BYTES_PER_VALUE
from .definition_bloch import bloch_active_axes
from .definition_bloch_bands import band_sweep_steps, planned_band_sweeps
from .definition_common import (FREQUENCY_DOMAIN_STUDY, _q_accum_referenced, _study_wavelengths, brillouin_reads,
                                brillouin_scan_solves, eigen_solved, fdtd_parked_material_arrays, kept_resonances,
                                searched_text)
from .solvers.fdtd_2d_base import PARKED_BLOCK_CELLS
from .eigenfrequency import (FILTER_DEVICE_BLOCK_COLUMNS, FILTER_ITEM, LOW_SEARCH_PAIRS, LOW_SEARCH_SUFFIX,
                             MAX_WIDENINGS, MIXED_ARPACK_TOLERANCE, MIXED_EIGS_REFINEMENTS, PML_RESONANCE_FRACTION,
                             SHIFT_RELATIVE_OFFSET, single_basis_search, widest_search)
from .fdtd_solve_methods import YEE_2D_STEP_ITEM, fdtd_solve_method
from .focused_beam import wave_count
from .materials import GYRATION_Z, LOSSLESS_TANGENT
from .mode_methods import (CONICAL_ASSEMBLY_ITEM, FEM_CONICAL_ASSEMBLY_ITEM, FEM_MODE_ASSEMBLY_ITEM,
                           MODE_ASSEMBLY_ITEM, conical_driven_method, conical_resonance_method,
                           cross_section_mode_method, resonance_search_sizes, study_wavelengths)
from .monitors import box_dft_batch_bytes
from .placement import PERMITTIVITY_ARRAYS
from .port_sweep import sweeps_all_ports
from .resonance_tuning import SURVEY_SOLVES, driven_solves
from .solve_methods_fdfd import (FEM_HELMHOLTZ_ASSEMBLY_ITEM, HELMHOLTZ_ASSEMBLY_ITEM, BOR_ASSEMBLY_ITEM,
                                 BOR_FOCUSED_BEAM_ITEM, BOR_PORT_MODES_ITEM, NO_FORMULATION, curl_curl_formulation,
                                 driven_direct_method, factorised_when, helmholtz_formulation, resonance_teaching,
                                 CELL_AREAS, FEM_BOR_ASSEMBLY_ITEM, LOW_SEARCH_TEACHING, SHIFT_OFFSET_EXPONENT,
                                 bor_formulation, rebuild_occasion, recycles, symmetrized_text, symmetrizer_symbol)

# FDFD kept Helmholtz term plan (operators._HelmholtzPlan): per cell 9 terms (4 per x / y product + the cell term) into
# 5 operator entries; int32: 3 per product term, the first term of each entry, (entry, term) of the other terms (the
# terms: operators._ParkedInt32, pinned host on the gpu, uploaded per assembly) and the pattern (indices + indptr, on
# the run backend)
_FDFD_PLAN_TERMS, _FDFD_OPERATOR_ROW, _FDFD_PRODUCT_TERMS = 9, 5, 8
_INT64_BYTES = 8
_FDFD_PRODUCT_TERM_BYTES = INT32_BYTES * 3 * _FDFD_PRODUCT_TERMS
_FDFD_PLAN_TERM_BYTES = (_FDFD_PRODUCT_TERM_BYTES
                         + INT32_BYTES * (_FDFD_OPERATOR_ROW + 2 * (_FDFD_PLAN_TERMS - _FDFD_OPERATOR_ROW)))
_FDFD_PLAN_PATTERN_BYTES = INT32_BYTES * (_FDFD_OPERATOR_ROW + 1)
# KeptYeeOperators: the int32 2D entry -> 1D entry map of each of the 4 Yee operators (2 entries per row) and the
# indices + indptr of dx_e / dy_e, parked beside the plan's terms and uploaded by every `at` (the systems keep the e
# differences matrix-free: operators.EDifference)
_YEE_ENTRY_MAP_BYTES = 4 * 2 * INT32_BYTES
_YEE_E_PATTERN_BYTES = 2 * (2 + 1) * INT32_BYTES
# the dx_e / dy_e CSR of one assembly: values + indices + indptr (2 entries per row)
_YEE_E_CSR_BYTES = 2 * (2 * COMPLEX128_CSR_ENTRY_BYTES + INT32_BYTES)
# assembly peak per cell: the plan build's sort (int32 rows / columns, int64 order + argsort result, the gathered rows
# per term; first assembly) over a later omega's term buffer (complex128 per term + one gathered 4-per-row factor);
# gpu: the build's product terms beside the sort, the uploaded plan terms beside the term buffer
_FDFD_SORT_BYTES = _FDFD_PLAN_TERMS * (3 * INT32_BYTES + 2 * _INT64_BYTES)
_FDFD_TERM_BUFFER_BYTES = (_FDFD_PLAN_TERMS + 4) * COMPLEX128_BYTES
_FDFD_ASSEMBLY_BYTES = {'cpu': max(_FDFD_SORT_BYTES, _FDFD_TERM_BUFFER_BYTES),
                        'gpu': max(_FDFD_SORT_BYTES + _FDFD_PRODUCT_TERM_BYTES,
                                   _FDFD_TERM_BUFFER_BYTES + _FDFD_PLAN_TERM_BYTES)}
# host transfer per cell of one gpu assembly (definition_fdfd's time recipe): the plan terms, Yee entry maps and e
# patterns up, the host system arrays (cell eps and mu; hz eps_xx / eps_yy and the two E-face eps) down
FDFD_ASSEMBLY_UPLOAD_BYTES = _FDFD_PLAN_TERM_BYTES + _YEE_ENTRY_MAP_BYTES + _YEE_E_PATTERN_BYTES
FDFD_HOST_SYSTEM_ARRAYS = {'ez': 2, 'hz': 5}
FDFD_LOSS_ARRAYS = {'ez': 1, 'hz': 2}   # float32 Im(cell eps) on the device (HarmonicSystem.loss_eps_imag, q_abs)
# Run phases (MemoryEstimate.transient_items) of the frequency-domain engines; never alive at the same time
ASSEMBLY_PHASE = 'assembly'                 # operator assembly temporaries (the system itself is a run item)
SOLVE_PHASE = 'solve'                       # one solve's material temporaries, an own (not kept) factor's copies
EIGEN_PHASE = EIGEN_SOLVE_PHASE             # solve_resonances / a mode solve: own factor copies, Krylov basis
# solve_resonances between eigs passes: the resonance filter (one operator upload, column blocks) beside the own
# factor's copies; the Krylov basis waits on the host (eigenfrequency._parked_decomposition). It runs inside the eigen
# solve hook call, so the study's measured EIGEN_SOLVE_PHASE covers both phases (no measurement of its own)
FILTER_PHASE = 'resonance filter'
# the band sweep (bloch_bands feature) after the resonance snapshots: its full solves and their resonance filter
BAND_SWEEP_PHASES = {EIGEN_PHASE: 'band sweep', FILTER_PHASE: 'resonance filter of the band sweep'}
REFACTOR_PHASE = CUDSS_REFACTOR_PHASE        # refactorize on the planned pattern (a later frequency / order / iteration)
# fdtd_memory_estimate item names (the label before ' (') the cpu numba Yee twins stream (definition_fdtd prices only
# these as numba): fields, update coefficients, the CPML psi (fused into the Yee twins) and the Bloch imaginary set
# (its bulk is fields)
FDTD_FIELDS_ITEM, FDTD_COEFFICIENTS_ITEM, FDTD_BLOCH_ITEM = 'fields', 'update coefficients', 'Bloch imaginary field set'
FDTD_CPML_ITEM = 'CPML psi slabs'
FDTD_NUMBA_STREAMED_ITEMS = (FDTD_FIELDS_ITEM, FDTD_COEFFICIENTS_ITEM, FDTD_CPML_ITEM, FDTD_BLOCH_ITEM)
_REDUCED_PHASE = 'reduced solve'          # one reduced try of a reduced wavelength sweep: A V, Q, R
ADJOINT_PHASE = 'adjoint solve'             # one eps_sensitivity: transposed-solve temporaries and the gradients
FOCUSED_BEAM_RHS_PHASE = 'focused beam right-hand side'   # one TFSF rhs of a focused beam (FocusedBeamPhasor)
BRILLOUIN_SCAN_PHASE = 'Brillouin scan solve'   # one scan position of brillouin_scattering: moved-beam solve + fields
# fdfd_sources.one_sided_tfsf_rhs: the operator entries it gathers per line cell (the rows c' - 1, c', c, c'' of the
# 5-point operator: a focused beam refuses eps_xy / gyration_z on them) and the complex128 arrays alive per gathered
# entry at its peak (values, the two incident parts, the negated one and the selected factor)
_TFSF_LINE_ENTRIES = 4 * _FDFD_OPERATOR_ROW
_TFSF_ENTRY_VALUES = 5
# solver role whose job holds a resonance search's own factor, factor copies and Krylov basis (solver_items: the
# solve flow books them at that job); the filter, eigenvectors and operator copies stay the physics'
EIGEN_ROLE = 'eigen'
# _ResonanceFilter.measures: device column blocks alive at once, one operator at a time (columns, its product, the
# conjugate, one product temporary and the real energies; + D v with a row scale)
_FILTER_BLOCKS = 5
# its window / region rows and diagonal weights (float32), diagonal mass and row scale (complex128): an upper figure in
# bytes per unknown, kept on the device for the whole search
_FILTER_VECTOR_BYTES = 3 * FLOAT32_BYTES + 2 * COMPLEX128_BYTES
_DFT_SPECTRA = {'ez': 1, 'hz': 3}   # complex64 (n_wavelengths, mx, my) spectra of a DFTMonitor (monitors.py)
# FieldProbe users (core.monitors: growable float32 device trace + float64 host times); counted by the FDTD physics
# estimator because a FeatureType estimator does not see the study duration
_POINT_TRACE_FEATURES = ('field_probe', 'resonance_monitor')
# bloch_bands.BlochPencil per unknown: complex128 mass, shifted mass, band mass and one Bloch phase; float64 volumes,
# energy weights and up to 3 coordinates
_BAND_PENCIL_VECTOR_BYTES = 4 * COMPLEX128_BYTES + 5 * FLOAT64_BYTES
_EIGEN_HOST_VECTORS = 6   # solve_resonances: mass, b_diagonal, start vector (+ rng parts), energy weights / window
# coupling types that write the em_fdfd_hz eps_xy_update slot (coupling/definitions_acoustics, definitions_pockels)
# -> material properties without which they inject nothing (None: always data)
_OFF_DIAGONAL_WRITERS = {'acoustics_em_acousto_optic': None,
                         'electrostatics_em_pockels': ('pockels_r61', 'pockels_r62')}
_FACTOR_ENTRY_COPIES = 96   # bytes per stored complex128 entry (core.memory_estimate.superlu_host_bytes)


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


def _arnoldi_item(host_items, transient_items, unknowns, basis, context, device_matvec, real=False,
                  single_basis=False, judged_pairs=0):
    """Append an eigs caller's Arnoldi basis (the EIGEN_ROLE job's): a device EIGEN_PHASE item where the gpu backend
    runs the device Krylov-Schur (arpack_shift_invert.arnoldi_basis_bytes; device_matvec: a cuDSS factor;
    single_basis: complex64 rows and work vectors, eigs(single_basis=True)), else a host item (real: the float64
    basis of real ARPACK). judged_pairs: a judged search (cross_section_modes.judged_mode_search) of that many pairs: on
    the host with either backend, its Ritz vectors beside the basis and once more inside the share sums."""
    if judged_pairs:
        host_items.append((solver_item(EIGEN_ROLE, f'candidate vectors of the search ({judged_pairs} complex128 '
                                                   'vectors + working copy)'),
                           2 * judged_pairs * COMPLEX128_BYTES * int(unknowns)))
    backend = 'cpu' if judged_pairs else solver_backend(context.spec)
    on_device, basis_bytes = arnoldi_basis_bytes(unknowns, basis, backend, device_matvec=device_matvec, real=real,
                                                 single_basis=single_basis)
    if on_device:
        row_type = 'complex64' if single_basis else 'complex128'
        transient_items.append((EIGEN_PHASE, solver_item(EIGEN_ROLE, f'device Krylov-Schur basis ({basis + 1} '
                                                                     f'{row_type} rows + work vectors)'), basis_bytes))
    else:
        host_items.append((solver_item('eigen', f'Arnoldi basis ({basis} {"float64" if real else "complex128"} '
                                                'vectors)'), basis_bytes))


def real_cross_section_solve(settings_values, context):
    """Whether em_modes, the 3D mode ports or EME 3D on a tensor mesh solve a real cross-section problem (estimators):
    real_cross_section_operator, or no more loss than cross_section_modes.faint_loss adds afterwards (sigma_e as plain
    numbers, at the wavelength setting; False where they cannot tell)."""
    from .cross_section_modes import cpml_cross_section
    if real_cross_section_operator(settings_values, context):
        return True
    if (cpml_cross_section(settings_values) or bloch_active_axes(settings_values) or context.material_sets('sigma_m')
            or any(feature.enabled and feature.type in _SIGMA_E_FEATURES
                   for physics in context.spec.physics for feature in physics.features)):
        return False
    wavelength = settings_values.get('wavelength')
    if not (isinstance(wavelength, (int, float)) and wavelength > 0.0):
        return False
    omega = 2.0 * math.pi * C0 / wavelength
    for _, properties, poles in spec_merged_materials(context.spec):
        sigma_e = (properties or {}).get('sigma_e') or 0.0
        if poles or not isinstance(sigma_e, (int, float)):
            return False
        smallest = min((properties[name] for name in PERMITTIVITY_PROPERTY_NAMES
                        if isinstance((properties or {}).get(name), (int, float))), default=1.0)
        if abs(sigma_e) > LOSSLESS_TANGENT * omega * EPS0 * abs(smallest):
            return False
    return True


def real_cross_section_operator(settings_values, context):
    """True when em_modes' cross-section operator has no imaginary part (estimators, Memory / TimeContext; the solve
    tests the assembled operator): no cpml face, no Bloch phase, no sigma_e / sigma_m and no Drude / Lorentz poles."""
    from .cross_section_modes import cpml_cross_section
    if cpml_cross_section(settings_values) or bloch_active_axes(settings_values):
        return False
    if context.material_sets('sigma_e') or context.material_sets('sigma_m'):
        return False
    return not any(poles for _, _, poles in spec_merged_materials(context.spec))   # None: reported by validate


def _dispersion_step(settings_values):
    """em_modes' dispersion stencil step (None without the dispersion setting) for cross_section_mode_method."""
    return float(settings_values['dispersion_step']) if settings_values.get('dispersion') else None


def cross_section_row_entries(context, bent) -> int:
    """Stored entries per [h_x; h_y] row of the Yee cross-section operator (estimators): 5, h_x and h_y couple only at
    interfaces (assemble_cross_section); 9 with a bend map or a tensor eps (coupled in every such cell)."""
    coupled = bent or any(context.material_sets(name) for name in ('eps_xx', 'eps_yy', 'eps_zz'))
    return 9 if coupled else 5


def resonance_search_items(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block=None,
                           sparse_mass_entries=0, symmetric_mass=True, single_basis=False, symmetric_operator=None,
                           real_values=False):
    """(host items, transient items) of eigenfrequency.solve_resonances, as resonance_search_parts lists them (same
    arguments): the host eigenvectors, the Krylov basis (EIGEN_PHASE on the device, else on the host) and on the gpu
    the resonance filter's items. The own factor's copies: own_cudss_search_items."""
    parts = resonance_search_parts(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block,
                                   sparse_mass_entries, symmetric_mass, single_basis, symmetric_operator, real_values)
    host_items = [parts['eigenvectors']]
    transient_items = []
    if parts['basis_on_device']:
        transient_items.append((EIGEN_PHASE, *parts['basis']))
    else:
        host_items.append(parts['basis'])
    return host_items, transient_items + list(parts['filter'])


def resonance_search_parts(backend, unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block=None,
                           sparse_mass_entries=0, symmetric_mass=True, single_basis=False, symmetric_operator=None,
                           real_values=False) -> dict:
    """The items of resonance_search_items by what they are (the solve method names them; the same arguments give
    the same labels): 'eigenvectors' (host (label, bytes)) and 'basis' ((label, bytes): EIGEN_PHASE on the device when
    'basis_on_device', the first pass, no widening reserve, single_basis: complex64 rows (polished_mixed_search); else
    ARPACK's host basis), both the EIGEN_ROLE job's; 'filter' ((phase, label, bytes) items, () on the cpu backend):
    FILTER_PHASE the resonance filter between passes (the basis parked on the host): its largest single operator
    upload (solvers.device_matrices storage: A of filter_entries stored entries, complex; with a sparse B of
    sparse_mass_entries the FEM W of that pattern, float64, and B itself without an own factor) and its column blocks
    (scaled_block: the D v block of a polished search, None = own_cudss); in both phases its window / weight vectors
    and, an own cuDSS factor with a sparse B, the B copy the solves and the filter share (the EIGEN_ROLE job's).
    symmetric_mass: B, W stored as lower triangles (solve_resonances(symmetric=True)); symmetric_operator: A too
    (None: = symmetric_mass when B is sparse, the FEM searches). real_values: A and B have no imaginary part (a
    lossless, PML-free model: float64, 12 of 20 B per entry; the caller's materials test), else complex values are
    booked."""
    if symmetric_operator is None:
        symmetric_operator = bool(sparse_mass_entries) and bool(symmetric_mass)
    real_values = bool(real_values)
    value_type = 'float64' if real_values else 'complex'
    gpu = backend == 'gpu'
    vector_bytes = COMPLEX128_BYTES * int(unknowns)
    parts = {'eigenvectors': (solver_item(EIGEN_ROLE, f'eigenvectors ({n_wanted} x complex128)'),
                              n_wanted * vector_bytes),
             'basis_on_device': gpu and device_arnoldi_fits(unknowns, n_basis, host_matvec=not own_cudss),
             'filter': ()}
    if parts['basis_on_device']:
        rows = int(n_basis) + 1   # the first pass only: a widening is checked against the pool room when it happens
        row_type, row_bytes = ('complex64', COMPLEX128_BYTES // 2) if single_basis else ('complex128', COMPLEX128_BYTES)
        parts['basis'] = (solver_item(EIGEN_ROLE, f'device Krylov-Schur basis ({rows} {row_type} rows + 2 complex128 '
                                                  'work vectors; a widened search needs about twice as much)'),
                          (rows * row_bytes + 2 * COMPLEX128_BYTES) * int(unknowns))
    else:
        parts['basis'] = (solver_item(EIGEN_ROLE, f'Arnoldi basis ({n_basis} vectors)'), n_basis * vector_bytes)
    if not gpu:
        return parts
    vectors_label = 'resonance filter: window, region and diagonal weight / mass / row-scale vectors'
    filter_items = [(phase, vectors_label, _FILTER_VECTOR_BYTES * int(unknowns))
                    for phase in (EIGEN_PHASE, FILTER_PHASE)]

    def stored(symmetric):
        return 'lower triangle + diagonal' if symmetric else 'full CSR'
    if own_cudss and sparse_mass_entries:   # eigenfrequency: device_mass, uploaded once for both
        filter_items += solver_items(EIGEN_ROLE, [
            (phase, f'B = -M on the device ({value_type} {stored(symmetric_mass)}; the solves and the resonance filter '
                    'share it)', device_matrix_bytes(unknowns, sparse_mass_entries, symmetric_mass, real_values))
            for phase in (EIGEN_PHASE, FILTER_PHASE)])
    # one operator at a time (_ResonanceFilter.measures): the largest of A, the FEM W and an unshared B
    uploads = [(f'A {value_type} {stored(symmetric_operator)}',
                device_matrix_bytes(unknowns, filter_entries, symmetric_operator, real_values))]
    if sparse_mass_entries:   # a Bloch W is complex full CSR: A's pattern and storage there, so the max is unchanged
        uploads.append((f'W float64 {stored(symmetric_mass)}',
                        device_matrix_bytes(unknowns, sparse_mass_entries, symmetric_mass, True)))
        if not own_cudss:
            uploads.append((f'B {value_type} {stored(symmetric_mass)}',
                            device_matrix_bytes(unknowns, sparse_mass_entries, symmetric_mass, real_values)))
    upload_label, upload_bytes = max(uploads, key=lambda upload: upload[1])
    columns = min(FILTER_DEVICE_BLOCK_COLUMNS, max(int(n_wanted), 1))
    blocks = _FILTER_BLOCKS + (1 if (own_cudss if scaled_block is None else scaled_block) else 0)
    filter_items += [
        (FILTER_PHASE, f'resonance filter: one sparse operator uploaded at a time (the largest: {upload_label})',
         upload_bytes),
        (FILTER_PHASE, f'resonance filter: {blocks} column blocks of {columns} Ritz vectors', blocks * columns
         * vector_bytes)]
    parts['filter'] = tuple(filter_items)
    return parts


def resonance_search_method(*, unknowns, unknowns_text, row_entries, target_wavelength, n_resonances, n_wanted,
                            n_basis, basis_setting, tolerance_setting, tolerance_floor, factorization, general,
                            spectral_map, search, assembled, assembly_work, factor, applied, kept_vectors, shown=(),
                            operator_term='curl_curl', polished=None, field='electric field',
                            formulation=NO_FORMULATION, symmetrizer='') -> SolveMethod:
    """SolveMethod of an eigenfrequency.solve_resonances search with its own factor, mirroring that function's
    branches: unknowns of the operator (unknowns_text: where the field's numbers sit on the mesh, completing 'The
    electric field is ...'; row_entries: stored entries per matrix row), target_wavelength [m], the resonances asked
    for, the eigenpairs wanted and the basis of the first pass, the eigen node's subspace_size / tolerance (0 = auto)
    and the caller's tolerance_floor, the eigen factorization (general: an LU, no symmetric form), spectral_map
    (eigenfrequency.SPECTRAL_MAPS), search = resonance_search_parts (of the same arguments as the booked items), and
    the labels of the memory items the estimate books for the assembly (assembled; assembly_work: its run-time item
    labels), the factor, one operator application (applied), the kept resonance vectors and showing a resonance
    (shown); operator_term None: no TERMS entry for the matrix; polished: the caller's Rayleigh polish (None = an own
    LDL^T's rule below); field: what the unknowns are; formulation: the teaching fields of the equations and the
    matrix (solve_methods_fdfd.Formulation, eigen=True); symmetrizer: what the diagonal D_s of an own LDL^T of D_s A
    holds ('' = A itself is symmetric, or an LU)."""
    mixed = factorization in MIXED_FACTORIZATIONS and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS
    symmetric = factorization in LDLT_FACTORIZATIONS and not general
    if polished is None:   # solve_resonances: polish (a complex A)
        polished = symmetric and (mixed or float(tolerance_floor) > 0.0)
    cayley = spectral_map == 'squared_cayley'
    quotients = cayley or polished
    tolerance = max(float(tolerance_setting), MIXED_ARPACK_TOLERANCE if polished else float(tolerance_floor))
    # tolerance 0: ARPACK's residual test at machine precision (as solve_steps' iterate text)
    stops = (f'pass the residual test at the relative tolerance {tolerance:.3g}' if tolerance > 0.0 else
             'pass the residual test at machine precision')
    tolerance = tolerance or 2.220446049250313e-16
    on_device = factorization in CUDSS_FACTORIZATIONS
    library = factor_label(factorization)
    where = 'on the graphics card' if on_device else 'on the processor'
    kind = 'LDL^T' if symmetric else 'LU'
    krylov_schur = search['basis_on_device'] or device_arnoldi_fits(unknowns, n_basis)
    basis_where = 'on the graphics card' if search['basis_on_device'] else 'on the processor'
    wavelength = f'{float(target_wavelength) * 1e9:.6g} nm'
    # texts: one or two short sentences on what happens to the model, with its numbers; the names are TERMS
    asked = search.get('asked')   # definition_common.searched_text: several shifts ('' = one)
    searched = ('A resonance is a field the matrix only rescales. Asked for: '
                + (asked or f'the {n_resonances} nearest {wavelength}') + '.')
    if int(n_wanted) > int(n_resonances):
        searched += (f' The solver looks for {n_wanted} candidates, because the absorbing layers add false ones that '
                     'are sorted out afterwards.')
    checked = ('The frequency of each candidate is recomputed accurately from its field. ' if quotients else '')
    checked += (f'Candidates with more than {PML_RESONANCE_FRACTION:.0%} of their energy in the absorbing layers are '
                'dropped. ' + ('The fields that several steps found are kept once.' if asked else
                f'If fewer than {n_resonances} are left, the search continues with twice as many candidates '
                f'(at most {MAX_WIDENINGS} times).'))
    last = 'filter'
    # the filter's items: those alive in the eigs phase too from the iteration on, the others in its own phase only
    filter_phases = {}
    for phase, label, _ in search['filter']:
        filter_phases.setdefault(label, set()).add(phase)
    filter_held = tuple(HeldObject(label, until=last, since='iterate' if EIGEN_PHASE in phases else '')
                        for label, phases in filter_phases.items())
    teaching = resonance_teaching(spectral_map)
    steps = (
        MethodStep('assemble', 'Turn the equations into one matrix',
                   f"Maxwell's equations link each of the {int(unknowns):,} unknowns to its neighbours, which gives "
                   f'one large, mostly empty matrix (about {row_entries} entries per row), filled with the material '
                   f'values at {wavelength}.',
                   terms=() if operator_term is None else (operator_term,), creates=tuple(assembled),
                   work=tuple(assembly_work), equation=formulation.matrix, symbols=formulation.matrix_symbols,
                   diagram=formulation.matrix_diagram),
        MethodStep('transform', f'What is searched: {asked}' if asked else
                   f'What is searched: resonances near {wavelength}', searched, role=EIGEN_ROLE,
                   terms=('eigenvector', 'shift_invert') + (('squared_cayley',) if cayley else ()),
                   **teaching['transform']),
        MethodStep('factorise', f"Factorise the matrix {'at each step of the search' if asked else 'once'} ({kind}, "
                   f'{library})',
                   f'The matrix is split into triangular factors {where}, so that every later solve is quick. The '
                   'factors are the largest object of the solve. It is taken a tiny step off the target, so a target '
                   'exactly on a resonance cannot make it singular.'
                   + (' Each step of the search has its own target and frees the factors of the last one; it covers a '
                      'range of frequencies around it, and the next step goes on where that ends.' if asked else '')
                   + (symmetrized_text(symmetrizer) if symmetric and symmetrizer else '')
                   # a polished mixed search: MIXED_EIGS_REFINEMENTS correction per solve, then Rayleigh quotients
                   + (' Each solve is corrected only once, not to double accuracy: the frequencies are recomputed '
                      'in double precision from their fields instead.' if mixed and polished else ''),
                   role=EIGEN_ROLE,
                   terms=('ldlt' if symmetric else 'lu',) + (('nested_dissection',) if on_device else ())
                   + (('mixed_precision',) if mixed else ()),
                   creates=tuple(HeldObject(label, until=last) for label in factor), work=(FACTORISATIONS_ITEM,),
                   **_shifted_factor_teaching(symmetric, symmetrizer if symmetric else ''),
                   diagram='factorisation'),
        MethodStep('iterate', ('Iterate towards the resonances (Krylov-Schur)' if krylov_schur
                               else 'Iterate towards the resonances (Arnoldi)'),
                   'Start from a random field and solve with the factors, again and again '
                   f"({'two solves' if cayley else 'one solve'} per round): each round brings the resonances out more "
                   f'clearly. Up to {n_basis} fields are kept {basis_where} as the basis. It stops when the '
                   f'{n_wanted} candidates {stops}.',
                   role=EIGEN_ROLE, terms=('krylov_schur' if krylov_schur else 'arnoldi',),
                   creates=tuple(HeldObject(label, until=last) for label in (*applied, search['basis'][0])),
                   work=(APPLICATIONS_ITEM,), **teaching['iterate']),
        MethodStep('filter', 'Check the candidates', checked, role=EIGEN_ROLE,
                   terms=(('rayleigh_quotient',) if quotients else ()) + ('pml',),
                   creates=filter_held + (HeldObject(search['eigenvectors'][0], until='fields'),),
                   work=(FILTER_ITEM,), **teaching['filter']),
    ) + ((_low_search_step(symmetric, factor, applied, search),) if cayley and not asked else ()) + (
        MethodStep('fields', 'Write the fields back to the mesh',
                   'The chosen resonance becomes the electric and magnetic field on the mesh: the result you plot. '
                   'Choosing another resonance repeats only this step.',
                   creates=(kept_vectors, *shown),   # to the end: also through a band sweep after it
                   equation=formulation.fields, symbols=formulation.fields_symbols),
    )
    resolved = []
    if not int(basis_setting):
        resolved.append((EIGEN_ROLE, 'subspace_size', f'{n_basis} vectors for the {n_wanted} eigenpairs asked for'))
    if not float(tolerance_setting):
        resolved.append((EIGEN_ROLE, 'tolerance', f'{tolerance:.3g}'
                         + (', then a Rayleigh quotient per eigenvalue' if polished else '')))
    set_up = (f'The {field} is {unknowns_text}: {int(unknowns):,} unknowns. No matrix is built yet: that is '
              'the first step of the study.')
    # a band is searched by further shifts, not by wider passes
    row_bytes = 8 if search['basis_on_device'] and 'complex64' in search['basis'][0] else COMPLEX128_BYTES
    widest = None if search['in_band'] else widest_search(unknowns, n_wanted, n_basis, int(basis_setting),
                                                          search['basis_on_device'], row_bytes)
    return SolveMethod(steps, resolved=tuple(resolved), set_up=set_up, equation=formulation.equation,
                       symbols=formulation.symbols, diagram=formulation.diagram, widest=widest)


def _low_search_step(symmetric, factor, applied, search) -> MethodStep:
    """The second search of a squared-Cayley solve_resonances (eigenfrequency header "Completeness"): the first one's
    factor, basis and filter are freed before it and their memory is taken again (fewer pairs; it widens
    by the same rules)."""
    again = dict.fromkeys((*factor, *applied, search['basis'][0], *(label for _, label, _ in search['filter'])))
    return MethodStep(
        'low_search', 'Only if needed: search once more below the target',
        'Candidates are found by the ratio of their frequency to the target, but listed by the difference, so a '
        'resonance far below the target can be missing although it is nearer than the last one listed. The solver '
        'checks this. Only then it frees the factors, factorises once more at a lower frequency, looks for '
        f'{LOW_SEARCH_PAIRS} candidates there and adds the new ones. The log says down to which frequency the list is '
        'complete.', role=EIGEN_ROLE, terms=('ldlt' if symmetric else 'lu', 'squared_cayley'), again=tuple(again),
        also_work=tuple(item + LOW_SEARCH_SUFFIX for item in (FACTORISATIONS_ITEM, APPLICATIONS_ITEM, FILTER_ITEM,
                                                              PLAN_ITEM)),
        **LOW_SEARCH_TEACHING)


# eigenfrequency._solve_resonances: an own factor is of A + (sigma - k_t^2) M, sigma = k_t^2 (1 + SHIFT_RELATIVE_OFFSET)
# (-(K - sigma M): the same factorisation up to the sign of D), of D_s times it for a symmetrized LDL^T
# (the sphere's and FEM searches' eigs_shifted / eigsh_shifted: EIGSH_SHIFT_RELATIVE_OFFSET); the teaching writes
# sigma = k_t^2 (1 + 10^SHIFT_OFFSET_EXPONENT)
_SHIFT_EXPONENT = SHIFT_OFFSET_EXPONENT
for _offset in (SHIFT_RELATIVE_OFFSET, EIGSH_SHIFT_RELATIVE_OFFSET):
    if not math.isclose(10.0 ** _SHIFT_EXPONENT, _offset):
        raise ValueError(f'the resonance-search equations write the shift offset as 1e{_SHIFT_EXPONENT}, the solver '
                         f'uses {_offset}')
if MIXED_EIGS_REFINEMENTS != 1:   # resonance_search_method, solve_steps.shift_invert_steps(refined_once=True)
    raise ValueError(f'the eigen factor texts say a polished mixed solve is corrected once, the solver takes '
                     f'{MIXED_EIGS_REFINEMENTS} steps')


def _shifted_factor_teaching(symmetric, symmetrizer) -> dict:
    """Teaching fields of the own factor of a resonance search: LDL^T (symmetric; of D_s times the matrix when
    `symmetrizer` names D_s) or LU of K - sigma M."""
    shifted = r'\left( K - \sigma M \right)' if symmetrizer else r'K - \sigma M'
    equation = ((r'D_{s} ' if symmetrizer else '') + shifted + ' &= ' + (r'L D L^{T}' if symmetric else r'L U')
                + rf', \qquad \sigma = k_{{t}}^{{2}} \left( 1 + 10^{{{_SHIFT_EXPONENT}}} \right)')
    symbols = (((r'L', 'lower triangular factor with a unit diagonal'), (r'D', 'diagonal (or small 2 x 2 blocks)'))
               if symmetric else ((r'L, U', 'lower and upper triangular factors'),)) + (
        (r'\sigma', 'the target k_t^2, moved by a relative 1e' + str(_SHIFT_EXPONENT) + ': the same resonances'),) + (
        (symmetrizer_symbol(symmetrizer),) if symmetrizer else ())
    return dict(equation=equation, symbols=symbols)


def own_cudss_search_items(label, unknowns, entries, mixed, symmetric=True) -> list:
    """Pool items of solve_resonances' own cuDSS factor (the EIGEN_ROLE job's): its CSR copies, rhs buffer and row scale
    (cudss_kept_bytes) in EIGEN_PHASE and FILTER_PHASE, one solve's vectors in EIGEN_PHASE only (the filter returns the
    cached blocks first). label: what the copies are of."""
    kept = cudss_kept_bytes(unknowns, entries, mixed, symmetric)
    return solver_items(EIGEN_ROLE, [
        (EIGEN_PHASE, f'cuDSS copies of {label}, rhs buffer, row scale and one solve\'s vectors',
         kept + solve_peak_bytes(unknowns, COMPLEX128_BYTES, mixed)),
        (FILTER_PHASE, f'cuDSS copies of {label}, rhs buffer and row scale (no solve running)', kept)])


def _resonance_search(context, n_resonances, unknowns, own_cudss, filter_entries, basis_per_wanted=0,
                      scaled_block=None, sparse_mass_entries=0, symmetric_search=False, ldlt=None,
                      polished_double=False, real_values=False, *, spectral_map):
    """(host items, transient items, search) of a search for n_resonances on the run backend: resonance_search_items
    and its resonance_search_parts (search, with 'n_wanted' / 'n_basis' / 'asked' / 'in_band' added: what
    resonance_search_method takes) on the sizes of mode_methods.resonance_search_sizes (2 n_resonances + 10 wanted within 1 .. unknowns - 2, the
    Arnoldi basis of the eigen subspace_size, else basis_per_wanted x wanted, else scipy's); real_values passed on;
    symmetric_search (solve_resonances(symmetric=True): A itself complex symmetric, FEM and the BOR FIT operator): the
    filter's lower triangles; ldlt (None = symmetric_search; True also for a symmetrized D A without Bloch phase /
    gyration): the own factor is an LDL^T. Complex64 basis rows by search_single_basis (a polished shift-invert search
    of the solve's spectral_map: a polished_mixed_search or polished_double, the caller's test that the search is
    polished on a double factor too: E2, or a floored complex A of an LDL^T)."""
    n_wanted, n_basis = resonance_search_sizes(context, n_resonances, unknowns, basis_per_wanted)
    ldlt = symmetric_search if ldlt is None else ldlt
    single_basis = search_single_basis(eigen_factorization(context.solvers), unknowns, own_cudss, ldlt,
                                       polished_double, spectral_map=spectral_map)
    arguments = (solver_backend(context.spec), unknowns, n_wanted, n_basis, own_cudss, filter_entries, scaled_block,
                 sparse_mass_entries, symmetric_search, single_basis, symmetric_search, real_values)
    host_items, transient_items = resonance_search_items(*arguments)
    search = {**resonance_search_parts(*arguments), 'n_wanted': n_wanted, 'n_basis': n_basis,
              'asked': searched_text(context), 'in_band': eigen_search(context.spec) == 'band'}
    return host_items, transient_items, search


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


def kept_cudss_items(run_items, transient_items, n_unknowns, entries, mixed, refactorises, *, role,
                     symmetric_known=False):
    """Append a kept (driven) cuDSS factor's pool items, the solver job `role`'s: its copies (run), one solve
    (CUDSS_SOLVE_PHASE) and, when it refactorises on the planned pattern, its index maps (run) and refresh peak
    (REFACTOR_PHASE); symmetric_known: a symmetric host operator refactorised with symmetric_known (em3d fem3d), whose
    refreshes take the fused route (no symmetry check: direct_estimates.fused_index_map_bytes /
    fused_refresh_peak_bytes)."""
    run_items.append((solver_item(role, 'cuDSS operator copies, rhs buffer and row scale'),
                      cudss_kept_bytes(n_unknowns, entries, mixed)))
    transient_items.append((CUDSS_SOLVE_PHASE, solver_item(role, 'cuDSS solve vectors (one solve or probe)'),
                            solve_peak_bytes(n_unknowns, COMPLEX128_BYTES, mixed)))
    if refactorises:
        maps = (fused_index_map_bytes(n_unknowns, entries) if symmetric_known else
                index_map_bytes(n_unknowns, entries))
        peak = (fused_refresh_peak_bytes(entries, n_unknowns, COMPLEX128_BYTES, mixed) if symmetric_known else
                refresh_peak_bytes(entries, n_unknowns=n_unknowns, mixed=mixed))
        run_items.append((solver_item(role, 'cuDSS index maps of the refactorisations'), maps))
        transient_items.append((REFACTOR_PHASE, solver_item(role, 'cuDSS refactorisation on the planned pattern '
                                                                  '(refresh peak)'), peak))


def eigen_mixed(factorization, unknowns) -> bool:
    """Whether an eigen runtime's own cuDSS factor of `unknowns` rows is mixed (ArpackShiftInvertSolver.factorization_for:
    a cudss_mixed request below MIXED_EIGEN_MIN_UNKNOWNS factors in double)."""
    return factorization == 'cudss_mixed' and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS


def search_single_basis(factorization, unknowns, own_cudss, ldlt, polished_double=False, *, spectral_map) -> bool:
    """Whether solve_resonances keeps a complex64 Krylov basis (eigenfrequency.single_basis_search: a polished search
    on the shift-invert map, never squared_cayley): polished when polished_double (the caller's test of a polish on a
    double factor too: E2, a floored complex A of an LDL^T), else an own cuDSS factor (own_cudss) that is a mixed LDL^T
    (ldlt; polished_mixed_search). The memory items (_resonance_search) and the eigen role's time recipe read it."""
    polished = bool(polished_double) or bool(own_cudss and polished_mixed_search(factorization, unknowns, symmetric=ldlt))
    return single_basis_search(polished, spectral_map)


def polished_mixed_search(factorization, unknowns, symmetric=True) -> bool:
    """Whether solve_resonances on its own cuDSS factor polishes a mixed LDL^T (refine) and so keeps a complex64 Krylov
    basis (eigs_device single_basis): eigen_mixed and a symmetric pencil (an LU is never polished)."""
    return bool(symmetric) and eigen_mixed(factorization, unknowns)


def host_factorization(solvers, eigen, unknowns=None, symmetric=True, backend=None) -> str:
    """Factorization of a host-matrix FD physics (FDFD on triangles, conical, BOR): the eigen one when eigen-solved
    (an 'auto' as the run decides it for this many unknowns: eigen_factorization), else the cuDSS / MUMPS / PARDISO
    linear back end (with the study's backend and unknowns a cpu 'auto' as the run decides it), else 'superlu'."""
    from ...solvers.sparse_direct import expected_back_end   # numpy only at module level
    if eigen:
        return eigen_factorization(solvers, unknowns, symmetric)
    resolved = (solvers or {}).get('linear')
    name = None if resolved is None else resolved.values.get('back_end')
    if name is not None:
        name = expected_back_end(name, backend or 'gpu', unknowns)
    return name if name in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS else 'superlu'


def host_factor_items(name, superlu_label, fill, unknowns, entries, symmetric=True, eigen=False, *, role,
                      complex_values=True) -> list:
    """Host items of a factor of `fill` counted entries in one triangle (direct_estimates): [(superlu_label,
    core.memory_estimate.superlu_host_bytes)] unless `name` (the resolved back end or eigen factorization) is a
    host_direct one; then the MUMPS / PARDISO factor x
    host_direct.superlu_bytes_scale (symmetric: an LDL^T of D A / of the complex symmetric pencil; complex64 values when
    mixed, an eigen mixed request below MIXED_EIGEN_MIN_UNKNOWNS factors in double) + its solver copies
    and the library's index arrays (host_direct.solver_host_bytes). role: the solver job holding the
    factor (solver_item tag), None when no one job does (left untagged)."""
    return _tagged(role, _host_factor_items(name, superlu_label, fill, unknowns, entries, symmetric, eigen,
                                            complex_values))


def vector_fem_fill(mesh, order) -> float:
    """Counted factor entries of one triangle of the [e_t; e_z] operator: edge and Lagrange elements on one mesh."""
    from .fem_modes import estimated_transverse_unknowns, estimated_unknowns
    n_elements, n_edges = int(mesh.n_elements), int(mesh.n_edges)
    transverse = estimated_transverse_unknowns(n_elements, n_edges, order)
    axial = estimated_unknowns(n_elements, n_edges, int(mesh.n_nodes), order) - transverse
    return joined_entries(mesh_factor_entries(mesh, order, transverse, element='nedelec'),
                          mesh_factor_entries(mesh, order, axial))


def _tagged(role, items) -> list:
    """items tagged as the solver job `role`'s (core.memory_estimate.solver_items), unchanged for role None."""
    return list(items) if role is None else solver_items(role, items)


def _host_factor_items(name, superlu_label, fill, unknowns, entries, symmetric, eigen, complex_values) -> list:
    if name not in HOST_DIRECT_FACTORIZATIONS:
        return [(superlu_label, superlu_host_bytes(fill, unknowns, entries, complex_values))]
    if eigen and host_direct_precision(name) == 'mixed' and int(unknowns) < MIXED_EIGEN_MIN_UNKNOWNS:
        name = name.removesuffix('_mixed')   # ArpackShiftInvertSolver.factorization_for (S5c)
    mixed = host_direct_precision(name) == 'mixed'
    library, kind = factor_label(name), 'LDL^T' if symmetric else 'LU'
    superlu_bytes = host_counted_lu_bytes(fill, unknowns)
    counted = 'counted on the built mesh' if 'built mesh' in superlu_label else 'counted nested dissection'
    return [(f"{library} {kind} factor ({'complex64' if mixed else 'complex128'}, {counted})",
             int(superlu_bytes * superlu_bytes_scale(name, symmetric=symmetric, complex_values=True))),
            (f'{library} solver copies (equilibrated operator, row scale; mixed: GMRES vectors)',
             solver_host_bytes(unknowns, entries, complex_values=True, mixed=mixed, symmetric=symmetric,
                               library=name))]


def later_factorisations(context) -> bool:
    """Whether the study factorises the operator again after its first solve (refactorize on the planned pattern):
    more than one study wavelength, an optimization, a time-dependent study or a reused sweep build (also seen from
    one value's build)."""
    study = context.spec.study
    if reused_sweep(context.spec) is not None:
        return True
    if study.type == FREQUENCY_DOMAIN_STUDY:
        return _harmonic_wavelength_count(context) > 1
    return study.type in (OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY)


def _off_diagonal_sets(context) -> tuple:
    """(eps_xy, gyration_z) of an em_fdfd_hz physics: whether a material sets eps_xy or a coupling writes eps_xy_update,
    and whether a material sets gyration_z (either gives the assembly face couplings: HarmonicSystem.off_diagonal)."""
    def writes_xy(coupling):
        if not (coupling.enabled and coupling.type in _OFF_DIAGONAL_WRITERS
                and coupling.target == context.physics_spec.name):
            return False
        needed = _OFF_DIAGONAL_WRITERS[coupling.type]
        return needed is None or any(context.material_sets(name) for name in needed)
    off_diagonal = context.material_sets('eps_xy') or any(writes_xy(coupling) for coupling in context.spec.couplings)
    return bool(off_diagonal), bool(context.material_sets(GYRATION_Z))


def _off_diagonal_items(context, n_cells, sparse_row):
    """em_fdfd_hz with eps_xy (a material sets it or a coupling writes eps_xy_update) or a material gyration_z: (run
    items, host items) of the coupled change array (eps_xy) / the assembled gyration, the two face couplings, the 4
    extra operator entries per row and the larger factor."""
    off_diagonal, gyrotropic = _off_diagonal_sets(context)   # gyration_z, magneto-optic: eta_xy != eta_yx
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
    # the counted fill holds for 9 points as for 5; superlu_host_bytes' copies and sort keys of the added entries
    host_items = [('factor copies of the eps_xy entries', 4 * _FACTOR_ENTRY_COPIES * n_cells)]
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
    axis per CPML side and field set (boundaries.CPMLSided; a mirror face's padding is its ghost cell, no layer)."""
    sides = mesh.npml_sides
    total = 0
    for side, npml in sides.items():
        if settings_values.get(f'bc_{side}', 'cpml') != 'cpml':
            continue
        other_axis = int(mesh.ny) if side.startswith('x') else int(mesh.nx)
        total += 2 * int(npml) * other_axis * value_bytes
    return total


def _pole_regions(context, axes):
    """[(box cells, recorded poles, drude components, lorentz components)] of the material regions with poles for a
    solver with E components along `axes`: a pole of every axis has the states of all of them, one of a single axis
    (AxisPole) those of its own."""
    regions = [(region.box_cells, region.poles_on('drude', axes) + region.poles_on('lorentz', axes),
                region.pole_components('drude', axes), region.pole_components('lorentz', axes))
               for region in context.material_regions]
    return [region for region in regions if region[1]]


# features that rewrite sigma_e at run time (the FDTD engines then keep a per-cell ca)
_SIGMA_E_FEATURES = frozenset({'phase_change_medium'})


def fdtd_coefficient_arrays(polarization, context, nonlinear=False) -> int:
    """Full-grid coefficient arrays of the 2D FDTD engines (fdtd_2d_base "Coefficient storage"): cb (hz cb_x, cb_y)
    always; ca (hz ca_x, ca_y) per cell when a material sets sigma_e (an expression counts) or a feature rewrites it,
    else the uniform 1; da / db per cell when a material sets mu_r != 1 or sigma_m, else one value; hz eps_x / eps_y
    only with a nonlinear medium."""
    faces = 1 if polarization == 'ez' else 2
    count = faces
    if context.material_sets('sigma_e') or any(feature.enabled and feature.type in _SIGMA_E_FEATURES
                                                for feature in context.physics_spec.features):
        count += faces
    if context.material_sets('mu_r', default=1) or context.material_sets('sigma_m'):
        count += 2
    if nonlinear and polarization == 'hz':
        count += 2
    return count


def fdtd_memory_estimate(polarization):
    """PhysicsType.memory_estimate of em_fdtd_<polarization> (fdtd_ez_2d / fdtd_hz_2d, fdtd_2d_base, boundaries): the
    field-side arrays (fields, coefficients, CPML psi, pole buffers, jz_total, hz pole power totals) in the resolved
    stepper precision (float32 single, float64 double); q_accum, PEC keeps and masks stay float32 / bool."""
    def estimate(settings_values, mesh, context):
        n_cells = int(mesh.n_cells)
        double = resolved_stepper_precision(context.solvers) == 'double'
        real_bytes, real_name = (FLOAT64_BYTES, 'float64') if double else (FLOAT32_BYTES, 'float32')
        regions = _pole_regions(context, 'z' if polarization == 'ez' else 'xy')
        any_drude = any(drude for _, _, drude, _ in regions)
        q_accum = bool(settings_values.get('track_absorption')) or _q_accum_referenced(
            context.spec, context.physics_spec.name, context.registry)
        # C5 nonlinear_medium (its own arrays: the feature estimator): hz keeps its own cell mask and (accumulating)
        # face power totals beside the poles' (fdtd_hz_2d) and needs the face eps
        nonlinear = any(feature.enabled and feature.type == 'nonlinear_medium'
                        for feature in context.physics_spec.features)
        n_coefficients = fdtd_coefficient_arrays(polarization, context, nonlinear)
        items = [(f'{FDTD_FIELDS_ITEM} (3 x {real_name})', 3 * real_bytes * n_cells),
                 (f'{FDTD_COEFFICIENTS_ITEM} ({n_coefficients} x {real_name})',
                  n_coefficients * real_bytes * n_cells),
                 (FDTD_CPML_ITEM, _cpml_psi_bytes(mesh, settings_values, real_bytes))]
        # hz loss split: one bool cell mask and (accumulating) two full-grid face power totals per kind present (pole
        # dissipation, nonlinear TPA / FCA power: fdtd_hz_2d _pole_cell / _nonlinear_cell)
        hz_power_kinds = int(bool(regions)) + int(nonlinear) if polarization == 'hz' else 0
        if q_accum:   # float32 q_accum (+ the hz face power totals)
            power_totals = 2 * hz_power_kinds
            items.append((f'absorption accumulator (float32 + {power_totals} x {real_name})',
                          (FLOAT32_BYTES + power_totals * real_bytes) * n_cells))
        pole_bytes = 0
        for box_cells, n_poles, drude, lorentz in regions:   # pole x component pairs
            masks = n_poles * BOOL_BYTES * box_cells   # dispersive_regions cropped masks
            if polarization == 'ez':   # drive + j per Drude, drive + p + dp per Lorentz, on the box
                pole_bytes += masks + (2 * drude + 3 * lorentz) * real_bytes * box_cells
            else:   # two face sets: shared weights, j per Drude, p + dp per Lorentz
                pole_bytes += masks + (2 + drude + 2 * lorentz) * real_bytes * box_cells
        # ez jz_total: on the union bounding box of the Drude regions (fdtd_ez_2d _drude_box)
        jz_total_cells = _drude_box_cells(context, n_cells) if polarization == 'ez' and any_drude else 0
        pole_bytes += real_bytes * jz_total_cells
        if polarization == 'hz' and regions:
            pole_bytes += BOOL_BYTES * n_cells   # pole cell mask of the loss split
        items.append(('dispersive poles', pole_bytes))
        if polarization == 'hz' and nonlinear:   # the medium's own cell mask of the loss split (add_nonlinear)
            items.append(('nonlinear medium cell mask (bool, loss split)', BOOL_BYTES * n_cells))
        if bloch_active_axes(settings_values):   # Bloch k != 0: imaginary fields, CPML psi and pole buffers
            imaginary_pole_bytes = sum((drude + 2 * lorentz) * real_bytes * box_cells
                                       for box_cells, _, drude, lorentz in regions)
            imaginary_pole_bytes += real_bytes * jz_total_cells   # imaginary jz_total
            items.append((FDTD_BLOCH_ITEM, 3 * real_bytes * n_cells
                          + _cpml_psi_bytes(mesh, settings_values, real_bytes) + imaginary_pole_bytes))
        trace_items, run_items, host_items = _point_trace_items(context, mesh)
        traces = ([label for label, _ in run_items], [label for label, _ in host_items])   # the solve method's
        transient_items, absorption, harmonic = [], ('', ''), ''
        if q_accum:   # fdtd_2d_base: reset_q_accum parks last_q_accum on the host (pinned on the gpu, lazy);
            # take_absorbed_power returns a new array (+ the uploaded last window at the end-of-run merge)
            absorption = ('last absorption window (last_q_accum, float32, pinned)',
                          'mean power density of one transfer and the merged last window (2 x float32)')
            host_items = list(host_items) + [(absorption[0], FLOAT32_BYTES * n_cells)]
            transient_items.append(('absorbed power transfer', absorption[1], 2 * FLOAT32_BYTES * n_cells))
        n_wavelengths = _harmonic_wavelength_count(context)
        if n_wavelengths:   # harmonic_fdtd.HarmonicAccumulator (attach_harmonic in the study): a window DFTMonitor
            n_spectra = _DFT_SPECTRA[polarization]
            harmonic = f'harmonic accumulators ({n_spectra} x {n_wavelengths} wavelengths x complex64)'
            spectrum_values = n_spectra * window_cell_count(mesh)
            if polarization == 'hz':   # raw E faces (face_samples): one more face column (E_x) / row (E_y)
                sides = mesh.npml_sides
                spectrum_values += (int(mesh.nx) - sides['x_lo'] - sides['x_hi']
                                    + int(mesh.ny) - sides['y_lo'] - sides['y_hi'])
            run_items.append((harmonic, n_wavelengths * COMPLEX64_BYTES * spectrum_values))
            batch = box_dft_batch_bytes(n_wavelengths, spectrum_values * (2 if bloch_active_axes(settings_values)
                                                                          else 1))
            if batch:   # monitors._BoxDFTBatch: float32 sample ring, phases, one flush chunk
                run_items.append(('harmonic sample batch (float32 ring, phases, flush chunk)', batch))
        method = fdtd_solve_method(
            context, settings_values, mesh, study_values=_study_values(context), step_item=YEE_2D_STEP_ITEM,
            coefficients_text='computes the update coefficients of every cell from its materials', traces=traces,
            absorption=absorption, harmonic=harmonic, poles=bool(regions),
            bloch=bool(bloch_active_axes(settings_values)))
        # finalize's float32 Courant check (requirement, ratio; hz min(eps)) and two pole weight temporaries (field
        # dtype: the cell weight and its face average); the coefficient layout checks reduce without temporaries
        build_extra = (3 * FLOAT32_BYTES + 2 * real_bytes) * n_cells
        parked = fdtd_parked_material_arrays(polarization, context.spec, context.registry, context.physics_spec,
                                             context.parameters)
        if parked:   # EMPhysics(park_arrays=): on the device through the material painting, on the host from create
            build_extra, extra_items = _parked_fdtd_items(polarization, parked, context, mesh, build_extra,
                                                          3 * real_bytes * n_cells, q_accum)
            items += extra_items
            host_items = list(host_items) + [(f"material arrays parked on the host ({', '.join(parked)}, float32)",
                                              FLOAT32_BYTES * len(parked) * n_cells)]
            window_arrays = [name for name in (*PERMITTIVITY_ARRAYS[polarization], 'mu_r') if name in parked]
            if n_wavelengths and window_arrays:   # the pulse's energy check uploads their windows per chunk
                transient_items.append(('harmonic energy check', f"parked {', '.join(window_arrays)} window uploads "
                                        '(float32)', FLOAT32_BYTES * len(window_arrays) * window_cell_count(mesh)))
        return MemoryEstimate.from_items(items + trace_items, build_extra=build_extra, host_items=host_items,
                                         run_items=run_items, transient_items=transient_items, methods=(method,))
    return estimate


def _parked_fdtd_items(polarization, parked, context, mesh, build_extra, field_bytes, q_accum):
    """(build extra, kept items) of em_fdtd_<polarization> with the MaterialGrid arrays `parked` on the host
    (fdtd_2d_base readers): the Courant check's device copies of a varying parked eps_r (ez, any eps counts: poles
    write their background) / mu_r on top of its temporaries, the painted arrays before the fields exist, the hz E
    rebuild's whole-array uploads (the subpixel gathers upload one array at a time after it), the x-row block uploads
    (ez E, both H); kept while accumulating: ez's sigma_e copy on the conducting cells' box (the ohmic loss), hz's on
    the loss box (the conducting and dispersive cells' box: q_accum_hz)."""
    n_cells = int(mesh.n_cells)
    copies = int(polarization == 'ez' and 'eps_r' in parked)
    copies += int('mu_r' in parked and context.material_sets('mu_r', default=1))
    rebuild_uploads = (sum(1 for name in ('eps_xx', 'eps_yy', 'sigma_e') if name in parked)
                       if polarization == 'hz' else 0)
    build_extra = max(build_extra + FLOAT32_BYTES * copies * n_cells,
                      FLOAT32_BYTES * len(parked) * n_cells - field_bytes,
                      FLOAT32_BYTES * max(rebuild_uploads, 1) * n_cells,
                      FLOAT32_BYTES * len(parked) * min(n_cells, PARKED_BLOCK_CELLS))
    items = []
    if q_accum and 'sigma_e' in parked:
        if polarization == 'ez' and context.material_sets('sigma_e'):
            items.append(('sigma_e copy on the box of the conducting cells (float32, ohmic loss)',
                          FLOAT32_BYTES * _property_box_cells(context, 'sigma_e', n_cells)))
        elif polarization == 'hz':   # the poles' faces grow the box by a cell: not booked
            items.append(('sigma_e copy on the loss box (float32, q_accum_hz)',
                          FLOAT32_BYTES * _property_box_cells(context, 'sigma_e', n_cells, with_poles=True)))
    return build_extra, items


def _property_box_cells(context, property_name, n_cells, with_poles=False):
    """Full-grid cells of the union bounding box of the material regions setting property_name to a non-zero value
    (with_poles: and of those with a dispersion pole; n_cells when a region's box does not resolve; 0 without such a
    region)."""
    from ...materials import effective_material_data   # lazy: materials imports physics.em
    bounds = None
    regions = {region.name: region for region in context.material_regions}
    if with_poles:
        for region in context.material_regions:
            if region.has_poles:
                if not region.box_bounds:
                    return n_cells
                bounds = _union_bounds(bounds, region.box_bounds)
    for material in context.spec.materials:
        try:
            properties, _ = effective_material_data(material.library, material.properties, material.dispersion)
        except (ValueError, TypeError):   # reported by validate
            continue
        value = properties.get(property_name)
        if value is None or (isinstance(value, (int, float)) and value == 0):
            continue
        region = regions.get(material.name)
        if region is None or not region.box_bounds:
            return n_cells
        bounds = _union_bounds(bounds, region.box_bounds)
    return _bounds_cells(bounds, n_cells)


def _drude_box_cells(context, n_cells):
    """Full-grid cells of the union bounding box of the material regions with a Drude pole (n_cells when a region's
    box does not resolve; 0 without such a region)."""
    bounds = None
    for region in context.material_regions:
        if region.pole_components('drude', 'z'):   # E_z
            if not region.box_bounds:
                return n_cells
            bounds = _union_bounds(bounds, region.box_bounds)
    return _bounds_cells(bounds, n_cells)


def _union_bounds(bounds, other):
    """Per-axis (first, last) union of two MaterialRegionInfo.box_bounds (bounds None: other)."""
    return other if bounds is None else tuple((min(a[0], b[0]), max(a[1], b[1])) for a, b in zip(bounds, other))


def _bounds_cells(bounds, n_cells):
    """Cells of per-axis (first, last) bounds, at most n_cells; 0 for None."""
    if bounds is None:
        return 0
    return min(n_cells, math.prod(last - first + 1 for first, last in bounds))


def fdfd_memory_estimate(polarization):
    """PhysicsType.memory_estimate of em_fdfd_<polarization> (solvers/fdfd_2d, harmonic, operators; the resolved
    sparse_direct back end of context.solvers): the system and solution are run items (an eigen search on the gpu:
    the system an ASSEMBLY_PHASE item, parked during the search), its assembly an ASSEMBLY_PHASE item; a cuDSS factor
    is external (an adjoint solve on a Bloch-phase LU refactorises it into the transpose's, one LU; with eps_xy a
    second LU is booked). Triangles: _fdfd_fem_memory_estimate."""
    def estimate(settings_values, mesh, context):
        if mesh.kind == TRIANGLE_MESH:
            return _fdfd_fem_memory_estimate(settings_values, mesh, context)
        n_cells = int(mesh.n_cells)
        sparse_row = INT32_BYTES   # CSR indptr entry per row
        gpu = solver_backend(context.spec) == 'gpu'
        # complex128 face weights and the float32 Im(cell eps) on the run backend; cell eps, cell mu (hz: and the
        # E-face eps) on the host
        n_host_arrays = FDFD_HOST_SYSTEM_ARRAYS[polarization]
        n_loss_arrays = FDFD_LOSS_ARRAYS[polarization]
        n_system_arrays = (4 if polarization == 'ez' else 7) - n_host_arrays
        items = [('state re / im / q_abs (3 x float32)', 3 * FLOAT32_BYTES * n_cells),
                 ('dispersive pole masks', sum(
                     n_poles * BOOL_BYTES * box_cells for box_cells, n_poles, _, _ in _pole_regions(
                         context, 'z' if polarization == 'ez' else 'xy')))]
        solution_bytes = 3 * COMPLEX128_BYTES * n_cells
        solution_item = ('solution and face fields (3 x complex128)', solution_bytes)
        run_items = [solution_item]
        # the device HarmonicSystem: run items, or ASSEMBLY_PHASE items where the eigen search parks it; the plan's
        # terms and the Yee entry maps wait on the host between assemblies on the gpu (operators._ParkedInt32)
        parked_bytes = (_FDFD_PLAN_TERM_BYTES + _YEE_ENTRY_MAP_BYTES + _YEE_E_PATTERN_BYTES) * n_cells
        # the systems keep dx_h / dy_h as CSR, dx_e / dy_e matrix-free (fdfd_2d._drop_e_operators: O(nx + ny)); the
        # e CSR values live in the assembly, their indices on the kept host patterns (cpu) or views of the uploaded
        # park, held by them through the assembly (gpu: entry maps + e patterns)
        assembly_only = _YEE_E_CSR_BYTES - _YEE_E_PATTERN_BYTES
        if gpu:
            assembly_only += _YEE_ENTRY_MAP_BYTES + _YEE_E_PATTERN_BYTES
        system_items = [('Yee operators (dx_h, dy_h sparse complex128; dx_e, dy_e matrix-free)',
                         2 * (2 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells),
                        ('kept Helmholtz pattern (int32; polar grids have none)', _FDFD_PLAN_PATTERN_BYTES * n_cells),
                        ('Helmholtz operator (sparse complex128)',
                         (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells),
                        (f'system arrays ({n_system_arrays} x complex128)',
                         n_system_arrays * COMPLEX128_BYTES * n_cells),
                        (f'Im(cell eps) of q_abs ({n_loss_arrays} x float32)', n_loss_arrays * FLOAT32_BYTES * n_cells)]
        if not gpu:
            system_items.append(('kept Helmholtz term plan, Yee kron entry maps and e patterns (int32)', parked_bytes))
        # the solve method's labels per step (_fdfd_method): factor, one solve, a transposed (adjoint) factor
        factor_labels, solve_labels, adjoint_labels, eigen_parts = [], [], [], None
        # _assemble: the old system is dropped first; a single solve assembles before its solution and factor exist
        assembly_bytes = (_FDFD_ASSEMBLY_BYTES['gpu' if gpu else 'cpu'] + assembly_only) * n_cells
        single_solve = not later_factorisations(context)
        later_bytes = solution_bytes   # run items made after a single solve's assembly
        transient_items = []
        external_items, external_extra = [], 0
        host_items = []
        off_diagonal_run, off_diagonal_host = (_off_diagonal_items(context, n_cells, sparse_row)
                                               if polarization == 'hz' else ([], []))
        entries = (9 if off_diagonal_run else 5) * n_cells   # eps_xy: 4 more entries per row
        line_block_items, line_block_room = _line_block_run_items(settings_values, mesh, context, polarization)
        operator_copy = (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells
        back_end = linear_back_end_at(context, n_cells)
        superlu_host = False   # host items with a SuperLU factor: the eps_xy fill below adds to them
        eigen = eigen_solved(context.spec, context.physics_spec.name)
        # fdfd_2d._park_device_system: on the gpu without a line_block solver the eigen search frees the device system
        # (and its eps_xy couplings) and reassembles it afterwards, so it is alive only around the assemblies
        parked = eigen and solver_backend(context.spec) == 'gpu' and not line_block_items
        if eigen:   # no driven solve: the shift-invert factor instead
            # the search rule the eigen time recipe and the solve method read too (own_cudss: not line_block_items)
            _, ldlt, polished_double = fdfd_eigen_search_flags(settings_values, context, polarization, n_cells)
            host_items, eigen_transient, external_items, external_extra, eigen_parts = _eigen_items(
                context, n_cells, sparse_row, superlu=not line_block_items, ldlt=ldlt, polished_double=polished_double)
            eigen_parts['polished_double'] = polished_double
            superlu_host = not line_block_items and eigen_factorization(context.solvers) not in CUDSS_FACTORIZATIONS
            transient_items += eigen_transient
            run_items += line_block_items
        elif back_end in HOST_FACTOR_BACK_ENDS:
            # MUMPS / PARDISO: the LDL^T of D A (an LU with a Bloch phase or gyration_z), recyclable like SuperLU (one
            # kept factor)
            host_items = [*host_factor_items(back_end, 'SuperLU L + U factors (counted)',
                                             grid_fill(n_cells, back_end), n_cells, entries,
                                             symmetric=not fdfd_general_lu(settings_values, context, polarization),
                                             role='linear'),
                          ('host operator copy', operator_copy)]
            factor_labels = [label for label, _ in host_items]
            superlu_host = True
        elif back_end in CUDSS_BACK_ENDS:   # kept between solves (_factorization, _cudss_previous)
            mixed = back_end == 'cudss_mixed'
            # no symmetrizer with a Bloch phase or gyration_z: an LU, and an adjoint solve its transpose's LU; with
            # eps_xy alone D A passes the asymmetry check (an LDL^T, one plan: em_fdfd_adjoint_cpu_gpu xy runs, 2026-11)
            general = fdfd_general_lu(settings_values, context, polarization)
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
            adjoint_lu = general and has_adjoint_objective(context)
            if adjoint_lu and off_diagonal_run:   # _transposed_solve: the eps_xy pattern may differ from its transpose:
                transposed_kept = cudss_kept_bytes(n_cells, entries, mixed, symmetric=False)   # a second LU (upper
                transposed_item = (solver_item('linear', 'cuDSS operator copies of the transposed (adjoint) LU'),
                                   transposed_kept)   # figure)
                run_items.append(transposed_item)
                later_bytes += transposed_kept
                transposed, _ = cudss_factor_items('the transposed operator (adjoint)', n_cells, entries, mixed=mixed,
                                                   general=True, role='linear')
                external_items += transposed
                adjoint_labels = [transposed_item[0]] + [label for label, _ in transposed]
            # else the 5-point Bloch pattern is its transpose's: the adjoint refactorises the one LU in place
            if not single_solve or (adjoint_lu and not off_diagonal_run):   # a refactorisation on the planned pattern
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
        reduced = _reduced_sweep_bytes(context, n_cells)
        if not eigen:   # fdfd_2d._solve builds the rhs after the factorisation: alive with the solve only
            rhs_item = (CUDSS_SOLVE_PHASE if back_end in CUDSS_BACK_ENDS else SOLVE_PHASE,
                        'driven rhs (complex128, built after the factorisation)', COMPLEX128_BYTES * n_cells)
            transient_items.append(rhs_item)
            solve_labels = solve_labels + [HeldObject(rhs_item[1], until='solve')]
            if reduced is not None and back_end in CUDSS_BACK_ENDS:
                # except in a reduced sweep: it factorises lazily (_solve_linear) where the basis misses, beside the
                # rhs, so the cuDSS refactorisation peak holds it too (a host factor's peak is on the host; a line
                # block is room-sized at run time)
                lazy_rhs_item = (REFACTOR_PHASE, 'driven rhs beside the lazy factorisation of the reduced sweep '
                                                 '(complex128)', COMPLEX128_BYTES * n_cells)
                transient_items.append(lazy_rhs_item)
                factor_labels = factor_labels + [HeldObject(lazy_rhs_item[1], until='factorise')]
        if parked:   # all but the physics' own eps_xy change array live on the system
            system_items += [item for item in off_diagonal_run if not item[0].startswith('eps_xy coupled change')]
            run_items += [item for item in off_diagonal_run if item[0].startswith('eps_xy coupled change')]
            parked_system = [(ASSEMBLY_PHASE, f'{label} (freed during the eigen search)', size)
                             for label, size in system_items]
            transient_items += parked_system
            system_labels = [HeldObject(label, until='assemble') for _, label, _ in parked_system]
        else:
            run_items += system_items + off_diagonal_run
            system_labels = [label for label, _ in system_items + off_diagonal_run]
        external_transient_items, band_steps = [], ()
        if eigen:   # fdfd_2d.bloch_pencil: the eigen role's own LU, also with a line_block solver
            # an 'auto' is decided by the first own factor: the resonance solve's, or with line_block the sweep's LU
            sweep_factorization = (eigen_factorization(context.solvers, n_cells, symmetric=False) if line_block_items
                                   else eigen_parts['factorization'])

            def full_solve(modes):
                nonlocal external_extra
                host, transient, external, extra, _ = _eigen_items(context, n_cells, sparse_row, ldlt=False,
                                                                   n_resonances=modes, general=True,
                                                                   factorization=sweep_factorization)
                external_extra = max(external_extra, extra)
                return host, transient, external
            band_host, band_transient, external_transient_items, band_steps = band_sweep_items(
                context, n_cells, entries, full_solve, (host_items, external_items), eigen_parts['kept'],
                sweep_factorization, system_items if parked else ())
            host_items += band_host
            transient_items += band_transient
        host_items += off_diagonal_host if superlu_host else []
        host_label = 'cell eps, cell mu' if polarization == 'ez' else 'cell eps_xx / eps_yy, cell mu, E-face eps'
        host_system_item = (f'system arrays on the host ({n_host_arrays} x complex128: {host_label})',
                            n_host_arrays * COMPLEX128_BYTES * n_cells)
        host_items.append(host_system_item)
        system_labels.append(host_system_item[0])
        if gpu:
            host_items.append(('Helmholtz term plan, Yee kron entry maps and e patterns (int32, pinned between '
                               'assemblies)', parked_bytes))
            system_labels.append(host_items[-1][0])
        # brillouin_scattering scan solves (fdfd_2d solve_moved_beam: the rhs alone, a focused beam's TFSF rows are
        # line-sized (focused_beam_memory_estimate); drive_fields beside the moved solution: ez one window copy of it
        # on its way to the host and the float32 subpixel deltas (the cell eps are host arrays of the system: no
        # complex128 device copy), booked as 2 vectors; hz the 2 face arrays of face_fields (+ the 2 eps_xy coupling
        # products) and one window copy with the lower edge face on its way to the host)
        drive_vectors = 2 if polarization == 'ez' else (5 if off_diagonal_run else 3)
        drive_host, drive_transient = brillouin_drive_items(
            context, n_cells, window_cell_count(mesh), 1 if polarization == 'ez' else 2,
            solve_vector_bytes=(solve_peak_bytes(n_cells, COMPLEX128_BYTES, back_end == 'cudss_mixed')
                                if back_end in CUDSS_BACK_ENDS else 0),
            rhs_vectors=1, drive_field_vectors=drive_vectors)
        host_items += drive_host
        transient_items += drive_transient
        assembly_item = (ASSEMBLY_PHASE, 'Helmholtz assembly (term plan build sort / term buffer)'
                         + (' before the solution and factor exist' if single_solve else ''),
                         phase_before_items(assembly_bytes, later_bytes if single_solve else 0))
        transient_items.append(assembly_item)
        search_items = (retune_items(context, mesh, n_cells)
                        if context.physics_spec.type == f'em_fdfd_{polarization}' else [])   # nlfd books its own
        run_items += search_items   # held over the trial solves
        solve_labels = solve_labels + [HeldObject(label, until='solve') for label, _ in search_items]
        reduced_labels = []
        if reduced is not None:   # solvers.reduced_basis: kept columns, and per tried wavelength A V, Q, R, vectors
            basis_item = ('reduced wavelength sweep basis (complex128 columns)', reduced['basis'])
            tries_item = (_REDUCED_PHASE, 'reduced solve temporaries (A V, Q: complex128)', reduced['solve'])
            run_items.append(basis_item)
            transient_items.append(tries_item)
            reduced_labels = [basis_item[0], HeldObject(tries_item[1], until='reduced')]
        methods = ()
        if context.physics_spec.type == f'em_fdfd_{polarization}' and not line_block_items:   # nlfd reuses it: none
            labels = {'system': system_labels,
                      'assembly': HeldObject(assembly_item[1], until='assemble'), 'solution': solution_item[0],
                      'factor': factor_labels + ([label for label, _ in off_diagonal_host] if superlu_host else []),
                      'solve': solve_labels, 'adjoint': adjoint_labels, 'reduced': reduced_labels,
                      'scan': [label for label, _ in drive_host]
                      + [HeldObject(label, until='scan') for _, label, _ in drive_transient]}
            method = _fdfd_method(settings_values, context, polarization, n_cells, entries // n_cells, back_end,
                                  labels, eigen_parts)
            methods = () if method is None else (replace(method, steps=method.steps + band_steps),)
        return MemoryEstimate.from_items(items, host_items=host_items, run_items=run_items,
                                         transient_items=transient_items, external_items=external_items,
                                         external_extra=external_extra, methods=methods, room_sized=line_block_room,
                                         external_transient_items=external_transient_items)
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
    general = fdfd_general_lu(settings_values, context, polarization)
    polar = context.mesh.domain_map is not None
    assembled = labels['system'] + [labels['assembly']]
    if eigen_parts is not None:
        factorization = eigen_parts['factorization']
        symmetric = factorization in LDLT_FACTORIZATIONS and not general
        mixed = eigen_mixed(factorization, n_cells)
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
            shown=(labels['solution'],), operator_term=None,
            # own mixed cuDSS LDL^T, else fdfd_eigen_search_flags' polished_double (E2, an own host mixed LDL^T)
            polished=(symmetric and mixed) or eigen_parts['polished_double'], field=field,
            formulation=helmholtz_formulation(polarization, eigen=True, polar=polar), symmetrizer=CELL_AREAS)
    if back_end not in HOST_FACTOR_BACK_ENDS + CUDSS_BACK_ENDS:
        return None
    wavelengths = study_wavelengths(settings_values, context)
    adjoint = labels['adjoint'] if has_adjoint_objective(context) else None
    # fdfd_2d._refresh_system keeps a SuperLU / MUMPS / PARDISO factor at an unchanged omega: GMRES re-solves on it
    occasion = rebuild_occasion(context, len(wavelengths))
    recycled = recycles(back_end, occasion)
    return driven_direct_method(
        field=field, unknowns=n_cells, unknowns_text='one number per cell', row_entries=row_entries,
        wavelengths=wavelengths,
        factorised=factorised_when(context, len(wavelengths), bool(labels['reduced']), recycled=recycled),
        role='linear', back_end=back_end, symmetric=not general, assembled=assembled, factor=labels['factor'],
        solve=labels['solve'], solution=(labels['solution'],), assembly_work=(HELMHOLTZ_ASSEMBLY_ITEM,),
        reduced=labels['reduced'], reduced_basis=int(_study_values(context).get('rom_max_basis') or 20),
        adjoint=adjoint, adjoint_factored=bool(labels['adjoint']),
        # fdfd_2d._transposed_solve: a general cuDSS LU without a second (eps_xy) LU is refactorised for A^T in place
        adjoint_refactored=back_end in CUDSS_BACK_ENDS and general and not labels['adjoint'],
        scan=labels['scan'], formulation=helmholtz_formulation(polarization, polar=polar), symmetrizer=CELL_AREAS,
        recycled=occasion if recycled else '',
        solve_text=(f'Each port of the S matrix in turn gives one right-hand side: one solve per port on the same '
                    f'factor gives the {field} in every cell.'
                    if any(map(sweeps_all_ports, context.physics_spec.features)) else ''))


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


def fdfd_general_lu(settings_values, context, polarization) -> bool:
    """Whether a tensor-mesh em_fdfd_<polarization> operator has no symmetrizer (fdfd_2d._symmetrizer None: a Bloch
    phase, or an hz gyration_z), so its cuDSS / MUMPS / PARDISO factor is a general LU (an eigen one too) and an
    adjoint solve on cuDSS factorises the transpose (memory items here; definition_fdfd's time recipe)."""
    return bool(bloch_active_axes(settings_values)) or (polarization == 'hz' and context.material_sets(GYRATION_Z))


def fdfd_eigen_search_flags(settings_values, context, polarization, unknowns) -> tuple:
    """(own_cudss, ldlt, polished_double) of fdfd_2d.solve_eigenfrequencies' resonance search: the one rule of its memory
    items (fdfd_memory_estimate), solve method (_fdfd_method) and definition_fdfd's eigen time recipe, which all reach
    search_single_basis through it (context: a MemoryContext or a TimeContext). own_cudss: the eigen role's own cuDSS
    factor (a line_block 'linear' node's kept factor serves the search instead); ldlt: an own factor is the LDL^T of
    D A (_eigen_symmetrizer: none with a Bloch phase or gyration_z, fdfd_general_lu); polished_double, the polish
    beyond search_single_basis' own mixed cuDSS rule: E2 on any factor of a complex A (_fdfd_complex_operator; the
    rayleigh_symmetrizer _adjoint_symmetrizer is None with a Bloch phase, gyration_z or eps_xy (system.off_diagonal)
    and is skipped for a loss budget or kept mode fields: skips_rayleigh_polish), or an own host mixed LDL^T
    (mumps_mixed / pardiso_mixed from MIXED_EIGEN_MIN_UNKNOWNS rows: solve_resonances polishes every mixed LDL^T)."""
    from .definition_quantum_em import skips_rayleigh_polish   # a loss budget / kept mode fields: no E2 polish
    ldlt = not fdfd_general_lu(settings_values, context, polarization)
    own_factor = not _line_block_linear(context)
    factorization = eigen_factorization(context.solvers)
    off_diagonal = polarization == 'hz' and any(_off_diagonal_sets(context))
    rayleigh = (ldlt and not off_diagonal and not skips_rayleigh_polish(context.spec, context.physics_spec.name)
                and _fdfd_complex_operator(settings_values, context))
    host_mixed = (own_factor and ldlt and factorization in LDLT_FACTORIZATIONS
                  and factorization in HOST_DIRECT_FACTORIZATIONS and host_direct_precision(factorization) == 'mixed'
                  and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS)
    own_cudss = own_factor and factorization in CUDSS_FACTORIZATIONS
    return own_cudss, ldlt, bool(rayleigh or host_mixed)


def tuned_wavelengths(context) -> bool:
    """Whether an optimization solves this physics at the peak of its J (retune 'resonance')."""
    return (context.spec.study.type == OPTIMIZATION_STUDY and has_adjoint_objective(context)
            and _study_values(context).get('retune', 'none') != 'none')


def tuned_solves(context, designs, limit) -> tuple:
    """(driven solves, at most) of the optimization designs (count, at most): one each, tuned ones
    resonance_tuning.driven_solves (no useful bound: None)."""
    if not tuned_wavelengths(context):
        return designs, limit
    return driven_solves(designs, float(context.count('scenarios', 1))), None


def retune_items(context, mesh, n_cells) -> list:
    """(label, bytes) a survey of the wavelength range holds over its trial solves (resonance_tuning._Survey): the
    random sums' buckets and signs, and per solve what every objective reads with its derivatives (a line: its
    cells and faces; an intensity objective: at most two face sets of every cell)."""
    if not tuned_wavelengths(context):
        return []
    line_type, _ = OBJECTIVE_FEATURE_TYPES
    values = sum(2 * (max(int(mesh.nx), int(mesh.ny)) if feature.type == line_type else n_cells)
                 for feature in context.physics_spec.features
                 if feature.enabled and feature.type in OBJECTIVE_FEATURE_TYPES)
    return [('resonance survey: random sums of the field (int64 + float64)',
             2 * FLOAT64_BYTES * n_cells),
            (f'resonance survey: fields of the objectives (at most, 2 x complex128, {SURVEY_SOLVES} solves)',
             2 * COMPLEX128_BYTES * SURVEY_SOLVES * values)]


def has_adjoint_objective(context) -> bool:
    """Whether the physics has an enabled adjoint_objective feature (an eps_sensitivity solve follows the driven one)."""
    return any(feature.enabled and feature.type in OBJECTIVE_FEATURE_TYPES for feature in context.physics_spec.features)


def _fdfd_fem_memory_estimate(settings_values, mesh, context):
    """em_fdfd_* on a triangles mesh (solvers/fdfd_2d_fem, fem_fdfd): 3 float32 per-element state fields; the host
    SuperLU factor (or a cuDSS one: external, pool copies kept / eigen phase), host blocks, vectors, eigen Arnoldi work."""
    from .fem_fdfd import FEM_FDFD_ENTRIES_PER_ROW, scalar_unknowns
    from .fem_modes import DISCRETIZATION_ORDERS
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    general = bool(bloch_active_axes(settings_values))   # a Bloch phase: no complex symmetric pencil, an LU
    periodic = 'periodic' in (settings_values.get('bc_x_lo'), settings_values.get('bc_y_lo'))
    n_elements = int(mesh.n_elements)
    unknowns = scalar_unknowns(int(mesh.n_nodes), int(mesh.n_edges), order)
    entries = FEM_FDFD_ENTRIES_PER_ROW[order] * unknowns
    eigen = eigen_solved(context.spec, context.physics_spec.name)
    factorization = host_factorization(context.solvers, eigen, unknowns, symmetric=not general,
                                       backend=solver_backend(context.spec))
    on_device = factorization in CUDSS_FACTORIZATIONS
    vector_bytes = COMPLEX128_BYTES * unknowns
    # MUMPS / PARDISO: the LDL^T of the complex symmetric pencil (driven: kept and refactorised in place, one factor;
    # an LU with a Bloch phase)
    role = EIGEN_ROLE if eigen else 'linear'
    factor_items = [] if on_device else host_factor_items(
        factorization, 'SuperLU L + U factors (counted fill)',
        mesh_factor_entries(mesh, order, unknowns, periodic=tuple(
            settings_values.get(f'bc_{axis}_lo') == 'periodic' for axis in 'xy')),
        unknowns, entries, symmetric=not general, eigen=eigen, role=role)
    # periodic faces: + the product with the phases (P^H K P) on its way
    blocks_item = ('assembled K, M, energy matrix and operator (sparse, rough)',
                   (5 if periodic else 4) * entries * COMPLEX128_CSR_ENTRY_BYTES)
    shown_items = [('solution, rhs and dof vectors (complex128)', 4 * vector_bytes),
                   ('nodal display fields (3 complex128 + float64 parts)', 8 * FLOAT64_BYTES * unknowns)]
    host_items = factor_items + [blocks_item, *shown_items]
    transient_items, eigen_items = [], {}
    if eigen:   # eigenfrequency.solve_resonances
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        search_host, transient_items, search = _resonance_search(
            context, n_resonances, unknowns, on_device, entries, sparse_mass_entries=entries,   # A, B, W: one pattern
            symmetric_search=not general,   # lossless, no PML ring: real
            real_values=real_cross_section_operator(settings_values, context), spectral_map='shift_invert')  # fem_fdfd
        n_kept = kept_resonances(context, n_resonances)
        eigen_items = {'n_resonances': n_resonances, 'search': search,
                       'vectors': (f'resonance vectors ({n_kept} x complex128)', n_kept * vector_bytes),
                       'shifted': ('shifted operator copy (sparse complex128)', entries * COMPLEX128_CSR_ENTRY_BYTES)}
        host_items += [*search_host, eigen_items['vectors'], eigen_items['shifted']]
    run_items, external_items, external_extra = [], [], 0
    own_items = []
    if on_device:   # cuDSS LDL^T: the lower-triangle CSR copies, solve vectors; the factor outside the pool
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        external_items, external_extra = cudss_factor_items('the FEM operator', unknowns, entries, mixed=mixed,
                                                            general=general, role=role)
        if eigen:   # solve_resonances' own factor lives for the eigen solve
            own_items = own_cudss_search_items('the FEM operator', unknowns, entries, mixed, symmetric=not general)
            transient_items += own_items
        else:       # the driven factor is kept and refactorised in place (fdfd_2d_fem previous=)
            kept_cudss_items(run_items, transient_items, unknowns, entries, mixed, later_factorisations(context),
                             role='linear')
    methods = ()
    if context.physics_spec.type in ('em_fdfd_ez', 'em_fdfd_hz'):   # nlfd channels reuse this estimate: none
        # the factor (host, or cuDSS: its pool copies and the factor outside the pool) as the estimate books it
        factor = ([label for label, _ in factor_items + run_items + external_items]
                  + list(dict.fromkeys(label for _, label, _ in own_items)))
        methods = (_fdfd_fem_method(settings_values, context, order, unknowns, factorization, blocks_item[0],
                                    [label for label, _ in shown_items], factor, transient_items, eigen_items,
                                    general),)
    return MemoryEstimate.from_items((('state re / im / q_abs (3 x float32 per element)',
                                       3 * FLOAT32_BYTES * n_elements),), host_items=host_items, run_items=run_items,
                                     transient_items=transient_items, external_items=external_items,
                                     external_extra=external_extra, methods=methods)


def _fdfd_fem_method(settings_values, context, order, unknowns, factorization, assembled, shown, factor,
                     transient_items, eigen_items, general):
    """SolveMethod of em_fdfd_* on triangles over _fdfd_fem_memory_estimate's labels: the driven solve on the 'linear'
    factor (kept, refactorised in place) or, with eigen_items, the eigen search (fem_fdfd.solve_fem_resonances:
    solve_resonances of the complex symmetric pencil, its own LDL^T; general: an LU, a Bloch phase)."""
    from .fem_fdfd import FEM_FDFD_ENTRIES_PER_ROW
    polarization = 'ez' if context.physics_spec.type == 'em_fdfd_ez' else 'hz'
    field = 'electric field E_z' if polarization == 'ez' else 'magnetic field H_z'
    where = 'one number per mesh node' + (' and per edge' if order == 2 else '')
    row_entries = FEM_FDFD_ENTRIES_PER_ROW[order]
    if not eigen_items:
        wavelengths = study_wavelengths(settings_values, context)
        return driven_direct_method(
            field=field, unknowns=unknowns, unknowns_text=where, row_entries=row_entries, wavelengths=wavelengths,
            factorised=factorised_when(context, len(wavelengths)), role='linear', back_end=factorization,
            symmetric=not general, assembled=(assembled,),
            factor=factor + [HeldObject(label, until='factorise') for phase, label, _ in transient_items
                             if phase == REFACTOR_PHASE],
            solve=[HeldObject(label, until='solve') for phase, label, _ in transient_items
                   if phase == CUDSS_SOLVE_PHASE],
            solution=tuple(shown), assembly_work=(FEM_HELMHOLTZ_ASSEMBLY_ITEM,),
            assembly_lead="Maxwell's equations on the triangles link",
            solve_text=f'The sources give the right-hand side: one solve gives the {field} at every node.',
            formulation=helmholtz_formulation(polarization, element_order=order))
    search = eigen_items['search']
    eigen = (context.solvers or {}).get(EIGEN_ROLE)
    return resonance_search_method(
        unknowns=unknowns, unknowns_text=where, row_entries=row_entries,
        target_wavelength=settings_values['wavelength'], n_resonances=eigen_items['n_resonances'],
        n_wanted=search['n_wanted'], n_basis=search['n_basis'], basis_setting=eigen_subspace_size(context.solvers),
        tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)), tolerance_floor=0.0,
        factorization=factorization, general=general, spectral_map='shift_invert', search=search,
        assembled=(assembled,), assembly_work=(FEM_HELMHOLTZ_ASSEMBLY_ITEM,),
        factor=[eigen_items['shifted'][0]] + factor, applied=(), kept_vectors=eigen_items['vectors'][0],
        shown=tuple(shown), operator_term=None, field=field,
        formulation=helmholtz_formulation(polarization, eigen=True, element_order=order))


def _line_block_linear(context) -> bool:
    """Whether the physics' 'linear' role resolves to a line_block solver (its kept factor serves the eigen search)."""
    resolved = (context.solvers or {}).get('linear')
    return resolved is not None and resolved.solver_type.name == 'line_block'


def _line_block_run_items(settings_values, mesh, context, polarization):
    """(run items, room-sized items) of a line_block 'linear' solver (fdfd_line_block): the bound operator and one kept
    factor, which a frequency_domain wavelength batch (factorize_operators, as many operators as
    line_block.MEMORY_FRACTION of the pool room holds: RoomSized on the factor item) replaces; ([], []) for any other
    solver. A rejected or adjoint solve's host SuperLU is not counted."""
    if not _line_block_linear(context):
        return [], []
    from .fdfd_line_block import MAX_BATCH_WAVELENGTHS, fdfd_batch_operator_bytes, fdfd_line_block_bytes
    precision = context.solvers['linear'].values.get('precision', 'mixed')
    grid = (mesh.nx, mesh.ny, settings_values['bc_x_lo'] == 'periodic', settings_values['bc_y_lo'] == 'periodic',
            precision)
    entries_per_row = 9 if polarization == 'hz' else 5
    operator, factor = fdfd_line_block_bytes(*grid, entries_per_row=entries_per_row)
    n_batch = min(_harmonic_wavelength_count(context), MAX_BATCH_WAVELENGTHS)   # 0 outside frequency_domain
    factor_text = (f'line-block factor ({precision})' if n_batch < 2 else
                   f'line-block factor ({precision}), or a wavelength batch of up to {n_batch} operators (block '
                   'caches, residual CSRs, factors; sized to the free memory at run time)')
    items = solver_items('linear', [(f'line-block operator ({precision})', operator), (factor_text, factor)])
    room_sized = ([] if n_batch < 2 else
                  [RoomSized(items[1][0], fdfd_batch_operator_bytes(*grid, entries_per_row=entries_per_row), n_batch,
                             LINE_BLOCK_MEMORY_FRACTION, replaces=(items[0][0],))])
    return items, room_sized


def _eigen_items(context, n_cells, sparse_row, superlu=True, ldlt=True, polished_double=False, n_resonances=None,
                 general=False, factorization=None):
    """(host items, transient items, external items, external extra, parts) of eigenfrequency.solve_resonances: its
    own factor (superlu: no line_block solver; SuperLU on the host, a cudss eigen factorization outside the pool with
    its pool copies; ldlt: the LDL^T of D A, so a polished mixed one keeps a complex64 basis, as any search when
    polished_double), the operator copy, the Arnoldi work (resonance_search_items), the resonance fields and vectors;
    parts: what resonance_search_method takes (sizes, factorization, resonance_search_parts and the item labels).
    n_resonances (None: the study's), general (the own factor booked as an LU) and factorization (an 'auto' as an
    earlier solve decided it): a full solve of a band sweep."""
    n_kept = n_resonances
    if n_resonances is None:
        values = _study_values(context)
        n_resonances = int(values.get('n_resonances', values.get('n_optical_resonances')) or 1)
        n_kept = kept_resonances(context, n_resonances)
    vector_bytes = COMPLEX128_BYTES * n_cells
    if factorization is None:
        factorization = eigen_factorization(context.solvers, n_cells, symmetric=ldlt and not general)
    own_cudss = superlu and factorization in CUDSS_FACTORIZATIONS   # a symmetrized LDL^T of D A, freed after the solve
    # MUMPS / PARDISO: the symmetrized LDL^T of D A on the host (an LU with a Bloch phase or eps_xy: booked as LDL^T)
    factor = (host_factor_items(factorization, 'SuperLU L + U factors (counted)', grid_fill(n_cells, factorization),
                                n_cells, 5 * n_cells, symmetric=not general, eigen=True, role=EIGEN_ROLE)
              if superlu and not own_cudss else [])
    # any factor may be Rayleigh-polished (E2: a complex A with a measured symmetrizer): the D v block booked always
    search_host, transient_items, search = _resonance_search(context, n_resonances, n_cells, own_cudss, 5 * n_cells,
                                                             scaled_block=True, ldlt=ldlt,
                                                             polished_double=polished_double,
                                                             spectral_map='shift_invert')   # fdfd_2d
    external_items, external_extra = [], 0
    own_items = []
    if own_cudss:
        mixed = eigen_mixed(factorization, n_cells)
        own_items = own_cudss_search_items('the shifted operator', n_cells, 5 * n_cells, mixed, symmetric=not general)
        transient_items += own_items
        external_items, external_extra = cudss_factor_items('the shifted operator', n_cells, 5 * n_cells, mixed=mixed,
                                                            general=general, role=EIGEN_ROLE)
    operator_item = ('eigen host operator copy', (5 * COMPLEX128_CSR_ENTRY_BYTES + sparse_row) * n_cells)
    vectors_item = (f'resonance fields ({n_kept} x complex128)', n_kept * vector_bytes)
    work_item = ('eigen solve vectors', _EIGEN_HOST_VECTORS * vector_bytes)
    host_items = factor + [operator_item, *search_host, vectors_item, work_item]
    # the shifted operator copy and the factor live through the search; mass, start vector and weights per round
    parts = {'factorization': factorization, 'n_resonances': n_resonances, 'n_wanted': search['n_wanted'],
             'n_basis': search['n_basis'], 'search': search,
             'factor': [operator_item[0]] + [label for label, _ in factor]
             + list(dict.fromkeys(label for _, label, _ in own_items)) + [label for label, _ in external_items],
             'applied': [work_item[0]], 'kept': vectors_item[0]}
    return host_items, transient_items, external_items, external_extra, parts


def band_sweep_items(context, unknowns, entries, full_solve, resonance_items, kept_vectors, factorization,
                     device_system=()):
    """(host items, transient items, external transient items, MethodSteps) of the planned bloch_bands sweeps (nothing
    without one), which run one after the other when the resonance solve is over. full_solve(modes) -> (host, transient,
    external) items of one full solve for `modes` resonances on an LU factor; resonance_items = the (host, external)
    items booked for the resonance solve, whose memory is free again (but for its resonances, the item labelled
    kept_vectors): only what a full solve needs beyond them is added; factorization: the full solves' library ('auto' as
    decided); device_system: (label, bytes) of the assembled system, alive on the device beside the full solves. Host besides: the pencil (BlochPencil: one matrix and its
    vectors) and the modes of every full solve (their number is a guess)."""
    sweeps = planned_band_sweeps(context)
    if not sweeps:
        return [], [], [], ()

    def total(items):
        return sum(int(size) for _, size in items)
    solve_host, solve_transient, solve_external = full_solve(max(sweep.modes for sweep in sweeps))
    host_booked, external_booked = resonance_items
    basis, sweep = max(((sum(bloch_basis_bytes(unknowns, sweep.modes, sweep.full_solves).values()), sweep)
                        for sweep in sweeps), key=lambda entry: entry[0])
    pencil_bytes = COMPLEX128_CSR_ENTRY_BYTES * entries + INT32_BYTES * unknowns + _BAND_PENCIL_VECTOR_BYTES * unknowns
    host_items = [
        ('band sweep: a full solve beyond the resonance solve (LU factor, vectors)',
         max(total(solve_host) - total(host_booked), 0)),
        ('band sweep: operator at any Bloch vector (one sparse matrix, positions, weights)', pencil_bytes),
        (f'band sweep: modes of about {sweep.full_solves} full solves ({sweep.modes} each, complex128; the number of '
         'solves is a guess)', basis)]
    transient_items = [(BAND_SWEEP_PHASES[phase], f'{label} (band sweep)', size)
                       for phase, label, size in solve_transient]
    transient_items += [(phase, f'{label} (beside the band sweep)', size)
                        for phase in BAND_SWEEP_PHASES.values() for label, size in device_system]
    factor = max(total(solve_external) - total(external_booked), 0)
    external_items = [
        (phase, solver_item(EIGEN_ROLE, 'cuDSS factor (LU) of a Bloch vector, beyond that of the resonance solve (band '
                                        'sweep)'), factor) for phase in BAND_SWEEP_PHASES.values()]
    (solve_label, _), (operator_label, _), (modes_label, _) = host_items
    steps = band_sweep_steps(
        sweeps, unknowns, factor_label(factorization), operator=(operator_label,),
        solve=(solve_label, *dict.fromkeys(label for _, label, _ in transient_items + external_items)),
        modes=(modes_label,), again=[label for label, _ in (*host_booked, *external_booked) if label != kept_vectors])
    return host_items, transient_items, external_items, steps


def modes_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_modes (solvers/modes_2d, cross_section_modes): 9 float32 mode fields (the
    two of state() on the device, the rendered seven host); host SuperLU, operators, Arnoldi basis, modes; a line_block
    batch or a per-solve cuDSS LU (external) instead of SuperLU."""
    if mesh.kind == TRIANGLE_MESH:
        return _modes_fem_memory_estimate(settings_values, mesh, context)
    n_cells = int(mesh.n_cells)
    unknowns = 2 * n_cells   # mirrors halve it: an upper figure
    n_modes = int(settings_values.get('n_modes', 4))
    from .cross_section_modes import cpml_cross_section, judged_mode_search, mode_default_basis, mode_eigen_count
    n_eigen = max(mode_eigen_count(n_modes, unknowns), 1)   # wide, an upper figure: lossless solves ask n_modes + 4
    arnoldi_vectors = arnoldi_basis_size(n_eigen, unknowns, eigen_subspace_size(context.solvers),
                                         mode_default_basis(n_eigen, cpml_cross_section(settings_values)))
    factorization = eigen_factorization(context.solvers)
    on_device = factorization in CUDSS_FACTORIZATIONS
    row_entries = cross_section_row_entries(context, settings_values['bend_radius'] != 0.0)
    operator_bytes = 2 * row_entries * COMPLEX128_CSR_ENTRY_BYTES * unknowns
    operators_item = ('operators A, B (sparse complex128)', operator_bytes)
    modes_item = (f'mode fields ({n_modes} modes x 6 components)', 6 * n_modes * COMPLEX128_BYTES * n_cells)
    # ModePhysics._cross_section_materials: built on the host per solve (no device temporaries)
    materials_item = ('cross-section materials per solve (6 x float32 copies; eps_xx, eps_yy, eps_zz, mu complex128)',
                      (6 * FLOAT32_BYTES + 4 * COMPLEX128_BYTES) * n_cells)
    host_items = [operators_item, modes_item,
                  ('rendered fields of the selected mode (7 x float32: E, H, h_abs)', 7 * FLOAT32_BYTES * n_cells),
                  materials_item]
    run_items, external_items, external_extra = [], [], 0
    transient_items, room_sized = [], []
    shifted = (context.solvers or {}).get('shifted')
    line_block = shifted is not None and shifted.solver_type.name == 'line_block'
    stencil = bool(settings_values.get('group_index') or settings_values.get('dispersion'))
    if stencil and not line_block:   # mode_step_betas: reshifted_problem beside its step's
        host_items.append(('group-index / dispersion operator reshifted to a tracked mode (sparse complex128)',
                           row_entries * COMPLEX128_CSR_ENTRY_BYTES * unknowns))
    # E1: an own factor of a real operator is float64 and host ARPACK runs real (float64 basis)
    real = not line_block and real_cross_section_solve(settings_values, context)
    judged = (not line_block and cpml_cross_section(settings_values)
              and judged_mode_search(unknowns, n_eigen, on_device, eigen_subspace_size(context.solvers)))
    n_transient = len(transient_items)
    _arnoldi_item(host_items, transient_items, unknowns, arnoldi_vectors, context, on_device, real=real,
                  judged_pairs=n_eigen if judged else 0)
    basis_on_device = len(transient_items) > n_transient
    basis_label = transient_items[-1][1] if basis_on_device else host_items[-1][0]
    factor_labels = []
    if on_device:   # cross_section_modes.solve_prepared_modes: an own LU per solve (no plan reuse), dropped after it
        mixed = eigen_mixed(factorization, unknowns)
        # E1: a real operator factors in float64 (copies and factor at 8 B per value); its solves of the complex Krylov
        # vectors run as two real solves (complex128 vectors either way). B = diag(eps^-1) is a device vector of
        # device_factor_matvec (float64 when real)
        value_bytes = FLOAT64_BYTES if real else COMPLEX128_BYTES
        value_type = 'float64' if real else 'complex128'
        own_items = solver_items(EIGEN_ROLE, [
            (EIGEN_PHASE, f'cuDSS operator copy ({value_type}), rhs buffer, row scale and solve vectors',
             cudss_kept_bytes(unknowns, row_entries * unknowns, mixed, symmetric=False, value_bytes=value_bytes)
             + solve_peak_bytes(unknowns, COMPLEX128_BYTES, mixed)),
            (EIGEN_PHASE, f'device mass diagonal B ({value_type} vector) and B x (complex128)',
             (value_bytes + COMPLEX128_BYTES) * unknowns)])
        transient_items += own_items
        external_items, external_extra = cudss_factor_items('the shifted mode operator', unknowns,
                                                            row_entries * unknowns, mixed=mixed, general=True,
                                                            value_bytes=value_bytes, role=EIGEN_ROLE)
        factor_labels += [label for _, label, _ in own_items] + [label for label, _ in external_items]
    if line_block:   # ModePhysics line-block batches
        from .cross_section_modes import line_block_bytes
        from .fdfd_line_block import MAX_BATCH_WAVELENGTHS
        from .mode_dispersion import DISPERSION_STEP_MULTIPLES   # ModePhysics._problem_omegas
        per_solve = (1 + len(DISPERSION_STEP_MULTIPLES) if settings_values.get('dispersion')
                     else 3 if settings_values.get('group_index') else 1)
        n_operators = min(MAX_BATCH_WAVELENGTHS, per_solve * max(_harmonic_wavelength_count(context), 1))
        precision = shifted.values.get('precision', 'mixed')
        # WavelengthBatchPlan.batch_count: as many operators as line_block.MEMORY_FRACTION of the pool room holds, at
        # most n_operators; one is what must fit (RoomSized: the run check takes the batch the room holds)
        per_operator = line_block_bytes(mesh.nx, mesh.ny, settings_values['bc_x_lo'] == 'periodic',
                                        settings_values['bc_y_lo'] == 'periodic', precision)
        run_items.append((solver_item('shifted', f'line-block batch (1 of up to {n_operators} shift-invert operators, '
                                                 f'{precision}; sized to the free memory at run time)'), per_operator))
        room_sized.append(RoomSized(run_items[-1][0], per_operator, n_operators, LINE_BLOCK_MEMORY_FRACTION))
        host_items.append((solver_item('shifted', f'kept problems of the batch ({n_operators} x operators A - shift '
                                                  'B, A)'), (n_operators - 1) * operator_bytes))
        factor_labels += [run_items[-1][0], host_items[-1][0]]
    elif not on_device:   # MUMPS / PARDISO: an LU (the Yee cross-section operator is not complex symmetric)
        real_superlu = real and factorization not in HOST_DIRECT_FACTORIZATIONS   # host direct: kept complex (scaled)
        factor_items = host_factor_items(factorization, 'SuperLU L + U factors (float64, counted)' if real_superlu
                                         else 'SuperLU L + U factors (counted)',
                                         grid_fill(unknowns, factorization, 2), unknowns, row_entries * unknowns,
                                         symmetric=False, eigen=True, role=EIGEN_ROLE,
                                         complex_values=not real_superlu)
        host_items[:0] = factor_items
        factor_labels += [label for label, _ in factor_items]
    from .cross_section_modes import GROUP_RELATIVE_STEP, MODE_ARPACK_TOLERANCE_FLOOR
    eigen = (context.solvers or {}).get(EIGEN_ROLE)
    detached = any(feature.enabled and feature.type in ('shg_overlap', 'bend_overlap')
                   for feature in context.physics_spec.features)
    method = cross_section_mode_method(
        unknowns=unknowns, unknowns_text='two numbers per cell (the magnetic field across the guide, H_x and H_y)',
        row_entries=row_entries, wavelengths=study_wavelengths(settings_values, context), n_modes=n_modes,
        mode_index=settings_values.get('mode_index', 1), n_wanted=n_eigen, n_basis=arnoldi_vectors,
        basis_setting=eigen_subspace_size(context.solvers),
        tolerance=max(0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
                      MODE_ARPACK_TOLERANCE_FLOOR),
        n_eff_guess=settings_values.get('n_eff_guess'), factorization=factorization, symmetric=False,
        krylov_schur=basis_on_device, basis_on_device=basis_on_device,
        assembled=[HeldObject(materials_item[0], until='assemble'), operators_item[0]],
        assembly_work=(MODE_ASSEMBLY_ITEM,), factor=factor_labels, basis=basis_label, candidates=[modes_item[0]],
        group_index=bool(settings_values.get('group_index')), group_step=GROUP_RELATIVE_STEP,
        dispersion_step=_dispersion_step(settings_values),
        real=real and not on_device and factorization not in HOST_DIRECT_FACTORIZATIONS,   # the float64 SuperLU
        line_block=(precision, n_operators) if line_block else None, detached=detached, judged=judged)
    return MemoryEstimate.from_items((('state fields of the selected mode (e_intensity, sz: 2 x float32)',
                                       2 * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,),
                                     room_sized=room_sized)


def fem_modes_polished(factorization, unknowns) -> bool:
    """Whether fem_modes.solve_fem_modes polishes a mixed LDL^T (cudss_mixed, mumps_mixed / pardiso_mixed: from
    MIXED_EIGEN_MIN_UNKNOWNS on, below it they factor in double) and so keeps a complex64 device Krylov basis (eigs
    single_basis): the memory items and the triangle time recipe (SolverWork.single_basis) read it."""
    return int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS and (
        factorization == 'cudss_mixed' or (factorization in HOST_DIRECT_FACTORIZATIONS
                                           and host_direct_precision(factorization) == 'mixed'))


def _modes_fem_memory_estimate(settings_values, mesh, context):
    """em_modes on a triangles mesh (solvers/modes_fem, fem_modes): 2 float32 per-element state fields; host SuperLU
    (or a per-solve cuDSS LDL^T: external), blocks, Arnoldi basis, sample bases, mode candidates, display fields."""
    from ...solvers.device_matrices import device_matrix_bytes, device_product_bytes
    from .fem_modes import (DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, cudss_operator_bytes,
                            estimated_transverse_unknowns, estimated_unknowns, fem_mode_bytes, operator_bytes,
                            sample_basis_bytes)
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    n_elements = int(mesh.n_elements)
    unknowns = estimated_unknowns(n_elements, int(mesh.n_edges), int(mesh.n_nodes), order)
    transverse = estimated_transverse_unknowns(n_elements, int(mesh.n_edges), order)   # the Arnoldi rows
    n_modes = int(settings_values.get('n_modes', 4))
    from .cross_section_modes import (GROUP_RELATIVE_STEP, cpml_cross_section, judged_mode_search, mode_eigen_count,
                                      pml_basis)
    n_eigen = max(mode_eigen_count(n_modes, transverse), 1)   # fem_modes.solve_fem_modes asks the wide 2 n + 10 too
    # candidates of one solve are built as modes before the PML / rank selection: coefficients + 4 sample fields
    mode_bytes = fem_mode_bytes(mesh, order)
    factorization = eigen_factorization(context.solvers, unknowns)
    on_device = factorization in CUDSS_FACTORIZATIONS
    polish = fem_modes_polished(factorization, unknowns)   # fem_modes.solve_fem_modes: a complex64 basis
    subspace_size = eigen_subspace_size(context.solvers)
    judged = (cpml_cross_section(settings_values) and not polish
              and judged_mode_search(transverse, n_eigen, on_device, subspace_size))
    arnoldi_vectors = arnoldi_basis_size(n_eigen, transverse, subspace_size, pml_basis(n_eigen) if judged else 0)
    factor_items = [] if on_device else host_factor_items(   # MUMPS / PARDISO: LDL^T of the complex symmetric pencil
        factorization, 'SuperLU L + U factors (counted fill)', vector_fem_fill(mesh, order), unknowns,
        FEM_ENTRIES_PER_ROW[order] * unknowns, symmetric=True, eigen=True, role='eigen')
    mixed = eigen_mixed(factorization, unknowns)
    # fem_modes.solve_fem_modes: an own LDL^T per solve (no plan reuse), dropped after it, and device_factor_matvec's B
    # (complex symmetric: strict lower triangle + diagonal; real without PML ring and loss: float64; the pencil's pattern
    # an upper figure of B's)
    real_mass = real_cross_section_operator(settings_values, context)
    transient_items = (solver_items(EIGEN_ROLE, [
        (EIGEN_PHASE, 'cuDSS operator copies and solve vectors', cudss_operator_bytes(unknowns, order, mixed)),
        (EIGEN_PHASE, f'device mass B ({"float64" if real_mass else "complex128"} lower triangle + diagonal)',
         device_matrix_bytes(unknowns, FEM_ENTRIES_PER_ROW[order] * unknowns, symmetric=True, real=real_mass)),
        (EIGEN_PHASE, 'B x of one application (product temporaries)',
         device_product_bytes(unknowns, symmetric=True, real=real_mass))]) if on_device else [])
    external_items, external_extra = (cudss_factor_items('the shifted mode operator', unknowns,
                                                         FEM_ENTRIES_PER_ROW[order] * unknowns, mixed=mixed,
                                                         role='eigen')
                                      if on_device else ([], 0))
    blocks_item = ('assembled blocks and shifted operator (sparse complex128)', operator_bytes(unknowns, order))
    bases_item = ('quadrature-point bases', sample_basis_bytes(n_elements, order))   # the layout's, kept
    candidates_item = (f'mode candidates ({n_eigen})', n_eigen * mode_bytes)
    display_item = ('nodal display fields (34 x float64)',
                    34 * FLOAT64_BYTES * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)))
    host_items = factor_items + [blocks_item, bases_item, candidates_item, display_item]
    if settings_values.get('dispersion'):   # modes_fem._solve_once: the main modes stay beside each stencil solve's
        host_items.append((f'modes kept across the dispersion stencil ({n_modes})', n_modes * mode_bytes))
    n_transient = len(transient_items)
    _arnoldi_item(host_items, transient_items, transverse, arnoldi_vectors, context, on_device, single_basis=polish,
                  judged_pairs=n_eigen if judged else 0)
    basis_on_device = len(transient_items) > n_transient
    eigen = (context.solvers or {}).get(EIGEN_ROLE)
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
        group_step=GROUP_RELATIVE_STEP, triangles=True, dispersion_step=_dispersion_step(settings_values),
        judged=judged)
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
        items = [(f'DFT spectra ({n_spectra} x {n_wavelengths} wavelengths x complex64)',
                  n_spectra * n_wavelengths * COMPLEX64_BYTES * recorded_cells)]
        # monitors._BoxDFTBatch of the real field set (Bloch k != 0 doubles it: not known to a feature estimate)
        batch = box_dft_batch_bytes(n_wavelengths, n_spectra * recorded_cells)
        if batch:
            items.append(('DFT sample batch (float32 ring, phases, flush chunk)', batch))
        return MemoryEstimate.from_items(tuple(items))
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


def designs_mixture(physics_spec) -> bool:
    """Whether an enabled design_region varies more than a permittivity (sigma_e_min / sigma_e_max or named materials:
    design_mixture): its sensitivities hold one more float64 gradient, dJ/d share."""
    return any(feature.enabled and feature.type == 'design_region'
               and any((feature.params or {}).get(name) is not None for name in ('sigma_e_max', 'solid_material'))
               for feature in physics_spec.features)


def adjoint_objective_memory_estimate(polarization):
    """FeatureType.memory_estimate of an FDFD adjoint_objective (adjoint.eps_sensitivity): ADJOINT_PHASE items of the
    one transposed solve all objectives share (its own phase per feature, so the largest counts once)."""
    n_gradients, n_densities, n_temporaries = (1, 1, 6) if polarization == 'ez' else (2, 2, 18)
    n_mean_maps = 0 if polarization == 'ez' else 4   # adjoint._eta_cotangent: 2 entries per row each

    def estimate(values, n_selected_cells, mesh, context):
        n_cells = int(mesh.n_cells)
        n_kept = n_gradients + int(designs_mixture(context.physics_spec))
        # the EpsSensitivity (float64 gradients, float32 densities) stays cached until the next solve starts
        # (fdfd_2d._solve drops it before the factorisation); small beside the temporaries
        items = [(ADJOINT_PHASE, f'adjoint sensitivity cache ({n_kept} x float64 + {n_densities} x float32)',
                  (n_kept * FLOAT64_BYTES + n_densities * FLOAT32_BYTES) * n_cells),
                 (ADJOINT_PHASE, f'adjoint solve temporaries ({n_temporaries} x complex128)',
                  n_temporaries * COMPLEX128_BYTES * n_cells)]
        if n_mean_maps:
            items.append((ADJOINT_PHASE, f'eps_xy chain-rule mean maps ({n_mean_maps} sparse complex128)',
                          n_mean_maps * (2 * COMPLEX128_CSR_ENTRY_BYTES + INT32_BYTES) * n_cells))
        return MemoryEstimate.from_items(transient_items=tuple(items))
    return estimate


def design_region_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDFD design_region (design_density.DesignRegion): the cropped bool mask kept
    (bounding-box cells) and the two material shares of named materials (design_mixture); the
    fresh full-grid domain_mask and the float32 box values as the extra."""
    box_cells = int(n_selected_cells)
    items = [('design region mask (bool, box)', BOOL_BYTES * box_cells)]
    if values.get('solid_material'):
        items.append(('shares of the two design materials (2 x float64, box)', 2 * FLOAT64_BYTES * box_cells))
    return MemoryEstimate.from_items(items, build_extra=BOOL_BYTES * int(mesh.n_cells) + FLOAT32_BYTES * box_cells)


def focused_beam_memory_estimate(values, n_selected_cells, mesh):
    """FeatureType.memory_estimate of an FDFD focused_beam (fdfd_sources.FocusedBeamPhasor; n_selected_cells = the
    line's cells): its two incident rows (complex128) and the int64 operator rows they reach (4 grid rows, one cell
    beyond each span end) kept on the run backend, the host wave table of each right-hand side (focused_beam.
    wave_count: an upper bound, the NA and medium cuts unknown here) and the right-hand side's line-sized gather of
    the operator entries of those rows (fdfd_sources.one_sided_tfsf_rhs: no full-grid incident vector or operator
    product)."""
    n_along = max(int(n_selected_cells), 1)
    spacing = float(max(max(mesh.dx_cells), max(mesh.dy_cells)))   # the widest cell: the most waves
    n_waves = min(wave_count(n_along, spacing, float(values.get('waist') or spacing)), 4 * n_along + 1)
    return MemoryEstimate.from_items(
        host_items=(('focused beam wave table (along-line phases x waves, complex128, per right-hand side)',
                     COMPLEX128_BYTES * (n_along + 8) * n_waves),),
        run_items=(('focused beam incident rows (2 x complex128) and the operator rows they reach (int64)',
                    2 * COMPLEX128_BYTES * n_along + _INT64_BYTES * 4 * (n_along + 2)),),
        transient_items=((FOCUSED_BEAM_RHS_PHASE, 'operator entries of the rows the two TFSF rows reach '
                          f'({_TFSF_ENTRY_VALUES} x complex128 per gathered entry)',
                          _TFSF_ENTRY_VALUES * COMPLEX128_BYTES * _TFSF_LINE_ENTRIES * (n_along + 2)),))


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
    """FeatureType.memory_estimate of a pec_domain: `keep_arrays` bool keep masks of the engine on the PEC box (FDTD ez
    1, hz 2, FDFD / em_modes 0; taken as the selected cells, the box holds at least those) plus the bool full-grid
    union PEC mask; counted per feature, allocated by the first only."""
    def estimate(values, n_selected_cells, mesh):
        n_cells = int(mesh.n_cells)
        return MemoryEstimate.from_items(
            (('PEC masks', BOOL_BYTES * (keep_arrays * int(n_selected_cells) + n_cells)),),
            build_extra=(1 + keep_arrays) * BOOL_BYTES * n_cells)   # the fresh domain_mask (+ hz face_pec masks)
    return estimate


def conical_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_fdfd_conical (solvers/fdfd_conical, conical): 2 float32 state fields on the
    device (the 14 rendered-only ones and a solve's material reads on the host); host SuperLU of 3 unknowns per cell (or
    a cuDSS LDL^T: external), operators, materials, eigen Arnoldi work; a triangles mesh: _conical_fem_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _conical_fem_memory_estimate(settings_values, mesh, context)
    from .solvers.fdfd_conical import CONICAL_DEVICE_FIELDS, CONICAL_STATE_NAMES
    n_rendered = len(CONICAL_STATE_NAMES) - len(CONICAL_DEVICE_FIELDS)
    n_cells = int(mesh.n_cells)
    unknowns = 3 * n_cells
    eigen = eigen_solved(context.spec, context.physics_spec.name)
    # MUMPS / PARDISO: the LDL^T of D A (an LU with a Bloch phase) at the counted fill x superlu_bytes_scale
    general = bool(bloch_active_axes(settings_values))
    factorization = host_factorization(context.solvers, eigen, unknowns, symmetric=not general,
                                       backend=solver_backend(context.spec))
    on_device = factorization in CUDSS_FACTORIZATIONS
    role = EIGEN_ROLE if eigen else 'linear'
    host_items = ([] if on_device else
                  host_factor_items(factorization, 'SuperLU L + U factors (counted)',
                                    grid_fill(unknowns, factorization, 3), unknowns, 13 * unknowns,
                                    symmetric=not general, eigen=eigen, role=role))
    factor_labels = [label for label, _ in host_items]
    # fdfd_conical._conical_materials: float32 copies of the six arrays, one component's temporaries
    reads_item = ('material reads per assembly (6 x float32 copies, complex128 temporaries)',
                  (6 * FLOAT32_BYTES + 3 * COMPLEX128_BYTES) * n_cells)
    assembled_items = [('curl E, curl H, curl-curl and system matrix (sparse complex128, rough)',
                        30 * COMPLEX128_CSR_ENTRY_BYTES * unknowns),
                       ('cross-section operator parts of the assembly (sparse complex128, rough)',
                        36 * COMPLEX128_CSR_ENTRY_BYTES * n_cells),
                       ('kept materials (eps_xx, eps_yy, eps_zz, mu complex128, pec), Yee fields and centre phasors',
                        (4 + 6 + 6) * COMPLEX128_BYTES * n_cells + n_cells)]
    # the driven solve's vectors (ConicalPhysics._solve); an eigen study never runs a driven solve
    solution_items = [] if eigen else [('solution and rhs (complex128)', 2 * COMPLEX128_BYTES * unknowns)]
    host_items += [*assembled_items, *solution_items, reads_item,
                   (f'rendered centre fields ({n_rendered} x float32)', n_rendered * FLOAT32_BYTES * n_cells)]
    transient_items = []
    assembled = [HeldObject(reads_item[0], until='assemble')] + [label for label, _ in assembled_items]
    if eigen:   # conical.solve_conical_resonances
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        ldlt, polished, real_values = conical_search_flags(settings_values, context, factorization, unknowns)
        search_host, search_transient, search = _resonance_search(
            context, n_resonances, unknowns, on_device, 13 * unknowns, ldlt=ldlt, polished_double=polished,
            real_values=real_values, spectral_map='squared_cayley')
        transient_items += search_transient
        n_kept = kept_resonances(context, n_resonances)
        vectors_item = (f'resonance fields ({n_kept} x 6 components complex128)',
                        6 * n_kept * COMPLEX128_BYTES * n_cells)
        copies_item = ('real-gauge, shifted and symmetrized operator copies (sparse complex128, rough)',
                       3 * 13 * COMPLEX128_CSR_ENTRY_BYTES * unknowns)
        host_items += [*search_host, vectors_item, copies_item]
        factor_labels.append(copies_item[0])
    run_items, external_items, external_extra = [], [], 0
    solve_labels = [label for label, _ in solution_items]
    if on_device:   # cuDSS LDL^T (~13 entries per row): the lower-triangle CSR copies, vectors
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        if eigen:   # the resonance search's own factor
            own_items = own_cudss_search_items('the conical curl-curl operator', unknowns, 13 * unknowns, mixed)
            transient_items += own_items
            factor_labels += list(dict.fromkeys(label for _, label, _ in own_items))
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
        method = conical_resonance_method(
            settings_values, context, unknowns=unknowns, unknowns_text='three numbers per cell (E_x, E_y, E_z)',
            row_entries=13, n_resonances=n_resonances, tolerance_floor=conical_tolerance_floor,
            general=general, assembly_work=(CONICAL_ASSEMBLY_ITEM,), factorization=factorization,
            n_wanted=search['n_wanted'], n_basis=search['n_basis'], search=search,
            assembled=assembled, factor=factor_labels, kept_vectors=vectors_item[0])
    else:   # the 'linear' recipe's back end (cpu: host matrix on either backend), as definition_conical prices it
        from ...solvers.sparse_direct import expected_back_end
        linear = (context.solvers or {}).get('linear')
        wavelengths = study_wavelengths(settings_values, context)
        method = conical_driven_method(
            unknowns=unknowns, row_entries=13, wavelengths=wavelengths,
            occasion=rebuild_occasion(context, len(wavelengths)),
            k_z=settings_values['k_z'], symmetric=not general,
            back_end=expected_back_end(linear.values if linear is not None else {}, 'cpu',
                                       n_unknowns=unknowns),
            assembled=assembled, assembly_work=(CONICAL_ASSEMBLY_ITEM,), factor=factor_labels, solve=solve_labels,
            shown=())
    return MemoryEstimate.from_items(((f'state fields (e_intensity, q_abs: {len(CONICAL_DEVICE_FIELDS)} x float32)',
                                       len(CONICAL_DEVICE_FIELDS) * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,))


def conical_search_flags(settings_values, context, factorization, unknowns) -> tuple:
    """(ldlt, polished, real_values) of conical.solve_conical_resonances, shared by the memory items and the eigen time
    recipe: an LDL^T of D A unless a Bloch phase makes it an LU; the real-gauge operator is complex only with a cpml
    face, sigma_e / sigma_m or poles (real_cross_section_operator; never by k_z), so polished (search_single_basis'
    polished_double, beyond its own mixed cuDSS rule) = an LDL^T node on a complex operator (floored, conical's
    tolerance floor) or a host mixed LDL^T (mumps_mixed / pardiso_mixed from MIXED_EIGEN_MIN_UNKNOWNS); real_values:
    the filter stores A as float64."""
    from ...solvers.arpack_shift_invert import LDLT_FACTORIZATIONS
    ldlt = not bloch_active_axes(settings_values)
    real_values = real_cross_section_operator(settings_values, context)
    host_mixed = (factorization in HOST_DIRECT_FACTORIZATIONS and host_direct_precision(factorization) == 'mixed'
                  and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS)
    polished = ldlt and factorization in LDLT_FACTORIZATIONS and (not real_values or host_mixed)
    return ldlt, bool(polished), bool(real_values)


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
            element_order=order, **parts)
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
    from .fem_modes import (DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, estimated_unknowns,
                            operator_bytes, sample_basis_bytes)
    order = DISCRETIZATION_ORDERS[settings_values.get('discretization', 'quadratic')]
    n_elements = int(mesh.n_elements)
    unknowns = estimated_unknowns(n_elements, int(mesh.n_edges), int(mesh.n_nodes), order)
    factorization = eigen_factorization(context.solvers, unknowns)
    on_device = factorization in CUDSS_FACTORIZATIONS
    fem_entries = FEM_ENTRIES_PER_ROW[order] * unknowns
    search_host, search_transient, search = _resonance_search(   # the filter's A, B and W: one operator's entries each
        context, n_resonances, unknowns, on_device, fem_entries, basis_per_wanted, sparse_mass_entries=fem_entries,
        symmetric_search=True, spectral_map='squared_cayley')   # fem_bor / fem_conical
    n_kept = kept_resonances(context, n_resonances)
    vectors_label, n_vectors = (f'{n_kept}', n_kept) if n_orders is None else (
        f'{n_orders} x {n_kept}', n_orders * n_kept)
    factor_items = [] if on_device else host_factor_items(
        factorization, 'SuperLU L + U factors (counted fill)', vector_fem_fill(mesh, order), unknowns,
        fem_entries, symmetric=True, eigen=True, role=EIGEN_ROLE)
    blocks_item = (blocks_label, 2 * operator_bytes(unknowns, order))
    vectors_item = (f'resonance vectors ({vectors_label} x complex128)', n_vectors * COMPLEX128_BYTES * unknowns)
    bases_items = [('quadrature-point bases', sample_basis_bytes(n_elements, order))] if sample_bases else []
    display_item = ('nodal display fields (6 complex128 + 16 float64)',
                    28 * FLOAT64_BYTES * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)))
    # fem_em_base._element_materials: built on the host from float32 copies (no device temporaries)
    materials_item = ('element materials per solve (float32 copies; eps components, mu: 3 x complex128 per element)',
                      (6 * FLOAT32_BYTES + 3 * COMPLEX128_BYTES) * n_elements)
    host_items = factor_items + [blocks_item, *search_host, vectors_item, *bases_items, display_item, materials_item]
    transient_items = list(search_transient)
    external_items, external_extra = [], 0
    factor_labels = [label for label, _ in factor_items]
    if on_device:
        mixed = eigen_mixed(factorization, unknowns)
        own_items = own_cudss_search_items(operator_label, unknowns, fem_entries, mixed)
        transient_items += own_items
        external_items, external_extra = cudss_factor_items(operator_label, unknowns, fem_entries, mixed=mixed,
                                                            role=EIGEN_ROLE)
        factor_labels += list(dict.fromkeys(label for _, label, _ in own_items)) + [
            label for label, _ in external_items]
    methods = ()
    if method is not None:
        methods = (method(
            unknowns=unknowns, order=order, factorization=factorization, n_wanted=search['n_wanted'],
            n_basis=search['n_basis'], search=search,
            assembled=[HeldObject(materials_item[0], until='assemble'), blocks_item[0]]
            + [label for label, _ in bases_items],
            factor=factor_labels, kept_vectors=vectors_item[0], shown=(display_item[0],)),)
    return MemoryEstimate.from_items((('resonance state fields (2 x float32 per element)',
                                       2 * FLOAT32_BYTES * n_elements),), host_items=host_items,
                                     transient_items=transient_items, external_items=external_items,
                                     external_extra=external_extra, methods=methods)


def bor_memory_estimate(settings_values, mesh, context):
    """PhysicsType.memory_estimate of em_fdfd_bor (solvers/fdfd_bor, body_of_revolution): 2 float32 state fields on the
    device (the 13 rendered-only ones and a solve's material reads on the host); host SuperLU of 3 unknowns per cell
    (or a cuDSS LDL^T: external, or line_block factors), operators, vectors, eigen Arnoldi work, order-sum terms; a
    triangles mesh: _bor_fem_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _bor_fem_memory_estimate(settings_values, mesh, context)
    from .solvers.fdfd_bor import BOR_DEVICE_FIELDS, BOR_STATE_NAMES
    n_cells = int(mesh.n_cells)
    unknowns = 3 * n_cells
    eigen = eigen_solved(context.spec, context.physics_spec.name)   # the create's test (definition_bor._create)
    shifted = (context.solvers or {}).get('shifted')
    line_block = shifted is not None and shifted.solver_type.name == 'line_block'
    factorization = host_factorization(context.solvers, eigen, unknowns, backend=solver_backend(context.spec))
    on_device = not line_block and factorization in CUDSS_FACTORIZATIONS
    orders = [abs(int(order)) for order in settings_values.get('azimuthal_orders') or ()] or [
        abs(int(settings_values.get('azimuthal_order') or 0))]
    entries = int(math.ceil(_bor_entries_per_row(max(orders)) * unknowns))   # the largest order's pattern
    # MUMPS / PARDISO (not under a line_block shifted solver): the LDL^T of the complex symmetric operator; under
    # line_block the SuperLU heuristic is no one job's factor (untagged)
    role = EIGEN_ROLE if eigen else 'linear'
    factor_items = ([] if on_device else
                    host_factor_items(factorization if not line_block else 'superlu',
                                      'SuperLU L + U factors (counted)',
                                      grid_fill(unknowns, 'superlu' if line_block else factorization, 3), unknowns,
                                      entries, symmetric=True, eigen=eigen, role=None if line_block else role))
    assembled_items = [('curl, operator and assembly transients (sparse complex128, rough)',
                        30 * COMPLEX128_CSR_ENTRY_BYTES * unknowns),
                       ('kept BORAssembly (curl split C0 / C1, K0 / K1 / K2 of the axis class; sparse complex128, '
                        'rough)', 40 * COMPLEX128_CSR_ENTRY_BYTES * unknowns)]
    solution_item = ('solution, rhs and centre phasors (complex128)', (4 * 3 + 6) * COMPLEX128_BYTES * n_cells)
    materials_item = ('kept materials (eps_rr, eps_phiphi, eps_zz, mu complex128, pec) and Yee fields of the driven '
                      'solve', (4 + 6) * COMPLEX128_BYTES * n_cells + n_cells)
    # fdfd_bor._bor_materials: float32 copies of the six arrays, one component's complex128 temporaries
    reads_item = ('material reads per assembly (6 x float32 copies, complex128 temporaries)',
                  (6 * FLOAT32_BYTES + 3 * COMPLEX128_BYTES) * n_cells)
    n_rendered = len(BOR_STATE_NAMES) - len(BOR_DEVICE_FIELDS)
    host_items = factor_items + assembled_items + [
        solution_item, materials_item, reads_item,
        (f'rendered centre fields ({n_rendered} x float32)', n_rendered * FLOAT32_BYTES * n_cells)]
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
    transient_items = []
    if eigen:   # body_of_revolution.solve_bor_resonances, one per order of azimuthal_orders
        n_resonances = int(_study_values(context).get('n_resonances') or 1)
        search_host, search_transient, search = _resonance_search(   # one order's search at a time (symmetric=True)
            context, n_resonances, unknowns, on_device, entries, symmetric_search=True, spectral_map='squared_cayley')
        transient_items += search_transient
        n_kept = kept_resonances(context, n_resonances)
        vectors_item = (f'resonance fields ({n_orders} x {n_kept} x complex128)',
                        n_orders * n_kept * COMPLEX128_BYTES * unknowns)
        host_items += [*search_host, vectors_item]
    run_items, external_items, external_extra = [], [], 0
    if on_device:   # cuDSS LDL^T (_bor_entries_per_row): the lower-triangle CSR copies, vectors
        mixed = eigen_mixed(factorization, unknowns) if eigen else factorization == 'cudss_mixed'
        fill = FactorFill(_bor_factor_entries(int(mesh.nx), int(mesh.ny), bool(max(orders))))
        external_items, external_extra = cudss_factor_items('the BOR curl-curl operator', unknowns, entries,
                                                            dimensions=fill, mixed=mixed, role=role)
        if eigen:   # each order's resonance search factors on its own
            own_items = own_cudss_search_items('the BOR curl-curl operator', unknowns, entries, mixed)
            transient_items += own_items
        else:       # host_fdfd keeps the driven factor and refactorises it at the next order / wavelength
            kept_cudss_items(run_items, transient_items, unknowns, entries, mixed,
                             later_factorisations(context) or (order_sum and n_listed > 1), role='linear')
    room_sized = []
    if line_block and (eigen or order_sum):   # bor_line_block.order_factorizations: the bound order family, its factors
        # chunk_size(kept=True) of each axis class: one order's factor is what must fit (RoomSized: the run check takes
        # the chunk the room holds, the operator caches bound before it)
        from .bor_line_block import line_block_bytes
        max_orders = min(n_orders, MAX_CHUNK_SHIFTS)
        operator, factor = line_block_bytes((int(mesh.nx), int(mesh.ny)), shifted.values['precision'])
        run_items += solver_items('shifted', [
            ('line-block operator caches (K0 - k0^2 M, K1, K2)', operator),
            (f'line-block kept factors (1 of up to {max_orders} orders, sized to the free memory at run time)',
             factor)])
        room_sized.append(RoomSized(run_items[-1][0], factor, max_orders, LINE_BLOCK_MEMORY_FRACTION))
    elif line_block:   # fdfd_bor._solve_line_block: whole operators, no order family (K1 / K2 caches) bound
        # one bound operator and its factor; from two planned wavelengths a factorize_operators batch of as many as
        # the room holds (WavelengthBatchPlan.batch_count; RoomSized: the run check takes that batch)
        from .bor_line_block import driven_line_block_bytes
        from .fdfd_line_block import MAX_BATCH_WAVELENGTHS
        n_operators = max(min(_harmonic_wavelength_count(context), MAX_BATCH_WAVELENGTHS), 1)
        shape, precision = (int(mesh.nx), int(mesh.ny)), shifted.values['precision']
        label = ('line-block bound operator and its factor' if n_operators == 1 else
                 f'line-block bound operator and its factor, or a wavelength batch of up to {n_operators} operators '
                 '(block caches, residual CSRs, factors; sized to the free memory at run time)')
        run_items.append((solver_item('shifted', label), driven_line_block_bytes(shape, precision, 1, entries)))
        if n_operators > 1:
            room_sized.append(RoomSized(run_items[-1][0], driven_line_block_bytes(shape, precision, 2, entries) // 2,
                                        n_operators, LINE_BLOCK_MEMORY_FRACTION))
    methods = ()
    if eigen and not line_block:   # body_of_revolution.solve_bor_resonances per order on its own factor
        factor = [label for label, _ in factor_items + external_items] + (
            list(dict.fromkeys(label for _, label, _ in own_items)) if on_device else [])
        methods = (_bor_resonance_method(
            settings_values, context, sorted(set(orders)), unknowns=unknowns,
            unknowns_text='three numbers per cell (its radial, azimuthal and axial parts)',
            row_entries=round(entries / unknowns, 1), n_resonances=n_resonances, factorization=factorization,
            n_wanted=search['n_wanted'], n_basis=search['n_basis'], search=search,
            assembled=[label for label, _ in assembled_items]
            + [materials_item[0], HeldObject(reads_item[0], until='assemble')],
            assembly_work=(BOR_ASSEMBLY_ITEM,), factor=factor, kept_vectors=vectors_item[0],
            shown=(solution_item[0],)),)
    if not eigen and not line_block:   # the driven solve on the 'linear' factor (fdfd_bor._solve, _solve_order_sum)
        factor = ([label for label, _ in factor_items + run_items + external_items]
                  + [HeldObject(label, until='factorise') for phase, label, _ in transient_items
                     if phase == REFACTOR_PHASE])
        assembled = ([label for label, _ in assembled_items]
                     + [materials_item[0], HeldObject(reads_item[0], until='assemble')])
        methods = (_bor_driven_method(
            settings_values, context, unknowns, entries / unknowns, factorization,
            sorted(set(orders)) if n_listed else None, assembled=assembled, factor=factor,
            solve=[HeldObject(label, until='solve') for phase, label, _ in transient_items
                   if phase == CUDSS_SOLVE_PHASE],
            solution=[solution_item[0]] + [label for label, _ in order_sum_items],
            scan=[label for label, _ in drive_host]),)
    return MemoryEstimate.from_items(((f'state fields (e_intensity, q_abs: {len(BOR_DEVICE_FIELDS)} x float32)',
                                       len(BOR_DEVICE_FIELDS) * FLOAT32_BYTES * n_cells),),
                                     host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=methods,
                                     room_sized=room_sized)


def _bor_driven_method(settings_values, context, unknowns, row_entries, factorization, summed_orders, *, assembled,
                       factor, solve, solution, scan):
    """SolveMethod of em_fdfd_bor's driven solve over bor_memory_estimate's labels: one azimuthal order, or the order
    sum of summed_orders (one factor per order, the +m / -m terms of each source, summed at phi = 0)."""
    wavelengths = study_wavelengths(settings_values, context)
    occasion, recycled = '', False
    if summed_orders:
        formulation = curl_curl_formulation(azimuthal_order=tuple(int(order) for order in summed_orders))
        orders = ', '.join(str(order) for order in summed_orders)
        lead = f"For each azimuthal order ({orders}), Maxwell's equations link"
        factorised = 'once per azimuthal order' + (' and wavelength' if len(wavelengths) > 1 else '')
        solve_text = ("Per order, one solve per sign of the order (+m and -m) gives that order's electric field in "
                      'every cell.')
        fields_text = ('The orders are added into the field at the drawn plane (phi = 0), and the absorbed power is '
                       'averaged around the axis: the result you plot.')
    else:
        order = abs(int(settings_values.get('azimuthal_order') or 0))
        formulation = curl_curl_formulation(azimuthal_order=order)
        lead = f"For azimuthal order {order}, Maxwell's equations link"
        occasion = rebuild_occasion(context, len(wavelengths))   # fdfd_bor._refresh_system keeps a recyclable factor
        recycled = recycles(factorization, occasion)                # at the same omega, order and active set
        factorised = factorised_when(context, len(wavelengths), recycled=recycled)
        solve_text, fields_text = '', ''
    return driven_direct_method(
        field='electric field', unknowns=unknowns,
        unknowns_text='three numbers per cell (its radial, azimuthal and axial parts)',
        row_entries=round(row_entries, 1), wavelengths=wavelengths, factorised=factorised, role='linear',
        back_end=factorization, symmetric=True,
        assembled=assembled, factor=factor, solve=solve, solution=solution, assembly_work=(BOR_ASSEMBLY_ITEM,),
        assembly_extra=(BOR_PORT_MODES_ITEM, BOR_FOCUSED_BEAM_ITEM), assembly_lead=lead,
        assembly_terms=('azimuthal_order',), scan=scan, solve_text=solve_text, fields_text=fields_text,
        formulation=formulation, recycled=occasion if recycled else '')


def _bor_fem_memory_estimate(settings_values, mesh, context):
    """em_fdfd_bor on a triangles mesh (solvers/fdfd_bor_fem, fem_bor; eigenfrequency): _fem_resonance_memory_estimate
    per listed order (one order's resonance search and its own cuDSS factor at a time)."""
    from .fem_bor import FEM_BOR_ARNOLDI_BASIS_PER_WANTED
    from .fem_modes import FEM_ENTRIES_PER_ROW
    values = _study_values(context)   # eigenfrequency n_resonances, optomechanics n_optical_resonances
    n_resonances = int(values.get('n_resonances') or values.get('n_optical_resonances') or 1)
    orders = sorted({abs(int(order)) for order in settings_values.get('azimuthal_orders') or ()}) or [
        abs(int(settings_values.get('azimuthal_order') or 0))]

    def method(*, unknowns, order, **parts):   # fem_bor.solve_fem_bor_resonances per order: complex symmetric, no floor
        return _bor_resonance_method(
            settings_values, context, orders, unknowns=unknowns, row_entries=FEM_ENTRIES_PER_ROW[order],
            unknowns_text='numbers on the triangles (E_r and E_z along the edges, r E_phi at the nodes)',
            n_resonances=n_resonances, assembly_work=(FEM_BOR_ASSEMBLY_ITEM,), element_order=order, **parts)
    return _fem_resonance_memory_estimate(
        settings_values, mesh, context, n_resonances, max(len(settings_values.get('azimuthal_orders') or ()), 1),
        'assembled blocks K0 / K1 / K2 / M / W and the restricted operator (sparse, rough)', 'the BOR FEM operator',
        basis_per_wanted=FEM_BOR_ARNOLDI_BASIS_PER_WANTED, method=method)


def _bor_resonance_method(settings_values, context, orders, *, element_order=0, **arguments) -> SolveMethod:
    """SolveMethod of em_fdfd_bor's eigen search (body_of_revolution.solve_bor_resonances on Yee cells,
    fem_bor.solve_fem_bor_resonances on triangles of element_order: per listed azimuthal order one squared-Cayley
    solve_resonances of the complex symmetric operator on its own factor, no tolerance floor) through
    resonance_search_method; arguments = its unknowns .. shown as the estimate books them."""
    eigen = (context.solvers or {}).get(EIGEN_ROLE)
    method = resonance_search_method(
        target_wavelength=settings_values['wavelength'], basis_setting=eigen_subspace_size(context.solvers),
        tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)), tolerance_floor=0.0,
        general=False, spectral_map='squared_cayley', applied=(), operator_term='azimuthal_order',
        formulation=bor_formulation(orders, eigen=True, element_order=element_order), **arguments)
    if len(orders) > 1:
        method = replace(method, set_up=f"{method.set_up} The search runs once for each azimuthal order ("
                                        f"{', '.join(str(order) for order in orders)}), one after another, each "
                                        'with its own factor.')
    return method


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
    complex64 of every E and H point per study wavelength and member, the energy weights); on the host the kept
    real-metric assembly and the parked material arrays (definition_fdtd_bor._parked_material_arrays)."""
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
    # a side's decay vector exists only with sigma_e (E) / sigma_m (H) somewhere
    device, host = stepper_bytes(shape, order, z_pml_rows, radial_rows, lossy_e=context.material_sets('sigma_e'),
                                 lossy_h=context.material_sets('sigma_m'))
    items = [(f'stepper fields, coefficients, CPML psi and curl products ({n_members} stepper(s))', n_members * device)]
    # per pole and component ~1 E point per box cell: J (+ dP), drive, correction float32, int32 index
    pole_bytes = mask_bytes = 0
    for box_cells, n_poles, drude, lorentz in _pole_regions(context, 'xyz'):
        pole_bytes += box_cells * (drude * (3 * FLOAT32_BYTES + INT32_BYTES)
                                   + lorentz * (4 * FLOAT32_BYTES + INT32_BYTES))
        mask_bytes += n_poles * BOOL_BYTES * box_cells   # dispersive_regions cropped masks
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
    if n_wavelengths:   # solvers/fdtd_bor.BORHarmonic; its pulse's field_energy uploads the energy weights
        n_points = sum(sum(sizes) for sizes in layout_sizes(shape))
        run_items.append((f'harmonic accumulator ({n_wavelengths} wavelengths x complex64, every E and H point, '
                          f'{n_members} stepper(s))', n_members * n_wavelengths * COMPLEX64_BYTES * n_points))
        run_items.append((f'field energy weights (float32, every E and H point, {n_members} stepper(s))',
                          n_members * FLOAT32_BYTES * n_points))
    host_items = [('kept real-metric assembly (rough)', host)] + list(host_items)
    build_extra = 0
    from .definition_fdtd_bor import _parked_material_arrays   # lazy: definition_fdtd_bor imports this module
    parked = _parked_material_arrays(context.spec, context.registry, context.physics_spec, context.parameters)
    if parked:   # on the device through the material painting, on the host from create (before the engine)
        parked_bytes = FLOAT32_BYTES * len(parked) * int(mesh.n_cells)
        host_items.append((f"material arrays parked on the host ({', '.join(parked)}, float32)", parked_bytes))
        build_extra = parked_bytes - sum(size for _, size in items + trace_items)
    return MemoryEstimate.from_items(items + trace_items, build_extra=build_extra, host_items=host_items,
                                     run_items=run_items)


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
