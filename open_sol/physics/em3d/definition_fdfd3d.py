"""Model definition of the 3D FDFD physics type 'em_fdfd_3d': settings, the em_fdtd_3d material
vocabulary, features (PEC, resonance table; tetrahedra: driven dipole / volume current sources and the S-parameter
table), validation and the memory / run-time estimates (eigenfrequency, and the driven frequency_domain solve on
tetrahedra); registered by definition.register after em_fdtd_3d."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import C0, FACE_LABELS_3D, FACES_3D, TENSOR_MESH, TETRAHEDRON_MESH
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES,
                                     FLOAT64_BYTES, INT32_BYTES, MemoryEstimate, host_counted_lu_bytes,
                                     phase_before_items, solver_item, solver_items)
from ...core.mirror import mirror_faces, touch_factor
from ...core.solve_method import HeldObject
from ...fem.assembly3d import nedelec_stream_bytes
from ...fem.curved3d import curved_estimates
from ...model.definition_helpers import (DIFFUSION_DIRECT_BACK_ENDS, DISCRETIZATION_PARAM, eigen_factorization,
                                         eigen_role, eigen_search, eigen_subspace_size, element_order, evaluates_to,
                                         linear_host_direct_at, linear_solver_cudss, merged_materials,
                                         optimization_evaluations, parkable_material_arrays, plain_number,
                                         resolved_back_end, selected_material_data, superlu_size_issues, superlu_sized)
from ...model.definition_periodic import periodic_shift_of, periodic_shift_param, shifted_optics_issues
from ...model.schema import (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY, OPTOMECHANICS_STUDY, DomainRequirements,
                             FeatureType, Issue, Param, PhysicsType, SolverRole, coupling_reads_absorbed_power,
                             refusal_issue, solver_backend)
from ...solvers.arpack_shift_invert import (CUDSS_FACTORIZATIONS, LDLT_FACTORIZATIONS, MIXED_EIGEN_MIN_UNKNOWNS,
                                            MIXED_FACTORIZATIONS, arnoldi_basis_size)
from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, SELF_GUARDED_BACK_ENDS,
                                         vector_3d_size_issue)
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.nedelec_krylov import COARSE_FACTOR_ITEM as KRYLOV_COARSE_FACTOR_ITEM
from ...solvers.nedelec_krylov import GMRES_BASIS_ITEM, SMOOTHER_VECTORS_ITEM
from ...solvers.nedelec_krylov import coarse_back_end as krylov_coarse_back_end
from ...solvers.nedelec_krylov import coarse_unknowns as krylov_coarse_unknowns
from ...solvers.nedelec_krylov import coarse_yee_unknowns as krylov_coarse_yee_unknowns
from ...solvers.solve_steps import nedelec_krylov_steps
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver, expected_back_end
from ...solvers.nedelec_krylov import memory_items as krylov_memory_items
from ..em.definition_common import (DEFAULT_WAVELENGTH, EIGENFREQUENCY_STUDY, EM_FAMILY, POINT_SOURCE_SIGN,
                                    _refractive_index, all_solved_wavelengths, boundary_settings_params, eigen_solved,
                                    em_unset_values, make_validate_physics, physics_counter, HOST_DIRECT_NAMES,
                                    resonance_eigenpairs, shortest_solved_wavelength, single_object,
                                    source_slot_docs, state_arrays_read, window_lengths, cayley_search_time,
                                    kept_resonances, search_range_issues, searched_text,
                                    MIN_Q_FACTOR_PARAM, MODE_VOLUME_PARAM, Q_LIMIT_HELP, apply_min_q_factor)
from ..em.definition_bloch_bands import bloch_band_features, with_band_sweeps
from ..em.definition_fdfd import (_PHASE_PARAM, MIN_REGION_FRACTION_PARAM, resonance_region_memory_estimate,
                                  validate_resonance_table)
from ..em.eigenfrequency import (REGION_COLUMN, ResonanceRegion, ResonanceTable, resonance_filter_time_item,
                                 resonance_table_result, single_basis_search)
from ..em.resonance_extras import resonance_table_callback
from ..em.memory_estimates import (EIGEN_PHASE, EIGEN_ROLE, _reduced_sweep_bytes, _study_values, band_sweep_items,
                                   cudss_factor_items, eigen_mixed, host_factor_items, kept_cudss_items,
                                   later_factorisations, own_cudss_search_items, real_cross_section_operator,
                                   resonance_search_items, resonance_search_method, resonance_search_parts)
from ..em.mode_methods import resonance_search_sizes, study_wavelengths
from ..em.solve_methods_fdfd import DUAL_VOLUMES, curl_curl_formulation, driven_direct_method, factorised_when
from .boundaries3d import AXES, FACE_TYPES_3D, MIRROR_TYPES_3D
from .definition import (_BC_CHOICE_LABELS, _BC_TIP, _DIPOLE_PARAMS, _MATERIAL_PROPERTIES, _MATERIAL_SCHEMA,
                         _OPTIONAL_MATERIAL_SCHEMA, _PML_VISIBLE_3D, _SLOT_ARRAYS, _allocated_arrays, _apply_pec,
                         _boundary_config, _ignored_bloch_issues, _pec_memory, _validate_pec, _validate_point,
                         _validate_z_faces, write_dispersive_regions_3d)
from .physics3d import MATERIAL_ARRAYS
from .definition_sources3d import domain_sizes
from .definition_fem_design3d import DESIGN_FEATURES, DRIVEN_STUDIES, design_wavelength_count
from .definition_fem_envelope3d import BEAM_ENVELOPE, ENVELOPE_FEATURES
from .definition_fem_far_field3d import FAR_FIELD, FAR_FIELD_FEATURES
from .definition_fem_floquet3d import PERIODIC_PORT, PERIODIC_PORT_FEATURES, periodic_port_count
from .definition_fem_nonlinear3d import HARMONIC_GENERATION, NONLINEAR_FEATURES, mixing_time_counts
from .definition_fem_ports3d import WAVE_PORT, WAVE_PORT_FEATURES
from .definition_fem_surface3d import SURFACE_FEATURES, has_reactive_surface
from .definition_saved_light import SAVED_LIGHT
from .definition_tensor3d import SHEAR_PARAMS, port_normal_issue
from .fdfd3d import ARNOLDI_BASIS_PER_WANTED, ARPACK_TOLERANCE_FLOOR, FDFDPhysics3D
from .fem3d import YEE_EQUIVALENT_UNKNOWNS
from .fem_absorption3d import ABSORPTION_CHUNK_ELEMENTS
from .fem_solver3d import FEMResonancePhysics3D
from .fem_tensor3d import GYRATION_ARRAYS_3D, SHEAR_ARRAYS, TENSOR_ARRAYS, mirror_refusal
from .renderer_fdfd3d import FDFDRenderer3D
from .renderer_fem3d import DESIGN_FIELD_INFOS

TYPE_NAME = 'em_fdfd_3d'
_ASSEMBLY_ITEM = 'curl-curl assembly'       # label of the eigen assembly's run-time item (the solve method names it)
_DRIVEN_ASSEMBLY_ITEM = 'Nedelec driven assembly'   # the driven solve's assembly run-time item (its method names it)
_ABSORPTION_ITEM = 'absorbed power integrals'   # fem_absorption3d after every driven solve (run-time item)
_GRIDS = (TENSOR_MESH, TETRAHEDRON_MESH)   # PhysicsType / FeatureType.grids: tetrahedra = FEMResonancePhysics3D (T4b)
_DRIVEN_GRIDS = (TETRAHEDRON_MESH,)        # the driven (frequency_domain) solve and its features: tetrahedra only
# 'linear' of the driven solve (frequency_domain on tetrahedra only; the Yee path stays eigen-only): host SuperLU,
# MUMPS / PARDISO or a cuDSS LDL^T of the complex symmetric K - k0^2 M + sum B (LU with a Bloch phase or a
# nonsymmetric term) through factorize_host, one factor per frequency refactorised in place (plan / analysis reused);
# cusolver_qr refused (factorize_host would silently run SuperLU). Automatic on the gpu: cudss_mixed (the eigen role's
# choice: the 3D factor's memory binds first; refinement brings every column to double accuracy)
# opt-in nedelec_krylov (solvers.nedelec_krylov): GMRES with the degree-1 p-multigrid, for degree-2 models whose
# direct factor does not fit
KRYLOV_TYPE = 'nedelec_krylov'
DRIVEN_LINEAR_ROLE = SolverRole('general', 'sparse_direct', studies=DRIVEN_STUDIES, precisions=('double',),
                                opt_in_types=(KRYLOV_TYPE,),
                                setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                auto_back_ends={TETRAHEDRON_MESH: 'cudss_mixed'})
# tetrahedra: stored entries per Nedelec row (degree 1 ~18, degree 2 ~45; fem3d YEE_EQUIVALENT_UNKNOWNS) and Nedelec
# unknowns per element (TetrahedronMeshEstimate counts: degree 1 = edges, degree 2 = 2 (edges + faces))
_NEDELEC_ROW_ENTRIES = {1: 18, 2: 45}
_ROW_ENTRIES = 13              # stored entries per E unknown of the curl-curl operator (self, 4 + 4 + 4 neighbours)
_CURL_ENTRIES = 4              # per row of curl_e / curl_h
# run-time estimate: host bytes moved per stored operator entry by one assembly (scipy krons, curl products, live-map
# slicing, the face eps; a guess to calibrate from the summary's assembly_seconds)
ASSEMBLY_BYTES_PER_ENTRY = 600
# run-time estimate: SuperLU of the 3-component curl-curl (nested dissection) over the 3D 7-point complex curve at the
# same unknowns n = 3 x cells (theory ~3: denser separators). Mie sphere example: 7.7 at 18^3 and 6.4 at 19^3 cells,
# 8.7 at 26^3: above ~2.5e4 unknowns the factor grows ~n^0.3 faster than the curve (9.6 s -> 95 s from 19^3 to 26^3,
# n^2.44 vs the curve's extrapolated 2.12; the profile's 3D curve stops at 27,000 unknowns)
CURL_CURL_LU_SCALE = 7.0
CURL_CURL_LU_GROWTH_FROM = 2.5e4
CURL_CURL_LU_GROWTH_EXPONENT = 0.3
# run-time estimate, cpml models: Arnoldi operator applications per basis vector per cell along the box (PML modes near
# the target get denser on finer grids; 5 k basis: 457 / 80 at 26^3 cells (Mie sphere example), 307 / 80 at 19^3 (its
# staircase eighth-sphere test grid), ~240 / 80 at 18^3 (from 263 with a 3 k basis); linear fits within the guess range)
APPLICATIONS_PER_BASIS_PER_AXIS_CELL = 0.22
# run-time estimate, the polished search (solve_resonances stops its Krylov-Schur at 1e-6, then Rayleigh quotients: a
# mixed factorization, or any LDL^T of a cpml model; no Bloch phase): restarts of the first pass. The count itself is
# the code's (arpack_shift_invert.krylov_schur_applications: the basis 5 x wanted expanded once, 2 x wanted vectors
# again per restart). Single passes of the tetrahedral Mie example (1 resonance, basis 60): 1 restart on 6,592
# tetrahedra (84 applications), 2 on 7,453 (108). A PML widening (eigenpairs doubled, the decomposition resumed: the
# new half of the basis and its restarts) is not counted: whether the PML filter leaves too few resonances is known
# only from the run. With 3 resonances asked the same model took 192 = 80 + 32 + 80, the Yee example 320; the guess
# range covers one widening
POLISHED_RESTARTS_GUESS = 1.5
# A4: counted host SuperLU bytes (host_counted_lu_bytes of nedelec_factor_entries: the nested-dissection fill; SuperLU
# orders by MMD, so its real factor is larger) of a tetrahedral Nedelec operator from which its host SuperLU factor
# takes tens of seconds: the cpu default warns, and a gpu 'auto' runtime raises with the remedy instead of falling
# back to SuperLU after a cuDSS refusal (em3d_fdfd_tetrahedra, 44k unknowns: gstrf 47.5 s; Mie examples 35-48 s).
# Uncalibrated: compare the check's counted 'eigen solver: SuperLU L + U factors' item with a measured @cpu factor time
NEDELEC_SUPERLU_SLOW_BYTES = 256 * 2 ** 20

# ---- settings ----
_BC_HELP = ('The em_fdtd_3d faces on the same Yee grid: cpml = complex stretch s = kappa + sigma / (alpha + j omega '
            'eps0) of the pml_* settings in pml_cells extra cells, frozen at the target wavelength (resonances near '
            'it see the right stretch); pec = tangential E 0 at the centres of the outermost cell layer (it becomes '
            'conductor); pmc = tangential H 0 on the outer face of the outermost cell (pec and pmc walls lie half a '
            'cell apart); periodic on both faces of an axis, Bloch phase bloch_k<axis>. Mirror planes on the domain '
            'edge itself (any face): symmetric = E mirror-even (PMC plane), antisymmetric = E mirror-odd (PEC plane); '
            'a ghost cell outside holds the image. Each mirror halves the direct-solve unknowns; the eigenfrequency '
            'setting parity_sectors solves every parity of the mirror faces in turn. Unknowns are the live E faces '
            'only (faces between two PEC cells, the normal E on a symmetric plane and ghost cells dropped).')


_BLOCH_HELP = ('Bloch wave vector k along this axis, used only when both its faces are periodic: fields repeat with '
               'exp(-j k L) per period L (the meshed period; exp(+j omega t)); k and k + 2 pi / L are the same state; '
               '0 = plain periodic. The resonances at fixed k are the lattice bands at that k (a band diagram: sweep a '
               'parameter, or on a tensor mesh the feature bloch_bands from few solves); the operator becomes complex '
               '(no extra unknowns). Typical pi / L at the zone edge.')


def _bloch_params():
    return tuple(Param(
        f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m',
        visible_if=((f'bc_{axis}_lo', ('periodic',)),),
        help=_BLOCH_HELP,   # axis-free: describe prints it once for the three axes
        tip=('Phase change per metre along this axis, for periodic faces: from one period to the next the phase of '
             'the wave steps by this value times the period.\n\n0 means no phase step; pi divided by the period is '
             'the largest distinct one. Swept, it gives the bands of a periodic structure.'))
        for axis in AXES)


_SHIFTED_CELL_FEATURES = ('pec_domain', 'resonance_table')   # local: read no period


def _settings():
    """bc_<face> for the six faces, the shared pml_* settings (visible with any cpml face), wavelength (the target) and
    bloch_k<axis>."""
    faces = tuple(Param(f'bc_{face}', 'choice', 'pec', label=FACE_LABELS_3D[face], choices=FACE_TYPES_3D,
                        help=_BC_HELP, tip=_BC_TIP, choice_labels=_BC_CHOICE_LABELS) for face in FACES_3D)
    pml = tuple(replace(param, visible_if=_PML_VISIBLE_3D) for param in boundary_settings_params(_BC_HELP)
                if param.name.startswith('pml_'))
    wavelength = Param(
        'wavelength', 'float', DEFAULT_WAVELENGTH, label='Target wavelength', unit='m', min=0.0, min_exclusive=True,
        help='Vacuum target wavelength lambda_t: the eigenfrequency study returns the resonances nearest it. '
             'Where a nearer one below the target frequency could be missing, a second search at a longer wavelength '
             'collects it (one more factorisation; the log says down to which frequency the list is complete). The '
             'operator is assembled at omega_t (sigma_e and poles as eps(omega_t), PML stretch at omega_t), so a '
             'resonance is exact for non-dispersive PML-free models, else accurate to first order in |omega / omega_t '
             '- 1|: for an accurate Q of an open or dispersive resonator set it near the resonance and re-run. It may '
             'coincide with a resonance (shift 1e-4 above lambda_t^-2). Mesh: >= 10 (better 20) cells per lambda_t / '
             'n. Typical 0.4e-6 to 2e-6 m. frequency_domain (tetrahedra): the study wavelengths replace it.',
        tip='Wavelength in metres near which the resonances are searched: 1.55e-6 for 1550 nm.\n\nSet it close to the '
            'resonance you want; the result is most accurate near it. A frequency-domain study uses its own '
            'wavelengths instead.')
    discretization = replace(
        DISCRETIZATION_PARAM,
        tip=('Order of the finite elements on a tetrahedron mesh; ignored on a rectangular-cell mesh.\n\n'
             '- Quadratic: far more accurate for the same mesh, the usual choice.\n'
             '- Linear: cheaper per element, needs a much finer mesh.'),
        help=('Nedelec (first kind) degree on a tetrahedra mesh (ignored on tensor): quadratic (degree 2, 20 '
              'unknowns per element: 2 per edge and face) or linear (one per edge); straight-sided elements (curved '
              'surfaces faceted at the mesh size).'))
    shift = periodic_shift_param(
        "Tetrahedra of mesher 'builtin' (equal cells along x that fit the shift; objects are followed by whole "
        'elements) and the eigenfrequency study only, with the features ' + ', '.join(_SHIFTED_CELL_FEATURES) + '.',
        face_setting=True)
    return faces + pml + (wavelength,) + _bloch_params() + (discretization, shift)


def _domain_requirements(settings_values):
    config, shift = _boundary_config(settings_values), periodic_shift_of(settings_values)
    if not shift:   # the builtin split is periodic by itself
        return DomainRequirements(boundary_config=config)
    return DomainRequirements(boundary_config=config, periodic_shift=shift,
                              periodic_axes=tuple(axis for axis in AXES if config.periodic(axis)))


# ---- create ----
def _create(ctx, physics_spec, settings_values):
    """FDFDPhysics3D at the wavelength setting with the 'eigen' solver and the dispersive poles of every material region
    (definition.write_dispersive_regions_3d); on a 'tetrahedra' mesh FEMResonancePhysics3D (Nedelec elements of the
    element_order setting; the 'linear' role of a frequency_domain study for its driven solves). A role the study does
    not use is absent (SolverRole.studies): its consumer then holds a private default it never runs."""
    solvers = ctx.solvers(physics_spec.name)
    eigen_solver = solvers.get('eigen')
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        order = element_order(settings_values)
        linear_solver = solvers.get('linear')
        physics = FEMResonancePhysics3D(ctx.domain, _boundary_config(settings_values),
                                        wavelength=settings_values['wavelength'], eigen_solver=eigen_solver,
                                        element_order=order, linear_solver=linear_solver)
        if getattr(eigen_solver, 'fallback_factorization', None) is not None:   # A4: bound the SuperLU fallback
            eigen_solver.fallback_refusal = _nedelec_fallback_refusal(ctx.domain.mesh, order)
        if (isinstance(linear_solver, SparseDirectSolver)   # A4 for the driven factor (nedelec_krylov: none)
                and linear_solver.fallback_back_end is not None):
            linear_solver.fallback_refusal = _nedelec_fallback_refusal(ctx.domain.mesh, order, 'linear')
    else:
        physics = FDFDPhysics3D(ctx.domain, wavelength=settings_values['wavelength'], eigen_solver=eigen_solver)
    write_dispersive_regions_3d(ctx, physics)
    materials = ctx.domain.materials
    materials.park([name for name in _parked_material_arrays(ctx.spec, ctx.registry, physics_spec, ctx.parameters)
                    if name in materials.property_names()])
    return physics


def _parked_material_arrays(spec, registry, physics_spec, parameters) -> tuple:
    """MaterialGrid arrays em_fdfd_3d moves to the host at create (tensor grids; the assembly reads them through
    to_host, the renderer's eps_r window and state() through device_array: em3d sub file "em_fdfd_3d"): the em3d
    material arrays under the shared rule (definition_helpers.parkable_material_arrays), minus those whose state field
    a material expression or field_transfer reads (em definition_common.state_arrays_read)."""
    try:
        if spec.mesh_of(physics_spec).kind != TENSOR_MESH:
            return ()
    except (KeyError, ValueError, AttributeError):   # reported by validate
        return ()
    arrays = parkable_material_arrays(spec, registry, physics_spec, parameters,
                                      {param.name for param in _MATERIAL_PROPERTIES},
                                      MATERIAL_ARRAYS)
    read = state_arrays_read(spec, registry, physics_spec.name, arrays)
    return tuple(array for array in arrays if array not in read)


# ---- off-diagonal permittivity (fem_tensor3d header; tetrahedra only) ----
_GYRATION_HELP = (
    'Component g_{axis} (real) of the gyration vector g of a magneto-optic material, parallel to its magnetisation: D '
    '= eps E + j E x g (exp(+j omega t)), i.e. eps_ij += j e_ijk g_k: eps_xy = +j g_z, eps_yz = +j g_x, eps_zx = +j '
    'g_y and the opposite sign transposed (Hermitian: a real g absorbs nothing; the same convention as em_fdfd_hz and '
    'em_modes). g flips with the magnetisation. Light along g has n^2 = eps -/+ g for E ~ (1, +/-j) and turns its '
    'polarisation by -pi g d / (lambda n) about +g, the same way in both directions. Ce:YIG at 1550 nm (library '
    'ce_yig): |g| = theta_F lambda n / pi ~ 0.009. em_fdfd_3d on a tetrahedra mesh: the matrix is not symmetric '
    '(general LU: about twice the factor memory; S_ij(g) = S_ji(-g)). Refused: tensor mesh, inverse design, '
    'optomechanical_coupling, wave_port / periodic_port / far_field faces in the material, and symmetric / '
    'antisymmetric faces other than those normal to {axis}. Allocated only when a material sets it.')
_GYRATION_TIP = (
    'Strength of the magneto-optic effect of a material magnetised along {axis}, such as cerium-doped yttrium iron '
    'garnet. Light then travels differently forward and backward, as in optical isolators and circulators. Usually '
    'empty; needs a tetrahedron mesh.\n\n'
    'About 0.009 for cerium-doped garnet at 1550 nm; reversing the magnetisation flips its sign.')
_FEM_MATERIAL_PROPERTIES = _MATERIAL_PROPERTIES + SHEAR_PARAMS + tuple(   # eps_xy / _xz / _yz: definition_tensor3d
    Param(name, 'float', 0.0, label=f'Gyration, {name[-1]} (magneto-optic)', unit='1', field_dependent=True,
          expands_to=(name,), help=_GYRATION_HELP.format(axis=name[-1]), tip=_GYRATION_TIP.format(axis=name[-1]))
    for name in GYRATION_ARRAYS_3D)
_FEM_OPTIONAL_MATERIAL_SCHEMA = {**_OPTIONAL_MATERIAL_SCHEMA, **{name: (0.0, (name,)) for name in TENSOR_ARRAYS}}
_TENSOR_FACE_FEATURES = {PERIODIC_PORT: 'periodic port', FAR_FIELD: 'far field'}   # diagonal media only
_STRAIN_OPTIC_3D_COUPLING = 'solid_em_strain_optic_3d'   # = coupling.definitions_strain_optic3d (not imported)
TENSOR_ASSEMBLY_SHARE = 0.5   # off-diagonal terms: share of the assembly time added (uncalibrated)


def _set_tensor_names(vctx) -> dict:
    """{material name: (its merged properties, TENSOR_ARRAYS names it may set non-zero)} of the selected materials."""
    found = {}
    for material, properties, _ in selected_material_data(vctx.spec):
        names = tuple(name for name in TENSOR_ARRAYS
                      if evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0))
        if names:
            found[material.name] = (properties, names)
    return found


def _wave_port_normal(params) -> str:
    """Normal axis 'x' / 'y' / 'z' of a wave_port feature's params."""
    return params.get('normal', 'x') if params.get('location') == 'interior_plane' else params.get('face', 'x_lo')[0]


def _tensor_issues(vctx, physics_spec, settings_values, path):
    """Off-diagonal eps_xy / _xz / _yz and gyration materials: an error on a tensor mesh and for inverse design with a
    gyration, a refusal for a mirror face the tensor does not keep, a warning for an indefinite symmetric tensor, infos
    of what must stay outside the material (ports, far field, design objects: the build and the solve refuse)."""
    found = _set_tensor_names(vctx)
    if not found:
        return []
    try:
        kind = vctx.spec.mesh_of(physics_spec).kind
    except KeyError:   # reported by validate
        return []
    names = [name for name in TENSOR_ARRAYS if any(name in listed for _, listed in found.values())]
    where = f"{', '.join(names)} of {', '.join(repr(name) for name in found)}"
    if kind != TETRAHEDRON_MESH:
        return [Issue('error', path, f'{where}: the Yee grid (mesh kind {kind}) of em_fdfd_3d holds a diagonal '
                                     "permittivity only; use a 'tetrahedra' mesh for a turned crystal or a "
                                     'magneto-optic material (em_fdtd_3d steps a turned crystal in time)')]
    issues = []
    refusal = mirror_refusal(names, {face: settings_values[f'bc_{face}'] for face in FACES_3D})
    if refusal is not None:
        issues.append(refusal_issue(vctx.spec, path, *refusal))
    gyrotropic = [name for name in names if name in GYRATION_ARRAYS_3D]
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        if gyrotropic:
            issues.append(Issue('error', path, f"inverse design refuses {', '.join(gyrotropic)}: the operator of a "
                                               'magneto-optic medium is not complex symmetric, so the forward factor '
                                               'cannot solve the adjoint system'))
        else:
            issues.append(Issue('info', path, f'{where}: held fixed by the optimization; the design objects must not '
                                              'be made of it (the design writes an isotropic permittivity)'))
    if vctx.spec.study.type == OPTOMECHANICS_STUDY:   # physics.mechanics.optomechanics_3d refuses it at the solve
        issues.append(refusal_issue(vctx.spec, path, f'{where}: the optomechanical coupling knows a diagonal '
                                                     'permittivity only',
                                    'the overlap integrals and the energy use the diagonal alone, so the coupling is '
                                    'off by about the ratio of the off-diagonal entries to the diagonal'))
    for material_name, (properties, _) in found.items():
        isotropic = properties.get('eps_r', 1.0)
        diagonal = [plain_number(isotropic if properties.get(name) is None else properties[name], vctx.parameters)
                    for name in ('eps_xx', 'eps_yy', 'eps_zz')]
        shear = [0.0 if properties.get(name) is None else plain_number(properties[name], vctx.parameters)
                 for name in SHEAR_ARRAYS]
        if any(value is None for value in diagonal + shear) or min(diagonal) <= 0.0:
            continue   # a field-dependent value or a metal
        xy, xz, yz = shear
        tensor = np.array([[diagonal[0], xy, xz], [xy, diagonal[1], yz], [xz, yz, diagonal[2]]])
        if not np.linalg.eigvalsh(tensor)[0] > 0.0:
            issues.append(Issue('warning', ('material', material_name),
                                'the permittivity tensor has a principal value <= 0 although its diagonal is positive: '
                                'no transparent crystal has one; check eps_xy, eps_xz, eps_yz against the products of '
                                'the diagonal values'))
    known = {**_TENSOR_FACE_FEATURES, **({WAVE_PORT: 'wave port'} if gyrotropic else {})}
    faces = list(dict.fromkeys(known[feature.type] for feature in physics_spec.features
                               if feature.enabled and feature.type in known))
    ports = [(feature.name, _wave_port_normal(feature.params)) for feature in physics_spec.features
             if feature.enabled and feature.type == WAVE_PORT]
    issue = port_normal_issue([name for name in names if name in SHEAR_ARRAYS], where, ports, path)
    if issue is not None:
        issues.append(issue)
    if faces:
        issues.append(Issue('info', path, f"{where}: the faces of {', '.join(faces)} must not touch the material "
                                          '(their waves are those of a diagonal permittivity; the solve refuses it): '
                                          'end it in front of them, e.g. with a layer of the same diagonal '
                                          'permittivity'))
    return issues


def _gyrotropic(context) -> bool:
    """A material sets a gyration: the operator is not complex symmetric (general LU, no polish)."""
    return any(context.material_sets(name) for name in GYRATION_ARRAYS_3D)


def _tensor_host_items(context, n_elements) -> tuple:
    """Host values of the off-diagonal terms (fem_tensor3d.TensorMaterials3D: up to six float64 and an index per
    element, an upper figure: every element) and of the coupled shear changes (solid_em_strain_optic_3d: three float32
    kept, three more float64 per element while assembling), () without any."""
    name = context.physics_spec.name
    coupled = any(coupling.enabled and coupling.type == _STRAIN_OPTIC_3D_COUPLING and coupling.target == name
                  for coupling in context.spec.couplings)
    if not coupled and not any(context.material_sets(name) for name in TENSOR_ARRAYS):
        return ()
    items = (('off-diagonal permittivity and gyration per element (upper figure)', n_elements * 7 * FLOAT64_BYTES),)
    if coupled:
        items += (('coupled off-diagonal permittivity changes per element',
                   n_elements * 3 * (FLOAT32_BYTES + FLOAT64_BYTES)),)
    return items


# ---- features ----
_RESONANCE_TABLE_DESCRIPTION = (
    "Resonances of the last eigenfrequency solve, nearest the target first. Result 'table', one row per resonance: "
    'resonance_number (1-based rank by |omega - omega_target|), wavelength = 2 pi C0 / Re(omega) [m], frequency = '
    'Re(omega) / (2 pi) and frequency_imag = Im(omega) / (2 pi) [Hz] (exp(+j omega t): > 0 decays), q_factor = '
    'Re(omega) / (2 Im(omega)) (negative = growing, non-physical, '
    'usually a PML artefact), pml_fraction (share of the electric energy sum |Re eps| |E|^2 dV on E '
    'faces in PML and padding cells: > 0.5 dropped; above ~1e-2 the PML shapes the resonance: widen the cladding); '
    'extras target_wavelength [m], selected_resonance. With parity_sectors each sector has its own table '
    '(Results.sector_result). Optional domain selection = a region (e.g. a box around the cavity core): the table '
    f'then ends with {REGION_COLUMN[0]} (the same energy share on the E faces of the selected cells, each owning its '
    '+x / +y / +z faces; a mirror-plane face counts with the ghost cell, so a region on a mirror face reads a little '
    'low; on tetrahedra the dofs of the selected elements), and resonances below min_region_fraction are dropped like '
    "PML modes (rows, snapshots and resonance numbers skip them). One region per physics; 'all' is refused."
    + Q_LIMIT_HELP)


_RESONANCE_TABLE_PARAMS = (MIN_REGION_FRACTION_PARAM, MIN_Q_FACTOR_PARAM, MODE_VOLUME_PARAM)


def _apply_resonance_table(ctx, solver, feature_spec, values, selection):
    """ResonanceTable marker; with a selection its ResonanceRegion (host bool per full-grid cell, or per element on
    tetrahedra) goes to the solver, and the min_q_factor."""
    apply_min_q_factor(solver, values)
    if not selection.entities:
        return ResonanceTable()
    if selection.is_all:
        raise ValueError(f"resonance_table '{feature_spec.name}' selects 'all': select the cavity objects")
    tetrahedra = ctx.domain.grid_kind == TETRAHEDRON_MESH
    cells = np.zeros(ctx.domain.n_elements if tetrahedra else solver.shape, dtype=bool)
    for name in selection.objects:
        if tetrahedra:
            _, mask = ctx.object_window_mask(name)
            cells |= np.asarray(to_host(mask), dtype=bool)
        else:
            window, mask = ctx.object_box_mask(name)
            cells[window] |= np.asarray(to_host(mask), dtype=bool)
    region = ResonanceRegion(cells=cells, min_fraction=float(values['min_region_fraction']))
    solver.set_resonance_region(region)
    return ResonanceTable(region)


# ---- driven features (frequency_domain on tetrahedra: fem_driven3d, FEMResonancePhysics3D.solve_harmonic) ----
_DRIVEN_DIPOLE_PARAMS = (
    _DIPOLE_PARAMS[0],
    Param('current_moment', 'float', 1e-12, label='Current moment', unit='A m',
          tip='Current times length of the tiny current element. Fields scale linearly with it; the default is fine.',
          help='Current moment phasor amplitude I l of J = I l e^{j phase} u delta(x - x0) in the element holding the '
               'point (load I l u . W_i(x0) j omega mu0), so the field is mesh-independent; a dipole in vacuum '
               'radiates eta0 k^2 (I l)^2 / (12 pi) W (1e-12 A m at 1 um: ~4e-10 W), the em_fdtd_3d dipole_source '
               'amplitude. ' + POINT_SOURCE_SIGN),
    _PHASE_PARAM,
)
_CURRENT_DENSITY_PARAMS = tuple(
    Param(f'current_density_{axis}', 'float', 1.0 if axis == 'z' else 0.0, label=f'Current density {axis}',
          unit='A/m^2',
          tip=f'Uniform electric current density along {axis} in the selected objects, in amperes per square metre.',
          help=f'Component {axis} of the uniform current density J in the selected elements (load j omega mu0 int W_i '
               '. J dV, exact for a constant J). ' + POINT_SOURCE_SIGN)
    for axis in AXES) + (_PHASE_PARAM,)
_SOURCE_POWER_TEXT = ("Result 'xy' versus wavelength (ascending): power [W] = 1/2 Re int E . J* dV delivered by this "
                      'source with every source on (radiated plus absorbed; a dipole alone in vacuum: eta0 k^2 '
                      '(I l)^2 / (12 pi)), extras frequency, wavelength.')
_S_TABLE_DESCRIPTION = (
    "S matrix of every solved wavelength from the port excitations (boundary-term features such as ports: each "
    "excitation a column, incident power 1 W, power waves: |S_ij|^2 = power out of excitation i per W into j). "
    "Result 'table', one row per wavelength (ascending): wavelength [m], frequency [Hz], then S<i>_<j>_re, "
    'S<i>_<j>_im for every row i, column j (1-based, in the order of the port features and their modes); extras '
    'labels (the excitation names: the port label, or label:mode for several modes). Needs at least one port.')


def _apply_driven_dipole(ctx, solver, feature_spec, values, selection):
    name = single_object(selection, feature_spec, 'point')
    return solver.add_dipole(*ctx.point_position(name), values['dipole_axis'], values['current_moment'],
                             phase=values['phase'], label=feature_spec.name)


def _apply_volume_current(ctx, solver, feature_spec, values, selection):
    if selection.is_all:   # refused by _validate_volume_current
        raise ValueError(f"volume_current '{feature_spec.name}' selects 'all': select the source objects")
    mask = None
    for name in selection.objects:
        _, object_mask = ctx.object_window_mask(name)   # tetrahedra: (all elements,), element mask
        mask = object_mask.copy() if mask is None else mask | object_mask
    phasor = np.exp(1j * math.radians(float(values['phase'])))
    density = [values[f'current_density_{axis}'] * phasor for axis in AXES]
    return solver.add_volume_current(mask, density, label=feature_spec.name)


def _source_power_result(session, solver, source, feature_spec, options):
    """'xy' delivered power of one driven source per solved wavelength (_SOURCE_POWER_TEXT)."""
    items = solver.driven_record_items()
    if not items:
        raise ValueError('not solved yet: the source power needs a frequency_domain study')
    wavelengths = np.array([wavelength for wavelength, _ in items])
    power = np.array([record['source_powers'][source.label] for _, record in items])
    return {'kind': 'xy', 'x': wavelengths, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Delivered power',
            'series': {'power': power}, 'series_units': {'power': 'W'}, 'frequency': C0 / wavelengths,
            'wavelength': wavelengths.copy()}


def _s_parameter_result(session, solver, marker, feature_spec, options):
    """'table' of the S matrix per solved wavelength (_S_TABLE_DESCRIPTION)."""
    items = [(wavelength, record['scattering']) for wavelength, record in solver.driven_record_items()
             if record['scattering'] is not None]
    if not items:
        raise ValueError('no S matrix: the S-parameter table needs a frequency_domain study and at least one port '
                         'excitation (a port feature of this physics)')
    labels = items[0][1].labels
    if any(scattering.labels != labels for _, scattering in items):
        raise ValueError('the S-matrix labels changed between wavelengths')
    count = len(labels)
    entries = [(i, j) for i in range(count) for j in range(count)]
    columns = ['wavelength', 'frequency'] + [f'S{i + 1}_{j + 1}_{part}' for i, j in entries for part in ('re', 'im')]
    rows = [[float(wavelength), float(scattering.frequency)]
            + [float(value) for i, j in entries for value in (scattering.s[i, j].real, scattering.s[i, j].imag)]
            for wavelength, scattering in items]
    return {'kind': 'table', 'columns': columns, 'units': ['m', 'Hz'] + ['1'] * (2 * len(entries)), 'rows': rows,
            'labels': list(labels)}


def _driven_feature_study_issues(vctx, physics_spec, feature_spec):
    """Warning when the model's study is not frequency_domain or optimization (only they drive the physics)."""
    if vctx.spec.study.type in DRIVEN_STUDIES:
        return []
    return [Issue('warning', ('feature', physics_spec.name, feature_spec.name),
                  f"{feature_spec.type} acts only in a frequency_domain or optimization study (driven solve); the "
                  f"{vctx.spec.study.type} study ignores it")]


def _validate_driven_dipole(vctx, physics_spec, feature_spec, values):
    return (_validate_point(vctx, physics_spec, feature_spec, values)
            + _driven_feature_study_issues(vctx, physics_spec, feature_spec))


def _validate_volume_current(vctx, physics_spec, feature_spec, values):
    path = ('feature', physics_spec.name, feature_spec.name)
    issues = _driven_feature_study_issues(vctx, physics_spec, feature_spec)
    if 'all' in feature_spec.selection:
        issues.append(Issue('error', path, "volume_current selects 'all': select the source objects"))
    if all(values[f'current_density_{axis}'] == 0.0 for axis in AXES):
        issues.append(Issue('warning', path, 'every current density component is 0: the source drives nothing'))
    return issues


def _validate_s_parameters(vctx, physics_spec, feature_spec, values):
    return _driven_feature_study_issues(vctx, physics_spec, feature_spec)


def _apply_s_parameters(ctx, solver, feature_spec, values, selection):
    return None   # the result reads solver.driven_records


_ABSORBED_TOTAL_DESCRIPTION = (
    'Total absorbed power [W] of the driven frequency_domain solve (tetrahedra) inside the selected objects (no '
    "selection or 'all': the whole model), at every solved wavelength: the element-exact time average of (omega eps0 "
    '/ 2) (-Im eps_r) |E|^2 (sigma_e, Drude / Lorentz poles, lossy eps), the magnetic loss Im(1 / mu_r) |curl E|^2 / '
    '(2 omega mu0) (sigma_m) and the loss of surface_impedance features booked on the element behind each face (the '
    'conductor of a conductor surface, half to each side of a sheet), integrated with the Nedelec basis over each '
    'window element (the PML shell absorbs what leaves the model: not counted; pec_domain elements carry no volume '
    "loss). Result 'xy' versus wavelength (ascending), one series per solved column: 'sources' (every volume source "
    'on) and one per port excitation (1 W incident each, named by the excitation); extras frequency, wavelength, '
    'mirror_factor (2 per model mirror plane the selection reaches: the power of the unfolded structure). The same '
    'density is the output absorbed_power and the heat source of em_heat_joule.')


def _apply_absorbed_power_total(ctx, solver, feature_spec, values, selection):
    """Attach the region (host bool per element, None = the whole model) and its mirror factor to the solver."""
    mesh = ctx.domain.mesh
    mask = None
    if selection.entities and not selection.is_all:
        mask = np.zeros(ctx.domain.n_elements, dtype=bool)
        for name in selection.objects:
            _, object_mask = ctx.object_window_mask(name)   # tetrahedra: (all elements,), element mask
            mask |= np.asarray(to_host(object_mask), dtype=bool)
    faces = mirror_faces(ctx.spec)
    touched = set()
    for face in faces:   # a mirror plane the region reaches: an outer face of that side owned by a selected element
        rows = np.asarray(mesh.face_tags.get(face, ()), dtype=np.int64)
        owners = mesh.face_elements[rows, 0] if rows.size else np.zeros(0, dtype=np.int64)
        if owners.size and (mask is None or bool(mask[owners].any())):
            touched.add(face)
    return solver.add_absorption_region(feature_spec.name, mask, touch_factor(faces, touched))


def _absorbed_power_result(session, solver, label, feature_spec, options):
    """'xy' absorbed power of one region per solved wavelength and column (_ABSORBED_TOTAL_DESCRIPTION)."""
    items = [(wavelength, record['absorbed'][label]) for wavelength, record in solver.driven_record_items()
             if label in (record.get('absorbed') or {})]
    if not items:
        raise ValueError('not solved yet: the absorbed power needs a frequency_domain study')
    columns = tuple(items[0][1])
    if any(tuple(totals) != columns for _, totals in items):
        raise ValueError('the driven columns changed between wavelengths')
    wavelengths = np.array([wavelength for wavelength, _ in items])
    series = {column: np.array([totals[column] for _, totals in items]) for column in columns}
    return {'kind': 'xy', 'x': wavelengths, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Absorbed power',
            'series': series, 'series_units': {column: 'W' for column in columns}, 'frequency': C0 / wavelengths,
            'wavelength': wavelengths.copy(), 'mirror_factor': float(solver.absorption_regions[label][1])}


def _validate_absorbed_power_total(vctx, physics_spec, feature_spec, values):
    return _driven_feature_study_issues(vctx, physics_spec, feature_spec)


def _absorbed_power_memory(values, n_selected_cells, mesh):
    """The host region mask (one bool per element) with a selection; per-wavelength totals are a few floats."""
    if not n_selected_cells:
        return MemoryEstimate()
    return MemoryEstimate.from_items(host_items=(('absorbed power region mask (bool per element)',
                                                  BOOL_BYTES * int(mesh.n_cells)),))


_DRIVEN_FEATURES = (
    FeatureType('dipole_source', 'Dipole source', 'source', 'point', params=_DRIVEN_DIPOLE_PARAMS,
                object_kinds=('point',), max_entities=1, result_kind='xy',
                description='Electric point dipole (current element) of the driven frequency_domain solve on a '
                            'tetrahedra mesh, in the element holding the point (point z param = height, mid-height '
                            'when unset); refused inside a pec_domain conductor. ' + _SOURCE_POWER_TEXT,
                summary='A tiny oscillating current element that radiates a spherical wave; reports the power it '
                        'delivers at every wavelength.',
                apply=_apply_driven_dipole, result=_source_power_result, validate=_validate_driven_dipole,
                grids=_DRIVEN_GRIDS),
    FeatureType('volume_current', 'Volume current', 'source', 'domain', params=_CURRENT_DENSITY_PARAMS,
                result_kind='xy',
                description='Uniform electric current density J (complex: one phase for all components) on the '
                            "elements of the selected objects ('all' refused; pec_domain elements dropped), driven "
                            'frequency_domain solve on a tetrahedra mesh. ' + _SOURCE_POWER_TEXT,
                summary='A uniform oscillating current inside the selected objects; reports the power it delivers '
                        'at every wavelength.',
                apply=_apply_volume_current, result=_source_power_result, validate=_validate_volume_current,
                grids=_DRIVEN_GRIDS),
    FeatureType('s_parameters', 'S-parameter table', 'monitor', None, result_kind='table',
                description=_S_TABLE_DESCRIPTION,
                summary='Lists the scattering parameters (the wave sent from each port into every port) at every '
                        'wavelength of the frequency-domain study.',
                apply=_apply_s_parameters, result=_s_parameter_result, validate=_validate_s_parameters,
                grids=_DRIVEN_GRIDS),
    FeatureType('absorbed_power_total', 'Absorbed power', 'monitor', 'domain', min_entities=0, result_kind='xy',
                description=_ABSORBED_TOTAL_DESCRIPTION,
                summary='Reports how much light power the selected objects (or the whole model) absorb at every '
                        'wavelength of the frequency-domain study.',
                apply=_apply_absorbed_power_total, result=_absorbed_power_result,
                validate=_validate_absorbed_power_total, memory_estimate=_absorbed_power_memory,
                grids=_DRIVEN_GRIDS),
)


_FEATURES = (
    FeatureType('pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
                description='Perfect electric conductor cells, as em_fdtd_3d: every E face between two selected cells '
                            'is dropped from the unknowns (E = 0; the surface lies at the centres of the outermost '
                            "conductor cells), a face between a conductor and another cell takes the other cell's "
                            "permittivity (normal E free). Select objects: 'all' is refused. Staircased (no conformal "
                            'option).',
                summary='Makes the selected objects perfect metal.',
                apply=_apply_pec, validate=_validate_pec, memory_estimate=_pec_memory, grids=_GRIDS),
    FeatureType('resonance_table', 'Resonance table', 'monitor', 'domain', params=_RESONANCE_TABLE_PARAMS,
                min_entities=0, result_kind='table', description=_RESONANCE_TABLE_DESCRIPTION,
                summary="Lists the resonances found by the 'Eigenfrequency' study: wavelength, frequency, quality "
                        'factor and how much of each lies in the absorbing layers. With a selection it also lists the '
                        'share inside the selected region and can drop the resonances that live elsewhere.',
                apply=_apply_resonance_table,
                result=resonance_table_callback(resonance_table_result, _RESONANCE_TABLE_PARAMS),
                validate=validate_resonance_table, memory_estimate=resonance_region_memory_estimate, grids=_GRIDS),
) + bloch_band_features(3) + _DRIVEN_FEATURES + (SAVED_LIGHT,)


# ---- validation ----
_VALIDATE_EM = make_validate_physics(_SLOT_ARRAYS, time_domain=False, solved_wavelengths=all_solved_wavelengths)


def nedelec_unknowns(mesh, settings_values) -> int:
    """Nedelec unknowns of a TetrahedronMeshEstimate before the walls drop theirs (an upper figure): the edges
    (linear), 2 x (edges + faces) (quadratic)."""
    if element_order(settings_values) == 1:
        return int(mesh.n_edges)
    return 2 * int(mesh.n_edges + mesh.n_faces)


def _linear_krylov(solvers, study_type):
    """The resolved 'linear' ResolvedSolver when it is nedelec_krylov in a frequency_domain study, else None."""
    resolved = (solvers or {}).get('linear')
    if study_type not in DRIVEN_STUDIES or resolved is None or resolved.solver_type.name != KRYLOV_TYPE:
        return None
    return resolved


def pml_shell_fraction(mesh) -> float:
    """Volume share of the PML shell of a TetrahedronMeshEstimate (npml_sides cells x dx_max per face over the extent:
    an upper figure; 0 without a shell): the element split of nedelec_krylov's coarse level (window degree 1, shell
    degree 2)."""
    window = 1.0
    for index, axis in enumerate(AXES):
        length = float(mesh.extent[2 * index + 1] - mesh.extent[2 * index])
        if length <= 0.0:
            raise ValueError(f'pml_shell_fraction: mesh extent along {axis} is {length!r}')
        width = (mesh.npml_sides[f'{axis}_lo'] + mesh.npml_sides[f'{axis}_hi']) * float(mesh.dx_max)
        window *= max(length - width, 0.0) / length
    return 1.0 - window


def _krylov_issues(mesh, settings_values, resolved, path):
    """nedelec_krylov: quadratic elements, no Bloch phase (errors), the size rule of its coarse factor (window edges
    plus the PML shell's degree-2 dofs, as Yee unknowns: nedelec_krylov.coarse_yee_unknowns; SuperLU only)."""
    issues = []
    if element_order(settings_values) != 2:
        issues.append(Issue('error', path, 'the nedelec_krylov linear solver needs discretization quadratic (its '
                                           'coarse level is the linear element system); use sparse_direct for linear'))
    if any(settings_values[f'bc_{axis}_lo'] == 'periodic' for axis in AXES):
        issues.append(Issue('error', path, 'the nedelec_krylov linear solver does not support periodic faces; use '
                                           'sparse_direct'))
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return issues
    coarse = krylov_coarse_back_end(resolved.values.get('coarse_back_end', 'auto'), 'cpu')
    if coarse in SELF_GUARDED_BACK_ENDS:
        return issues
    unknowns, shell = nedelec_unknowns(mesh, settings_values), pml_shell_fraction(mesh)
    issue = vector_3d_size_issue(krylov_coarse_yee_unknowns(mesh.n_edges, unknowns, shell))
    if issue is not None:
        issues.append(Issue(issue[0], path, f'nedelec_krylov coarse factor ({coarse}): {issue[1]} '
                                            f'(~{krylov_coarse_unknowns(mesh.n_edges, unknowns, shell):,} unknowns: '
                                            f'window degree 1, PML shell ({100.0 * shell:.0f} % of the volume) '
                                            'degree 2)'))
    return issues


def _size_issues(vctx, physics_spec, settings_values, path):
    """direct_estimates.vector_3d_size_issue of 3 E unknowns per grid cell (PML and ghosts included; PEC / mirror drops
    make it an upper figure), on tetrahedra of the Nedelec unknowns x fem3d.YEE_EQUIVALENT_UNKNOWNS (+ a SuperLU warning
    above NEDELEC_SUPERLU_SLOW_BYTES of counted fill on a built mesh); for a SuperLU factor only (of the 'eigen' role,
    in a frequency_domain study of the 'linear' one): cuDSS, MUMPS and PARDISO check their own estimate."""
    mesh = vctx.mesh
    role = 'linear' if vctx.spec.study.type in DRIVEN_STUDIES else 'eigen'
    krylov = _linear_krylov(vctx.solvers(physics_spec), vctx.spec.study.type)
    if krylov is not None:
        return _krylov_issues(mesh, settings_values, krylov, path)
    if mesh is None or mesh.kind not in (TETRAHEDRON_MESH, TENSOR_MESH):
        return []
    general = _boundary_config(settings_values).has_bloch_phase   # an LU, for which 'auto' stays on SuperLU
    if mesh.kind == TETRAHEDRON_MESH:
        order = element_order(settings_values)
        unknowns = nedelec_unknowns(mesh, settings_values)
        gyrotropic = any((properties or {}).get(name) not in (None, 0, 0.0) for name in GYRATION_ARRAYS_3D
                         for _, properties, _ in merged_materials(vctx))
        if not superlu_sized(vctx, physics_spec, unknowns, role, symmetric=not (general or gyrotropic)):
            return []
        issue = vector_3d_size_issue(int(unknowns * YEE_EQUIVALENT_UNKNOWNS[order]))
        hint = ('; or a nedelec_krylov linear solver node (GMRES: it factors only the linear-element system)'
                if order == 2 and role == 'linear' else '')
        issues = [] if issue is None else [Issue(issue[0], path, f'{issue[1]} (~{unknowns:,} Nedelec unknowns of '
                                                                 f'degree {order}, each counted as '
                                                                 f'{YEE_EQUIVALENT_UNKNOWNS[order]:g} Yee unknowns)'
                                                                 f'{hint}')]
        # A4: SuperLU bounded by the counted fill of a built mesh
        counted = nedelec_factor_entries(mesh, order, unknowns)
        slow = '' if counted is None or (issue is not None and issue[0] == 'error') else _slow_superlu_text(
            counted, unknowns, role)
        if slow:
            issues.append(Issue('warning', path, f'{role} solver SuperLU: {slow}'))
        return issues
    unknowns = 3 * int(mesh.n_cells)
    return [Issue(issue.level, path, f'{issue.message} (3 per grid cell, an upper figure)')
            for issue in superlu_size_issues(vctx, physics_spec, vector_3d_size_issue(unknowns), unknowns, path, role,
                                             symmetric=not general)]


def _tetrahedra_issues(vctx, physics_spec, settings_values, path):
    """On a 'tetrahedra' mesh: periodic faces need mesher 'builtin' without swept layers (the Nedelec dofs need the
    same node order on both sides; gmsh periodic surfaces and swept footprints do not keep it)."""
    try:
        mesh_spec = vctx.spec.mesh_of(physics_spec)
    except KeyError:   # reported by validate
        return []
    periodic = [axis for axis in AXES if settings_values[f'bc_{axis}_lo'] == 'periodic']
    if mesh_spec.kind == TETRAHEDRON_MESH and getattr(mesh_spec, 'sweep_axis', 'none') == 'z':
        in_plane = [axis for axis in periodic if axis != 'z']   # swept layers: z sides match node for node
        return [Issue('error', path, f"periodic faces ({', '.join(in_plane)}) on swept prism layers (sweep_axis 'z') "
                                     'pair the two sides, but the Nedelec edge dofs need the same node order on both: '
                                     "use sweep_axis 'none' with mesher 'builtin'")] if in_plane else []
    if mesh_spec.kind != TETRAHEDRON_MESH or not periodic or mesh_spec.mesher == 'builtin':
        return []
    return [Issue('error', path, f"periodic faces ({', '.join(periodic)}) on tetrahedra need mesher 'builtin' (its Kuhn "
                                 "split matches the two sides node for node); mesher 'gmsh' pairs the sides but not "
                                 'in the same node order, which the Nedelec edge dofs need: use the builtin mesher, '
                                 'mesh kind tensor or mirror / cpml faces')]


def _cutoff_issues(vctx, physics_spec, settings_values, path):
    """Warning when the target lies beyond 2 n_max L (L: the largest window side, doubled across a mirror face) of a
    model without periodic axes: every resonance then lies at shorter wavelengths, far from the frozen target (none in
    a frequency_domain study: its wavelengths replace the target). An inductive wall or sheet lets a resonance lie
    beyond it: no warning."""
    sizes = domain_sizes(vctx)
    wavelength = settings_values['wavelength']
    if (sizes is None or vctx.spec.study.type in DRIVEN_STUDIES
            or any(settings_values[f'bc_{axis}_lo'] == 'periodic' for axis in AXES)
            or any(has_reactive_surface(feature) for feature in physics_spec.features)):
        return []
    lengths = [size * (2.0 if any(settings_values[f'bc_{axis}_{side}'] in MIRROR_TYPES_3D for side in ('lo', 'hi'))
                       else 1.0) for axis, size in zip(AXES, sizes)]
    material_params = vctx.registry.physics_type(physics_spec.type).material_properties
    indices = [_refractive_index(material, vctx.parameters, [material_params]) for material in vctx.spec.materials
               if material.selection]
    n_max = max([1.0] + [index for index in indices if math.isfinite(index)])
    longest = 2.0 * n_max * max(lengths)
    if not wavelength > longest:
        return []
    return [Issue('warning', path, f'the target wavelength {wavelength:.4g} m exceeds 2 n_max L = {longest:.4g} m of '
                                   f'the whole model (n_max {n_max:.3g}, largest side L {max(lengths):.4g} m): every '
                                   'resonance lies at a shorter wavelength, where the frozen dispersion and PML are '
                                   'inaccurate; set the wavelength near the expected resonance')]


def _driven_study_issues(vctx, physics_spec, path):
    """frequency_domain / optimization: an error on a tensor (Yee) mesh (eigen-only there; the driven solve runs on
    tetrahedra)."""
    if vctx.spec.study.type not in DRIVEN_STUDIES:
        return []
    try:
        mesh_spec = vctx.spec.mesh_of(physics_spec)
    except KeyError:   # reported by validate
        return []
    if mesh_spec.kind == TETRAHEDRON_MESH:
        return []
    return [Issue('error', path, "em_fdfd_3d on a tensor (Yee) mesh solves eigenfrequencies only: the driven "
                                 "frequency_domain solve (dipole_source, volume_current, ports, S parameters) runs on "
                                 "a 'tetrahedra' mesh (mesh kind tetrahedra); for a pulsed spectrum on the Yee grid "
                                 "use em_fdtd_3d in a frequency_domain study")]


def _optomechanics_issues(vctx, physics_spec, path):
    """optomechanics: an error unless an enabled optomechanical_coupling names the physics (it then eigen-solves it
    for the g0 table; there is no stationary background solve of em_fdfd_3d)."""
    if vctx.spec.study.type != OPTOMECHANICS_STUDY or eigen_solved(vctx.spec, physics_spec.name):
        return []
    return [Issue('error', path, f"the {OPTOMECHANICS_STUDY} study solves em_fdfd_3d only as the optical physics an "
                                 "optomechanical_coupling of a solid_mechanics_3d or superfluid_film_3d names "
                                 f"(its optical_physics); '{physics_spec.name}' is named by none")]


def _absorbed_power_reader_issues(vctx, physics_spec, path):
    """Errors for an enabled coupling reading this physics' absorbed power (em_heat_joule, photogeneration) that would
    get none: it exists only after a driven frequency_domain solve on a 'tetrahedra' mesh (take_absorbed_power: None
    for a resonance)."""
    readers = [coupling.name for coupling in vctx.spec.couplings
               if coupling.enabled and coupling.source == physics_spec.name
               and coupling_reads_absorbed_power(vctx.registry, coupling)]
    if not readers:
        return []
    try:
        kind = vctx.spec.mesh_of(physics_spec).kind
    except KeyError:   # reported by validate
        return []
    problems = []
    if kind != TETRAHEDRON_MESH:
        problems.append("its mesh is not 'tetrahedra' (the Yee-grid em_fdfd_3d solves eigenfrequencies only)")
    if vctx.spec.study.type != FREQUENCY_DOMAIN_STUDY:
        problems.append(f'the {vctx.spec.study.type} study has no driven solve (use a frequency_domain study)')
    if not problems:
        return []
    return [Issue('error', path, f"coupling(s) {', '.join(readers)} read the absorbed power of em_fdfd_3d, which "
                                 'only a driven frequency_domain solve on a tetrahedra mesh gives, but '
                                 + '; '.join(problems))]


def _optimization_issues(vctx, physics_spec, settings_values, path):
    """optimization study (fem_adjoint3d: the adjoint solve reuses the forward factor of the complex symmetric
    operator): errors with a Bloch phase, a beam_envelope, a periodic_port or a nedelec_krylov linear solver (no factor
    to reuse); a missing design_region is the study's and the adjoint_objective's error."""
    if vctx.spec.study.type != OPTIMIZATION_STUDY:
        return []
    issues = []
    if _boundary_config(settings_values).has_bloch_phase:
        issues.append(Issue('error', path, 'inverse design refuses a Bloch phase (bloch_k != 0): the operator is not '
                                           'complex symmetric, so the forward factor cannot solve the adjoint system'))
    if _enabled_count_spec(physics_spec, BEAM_ENVELOPE):
        issues.append(Issue('error', path, 'inverse design refuses a beam_envelope (a nonsymmetric operator); disable '
                                           'it in the optimization study'))
    if periodic_port_count(physics_spec):
        issues.append(Issue('error', path, 'inverse design refuses a periodic_port (its Floquet border makes the '
                                           'operator nonsymmetric); disable it in the optimization study'))
    if _linear_krylov(vctx.solvers(physics_spec), OPTIMIZATION_STUDY) is not None:
        issues.append(Issue('error', path, 'inverse design needs a direct linear solver (sparse_direct: the adjoint '
                                           'solve reuses the forward factor); nedelec_krylov keeps none'))
    return issues


def _enabled_count_spec(physics_spec, feature_type) -> int:
    """Enabled features of one type on a physics spec."""
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == feature_type)


def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    return (_validate_z_faces(settings_values, path) + _driven_study_issues(vctx, physics_spec, path)
            + _optomechanics_issues(vctx, physics_spec, path)
            + _absorbed_power_reader_issues(vctx, physics_spec, path)
            + list(_VALIDATE_EM(vctx, physics_spec, settings_values)) + _ignored_bloch_issues(settings_values, path)
            + _size_issues(vctx, physics_spec, settings_values, path)
            + _tetrahedra_issues(vctx, physics_spec, settings_values, path)
            + shifted_optics_issues(vctx, physics_spec, settings_values, path, EIGENFREQUENCY_STUDY,
                                    _SHIFTED_CELL_FEATURES)
            + _cutoff_issues(vctx, physics_spec, settings_values, path)
            + _optimization_issues(vctx, physics_spec, settings_values, path)
            + _tensor_issues(vctx, physics_spec, settings_values, path)
            + search_range_issues(vctx, settings_values, path))


# ---- memory and run time ----
def _memory_estimate(settings_values, mesh, context):
    """Device: only the eigen solve's items (the six complex64 resonance fields are host: fdfd3d header). Host (3 E
    unknowns per cell): 3D SuperLU (or a cuDSS factor: external, its copies EIGEN_PHASE items; the EIGEN_ROLE job's),
    operators, curls, Arnoldi work, vectors, materials, the fields. Tetrahedra: _tetrahedra_memory_estimate."""
    if mesh.kind == TETRAHEDRON_MESH:
        return _tetrahedra_memory_estimate(settings_values, mesh, context)
    n_cells = int(mesh.n_cells)
    config = _boundary_config(settings_values)
    unknowns = live_unknowns_estimate(mesh, config)   # A5: the live E faces, not 3 x cells (Mie example: 11 % high)
    n_resonances, n_wanted, n_basis = _arnoldi_sizes(context, unknowns)
    vector_bytes = COMPLEX128_BYTES * unknowns
    row_bytes = INT32_BYTES * unknowns   # CSR indptr per row
    general = config.has_bloch_phase   # a Bloch phase: an LU of the whole matrix
    factorization = eigen_factorization(context.solvers, unknowns, symmetric=not general)
    # A5: counted fill of the box nested dissection (SuperLU factors in that order, operators3d
    # nested_dissection_ordering; cuDSS's own ND as FactorFill). cuDSS, MUMPS and PARDISO (the LDL^T of D A, an LU
    # with a Bloch phase) order the unknowns themselves: their plane separators hold the two tangential E
    # components only (yee_faces; the cell-wise count read the nanobeam eighth model's factor 54 % high)
    grid_shape = (int(mesh.nx), int(mesh.ny), int(mesh.nz))
    counted = _box_fill(grid_shape, unknowns / max(n_cells, 1))
    cudss_counted = _box_fill(grid_shape, unknowns / max(n_cells, 1), True)
    factor_items = () if factorization in CUDSS_FACTORIZATIONS else tuple(host_factor_items(
        factorization, 'SuperLU L + U factors (3D curl-curl, counted box nested dissection)',
        host_counted_lu_bytes(counted, unknowns), unknowns, _ROW_ENTRIES * unknowns, symmetric=not general,
        eigen=True, role=EIGEN_ROLE, fill=cudss_counted))
    from ...solvers.direct_estimates import FactorFill
    cudss_items, external_items, external_extra = _cudss_eigen_items(factorization, unknowns, _ROW_ENTRIES * unknowns,
                                                                     general, 'the curl-curl operator',
                                                                     fill=FactorFill(cudss_counted))
    # the Arnoldi basis (device Krylov-Schur where it runs, first pass only; complex128 rows: _single_basis) and the
    # filter's device A copy (fdfd3d passes no symmetric: a full A; float64 when real); the
    # filter's D v block only where the search is polished (its row scale = the symmetrizer, on any LDL^T back end)
    polished = _polished_search(factorization, unknowns, not general, config)
    search_host, search_transient = resonance_search_items(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                                                           own_cudss=factorization in CUDSS_FACTORIZATIONS,
                                                           filter_entries=_ROW_ENTRIES * unknowns,
                                                           scaled_block=polished, single_basis=_single_basis(polished),
                                                           real_values=_real_values(settings_values, context, config))
    assembled_items = (
        (f'operator A and its CSC copy ({_ROW_ENTRIES} entries per row)',
         2 * (_ROW_ENTRIES * COMPLEX128_CSR_ENTRY_BYTES * unknowns + row_bytes)),
        ('Yee curls curl_e / curl_h and the curl product',
         2 * (_CURL_ENTRIES * COMPLEX128_CSR_ENTRY_BYTES * unknowns + row_bytes)
         + _ROW_ENTRIES * COMPLEX128_CSR_ENTRY_BYTES * unknowns + row_bytes),
        ('system vectors (face eps, 1 / mu, mass, weights, solve vectors)', 8 * vector_bytes),
        # 3 background eps + the complex loss term + 3 complex cell eps (+ the smoothing deltas, 3 per cell)
        ('host material copies (float64 / complex128)', 12 * FLOAT64_BYTES * n_cells),
    )
    # fdfd3d: the selected resonance's E / H stay on the host on either backend (renderer: one float32 upload);
    # select_resonance writes them (no device upload)
    fields_item = ('resonance fields (6 x complex64, host)', 6 * COMPLEX64_BYTES * n_cells)
    n_kept = kept_resonances(context, n_resonances)
    vectors_item = (f'resonance vectors ({n_kept} x complex128)', n_kept * vector_bytes)
    host_items = factor_items + assembled_items + (*search_host, vectors_item, fields_item)
    # parked MaterialGrid arrays (meshing books them nowhere else): on the device while the build paints them, on the
    # host from create
    parked = [name for name in _parked_material_arrays(context.spec, context.registry, context.physics_spec,
                                                       context.parameters) if name in _allocated_arrays(context)]
    parked_bytes = FLOAT32_BYTES * len(parked) * n_cells
    if parked:
        host_items += ((f"material arrays parked on the host ({', '.join(parked)}, float32)", parked_bytes),)
    method = _resonance_method(
        settings_values, context, unknowns, ('one number on every cell face', _ROW_ENTRIES),
        (n_resonances, n_wanted, n_basis), factorization, general, config.needs_cpml,
        resonance_search_parts(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                               own_cudss=factorization in CUDSS_FACTORIZATIONS,
                               filter_entries=_ROW_ENTRIES * unknowns, scaled_block=polished,
                               single_basis=_single_basis(polished),
                               real_values=_real_values(settings_values, context, config)),
        assembled_items, factor_items, cudss_items, external_items, vectors_item, shown=(fields_item[0],))

    def full_solve(modes):   # of a band sweep: an LU at every Bloch vector, never polished
        nonlocal external_extra
        wanted, basis = resonance_search_sizes(context, modes, unknowns, ARNOLDI_BASIS_PER_WANTED)
        pool, external, extra = _cudss_eigen_items(factorization, unknowns, _ROW_ENTRIES * unknowns, True,
                                                   'the curl-curl operator', fill=FactorFill(cudss_counted))
        external_extra = max(external_extra, extra)
        host, transient = resonance_search_items(solver_backend(context.spec), unknowns, wanted, basis,
                                                 own_cudss=factorization in CUDSS_FACTORIZATIONS,
                                                 filter_entries=_ROW_ENTRIES * unknowns, scaled_block=False,
                                                 single_basis=_single_basis(False))
        if factorization not in CUDSS_FACTORIZATIONS:
            host = host + host_factor_items(factorization, 'SuperLU L + U factors', host_counted_lu_bytes(
                counted, unknowns), unknowns, _ROW_ENTRIES * unknowns, symmetric=False, eigen=True, role=EIGEN_ROLE,
                fill=cudss_counted)
        return host + [('resonance vectors', modes * vector_bytes)], pool + tuple(transient), external
    band_host, band_transient, band_external, band_steps = band_sweep_items(
        context, unknowns, _ROW_ENTRIES * unknowns, full_solve,
        (factor_items + (*search_host, vectors_item), external_items), vectors_item[0], factorization)
    method = replace(method, steps=method.steps + band_steps)
    return MemoryEstimate.from_items((), build_extra=parked_bytes, host_items=host_items + tuple(band_host),
                                     transient_items=cudss_items + tuple(search_transient) + tuple(band_transient),
                                     external_items=external_items, external_extra=external_extra, methods=(method,),
                                     external_transient_items=band_external)


def _resonance_method(settings_values, context, unknowns, discretisation, sizes, factorization, general, open_model,
                      search, assembled_items, factor_items, cudss_items, external_items, vectors_item, shown=(),
                      order=0):
    """The SolveMethod of the eigen solve (em.memory_estimates.resonance_search_method on the squared Cayley map, as
    FDFDPhysics3D / FEMResonancePhysics3D call solve_resonances) over the estimate's items: discretisation = (where
    the field's numbers sit, matrix entries per row), sizes = _arnoldi_sizes, open_model = a cpml model (the ARPACK
    tolerance floor), cudss_items / external_items of _cudss_eigen_items (its last item: one application's B vectors,
    the others the factor's copies); order: the Nedelec element order on tetrahedra (0: Yee cells)."""
    n_resonances, n_wanted, n_basis = sizes
    eigen = (context.solvers or {}).get('eigen')
    return resonance_search_method(
        unknowns=unknowns, unknowns_text=discretisation[0], row_entries=discretisation[1],
        target_wavelength=settings_values['wavelength'],
        n_resonances=n_resonances, n_wanted=n_wanted, n_basis=n_basis,
        basis_setting=eigen_subspace_size(context.solvers),
        tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
        tolerance_floor=ARPACK_TOLERANCE_FLOOR if open_model else 0.0, factorization=factorization, general=general,
        spectral_map='squared_cayley', search={**search, 'asked': searched_text(context),
                                                 'in_band': eigen_search(context.spec) == 'band'},
        assembled=[label for label, _ in assembled_items], assembly_work=(_ASSEMBLY_ITEM,),
        # the factor itself (host, or cuDSS outside the pool) and cuDSS's operator copies; one application's vectors
        factor=[label for label, _ in factor_items] + [label for _, label, _ in cudss_items[:-1]]
        + [label for label, _ in external_items],
        applied=[label for _, label, _ in cudss_items[-1:]], kept_vectors=vectors_item[0], shown=shown,
        formulation=curl_curl_formulation(eigen=True, element_order=order),
        symmetrizer='' if order else DUAL_VOLUMES)


def live_unknowns_estimate(mesh, config) -> int:
    """Live E unknowns of a tensor MeshEstimate (CPU): operators3d.live_unknowns_3d's layer rules without PEC objects
    (an upper figure). Open hi faces, pec wall layers and mirror ghosts / planes drop whole layers per component and
    axis, so the count is a product per component; a change of those rules changes both."""
    from .boundaries3d import mirror_planes
    shape = (int(mesh.nx), int(mesh.ny), int(mesh.nz))
    window = tuple(slice(int(mesh.npml_sides.get(f'{name}_lo', 0)), count - int(mesh.npml_sides.get(f'{name}_hi', 0)))
                   for name, count in zip(AXES, shape))
    dropped = [[set() for _ in AXES] for _ in AXES]   # [component][axis] -> dropped layer indices
    for axis, name in enumerate(AXES):
        if not config.periodic(name):
            dropped[axis][axis].add(shape[axis] - 1)   # the never-updated hi face
        for side in ('lo', 'hi'):
            if getattr(config, f'{name}_{side}') == 'pec':   # boundaries3d.pec_wall_layers: tangential E between
                layer = window[axis].start if side == 'lo' else window[axis].stop - 1   # two PEC cells
                for component in range(3):
                    if component != axis:
                        dropped[component][axis].add(layer)
    for axis, kind, ghost, _inner, plane_face in mirror_planes(config, window):
        for component in range(3):
            if component != axis or kind == 'symmetric':
                dropped[component][axis].add(ghost)
        if kind == 'symmetric':
            dropped[axis][axis].add(plane_face)
    return sum(math.prod(count - len({index for index in dropped[component][axis] if 0 <= index < count})
                         for axis, count in enumerate(shape)) for component in range(3))


def _box_fill(shape, unknowns_per_cell, yee_faces=False):
    """direct_estimates.box_dissection_entries of a grid shape."""
    from ...solvers.direct_estimates import box_dissection_entries
    return box_dissection_entries(shape, unknowns_per_cell, yee_faces=yee_faces)


def _arnoldi_sizes(context, unknowns):
    """(n_resonances, wanted eigenpairs 2 n + 10, Arnoldi basis) of the study (fdfd3d ARNOLDI_BASIS_PER_WANTED;
    the optomechanics study's n_optical_resonances)."""
    values = _study_values(context)
    n_resonances = int(values.get('n_resonances') or values.get('n_optical_resonances') or 1)
    n_wanted = max(min(2 * n_resonances + 10, unknowns - 2), 1)
    n_basis = arnoldi_basis_size(n_wanted, unknowns, eigen_subspace_size(context.solvers),
                                 ARNOLDI_BASIS_PER_WANTED * n_wanted)
    return n_resonances, n_wanted, n_basis


def _single_basis(polished) -> bool:
    """eigenfrequency.single_basis_search of an fdfd3d / fem3d search (squared Cayley: complex128 basis rows)."""
    return single_basis_search(polished, 'squared_cayley')


def _polished_search(factorization, unknowns, ldlt, config) -> bool:
    """Whether eigenfrequency.solve_resonances polishes an em_fdfd_3d search (its basis dtype: _single_basis): an own
    LDL^T (ldlt: no complex Bloch phase; LDLT_FACTORIZATIONS) that is mixed (from
    MIXED_EIGEN_MIN_UNKNOWNS on; below it a mixed request factors in double) or of a complex A whose ARPACK fdfd3d /
    fem3d floor (any cpml face: ARPACK_TOLERANCE_FLOOR, the stretch makes A complex)."""
    if not ldlt or factorization not in LDLT_FACTORIZATIONS:
        return False
    mixed = factorization in MIXED_FACTORIZATIONS and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS
    return mixed or bool(config.needs_cpml)


def _real_values(settings_values, context, config) -> bool:
    """Whether the resonance filter's A and B have no imaginary part (device_matrices float64 storage): no cpml face, no
    Bloch phase, no gyration, no sigma_e / sigma_m and no Drude / Lorentz poles (the materials test of em_modes'
    cross-section)."""
    return (not config.needs_cpml and not config.has_bloch_phase and not _gyrotropic(context)
            and real_cross_section_operator(settings_values, context))


def _cudss_eigen_items(factorization, unknowns, entries, general, label, fill=3, sparse_mass=False):
    """(EIGEN_PHASE / FILTER_PHASE items, external items, external extra) of solve_resonances' own cuDSS factor (freed
    after the solve; the EIGEN_ROLE job's): CSR copies (LDL^T lower triangle; Bloch: the whole LU matrix) in both phases,
    solve vectors in the eigen solve; nothing without cuDSS. fill: the 3D growth law (3) or a counted
    direct_estimates.FactorFill. sparse_mass (FEM): B is booked by resonance_search_items (sparse_mass_entries), the
    solves add only the B v vector."""
    if factorization not in CUDSS_FACTORIZATIONS:
        return (), [], 0
    mixed = eigen_mixed(factorization, unknowns)
    vector_bytes = COMPLEX128_BYTES * unknowns
    b_item = ((EIGEN_PHASE, 'B v vector (complex128; the sparse B: resonance search items)', vector_bytes)
              if sparse_mass else (EIGEN_PHASE, 'B diagonal and applied vector (complex128)', 2 * vector_bytes))
    items = tuple(own_cudss_search_items(label, unknowns, entries, mixed, symmetric=not general)
                  + solver_items(EIGEN_ROLE, (b_item,)))
    external_items, external_extra = cudss_factor_items(label, unknowns, entries, dimensions=fill, mixed=mixed,
                                                        general=general, role=EIGEN_ROLE)
    return items, external_items, external_extra


def nedelec_factor_entries(mesh, order, unknowns):
    """Counted entries of one factor triangle of the Nedelec operator on a built mesh (MeshEstimate.dissection: dof-site
    pairs x dofs per site^2, scaled by the factored share of the dofs); None on size-based counts (no mesh to count)."""
    dissection = getattr(mesh, 'dissection', None)
    if dissection is None:
        return None
    return _counted_nedelec_entries(dissection, order, unknowns)


def _counted_nedelec_entries(dissection, order, unknowns):
    """nedelec_factor_entries of a fem.dissection.MeshDissection (None: CountedPairs without them yet)."""
    dofs_per_site, counted = 2 if order == 2 else 1, dissection.count('nedelec', order)
    if counted is None:
        return None
    return dofs_per_site ** 2 * counted.pairs * min(float(unknowns) / max(dofs_per_site * counted.sites, 1), 1.0)


def _operator_factor_entries(settings_values, mesh, order, unknowns) -> float:
    """direct_estimates.mesh_factor_entries of the Nedelec operator (counted on the built mesh, before it on a cube of
    its vertices), its periodic axes closed."""
    from ...solvers.direct_estimates import mesh_factor_entries
    config = _boundary_config(settings_values)
    return mesh_factor_entries(mesh, order, unknowns, element='nedelec',
                               periodic=tuple(bool(config.periodic(name)) for name in AXES))


def _counted_on(mesh) -> str:
    return ('counted on the built mesh: nested dissection of the Nedelec dof sites'
            if getattr(mesh, 'dissection', None) is not None else 'counted on a cube of the estimated elements')


def _slow_superlu_text(entries, unknowns, role='eigen'):
    """'' or the A4 text when the counted host SuperLU factor of `unknowns` Nedelec unknowns (counted triangle entries)
    exceeds NEDELEC_SUPERLU_SLOW_BYTES; role 'eigen' / 'linear' names the solver node setting of the remedy."""
    setting = 'factorization' if role == 'eigen' else 'back_end'
    lu_bytes = host_counted_lu_bytes(entries, unknowns)
    if lu_bytes <= NEDELEC_SUPERLU_SLOW_BYTES:
        return ''
    return (f'the host SuperLU factor of the {int(unknowns):,}-unknown Nedelec operator holds >= '
            f'{lu_bytes / 2 ** 30:.2f} GiB (counted nested-dissection fill; SuperLU orders by MMD, more) and takes tens '
            f'of seconds to minutes (44k unknowns: 47.5 s); use the gpu backend (Automatic: cudss_mixed), a {role} '
            f'solver node with {setting} {HOST_DIRECT_NAMES} (host LDL^T), or coarsen the mesh / halve it by '
            'mirror faces')


def _nedelec_fallback_refusal(mesh, order, role='eigen'):
    """fallback_refusal of a tetrahedral em_fdfd_3d eigen (ArpackShiftInvertSolver) or linear (SparseDirectSolver)
    runtime (A4): the counted fill of the built TetrahedronMesh, counted only when a cuDSS refusal would fall back."""
    def refusal(n_unknowns):
        return _slow_superlu_text(_counted_nedelec_entries(mesh.dissection, order, n_unknowns), n_unknowns, role)
    return refusal


_VOLUME_SOURCE_TYPES = ('dipole_source', 'volume_current')   # share the one 'sources' column (fem_driven3d)
ENVELOPE_ASSEMBLY_SHARE = 1.0   # beam envelope: its element blocks cost about the curl-curl blocks again (uncalibrated)


def _enabled_count(context, feature_type) -> int:
    """Enabled features of a type in the estimated physics."""
    return sum(1 for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type)


def _driven_columns(context) -> int:
    """Right-hand sides per frequency of the driven solve: one for all volume sources, one per other enabled source
    feature (a wave port: its first excitation; further modes are the port feature's own estimate; a periodic port:
    its two, s and p), at least 1."""
    physics_type = context.registry.physics_type(context.physics_spec.type)
    sources = [feature for feature in context.physics_spec.features
               if feature.enabled and physics_type.feature_type(feature.type).category == 'source']
    volume = sum(1 for feature in sources if feature.type in _VOLUME_SOURCE_TYPES)
    return max(1, int(volume > 0) + len(sources) - volume + periodic_port_count(context.physics_spec))


def _driven_memory_estimate(settings_values, mesh, context):
    """frequency_domain on tetrahedra (fem_driven3d): the 'linear' factor (host SuperLU counted on the built mesh or the
    3D heuristic, MUMPS / PARDISO scaled from it; cuDSS: external, its pool copies kept and refactorised per frequency),
    K / M blocks, the operator, K, M and their free slices, the column solutions and loads (_driven_columns), vectors,
    materials. Boundary-term matrices and their port data are the term features' own estimates."""
    order = element_order(settings_values)
    unknowns = nedelec_unknowns(mesh, settings_values)
    counted = _operator_factor_entries(settings_values, mesh, order, unknowns)
    row_entries = _NEDELEC_ROW_ENTRIES[order]
    entries = row_entries * unknowns
    n_local = 6 if order == 1 else 20
    n_elements = int(mesh.n_elements)
    columns = _driven_columns(context)
    vector_bytes = COMPLEX128_BYTES * unknowns
    matrix_bytes = row_entries * COMPLEX128_CSR_ENTRY_BYTES * unknowns + INT32_BYTES * unknowns
    # LDL^T of the complex symmetric operator; a beam envelope's is Hermitian-like (general LU, fem.envelope3d), a
    # periodic port's B = U D conj(U)^T and a gyrotropic medium's M nonsymmetric (general LU)
    symmetric = not (_boundary_config(settings_values).has_bloch_phase or _enabled_count(context, BEAM_ENVELOPE)
                     or periodic_port_count(context.physics_spec) or _gyrotropic(context))
    on_device = linear_solver_cudss(context.solvers)
    back_end = linear_host_direct_at(context, unknowns) or 'superlu'
    krylov = _linear_krylov(context.solvers, context.spec.study.type)
    krylov_kinds = {}   # nedelec_krylov: tagged label -> its raw label (the solve method sorts them by it)
    krylov_transient, krylov_external, krylov_extra = (), (), 0
    if krylov is not None:   # solvers.nedelec_krylov: the degree-1 coarse factor and the Krylov work instead
        # a cuDSS coarse factor outside the pool (external, with its plan's pool and phase items), else host items
        pieces = krylov_memory_items(krylov.values, unknowns, mesh.n_edges, solver_backend(context.spec),
                                     pml_shell_fraction(mesh), symmetric=symmetric,
                                     refactorises=bool(later_factorisations(context)))
        factor_items = tuple(solver_items('linear', pieces['host_items']))
        krylov_run = tuple(solver_items('linear', pieces['run_items']))
        krylov_transient = tuple((phase, solver_item('linear', label), size)
                                 for phase, label, size in pieces['transient_items'])
        krylov_external = tuple(solver_items('linear', pieces['external_items']))
        krylov_extra = pieces['external_extra']
        raw = (tuple(pieces['host_items']) + tuple(pieces['run_items'])
               + tuple((label, size) for _phase, label, size in pieces['transient_items'])
               + tuple(pieces['external_items']))
        tagged = (factor_items + krylov_run + tuple((label, size) for _phase, label, size in krylov_transient)
                  + krylov_external)
        krylov_kinds = {tag: label for (label, _), (tag, _) in zip(raw, tagged)}
        on_device = False
    elif on_device:
        factor_items = ()
    else:
        factor_items = tuple(host_factor_items(
            back_end, f'SuperLU L + U factors of the driven operator ({_counted_on(mesh)})',
            host_counted_lu_bytes(counted, unknowns), unknowns, entries, symmetric=symmetric,
            role='linear'))
    run_items, transient_items, external_items, external_extra = [], [], [], 0
    if on_device:   # one factor kept across the frequencies, refactorised in place (FEMPhysics3D._kept_factors)
        from ...solvers.direct_estimates import FactorFill
        mixed = resolved_back_end(context.solvers) == 'cudss_mixed'
        # fem3d factorises with symmetric_known=symmetric: its refreshes take the fused route
        kept_cudss_items(run_items, transient_items, unknowns, entries, mixed, later_factorisations(context),
                         role='linear', symmetric_known=symmetric)
        if columns > 1 and not mixed:   # cudss_factor "Batched solves": the block on the device
            transient_items.append((CUDSS_SOLVE_PHASE, solver_item('linear', f'cuDSS batched solve buffers ({columns} '
                                                                             'columns: upload, equilibrated, solution, '
                                                                             'result; complex128)'),
                                    4 * columns * vector_bytes))
        external_items, external_extra = cudss_factor_items(
            'the Nedelec driven operator', unknowns, entries, dimensions=FactorFill(counted),
            mixed=mixed, general=not symmetric, role='linear')
    assembled_items = (
        (f'streamed assembly: one chunk of K and M blocks ({n_local} x {n_local}) and the kept slot map (int32 per '
         'block entry)', nedelec_stream_bytes(n_elements, n_local, 2)),
        (f'driven operator, K, M and their free-dof slices (~{row_entries} entries per row)', 5 * matrix_bytes),
        ('system vectors (row scale, diagonals, dof indices)', 4 * vector_bytes),
        ('host element materials (complex eps x 3, 1 / mu, PEC)', n_elements * (4 * COMPLEX128_BYTES + 1)),
    ) + _tensor_host_items(context, n_elements) + curved_estimates(mesh.sizing.geometry_order, mesh.n_edges)[0]
    columns_item = (f'column loads and solutions ({columns} column(s), complex128: loads, free rhs, free and full '
                    'solutions)', 4 * columns * vector_bytes)
    equilibrated_items = ()
    if krylov is None and not on_device and back_end == 'superlu':   # FEMPhysics3D._factorize scale_superlu: R A R
        equilibrated_items = (('equilibrated copy of the driven operator values (host SuperLU factors R A R)',
                               row_entries * COMPLEX128_BYTES * unknowns),)
    host_items = (factor_items + assembled_items + equilibrated_items + (columns_item,)
                  + _absorption_host_items(mesh, order, columns))
    reduced = _reduced_sweep_bytes(context, unknowns)
    reduced_items = ()
    if reduced is not None:   # solvers.reduced_basis on the host: kept columns, per wavelength A V, Q, R, vectors
        reduced_items = (('reduced wavelength sweep basis (complex128 columns)', reduced['basis']),
                         ('reduced solve temporaries (A V, Q: complex128)', reduced['solve']))
        host_items += reduced_items
    if krylov is not None:
        run_items = list(run_items) + list(krylov_run)
        transient_items = list(transient_items) + list(krylov_transient)
        external_items, external_extra = list(krylov_external), krylov_extra
    method = _driven_method(settings_values, context, mesh, unknowns, row_entries, symmetric, krylov, {
        'assembled': [label for label, _ in assembled_items], 'factor': factor_items, 'run': run_items,
        'transient': transient_items, 'external': external_items, 'krylov': krylov_kinds, 'columns': columns_item[0],
        'reduced': [label for label, _ in reduced_items]})
    run_items = list(run_items)
    if _absorbed_power_read(context):   # take_absorbed_power's float32 copy on the run backend
        run_items.append(('absorbed power density for the couplings (float32 per element)', FLOAT32_BYTES * n_elements))
    return MemoryEstimate.from_items((), host_items=host_items, run_items=run_items, transient_items=transient_items,
                                     external_items=external_items, external_extra=external_extra, methods=(method,))


def _absorption_host_items(mesh, order, columns) -> tuple:
    """fem_absorption3d after every driven solve: the per-element loss of every column (float64, kept until the next
    solve), the shown column's float32 density, and one ABSORPTION_CHUNK_ELEMENTS batch of real element blocks with
    its local coefficients and products (an upper figure: only lossy elements are integrated)."""
    n_elements = int(mesh.n_elements)
    n_local = 6 if order == 1 else 20
    chunk = min(n_elements, ABSORPTION_CHUNK_ELEMENTS)
    return (
        (f'absorbed power per element ({columns} column(s), float64) and the shown density (float32)',
         n_elements * (columns * FLOAT64_BYTES + FLOAT32_BYTES)),
        ('absorbed power element blocks (one batch: blocks, local coefficients, products)',
         chunk * n_local * (n_local * FLOAT64_BYTES + columns * (COMPLEX128_BYTES + 2 * FLOAT64_BYTES))),
    )


def _absorbed_power_read(context) -> bool:
    """An enabled coupling reads this physics' absorbed power (em_heat_joule, photogeneration)."""
    return any(coupling.enabled and coupling.source == context.physics_spec.name
               and coupling_reads_absorbed_power(context.registry, coupling)
               for coupling in context.spec.couplings)


def _driven_method(settings_values, context, mesh, unknowns, row_entries, symmetric, krylov, items):
    """SolveMethod of the driven frequency_domain solve on tetrahedra (FEMPhysics3D.solve_driven over
    fem_driven3d.solve_driven_3d) over _driven_memory_estimate's items: assembly with the boundary terms, a reduced
    sweep's tries, one factorisation per wavelength by the 'linear' back end (or nedelec_krylov's coarse factor and
    GMRES: krylov = its ResolvedSolver) shared by every right-hand side, the shown column. items: 'assembled' labels,
    'factor' / 'run' / 'external' (label, bytes) and 'transient' (phase, label, bytes) items, 'krylov' {tagged label:
    raw label} of nedelec_krylov's items, the 'columns' label, the 'reduced' labels (basis, then temporaries)."""
    backend = solver_backend(context.spec)
    wavelengths = study_wavelengths(settings_values, context)
    enabled = [feature.type for feature in context.physics_spec.features if feature.enabled]
    volume = any(name in _VOLUME_SOURCE_TYPES for name in enabled)
    excitations = _driven_columns(context) - int(volume)
    if volume and excitations:
        solution = (f'The dipoles and currents together give one right-hand side and each of the {excitations} port '
                    'excitations one more, all solved on the same factors in one call: each gives the electric field '
                    'everywhere.')
    elif excitations:
        solution = (f'Each of the {excitations} port excitations gives one right-hand side, all solved on the same '
                    'factors in one call: each gives the electric field everywhere.' if excitations > 1 else
                    'The port excitation gives one right-hand side: one solve gives the electric field everywhere.')
    else:
        solution = ('The dipoles and currents together give one right-hand side: one solve gives the electric field '
                    'everywhere.')
    boundary_terms = {feature.name for feature in WAVE_PORT_FEATURES + SURFACE_FEATURES + PERIODIC_PORT_FEATURES}
    on_boundary = any(name in boundary_terms for name in enabled)
    lead = ("Maxwell's equations, with the terms of the ports and walls on the boundary, link" if on_boundary
            else "Maxwell's equations link")
    unknowns_text = ('a few numbers on the edges and faces of every tetrahedron' if element_order(settings_values) == 2
                     else 'one number on every edge of the tetrahedra')
    factorised = factorised_when(context, len(wavelengths), bool(items['reduced']))
    columns = HeldObject(items['columns'], since='assemble')   # loads formed with the assembly, solutions kept
    common = dict(
        field='electric field', unknowns=unknowns, unknowns_text=unknowns_text, row_entries=row_entries,
        wavelengths=wavelengths, factorised=factorised, role='linear', symmetric=symmetric,
        assembled=items['assembled'], assembly_work=(_DRIVEN_ASSEMBLY_ITEM,), assembly_lead=lead,
        assembly_terms=('curl_curl',),
        reduced=items['reduced'][:1] + [HeldObject(label, until='reduced') for label in items['reduced'][1:]],
        reduced_basis=int(_study_values(context).get('rom_max_basis') or 20), solve_text=solution,
        fields_text='The first right-hand side (the sources, else the first port excitation) becomes the electric '
                    'and magnetic field you plot; the S matrix, the power each source delivers and the power absorbed '
                    'in every element (integrated over each lossy tetrahedron) are recorded at every wavelength.',
        formulation=curl_curl_formulation(element_order=element_order(settings_values), boundary_terms=on_boundary))
    if krylov is None:
        linear = (context.solvers or {}).get('linear')
        back_end = expected_back_end('auto' if linear is None else linear.values.get('back_end', 'auto'), backend,
                                     n_unknowns=unknowns)   # the runtime's 'auto' rule on the operator rows
        # FEMPhysics3D._kept_factors keeps a cuDSS / MUMPS / PARDISO factor across the wavelengths (refactorised in
        # place); a SuperLU factor lives through its solves only
        kept = back_end in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS
        factor = [label if kept else HeldObject(label, until='solve')
                  for group in ('factor', 'run', 'external') for label, _ in items[group]]
        factor += [HeldObject(label, until='factorise') for phase, label, _ in items['transient']
                   if phase == CUDSS_REFACTOR_PHASE]
        solve = [HeldObject(label, until='solve') for phase, label, _ in items['transient']
                 if phase == CUDSS_SOLVE_PHASE]
        return driven_direct_method(**common, back_end=back_end, factor=factor, solve=solve + [columns])
    # nedelec_krylov: its coarse factor (kept across the wavelengths on cuDSS / MUMPS / PARDISO) and GMRES in place of
    # the direct factorise / solve steps; the equilibrated copies and Krylov vectors live through one wavelength's solve
    coarse_kept = (krylov_coarse_back_end(krylov.values.get('coarse_back_end', 'auto'), backend)
                   in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS)
    prepare, iterate = [], [columns]
    for tagged, raw in items['krylov'].items():
        if raw.startswith((GMRES_BASIS_ITEM, SMOOTHER_VECTORS_ITEM)):
            iterate.append(HeldObject(tagged, until='iterate'))
        else:
            prepare.append(tagged if coarse_kept and raw.startswith(KRYLOV_COARSE_FACTOR_ITEM)
                           else HeldObject(tagged, until='iterate'))
    shell = pml_shell_fraction(mesh)
    steps = nedelec_krylov_steps(
        'linear', krylov.values, backend=backend, coarse_unknowns=krylov_coarse_unknowns(mesh.n_edges, unknowns, shell),
        columns=_driven_columns(context), solution=solution, symmetric=symmetric, shell=shell > 0.0, prepare=prepare,
        iterate=iterate, prepared=factorised)
    method = driven_direct_method(**common, back_end='scipy_splu', factor=(), solve=())   # steps replaced below
    replaced = []
    for step in method.steps:
        if step.key == 'factorise':
            replaced.extend(steps)
        elif step.key != 'solve':
            replaced.append(step)
    return replace(method, steps=tuple(replaced))


def _tetrahedra_memory_estimate(settings_values, mesh, context):
    """Host (Nedelec unknowns, _NEDELEC_ROW_ENTRIES per row): SuperLU counted on the built mesh (nedelec_factor_entries;
    size-based counts: the 3D heuristic at the Yee-equivalent unknowns) or a cuDSS factor (external, copies EIGEN_PHASE
    items), assembly blocks, CSR matrices, Arnoldi work, vectors; a frequency_domain study: _driven_memory_estimate."""
    if context.spec.study.type in DRIVEN_STUDIES:
        return _driven_memory_estimate(settings_values, mesh, context)
    order = element_order(settings_values)
    unknowns = nedelec_unknowns(mesh, settings_values)
    counted = _operator_factor_entries(settings_values, mesh, order, unknowns)
    row_entries = _NEDELEC_ROW_ENTRIES[order]
    n_local = 6 if order == 1 else 20
    n_elements = int(mesh.n_elements)
    n_resonances, n_wanted, n_basis = _arnoldi_sizes(context, unknowns)
    vector_bytes = COMPLEX128_BYTES * unknowns
    matrix_bytes = row_entries * COMPLEX128_CSR_ENTRY_BYTES * unknowns + INT32_BYTES * unknowns
    config = _boundary_config(settings_values)
    symmetric = not (config.has_bloch_phase or _gyrotropic(context))   # MUMPS / PARDISO: LDL^T of the pencil
    factorization = eigen_factorization(context.solvers, unknowns, symmetric=symmetric)
    if factorization in CUDSS_FACTORIZATIONS:
        factor_items = ()
    else:
        factor_items = tuple(host_factor_items(
            factorization, f'SuperLU L + U factors ({_counted_on(mesh)})',
            host_counted_lu_bytes(counted, unknowns), unknowns, row_entries * unknowns,
            symmetric=symmetric, eigen=True, role=EIGEN_ROLE))
    from ...solvers.direct_estimates import FactorFill
    fill = FactorFill(counted)
    # a Bloch phase or a gyration makes A nonsymmetric: the LU keeps the whole matrix, not the LDL^T lower triangle
    cudss_items, external_items, external_extra = _cudss_eigen_items(
        factorization, unknowns, row_entries * unknowns, not symmetric, 'the Nedelec curl-curl operator', fill,
        sparse_mass=True)
    # the Arnoldi basis (device Krylov-Schur where it runs, first pass only); the filter uploads A, W (and B without an
    # own factor) one at a time: one pattern of row_entries per row each; an own factor's solves and the filter share B
    fem_single_basis = _single_basis(_polished_search(factorization, unknowns, symmetric, config))
    fem_real = _real_values(settings_values, context, config)
    search_host, search_transient = resonance_search_items(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                                                           own_cudss=factorization in CUDSS_FACTORIZATIONS,
                                                           filter_entries=row_entries * unknowns,
                                                           scaled_block=False,   # fem3d: no symmetrizer, no D v
                                                           sparse_mass_entries=row_entries * unknowns,
                                                           symmetric_mass=symmetric, symmetric_operator=symmetric,
                                                           single_basis=fem_single_basis, real_values=fem_real)
    search_only = factor_items + tuple(search_host)   # after the assembly, released when the search ends
    assembled_items = (
        (f'streamed assembly: one chunk of K, M and W blocks ({n_local} x {n_local}; a single assembly keeps '
         'no slot map), beyond the factor that follows it',
         phase_before_items(nedelec_stream_bytes(n_elements, n_local, 3, slot_map=False),
                            sum(size for _, size in search_only))),
        (f'operator A, K, M, energy W and their free-dof slices (~{row_entries} entries per row)', 6 * matrix_bytes),
        ('system vectors (equilibration, window flags, energies, solve vectors)', 6 * vector_bytes),
        ('host element materials (complex eps x 3, 1 / mu, PEC)', n_elements * (4 * COMPLEX128_BYTES + 1)),
    ) + _tensor_host_items(context, n_elements) + curved_estimates(mesh.sizing.geometry_order, mesh.n_edges)[0]
    n_kept = kept_resonances(context, n_resonances)
    vectors_item = (f'resonance vectors ({n_kept} x complex128)', n_kept * vector_bytes)
    host_items = factor_items + assembled_items + (*search_host, vectors_item)
    method = _resonance_method(
        settings_values, context, unknowns, ('a few numbers on the edges and faces of every tetrahedron', row_entries),
        (n_resonances, n_wanted, n_basis), factorization, not symmetric, _boundary_config(settings_values).needs_cpml,
        resonance_search_parts(solver_backend(context.spec), unknowns, n_wanted, n_basis,
                               own_cudss=factorization in CUDSS_FACTORIZATIONS,
                               filter_entries=row_entries * unknowns, scaled_block=False,
                               sparse_mass_entries=row_entries * unknowns, symmetric_mass=symmetric,
                               symmetric_operator=symmetric, single_basis=fem_single_basis, real_values=fem_real),
        assembled_items, factor_items, cudss_items, external_items, vectors_item, order=order)
    return MemoryEstimate.from_items((), host_items=host_items, transient_items=cudss_items + tuple(search_transient),
                                     external_items=external_items, external_extra=external_extra, methods=(method,),
                                     host_search_labels=[label for label, _ in search_only])


def _curl_curl_factor_scale(unknowns):
    """HostLU scale of the Yee curl-curl operator at `unknowns` (3 per cell), growing with the grid as fitted above."""
    return CURL_CURL_LU_SCALE * max(unknowns / CURL_CURL_LU_GROWTH_FROM, 1.0) ** CURL_CURL_LU_GROWTH_EXPONENT


def _nedelec_factor_work(settings_values, mesh, cudss) -> dict:
    """SolverWork sizes of a direct factor of the Nedelec operator: its own rows and entries (cuDSS: the 3D recipe holds
    at them; host: the 'auto' back end decides on them), a host factor with the scales of its counted fill
    (factor_time_scales, periodic_fill_ratio); {} for a host factor without a built mesh (the Yee-equivalent recipe)."""
    from ...solvers.direct_estimates import factor_time_scales, periodic_fill_ratio
    order = element_order(settings_values)
    rows = nedelec_unknowns(mesh, settings_values)
    if cudss:   # em3d_fem_driven_dipole, 78,494 rows: plan 0.81 s, factor 0.25 s predicted, 0.51-0.77 / 0.24 s measured
        return dict(unknowns=float(rows), nnz=float(_NEDELEC_ROW_ENTRIES[order] * rows))
    counted = nedelec_factor_entries(mesh, order, rows)
    if counted is None:
        return {}
    config = _boundary_config(settings_values)
    ring = periodic_fill_ratio(mesh.extent, rows, tuple(bool(config.periodic(name)) for name in AXES))
    factor_scale, solve_scale = factor_time_scales(counted * ring, rows)
    return dict(unknowns=float(rows), nnz=float(_NEDELEC_ROW_ENTRIES[order] * rows), factor_scale=factor_scale,
                solve_scale=solve_scale)


def _time_estimate(settings_values, mesh, context):
    """One host assembly and one 'eigen' shift-invert (2 n_resonances + 10 eigenpairs, a factorisation; its second
    search: cayley_search_time) on 3 E unknowns per cell; the squared Cayley map does two triangular solves per
    application (rhs 2), basis as fdfd3d, the factor growing with the grid as fitted above. Applications: the polished
    search counted from its restarts (POLISHED_RESTARTS_GUESS), else (cpml) per basis vector growing with the grid as
    fitted above.
    Tetrahedra: the factor by _nedelec_factor_work, else the same recipe at the Yee-equivalent unknowns of the Nedelec
    unknowns (uncalibrated); the per-axis PML growth taken at the cube root of the elements; a frequency_domain study:
    _driven_time_estimate."""
    if mesh.kind == TETRAHEDRON_MESH and context.study.type in DRIVEN_STUDIES:
        return _driven_time_estimate(settings_values, mesh, context)
    config = _boundary_config(settings_values)
    general = config.has_bloch_phase or _gyrotropic(context)
    # operator_rows: the rows the eigen runtime factors (its *_mixed size rule reads them), as the memory estimate
    if mesh.kind == TETRAHEDRON_MESH:
        operator_rows = nedelec_unknowns(mesh, settings_values)
        unknowns = float(operator_rows * YEE_EQUIVALENT_UNKNOWNS[element_order(settings_values)])
    else:
        operator_rows = live_unknowns_estimate(mesh, config)
        unknowns = 3.0 * float(mesh.n_cells)
    nnz = _ROW_ENTRIES * unknowns
    eigenpairs = resonance_eigenpairs(context)
    factorization = eigen_factorization(context.solvers, operator_rows, symmetric=not general)
    size = dict(unknowns=unknowns, nnz=nnz, factor_scale=_curl_curl_factor_scale(unknowns))
    if mesh.kind == TETRAHEDRON_MESH:
        size.update(_nedelec_factor_work(settings_values, mesh, factorization in CUDSS_FACTORIZATIONS))
    # the polished path (ARPACK floor 1e-6; complex64 basis rows: _single_basis): a mixed factor (small operators
    # factor in double, S5c) or, with cpml (a complex A, floored), any LDL^T of D A (solve_resonances polishes a double
    # one there too); the mixed-size rule (MIXED_EIGEN_MIN_UNKNOWNS) reads operator_rows
    polished = _polished_search(factorization, operator_rows, not general, config)
    unpolished_applications = (APPLICATIONS_PER_BASIS_PER_AXIS_CELL * float(mesh.n_cells) ** (1.0 / 3.0)
                               if config.needs_cpml else 0.0)
    search_count = ({'restarts': POLISHED_RESTARTS_GUESS} if polished
                    else {'applications_per_basis': unpolished_applications})
    assembly = te.TimeItem(_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact',
                           (te.HostStream(ASSEMBLY_BYTES_PER_ENTRY * nnz), te.PythonCalls(200)),
                           counter=physics_counter(context, 'assemblies'))
    # S9: the resonance filter per eigenpair of a pass (eigenfrequency._ResonanceFilter: A, and on tetrahedra the
    # sparse M and W, applied once per column block; was the "rest of the study": 628 ms against 16 ms on the Mie example)
    def candidate_filter(wanted):   # tetrahedra, no Bloch phase or gyration: a symmetric search
        return te.TimeEstimate((resonance_filter_time_item(
            context.backend, float(operator_rows) if mesh.kind == TETRAHEDRON_MESH else unknowns,
            3.0 * size['nnz'] if mesh.kind == TETRAHEDRON_MESH else nnz, wanted,
            symmetric=mesh.kind == TETRAHEDRON_MESH and not general, single_basis=_single_basis(polished)),))
    # SolverWork fields that a band sweep's full solves share (an LU: the general factor of cuDSS is not priced apart)
    shared = dict(dimensions=3, rhs=2.0, operator_rows=float(operator_rows),
                  device_arnoldi=factorization in CUDSS_FACTORIZATIONS, symmetric=not general)

    def search(wanted):
        return te.combine((candidate_filter(wanted), context.solver_work(
            'eigen', value_bytes=COMPLEX128_BYTES, solves=1.0, factorizations=1.0, eigenpairs=wanted,
            default_basis=ARNOLDI_BASIS_PER_WANTED * wanted, single_basis=_single_basis(polished), **shared, **size,
            **search_count)))
    # Weyl: an empty window holds 8 pi V / (3 lambda^3) modes below lambda (0: cayley_search_time)
    modes_below = 0.0 if config.needs_cpml else (
        8.0 * math.pi * math.prod(window_lengths(mesh)) / (3.0 * float(settings_values['wavelength']) ** 3))
    resonance_solve = te.combine((te.TimeEstimate((assembly,)),
                                  cayley_search_time(context, search, eigenpairs, modes_below)))
    if mesh.kind == TETRAHEDRON_MESH:   # no band sweep there
        return resonance_solve
    return with_band_sweeps(context, resonance_solve, unknowns=unknowns, nnz=nnz,
                            basis_per_wanted=ARNOLDI_BASIS_PER_WANTED, factor_scale=size['factor_scale'],
                            modes_below=modes_below, applications_per_basis=unpolished_applications, **shared)


def _driven_time_estimate(settings_values, mesh, context):
    """frequency_domain on tetrahedra: per study wavelength one host assembly and one factorisation of the 'linear'
    role with one solve per right-hand side (_driven_columns): a direct factor by _nedelec_factor_work, else
    (nedelec_krylov, no built mesh) the Yee-equivalent unknowns with the curl-curl scale of the eigen recipe. Every
    harmonic_generation adds one assembly, factorisation and solve per wavelength (fem_nonlinear3d), every
    nonlinear_mixing one per further channel and its guessed channel solves (mixing_time_counts: the nlfd guesses,
    kind 'guess'; its polarisation evaluations are not priced); a beam envelope adds its element blocks to the
    assembly (ENVELOPE_ASSEMBLY_SHARE)."""
    unknowns = float(nedelec_unknowns(mesh, settings_values) * YEE_EQUIVALENT_UNKNOWNS[element_order(settings_values)])
    nnz = _ROW_ENTRIES * unknowns
    points = float(context.count('harmonic_points', 1) or 1)
    adjoint = context.study.type == OPTIMIZATION_STUDY
    if adjoint:   # fem_adjoint3d: per evaluation and design wavelength one forward and one adjoint block on one factor
        points = (optimization_evaluations(context)[0]
                  * float(design_wavelength_count(context.physics_spec, context.parameters)))
    generations = float(_enabled_count(context, HARMONIC_GENERATION))
    mixing_factorizations, mixing_solves, _ = mixing_time_counts(context)
    columns = float(_driven_columns(context)) * (2.0 if adjoint else 1.0)
    curved_factor = curved_estimates(mesh.sizing.geometry_order, mesh.n_edges)[1]   # fem.curved3d (P2 geometry)
    extra_factor = (1.0 + ENVELOPE_ASSEMBLY_SHARE * bool(_enabled_count(context, BEAM_ENVELOPE))
                    + TENSOR_ASSEMBLY_SHARE * bool(_tensor_host_items(context, 1)))
    assembly = te.TimeItem(_DRIVEN_ASSEMBLY_ITEM, 'assembly', points * (1.0 + generations + mixing_factorizations),
                           'exact',
                           (te.HostStream(ASSEMBLY_BYTES_PER_ENTRY * nnz * curved_factor * extra_factor),
                            te.PythonCalls(200)),
                           counter=physics_counter(context, 'assemblies'))
    # fem_absorption3d after every driven solve: element blocks of the lossy elements (all of them: an upper figure)
    # and one quadratic form per column; uncalibrated
    order = element_order(settings_values)
    n_local = 6 if order == 1 else 20
    absorption = te.TimeItem(_ABSORPTION_ITEM, 'pass', points, 'exact',
                             (te.HostStream(float(mesh.n_elements) * n_local * n_local * FLOAT64_BYTES
                                            * (3.0 + columns) * curved_factor),
                              te.PythonCalls(50 + 20 * math.ceil(mesh.n_elements / ABSORPTION_CHUNK_ELEMENTS))),
                             counter=physics_counter(context, 'absorption_passes'))
    cudss = linear_solver_cudss(context.solvers)
    # nedelec_krylov runs its GMRES (and an 'auto' coarse cuDSS factor) on the run backend: no host-only pricing
    krylov = _linear_krylov(context.solvers, context.study.type) is not None
    # sweep_method 'reduced': how many wavelengths the basis serves is known only at run time
    reduced = context.study.values.get('sweep_method') == 'reduced'
    mixing = mixing_factorizations > 0.0 or mixing_solves > 0.0
    work = {'device_values': True} if cudss else {} if krylov else {'backend': 'cpu'}
    work.update(unknowns=unknowns, nnz=nnz, factor_scale=_curl_curl_factor_scale(unknowns))
    if not krylov:
        work.update(_nedelec_factor_work(settings_values, mesh, cudss))
    return te.combine((te.TimeEstimate((assembly, absorption), not_estimated=(
                           ('reduced wavelength sweep: priced as one factorisation per wavelength (an upper bound); '
                            'the reduced tries, O(unknowns x basis^2) each, are not priced',) if reduced else ())
                       + (('nonlinear mixing: the polarisation evaluations (quadrature over the nonlinear media per '
                           'channel solve) are not priced',) if mixing else ())),
                       context.solver_work('linear', value_bytes=COMPLEX128_BYTES,
                                           dimensions=3, solves=points * (columns + generations + mixing_solves),
                                           solves_kind='guess' if mixing else 'exact',
                                           factorizations=points * (1.0 + generations + mixing_factorizations),
                                           **work)))


# ---- type ----
_DESCRIPTION = (
    "3D finite elements (tetrahedra) or finite differences (Yee grid) for Maxwell's equations in the frequency domain, "
    "chosen by the mesh: Nedelec edge elements on a 'tetrahedra' mesh, for resonances and driven solves; the "
    "em_fdtd_3d "
    'Yee grid (E on cell faces, H on edges) on a rectangular mesh, for resonances only. The eigenfrequency study '
    'solves '
    'curl (mu^-1 curl E) = (omega / C0)^2 eps E for the resonances nearest the target '
    'wavelength: shift-invert of the operator assembled there (materials and PML frozen) by the eigen factorization '
    f'(host SuperLU, cudss / cudss_mixed on the GPU, or {HOST_DIRECT_NAMES} on the host, the last two the LDL^T of D '
    'A), ARPACK on the squared Cayley map (static gradient solutions sent to 0), on the live E faces only (Bloch phases '
    'in the wrap entries). Materials as em_fdtd_3d, as eps(omega_t) = eps - j sigma_e / (omega_t eps0) + chi(omega_t) '
    '(face means of the two cells; solver_defaults.subpixel_smoothing: the em_fdtd_3d anisotropic average on '
    'interface faces, undamped poles included, so curved surfaces converge smoothly) and mu_r - j sigma_m / (omega_t '
    'mu0) of the lower cell '
    'per H edge. Outputs of the selected resonance (scaled to 1 V/m real at its largest E sample): ex / ey / ez / hx / '
    'hy / hz _re / _im / _abs (H = j curl E / (omega mu0 mu) at the complex omega), e_abs (primary), e_intensity, '
    'h_abs (cell centres), w_e = eps0 / 4 sum eps_c |E_c|^2 and eps_r, shown as cut planes. Memory: host dominates, '
    'the 3D factor grows ~ n^(4/3), n = E unknowns (~3 per cell; a solver size rule warns above 1e6 and refuses 4e6); '
    'the device holds the eigen solve only: the 48 B per cell of resonance fields and (GPU, uncoupled, constant '
    'materials) the material arrays stay on the host. heat_em_thermo_optic writes eps_r (+ eps_xx / eps_yy), '
    'electrostatics_em_pockels all three, solid_em_strain_optic_3d all three and, on tetrahedra, the off-diagonal '
    'changes too, '
    "as a background coupling. Cells and faces are the Yee grid's; on a 'tetrahedra' mesh: Nedelec edge elements "
    '(discretization), one '
    'material value per element, cpml faces as a PML shell of pml_cells x the maximum element size meshed with the '
    'window (complex stretch tensor), the same eigen solve (sparse mass), outputs sampled at points (cut planes on a '
    'uniform sample lattice, derived values at quadrature points); periodic faces (Bloch k: hi-side unknowns = lo '
    'side times the phase, nonsymmetric LU) need the builtin mesher; no subpixel smoothing. Full permittivity tensors '
    '(tetrahedra only): eps_xy / eps_xz / eps_yz of crystals at any angle and the gyration vector of magneto-optic '
    'media (D = eps E + j E x g, non-reciprocal: isolators, circulators; nonsymmetric LU), constant over frequency; '
    'wave ports take a crystal turned in the port plane; periodic ports, far-field faces and design objects stay in '
    'diagonal media. Driven solves (tetrahedra '
    'only; the Yee grid stays eigen-only): the frequency_domain study solves (K - k0^2 M + sum B) e = f at every study '
    'wavelength (exp(+j omega t), materials, poles and PML at that omega) with one factorisation of the linear solver '
    'per wavelength shared by every right-hand side: one column for all volume sources (dipole_source, '
    'volume_current; FDTD amplitude meaning and sign) and one per port excitation (boundary-term features: incident '
    'power 1 W each; s_parameters lists the power-wave S matrix). The shown field (outputs as for a resonance, H at '
    'the real omega) is the sources column, else the first excitation; the last wavelength stays live. beam_envelope '
    'solves the slowly varying envelope A of E = A exp(-j k . x) instead (coarse meshes along long guides and '
    'beams); chi2_medium / chi3_medium with harmonic_generation add an undepleted second / third-harmonic solve per '
    'wavelength, with nonlinear_mixing a coupled multi-channel solve (pump depletion, SFG / DFG, Kerr SPM / XPM, '
    'two-photon absorption, power sweeps) on one factor per channel. Absorbed power '
    '(driven solves): absorbed_power [W/m^3] = the element-exact time average (omega eps0 / 2) (-Im eps_r) |E|^2 + '
    'Im(1 / mu_r) |curl E|^2 / (2 omega mu0) + surface_impedance losses, integrated with the Nedelec basis over each '
    'window element and divided by its volume (the PML shell and pec_domain elements: 0), of the shown pump column; '
    'absorbed_power_total sums it over a selection per wavelength and column; em_heat_joule (heat on the same '
    'tetrahedra mesh) takes it as the heat source, which makes every wavelength a coupled stationary fixed point (with '
    'heat_em_thermo_optic: the self-consistent photothermal shift); the conservation check em_power_balance compares '
    'the source power with losses, PML out-flow and port powers. Inverse design (tetrahedra): design_region '
    'densities per element and adjoint_objective terms (wave-port mode power, field intensity at a point); the '
    'optimization study refreshes only the design elements in the kept assembly of each design wavelength and takes '
    'dJ/d eps from one adjoint solve on the forward factor (output fields design_density, eps_sensitivity).')

EM_FDFD_3D = PhysicsType(
    name=TYPE_NAME,
    label='Electromagnetic Waves, frequency domain (3D)',
    family=EM_FAMILY,
    group='em',
    default_instance_name='em',
    description=_DESCRIPTION,
    summary=('Resonances of a 3D optical cavity, solved directly near a chosen wavelength: wavelength, quality factor '
             'and mode shape, for example of photonic-crystal and nanobeam cavities or the bands of periodic '
             'structures. A tetrahedron mesh solves it by finite elements, also with sources and ports at given '
             'wavelengths; a rectangular mesh by finite differences, resonances only.'),
    settings=_settings(),
    features=(_FEATURES + WAVE_PORT_FEATURES + FAR_FIELD_FEATURES + SURFACE_FEATURES + ENVELOPE_FEATURES
              + NONLINEAR_FEATURES + PERIODIC_PORT_FEATURES + DESIGN_FEATURES),
    material_properties=_FEM_MATERIAL_PROPERTIES,
    unset_values=em_unset_values(_FEM_MATERIAL_PROPERTIES, _SLOT_ARRAYS, ('pec_domain', 'design_region')),
    material_schema=_MATERIAL_SCHEMA,
    optional_material_schema=_FEM_OPTIONAL_MATERIAL_SCHEMA,
    state_fields=(FDFDRenderer3D.field_infos['eps_r'],),
    output_fields=tuple(FDFDRenderer3D.field_infos.values()) + tuple(DESIGN_FIELD_INFOS.values()),
    source_slots=source_slot_docs(_SLOT_ARRAYS),
    # frequency_domain / optimization: tetrahedra only; optomechanics: the optical physics of an
    # optomechanical_coupling (no quantum_noise: no cavity_drive / quantum features on 3D optics)
    supported_studies=(EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY, OPTOMECHANICS_STUDY),
    # sweep_method 'reduced': FEMResonancePhysics3D start_reduced_wavelengths (all columns of a wavelength at once)
    wavelength_sweep_methods=('direct', 'reduced'),
    wavelength_sweep_grids=(TETRAHEDRON_MESH,),
    coupled_wavelength_grids=(TETRAHEDRON_MESH,),   # FEMResonancePhysics3D: settable omega, step() = the driven solve
    default_study={'type': EIGENFREQUENCY_STUDY, 'settings': {'n_resonances': 6}},
    uses_dispersion=True,
    counts_undamped_poles=True,
    grids=_GRIDS,
    create=_create,
    domain_requirements=_domain_requirements,
    shortest_wavelength=shortest_solved_wavelength,
    eigen_searches=('nearest', 'targets', 'band'),   # em.resonance_shifts.MultiShiftResonances
    validate=_validate,
    memory_estimate=_memory_estimate,
    parked_material_arrays=_parked_material_arrays,
    time_estimate=_time_estimate,
    dimensions=(3,),
    subpixel_smoothing=True,
    # Automatic on the gpu: cudss_mixed, the examples' and self-tests' node (host SuperLU took 35-48 s to factor the Mie
    # examples, against ~1 s); a cuDSS refusal falls back to SuperLU (B1b)
    solver_roles={'eigen': eigen_role((EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY), mixed_factorization=True,
                                      auto_factorizations={TENSOR_MESH: 'cudss_mixed',
                                                           TETRAHEDRON_MESH: 'cudss_mixed'}),
                  'linear': DRIVEN_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly and solve; fields on the Domain's xp
)
