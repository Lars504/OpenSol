"""Model definition of 'em_eme_3d' (3D eigenmode expansion along z: settings, 'modes' material vocabulary, the port /
section-table / length-sweep / periodic / bend / PEC features, validation, memory estimate; the design features:
definition_design3d); registered by definition.register."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES,
                                     FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, solver_item)
from ...core.solve_method import HeldObject
from ...model.definition_helpers import eigen_factorization, eigen_role, eigen_subspace_size, superlu_size_issues
from ...model.expressions import referenced_names
from ...model.geometry import expand_entities
from ...model.schema import (OPTIMIZATION_STUDY, STATIONARY_STUDY, DomainRequirements, FeatureType, Issue, Param,
                             PhysicsType, array_owner, feature_path, solver_backend)
from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS, arnoldi_basis_bytes, arnoldi_basis_size
from ...solvers.direct_estimates import (factor_device_bytes, grid_fill, operator_copy_bytes, solve_buffer_bytes,
                                         solve_peak_bytes)
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS
from ...solvers.sparse_direct import scipy_available
from ..em.cross_section_modes import mode_eigen_count, size_issue_for
from ..em.definition_common import (CPML_BC_HELP, DEFAULT_WAVELENGTH, EM_FAMILY, FREQUENCY_DOMAIN_STUDY,
                                    PERIODIC_BC_HELP, all_solved_wavelengths, background_permittivity,
                                    boundary_settings_params, em_material_params, em_unset_values,
                                    first_solved_wavelength, make_pole, make_validate_physics, object_result,
                                    shortest_solved_wavelength,
                                    source_slot_docs, unused_wavelength_issues)
from ..em.materials import EM_MATERIAL_SCHEMAS
from ..em.memory_estimates import cross_section_row_entries, host_factor_items
from ..em.mode_methods import study_wavelengths
from ..em.wavelength_rerun import follow_wavelength_setting
from ..em3d.boundaries3d import BoundaryConfig3D
from .definition import (COMPLEX_EPS_HELP, OBJECTIVE_FEATURE, PORTS_FEATURE, SCALAR_OUTPUTS_HELP,
                         SECTION_TABLE_DESCRIPTION, SPARAMETERS_FEATURE, SIGMA_M_HELP, TRUNCATED_BASIS_HELP,
                         adjoint_time_estimate, apply_ports, apply_section_table, bend_feature,
                         design_slices, length_sweep_feature, length_sweep_host_items,
                         lossy_materials, optimization_repeats, other_em_issues, periodic_feature, physics_counter,
                         port_params, scalar_outputs, shared_time_estimate, validate_ports)
from .definition_design3d import EME_DESIGN_FEATURES_3D, gradient_memory, gradient_time, optimization_issues
from .eme_solve_methods import eme_method
from .renderer3d import EME_3D_FIELD_INFOS
from .solver import MODE_CACHE_BYTES, EME_PERMITTIVITY_ARRAYS, EME_PERMITTIVITY_SLOTS, ports_result, section_table_result
from .solver3d import FIELD_BLOCK_SLICES, EMEPhysics3D

TYPE_NAME_3D = 'em_eme_3d'
_PORT_FACE_TYPE = 'pec'          # z faces of the BoundaryConfig3D: ports, never read, no padding

# ---- settings ----
_BC_HELP = ' '.join((
    'Transverse faces of every cross-section (the xy plane of each z layer), as in em_modes. The z faces are the '
    'ports: the end z cell layers continue to infinity (no z padding).',
    CPML_BC_HELP,
    'The mode solves keep the PML modes as radiation (unlike em_modes), so radiating structures converge more slowly '
    'in n_modes.',
    PERIODIC_BC_HELP,
    'pec, pmc and mirrors make the outermost cell a ghost outside the wall plane, as em_modes does.',
))
_SETTINGS = (
    Param('wavelength', 'float', DEFAULT_WAVELENGTH, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          follows_parameters=True,
          help='Vacuum wavelength of a stationary solve; a frequency_domain study solves its own wavelengths '
               'instead. Materials enter at omega (sigma_e and poles complex). A sweep with reuse_build follows it '
               'without rebuilding (not on an auto mesh sized by it). Typical 1.31e-6 or 1.55e-6 m.',
          tip='Vacuum wavelength of the light in metres: 1.55e-6 for 1550 nm. A frequency domain study uses its own '
              'list instead.'),
    Param('n_modes', 'int', 20, label='Modes per section', min=1,
          help='Cross-section modes per section (shift-invert near (k0 n_eff_guess)^2, descending Re(beta^2), PML '
               'modes kept and listed last). ' + TRUNCATED_BASIS_HELP + ' Per section: one sparse factorisation of '
               '2 nx ny unknowns and an eigen-solve for n_modes + 6 eigenvalues (n_eff_guess unset, no bend, real '
               'eps / mu), else 2 n_modes + 10 (with cpml faces also when the n-th mode lies near the edge of the '
               'converged range). 10-40 typical.',
          tip='How many modes describe the light in each slice of the device. More modes are more accurate and '
              'slower.'),
    Param('n_eff_guess', 'float', None, label='Effective index guess', unit='1', min=0.0, min_exclusive=True,
          optional=True,
          help='Shift-invert target (k0 n_eff_guess)^2 of every section. Empty: the largest Re sqrt(eps mu) of each '
               'cross-section (most strongly guided modes first).',
          tip='Effective index near which the modes are searched. Empty starts at the highest refractive index of '
              'each slice.'),
    Param('section_tolerance', 'float', 0.0, label='Section tolerance', unit='1', min=0.0,
          help="z layers whose material rows (eps_xx, eps_yy, eps_r, sigma_e, mu_r, sigma_m, pole regions) differ from "
               "the section's first layer by at most this fraction of each array's max |value| over the window join "
               'it (solved on that layer); 0 = identical layers only (4.8e-7, float32 round-off, once a coupling '
               'writes the index, so a z-uniform index change stays one section). > 0 merges smoothly varying '
               'regions into a material staircase: with a heat or Pockels coupling every heated / driven layer '
               'differs where the field varies along z, so set e.g. 1e-5.',
          tip='How different two neighbouring slices may be and still count as one section. Use a small value such '
              'as 0.00001 when the material varies smoothly, e.g. after heating or near the ends of electrodes.'),
) + boundary_settings_params(_BC_HELP)

# ---- material vocabulary (em_modes rows: E_x, E_y, E_z see eps_xx, eps_yy, eps_r) ----
_MATERIAL_PROPERTIES = em_material_params('modes', {
    'eps_r': ('Isotropic: sets eps_zz (the E_z array eps_r) and eps_xx, eps_yy unless the material sets those; may '
              f'also use z. {COMPLEX_EPS_HELP} Dispersive material: the background eps_inf.'),
    'eps_zz': 'The only component E_z (along propagation) sees; overrides eps_r for E_z.',
    'sigma_e': f'Ohmic loss on every E component. {COMPLEX_EPS_HELP}',
    'mu_r': 'Real relative permeability.',
    'sigma_m': SIGMA_M_HELP,
}, tips={'eps_zz': ('Permittivity for the electric field along z, the direction of propagation. When set it replaces '
                    "'Relative permittivity' for that direction.")})

# ---- features ----
_PORT_PARAMS_3D = tuple(
    replace(param, unit='W', help='Incident mode power; scales only the reconstructed fields, not the S-matrix or '
                                  'power fractions.',
            tip='Power of the incoming light in watts; it only scales the field plots.')
    if param.name == 'input_power'
    else replace(param, choice_labels=(('lo', 'Low end (z_lo)'), ('hi', 'High end (z_hi)')),
                 help='Port face of the incident mode: lo = z_lo (incident toward +z), hi = z_hi.')
    if param.name == 'input_face' else param
    for param in port_params())
_PORTS_DESCRIPTION_3D = (
    "Ports (the z_lo / z_hi window planes) and excitation. Result 'table', one row per reported port mode of each "
    'face (input face first = reflection, then output face = transmission): output_face, mode_number, n_eff, '
    'n_eff_imag (Im < 0 lossy), s_abs2 = |S|^2 of the bilinear-normalised amplitudes, phase_deg = arg S (reference '
    'planes = the window z faces; each mode phased with its dominant transverse E real > 0 at its peak), '
    'power_fraction = |S|^2 p_out / p_in (p = power per unit amplitude). Port mode k = the k-th mode of the first / '
    'last section (input_mode ranking). Extras: wavelength, input_face, input_mode, input_power, transmission and '
    'reflection (summed over every mode of the face), s_matrix_real / s_matrix_imag over the reported modes (lo '
    'first), s_matrix_modes, s_matrix_power and s_matrix_propagating (the conservation checks). Without this '
    'feature: mode 1 at 1 W from z_lo. At most one per physics.')
BEND_DESCRIPTION_3D = (
    'Circular bend in the xz plane: the sections whose centre lies in [start, stop] along z are a bend of radius R '
    "about x = reference, drawn straightened. Each bent section uses the cross_section_modes bend map (model 'exact': "
    'transformation-optics image of the curved guide, eps and mu scaled by the radial factor), so n_eff = beta / k0 '
    'at the reference radius; straight - bent interfaces are mode-matched like any other (bend radiation goes into '
    'the PML modes of cpml x faces: raise n_modes). The field plot shows the straightened bend. Ranges must not '
    'overlap.')


def _apply_pec(ctx, solver, feature_spec, values, selection):
    if selection.is_all:   # refused by _validate_pec
        raise ValueError(f"pec_domain '{feature_spec.name}' selects 'all': select the conductor objects")
    for name in selection.objects:
        window, mask = ctx.object_box_mask(name)
        solver.add_pec(window, mask.copy())
    return None


def _validate_pec(vctx, physics_spec, feature_spec, values):
    """'all' is refused: no field could exist (and it would be a full-grid mask)."""
    try:
        entities = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    if 'all' not in entities:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  "a perfect electric conductor on 'all' fills every cross-section; select the conductor objects")]


def _pec_memory(values, n_selected_cells, mesh):
    """Cropped bool masks on the selection's 3D bounding box."""
    return MemoryEstimate.from_items((('PEC box masks (bool)', BOOL_BYTES * int(n_selected_cells)),))


_OBJECTIVE_DESCRIPTION_3D = (
    'Objective term of the EME cascade adjoint: weight times a port power fraction of the excitation, recorded every '
    'solve. Output field eps_sensitivity = dJ/d eps per unit volume [1/m^3] of J for an isotropic change (sum of the '
    'eps_xx, eps_yy and eps_r terms; per component: EMEPhysics3D.eps_sensitivity().cell_gradients), computed when the '
    'field is read or an optimization study asks for it. With a design_region or shape_region: on the z layers of the '
    'design only, the exact derivative of the solved scheme for any n_modes (degenerate modes and loss included): the '
    'cascade run backwards plus, where a section ends in the design, the change of its kept modes, from one '
    'factorisation and some tens of block solves per design section. Refused at run time: a cut after n_modes that '
    'splits degenerate modes (raise or lower n_modes by one), an eme_periodic block. Without a design: on every window '
    'z layer from the forward and one adjoint cascade field, no solve at all, but exact only for complete bases '
    '(converging with n_modes); an eme_periodic drawn cell then stands for all its periods. Port modes (first and last '
    'z cell layer) are held fixed; sigma_e, poles and mu_r are not differentiated. An optimization study maximises J '
    'over the design regions; for several wavelengths use one em_eme_3d physics per wavelength (a region on one of '
    "them serves all). Result 'xy' versus vacuum wavelength: series value and weighted (unit "
    '1); extras frequency, wavelength, quantity, mode_number, weight.')


_FEATURES_3D = (
    FeatureType(PORTS_FEATURE, 'Ports', 'source', None, params=_PORT_PARAMS_3D, result_kind='table',
                description=_PORTS_DESCRIPTION_3D,
                summary='The input and output of the device: which mode comes in, and how much of it is reflected '
                        'and transmitted into each mode.',
                apply=apply_ports, result=object_result(ports_result), validate=validate_ports),
    SPARAMETERS_FEATURE,
    FeatureType('eme_section_table', 'Section table', 'monitor', None, result_kind='table',
                description=SECTION_TABLE_DESCRIPTION.replace('along propagation_axis', 'along z')
                            .replace('cell layers', 'z cell layers'),
                summary='Lists the slices the device was cut into, with their length, effective indices and how '
                        'accurately neighbouring slices are joined.',
                apply=apply_section_table, result=object_result(section_table_result)),
    length_sweep_feature('z', 'Transmission of the device when a part of it is made longer or shorter along z, '
                              'without solving its modes again: for example a phase shifter or taper versus length.'),
    periodic_feature('z'),
    bend_feature('z', 'the x coordinate (the bend lies in the xz plane, about an axis along y)',
                 'Position across the waveguide along x, usually its centre, at which the bend has exactly the given '
                 'radius.', BEND_DESCRIPTION_3D),
    FeatureType('pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
                description='Perfect electric conductor cells of every cross-section (em_modes rule: E_z = 0 at the '
                            'selected cell centres, E_x / E_y = 0 on faces between two of them, the normal E on the '
                            "surface free), staircased; lossless in absorbed_power. Select objects: 'all' is refused.",
                summary='Makes the selected objects perfect metal, following the mesh cells.',
                apply=_apply_pec, validate=_validate_pec, memory_estimate=_pec_memory),
    replace(OBJECTIVE_FEATURE, description=_OBJECTIVE_DESCRIPTION_3D,
            summary='Marks a transmitted or reflected power fraction as a goal, so the solver also maps where a small '
                    'change of the material would raise or lower it. Use it to optimise the device.'),
    *EME_DESIGN_FEATURES_3D,
)


# ---- validation ----
_SHARED_VALIDATE = make_validate_physics(EME_PERMITTIVITY_SLOTS, time_domain=False,
                                         solved_wavelengths=all_solved_wavelengths)


def _size_issues(vctx, physics_spec, settings_values, path):
    """scipy missing: error; the host SuperLU cross-section size rule (2 nx ny unknowns; none for another
    eigen factorization: it checks its own estimate at run time); info on the z slices."""
    issues = []
    if not scipy_available():   # find_spec only: nothing imported on the GUI thread
        issues.append(Issue('error', path, 'em_eme_3d needs scipy (host sparse eigensolver), which is not installed: '
                                           'pip install scipy'))
    mesh = vctx.mesh
    if mesh is None:
        return issues
    nx, ny = int(mesh.nx), int(mesh.ny)
    issues += [Issue(issue.level, path, f'cross-section: {issue.message}') for issue in superlu_size_issues(
        vctx, physics_spec, size_issue_for(nx, ny), 2 * nx * ny, path, role='eigen', symmetric=False)]
    slices = mesh.window_axis_cells[2]   # z slices of the window
    issues.append(Issue('info', path, f'{slices} z slices (at most that many sections, one cross-section solve of '
                                      f'{2 * nx * ny:,} unknowns per distinct section)'))
    n_wanted = mode_eigen_count(settings_values['n_modes'])   # wide, uncapped (a lossless section may ask fewer)
    if n_wanted > 2 * nx * ny - 2:
        issues.append(Issue('info', path, f'n_modes {settings_values["n_modes"]} asks for {n_wanted} eigenvalues of a '
                                          f'{2 * nx * ny}-unknown cross-section: fewer modes come back'))
    return issues


def _validate_physics_3d(vctx, physics_spec, settings_values):
    """The shared EM checks, the unused wavelength setting, other EM types, scipy and the sizes, the optimization
    rules."""
    path = ('physics', physics_spec.name)
    issues = list(_SHARED_VALIDATE(vctx, physics_spec, settings_values))
    issues.extend(unused_wavelength_issues(vctx, settings_values, path))
    issues.extend(other_em_issues(vctx, path, TYPE_NAME_3D))
    issues.extend(_size_issues(vctx, physics_spec, settings_values, path))
    issues.extend(optimization_issues(vctx, physics_spec, settings_values, path))
    return issues


# ---- build, memory ----
def boundary_config_3d(settings_values):
    """BoundaryConfig3D of the four transverse bc_<face> settings, pec z port faces and the pml_* settings."""
    faces = {face: settings_values[f'bc_{face}'] for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    faces.update(z_lo=_PORT_FACE_TYPE, z_hi=_PORT_FACE_TYPE)
    return BoundaryConfig3D(faces, npml=int(settings_values['pml_cells']), order=int(settings_values['pml_order']),
                            sigma_factor=float(settings_values['pml_sigma_factor']),
                            kappa_max=float(settings_values['pml_kappa_max']),
                            alpha_max=float(settings_values['pml_alpha_max']))


def _domain_requirements(settings_values):
    return DomainRequirements(boundary_config=boundary_config_3d(settings_values))


def _create(ctx, physics_spec, settings_values):
    """EMEPhysics3D at the first solved wavelength with the dispersive poles of every material region (their
    background written into each permittivity array no permittivity property owns); never finalizes."""
    physics = EMEPhysics3D(ctx.domain, boundary_config=ctx.domain.boundary_config,
                           wavelength=first_solved_wavelength(ctx, settings_values),
                           n_modes=settings_values['n_modes'], n_eff_guess=settings_values['n_eff_guess'],
                           section_tolerance=settings_values['section_tolerance'],
                           eigen_solver=ctx.solvers(physics_spec.name)['eigen'])
    materials = ctx.domain.materials
    written = []
    for region in ctx.material_regions:
        if not region.dispersion:
            continue
        window, mask = ctx.region_window_mask(region)
        if not bool(mask.any()):
            continue
        for array in EME_PERMITTIVITY_ARRAYS:
            if array_owner(array, _MATERIAL_PROPERTIES, region.properties) is not None:
                continue
            background = background_permittivity(region.properties, region.dispersion, _MATERIAL_PROPERTIES, array)
            if referenced_names(background) <= set(ctx.parameters):
                materials.assign_window(array, window, mask, ctx.eval_scalar(background))
                written.append(array)
        for index, pole in enumerate(region.dispersion):
            try:
                dispersive_pole = make_pole(pole, ctx.eval_scalar)
            except ValueError as exc:
                raise ValueError(f"material '{region.name}', dispersion pole {index + 1}: {exc}") from exc
            physics.add_dispersive(dispersive_pole, window, mask)
    if written:
        physics.materials_changed(tuple(dict.fromkeys(written)))
    follow_wavelength_setting(ctx, physics_spec, settings_values, physics)
    return physics


def _memory_estimate(settings_values, mesh, context):
    """float32 q_abs on the device (the 3 complex64 E fields and the adjoint cache are host), per-mode-solve and q_abs
    block transients, one cuDSS factor at a time outside the pool (cudss eigen node); host items mostly (comments)."""
    nx, ny = int(mesh.nx), int(mesh.ny)
    slices = mesh.window_axis_cells[2]   # z slices of the window
    points = nx * ny
    n_cells = int(mesh.n_cells)
    unknowns = 2 * points
    n_modes = int(settings_values['n_modes'])
    n_eigen = max(mode_eigen_count(n_modes, unknowns), 1)   # wide: an upper figure (estimators see no materials)
    arnoldi_vectors = arnoldi_basis_size(n_eigen, unknowns, eigen_subspace_size(context.solvers))
    # e, h (2 P each) and the centred E (3 P) per mode, plus the H_x, H_y start shell of the next wavelength
    mode_set_bytes = COMPLEX128_BYTES * (n_modes * 7 + 2) * points
    on_device = eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS
    entries = cross_section_row_entries(context, _bent(context)) * unknowns
    # eigen mumps / pardiso: a host LU (not complex symmetric) at the counted fill x superlu_bytes_scale
    factor_items = () if on_device else tuple(host_factor_items(
        eigen_factorization(context.solvers), 'cross-section SuperLU L + U factors (counted)',
        grid_fill(unknowns, eigen_factorization(context.solvers), 2), unknowns, entries, symmetric=False, eigen=True,
        role='eigen'))
    # one mode solve at a time (cross_section_modes.solve_prepared_modes: the factor is local, freed on return), so its
    # device vectors are one transient phase. cuDSS general LU in double (the transverse-H operator is not complex
    # symmetric): the equilibrated CSR copy, rhs / equilibration / solution / applied vectors and the diagonal B of
    # device_factor_matvec, a device vector. E1: a real operator (lossless cross-section without PML) factors in float64
    # and B is a float64 vector; its solves of the complex Krylov vectors run as two real solves (complex128 vectors)
    mode_solve = []
    external_items, external_extra = (), 0
    if on_device:
        from ...solvers.device_matrices import device_matrix_bytes
        from ..em.memory_estimates import real_cross_section_solve
        real = real_cross_section_solve(settings_values, context)
        value_bytes, value_type = (FLOAT64_BYTES, 'float64') if real else (COMPLEX128_BYTES, 'complex128')
        mode_solve = [(f'cuDSS operator copy ({value_type} CSR)',
                       operator_copy_bytes(unknowns, entries, value_bytes, symmetric=False)),
                      ('cuDSS rhs buffer, row scale and one solve\'s vectors',
                       solve_buffer_bytes(unknowns, value_bytes) + solve_peak_bytes(unknowns, COMPLEX128_BYTES)),
                      (f'device mass diagonal B ({value_type} vector) and B x (complex128)',
                       device_matrix_bytes(unknowns, unknowns, symmetric=False, real=real, diagonal=True)
                       + COMPLEX128_BYTES * unknowns)]
        permanent, external_extra = factor_device_bytes(unknowns, entries, value_bytes, dimensions=2,
                                                        symmetric=False)
        external_items = ((solver_item('eigen', 'cuDSS cross-section LU factor (one section at a time)'), permanent),)
    # the device Krylov-Schur basis (gpu backend, eigs' size rule) lives for one mode solve, host ARPACK's is host
    basis_on_device, basis_bytes = arnoldi_basis_bytes(unknowns, arnoldi_vectors, solver_backend(context.spec),
                                                       device_matvec=on_device)
    if basis_on_device:
        mode_solve.append((f'device Krylov-Schur basis ({arnoldi_vectors + 1} complex128 rows + 2 work vectors)',
                           basis_bytes))
    # host: the operators, the mode-set cache with the start shells (capped), per slice 8 N^2 of partial cascades and
    # interfaces (every z slice taken as a section: an upper figure), the reconstruction / absorbed-power blocks
    host_basis = (() if basis_on_device else
                  ((solver_item('eigen', f'Arnoldi basis ({arnoldi_vectors} vectors)'), basis_bytes),))
    operators_item = ('cross-section operators A, B (sparse complex128)', 2 * COMPLEX128_CSR_ENTRY_BYTES * entries)
    cache_item = ('mode-set cache (capped)', min(max(slices, 1) * mode_set_bytes, MODE_CACHE_BYTES))
    cascade_item = ('partial cascades and interfaces (8 N^2 per section)', 8 * COMPLEX128_BYTES * n_modes ** 2 * slices)
    field_items = (('field reconstruction block', 2 * 3 * COMPLEX128_BYTES * FIELD_BLOCK_SLICES * points),
                   ('absorbed power block (|E|^2, Gauss mean, loss)', 2 * FLOAT64_BYTES * FIELD_BLOCK_SLICES * points),
                   # solver3d: the reconstructed E stays on the host on either backend (renderer uploads one float32
                   # read)
                   ('EME E fields (3 x complex64, host)', 3 * COMPLEX64_BYTES * n_cells))
    host_items = factor_items + host_basis + (operators_item, cache_item, cascade_item, *field_items)
    # the mode solve's arrays are all the 'eigen' job's (factor copies, its B upload, the Krylov basis)
    solve_labels = [solver_item('eigen', label) for label, _ in mode_solve]
    # _reconstruct uploads one float32 q_abs block at a time (freed after the copy)
    upload_items = [('field reconstruction', 'absorbed power block upload (float32)',
                     FLOAT32_BYTES * max(min(FIELD_BLOCK_SLICES // 3, slices), 1) * points)]
    transient_items = [('section mode solve', label, size)
                       for label, (_, size) in zip(solve_labels, mode_solve)] + upload_items
    run_items, features = [], [feature for feature in context.physics_spec.features if feature.enabled]
    adjoint_labels, gradient_labels = [], []
    if any(feature.type == 'adjoint_objective' for feature in features):   # one EpsSensitivity per physics
        # solver3d._cascade_sensitivity: host on either backend (the renderer uploads the density per read): the
        # float64 cell gradients and float32 density kept, the float64 density while it is summed
        adjoint_host = (('host adjoint gradients (3 x float64), density (float64 sum, float32 kept)',
                         (4 * FLOAT64_BYTES + FLOAT32_BYTES) * n_cells),
                        ('adjoint slice products block (complex128)',
                         3 * COMPLEX128_BYTES * FIELD_BLOCK_SLICES * points))
        host_items += adjoint_host
        gradient_host, gradient_transient, gradient_labels = gradient_memory(context, unknowns, n_modes, on_device)
        host_items += gradient_host
        transient_items += gradient_transient
        adjoint_labels = [label for label, _ in adjoint_host] + gradient_labels
    sweep_items = length_sweep_host_items(features, n_modes)
    host_items += sweep_items
    eigen = (context.solvers or {}).get('eigen')
    device_basis = solve_labels[-1:] if basis_on_device else []
    method = eme_method(   # cross_section_modes.solve_prepared_modes per section: machine precision, PML modes kept
        axis='z', slices=slices, section_text=f'its {nx} x {ny} cell cross-section', n_modes=n_modes,
        wavelengths=study_wavelengths(settings_values, context), repeats=optimization_repeats(context),
        cache_bytes=MODE_CACHE_BYTES, mode_derivatives=bool(gradient_labels),
        modes_cache=(cache_item[0],), cascade=(cascade_item[0], *(label for label, _ in sweep_items)),
        fields=[label for label, _ in field_items]
        + [HeldObject(label, until='fields') for _, label, _ in upload_items],
        adjoint=adjoint_labels,
        mode_solve={'factorization': eigen_factorization(context.solvers), 'unknowns': unknowns, 'n_wanted': n_eigen,
                    'n_basis': arnoldi_vectors, 'basis_on_device': basis_on_device,
                    'tolerance': 0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
                    'operators': (operators_item[0],),
                    'factor': [label for label, _ in factor_items] + solve_labels[:1 if on_device else 0]
                    + [label for label, _ in external_items],
                    'applied': solve_labels[1:3] if on_device else [],
                    'basis': device_basis[0] if device_basis else host_basis[0][0]})
    return MemoryEstimate.from_items(
        (('EME absorbed power q_abs (float32)', FLOAT32_BYTES * n_cells),),
        host_items=host_items, run_items=run_items, transient_items=transient_items, external_items=external_items,
        external_extra=external_extra, methods=(method,))


# run-time estimate: host bytes moved per stored entry by one cross-section assembly (scipy Yee products, PML stretch,
# active-index slicing; calibrate from the mode-solve share of solve_seconds)
CROSS_SECTION_ASSEMBLY_BYTES_PER_ENTRY = 800
_LAYER_ROWS = 7              # read arrays, pole and PEC boxes per z layer


def _bent(context) -> bool:
    """Whether any section lies in an eme_bend (estimators: its operator couples h_x and h_y everywhere)."""
    return any(feature.enabled and feature.type == 'eme_bend' for feature in context.physics_spec.features)


def _time_estimate(settings_values, mesh, context):
    """Shared section work (definition.shared_time_estimate) on 2 nx ny cross-section unknowns: per section the host
    assembly and mode set plus one 'eigen' shift-invert (2 n_modes + 10 eigenpairs, a factorisation each); per solve
    one row download per z slice and the field reconstruction (3 Gauss rows per layer when a material is lossy)."""
    nx, ny = int(mesh.nx), int(mesh.ny)
    slices = mesh.window_axis_cells[2]   # z slices of the window
    points = float(nx * ny)
    unknowns = 2.0 * points
    nnz = cross_section_row_entries(context, _bent(context)) * unknowns
    n_modes = int(settings_values['n_modes'])
    layers = points * slices
    gauss = 3.0 if lossy_materials(context) else 1.0
    # per slice its rows (a download on the gpu) and their comparison; E_x, E_y, E_z of both directions per Gauss row,
    # |E|^2 / Gauss mean / transposes, the complex64 field written into its host arrays, the float32 q_abs uploads
    solve_ops = ((slices, te.Transfer(_LAYER_ROWS * FLOAT32_BYTES * points)),
                 te.HostStream(3.0 * _LAYER_ROWS * FLOAT64_BYTES * layers),
                 te.DenseFlops(8.0 * 6.0 * gauss * n_modes * layers, host=True),
                 te.HostStream(8.0 * COMPLEX128_BYTES * gauss * layers),
                 te.HostStream(3 * COMPLEX64_BYTES * layers), te.Transfer(FLOAT32_BYTES * layers),
                 te.PythonCalls(100 + 20 * slices / FIELD_BLOCK_SLICES))
    # the layer's material arrays (a download on the gpu), the operator assembly (all 9 entries per row formed before the
    # vanishing h_x - h_y ones are dropped), per mode its fields and ModeSet rows
    mode_ops = (te.Transfer(6 * FLOAT32_BYTES * points),
                te.HostStream(CROSS_SECTION_ASSEMBLY_BYTES_PER_ENTRY * 9 * unknowns),
                te.HostStream(4.0 * 7 * COMPLEX128_BYTES * points * n_modes), te.PythonCalls(50 + 10 * n_modes))
    mode_set_bytes = COMPLEX128_BYTES * (n_modes * 7 + 2) * points
    shared, (mode_solves, mode_limit) = shared_time_estimate(context, slices, n_modes, unknowns, solve_ops, mode_ops,
                                                             mode_set_bytes, design_slices(context, slices, 'z'))
    n_wanted = max(mode_eigen_count(n_modes, int(unknowns)), 1)   # wide: an upper figure (lossless sections ask n + 6)
    solver_work = dict(unknowns=unknowns, nnz=nnz, value_bytes=COMPLEX128_BYTES, dimensions=2, eigenpairs=n_wanted,
                       solves_kind='guess', factorizations_kind='guess', symmetric=False)
    eigen = context.solver_work('eigen', solves=mode_solves, factorizations=mode_solves, **solver_work)
    gradient = gradient_time(context, slices, n_modes, unknowns,
                             context.solver_work('eigen', solves=1.0, factorizations=1.0, **solver_work))
    # the role's items join the solve_seconds group; their guessed counts bounded by the slices as the sections are
    ratio = None if mode_limit is None or mode_solves <= 0 else mode_limit / mode_solves
    seconds = physics_counter(context, 'solve_seconds')
    eigen = replace(eigen, items=tuple(
        replace(item, seconds_counter=seconds,
                limit=None if ratio is None else (item.limit if item.limit is not None else item.count) * ratio)
        for item in eigen.items))
    return te.combine((shared, eigen, adjoint_time_estimate(context, n_modes, float(mesh.n_cells)), gradient))


# ---- type ----
_DESCRIPTION = (
    'Bidirectional eigenmode expansion (EME) of a 3D device cut into sections along z, for waveguide devices long '
    'along z (tapers, phase shifters, couplers) where em_fdtd_3d would be large; z variations are staircases at the '
    'z mesh (refine or grade it). Each section is solved once for n_modes full-vector cross-section modes (em_modes '
    'discretisation of the xy plane, transverse bc_* faces, PML modes kept as radiation; repeated layers reuse their '
    'modes), normalised to the unconjugated <e, h> = sum (E x H).z dA = 1 (degenerate modes recombined orthogonal); '
    'interfaces are mode-matched by these overlaps and S-matrices cascaded by Redheffer star products (stable with '
    'evanescent modes), converging in n_modes. Outputs of the excitation (eme_ports), from the reconstructed E phasor '
    'at cell centres (sum of a_n e^{-j beta_n s} + b_n e^{-j beta_n (L - s)} per section; E_z of backward waves with '
    'the opposite sign): ex / ey / ez _re / _im, e_abs (primary), e_intensity, absorbed_power (1/2 omega eps0 (-Im '
    'eps) times the 3-point Gauss z mean of |E|^2, on lossy sections) and the permittivity arrays, shown as cut '
    'planes (an x or y cut shows the propagation). em_heat_joule reads absorbed_power; heat_em_thermo_optic and '
    'electrostatics_em_pockels write eps_r, eps_xx, eps_yy. Memory: host dominates (one cross-section '
    'factorisation at a time, cached mode sets, partial cascades, the E fields at 24 B per cell); GPU 4 B per cell of '
    "q_abs plus the material arrays. Eigen "
    "factorization 'cudss' "
    'factorises each cross-section on the GPU (general LU: the operator is not complex symmetric), '
    f"{' or '.join(repr(name) for name in HOST_DIRECT_DOUBLE_BACK_ENDS)} a MUMPS / PARDISO host LU under the SuperLU "
    "size limit. Studies: stationary and frequency_domain (each wavelength starts every section's shift-invert from "
    'its previous modes, when cached); optimization of adjoint_objective power fractions over a design_region (one '
    'density per cell or per column along y) or a shape_region (an outline in the zx plane, such as a taper), with the '
    'exact gradient of the truncated expansion. Section lengths are scanned by eme_length_sweep. Cannot share the '
    'model with another EM type.')

EM_EME_3D = PhysicsType(
    name=TYPE_NAME_3D,
    label='Electromagnetic Waves, eigenmode expansion (3D)',
    family=EM_FAMILY,
    group='em',
    default_instance_name='eme',
    description=_DESCRIPTION,
    summary='Light through a 3D waveguide device that is long along z, such as a taper or a phase shifter, computed '
            'by cutting it into slices with their own guided modes: transmission and reflection of each mode.',
    settings=_SETTINGS,
    features=_FEATURES_3D,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=em_unset_values(_MATERIAL_PROPERTIES, EME_PERMITTIVITY_SLOTS,
                                 ('pec_domain', 'design_region', 'shape_region')),
    material_schema=EM_MATERIAL_SCHEMAS['modes'],
    state_fields=tuple(EME_3D_FIELD_INFOS[name] for name in EME_PERMITTIVITY_ARRAYS),
    output_fields=tuple(EME_3D_FIELD_INFOS.values()),
    source_slots=source_slot_docs(EME_PERMITTIVITY_SLOTS),
    supported_studies=(STATIONARY_STUDY, FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=True,
    counts_undamped_poles=True,
    create=_create,
    domain_requirements=_domain_requirements,
    shortest_wavelength=shortest_solved_wavelength,
    validate=_validate_physics_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=scalar_outputs,
    scalar_outputs_help=SCALAR_OUTPUTS_HELP,
    dimensions=(3,),
    solver_roles={'eigen': eigen_role(flat_operator=True)},   # modes of cross-sections
    backends=('gpu', 'cpu'),   # host cross-section solves / cascade / E fields, q_abs on the Domain's xp
)
