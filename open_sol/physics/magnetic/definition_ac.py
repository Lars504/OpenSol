"""Model-layer definition of the 'magnetic_fields_ac' physics type (time-harmonic eddy currents at one frequency on
tensor or triangle meshes: settings, coils with solid conductors, material vocabulary, validation, estimates, scalars)
plus its template
and selftests; shares the face / held-region features, mu_dc Params and validate_magnetic_common with
definition_magnetostatics. Imports no cupy at module level."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.mirror import mirror_faces
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     MemoryEstimate, combine, diffusion_system_estimate, host_lu_bytes, solver_item,
                                     solver_items, window_cell_count)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...fem.diffusion import FEM_FILL_FACTOR, cudss_back_end, lagrange_entries_per_dof
from ...fem.magnetostatics import PLANAR_DEGREES
from ...fem.quadrature import triangle_rule
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_LINEAR_ROLE, conducts, coupling_target, element_order,
                                         evaluates_to, host_direct_back_end, is_axisymmetric, linear_solver_cudss,
                                         make_point_probe, material_follows_state, optional_material_param,
                                         reports_model_checks, selected_material_data, validate_points_inside)
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.host_direct import factor_label, solver_host_bytes, superlu_bytes_scale
from ...solvers.direct_estimates import size_issue
from ...solvers.solve_steps import direct_solve_steps
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS, scipy_available
from .circuit import COIL_RESULT_KEYS, CONDUCTORS, DRIVES, triangle_size_issue
from .definition_magnetostatics import (_BOTH_GRIDS, _FEATURES as _DC_FEATURES, _GEOMETRY_PARAM,
                                        _MATERIAL_PROPERTIES as _DC_MATERIAL_PROPERTIES, _apply_current_source,
                                        validate_magnetic_common)
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_AC_SCHEMA, MAGNETIC_PROPERTY_ARRAYS, OPTIONAL_MAGNETIC_AC_SCHEMA,
                        REMANENCE_ARRAYS, SATURATION_ARRAY)
from .renderer import MAGNETIC_AC_FIELD_INFOS
from .selftests_ac import (BUSBAR_DESCRIPTION, BUSBAR_LABEL, NEEDLE_AC_DESCRIPTION, NEEDLE_AC_LABEL,
                           busbar_proximity_spec, flux_concentrator_needle_ac_spec)

MAGNETIC_AC_TYPE_NAME = 'magnetic_fields_ac'   # = selftests_ac.MAGNETIC_AC_TYPE_NAME (selftests never import this)
_SHARED_FEATURE_NAMES = ('magnetic_insulation', 'symmetry', 'external_field', 'fixed_potential', 'thin_gap')
_SURFACE_LOSS_FEATURES = frozenset({'thin_layer', 'impedance_boundary'})   # scalar <feature>_loss each


# ---- settings ----
_FREQUENCY_PARAM = Param(
    'frequency', 'float', 50.0, label='Frequency', unit='Hz', min=0.0, min_exclusive=True, follows_parameters=True,
    help='omega = 2 pi f. One frequency per build: sweep it with a parameter (each value refactorises; a reused sweep '
         'build (reuse_build) follows a parameters-only value and keeps the factor plan). Skin depth delta = sqrt(2 / '
         '(omega mu0 mu_dc sigma_dc)): copper 9.3 mm at 50 Hz, 0.66 mm at 10 kHz, 66 um at 1 MHz; resolve delta with '
         '>= 3 cells near conductor surfaces. Quasi-static: no displacement current (sizes << c / f).',
    tip='Frequency of the alternating currents and fields.\n\n'
        'Higher frequencies push the current to conductor surfaces (skin effect): copper about 9 mm deep at 50 Hz, '
        '0.7 mm at 10 kHz. Use cells smaller than that depth near conductors.')
_SETTINGS = (_GEOMETRY_PARAM, _FREQUENCY_PARAM, DISCRETIZATION_PARAM)


# ---- material vocabulary ----
def _material_property(name, label, unit, help_text, tip):
    """AC material property Param, >= 0 (sigma_dc entries: kind, unit, bounds and flags as electric_currents')."""
    return optional_material_param(name, label, unit, MAGNETIC_PROPERTY_ARRAYS[name], 0.0, help_text, tip)


_SIGMA_DC_HELP = (
    'Sets sigma_dc_xx and _yy (component entries override it; they must be equal, else a run error); unset = 0: no '
    'induced current. Carries the eddy and solid-conductor currents; in stranded coils only the wire conductivity of '
    'the coil resistance. The electric_currents arrays: a sigma_dc(heat_T) expression reaches both. Copper 5.8e7, '
    'aluminium 3.8e7, stainless steel 1.4e6, electrical steel 2e6 (laminations: the stack value or lower), sea water '
    '4.8.')
_SIGMA_DC_TIP = ('Electrical conductivity of the material, where alternating fields induce eddy currents; empty means '
                 'an insulator.\n\nTypical: copper 5.8e7, aluminium 3.8e7, steel about 1e6 to 2e6.')
_MU_LOSS_HELP = (
    'mu = mu_dc - j mu_dc_loss (exp(+j omega t)); unset = 0. Dissipates q_magnetic = omega Im(nu) |B|^2 / 2, nu = 1 / '
    "(mu0 mu). Dispersive (tabulated mu', mu''): an expression of the swept frequency parameter. Typical: soft ferrite "
    'mu_dc 2000, mu_dc_loss 10 - 200 (rising with f); Metglas ~1e4 / 1e3 at 100 kHz.')
_MATERIAL_PROPERTIES = (
    *_DC_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (the magnetostatics Param objects)
    _material_property('mu_dc_loss', 'Magnetic loss (imaginary permeability)', '1', _MU_LOSS_HELP,
                       'How much magnetic energy the material turns into heat per cycle; empty means none.\n\n'
                       'Typical soft ferrites 10 to 200, rising with frequency.'),
    _material_property('sigma_dc', 'Static conductivity', 'S/m', _SIGMA_DC_HELP, _SIGMA_DC_TIP),
    _material_property('sigma_dc_xx', 'Static conductivity along x', 'S/m',
                       'Overrides sigma_dc for this axis; must equal sigma_dc_yy.',
                       "Static conductivity along x; replaces 'Static conductivity' there."),
    _material_property('sigma_dc_yy', 'Static conductivity along y', 'S/m',
                       'Overrides sigma_dc for this axis; must equal sigma_dc_xx.',
                       "Static conductivity along y; replaces 'Static conductivity' there."),
)


# ---- feature texts ----
_CURRENT_SOURCE_DESCRIPTION = (
    'Applied current density amplitude on the selected cells, added to field J_applied_re (sources and coils add; the '
    'coupled slot current_density, field J_coupled, is separate): planar J_z, axisymmetric J_phi, signs as in '
    'magnetostatics. An impressed current: conducting material under it still carries eddy currents (use a stranded '
    'coil for a winding).')
_COIL_DESCRIPTION = (
    'Coil or conductor carrying a time-harmonic current (param conductor). Go / return pairs: two coils at +I / -I (or '
    "phase 180). Result 'table': one row [feature, " + ', '.join(COIL_RESULT_KEYS) + '] of the latest solve (also '
    'scalars <feature>_<key>): the complex current and loop voltage (stranded: R_dc I + j omega flux linkage), Z = V / '
    'I: resistance Re Z, inductance Im Z / omega, power Re(V I*) / 2; planar per m of length (A, V/m, Ohm/m, H/m, '
    'W/m), axisymmetric whole rings (A, V, Ohm, H, W). With several conductors each Z includes the mutual terms '
    '(series +I / -I: the resistances and inductances add to the loop values). Mirror planes of the model (a symmetry '
    'face): a conductor reaching a plane joins its image and reports the unfolded conductor (extra mirror_factor = 2 '
    "per plane reached): stranded in series (turns, current and J stay the drawn cross-section's; flux linkage, "
    "resistance and voltage x mirror_factor), solid in parallel (the drive is the drawn part's; current and power x "
    'mirror_factor, resistance and inductance / mirror_factor). A solid conductor reaching a plane where magnetic '
    'insulation makes A odd is a build error; a conductor off the planes has image conductors of its own, not '
    'included.')
_THIN_LAYER_DESCRIPTION = (
    'Triangle mesh only. A conducting and / or magnetic sheet (thickness d, conductivity sigma, relative_permeability '
    'mu_r) too thin to mesh, on the outlines of the selected domain objects (outline parts on the window edge are '
    'dropped) and on whole selected outer faces. Inside the sheet the field is solved exactly across its thickness '
    '(1D: gamma = (1 + j) / delta, delta = sqrt(2 / (omega mu0 mu_r sigma))): the two sides get separate potentials '
    '(doubled nodes along the sheet) coupled by nu gamma [[coth, -csch], [-csch, coth]](gamma d), so A jumps by the '
    'eddy current the sheet carries and H_t by its tangential flux; exact for every d / delta while the sheet is thin '
    'against its radius of curvature and the field scale along it. sigma = 0: a magnetic sheet carrying the '
    'tangential flux mu0 mu_r d H_t. On an outer face the sheet is one-sided with backing behind it: insulation (A = 0 '
    'behind, a conducting wall) or symmetry (H_t = 0 behind, the sheet is the half of one twice as thick on a mirror '
    'plane); the face must have no other condition. The material drawn under the line is not reduced by d. A sheet '
    'may not touch fixed_potential regions, impedance_boundary conductors or coils; open sheet ends close on the '
    'single-valued nodes (a crack tip). Result table [feature, loss, energy] (time averages, W/m and J/m planar, W '
    'and J axisymmetric rings) and scalar <feature>_loss; the sheet loss is not in eddy_loss and is not passed to a '
    'heat coupling. Field plots show the window side of the doubled nodes.')
_IMPEDANCE_DESCRIPTION = (
    'Triangle mesh only. Leontovich surface impedance of a good conductor (conductivity sigma, relative_permeability '
    'mu_r) whose skin depth delta is small against its size and radius of curvature: E_t = Z_s n x H, Z_s = (1 + j) / '
    '(sigma delta). On the selected domain objects the conductor cells leave the solve (no field inside, A = 0 on '
    'their interior nodes) and their outline against the solved region carries the impedance; on selected outer faces '
    'the conductor lies beyond the window (the face must have no other condition). Time-averaged loss per area '
    '|H_t|^2 / (2 sigma delta) (a planar sheet in a uniform tangential field) and energy delta |H_t|^2 mu0 mu_r / 8; '
    'result table [feature, loss, energy] and scalar <feature>_loss (not in eddy_loss, not passed to a heat '
    'coupling). The conductor may not overlap fixed_potential regions, coils or a thin_layer.')
_PROBE_DESCRIPTION = ('|A| (planar A_z, axisymmetric A_phi) [T m] of the cell containing the point, one sample per '
                      'solve plus one at the end of the run.')
_SLOT_DOCS = ('A/m^2', 'J_z (axisymmetric J_phi; field J_coupled), a real amplitude at phase 0 added to the '
                       'current_source and coil features; each transfer replaces it.')
_SCALARS_HELP = (
    'Totals of the model unfolded over its mirror planes (a symmetry face: x 2 per plane; coils reaching a plane join '
    'their image). energy: time-averaged magnetic energy (1/4) Re(A^H K A) of the free cells; eddy_loss: '
    'time-averaged ohmic loss, the integral of q_eddy = sigma_dc |E|^2 / 2 over the conducting cells (stranded coils '
    'excluded); magnetic_loss: (omega / 2) Im(A^H K A), the mu_dc_loss dissipation (the integral of q_magnetic only '
    'approximately at material interfaces); planar per m (J/m, W/m), axisymmetric whole rings (J, W); per enabled '
    'coil <coil>_' + ', <coil>_'.join(COIL_RESULT_KEYS) + ' as its table result; per enabled thin_layer / '
    'impedance_boundary <feature>_loss (its loss, not in eddy_loss; its energy is in energy).')
_PHYSICS_DESCRIPTION = (
    '2D quasi-static time-harmonic magnetic fields (eddy currents): curl(nu curl A) + j omega sigma_dc A = J, nu = 1 / '
    '(mu0 (mu_dc - j mu_dc_loss)), phasors exp(+j omega t) of peak amplitude; planar A_z or axisymmetric psi = r A_phi '
    'as in magnetostatics (setting geometry). B from the complex face fluxes; J_conduction = sigma_dc E, E = -j omega '
    'A (+ v of solid conductors); q_eddy, q_magnetic and w_mag are time averages. Outer faces default to magnetic '
    'insulation. No remanence (a permanent magnet is static: magnetostatics). Tensor mesh: one complex host SuperLU '
    'factorisation (scipy required); an operator change (sigma_dc(heat_T), mu_dc) first tries GMRES preconditioned '
    'with the old factor. A time-dependent study re-solves only when a material, a source or a held value changed. '
    'Fields are edge-extended into an EM PML ring. Triangle mesh: complex elements (setting discretization) for planar '
    'A_z or axisymmetric A_phi (not psi), same features, scalars and results; state fields per element (A at the '
    'centroid, element means of B and the densities; plots show A, B on the nodes); a solid conductor touching the '
    'axis is a run error (v / r singular). There Automatic is a double cuDSS LDL^T on the gpu backend with '
    'nvmath-python (an operator change refactorises on the kept analysis; a cuDSS refusal falls back to host SuperLU '
    'with a warning), else host SuperLU.')
_PHYSICS_SUMMARY = ('Alternating magnetic fields with eddy currents, skin and proximity effects in conductors, planar '
                    'or rotationally symmetric. Gives the field, the losses and coil resistances and inductances.')


# ---- feature callbacks ----
def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), current=values['current'],
                           phase=values['phase'], turns=values['turns'], conductor=values['conductor'],
                           drive=values['drive'], voltage=values['voltage'], fill_factor=values['fill_factor'])


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, COIL_RESULT_KEYS...] of the latest solve."""
    result = solver.coil_results(coil)
    units = (('A', 'A', 'V', 'V', 'Ohm', 'H', 'W') if solver.axisymmetric
             else ('A', 'A', 'V/m', 'V/m', 'Ohm/m', 'H/m', 'W/m'))
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_KEYS], 'units': ['', *units],
            'rows': [[coil.name, *(result[key] for key in COIL_RESULT_KEYS)]], **result}


def _apply_thin_layer(ctx, solver, feature_spec, values, selection):
    """Interior sheet on the selected objects' outlines, one-sided sheet on the selected outer faces."""
    edges = ctx.boundary_edges(list(selection.objects)) if selection.objects else ()
    return solver.add_thin_layer(feature_spec.name, edges, outer_faces=tuple(selection.outer_faces),
                                 thickness=values['thickness'], sigma=values['conductivity'],
                                 mu_r=values['relative_permeability'], backing=values['backing'])


def _apply_impedance_boundary(ctx, solver, feature_spec, values, selection):
    """The selected objects become excluded conductors (impedance on their outline), outer faces one-sided."""
    mask = ctx.domain_mask(list(selection.objects)) if selection.objects else None
    return solver.add_impedance_boundary(feature_spec.name, conductor_mask=mask,
                                         outer_faces=tuple(selection.outer_faces), sigma=values['conductivity'],
                                         mu_r=values['relative_permeability'])


def _layer_result(session, solver, layer, feature_spec, options):
    """One table row [feature, loss, energy] of the latest solve (thin_layer / impedance_boundary)."""
    result = solver.layer_results(layer)
    units = ('W', 'J') if solver.axisymmetric else ('W/m', 'J/m')
    return {'kind': 'table', 'columns': ['feature', 'loss', 'energy'], 'units': ['', *units],
            'rows': [[layer.name, result['loss'], result['energy']]], **result}


_apply_probe, _probe_result = make_point_probe('vector potential amplitude', 'T m')


# ---- validation (CPU only) ----
def _material_issues(vctx, physics_spec, path):
    """Once per model: remanence is ignored (warning per material); no conducting material (info)."""
    if not reports_model_checks(vctx, physics_spec, MAGNETIC_AC_TYPE_NAME):
        return []
    issues = []
    any_conductor = False
    for material, properties, _ in selected_material_data(vctx.spec):   # unresolved ones: reported at the material
        any_conductor = any_conductor or conducts(properties, vctx.parameters, 'sigma_dc')
        if any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
               for name in REMANENCE_ARRAYS):
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets a remanence, which magnetic_fields_ac "
                                f"'{physics_spec.name}' ignores (a permanent magnet is a static field, not a phasor "
                                'at the frequency): solve it with magnetostatics'))
        saturates = evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0)
        saturation_names = [name for name, sets in ((SATURATION_ARRAY, saturates),
                                                    (BH_CURVE_PROPERTY, properties.get(BH_CURVE_PROPERTY) is not None))
                            if sets]
        if saturation_names:
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets {' and '.join(saturation_names)}, which "
                                f"magnetic_fields_ac '{physics_spec.name}' ignores (linear phasors at mu_dc; "
                                'saturation needs magnetostatics)'))
    if not any_conductor:
        issues.append(Issue('info', path, 'no selected material sets sigma_dc > 0: without conductors the solve is '
                                          'magnetostatics at phase 0 (no eddy currents; solid coils need sigma_dc)'))
    return issues


def _solver_issues(vctx, physics_spec, settings_values, path):
    """scipy missing (error); a cusolver_qr node (error: host matrices only); the window size (triangles: the dofs +
    circuit rows) against the host SuperLU limits (MUMPS / PARDISO too, uncalibrated; not on a cuDSS back end: its own
    estimate guards it)."""
    if not scipy_available():
        return [Issue('error', path, 'magnetic_fields_ac assembles on the host with scipy (SuperLU or cuDSS factor), '
                                     'and scipy is not installed: pip install scipy')]
    solvers = vctx.solvers(physics_spec) or {}
    resolved = solvers.get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        accepted = ', '.join(f"'{name}'" for name in MAGNETIC_AC_LINEAR_ROLE.setting_choices['back_end'])
        return [Issue('error', path, f"linear solver '{resolved.node}': magnetic_fields_ac factorises host matrices "
                                     f"(a host direct or cuDSS factor): use back_end {accepted}, or Automatic")]
    mesh = vctx.mesh
    if mesh is None or linear_solver_cudss(solvers):
        return []
    back_end = host_direct_back_end(solvers) or 'scipy_splu'   # MUMPS / PARDISO: the SuperLU limits, named by library
    if mesh.kind == TRIANGLE_MESH:
        order = element_order(settings_values)
        dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
        issue = triangle_size_issue(dofs + _circuit_rows(physics_spec), order, back_end)
        return [] if issue is None else [Issue(issue[0], path, issue[1])]
    sides = mesh.npml_sides
    issue = size_issue(back_end, mesh.nx - sides['x_lo'] - sides['x_hi'], mesh.ny - sides['y_lo'] - sides['y_hi'],
                       False, False, remedy='coarsen the mesh away from the conductors or shrink the domain')
    return [] if issue is None else [Issue(issue[0], path, issue[1])]


def _validate_coil(vctx, physics_spec, feature_spec, values):
    """A voltage drive needs a solid conductor."""
    if values.get('drive') == 'voltage' and values.get('conductor') == 'stranded':
        return [Issue('warning', feature_path(physics_spec, feature_spec),
                      "drive 'voltage' applies to conductor 'solid' only: a stranded coil is driven by its current")]
    return []


def _validate_ac(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = validate_magnetic_common(vctx, physics_spec, settings_values, MAGNETIC_AC_TYPE_NAME)
    issues.extend(_solver_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_material_issues(vctx, physics_spec, path))
    return issues


# ---- physics factory callbacks ----
def _create(ctx, physics_spec, values):
    """MagneticACPhysics (tensor) or MagneticACFEMPhysics (triangles, the discretization order) with the model mirror
    faces (core.mirror.mirror_faces, this physics' signs)."""
    host_solver = ctx.solvers(physics_spec.name)['linear']
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        from .solver_ac_fem import MagneticACFEMPhysics   # lazy: no solver code at definition import time
        solver = MagneticACFEMPhysics(ctx.domain, values['frequency'], axisymmetric=is_axisymmetric(values),
                                      discretization=values[DISCRETIZATION_SETTING], host_solver=host_solver)
    else:
        from .solver_ac import MagneticACPhysics   # lazy: no solver code at definition import time
        solver = MagneticACPhysics(ctx.domain, values['frequency'], axisymmetric=is_axisymmetric(values),
                                   host_solver=host_solver)
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    # a reused sweep build re-sets the frequency (both grid kinds are RerunSolvers)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


_N_FIELDS = len(MAGNETIC_AC_FIELD_INFOS) - 3   # fields.AC_FIELD_NAMES (the infos add mu_dc_xx / _yy, sigma_dc_xx)
_HOST_WINDOW_ARRAYS = 24   # complex128-equivalent host window arrays of one assembly / field update (estimate)
# Triangle meshes (uncalibrated): complex128 values per quadrature point of one post-processing (B (2), A, E, q_eddy,
# q_magnetic, w_mag, power and their element-integral temporaries) and host CSR copies (curl, mass, operator, eliminated
# rows / block, bordered)
_FEM_POINT_VALUES = 12
_FEM_CSR_COPIES = 6


def _cudss_items(context, n_unknowns, entries) -> dict:
    """from_items groups of the 'linear' cuDSS LDL^T of the complex symmetric host system (RecycledFactor:
    factorize_host at the first solve, so run items; refactorised on its plan when the operator follows a state: index
    maps kept, refresh peak transient), its solve vectors (transient) and the factor outside the pool, with the labels
    of its solve-method steps ('factor', 'solve'); empty groups on another back end."""
    from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, factor_device_bytes,
                                             index_map_bytes, operator_copy_bytes, refresh_peak_bytes,
                                             solve_buffer_bytes, solve_peak_bytes)
    back_end = cudss_back_end(context.solvers)
    if back_end is None:
        return {'run_items': [], 'transient_items': [], 'external_items': [], 'external_extra': 0, 'factor': [],
                'solve': []}
    mixed = back_end == 'cudss_mixed'
    run_items = [('cuDSS lower-triangle CSR copies (complex128)',
                  operator_copy_bytes(n_unknowns, entries, COMPLEX128_BYTES, symmetric=True, mixed=mixed)),
                 ('cuDSS rhs buffer and row scale', solve_buffer_bytes(n_unknowns, COMPLEX128_BYTES, mixed))]
    solve_items = [(CUDSS_SOLVE_PHASE, 'cuDSS solve vectors (complex128; mixed: the GMRES basis)',
                    solve_peak_bytes(n_unknowns, COMPLEX128_BYTES, mixed))]
    refactor_items = []
    if material_follows_state(context, _OPERATOR_PROPERTY_NAMES):   # refactorize on the plan: the device route
        run_items.append(('cuDSS index maps of the refactorisations', index_map_bytes(n_unknowns, entries)))
        refactor_items.append((CUDSS_REFACTOR_PHASE, 'cuDSS refactorisation (uploaded values, refresh or probe peak)',
                               refresh_peak_bytes(entries, COMPLEX128_BYTES, symmetry_check=True,
                                                  n_unknowns=n_unknowns, mixed=mixed)))
    permanent, extra = factor_device_bytes(n_unknowns, entries, COMPLEX128_BYTES, 2, mixed)
    run_items, solve_items, refactor_items = (solver_items('linear', group)
                                              for group in (run_items, solve_items, refactor_items))
    external_items = [(solver_item('linear', f"cuDSS LDL^T factor (complex128, {'mixed' if mixed else 'double'})"),
                       permanent)]
    return {'run_items': run_items, 'transient_items': solve_items + refactor_items, 'external_items': external_items,
            'external_extra': extra,
            'factor': ([label for label, _ in run_items + external_items]
                       + [HeldObject(label, until='factorise') for _, label, _ in refactor_items]),
            'solve': [HeldObject(label, until='solve') for _, label, _ in solve_items]}


# run-time item labels of _time_estimate (the solve method names them)
_HOST_BUILD_ITEM = 'window assembly and host build'
_FIELD_UPDATE_ITEM = 'source and field update'
_REBUILD_ITEM = 'operator rebuild'
_RECYCLED_ITEM = 'recycled-factor GMRES iterations'


def _harmonic_method(settings_values, context, sites, rows, labels, triangles) -> SolveMethod:
    """SolveMethod of a magnetic_fields_ac re-solve (MagneticACPhysics on the tensor window: the host system built in
    the study; MagneticACFEMPhysics on triangles: built by finalize, run time of the 'linear' job only), mirroring
    RecycledFactor: one complex factor, re-solves on it; an operator following a state rebuilds the system and solves by
    GMRES on the old factor (cuDSS: refactorises on its plan). sites = (count, where the unknowns sit), labels: the
    memory labels per step ('assembled', 'factor', 'solve', 'fields')."""
    count, where = sites
    frequency = float(settings_values['frequency'])
    from ...model.schema import solver_backend
    from ...solvers.sparse_direct import expected_back_end
    linear = context.solvers.get('linear')   # 'auto' as the runtime resolves it (run backend, size)
    back_end = ('scipy_splu' if linear is None else
                expected_back_end(linear.values.get('back_end', 'auto'), solver_backend(context.spec),
                                  n_unknowns=int(count) + int(rows)))
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    on_cudss = linear_solver_cudss(context.solvers)
    circuit = f' plus {rows} circuit row(s) for the solid conductors' if rows else ''
    built = (f"Ampere's law with the eddy currents at {frequency:.6g} Hz links each of the {int(count):,} unknowns to "
             f'its neighbours: one complex matrix{circuit}.')
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=True,
        factorised='whenever a material changes' if rebuilds and on_cudss else 'once',
        solution='One solve gives the vector potential with its phase everywhere; a new source only needs another '
                 'solve.',
        factor=(() if not triangles else tuple(labels['assembled'])) + tuple(labels['factor']),
        solve=labels['solve'])
    teaching = _ac_teaching(is_axisymmetric(settings_values), triangles, frequency, rows)
    steps = [] if triangles else [MethodStep('assemble', 'Balance each cell with its neighbours (finite volumes)',
                                             built, creates=tuple(labels['assembled']), work=(_HOST_BUILD_ITEM,),
                                             terms=('finite_volume_balance',),
                                             **teaching['assemble'])]
    steps += [factorise, solved]
    if rebuilds and not on_cudss:
        steps.append(MethodStep(
            'recycle', 'Re-solve after a material change (GMRES on the old factors)',
            'When a material follows another physics, the matrix is rebuilt and solved by a few iterations that use '
            'the old factors as a guide; only when those fail is it factorised again.',
            role='linear', terms=('gmres',), work=() if triangles else (_REBUILD_ITEM, _RECYCLED_ITEM),
            equation=(r"\left( \mathbf{L} \mathbf{U} \right)^{-1} \mathbf{K}' \mathbf{a} = \left( \mathbf{L} "
                      r'\mathbf{U} \right)^{-1} \mathbf{b}'),
            symbols=((r"\mathbf{K}'", 'the rebuilt matrix with the new material values'),
                     (r'\mathbf{L} \mathbf{U}', 'the factors of the old matrix: close to the new one, so the '
                                                'iterations need only a few rounds'),
                     (r'\mathbf{a}', 'the complex potential of every unknown')),
            diagram='iteration'))
    elif rebuilds and not triangles:
        steps[0] = replace(steps[0], also_work=(_REBUILD_ITEM,))
    steps.append(MethodStep('fields', 'Write the fields back to the mesh',
                            'B, H, the eddy currents and the losses become the fields on the mesh; the coil currents, '
                            'voltages and impedances are summed.',
                            creates=tuple(labels['fields']), work=() if triangles else (_FIELD_UPDATE_ITEM,),
                            **teaching['fields']))
    if triangles:
        set_up = (f'The vector potential is one complex unknown on each of the {int(count):,} {where}{circuit}. '
                  f'The build already turns the equations at {frequency:.6g} Hz into one complex matrix; it is '
                  'factorised at the first solve.')
    else:
        set_up = (f'The vector potential is one complex unknown in each of the {int(count):,} {where}. The build '
                  'checks the permeabilities and the held cells on a real copy of the equations; the complex matrix '
                  'is built in the study.')
    return SolveMethod(tuple(steps), set_up=set_up, **teaching['method'])


def _ac_teaching(axisymmetric, triangles, frequency, rows) -> dict:
    """Teaching fields of the magnetic_fields_ac solve method ('method', 'assemble', 'fields'): the eddy-current
    equation of the planar A_z or of the (r, z) potential around the axis (tensor: psi = r A_phi on the planar
    operator with c = nu / r; triangles: A_phi), exp(+j omega t) peak phasors, the finite-volume cell row (tensor) and
    the losses (solver_ac: q_eddy = sigma |E|^2 / 2, q_magnetic = omega Im(nu) |B|^2 / 2)."""
    eddy = r'\mathrm{j} \omega \sigma'
    if not axisymmetric:
        governing = rf'-\nabla \cdot \left( \nu \nabla A \right) + {eddy} A &= J_{{s}} + \sigma v_{{k}}'
        unknown = ('A', 'complex amplitude of the z component of the vector potential')
        cell = (r'\sum_{f} g_{f} \left( A_{P} - A_{N} \right) + \mathrm{j} \omega \sigma_{P} V_{P} '
                r'A_{P} &= J_{P} V_{P}')
        cell_symbols = (('A_{P}', 'complex potential of cell P'),
                        ('g_{f}', 'face conductance of the reluctivity: the two half cells in series'))
        curl = r'\nabla \times \left( A \, \hat{\mathbf{z}} \right)'
    elif triangles:
        curl = r'\nabla \times \mathbf{A}'
        governing = (rf'\nabla \times \left( \nu \nabla \times \mathbf{{A}} \right) + {eddy} \mathbf{{A}} &= '
                     r'\mathbf{J}_{s} + \sigma \frac{v_{k}}{r} \hat{\varphi}')
        unknown = (r'\mathbf{A}', 'complex amplitude of the vector potential, which points around the axis')
        cell, cell_symbols = '', ()
    else:
        governing = (rf'-\nabla \cdot \left( \frac{{\nu}}{{r}} \nabla \psi \right) + \frac{{{eddy}}}{{r}} \psi &= '
                     r'J_{s} + \sigma \frac{v_{k}}{r}, \quad \psi = r A_{\varphi}')
        unknown = (r'\psi', 'complex flux function: the radius times the vector potential around the axis')
        cell = (r'\sum_{f} g_{f} \left( \psi_{P} - \psi_{N} \right) + \frac{\mathrm{j} \omega \sigma_{P}}{r_{P}} '
                r'V_{P} \psi_{P} &= J_{P} V_{P}')
        cell_symbols = ((r'\psi_{P}', 'complex flux function of cell P'),
                        ('g_{f}', 'face conductance of nu / r: the two half cells in series'),
                        ('r_{P}', 'radius of the centre of cell P'))
        curl = r'\nabla \times \left( A_{\varphi} \hat{\varphi} \right)'
    symbols = (unknown,
               (r'\nu', 'reluctivity, 1 / (vacuum permeability times relative permeability); complex with a magnetic '
                        'loss'),
               (r'\sigma', 'electrical conductivity'),
               (r'\omega', f'angular frequency: 2 pi times {frequency:.6g} Hz'),
               (r'\mathrm{j}', 'imaginary unit: the fields are complex amplitudes (peak values) of exp(j omega t)'),
               ('J_{s}', 'current density of the stranded coils'),
               ('v_{k}', ('loop voltage of solid conductor k per radian around the axis: its ring voltage over 2 pi '
                          if axisymmetric else 'applied voltage per length of solid conductor k ') + '(0 elsewhere)'
                         + ('; a set current makes it one more unknown' if rows else '')))
    method = dict(equation=governing + rf' \\ \mathbf{{B}} &= {curl}, \quad \delta = '
                                       r'\sqrt{\frac{2}{\omega \mu \sigma}}',
                  symbols=symbols + ((r'\mathbf{B}', 'magnetic flux density'),
                                     (r'\delta', 'skin depth: the eddy currents push the field out of a conductor, '
                                                 'which it reaches only about this deep'),
                                     (r'\mu', 'permeability')),
                  diagram=f'eddy_skin:f={frequency:.6g}')
    if triangles:   # no assemble step: finalize builds the Galerkin matrix of the Lagrange elements in the build
        direction = r'\hat{\varphi}' if axisymmetric else r'\hat{\mathbf{z}}'
        method['equation'] += (r' \\ K_{ij} &= \int \nu \left( \nabla \times \mathbf{N}_{i} \right) \cdot \left( '
                               r'\nabla \times \mathbf{N}_{j} \right) dV + \mathrm{j} \omega \int \sigma '
                               r'\mathbf{N}_{i} \cdot \mathbf{N}_{j} \, dV, \quad \mathbf{N}_{i} = N_{i} '
                               + direction)
        method['symbols'] += ((r'K_{ij}', 'the complex matrix the build assembles on the triangles (finite '
                                          'elements)'),
                              ('N_{i}', 'shape function of node i on the triangles'),
                              ('dV', 'per metre of depth' if not axisymmetric else 'around the ring: r dA times '
                                                                                    'the angle'))
    assemble = {} if not cell else dict(
        equation=cell, diagram='balance_cell:u=A,c=nu',
        symbols=cell_symbols + (('V_{P}', 'area of cell P in the drawn plane ' + (
            '(per radian around the axis)' if axisymmetric else '(times 1 m of depth)')),
                                ('J_{P}', 'coil current density in cell P')))
    applied = r'\frac{v_{k}}{r}' if axisymmetric else 'v_{k}'
    fields = dict(equation=(rf'\mathbf{{J}}_{{e}} = -{eddy} \mathbf{{A}} + \sigma {applied}, \quad p = '
                            r'\frac{\left| \mathbf{J}_{e} \right|^{2}}{2 \sigma} + \frac{\omega}{2} '
                            r'\mathrm{Im}\left( \nu \right) \left| \mathbf{B} \right|^{2}'),
                  symbols=((r'\mathbf{J}_{e}', 'eddy current density (plus the applied part in solid conductors)'),
                           ('p', 'time-averaged loss per volume, eddy currents plus magnetic loss: the heat a coupled '
                                 'heat physics receives')))
    return {'method': method, 'assemble': assemble, 'fields': fields}


def _host_factor_items(context, superlu_label, superlu_bytes, n_unknowns, entries) -> tuple:
    """Host items of the 'linear' factor: SuperLU at its heuristic; a MUMPS / PARDISO back end (double only, the role)
    that heuristic x host_direct.superlu_bytes_scale (complex symmetric LDL^T: RecycledFactor asks symmetric=True;
    uncalibrated) + its own copies (host_direct.solver_host_bytes); none on cuDSS (_cudss_estimate)."""
    if linear_solver_cudss(context.solvers):
        return ()
    back_end = host_direct_back_end(context.solvers)
    if back_end is None:
        return ((superlu_label, int(superlu_bytes)),)
    label = factor_label(back_end)
    return ((f'{label} LDL^T factor (complex128, SuperLU heuristic scaled, uncalibrated)',
             int(superlu_bytes * superlu_bytes_scale(back_end, symmetric=True, complex_values=True))),
            (f'{label} solver copies (equilibrated operator, row scale)',
             solver_host_bytes(n_unknowns, entries, complex_values=True, symmetric=True)))


def _triangle_memory_estimate(settings_values, mesh, context):
    """MagneticACFEMPhysics: per-element float32 fields on the run backend; host complex CSR copies, the SuperLU factor
    (FEM fill over the 2D heuristic; cuDSS: _cudss_estimate), nodal values, the curl quadrature cache and the point
    values of one post-processing (uncalibrated)."""
    order = element_order(settings_values)
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = dofs + _circuit_rows(context.physics_spec)
    elements = int(mesh.n_elements)
    points = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings_values))).weights.size
    local = 6 if order == 2 else 3
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    factor_items = _host_factor_items(context, 'SuperLU L + U factors (complex128, FEM heuristic, uncalibrated)',
                                      FEM_FILL_FACTOR * host_lu_bytes(unknowns), unknowns, entries)
    built_items = (('host matrices (complex128 CSR copies)', _FEM_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('nodal A, B and loads (complex128)', 5 * COMPLEX128_BYTES * dofs),
                   ('curl quadrature cache (float64)', (2 * local + 3) * points * FLOAT64_BYTES * elements),
                   ('assembly COO (transient, complex128)', 3 * COMPLEX128_BYTES * local * local * elements))
    shown_item = ('quadrature point values of one post-processing (complex128)',
                  _FEM_POINT_VALUES * points * COMPLEX128_BYTES * elements)
    cudss = _cudss_items(context, unknowns, entries)
    method = _harmonic_method(settings_values, context, (dofs, 'mesh nodes' + (' and edges' if order == 2 else '')),
                              _circuit_rows(context.physics_spec),
                              {'assembled': [label for label, _ in built_items],
                               'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                               'solve': cudss.pop('solve'), 'fields': [shown_item[0]]}, triangles=True)
    return MemoryEstimate.from_items(((f'element fields ({_N_FIELDS} x float32)',
                                       _N_FIELDS * FLOAT32_BYTES * elements),),
                                     host_items=factor_items + built_items + (shown_item,), methods=(method,),
                                     **cudss)


def _memory_estimate(settings_values, mesh, context):
    """Device: the float32 phasor fields + the real window DiffusionSystem (anchor check, held cells:
    _assembly_only_system_estimate) (+ a cuDSS factor: _cudss_items); host: SuperLU factor, operator / eliminated /
    bordered matrices and window arrays; run: one window float32 transfer buffer. Triangles:
    _triangle_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _triangle_memory_estimate(settings_values, mesh, context)
    window_cells = window_cell_count(mesh)
    n_rows = _circuit_rows(context.physics_spec)
    factor_items = _host_factor_items(context, 'SuperLU L + U factors (heuristic)',
                                      host_lu_bytes(window_cells + n_rows), window_cells + n_rows, 5 * window_cells)
    built_items = (('host matrices (kept stencil and eliminated; operator and rows while building, bordered per '
                    'solve; complex128)', 4 * 5 * COMPLEX128_CSR_ENTRY_BYTES * window_cells),
                   ('host window arrays (complex128)', _HOST_WINDOW_ARRAYS * COMPLEX128_BYTES * window_cells))
    transfer_item = ('field transfer buffer (window float32)', FLOAT32_BYTES * window_cells)
    cudss = _cudss_items(context, window_cells + n_rows, 5 * window_cells)
    method = _harmonic_method(settings_values, context, (window_cells, 'window cells'), n_rows,
                              {'assembled': [label for label, _ in built_items],
                               'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                               'solve': cudss.pop('solve'), 'fields': [transfer_item[0]]}, triangles=False)
    run_items = [transfer_item] + cudss.pop('run_items')
    own = MemoryEstimate.from_items(
        ((f'fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * int(mesh.n_cells)),),
        host_items=factor_items + built_items, run_items=run_items, methods=(method,), **cudss)
    return combine((own, _assembly_only_system_estimate(window_cells)))


_A_SOLVE_ITEM = 'assembled operator (A_solve)'   # the item label of core.memory_estimate.diffusion_system_estimate


def _assembly_only_system_estimate(window_cells) -> MemoryEstimate:
    """The real float64 window DiffusionSystem of MagneticACPhysics (mu_dc / anchor check, held cells): no CG workspace
    or Jacobi diagonal (pcg=False: _AssemblyOnlySolver ignores the preconditioner), and its A_solve values a build
    transient (dropped after the checks: MagneticACPhysics._assemble). The linear-model nu / mu_dc window values are
    temporaries of the assembly (MagneticPhysics keeps them only while saturating, which this type never does)."""
    # caller_arrays: c_xx, c_yy = nu / r of the inherited MagneticPhysics._assemble, held through the assembly
    system = diffusion_system_estimate(window_cells, 'float64', pcg=False, caller_arrays=2)
    operator = [size for label, size in system.items if label == _A_SOLVE_ITEM]
    if len(operator) != 1:
        raise RuntimeError(f"magnetic_fields_ac estimate: diffusion_system_estimate has no single '{_A_SOLVE_ITEM}' "
                           'item (renamed?): the dropped A_solve cannot be moved to the build transient')
    return MemoryEstimate.from_items(
        tuple(item for item in system.items if item[0] != _A_SOLVE_ITEM), build_extra=system.build_extra + operator[0],
        host_items=system.host_items, run_items=system.run_items, transient_items=system.transient_items)


# run-time estimate guess: GMRES iterations of one recycled-factor solve after an operator change (sigma_dc / mu_dc
# following a state field; calibrate from the 'linear' role counters gmres_iterations / recycled_solves)
RECYCLED_GMRES_ITERATIONS_GUESS = 8
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)


def _circuit_rows(physics_spec) -> int:
    """Bordered circuit rows: enabled coils with conductor 'solid' and drive 'current' (raw params, defaults filled)."""
    return sum(1 for feature in physics_spec.features
               if feature.enabled and feature.type == 'coil' and isinstance(feature.params, dict)
               and feature.params.get('conductor', 'stranded') == 'solid'
               and feature.params.get('drive', 'current') == 'current')


def _time_estimate(settings_values, mesh, context):
    """Complex factor of the window system (+ one bordered row per current-driven solid conductor) through the 'linear'
    role (host SuperLU or cuDSS) after the real window assembly and the host build; re-solves reuse the factor, an
    operator following a state is rebuilt and solved by recycled-factor GMRES (cuDSS: refactorised on its plan); per
    step of a time_dependent study when driven. Triangles: the 'linear' work on the FEM unknowns only."""
    rows = _circuit_rows(context.physics_spec)
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    driven = coupling_target(context) or rebuilds
    per_step = context.time_dependent and driven
    if per_step:   # at most one re-solve per step (only after an input changed); the first solve is step 1's
        later, kind = 1.0, 'bounded'
    else:
        solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
        later = solves - 1.0

    # a cuDSS factor is not recyclable: each operator rebuild refactorises on its plan (and solves) instead of GMRES
    on_cudss = linear_solver_cudss(context.solvers)
    refactorised = on_cudss and rebuilds

    def linear_work(unknowns, nnz):
        if refactorised:
            counts = dict(solves=later if per_step else 1.0 + later, solves_kind=kind, per_step=per_step,
                          factorizations=later if per_step else 1.0 + later, factorizations_kind=kind,
                          factorizations_per_step=per_step)
        else:
            counts = dict(solves=1.0 if per_step or rebuilds else 1.0 + later,
                          solves_kind='exact' if rebuilds else kind, per_step=per_step and not rebuilds,
                          factorizations=1.0, factorizations_per_step=False)
        host = {} if on_cudss else {'backend': 'cpu'}   # SuperLU: factorize_host on either backend
        return context.solver_work('linear', unknowns=unknowns, nnz=nnz, value_bytes=16, dimensions=2, **counts,
                                   **host)

    if mesh.kind == TRIANGLE_MESH:
        order = element_order(settings_values)
        dofs = float(int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0))
        skipped = 'triangle assembly and post-processing' + ('' if on_cudss else ' and recycled-factor GMRES')
        return te.combine((te.TimeEstimate(not_estimated=(skipped,)),
                           linear_work(dofs + rows, lagrange_entries_per_dof(mesh, order) * dofs)))
    cells = float(context.window_cells())
    unknowns = cells + rows
    nnz = 5.0 * cells
    # real window DiffusionSystem (anchor check, held cells); host complex operator, eliminated and sliced copies
    build_ops = (te.Elementwise(6 * FLOAT64_BYTES * nnz, 2 * FLOAT64_BYTES * nnz, launches=30), te.PythonCalls(60),
                 te.HostStream(2 * 3 * COMPLEX128_CSR_ENTRY_BYTES * nnz), te.PythonCalls(100))
    # source and bordered system, the host phasor field arrays, one float32 transfer per field
    update_ops = (te.HostStream(2 * _HOST_WINDOW_ARRAYS * COMPLEX128_BYTES * cells
                                + 2 * COMPLEX128_CSR_ENTRY_BYTES * nnz),
                  te.Transfer(_N_FIELDS * FLOAT32_BYTES * cells), te.PythonCalls(80))
    items = [te.TimeItem(_HOST_BUILD_ITEM, 'build', 1.0, 'exact', build_ops)]
    items.append(te.TimeItem(_FIELD_UPDATE_ITEM, 'solve', 1.0 if per_step else 1.0 + later, kind, update_ops,
                             per_step=per_step, counter=('solvers', context.name, 'counters', 'solves')))
    linear = linear_work(unknowns, nnz)
    if rebuilds and later > 0 and on_cudss:
        items.append(te.TimeItem(_REBUILD_ITEM, 'build', later, kind, build_ops, per_step=per_step))
    elif rebuilds and later > 0:
        gmres_ops = (te.HostSolve(unknowns, 2, True),
                     te.HostStream(COMPLEX128_CSR_ENTRY_BYTES * nnz + 4 * COMPLEX128_BYTES * unknowns),
                     # complex Gram-Schmidt against half the Krylov basis on average
                     te.DenseFlops(8.0 * unknowns * 0.5 * RECYCLED_GMRES_ITERATIONS_GUESS, host=True))
        items += [te.TimeItem(_REBUILD_ITEM, 'build', later, kind, build_ops, per_step=per_step),
                  te.TimeItem(_RECYCLED_ITEM, 'iteration', later * RECYCLED_GMRES_ITERATIONS_GUESS,
                              'guess', gmres_ops, limit=later * RECYCLE_MAX_ITERATIONS, per_step=per_step,
                              counter=('solvers', context.name, 'roles', 'linear', 'counters', 'gmres_iterations'))]
    return te.combine((te.TimeEstimate(tuple(items)), linear))


def _scalar_outputs(settings_values, physics_spec):
    """energy, eddy_loss, magnetic_loss, then <coil>_<key> per enabled coil and <feature>_loss per enabled thin_layer
    / impedance_boundary feature."""
    names = ['energy', 'eddy_loss', 'magnetic_loss']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in COIL_RESULT_KEYS)
        elif feature.enabled and feature.type in _SURFACE_LOSS_FEATURES:
            names.append(f'{feature.name}_loss')
    return tuple(names)


# ---- type ----
_DC_FEATURES_BY_NAME = {feature.name: feature for feature in _DC_FEATURES}
_FEATURES = (
    *(_DC_FEATURES_BY_NAME[name] for name in _SHARED_FEATURE_NAMES),
    FeatureType('current_source', 'Current density', 'domain_condition', 'domain',
                params=(Param('density', 'float', 1e6, label='Current density amplitude', unit='A/m^2',
                              field_dependent=True,
                              help='Phase 0.',
                              tip='Amplitude of the alternating current per area flowing out of the drawing (in '
                                  'axisymmetric models: around the axis).'),),
                summary='Drives a given alternating current per area through the selected domains.',
                description=_CURRENT_SOURCE_DESCRIPTION, apply=_apply_current_source, grids=_BOTH_GRIDS),
    FeatureType('coil', 'Coil or conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('conductor', 'choice', 'stranded', label='Conductor', choices=CONDUCTORS,
                              choice_labels=(('stranded', 'Stranded winding'), ('solid', 'Solid conductor')),
                              help="'stranded': many thin turns, uniform J = turns I / area, no eddy currents (the "
                                   "cells' sigma_dc only sets the coil resistance); 'solid': one massive conductor "
                                   '(cells need sigma_dc > 0), J = sigma_dc (v - j omega A) / r with the applied field '
                                   'v uniform over it, skin and proximity effects included.',
                              tip='- Stranded winding: many thin turns, the current is spread evenly.\n'
                                  '- Solid conductor: one massive bar or ring; the current redistributes by the skin '
                                  'and proximity effects.'),
                        Param('drive', 'choice', 'current', label='Drive', choices=DRIVES,
                              choice_labels=(('current', 'Current'), ('voltage', 'Voltage')),
                              visible_if=(('conductor', ('solid',)),),
                              help="'current': one circuit row, the solve finds v; 'voltage': the solve finds the "
                                   'current. Stranded coils are current-driven.',
                              tip='Whether the current or the voltage of the conductor is given.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('conductor', ('stranded',)), ('drive', ('current',))),
                              help='Peak, per turn (solid: total; a conductor reaching a mirror plane reports '
                                   'mirror_factor times it), > 0 along +z (axisymmetric: counter-clockwise seen from '
                                   '+z).',
                              tip='Peak value of the alternating current; the sign sets the direction.'),
                        Param('voltage', 'float', 1e-3, label='Voltage amplitude', unit='V/m',
                              space_units=(('axisymmetric', 'V'),), visible_if=(('drive', ('voltage',)),),
                              help='Peak loop voltage: planar v (per m of length), axisymmetric around the ring '
                                   '(v = voltage / (2 pi r)).',
                              tip='Peak voltage driving the conductor (planar models: per metre of length).'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              help='Of the current or voltage phasor; held potentials and the external field are at '
                                   'phase 0.',
                              tip='Phase shift of this current in degrees; 180 reverses it.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1,
                              visible_if=(('conductor', ('stranded',)),),
                              help='Spread over the selected cross-section.',
                              tip='Number of wire turns in the selected cross-section.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0,
                              max=1.0, min_exclusive=True, visible_if=(('conductor', ('stranded',)),),
                              help='Conducting share of the cross-section; coil resistance = '
                                   'turns^2 / (fill_factor area^2) times the sum of (path length / sigma_dc) area '
                                   'over its cells (0 where sigma_dc is unset: an ideal winding).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.')),
                summary='A winding of thin turns or a solid conductor carrying an alternating current; reports its '
                        'current, voltage, resistance, inductance and loss.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, validate=_validate_coil,
                grids=_BOTH_GRIDS),
    FeatureType('thin_layer', 'Thin conducting layer', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('thickness', 'float', 1e-4, label='Layer thickness', unit='m', min=0.0,
                              min_exclusive=True,
                              help='Sheet thickness d; any d / delta, small against the curvature radius.',
                              tip='Thickness of the sheet; it is not meshed.'),
                        Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              help='sigma of the sheet; 0: a purely magnetic sheet.',
                              tip='Electrical conductivity of the sheet; 0 for a magnetic foil that carries no '
                                  'current.\n\nCopper 5.8e7, aluminium 3.8e7, steel about 1e6.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the sheet (real).',
                              tip='Relative permeability of the sheet; 1 for copper or aluminium.'),
                        Param('backing', 'choice', 'insulation', label='Behind an outer face',
                              choices=('insulation', 'symmetry'),
                              choice_labels=(('insulation', 'Magnetic insulation'), ('symmetry', 'Symmetry plane')),
                              help="Selected outer faces only: 'insulation' A = 0 behind the sheet, 'symmetry' H_t = "
                                   '0 behind it (the mirror plane through a sheet of thickness 2 d).',
                              tip='What lies behind a sheet on an outer face of the domain.')),
                summary='A metal sheet or foil too thin to mesh on domain outlines or outer faces: shields alternating '
                        'fields with its eddy currents and reports its loss.',
                description=_THIN_LAYER_DESCRIPTION, apply=_apply_thin_layer, result=_layer_result,
                grids=(TRIANGLE_MESH,)),
    FeatureType('impedance_boundary', 'Impedance boundary', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              min_exclusive=True,
                              help='sigma of the conductor.',
                              tip='Electrical conductivity of the conductor.\n\nCopper 5.8e7, aluminium 3.8e7.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the conductor (real).',
                              tip='Relative permeability of the conductor; 1 for copper or aluminium.')),
                summary='Replaces a good conductor by its surface: the field stays out of it apart from a thin skin '
                        'layer, whose loss is reported. Saves meshing the skin depth.',
                description=_IMPEDANCE_DESCRIPTION, apply=_apply_impedance_boundary, result=_layer_result,
                grids=(TRIANGLE_MESH,)),
    FeatureType('probe', 'Vector potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries',
                summary='Records the amplitude of the magnetic vector potential at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_BOTH_GRIDS),
)

_FIELD_INFOS = tuple(MAGNETIC_AC_FIELD_INFOS.values())


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind (no extra problems: validation and the run cover the rest)."""
    if mesh_kind == TRIANGLE_MESH:
        order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
        return (f'Finite elements on triangles ({order} elements) for the complex vector potential, solved directly '
                '(no iteration) once per frequency. Every feature works here; a solid conductor must not touch the '
                'symmetry axis.', [])
    return 'Finite volumes on rectangular cells, solved directly (no iteration) once per frequency.', []

MAGNETIC_FIELDS_AC = PhysicsType(
    name=MAGNETIC_AC_TYPE_NAME,
    label='Magnetic Fields, AC (2D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(MAGNETIC_AC_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_AC_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots={'current_density': _SLOT_DOCS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    dimensions=(2,),
    solver_roles={'linear': MAGNETIC_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; fields and the real window system on the Domain's xp
    grids=(TENSOR_MESH, TRIANGLE_MESH),   # triangles: MagneticACFEMPhysics (solver_ac_fem.py)
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The magnetic_fields_ac SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_ac_fem import AC_FEM_SELFTEST_CASES
    from .selftests_backend import AC_BACKEND_SELFTEST_CASES
    return AC_BACKEND_SELFTEST_CASES + AC_FEM_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_ac type, the 'busbar_proximity' and 'flux_concentrator_needle_ac' templates, then the
    selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_AC)
    registry.register_template(
        'busbar_proximity', BUSBAR_LABEL, BUSBAR_DESCRIPTION, busbar_proximity_spec,
        summary='Two copper bars carrying opposite alternating currents: the current crowds onto the facing sides, '
                'raising the resistance with frequency. Planar, frequency sweep.')
    registry.register_template(
        'flux_concentrator_needle_ac', NEEDLE_AC_LABEL, NEEDLE_AC_DESCRIPTION, flux_concentrator_needle_ac_spec,
        summary='The flux-concentrator needle in an alternating field: eddy currents in the needle reduce the gain '
                'below its tip as the frequency rises. Axisymmetric, frequency sweep.')
    registry.register_selftests(_selftest_cases)
