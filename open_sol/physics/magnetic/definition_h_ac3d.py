"""Model-layer definition of the 'magnetic_fields_h_ac_3d' physics type (time-harmonic 3D H formulation on tetrahedra,
linear conductors: settings, features, validation, estimates, scalars) and its selftest loader; registered by
definition_h_ac.register. The create builds MagneticHACFEMPhysics3D (h_harmonic3d.py). Rules of the discretisation are
definition_h3d's (periodic.py, infinite_elements.py: the features it shares with that type), those of one linear phasor
definition_h_ac's. Imports no cupy at module level."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.circuit import response_cache_bytes
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_helpers import (build_refusal_issues, coupling_target, face_conflicts, linear_solver_cudss,
                                         material_follows_state, mirror_feature_issues, numpy_calls,
                                         reports_model_checks, superlu_sized, validate_points_inside)
from ...model.definition_periodic import closed_axes
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE, external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .body_force import magnetic_force_feature
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
from .definition_ac3d import MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES, MAGNETIC_AC_3D_LINEAR_ROLE
from .definition_curie import IGNORED_CURIE
from .definition_h import H_CHOOSE_PARITY, H_FACE_FEATURES, enabled_features, h_circuit_ports
from .definition_h3d import (H3D_CHUNK_VALUES, H3D_CONDUCTOR_DOF_VALUES, H3D_ELEMENT_VALUES, H3D_GRIDS,
                             H3D_LAYER_BYTES_PER_ELEMENT, H3D_LAYER_ITERATION_BYTES_PER_ELEMENT, H3D_LIFT_VECTOR_PASSES,
                             H3D_RING_SEARCH_BYTES, H3D_TIE_DOF_BYTES, H3D_TIE_ENTRY_BYTES, H3D_TIE_MAP_BYTES_PER_DOF,
                             H3D_TIE_MAP_NUMPY_CALLS, H3D_TIE_REDUCE_BYTES_PER_ENTRY, H3D_TIE_REDUCE_NUMPY_CALLS,
                             RING_AXIS_PARAM, h3d_apply_insulation, h3d_apply_pmc, h3d_apply_probe, h3d_apply_symmetry,
                             h3d_drawn_rings, h3d_held_edges, h3d_operator_entries, h3d_transport_issues, h3d_unknowns,
                             ring_voltage_issues)
from .definition_h_ac import (CORRECTION_SOLVES_GUESS, H_AC_CONVENTION, H_AC_SETTINGS, H_PHASE_HELP, h_ac_air_issues,
                              h_ac_conductor_result, nonlinear_materials)
from .definition_magnetostatics import external_field_mirror_issues, mirror_plane_issues, validate_whole_window
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE
from .infinite_elements import INFINITE_ELEMENTS_H_3D, has_infinite_elements
from .materials import MAGNETIC_AC_3D_SCHEMA, REMANENCE_3D_ARRAYS
from .periodic import PERIODIC_FEATURE, apply_periodic_conditions, h_periodic_feature_type, periodic_mesh_axes
from .renderer import MAGNETIC_H_AC_3D_FIELD_INFOS

MAGNETIC_H_AC_3D_TYPE_NAME = 'magnetic_fields_h_ac_3d'   # = h_harmonic3d.MagneticHACFEMPhysics3D.type_label
_TIME_DOMAIN_TYPE = 'magnetic_fields_h_transient_3d'
_VECTOR_FIELDS = tuple(f'{name}_{axis}_{part}' for name in 'BHJE' for axis in 'xyz' for part in ('re', 'im'))
_RESULT_FIELDS = ('B_abs', *_VECTOR_FIELDS, 'J_abs', 'q_loss', 'w_mag')   # = h_harmonic3d.H3_AC_FIELD_NAMES
# feature types of the related physics that this one refuses by name: what to use instead
_REFUSED_FEATURES = {
    'circuit_probe': 'it records the time steps of a transient circuit (' + _TIME_DOMAIN_TYPE
                     + '); the result table of the external_circuit holds the voltage and current phasor of every '
                       'element',
    'superconductor': 'the E-J power law is nonlinear and has no phasor; use ' + _TIME_DOMAIN_TYPE,
}

# ---- settings, materials ----
_SETTINGS = tuple(
    replace(param, help=param.help.replace('smallest element area', 'smallest element size^2'))
    for param in H_AC_SETTINGS if param.name in ('frequency', 'air_resistivity'))
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz (shared Param objects)
    *MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES,      # sigma_dc, sigma_dc_xx, _yy, _zz
    *(param for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES if param.name == 'use_library_curve'),
)
_OPERATOR_PROPERTIES = tuple(param.name for param in _MATERIAL_PROPERTIES if param.name != 'use_library_curve')
_NO_COMPLEX_MU = ('the H formulation takes a real permeability mu_dc, so the hysteresis or relaxation loss this value '
                  'stands for is missing; the complex permeability runs in magnetic_fields_ac_3d')


def _nonlinear_materials(spec, parameters) -> list:
    """definition_h_ac.nonlinear_materials in this type's names."""
    return nonlinear_materials(spec, parameters, MAGNETIC_H_AC_3D_TYPE_NAME, REMANENCE_3D_ARRAYS, _TIME_DOMAIN_TYPE)


# ---- feature callbacks ----
def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'], values['B_z'],
                                     values['phase_x'], values['phase_y'], values['phase_z'])


def _apply_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['current'],
                                values['phase'], ring_axis=values['ring_axis'], drive=values['drive'],
                                voltage=values['voltage'])   # (the solver reads the value of its drive only)


_FORCE_FEATURE = magnetic_force_feature(3, H3D_GRIDS, ac=True, h_formulation=True)


def _apply_force(ctx, solver, feature_spec, values, selection):
    """The shared force total, its surface checked against the infinite-element layer."""
    return solver.check_stress_surface(_FORCE_FEATURE.apply(ctx, solver, feature_spec, values, selection))


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_AC_3D_FIELD_INFOS[probe.field_component].unit)


# ---- validation ----
def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; each component must fit the mirror planes (a phase of its own changes nothing: the parity
    rules hold per component)."""
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_3d', 'xyz'))


def _validate_conductor(vctx, physics_spec, feature_spec, values):
    """Drive 'circuit' needs an external_circuit, drive 'voltage' a closed ring."""
    return (validate_circuit_drive(vctx, physics_spec, feature_spec, values)
            + ring_voltage_issues(vctx, physics_spec, feature_spec, values))


def _validate_h_ac_3d(vctx, physics_spec, settings_values):
    """The features of the related types that are missing here (_REFUSED_FEATURES); the magnetic_fields_h_transient_3d
    rules that hold without time steps (face conflicts, mirror planes, one external field, transport currents:
    definition_h3d; those of the periodic conditions and the infinite-element layer: their features' own validation);
    the materials without a linear phasor (nonlinear_materials, once per model; overridden the build reports them);
    scipy, a cusolver_qr node, the host direct size limits, the air-resistivity warnings
    (definition_h_ac.h_ac_air_issues)."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = [Issue('error', feature_path(physics_spec, feature),
                    f'{MAGNETIC_H_AC_3D_TYPE_NAME} has no {feature.type}: {_REFUSED_FEATURES[feature.type]}')
              for feature in enabled if feature.type in _REFUSED_FEATURES]
    issues.extend(face_conflicts(vctx, physics_spec, H_FACE_FEATURES, path))
    if reports_model_checks(vctx, physics_spec, MAGNETIC_H_AC_3D_TYPE_NAME):
        for name, text in _nonlinear_materials(vctx.spec, vctx.parameters):
            issues.extend(build_refusal_issues(vctx.spec, ('material', name), text))
    issues.extend(mirror_plane_issues(vctx, physics_spec, H_FACE_FEATURES, choose_text=H_CHOOSE_PARITY))
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics (its components take phases of their own)'))
    issues.extend(h3d_transport_issues(vctx, physics_spec, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_H_AC_3D_TYPE_NAME} assembles on the host with scipy: pip '
                                           'install scipy'))
        return issues
    solvers = vctx.solvers(physics_spec) or {}
    resolved = solvers.get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_H_AC_3D_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
        unknowns = h3d_unknowns(mesh)
        if superlu_sized(vctx, physics_spec, unknowns):
            if unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
                issues.append(Issue('error', path, f'{unknowns:,} complex unknowns exceed the '
                                                   f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct '
                                                   'solver: coarsen the mesh or run on the gpu with cuDSS, or take '
                                                   f'{host_library_remedy()}'))
            elif unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
                issues.append(Issue('warning', path, f'{unknowns:,} complex unknowns: the host direct factor needs '
                                                     'many GB and minutes; consider cuDSS on the gpu backend, '
                                                     f'or {host_library_remedy()}'))
        issues.extend(h_ac_air_issues(mesh, settings_values, path))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticHACFEMPhysics3D with the build's 'linear' runtime, the model mirror faces and the periodic / sector
    conditions (after them); materials without a linear phasor are refused here by name (core.model_check)."""
    from ...core.model_check import model_check_of
    from .h_harmonic3d import MagneticHACFEMPhysics3D   # lazy: the solver imports cupy
    from .h_harmonic_common import NO_PHASOR
    for name, text in _nonlinear_materials(ctx.spec, ctx.parameters):
        model_check_of(ctx.domain).refuse(text, NO_PHASOR,
                                          key=(MAGNETIC_H_AC_3D_TYPE_NAME, 'nonlinear material', name))
    solver = MagneticHACFEMPhysics3D(ctx.domain, values['frequency'], air_resistivity=values['air_resistivity'],
                                     host_solver=ctx.solvers(physics_spec.name)['linear'])
    solver.materials_checked = True
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # edge ties and copy factor (checked at the build)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


_PATTERN_DATA = 5             # 8 B per entry: mass and curl data, the complex operator data and its real temporary
_DOF_VECTORS = 10             # complex128 per dof: h, residual, right-hand side, update, held values, a solve's copies
_ELEMENT_RESULTS = len(_RESULT_FIELDS) + 7   # host float64 per mesh element: the fields, the material reads
_COMPLEX_ELEMENT_VALUES = 60  # float64 per element of one field update: dof gather, H, B, J, E phasors, columns
# imaginary parts (float64) of the applied phasor's lift beside a layer, whose feature books the real ones: per edge the
# lift, M_layer g, the interface load and their difference; per element the lift's J
_LIFT_DOF_VALUES, _LIFT_ELEMENT_VALUES = 4, 3


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex symmetric factor (SuperLU at its counted fill; MUMPS / PARDISO scaled; cuDSS:
    cudss_ldlt_estimate_items on the 3D fill law), the pattern and its data arrays, the full mass and the free-free
    operator, the element and dof arrays, one build chunk, the conductors' held profiles, per ring its section, response
    and the section search, the element results, per circuit-driven conductor its port column and response (one
    operator), beside a periodic_condition the tie classes and the reduced operator P^T K P (the factor counted on all
    edges: an upper figure), beside an infinite-element layer the complex parts of its lift (the rest: its feature);
    device: the float32 fields (uncalibrated)."""
    from .h_formulation3d import ASSEMBLY_CHUNK   # lazy: the solver imports cupy
    dofs, elements, entries = h3d_unknowns(mesh), int(mesh.n_elements), h3d_operator_entries(mesh)
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, 3D curl-curl counted fill)',
                                          mesh_factor_entries(mesh, 1, dofs, element='nedelec',
                                                              periodic=closed_axes(context.physics_spec, 3)), dofs,
                                                              entries)
    built_items = (('operator pattern (indices, slots) and its data arrays (host)',
                    (2 * INT64_BYTES + _PATTERN_DATA * FLOAT64_BYTES) * entries + 36 * INT64_BYTES * elements),
                   ('full mass and free operator (CSR, host)', 2 * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element geometry, Whitney curls and phasors (host)',
                    ((H3D_ELEMENT_VALUES + _COMPLEX_ELEMENT_VALUES) * FLOAT64_BYTES + 6 * INT64_BYTES) * elements),
                   ('element blocks of one build chunk (host float64)',
                    H3D_CHUNK_VALUES * FLOAT64_BYTES * min(elements, ASSEMBLY_CHUNK)),
                   ('edge vectors (host complex128)', _DOF_VECTORS * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64)', _ELEMENT_RESULTS * FLOAT64_BYTES * elements))
    conductors, rings = len(enabled_features(context, 'conductor')), len(h3d_drawn_rings(context))
    if conductors:
        built_items += (('transport conductor profiles and patch loops (host float64, every edge: an upper figure)',
                         conductors * H3D_CONDUCTOR_DOF_VALUES * FLOAT64_BYTES * dofs),)
    if rings:
        built_items += (('ring sections: rim rows and complex responses, the section search (host, every element: an '
                         'upper figure)', rings * (FLOAT64_BYTES + 2 * COMPLEX128_BYTES) * dofs
                         + H3D_RING_SEARCH_BYTES * elements),)
    ports = h_circuit_ports(context)
    if ports:   # core.circuit.FieldCircuit (operator_changed without a key: one operator): [h; mu; nu] per port
        size = dofs + rings + h3d_held_edges(mesh)
        built_items += (('external-circuit port columns (float64) and responses (complex128, host)',
                         int(response_cache_bytes(size, ports, COMPLEX128_BYTES)) + ports * FLOAT64_BYTES * size),)
    if enabled_features(context, PERIODIC_FEATURE):
        built_items += (('periodic tie map: classes, P and the reduced operator P^T K P with its slot map (host)',
                         H3D_TIE_DOF_BYTES * dofs + (H3D_TIE_ENTRY_BYTES + FLOAT64_BYTES) * entries),)
    if has_infinite_elements(context.physics_spec) and enabled_features(context, 'external_field'):
        built_items += (('infinite-element lift of the applied phasor: imaginary parts (host float64)',
                         FLOAT64_BYTES * (_LIFT_DOF_VALUES * dofs + _LIFT_ELEMENT_VALUES * elements)),)
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTIES, dimensions=3)
    fields = ((f'element fields ({len(_RESULT_FIELDS)} x float32)',
               len(_RESULT_FIELDS) * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# host bytes read + written by the numpy passes, counted from the code
_BUILD_BYTES_PER_ELEMENT = 8 * (92 + 3 * 216 + 4 * 36)   # geometry, the mass and curl blocks, their pattern scatter
_RESIDUAL_BYTES_PER_ELEMENT = 900                    # J gather (h and the curls), |K| C rho J and its scatter (complex)
_RESIDUAL_BYTES_PER_DOF = 160
_FIELD_BYTES_PER_ELEMENT = 5000                      # mass blocks, means, the _RESULT_FIELDS columns, float32 casts


def _time_estimate(settings_values, mesh, context):
    """Per solve event (once off couplings; with a coupling or a state-dependent material per outer iteration or step):
    CORRECTION_SOLVES_GUESS solves with their residuals and the field update, one response per ring with a prescribed
    current and operator; one complex factorisation (cuDSS: one per operator). An external circuit adds, as in 2D, the
    correction of the closed field per solve event and CORRECTION_SOLVES_GUESS solves per circuit-driven conductor and
    operator. An infinite-element layer: its mapped blocks once and its mapped law with the lift terms per residual
    (bounded by all elements); a periodic_condition: P^T K P per operator, P^T r and P y per solve (the reduced
    system's smaller factor is not credited)."""
    unknowns, elements, entries = float(h3d_unknowns(mesh)), float(mesh.n_elements), float(h3d_operator_entries(mesh))
    rings = float(len(h3d_drawn_rings(context)))
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTIES)
    driven = coupling_target(context) or rebuilds
    per_step = context.time_dependent and driven
    if per_step:   # at most one re-solve per step
        events, kind = 1.0, 'bounded'
    else:
        events, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
    operators = events if rebuilds else 1.0
    operators_per_step = per_step and rebuilds
    on_cudss = linear_solver_cudss(context.solvers)
    circuit, ports = bool(enabled_features(context, EXTERNAL_CIRCUIT_FEATURE)), float(h_circuit_ports(context))
    event_solves = CORRECTION_SOLVES_GUESS + (1.0 if circuit else 0.0)
    port_solves = CORRECTION_SOLVES_GUESS * ports * (1.0 if operators_per_step or not per_step else 0.0) * operators
    residuals = events * (event_solves + 1.0) + port_solves
    items = [
        te.TimeItem('element blocks and operator assembly', 'build', operators, kind if rebuilds else 'exact',
                    (te.HostStream(_BUILD_BYTES_PER_ELEMENT * elements + 3.0 * COMPLEX128_CSR_ENTRY_BYTES * entries),
                     numpy_calls(80)), per_step=operators_per_step),
        te.TimeItem('residuals and corrections', 'solve', residuals, 'guess',
                    (te.HostStream(_RESIDUAL_BYTES_PER_ELEMENT * elements + _RESIDUAL_BYTES_PER_DOF * unknowns
                                   + COMPLEX128_CSR_ENTRY_BYTES * entries), numpy_calls(30)), per_step=per_step),
        te.TimeItem('field update', 'solve', events, kind,
                    (te.HostStream(_FIELD_BYTES_PER_ELEMENT * elements),
                     te.Transfer(len(_RESULT_FIELDS) * FLOAT32_BYTES * elements), numpy_calls(120)), per_step=per_step,
                    counter=('solvers', context.name, 'counters', 'solves'))]
    refactorised = rebuilds and on_cudss
    responses = rings * (operators if operators_per_step or not per_step else 0.0)
    if has_infinite_elements(context.physics_spec):   # (bounded by all elements; complex: twice the float64 bytes)
        items.append(te.TimeItem('infinite-element layer: mapped mass and curl tensors', 'setup', 1.0, 'exact',
                                 (te.HostStream(H3D_LAYER_BYTES_PER_ELEMENT * elements), numpy_calls(60))))
        items.append(te.TimeItem('infinite-element layer: mapped law and applied-field lift terms', 'solve', residuals,
                                 'guess', (te.HostStream(2 * H3D_LAYER_ITERATION_BYTES_PER_ELEMENT * elements
                                                         + H3D_LIFT_VECTOR_PASSES * COMPLEX128_BYTES * unknowns),
                                           numpy_calls(10)), per_step=per_step))
    if enabled_features(context, PERIODIC_FEATURE):   # (complex: the maps run on the real and the imaginary part)
        items.append(te.TimeItem('periodic reduction P^T K P', 'build', operators, kind if rebuilds else 'exact',
                                 (te.HostStream(2 * H3D_TIE_REDUCE_BYTES_PER_ENTRY * entries),
                                  numpy_calls(2 * H3D_TIE_REDUCE_NUMPY_CALLS)), per_step=operators_per_step))
        items.append(te.TimeItem('periodic maps P^T r and P y', 'solve',
                                 events * event_solves + responses + port_solves, 'guess',
                                 (te.HostStream(2 * H3D_TIE_MAP_BYTES_PER_DOF * unknowns),
                                  numpy_calls(2 * H3D_TIE_MAP_NUMPY_CALLS)), per_step=per_step))
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=16, dimensions=3,
                                 solves=events * event_solves + responses + port_solves, solves_kind='guess',
                                 per_step=per_step, factorizations=operators if refactorised else 1.0,
                                 factorizations_kind=kind if refactorised else 'exact',
                                 factorizations_per_step=refactorised and per_step,
                                 **({} if on_cudss else {'backend': 'cpu'}))
    missing = ('recycled-factor GMRES iterations after an operator change',) if rebuilds and not on_cudss else ()
    missing += ('external circuit network solve',) if circuit else ()
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing), linear))


_WINDOW_SCALARS = ('loss_power', 'air_loss_power', 'input_power', 'reactive_power', 'magnetic_energy',
                   'power_balance_error',
                   *(f'magnetic_moment_{axis}_{part}' for axis in 'xyz' for part in ('re', 'im')))
_CONDUCTOR_SCALARS = ('current_re', 'current_im', 'voltage_re', 'voltage_im', 'resistance', 'inductance', 'loss',
                      *(f'magnetization_{axis}_{part}' for axis in 'xyz' for part in ('re', 'im')))


def _scalar_outputs(settings_values, physics_spec):
    return _WINDOW_SCALARS + tuple(f'{feature.name}_{key}' for feature in physics_spec.features
                                   if feature.enabled and feature.type == 'conductor' for key in _CONDUCTOR_SCALARS)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    return ('Lowest-order edge (Whitney) elements on tetrahedra for the complex magnetic field, solved directly once '
            'per frequency (repeated on its residual); the current of a conductor that crosses the window is held by '
            'the field on the outer faces, that of a closed ring by one constraint (a given voltage around '
            'it needs none). Periodic faces share their edge unknowns.', [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('Natural condition n x E = 0 on the selected outer faces: no flux crosses them (B . n = 0). '
                           'Not beside a conductor with a current that crosses the window unless the face is a model '
                           "mirror plane of another physics (an error; with solver_defaults.model_check 'warning' the "
                           'face acts as a perfect conductor that carries return current); on such a plane it makes '
                           'the current odd (a conductor reaching the plane raises, unless it is half or a quarter of '
                           'a ring that ends there).')
_PMC_DESCRIPTION = ('n x H = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field on shared edges. Beside an external_field the held faces must close its '
                    'circulation (the applied field normal to the face), else the build refuses it. Not beside a '
                    'conductor with a current that crosses the window unless the face is a model mirror plane of '
                    'another physics.')
_SYMMETRY_DESCRIPTION = (
    'n x H = 0 held on the selected outer faces, which become model mirror planes where the current is even: field '
    'lines cross the face at right angles, currents run along it (J, E: components along the face even, across it odd; '
    'B normal to it even, along it odd). Fields unfold across the face; totals count the image (x 2 per plane). A '
    'conductor lying against the plane joins its image in parallel: current and impedance are those of the joined '
    'conductor (the drawn part carries half). An external_field beside the plane must be normal to it. Errors: another '
    'magnetic face feature on the face, non-Cartesian domains, a driven conductor between two mirror planes on one '
    'axis.')
_EXTERNAL_FIELD_DESCRIPTION = (
    'Uniform applied flux density with a peak amplitude and a phase per component: B_x cos(omega t + phase_x) and so '
    "on; components with phases of their own give an elliptical (rotating) field. Selection 'all' only, one per "
    'physics: every outer face without a face feature holds n x H = n x B / mu0 (keep objects several object sizes '
    'away). Without it the default faces hold n x H = 0 (plus the fields of the conductors that cross them). Beside '
    'model mirror planes each component must fit: normal to an even plane (symmetry), along an odd one. Beside a '
    'periodic_condition each component must be its own image; the cut faces are not held: a component whose every face '
    'along it is a cut (B_z with x and y periodic) enters by the jump of E across a translation pair, its mean over '
    'the cell being the given value; refused at the build when conducting regions cross every such pair or more than '
    'one body (plate) runs through the cell. A component that no face carries because all faces along it have a '
    "feature is refused too (these refusals run with a warning under solver_defaults.model_check 'warning'). Beside "
    'infinite_elements the field is applied at infinity (the layer carries the reduced field): a magnetic_insulation / '
    'odd mirror face then needs every component along it and the layer centre on its plane, a '
    'perfect_magnetic_conductor / symmetry / even mirror face one normal to it (the build raises).')
_CONDUCTOR_DESCRIPTION = (
    'A conductor with a net current of peak amplitude `current` at `phase`, or with that of an external_circuit (drive '
    'circuit), through the selected domains (in parallel: one voltage; sigma_dc > 0), which cross the window or close '
    'to a ring (there also from a given voltage around the loop); the geometry rules and refusals are those '
    'of the conductor of magnetic_fields_h_transient_3d. Crossing: exactly two patches on two different window sides '
    'at the default, off the window edges; positive from the side first in x_lo, x_hi, y_lo, y_hi, z_lo, z_hi to the '
    'other. The outer faces hold the field of a straight line current through the patch centroids and of its mirror '
    'images: exact for a straight round wire normal to two opposite sides, else keep the faces away; every outer face '
    'that is no mirror plane keeps the default. Ring: domains that reach no outer face at the default and close on one '
    'loop; the current through the cross-section is held exactly, positive about ring_axis; half a ring ending on an '
    'odd mirror plane is driven alike and reported as the full ring. The outer faces do not hold the field of a ring '
    'current: keep them several ring sizes away or use infinite_elements (a ring inside the layer is allowed, a '
    'crossing conductor is an error: the layer closes the window). Beside a periodic_condition a crossing conductor '
    'takes current 0 only, a ring may be driven, and either must stay off the periodic cuts (the build raises): its '
    'values are those of one copy. current 0: no net current (a ring: an open turn, _voltage the induced '
    'one). A conducting region without this feature carries what is induced in it (a ring: short-circuited). Drive '
    'voltage (rings only): the peak electromotive force `voltage` at `phase` around the full loop, positive about '
    'ring_axis, the current a result; voltage 0 = short-circuited, as without the feature, with its current reported. '
    'Drive circuit: the current phasor is that of the X element naming this feature in the external_circuit (from n+ '
    'into the conductor = from the entry side to the exit side, in a ring the positive sense; that of the joined '
    'conductor), solved with the field without iteration (the port impedance matrix of the field at this frequency); a '
    'ring is opened at its cross-section and connected there; for a crossing conductor it counts as a current that is '
    'not 0 in the rules above. Result table and scalars: <feature>_current, _voltage (_re / _im, peak), _resistance = '
    'Re(V / I), _inductance = Im(V / I) / omega (not a number for current 0; drive circuit: the impedance the circuit '
    'sees), _loss (time average), _magnetization_x / _y / _z (_re / _im). (1/2) V I* is the complex power its drive '
    'feeds in; with several driven conductors or an applied field V / I holds the mutual terms, and the '
    'inductance of a crossing conductor depends on the window size.')
_PROBE_DESCRIPTION = 'An element value at the point after every solve: a phasor part, an amplitude or a time average.'
_SCALARS_HELP = (
    'Time averages (mirror images and periodic copies counted): loss_power = int rho |J|^2 / 2 dV [W], of it '
    'air_loss_power in elements without sigma_dc (an artefact of air_resistivity); magnetic_energy = int mu |H|^2 / 4 '
    'dV [J]; input_power and reactive_power: real and imaginary part of the complex power fed in by the applied field '
    'and the conductor drives [W, var] (= loss_power and 2 omega magnetic_energy); power_balance_error: what is '
    'missing of that, relative. magnetic_moment_x / _y / _z (_re / _im) [A m^2]: peak phasor of (1/2) int (r - c) x J '
    'dV over the unfolded window about its centre, currents in the air included (nan with two mirror planes on one '
    'axis; beside a periodic_condition of the drawn copy; beside infinite_elements of the modelled region only, while '
    'losses and energy include the layer, there of the reduced field). Per enabled conductor <feature>_current_re / '
    '_im [A], _voltage_re / _im [V] (peak phasors of the joined conductor; a ring: around the full loop), _resistance '
    '[Ohm], _inductance [H], _loss [W] (x 2 per mirror plane it reaches), _magnetization_x / _y / _z (_re / _im) '
    '[A/m]: the moment about its centroid per volume, of the region joined with its images (divided by the applied H: '
    'the complex AC susceptibility).')
_PHYSICS_DESCRIPTION = (
    'Time-harmonic magnetic fields in 3D by the H formulation: the magnetic field phasor on lowest-order edge elements '
    'of tetrahedra, the current J = curl H constant per element, j omega mu H + curl(rho J) = 0, solved once per '
    'frequency; no gauge is needed. ' + H_AC_CONVENTION.replace('magnetic_fields_ac:', 'magnetic_fields_ac_3d:') +
    'Linear conductors (diagonal sigma_dc), a real linear permeability (diagonal mu_dc), air_resistivity in every'
    ' other element. A uniform applied field with a phase per component (elliptical, rotating), net currents through '
    'conductors that cross the window or close to rings, prescribed, from a voltage around a ring or from an external '
    'circuit (linear SPICE-like netlist, AC phasors, solved with the field), with their voltage and impedance, '
    'magnetic insulation, perfect magnetic conductor and symmetry faces, model mirror planes, periodic / sector '
    'conditions (one cell of a row, one sector of a ring; totals count every copy), an infinite-element layer (the '
    'applied field then acts at infinity), time-averaged force and torque: the rules of '
    'magnetic_fields_h_transient_3d. Beside magnetic_fields_ac_3d (the better default: second order, coils, complex '
    'permeability) it adds the applied field beside periodic cuts, net currents in rings without a cut, the complex '
    'magnetisation, and a second formulation that approaches the solution from the other side: the difference of the '
    'two shows the mesh error. Refused, having no linear phasor: superconductors (E-J power law), saturation curves, '
    'Jiles-Atherton hysteresis and permanent magnets (magnetic_fields_h_transient_3d).')


def _field_params() -> tuple:
    """B_x, phase_x, B_y, phase_y, B_z, phase_z."""
    params = []
    for axis, amplitude in (('x', 0.0), ('y', 0.0), ('z', 1e-2)):
        params += [Param(f'B_{axis}', 'float', amplitude, label=f'Applied flux density {axis}', unit='T',
                         help='Peak amplitude.', tip=f'Peak strength of the applied field along {axis}.'),
                   Param(f'phase_{axis}', 'float', 0.0, label=f'Phase of the {axis} component', unit='deg',
                         help=H_PHASE_HELP, tip=f'Phase shift of the {axis} component in degrees. Two components 90 '
                                               'degrees apart: the field turns.')]
    return tuple(params)


_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=h3d_apply_insulation, grids=H3D_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=h3d_apply_pmc, grids=H3D_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles and currents run along the face, as on the '
                        'midplane of a wire. Only the part on one side needs to be drawn; totals count both sides.',
                description=_SYMMETRY_DESCRIPTION, apply=h3d_apply_symmetry, validate=_validate_symmetry,
                grids=H3D_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=_field_params(),
                summary='Applies a uniform alternating or rotating magnetic field, held on the outer faces.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=H3D_GRIDS),
    FeatureType('conductor', 'Conductor with net current', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'voltage', 'circuit'),
                              choice_labels=(('current', 'Given current'), ('voltage', 'Given voltage (rings)'),
                                             ('circuit', 'External circuit')),
                              help="'current': the net current phasor below; 'voltage': the voltage phasor around a "
                                   "closed ring below (rings only); 'circuit': an external_circuit feature naming "
                                   'this conductor (X element, current from n+ into it = from the entry side to the '
                                   'exit side, in a ring positive about ring_axis) sets the current; its voltage is '
                                   'the conductor voltage of this feature.',
                              tip='Whether the current is given, follows from a given voltage around a closed ring, or '
                                  'is set by an external circuit.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Peak net current from the entry side to the exit side (the side first in x_lo, '
                                   'x_hi, y_lo, y_hi, z_lo, z_hi is the entry), in a closed ring through its '
                                   'cross-section (positive about ring_axis); 0: no net current.',
                              tip='Peak net current through the conductor; 0 for an isolated conductor or an open '
                                  'ring.'),
                        Param('voltage', 'float', 0.0, label='Voltage around the ring', unit='V',
                              visible_if=(('drive', ('voltage',)),),
                              help='Peak electromotive force around the full closed loop, positive about ring_axis '
                                   '(0: short-circuited, the ring carries what is induced in it).',
                              tip='Peak voltage that drives the current around a closed ring; 0 leaves the ring '
                                  'short-circuited.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              help='Of the current phasor (drive voltage: of the voltage phasor).',
                              visible_if=(('drive', ('current', 'voltage')),),
                              tip='Phase shift of this current or voltage in degrees; 180 reverses it.'),
                        RING_AXIS_PARAM),
                summary='Imposes the net alternating current through selected domains that cross the window or close '
                        'to a ring, and reports their impedance and loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_conductor, result=h_ac_conductor_result,
                validate=_validate_conductor, grids=H3D_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=_RESULT_FIELDS,
                              choice_labels=tuple((name, MAGNETIC_H_AC_3D_FIELD_INFOS[name].label)
                                                  for name in _RESULT_FIELDS),
                              help='Sampled after every solve.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries', summary='Records a magnetic quantity at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=h3d_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=H3D_GRIDS),
    external_circuit_feature(('conductor',), H3D_GRIDS, analyses=('harmonic',)),
    h_periodic_feature_type(three_d=True),
    INFINITE_ELEMENTS_H_3D,
    replace(_FORCE_FEATURE, apply=_apply_force),
)

_FIELD_INFOS = tuple(MAGNETIC_H_AC_3D_FIELD_INFOS.values())

MAGNETIC_FIELDS_H_AC_3D = PhysicsType(
    name=MAGNETIC_H_AC_3D_TYPE_NAME,
    label='Magnetic Fields, H Formulation (AC, 3D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(3,),
    description=_PHYSICS_DESCRIPTION,
    summary='Alternating magnetic fields with eddy currents in 3D by the H formulation, for linear conductors: '
            'impedance and loss of conductors and rings, alone or in an external circuit, rotating applied fields, '
            'magnetisation. A second method beside the 3D Magnetic Fields, AC.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_NO_REMANENCE, **IGNORED_CURIE, 'mu_dc_loss': _NO_COMPLEX_MU},
    material_schema=dict(MAGNETIC_AC_3D_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_h_ac_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 3),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(3, ' Time averages.'),
    solver_roles={'linear': MAGNETIC_AC_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=H3D_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_h_ac_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_h_ac3d import H_AC_3D_SELFTEST_CASES
    return H_AC_3D_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_ac_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_H_AC_3D)
    registry.register_selftests(_selftest_cases)
