"""Model-layer definition of the 'magnetic_fields_h_ac' physics type (time-harmonic 2D H formulation on triangles,
planar or axisymmetric (r, z), linear conductors: settings, features, validation, estimates, scalars) and its selftest
loader; registered through definition.py, together with the 3D type of definition_h_ac3d. The create builds
MagneticHACFEMPhysics (h_harmonic.py). Rules and constants of the discretisation are definition_h's. Imports no cupy at
module level."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.circuit import response_cache_bytes
from ...core.constants import AXISYMMETRIC, MU0, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, MAGNETIC_AC_LINEAR_ROLE, axisymmetric_issues,
                                         build_refusal_issues, coupling_target, face_conflicts, geometry_param,
                                         is_axisymmetric, linear_solver_cudss, material_follows_state,
                                         mirror_feature_issues, numpy_calls, reports_model_checks,
                                         selected_material_data, superlu_sized, validate_points_inside)
from ...model.definition_periodic import closed_axes
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE, external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .body_force import magnetic_force_feature
from .definition_ac import FREQUENCY_PARAM, MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_curie import IGNORED_CURIE
from .definition_h import (H_CHOOSE_PARITY, H_CONDITIONING_LIMIT, H_CSR_COPIES, H_DOF_VECTORS, H_ELEMENT_VALUES,
                           H_FACE_FEATURES, H_GRIDS, H_LAYER_BYTES_PER_ELEMENT, PLANAR_ONLY, enabled_features,
                           h_apply_insulation, h_apply_pmc, h_apply_probe, h_apply_symmetry, h_circuit_ports,
                           h_magnetised, h_operator_entries, h_saturates, h_transport_issues, h_unknowns)
from .definition_magnetostatics import (MAGNETOSTATICS_MATERIAL_PROPERTIES, USE_LIBRARY_CURVE,
                                         external_field_mirror_issues, mirror_plane_issues, validate_whole_window)
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE, library_curve_note
from .definition_transient import sets_ja
from .infinite_elements import INFINITE_ELEMENTS_H_2D, has_infinite_elements
from .materials import BH_CURVE_PROPERTY, MAGNETIC_AC_SCHEMA, REMANENCE_ARRAYS, SATURATION_ARRAY
from .periodic import apply_periodic_conditions, h_periodic_feature_type, periodic_mesh_axes
from .renderer import MAGNETIC_H_AC_FIELD_INFOS

MAGNETIC_H_AC_TYPE_NAME = 'magnetic_fields_h_ac'   # = h_harmonic.MagneticHACFEMPhysics.type_label
_AIR_RESISTIVITY = 1.0               # Ohm m, = h_formulation.DEFAULT_AIR_RESISTIVITY
_AIR_SKIN_RATIO = 10.0               # air skin depth / window size below which a warning names the air's eddy currents
_VECTOR_FIELDS = tuple(f'{name}_{part}' for name in ('B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z') for part in ('re', 'im'))
_RESULT_FIELDS = ('B_abs', *_VECTOR_FIELDS, 'J_abs', 'q_loss', 'w_mag')   # = h_harmonic.H_AC_FIELD_NAMES

# ---- settings, materials ----
H_AC_SETTINGS = (
    geometry_param(
        'the in-plane H on edge elements, currents J_z along z; losses, energies and voltages for the thickness',
        'H = (H_r, H_z) on edge elements with every integral weighted by r (ring volumes 2 pi r dA), currents J_phi '
        'circle the axis (fields J_z / E_z report J_phi / E_phi, B_x / H_x the r parts), conductor currents are ring '
        'currents through the (r, z) section, totals are whole rings (thickness unused); the external field is axial '
        'only',
        'currents flow out of the drawing and results are for the thickness.',
        'Currents circle the axis; results are for the whole ring.',
        axis_text='natural: H_z there is solved for, the r weight removes any condition on H_r; a face feature on x_lo '
                  'is a validation error'),
    replace(FREQUENCY_PARAM,
            help='omega = 2 pi f of every phasor exp(+j omega t). One frequency per build: sweep it with a parameter '
                 '(each value re-solves; a reused sweep build (reuse_build) follows a parameters-only value: GMRES on '
                 'the kept factor, else a new factor). Skin depth delta = sqrt(2 / (omega mu0 mu_dc sigma_dc)): copper '
                 '9.3 mm at 50 Hz, 0.66 mm at 10 kHz; J is constant per element, so resolve delta with >= 4 elements '
                 'near conductor surfaces. Quasi-static: no displacement current (sizes << c / f).'),
    Param('thickness', 'float', 1.0, label='Thickness', unit='m', min=0.0, min_exclusive=True, visible_if=PLANAR_ONLY,
          help='Out-of-plane length of the planar model: losses, energies, voltages, resistances and inductances are '
               'for this length (1 m: per metre). Unused axisymmetric (whole rings).',
          tip='Depth of the device out of the drawing plane.'),
    Param('air_resistivity', 'float', _AIR_RESISTIVITY, label='Air resistivity', unit='Ohm m', min=0.0,
          min_exclusive=True,
          help='Resistivity of every element without sigma_dc (air, iron without conductivity, insulators): the H '
               'formulation needs a finite rho there. Its skin depth sqrt(2 rho_air / (omega mu0)) must stay far above '
               f'the window (warning below {_AIR_SKIN_RATIO:g} x its size: 1 Ohm m gives 71 m at 50 Hz, 1.6 m at 100 '
               'kHz), rho_air / (omega mu0 smallest element area) below about 1e12 (warning: conditioning; the solve '
               'corrects itself on its residual and raises when that fails). Scalar air_loss_power: what is lost '
               'there.',
          tip='Resistivity given to the air and other non-conducting regions. Keep the default, except at high '
              'frequencies: raise it when a warning says so.'),
)
_NO_COMPLEX_MU = ('the H formulation takes a real permeability mu_dc, so the hysteresis or relaxation loss this value '
                  'stands for is missing; the complex permeability runs in magnetic_fields_ac')
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (shared Param objects)
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
    USE_LIBRARY_CURVE,
)
_OPERATOR_PROPERTIES = tuple(param.name for param in _MATERIAL_PROPERTIES if param.name != USE_LIBRARY_CURVE.name)


def nonlinear_materials(spec, parameters, type_name=MAGNETIC_H_AC_TYPE_NAME, remanence_names=REMANENCE_ARRAYS,
                        time_domain_type='magnetic_fields_h_transient') -> list:
    """[(material name, message)] of the selected materials without a linear phasor: a saturation curve, Jiles-Atherton
    hysteresis, a remanence (validation and create of both time-harmonic H types)."""
    found = []
    for material, properties, _ in selected_material_data(spec):
        reasons = []
        if h_saturates(properties, parameters):
            reasons.append(f'a saturation curve ({SATURATION_ARRAY} or {BH_CURVE_PROPERTY})'
                           f'{library_curve_note(material, properties)}')
        if sets_ja(properties):
            reasons.append('Jiles-Atherton hysteresis (ja_ms)')
        if h_magnetised(properties, parameters, remanence_names):
            reasons.append('a remanence (a static field)')
        if reasons:
            found.append((material.name, f"material '{material.name}' has {', '.join(reasons)}: "
                                         f'{type_name} solves one linear phasor; use '
                                         f'{time_domain_type}, or give the material mu_dc only'))
    return found


# ---- feature callbacks ----
def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'], values['phase_x'],
                                     values['phase_y'])


def _apply_conductor(ctx, solver, feature_spec, values, selection):
    current, phase = (0.0, 0.0) if values['drive'] == 'circuit' else (values['current'], values['phase'])
    return solver.add_conductor(feature_spec.name, ctx.domain_mask(selection.entities), current, phase,
                                drive=values['drive'])


_CONDUCTOR_KEYS = ('current_re', 'current_im', 'voltage_re', 'voltage_im', 'resistance', 'inductance', 'loss')
_CONDUCTOR_UNITS = ('A', 'A', 'V', 'V', 'Ohm', 'H', 'W')
_MOMENT_KEYS = ('magnetization_x_re', 'magnetization_x_im', 'magnetization_y_re', 'magnetization_y_im')


def h_ac_conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, _CONDUCTOR_KEYS...] of the latest solve (for the thickness)."""
    scalars = solver.scalars()
    row = [scalars.get(f'{conductor.name}_{key}', math.nan) for key in _CONDUCTOR_KEYS]
    return {'kind': 'table', 'columns': ['feature', *_CONDUCTOR_KEYS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], **dict(zip(_CONDUCTOR_KEYS, row))}


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_AC_FIELD_INFOS[probe.field_component].unit)


_FORCE_FEATURE = magnetic_force_feature(2, H_GRIDS, ac=True, h_formulation=True)


def _apply_force(ctx, solver, feature_spec, values, selection):
    """The shared force total, its surface checked against the infinite-element layer."""
    return solver.check_stress_surface(_FORCE_FEATURE.apply(ctx, solver, feature_spec, values, selection))


# ---- validation ----
def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    return mirror_feature_issues(vctx, physics_spec, feature_spec, H_AC_SETTINGS, axis_rule=False)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; axisymmetric B_x = 0; each component must fit the mirror planes (a phase of its own changes
    nothing: the parity rules hold per component)."""
    issues = validate_whole_window(vctx, physics_spec, feature_spec, values)
    if is_axisymmetric(vctx.values(H_AC_SETTINGS, physics_spec.settings)) and values.get('B_x', 0.0) != 0.0:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'an axisymmetric external field is axial only: set B_x (= B_r) to 0 and the axial field in '
                            'B_y'))
    issues.extend(external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_2d'))
    return issues


def h_ac_air_issues(mesh, settings_values, path) -> list:
    """Warnings on air_resistivity (both time-harmonic H types): the operator's conditioning, and eddy currents in the
    air."""
    rho, frequency = (settings_values or {}).get('air_resistivity'), (settings_values or {}).get('frequency')
    if not (isinstance(rho, (int, float)) and isinstance(frequency, (int, float)) and rho > 0.0 and frequency > 0.0):
        return []
    issues, reactance = [], 2.0 * math.pi * frequency * MU0   # Ohm / m
    if mesh.dx_min > 0.0:
        ratio = rho / (reactance * math.sqrt(3.0) / 4.0 * mesh.dx_min ** 2)
        if ratio > H_CONDITIONING_LIMIT:
            issues.append(Issue('warning', path, f'air_resistivity / (omega mu0 smallest element area) = {ratio:.2g} > '
                                                 f'{H_CONDITIONING_LIMIT:g}: the operator is badly conditioned (the '
                                                 'solve may fail); lower air_resistivity or coarsen the smallest '
                                                 'elements'))
    size = max(abs(float(high) - float(low)) for low, high in zip(mesh.extent[0::2], mesh.extent[1::2]))
    depth = math.sqrt(2.0 * rho / reactance)
    if depth < _AIR_SKIN_RATIO * size:
        needed = 0.5 * reactance * (_AIR_SKIN_RATIO * size) ** 2
        issues.append(Issue('warning', path, f'at {frequency:g} Hz the air (air_resistivity {rho:g} Ohm m) has a skin '
                                             f'depth of {depth:.3g} m, less than {_AIR_SKIN_RATIO:g} x the window: '
                                             'eddy currents in the air shield the field and add loss; raise '
                                             f'air_resistivity to about {needed:.2g} Ohm m'))
    return issues


def _validate_h_ac(vctx, physics_spec, settings_values):
    """The magnetic_fields_h_transient rules that hold without time steps (face conflicts, mirror planes, the axis, one
    external field, transport currents: definition_h), the materials without a linear phasor (nonlinear_materials,
    once per model; overridden the build reports them), scipy, a cusolver_qr node, the host direct size limits, the
    air-resistivity warnings (h_ac_air_issues)."""
    path = ('physics', physics_spec.name)
    axisymmetric = is_axisymmetric(settings_values)
    issues = face_conflicts(vctx, physics_spec, H_FACE_FEATURES, path)
    if reports_model_checks(vctx, physics_spec, MAGNETIC_H_AC_TYPE_NAME):
        for name, text in nonlinear_materials(vctx.spec, vctx.parameters):
            issues.extend(build_refusal_issues(vctx.spec, ('material', name), text))
    issues.extend(mirror_plane_issues(vctx, physics_spec, H_FACE_FEATURES, axisymmetric, choose_text=H_CHOOSE_PARITY))
    if axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, MAGNETIC_H_AC_TYPE_NAME, axis_severity='error',
                                          axis_consequence='its edges stay natural (the r weight removes the boundary '
                                                           'term); remove x_lo from the selection'))
    externals = [feature.name for feature in physics_spec.features
                 if feature.enabled and feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics (its two components take phases of their own)'))
    issues.extend(h_transport_issues(vctx, physics_spec, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_H_AC_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    solvers = vctx.solvers(physics_spec) or {}
    resolved = solvers.get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_H_AC_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH:
        unknowns = h_unknowns(mesh, physics_spec)
        if superlu_sized(vctx, physics_spec, unknowns):
            if unknowns > SPLU_LIMIT_UNKNOWNS:
                issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of '
                                                   'the host direct solver: coarsen the mesh or run on the gpu with '
                                                   f'cuDSS, or take {host_library_remedy()}'))
            elif unknowns > SPLU_WARN_UNKNOWNS:
                issues.append(Issue('warning', path, f'{unknowns:,} unknowns: a complex host factor of many GB'))
        issues.extend(h_ac_air_issues(mesh, settings_values, path))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticHACFEMPhysics with the build's 'linear' runtime, the model mirror faces and the periodic / sector
    conditions (after them); materials without a linear phasor are refused here by name (core.model_check)."""
    from ...core.model_check import model_check_of
    from .h_harmonic import MagneticHACFEMPhysics   # lazy: the solver imports cupy
    from .h_harmonic_common import NO_PHASOR
    for name, text in nonlinear_materials(ctx.spec, ctx.parameters):
        model_check_of(ctx.domain).refuse(text, NO_PHASOR, key=(MAGNETIC_H_AC_TYPE_NAME, 'nonlinear material', name))
    solver = MagneticHACFEMPhysics(ctx.domain, values['frequency'], thickness=values['thickness'],
                                   air_resistivity=values['air_resistivity'], axisymmetric=is_axisymmetric(values),
                                   host_solver=ctx.solvers(physics_spec.name)['linear'])
    solver.materials_checked = True
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # edge ties and copy factor (checked at the build)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


# complex blocks of the operator and their temporaries (2 x 9, as 36 float64) beside definition_h.H_ELEMENT_VALUES; the
# results: _RESULT_FIELDS and the material reads
_COMPLEX_BLOCK_VALUES = 36
_ELEMENT_RESULTS = len(_RESULT_FIELDS) + 4
CORRECTION_SOLVES_GUESS = 3   # solves per frequency on the residual (h_harmonic_common: at least two; uncalibrated)


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex symmetric factor (counted on the mesh; cuDSS:
    cudss_ldlt_estimate_items), the CSR copies, element and edge arrays, the conductor columns with their complex
    responses, the element results, the external circuit's port responses (one operator); device: the float32
    fields."""
    dofs, elements, entries = h_unknowns(mesh, context.physics_spec), int(mesh.n_elements), h_operator_entries(mesh)
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM counted fill)',
                                          mesh_factor_entries(mesh, 1, dofs, element='nedelec',
                                                              periodic=closed_axes(context.physics_spec, 2)), dofs,
                                                              entries)
    conductors = len(enabled_features(context, 'conductor'))
    built_items = (('host matrices (CSR copies, complex128)', H_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element geometry, Whitney and operator blocks (host)',
                    ((H_ELEMENT_VALUES + _COMPLEX_BLOCK_VALUES) * FLOAT64_BYTES + 3 * INT64_BYTES) * elements),
                   ('edge vectors (host complex128)', H_DOF_VECTORS * COMPLEX128_BYTES * dofs),
                   ('conductor constraints and responses K^-1 C (host)',
                    conductors * (FLOAT64_BYTES + COMPLEX128_BYTES) * dofs),
                   ('element results and materials (host float64)', _ELEMENT_RESULTS * FLOAT64_BYTES * elements))
    ports = h_circuit_ports(context)
    if ports:   # core.circuit.FieldCircuit (operator_changed without a key: one operator)
        built_items += (('external-circuit port responses (host complex128)',
                         int(response_cache_bytes(dofs, ports, COMPLEX128_BYTES))),)
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTIES)
    fields = ((f'element fields ({len(_RESULT_FIELDS)} x float32)',
               len(_RESULT_FIELDS) * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# host bytes read + written by the numpy passes, counted from the code
_OPERATOR_BYTES_PER_ELEMENT = 9 * (4 * 8 + 5 * 16)   # blocks: j omega M + rho curl, the mask, the blocks_csr summation
_RESIDUAL_BYTES_PER_ELEMENT = 320                    # J gather and its scatter (complex)
_RESIDUAL_BYTES_PER_DOF = 160
_FIELD_BYTES_PER_ELEMENT = 1500                      # means, energies, _RESULT_FIELDS columns and their float32 casts


def _time_estimate(settings_values, mesh, context):
    """Per solve event (once off couplings; with a coupling or a state-dependent material per outer iteration or step):
    CORRECTION_SOLVES_GUESS solves with their residuals and the field update, one response per conductor and operator;
    one complex factorisation (cuDSS: one per operator). An external circuit adds the correction of the closed field
    per solve event and CORRECTION_SOLVES_GUESS solves per circuit-driven conductor and operator."""
    unknowns, elements = float(h_unknowns(mesh, context.physics_spec)), float(mesh.n_elements)
    entries, conductors = float(h_operator_entries(mesh)), float(len(enabled_features(context, 'conductor')))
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
    counter = ('solvers', context.name, 'counters', 'solves')
    items = [
        te.TimeItem('operator assembly', 'build', operators, kind if rebuilds else 'exact',
                    (te.HostStream(_OPERATOR_BYTES_PER_ELEMENT * elements + 3.0 * COMPLEX128_CSR_ENTRY_BYTES * entries),
                     numpy_calls(20)), per_step=operators_per_step),
        te.TimeItem('residuals and corrections', 'solve', events * (event_solves + 1.0) + port_solves, 'guess',
                    (te.HostStream(_RESIDUAL_BYTES_PER_ELEMENT * elements + _RESIDUAL_BYTES_PER_DOF * unknowns
                                   + COMPLEX128_CSR_ENTRY_BYTES * entries), numpy_calls(30)), per_step=per_step),
        te.TimeItem('field update', 'solve', events, kind,
                    (te.HostStream(_FIELD_BYTES_PER_ELEMENT * elements),
                     te.Transfer(len(_RESULT_FIELDS) * FLOAT32_BYTES * elements), numpy_calls(80)), per_step=per_step,
                    counter=counter)]
    if has_infinite_elements(context.physics_spec):   # (bounded by all elements)
        items.append(te.TimeItem('infinite-element layer: mapped mass and curl weights', 'setup', 1.0, 'exact',
                                 (te.HostStream(H_LAYER_BYTES_PER_ELEMENT * elements), numpy_calls(40))))
    refactorised = rebuilds and on_cudss
    responses = conductors * (1.0 if operators_per_step or not per_step else 0.0)
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=16, dimensions=2,
                                 solves=events * event_solves + responses * operators + port_solves,
                                 solves_kind='guess',
                                 per_step=per_step, factorizations=operators if refactorised else 1.0,
                                 factorizations_kind=kind if refactorised else 'exact',
                                 factorizations_per_step=refactorised and per_step, factor_scale=FEM_FILL_FACTOR,
                                 solve_scale=FEM_FILL_FACTOR, **({} if on_cudss else {'backend': 'cpu'}))
    missing = ('recycled-factor GMRES iterations after an operator change',) if rebuilds and not on_cudss else ()
    missing += ('external circuit network solve',) if circuit else ()
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing), linear))


def _scalar_outputs(settings_values, physics_spec):
    names = ['loss_power', 'air_loss_power', 'input_power', 'reactive_power', 'magnetic_energy', 'power_balance_error']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'conductor':
            names.extend(f'{feature.name}_{key}' for key in (*_CONDUCTOR_KEYS, *_MOMENT_KEYS))
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    ring = ' weighted by the distance from the axis' if is_axisymmetric(settings_values) else ''
    return (f'Lowest-order edge (Whitney) elements on triangles for the complex in-plane magnetic field{ring}, solved '
            'directly once per frequency (repeated on its residual), with one multiplier per conductor for its net '
            'current.', [])


# ---- texts ----
H_AC_CONVENTION = ('Phasors exp(+j omega t) of peak amplitude, as magnetic_fields_ac: X(t) = Re(X e^(j omega t)), an '
                   'inductive impedance has a positive imaginary part. ')
_INSULATION_DESCRIPTION = ('Natural condition E_z = 0 (axisymmetric E_phi) on the selected outer faces: no flux '
                           'crosses them (B . n = 0). Not beside a conductor with a current unless the face is a model '
                           'mirror plane of another physics (an error; with solver_defaults.model_check \'warning\' '
                           'the face acts as a perfect conductor that carries return current); on such a plane it '
                           'makes the current odd (the image carries the opposite current).')
_PMC_DESCRIPTION = ('H_t = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field there. Not beside a conductor with a current unless the face is a model '
                    'mirror plane of another physics; beside an external_field the held faces must close its '
                    'circulation (else an error).')
_SYMMETRY_DESCRIPTION = (
    'H_t = 0 held on the selected outer faces, which become model mirror planes where the current is even: field lines '
    'cross the face at right angles. Fields unfold across the face (J, E even; B normal to it even, B along it odd); '
    'totals count the image. A conductor reaching the plane joins its image in parallel: current and impedance are '
    'those of the joined conductor (the drawn part carries half). An external_field beside the plane must be normal to '
    'it. Errors: another magnetic face feature on the face, non-Cartesian domains, a driven conductor between two '
    'mirror planes on one axis; axisymmetric: x_lo (the axis) and x_hi.')
_EXTERNAL_FIELD_DESCRIPTION = (
    'Uniform applied flux density with a peak amplitude and a phase per component: B_x cos(omega t + phase_x), B_y '
    "cos(omega t + phase_y); phases 90 degrees apart give an elliptical field (equal amplitudes: a rotating one). "
    "Selection 'all' only, one per physics: every outer face without a face feature holds H_t = B / mu0 (keep objects "
    'several object sizes away). Axisymmetric: axial only (B_x = B_r = 0). Beside model mirror planes each component '
    'must fit: normal to an even plane (symmetry), along an odd one. Beside a periodic_condition each component must '
    'be its own image; one along the cut that no other face carries (B_y with x periodic) enters by the jump of E '
    'across the cut, its mean over the cell being the given value; refused at the build when a conducting region '
    'crosses that cut or more than one conducting body has no conductor feature of its own (current 0). Beside '
    'infinite_elements the field is applied at infinity (the layer carries the reduced field). The rules and '
    'overridable refusals are those of magnetic_fields_h_transient.')
_CONDUCTOR_DESCRIPTION = (
    'A conductor with a net current of peak amplitude `current` at `phase` along +z (axisymmetric +phi), or with that '
    'of an external_circuit (drive circuit), through the selected domains (in parallel: one voltage; sigma_dc > 0, an '
    'error when none has it), held by a Lagrange multiplier on the circulation of H around them; '
    'current 0: an isolated conductor whose eddy currents sum to zero. A conducting region without '
    'this feature is short-circuited to the others at infinity (its net current '
    'is free). The outer faces hold the line field of the current at its centroid and of its mirror images (exact for '
    'a round conductor, else keep the faces well away), so every outer face that is no mirror plane keeps the default. '
    'Refused: touching the window edge or another conductor, an odd mirror plane, two mirror planes on one axis or a '
    'periodic_condition beside a current that is not 0; planar beside infinite_elements the current phasors must sum '
    'to zero unless an odd mirror plane gives the return. Drive circuit: the current phasor is that of the X element '
    'naming this feature in the external_circuit (from n+ into the conductor = along +z; that of the joined '
    'conductor), solved with the field without iteration (the port impedance matrix of the field at this frequency); '
    'it counts as a transport current above. Result table and scalars: <feature>_current, _voltage (_re / _im, peak), '
    '_resistance = Re(V / I), _inductance = Im(V / I) / omega (not a number for current 0; drive circuit: the '
    'impedance the circuit sees), _loss (time average), _magnetization_x / _y (_re / _im). V is the '
    'terminal voltage along the depth against the window edge as '
    'the return path (its inductance depends on the window size); with several driven conductors V / I holds the '
    'mutual terms.')
_PROBE_DESCRIPTION = 'An element value at the point after every solve: a phasor part, an amplitude or a time average.'
_SCALARS_HELP = (
    'Time averages for the thickness (axisymmetric whole rings; mirror images and periodic copies counted): loss_power '
    '= int rho |J|^2 / 2 dV [W], of it air_loss_power in elements without sigma_dc (an artefact of air_resistivity); '
    'magnetic_energy = int mu |H|^2 / 4 dV [J]; input_power and reactive_power: real and imaginary part of the complex '
    'power (1/2) V I* of the conductors and of the applied field [W, var] (= loss_power and 2 omega magnetic_energy); '
    'power_balance_error: what is missing of that, relative. Per enabled conductor <feature>_current_re / _im [A], '
    '_voltage_re / _im [V] (peak phasors of the joined conductor), _resistance [Ohm], _inductance [H], _loss [W] (x 2 '
    'per mirror plane it reaches), _magnetization_x / _y (_re / _im) [A/m]: planar the area mean of (y - y_c) J and '
    '-(x - x_c) J about its centroid, axisymmetric the axial moment over the ring volume (divided by the applied H: '
    'the complex AC susceptibility).')
_PHYSICS_DESCRIPTION = (
    'Time-harmonic magnetic fields in 2D, planar or axisymmetric (r, z), by the H formulation: the in-plane magnetic '
    'field phasor on lowest-order edge elements of triangles, the out-of-plane current J = curl H constant per '
    'element, j omega mu H + curl(rho J) = 0, solved once per frequency. ' + H_AC_CONVENTION +
    'Linear conductors (sigma_dc), a real linear permeability (diagonal mu_dc), air_resistivity in every other '
    'element. Net currents per conductor feature, prescribed or from an external circuit (linear SPICE-like netlist, '
    'AC phasors, solved with the field), with their voltage and impedance, a uniform applied field with a '
    'phase per component (elliptical, rotating), model mirror planes, periodic / sector conditions, infinite elements: '
    'the rules of magnetic_fields_h_transient. Beside magnetic_fields_ac (the better default: higher order, coils, '
    'complex permeability, mapped surfaces) it adds the applied field along periodic cuts and its phases, '
    'the complex magnetisation, and a second formulation that approaches the solution from the other side: the '
    'difference of the two shows the mesh error. Refused, having no linear phasor: superconductors (E-J power law), '
    'saturation curves, Jiles-Atherton hysteresis and permanent magnets (magnetic_fields_h_transient).')

H_PHASE_HELP = 'Phase of this component: B cos(omega t + phase).'
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=h_apply_insulation, grids=H_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=h_apply_pmc, grids=H_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles, as on the midplane of a wire or of two '
                        'equal currents. Only the part on one side needs to be drawn; totals count both sides.',
                description=_SYMMETRY_DESCRIPTION, apply=h_apply_symmetry, validate=_validate_symmetry, grids=H_GRIDS),
    h_periodic_feature_type(),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T', help='Peak amplitude.',
                              tip='Peak strength of the applied field along x.'),
                        Param('phase_x', 'float', 0.0, label='Phase of the x component', unit='deg', help=H_PHASE_HELP,
                              tip='Phase shift of the x component in degrees. 90 degrees from the y component: the '
                                  'field turns.'),
                        Param('B_y', 'float', 1e-2, label='Applied flux density y', unit='T', help='Peak amplitude.',
                              tip='Peak strength of the applied field along y.'),
                        Param('phase_y', 'float', 0.0, label='Phase of the y component', unit='deg', help=H_PHASE_HELP,
                              tip='Phase shift of the y component in degrees.')),
                summary='Applies a uniform alternating or rotating magnetic field, held on the outer faces.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=H_GRIDS),
    FeatureType('conductor', 'Conductor with net current', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Given current'), ('circuit', 'External circuit')),
                              help="'current': the net current phasor below; 'circuit': an external_circuit feature "
                                   'naming this conductor (X element, current from n+ into it = along +z) sets the '
                                   'current; its voltage is the conductor voltage of this feature.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Peak net current along +z (0: no net current).',
                              tip='Peak net current through the conductor; 0 for an isolated conductor.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Of the current phasor.',
                              visible_if=(('drive', ('current',)),),
                              tip='Phase shift of this current in degrees; 180 reverses it.')),
                summary='Imposes the net alternating current through the selected domains and reports their impedance '
                        'and loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_conductor, result=h_ac_conductor_result,
                validate=validate_circuit_drive, grids=H_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=_RESULT_FIELDS,
                              choice_labels=tuple((name, MAGNETIC_H_AC_FIELD_INFOS[name].label)
                                                  for name in _RESULT_FIELDS),
                              help='Sampled after every solve.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries', summary='Records a magnetic quantity at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=h_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=H_GRIDS),
    external_circuit_feature(('conductor',), H_GRIDS, analyses=('harmonic',)),
    INFINITE_ELEMENTS_H_2D,
    replace(_FORCE_FEATURE, apply=_apply_force),
)

_FIELD_INFOS = tuple(MAGNETIC_H_AC_FIELD_INFOS.values())

MAGNETIC_FIELDS_H_AC = PhysicsType(
    name=MAGNETIC_H_AC_TYPE_NAME,
    label='Magnetic Fields, H Formulation (AC)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(2,),
    spaces_2d=('planar', AXISYMMETRIC),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary='Alternating magnetic fields with eddy currents in 2D by the H formulation, for linear conductors: '
            'impedance and loss of conductors, rotating applied fields, magnetisation. A second method beside '
            'Magnetic Fields, AC.',
    settings=H_AC_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_NO_REMANENCE, **IGNORED_CURIE, 'mu_dc_loss': _NO_COMPLEX_MU},
    material_schema=dict(MAGNETIC_AC_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_h_ac,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 2),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(2, ' Time averages.'),
    solver_roles={'linear': MAGNETIC_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=H_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_h_ac SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_h_ac import H_AC_SELFTEST_CASES
    return H_AC_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_ac type, then its selftest loader; then the 3D type (definition_h_ac3d)."""
    from .definition_h_ac3d import register as register_h_ac_3d   # lazy: it imports this module's rules
    registry.register_physics(MAGNETIC_FIELDS_H_AC)
    registry.register_selftests(_selftest_cases)
    register_h_ac_3d(registry)
