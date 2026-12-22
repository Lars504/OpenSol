"""Model-layer definition of the 'magnetic_fields_h_transient_3d' physics type (3D H formulation of time-domain
magnetics on tetrahedra, with model mirror planes, periodic / sector conditions and an infinite-element layer: E-J
power-law superconductors, normal conductors, transport currents through conductors crossing the window or closed
rings, a uniform applied field, linear permanent magnets, saturating and hysteretic iron (settings, texts and checks
shared with definition_h);
settings, materials, features, validation, estimates, scalars) and its selftest loader; registered through
definition.py. The create builds MagneticHTransientFEMPhysics3D (h_formulation3d.py) with the model mirror faces and
the periodic conditions (periodic.py: h_periodic_feature_type(three_d=True)); conductors take drive 'current' or
'circuit' (external_circuit), rings also 'voltage'.
Imports no cupy at module level."""
import math
from dataclasses import replace
from types import SimpleNamespace

from ...core import time_estimate as te
from ...core.circuit import RESPONSE_CACHE_SIZE, response_cache_bytes
from ...core.constants import MU0, TETRAHEDRON_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES,
                                     MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...model.definition_force import force_scalars_help, force_time_items, with_force_scalars
from ...model.definition_helpers import (MAGNETIC_AC_DIRECT_BACK_ENDS, build_refusal_issues,
                                         enabled_feature_entities, face_conflicts,
                                         linear_solver_cudss, material_follows_state, mirror_feature_issues,
                                         numpy_calls, plain_number, selected_material_data, validate_points_inside)
from ...model.geometry import resolve_geometry
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import (ADAPTIVE_TIME_STEP_SETTING, DEFAULT_TIME_TOLERANCE, EXTERNAL_CIRCUIT_FEATURE,
                               MAX_TIME_TOLERANCE, TIME_TOLERANCE_SETTING, circuit_port_count,
                               circuit_probe_feature, circuit_substep_item, external_circuit_feature,
                               validate_circuit_drive)
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .body_force import magnetic_force_feature
from .circuit import kept_factor_krylov_item, kept_factor_newton_work, newton_reuse_tolerance
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, _winding_may_reach
from .definition_ac3d import MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES
from .definition_curie import IGNORED_CURIE
from .definition_h import (H_BH_CURVE_HELP, H_MAGNET_SETTINGS, H_REMANENCE_HELP, H_SATURATION_HELP, add_h_bh_curves,
                           h_hysteresis_issues, h_hysteresis_memory_items, h_hysteresis_method, h_hysteresis_param,
                           h_hysteresis_time_items, h_ignored_ja_initial, h_ja_properties, h_magnet_issues,
                           h_magnet_memory_items, h_magnet_method, h_magnet_missing, h_optional_schema,
                           h_saturable_fraction, h_saturates, h_saturation_issues)
from .definition_magnetostatics import external_field_mirror_issues, mirror_plane_issues, validate_whole_window
from .definition_magnets import IGNORED_MAGNET_LAW_LINEAR_REMANENCE, JA_INITIAL_3D_PARAMS, superconductor_feature
from .definition_waveforms import waveform_from_values, waveform_issues, waveform_params
from .infinite_elements import INFINITE_ELEMENTS_H_3D, has_infinite_elements
from .materials import BH_CURVE_PROPERTY, MAGNETIC_AC_3D_SCHEMA, REMANENCE_3D_ARRAYS, SATURATION_ARRAY
from .periodic import (PERIODIC_FEATURE, apply_periodic_conditions, h_periodic_feature_type, periodic_faces,
                       periodic_mesh_axes)
from .renderer import MAGNETIC_H_3D_FIELD_INFOS
from .superconductor import SUPERCONDUCTOR_FEATURE

MAGNETIC_H3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'   # = MagneticHTransientFEMPhysics3D.type_label
_GRIDS = (TETRAHEDRON_MESH,)
_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')   # = core.constants.FACES_3D
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'symmetry'})
_TIME_SCHEMES = ('backward_euler', 'bdf2')           # = h_formulation3d.H3_TIME_SCHEMES (that module imports cupy)
_AIR_RESISTIVITY = 1.0                               # Ohm m, = h_formulation.DEFAULT_AIR_RESISTIVITY
_CONDITIONING_LIMIT = 1e12   # rho_air dt / (mu0 dx_min^2): curl over mass scale of the tangent above which we warn
_RING_AXES = ('auto', 'x', 'y', 'z')                 # = h_formulation3d.RING_AXES
_REGION_KEYS = ('loss', 'energy', 'cycle_loss', 'magnetization_x', 'magnetization_y', 'magnetization_z')
# = h_formulation3d.H3_PROBE_COMPONENTS (the element fields)
_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'B_z', 'H_abs', 'H_x', 'H_y', 'H_z', 'J_abs', 'J_x', 'J_y', 'J_z', 'E_x',
                     'E_y', 'E_z', 'q_loss', 'J_ratio')
# The 'linear' job: one real symmetric (SPD) factor (circuit.RecycledFactor real=True; a changed Newton tangent is first
# re-solved by CG on it, a cuDSS factor refactorised; a linear model keeps it while c0 / dt holds); Automatic on the
# gpu backend with nvmath-python a double cuDSS factor.
MAGNETIC_H3D_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                      setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                      auto_back_ends={TETRAHEDRON_MESH: 'cudss'})
NEWTON_ITERATIONS_GUESS = 6      # Newton iterations per step with superconductors (uncalibrated)
LINE_SEARCH_EVALUATIONS_GUESS = 4   # law evaluations per line search (uncalibrated)


# ---- settings ----
_SETTINGS = (
    Param('time_step', 'float', 2e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Largest step (dt_limit): every step is time_step (landing on the study times; a Newton failure '
               'retakes it at a quarter and grows back by 2 per step), with adaptive_time_step the local-error '
               'controller may shorten it. Keep 100 or more steps per period of the drive for AC losses.',
          tip='Length of one time step; use at least 100 steps per period of the drive.'),
    Param('time_scheme', 'choice', 'backward_euler', label='Time scheme', choices=_TIME_SCHEMES,
          choice_labels=(('backward_euler', 'Backward Euler (first order)'),
                         ('bdf2', 'Second-order backward differences')),
          help="'backward_euler': first order, strongly damped; 'bdf2': variable-step BDF2 (backward Euler after a "
               'start or restart). numerical_dissipation holds the algorithmic energy of either.',
          tip='How the time steps are taken. Backward Euler is robust; the second-order scheme is more accurate.'),
    Param(ADAPTIVE_TIME_STEP_SETTING, 'bool', False, label='Adaptive time step',
          help='True: the step length follows the local truncation error of the edge circulations h against '
               'time_tolerance (core.time_stepping.StepController, steps up to time_step rounded down to '
               'time_step / 2^k except landings, rejected steps retaken shorter; the first step from rest is '
               'accepted unjudged and restarts), with an external_circuit also '
               'that of the circuit charges / fluxes (FieldCircuit.error_norm). False: time_step throughout. Either '
               'way the steps land on the circuit breakpoints and switching events (backward Euler restarts after '
               'each).',
          tip='Let the step length follow the accuracy of the solution.'),
    Param(TIME_TOLERANCE_SETTING, 'float', DEFAULT_TIME_TOLERANCE, label='Time tolerance', unit='1', min=0.0,
          min_exclusive=True, max=MAX_TIME_TOLERANCE, visible_if=((ADAPTIVE_TIME_STEP_SETTING, (True,)),),
          help='Relative local error per step of the adaptive steps (absolute part: this x the peak |h|). Above '
               '0.1 the run warns: the steps are hardly controlled then.',
          tip='Accuracy of each adaptive step.'),
    Param('air_resistivity', 'float', _AIR_RESISTIVITY, label='Air resistivity', unit='Ohm m', min=0.0,
          min_exclusive=True,
          help='Resistivity of every element that is neither superconducting nor of sigma_dc > 0 (air, iron, '
               'insulators): the H formulation needs a finite rho there (it also stands in for a gauge: the step '
               'operator stays definite). 1 Ohm m (default) keeps its eddy time mu0 L^2 / rho_air far below any step; '
               'much larger values only worsen the tangent conditioning (warning when rho_air dt / (mu0 dx_min^2) > '
               '1e12). Currents in it are not physical: check q_loss there.',
          tip='Resistivity given to the air and other non-conducting regions; keep the default.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Largest edge change of a full Newton step relative to max |h| that ends a step (a linear model solves '
               'each step once). Each iteration takes the exact minimum of the convex step functional along the '
               'Newton direction (line search; with hysteresis_model vector, which has no functional, the point where '
               'the residual along that direction vanishes).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then is retaken at a quarter of its length (the run stops only when '
               'the step falls below 1e-9 time_step).',
          tip='Most Newton iterations per step before the step is retaken shorter.'),
    h_hysteresis_param('x, y and z', 'x, y and z', 'five'),
    *H_MAGNET_SETTINGS,
)

_PERMEABILITY_NAMES = ('mu_dc', 'mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz (shared Param objects)
    *MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES,      # sigma_dc, sigma_dc_xx, _yy, _zz
    *(replace(param, help=H_SATURATION_HELP if param.name == SATURATION_ARRAY else H_BH_CURVE_HELP)
      for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES if param.name in (SATURATION_ARRAY, BH_CURVE_PROPERTY)),
    *(param for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES if param.name == 'use_library_curve'),
    *(replace(param, help=H_REMANENCE_HELP.format(axis=param.name[-1]))
      for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES if param.name in REMANENCE_3D_ARRAYS),
    *h_ja_properties('x, y and z', 'magnetic_fields_transient_3d'),
)


# ---- feature callbacks ----
def _apply_symmetry(ctx, solver, feature_spec, values, selection):
    solver.set_symmetry(ctx.boundary_faces(selection.entities))
    return None


def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_faces(selection.entities))
    return None


def _apply_pmc(ctx, solver, feature_spec, values, selection):
    solver.set_perfect_magnetic_conductor(ctx.boundary_faces(selection.entities))
    return None


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'], values['B_z'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_conductor(ctx, solver, feature_spec, values, selection):
    circuit = values['drive'] == 'circuit'
    return solver.add_conductor(feature_spec.name, ctx.domain_mask(selection.entities),
                                0.0 if circuit else values['current'],
                                'constant' if circuit else waveform_from_values(values, ctx.parameters),
                                drive=values['drive'], voltage=values['voltage'], ring_axis=values['ring_axis'])


def ring_conductors(vctx, physics_spec) -> frozenset:
    """Names of the enabled conductor features that cannot cross the window: no selected object reaches (bounding boxes)
    an outer face at the default or a perfect magnetic conductor face that is no mirror plane, so the build takes them
    as rings (h_formulation3d._bind_ring: closed inside the window, or cut by odd planes / insulation faces). A
    selection that cannot be judged counts as crossing. vctx: spec, registry, parameters, shapes."""
    conductors = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'conductor']
    if not conductors:
        return frozenset()
    kinds = {}   # the last face feature on a face wins
    for feature, entities in enabled_feature_entities(vctx, physics_spec, _FACE_FEATURES):
        kinds.update({face: feature.type for face in _OUTER_FACES if face in entities})
    closed = {*mirror_faces(vctx.spec, physics_spec.name), *periodic_faces(vctx, physics_spec),
              *(face for face, kind in kinds.items() if kind == 'magnetic_insulation')}
    crossed = [face for face in _OUTER_FACES if face not in closed]
    return frozenset(feature.name for feature in conductors
                     if not any(_winding_may_reach(vctx, feature, face) for face in crossed))


def _drawn_rings(context) -> list:
    """The conductor features of a memory / time estimate that are rings with a prescribed current (drive 'current' or
    'circuit': one Schur column each)."""
    if not _enabled(context, 'conductor'):
        return []
    shapes = resolve_geometry(context.spec, context.parameters, errors={})
    rings = ring_conductors(SimpleNamespace(spec=context.spec, registry=context.registry,
                                            parameters=context.parameters, shapes=shapes), context.physics_spec)
    return [feature for feature in _enabled(context, 'conductor')
            if feature.name in rings and feature.params.get('drive', 'current') != 'voltage']


def ring_voltage_issues(vctx, physics_spec, feature_spec, values) -> list:
    """Error of a conductor of drive 'voltage' that is no closed ring (ring_conductors; the build checks its
    topology)."""
    if values.get('drive') != 'voltage' or feature_spec.name in ring_conductors(vctx, physics_spec):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  "drive 'voltage' sets the voltage around a closed ring, but the selected objects reach an outer face "
                  'the conductor would cross: keep the ring inside the window, or drive a crossing conductor by its '
                  'current or by an external circuit with a voltage source')]


def _validate_conductor(vctx, physics_spec, feature_spec, values):
    """drive 'circuit' needs an external_circuit naming the conductor (validate_circuit_drive); drive 'current' /
    'voltage' the waveform checks; drive 'voltage' a closed ring (ring_voltage_issues)."""
    issues = validate_circuit_drive(vctx, physics_spec, feature_spec, values)
    if values.get('drive', 'current') in ('current', 'voltage'):
        issues = issues + waveform_issues(vctx, physics_spec, feature_spec, values)
    return issues + ring_voltage_issues(vctx, physics_spec, feature_spec, values)


_CONDUCTOR_COLUMNS = ('current', 'voltage', 'loss', 'cycle_loss')
_CONDUCTOR_UNITS = ('A', 'V', 'W', 'J')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, current, voltage, loss, cycle_loss] at the latest step (with the mirror images)."""
    scalars = solver.scalars()
    row = tuple(scalars.get(f'{conductor.name}_{key}', 0.0) for key in _CONDUCTOR_COLUMNS)
    return {'kind': 'table', 'columns': ['feature', *_CONDUCTOR_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], 'time': solver.time, **dict(zip(_CONDUCTOR_COLUMNS, row))}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'], name=feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_3D_FIELD_INFOS[probe.field_component].unit)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; the mirror-plane parity (external_field_mirror_issues, potential 'vector_3d': J and E are
    even / odd as the 3D A); the waveform."""
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_3d', 'xyz')
            + waveform_issues(vctx, physics_spec, feature_spec, values))


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """The shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _driven(vctx, physics_spec) -> list:
    """Names of the enabled conductors that may cross the window (not ring_conductors: their current needs no field held
    on the outer faces) and whose current may be nonzero (a nonzero amplitude, or drive 'circuit')."""
    rings = ring_conductors(vctx, physics_spec)
    return [feature.name for feature in physics_spec.features
            if feature.enabled and feature.type == 'conductor' and feature.name not in rings
            and (feature.params.get('drive', 'current') == 'circuit'
                 or plain_number(feature.params.get('current', 0.0), vctx.parameters) != 0.0)]


def h3d_transport_issues(vctx, physics_spec, path) -> list:
    """Transport currents (_driven) of a 3D H type through conductors that cross the window (rings are free of these
    rules): errors beside a face feature on a face that is no mirror plane (magnetic_insulation: the build's overridable
    refusal) and between two mirror planes on one axis."""
    driven = _driven(vctx, physics_spec)
    if not driven:
        return []
    issues, mirrors = [], mirror_faces(vctx.spec, physics_spec.name)
    for feature, entities in enabled_feature_entities(vctx, physics_spec, _FACE_FEATURES - {'symmetry'}):
        faces = [face for face in _OUTER_FACES if face in entities and face not in mirrors]
        if faces:
            path_of = feature_path(physics_spec, feature)
            text = (f"conductor '{driven[0]}' carries a transport current: every outer face that is no mirror "
                    f"plane must hold the applied field and the conductors' fields, but this {feature.type} sets "
                    f"{', '.join(faces)} (remove it)")
            issues.extend(build_refusal_issues(vctx.spec, path_of, text) if feature.type == 'magnetic_insulation'
                          else [Issue('error', path_of, text)])
    for pair in (('x_lo', 'x_hi'), ('y_lo', 'y_hi'), ('z_lo', 'z_hi')):
        if all(face in mirrors for face in pair):
            issues.append(Issue('error', path, f"conductor '{driven[0]}' carries a transport current between the "
                                               f'mirror planes {pair[0]} and {pair[1]}: its images would form an '
                                               'infinite row; keep at most one mirror plane per axis'))
    return issues


_CHOOSE_PARITY = ('Set a magnetic_insulation (odd image), or a symmetry or perfect_magnetic_conductor (even image) '
                  'feature there to choose the image parity explicitly')


def _validate_h3d(vctx, physics_spec, settings_values):
    """Face conflicts; the mirror planes (mirror_plane_issues: own symmetry faces take no other face feature, a warning
    per plane of another physics no face feature sets); at most one external field; the rules of a transport current
    (h3d_transport_issues); scipy; a cusolver_qr node; the host direct size limits; the air-resistivity
    conditioning (warning); the saturation, magnet and hysteresis material rules (definition_h.h_saturation_issues,
    h_magnet_issues, h_hysteresis_issues)."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = face_conflicts(vctx, physics_spec, _FACE_FEATURES, path)
    issues.extend(h_saturation_issues(vctx, physics_spec, MAGNETIC_H3D_TYPE_NAME, _PERMEABILITY_NAMES))
    issues.extend(h_magnet_issues(vctx, physics_spec, MAGNETIC_H3D_TYPE_NAME, REMANENCE_3D_ARRAYS, settings_values))
    issues.extend(h_hysteresis_issues(vctx, physics_spec, MAGNETIC_H3D_TYPE_NAME, REMANENCE_3D_ARRAYS,
                                      settings_values))
    issues.extend(mirror_plane_issues(vctx, physics_spec, _FACE_FEATURES, choose_text=_CHOOSE_PARITY))
    issues.extend(h3d_transport_issues(vctx, physics_spec, path))
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics'))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_H3D_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_H3D_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
        unknowns = _unknowns(mesh)
        if not linear_solver_cudss(vctx.solvers(physics_spec)):
            if unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
                issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the '
                                                   f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct '
                                                   'solver: coarsen the mesh or run on the gpu with cuDSS'))
            elif unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
                issues.append(Issue('warning', path, f'{unknowns:,} unknowns: a Newton iteration whose CG '
                                                     're-solve on the kept factor fails refactorises a host '
                                                     'factor of many GB; consider cuDSS on the gpu backend'))
        rho = (settings_values or {}).get('air_resistivity', _AIR_RESISTIVITY)
        step = (settings_values or {}).get('time_step')
        if isinstance(rho, (int, float)) and isinstance(step, (int, float)) and mesh.dx_min > 0.0:
            ratio = rho * step / (MU0 * mesh.dx_min ** 2)
            if ratio > _CONDITIONING_LIMIT:
                issues.append(Issue('warning', path, f'air_resistivity x time_step / (mu0 dx_min^2) = {ratio:.2g} > '
                                                     f'{_CONDITIONING_LIMIT:g}: the tangent is badly conditioned '
                                                     '(Newton may stall); lower air_resistivity'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticHTransientFEMPhysics3D with the build's 'linear' runtime, the model mirror faces
    (core.mirror.mirror_faces, this physics' signs: +1 n x H = 0 held, -1 natural), the periodic / sector conditions
    (periodic.apply_periodic_conditions: edge ties and copy factor, checked at the build) and one add_bh_curve per
    material region with a bh_curve."""
    from .h_formulation3d import MagneticHTransientFEMPhysics3D   # lazy: the solver imports cupy
    solver = MagneticHTransientFEMPhysics3D(ctx.domain, values['time_step'],
                                            air_resistivity=values['air_resistivity'],
                                            nonlinear_tolerance=values['nonlinear_tolerance'],
                                            nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                            host_solver=ctx.solvers(physics_spec.name)['linear'],
                                            time_scheme=values['time_scheme'],
                                            adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                            time_tolerance=values[TIME_TOLERANCE_SETTING],
                                            magnet_start=values['magnet_start'],
                                            magnet_ramp_time=values['magnet_ramp_time'],
                                            hysteresis_model=values['hysteresis_model'])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # edge ties and copy factor (checked at the build)
    add_h_bh_curves(ctx, solver)
    return solver


def _unknowns(mesh) -> int:
    """Whitney edge dofs of a TetrahedronMeshEstimate (edges; held edges not taken out)."""
    return int(mesh.n_edges)


_ROW_ENTRIES = 16.0      # stored entries per row of the lowest-order Nedelec operator on tetrahedra (= transient_3d)


def _entries(mesh) -> int:
    return int(round(_ROW_ENTRIES * _unknowns(mesh)))


def _enabled(context, feature_type) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type]


def _circuit_ports(context) -> int:
    """Enabled conductors with drive 'circuit' (the external circuit's ports; 0 without an external_circuit)."""
    if not _enabled(context, EXTERNAL_CIRCUIT_FEATURE):
        return 0
    return circuit_port_count(context.physics_spec, ('conductor',))


def _held_edges(mesh) -> int:
    """Edges on the outer window faces (an upper figure of the held edges): 3/2 per outer face, the outer faces 2 x
    faces - 4 x elements; every edge when the estimate carries no face count (gmsh)."""
    faces = int(getattr(mesh, 'n_faces', 0))
    if not faces:
        return _unknowns(mesh)
    return min(int(round(1.5 * max(2 * faces - 4 * int(mesh.n_elements), 0))), _unknowns(mesh))


_N_FIELDS = 17                   # h_formulation3d.H3_FIELD_NAMES
_REAL_FACTOR_SHARE = 12.0 / 20.0   # real SuperLU factor bytes / complex (8 B values + indices against 16 B + indices)
_PATTERN_DATA = 4                # float64 data arrays on the pattern: mass, linear curl, constant, the Newton copy
# float64 values per window element kept: volume, barycentric gradients (12), Whitney curls (18), mean operator (18),
# centroid (3), mu (3), rho (3), mean B (3), J (3), the step's J and E (6), one Newton pass's temporaries (dof gather
# 6, local residual 6, E 3, update J 3)
_ELEMENT_VALUES = 92
_SC_ELEMENT_VALUES = 18 + 36 + 3 * 36 + 12   # per superconducting element: curls, |K| C C^T, the tangent blocks with
                                            # their outer-product temporaries, C J and the law arrays
_CHUNK_VALUES = 6 * 36           # per element of one build chunk: mass blocks, its four pair products, curl blocks
_DOF_VECTORS = 18                # float64 per dof: h, history of h and b (4 kept), masks, residual, update, ...
_ELEMENT_RESULTS = _N_FIELDS + 7   # host float64 per mesh element: the fields, the material reads, the heat loss window
# per transport conductor, float64 per dof (upper figure: held and rim edges <= dofs): its held profile, the line
# profile temporaries of one image (projected ends, angles), the full-length check vector, the rim loops
_CONDUCTOR_DOF_VALUES = 12
# per ring with a prescribed current, float64 per dof: its section row, K^-1 C and their product; bytes per element of
# one section search (ring_sections3d, every element: an upper figure): face sort, owners, element graph, corners,
# rims, relations
_RING_DOF_VALUES = 3
_RING_SEARCH_BYTES = 800
# float64 per saturable element (h_saturation.SaturableMass, 4 points, 6 Whitney functions of 3 components): the
# functions at the points (72), weights (4), mu / J_s / dofs (8); one Newton pass: point H, B, direction, B history,
# the line-search change (5 x 12), |H|, mu, mu_d, W (4 x 4), the tangent's weighted functions and projections (72 + 24),
# blocks (36), forces (6), a line-search trial's terms (12 + 16)
SATURABLE_ELEMENT_VALUES_3D = 326
# float64 per hysteretic element (h_hysteresis.HystereticMass, 4 points): the point arrays above (84), 12 component rows
# (vector: 4 rows of 3 x 3 matrices, alike) x the parameters, accepted and trial states and the arrays of one increment
# (~70), a pass's point fields, tangent functions and blocks (~300); its pattern slots: 36 int64
_HYSTERETIC_ELEMENT_VALUES = 1250
# periodic ties (fem.periodic_constraints, counted from the code): per edge the union-find classes (root, sign, the
# full-length root / sign maps, the class order of propagate) and the reduction's free ids, columns, signs, masters,
# P^T r / P y temporaries: 9 x 8 B + 1 (bool); per tangent entry the P^T K P slot map and its keys (int64 x 2), the
# reduced CSR (an upper figure: as many entries) with its indices (float64 + int64 + int64 for the canonical sort)
_TIE_DOF_BYTES = 73
_TIE_ENTRY_BYTES = 40


def _memory_estimate(settings_values, mesh, context):
    """Host: the real SPD factor (SuperLU 3D curl-curl heuristic, real share; MUMPS / PARDISO scaled; cuDSS:
    cudss_ldlt_estimate_items at 8 B on the 3D fill law), the pattern and its data arrays, the full mass and the reduced
    tangent, the element and dof arrays, one build chunk, the superconductors' tangent arrays (all elements: an upper
    figure), the transport conductors' held profiles (no Schur columns: the held boundary carries their currents), per
    ring with a prescribed current (_drawn_rings) its section and response, the search of the rings' sections, the
    element results, with superconductors or saturable materials the kept-factor CG vectors
    (circuit.kept_factor_krylov_item), the saturable elements' point arrays (definition_h.h_saturable_fraction of the
    elements: SATURABLE_ELEMENT_VALUES_3D) and the hysteretic ones' states (_HYSTERETIC_ELEMENT_VALUES), with
    circuit-driven conductors the external circuit's port columns and responses over the edges and held edges
    (core.circuit.response_cache_bytes, RESPONSE_CACHE_SIZE operators) and the tangent's held rows (CSR, _held_edges x
    the row entries), beside a periodic_condition the tie classes, P and the reduced tangent P^T K P with its slot map
    (_TIE_DOF_BYTES / _TIE_ENTRY_BYTES; the factor counted on all edges: an upper figure); device: the
    float32 element fields (uncalibrated)."""
    from .h_formulation3d import ASSEMBLY_CHUNK   # lazy: the solver imports cupy
    dofs = _unknowns(mesh)
    elements = int(mesh.n_elements)
    entries = _entries(mesh)
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (float64, 3D curl-curl heuristic, '
                                          'uncalibrated)',
                                          int(host_lu_bytes(dofs, dimensions=3) * _REAL_FACTOR_SHARE),
                                          dofs, entries, value_bytes=FLOAT64_BYTES)
    built_items = (('operator pattern (indices, slots) and its float64 data arrays (host)',
                    2 * INT64_BYTES * entries + _PATTERN_DATA * FLOAT64_BYTES * entries
                    + 36 * INT64_BYTES * elements),
                   ('full mass and reduced tangent (float64 CSR, host)', 2 * FLOAT64_CSR_ENTRY_BYTES * entries),
                   ('element geometry, Whitney curls and law arrays (host float64)',
                    _ELEMENT_VALUES * FLOAT64_BYTES * elements + 6 * INT64_BYTES * elements),
                   ('element blocks of one build chunk (host float64)',
                    _CHUNK_VALUES * FLOAT64_BYTES * min(elements, ASSEMBLY_CHUNK)),
                   ('edge vectors and history (host float64)', _DOF_VECTORS * FLOAT64_BYTES * dofs),
                   ('element results and materials (host float64)', _ELEMENT_RESULTS * FLOAT64_BYTES * elements))
    if _enabled(context, SUPERCONDUCTOR_FEATURE):
        built_items += (('superconductor tangent blocks and law arrays (host float64, all elements: an upper figure)',
                         _SC_ELEMENT_VALUES * FLOAT64_BYTES * elements + 36 * INT64_BYTES * elements),)
    conductors = len(_enabled(context, 'conductor'))
    if conductors:
        built_items += (('transport conductor profiles and patch loops (host float64, every edge: an upper figure)',
                         conductors * _CONDUCTOR_DOF_VALUES * FLOAT64_BYTES * dofs),)
    rings = len(_drawn_rings(context))
    if rings:
        built_items += (('ring sections: rim rows and responses (host float64), the section search (every element: an '
                         'upper figure)', rings * _RING_DOF_VALUES * FLOAT64_BYTES * dofs
                         + _RING_SEARCH_BYTES * elements),)
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, tuple(param.name for param in _MATERIAL_PROPERTIES),
                                      value_bytes=FLOAT64_BYTES, dimensions=3)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    if _kept_factor_reuse(settings_values, context):   # the Newton tangents re-solved by CG on the kept factor
        built_items += (kept_factor_krylov_item(dofs),)
    saturable = int(math.ceil(h_saturable_fraction(context, mesh) * elements))
    if saturable:
        built_items += (('saturable elements: Whitney functions, weights and curve terms at the points (host float64)',
                         SATURABLE_ELEMENT_VALUES_3D * FLOAT64_BYTES * saturable + 36 * INT64_BYTES * saturable),)
    built_items += h_hysteresis_memory_items(context, mesh, _HYSTERETIC_ELEMENT_VALUES, 36)
    built_items += h_magnet_memory_items(context, REMANENCE_3D_ARRAYS, dofs, elements)
    ports = _circuit_ports(context)
    if ports:   # core.circuit.FieldCircuit: columns and responses [dh; nu] per port and operator (LRU), the held rows
        held = _held_edges(mesh)
        size = dofs + held
        built_items += (('external-circuit port columns and responses (host float64)',
                         int(response_cache_bytes(size, ports, FLOAT64_BYTES, entries=RESPONSE_CACHE_SIZE))
                         + ports * FLOAT64_BYTES * size),
                        ('tangent held rows K[held, :] (CSR, external circuit, host float64)',
                         int(FLOAT64_CSR_ENTRY_BYTES * _ROW_ENTRIES * held)))
    if _enabled(context, PERIODIC_FEATURE):   # the factor stays on all edges (an upper figure)
        built_items += (('periodic tie map: classes, P and the reduced tangent P^T K P with its slot map (host)',
                         _TIE_DOF_BYTES * dofs + _TIE_ENTRY_BYTES * entries),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# Host work per Newton iteration, counted from the code (bytes read + written by the numpy passes, numpy calls)
_TANGENT_BYTES_PER_SC_ELEMENT = 36 * 8 * 6   # blocks: rho |K| C C^T + the outer product, the group-1 scatter
_RESIDUAL_BYTES_PER_ELEMENT = 600            # J gather (h and the curls), the law, |K| C E and its scatter
_RESIDUAL_BYTES_PER_DOF = 64                 # mass product, sums, masks
_LAW_BYTES_PER_SC_ELEMENT = 200              # one line-search evaluation: trial J, the power law, the dot products
_ACCEPT_BYTES_PER_ELEMENT = 1024             # _accept / _set_fields: energies (+ heat loss window), the 17 fields
_CONDUCTOR_BYTES_PER_DOF = 48                # per conductor and step: its held values and voltage (profile x residual)
_ITERATION_NUMPY_CALLS = 60
_ACCEPT_NUMPY_CALLS = 120
# per saturable element: one curve evaluation with the point field and forces (the functions, H, |H|, the curve
# terms, B, the direction, the forces) and the tangent blocks with their pattern scatter (weighted functions,
# projections, two products, the group add)
_SATURABLE_ITERATION_BYTES = 8 * (72 + 5 * 12 + 6 * 4) + 8 * (2 * 72 + 24 + 2 * 36) + 36 * 8 * 2
_SATURABLE_LAW_BYTES = 8 * (72 + 4 * 12 + 6 * 4)   # one line-search evaluation: the trial field, terms, two sums
_SATURABLE_NUMPY_CALLS = 40
# per hysteretic element and increment of H (3 Newton passes on He, 4 points): 12 component rows of ~70 values, 4 vector
# rows of ~450 (3 x 3 matrices)
_JA_INCREMENT_BYTES = {'component': 8 * 3 * 12 * 70, 'vector': 8 * 3 * 4 * 450}
# an infinite-element layer: per element of its one setup pass the 14 rule points x ~62 float64 (Whitney functions,
# F, F^-1, the two mapped tensor factors, the points) and the scatter of its mapped blocks; per Newton iteration the
# lift's offset J (3 float64 per element), the mapped law rho_air T J / |K| (12 float64 per element, booked on all
# elements: an upper figure) and the lift vectors (the rate x (load - mass) and the energy terms per edge)
_LAYER_BYTES_PER_ELEMENT = 14 * 62 * 8 + 2 * 45 * 8
_LAYER_ITERATION_BYTES_PER_ELEMENT = (3 + 12) * 8
_LIFT_VECTOR_PASSES = 4

# beside a periodic_condition (fem.periodic_constraints.MasterSlaveReduction): per tangent P^T K P (the slot-map
# gather and its bincount over the tangent entries), per solve P^T r (a weighted bincount) and P y (a gather), host
# bytes and numpy calls counted from the code
_TIE_REDUCE_BYTES_PER_ENTRY = 40
_TIE_MAP_BYTES_PER_DOF = 48
_TIE_REDUCE_NUMPY_CALLS = 4
_TIE_MAP_NUMPY_CALLS = 6

# per CG iteration of a kept-factor re-solve (circuit.RecycledFactor): float64 edge vector passes (the update,
# residual, direction, three dots, the norm) and numpy calls besides its CSR product and back-substitution
_CG_VECTOR_PASSES = 12
_CG_NUMPY_CALLS = 10


def _nonlinear(context) -> bool:
    """Superconductors, a saturating or a hysteretic material (Newton per step)."""
    return bool(_enabled(context, SUPERCONDUCTOR_FEATURE)) or any(
        context.material_sets(name) for name in (SATURATION_ARRAY, BH_CURVE_PROPERTY, 'ja_ms'))


def _kept_factor_reuse(settings_values, context) -> bool:
    """Whether the Newton tangents re-solve by CG on the kept factor (superconductors or a saturating material, a
    recyclable host factor: not cuDSS, a nonlinear_tolerance with a circuit.newton_reuse_tolerance)."""
    tolerance = (settings_values or {}).get('nonlinear_tolerance', 1e-6)
    return (_nonlinear(context) and not linear_solver_cudss(context.solvers)
            and isinstance(tolerance, (int, float)) and newton_reuse_tolerance(tolerance) is not None)


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step): with superconductors or saturable or hysteretic materials
    NEWTON_ITERATIONS_GUESS Newton iterations (the saturable elements' point evaluations, tangent blocks and
    line-search terms on definition_h.h_saturable_fraction of the elements; the Jiles-Atherton evaluations of the
    hysteretic ones, definition_h.h_hysteresis_time_items, their forces and blocks not counted), each a tangent
    assembly (with superconductors all elements as superconducting: an upper figure), two residual passes and one solve
    (on a recyclable host factor about one factorisation per step and CG re-solves on the kept factor:
    circuit.kept_factor_newton_work; on cuDSS a factorisation each), a line search of LINE_SEARCH_EVALUATIONS_GUESS
    law evaluations; a linear model one solve per step on a factor kept while c0 / dt holds (factorised once, twice
    with bdf2); the accepted step's energies and fields, and per transport conductor its held values and voltage (no
    extra solve: the held boundary carries the current); per ring with a prescribed current (_drawn_rings) one more
    solve per Newton tangent (a linear model: per kept factor, not counted). With an external circuit per tangent
    also the coupled solve
    (base + one response per circuit-driven conductor: per step, an upper figure for a linear model, whose responses
    are cached per operator) and, nonlinear, the move of the held edges onto the circuit currents, the tangent's held
    rows beside each assembly, and the sub-steps of its breakpoints and adaptive steps
    (circuit_feature.circuit_substep_item). An infinite-element layer: its mapped blocks once (bounded by all
    elements) and its mapped law with the lift terms per iteration. Beside a periodic_condition each tangent's
    reduction P^T K P and each solve's P^T r / P y maps (the factor priced on all edges: an upper figure; a kept-factor
    CG re-solve maps once per solve, its products counted on the full pattern). Adaptive steps, rejections, Newton
    retakes and the circuit's own network solves are not counted (not_estimated). Per enabled force_calculation its
    surface stress per recorded step (model.definition_force.force_time_items)."""
    unknowns = float(_unknowns(mesh))
    elements = float(mesh.n_elements)
    entries = float(_entries(mesh))
    time_step = float(settings_values['time_step'])
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    superconducting = bool(_enabled(context, SUPERCONDUCTOR_FEATURE))
    nonlinear = _nonlinear(context)
    saturable = h_saturable_fraction(context, mesh) * elements
    conductors = float(len(_enabled(context, 'conductor')))
    iterations = float(NEWTON_ITERATIONS_GUESS) if nonlinear else 1.0
    kind = 'guess' if nonlinear else 'exact'
    counter = ('solvers', context.name, 'counters', 'newton_iterations')
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    tangent_elements = elements if superconducting else 0.0
    items = [
        te.TimeItem('tangent assembly', 'iteration', iterations if nonlinear else (2.0 if bdf2 else 1.0),
                    kind, (te.HostStream(_TANGENT_BYTES_PER_SC_ELEMENT * tangent_elements
                                         + 3.0 * csr_entry_bytes * entries), numpy_calls(20)),
                    per_step=nonlinear, counter=counter if nonlinear else ()),
        te.TimeItem('residual and update', 'iteration', iterations, kind,
                    (te.HostStream(2.0 * (_RESIDUAL_BYTES_PER_ELEMENT * elements + _RESIDUAL_BYTES_PER_DOF * unknowns
                                          + csr_entry_bytes * entries)),
                     numpy_calls(_ITERATION_NUMPY_CALLS)), per_step=True, counter=counter if nonlinear else ()),
        te.TimeItem('accepted step: energies and fields', 'step', 1.0, 'exact',
                    (te.HostStream(_ACCEPT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries
                                   + _CONDUCTOR_BYTES_PER_DOF * conductors * unknowns),
                     numpy_calls(_ACCEPT_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                    per_step=True)]
    if superconducting:
        items.append(te.TimeItem('line search (law evaluations)', 'iteration',
                                 iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                                 (te.HostStream(_LAW_BYTES_PER_SC_ELEMENT * elements), numpy_calls(12)),
                                 per_step=True,
                                 counter=('solvers', context.name, 'counters', 'line_search_evaluations')))
    if saturable:
        items.extend((
            te.TimeItem('saturable points: curve, forces and tangent blocks', 'iteration', iterations, 'guess',
                        (te.HostStream(_SATURABLE_ITERATION_BYTES * saturable), numpy_calls(_SATURABLE_NUMPY_CALLS)),
                        per_step=True, counter=counter),
            te.TimeItem('saturable points: line-search curve evaluations', 'iteration',
                        iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                        (te.HostStream(_SATURABLE_LAW_BYTES * saturable), numpy_calls(12)), per_step=True,
                        counter=('solvers', context.name, 'counters', 'line_search_evaluations')),
            te.TimeItem('saturable points: stored energy and flux of the step', 'step', 1.0, 'exact',
                        (te.HostStream(_SATURABLE_LAW_BYTES * saturable), numpy_calls(12)), per_step=True)))
    items.extend(h_hysteresis_time_items(settings_values, context, mesh, iterations, _JA_INCREMENT_BYTES, 4.0, counter))
    if has_infinite_elements(context.physics_spec):   # (its elements stay priced as FEM elements: an upper bound)
        items.append(te.TimeItem('infinite-element layer: mapped mass and curl tensors', 'setup', 1.0, 'exact',
                                 (te.HostStream(_LAYER_BYTES_PER_ELEMENT * elements), numpy_calls(60)),
                                 per_step=False))
        items.append(te.TimeItem('infinite-element layer: mapped law and applied-field lift terms', 'iteration',
                                 iterations, kind,
                                 (te.HostStream(_LAYER_ITERATION_BYTES_PER_ELEMENT * elements
                                                + _LIFT_VECTOR_PASSES * FLOAT64_BYTES * unknowns), numpy_calls(10)),
                                 per_step=True, counter=counter if nonlinear else ()))
    on_cudss = linear_solver_cudss(context.solvers)
    ports = _circuit_ports(context)
    circuit = bool(_enabled(context, EXTERNAL_CIRCUIT_FEATURE))
    # per tangent: the update; with an external circuit also the coupled solve (base + one response per port:
    # FieldCircuit) and, nonlinear, the held edges moved onto the circuit currents; linear: the coupled solve alone
    per_tangent = 1.0 + ((1.0 + ports + (1.0 if ports and nonlinear else 0.0)) if circuit else 0.0)
    if circuit and not nonlinear:   # one coupled solve per step: its base, the port responses
        per_tangent = 1.0 + ports
    if nonlinear:   # K^-1 C of the rings with a prescribed current
        per_tangent += len(_drawn_rings(context))
    solves, factorizations = iterations * per_tangent, iterations if nonlinear else (2.0 if bdf2 else 1.0)
    if _enabled(context, PERIODIC_FEATURE):   # P^T K P beside each tangent assembly, P^T r and P y per solve
        items.extend((
            te.TimeItem('periodic reduction P^T K P', 'iteration', factorizations, kind,
                        (te.HostStream(_TIE_REDUCE_BYTES_PER_ENTRY * entries), numpy_calls(_TIE_REDUCE_NUMPY_CALLS)),
                        per_step=nonlinear, counter=counter if nonlinear else ()),
            te.TimeItem('periodic maps P^T r and P y', 'iteration', solves, kind,
                        (te.HostStream(_TIE_MAP_BYTES_PER_DOF * unknowns), numpy_calls(_TIE_MAP_NUMPY_CALLS)),
                        per_step=True, counter=counter if nonlinear else (), counter_scale=per_tangent)))
    if nonlinear and _kept_factor_reuse(settings_values, context):   # about one factorisation per step, CG re-solves
        work = kept_factor_newton_work(iterations, per_tangent)
        solves, factorizations = work['solves'], work['factorizations']
        items.append(te.TimeItem('CG products and vectors of the kept-factor re-solves', 'iteration', work['products'],
                                 'guess', (te.HostStream(csr_entry_bytes * entries
                                                         + _CG_VECTOR_PASSES * FLOAT64_BYTES * unknowns),
                                           numpy_calls(_CG_NUMPY_CALLS)), per_step=True))
    if ports:   # the tangent's held rows K[held, :] beside every tangent assembly
        items.append(te.TimeItem('tangent held rows (external circuit)', 'iteration',
                                 iterations if nonlinear else (2.0 if bdf2 else 1.0), kind,
                                 (te.HostStream(2.0 * csr_entry_bytes * _ROW_ENTRIES * _held_edges(mesh)),
                                  numpy_calls(10)),
                                 per_step=nonlinear, counter=counter if nonlinear else ()))
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=8, dimensions=3,
                                 solves=solves, solves_kind=kind, per_step=True,
                                 factorizations=factorizations,
                                 factorizations_kind=kind, factorizations_per_step=nonlinear,
                                 **({} if on_cudss else {'backend': 'cpu'}))
    missing = tuple(label for label, present in (
        ('adaptive sub-steps, error rejections and Newton retakes',
         bool((settings_values or {}).get(ADAPTIVE_TIME_STEP_SETTING)) or nonlinear),
        ('external circuit network solve', circuit),
        h_magnet_missing(settings_values, context, REMANENCE_3D_ARRAYS),
        ('operator rebuilds after state-dependent materials (e.g. sigma_dc of heat_T)',
         material_follows_state(context, tuple(param.name for param in _MATERIAL_PROPERTIES)))) if present)
    items += force_time_items(context.physics_spec, mesh)   # force_calculation: the surface stress per step
    estimate = te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear))
    substeps, unpriced = circuit_substep_item(estimate, context.physics_spec, settings_values,
                                              context.count('duration'))
    return te.combine((estimate, te.TimeEstimate((() if substeps is None else (substeps,)), not_estimated=unpriced,
                                                 dt_limit=time_step)))


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """The energy bookkeeping, the window's cycle loss and magnetic moment, then per enabled superconductor / conductor
    <name>_loss, _energy, _cycle_loss, _magnetization_x / _y / _z, per conductor also _current and _voltage."""
    names = ['input_energy', 'magnetic_energy', 'loss_energy', 'hysteresis_energy', 'loss_power',
             'numerical_dissipation', 'energy_balance_error', 'cycle_loss', 'magnetic_moment_x', 'magnetic_moment_y',
             'magnetic_moment_z']
    for feature in physics_spec.features:
        if feature.enabled and feature.type in (SUPERCONDUCTOR_FEATURE, 'conductor'):
            names.extend(f'{feature.name}_{key}' for key in _REGION_KEYS)
            if feature.type == 'conductor':
                names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    scheme = ('second-order backward differences' if (settings_values or {}).get('time_scheme') == 'bdf2'
              else 'backward Euler')
    saturating = [material.name for material, properties, _ in selected_material_data(spec)
                  if h_saturates(properties, parameters)]
    curves = (f' Saturation of {", ".join(saturating)} enters the Newton loop as the co-energy of its B-H curve.'
              if saturating else '')
    curves += h_hysteresis_method(spec, settings_values)
    curves += h_magnet_method(spec, settings_values, parameters, REMANENCE_3D_ARRAYS)
    return (f'Lowest-order edge (Whitney) elements on tetrahedra for the magnetic field, {scheme} in time with a Newton '
            'loop per step on the superconductors, saturating and hysteretic materials; transport currents held by the '
            f'field on the outer faces.{curves}', [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('Natural condition n x E = 0 on the selected outer faces: the flux through them keeps its '
                           'value (B . n = 0 from rest); field lines run along the face. Not beside a conductor with a '
                           'transport current unless the face is a model mirror plane of another physics (an error; '
                           "with solver_defaults.model_check 'warning' the face acts as a perfect conductor that "
                           'carries return current while the other faces keep the free-space field: approximate near '
                           'the faces); on such a plane it makes the current odd (the image carries the mirrored '
                           'current reversed; a conductor reaching the plane raises, unless it is half or a quarter of '
                           'a ring that ends there: conductor feature).')
_PMC_DESCRIPTION = ('n x H = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field on shared edges. Beside an external_field the held faces must close its '
                    'circulation (the applied field normal to the face), else the build raises '
                    "(solver_defaults.model_check 'warning' runs with the net current through the faces, its field and "
                    'loss included). Not beside a conductor '
                    'with a transport current unless the face is a model mirror plane of another physics (validation '
                    'error; there it makes the current even, as symmetry).')
_SYMMETRY_DESCRIPTION = (
    'n x H = 0 held on the selected outer faces, which become model mirror planes where the current is even: field '
    'lines cross the face at right angles, currents run along it (J, E: components along the face even, across it odd; '
    'B normal to it even, along it odd), e.g. the midplane of a wire or between two equal currents. Fields unfold '
    'across the face; totals count the image: energies and losses x 2 per plane, the window moment that of the '
    'unfolded window, a superconductor or conductor reaching the plane x 2 (its magnetisation that of the joined '
    'region). A conductor lying against it joins its image in parallel: its current is that of the joined conductor '
    '(the drawn part carries half), one voltage. An external_field beside the plane must be normal to it. Errors: '
    'another magnetic face feature on the face, non-Cartesian domains, parity sectors (no odd mirror feature), a driven '
    'conductor between two mirror planes on one axis.')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density B0 f(t) = (B_x, B_y, B_z) x the waveform, selection 'all' only, one per physics: "
    'every outer face without a face feature holds n x H = n x B0 f(t) / mu0 (the exact edge circulations). Keep '
    'objects several object sizes from the faces (they hold the undisturbed field). Without it the default faces hold '
    'n x H = 0 (plus the transport conductors\' fields). Beside model mirror planes it must fit each: normal to an even '
    'plane (symmetry), along an odd one (magnetic insulation as the mirror of another physics); validation error, the '
    'build raises too. Beside a periodic_condition it must be its own image (sign x the rotated B0 = B0: any field '
    'with a periodic translation, one along the axis of a periodic sector, one normal to the axis of an antiperiodic '
    'half turn, else 0); the cut faces are not held: a component whose every face along it is a cut (B_z with x and y '
    'periodic) enters by the jump of E across a translation pair (its mean over the cell is B0 f), refused at the '
    'build when conducting regions cross every such pair or more than one body (plate) runs through the cell. A '
    'component that no face carries because all faces along it have a feature is refused. solver_defaults.model_check '
    "'warning' runs these models with a warning that says what is unreliable. Beside "
    'infinite_elements the field is applied at infinity: the layer carries the reduced field (total '
    'minus B0 f / mu0, lifted onto its interface edges) and the Faraday '
    'field of the applied field on the interface faces keeps B . n and E_t continuous; a magnetic_insulation / odd '
    'mirror face then needs B0 along it and the layer centre on its plane, a perfect_magnetic_conductor / symmetry / '
    'even mirror face B0 normal to it (the build raises).')
_CONDUCTOR_DESCRIPTION = (
    'A conductor carrying a prescribed net current I(t) = current x the waveform through the selected domains (in '
    'parallel: one voltage; elements that are neither superconducting nor of sigma_dc > 0 carry almost no current: a '
    'warning, an error when no conducting path joins the ends), which cross the window or close on themselves (Rings, '
    'below). Crossing the window they meet the '
    'outer faces in exactly two patches on two different window sides at the default (a straight or bent wire or tape '
    'entering through one side and leaving through another, off the other sides and the window edges), and the '
    'current flows from the patch on the side first in x_lo, x_hi, y_lo, y_hi, z_lo, z_hi to the other (z_lo -> z_hi: '
    'along +z). The patch interiors are natural (n x E = 0: the current enters normal to the face, an equipotential '
    'end); the outer faces hold, besides any external field, the field of an infinite straight line current through '
    'the two patch centroids and of its mirror images, which circles each patch exactly once: the held boundary '
    'carries the net current (no multiplier). Exact for a straight round wire normal to two opposite sides; other '
    'cross-sections differ near the faces by their multipole fields and a bent conductor by its bend, so keep the '
    'faces away from what you measure. Every outer face that is no model mirror plane must then keep the default '
    '(validation error otherwise). Lying against an even mirror plane (symmetry) it joins its image in parallel: '
    'current is that of the joined conductor (the drawn part carries half per plane); reaching an odd plane raises; a '
    'driven conductor between two mirror planes on one axis is refused. Beside a periodic_condition only current 0 '
    '(validation error: its line field would need the row of periodic copies), and a conductor reaching a periodic cut '
    'raises at the build. Refused at the build: one patch or more than two, both on one side, a '
    'patch on a face set by a face feature; beside infinite_elements (validation error: the layer '
    'closes the window the conductor must cross). current 0: no net current (eddy currents only). Rings: domains that '
    'reach no outer face at the default form a ring (a closed coil turn, a persistent-current loop, a short-circuited '
    'winding); without this feature it already carries the net current the field induces in it, with it that current '
    'or the voltage around the loop is prescribed. The cross-section where the drive acts is found from the elements: '
    'the conducting elements must hang together and close on exactly one loop (build errors: a block, a ring with an '
    'insulating gap, two loops in one feature; each ring its own feature). current = the net current through the '
    'cross-section (exact: the circulation of H around it; 0 = an open turn, its _voltage the induced one), positive '
    'right-handed about ring_axis. Drive voltage: V(t) = voltage x the waveform is the electromotive force around the '
    'loop, V = d(flux) / dt + the resistive drop, the current a result; voltage 0 = short-circuited (a pulse followed '
    'by 0 leaves a persistent current in a superconductor). Drive circuit: the ring is opened at the cross-section '
    'and connected there. The outer faces hold only the external field, not the field of the ring current: keep them '
    'several ring sizes away or use infinite_elements (a ring inside the layer is allowed); face features and, off '
    'the cuts, a periodic_condition may stand beside it. Half a ring that ends with two patches on one '
    'magnetic_insulation face or odd mirror plane (or a quarter between two perpendicular ones) is driven alike; on a '
    'mirror plane _voltage and voltage are those of the full ring, a plain magnetic_insulation face adds no image '
    '(the drawn part alone). An even plane may cut the ring lengthwise all round (current: the joined ring). Drive '
    'circuit: the current is that of the X element naming this feature in the external_circuit (from n+ into the '
    'conductor = from the entry patch to the exit patch, in a ring the positive sense; that of the joined conductor), '
    'solved with the field in each Newton iteration (the field gives the resistance and inductance of the conductor '
    'over the step through the held boundary field of its current); the outer faces then hold the field of the '
    "circuit current (not a ring's), and its voltage below is the device voltage of the circuit. Reports "
    '<feature>_current [A] (of the joined conductor), _voltage [V] (its share of the boundary work per ampere: V I is '
    'the power its drive feeds in, resistive and inductive), _loss [W], _energy [J], _cycle_loss [J] (AC loss of the '
    'last whole drive period), _magnetization_x / _y / _z [A/m], and a table row per step.')
_SC_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains, isotropic on |J|: E = E_c (|J| / J_c)^n J / |J| per '
    'element (H formulation: J = curl H constant per element, the tangent rho I + (n - 1) rho J J^T / |J|^2; no '
    'regularisation needed). Kim model J_c(B) = J_c0 / (1 + |B| / B_0) with B the element-mean B of the step start '
    '(one step lag) when kim_field > 0. Its materials need sigma_dc = 0 (a stabiliser is its own domain; join both in '
    'one conductor feature to share a transport current); not over another superconductor. A transport current comes '
    'from a conductor feature over it, otherwise it carries magnetisation (screening) currents only. Scalars '
    '<feature>_loss [W] (latest step), _energy [J], _cycle_loss [J] (the last whole drive period, 0 before one; x 2 per '
    'mirror plane it reaches), _magnetization_x / _y / _z [A/m] ((1/2) int (r - r_c) x J dV / V about its centroid, of '
    'the region joined with its images); field J_ratio = |J| / J_c. Large n: small steps where the front moves (a '
    'failed Newton step is retaken shorter).')
_PROBE_DESCRIPTION = 'An element value (B, H, J, E, q_loss or J_ratio) at the point after every step.'
_SCALARS_HELP = (
    'Energy bookkeeping (cumulative, J; with model mirror planes x 2 per plane: the images count): input_energy = sum dt '
    'h_held . R_held (the work of the held boundary field, the transport drives V I included) + sum dt V I of the '
    'driven rings + the work of an applied '
    'field entering through periodic cuts or infinite elements + the work that magnetises permanent magnets, -int H . '
    'dB_r dV (magnetised from the start: the energy of their static field); magnetic_energy = int H '
    'dB dV ((1/2) mu H^2 in linear elements and permanent magnets, '
    'H . B - W(H) with W the co-energy in saturating ones; in hysteretic ones the recoverable part of the '
    'Jiles-Atherton energy, a function of the state that returns after a closed loop); loss_energy = '
    'int int E . J dV dt (superconductors, normal conductors and the air resistivity); hysteresis_energy = the '
    'hysteresis loss of the Jiles-Atherton elements (ja_ms), never decreasing up to the integration error of the law, '
    'over a closed loop the area int H . dB (in magnetic_fields_transient_3d the scalar of this name also holds the '
    'stored part: the two agree over closed cycles), not part of loss_energy, loss_power, cycle_loss, q_loss or the '
    'region losses, but of the heat handed to a heat physics; '
    'loss_power [W] at the latest step; numerical_dissipation = the algorithmic loss of the time scheme ((1/2) dH . mu '
    'dH per linear backward-Euler step) and, where mu_dc or the saturation changes during the run, the energy (1/2) '
    'H^2 dmu exchanged with what changes it; energy_balance_error = input_energy - magnetic_energy - loss_energy - '
    'hysteresis_energy - numerical_dissipation (the Newton residual). cycle_loss [J]: the window loss (its '
    'loss_energy) over the last whole common drive period (0 before one); magnetic_moment_x / _y / _z [A m^2]: (1/2) '
    'int (r - c) x J dV over the window about its centre (air currents included, the moment B_r V / mu0 of '
    'permanent magnets not; of the unfolded window, nan with two mirror planes on one axis; beside '
    'infinite_elements of the modelled region only, while the energies and losses include the layer). Per enabled '
    'superconductor and conductor <feature>_loss [W], _energy [J], _cycle_loss [J] (x 2 per mirror plane the region '
    'reaches), _magnetization_x / _y / _z [A/m] (about its centroid, per volume, of the region joined with its images, '
    'of its currents, without the remanence of a magnet); '
    'per conductor <feature>_current [A] (of the joined conductor; a ring\'s through its cross-section) '
    'and _voltage [V] (a ring\'s: around the full loop). Beside a periodic_condition the '
    'window totals count every copy (cells or sectors) and a region reaching a periodic cut x the copies (else one '
    'copy); the moment and the magnetisations are those of the drawn copy.')
_PHYSICS_DESCRIPTION = (
    'Time-domain magnetic fields in 3D by the H formulation: the magnetic field on lowest-order edge elements of '
    'tetrahedra, the current J = curl H constant per element, mu dH/dt + curl(rho(J) J) = 0. E-J power-law '
    'superconductors (isotropic on |J|, with the Kim field dependence), normal conductors (sigma_dc, diagonal), and '
    'air_resistivity in every other element (no gauge needed); a uniform applied field held on the outer faces; '
    'transport currents per conductor feature through conductors that cross the window (held by the field on the '
    'outer faces, giving their voltage) or in closed rings (their net current or the voltage around the loop, the '
    'cross-section found automatically), prescribed or set by an external circuit (SPICE-like netlist '
    'solved with the field). Model mirror planes: symmetry features (current even, n x H = 0 held), the '
    'planes of other physics (their parity: perfect magnetic conductor even, magnetic insulation odd, natural); totals '
    'count the images. Periodic / sector conditions (periodic_condition) tie the edge circulations of two faces (one '
    'cell of a row, one sector of a ring; totals count every copy). An infinite-element layer (infinite_elements) maps '
    'the exterior air to infinity, the applied field then held there. Backward Euler or BDF2, optional adaptive steps; '
    'Newton with an exact line search per step, a '
    'failed step retaken shorter. Outputs: B, H, J, E, the loss density and J / J_c per element; the AC loss per '
    'cycle, instantaneous loss and magnetisation per superconductor and conductor, transport voltages, the window '
    'magnetic moment, the energy balance, force and torque per selected body (force_calculation, per step: e.g. '
    'superconductor levitation). Permeability: linear (diagonal mu_dc) or saturating (saturation_polarization '
    'or a bh_curve: isotropic anhysteretic B(H), Newton on the step co-energy) or hysteretic (Jiles-Atherton, ja_ms '
    'with ja_a, ja_k, ja_c, ja_alpha, driven by H; per component or as vectors: hysteresis_model). Linear permanent '
    'magnets '
    '(remanence_x / _y / _z: B = mu0 mu_dc H + B_r): the run starts in their static field without currents (field '
    'cooled) or magnetises them over a ramp (magnet_start). Not supported: '
    'demagnetisation of the magnets, curved elements; refused: tensor and triangle meshes.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 3D by the H formulation, for superconductors (E-J power law) and '
                    'conductors in an applied field or with transport currents: AC losses, magnetisation and voltages. '
                    'Permanent magnets and iron with saturation or hysteresis may stand beside them.')

RING_AXIS_PARAM = Param(   # public: also magnetic_fields_h_ac_3d
    'ring_axis', 'choice', 'auto', label='Ring axis', choices=_RING_AXES,
    choice_labels=(('auto', 'Automatic'), ('x', 'x axis'), ('y', 'y axis'), ('z', 'z axis')),
    help='Rings only: positive current and voltage turn right-handed about this axis (counterclockwise seen from its '
         "positive end). 'auto': the axis closest to the normal of the loop, refused at the build when the loop is "
         'tilted halfway between two axes. Unused by conductors that cross the window.',
    tip='Direction that counts as positive in a closed ring: counterclockwise when you look against this axis.')
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_apply_pmc, grids=_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles and currents run along the face, as on the '
                        'midplane of a wire. Only the part on one side needs to be drawn; totals count both sides.',
                description=_SYMMETRY_DESCRIPTION, apply=_apply_symmetry, validate=_validate_symmetry, grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along x.'),
                        Param('B_y', 'float', 0.0, label='Applied flux density y', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along y.'),
                        Param('B_z', 'float', 1e-2, label='Applied flux density z', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along z.'),
                        *waveform_params()),
                summary='Applies a uniform magnetic field that changes in time, held on the outer faces.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=_GRIDS),
    superconductor_feature(_GRIDS, description=_SC_DESCRIPTION),
    FeatureType('conductor', 'Transport-current conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'voltage', 'circuit'),
                              choice_labels=(('current', 'Current waveform'), ('voltage', 'Voltage waveform (rings)'),
                                             ('circuit', 'External circuit')),
                              help="'current': the net current below x the waveform; 'voltage': the voltage around a "
                                   "closed ring below x the waveform (rings only); 'circuit': an external_circuit "
                                   'feature naming this conductor (X element, current from n+ into it = from the '
                                   'entry side to the exit side) sets the current; its voltage is the conductor '
                                   'voltage of this feature.',
                              tip='Whether the current is given, follows from a given voltage around a closed ring, or '
                                  'is set by an external circuit.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Net current from the entry side to the exit side (the side first in x_lo, x_hi, '
                                   'y_lo, y_hi, z_lo, z_hi is the entry), in a closed ring through its cross-section '
                                   '(positive about ring_axis), times the waveform (0: no net current; a ring is then '
                                   'an open turn).',
                              tip='Net current through the conductor; 0 for no net current.'),
                        Param('voltage', 'float', 0.0, label='Voltage around the ring', unit='V',
                              visible_if=(('drive', ('voltage',)),),
                              help='Electromotive force around the closed loop times the waveform, positive about '
                                   'ring_axis (0: short-circuited, the ring carries what is induced in it).',
                              tip='Voltage that drives the current around a closed ring; 0 leaves the ring '
                                  'short-circuited.'),
                        RING_AXIS_PARAM,
                        *waveform_params((('drive', ('current', 'voltage')),))),
                summary='Drives a net current through selected domains that cross the window or close to a ring, and '
                        'reports their voltage and AC loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_conductor, result=_conductor_result,
                validate=_validate_conductor, grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_H_3D_FIELD_INFOS[name].label)
                                                  for name in _PROBE_COMPONENTS),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    external_circuit_feature(('conductor',), _GRIDS, analyses=('transient',)),
    circuit_probe_feature(_GRIDS),
    h_periodic_feature_type(three_d=True),
    INFINITE_ELEMENTS_H_3D,
    magnetic_force_feature(3, _GRIDS, transient=True, h_formulation=True),   # per step (body_force)
)

_FIELD_INFOS = tuple(MAGNETIC_H_3D_FIELD_INFOS.values())

MAGNETIC_FIELDS_H_TRANSIENT_3D = PhysicsType(
    name=MAGNETIC_H3D_TYPE_NAME,
    label='Magnetic Fields, H Formulation (Transient, 3D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(3,),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_LINEAR_REMANENCE, **IGNORED_CURIE,
                                 **h_ignored_ja_initial(JA_INITIAL_3D_PARAMS, 'magnetic_fields_transient_3d')},
    material_schema=dict(MAGNETIC_AC_3D_SCHEMA),
    optional_material_schema=h_optional_schema(REMANENCE_3D_ARRAYS),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.02}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_h3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 3),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(3, ' At the latest step (instantaneous).'),
    solver_roles={'linear': MAGNETIC_H3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_h_transient_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_body_force import BODY_FORCE_H3D_SELFTEST_CASES
    from .selftests_h_formulation3d import H3D_SELFTEST_CASES
    return H3D_SELFTEST_CASES + BODY_FORCE_H3D_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_transient_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_H_TRANSIENT_3D)
    registry.register_selftests(_selftest_cases)
