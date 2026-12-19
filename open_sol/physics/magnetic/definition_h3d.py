"""Model-layer definition of the 'magnetic_fields_h_transient_3d' physics type (3D H formulation of time-domain
magnetics on tetrahedra: E-J power-law superconductors and normal conductors in a uniform applied field; settings,
materials, features, validation, estimates, scalars) and its selftest loader; registered through definition.py. The
create builds MagneticHTransientFEMPhysics3D (h_formulation3d.py). Not here: transport currents (the 3D net-current
constraint needs the thick cuts of the air's first cohomology: no conductor feature type) and model mirror planes
(validation error, the create raises). Imports no cupy at module level."""
from ...core import time_estimate as te
from ...core.constants import MU0, TETRAHEDRON_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES,
                                     MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...model.definition_helpers import (MAGNETIC_AC_DIRECT_BACK_ENDS, face_conflicts, linear_solver_cudss,
                                         numpy_calls, validate_points_inside)
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import ADAPTIVE_TIME_STEP_SETTING, DEFAULT_TIME_TOLERANCE, TIME_TOLERANCE_SETTING
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
from .definition_ac3d import MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES
from .definition_magnetostatics import validate_whole_window
from .definition_magnets import superconductor_feature
from .definition_waveforms import waveform_from_values, waveform_issues, waveform_params
from .materials import MAGNETIC_AC_3D_SCHEMA
from .renderer import MAGNETIC_H_3D_FIELD_INFOS
from .superconductor import SUPERCONDUCTOR_FEATURE

MAGNETIC_H3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'   # = MagneticHTransientFEMPhysics3D.type_label
_GRIDS = (TETRAHEDRON_MESH,)
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor'})
_TIME_SCHEMES = ('backward_euler', 'bdf2')           # = h_formulation3d.H3_TIME_SCHEMES (that module imports cupy)
_AIR_RESISTIVITY = 1.0                               # Ohm m, = h_formulation.DEFAULT_AIR_RESISTIVITY
_CONDITIONING_LIMIT = 1e12   # rho_air dt / (mu0 dx_min^2): curl over mass scale of the tangent above which we warn
_REGION_KEYS = ('loss', 'energy', 'cycle_loss', 'magnetization_x', 'magnetization_y', 'magnetization_z')
# = h_formulation3d.H3_PROBE_COMPONENTS (the element fields)
_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'B_z', 'H_abs', 'H_x', 'H_y', 'H_z', 'J_abs', 'J_x', 'J_y', 'J_z', 'E_x',
                     'E_y', 'E_z', 'q_loss', 'J_ratio')
# The 'linear' job: one real symmetric (SPD) factor per Newton tangent (circuit.RecycledFactor real=True; a linear
# model keeps it while c0 / dt holds); Automatic on the gpu backend with nvmath-python a double cuDSS factor.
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
               'time_tolerance (core.time_stepping.StepController, steps up to time_step, rejected steps retaken '
               'shorter; the first step from rest is accepted unjudged and restarts). False: time_step throughout.',
          tip='Let the step length follow the accuracy of the solution.'),
    Param(TIME_TOLERANCE_SETTING, 'float', DEFAULT_TIME_TOLERANCE, label='Time tolerance', unit='1', min=0.0,
          min_exclusive=True, max=0.1, visible_if=((ADAPTIVE_TIME_STEP_SETTING, (True,)),),
          help='Relative local error per step of the adaptive steps (absolute part: this x the peak |h|).',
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
               'Newton direction (line search).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then is retaken at a quarter of its length (the run stops only when '
               'the step falls below 1e-9 time_step).',
          tip='Most Newton iterations per step before the step is retaken shorter.'),
)

_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz (shared Param objects)
    *MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES,      # sigma_dc, sigma_dc_xx, _yy, _zz
)


# ---- feature callbacks ----
def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_faces(selection.entities))
    return None


def _apply_pmc(ctx, solver, feature_spec, values, selection):
    solver.set_perfect_magnetic_conductor(ctx.boundary_faces(selection.entities))
    return None


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'], values['B_z'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'], name=feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_3D_FIELD_INFOS[probe.field_component].unit)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; the waveform."""
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + waveform_issues(vctx, physics_spec, feature_spec, values))


def _validate_h3d(vctx, physics_spec, settings_values):
    """Face conflicts; model mirror planes (error: not supported); at most one external field; scipy; a cusolver_qr
    node; the host direct size limits; the air-resistivity conditioning (warning)."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = face_conflicts(vctx, physics_spec, _FACE_FEATURES, path)
    mirrors = mirror_faces(vctx.spec, physics_spec.name)
    if mirrors:
        issues.append(Issue('error', path, f"the model has mirror planes ({', '.join(sorted(mirrors))}): "
                                           f'{MAGNETIC_H3D_TYPE_NAME} does not support them; draw the whole geometry'))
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
                issues.append(Issue('warning', path, f'{unknowns:,} unknowns: every Newton iteration refactorises a '
                                                     'host factor of many GB; consider cuDSS on the gpu backend'))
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
    """MagneticHTransientFEMPhysics3D with the build's 'linear' runtime; raises beside model mirror planes."""
    faces = mirror_faces(ctx.spec, physics_spec.name)
    if faces:
        raise ValueError(f"{MAGNETIC_H3D_TYPE_NAME} '{physics_spec.name}': model mirror planes "
                         f"({', '.join(sorted(faces))}) are not supported")
    from .h_formulation3d import MagneticHTransientFEMPhysics3D   # lazy: the solver imports cupy
    return MagneticHTransientFEMPhysics3D(ctx.domain, values['time_step'], air_resistivity=values['air_resistivity'],
                                          nonlinear_tolerance=values['nonlinear_tolerance'],
                                          nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                          host_solver=ctx.solvers(physics_spec.name)['linear'],
                                          time_scheme=values['time_scheme'],
                                          adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                          time_tolerance=values[TIME_TOLERANCE_SETTING])


def _unknowns(mesh) -> int:
    """Whitney edge dofs of a TetrahedronMeshEstimate (edges; held edges not taken out)."""
    return int(mesh.n_edges)


_ROW_ENTRIES = 16.0      # stored entries per row of the lowest-order Nedelec operator on tetrahedra (= transient_3d)


def _entries(mesh) -> int:
    return int(round(_ROW_ENTRIES * _unknowns(mesh)))


def _enabled(context, feature_type) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type]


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
_DOF_VECTORS = 14                # float64 per dof: h, history (4 kept), held / free / used masks, residual, update, ...
_ELEMENT_RESULTS = _N_FIELDS + 6   # host float64 per mesh element: the fields and the material reads


def _memory_estimate(settings_values, mesh, context):
    """Host: the real SPD factor (SuperLU 3D curl-curl heuristic, real share; MUMPS / PARDISO scaled; cuDSS:
    cudss_ldlt_estimate_items at 8 B on the 3D fill law), the pattern and its data arrays, the full mass and the reduced
    tangent, the element and dof arrays, one build chunk, the superconductors' tangent arrays (all elements: an upper
    figure), the element results; device: the float32 element fields (uncalibrated)."""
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
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, tuple(param.name for param in _MATERIAL_PROPERTIES),
                                      value_bytes=FLOAT64_BYTES, dimensions=3)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# Host work per Newton iteration, counted from the code (bytes read + written by the numpy passes, numpy calls)
_TANGENT_BYTES_PER_SC_ELEMENT = 36 * 8 * 6   # blocks: rho |K| C C^T + the outer product, the group-1 scatter
_RESIDUAL_BYTES_PER_ELEMENT = 600            # J gather (h and the curls), the law, |K| C E and its scatter
_RESIDUAL_BYTES_PER_DOF = 64                 # mass product, sums, masks
_LAW_BYTES_PER_SC_ELEMENT = 200              # one line-search evaluation: trial J, the power law, the dot products
_ACCEPT_BYTES_PER_ELEMENT = 1000             # _accept / _set_fields: energies, mean H and B, the 17 fields
_ITERATION_NUMPY_CALLS = 60
_ACCEPT_NUMPY_CALLS = 120


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step): with superconductors NEWTON_ITERATIONS_GUESS Newton iterations, each a
    tangent assembly (all elements as superconducting: an upper figure), two residual passes, one factorisation and
    one solve, a line search of LINE_SEARCH_EVALUATIONS_GUESS law evaluations; a linear model one solve per step on a
    factor kept while c0 / dt holds (factorised once, twice with bdf2); the accepted step's energies and fields.
    Adaptive steps, rejections and Newton retakes are not counted (not_estimated)."""
    unknowns = float(_unknowns(mesh))
    elements = float(mesh.n_elements)
    entries = float(_entries(mesh))
    time_step = float(settings_values['time_step'])
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    nonlinear = bool(_enabled(context, SUPERCONDUCTOR_FEATURE))
    iterations = float(NEWTON_ITERATIONS_GUESS) if nonlinear else 1.0
    kind = 'guess' if nonlinear else 'exact'
    counter = ('solvers', context.name, 'counters', 'newton_iterations')
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    tangent_elements = elements if nonlinear else 0.0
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
                    (te.HostStream(_ACCEPT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries),
                     numpy_calls(_ACCEPT_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                    per_step=True)]
    if nonlinear:
        items.append(te.TimeItem('line search (law evaluations)', 'iteration',
                                 iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                                 (te.HostStream(_LAW_BYTES_PER_SC_ELEMENT * elements), numpy_calls(12)),
                                 per_step=True,
                                 counter=('solvers', context.name, 'counters', 'line_search_evaluations')))
    on_cudss = linear_solver_cudss(context.solvers)
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=8, dimensions=3,
                                 solves=iterations, solves_kind=kind, per_step=True,
                                 factorizations=iterations if nonlinear else (2.0 if bdf2 else 1.0),
                                 factorizations_kind=kind, factorizations_per_step=nonlinear,
                                 **({} if on_cudss else {'backend': 'cpu'}))
    missing = tuple(label for label, present in (
        ('adaptive sub-steps, error rejections and Newton retakes',
         bool((settings_values or {}).get(ADAPTIVE_TIME_STEP_SETTING)) or nonlinear),) if present)
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear))


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """The energy bookkeeping, the window's cycle loss and magnetic moment, then per enabled superconductor <name>_loss,
    _energy, _cycle_loss, _magnetization_x / _y / _z."""
    names = ['input_energy', 'magnetic_energy', 'loss_energy', 'loss_power', 'numerical_dissipation',
             'energy_balance_error', 'cycle_loss', 'magnetic_moment_x', 'magnetic_moment_y', 'magnetic_moment_z']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == SUPERCONDUCTOR_FEATURE:
            names.extend(f'{feature.name}_{key}' for key in _REGION_KEYS)
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    scheme = ('second-order backward differences' if (settings_values or {}).get('time_scheme') == 'bdf2'
              else 'backward Euler')
    return (f'Lowest-order edge (Whitney) elements on tetrahedra for the magnetic field, {scheme} in time with a Newton '
            'loop per step on the superconductors.', [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('Natural condition n x E = 0 on the selected outer faces: the flux through them keeps its '
                           'value (B . n = 0 from rest); field lines run along the face.')
_PMC_DESCRIPTION = ('n x H = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field on shared edges. Beside an external_field the held faces must close its '
                    'circulation (the applied field normal to the face), else the build raises.')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density B0 f(t) = (B_x, B_y, B_z) x the waveform, selection 'all' only, one per physics: "
    'every outer face without a face feature holds n x H = n x B0 f(t) / mu0 (the exact edge circulations). Keep '
    'objects several object sizes from the faces (they hold the undisturbed field). Without it the default faces hold '
    'n x H = 0.')
_SC_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains, isotropic on |J|: E = E_c (|J| / J_c)^n J / |J| per '
    'element (H formulation: J = curl H constant per element, the tangent rho I + (n - 1) rho J J^T / |J|^2; no '
    'regularisation needed). Kim model J_c(B) = J_c0 / (1 + |B| / B_0) with B the element-mean B of the step start '
    '(one step lag) when kim_field > 0. Its materials need sigma_dc = 0 (a stabiliser is its own domain); not over '
    'another superconductor. Magnetisation (screening) currents only: no transport current in 3D yet. Scalars '
    '<feature>_loss [W] (latest step), _energy [J], _cycle_loss [J] (the last whole drive period, 0 before one), '
    '_magnetization_x / _y / _z [A/m] ((1/2) int (r - r_c) x J dV / V about its centroid); field J_ratio = |J| / J_c. '
    'Large n: small steps where the front moves (a failed Newton step is retaken shorter).')
_PROBE_DESCRIPTION = 'An element value (B, H, J, E, q_loss or J_ratio) at the point after every step.'
_SCALARS_HELP = (
    'Energy bookkeeping (cumulative, J): input_energy = sum dt h_held . R_held (the work of the held boundary field); '
    'magnetic_energy = (1/2) int mu H^2 dV; loss_energy = int int E . J dV dt (superconductors, normal conductors and '
    'the air resistivity); loss_power [W] at the latest step; numerical_dissipation = the algorithmic loss of the time '
    'scheme ((1/2) dH . mu dH per backward-Euler step); energy_balance_error = input_energy - magnetic_energy - '
    'loss_energy - numerical_dissipation (the Newton residual). cycle_loss [J]: the window loss over the last whole '
    'drive period (0 before one); magnetic_moment_x / _y / _z [A m^2]: (1/2) int (r - c) x J dV over the window about '
    'its centre (air currents included). Per enabled superconductor <feature>_loss [W], _energy [J], _cycle_loss [J], '
    '_magnetization_x / _y / _z [A/m] (about its centroid, per volume).')
_PHYSICS_DESCRIPTION = (
    'Time-domain magnetic fields in 3D by the H formulation: the magnetic field on lowest-order edge elements of '
    'tetrahedra, the current J = curl H constant per element, mu dH/dt + curl(rho(J) J) = 0. E-J power-law '
    'superconductors (isotropic on |J|, with the Kim field dependence), normal conductors (sigma_dc, diagonal), and '
    'air_resistivity in every other element (no gauge needed); a uniform applied field held on the outer faces. '
    'Backward Euler or BDF2, optional adaptive steps; Newton with an exact line search per step, a failed step '
    'retaken shorter. Outputs: B, H, J, E, the loss density and J / J_c per element; the AC loss per cycle, '
    'instantaneous loss and magnetisation per superconductor, the window magnetic moment, the energy balance. Not '
    'supported: transport currents (net currents through conductors), model mirror planes (validation error), '
    'nonlinear permeability, curved elements; refused: tensor and triangle meshes.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 3D by the H formulation, for superconductors (E-J power law) and '
                    'conductors in an applied field: AC losses and magnetisation.')

_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_apply_pmc, grids=_GRIDS),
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
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_H_3D_FIELD_INFOS[name].label)
                                                  for name in _PROBE_COMPONENTS),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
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
    material_schema=dict(MAGNETIC_AC_3D_SCHEMA),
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
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    solver_roles={'linear': MAGNETIC_H3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The magnetic_fields_h_transient_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_h_formulation3d import H3D_SELFTEST_CASES
    return H3D_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_transient_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_H_TRANSIENT_3D)
    registry.register_selftests(_selftest_cases)
