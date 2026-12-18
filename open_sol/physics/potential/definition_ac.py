"""Model-layer definition of the 'electric_currents_ac' physics type (frequency-domain electric currents: the complex
admittivity sigma_dc + j omega eps0 eps_dc, the potential on triangles (planar / axisymmetric) or tetrahedra; grounds,
voltage / current / floating / circuit terminals, probes, the admittance_matrix feature (definition_matrices),
validation, estimates, scalars) and its selftest loader; registered by
definition.register (this module imports definition's sigma_dc / eps_dc Params, so the two stay field by field
equal). The create builds PotentialACFEMPhysics (solver_ac_fem.py). Imports no cupy at module level."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_DIRECT_BACK_ENDS, coupling_target, element_order, face_conflicts,
                                         geometry_param, is_axisymmetric, linear_solver_cudss, material_follows_state,
                                         validate_points_inside)
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_infinite import has_infinite_elements
from ...model.definition_periodic import apply_periodic_conditions, enabled_periodic, periodic_mesh_axes
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType
from ...solvers.direct_estimates import (SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS, SPLU_LIMIT_UNKNOWNS,
                                         SPLU_WARN_UNKNOWNS)
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import external_circuit_feature, frequency_analyses, validate_circuit_drive
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition import MATERIAL_PROPERTIES as _DC_MATERIAL_PROPERTIES
from .forces import AC_FORCE_FEATURE
from .definition_contact_layers import (SCALARS_HELP as FILM_SCALARS_HELP, apply_contact_layers,
                                        contact_layer_build_time, contact_layer_feature, contact_layer_scalar_names)
from .definition_matrices import admittance_matrix_feature, admittance_memory_items, matrix_column_count
from .open_boundaries import antiperiodic_cut, infinite_elements_feature, open_boundary_solve_text, periodic_feature
from .fields_ac import (CURRENTS_AC_3D_FIELD_INFOS, CURRENTS_AC_FIELD_INFOS, CURRENTS_AC_SCHEMA, PROBE_COMPONENTS,
                        TERMINAL_DRIVES, TERMINAL_RESULT_KEYS, TERMINAL_RESULT_UNITS, element_field_names)

CURRENTS_AC_TYPE_NAME = 'electric_currents_ac'   # = selftests_ac.CURRENTS_AC_TYPE_NAME (not imported)
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_BOUNDARY_FEATURES = frozenset({'ground', 'terminal'})
# The 'linear' job: one complex symmetric factor per operator (magnetic.circuit.RecycledFactor: LDL^T); Automatic on
# the gpu backend with nvmath-python a double cuDSS factor, else host SuperLU (or a host direct back end).
CURRENTS_AC_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                     setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                     auto_back_ends={TRIANGLE_MESH: 'cudss', TETRAHEDRON_MESH: 'cudss'})
_OPERATOR_PROPERTY_NAMES = ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz', 'eps_dc', 'eps_dc_xx',
                            'eps_dc_yy', 'eps_dc_zz')


# ---- settings ----
_FREQUENCY_PARAM = Param(
    'frequency', 'float', 1e3, label='Frequency', unit='Hz', min=0.0, follows_parameters=True,
    help='omega = 2 pi f of the admittivity sigma_dc + j omega eps0 eps_dc. One frequency per build: sweep it with a '
         'parameter (a reused sweep build follows a parameters-only value and keeps the factor plan). Quasi-static: '
         'no induction (curl E = 0), sizes << c / f; the conduction / displacement crossover is f = sigma / (2 pi '
         'eps0 eps). 0 Hz: stationary DC conduction (sigma_dc only; every window element needs sigma_dc > 0, a run '
         "error otherwise); the values are DC values, not peak phasors (q_joule = sigma E^2, power = V I), and an "
         "external circuit uses its sources' DC values (inductors short, capacitors open).",
    tip='Frequency of the alternating voltages and currents.\n\nAt low frequency conductors carry the current; at high '
        'frequency the permittivity (displacement current) takes over in poor conductors.')
_THICKNESS_PARAM = Param(
    'thickness', 'float', 1.0, label='Out-of-plane thickness', unit='m', min=0.0, min_exclusive=True,
    visible_if=(('geometry', ('planar',)),),
    help='2D planar runs: terminal currents, impedances, joule_loss and electric_energy are those of a slab this thick '
         '(the per-metre values x thickness). Ignored when axisymmetric (whole rings) and in 3D.',
    tip='Depth of the drawn cross-section along z; terminal currents and impedances are those of this thickness.')
_GEOMETRY_PARAM = geometry_param(
    'currents in the (x, y) plane of a slab `thickness` deep (terminal currents in A)',
    'currents in (r, z) planes of a body of revolution; terminal currents, joule_loss and electric_energy are whole '
    'rings',
    'currents flow in the drawing plane; results are those of the out-of-plane thickness.',
    'Currents flow in the (r, z) plane; results are those of the whole ring.')
_SETTINGS = (_GEOMETRY_PARAM, _FREQUENCY_PARAM, _THICKNESS_PARAM, DISCRETIZATION_PARAM)


# ---- material vocabulary: the electric_currents / electrostatics Params per axis (diagonal tensors only) ----
def _dc_params(kind):
    wanted = {'currents': ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'),
              'electrostatics': ('eps_dc', 'eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')}[kind]
    return tuple(param for param in _DC_MATERIAL_PROPERTIES[kind] if param.name in wanted)


_MATERIAL_PROPERTIES = (*_dc_params('currents'), *_dc_params('electrostatics'))


# ---- feature callbacks ----
def _boundary_entities(ctx, selection):
    """Mesh edges (triangles) or faces (tetrahedra) of a boundary selection (outer faces, object outlines)."""
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return ctx.boundary_faces(selection.entities)
    return ctx.boundary_edges(selection.entities)


def _apply_ground(ctx, solver, feature_spec, values, selection):
    return solver.add_ground(feature_spec.name, _boundary_entities(ctx, selection))


def _ground_result(session, solver, ground, feature_spec, options):
    current = ground.current
    return {'kind': 'table', 'columns': ['feature', 'current_re', 'current_im'], 'units': ['', 'A', 'A'],
            'rows': [[ground.name, current.real, current.imag]], 'current_re': current.real,
            'current_im': current.imag}


def _apply_terminal(ctx, solver, feature_spec, values, selection):
    """A terminal of the drive; the amplitude of a voltage / current drive follows a reused sweep build (phase fixed at
    the build)."""
    drive = values['drive']
    terminal = solver.add_terminal(feature_spec.name, _boundary_entities(ctx, selection), drive, values['voltage'],
                                   values['current'], values['phase'])
    if drive in ('voltage', 'current'):   # floating / circuit terminals have no amplitude of their own
        ctx.follow_parameters(feature_spec.params, values, (drive,),
                              lambda value: solver.set_terminal_value(terminal, value, values['phase']), solver,
                              f"feature '{feature_spec.name}'")
    return terminal


def _terminal_result(session, solver, terminal, feature_spec, options):
    """One table row [feature, TERMINAL_RESULT_KEYS...] of the latest solve (whole device)."""
    result = solver.terminal_results(terminal)
    return {'kind': 'table', 'columns': ['feature', *TERMINAL_RESULT_KEYS], 'units': ['', *TERMINAL_RESULT_UNITS],
            'rows': [[terminal.name, *(result[key] for key in TERMINAL_RESULT_KEYS)]], **result}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    name = selection.objects[0]
    point = ctx.point_position(name) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.point(name)
    return solver.add_probe_at(point, values['component'])


_PROBE_UNITS = {'V_abs': 'V', 'V_phase': 'deg', 'E_abs': 'V/m', 'J_abs': 'A/m^2'}


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=_PROBE_UNITS[probe.field_component])


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values) -> int:
    """Lagrange dofs of a Triangle- / TetrahedronMeshEstimate (nodes, + edges for P2; held dofs not taken out)."""
    return int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0)


def _has_reference(vctx, physics_spec) -> bool:
    """An enabled ground, voltage-driven terminal, infinite_elements (ground at infinity) or antiperiodic
    periodic_condition (no constant mode): the potential's reference."""
    if has_infinite_elements(physics_spec) or antiperiodic_cut(vctx, physics_spec):
        return True
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == 'ground' or (feature.type == 'terminal' and params.get('drive', 'voltage') == 'voltage'):
            return True
    return False


def _validate_ac(vctx, physics_spec, settings_values):
    """Mirror planes (error), axisymmetric on tetrahedra (error), a reference (ground, voltage terminal, infinite
    elements or an antiperiodic cut; error without), boundary conflicts, scipy, a cusolver_qr node (error), the host direct size limits."""
    path = ('physics', physics_spec.name)
    issues = []
    if mirror_faces(vctx.spec, physics_spec.name):
        issues.append(Issue('error', path, f'{CURRENTS_AC_TYPE_NAME} does not unfold over model mirror planes (a '
                                           'symmetry face of another physics): draw the whole model'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model; use 'planar' in 3D"))
    if not _has_reference(vctx, physics_spec):
        issues.append(Issue('error', path, 'no ground, voltage-driven terminal, infinite elements or antiperiodic '
                                           'condition: the potential has no reference; add a ground feature'))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{CURRENTS_AC_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {CURRENTS_AC_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    if mesh is not None and mesh.kind in _GRIDS and not linear_solver_cudss(vctx.solvers(physics_spec)):
        unknowns = _unknowns(mesh, settings_values)
        three_d = mesh.kind == TETRAHEDRON_MESH
        limit, warn = ((SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS) if three_d
                       else (SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS))
        if unknowns > limit:
            issues.append(Issue('error', path, f'{unknowns:,} complex unknowns exceed the {limit:,} limit of the host '
                                               'direct solver: coarsen the mesh, use linear elements or run on the '
                                               'gpu with cuDSS'))
        elif unknowns > warn:
            issues.append(Issue('warning', path, f'{unknowns:,} complex unknowns: the host direct factor needs many '
                                                 'GB; consider cuDSS on the gpu backend'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """PotentialACFEMPhysics with the build's 'linear' runtime, its periodic conditions and contact layers (before the
    grounds / terminals: the films split the dofs); model mirror planes are refused."""
    if mirror_faces(ctx.spec, physics_spec.name):
        raise ValueError(f"{CURRENTS_AC_TYPE_NAME} '{physics_spec.name}' does not unfold over model mirror planes")
    from .solver_ac_fem import PotentialACFEMPhysics   # lazy: the solver imports cupy
    solver = PotentialACFEMPhysics(ctx.domain, values['frequency'], discretization=values[DISCRETIZATION_SETTING],
                                   axisymmetric=is_axisymmetric(values), thickness=values['thickness'],
                                   host_solver=ctx.solvers(physics_spec.name)['linear'])
    apply_periodic_conditions(ctx, physics_spec, solver)
    apply_contact_layers(ctx, physics_spec, solver, 'ac')
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


_CSR_COPIES = 6        # complex host CSR copies: operator, P, P^T, the product's intermediate, the solved matrix, slack
_POINT_VALUES = 8      # complex128 rule-point values per element of one post-processing chunk (V, grad V, weights)


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex CSR copies of one assembly and reduction, the factor (SuperLU heuristic: 2D FEM fill, 3D
    n^(4/3); MUMPS / PARDISO scaled; cuDSS: harmonic_direct.cudss_ldlt_items, its refactor items keyed to this type's
    operator properties), V and its reactions, the element results and materials, one post-processing chunk, the
    admittance_matrix columns (definition_matrices.admittance_memory_items: host block, cuDSS block solve as its own
    phase), the periodic_condition ties (the infinite_elements feature books its own items); device: the float32 element state (uncalibrated)."""
    from .solver_ac_fem import POST_CHUNK   # lazy: the solver imports cupy
    three_d = mesh.kind == TETRAHEDRON_MESH
    dofs = _unknowns(mesh, settings_values)
    elements = int(mesh.n_elements)
    order = element_order(settings_values)
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    n_fields = len(element_field_names(3 if three_d else 2))
    superlu = host_lu_bytes(dofs, dimensions=3) if three_d else FEM_FILL_FACTOR * host_lu_bytes(dofs)
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM heuristic, uncalibrated)',
                                          superlu, dofs, entries)
    local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
    built_items = (('host matrices (complex128 CSR copies)', _CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element blocks of the assembly (complex128)', COMPLEX128_BYTES * local * local * elements),
                   ('dof maps, V, reactions and held values (host)', INT64_BYTES * local * elements
                    + 4 * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64 / complex128)',
                    (n_fields + 6) * FLOAT64_BYTES * elements + 3 * COMPLEX128_BYTES * elements))
    shown_item = ('rule-point values of one post-processing chunk (complex128)',
                  _POINT_VALUES * 15 * COMPLEX128_BYTES * min(elements, POST_CHUNK))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES)
    matrix_host, matrix_transient = admittance_memory_items(context, dofs, dofs,
                                                            matrix_column_count(context.physics_spec))
    cudss['transient_items'] = [*cudss['transient_items'], *matrix_transient]
    periodic = len(enabled_periodic(context.physics_spec))
    tie_items = ((f'periodic ties ({periodic} conditions: pair ids, root maps; host int64)',
                  4 * INT64_BYTES * dofs),) if periodic else ()
    return MemoryEstimate.from_items(((f'element fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * elements),),
                                     host_items=factor_items + built_items + (shown_item,) + tie_items + matrix_host,
                                     **cudss)


def _time_estimate(settings_values, mesh, context):
    """The 'linear' factor and solves of the complex Lagrange system (one factorisation; an operator following a state
    refactorises on cuDSS, else recycles by GMRES: counted as a factorisation here), plus one solve per terminal of an
    admittance_matrix result (one block solve on the kept factor, counted as separate solves); assembly,
    post-processing and the matrix's reaction products are not estimated."""
    order = element_order(settings_values)
    unknowns = float(_unknowns(mesh, settings_values))
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    driven = coupling_target(context) or rebuilds
    solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
    columns = matrix_column_count(context.physics_spec)   # admittance_matrix: on the kept factor, no refactor
    on_cudss = linear_solver_cudss(context.solvers)
    host = {} if on_cudss else {'backend': 'cpu'}
    linear = context.solver_work('linear', unknowns=unknowns, nnz=lagrange_entries_per_dof(mesh, order) * unknowns,
                                 value_bytes=16, dimensions=3 if mesh.kind == TETRAHEDRON_MESH else 2,
                                 solves=solves + columns, solves_kind=kind, per_step=False,
                                 factorizations=solves if rebuilds else 1.0,
                                 factorizations_kind=kind if rebuilds else 'exact', factorizations_per_step=False,
                                 **host)
    return te.combine((te.TimeEstimate(not_estimated=('Lagrange assembly, reduction and post-processing (and the '
                                                      'admittance-matrix reactions)',)), linear))


def _scalar_outputs(settings_values, physics_spec):
    """joule_loss, electric_energy, <terminal>_<key> per enabled terminal, <ground>_current_re / _im per ground,
    <layer>_<key> per enabled contact_layer."""
    names = ['joule_loss', 'electric_energy']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'terminal':
            names.extend(f'{feature.name}_{key}' for key in TERMINAL_RESULT_KEYS)
        elif feature.enabled and feature.type == 'ground':
            names.extend((f'{feature.name}_current_re', f'{feature.name}_current_im'))
    names.extend(contact_layer_scalar_names(physics_spec, 'ac'))
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    cells = 'tetrahedra' if mesh_kind == TETRAHEDRON_MESH else 'triangles'
    return (f'Finite elements on {cells} ({order}) for the complex electric potential, solved directly once per '
            'frequency.' + open_boundary_solve_text(physics_spec), [])


# ---- texts ----
_GROUND_DESCRIPTION = (
    'V = 0 on the selected boundaries (outer faces or object outlines / interfaces). Result: the current into the '
    'domain there (re, im) [A, whole device], also scalars <feature>_current_re / _im.')
_TERMINAL_DESCRIPTION = (
    'An electrode on the selected boundaries. drive voltage: V = voltage e^(j phase) held on every node; drive '
    'current: the boundary is one floating equipotential carrying I = current e^(j phase) into the domain; drive '
    'floating: an isolated equipotential with net current 0 whose potential is solved (reported as its voltage; '
    'current ~0, impedance NaN); drive circuit: an external_circuit feature of this physics sets its current. Grounds '
    'and terminals must not touch (a shared mesh node is a build error). Result \'table\': one row [feature, '
    + ', '.join(TERMINAL_RESULT_KEYS) + '] (also scalars <feature>_<key>): V and I (> 0 into the domain) as '
    'phasors, Z = V / I, power Re(V I*) / 2; whole device (2D planar x thickness, axisymmetric whole ring).')
_PROBE_DESCRIPTION = ('|V|, arg V [deg], |E| or |J| (J = (sigma + j omega eps0 eps) E) at the point, one sample per '
                      'solve plus one at the end of the run.')
_SCALARS_HELP = (
    'joule_loss [W]: time-averaged int sigma_dc |E|^2 / 2; electric_energy [J]: time-averaged int eps0 eps_dc |E|^2 / '
    '4; per enabled terminal <terminal>_' + ', <terminal>_'.join(TERMINAL_RESULT_KEYS) + '; per ground '
    '<ground>_current_re / _im. Whole device: 2D planar x thickness, axisymmetric whole rings. The terminal powers '
    'sum to joule_loss.')
_PHYSICS_DESCRIPTION = (
    'Frequency-domain electric currents: -div((sigma_dc + j omega eps0 eps_dc) grad V) = 0 with phasors exp(+j omega '
    't) of peak amplitude, conduction and displacement currents in every material (insulators carry displacement '
    'current only), diagonal tensors per axis (no xy cross terms). Lagrange elements (setting discretization) on '
    'triangles (2D planar with an out-of-plane thickness, or axisymmetric) or straight tetrahedra (3D); boundaries '
    'without a feature are insulating (n . J = 0). Grounds hold V = 0; terminals are voltage-driven, current-driven '
    'or unconnected (floating) equipotentials or driven by an external circuit; admittance_matrix gives the '
    'terminals\' conductance / capacitance (and impedance) matrices and a SPICE subcircuit. Needs a ground or a '
    'voltage terminal (or infinite_elements: open space grounded at infinity; or an antiperiodic periodic_condition); '
    'periodic_condition ties periodic / antiperiodic / sector cuts. Fields are element means; V is nodal in the '
    'display. One complex symmetric LDL^T per operator through the linear solver (Automatic: double cuDSS on the gpu backend with nvmath-python, else host SuperLU); '
    'a material change recycles the old factor by GMRES. Mirror planes are refused.')
_PHYSICS_SUMMARY = ('Alternating currents in conductors and lossy dielectrics: impedances, admittances, Joule losses '
                    'and displacement currents in 2D and 3D.')


# ---- type ----
_FEATURES = (
    FeatureType('ground', 'Ground', 'boundary_condition', 'boundary', result_kind='table',
                summary='Holds the selected boundaries at 0 V and reports the current through them.',
                description=_GROUND_DESCRIPTION, apply=_apply_ground, result=_ground_result, grids=_GRIDS),
    FeatureType('terminal', 'Terminal', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('drive', 'choice', 'voltage', label='Drive', choices=TERMINAL_DRIVES,
                              choice_labels=(('voltage', 'Voltage'), ('current', 'Current'),
                                             ('floating', 'Floating (no connection)'),
                                             ('circuit', 'External circuit')),
                              help="'voltage' holds the voltage; 'current' injects the current into a floating "
                                   "equipotential; 'floating': an isolated equipotential electrode with net current "
                                   '0 (a floating plate, shield or sensing electrode): its potential is solved and '
                                   'reported as its voltage (its current is the solve residual, its impedance NaN; '
                                   'not a reference: the physics still needs a ground or a voltage terminal); '
                                   "'circuit': an external_circuit feature naming this terminal.",
                              tip='How the terminal is driven. Floating: an isolated conductor that takes whatever '
                                  'voltage the field gives it.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V', follows_parameters=True,
                              visible_if=(('drive', ('voltage',)),), help='Peak, against ground.',
                              tip='Peak value of the alternating voltage.'),
                        Param('current', 'float', 1e-3, label='Current amplitude', unit='A', follows_parameters=True,
                              visible_if=(('drive', ('current',)),),
                              help='Peak, into the domain; whole device (2D planar x thickness, axisymmetric ring).',
                              tip='Peak value of the alternating current fed in.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              visible_if=(('drive', ('voltage', 'current')),), help='Of the voltage / current phasor.',
                              tip='Phase shift in degrees.')),
                summary='An electrode driven by a voltage, a current or an external circuit; reports its voltage, '
                        'current, impedance and power.',
                description=_TERMINAL_DESCRIPTION, apply=_apply_terminal, result=_terminal_result,
                validate=validate_circuit_drive, grids=_GRIDS),
    FeatureType('probe', 'Potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'V_abs', label='Quantity', choices=PROBE_COMPONENTS,
                              choice_labels=(('V_abs', 'Potential amplitude'), ('V_phase', 'Potential phase'),
                                             ('E_abs', 'Electric field amplitude'),
                                             ('J_abs', 'Current density amplitude')),
                              help='Evaluated at the point.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the potential, field or current density at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    external_circuit_feature(('terminal',), _GRIDS, analyses=frequency_analyses),
    AC_FORCE_FEATURE,
    admittance_matrix_feature(_GRIDS),
    infinite_elements_feature('ac'),   # open space, ground at infinity (open_boundaries.py)
    periodic_feature('ac'),   # periodic / antiperiodic / sector ties (open_boundaries.py)
    contact_layer_feature('ac'),   # thin films / contact resistances (definition_contact_layers)
)

ELECTRIC_CURRENTS_AC = PhysicsType(
    name=CURRENTS_AC_TYPE_NAME,
    label='Electric Currents, AC',
    default_instance_name='currents_ac',
    family='',
    group='electrical',
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(CURRENTS_AC_SCHEMA),
    state_fields=tuple(CURRENTS_AC_FIELD_INFOS.values()),
    output_fields=tuple({**CURRENTS_AC_FIELD_INFOS, **CURRENTS_AC_3D_FIELD_INFOS}.values()),
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=contact_layer_build_time,   # the film split and matrices (definition_contact_layers)
    scalar_outputs=with_force_scalars(_scalar_outputs),
    scalar_outputs_help=_SCALARS_HELP + FILM_SCALARS_HELP['ac'] + force_scalars_help(
        None, ' Time averages; 2D planar here the whole device (x thickness: N, N m), not per unit depth.'),
    solver_roles={'linear': CURRENTS_AC_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,   # periodic_condition: matched opposite window sides
)


def _selftest_cases():
    """The electric_currents_ac SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_ac import CURRENTS_AC_SELFTEST_CASES
    from .selftests_contact_layers import CONTACT_LAYER_AC_SELFTEST_CASES
    from .selftests_open_boundaries import OPEN_BOUNDARY_AC_SELFTEST_CASES
    return CURRENTS_AC_SELFTEST_CASES + OPEN_BOUNDARY_AC_SELFTEST_CASES + CONTACT_LAYER_AC_SELFTEST_CASES


def register(registry):
    """The electric_currents_ac type, then its selftest loader."""
    registry.register_physics(ELECTRIC_CURRENTS_AC)
    registry.register_selftests(_selftest_cases)
