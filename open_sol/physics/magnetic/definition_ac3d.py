"""Model-layer definition of the 'magnetic_fields_ac_3d' physics type (3D time-harmonic eddy currents by the vector
potential A on Nedelec edge elements, tetrahedra only: settings, faces, applied fields, stranded coils, material
vocabulary, validation, estimates, scalars) and its selftest loader; registered through definition.py. The create
builds MagneticACFEMPhysics3D (solver_ac_fem3d.py). Imports no cupy at module level."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     INT64_BYTES, MemoryEstimate, host_lu_bytes)
from ...core.mirror import mirror_faces
from ...model.definition_helpers import (DISCRETIZATION_PARAM, MAGNETIC_AC_DIRECT_BACK_ENDS, conducts,
                                         coupling_target, element_order, face_conflicts, linear_solver_cudss,
                                         material_follows_state, optional_material_param, reports_model_checks,
                                         selected_material_data, validate_points_inside)
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import circuit_port_count, external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import cudss_ldlt_items, harmonic_direct_method, host_ldlt_factor_items
from .circuit import COIL_RESULT_KEYS
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
from .definition_ac import FREQUENCY_PARAM, MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_core_loss import CORE_LOSS_SCALARS_HELP, core_loss_feature, core_loss_scalar_names
from .definition_magnetostatics import validate_whole_window
from .fields import AC_3D_FIELD_NAMES, AC_3D_PROBE_COMPONENTS
from .materials import MAGNETIC_AC_3D_PROPERTY_ARRAYS, MAGNETIC_AC_3D_SCHEMA
from .renderer import MAGNETIC_AC_3D_FIELD_INFOS

MAGNETIC_AC_3D_TYPE_NAME = 'magnetic_fields_ac_3d'   # = selftests_ac_fem3d.MAGNETIC_AC_3D_TYPE_NAME (not imported)
_GRIDS = (TETRAHEDRON_MESH,)
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'magnetic_field'})
# The 'linear' job: one complex symmetric factor per operator (circuit.RecycledFactor: LDL^T); Automatic on the gpu
# backend with nvmath-python a double cuDSS factor, else host SuperLU (or the host direct back ends of the 2D type).
MAGNETIC_AC_3D_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                        setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                        auto_back_ends={TETRAHEDRON_MESH: 'cudss'})
# Stored entries per row of the Nedelec curl-curl + mass operator on a tetrahedron mesh (each dof and the dofs sharing
# an element with it; uncalibrated, typical Delaunay / Kuhn meshes): degree 1 (edges), degree 2 (2 per edge and face)
_ROW_ENTRIES = {1: 16.0, 2: 45.0}
_LOCAL_DOFS = {1: 6, 2: 20}


# ---- settings ----
_GAUGE_PARAM = Param(
    'gauge_regularization', 'float', 1e-6, label='Gauge regularisation', unit='1', min=0.0, min_exclusive=True,
    max=1e-2,
    help='A in non-conducting regions is fixed only up to a gradient: the operator adds alpha int A . W dV everywhere, '
         'alpha = this x nu0 / L^2 (L the window diagonal), a relative change of the curl part of order this value. '
         'The coil and face loads are orthogonal to gradients, so the solution is the discretely divergence-free A. '
         'Raise it (1e-4) only when the factorisation reports a singular matrix; lower values cost no accuracy.',
    tip='Small number that makes the vector potential unique in insulators. Keep the default.')
_SETTINGS = (FREQUENCY_PARAM, DISCRETIZATION_PARAM, _GAUGE_PARAM)


# ---- material vocabulary (the magnetostatics_3d mu_dc Params, the 2D AC mu_dc_loss, sigma_dc per axis) ----
def _conductivity(name, label, help_text, tip):
    return optional_material_param(name, label, 'S/m', MAGNETIC_AC_3D_PROPERTY_ARRAYS[name], 0.0, help_text, tip)


_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz
    next(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name == 'mu_dc_loss'),
    _conductivity('sigma_dc', 'Static conductivity',
                  'Sets sigma_dc_xx, _yy and _zz (component entries override it); unset = 0: no induced current. '
                  'Carries the eddy currents; in stranded coil windings only the wire conductivity of the coil '
                  'resistance. The electric_currents arrays: a sigma_dc(heat_T) expression reaches both. Copper 5.8e7, '
                  'aluminium 3.8e7, stainless steel 1.4e6.',
                  'Electrical conductivity of the material, where alternating fields induce eddy currents; empty means '
                  'an insulator.\n\nTypical: copper 5.8e7, aluminium 3.8e7, steel about 1e6 to 2e6.'),
    *(_conductivity(f'sigma_dc_{axis}{axis}', f'Static conductivity along {axis}', 'Overrides sigma_dc for this axis.',
                    f"Static conductivity along {axis}; replaces 'Static conductivity' there.") for axis in 'xyz'),
)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)
# public: magnetic_fields_transient_3d reuses these Param objects (sigma_dc, sigma_dc_xx / _yy / _zz)
MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES = tuple(param for param in _MATERIAL_PROPERTIES
                                               if param.name.startswith('sigma_dc'))


# ---- feature callbacks ----
def _face_setter(kind):
    def apply_faces(ctx, solver, feature_spec, values, selection):
        field = (values['H_x'], values['H_y'], values['H_z']) if kind == 'magnetic_field' else (0.0, 0.0, 0.0)
        solver.set_boundary(ctx.boundary_faces(selection.entities), kind, field)
        return None
    return apply_faces


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    solver.set_external_field(values['B_x'], values['B_y'], values['B_z'])
    return None


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'], values['turns'],
                           values['current'], values['phase'], values['fill_factor'], values['drive'])


_COIL_UNITS = ('A', 'A', 'V', 'V', 'Ohm', 'H', 'W')


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, COIL_RESULT_KEYS...] of the latest solve, plus energy and the flux linkage."""
    result = solver.coil_results(coil)
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_KEYS], 'units': ['', *_COIL_UNITS],
            'rows': [[coil.name, *(result[key] for key in COIL_RESULT_KEYS)]], 'energy': solver.field_energy(),
            **result}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"magnetic probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_AC_3D_FIELD_INFOS[probe.field_component].unit)


_LATTICE_POINT_BYTES = 80   # coil lattice per point (coils3d: points, element, reference, flags, ramp; uncalibrated)
_LOCATE_POINT_BYTES = 400   # PointLocator3D candidates and distances per located point


def _coil_memory(values, n_selected_cells, mesh):
    """Host: T per ampere (float64 edge dofs), its load on the solve map (float64 dofs) and the winding mask; build
    extra: the winding lattice at its cap."""
    from .coils3d import LATTICE_MAX_POINTS, LOCATE_CHUNK   # lazy: coils3d imports scipy
    return MemoryEstimate.from_items(
        build_extra=LATTICE_MAX_POINTS * _LATTICE_POINT_BYTES + LOCATE_CHUNK * _LOCATE_POINT_BYTES,
        host_items=(('coil T per ampere and its load (float64 edge / solve dofs, host)',
                     FLOAT64_BYTES * (int(mesh.n_edges) + _unknowns(mesh, None, order=2))),
                    ('coil winding mask (host)', int(mesh.n_elements))))


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values, order=None) -> int:
    """Nedelec dofs of a TetrahedronMeshEstimate before the held faces drop theirs (an upper figure): the edges
    (degree 1), 2 x (edges + faces) (degree 2); faces by Euler when the estimate has none."""
    order = element_order(settings_values) if order is None else order
    edges = int(mesh.n_edges)
    if order == 1:
        return edges
    faces = int(getattr(mesh, 'n_faces', 0)) or edges + int(mesh.n_elements) - int(mesh.n_nodes) + 1
    return 2 * (edges + faces)


def _validate_ac_3d(vctx, physics_spec, settings_values):
    """Mirror planes (error: not supported), at most one external field, face conflicts, scipy, a cusolver_qr node
    (error), the host direct size limits; once per model an info without conductors."""
    path = ('physics', physics_spec.name)
    issues = []
    if mirror_faces(vctx.spec, physics_spec.name):
        issues.append(Issue('error', path, f"{MAGNETIC_AC_3D_TYPE_NAME} does not unfold over model mirror planes (a "
                                           "symmetry face of another physics): draw the whole model"))
    n_external = sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'external_field')
    if n_external > 1:
        issues.append(Issue('error', path, f'{n_external} external_field features: at most one per physics'))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_AC_3D_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_AC_3D_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and not linear_solver_cudss(vctx.solvers(physics_spec)):
        unknowns = _unknowns(mesh, settings_values)
        if unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            issues.append(Issue('error', path, f'{unknowns:,} complex unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} '
                                               'limit of the host direct solver: coarsen the mesh away from the '
                                               'conductors, use linear elements or run on the gpu with cuDSS'))
        elif unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'{unknowns:,} complex unknowns: the host direct factor needs many GB '
                                                 'and minutes; consider cuDSS on the gpu backend'))
    if reports_model_checks(vctx, physics_spec, MAGNETIC_AC_3D_TYPE_NAME) and not any(
            conducts(properties, vctx.parameters, 'sigma_dc') for _, properties, _ in selected_material_data(vctx.spec)):
        issues.append(Issue('info', path, 'no selected material sets sigma_dc > 0: the solve is magnetostatics at '
                                          'phase 0 (no eddy currents)'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticACFEMPhysics3D with the build's 'linear' runtime; model mirror planes are refused."""
    if mirror_faces(ctx.spec, physics_spec.name):
        raise ValueError(f"{MAGNETIC_AC_3D_TYPE_NAME} '{physics_spec.name}' does not unfold over model mirror planes")
    from .solver_ac_fem3d import MagneticACFEMPhysics3D   # lazy: the solver imports cupy
    solver = MagneticACFEMPhysics3D(ctx.domain, values['frequency'], discretization=values['discretization'],
                                    gauge_regularization=values['gauge_regularization'],
                                    host_solver=ctx.solvers(physics_spec.name)['linear'])
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


_N_FIELDS = len(AC_3D_FIELD_NAMES)
_POINT_VALUES = 14   # complex128 rule-point values of one post-processing chunk (A, B, E, J, densities; uncalibrated)
_CSR_COPIES = 5      # complex host CSR copies: curl, mass, their pattern sum, its free rows, the free block


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex CSR copies of one assembly, the element blocks of assemble_nedelec_3d (two complex stacks),
    the factor (SuperLU 3D curl-curl heuristic; MUMPS / PARDISO scaled; cuDSS: harmonic_direct.cudss_ldlt_items), the
    element results and materials, dof maps, one post-processing chunk; device: the float32 element state
    (uncalibrated)."""
    from .solver_ac_fem3d import POST_CHUNK   # lazy: the solver imports cupy
    order = element_order(settings_values)
    dofs = _unknowns(mesh, settings_values)
    elements = int(mesh.n_elements)
    entries = int(round(_ROW_ENTRIES[order] * dofs))
    local = _LOCAL_DOFS[order]
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, 3D curl-curl heuristic, '
                                          'uncalibrated)', host_lu_bytes(dofs, dimensions=3), dofs, entries)
    built_items = (('host matrices (complex128 CSR copies)', _CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('element blocks of the assembly (complex128 curl and mass stacks)',
                    2 * COMPLEX128_BYTES * local * local * elements),
                   ('Nedelec dof maps, A and loads (host)', INT64_BYTES * (local + 6) * elements
                    + 4 * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64 / complex128)',
                    (_N_FIELDS + 9) * FLOAT64_BYTES * elements + 3 * COMPLEX128_BYTES * elements))
    shown_item = ('rule-point values of one post-processing chunk (complex128)',
                  _POINT_VALUES * 3 * 11 * COMPLEX128_BYTES * min(elements, POST_CHUNK))
    cudss = cudss_ldlt_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES)
    method = harmonic_direct_method(settings_values, context,
                                    (dofs, 'mesh edges' + (' and faces (two each)' if order == 2 else '')), 0,
                                    {'assembled': [label for label, _ in built_items],
                                     'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                                     'solve': cudss.pop('solve'), 'fields': [shown_item[0]]}, True,
                                    _OPERATOR_PROPERTY_NAMES)
    return MemoryEstimate.from_items(((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),),
                                     host_items=factor_items + built_items + (shown_item,), methods=(method,), **cudss)


def _time_estimate(settings_values, mesh, context):
    """The 'linear' factor and solves of the complex Nedelec system (one factorisation; an operator following a state
    refactorises on cuDSS, else recycles by GMRES: counted as a factorisation here); assembly and post-processing are
    not estimated."""
    order = element_order(settings_values)
    unknowns = float(_unknowns(mesh, settings_values))
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    driven = coupling_target(context) or rebuilds
    solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
    on_cudss = linear_solver_cudss(context.solvers)
    host = {} if on_cudss else {'backend': 'cpu'}
    ports = circuit_port_count(context.physics_spec)   # one field solve per circuit port column and operator
    linear = context.solver_work('linear', unknowns=unknowns, nnz=_ROW_ENTRIES[order] * unknowns, value_bytes=16,
                                 dimensions=3, solves=solves + ports * (solves if rebuilds else 1.0),
                                 solves_kind=kind, per_step=False,
                                 factorizations=solves if rebuilds else 1.0,
                                 factorizations_kind=kind if rebuilds else 'exact', factorizations_per_step=False,
                                 **host)
    return te.combine((te.TimeEstimate(not_estimated=('tetrahedron Nedelec assembly and post-processing',)), linear))


def _scalar_outputs(settings_values, physics_spec):
    """energy, eddy_loss, magnetic_loss, then <coil>_<key> per enabled coil feature, <feature>_loss per core_loss."""
    names = ['energy', 'eddy_loss', 'magnetic_loss']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in COIL_RESULT_KEYS)
    return tuple(names + core_loss_scalar_names(physics_spec))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    return (f'Edge (Nedelec) finite elements on tetrahedra ({order}) for the complex vector potential, solved directly '
            'once per frequency.', [])


# ---- texts ----
_INSULATION_DESCRIPTION = (
    'n x A = 0 on the selected outer faces (with an external_field: n x A = n x A0 of the applied field): B . n = 0, '
    'field lines run along the face; a distant boundary. The default of every outer face no other feature sets.')
_PMC_DESCRIPTION = (
    'n x H = 0 on the selected outer faces (natural condition): field lines cross the face at right angles; the '
    'mirror plane of a field normal to it, or a face next to ideal iron. Totals are not unfolded.')
_FIELD_DESCRIPTION = (
    'Applied tangential magnetic field n x H = n x H0 on the selected outer faces (phase 0, peak amplitude), the '
    'natural condition with the load -int W . (n x H0) dS: e.g. a uniform field H0 parallel to a slab on the faces '
    'beside it. Normal components of H0 do nothing.')
_EXTERNAL_DESCRIPTION = (
    "Uniform applied flux density amplitude (phase 0), selection 'all' only, one per physics: every insulation face "
    'holds n x A0, A0 = B x (r - window centre) / 2 (exact in the edge-element space). Keep conductors a few sizes '
    'from the window faces.')
_COIL_DESCRIPTION = (
    'Stranded coil around the axis (param axis) on the selected winding objects, e.g. a box minus a smaller one: every '
    'section normal to the axis must close around a hole inside the window (the magnetostatics_3d edge drive T, J = '
    'turns I curl(T per ampere), exactly turns I through the hole). No eddy current flows in the winding. Result '
    "'table': one row [feature, " + ', '.join(COIL_RESULT_KEYS) + '] of the latest solve (also scalars '
    '<feature>_<key>): current, terminal voltage V = R_dc I + j omega flux linkage (flux linkage = int T / I . B dV, '
    'every source included), Z = V / I: resistance Re Z, inductance Im Z / omega, power Re(V I*) / 2; R_dc = int |J|^2 '
    '/ (fill_factor sigma_dc) per A^2 over the winding (0 where sigma_dc is unset). drive circuit: an '
    'external_circuit feature sets the current (the circuit names the coil).')
_PROBE_DESCRIPTION = ('|B| or |J| (amplitudes of the complex vectors) evaluated at the point, one sample per solve '
                      'plus one at the end of the run.')
_SCALARS_HELP = (
    'energy [J]: time-averaged magnetic energy (1/4) Re int B* . nu B dV; eddy_loss [W]: time-averaged ohmic loss int '
    'sigma_dc |E|^2 / 2 dV of the eddy currents (windings excluded); magnetic_loss [W]: (omega / 2) Im int B* . nu B '
    'dV (mu_dc_loss); per enabled coil <coil>_' + ', <coil>_'.join(COIL_RESULT_KEYS) + ' as its table result; '
    + CORE_LOSS_SCALARS_HELP + ' [W].')
_PHYSICS_DESCRIPTION = (
    '3D quasi-static time-harmonic magnetic fields (eddy currents) by the vector potential: curl(nu curl A) + j omega '
    'sigma_dc A = J_coil, nu = 1 / (mu0 (mu_dc - j mu_dc_loss)) per axis, phasors exp(+j omega t) of peak amplitude, '
    'E = -j omega A (no electric scalar potential: the eddy currents close inside each conductor; a conductor cut by '
    'the window face sees n x A = 0 there). Edge (Nedelec first kind) elements of degree 2 (quadratic) or 1 on '
    'affine tetrahedra (setting discretization); in insulators A is fixed by a small regularisation (setting '
    'gauge_regularization). Stranded coils only (no solid conductors with terminals). B, J, q_eddy, q_magnetic and '
    'w_mag are element means. Iron loss of laminated cores as a post-process: feature core_loss (Steinmetz / Bertotti '
    'from the local peak B per rule point, field q_core). Outer faces default to magnetic insulation; mirror planes are refused. One complex '
    'symmetric LDL^T per operator through the linear solver (Automatic: double cuDSS on the gpu backend with '
    'nvmath-python, else host SuperLU); a material change recycles the old factor by GMRES.')
_PHYSICS_SUMMARY = ('Alternating magnetic fields with eddy currents in 3D: skin effect, induction losses and coil '
                    'impedances on tetrahedron meshes.')


# ---- type ----
_H_PARAMS = tuple(Param(f'H_{axis}', 'float', 0.0, label=f'Applied magnetic field {axis}', unit='A/m',
                        help='Peak amplitude at phase 0 (tangential part used).',
                        tip=f'Strength of the applied magnetic field along {axis} at the face.') for axis in 'xyz')
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_face_setter('insulation'), grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_face_setter('perfect_magnetic_conductor'), grids=_GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=_H_PARAMS,
                summary='Applies a given alternating magnetic field along the selected domain faces.',
                description=_FIELD_DESCRIPTION, apply=_face_setter('magnetic_field'), grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=tuple(Param(f'B_{axis}', 'float', 1e-3 if axis == 'z' else 0.0,
                                   label=f'Applied flux density {axis}', unit='T',
                                   help='Peak amplitude at phase 0 of the uniform applied flux density.',
                                   tip=f'Strength of the applied alternating field along {axis}.') for axis in 'xyz'),
                summary='Applies a uniform alternating magnetic field, held at the domain faces.',
                description=_EXTERNAL_DESCRIPTION, apply=_apply_external_field, validate=validate_whole_window,
                grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('axis', 'choice', 'z', label='Coil axis', choices=('x', 'y', 'z'),
                              help='Axis the winding circles.', tip='Direction of the coil axis.'),
                        Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Current'), ('circuit', 'External circuit')),
                              help="'current': the current below; 'circuit': an external_circuit feature naming this "
                                   'coil sets it.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Peak, per turn, > 0 counter-clockwise seen from +axis.',
                              tip='Peak value of the alternating current in each turn.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=(('drive', ('current',)),),
                              help='Of the current phasor.', tip='Phase shift of this current in degrees.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1, help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0, max=1.0,
                              min_exclusive=True,
                              help='Conducting share of the winding; R_dc = int |J|^2 / (fill_factor sigma_dc).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.')),
                summary='A winding of many thin turns carrying an alternating current; reports its current, '
                        'voltage, resistance, inductance and loss.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, memory_estimate=_coil_memory,
                validate=validate_circuit_drive,
                grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=AC_3D_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_AC_3D_FIELD_INFOS[name].label)
                                                  for name in AC_3D_PROBE_COMPONENTS),
                              help='Amplitude sampled at the point.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the flux density or current density amplitude at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    external_circuit_feature(('coil',), _GRIDS),
    core_loss_feature(_GRIDS, False, 'W', 'time averages in W'),
)

_FIELD_INFOS = tuple(MAGNETIC_AC_3D_FIELD_INFOS.values())

MAGNETIC_FIELDS_AC_3D = PhysicsType(
    name=MAGNETIC_AC_3D_TYPE_NAME,
    label='Magnetic Fields, AC (3D)',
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
    optional_material_schema={'mu_dc_loss': (0.0, ('mu_dc_loss',))},
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    solver_roles={'linear': MAGNETIC_AC_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The magnetic_fields_ac_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_ac_fem3d import AC_FEM_3D_SELFTEST_CASES
    from .selftests_core_loss import CORE_LOSS_AC_3D_CASES
    return AC_FEM_3D_SELFTEST_CASES + CORE_LOSS_AC_3D_CASES


def register(registry):
    """The magnetic_fields_ac_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_AC_3D)
    registry.register_selftests(_selftest_cases)
