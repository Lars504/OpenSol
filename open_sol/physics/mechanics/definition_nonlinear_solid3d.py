"""Model-layer definition of the 'nonlinear_solid_3d' physics type (nonlinear_solid3d.NonlinearSolid3DPhysics on
tetrahedron meshes): the settings of nonlinear_solid without its 2D geometry, 3D features (supports, time-dependent
prescribed displacements and loads, contact on faces (definition_contact3d), point probes), validation, estimates and
the self-test loader. Registered by definition_nonlinear_solid.register."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate
from ...core.monitors import probe_result
from ...fem.diffusion import lagrange_entries_per_dof
from ...fem.object_surfaces import selected_facets
from ...model.definition_helpers import (DIFFUSION_DIRECT_BACK_ENDS, cg_solver_issues, cudss_external, element_order,
                                         merged_materials)
from ...model.schema import (LOAD_PATH_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             PhysicsType, SolverRole, feature_path)
from ...model.time_corners import feature_corners
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .constitutive import FULL, INELASTIC
from .definition3d import _TET_LU_TIME_SCALE
from .definition_common import (CIJ_ONLY, POINT_CONSTRAINT_FEATURE, POINT_HOLD_ADVICE, STIFFNESS_TENSOR_PROPERTIES_3D,
                                SYMMETRY_FEATURE, background_context,
                                material_issues, plain_value, solid_part, solid_share, solid_study, support_result,
                                union_masks, validate_solid_probe)
from .definition_contact3d import CONTACT_FEATURES_3D
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, factor_fill, host_factor_items,
                                   linear_factor_items)
from .definition_interface_layer import (SPRING_FEATURE, cohesive_interface_feature, elastic_layer_feature,
                                         spring_support_feature, with_interface_layers)
from .definition_material_laws import (EXPANSION_PROPERTIES, EXPANSION_SCHEMA, constant_stiffness, law_assignment,
                                       law_issues, material_features, used_laws)
from .definition_methods import linear_back_end
from .definition_fatigue import fatigue_features, fatigue_issues, with_fatigue_time
from .definition_object_surfaces import CUT_TEXT
from .definition_pressure_load import pressure_load_feature
from .definition_reaction_history import with_reaction_history
from .definition_safety import derived_field_issues, safety_factor_feature
from .definition_nonlinear_solid import (_CONTACT_ROUNDS_GUESS, _ELASTIC_ENTRY_PASSES, _RHO_PARAM, _SETTINGS,
                                         FIELD_PLACE_TEXT, SOURCE_SLOT_DOCS, _contact_features, _contact_rounds,
                                         _time_function, group_point_items, mirror_rules, start_increments,
                                         start_issues, symmetry_feature)
from .definition_dynamics import initial_values_feature
from .definition_point_hold import hold_points, point_constraint_feature
from .definition_solid_load_path import (kept_step_items, path_and_snap_memory, path_time_items, shown_field_items,
                                         snap_time_items, solid_path_issues, switching_work, with_load_path)
from .definition_unset import solid_unset_values
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .materials import OPTIONAL_STIFFNESS_SCHEMA_3D
from .nonlinear_solid import DYNAMIC_INTEGRATIONS
from .nonlinear_solid3d import ELEMENT_OUTPUTS_3D, FIELD_INFOS_3D, NODAL_OUTPUTS_3D, NonlinearSolid3DPhysics
from .nonlinear_state import published_fields
from .fatigue import FATIGUE_FIELD_INFOS
from .safety import SAFETY_FIELD_INFOS
from .solver_common import SupportRegion

NONLINEAR_SOLID_3D_TYPE_NAME = 'nonlinear_solid_3d'
_SUPPORT_FEATURES = ('fixed', 'roller', SYMMETRY_FEATURE, 'displacement', SPRING_FEATURE, POINT_CONSTRAINT_FEATURE)
_AXES = ('x', 'y', 'z')
_NEWTON_ITERATIONS_GUESS = 4          # residual evaluations / tangent factorisations per increment (guess)
_POINTS_PER_ELEMENT = {1: 1, 2: 4}    # fem.finite_strain3d rules (one point, the 4-point degree-2 rule)
_NODES_PER_ELEMENT = {1: 4, 2: 10}
_POINT_BYTES = 2500                   # host bytes held per quadrature point of a Newton iteration (G, P, A, history; guess)
# host stream per point of one iteration's F, material model and force, counted from constitutive._j2_return: ~50 reads /
# writes of 3 x 3 tensors, ~12 of the 9 x 9 moduli, ~2 residual evaluations per tangent
_MATERIAL_STREAM_BYTES = 20_000
_POINT_CALLS = 200                    # numpy calls per Newton iteration and element chunk (guess)
_CHUNK_ELEMENTS = 1000                # fem.assembly3d.CHUNK_ELEMENTS (the assembler's chunks)
# contact pairs: scalar dofs coupled to one slave vertex (P1, P2) and slave vertices _PAIR_VERTEX_GUESS x
# n_elements^(2/3) (guesses: meshes of similar size, a contact face about as large as a side of a cube of the elements)
_PAIR_ROW_WIDTH = (24, 80)
_PAIR_VERTEX_GUESS = 0.3
_PAIR_ROW_PASSES = 6                  # float64 passes over those rows per tangent (blocks, sum into the data; guess)
_LOCKING_RATIO = 1e3                  # bulk / shear modulus above which P2 tetrahedra lock noticeably (guess)

# 'linear' role: sparse_direct Cholesky of every Newton tangent (symmetric, as nonlinear_solid). 'auto' on the gpu =
# cudss_mixed (a 3D P2 tangent factor in double rarely fits; the refinement restores the double residual): unmeasured
# on plastic / creep tangents, so a stalling Newton there should try back_end 'cudss'
NONLINEAR_SOLID_3D_LINEAR_ROLE = SolverRole('spd', 'sparse_direct', precisions=('double',),
                                            setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                            auto_back_ends={TETRAHEDRON_MESH: 'cudss_mixed'}, direct_components=3)

_PLANAR_SETTINGS = ('geometry', 'out_of_plane', 'axial_force', 'bending', 'bending_moment_x', 'bending_moment_y')
_SETTINGS_3D = tuple(param for param in _SETTINGS if param.name not in _PLANAR_SETTINGS)   # of nonlinear_solid
if _SETTINGS_3D[0].name != 'discretization':
    raise AssertionError('definition_nonlinear_solid._SETTINGS must start with geometry, discretization')


# ---- runtime helpers ----
def _support(solver, feature_spec, mask):
    return solver.register_support(SupportRegion(feature_spec.name, mask))


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    return _support(solver, feature_spec, solver.hold_faces(selected_facets(ctx, solver, selection), 0.0, 0.0, 0.0))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces, u_z on z faces)."""
    masks = [solver.hold_faces(solver.system.face_faces(face), **{f'u_{face[0]}': 0.0})
             for face in selection.outer_faces]
    if not masks:
        raise ValueError(f"roller '{feature_spec.name}' needs an outer face of the window")
    return _support(solver, feature_spec, union_masks(masks))


def _apply_point_constraint(ctx, solver, feature_spec, values, selection):
    return hold_points(ctx, solver, feature_spec, selection,
                       lambda nodes: solver.hold_nodes(nodes, *(_time_function(ctx, values[f'u_{axis}'])
                                                                for axis in _AXES)))[0]


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    return _support(solver, feature_spec, solver.hold_faces(selected_facets(ctx, solver, selection),
                                                    *(_time_function(ctx, values[f'u_{axis}']) for axis in _AXES)))


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, _AXES, solver.force_unit)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_traction(selected_facets(ctx, solver, selection),
                        *(_time_function(ctx, values[f't_{axis}']) for axis in _AXES))


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    solver.add_body_force(ctx.domain_mask(selection.entities),
                          *(_time_function(ctx, values[f'f_{axis}']) for axis in _AXES))


def _validate_displacement(vctx, physics_spec, feature_spec, values):
    if all(values.get(f'u_{axis}') is None for axis in _AXES):
        return [Issue('error', feature_path(physics_spec, feature_spec), 'displacement holds nothing: set u_x, u_y '
                                                                          'and / or u_z')]
    return []


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.register_probe(feature_spec.name,
                                 solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component']))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=FIELD_INFOS_3D[probe.field_component].unit)


def _time_param(name, label, unit, default, help_text, tip):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


def _time_displacement(axis):
    return Param(f'u_{axis}', 'float', None, label=f'Displacement {axis}', unit='m', optional=True,
                 time_dependent=True, help='Prescribed displacement component (may use t [s]); empty leaves it free.',
                 tip=f'Displacement along {axis} (may vary with time t); empty leaves this direction free.')


_SUPPORT_TEXT = ("Result 'table' [feature, F_x, F_y, F_z] (extras F_x, F_y, F_z): the force the support exerts on the "
                 'solid at the end of the last solve (internal minus external and contact forces, with dynamics the '
                 'inertia and damping forces, summed over its held dofs), N.')
_FEATURES = with_load_path((
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                point_advice=POINT_HOLD_ADVICE,
                summary='Clamps the selected faces: they cannot move.',
                description='u_x = u_y = u_z = 0 on every dof of the selected outer faces / object interface faces. '
                            f'{CUT_TEXT} {_SUPPORT_TEXT}',
                apply=_apply_fixed, result=_support_result, grids=(TETRAHEDRON_MESH,)),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False, result_kind='table',
                summary='Lets the selected domain faces slide in their plane only. For a mirror-symmetric '
                        'model use Symmetry, which holds the same and unfolds the results.',
                description='Normal displacement 0 on outer faces (u_x on x faces, u_y on y faces, u_z on z faces). '
                            f'{_SUPPORT_TEXT}',
                apply=_apply_roller, result=_support_result, grids=(TETRAHEDRON_MESH,)),
    symmetry_feature(TETRAHEDRON_MESH, _apply_roller, _support_result, _SUPPORT_TEXT),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary',
                result_kind='table', point_advice=POINT_HOLD_ADVICE,
                params=tuple(_time_displacement(axis) for axis in _AXES),
                summary='Moves the selected faces by a given (possibly time-dependent) displacement.',
                description='Prescribed u_x, u_y and / or u_z (empty = free; expressions of time t evaluated at the '
                            'end of each step, stationary: ramped over load_steps at t = 0). Two supports '
                            f'holding a component at different values are refused. {CUT_TEXT} {_SUPPORT_TEXT}',
                apply=_apply_displacement, result=_support_result, validate=_validate_displacement,
                grids=(TETRAHEDRON_MESH,)),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=(_time_param('t_x', 'Traction x', 'Pa', 0.0, 'Nominal traction along +x (may use t).',
                                    'Force per reference area along x.'),
                        _time_param('t_y', 'Traction y', 'Pa', 0.0, 'Nominal traction along +y (may use t).',
                                    'Force per reference area along y.'),
                        _time_param('t_z', 'Traction z', 'Pa', -1e6, 'Nominal traction along +z (may use t).',
                                    'Force per reference area along z.')),
                summary='Applies a force per area on the selected faces, constant in direction (a dead load).',
                description='Nominal traction (t_x, t_y, t_z) per reference area in model axes, fixed direction at any '
                            'deformation, on the selected faces beside a solid element; expressions of t evaluated at '
                            f'the end of each step. Several add. {CUT_TEXT}',
                apply=_apply_boundary_load, grids=(TETRAHEDRON_MESH,)),
    FeatureType('body_force', 'Body force', 'domain_condition', 'domain',
                params=(_time_param('f_x', 'Body force x', 'N/m^3', 0.0, 'Along +x per reference volume (may use t).',
                                    'Force per volume along x.'),
                        _time_param('f_y', 'Body force y', 'N/m^3', 0.0, 'Along +y per reference volume (may use t).',
                                    'Force per volume along y.'),
                        _time_param('f_z', 'Body force z', 'N/m^3', 0.0, 'Along +z per reference volume (may use t); '
                                    'gravity is -rho g.', 'Force per volume along z.')),
                summary='Applies a force per volume on the selected domains, such as gravity.',
                description='Body force per reference volume on the selected elements (void elements drop it); '
                            'expressions of t evaluated at the end of each step. Several add.',
                apply=_apply_body_force, grids=(TETRAHEDRON_MESH,)),
    pressure_load_feature(TETRAHEDRON_MESH),
    *CONTACT_FEATURES_3D,
    *material_features(TETRAHEDRON_MESH, FIELD_INFOS_3D, ELEMENT_OUTPUTS_3D),
    FeatureType('solid_probe', 'Solid probe', 'probe', 'point',
                params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=tuple(FIELD_INFOS_3D),
                              choice_labels=tuple((name, info.label) for name, info in FIELD_INFOS_3D.items()),
                              help='Sampled field (nodal fields interpolated at the point, element fields of the '
                                   'element containing it).',
                              tip='Quantity recorded at the point.'),),
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records a displacement, velocity, stress or strain at a point.',
                description='Samples one output at the point after the stationary solve (t = 0) or every time step '
                            '(t = end of the step).',
                apply=_apply_probe, result=_probe_result, validate=validate_solid_probe,
                grids=(TETRAHEDRON_MESH,)),
    safety_factor_feature((TETRAHEDRON_MESH,)),
    spring_support_feature(TETRAHEDRON_MESH, _AXES),
    elastic_layer_feature(TETRAHEDRON_MESH),
    cohesive_interface_feature(TETRAHEDRON_MESH),
    *fatigue_features(TETRAHEDRON_MESH, 3, nonlinear=True),
    initial_values_feature((TETRAHEDRON_MESH,), 'xyz'),
    point_constraint_feature(TETRAHEDRON_MESH, tuple(_time_displacement(axis) for axis in _AXES),
                             _apply_point_constraint, _support_result, _SUPPORT_TEXT),
), TETRAHEDRON_MESH, 'N')
_FEATURES = with_reaction_history(_FEATURES, _support_result, (TETRAHEDRON_MESH,))


# ---- validation ----
def _locking_issues(vctx, path, model, order, values) -> list:
    """One law with its constants `values`. P1: a warning for the models that lock on linear tetrahedra; P2: a nearly
    incompressible hyperelastic material (bulk / shear above _LOCKING_RATIO) warns, J2 / creep note the isochoric
    flow."""
    if order == 1 and model != 'linear_elastic':
        return [Issue('warning', path, f'{model} on linear (P1) tetrahedra locks (isochoric plastic / creep flow, '
                                       'near incompressibility: no mean dilatation here); use quadratic')]
    if order == 1:
        return []
    if model in INELASTIC:
        return [Issue('info', path, f'{model} on quadratic tetrahedra: fully developed isochoric flow can still lock '
                                    'mildly (stresses too high); refine where the flow localises')]
    if model == 'mooney_rivlin':
        c10 = plain_value(values.get('c10'), vctx.parameters)
        c01 = plain_value(values.get('c01'), vctx.parameters)
        kappa = plain_value(values.get('kappa'), vctx.parameters)
        if None not in (c10, c01, kappa) and c10 + c01 > 0.0 and kappa / (2.0 * (c10 + c01)) > _LOCKING_RATIO:
            return [Issue('warning', path, f'mooney_rivlin: kappa / mu = {kappa / (2.0 * (c10 + c01)):.3g} > '
                                           f'{_LOCKING_RATIO:g}: nearly incompressible, tetrahedra lock (no mixed '
                                           'formulation here); lower kappa or expect too stiff a response')]
    if model == 'neo_hookean':
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            poisson = plain_value(properties.get('poisson_ratio'), vctx.parameters)
            if poisson is not None and -1.0 < poisson < 0.5 \
                    and 2.0 * (1.0 + poisson) / (3.0 * (1.0 - 2.0 * poisson)) > _LOCKING_RATIO:
                return [Issue('warning', ('material', material.name),
                              f"neo_hookean: poisson_ratio {poisson:g} of '{material.name}' is nearly incompressible "
                              f'(K / G > {_LOCKING_RATIO:g}): tetrahedra lock (no mixed formulation here)')]
    return []


def _validate(vctx, physics_spec, settings_values):
    """Supports, stiff materials, densities of the dynamic schemes, the direct factor size, locking, settings a study
    does not read."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    order = element_order(settings_values)
    issues = []
    if not any(feature.enabled and feature.type in _SUPPORT_FEATURES for feature in physics_spec.features):
        issues.append(Issue('error', path, 'no support (fixed, roller, displacement or spring): the solid can move as a '
                                           'rigid body (contact alone does not hold it at assembly)'))
    element_name = f"{settings_values.get('discretization', 'quadratic')} tetrahedron"
    issues.extend(material_issues(vctx, physics_spec, path, NONLINEAR_SOLID_3D_TYPE_NAME, element_name,
                                  tensor=CIJ_ONLY))
    issues.extend(mirror_rules(vctx, physics_spec, path, FACES_3D))
    issues.extend(derived_field_issues(vctx, physics_spec, ()))
    issues.extend(fatigue_issues(vctx, physics_spec))
    issues.extend(solid_path_issues(vctx, physics_spec, settings_values))
    issues.extend(cg_solver_issues(vctx, physics_spec, path))
    time_integration = settings_values.get('time_integration')
    if vctx.study_type == TIME_DEPENDENT_STUDY and time_integration in DYNAMIC_INTEGRATIONS:
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            stiffness = [plain_value(properties.get(name), vctx.parameters) for name in ('youngs_modulus', 'c11')]
            rho = plain_value(properties.get('rho'), vctx.parameters)
            unset = properties.get('rho') is None or (rho is not None and rho <= 0.0)   # x, y, z values: the run checks
            if unset and any(value is not None and value > 0.0 for value in stiffness):
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' has no density rho > 0: {time_integration} needs the "
                                    f'mass of every solid element of {physics_spec.name}'))
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        if time_integration != 'quasi_static':
            issues.append(Issue('info', path, f'time_integration {time_integration} is read only by a '
                                              f'{TIME_DEPENDENT_STUDY} study (this one solves a load-stepped '
                                              'equilibrium)'))
    issues.extend(start_issues(vctx, physics_spec, settings_values))
    issues.extend(law_issues(vctx, physics_spec, settings_values, path))
    judged = set()
    for model, values, feature in used_laws(physics_spec, settings_values):
        if model in judged and model != 'mooney_rivlin':   # its constants decide, the others lock alike
            continue
        judged.add(model)
        issues.extend(_locking_issues(vctx, path if feature is None else feature_path(physics_spec, feature), model,
                                      order, values))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    """NonlinearSolid3DPhysics with the build's 'linear' sparse_direct runtime; stepping in a time_dependent study (a
    background physics of StudySpec.solved_physics solves stationary)."""
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    model, constants, factors = law_assignment(values, ctx.parameters)
    solver = NonlinearSolid3DPhysics(
        ctx.domain, material_model=model, material_parameters=constants,
        discretization=values['discretization'], stepping=stepping, time_integration=values['time_integration'],
        time_step=values['time_step'], rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
        rayleigh_beta=values['rayleigh_beta'], load_steps=values['load_steps'], tolerance=values['tolerance'],
        max_iterations=values['max_iterations'], max_cuts=values['max_cuts'],
        contact_iterations=values['contact_iterations'], contact_tolerance=values['contact_tolerance'],
        linear_solver=ctx.solvers(physics_spec.name).get('linear'),
        reference_temperature=values['reference_temperature'],
        temperature_factors=factors, load_path_scales=values['load_path_scales'],
        initial_state=values['initial_state'])
    solver.corner_times = feature_corners(physics_spec, ctx.parameters) if stepping else ()
    return solver


# ---- estimates ----
def _counts(settings_values, mesh, spec) -> tuple:
    """(vector unknowns, vector entries, solid elements, quadrature points) of the solid share of the tetrahedron mesh
    estimate (definition_common.solid_share)."""
    order = element_order(settings_values)
    share = solid_share(spec, mesh, settings_values)
    scalar_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = 3 * int(round(scalar_dofs * share))
    entries = int(round(3 * lagrange_entries_per_dof(mesh, order) * unknowns))
    elements = int(round(int(mesh.n_elements) * share))
    return unknowns, entries, elements, _POINTS_PER_ELEMENT[order] * elements


def _dynamic(context, settings_values) -> bool:
    return (context.spec.study.type == TIME_DEPENDENT_STUDY
            and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS)


def _pair_row_entries(order, mesh) -> float:
    """Tangent entries of the slave-vertex rows of one contact pair (guess: _PAIR_ROW_WIDTH, _PAIR_VERTEX_GUESS)."""
    return _PAIR_VERTEX_GUESS * float(mesh.n_elements) ** (2.0 / 3.0) * (3 * _PAIR_ROW_WIDTH[order - 1]) ** 2


def _memory_estimate(settings_values, mesh, context):
    """Host: the tangent pattern, its data and the free-dof copy, the block scatter slots of the element chunks, the
    rows of contact pairs, the point data of a Newton iteration (+ the full mass / damping copies of the dynamic
    schemes) and a host factor; a cuDSS factor (refreshed per Newton tangent) on the device."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    width = 3 * _NODES_PER_ELEMENT[order]
    host_items = [('nonlinear solid 3D: tangent pattern, data and free-dof copy (host CSR)',
                   3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('nonlinear solid 3D: element block scatter slots (host int32)',
                   INT32_BYTES * width * width * elements),
                  ('nonlinear solid 3D: quadrature-point data of a Newton iteration (host)', _POINT_BYTES * points)]
    host_items.extend(group_point_items(context.spec, context.physics_spec, settings_values, FULL, points))
    if constant_stiffness(context.physics_spec, settings_values):
        host_items.append(('nonlinear solid 3D: kept elastic stiffness values (host float64)',
                           FLOAT64_BYTES * entries))
    for feature in _contact_features(context):
        if feature.type == 'contact_pair':
            host_items.append((f"nonlinear solid 3D: contact pair '{feature.name}' slave-vertex tangent rows (host, "
                               'guess)', int((INT32_BYTES + FLOAT64_BYTES) * _pair_row_entries(order, mesh))))
    if _dynamic(context, settings_values):
        host_items.append(('nonlinear solid 3D: mass and damping matrices (host CSR)',
                           4 * FLOAT64_CSR_ENTRY_BYTES * entries))
    fill = factor_fill(mesh, order, unknowns, 3, part=solid_part(context.spec, mesh, settings_values))
    host_items.extend(path_and_snap_memory('nonlinear solid 3D', context, settings_values, unknowns, entries,
                                           points, FULL, fill))
    host_items.extend(kept_step_items('nonlinear solid 3D', context, settings_values, unknowns, points, FULL))
    full_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    shown, handed = shown_field_items('nonlinear solid 3D', context, int(mesh.n_elements), full_dofs,
                                      len(ELEMENT_OUTPUTS_3D), len(NODAL_OUTPUTS_3D))
    host_items.extend(shown)
    back_end = linear_back_end(context, unknowns)
    on_gpu = context.spec.solver_defaults.backend != 'cpu'
    run_items, transient_items, factors = linear_factor_items(unknowns, entries, back_end, on_gpu, fill,
                                                              refreshed=True)
    if back_end not in CUDSS_BACK_ENDS:
        host_items.extend(host_factor_items(back_end, 'SuperLU factor of the tangent (float64, counted fill)',
                                            unknowns, entries, fill=fill))
    return MemoryEstimate.from_items(host_items=tuple(host_items), run_items=(*run_items, *handed),
                                     transient_items=tuple(transient_items), **cudss_external(factors))


def _tangent_ops(order, entries, elements, points) -> tuple:
    """Host ops of one element tangent with its material evaluation, summed on the pattern, in element chunks."""
    width = 3 * _NODES_PER_ELEMENT[order]
    chunks = max(math.ceil(elements / _CHUNK_ELEMENTS), 1)
    # per point the products A G (81 w) and the lower half of G^T (A G) (9 w^2 / 2), two operands per multiply-add
    point_bytes = 2 * FLOAT64_BYTES * (81 * width + 4.5 * width * width) + _MATERIAL_STREAM_BYTES
    return (te.HostStream(point_bytes * points + FLOAT64_BYTES * width * width * elements
                          + 2 * FLOAT64_BYTES * entries), te.PythonCalls(_POINT_CALLS * chunks))


def _build_time_estimate(settings_values, mesh, context, shapes):
    """The build's _assemble: the tangent pattern (one host COO assembly; the system's K is deferred, never built) and,
    linear_elastic, the kept K's one tangent."""
    order = element_order(settings_values)
    _, entries, elements, points = _counts(settings_values, mesh, context.spec)
    ops = (te.HostStream(FEM_ASSEMBLY_BYTES_PER_COO * (3 * _NODES_PER_ELEMENT[order]) ** 2 * elements),
           te.PythonCalls(FEM_ASSEMBLY_CALLS))
    if constant_stiffness(context.physics_spec, settings_values):
        ops += _tangent_ops(order, entries, elements, points)
    return te.TimeEstimate((te.TimeItem('stiffness, tangent pattern and reference state', 'setup', 1.0, 'exact', ops),))


def _time_estimate(settings_values, mesh, context):
    """Per increment _NEWTON_ITERATIONS_GUESS host assemblies and 'linear' tangent factorisations with one solve each, x
    _CONTACT_ROUNDS_GUESS when a contact runs rounds; linear_elastic: products of the kept K, without contact one solve
    per increment on the run's one factor. Stationary: load_steps increments, time_dependent: one per time_step
    (per_step). A contact pair adds its rows per tangent and a new pattern and cuDSS plan per increment. Step
    halvings are not counted."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    increments = 1.0 if stepping else float(settings_values.get('load_steps') or 1)
    elastic = constant_stiffness(context.physics_spec, settings_values)
    linear = elastic and not _contact_features(context)   # NonlinearSolid3DPhysics._newton: the reuse key of one factor
    solves = increments * (1 if linear else _NEWTON_ITERATIONS_GUESS
                           * (_CONTACT_ROUNDS_GUESS if _contact_rounds(context) else 1))
    iterations = 2.0 * increments if linear else solves   # linear: the residual before and after its solve
    if elastic:
        iteration_ops = (te.HostStream(_ELASTIC_ENTRY_PASSES * FLOAT64_CSR_ENTRY_BYTES * entries),
                         te.PythonCalls(_POINT_CALLS))
    else:
        iteration_ops = _tangent_ops(order, entries, elements, points)
    items = [te.TimeItem('nonlinear solid 3D: Newton assembly (material model, internal force, tangent)', 'iteration',
                         iterations, 'guess', iteration_ops, per_step=stepping,
                         counter=('solvers', context.name, 'counters', 'newton_iterations'))]
    n_pairs = sum(feature.type == 'contact_pair' for feature in _contact_features(context))
    if n_pairs:
        rows = n_pairs * _pair_row_entries(order, mesh)
        items.append(te.TimeItem('nonlinear solid 3D: contact pair tangent rows', 'iteration', solves, 'guess',
                                 (te.HostStream(_PAIR_ROW_PASSES * FLOAT64_BYTES * rows), te.PythonCalls(_POINT_CALLS)),
                                 per_step=stepping))
        # changed candidates at the start of an increment (the first pattern is built with the model)
        ops = (te.HostStream(FEM_ASSEMBLY_BYTES_PER_COO * ((3 * _NODES_PER_ELEMENT[order]) ** 2 * elements + rows)),
               te.PythonCalls(FEM_ASSEMBLY_CALLS))
        if elastic:
            ops += _tangent_ops(order, entries, elements, points)
        items.append(te.TimeItem('nonlinear solid 3D: tangent pattern of changed contact candidates', 'setup',
                                 increments, 'guess', ops, per_step=stepping))
    ramp = start_increments(context, settings_values)   # of the equilibrium a run with inertia starts from
    if ramp:
        items.append(replace(items[0], label='nonlinear solid 3D: Newton assembly of the start equilibrium',
                             count=ramp * iterations, per_step=False, counter=()))
    items.extend(snap_time_items('nonlinear solid 3D', context, settings_values, unknowns, ramp or increments, 3,
                                 _TET_LU_TIME_SCALE[order], stepping and not ramp))
    items.extend(path_time_items('nonlinear solid 3D', context, unknowns, iteration_ops, 3, _TET_LU_TIME_SCALE[order]))
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    system = dict(unknowns=float(unknowns), nnz=float(entries), value_bytes=FLOAT64_BYTES, dimensions=3,
                  solves_kind='guess', factorizations_kind='guess', factor_scale=_TET_LU_TIME_SCALE[order],
                  solve_scale=_TET_LU_TIME_SCALE[order])
    work = [context.solver_work('linear', solves=solves, factorizations=1.0 if linear else solves, per_step=stepping,
                                factorizations_per_step=stepping and not linear,
                                plans=increments if n_pairs else 1.0, plans_per_step=stepping and bool(n_pairs),
                                **system)]
    if ramp:
        work.append(context.solver_work('linear', solves=ramp * solves, factorizations=1.0 if linear else ramp * solves,
                                        plans=0.0, **system))
    return te.combine((te.TimeEstimate(tuple(items), dt_limit=dt_limit, not_estimated=switching_work(context)), *work))


def _steps_in_time(settings_values):
    return True


NONLINEAR_SOLID_3D = PhysicsType(
    name=NONLINEAR_SOLID_3D_TYPE_NAME,
    label='Nonlinear Solid Mechanics (3D)',
    default_instance_name='structure',
    group='structural',
    dimensions=(3,),
    summary='Large deformation, plasticity, creep, thermal expansion, contact and dynamics with '
            'inertia of a 3D solid on a tetrahedron mesh.',
    description='3D nonlinear solid on tetrahedra, P1 / P2 (straight elements): a material law per domain (setting '
                'material_model for all, feature material_model for some: linear elastic '
                '(isotropic, or a crystal by its c_ij entries), neo-Hookean, Mooney-Rivlin, '
                'J2 plasticity with isotropic and kinematic hardening, Norton / Garofalo creep, Anand viscoplasticity, '
                'Chaboche plasticity (Voce and Armstrong-Frederick hardening), viscoelasticity with temperature shift '
                'and cure, or published constants of a solder) on the full deformation gradient, thermal strain alpha '
                'dT and temperature factors of the stiffness, '
                'yield stress, hardening and creep rate (temperature_change '
                'features, heat_solid_thermal_strain), total-Lagrangian Newton with the consistent tangent on one '
                'fixed sparse pattern and recursive halving of failed increments; '
                'contact of faces with rigid moving planes, spheres and cylinders (solid outside or inside) and '
                'between two bodies (mortar), penalty or augmented Lagrangian, with Coulomb friction; pressure that follows the deformed faces (pressure_load); '
                'stationary: load_steps increments, snap-through reported with its load; load_path: the whole path '
                'over the loads or the temperature through limit points, unstable states included (linear elastic and '
                'hyperelastic laws, no contact); a sweep with continue_previous starts every value from the state of '
                'the one before and so shows hysteresis; time_dependent: quasi-static steps (history, creep) or '
                'implicit '
                'dynamics with the consistent mass and Rayleigh damping (Newmark average acceleration, '
                'generalized-alpha). Outputs: u (nodal), v (dynamics), Cauchy stress, von Mises, principal stresses, '
                'pressure, strain (Green-Lagrange for the hyperelastic models, sym(F - I) otherwise; tensor shear '
                'components, thermal part included), the equivalent plastic / creep / inelastic strain, the inelastic '
                'work density int sigma : d eps_in (solid_average: its mean over domains; with kinematic hardening '
                'the stored part counts; viscoelastic: the energy its branches dissipate), the degree of cure and the '
                'temperature change per element. ' + FIELD_PLACE_TEXT + ' A coupled time_dependent run uses '
                'the temperature of the heat physics one step earlier (first order in the time step; a quasi_static '
                'run ends with its last step taken again up to the final temperature); the coupling '
                'solid_heat_inelastic_work returns the heat of the inelastic work. No mean '
                'dilatation or mixed formulation: linear tetrahedra lock in plastic, creep and nearly incompressible '
                'deformation (quadratic is the default). Not here: self-contact, adhesion, '
                'anisotropic elasticity of the inelastic and hyperelastic laws and curved '
                '(P2 geometry) elements (solid_mechanics_3d covers the linear small-strain studies, its '
                'geometric_nonlinearity the elastic large-deflection statics).',
    settings=_SETTINGS_3D,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM, *EXPANSION_PROPERTIES,
                         *STIFFNESS_TENSOR_PROPERTIES_3D),
    unset_values=solid_unset_values(_FEATURES, linear=False),
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, **EXPANSION_SCHEMA},
    optional_material_schema=dict(OPTIONAL_STIFFNESS_SCHEMA_3D),
    source_slots=SOURCE_SLOT_DOCS,
    state_fields=published_fields(FIELD_INFOS_3D.values()),
    output_fields=(*FIELD_INFOS_3D.values(), *SAFETY_FIELD_INFOS.values(), *FATIGUE_FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, LOAD_PATH_STUDY),
    continues_sweep=True,
    default_study={'type': STATIONARY_STUDY},
    solver_roles={'linear': NONLINEAR_SOLID_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy assembly on both; the 'linear' factor on the run backend's direct solver
    create=with_interface_layers(_create),
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=with_fatigue_time(_time_estimate, TETRAHEDRON_MESH, 3, nonlinear=True),
    build_time_estimate=_build_time_estimate,
    steps_in_time=_steps_in_time,
    meets_corners=True,
    grids=(TETRAHEDRON_MESH,),
)


def _selftest_cases():
    from .selftests_contact3d import CONTACT_3D_CASES
    from .selftests_round_contact3d import ROUND_CONTACT_3D_CASES
    from .selftests_nonlinear_solid3d import NONLINEAR_SOLID_3D_CASES
    from .selftests_pressure_load import PRESSURE_LOAD_CASES_3D
    from .selftests_stress_measures import NONLINEAR_STRESS_MEASURE_CASES_3D
    return (NONLINEAR_SOLID_3D_CASES + CONTACT_3D_CASES + ROUND_CONTACT_3D_CASES + NONLINEAR_STRESS_MEASURE_CASES_3D
            + PRESSURE_LOAD_CASES_3D)


def register(registry):
    """The nonlinear_solid_3d type and its self-test loader."""
    registry.register_physics(NONLINEAR_SOLID_3D)
    registry.register_selftests(_selftest_cases)
