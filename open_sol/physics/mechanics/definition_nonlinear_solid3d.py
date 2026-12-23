"""Model-layer definition of the 'nonlinear_solid_3d' physics type (nonlinear_solid3d.NonlinearSolid3DPhysics on
tetrahedron meshes): the settings of nonlinear_solid without its 2D geometry, 3D features (supports, time-dependent
prescribed displacements and loads, rigid-plane contact on faces, point probes), validation, estimates and the
self-test loader. Registered by definition_nonlinear_solid.register."""
import math

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import (FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate,
                                     host_real_lu_bytes)
from ...core.monitors import probe_result
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import (DIFFUSION_DIRECT_BACK_ENDS, cg_solver_issues, cudss_external, element_order,
                                         merged_materials, validate_points_inside)
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             SolverRole, feature_path)
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .constitutive import FULL, INELASTIC
from .contact import CONTACT_METHODS
from .definition3d import _TET_FILL_FACTOR, _TET_LU_TIME_SCALE, _solid_fraction
from .definition_common import (background_context, material_issues, plain_value, solid_study, support_result,
                                union_masks)
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, factor_fill, host_factor_items,
                                   linear_factor_items)
from .definition_interface_layer import (SPRING_FEATURE, cohesive_interface_feature, elastic_layer_feature,
                                         spring_support_feature, with_interface_layers)
from .definition_material_laws import (EXPANSION_PROPERTIES, EXPANSION_SCHEMA, law_assignment, law_issues,
                                       linear_elastic_only, material_features, used_laws)
from .definition_methods import linear_back_end
from .definition_fatigue import fatigue_features, fatigue_issues, with_fatigue_time
from .definition_safety import derived_field_issues, safety_factor_feature
from .definition_nonlinear_solid import (_CONTACT_ROUNDS_GUESS, _ELASTIC_ENTRY_PASSES, _RHO_PARAM, _SETTINGS,
                                         SOURCE_SLOT_DOCS, _contact_features, _contact_rounds, _time_function,
                                         group_point_items)
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .nonlinear_solid import DYNAMIC_INTEGRATIONS
from .nonlinear_solid3d import ELEMENT_OUTPUTS_3D, FIELD_INFOS_3D, NonlinearSolid3DPhysics
from .fatigue import FATIGUE_FIELD_INFOS
from .safety import SAFETY_FIELD_INFOS
from .solver_common import SupportRegion

NONLINEAR_SOLID_3D_TYPE_NAME = 'nonlinear_solid_3d'
_SUPPORT_FEATURES = ('fixed', 'roller', 'displacement', SPRING_FEATURE)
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
_LOCKING_RATIO = 1e3                  # bulk / shear modulus above which P2 tetrahedra lock noticeably (guess)

# 'linear' role: sparse_direct Cholesky of every Newton tangent (symmetric, as nonlinear_solid). 'auto' on the gpu =
# cudss_mixed (a 3D P2 tangent factor in double rarely fits; the refinement restores the double residual): unmeasured
# on plastic / creep tangents, so a stalling Newton there should try back_end 'cudss'
NONLINEAR_SOLID_3D_LINEAR_ROLE = SolverRole('spd', 'sparse_direct', precisions=('double',),
                                            setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                            auto_back_ends={TETRAHEDRON_MESH: 'cudss_mixed'}, direct_components=3)

_SETTINGS_3D = _SETTINGS[1:]   # nonlinear_solid's without its geometry (planar / axisymmetric) choice
if _SETTINGS_3D[0].name != 'discretization':
    raise AssertionError('definition_nonlinear_solid._SETTINGS must start with geometry, discretization')


# ---- runtime helpers ----
def _support(feature_spec, mask):
    return SupportRegion(feature_spec.name, mask)


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    return _support(feature_spec, solver.hold_faces(ctx.boundary_faces(feature_spec.selection), 0.0, 0.0, 0.0))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces, u_z on z faces)."""
    masks = [solver.hold_faces(ctx.boundary_faces([face]), **{f'u_{face[0]}': 0.0})
             for face in selection.outer_faces]
    if not masks:
        raise ValueError(f"roller '{feature_spec.name}' needs an outer face of the window")
    return _support(feature_spec, union_masks(masks))


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    return _support(feature_spec, solver.hold_faces(ctx.boundary_faces(feature_spec.selection),
                                                    *(_time_function(ctx, values[f'u_{axis}']) for axis in _AXES)))


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, _AXES, solver.force_unit)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_traction(ctx.boundary_faces(feature_spec.selection),
                        *(_time_function(ctx, values[f't_{axis}']) for axis in _AXES))


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    solver.add_body_force(ctx.domain_mask(selection.entities),
                          *(_time_function(ctx, values[f'f_{axis}']) for axis in _AXES))


def _apply_contact(ctx, solver, feature_spec, values, selection):
    motions = [_time_function(ctx, values[f'motion_{axis}']) for axis in _AXES]
    return solver.add_contact(feature_spec.name, ctx.boundary_faces(feature_spec.selection),
                              tuple(ctx.eval_scalar(values[f'point_{axis}']) for axis in _AXES),
                              tuple(ctx.eval_scalar(values[f'normal_{axis}']) for axis in _AXES),
                              lambda t: tuple(motion(t) for motion in motions), values['penalty_factor'],
                              values['method'])


def _contact_result(session, solver, contact, feature_spec, options):
    return solver.contact_table(contact)


def _validate_contact(vctx, physics_spec, feature_spec, values):
    normal = [plain_value(values.get(f'normal_{axis}'), vctx.parameters) for axis in _AXES]
    if None not in normal and math.hypot(*normal) == 0.0:
        return [Issue('error', feature_path(physics_spec, feature_spec), 'the plane normal (normal_x, normal_y, '
                                                                          'normal_z) is zero')]
    return []


def _validate_displacement(vctx, physics_spec, feature_spec, values):
    if all(values.get(f'u_{axis}') is None for axis in _AXES):
        return [Issue('error', feature_path(physics_spec, feature_spec), 'displacement holds nothing: set u_x, u_y '
                                                                          'and / or u_z')]
    return []


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=FIELD_INFOS_3D[probe.field_component].unit)


def _time_param(name, label, unit, default, help_text, tip):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


def _time_displacement(axis):
    return Param(f'u_{axis}', 'float', None, label=f'Displacement {axis}', unit='m', optional=True,
                 time_dependent=True, help='Prescribed displacement component (may use t [s]); empty leaves it free.',
                 tip=f'Displacement along {axis} (may vary with time t); empty leaves this direction free.')


def _plane_param(name, default, label, help_text, tip):
    return Param(name, 'float', default, label=label, unit='m' if name.startswith('point') else '1', help=help_text,
                 tip=tip)


_SUPPORT_TEXT = ("Result 'table' [feature, F_x, F_y, F_z] (extras F_x, F_y, F_z): the force the support exerts on the "
                 'solid at the end of the last solve (internal minus external and contact forces, with dynamics the '
                 'inertia and damping forces, summed over its held dofs), N.')
_FEATURES = (
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                summary='Clamps the selected faces: they cannot move.',
                description=f'u_x = u_y = u_z = 0 on every dof of the selected outer faces / object interface faces. '
                            f'{_SUPPORT_TEXT}',
                apply=_apply_fixed, result=_support_result, grids=(TETRAHEDRON_MESH,)),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False, result_kind='table',
                summary='Lets the selected domain faces slide in their plane only (also a symmetry plane).',
                description='Normal displacement 0 on outer faces (u_x on x faces, u_y on y faces, u_z on z faces). '
                            f'{_SUPPORT_TEXT}',
                apply=_apply_roller, result=_support_result, grids=(TETRAHEDRON_MESH,)),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary', result_kind='table',
                params=tuple(_time_displacement(axis) for axis in _AXES),
                summary='Moves the selected faces by a given (possibly time-dependent) displacement.',
                description='Prescribed u_x, u_y and / or u_z (empty = free; expressions of time t evaluated at the '
                            'end of each step, stationary: ramped over load_steps at t = 0). A later support on the '
                            f'same component wins. {_SUPPORT_TEXT}',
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
                            'the end of each step. Several add.',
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
    FeatureType('rigid_contact', 'Rigid contact (plane)', 'boundary_condition', 'boundary', result_kind='table',
                params=(*(_plane_param(f'point_{axis}', 0.0, f'Plane point {axis}',
                                       'A point of the rigid plane at t = 0.', f'Point on the plane, {axis}.')
                          for axis in _AXES),
                        *(_plane_param(f'normal_{axis}', 1.0 if axis == 'z' else 0.0, f'Normal {axis}',
                                       'Plane normal pointing towards the solid (normalised).',
                                       f'Normal of the plane, towards the solid, {axis}.') for axis in _AXES),
                        *(_time_param(f'motion_{axis}', f'Plane motion {axis}', 'm', 0.0,
                                      f'Rigid translation of the plane along {axis} (may use t; stationary: ramped '
                                      'over load_steps).', f'How far the plane has moved along {axis}.')
                          for axis in _AXES),
                        Param('method', 'choice', 'penalty', label='Method', choices=CONTACT_METHODS,
                              choice_labels=(('penalty', 'Penalty'), ('augmented_lagrangian', 'Augmented Lagrangian')),
                              help='penalty: p = eps <-g> (penetration p / eps remains); augmented_lagrangian: Uzawa '
                                   'rounds p = <lambda - eps g> until the pressures settle (contact_iterations, '
                                   'contact_tolerance): the penetration vanishes.',
                              tip='How the no-penetration condition is enforced.'),
                        Param('penalty_factor', 'float', 100.0, label='Penalty factor', unit='1', min=0.0,
                              min_exclusive=True,
                              help='eps = penalty_factor x the largest youngs_modulus / the mean size (side of the '
                                   'equilateral triangle of the same area) of the contact faces at the node [Pa/m]. '
                                   'Larger: less penetration, harder Newton.',
                              tip='Stiffness of the contact penalty relative to the material.')),
                summary='Keeps the selected faces from passing through a rigid plane that may move (frictionless).',
                description='Frictionless contact of the selected outer faces / object interface faces with the '
                            'half-space behind a rigid plane through (point_x, point_y, point_z) + motion(t) with '
                            'normal (normal_x, normal_y, normal_z) towards the solid: gap g = (x - x_plane) . n at the '
                            'nodes of the deformed faces (lumped area weights: P1 A / 3 per corner, P2 A / 12 per '
                            'corner and A / 4 per edge node), pressure p = eps <-g> (penalty) or <lambda - eps g> '
                            '(augmented Lagrangian), traction p n on the solid. A solid held only by contact is '
                            "refused at assembly: hold or prescribe it elsewhere. Result 'table' [feature, F_x, F_y, "
                            'F_z, F_n, gap_min, pressure_max, contact_area] of the last solve (the force of the plane '
                            'on the solid, N; gap m; pressure Pa, the corner pressure recovered from the nodal '
                            'forces; contact_area the active lumped area, m^2) with the same extras.',
                apply=_apply_contact, result=_contact_result, validate=_validate_contact, grids=(TETRAHEDRON_MESH,)),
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
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=(TETRAHEDRON_MESH,)),
    safety_factor_feature((TETRAHEDRON_MESH,)),
    spring_support_feature(TETRAHEDRON_MESH, _AXES),
    elastic_layer_feature(TETRAHEDRON_MESH),
    cohesive_interface_feature(TETRAHEDRON_MESH),
    *fatigue_features(TETRAHEDRON_MESH, 3, nonlinear=True),
)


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
    issues.extend(material_issues(vctx, physics_spec, path, NONLINEAR_SOLID_3D_TYPE_NAME, element_name))
    issues.extend(derived_field_issues(vctx, physics_spec, ()))
    issues.extend(fatigue_issues(vctx, physics_spec))
    issues.extend(cg_solver_issues(vctx, physics_spec, path))
    time_integration = settings_values.get('time_integration')
    if vctx.study_type == TIME_DEPENDENT_STUDY and time_integration in DYNAMIC_INTEGRATIONS:
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            youngs = plain_value(properties.get('youngs_modulus'), vctx.parameters)
            rho = plain_value(properties.get('rho'), vctx.parameters)
            unset = properties.get('rho') is None or (rho is not None and rho <= 0.0)   # x, y, z values: the run checks
            if youngs is not None and youngs > 0.0 and unset:
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' has no density rho > 0: {time_integration} needs the "
                                    f'mass of every solid element of {physics_spec.name}'))
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        if time_integration != 'quasi_static':
            issues.append(Issue('info', path, f'time_integration {time_integration} is read only by a '
                                              f'{TIME_DEPENDENT_STUDY} study (this one solves a load-stepped '
                                              'equilibrium)'))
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
    return NonlinearSolid3DPhysics(
        ctx.domain, material_model=model, material_parameters=constants,
        discretization=values['discretization'], stepping=stepping, time_integration=values['time_integration'],
        time_step=values['time_step'], rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
        rayleigh_beta=values['rayleigh_beta'], load_steps=values['load_steps'], tolerance=values['tolerance'],
        max_iterations=values['max_iterations'], max_cuts=values['max_cuts'],
        contact_iterations=values['contact_iterations'], contact_tolerance=values['contact_tolerance'],
        linear_solver=ctx.solvers(physics_spec.name).get('linear'),
        reference_temperature=values['reference_temperature'],
        temperature_factors=factors)


# ---- estimates ----
def _counts(settings_values, mesh, spec) -> tuple:
    """(vector unknowns, vector entries, solid elements, quadrature points) of the solid share of the tetrahedron mesh
    estimate (definition3d._solid_fraction)."""
    order = element_order(settings_values)
    share = _solid_fraction(spec, mesh, settings_values)
    scalar_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = 3 * int(round(scalar_dofs * share))
    entries = int(round(3 * lagrange_entries_per_dof(mesh, order) * unknowns))
    elements = int(round(int(mesh.n_elements) * share))
    return unknowns, entries, elements, _POINTS_PER_ELEMENT[order] * elements


def _dynamic(context, settings_values) -> bool:
    return (context.spec.study.type == TIME_DEPENDENT_STUDY
            and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS)


def _memory_estimate(settings_values, mesh, context):
    """Host: the tangent pattern, its data and the free-dof copy, the block scatter slots of the element chunks, the
    point data of a Newton iteration (+ the full mass / damping copies of the dynamic schemes) and a host factor; a
    cuDSS factor (refreshed per Newton tangent) on the device."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    width = 3 * _NODES_PER_ELEMENT[order]
    host_items = [('nonlinear solid 3D: tangent pattern, data and free-dof copy (host CSR)',
                   3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('nonlinear solid 3D: element block scatter slots (host int32)',
                   INT32_BYTES * width * width * elements),
                  ('nonlinear solid 3D: quadrature-point data of a Newton iteration (host)', _POINT_BYTES * points)]
    host_items.extend(group_point_items(context.physics_spec, settings_values, FULL, points))
    if linear_elastic_only(context.physics_spec, settings_values):
        host_items.append(('nonlinear solid 3D: kept elastic stiffness values (host float64)',
                           FLOAT64_BYTES * entries))
    if _dynamic(context, settings_values):
        host_items.append(('nonlinear solid 3D: mass and damping matrices (host CSR)',
                           4 * FLOAT64_CSR_ENTRY_BYTES * entries))
    back_end = linear_back_end(context, unknowns)
    on_gpu = context.spec.solver_defaults.backend != 'cpu'
    fill = factor_fill(mesh, order, unknowns, 3, 3)
    run_items, transient_items, factors = linear_factor_items(unknowns, entries, back_end, on_gpu, fill,
                                                              refreshed=True)
    if back_end not in CUDSS_BACK_ENDS:
        host_items.extend(host_factor_items(back_end, 'SuperLU factor of the tangent (float64, heuristic)',
                                            int(_TET_FILL_FACTOR[order] * host_real_lu_bytes(unknowns, dimensions=3)),
                                            unknowns, entries, fill=fill))
    return MemoryEstimate.from_items(host_items=tuple(host_items), run_items=tuple(run_items),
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
    if linear_elastic_only(context.physics_spec, settings_values):
        ops += _tangent_ops(order, entries, elements, points)
    return te.TimeEstimate((te.TimeItem('stiffness, tangent pattern and reference state', 'setup', 1.0, 'exact', ops),))


def _time_estimate(settings_values, mesh, context):
    """Per increment _NEWTON_ITERATIONS_GUESS host assemblies and 'linear' tangent factorisations with one solve each, x
    _CONTACT_ROUNDS_GUESS when a contact runs rounds; linear_elastic: products of the kept K, without contact one solve
    per increment on the run's one factor. Stationary: load_steps increments, time_dependent: one per time_step
    (per_step). Step halvings are not counted."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    increments = 1.0 if stepping else float(settings_values.get('load_steps') or 1)
    elastic = linear_elastic_only(context.physics_spec, settings_values)
    linear = elastic and not _contact_features(context)   # NonlinearSolid3DPhysics._newton: the reuse key of one factor
    solves = increments * (1 if linear else _NEWTON_ITERATIONS_GUESS
                           * (_CONTACT_ROUNDS_GUESS if _contact_rounds(context) else 1))
    iterations = 2.0 * increments if linear else solves   # linear: the residual before and after its solve
    if elastic:
        iteration_ops = (te.HostStream(_ELASTIC_ENTRY_PASSES * FLOAT64_CSR_ENTRY_BYTES * entries),
                         te.PythonCalls(_POINT_CALLS))
    else:
        iteration_ops = _tangent_ops(order, entries, elements, points)
    items = (te.TimeItem('nonlinear solid 3D: Newton assembly (material model, internal force, tangent)', 'iteration',
                         iterations, 'guess', iteration_ops, per_step=stepping,
                         counter=('solvers', context.name, 'counters', 'newton_iterations')),)
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    return te.combine((te.TimeEstimate(items, dt_limit=dt_limit), context.solver_work(
        'linear', unknowns=float(unknowns), nnz=float(entries), value_bytes=FLOAT64_BYTES, dimensions=3,
        solves=solves, solves_kind='guess', factorizations=1.0 if linear else solves, factorizations_kind='guess',
        per_step=stepping, factorizations_per_step=stepping and not linear, factor_scale=_TET_LU_TIME_SCALE[order],
        solve_scale=_TET_LU_TIME_SCALE[order])))


def _steps_in_time(settings_values):
    return True


NONLINEAR_SOLID_3D = PhysicsType(
    name=NONLINEAR_SOLID_3D_TYPE_NAME,
    label='Nonlinear Solid Mechanics (3D)',
    default_instance_name='structure',
    group='structural',
    dimensions=(3,),
    summary='Large deformation, plasticity, creep, thermal expansion, contact with a rigid plane and dynamics with '
            'inertia of a 3D solid on a tetrahedron mesh.',
    description='3D nonlinear solid on tetrahedra, P1 / P2 (straight elements): a material law per domain (setting '
                'material_model for all, feature material_model for some: linear elastic, neo-Hookean, Mooney-Rivlin, '
                'J2 plasticity with isotropic and kinematic hardening, Norton / Garofalo creep, Anand viscoplasticity, '
                'Chaboche plasticity (Voce and Armstrong-Frederick hardening), viscoelasticity with temperature shift '
                'and cure, or published constants of a solder) on the full deformation gradient, thermal strain alpha '
                'dT and temperature factors of the yield stress, hardening and creep rate (temperature_change '
                'features, heat_solid_thermal_strain), total-Lagrangian Newton with the consistent tangent on one '
                'fixed sparse pattern and recursive halving of failed increments; '
                'frictionless contact of faces with rigid moving planes (penalty or augmented Lagrangian); '
                'stationary: load_steps increments; time_dependent: quasi-static steps (history, creep) or implicit '
                'dynamics with the consistent mass and Rayleigh damping (Newmark average acceleration, '
                'generalized-alpha). Outputs: u (nodal), v (dynamics), Cauchy stress, von Mises, principal stresses, '
                'pressure, strain (Green-Lagrange for the hyperelastic models, sym(F - I) otherwise; tensor shear '
                'components, thermal part included), the equivalent plastic / creep / inelastic strain, the inelastic '
                'work density int sigma : d eps_in (solid_average: its mean over domains; with kinematic hardening '
                'the stored part counts; viscoelastic: the energy its branches dissipate), the degree of cure and the '
                'temperature change per element. A coupled time_dependent run uses '
                'the temperature of the heat physics one step earlier (first order in the time step). No mean '
                'dilatation or mixed formulation: linear tetrahedra lock in plastic, creep and nearly incompressible '
                'deformation (quadratic is the default). Not here: friction, self-contact, follower loads, '
                'anisotropic elasticity, a youngs_modulus of the temperature, the heat of plastic work and curved (P2 '
                'geometry) elements (solid_mechanics_3d covers the linear small-strain studies, its '
                'geometric_nonlinearity the elastic large-deflection statics).',
    settings=_SETTINGS_3D,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM, *EXPANSION_PROPERTIES),
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, **EXPANSION_SCHEMA},
    source_slots=SOURCE_SLOT_DOCS,
    output_fields=(*FIELD_INFOS_3D.values(), *SAFETY_FIELD_INFOS.values(), *FATIGUE_FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    solver_roles={'linear': NONLINEAR_SOLID_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy assembly on both; the 'linear' factor on the run backend's direct solver
    create=with_interface_layers(_create),
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=with_fatigue_time(_time_estimate, TETRAHEDRON_MESH, 3, nonlinear=True),
    build_time_estimate=_build_time_estimate,
    steps_in_time=_steps_in_time,
    grids=(TETRAHEDRON_MESH,),
)


def _selftest_cases():
    from .selftests_nonlinear_solid3d import NONLINEAR_SOLID_3D_CASES
    from .selftests_stress_measures import NONLINEAR_STRESS_MEASURE_CASES_3D
    return NONLINEAR_SOLID_3D_CASES + NONLINEAR_STRESS_MEASURE_CASES_3D


def register(registry):
    """The nonlinear_solid_3d type and its self-test loader."""
    registry.register_physics(NONLINEAR_SOLID_3D)
    registry.register_selftests(_selftest_cases)
