"""Model-layer definition of the 'nonlinear_solid' physics type (nonlinear_solid.NonlinearSolidPhysics on triangle
meshes): settings (material model and its constants, time integration, Newton and contact controls), features
(supports, time-dependent prescribed displacements and loads, the contact features of definition_contact, probes),
validation, estimates and the self-test loader. Registered by definition.register (mechanics)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import FACES, FACES_3D, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate
from ...core.mirror import feature_mirror_faces
from ...core.monitors import probe_result
from ...fem.diffusion import active_dofs, lagrange_entries_per_dof
from ...fem.object_surfaces import selected_facets
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DIFFUSION_DIRECT_BACK_ENDS, DISCRETIZATION_PARAM,
                                         cudss_external, element_order, geometry_param, is_axisymmetric,
                                         merged_materials, own_mirror_face_conflicts, selected_material_data,
                                         uses_time, held_face_issues)
from ...model.expressions import Expression, evaluate_scalar
from ...model.schema import (LOAD_PATH_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             PhysicsType, SolverRole, feature_path)
from ...model.time_corners import feature_corners
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .constitutive import HYPERELASTIC, REDUCED
from .contact import CONTACT_TOLERANCE
from .definition_common import (CIJ_ONLY, DENSITY_PARAM, POINT_CONSTRAINT_FEATURE, POINT_HOLD_ADVICE,
                                STIFFNESS_TENSOR_PROPERTIES, SYMMETRY_FEATURE,
                                background_context, material_issues, model_mirror_issues, outer_faces,
                                plain_value,
                                solid_part, solid_scalar_dofs, solid_share, solid_study, support_conflicts,
                                support_result, symmetry_issues, union_masks, validate_solid_probe)
from .definition_contact import CONTACT_FEATURES, PAIR_FEATURES
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, factor_fill, host_factor_items,
                                   linear_factor_items)
from .definition_interface_layer import (SPRING_FEATURE, cohesive_interface_feature, elastic_layer_feature,
                                         spring_support_feature, with_interface_layers)
from .definition_material_laws import (EXPANSION_PROPERTIES, EXPANSION_SCHEMA, LAW_SETTINGS, annealing_items,
                                       constant_stiffness, law_assignment, law_issues, material_features,
                                       relaxation_items, sets_tensor, used_laws)
from .definition_methods import linear_back_end
from .definition_fatigue import fatigue_features, fatigue_issues, with_fatigue_time
from .definition_object_surfaces import CUT_TEXT, roller_cut_issues
from .definition_pressure_load import PRESSURE_FEATURE, pressure_load_feature
from .definition_reaction_history import with_reaction_history
from .definition_safety import derived_field_issues, safety_factor_feature
from .definition_dynamics import INITIAL_VALUES_FEATURE, equilibrium_start_issues, initial_values_feature
from .definition_load_path import LOAD_PATH_SCALES_PARAM
from .definition_out_of_plane import (AXIAL_FORCE_PARAM, BENDING_MOMENT_X_PARAM, BENDING_MOMENT_Y_PARAM, BENDING_PARAM,
                                      symmetry_bending_text)
from .definition_point_hold import hold_points, point_constraint_feature
from .definition_solid_load_path import (kept_step_items, path_and_snap_memory, path_time_items, shown_field_items,
                                         snap_time_items, solid_path_issues, switching_work, with_load_path)
from .definition_unset import solid_unset_values
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .materials import OPTIONAL_STIFFNESS_SCHEMA, OPTIONAL_STIFFNESS_SCHEMA_3D
from .generalized_plane_strain import BENDING_TERMS
from .nonlinear_solid import (DYNAMIC_INTEGRATIONS, ELEMENT_OUTPUTS, FIELD_INFOS, NODAL_OUTPUTS,
                              OUT_OF_PLANE_CONDITIONS, SOURCE_SLOTS, TIME_INTEGRATIONS, NonlinearSolidPhysics)
from .nonlinear_state import INITIAL_STATES, INITIAL_VALUES, STATIC_EQUILIBRIUM, published_fields
from .plate_shell_dynamics import RAYLEIGH_CONSEQUENCE
from .fatigue import FATIGUE_FIELD_INFOS
from .safety import SAFETY_FIELD_INFOS
from .solver import GENERALIZED_PLANE_STRAIN, PLANE_STRAIN
from .solver_common import SupportRegion

NONLINEAR_SOLID_TYPE_NAME = 'nonlinear_solid'
_SUPPORT_FEATURES = ('fixed', 'roller', SYMMETRY_FEATURE, 'displacement', SPRING_FEATURE, POINT_CONSTRAINT_FEATURE)
# features acting on selected outer faces: none may share a face with the solid's own symmetry feature
_FACE_FEATURES = ('fixed', 'roller', 'displacement', 'boundary_load', PRESSURE_FEATURE, SPRING_FEATURE,
                  *(feature.name for feature in CONTACT_FEATURES))
_NEWTON_ITERATIONS_GUESS = 4          # residual evaluations / tangent factorisations per increment (guess)
_POINTS_PER_ELEMENT = {(1, False): 3, (2, False): 6, (1, True): 12, (2, True): 12}   # fem.finite_strain rules
_POINT_BYTES = 1500                   # host bytes per quadrature point and Newton iteration (G, P, A, history; guess)
# host stream per point of one tangent and its ~2 residual evaluations (einsum / temporaries far below the stream rate;
# inferred from one P2 run of 94k points, two_cylinder_hertz_contact while it still assembled K per iteration)
_POINT_STREAM_BYTES = 60_000
_ELASTIC_ENTRY_PASSES = 5             # linear_elastic: CSR passes per iteration (2 K u, K + blocks copy, free-dof copy)
_POINT_CALLS = 120                    # numpy calls per Newton iteration (assembly + material model; guess)
_BUILD_ASSEMBLIES = 2                 # host COO assemblies of a build: the system's linear K, the tangent pattern
_FILL_FACTOR = 3.0                    # direct factor fill / work scale of the P1 / P2 vector operator (as the solid)
_CONTACT_ROUNDS_GUESS = 3             # Newton solves per increment when contacts run rounds (augmented, friction)
_PAIR_ROW_GUESS = 4                   # slave nodes of a contact pair ~ this x sqrt(mesh elements) (guess)
_PAIR_ROW_WIDTH = (22, 40)            # distinct dofs W of a pair's node rows, P1 / P2 (7 candidate masters; guess)

# 'linear' role: sparse_direct Cholesky of every Newton tangent (symmetric: consistent tangents of associative J2, the
# creep and Anand returns, the symmetrised one of Armstrong-Frederick hardening (inelastic_laws), hyperelastic
# potentials and the contact blocks, friction symmetrised; with a circle obstacle or a contact pair, or an overridden
# negative constant, the tangent is indefinite and the runtime factorises LDL^T); double on the gpu ('auto' = cudss: a
# Newton loop wants the exact tangent, unlike solid_mechanics' cudss_mixed static solves); host SuperLU on the cpu
NONLINEAR_SOLID_LINEAR_ROLE = SolverRole('spd', 'sparse_direct', precisions=('double',),
                                         setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                         auto_back_ends={TRIANGLE_MESH: 'cudss'}, direct_components=2)

_DYNAMIC_VISIBLE = (('time_integration', DYNAMIC_INTEGRATIONS),)

_SETTINGS = (
    geometry_param(
        'a cross-section (out_of_plane sets the z condition), forces per m of depth (N/m)',
        '(r, z) without torsion: u_r = u_x, u_z = u_y, hoop stretch 1 + u_r / r, integrals weighted by 2 pi r, so '
        'loads keep their units (Pa, N/m^3) and reactions / contact forces are whole rings in N; u_r = 0 is held on '
        'x_lo when x_lo lies on r = 0 (a hollow body drawn from r > 0 has no axis)',
        'forces are per metre of depth.', 'Forces and support reactions are those of the whole ring, in newtons.',
        axis_text='u_r = 0 is held there automatically when x_lo is at r = 0'),
    DISCRETIZATION_PARAM,
    *LAW_SETTINGS,
    Param('out_of_plane', 'choice', PLANE_STRAIN, label='Out-of-plane condition', choices=OUT_OF_PLANE_CONDITIONS,
          choice_labels=((PLANE_STRAIN, 'Plane strain (held ends)'),
                         (GENERALIZED_PLANE_STRAIN, 'Generalized plane strain (free ends)')),
          visible_if=(('geometry', ('planar',)),),
          help='Planar geometry only. plane_strain: F_zz = 1, a slice of a long body held at its ends; a temperature '
               'change then loads it along the depth with up to E alpha dT, which also drives yield and creep. '
               'generalized_plane_strain: F_zz - 1 = e0 + e1 x + e2 y over the drawn cross-section, one plane that '
               'stays plane: e0 set by axial_force (0 = free ends), e1 / e2 (setting bending) by bending_moment_x / '
               '_y, balanced in every Newton iteration with plastic, creep and thermal strain. Names and signs as in '
               'solid_mechanics. The strains are the field strain_zz. quasi_static and stationary only (no newmark / '
               'generalized_alpha, no load_path study).',
          tip='What happens along the depth of the drawing.\n\n'
              '- Plane strain: the ends are held, no stretching along the depth.\n'
              '- Generalized plane strain: the ends are free, so the whole slice stretches by one common amount and '
              'may bend. Suits heated or cooled long parts such as solder joints and waveguides.'),
    AXIAL_FORCE_PARAM, BENDING_PARAM, BENDING_MOMENT_X_PARAM, BENDING_MOMENT_Y_PARAM,
    Param('time_integration', 'choice', 'quasi_static', label='Time integration', choices=TIME_INTEGRATIONS,
          choice_labels=(('quasi_static', 'Quasi-static (no inertia)'), ('newmark', 'Newmark (average acceleration)'),
                         ('generalized_alpha', 'Generalized-alpha')),
          help='time_dependent study only (stationary: a load-stepped equilibrium). quasi_static: equilibrium at the '
               'end of every step (history and creep advance); where it ends inside a step, a strongly damped motion '
               'carries the body to the next one (snap-through, told with its moment). newmark: implicit dynamics with '
               'the consistent mass (rho > 0 on every solid element), average acceleration (gamma 1/2, beta 1/4: no '
               'numerical damping). '
               'generalized_alpha: Chung-Hulbert, second order, damping the highest frequencies by rho_infinity. '
               'Rayleigh damping C = rayleigh_alpha M + rayleigh_beta K0 (K0: the tangent at the reference state) in '
               'both dynamic schemes.',
          tip='Whether inertia counts in a time-dependent study, and which implicit scheme steps it.'),
    Param('time_step', 'float', 1e-3, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Step of a time_dependent study (dt_limit); halved recursively where Newton fails (max_cuts). '
               'Dynamics: resolve the shortest period of interest (~ 20 steps per period; the schemes are '
               'unconditionally stable).',
          tip='Time step of a time-dependent study.'),
    Param('rho_infinity', 'float', 0.8, label='Spectral radius at infinity', unit='1', min=0.0, max=1.0,
          visible_if=(('time_integration', ('generalized_alpha',)),),
          help='generalized_alpha rho_infinity: 1 = no numerical damping (the trapezoidal rule), 0 = the highest '
               'frequencies annihilated in one step.',
          tip='Numerical damping of the highest frequencies (1 none, 0 strongest).'),
    Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh mass coefficient', unit='1/s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          visible_if=_DYNAMIC_VISIBLE, help='alpha_M of C = alpha_M M + beta_K K0 (dynamics).',
          tip='Mass-proportional damping.'),
    Param('rayleigh_beta', 'float', 0.0, label='Rayleigh stiffness coefficient', unit='s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          visible_if=_DYNAMIC_VISIBLE,
          help='beta_K of C = alpha_M M + beta_K K0 (dynamics). K0 belongs to the undeformed shape, so it also brakes a '
               'hyperelastic body turned by a large angle a: its spin decays at a rate of about 4 beta_K E sin^2(a) / '
               '(rho r^2) (nu 0.3, more towards 0.5; r the radius of gyration); a warning tells when that counts. '
               'Remedy: a smaller beta_K, or 0 with generalized_alpha and rho_infinity < 1 against the vibrations '
               '(rayleigh_alpha brakes every motion).',
          tip='Stiffness-proportional damping; also brakes bodies that turn far.'),
    Param('load_steps', 'int', 1, label='Load steps', min=1, max=10000,
          help='Stationary study (and initial_state static_equilibrium): equal increments of every load, '
               'prescribed displacement and contact plane motion (path-dependent models follow the ramp). Each '
               'increment is halved recursively where Newton fails. A warning says when the body '
               'snapped inside an increment (load factor, size of the jump) or stands on an '
               'unstable equilibrium (hyperelastic laws); more steps cannot carry it over the end of an equilibrium, a '
               'load_path study can. In a sweep with continue_previous the ramp starts at the previous value.',
          tip='How many increments a stationary solve ramps the loads in.'),
    Param('tolerance', 'float', 1e-8, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Converged when |R_free| <= tolerance x max(|f_int|, |f_ext|, |f_contact|, |inertia|) over all dofs '
               '(and at least the solve\'s first |R_free|), or when an update moved no node by more than 1e-14 x the '
               'largest node coordinate (the residual is at its round-off floor, e.g. under stiff contact). It also '
               'decides how late a snap-through is found, because the forces nearly balance close to the end of an '
               'equilibrium: a bimetal disc snapped 2 K late at 1e-6, 0.03 K at 1e-8, below 0.001 K at 1e-10.',
          tip='Relative residual at which Newton stops.'),
    Param('max_iterations', 'int', 25, label='Newton iterations', min=1, max=1000,
          help='Newton iterations per increment before it is halved.', tip='Newton iterations per increment.'),
    Param('max_cuts', 'int', 6, label='Step halvings', min=0, max=40,
          help='Largest depth of recursive halving of a failed increment (load or time step); beyond it the solve '
               'fails with an error. At a limit point (snap-through, buckling, collapse) the error says so and names '
               'the load.', tip='How often a failed increment may be halved.'),
    Param('contact_iterations', 'int', 20, label='Contact iterations', min=1, max=1000,
          help='Contact rounds per increment (one Newton solve each): Uzawa updates of the augmented-Lagrangian '
               'pressures and updates of the frozen friction bound mu p; error when they still change by more than '
               'contact_tolerance.',
          tip='Rounds of the contact loop (augmented Lagrangian, friction).'),
    Param('contact_tolerance', 'float', CONTACT_TOLERANCE, label='Contact tolerance', unit='1', min=0.0,
          min_exclusive=True,
          help='Largest change of the contact pressures and friction tractions between rounds, relative to the '
               'largest pressure, that ends the rounds (friction: |F_t| / F_n of gross sliding is mu to about this).',
          tip='Relative pressure change at which the contact loop stops.'),
    LOAD_PATH_SCALES_PARAM,
    Param('initial_state', 'choice', INITIAL_VALUES, label='Initial state', choices=INITIAL_STATES,
          choice_labels=((INITIAL_VALUES, 'Initial values (rest unless set)'),
                         (STATIC_EQUILIBRIUM, 'Static equilibrium of the start loads')),
          visible_if=_DYNAMIC_VISIBLE,
          help='time_dependent study with inertia. initial_values: displacement and velocity from the initial_values '
               'features, 0 elsewhere (the undeformed body at rest). A load, a pressure, a prescribed displacement or '
               'a temperature that is already there at t = 0 then acts as a shock and the body swings about its '
               'equilibrium (a warning says so). static_equilibrium: first the static equilibrium under every input '
               'at t = 0 (loads, held values, temperature and swelling of features and couplings), ramped over '
               'load_steps increments as in a stationary study, snap-through reported; then the motion starts from '
               'there, at rest or with the velocity of the initial_values features (no initial displacement then). '
               'Creep has not acted yet and viscoelastic laws are relaxed. A sample of the probes at t = 0 shows it.',
          tip='How the body starts moving: undeformed, so that a load or heat already there hits it suddenly, or in '
              'balance with everything that acts at the start.'),
)

_RHO_PARAM = replace(
    DENSITY_PARAM,
    help='Mass density (consistent mass). nonlinear_solid reads it in its dynamic time integrations only (newmark, '
         'generalized_alpha), where every solid element needs rho > 0. Typical: steel 7850, aluminium 2700.',
    tip='Mass density, used by the dynamic time integrations.')


SOURCE_SLOT_DOCS = {
    'temperature_rise': ('K', 'Coupled temperature above the stress-free state (heat_solid_thermal_strain: heat T - '
                              'T0), one value per element, added to the temperature_change features'),
    'swelling_strain': ('1', 'Coupled isotropic free swelling strain (moisture_solid_swelling), one value per element, '
                             'added to the thermal strain'),
}
if tuple(SOURCE_SLOT_DOCS) != SOURCE_SLOTS:
    raise AssertionError('SOURCE_SLOT_DOCS must describe nonlinear_solid.SOURCE_SLOTS')


# ---- runtime helpers ----
def _time_function(ctx, value):
    """None, or a callable t -> float of a resolved feature value (an expression of t evaluated at any t: implicit
    steps need end-of-step values, so features do not use follow_time)."""
    if value is None:
        return None
    if uses_time(value):
        namespace = dict(ctx.parameters)

        def at(t):
            namespace['t'] = float(t)
            return evaluate_scalar(value, namespace)
        return at
    number = ctx.eval_scalar(value) if isinstance(value, (str, Expression)) else float(value)
    return lambda t: number


def _support(solver, feature_spec, mask):
    return solver.register_support(SupportRegion(feature_spec.name, mask))


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    return _support(solver, feature_spec, solver.hold_edges(selected_facets(ctx, solver, selection), 0.0, 0.0))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces)."""
    masks = [solver.hold_edges(solver.system.face_edges(face), **({'u_x': 0.0} if face in ('x_lo', 'x_hi')
                                                                    else {'u_y': 0.0}))
             for face in selection.outer_faces]
    return _support(solver, feature_spec, union_masks(masks))


def _apply_point_constraint(ctx, solver, feature_spec, values, selection):
    return hold_points(ctx, solver, feature_spec, selection,
                       lambda nodes: solver.hold_nodes(nodes, *(_time_function(ctx, values[f'u_{axis}'])
                                                                for axis in ('x', 'y'))))[0]


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    return _support(solver, feature_spec, solver.hold_edges(selected_facets(ctx, solver, selection),
                                                    _time_function(ctx, values['u_x']),
                                                    _time_function(ctx, values['u_y'])))


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, ('x', 'y'), solver.force_unit)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_traction(selected_facets(ctx, solver, selection), _time_function(ctx, values['t_x']),
                        _time_function(ctx, values['t_y']))


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    solver.add_body_force(ctx.domain_mask(selection.entities), _time_function(ctx, values['f_x']),
                          _time_function(ctx, values['f_y']))


def _generalized(settings_values) -> bool:
    return (settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN
            and not is_axisymmetric(settings_values))


def _keeps_stiffness(physics_spec, settings_values) -> bool:
    """The runtime keeps one K (constant_stiffness): generalized plane strain needs the point stresses every
    iteration."""
    return constant_stiffness(physics_spec, settings_values) and not _generalized(settings_values)


def _validate_displacement(vctx, physics_spec, feature_spec, values):
    if values.get('u_x') is None and values.get('u_y') is None:
        return [Issue('error', feature_path(physics_spec, feature_spec), 'displacement holds nothing: set u_x and / or '
                                                                          'u_y')]
    return []


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry of both nonlinear solids: the shared solid rules (definition_common.symmetry_issues)."""
    volumetric = vctx.spec.is_3d
    names = tuple(OPTIONAL_STIFFNESS_SCHEMA_3D if volumetric else OPTIONAL_STIFFNESS_SCHEMA)
    params = vctx.registry.physics_type(physics_spec.type).settings
    issues = symmetry_issues(vctx, physics_spec, feature_spec, params, FACES_3D if volumetric else FACES, names)
    if not volumetric:
        text = symmetry_bending_text(vctx.values(params, physics_spec.settings) or {},
                                     outer_faces(vctx, feature_spec, FACES))
        if text:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec), text))
    return issues


def mirror_rules(vctx, physics_spec, path, faces, axisymmetric=False) -> list:
    """Physics-level rules of the supports and mirror planes of a nonlinear solid (both types): no other face feature
    on its own symmetry faces, no two supports at different values, no load on a fixed one, the model's mirror planes
    held, Rollers cutting an object that is loaded or held."""
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)
    return [*own_mirror_face_conflicts(vctx, physics_spec, _FACE_FEATURES, own_mirrors),
            *support_conflicts(vctx, physics_spec, path),
            *held_face_issues(vctx, physics_spec, ('fixed',), ('boundary_load', PRESSURE_FEATURE, SPRING_FEATURE),
                              'the displacement'),
            *model_mirror_issues(vctx, physics_spec, path, faces, axis_held=axisymmetric),
            *roller_cut_issues(vctx, physics_spec, axisymmetric)]


def symmetry_feature(grid, apply, result, support_text) -> FeatureType:
    """The symmetry FeatureType of a nonlinear solid on mesh kind `grid`; apply, result: those of the type's roller."""
    return FeatureType(
        SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False, result_kind='table',
        summary='Makes the selected domain faces mirror planes, so only half (or a quarter) of a structure that is the '
                'same on both sides of them needs to be drawn.',
        description='Even mirror plane on outer faces: held as by a Roller (normal displacement 0, tangential free) '
                    'and a model mirror plane (core.mirror). Fields unfold across it (Unfold mirror planes, '
                    'Results.field(unfold=True)): the normal displacement and velocity and the shear components with '
                    'one index along the normal flip, everything else keeps; field derived values reaching the plane '
                    'add the signed image. Loads, supports, springs, pressures and contacts on objects leave out the '
                    'part of the outline on the plane. Every load, obstacle and body of the drawn part has its mirror '
                    'image, so an obstacle must be symmetric about the plane where it meets it; contact with the '
                    'mirror image itself is not seen: a rigid_contact plane on the mirror plane stops the body there. '
                    'Draw a small gap between such a surface and the plane: what touches the plane as drawn is held on '
                    'it, joined to its image. Results the solid reports itself are those of the drawn part: support '
                    'reactions (this one: the normal force across the plane), contact, spring and pressure forces and '
                    'areas, volume_change. Errors: another face feature of this solid on the same face, a crystal that '
                    'changes under the reflection, x_lo / x_hi of geometry axisymmetric (the axis needs no feature), a '
                    'polar domain, another physics with mirror bc settings (EM) that does not mirror the face, '
                    'parity_sectors. Warning: a uniform body force '
                    f'normal to the plane (its image points the other way). {support_text}',
        apply=apply, result=result, validate=_validate_symmetry, grids=(grid,))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.register_probe(feature_spec.name,
                                 solver.add_node_probe(ctx.point_node(selection.objects[0]), values['component']))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=FIELD_INFOS[probe.field_component].unit)


def _time_param(name, label, unit, default, help_text, tip):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


def _time_displacement(name, axis):
    return Param(name, 'float', None, label=f'Displacement {axis}', unit='m', optional=True, time_dependent=True,
                 help='Prescribed displacement component (may use t [s]); empty leaves it free.',
                 tip=f'Displacement along {axis} (may vary with time t); empty leaves this direction free.')


_SUPPORT_TEXT = ("Result 'table' [feature, F_x, F_y] (extras F_x, F_y): the force the support exerts on the solid at "
                 'the end of the last solve (internal minus external and contact forces, with dynamics the inertia '
                 'and damping forces, summed over its held dofs), N/m per m of depth, N axisymmetric.')
FIELD_PLACE_TEXT = (
    'Every field is a function of the material point: values are stored and shown at its place in the undeformed body, '
    'also where a material expression of another physics reads them (structure_u_x, one value per element). A physics '
    'that lives in the space the body moves through (a gap, a gas, light) needs the moved mesh instead: '
    'solid_moving_mesh hands the displacement on and moving_mesh_deformation solves on the deformed mesh, right at any '
    'displacement as long as the mesh does not fold; electrostatic_solid_force returns the force.')
_FEATURES = with_load_path((
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                point_advice=POINT_HOLD_ADVICE,
                summary='Clamps the selected edges: they cannot move.',
                description='u_x = u_y = 0 on every dof of the selected outer faces / object outlines. '
                            f'{CUT_TEXT} {_SUPPORT_TEXT}',
                apply=_apply_fixed, result=_support_result, grids=(TRIANGLE_MESH,)),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False, result_kind='table',
                summary='Lets the selected domain edges slide along themselves only. For a mirror-symmetric '
                        'model use Symmetry, which holds the same and unfolds the results.',
                description=f'Normal displacement 0 on outer faces (u_x on x faces, u_y on y faces). {_SUPPORT_TEXT}',
                apply=_apply_roller, result=_support_result, grids=(TRIANGLE_MESH,)),
    symmetry_feature(TRIANGLE_MESH, _apply_roller, _support_result, _SUPPORT_TEXT),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary',
                result_kind='table', point_advice=POINT_HOLD_ADVICE,
                params=(_time_displacement('u_x', 'x'), _time_displacement('u_y', 'y')),
                summary='Moves the selected edges by a given (possibly time-dependent) displacement.',
                description='Prescribed u_x and / or u_y (empty = free; expressions of time t evaluated at the end of '
                            'each step, stationary: ramped over load_steps at t = 0). Two supports holding a '
                            f'component at different values are refused. {CUT_TEXT} {_SUPPORT_TEXT}',
                apply=_apply_displacement, result=_support_result, validate=_validate_displacement,
                grids=(TRIANGLE_MESH,)),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=(_time_param('t_x', 'Traction x', 'Pa', 0.0, 'Nominal traction along +x (may use t).',
                                    'Force per reference area along x.'),
                        _time_param('t_y', 'Traction y', 'Pa', -1e6, 'Nominal traction along +y (may use t).',
                                    'Force per reference area along y.')),
                summary='Applies a force per area on the selected edges, constant in direction (a dead load).',
                description='Nominal traction (t_x, t_y) per reference length (axisymmetric: ring area) in model axes, '
                            'fixed direction at any deformation; expressions of t evaluated at the end of each step. '
                            f'Several add. {CUT_TEXT}',
                apply=_apply_boundary_load, grids=(TRIANGLE_MESH,)),
    FeatureType('body_force', 'Body force', 'domain_condition', 'domain',
                params=(_time_param('f_x', 'Body force x', 'N/m^3', 0.0, 'Along +x per reference volume (may use t).',
                                    'Force per volume along x.'),
                        _time_param('f_y', 'Body force y', 'N/m^3', 0.0, 'Along +y per reference volume (may use t); '
                                    'gravity is -rho g.', 'Force per volume along y.')),
                summary='Applies a force per volume on the selected domains, such as gravity.',
                description='Body force per reference volume on the selected elements (void elements drop it); '
                            'expressions of t evaluated at the end of each step. Several add.',
                apply=_apply_body_force, grids=(TRIANGLE_MESH,)),
    pressure_load_feature(TRIANGLE_MESH),
    *CONTACT_FEATURES,
    *material_features(TRIANGLE_MESH, FIELD_INFOS, ELEMENT_OUTPUTS),
    FeatureType('solid_probe', 'Solid probe', 'probe', 'point',
                params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=tuple(FIELD_INFOS),
                              choice_labels=tuple((name, info.label) for name, info in FIELD_INFOS.items()),
                              help='Sampled field (element fields: the mean over the solid elements at the node, on a '
                                   'material outline those of the side of larger magnitude, with a warning).',
                              tip='Quantity recorded at the point.'),),
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records a displacement, velocity, stress or strain at a point.',
                description='Samples one output at the point node after the stationary solve (t = 0) or every time '
                            'step (t = end of the step).',
                apply=_apply_probe, result=_probe_result, validate=validate_solid_probe, grids=(TRIANGLE_MESH,)),
    safety_factor_feature((TRIANGLE_MESH,)),
    spring_support_feature(TRIANGLE_MESH, ('x', 'y')),
    elastic_layer_feature(TRIANGLE_MESH),
    cohesive_interface_feature(TRIANGLE_MESH),
    *fatigue_features(TRIANGLE_MESH, 2, nonlinear=True),
    initial_values_feature((TRIANGLE_MESH,), 'xy'),
    point_constraint_feature(TRIANGLE_MESH, (_time_displacement('u_x', 'x'), _time_displacement('u_y', 'y')),
                             _apply_point_constraint, _support_result, _SUPPORT_TEXT),
), TRIANGLE_MESH, 'N per m of depth, axisymmetric N of the whole ring, F_x the sum of the radial forces')
_FEATURES = with_reaction_history(_FEATURES, _support_result, (TRIANGLE_MESH,))


# ---- validation ----
def start_issues(vctx, physics_spec, settings_values) -> list:
    """Of both nonlinear solids: initial_values features outside a run with inertia, an initial displacement beside
    static_equilibrium."""
    if vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS:
        return equilibrium_start_issues(physics_spec, settings_values)
    return [Issue('error', feature_path(physics_spec, feature),
                  f'initial_values needs time_integration {" or ".join(DYNAMIC_INTEGRATIONS)} in a '
                  f'{TIME_DEPENDENT_STUDY} study: a body without inertia follows its loads at once')
            for feature in physics_spec.features if feature.enabled and feature.type == INITIAL_VALUES_FEATURE]


def _validate(vctx, physics_spec, settings_values):
    """Supports, stiff materials, densities of the dynamic schemes, settings a study does not read."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    issues = []
    if not any(feature.enabled and feature.type in _SUPPORT_FEATURES for feature in physics_spec.features):
        issues.append(Issue('error', path, 'no support (fixed, roller, displacement or spring): the solid can move as a '
                                           'rigid body (contact alone does not hold it at assembly)'))
    element_name = f"{settings_values.get('discretization', 'quadratic')} triangle"
    issues.extend(material_issues(vctx, physics_spec, path, NONLINEAR_SOLID_TYPE_NAME, element_name,
                                  tensor=CIJ_ONLY))
    issues.extend(mirror_rules(vctx, physics_spec, path, FACES, is_axisymmetric(settings_values)))
    issues.extend(derived_field_issues(vctx, physics_spec, ()))
    issues.extend(fatigue_issues(vctx, physics_spec))
    issues.extend(solid_path_issues(vctx, physics_spec, settings_values))
    time_integration = settings_values.get('time_integration')
    if vctx.study_type == TIME_DEPENDENT_STUDY and time_integration in DYNAMIC_INTEGRATIONS:
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            stiffness = [plain_value(properties.get(name), vctx.parameters) for name in ('youngs_modulus', 'c11')]
            rho = plain_value(properties.get('rho'), vctx.parameters)
            unset = properties.get('rho') is None or (rho is not None and rho <= 0.0)   # x, y values: the run checks
            if unset and any(value is not None and value > 0.0 for value in stiffness):
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' has no density rho > 0: {time_integration} needs the "
                                    f'mass of every solid element of {physics_spec.name}'))
    if _generalized(settings_values):
        if vctx.study_type == LOAD_PATH_STUDY:
            issues.append(Issue('error', path, f'a {LOAD_PATH_STUDY} study follows out_of_plane {PLANE_STRAIN} only'))
        elif vctx.study_type == TIME_DEPENDENT_STUDY and time_integration in DYNAMIC_INTEGRATIONS:
            issues.append(Issue('error', path, f'{GENERALIZED_PLANE_STRAIN} has no inertia along the depth: set '
                                               f'time_integration quasi_static, or out_of_plane {PLANE_STRAIN}'))
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        if time_integration != 'quasi_static':
            issues.append(Issue('info', path, f'time_integration {time_integration} is read only by a '
                                              f'{TIME_DEPENDENT_STUDY} study (this one solves a load-stepped '
                                              'equilibrium)'))
    issues.extend(start_issues(vctx, physics_spec, settings_values))
    issues.extend(law_issues(vctx, physics_spec, settings_values, path))
    finite = sorted({model for model, _, _ in used_laws(physics_spec, settings_values) if model in HYPERELASTIC})
    if finite and element_order(settings_values) == 1:
        issues.append(Issue('info', path, f'{", ".join(finite)} on linear (P1) triangles locks in nearly '
                                          'incompressible deformation; quadratic is more accurate'))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    """NonlinearSolidPhysics with the build's 'linear' sparse_direct runtime; stepping in a time_dependent study (a
    background physics of StudySpec.solved_physics solves stationary)."""
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    model, constants, factors = law_assignment(values, ctx.parameters)
    solver = NonlinearSolidPhysics(
        ctx.domain, material_model=model, material_parameters=constants,
        geometry=values['geometry'], discretization=values['discretization'], stepping=stepping,
        time_integration=values['time_integration'], time_step=values['time_step'],
        rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
        rayleigh_beta=values['rayleigh_beta'], load_steps=values['load_steps'], tolerance=values['tolerance'],
        max_iterations=values['max_iterations'], max_cuts=values['max_cuts'],
        contact_iterations=values['contact_iterations'], contact_tolerance=values['contact_tolerance'],
        linear_solver=ctx.solvers(physics_spec.name).get('linear'),
        reference_temperature=values['reference_temperature'],
        temperature_factors=factors, load_path_scales=values['load_path_scales'],
        initial_state=values['initial_state'], out_of_plane=values['out_of_plane'],
        axial_force=values['axial_force'], bending=values['bending'], bending_moment_x=values['bending_moment_x'],
        bending_moment_y=values['bending_moment_y'])
    solver.corner_times = feature_corners(physics_spec, ctx.parameters) if stepping else ()
    return solver


# ---- estimates ----
def _counts(settings_values, mesh, spec) -> tuple:
    """(vector unknowns, vector entries, solid elements, quadrature points) of the stiff materials' share of the mesh
    estimate (definition_common.solid_share; the void around a body carries no dofs)."""
    order = element_order(settings_values)
    share = solid_share(spec, mesh, settings_values)
    unknowns = 2 * solid_scalar_dofs(spec, mesh, settings_values)
    entries = int(round(2 * lagrange_entries_per_dof(mesh, order) * unknowns))
    elements = active_dofs(mesh.n_elements, share)
    return unknowns, entries, elements, _POINTS_PER_ELEMENT[(order, is_axisymmetric(settings_values))] * elements


def _stepping(context, settings_values) -> bool:
    return context.spec.study.type == TIME_DEPENDENT_STUDY


def start_increments(context, settings_values) -> float:
    """Load steps of the static equilibrium a run with inertia starts from (0: none)."""
    if (_stepping(context, settings_values) and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS
            and settings_values.get('initial_state') == STATIC_EQUILIBRIUM):
        return float(settings_values.get('load_steps') or 1)
    return 0.0


def _contact_features(context) -> list:
    """Enabled contact features (rigid_contact, contact_pair, self_contact) of the estimated physics."""
    names = {feature.name for feature in CONTACT_FEATURES}
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type in names]


def _contact_rounds(context) -> bool:
    """True when a contact runs rounds of Newton solves (augmented Lagrangian or friction)."""
    return any(feature.params.get('method') == 'augmented_lagrangian'
               or (plain_value(feature.params.get('friction_coefficient'), context.parameters) or 0.0) > 0.0
               for feature in _contact_features(context))


def group_point_items(spec, physics_spec, settings_values, columns, points) -> list:
    """Host items of the per-group copies of F, P, A and the stress (`columns` F columns) of a solid with several
    material laws or c_ij beside isotropic domains (one group runs without them) and of the branch stresses of
    viscoelastic ones and the reference state of annealing."""
    laws = used_laws(physics_spec, settings_values)
    items = relaxation_items(laws, points) + annealing_items(laws, points)
    crystals = [sets_tensor(properties) for _, properties, _ in selected_material_data(spec)]
    if len(laws) > 1 or len(set(crystals)) > 1:
        items.append(('nonlinear solid: point data gathered per material law (host)',
                      FLOAT64_BYTES * (2 * columns + columns * columns + 9) * points))
    return items


def _memory_estimate(settings_values, mesh, context):
    """Host: the tangent pattern, its data and the free-dof copy (+ the kept K of linear_elastic, the mass / damping
    copies of the dynamic schemes), the point data, per contact pair its node-row slots (~_PAIR_ROW_GUESS
    sqrt(n_elements) slave nodes of W^2 entries) and a host factor; a cuDSS factor (refreshed per Newton tangent) on
    the device."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, _, points = _counts(settings_values, mesh, context.spec)
    dynamic = (_stepping(context, settings_values)
               and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS)
    host_items = [('nonlinear solid: tangent pattern, data and free-dof copy (host CSR)',
                   3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('nonlinear solid: quadrature-point data of a Newton iteration (host)', _POINT_BYTES * points)]
    host_items.extend(group_point_items(context.spec, context.physics_spec, settings_values, REDUCED, points))
    if _keeps_stiffness(context.physics_spec, settings_values):
        host_items.append(('nonlinear solid: kept elastic stiffness values (host float64)', FLOAT64_BYTES * entries))
    if dynamic:
        host_items.append(('nonlinear solid: mass and damping matrices (host CSR)',
                           4 * FLOAT64_CSR_ENTRY_BYTES * entries))
    width = _PAIR_ROW_WIDTH[order - 1]
    for feature in _contact_features(context):
        if feature.type in PAIR_FEATURES:
            rows = _PAIR_ROW_GUESS * math.sqrt(float(mesh.n_elements))
            host_items.append((f"nonlinear solid: contact pair '{feature.name}' node-row slots (host int32, guess)",
                               int(rows * width * width * INT32_BYTES)))
    fill = factor_fill(mesh, order, unknowns, 2, part=solid_part(context.spec, mesh, settings_values))
    host_items.extend(path_and_snap_memory('nonlinear solid', context, settings_values, unknowns, entries, points,
                                           REDUCED, fill))
    host_items.extend(kept_step_items('nonlinear solid', context, settings_values, unknowns, points, REDUCED))
    full_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    shown, handed = shown_field_items('nonlinear solid', context, int(mesh.n_elements), full_dofs,
                                      len(ELEMENT_OUTPUTS), len(NODAL_OUTPUTS))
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


def _time_estimate(settings_values, mesh, context):
    """Per increment _NEWTON_ITERATIONS_GUESS host assemblies (linear_elastic: products and copies of the kept K) and
    'linear' tangent factorisations with one solve each, x _CONTACT_ROUNDS_GUESS when a contact runs rounds; a contact
    pair: a new pattern and cuDSS plan per increment. Stationary: load_steps increments, time_dependent: one per
    time_step (per_step). Step halvings and the contact kinematics are not counted."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    stepping = _stepping(context, settings_values)
    increments = 1.0 if stepping else float(settings_values.get('load_steps') or 1)
    iterations = increments * _NEWTON_ITERATIONS_GUESS * (_CONTACT_ROUNDS_GUESS if _contact_rounds(context) else 1)
    elastic = _keeps_stiffness(context.physics_spec, settings_values)
    iteration_bytes = (_ELASTIC_ENTRY_PASSES * FLOAT64_CSR_ENTRY_BYTES * entries if elastic
                       else _POINT_STREAM_BYTES * points + 2 * FLOAT64_BYTES * entries)
    items = [te.TimeItem('nonlinear solid: Newton assembly (material model, internal force, tangent)', 'iteration',
                         iterations, 'guess', (te.HostStream(iteration_bytes), te.PythonCalls(_POINT_CALLS)),
                         per_step=stepping, counter=('solvers', context.name, 'counters', 'newton_iterations'))]
    pairs = any(feature.type in PAIR_FEATURES for feature in _contact_features(context))
    if pairs:   # changed candidates at the start of an increment (the first pattern is built with the model)
        block_entries = (6 * order) ** 2 * elements
        rebuild_bytes = (FEM_ASSEMBLY_BYTES_PER_COO * block_entries
                         + (_POINT_STREAM_BYTES * points if elastic else 0))
        items.append(te.TimeItem('nonlinear solid: tangent pattern of changed contact candidates', 'setup', increments,
                                 'guess', (te.HostStream(rebuild_bytes), te.PythonCalls(FEM_ASSEMBLY_CALLS)),
                                 per_step=stepping))
    ramp = start_increments(context, settings_values)   # of the equilibrium a run with inertia starts from
    if ramp:
        items.append(replace(items[0], label='nonlinear solid: Newton assembly of the start equilibrium',
                             count=ramp * iterations, per_step=False, counter=()))
    items.extend(snap_time_items('nonlinear solid', context, settings_values, unknowns, ramp or increments, 2,
                                 _FILL_FACTOR, stepping and not ramp))
    items.extend(path_time_items('nonlinear solid', context, unknowns, items[0].ops, 2, _FILL_FACTOR))
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    linear = dict(unknowns=float(unknowns), nnz=float(entries), value_bytes=FLOAT64_BYTES, dimensions=2,
                  solves_kind='guess', factorizations_kind='guess', factor_scale=_FILL_FACTOR,
                  solve_scale=_FILL_FACTOR)
    # generalized plane strain: one more back substitution per free term and iteration (axial_strain.py)
    solves = 1 + (len(BENDING_TERMS[settings_values.get('bending') or 'xy']) if _generalized(settings_values) else 0)
    work = [context.solver_work('linear', solves=iterations * solves, factorizations=iterations, per_step=stepping,
                                factorizations_per_step=stepping, plans=increments if pairs else 1.0,
                                plans_per_step=stepping and pairs, **linear)]
    if ramp:
        work.append(context.solver_work('linear', solves=ramp * iterations * solves, factorizations=ramp * iterations,
                                        plans=0.0, **linear))
    return te.combine((te.TimeEstimate(tuple(items), dt_limit=dt_limit, not_estimated=switching_work(context)), *work))


def _build_time_estimate(settings_values, mesh, context, shapes):
    """The build's _assemble: _BUILD_ASSEMBLIES host COO assemblies and, linear_elastic, the kept K's one tangent."""
    _, _, elements, points = _counts(settings_values, mesh, context.spec)
    block_entries = (6 * element_order(settings_values)) ** 2 * elements
    stream_bytes = _BUILD_ASSEMBLIES * FEM_ASSEMBLY_BYTES_PER_COO * block_entries
    if _keeps_stiffness(context.physics_spec, settings_values):
        stream_bytes += _POINT_STREAM_BYTES * points
    ops = (te.HostStream(stream_bytes), te.PythonCalls(_BUILD_ASSEMBLIES * FEM_ASSEMBLY_CALLS + _POINT_CALLS))
    return te.TimeEstimate((te.TimeItem('stiffness, tangent pattern and reference state', 'setup', 1.0, 'exact', ops),))


def _steps_in_time(settings_values):
    return True


NONLINEAR_SOLID = PhysicsType(
    name=NONLINEAR_SOLID_TYPE_NAME,
    label='Nonlinear Solid Mechanics (2D)',
    default_instance_name='structure',
    group='structural',
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Large deformation, plasticity, creep, thermal expansion, contact with friction (rigid obstacles, other '
            'bodies) and dynamics with inertia of a 2D solid (plane strain or axisymmetric) on a triangle mesh.',
    description='2D nonlinear solid (plane strain, generalized plane strain (out_of_plane: free ends, axial force and '
                'moments) or axisymmetric (r, z)) on triangles, P1 / P2: a material law per '
                'domain (setting material_model for all, feature material_model for some: linear elastic '
                '(isotropic, or a crystal by its c_ij entries), '
                'neo-Hookean, Mooney-Rivlin, J2 plasticity with isotropic and kinematic hardening, Norton / Garofalo '
                'creep, Anand viscoplasticity, Chaboche plasticity (Voce and Armstrong-Frederick hardening), '
                'viscoelasticity with temperature shift and cure, or published constants of a solder), thermal strain '
                'alpha dT and temperature factors of the stiffness, '
                'yield stress, hardening and creep rate (temperature_change '
                'features, heat_solid_thermal_strain), total-Lagrangian Newton with the consistent tangent on one '
                'fixed sparse pattern and recursive halving of failed increments; contact '
                '(penalty or augmented Lagrangian, optional Coulomb friction) with rigid moving planes, discs and '
                'bores (rigid_contact) and between bodies of the physics (contact_pair: mortar, bodies apart by a '
                'void clearance; self_contact: an outline against itself); pressure that follows the deformed surface (pressure_load); stationary: load_steps '
                'increments, snap-through reported with its load; load_path: the whole path over the loads or the '
                'temperature through limit points, unstable states included (linear elastic and hyperelastic laws, no '
                'contact); a sweep with continue_previous starts every value from the state of the one before and so '
                'shows hysteresis; time_dependent: quasi-static steps (history, creep) or implicit dynamics with the '
                'consistent mass and Rayleigh damping (Newmark average acceleration, generalized-alpha). Outputs: '
                'u (nodal), v (dynamics), Cauchy stress, von Mises, '
                'principal stresses, pressure, strain (Green-Lagrange for the hyperelastic models, sym(F - I) '
                'otherwise; thermal part included), the equivalent plastic / creep / inelastic strain, the inelastic '
                'work density int sigma : d eps_in (solid_average: its mean over domains; with kinematic hardening '
                'the stored part counts; viscoelastic: the energy its branches dissipate), the degree of cure and the '
                'temperature change per element; fatigue life '
                '(cycle_fatigue, stress_fatigue, history_fatigue). ' + FIELD_PLACE_TEXT + ' A coupled time_dependent '
                'run uses '
                'the temperature of the heat physics one step earlier (first order in the time step; a quasi_static '
                'run ends with its last step taken again up to the final temperature); the coupling '
                'solid_heat_inelastic_work returns the heat of the inelastic work. Not here: plane '
                'stress, polygon obstacles, anisotropic elasticity of the inelastic and '
                'hyperelastic laws (solid_mechanics covers the linear small-strain '
                'studies, its geometric_nonlinearity the elastic large-deflection statics).',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM, *EXPANSION_PROPERTIES,
                         *STIFFNESS_TENSOR_PROPERTIES),
    unset_values=solid_unset_values(_FEATURES, linear=False),
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, **EXPANSION_SCHEMA},
    optional_material_schema=dict(OPTIONAL_STIFFNESS_SCHEMA),
    source_slots=SOURCE_SLOT_DOCS,
    state_fields=published_fields(FIELD_INFOS.values()),
    output_fields=(*FIELD_INFOS.values(), *SAFETY_FIELD_INFOS.values(), *FATIGUE_FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, LOAD_PATH_STUDY),
    continues_sweep=True,
    default_study={'type': STATIONARY_STUDY},
    solver_roles={'linear': NONLINEAR_SOLID_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy assembly on both; the 'linear' factor on the run backend's direct solver
    create=with_interface_layers(_create),
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=with_fatigue_time(_time_estimate, TRIANGLE_MESH, 2, nonlinear=True),
    build_time_estimate=_build_time_estimate,
    steps_in_time=_steps_in_time,
    meets_corners=True,
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_contact import CONTACT_CASES
    from .selftests_contact_cuts import CONTACT_CUT_CASES
    from .selftests_self_contact import SELF_CONTACT_CASES
    from .selftests_fatigue import FATIGUE_CASES
    from .selftests_inelastic_laws import INELASTIC_LAW_CASES
    from .selftests_nonlinear_materials import NONLINEAR_MATERIAL_CASES
    from .selftests_nonlinear_solid import NONLINEAR_SOLID_CASES
    from .selftests_nonlinear_thermal import NONLINEAR_THERMAL_CASES
    from .selftests_pressure_load import PRESSURE_LOAD_CASES
    from .selftests_stress_measures import NONLINEAR_STRESS_MEASURE_CASES
    from .selftests_thermal_timing import THERMAL_TIMING_CASES
    from .selftests_viscoelastic_time import VISCOELASTIC_TIME_CASES
    return (NONLINEAR_SOLID_CASES + CONTACT_CASES + SELF_CONTACT_CASES + NONLINEAR_THERMAL_CASES
            + NONLINEAR_STRESS_MEASURE_CASES + INELASTIC_LAW_CASES + FATIGUE_CASES + VISCOELASTIC_TIME_CASES
            + PRESSURE_LOAD_CASES + NONLINEAR_MATERIAL_CASES + CONTACT_CUT_CASES + THERMAL_TIMING_CASES)


def register(registry):
    """The nonlinear_solid type and its self-test loader, then nonlinear_solid_3d (definition_nonlinear_solid3d)."""
    registry.register_physics(NONLINEAR_SOLID)
    registry.register_selftests(_selftest_cases)
    from .definition_nonlinear_solid3d import register as register_3d   # lazy: it imports this module
    register_3d(registry)
