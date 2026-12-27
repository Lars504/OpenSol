"""Model-layer definition of the 'nonlinear_solid' physics type (nonlinear_solid.NonlinearSolidPhysics on triangle
meshes): settings (material model and its constants, time integration, Newton and contact controls), features
(supports, time-dependent prescribed displacements and loads, the contact features of definition_contact, probes),
validation, estimates and the self-test loader. Registered by definition.register (mechanics)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import (FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate,
                                     host_real_lu_bytes)
from ...core.monitors import probe_result
from ...fem.diffusion import active_dofs, lagrange_entries_per_dof
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DIFFUSION_DIRECT_BACK_ENDS, DISCRETIZATION_PARAM,
                                         cudss_external, element_order, geometry_param, is_axisymmetric,
                                         merged_materials, uses_time, validate_points_inside)
from ...model.expressions import Expression, evaluate_scalar
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             SolverRole, feature_path)
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .constitutive import CREEP, HYPERELASTIC, MODELS
from .definition_common import (DENSITY_PARAM, background_context, material_issues, plain_value,
                                solid_study, support_result, union_masks)
from .definition_contact import CONTACT_FEATURES
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, factor_fill,
                                   finite_strain_device_items, finite_strain_iteration_ops, host_factor_items,
                                   linear_factor_items)
from .definition_methods import linear_back_end
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .nonlinear_solid import DYNAMIC_INTEGRATIONS, FIELD_INFOS, TIME_INTEGRATIONS, NonlinearSolidPhysics
from .solver_common import SupportRegion

NONLINEAR_SOLID_TYPE_NAME = 'nonlinear_solid'
_SUPPORT_FEATURES = ('fixed', 'roller', 'displacement')
_NEWTON_ITERATIONS_GUESS = 4          # residual evaluations / tangent factorisations per increment (guess)
_POINTS_PER_ELEMENT = {(1, False): 3, (2, False): 6, (1, True): 12, (2, True): 12}   # fem.finite_strain rules
_POINT_BYTES = 1500                   # host bytes per quadrature point and Newton iteration (G, P, A, history; guess)
_KERNEL_POINT_BYTES = 500             # as _POINT_BYTES on the device kernels: rule geometry, E, nu, the last read state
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
# creep return, hyperelastic potentials and the contact blocks, friction symmetrised; with a circle obstacle or a
# contact pair the tangent is indefinite and the runtime factorises LDL^T); double on the gpu ('auto' = cudss: a Newton
# loop wants the exact tangent, unlike solid_mechanics' cudss_mixed static solves); host SuperLU on the cpu
NONLINEAR_SOLID_LINEAR_ROLE = SolverRole('spd', 'sparse_direct', precisions=('double',),
                                         setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                         auto_back_ends={TRIANGLE_MESH: 'cudss'}, direct_components=2)

_J2 = (('material_model', ('j2_plasticity',)),)
_MOONEY = (('material_model', ('mooney_rivlin',)),)
_CREEP_VISIBLE = (('material_model', CREEP),)
_DYNAMIC_VISIBLE = (('time_integration', DYNAMIC_INTEGRATIONS),)

_SETTINGS = (
    geometry_param(
        'plane strain cross-section (eps_zz = 0), forces per m of depth (N/m)',
        '(r, z) without torsion: u_r = u_x, u_z = u_y, hoop stretch 1 + u_r / r, integrals weighted by 2 pi r, so '
        'loads keep their units (Pa, N/m^3) and reactions / contact forces are whole rings in N; u_r = 0 is held on '
        'x_lo when x_lo lies on r = 0 (a hollow body drawn from r > 0 has no axis)',
        'forces are per metre of depth.', 'Forces and support reactions are those of the whole ring, in newtons.',
        axis_text='u_r = 0 is held there automatically when x_lo is at r = 0'),
    DISCRETIZATION_PARAM,
    Param('material_model', 'choice', 'linear_elastic', label='Material model', choices=MODELS,
          choice_labels=(('linear_elastic', 'Linear elastic'), ('neo_hookean', 'Neo-Hookean (compressible)'),
                         ('mooney_rivlin', 'Mooney-Rivlin'), ('j2_plasticity', 'J2 plasticity'),
                         ('norton_creep', 'Norton creep'), ('garofalo_creep', 'Garofalo creep')),
          help='One model for every solid element of this physics. linear_elastic, j2_plasticity and the creep models '
               'are small strain (geometrically linear: eps = sym grad u, stress = sigma(eps)); neo_hookean (mu = G, '
               'lambda = K - 2G/3 of youngs_modulus / poisson_ratio: P = mu (F - F^-T) + lambda ln J F^-T) and '
               'mooney_rivlin (W = c10 (I1b - 3) + c01 (I2b - 3) + kappa / 2 (J - 1)^2, its own constants) are total '
               'Lagrangian at any strain. j2_plasticity: von Mises yield, linear isotropic and kinematic hardening, '
               'radial return with the consistent tangent (uniaxial: sigma = yield_stress + (H_iso + H_kin) eps_p). '
               'norton_creep: deviatoric creep rate A q^n (q von Mises), garofalo_creep: A sinh(q / sigma_ref)^n; '
               'backward Euler, creep only advances in a time_dependent study (stationary: the elastic response). '
               'youngs_modulus > 0 marks the solid elements in every model (and sets the contact penalty scale; '
               'elements of youngs_modulus 0 are void, e.g. the clearance between two contacting bodies).',
          tip='How the material responds: elastic, rubber-like at large strain, metal plasticity, or creep.'),
    Param('yield_stress', 'float', 250e6, label='Yield stress', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_J2, help='Initial uniaxial yield stress sigma_y (j2_plasticity).',
          tip='Uniaxial stress at which the material starts to yield.'),
    Param('isotropic_hardening', 'float', 0.0, label='Isotropic hardening modulus', unit='Pa', min=0.0,
          visible_if=_J2, help='H_iso: the yield stress grows by H_iso x equivalent plastic strain (j2_plasticity).',
          tip='How fast the yield stress grows with plastic strain.'),
    Param('kinematic_hardening', 'float', 0.0, label='Kinematic hardening modulus', unit='Pa', min=0.0,
          visible_if=_J2, help='H_kin: the yield surface centre (back stress) moves by 2/3 H_kin x the plastic strain '
                               'increment (Bauschinger effect; j2_plasticity).',
          tip='How far the yield surface shifts with plastic strain (reverse yielding sooner).'),
    Param('c10', 'float', 0.4e6, label='C10', unit='Pa', min=0.0, visible_if=_MOONEY,
          help='Mooney-Rivlin C10 (small-strain shear modulus 2 (c10 + c01)).', tip='First Mooney-Rivlin constant.'),
    Param('c01', 'float', 0.1e6, label='C01', unit='Pa', min=0.0, visible_if=_MOONEY,
          help='Mooney-Rivlin C01.', tip='Second Mooney-Rivlin constant.'),
    Param('kappa', 'float', 1e9, label='Bulk modulus', unit='Pa', min=0.0, min_exclusive=True, visible_if=_MOONEY,
          help='Mooney-Rivlin volumetric penalty kappa (U = kappa / 2 (J - 1)^2); >~ 1000 (c10 + c01) is nearly '
               'incompressible: P1 elements lock there, use quadratic.',
          tip='Resistance to volume change of the Mooney-Rivlin material.'),
    Param('creep_coefficient', 'float', 0.0, label='Creep coefficient', unit='1/(s Pa^n)', min=0.0,
          visible_if=_CREEP_VISIBLE,
          help='A of the creep rate: norton_creep A q^n [1/(s Pa^n)], garofalo_creep A sinh(q / sigma_ref)^n [1/s].',
          tip='Scale of the creep strain rate.'),
    Param('creep_exponent', 'float', 1.0, label='Creep exponent', unit='1', min=1.0, visible_if=_CREEP_VISIBLE,
          help='n of the creep rate (>= 1).', tip='Stress exponent of the creep rate.'),
    Param('creep_reference_stress', 'float', 100e6, label='Creep reference stress', unit='Pa', min=0.0,
          min_exclusive=True, visible_if=(('material_model', ('garofalo_creep',)),),
          help='sigma_ref of garofalo_creep.', tip='Stress scale of the Garofalo (sinh) creep law.'),
    Param('time_integration', 'choice', 'quasi_static', label='Time integration', choices=TIME_INTEGRATIONS,
          choice_labels=(('quasi_static', 'Quasi-static (no inertia)'), ('newmark', 'Newmark (average acceleration)'),
                         ('generalized_alpha', 'Generalized-alpha')),
          help='time_dependent study only (stationary: a load-stepped equilibrium). quasi_static: equilibrium at the '
               'end of every step (history and creep advance). newmark: implicit dynamics with the consistent mass '
               '(rho > 0 on every solid element), average acceleration (gamma 1/2, beta 1/4: no numerical damping). '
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
    Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh mass coefficient', unit='1/s', min=0.0,
          visible_if=_DYNAMIC_VISIBLE, help='alpha_M of C = alpha_M M + beta_K K0 (dynamics).',
          tip='Mass-proportional damping.'),
    Param('rayleigh_beta', 'float', 0.0, label='Rayleigh stiffness coefficient', unit='s', min=0.0,
          visible_if=_DYNAMIC_VISIBLE, help='beta_K of C = alpha_M M + beta_K K0 (dynamics).',
          tip='Stiffness-proportional damping.'),
    Param('load_steps', 'int', 1, label='Load steps', min=1, max=10000,
          help='Stationary study: equal increments of every load, prescribed displacement and contact plane motion '
               '(path-dependent models follow the ramp). Each increment is halved recursively where Newton fails.',
          tip='How many increments a stationary solve ramps the loads in.'),
    Param('tolerance', 'float', 1e-8, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Converged when |R_free| <= tolerance x max(|f_int|, |f_ext|, |f_contact|, |inertia|) over all dofs '
               '(and at least the solve\'s first |R_free|), or when an update moved no node by more than 1e-14 x the '
               'largest node coordinate (the residual is at its round-off floor, e.g. under stiff contact).',
          tip='Relative residual at which Newton stops.'),
    Param('max_iterations', 'int', 25, label='Newton iterations', min=1, max=1000,
          help='Newton iterations per increment before it is halved.', tip='Newton iterations per increment.'),
    Param('max_cuts', 'int', 6, label='Step halvings', min=0, max=40,
          help='Largest depth of recursive halving of a failed increment (load or time step); beyond it the solve '
               'fails with an error.', tip='How often a failed increment may be halved.'),
    Param('contact_iterations', 'int', 20, label='Contact iterations', min=1, max=1000,
          help='Contact rounds per increment (one Newton solve each): Uzawa updates of the augmented-Lagrangian '
               'pressures and updates of the frozen friction bound mu p; error when they still change by more than '
               'contact_tolerance.',
          tip='Rounds of the contact loop (augmented Lagrangian, friction).'),
    Param('contact_tolerance', 'float', 1e-3, label='Contact tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Largest change of the contact pressures and friction tractions between rounds, relative to the '
               'largest pressure, that ends the rounds (friction: |F_t| / F_n of gross sliding is mu to about this).',
          tip='Relative pressure change at which the contact loop stops.'),
)

_RHO_PARAM = replace(
    DENSITY_PARAM,
    help='Mass density (consistent mass). nonlinear_solid reads it in its dynamic time integrations only (newmark, '
         'generalized_alpha), where every solid element needs rho > 0. Typical: steel 7850, aluminium 2700.',
    tip='Mass density, used by the dynamic time integrations.')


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


def _support(feature_spec, mask):
    return SupportRegion(feature_spec.name, mask)


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    return _support(feature_spec, solver.hold_edges(ctx.boundary_edges(feature_spec.selection), 0.0, 0.0))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces)."""
    masks = [solver.hold_edges(ctx.boundary_edges([face]), **({'u_x': 0.0} if face in ('x_lo', 'x_hi')
                                                               else {'u_y': 0.0}))
             for face in selection.outer_faces]
    return _support(feature_spec, union_masks(masks))


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    return _support(feature_spec, solver.hold_edges(ctx.boundary_edges(feature_spec.selection),
                                                    _time_function(ctx, values['u_x']),
                                                    _time_function(ctx, values['u_y'])))


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, ('x', 'y'), solver.force_unit)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_traction(ctx.boundary_edges(feature_spec.selection), _time_function(ctx, values['t_x']),
                        _time_function(ctx, values['t_y']))


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    solver.add_body_force(ctx.domain_mask(selection.entities), _time_function(ctx, values['f_x']),
                          _time_function(ctx, values['f_y']))


def _validate_displacement(vctx, physics_spec, feature_spec, values):
    if values.get('u_x') is None and values.get('u_y') is None:
        return [Issue('error', feature_path(physics_spec, feature_spec), 'displacement holds nothing: set u_x and / or '
                                                                          'u_y')]
    return []


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_node_probe(ctx.point_node(selection.objects[0]), values['component'])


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
_FEATURES = (
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                summary='Clamps the selected edges: they cannot move.',
                description=f'u_x = u_y = 0 on every dof of the selected outer faces / object outlines. {_SUPPORT_TEXT}',
                apply=_apply_fixed, result=_support_result, grids=(TRIANGLE_MESH,)),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False, result_kind='table',
                summary='Lets the selected domain edges slide along themselves only (also a symmetry plane).',
                description=f'Normal displacement 0 on outer faces (u_x on x faces, u_y on y faces). {_SUPPORT_TEXT}',
                apply=_apply_roller, result=_support_result, grids=(TRIANGLE_MESH,)),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary', result_kind='table',
                params=(_time_displacement('u_x', 'x'), _time_displacement('u_y', 'y')),
                summary='Moves the selected edges by a given (possibly time-dependent) displacement.',
                description='Prescribed u_x and / or u_y (empty = free; expressions of time t evaluated at the end of '
                            'each step, stationary: ramped over load_steps at t = 0). A later support on the same '
                            f'component wins. {_SUPPORT_TEXT}',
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
                            'Several add.',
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
    *CONTACT_FEATURES,
    FeatureType('solid_probe', 'Solid probe', 'probe', 'point',
                params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=tuple(FIELD_INFOS),
                              choice_labels=tuple((name, info.label) for name, info in FIELD_INFOS.items()),
                              help='Sampled field (element fields: the mean over the solid elements at the node).',
                              tip='Quantity recorded at the point.'),),
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records a displacement, velocity, stress or strain at a point.',
                description='Samples one output at the point node after the stationary solve (t = 0) or every time '
                            'step (t = end of the step).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
)


# ---- validation ----
def _validate(vctx, physics_spec, settings_values):
    """Supports, stiff materials, densities of the dynamic schemes, settings a study does not read."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    model = settings_values.get('material_model')
    issues = []
    if not any(feature.enabled and feature.type in _SUPPORT_FEATURES for feature in physics_spec.features):
        issues.append(Issue('error', path, 'no support (fixed, roller or displacement): the solid can move as a rigid '
                                           'body (contact alone does not hold it at assembly)'))
    element_name = f"{settings_values.get('discretization', 'quadratic')} triangle"
    issues.extend(material_issues(vctx, physics_spec, path, NONLINEAR_SOLID_TYPE_NAME, element_name))
    time_integration = settings_values.get('time_integration')
    if vctx.study_type == TIME_DEPENDENT_STUDY and time_integration in DYNAMIC_INTEGRATIONS:
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            youngs = plain_value(properties.get('youngs_modulus'), vctx.parameters)
            rho = plain_value(properties.get('rho'), vctx.parameters)
            unset = properties.get('rho') is None or (rho is not None and rho <= 0.0)   # x, y values: the run checks
            if youngs is not None and youngs > 0.0 and unset:
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' has no density rho > 0: {time_integration} needs the "
                                    f'mass of every solid element of {physics_spec.name}'))
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        if time_integration != 'quasi_static':
            issues.append(Issue('info', path, f'time_integration {time_integration} is read only by a '
                                              f'{TIME_DEPENDENT_STUDY} study (this one solves a load-stepped '
                                              'equilibrium)'))
        if model in CREEP:
            issues.append(Issue('info', path, f'{model}: creep advances only in a {TIME_DEPENDENT_STUDY} study; a '
                                              'stationary solve gives the elastic response'))
    if model == 'mooney_rivlin':
        issues.append(Issue('info', path, 'mooney_rivlin: its stress comes from c10, c01 and kappa; youngs_modulus '
                                          'only marks the solid elements and scales the contact penalty'))
    if model in HYPERELASTIC and element_order(settings_values) == 1:
        issues.append(Issue('info', path, f'{model} on linear (P1) triangles locks in nearly incompressible '
                                          'deformation; quadratic is more accurate'))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    """NonlinearSolidPhysics with the build's 'linear' sparse_direct runtime; stepping in a time_dependent study (a
    background physics of StudySpec.solved_physics solves stationary)."""
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    constants = {'yield_stress': values['yield_stress'], 'isotropic_hardening': values['isotropic_hardening'],
                 'kinematic_hardening': values['kinematic_hardening'], 'c10': values['c10'], 'c01': values['c01'],
                 'bulk_modulus': values['kappa'], 'creep_coefficient': values['creep_coefficient'],
                 'creep_exponent': values['creep_exponent'],
                 'creep_reference_stress': values['creep_reference_stress']}
    return NonlinearSolidPhysics(
        ctx.domain, material_model=values['material_model'], material_parameters=constants,
        geometry=values['geometry'], discretization=values['discretization'], stepping=stepping,
        time_integration=values['time_integration'], time_step=values['time_step'],
        rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
        rayleigh_beta=values['rayleigh_beta'], load_steps=values['load_steps'], tolerance=values['tolerance'],
        max_iterations=values['max_iterations'], max_cuts=values['max_cuts'],
        contact_iterations=values['contact_iterations'], contact_tolerance=values['contact_tolerance'],
        linear_solver=ctx.solvers(physics_spec.name).get('linear'))


# ---- estimates ----
def _counts(settings_values, mesh, spec) -> tuple:
    """(vector unknowns, vector entries, solid elements, quadrature points) of the stiff materials' share of the mesh
    estimate (definition3d._solid_fraction; the void around a body carries no dofs)."""
    from .definition3d import _solid_fraction
    order = element_order(settings_values)
    share = _solid_fraction(spec, mesh, settings_values)
    scalar_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    unknowns = 2 * active_dofs(scalar_dofs, share)
    entries = int(round(2 * lagrange_entries_per_dof(mesh, order) * unknowns))
    elements = active_dofs(mesh.n_elements, share)
    return unknowns, entries, elements, _POINTS_PER_ELEMENT[(order, is_axisymmetric(settings_values))] * elements


def _stepping(context, settings_values) -> bool:
    return context.spec.study.type == TIME_DEPENDENT_STUDY


def _contact_features(context) -> list:
    """Enabled contact features (rigid_contact, contact_pair) of the estimated physics."""
    names = {feature.name for feature in CONTACT_FEATURES}
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type in names]


def _contact_rounds(context) -> bool:
    """True when a contact runs rounds of Newton solves (augmented Lagrangian or friction)."""
    return any(feature.params.get('method') == 'augmented_lagrangian'
               or (plain_value(feature.params.get('friction_coefficient'), context.parameters) or 0.0) > 0.0
               for feature in _contact_features(context))


def _linear_elastic(settings_values) -> bool:
    """linear_elastic: the runtime keeps K and does no element work per iteration."""
    return settings_values.get('material_model', 'linear_elastic') == 'linear_elastic'


def _device_kernels(context, settings_values, back_end) -> bool:
    """The estimates' NonlinearSolidPhysics._uses_device_kernels (a cuDSS back end implies the gpu backend)."""
    return (back_end in CUDSS_BACK_ENDS and not _linear_elastic(settings_values)
            and all(feature.type != 'contact_pair' for feature in _contact_features(context)))


def _memory_estimate(settings_values, mesh, context):
    """Host: the tangent pattern, its data and the free-dof copy (+ the kept K of linear_elastic, the mass / damping
    copies of the dynamic schemes), the point data, per contact pair its node-row slots (~_PAIR_ROW_GUESS
    sqrt(n_elements) slave nodes of W^2 entries) and a host factor; on the device a cuDSS factor (refreshed per Newton
    tangent) and the element kernels (point states, tangent values)."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    back_end = linear_back_end(context, unknowns)
    kernels = _device_kernels(context, settings_values, back_end)
    dynamic = (_stepping(context, settings_values)
               and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS)
    host_items = [('nonlinear solid: tangent pattern, data and free-dof copy (host CSR)',
                   3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('nonlinear solid: quadrature-point data of a Newton iteration (host)',
                   (_KERNEL_POINT_BYTES if kernels else _POINT_BYTES) * points)]
    if _linear_elastic(settings_values):
        host_items.append(('nonlinear solid: kept elastic stiffness values (host float64)', FLOAT64_BYTES * entries))
    if dynamic:
        host_items.append(('nonlinear solid: mass and damping matrices (host CSR)',
                           4 * FLOAT64_CSR_ENTRY_BYTES * entries))
    width = _PAIR_ROW_WIDTH[order - 1]
    for feature in _contact_features(context):
        if feature.type == 'contact_pair':
            rows = _PAIR_ROW_GUESS * math.sqrt(float(mesh.n_elements))
            host_items.append((f"nonlinear solid: contact pair '{feature.name}' node-row slots (host int32, guess)",
                               int(rows * width * width * INT32_BYTES)))
    on_gpu = context.spec.solver_defaults.backend != 'cpu'
    fill = factor_fill(mesh, order, unknowns, 2, 2)
    run_items, transient_items, factors = linear_factor_items(unknowns, entries, back_end, on_gpu, fill,
                                                              refreshed=True)
    if kernels:
        run_items = [*run_items, *finite_strain_device_items(
            2, order, is_axisymmetric(settings_values), settings_values['material_model'], unknowns, entries, elements,
            points, dynamic)]
    if back_end not in CUDSS_BACK_ENDS:
        host_items.extend(host_factor_items(back_end, 'SuperLU factor of the tangent (float64, heuristic)',
                                            int(_FILL_FACTOR * host_real_lu_bytes(unknowns, 2)), unknowns, entries,
                                            fill=fill))
    return MemoryEstimate.from_items(host_items=tuple(host_items), run_items=tuple(run_items),
                                     transient_items=tuple(transient_items), **cudss_external(factors))


def _time_estimate(settings_values, mesh, context):
    """Per increment _NEWTON_ITERATIONS_GUESS assemblies (device kernels or host; linear_elastic: products and copies of
    the kept K) and 'linear' tangent factorisations with one solve each, x _CONTACT_ROUNDS_GUESS with contact rounds;
    a contact pair: a new pattern and cuDSS plan per increment. Stationary: load_steps increments, time_dependent: one
    per time_step (per_step). Step halvings and the contact kinematics are not counted."""
    context = background_context(context, context.physics_spec)
    order = element_order(settings_values)
    unknowns, entries, elements, points = _counts(settings_values, mesh, context.spec)
    stepping = _stepping(context, settings_values)
    increments = 1.0 if stepping else float(settings_values.get('load_steps') or 1)
    iterations = increments * _NEWTON_ITERATIONS_GUESS * (_CONTACT_ROUNDS_GUESS if _contact_rounds(context) else 1)
    elastic = _linear_elastic(settings_values)
    kernels = _device_kernels(context, settings_values, linear_back_end(context, unknowns))
    if kernels:
        iteration_ops = finite_strain_iteration_ops(2, order, is_axisymmetric(settings_values),
                                                    settings_values['material_model'], unknowns, entries, elements,
                                                    points)
    else:
        iteration_bytes = (_ELASTIC_ENTRY_PASSES * FLOAT64_CSR_ENTRY_BYTES * entries if elastic
                           else _POINT_STREAM_BYTES * points + 2 * FLOAT64_BYTES * entries)
        iteration_ops = (te.HostStream(iteration_bytes), te.PythonCalls(_POINT_CALLS))
    items = [te.TimeItem('nonlinear solid: Newton assembly (material model, internal force, tangent)', 'iteration',
                         iterations, 'guess', iteration_ops, per_step=stepping,
                         counter=('solvers', context.name, 'counters', 'newton_iterations'))]
    pairs = any(feature.type == 'contact_pair' for feature in _contact_features(context))
    if pairs:   # changed candidates at the start of an increment (the first pattern is built with the model)
        block_entries = (6 * order) ** 2 * elements
        rebuild_bytes = (FEM_ASSEMBLY_BYTES_PER_COO * block_entries
                         + (_POINT_STREAM_BYTES * points if elastic else 0))
        items.append(te.TimeItem('nonlinear solid: tangent pattern of changed contact candidates', 'setup', increments,
                                 'guess', (te.HostStream(rebuild_bytes), te.PythonCalls(FEM_ASSEMBLY_CALLS)),
                                 per_step=stepping))
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    return te.combine((te.TimeEstimate(tuple(items), dt_limit=dt_limit), context.solver_work(
        'linear', unknowns=float(unknowns), nnz=float(entries), value_bytes=FLOAT64_BYTES, dimensions=2,
        solves=iterations, solves_kind='guess', factorizations=iterations, factorizations_kind='guess',
        per_step=stepping, factorizations_per_step=stepping, device_values=kernels,
        plans=increments if pairs else 1.0, plans_per_step=stepping and pairs, factor_scale=_FILL_FACTOR,
        solve_scale=_FILL_FACTOR)))


def _build_time_estimate(settings_values, mesh, context, shapes):
    """The build's _assemble: _BUILD_ASSEMBLIES host COO assemblies and, linear_elastic, the kept K's one tangent."""
    _, _, elements, points = _counts(settings_values, mesh, context.spec)
    block_entries = (6 * element_order(settings_values)) ** 2 * elements
    stream_bytes = _BUILD_ASSEMBLIES * FEM_ASSEMBLY_BYTES_PER_COO * block_entries
    if _linear_elastic(settings_values):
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
    summary='Large deformation, plasticity, creep, contact with friction (rigid obstacles, other bodies) and dynamics '
            'with inertia of a 2D solid (plane strain or axisymmetric) on a triangle mesh.',
    description='2D nonlinear solid (plane strain or axisymmetric (r, z)) on triangles, P1 / P2: one material model '
                '(material_model: linear elastic, neo-Hookean, Mooney-Rivlin, J2 plasticity with isotropic and '
                'kinematic hardening, Norton / Garofalo creep), total-Lagrangian Newton with the consistent tangent '
                'on one fixed sparse pattern and recursive halving of failed increments; contact (penalty or '
                'augmented Lagrangian, optional Coulomb friction) with rigid moving planes, discs and bores '
                '(rigid_contact) and between bodies of the physics (contact_pair: mortar, bodies apart by a void '
                'clearance); stationary: load_steps increments; '
                'time_dependent: quasi-static steps (history, creep) or implicit dynamics with the consistent mass and '
                'Rayleigh damping (Newmark average acceleration, generalized-alpha). Outputs: u (nodal), v (dynamics), '
                'Cauchy stress, von Mises, pressure, strain (Green-Lagrange for the hyperelastic models, sym(F - I) '
                'otherwise) and the equivalent plastic / creep strain per element. Not here: plane stress, '
                'self-contact, polygon obstacles, follower loads, thermal strain and couplings (solid_mechanics covers the linear '
                'small-strain studies, its geometric_nonlinearity the elastic large-deflection statics).',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM),
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    solver_roles={'linear': NONLINEAR_SOLID_LINEAR_ROLE},
    # cpu: host numpy assembly; gpu: device element kernels with a cuDSS 'linear' factor (nonlinear_solid
    # NonlinearSolidPhysics._uses_device_kernels), else host numpy; the factor on the run backend's direct solver
    backends=('gpu', 'cpu'),
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=_build_time_estimate,
    steps_in_time=_steps_in_time,
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_contact import CONTACT_CASES
    from .selftests_finite_strain_kernels import FINITE_STRAIN_KERNEL_CASES
    from .selftests_nonlinear_solid import NONLINEAR_SOLID_CASES
    return NONLINEAR_SOLID_CASES + CONTACT_CASES + FINITE_STRAIN_KERNEL_CASES


def register(registry):
    """The nonlinear_solid type and its self-test loader, then nonlinear_solid_3d (definition_nonlinear_solid3d)."""
    registry.register_physics(NONLINEAR_SOLID)
    registry.register_selftests(_selftest_cases)
    from .definition_nonlinear_solid3d import register as register_3d   # lazy: it imports this module
    register_3d(registry)
