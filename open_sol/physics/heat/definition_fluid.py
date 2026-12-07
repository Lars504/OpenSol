"""Physics type heat_fluid (Heat Transfer in Fluids): heat's features, validators and renderer on HeatFluidPhysics
(solver_fluid.py), plus the velocity feature; registered by definition.register (heat's definition module)."""
from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, host_lu_bytes
from ...model.definition_helpers import face_conflicts, held_object_conflicts, is_axisymmetric
from ...model.definition_diffusion_design import DESIGN_FEATURE, OBJECTIVE_FEATURE
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_3D_LIMIT_UNKNOWNS, SPLU_LIMIT_UNKNOWNS
from . import definition as heat
from .boundaries import HeatBoundaryConfig
from .materials import THERMAL_SCHEMA
from .renderer import HeatRenderer
from .solver_fluid import STABILIZATIONS, HeatFluidPhysics

HEAT_FLUID_TYPE_NAME = 'heat_fluid'
VELOCITY_FEATURE = 'velocity'
VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'   # = coupling/definitions_heat_fluid.VELOCITY_COUPLING (not imported)
# heat features without a heat_fluid counterpart: the noise monitors (thermal_noise study) and the adjoint design
_EXCLUDED_FEATURES = frozenset({'thermorefractive_noise', 'particle_noise', DESIGN_FEATURE, OBJECTIVE_FEATURE})
_KEPT_SETTINGS = ('time_mode', 'T0', 'time_step')

_SETTINGS = tuple(param for param in heat._SETTINGS if param.name in _KEPT_SETTINGS) + (
    Param('stabilization', 'choice', 'exponential_fitting', label='Convection scheme', choices=STABILIZATIONS,
          choice_labels=(('exponential_fitting', 'Exponential fitting'), ('upwind', 'Upwind')),
          help='Face flux of the convection rho cp u . grad T. exponential_fitting: Scharfetter-Gummel / '
               'Allen-Southwell '
               'weights B(Pe) of the face Peclet number Pe = rho cp u_n d / k (exact nodal values for 1D constant '
               'coefficients, central for Pe -> 0, upwind for |Pe| -> inf; no oscillations at any Pe). upwind: '
               'the first-order upwind cell (numerical diffusion rho cp |u| dx / 2).',
          tip='How the heat carried by the flow is discretised.\n\n'
              '- Exponential fitting: accurate at any flow speed, no wiggles (recommended).\n'
              '- Upwind: robust but smears temperature fronts along the flow.'),)
heat.SETTINGS_BY_TYPE[HEAT_FLUID_TYPE_NAME] = _SETTINGS


def _apply_velocity(ctx, solver, feature_spec, values, selection):
    """Velocity of the selected cells (HeatFluidPhysics.set_velocity: u_x, u_y, 3D also u_z)."""
    names = ('u_x', 'u_y', 'u_z')[:solver.system.dimensions]
    solver.set_velocity(ctx.domain_mask(selection.entities), [values[name] for name in names])
    return None


def _validate_velocity(vctx, physics_spec, feature_spec, values):
    """Error for u_z != 0 in a 2D model (planar flow), warning when a coupling replaces the velocity anyway."""
    issues = []
    path = feature_path(physics_spec, feature_spec)
    if (values is not None and not vctx.spec.is_3d and isinstance(values['u_z'], (int, float))
            and values['u_z'] != 0.0):
        issues.append(Issue('error', path, 'u_z needs a 3D model: a 2D heat_fluid model convects in the xy plane '
                                           'only (set u_z = 0)'))
    if any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == physics_spec.name
           for coupling in vctx.spec.couplings):
        issues.append(Issue('warning', path, f'a {VELOCITY_COUPLING} coupling into this physics replaces the '
                                             'velocity of every cell at each transfer: this feature only sets the '
                                             'velocity before the first one'))
    return issues


def _velocity_param(name, axis):
    return Param(name, 'float', 0.0, label=f'Velocity {axis}', unit='m/s', field_dependent=True,
                 help=f'{axis} component of the fluid velocity on the selected cells; x, y (3D: z) allowed.',
                 tip=f'Speed of the fluid along {axis}.')


VELOCITY_FEATURE_TYPE = FeatureType(
    VELOCITY_FEATURE, 'Fluid velocity', 'domain_condition', 'domain',
    params=(_velocity_param('u_x', 'x'), _velocity_param('u_y', 'y'), _velocity_param('u_z', 'z')),
    summary='Prescribes the velocity of the fluid that carries the heat in the selected domains.',
    description='Cell velocity u [m/s] of the selected cells, which then convect heat (where rho cp > 0): rho cp u . '
                'grad T with the physics stabilization, faces between two flowing cells and outer faces with a held '
                'temperature (heat enters with the face T where u points inward). A later feature wins on shared '
                'cells; a fluid_heat_fluid_velocity coupling replaces every cell at each transfer. Not divergence-'
                'checked: the advective form stays exact for uniform T, but energy is conserved only to the '
                'discrete divergence of u.',
    apply=_apply_velocity, validate=_validate_velocity, grids=(TENSOR_MESH,))

_FEATURES = tuple(feature for feature in heat._FEATURES if feature.name not in _EXCLUDED_FEATURES) + (
    VELOCITY_FEATURE_TYPE,)


def _create(ctx, physics_spec, values):
    """HeatFluidPhysics on ctx.domain (insulated faces until features apply); every study but time_dependent forces
    steady mode."""
    time_mode = values['time_mode'] if ctx.study_type == TIME_DEPENDENT_STUDY else 'stationary'
    time_step = values['time_step'] if time_mode == 'transient' else float('inf')
    return HeatFluidPhysics(ctx.domain, bcs=HeatBoundaryConfig(), T0=values['T0'], time_mode=time_mode,
                            time_step=time_step, stabilization=values['stabilization'])


def _steps_in_time(settings_values):
    return settings_values['time_mode'] == 'transient'


def _window_cells(vctx):
    """Cells of the model's mesh estimate (window and PML: an upper bound of the window), None when unknown."""
    mesh = getattr(vctx, 'mesh', None)
    return None if mesh is None else int(mesh.n_cells)


def _validate(vctx, physics_spec, settings_values):
    """heat's rules that apply (anchor, cadence, face and held conflicts, 3D rules) plus: planar Cartesian / 3D
    Cartesian only, the host SuperLU size limit, an info without any velocity source."""
    path = ('physics', physics_spec.name)
    issues = []
    time_mode = heat._time_mode(vctx, physics_spec, settings_values)
    steady = heat._is_steady(vctx.study_type, time_mode)
    if time_mode == 'transient' and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, "time_mode 'transient' is ignored outside a time-dependent study: heat_fluid "
                                          'is solved as a steady state'))
    if steady and not heat._has_anchor(vctx, physics_spec):
        issues.append(Issue('error', path, 'a steady heat_fluid solve needs a temperature anchor: add a Temperature '
                                           'or Convection boundary condition or a Fixed temperature (domain) (the '
                                           'convection alone does not fix the temperature level)'))
    if vctx.spec.domain.coordinates != 'cartesian' or is_axisymmetric(settings_values):
        issues.append(Issue('error', path, 'heat_fluid needs a planar Cartesian 2D or a Cartesian 3D model (the '
                                           'convection has no axisymmetric or polar form)'))
    issues.extend(heat._cadence_issues(vctx, physics_spec, settings_values or {}, steady, path))
    issues.extend(face_conflicts(vctx, physics_spec, heat._BOUNDARY_FEATURES, path))
    issues.extend(held_object_conflicts(vctx, physics_spec, heat._HELD_FEATURES, heat._PERIMETER_FEATURES, path))
    if vctx.spec.is_3d:
        issues.extend(heat._three_d_issues(vctx, physics_spec, settings_values, path))
    cells = _window_cells(vctx)
    limit = SPLU_3D_LIMIT_UNKNOWNS if vctx.spec.is_3d else SPLU_LIMIT_UNKNOWNS
    if cells is not None and cells > limit:
        issues.append(Issue('error', path, f'{cells:,} cells exceed the {limit:,} cells host SuperLU factorises for '
                                           'heat_fluid (the nonsymmetric convection-diffusion system has no iterative '
                                           'solver yet): coarsen the mesh'))
    has_velocity = any(feature.enabled and feature.type == VELOCITY_FEATURE for feature in physics_spec.features)
    coupled = any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == physics_spec.name
                  for coupling in vctx.spec.couplings)
    if not (has_velocity or coupled):
        issues.append(Issue('info', path, f'no velocity feature and no {VELOCITY_COUPLING} coupling: nothing moves, '
                                          'heat_fluid solves plain conduction'))
    return issues


def _memory_estimate(settings_values, mesh, context):
    """T, Q, Q_ext and the velocity (float32 per axis, a bool) on the full grid; the float64 window CSR (7-point in 3D,
    5 in 2D, plus a copy for the convection sum) and the host SuperLU factor (core.memory_estimate.host_lu_bytes,
    complex128 heuristics: conservative for the real factor)."""
    cells = int(mesh.n_cells)
    dimensions = 3 if context.spec.is_3d else 2
    stencil = 2 * dimensions + 1
    return MemoryEstimate.from_items(
        items=(('T, Q, Q_ext and velocity (float32)', (3 + dimensions) * FLOAT32_BYTES * cells + cells),
               ('heat_fluid system vectors (float64)', 6 * FLOAT64_BYTES * cells)),
        host_items=(('heat_fluid CSR and convection sum (host)', 2 * stencil * cells * (FLOAT64_BYTES + 4)),
                    ('heat_fluid SuperLU factor (host)', host_lu_bytes(cells, dimensions))))


HEAT_FLUID_PHYSICS = PhysicsType(
    name=HEAT_FLUID_TYPE_NAME,
    label='Heat Transfer in Fluids',
    default_instance_name='heat_fluid',
    family='heat',
    dimensions=(1, 2, 3),
    group='heat',
    summary='Heat conduction and convection by a moving fluid (a given velocity or a laminar flow), steady or in time.',
    description='Heat (the heat physics: its boundary, domain, radiation and phase-change features, probes and '
                'outputs on tensor meshes) plus the implicit convection rho cp u . grad T of a cell velocity u: the '
                'velocity feature, or laminar_flow through the fluid_heat_fluid_velocity coupling (which replaces it '
                'at each transfer; the flow is read, never changed). Advective form with face fluxes between flowing '
                'cells (rho cp > 0 and a velocity given), stabilised by exponential fitting (default) or upwinding; '
                'outer faces bring heat in only where a temperature is held, other outer faces are zero-gradient '
                'outlets. Finite volumes on the rise T - T0, float64, one host SuperLU factor per assembly (any '
                'velocity change re-assembles), planar Cartesian 2D (per unit z length) or Cartesian 3D. No '
                'axisymmetric / polar grids, conformal boundaries, thermal_noise or optimization studies, and no '
                'heat_balance record (the advective form conserves energy only to the discrete div u). Heat-source '
                'couplings (em_heat_joule, ...) target heat only.',
    settings=_SETTINGS,
    features=_FEATURES,
    grids=(TENSOR_MESH,),
    material_properties=heat._MATERIAL_PROPERTIES,
    material_schema=THERMAL_SCHEMA,
    state_fields=heat._STATE_FIELDS,
    output_fields=tuple(HeatRenderer.field_infos.values()),
    source_slots={'volumetric_power': ('W/m^3', 'Field Q: each transfer replaces it.'),
                  'velocity': ('m/s', 'Velocity per axis and the flowing cells: each fluid_heat_fluid_velocity '
                                      'transfer replaces them (and re-assembles).')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate,
    memory_estimate=_memory_estimate,
)
