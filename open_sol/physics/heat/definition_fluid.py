"""Physics type heat_fluid (Heat Transfer in Fluids): heat's features, validators and renderer on HeatFluidPhysics
(solver_fluid.py, tensor meshes) and FEMHeatFluidPhysics[3D] (solver_fluid_fem.py, triangles / tetrahedra), plus the
velocity feature; registered by definition.register (heat's definition module)."""
from ...core.constants import FREE_MESH_KINDS, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine, host_real_lu_bytes
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...fem.diffusion import fem_diffusion_estimate
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...model.definition_helpers import (axisymmetric_issues, enabled_feature_entities, face_conflicts,
                                         held_object_conflicts, is_axisymmetric, mesh_kind_of, mirror_face_issues,
                                         own_mirror_face_conflicts, plain_number)
from ...model.definition_diffusion_design import DESIGN_FEATURE, OBJECTIVE_FEATURE
from ...model.geometry import bounding_box, domain_size_z, z_extent
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import SPLU_3D_LIMIT_UNKNOWNS, SPLU_LIMIT_UNKNOWNS
from . import definition as heat
from .boundaries import HeatBoundaryConfig
from .definition_thermal_network import NETWORK_FEATURES
from .materials import THERMAL_SCHEMA
from .renderer import HeatRenderer
from .solver_fluid import STABILIZATIONS, HeatFluidPhysics
from .solver_fluid_fem import FEMHeatFluidPhysics, FEMHeatFluidPhysics3D

HEAT_FLUID_TYPE_NAME = 'heat_fluid'
VELOCITY_FEATURE = 'velocity'
VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'   # = coupling/definitions_heat_fluid.VELOCITY_COUPLING (not imported)
# heat features without a heat_fluid counterpart: the noise monitors (thermal_noise study), the adjoint design and
# contact_layer (its dof copies are not wired into the convection operator),
# thermoelectric_junction (the thermoelectric couplings target heat only), the thermal networks (convection is not
# symmetric)
_EXCLUDED_FEATURES = frozenset({'thermorefractive_noise', 'particle_noise', DESIGN_FEATURE, OBJECTIVE_FEATURE,
                                heat.CONTACT_LAYER_FEATURE, heat.THERMOELECTRIC_JUNCTION_FEATURE,
                                *NETWORK_FEATURES})
_KEPT_SETTINGS = ('time_mode', 'T0', 'time_step', 'geometry', 'initial_state')
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
_COMPONENTS = ('u_x', 'u_y', 'u_z')

_SETTINGS = tuple(param for param in heat._SETTINGS if param.name in _KEPT_SETTINGS) + (
    Param('stabilization', 'choice', 'exponential_fitting', label='Convection scheme', choices=STABILIZATIONS,
          choice_labels=(('exponential_fitting', 'Exponential fitting'), ('upwind', 'Upwind')),
          help='Face flux of the convection rho cp u . grad T. exponential_fitting: Scharfetter-Gummel / '
               'Allen-Southwell '
               'weights B(Pe) of the face Peclet number Pe = rho cp u_n d / k (exact nodal values for 1D constant '
               'coefficients, central for Pe -> 0, upwind for |Pe| -> inf; no oscillations at any Pe); on triangles '
               'and tetrahedra the same weights along every element edge (edge-based exponential fitting on linear '
               'elements: exact at the nodes for uniform u and k without sources, monotone on Delaunay / non-obtuse '
               'meshes). upwind: the first-order upwind cell or edge (numerical diffusion rho cp |u| dx / 2).',
          tip='How the heat carried by the flow is discretised.\n\n'
              '- Exponential fitting: accurate at any flow speed, no wiggles (recommended).\n'
              '- Upwind: robust but smears temperature fronts along the flow.'),)
heat.SETTINGS_BY_TYPE[HEAT_FLUID_TYPE_NAME] = _SETTINGS


def _apply_velocity(ctx, solver, feature_spec, values, selection):
    """Velocity of the selected cells / elements (set_velocity: u_x, u_y, 3D also u_z; expressions of x, y, z
    evaluated at the cell centres / element centroids)."""
    mask = ctx.domain_mask(selection.entities)
    solver.set_velocity(mask, [ctx.eval_field(values[name], mask=mask)
                               for name in _COMPONENTS[:solver.velocity_axes]])
    return None


def _validate_velocity(vctx, physics_spec, feature_spec, values):
    """Error for u_z != 0 in a 2D model (planar flow), warning when a coupling replaces the velocity anyway."""
    issues = []
    path = feature_path(physics_spec, feature_spec)
    if (values is not None and not vctx.spec.is_3d and isinstance(values['u_z'], (int, float))
            and values['u_z'] != 0.0):
        issues.append(Issue('error', path, 'u_z needs a 3D model: a 2D heat_fluid model convects in the xy plane '
                                           'only (set u_z = 0; axisymmetric: u_x is u_r, u_y is u_z)'))
    if any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == physics_spec.name
           for coupling in vctx.spec.couplings):
        issues.append(Issue('warning', path, f'a {VELOCITY_COUPLING} coupling into this physics replaces the '
                                             'velocity of every cell at each transfer: this feature only sets the '
                                             'velocity before the first one'))
    return issues


def _reaches_face(vctx, entities, face) -> bool:
    """Whether a domain selection ('all' or drawn objects, by their bounding box) reaches the outer face."""
    if 'all' in entities:
        return True
    axis, sizes = 'xyz'.index(face[0]), vctx.domain_size
    if axis == 2:
        sizes = (*sizes[:2], domain_size_z(vctx.spec, vctx.parameters))
    margin = 1e-9 * sizes[axis]
    for name in entities:
        if name not in vctx.shapes:
            continue
        try:
            if axis == 2:
                low, high = z_extent(name, vctx.shapes)
            else:
                box = bounding_box(name, vctx.shapes)
                low, high = box[axis], box[axis + 2]
        except (KeyError, ValueError):   # a failed sub-object (reported by the geometry checks)
            continue
        if (low <= margin) if face.endswith('lo') else (high >= sizes[axis] - margin):
            return True
    return False


def _crossing_velocity_issues(vctx, physics_spec, planes):
    """Warning per velocity feature with a plain nonzero component normal to a model mirror plane its selection
    reaches: the mirror image flows the other way, so the plane would be a source or sink of fluid. Expressions of
    x, y, z are not checked; a velocity coupling replaces the feature."""
    if not planes or vctx.domain_size is None or any(
            coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == physics_spec.name
            for coupling in vctx.spec.couplings):
        return []
    issues = []
    for feature, entities in enabled_feature_entities(vctx, physics_spec, (VELOCITY_FEATURE,)):
        values = vctx.values(VELOCITY_FEATURE_TYPE.params, feature.params) or {}
        crossed = [face for face in sorted(planes)
                   if plain_number(values.get(f'u_{face[0]}'), vctx.parameters) and _reaches_face(vctx, entities, face)]
        if crossed:
            components = ', '.join(sorted({f'u_{face[0]}' for face in crossed}))
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f"{components} blows through the mirror plane {', '.join(crossed)}: the mirror image "
                                'of the flow runs the other way, so the unfolded model has fluid appearing or '
                                'vanishing on the plane. No flow crosses a mirror plane: set the component to 0 there '
                                '(or let it go to 0 at the plane, e.g. with x), or take the face out of the symmetry '
                                'feature (an outlet needs no feature)'))
    return issues


def _velocity_param(name, axis):
    return Param(name, 'float', 0.0, label=f'Velocity {axis}', unit='m/s', field_dependent=True,
                 help=f'{axis} component of the fluid velocity on the selected cells / elements; x, y (3D: z) '
                      'allowed. Axisymmetric (triangles): u_x is the radial and u_y the axial velocity.',
                 tip=f'Speed of the fluid along {axis}.')


VELOCITY_FEATURE_TYPE = FeatureType(
    VELOCITY_FEATURE, 'Fluid velocity', 'domain_condition', 'domain',
    params=(_velocity_param('u_x', 'x'), _velocity_param('u_y', 'y'), _velocity_param('u_z', 'z')),
    summary='Prescribes the velocity of the fluid that carries the heat in the selected domains.',
    description='Velocity u [m/s] of the selected cells (triangles / tetrahedra: elements, at their centroids), which '
                'then convect heat (where rho cp > 0): rho cp u . grad T with the physics stabilization, faces '
                'between two flowing cells and outer faces with a held temperature (heat enters with the face T '
                'where u points inward; elements: every element edge, held faces as Dirichlet nodes). A later '
                'feature wins on shared cells; a fluid_heat_fluid_velocity coupling replaces every cell at each '
                'transfer. Not divergence-checked: the advective form stays exact for uniform T, but energy is '
                'conserved only to the discrete divergence of u (axisymmetric: of r u).',
    apply=_apply_velocity, validate=_validate_velocity, grids=_GRIDS)

_FEATURES = tuple(feature for feature in heat._FEATURES if feature.name not in _EXCLUDED_FEATURES) + (
    VELOCITY_FEATURE_TYPE,)


def _create(ctx, physics_spec, values):
    """HeatFluidPhysics on a tensor ctx.domain (insulated faces until features apply), FEMHeatFluidPhysics on
    triangles (planar or axisymmetric), FEMHeatFluidPhysics3D on tetrahedra (both P1); every study but time_dependent
    forces steady mode."""
    time_mode = values['time_mode'] if ctx.study_type == TIME_DEPENDENT_STUDY else 'stationary'
    time_step = values['time_step'] if time_mode == 'transient' else float('inf')
    grid_kind = ctx.domain.grid_kind
    if grid_kind == TRIANGLE_MESH:
        fluid = FEMHeatFluidPhysics(ctx.domain, T0=values['T0'], time_mode=time_mode, time_step=time_step,
                                    axisymmetric=is_axisymmetric(values), stabilization=values['stabilization'])
    elif grid_kind == TETRAHEDRON_MESH:
        fluid = FEMHeatFluidPhysics3D(ctx.domain, T0=values['T0'], time_mode=time_mode, time_step=time_step,
                                      stabilization=values['stabilization'])
    elif is_axisymmetric(values):
        raise ValueError(f"heat_fluid '{physics_spec.name}': geometry 'axisymmetric' needs a triangle mesh")
    else:
        fluid = HeatFluidPhysics(ctx.domain, bcs=HeatBoundaryConfig(), T0=values['T0'], time_mode=time_mode,
                                 time_step=time_step, stabilization=values['stabilization'])
    fluid.set_initial_state(values['initial_state'])
    return fluid


def _steps_in_time(settings_values):
    return settings_values['time_mode'] == 'transient'


def _unknowns(vctx):
    """Unknowns of the model's mesh estimate (tensor: cells, window and PML: an upper bound of the window; elements:
    the P1 nodes), None when unknown."""
    mesh = getattr(vctx, 'mesh', None)
    if mesh is None:
        return None
    return int(mesh.n_nodes) if mesh.kind in FREE_MESH_KINDS else int(mesh.n_cells)


def _validate(vctx, physics_spec, settings_values):
    """heat's rules that apply (anchor, cadence, face and held conflicts, 3D rules, the (r, z) rules) plus: planar
    Cartesian 2D / Cartesian 3D on tensor meshes and tetrahedra, axisymmetric only on triangles, the host SuperLU size
    limit, an info without any velocity source."""
    path = ('physics', physics_spec.name)
    issues = []
    time_mode = heat._time_mode(vctx, physics_spec, settings_values)
    steady = heat._is_steady(vctx.study_type, time_mode)
    if time_mode == 'transient' and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, "time_mode 'transient' is ignored outside a time-dependent study: heat_fluid "
                                          'is solved as a steady state'))
    starts_steady = heat._starts_steady(vctx, physics_spec, settings_values)
    if (steady or starts_steady) and not heat._has_anchor(vctx, physics_spec):
        issues.append(Issue('error', path, ('initial_state static_equilibrium: this model has no steady state to start '
                                            'from, since nothing fixes its temperature; ' if starts_steady else '')
                                           + 'a steady heat_fluid solve needs a temperature anchor: add a Temperature '
                                           'or Convection boundary condition or a Fixed temperature (domain) (the '
                                           'convection alone does not fix the temperature level)'))
    kind = mesh_kind_of(vctx, physics_spec)
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, 'heat_fluid needs Cartesian coordinates (the convection has no polar or '
                                           'spherical form)'))
    if is_axisymmetric(settings_values) and kind != TRIANGLE_MESH and not vctx.spec.is_3d:
        issues.append(Issue('error', path, "heat_fluid with geometry 'axisymmetric' needs a triangle mesh (the "
                                           'tensor-mesh convection is planar): assign the physics a mesh of kind '
                                           'triangles'))
    issues.extend(heat._cadence_issues(vctx, physics_spec, settings_values or {}, steady, path))
    issues.extend(face_conflicts(vctx, physics_spec, heat._BOUNDARY_FEATURES, path, both=heat.BOTH_ON_A_FACE))
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, heat._FACE_FEATURES, own_mirrors))
    planes = mirror_faces(vctx.spec)
    issues.extend(mirror_face_issues(vctx, physics_spec, heat._FACE_FEATURES, path, heat._MIRROR_FACE_CONSEQUENCE,
                                     faces=[face for face in planes if face not in own_mirrors]))
    issues.extend(_crossing_velocity_issues(vctx, physics_spec, planes))
    issues.extend(held_object_conflicts(vctx, physics_spec, heat._HELD_FEATURES, heat._PERIMETER_FEATURES, path))
    if vctx.spec.is_3d:
        issues.extend(heat._three_d_issues(vctx, physics_spec, settings_values, path))
    elif is_axisymmetric(settings_values) and kind == TRIANGLE_MESH:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'heat_fluid', cross_prefix='k'))
    unknowns = _unknowns(vctx)
    limit = SPLU_3D_LIMIT_UNKNOWNS if vctx.spec.is_3d else SPLU_LIMIT_UNKNOWNS
    if unknowns is not None and unknowns > limit:
        what = 'mesh nodes' if kind in FREE_MESH_KINDS else 'cells'
        issues.append(Issue('error', path, f'{unknowns:,} {what} exceed the {limit:,} unknowns host SuperLU '
                                           'factorises for heat_fluid (the nonsymmetric convection-diffusion system '
                                           'has no iterative solver yet): coarsen the mesh'))
    has_velocity = any(feature.enabled and feature.type == VELOCITY_FEATURE for feature in physics_spec.features)
    coupled = any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == physics_spec.name
                  for coupling in vctx.spec.couplings)
    if not (has_velocity or coupled):
        issues.append(Issue('info', path, f'no velocity feature and no {VELOCITY_COUPLING} coupling: nothing moves, '
                                          'heat_fluid solves plain conduction'))
    return issues


def _velocity_coupled(context) -> bool:
    return any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.target == context.name
               for coupling in context.spec.couplings)


def _fem_memory_estimate(mesh, context):
    """FEMHeatFluidPhysics[3D]: the FEM heat system on P1 (host SuperLU of the nonsymmetric operator, re-assembled per
    velocity transfer) with T, Q, Q_ext, |q| and the velocity per element, plus the host convection build (element
    blocks, edge vectors and their products: ~(d + 6) n^2 float64 per element, n = d + 1 nodes)."""
    three_d = mesh.kind == TETRAHEDRON_MESH
    dimensions = 3 if three_d else 2
    estimator = fem_diffusion_estimate_3d if three_d else fem_diffusion_estimate
    options = {} if three_d else {'symmetric_known': False}
    estimate = estimator(mesh, 1, element_fields=4 + dimensions + 1, direct=True, multigrid=False, cudss=None,
                         # a phase change factorises per linear solve (FEMHeatMixin._solve_phase_change)
                         refactorizes=_velocity_coupled(context) or heat._has_phase_change(context.physics_spec),
                         precision='float64', mixed=False, **options)
    n_local = dimensions + 1
    build = int(mesh.n_elements) * n_local * n_local * (dimensions + 6) * FLOAT64_BYTES
    return combine((estimate, MemoryEstimate.from_items(
        host_items=(('heat_fluid edge convection blocks (host build, float64)', build),))))


def _memory_estimate(settings_values, mesh, context):
    """Tensor meshes: T, Q, Q_ext and the velocity (float32 per axis, a bool) on the full grid; the float64 window CSR
    (7-point in 3D, 5 in 2D, plus a copy for the convection sum) and the host SuperLU factor
    (core.memory_estimate.host_real_lu_bytes). Element meshes:
    _fem_memory_estimate."""
    if mesh.kind in FREE_MESH_KINDS:
        return _fem_memory_estimate(mesh, context)
    cells = int(mesh.n_cells)
    dimensions = 3 if context.spec.is_3d else 2
    stencil = 2 * dimensions + 1
    return MemoryEstimate.from_items(
        items=(('T, Q, Q_ext and velocity (float32)', (3 + dimensions) * FLOAT32_BYTES * cells + cells),
               ('heat_fluid system vectors (float64)', 6 * FLOAT64_BYTES * cells)),
        host_items=(('heat_fluid CSR and convection sum (host)', 2 * stencil * cells * (FLOAT64_BYTES + 4)),
                    ('heat_fluid SuperLU factor (host)', host_real_lu_bytes(cells, dimensions))))


HEAT_FLUID_PHYSICS = PhysicsType(
    name=HEAT_FLUID_TYPE_NAME,
    label='Heat Transfer in Fluids',
    default_instance_name='heat_fluid',
    family='heat',
    dimensions=(1, 2, 3),
    group='heat',
    summary='Heat conduction and convection by a moving fluid (a given velocity or a computed flow), steady or in '
            'time.',
    description='Heat (the heat physics: its boundary, domain, radiation and phase-change features, probes and '
                'outputs where their meshes allow) plus the implicit convection rho cp u . grad T of a velocity u: '
                'the velocity feature, or laminar_flow / fluid_flow_3d through the fluid_heat_fluid_velocity '
                'coupling (which replaces it at each transfer, across meshes by interpolation; the flow is read, '
                'never changed; buoyancy back into the flow: heat_flow_buoyancy). Tensor meshes: finite volumes on the '
                'rise T - T0 with face fluxes between flowing cells (rho cp > 0 and a velocity given), stabilised by '
                'exponential fitting (default) or upwinding; outer faces bring heat in only where a temperature is '
                'held, other outer faces are zero-gradient outlets; planar Cartesian 2D (per unit z length) or '
                'Cartesian 3D. Triangles (planar or axisymmetric (r, z), ring weights as heat) and tetrahedra: linear '
                '(P1) elements with edge-based exponential fitting (or edge upwinding) per element on a per-element '
                'velocity (nodally exact for uniform u and k without sources; monotone on Delaunay / non-obtuse '
                'meshes), the heat FEM features unchanged (always linear: no discretization setting). Float64, one '
                'host SuperLU factor per assembly of the nonsymmetric operator (any velocity change re-assembles). '
                'No polar / spherical grids, axisymmetric only on triangles, no conformal '
                'boundaries, thermal_noise or optimization studies, and no heat_balance record (the advective form '
                'conserves energy only to the discrete div u). Heat-source couplings (em_heat_joule, ...) target '
                'heat only.',
    settings=_SETTINGS,
    features=_FEATURES,
    grids=_GRIDS,
    material_properties=heat._MATERIAL_PROPERTIES,
    unset_values=heat.HEAT_UNSET_VALUES,
    material_schema=THERMAL_SCHEMA,
    state_fields=heat._STATE_FIELDS,
    output_fields=tuple(HeatRenderer.field_infos.values()),
    source_slots={'volumetric_power': ('W/m^3', 'Field Q: each transfer replaces it.'),
                  'velocity': ('m/s', 'One array (velocity per axis, then 1 on the flowing cells / elements): each '
                                      'fluid_heat_fluid_velocity transfer replaces them (and re-assembles).')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate,
    memory_estimate=_memory_estimate,
    scalar_outputs=heat._scalar_outputs,
    scalar_outputs_help='Those of heat for a convection whose h_from is not value (<feature>_h_mean, _h_min, _h_max) '
                        'and a current_heating (<feature>_heat_per_length, _voltage_per_length, '
                        '_resistance_per_length), and a moving_heat_source (<feature>_absorbed_power, '
                        '_absorbed_energy, _missed_energy).',
)
