"""Coupling type laminar_flow / fluid_flow_3d -> heat_fluid: fluid_heat_fluid_velocity, the flow's cell velocity
(u_x, u_y; 3D also u_z) and fluid cells copied into heat_fluid's 'velocity' slot (the flow is only read, never
changed), across meshes by interpolation; discovered and registered by definitions.register."""
from ..core.constants import DTYPE, FACES, FACES_3D
from ..model.definition_helpers import evaluates_to, is_axisymmetric
from ..model.geometry import expand_entities
from ..model.schema import CouplingType, Issue
from ..physics.fluid.definition import fluid_materials
from .coupling_term import CouplingTerm
from .definitions_fluid import FLUID_TYPE_NAME
from .index_terms import physics_and_type

VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'   # = physics.heat.definition_fluid.VELOCITY_COUPLING (not imported)
HEAT_FLUID_TYPE_NAME = 'heat_fluid'               # = physics.heat.definition_fluid.HEAT_FLUID_TYPE_NAME
FLUID_3D_TYPE_NAME = 'fluid_flow_3d'              # = physics.fluid.definition3d.FLUID_3D_TYPE_NAME
_SLOT = 'velocity'
_COMPONENTS = ('u_x', 'u_y', 'u_z')
_INLET_FEATURE = 'inlet_velocity'                 # laminar_flow / fluid_flow_3d face feature
_TEMPERATURE_FEATURE = 'temperature'              # heat_fluid face feature (Dirichlet: the inflow temperature)


class FluidVelocity:
    """CouplingTerm transform (u_x, flow, heat_fluid) -> one float32 (n_axes + 1, *cells) array: the flow velocity per
    axis (2: laminar_flow, 3: fluid_flow_3d) then 1.0 on the fluid cells (viscosity > 0), on the transform mesh (the
    heat_fluid mesh: the flow is a TransferredPhysics there when the meshes differ, its velocity interpolated and its
    viscosity painted on the heat cells by partner_materials). One kept buffer (HeatFluidPhysics /
    FEMHeatFluidPhysics inject_source copy it); a single array, so a relaxed or Anderson-mixed stationary loop can mix
    it like any slot value (the fluid row is fixed by the materials, so mixing keeps it 0 / 1)."""

    def __init__(self, name: str = '', n_axes: int = 2):
        self.name = name
        self.n_axes = int(n_axes)
        self.buffer = None

    def __call__(self, velocity_x, flow, heat_fluid):
        state = flow.state()
        viscosity = flow.domain.materials.viscosity
        xp = flow.domain.xp
        shape = tuple(viscosity.shape)
        if tuple(velocity_x.shape) != shape:
            raise ValueError(f"coupling '{self.name}': flow velocity of shape {tuple(velocity_x.shape)} on cells of "
                             f'shape {shape}')
        expected = getattr(heat_fluid, 'velocity_axes', None)
        if expected != self.n_axes:
            raise ValueError(f"coupling '{self.name}': the flow has {self.n_axes} velocity components, heat_fluid "
                             f"'{heat_fluid.name}' takes {expected}")
        if self.buffer is None or tuple(self.buffer.shape[1:]) != shape:
            self.buffer = xp.empty((self.n_axes + 1,) + shape, dtype=DTYPE)
        xp.copyto(self.buffer[0], velocity_x, casting='same_kind')
        for axis in range(1, self.n_axes):
            xp.copyto(self.buffer[axis], state[_COMPONENTS[axis]], casting='same_kind')
        self.buffer[self.n_axes] = viscosity > 0.0
        return self.buffer


def _create(ctx, coupling_spec, values, every):
    """Overwriting term of the 'velocity' slot: re-transfers whenever the flow solved or stepped."""
    n_axes = 3 if getattr(ctx.domain, 'dimensions', 2) == 3 else 2
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, _SLOT,
                        FluidVelocity(coupling_spec.name, n_axes), every=every, name=coupling_spec.name,
                        also_reads=tuple((coupling_spec.source, name) for name in _COMPONENTS[1:n_axes]),
                        initial_transfer=True)


def _writes(vctx, coupling_spec):
    return {_SLOT: ''}


def _outer_faces(vctx, feature, faces):
    """Outer faces (of `faces`) a feature selects; none for a selection the selection checks report."""
    try:
        return [name for name in expand_entities(vctx.spec, feature.selection) if name in faces]
    except (ValueError, KeyError, TypeError):
        return []


def inflow_faces_without_temperature(vctx, flow_spec, heat_spec):
    """Outer faces (2D or 3D) whose last enabled flow face feature is a velocity inlet and that no enabled heat_fluid
    temperature feature holds."""
    faces = FACES_3D if vctx.spec.is_3d else FACES
    last_flow_feature = {}
    for feature in flow_spec.features:
        if feature.enabled:
            last_flow_feature.update(dict.fromkeys(_outer_faces(vctx, feature, faces), feature.type))
    held = {face for feature in heat_spec.features if feature.enabled and feature.type == _TEMPERATURE_FEATURE
            for face in _outer_faces(vctx, feature, faces)}
    return [face for face in faces if last_flow_feature.get(face) == _INLET_FEATURE and face not in held]


def _validate(vctx, coupling_spec, values):
    """Error for an axisymmetric heat_fluid (the flows are planar 2D / Cartesian 3D); warnings: a velocity inlet face of
    the flow where heat_fluid holds no temperature (no heat comes in there), a fluid material without rho and cp (it
    carries no heat)."""
    path = ('coupling', coupling_spec.name)
    issues = []
    flow_spec, _ = physics_and_type(vctx, coupling_spec.source)
    heat_spec, heat_type = physics_and_type(vctx, coupling_spec.target)
    if heat_spec is not None:
        heat_values = vctx.values(heat_type.settings, heat_spec.settings if isinstance(heat_spec.settings, dict)
                                  else {})
        if is_axisymmetric(heat_values):
            issues.append(Issue('error', path, f"heat_fluid '{heat_spec.name}' is axisymmetric, but the flow is "
                                               'planar (no r-weighted continuity): the copied velocity would be a '
                                               "channel's in a pipe; prescribe the pipe flow with a velocity feature "
                                               'instead'))
        if flow_spec is not None:
            for face in inflow_faces_without_temperature(vctx, flow_spec, heat_spec):
                issues.append(Issue('warning', path, f"{face} is a velocity inlet of '{flow_spec.name}', but "
                                                     f"heat_fluid '{heat_spec.name}' holds no temperature there: the "
                                                     'inflow carries no heat in (the face acts as a zero-gradient '
                                                     'face); add the face to a Temperature feature'))
    for name, properties in fluid_materials(vctx):
        if not all(evaluates_to(properties.get(prop), vctx.parameters, lambda value: value > 0.0)
                   for prop in ('rho', 'cp')):
            issues.append(Issue('warning', path, f"fluid material '{name}' has no heat capacity (rho and cp): the "
                                                 'flow carries no heat there'))
    return issues


def _velocity_coupling(sources):
    return CouplingType(
        VELOCITY_COUPLING, 'Flow velocity into heat in fluids (flow -> heat_fluid)', sources, HEAT_FLUID_TYPE_NAME,
        summary='Lets heat in fluids convect with the computed flow: heat_fluid reads the flow velocity.',
        description="Copies the flow's cell velocity (laminar_flow: u_x, u_y; fluid_flow_3d: u_x, u_y, u_z) and its "
                    "fluid cells (viscosity > 0) into heat_fluid's velocity slot at each transfer, replacing what "
                    'velocity features set; heat_fluid re-assembles its implicit convection-diffusion operator with '
                    'it. Both physics on one mesh, or on different meshes (tensor and tensor, 2D tensor and '
                    "triangles; not tetrahedra): the velocity is interpolated onto heat_fluid's cells / elements "
                    '(linear between the flow cell centres, clamped at the window edge) and the fluid cells are '
                    "those whose material has a viscosity on heat_fluid's own mesh (the flow's materials are painted "
                    'there). The flow is not changed by this coupling (buoyancy: heat_flow_buoyancy). A stationary '
                    'study solves the flow, then heat_fluid (a fixed-point loop with a buoyancy coupling); in a '
                    'time-dependent study a transient flow re-transfers at every heat step (a new factor each time). '
                    'Heat comes in through a velocity inlet only where heat_fluid holds a temperature on it. Not '
                    'into an axisymmetric heat_fluid (the flows are planar: validation error).',
        create=_create,
        validate=_validate,
        writes=_writes,
        mesh_transfer='field', partner_materials=True)   # flow u interpolated; its viscosity painted on the heat mesh


def _selftest_cases():
    """The cross-package heat_fluid flow-coupling SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_heat_fluid import HEAT_FLUID_COUPLING_CASES
    return HEAT_FLUID_COUPLING_CASES


def register(registry, physics):
    """fluid_heat_fluid_velocity from laminar_flow and / or fluid_flow_3d when heat_fluid is registered (physics:
    RegisteredPhysics), and its selftest loader."""
    sources = tuple(name for name in (FLUID_TYPE_NAME, FLUID_3D_TYPE_NAME) if name in physics.names)
    if HEAT_FLUID_TYPE_NAME not in physics.names or not sources:
        return
    registry.register_coupling(_velocity_coupling(sources if len(sources) > 1 else sources[0]))
    registry.register_selftests(_selftest_cases)
