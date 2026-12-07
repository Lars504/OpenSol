"""Coupling type laminar_flow -> heat_fluid: fluid_heat_fluid_velocity, the flow's cell velocity and fluid cells copied
into heat_fluid's 'velocity' slot (the flow is only read, never changed); discovered and registered by
definitions.register."""
import numpy as np

from ..model.definition_helpers import evaluates_to
from ..model.schema import CouplingType, Issue
from ..physics.fluid.definition import fluid_materials
from .coupling_term import CouplingTerm
from .definitions_fluid import FLUID_TYPE_NAME, _inflow_faces_without_temperature
from .index_terms import physics_and_type

VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'   # = physics.heat.definition_fluid.VELOCITY_COUPLING (not imported)
HEAT_FLUID_TYPE_NAME = 'heat_fluid'               # = physics.heat.definition_fluid.HEAT_FLUID_TYPE_NAME
_SLOT = 'velocity'


class FluidVelocity:
    """CouplingTerm transform (u_x, fluid, heat_fluid) -> (u_x, u_y, fluid cells): the fluid's full-grid velocity
    arrays (live state: HeatFluidPhysics.inject_source copies them) and a kept full-grid bool of its fluid cells."""

    def __init__(self, name: str = ''):
        self.name = name
        self.fluid_cells = None

    def __call__(self, velocity_x, fluid, heat_fluid):
        xp = fluid.domain.xp
        if tuple(fluid.window) != tuple(heat_fluid.system.window):
            raise ValueError(f"coupling '{self.name}': the fluid and heat_fluid physics solve on different windows")
        if self.fluid_cells is None or self.fluid_cells.shape != velocity_x.shape:
            self.fluid_cells = xp.zeros(velocity_x.shape, dtype=np.bool_)
        self.fluid_cells[...] = False
        self.fluid_cells[fluid.window] = fluid.fluid_mask
        return velocity_x, fluid.fields.u_y, self.fluid_cells


def _create(ctx, coupling_spec, values, every):
    """Overwriting term of the 'velocity' slot: re-transfers whenever the flow solved or stepped."""
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, _SLOT, FluidVelocity(coupling_spec.name),
                        every=every, name=coupling_spec.name, also_reads=((coupling_spec.source, 'u_y'),))


def _writes(vctx, coupling_spec):
    return {_SLOT: ''}


def _validate(vctx, coupling_spec, values):
    """Warnings: a velocity inlet face of the flow where heat_fluid holds no temperature (no heat comes in there), a
    fluid material without rho and cp (it carries no heat)."""
    path = ('coupling', coupling_spec.name)
    issues = []
    fluid_spec, _ = physics_and_type(vctx, coupling_spec.source)
    heat_spec, _ = physics_and_type(vctx, coupling_spec.target)
    if fluid_spec is not None and heat_spec is not None:
        for face in _inflow_faces_without_temperature(vctx, fluid_spec, heat_spec):
            issues.append(Issue('warning', path, f"{face} is a velocity inlet of '{fluid_spec.name}', but heat_fluid "
                                                 f"'{heat_spec.name}' holds no temperature there: the inflow carries "
                                                 'no heat in (the face acts as a zero-gradient face); add the face to '
                                                 'a Temperature feature'))
    for name, properties in fluid_materials(vctx):
        if not all(evaluates_to(properties.get(prop), vctx.parameters, lambda value: value > 0.0)
                   for prop in ('rho', 'cp')):
            issues.append(Issue('warning', path, f"fluid material '{name}' has no heat capacity (rho and cp): the "
                                                 'flow carries no heat there'))
    return issues


FLUID_HEAT_FLUID_VELOCITY = CouplingType(
    VELOCITY_COUPLING, 'Flow velocity into heat in fluids (laminar flow -> heat_fluid)', FLUID_TYPE_NAME,
    HEAT_FLUID_TYPE_NAME,
    summary='Lets heat in fluids convect with the computed flow: heat_fluid reads the laminar flow velocity.',
    description="Copies the flow's cell velocity (u_x, u_y) and its fluid cells into heat_fluid's velocity slot at "
                'each transfer (both physics on one tensor mesh and window), replacing what velocity features set; '
                'heat_fluid re-assembles its implicit convection-diffusion operator (exponential fitting or upwind) '
                'with it. One-way: the flow is not changed (no buoyancy). A stationary study solves the flow, then '
                'heat_fluid; in a time-dependent study a transient flow re-transfers at every heat step (a new factor '
                'each time). Heat comes in through a velocity inlet only where heat_fluid holds a temperature on it.',
    create=_create,
    validate=_validate,
    writes=_writes)


def register(registry, physics):
    """fluid_heat_fluid_velocity when laminar_flow and heat_fluid are registered (physics: RegisteredPhysics)."""
    if {FLUID_TYPE_NAME, HEAT_FLUID_TYPE_NAME} <= physics.names:
        registry.register_coupling(FLUID_HEAT_FLUID_VELOCITY)
