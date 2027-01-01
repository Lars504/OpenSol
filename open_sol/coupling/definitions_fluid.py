"""Coupling type laminar_flow -> heat: fluid_heat_convection, an E13 'sum' contributor of the advective heat source
(transform physics/fluid/convection.py); discovered and registered by definitions.register."""
from ..core.constants import FACES
from ..model.definition_helpers import evaluates_to, is_axisymmetric
from ..model.geometry import expand_entities
from ..model.schema import CouplingType, Issue
from ..physics.fluid.convection import TARGET_SLOT, AdvectiveHeatSource
from ..physics.fluid.definition import fluid_materials
from .coupling_term import CouplingTerm
from .definitions import HEAT_SOURCE_SUM_TEXT, HEAT_TYPE_NAME, writes_heat_source
from .index_terms import physics_and_type

CONVECTION_TYPE_NAME = 'fluid_heat_convection'   # = physics.fluid.selftests.CONVECTION_TYPE_NAME (not imported)
FLUID_TYPE_NAME = 'laminar_flow'                 # = physics.fluid.selftests.FLUID_TYPE_NAME (not imported)
_FLUID_INLET_FEATURE = 'inlet_velocity'          # laminar_flow face feature
_HEAT_TEMPERATURE_FEATURE = 'temperature'        # heat face feature (Dirichlet: the inflow temperature)


def _create_convection(ctx, coupling_spec, values, every):
    """'sum' contributor of fluid u (u_x the nominal source field) and heat T: re-transfers when either solved."""
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, TARGET_SLOT,
                        AdvectiveHeatSource(coupling_spec.name), every=every, name=coupling_spec.name,
                        contribution='sum', also_reads=((coupling_spec.source, 'u_y'), (coupling_spec.target, 'T')),
                        initial_transfer=True)


def _outer_faces(vctx, feature):
    """Outer faces (FACES) a feature selects; none for a selection the selection checks report."""
    try:
        return [name for name in expand_entities(vctx.spec, feature.selection) if name in FACES]
    except (ValueError, KeyError, TypeError):
        return []


def _inflow_faces_without_temperature(vctx, fluid_spec, heat_spec):
    """Outer faces whose last enabled fluid face feature is a velocity inlet and that no enabled heat temperature
    feature holds (the advective source then carries nothing in there)."""
    last_fluid_feature = {}
    for feature in fluid_spec.features:
        if feature.enabled:
            last_fluid_feature.update(dict.fromkeys(_outer_faces(vctx, feature), feature.type))
    held = {face for feature in heat_spec.features if feature.enabled and feature.type == _HEAT_TEMPERATURE_FEATURE
            for face in _outer_faces(vctx, feature)}
    return [face for face in FACES if last_fluid_feature.get(face) == _FLUID_INLET_FEATURE and face not in held]


def _validate_convection(vctx, coupling_spec, values):
    """Error for an axisymmetric heat target (the flow is planar); warnings for an inflow face heat holds no
    temperature on and for fluid materials without a heat capacity (no heat carried there)."""
    path = ('coupling', coupling_spec.name)
    issues = []
    fluid_spec, _ = physics_and_type(vctx, coupling_spec.source)
    heat_spec, heat_type = physics_and_type(vctx, coupling_spec.target)
    if heat_spec is not None:
        heat_values = vctx.values(heat_type.settings, heat_spec.settings if isinstance(heat_spec.settings, dict)
                                  else {})
        if is_axisymmetric(heat_values):
            issues.append(Issue('error', path, f"heat '{heat_spec.name}' is axisymmetric, but {FLUID_TYPE_NAME} "
                                               'solves a planar flow (no r-weighted continuity), so the advected heat '
                                               "would be a channel's in a pipe: set heat's geometry to planar"))
        if fluid_spec is not None:
            for face in _inflow_faces_without_temperature(vctx, fluid_spec, heat_spec):
                issues.append(Issue('warning', path, f"{face} is a velocity inlet of '{fluid_spec.name}', but heat "
                                                     f"'{heat_spec.name}' holds no temperature there: the inflow "
                                                     'carries no heat in (the face counts as T of the inner cells); '
                                                     'add the face to a Temperature feature of heat'))
    for name, properties in fluid_materials(vctx):
        if not all(evaluates_to(properties.get(prop), vctx.parameters, lambda value: value > 0.0)
                   for prop in ('rho', 'cp')):
            issues.append(Issue('warning', path,
                                f"fluid material '{name}' has no heat capacity (rho and cp): the flow carries no heat "
                                'there'))
    return issues


FLUID_HEAT_CONVECTION = CouplingType(
    CONVECTION_TYPE_NAME, 'Convective heat transport (laminar flow -> heat)', FLUID_TYPE_NAME, HEAT_TYPE_NAME,
    summary='Lets the flow carry heat: the heat physics gets the heat transported by the moving fluid.',
    description='q = -rho cp u . grad T [W/m^3] on the fluid cells (rho, cp of the material, u of the flow, T of '
                'heat), re-transferred whenever the flow or the temperature changed. ' + HEAT_SOURCE_SUM_TEXT + ' Face '
                "fluxes: interior fluid faces with the mean of the two cells' velocities and temperatures (central, "
                'oscillation-free for a cell Peclet number rho cp u dx / k < 2); faces to solid cells carry nothing; '
                'outer faces only where heat holds a temperature (the inflow temperature: set a Temperature condition '
                'on the inflow face), other outer faces are zero-gradient outlets. It vanishes for uniform T, so '
                'energy is conserved only to the accuracy of the flow. Explicit (lagged): a stationary study iterates '
                'heat and this coupling, converging only while transverse conduction damps every mode (temperature '
                'held on the walls: Picard gain ~ Pe / (2 pi), Pe = rho cp U H / k over the channel height H). With '
                'only the inflow face holding T the axial mode has gain ~ 2 Pe L / (pi H) over the length L and no '
                'study relaxation helps: march a time_dependent study instead (steady flow, transient heat, a few '
                'flow-through times). Transient heat steps with the source of the previous state (stable for u dt / '
                'dx < ~1).',
    create=_create_convection,
    validate=_validate_convection,
    writes=writes_heat_source,
    reads_target=True)   # also_reads heat T


def register(registry, physics):
    """fluid_heat_convection when laminar_flow and heat are registered (physics: definitions.RegisteredPhysics)."""
    if {FLUID_TYPE_NAME, HEAT_TYPE_NAME} <= physics.names:
        registry.register_coupling(FLUID_HEAT_CONVECTION)
