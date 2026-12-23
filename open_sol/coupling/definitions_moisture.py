"""Coupling types of dissolved water: heat_moisture_temperature (heat T into moisture_transport) and
moisture_solid_swelling (the free strain beta C of moisture_transport into a solid); discovered and registered by
definitions.register.

Both run on one triangle / tetrahedron mesh. Swelling is an isotropic free strain added to the thermal strain alpha dT
(slot swelling_strain of the FEM solids and the nonlinear solids); the dry material is its zero, so a stress-free wet
state is not expressed. One-way: stress acts neither on the diffusion nor on the solubility."""
import numpy as np

from ..model.definition_helpers import evaluates_to, merged_materials
from ..model.schema import TIME_DEPENDENT_STUDY, CouplingType, Issue
from ..physics.moisture.renderer import CONCENTRATION
from .coupling_term import CouplingTerm
from .definitions import HEAT_TYPE_NAME
from .index_terms import after_source_step, one_mesh_issues

MOISTURE_TYPE_NAME = 'moisture_transport'          # = physics.moisture's and physics.mechanics' names (not imported)
TEMPERATURE_COUPLING = 'heat_moisture_temperature'
SWELLING_COUPLING = 'moisture_solid_swelling'
LINEAR_SOLIDS = ('solid_mechanics', 'solid_mechanics_3d')
NONLINEAR_SOLIDS = ('nonlinear_solid', 'nonlinear_solid_3d')
_TEMPERATURE_SLOT, _SWELLING_SLOT = 'temperature', 'swelling_strain'
_SWELLING_PROPERTY = 'moisture_swelling'


def _absolute_temperature(temperature, heat, moisture):
    """CouplingTerm transform -> T [K] at the element centroids, host float64 (the slot checks range and size)."""
    if getattr(heat, 'window', None) is not None:
        raise TypeError(f"heat '{heat.name}' runs on a rectangular-cell mesh: the moisture temperature needs one "
                        'triangle / tetrahedron mesh for both physics')
    return heat.T0 + np.asarray(heat.system.centroid_values(), dtype=np.float64)


def _swelling_strain(concentration, moisture, solid):
    """CouplingTerm transform -> free swelling strain beta C [1] per element, host float64."""
    return moisture.swelling_strain()


def _create_temperature(ctx, coupling_spec, values, every):
    """Also once before the first step: the first diffusion step needs a temperature."""
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, _TEMPERATURE_SLOT, _absolute_temperature,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every), initial_transfer=True)


def _create_swelling(ctx, coupling_spec, values, every):
    """Nonlinear solids also read the start state of a time-dependent run (their first step begins from it), as with the
    thermal strain. Not in a stationary study: that would solve the moisture before a coupled temperature arrived."""
    target = ctx.spec.physics_by_name(coupling_spec.target)
    return CouplingTerm(coupling_spec.source, CONCENTRATION, coupling_spec.target, _SWELLING_SLOT, _swelling_strain,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every),
                        initial_transfer=(target.type in NONLINEAR_SOLIDS
                                          and ctx.study_type == TIME_DEPENDENT_STUDY))


def _validate_temperature(vctx, coupling_spec, values):
    return one_mesh_issues(vctx, coupling_spec, ('coupling', coupling_spec.name)) or []


def _validate_swelling(vctx, coupling_spec, values):
    """The shared rules; error for a piezoelectric solid; warning when no material swells."""
    path = ('coupling', coupling_spec.name)
    issues = one_mesh_issues(vctx, coupling_spec, path)
    if issues is None:
        return []
    solid = vctx.spec.physics_by_name(coupling_spec.target)
    if solid.settings.get('piezoelectric'):
        issues.append(Issue('error', path, f"'{solid.name}' is piezoelectric: a swelling strain is not supported "
                                           'there (the charge it moves is not modelled); switch piezoelectric off'))
    if not any(properties is None or evaluates_to(properties.get(_SWELLING_PROPERTY), vctx.parameters,
                                                  lambda value: value != 0.0)
               for _, properties, _ in merged_materials(vctx)):
        issues.append(Issue('warning', path, f'no material sets {_SWELLING_PROPERTY}: the water causes no strain'))
    return issues


TEMPERATURE_TYPE = CouplingType(
    TEMPERATURE_COUPLING, 'Temperature of the materials (heat -> moisture)', HEAT_TYPE_NAME, (MOISTURE_TYPE_NAME,),
    summary='Lets water move through a part with the temperature computed by the heat physics, for example when '
            "soldering heats it unevenly. Set the moisture physics' temperature source to 'From a heat physics'.",
    description="Each transfer writes heat's absolute element temperature into the temperature slot of "
                f'{MOISTURE_TYPE_NAME} (temperature_source coupled): D(T), S(T) and p_sat(T) follow it, constant over '
                'a runner step, so the result is first order in the step. Also once before the first step. One '
                'triangle or tetrahedron mesh for both physics. One-way: no heat of sorption and no change of the '
                'thermal properties with the water.',
    create=_create_temperature,
    validate=_validate_temperature,
    writes=lambda vctx, coupling_spec: {_TEMPERATURE_SLOT: ''},
    mesh_transfer=None)

SWELLING_TYPE = CouplingType(
    SWELLING_COUPLING, 'Moisture swelling (moisture -> solid mechanics)', MOISTURE_TYPE_NAME,
    (*LINEAR_SOLIDS, *NONLINEAR_SOLIDS),
    summary='Lets materials swell with the water they take up, causing strain, warpage and stress. It adds to the '
            'thermal expansion.',
    description='Each transfer writes the free strain beta C per element (material moisture_swelling, C [kg/m^3] of '
                'the last step) into the swelling_strain slot; the solid adds it in every direction to its thermal '
                'strain alpha dT. The dry material is the zero of swelling. With heat_solid_thermal_strain on the same '
                'solid both act together; without it the solid sees swelling alone, whatever the temperature of the '
                f"moisture physics. Triangle and tetrahedron meshes, one mesh for both physics; "
                f"{', '.join(LINEAR_SOLIDS)} (not piezoelectric) and {', '.join(NONLINEAR_SOLIDS)}. In a "
                'time_dependent run the solid sees the end of each runner step, not the parts a climate '
                'step is cut into; a nonlinear solid the value of the previous runner step, reached linearly. One-way: '
                'stress does not act on the diffusion, and no vapour pressure in a gap loads the solid.',
    create=_create_swelling,
    validate=_validate_swelling,
    writes=lambda vctx, coupling_spec: {_SWELLING_SLOT: ''},
    mesh_transfer=None)


def _selftest_cases():
    """The moisture coupling SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_moisture import MOISTURE_COUPLING_CASES
    return MOISTURE_COUPLING_CASES


def register(registry, physics):
    """Each coupling whose endpoints are registered, then the selftest loader (which needs all of them)."""
    names = set(physics.names)
    if MOISTURE_TYPE_NAME not in names:
        return
    if HEAT_TYPE_NAME in names:
        registry.register_coupling(TEMPERATURE_TYPE)
    solids = {*LINEAR_SOLIDS, *NONLINEAR_SOLIDS} <= names
    if solids:
        registry.register_coupling(SWELLING_TYPE)
    if solids and HEAT_TYPE_NAME in names:
        registry.register_selftests(_selftest_cases)
