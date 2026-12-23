"""Coupling type heat_superfluid_temperature: the temperature of a heat physics under a superfluid film sets the
thickness of the film at rest (thermomechanical effect); discovered and registered by definitions.register.

One-way: the heat the film carries (counterflow of superfluid and vapour) does not reach the heat physics. The film lies on
edges or faces, so it takes the nodal temperature there, not an element mean."""
import numpy as np

from ..core.constants import AZIMUTHAL_ORDER_SETTING, TENSOR_MESH, TETRAHEDRON_MESH
from ..model.definition_helpers import evaluates_to, is_axisymmetric, merged_materials, mesh_kind_of
from ..model.schema import OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue
from ..physics.superfluid.helium_data import T_MAX
from .coupling_term import CouplingTerm
from .definitions import HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

TEMPERATURE_COUPLING = 'heat_superfluid_temperature'
AXISYMMETRIC_FILM = 'superfluid_film_axisymmetric'  # = physics.superfluid.definition_common's names (not imported)
FILM_TYPES = ('superfluid_film', AXISYMMETRIC_FILM, 'superfluid_film_3d')
_TEMPERATURE_SLOT = 'temperature'
_CONDUCTIVITIES = ('k', 'k_xx', 'k_yy', 'k_zz')


def _entity_temperature(_, heat, film):
    """CouplingTerm transform -> T [K], host float64 (n_points + n_edges,): at the mesh nodes, then on the mesh edges (the
    P2 coefficient; of linear elements the mean of the two ends). NaN where nothing conducts and on both sides of a
    contact layer, whose entities have two temperatures."""
    if getattr(heat, 'window', None) is not None:
        raise TypeError(f"heat '{heat.name}' runs on a rectangular-cell mesh: the film temperature needs one triangle or "
                        'tetrahedron mesh for both physics')
    system, mesh = heat.system, heat.system.mesh
    dofs, values = heat.nodal_field(heat.T0)
    elements = np.flatnonzero(system.active) if hasattr(system, 'active') else system.dofs.elements
    solved = np.unique(dofs.element_dofs[elements])
    solved = solved[solved < dofs.entity_count]
    temperature = np.full(mesh.n_points + mesh.n_edges, np.nan)
    temperature[solved] = values[solved]
    if dofs.copy_origin is not None:
        temperature[dofs.copy_origin] = np.nan
    if dofs.order == 1:
        temperature[mesh.n_points:] = temperature[mesh.edges].mean(axis=1)
    return temperature


def _create_temperature(ctx, coupling_spec, values, every):
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, _TEMPERATURE_SLOT, _entity_temperature,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


def _library_conductors(vctx) -> list:
    """Names of selected materials whose thermal conductivity comes from the library."""
    return [material.name for material, properties, _ in merged_materials(vctx)
            if material.library and material.selection and properties is not None
            and not any(name in material.properties for name in _CONDUCTIVITIES)
            and any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                    for name in _CONDUCTIVITIES)]


def _validate_temperature(vctx, coupling_spec, values):
    """One element mesh, the same symmetry, a steady state; warnings about room-temperature data."""
    path = ('coupling', coupling_spec.name)
    heat_spec, heat_type = physics_and_type(vctx, coupling_spec.source)
    film_spec, film_type = physics_and_type(vctx, coupling_spec.target)
    if heat_type is None or film_type is None:                      # reported by the endpoint checks
        return []
    issues = [Issue('error', path, f"'{spec.name}' runs on a rectangular-cell mesh: this coupling needs one triangle or "
                                   'tetrahedron mesh for both physics')
              for spec in (heat_spec, film_spec) if mesh_kind_of(vctx, spec) == TENSOR_MESH]
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, 'the film follows a steady temperature only: not in a time_dependent study'))
    if vctx.study_type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, 'this coupling has no adjoint: not in an optimization study'))
    settings = vctx.values(heat_type.settings, heat_spec.settings)
    if settings is None:                                            # reported at the heat physics
        return issues
    if mesh_kind_of(vctx, heat_spec) != TETRAHEDRON_MESH:
        round_film = film_spec.type == AXISYMMETRIC_FILM
        if is_axisymmetric(settings) != round_film:
            issues.append(Issue('error', path, f"'{film_spec.name}' ({film_spec.type}) needs a heat physics with geometry "
                                               f"'{'axisymmetric' if round_film else 'planar'}': change it in "
                                               f"'{heat_spec.name}'"))
        elif round_film and settings.get(AZIMUTHAL_ORDER_SETTING):
            issues.append(Issue('error', path, f"'{heat_spec.name}' solves one azimuthal order of the temperature: the film "
                                               'at rest needs the whole temperature, azimuthal_order 0'))
    if settings['T0'] > T_MAX:
        issues.append(Issue('warning', path, f"T0 of '{heat_spec.name}' is {settings['T0']:g} K, above the superfluid range "
                                             f'(below {T_MAX:g} K): set it to the temperature of the cold solid. The held '
                                             'and surrounding temperatures of its features need cold values too'))
    names = _library_conductors(vctx)
    if names:
        issues.append(Issue('warning', path, f"the thermal conductivity of {', '.join(names)} comes from the library, which "
                                             'holds values for room temperature. Below about 10 K it differs by orders of '
                                             'magnitude: type k of the material for the temperature of the film'))
    return issues


TEMPERATURE_TYPE = CouplingType(
    TEMPERATURE_COUPLING, 'Substrate temperature (heat -> superfluid film)', HEAT_TYPE_NAME, FILM_TYPES,
    summary='Superfluid helium flows towards warm places: the film gets thicker where the solid under it is warmer, for '
            'example where it absorbs light.',
    description='The film at rest takes the temperature T of the solid at every film point and gets the potential -int s dT '
                'from the temperature of the film setting to T (s: entropy of bulk helium, or the one typed in a '
                'film_temperature feature): its chemical potential stays the same everywhere, so it is thicker where '
                'it is warm. The waves see the new thickness; their temperature and helium properties stay those of the '
                'film setting (a run warning when the superfluid fraction changes by more than 1 %). Left out: a '
                'temperature step between solid and film, the potential that drives superfluid back to the warm place where '
                'it evaporates, and the heat this circulation carries (one-way). Both physics on one triangle or '
                'tetrahedron mesh; steady temperature. The conductivities of the library hold at room temperature: '
                'type low-temperature ones.',
    create=_create_temperature,
    validate=_validate_temperature,
    writes=lambda vctx, coupling_spec: {_TEMPERATURE_SLOT: ''},
    mesh_transfer=None)


def _selftest_cases():
    """The film temperature SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_superfluid import SUPERFLUID_COUPLING_CASES
    return SUPERFLUID_COUPLING_CASES


def register(registry, physics):
    """The coupling when heat and every film type are registered, then its self-tests."""
    if {HEAT_TYPE_NAME, *FILM_TYPES} <= set(physics.names):
        registry.register_coupling(TEMPERATURE_TYPE)
        registry.register_selftests(_selftest_cases)
