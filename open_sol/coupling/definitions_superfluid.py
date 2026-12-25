"""Coupling types between a heat physics and a superfluid film on its solid, both steady; discovered and registered by
definitions.register. heat_superfluid_temperature: the temperature of the solid sets the thickness of the film at rest
(thermomechanical effect). superfluid_heat_evaporation: the film cools the solid where it evaporates and warms it where
the gas condenses (superfluid.evaporation, heat.surface_law); superflow brings the helium back. Together they are a
loop.

The film lies on edges or faces, so it takes the nodal temperature there, not an element mean."""
import numpy as np

from ..core.constants import AZIMUTHAL_ORDER_SETTING, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.definition_helpers import evaluates_to, is_axisymmetric, merged_materials, mesh_kind_of
from ..model.schema import OPTIMIZATION_STUDY, THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.heat.surface_law import SURFACE_LAW_SLOT
from ..physics.superfluid.evaporation import CLOSED, GASES, SCALARS, FilmEvaporation
from ..physics.superfluid.helium_data import T_MAX
from .coupling_term import CouplingTerm
from .definitions import HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

TEMPERATURE_COUPLING = 'heat_superfluid_temperature'
EVAPORATION_COUPLING = 'superfluid_heat_evaporation'   # in heat.surface_law.SURFACE_LAW_COUPLINGS
_EVAPORATION_FEATURE = 'evaporation'                # = physics.superfluid.definition_thermal's name (not imported)
AXISYMMETRIC_FILM = 'superfluid_film_axisymmetric'  # = physics.superfluid.definition_common's names (not imported)
PLANAR_FILM = 'superfluid_film'
FILM_TYPES = (PLANAR_FILM, AXISYMMETRIC_FILM, 'superfluid_film_3d')
_TEMPERATURE_SLOT = 'temperature'
_CONDUCTIVITIES = ('k', 'k_xx', 'k_yy', 'k_zz')


def _entity_temperature(_, heat, film):
    """CouplingTerm transform -> T [K], host float64 (n_points + n_edges,): at the mesh nodes, then on the mesh edges (the
    P2 coefficient; of linear elements the mean of the two ends). NaN where nothing conducts and on both sides of a
    contact layer, whose entities have two temperatures. With the evaporation heat coupled back and a
    substrate_conductance: the temperature of the film above that boundary."""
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
    law = film.evaporation
    if law is not None and law.conductance is not None:
        entities = film.static_space.dof_entities
        if not np.isnan(temperature[entities]).any():               # else the film says where
            temperature[entities] = law.film_temperature(temperature[entities])
    return temperature


def _create_temperature(ctx, coupling_spec, values, every):
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, _TEMPERATURE_SLOT, _entity_temperature,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


# ---- superfluid_heat_evaporation ----
def _part_potentials(_, film, heat):
    """CouplingTerm transform -> mu_0 [m^2/s^2] of the film at rest, float64 (film parts,)."""
    return film.profile.chemical_potential


def _create_evaporation(ctx, coupling_spec, values, every):
    film, heat = ctx.sim.physics[coupling_spec.source], ctx.sim.physics[coupling_spec.target]
    film.evaporation = FilmEvaporation(film, values['gas'], plate_thickness=values['plate_thickness'],
                                       critical_velocity=values['critical_velocity'])
    heat.attach_surface_law(film.evaporation)
    return CouplingTerm(coupling_spec.source, 'film_thickness', coupling_spec.target, SURFACE_LAW_SLOT,
                        _part_potentials, every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


def _validate_evaporation(vctx, coupling_spec, values):
    """_pair_issues, the evaporation feature of the film, and the plate thickness where the plate is not drawn."""
    path = ('coupling', coupling_spec.name)
    issues = _pair_issues(vctx, path, coupling_spec.target, coupling_spec.source)
    film_spec, film_type = physics_and_type(vctx, coupling_spec.source)
    if film_type is None:                                           # reported by the endpoint checks
        return issues
    if not any(feature.enabled and feature.type == _EVAPORATION_FEATURE for feature in film_spec.features):
        issues.append(Issue('error', path, f"'{film_spec.name}' has no '{_EVAPORATION_FEATURE}' feature: add one ("
                                           'with a film_temperature feature), it holds the data of the vapour'))
    planar = film_spec.type == PLANAR_FILM and mesh_kind_of(vctx, film_spec) == TRIANGLE_MESH
    if planar and values['plate_thickness'] is None:
        issues.append(Issue('error', path, 'type the plate thickness: the film lies on a plate that is drawn from '
                                           'above, and the heat it takes comes out of that thickness of solid'))
    if values['plate_thickness'] is not None and film_spec.type != PLANAR_FILM:
        issues.append(Issue('error', path, 'the plate thickness belongs to a planar film: here the solid is drawn, so '
                                           'leave it empty'))
    if vctx.study_type == THERMAL_NOISE_STUDY:
        issues.append(Issue('error', path, 'the temperature noise of a solid that a film cools is not built: not in a '
                                           'thermal_noise study'))
    others = [coupling.name for coupling in vctx.spec.couplings
              if coupling.enabled and coupling.type == EVAPORATION_COUPLING and coupling.source == coupling_spec.source]
    if others and others[0] != coupling_spec.name:
        issues.append(Issue('error', path, f"'{others[0]}' already gives the evaporation heat of "
                                           f"'{film_spec.name}' to a heat physics: one per film"))
    films = [coupling.source for coupling in vctx.spec.couplings
             if coupling.enabled and coupling.type == EVAPORATION_COUPLING and coupling.target == coupling_spec.target
             and coupling.source != coupling_spec.source]
    if films:
        issues.append(Issue('error', path, f"'{films[0]}' draws heat from '{coupling_spec.target}' too: one film per "
                                           'heat physics. Coat all objects in one film physics'))
    return issues


# ---- validation of both ----
def _library_conductors(vctx) -> list:
    """Names of selected materials whose thermal conductivity comes from the library."""
    return [material.name for material, properties, _ in merged_materials(vctx)
            if material.library and material.selection and properties is not None
            and not any(name in material.properties for name in _CONDUCTIVITIES)
            and any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                    for name in _CONDUCTIVITIES)]


def _validate_temperature(vctx, coupling_spec, values):
    return _pair_issues(vctx, ('coupling', coupling_spec.name), coupling_spec.source, coupling_spec.target)


def _pair_issues(vctx, path, heat_name, film_name) -> list:
    """One element mesh, the same symmetry, a steady state; warnings about room-temperature data."""
    heat_spec, heat_type = physics_and_type(vctx, heat_name)
    film_spec, film_type = physics_and_type(vctx, film_name)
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
                'film setting (a run warning when the superfluid fraction changes by more than 1 %). The heat the film '
                'takes from the solid is the coupling superfluid_heat_evaporation; with it and a substrate_conductance '
                'feature T is that of the film above the boundary, else the film is as warm as the solid. Left out: '
                'the small potential that drives superfluid back to the warm place. Both physics on one triangle or '
                'tetrahedron mesh; steady temperature. The conductivities of the library hold at room temperature: '
                'type low-temperature ones.',
    create=_create_temperature,
    validate=_validate_temperature,
    writes=lambda vctx, coupling_spec: {_TEMPERATURE_SLOT: ''},
    mesh_transfer=None)


EVAPORATION_TYPE = CouplingType(
    EVAPORATION_COUPLING, 'Evaporation cooling (superfluid film -> heat)', FILM_TYPES, HEAT_TYPE_NAME,
    params=(
        Param('gas', 'choice', CLOSED, label='Gas', choices=GASES,
              choice_labels=((CLOSED, 'Closed: condenses elsewhere on the film'),
                             (GASES[1], 'Large cell at fixed pressure')),
              help="closed: on each connected part of the film as much condenses as evaporates (the only steady state "
                   'of a film that nothing feeds). reservoir: the gas keeps the pressure of the film at its setting '
                   'temperature; helium that leaves the film for good must come in through a held_edge.',
              tip='Where the evaporated helium goes.\n\n'
                  '- Closed: it condenses on the cold places of the same film.\n'
                  '- Large cell: the gas keeps its pressure; the film must be fed from an edge.'),
        Param('plate_thickness', 'float', None, label='Plate thickness', unit='m', min=0.0, min_exclusive=True,
              optional=True,
              help='Planar film only, required there: thickness of the plate whose top the drawing shows. A film on '
                   'both sides: half of it.',
              tip='Thickness of the solid under a planar film. Empty where the solid itself is drawn.'),
        Param('critical_velocity', 'float', None, label='Critical velocity', unit='m/s', min=0.0, min_exclusive=True,
              optional=True,
              help='Superflow faster than this has friction and cannot feed the warm place: a run warning. It '
                   'depends on thickness and substrate, take a measured one. Empty: the speed is only reported.',
              tip='Fastest superflow of the film without friction. Empty: no check.')),
    summary='Cools the solid where the superfluid film evaporates and warms it where the gas condenses, so the film '
            'spreads heat much better than a thin solid.',
    description='Heat q(T) [W/m^2] from the solid into the film: J = beta (p_eq(T) / sqrt(2 pi R T) - p_gas / sqrt(2 '
                'pi R T0)) evaporates, q = energy the gas carries off - J x chemical potential, with the film at one '
                'chemical potential and d ln p_eq / dT = (L + T s) / (R T^2), exponential in T, solved with the heat '
                'equation. Coefficients of the evaporation and film_temperature features of the film (required), T0 '
                'its setting temperature, also of the gas; substrate_conductance, when given, in series. Superflow '
                'without friction brings the helium back: field film_velocity_return, with the superfluid '
                'fraction at T0 (a run warning when that of the warm film differs by more than 1 %). Scalars of the '
                'heat physics, for the drawn part: film_heat [W] all heat the film takes from the solid, '
                'film_heat_carried [W] what it takes at the warm places, film_evaporation [kg/s], film_temperature_max '
                '[K], film_return_speed [m/s]. Valid while the film supplies the warm place (critical_velocity), for a '
                'gas that moves freely (flow resistance and conduction in the gas left out) and an ideal gas (a few '
                '% near 2 K). Helium in inner corners (corner_helium) carries return flow along the corner; the faces '
                'under it exchange as if bare, too much by the area it rounds off (up to 5 % of a face). '
                'Stationary study, both physics on one triangle or tetrahedron mesh. Together with '
                'heat_superfluid_temperature the study solves the loop.',
    create=_create_evaporation,
    validate=_validate_evaporation,
    writes=lambda vctx, coupling_spec: {SURFACE_LAW_SLOT: ''},
    target_scalar_outputs=SCALARS,
    mesh_transfer=None)


def _selftest_cases():
    """The film temperature SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_superfluid import SUPERFLUID_COUPLING_CASES
    return SUPERFLUID_COUPLING_CASES


def register(registry, physics):
    """The couplings when heat and every film type are registered, then their self-tests."""
    if {HEAT_TYPE_NAME, *FILM_TYPES} <= set(physics.names):
        registry.register_coupling(TEMPERATURE_TYPE)
        registry.register_coupling(EVAPORATION_TYPE)
        registry.register_selftests(_selftest_cases)
