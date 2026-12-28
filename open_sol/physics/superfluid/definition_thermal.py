"""The temperature of the superfluid film types: features that let a wave change the temperature of the film (entropy,
evaporation, heat into the substrate), a heat drive, the loss table, and the slot through which a heat physics sets the
temperature of the film at rest. The equations are in thermal."""
import math

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord, harmonic_probe_result
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import is_axisymmetric
from ...model.definition_quantum import LIGHT_HEATING_FEATURE
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             feature_path)
from ..heat.harmonic_heat import cold_library_warning
from . import helium_data
from .definition_common import (_PHASE_PARAM, AXISYMMETRIC_TYPE_NAME, EIGEN_STUDIES, EVAPORATION_FEATURE, FILM_GRIDS,
                                FILM_TEMPERATURE_FEATURE, FILM_TYPE_NAME, HEAT_DRIVE_FEATURE, LIGHT_DRIVE_FEATURE,
                                SURFACE_TYPE_NAME, PointProbe, _expected_film, _validate_drive, _validate_probe,
                                at_points, enabled, helium_state, point_row, solves_waves)
from .definition_nonlinear import CHANGE, POWER, TYPED_AND_LIGHT, WARMING_FEATURE
from .definition_vortices import moves_vortices
from .evaporation import warmer_pressure
from .solver import VOLUME
from .thermal import CHANNELS, CONSTANT, CUBIC, TEMPERATURE, FilmHeatModel, LossRecord, SolidImpedance
from .warm_solid import TEMPERATURE_COUPLING, WarmSolid

SUBSTRATE_FEATURE = 'substrate_conductance'
LAW_PARAM = 'temperature_law'
LOSS_TABLE_FEATURE, TEMPERATURE_PROBE_FEATURE = 'loss_table', 'film_temperature_probe'
_FOUNTAIN = 'temperature of the substrate'     # registration name of the static potential: no feature is called so
_NEED_TEMPERATURE = (EVAPORATION_FEATURE, SUBSTRATE_FEATURE, HEAT_DRIVE_FEATURE, LOSS_TABLE_FEATURE,
                     TEMPERATURE_PROBE_FEATURE)
_ONCE = (FILM_TEMPERATURE_FEATURE, EVAPORATION_FEATURE)
_SOLID_PARAMS = ('conductivity', 'density', 'specific_heat')           # of thermal.SolidImpedance
_SOLID_TEXT = ('the solid warms with the wave when its conductivity, density and specific heat are all given; give all '
               'three or none (then it keeps its steady temperature)')
_TWICE = 'the solid is given twice: leave heat_physics empty, or conductivity, density and specific_heat'
SURFACE_NOTICED = 0.1                  # share of the surface in the heat capacity of the film above which `check` tells
_NO_WARMING = ('in a time-dependent run the evaporation follows the temperature that a heat_signal gives, or that '
               f"light solves ({LIGHT_DRIVE_FEATURE} with '{FILM_TEMPERATURE_FEATURE}'): add one of them, or disable "
               'this feature')
_EMPTY_IN_TIME = ('entropy', 'specific_heat')                           # of film_temperature: empty in a run in time
SOURCE_SLOTS = {TEMPERATURE: ('K', 'temperature of the solid under the film at rest, one value per mesh node, then one per '
                                   'mesh edge (NaN: none); a warm place carries a thicker film (thermomechanical effect)')}


def set_up(ctx, solver, physics_spec, values) -> None:
    """The thermal side of the solver: its slot and the static potential it feeds."""
    solver.film_heat = FilmHeatModel(values['temperature'])
    solver.film_heat.helium_at = lambda temperature: helium_state({**values, 'temperature': temperature})
    solver.other_solids = _other_solids(ctx, physics_spec)
    solver.add_source_slot(TEMPERATURE, solver.film_heat.inject)
    solver.add_static_potential(_FOUNTAIN, solver.film_heat.fountain_potential)


def _other_solids(ctx, physics_spec):
    """f() -> the heat physics that the study solves, where no coupling gives one of them to this film."""
    spec, physics = ctx.spec, ctx.sim.physics
    if any(coupling.enabled and coupling.type == TEMPERATURE_COUPLING and coupling.target == physics_spec.name
           for coupling in spec.couplings):
        return tuple
    names = [entry.name for entry in spec.physics if entry.type == 'heat' and spec.study.solves(entry.name)
             and (physics_spec.type == AXISYMMETRIC_TYPE_NAME) == is_axisymmetric(entry.settings)]
    return lambda: [physics[name] for name in names if name in physics]


# ---- feature callbacks ----
def _apply_film_temperature(ctx, solver, feature_spec, values, selection):
    heat = solver.film_heat
    if heat.name is not None:
        raise ValueError(f"{solver.label}: '{feature_spec.name}' and '{heat.name}' both add the film temperature: keep one")
    typed = values['entropy']
    heat.name, heat.typed_entropy = feature_spec.name, typed

    def at(temperature):
        heat.entropy = float(helium_data.entropy(temperature)) if typed is None else float(typed)
        if values['specific_heat'] is None:
            heat.specific_heat = float(helium_data.specific_heat(temperature))
            heat.surface_capacity = float(helium_data.surface_heat_capacity(temperature))
        else:
            heat.specific_heat = float(values['specific_heat'])        # all of it: the surface stays 0
    at(heat.temperature)
    heat.laws.append(at)
    heat.conductivity = float(values['thermal_conductivity'])
    solver.add_linear_term(feature_spec.name, heat.add_terms)
    if solver.time_stepper is not None:                                # heating.SolvedHeat has it
        solver.time_stepper.include(feature_spec.name)
    return None


def _vapour(values, temperature) -> tuple:
    """(latent heat, saturated pressure, accommodation) of an evaporation feature."""
    latent_heat, pressure = values['latent_heat'], values['vapour_pressure']
    return (float(helium_data.latent_heat(temperature)) if latent_heat is None else float(latent_heat),
            float(helium_data.vapour_pressure(temperature)) if pressure is None else float(pressure),
            float(values['accommodation_coefficient']))


def _apply_evaporation(ctx, solver, feature_spec, values, selection):
    heat = solver.film_heat
    if heat.vapour is not None:
        raise ValueError(f"{solver.label}: '{feature_spec.name}' is a second evaporation feature: keep one")
    start = heat.vapour = _vapour(values, heat.start)            # in time: read by definition_nonlinear._film_heat

    def at(temperature):
        heat.vapour = _vapour(values, temperature)
        if values['vapour_pressure'] is not None:
            entropy = float(helium_data.entropy(heat.start)) if heat.typed_entropy is None else heat.typed_entropy
            heat.vapour = (heat.vapour[0], warmer_pressure(heat.start, start, entropy, temperature), heat.vapour[2])
    heat.laws.append(at)
    solver.invalidate()
    return None


def _apply_substrate(ctx, solver, feature_spec, values, selection):
    typed = [values[name] for name in _SOLID_PARAMS]
    if None in typed and any(value is not None for value in typed):
        raise ValueError(f"{solver.label}: '{feature_spec.name}': {_SOLID_TEXT}")
    solver.film_heat.conductances.append((ctx.domain_mask(selection.entities), float(values['conductance']),
                                          None if None in typed else SolidImpedance(*map(float, typed)),
                                          values[LAW_PARAM]))
    name = values['heat_physics']
    if name and (solver.warm_solid is None or not solver.warm_solid.warms_solid(solver)):      # one for the whole film
        solver.warm_solid = WarmSolid(f"{SUBSTRATE_FEATURE} '{feature_spec.name}'", lambda: ctx.sim.physics[name])
        solver.add_linear_term(f'{feature_spec.name}: solid', solver.warm_solid.add_terms)
    solver.invalidate()
    return None


def _apply_heat_drive(ctx, solver, feature_spec, values, selection):
    mask, phase = ctx.domain_mask(selection.entities), math.radians(values['phase'])
    amplitude = float(values['absorbed_fraction']) * complex(math.cos(phase), math.sin(phase))
    kept = {}                                  # the load of the present linear film

    def drive(solver, film, omega):
        if kept.get('film') is not film:
            flux = at_points(ctx, values['heat_flux'], film.space.points) * solver.elements_in(mask)[:, None]
            kept.update(film=film, load=amplitude * film.space.load(flux))
        return {TEMPERATURE: kept['load']}
    solver.add_drive(feature_spec.name, drive)
    return None


class TemperatureProbe(PointProbe):
    """Temperature change at one film point per driven frequency."""

    def __init__(self, name, row):
        super().__init__(name, row)
        self.record = HarmonicProbeRecord(TEMPERATURE, unit='K', label=name)

    def sample(self, solver, response) -> None:
        self.record.record(response.omega / (2.0 * math.pi), complex(self.value(solver, response.extra[TEMPERATURE])))


def _apply_temperature_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_record(TemperatureProbe(feature_spec.name, point_row(ctx, feature_spec, selection.objects[0])))


def _temperature_probe_result(session, solver, probe, feature_spec, options):
    return harmonic_probe_result(probe.record)


def _apply_loss_table(ctx, solver, feature_spec, values, selection):
    record = LossRecord()
    solver.add_mode_observer(feature_spec.name, record.observe)
    return solver.add_record(record)


_MODE_COLUMNS = ('q_total', *(f'q_{name}' for name in CHANNELS), 'q_other', 'thermal_share', 'temperature_per_thickness')
_SURFACE_COLUMN = 'surface_heat_share'
_SOLID_MODE_COLUMNS = (*_MODE_COLUMNS[:5], 'q_solid', *_MODE_COLUMNS[5:])      # on a vibrating solid


def _loss_table_result(session, solver, record, feature_spec, options):
    if record.modes:
        names = _MODE_COLUMNS if solver.wall_motion is None else _SOLID_MODE_COLUMNS
        units = {'resonance_number': '1', 'frequency': 'Hz', **dict.fromkeys(names, '1'),
                 'temperature_per_thickness': 'K/m', _SURFACE_COLUMN: '1'}
        rows = [[number, frequency, *(losses[name] for name in names), record.surface_share]
                for number, frequency, losses in record.modes]
    elif record.driven:
        across, whole = '/m' if session.spec.dimensions == 1 else '', solver.mirror_factor
        solid = ('solid',) if 'solid' in record.driven[0][3] else ()                            # on a vibrating solid
        units = {'frequency': 'Hz', 'film_energy': f'J{across}', 'thermal_energy': f'J{across}',
                 **{f'power_{name}': f'W{across}' for name in CHANNELS}, _SURFACE_COLUMN: '1',
                 **{f'power_{name}': f'W{across}' for name in solid}}
        rows = [[frequency, whole * film, whole * thermal, *(whole * powers[name] for name in CHANNELS),
                 record.surface_share, *(whole * powers[name] for name in solid)]
                for frequency, film, thermal, powers in record.driven]
    else:
        raise ResultNotSolved(f"loss_table '{feature_spec.name}': not solved yet (run an eigenfrequency or a frequency "
                              'response study)')
    return {'kind': 'table', 'columns': list(units), 'units': list(units.values()), 'rows': rows,
            'temperature': solver.film_heat.temperature}


# ---- validation ----
def heat_physics_texts(vctx, physics_spec, name, instead) -> list:
    """What is wrong with the heat physics `name` as the solid under a film: type, mesh (validate S7.2, harmonic_heat).
    instead: what to give in place of it."""
    named = next((entry for entry in vctx.spec.physics if entry.name == name), None)
    if named is None:
        return []
    if named.type != 'heat':
        return [f"heat_physics '{name}' is of type {named.type}: name a heat physics"]
    if physics_spec.type == FILM_TYPE_NAME:
        return [f'a film drawn from above has no solid in the drawing: give {instead} instead of heat_physics']
    if vctx.mesh is not None and vctx.mesh.kind == TENSOR_MESH:
        return ['heat_physics needs triangles or tetrahedra']
    return []


def _heats(feature) -> bool:
    """A light_heating that turns light into heat."""
    return (feature.params or {}).get('absorption_rate') != 0.0


def _validate_substrate(vctx, physics_spec, feature_spec, values):
    path, name = feature_path(physics_spec, feature_spec), values['heat_physics']
    typed = [values[key] is not None for key in _SOLID_PARAMS]
    texts = [_SOLID_TEXT] if any(typed) and not all(typed) else []
    if not name:
        return [Issue('error', path, text) for text in texts]
    if any((feature.params or {}).get(key) is not None for feature in enabled(physics_spec, SUBSTRATE_FEATURE)
           for key in _SOLID_PARAMS):
        texts.append(_TWICE)
    others = {(feature.params or {}).get('heat_physics') for feature in enabled(physics_spec, SUBSTRATE_FEATURE)}
    if others - {name, '', None}:
        texts.append('one heat_physics holds the solid under the whole film: name the same one everywhere')
    light = [feature for feature in enabled(physics_spec, LIGHT_HEATING_FEATURE) if _heats(feature)]
    if light:
        texts.append(f"'{light[0].name}' ({LIGHT_HEATING_FEATURE}) heats this solid: name the heat_physics there and "
                     'leave it empty here')
    texts += heat_physics_texts(vctx, physics_spec, name, 'conductivity, density and specific_heat')
    film = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    cold = cold_library_warning(vctx, float(film['temperature'])) if film else ''
    return [Issue('error', path, text) for text in texts] + ([Issue('warning', path, cold)] if cold else [])


def _still_solid_issues(vctx, physics_spec, values) -> list:
    """An info where a heat physics solves the solid under the film, but the waves leave it at the setting."""
    substrate, light = enabled(physics_spec, SUBSTRATE_FEATURE), enabled(physics_spec, LIGHT_HEATING_FEATURE)
    in_time, kelvin = vctx.study_type == TIME_DEPENDENT_STUDY, f"{values['temperature']:.3g} K"
    if (not substrate or physics_spec.type == FILM_TYPE_NAME or not solves_waves(vctx, physics_spec)
            or not (in_time or vctx.study_type in (*EIGEN_STUDIES, FREQUENCY_RESPONSE_STUDY))
            or any((feature.params or {}).get(name) not in (None, '') for feature in substrate
                   for name in ('heat_physics', *_SOLID_PARAMS))
            or any(_heats(feature) and any((feature.params or {}).get(name) not in (None, '') for name in
                                           ('heat_physics', 'solid_heat_capacity')) for feature in light)):
        return []
    names = [physics.name for physics in vctx.spec.physics if physics.type == 'heat']
    if not names or vctx.mesh is None or vctx.mesh.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return []
    light = [feature for feature in light if _heats(feature)]
    if in_time:
        remedy = f'In a run in time it warms only by a {LIGHT_DRIVE_FEATURE}, with a {LIGHT_HEATING_FEATURE}'
    else:
        remedy = (f"Name it in heat_physics of '{(light or substrate)[0].name}' to let it warm with them; its "
                  f'conductivity, density and specific heat must hold at that temperature (setting of the film: {kelvin})')
    return [Issue('info', feature_path(physics_spec, substrate[0]), (
        f"the waves warm the solid under them, but here it does not follow: '{names[0]}' gives it only its steady "
        f'temperature. That changes the damping. {remedy}'))]


def _validate_loss_table(vctx, physics_spec, feature_spec, values):
    if vctx.study_type in EIGEN_STUDIES + (FREQUENCY_RESPONSE_STUDY,):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"filled only by {', '.join(EIGEN_STUDIES + (FREQUENCY_RESPONSE_STUDY,))} studies (this model runs "
                  f'{vctx.study_type}): its result will be missing')]


def _in_time_issues(physics_spec, values) -> list:
    """A time-dependent run: which losses go with a typed and with a solved temperature (heat_signal, light_drive)."""
    if physics_spec.type == SURFACE_TYPE_NAME and moves_vortices(physics_spec):
        return []                                      # nothing warms that film: definition_vortices_3d refuses them
    issues, warming, light = [], enabled(physics_spec, WARMING_FEATURE), enabled(physics_spec, LIGHT_DRIVE_FEATURE)
    typed = [feature for feature in warming if feature.params.get(CHANGE) is not None]
    solved = (any(feature.params.get(POWER) is not None for feature in warming)
              or bool(light and not typed and enabled(physics_spec, FILM_TEMPERATURE_FEATURE)))
    if light and typed and any((feature.params or {}).get('absorption_rate') != 0.0
                               for feature in enabled(physics_spec, LIGHT_HEATING_FEATURE)):
        issues.append(Issue('error', feature_path(physics_spec, typed[0]), TYPED_AND_LIGHT))
    for feature in enabled(physics_spec, FILM_TEMPERATURE_FEATURE, *_NEED_TEMPERATURE):
        path, kind = feature_path(physics_spec, feature), feature.type
        if kind == EVAPORATION_FEATURE:
            continue
        if kind == TEMPERATURE_PROBE_FEATURE:
            text = ('records a frequency response: in a time-dependent run a thickness_history has the '
                    'temperature_change of a point, energy_history the largest one')
        elif kind in (HEAT_DRIVE_FEATURE, LOSS_TABLE_FEATURE):
            text = (f'does not work in a time-dependent run: use a heat_signal with {POWER} and the balances of an '
                    'energy_history')
        elif not solved:
            text = (f'a time-dependent run solves the temperature of the film only from the {POWER} of a heat_signal: '
                    f'give that in place of {CHANGE}, let a {LIGHT_DRIVE_FEATURE} heat it, or disable this feature')
        elif kind == SUBSTRATE_FEATURE and any(feature.params.get(name) not in (None, '')
                                               for name in (*_SOLID_PARAMS, 'heat_physics')):
            text = ('in a time-dependent run the solid stays at the temperature of the setting, or is that of a '
                    f'{LIGHT_HEATING_FEATURE}: leave its heat_physics, conductivity, density and specific heat empty')
        elif kind == FILM_TEMPERATURE_FEATURE and any(feature.params.get(name) for name in (*_EMPTY_IN_TIME,
                                                                                            'thermal_conductivity')):
            text = ('a time-dependent run needs entropy and specific heat at every temperature and leaves out conduction '
                    'along the film: leave entropy and specific_heat empty (table of bulk helium) and thermal_conductivity 0')
        else:
            continue
        issues.append(Issue('error', path, text))
    if solved and not values['temperature'] > 0.0:
        issues.append(Issue('error', feature_path(physics_spec, (*warming, *light)[0]),
                            'at 0 K the liquid has neither entropy nor heat capacity: give the film a temperature > 0'))
    for feature in enabled(physics_spec, EVAPORATION_FEATURE):
        path = feature_path(physics_spec, feature)
        if not (warming or solved):
            issues.append(Issue('error', path, _NO_WARMING))
        if values['filling'] == VOLUME:
            issues.append(Issue('error', path, 'a time-dependent run takes the gas as a large reservoir at constant pressure, '
                                               f'not as that of a sealed cell (filling {VOLUME}): give the mean_thickness, or '
                                               'disable this feature'))
        if not values['temperature'] > 0.0:
            issues.append(Issue('error', path, 'at 0 K there is no gas: give the film a temperature > 0'))
    return issues


def expected_losses(vctx, physics_spec, temperature):
    """(vapour as in evaporation.gas_law or None, conductance [W/(m^2 K)]) of the evaporation and substrate_conductance
    features; None when they do not resolve (reported there)."""
    vapour, conductance = None, 0.0
    for feature in enabled(physics_spec, EVAPORATION_FEATURE, SUBSTRATE_FEATURE):
        declared = next(entry for entry in FEATURES if entry.name == feature.type)
        values = vctx.values(declared.params, feature.params)
        if values is None:
            return None
        if feature.type == EVAPORATION_FEATURE:
            vapour = _vapour(values, temperature)
        else:
            conductance += float(values['conductance'])
    return vapour, conductance


def validate(vctx, physics_spec, values) -> list:
    """What the thermal features need from each other and from the settings."""
    issues = []
    for name in _ONCE:
        for feature in enabled(physics_spec, name)[1:]:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'a film has one {name} feature: remove or disable the others'))
    found = enabled(physics_spec, FILM_TEMPERATURE_FEATURE)
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        return issues + _in_time_issues(physics_spec, values) + _still_solid_issues(vctx, physics_spec, values)
    if not found:
        return issues + [Issue('error', feature_path(physics_spec, feature),
                               f"needs the temperature of the film as an unknown: add a '{FILM_TEMPERATURE_FEATURE}' "
                               'feature, or disable this feature')
                         for feature in enabled(physics_spec, *_NEED_TEMPERATURE)]
    path = feature_path(physics_spec, found[0])
    if not values['temperature'] > 0.0:
        issues.append(Issue('error', path, 'at 0 K the liquid has neither entropy nor heat capacity: give the film a '
                                           'temperature > 0'))
    if not enabled(physics_spec, EVAPORATION_FEATURE, SUBSTRATE_FEATURE):
        issues.append(Issue('info', path, f"nothing takes heat from the film (no '{EVAPORATION_FEATURE}', no "
                                          f"'{SUBSTRATE_FEATURE}'): its waves are adiabatic and lose nothing"))
    return (issues + _surface_heat_issues(vctx, physics_spec, values, found[0])
            + _still_solid_issues(vctx, physics_spec, values))


def _surface_heat_issues(vctx, physics_spec, values, feature) -> list:
    """Says how much of the heat capacity of the expected film its surface has."""
    expected, temperature = _expected_film(vctx, physics_spec, values), values['temperature']
    if feature.params.get('specific_heat') is not None or expected is None or not 0.0 < temperature <= helium_data.T_MAX:
        return []
    surface = float(helium_data.surface_heat_capacity(temperature))
    liquid = helium_state(values).density * expected[0] * float(helium_data.specific_heat(temperature))
    share = surface / (surface + liquid)
    if share < SURFACE_NOTICED:
        return []
    return [Issue('info', feature_path(physics_spec, feature),
                  f'{share:.0%} of the heat capacity of this film ({expected[0] * 1e9:.3g} nm, {temperature:.3g} K) is that '
                  'of its surface (thermal ripples), which counts. A specific_heat you type is taken as all of it')]


# ---- features ----
FEATURES = (
    FeatureType(
        FILM_TEMPERATURE_FEATURE, 'Film temperature', 'domain_condition', None,
        params=(
            Param('entropy', 'float', None, label='Entropy of the liquid', unit='J/(kg K)', min=0.0, optional=True,
                  help='Per mass, all of it in the normal fluid. Empty: bulk helium-4 at the film temperature '
                       '(physics.superfluid.helium_data): 6.9 T^3 below 0.5 K, about 52 at 1.2 K. That of the surface '
                       'does not belong here: it stays where it is while helium flows.',
                  tip='Entropy of the liquid per kilogram.\n\nEmpty: the table for bulk helium.'),
            Param('specific_heat', 'float', None, label='Specific heat of the liquid', unit='J/(kg K)', min=0.0,
                  min_exclusive=True, optional=True,
                  help='Empty: bulk helium-4 at the film temperature, and on top of it the heat capacity of the surface '
                       '(thermal ripples: 4.2e-6 J/(m^2 K) at 0.3 K, 8.4e-6 at 0.5 K, 3.6e-5 at 1 K; most of the total '
                       'below 0.7 K in 10 nm). A typed value is all of it, per mass of the film: nothing is added.',
                  tip='Heat needed to warm a kilogram of the film by one kelvin.\n\nEmpty: the tables for the liquid '
                      'and its surface.'),
            Param('thermal_conductivity', 'float', 0.0, label='Conductivity along the film', unit='W/(m K)', min=0.0,
                  help='Ordinary heat conduction in the clamped normal fluid along the film. 0 leaves it out; '
                       'there is no built-in value.',
                  tip='Ordinary heat conduction along the film. 0: left out.')),
        summary='Lets a wave warm and cool the film. Superfluid that flows away leaves its heat behind; together with '
                'evaporation and the heat flow into the solid this damps third sound.',
        description='A third unknown theta = T - T0 [K] beside thickness and velocity potential: C d theta/dt = T0 s '
                    'div(rho_s h v_s) - (heat of evaporation) - (heat into the solid and the gas), and + s theta in the '
                    'rate of the potential (thermomechanical force); C [J/(m^2 K)] = rho h x specific heat + that of the '
                    'surface. The superflow carries no entropy, the normal fluid '
                    'stands still. Alone it makes the waves adiabatic (faster, no loss); add evaporation and '
                    'substrate_conductance for the damping. An eigenfrequency study needs target_frequency > 0, best in '
                    'the middle of the wanted waves: those above about twice the target compete with relaxations of the '
                    'temperature. Three unknowns per film point. The energy in the heat capacity is not in the effective '
                    'mass (loss_table: thermal_share). Fields film_temperature_re, _im, _abs. With a heat physics coupled '
                    'to the film a typed entropy also serves the film at rest.',
        apply=_apply_film_temperature, grids=FILM_GRIDS),
    FeatureType(
        EVAPORATION_FEATURE, 'Evaporation and condensation', 'domain_condition', None,
        params=(
            Param('accommodation_coefficient', 'float', 1.0, label='Accommodation coefficient', unit='1', min=0.0,
                  min_exclusive=True, max=1.0,
                  help='Share of the gas atoms that condense where they hit the film, taken equal for mass and energy. 1: '
                       'liquid helium at 0.03 K reflects less than 4 % of helium atoms (Edwards et al., Phys. Rev. Lett. '
                       '34, 1153 (1975)).',
                  tip='Share of the gas atoms that stick when they hit the film. Close to 1 for helium.'),
            Param('latent_heat', 'float', None, label='Latent heat', unit='J/kg', min=0.0, min_exclusive=True, optional=True,
                  help='Of the bulk liquid; the attraction of the solid, -mu_0, is added. Empty: the table at the film '
                       'temperature (15 to 23 kJ/kg).',
                  tip='Heat taken by a kilogram of evaporating liquid.\n\nEmpty: the table for helium.'),
            Param('vapour_pressure', 'float', None, label='Saturated vapour pressure', unit='Pa', min=0.0, optional=True,
                  help='Over bulk liquid; over the film it is lower by exp(mu_0 / (R T)). Empty: the table at the '
                       'film temperature.',
                  tip='Pressure of the gas over bulk liquid.\n\nEmpty: the table for helium.')),
        summary='Helium evaporates from the warm parts of a wave and condenses on the cold ones. This usually damps third '
                'sound most, unless it is so cold that there is hardly any gas.',
        description='Mass flux J = K (change of chemical potential + L* theta / T0) out of the film with K = beta p / '
                    '(sqrt(2 pi R T) R T), from the kinetic theory of an ideal gas (Hertz-Knudsen), with the heat it takes '
                    'along and the heat the gas atoms exchange. The gas stays at its pressure and temperature: right for a '
                    'large cell; the waves in the gas, its viscosity and a small closed volume are left out, so is the '
                    'drift of the gas near the surface: with it the exchange is up to 16/9 larger (accommodation 1), '
                    'so where exchange is slow the damping by evaporation can be up to 1.8 times stronger. '
                    'Needs a film_temperature feature; in a time_dependent study a heat_signal instead: the helium then '
                    'evaporates by the full law at the temperature of the film and the film loses it, its volume is no '
                    'longer kept (filling volume, a sealed cell, is refused). The run stops where less than two atomic '
                    'layers are left. The scalars evaporated_mass, evaporation_energy and evaporation_heat tell what the gas took.',
        apply=_apply_evaporation, grids=FILM_GRIDS),
    FeatureType(
        SUBSTRATE_FEATURE, 'Heat into the solid', 'domain_condition', 'domain',
        params=(
            Param('conductance', 'float', None, label='Thermal boundary conductance', unit='W/(m^2 K)', min=0.0,
                  min_exclusive=True,
                  help='Kapitza conductance per area between the film and the solid. There is no built-in value: '
                       'theory and experiment differ by a factor of 10 to 100, and it depends strongly on temperature, '
                       'solid and surface. Use a measured one.',
                  tip='Heat that crosses from the film into the solid per area and kelvin. Take it from a measurement; '
                      'there is no reliable general value.'),
            Param('conductivity', 'float', None, label='Conductivity of the solid', unit='W/(m K)', min=0.0,
                  min_exclusive=True, optional=True,
                  help='At the temperature of the film; library values hold at room temperature. With density and '
                       'specific_heat: the solid warms and cools with the wave. All three empty: it keeps its '
                       'steady temperature.',
                  tip='Heat conduction of the cold solid. With density and specific heat the solid warms with the wave.'
                      '\n\nAll three empty: the solid keeps its temperature.'),
            Param('density', 'float', None, label='Density of the solid', unit='kg/m^3', min=0.0, min_exclusive=True,
                  optional=True, help='See conductivity.', tip='Goes with the conductivity of the solid.'),
            Param('specific_heat', 'float', None, label='Specific heat of the solid', unit='J/(kg K)', min=0.0,
                  min_exclusive=True, optional=True,
                  help='At the temperature of the film (see conductivity): a crystal has about T^3 of it, a glass '
                       'more.',
                  tip='Heat needed to warm a kilogram of the cold solid by one kelvin.'),
            Param(LAW_PARAM, 'choice', CONSTANT, label='When the film is warmer', choices=(CONSTANT, CUBIC),
                  choice_labels=((CONSTANT, 'Conductance stays as typed'), (CUBIC, 'Conductance grows as T^3')),
                  help='For a film at rest that light (steady_photons) or a heat physics makes warmer than its setting '
                       'T0. constant: the conductance is G at every temperature. cubic: G is that at T0 and the heat '
                       'into the solid is G (T^4 - Ts^4) / (4 T0^3) (phonon radiation, the usual law of a Kapitza '
                       'boundary below 1 K); waves on a film at T then have G (T / T0)^3. A run in time always takes '
                       'the cubic law. No difference while the film has the temperature of the setting.',
                  tip='How the conductance changes when light or a heat physics warms the film.\n\nMeasured Kapitza '
                      'conductances grow about as T^3.'),
            Param('heat_physics', 'ref', '', label='Heat physics of the solid', ref_kind='physics', optional=True,
                  help="A 'heat' physics on the same mesh (triangles of an axisymmetric model, or tetrahedra) with "
                       'the solid under the whole film: it then warms and cools with each wave, with its true shape '
                       'and its cold places, in eigenfrequency, frequency_response, optomechanics and quantum_noise '
                       'studies. One name for all features of this type; in place of conductivity, density and '
                       'specific_heat. Its material values must hold at the temperature of the film. With '
                       'light_heating name it there.',
                  tip='The heat model of the solid under the film. The solid then warms with the waves.\n\nEmpty: it '
                      'keeps its temperature.')),
        summary='Heat flow between the film and the solid under it (Kapitza resistance), with or without the warming '
                'of the solid itself.',
        description='Takes G x theta [W/m^2] out of the film on the selected objects; several features on one object '
                    'add up. G = conductance with a solid that keeps its steady temperature. With '
                    'conductivity K, density and specific_heat (C per volume together) the solid is a half space that '
                    'warms with the wave: 1 / G = 1 / conductance + 1 / (K q), q^2 = k^2 + j omega C / K, k the '
                    'wavenumber of the film wave at that place and frequency; exact in the frequency for every '
                    'resonance and every driven frequency. The half space holds for a solid thicker than 1 / Re q '
                    '(about the wavelength / 2 pi, at most the penetration depth sqrt(2 K / (omega C)); a warning '
                    'when it is thinner) and for heat that diffuses (phonon mean free path shorter than that). With '
                    'heat_physics the solid is the drawn one, of any size: its temperature is one more field of the '
                    'waves, at their azimuthal order; on a solid that vibrates too '
                    '(solid_superfluid_motion) its thermal expansion then joins both, so thermoelastic damping is in '
                    'Q. A very '
                    'large G keeps the film isothermal, a very small one makes it adiabatic; the loss is largest in '
                    'between. Needs a film_temperature feature; in a time_dependent study a heat_signal with '
                    'absorbed_power instead, then G (T^4 - T0^4) / (4 T0^3) goes into a solid that stays at the '
                    'temperature T0 of the setting (phonon radiation, G its slope at T0), or with a light_drive into '
                    'the solid of the light_heating feature.',
        apply=_apply_substrate, validate=_validate_substrate, grids=FILM_GRIDS),
    FeatureType(
        HEAT_DRIVE_FEATURE, 'Oscillating heat', 'source', 'domain',
        params=(
            Param('heat_flux', 'float', 0.0, label='Heat or light per area', unit='W/m^2', field_dependent=True,
                  help='Peak amplitude over the film area; may depend on x, y (r, z; 3D: x, y, z). For modulated light: the '
                       'intensity on the coated surface.',
                  tip='Strength of the oscillating heat, or of the light that makes it.'),
            Param('absorbed_fraction', 'float', 1.0, label='Absorbed fraction', unit='1', min=0.0, max=1.0,
                  help='Share of it that ends up as heat in the film. 1 for a given heat flux; for light the share the '
                       'surface absorbs and hands to the film.',
                  tip='Share of the light that becomes heat in the film. Keep 1 for a heat flux.'),
            _PHASE_PARAM),
        summary='Heats the film periodically, for example with modulated light, and so drives third sound: helium flows '
                'towards the warm place.',
        description='Adds heat_flux x absorbed_fraction x exp(j phase) to the heat equation of the film on the selected '
                    'objects, at the frequencies of a frequency response study. The steady part of the heat is not '
                    'included: a heat physics coupled to the film gives that. Needs a film_temperature feature.',
        apply=_apply_heat_drive, validate=_validate_drive, grids=FILM_GRIDS),
    FeatureType(
        TEMPERATURE_PROBE_FEATURE, 'Film temperature probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
        result_kind='xy',
        summary='Records how much the temperature of the film oscillates at a point, for every frequency of a frequency '
                'response.',
        description='Series temperature_re, temperature_im, temperature_abs [K], temperature_phase [rad] vs frequency [Hz]. '
                    'The point must lie on the film. Needs a film_temperature feature.',
        apply=_apply_temperature_probe, result=_temperature_probe_result, validate=_validate_probe, grids=FILM_GRIDS),
    FeatureType(
        LOSS_TABLE_FEATURE, 'Loss table', 'monitor', None, result_kind='table',
        summary='Splits the damping of each wave into evaporation, heat into the gas and into the solid, and the rest.',
        description='Eigenfrequency study, one row per resonance (resonance_number, frequency [Hz]): q_total and the '
                    'quality factor each channel alone would give the same wave, 1 / q_total = sum of 1 / q; '
                    'q_evaporation, q_gas_conduction (heat the gas atoms '
                    'carry), q_substrate, q_film_conduction, on a vibrating solid q_solid (its loss factor), q_other '
                    '(linear damping and all else), inf without loss; '
                    'thermal_share, the part of the energy that sits in the heat capacity; temperature_per_thickness, '
                    'largest temperature change per largest thickness change [K/m]; surface_heat_share, the part of the '
                    'heat capacity of the film that is in its surface (thermal ripples; 0 with a typed specific_heat): '
                    'below 0.7 K it decides how warm the wave gets. Frequency response, one row per '
                    'frequency: film_energy (flow and surface) and thermal_energy (in the heat capacity), means over '
                    'time '
                    '[J], and the mean power lost per channel [W], power_evaporation and so on (T0 x entropy produced), '
                    'at the given drive, and surface_heat_share; on a vibrating solid film_energy holds its energy '
                    'too and power_solid is what its loss factor takes. '
                    'Needs a film_temperature feature.',
        apply=_apply_loss_table, result=_loss_table_result, validate=_validate_loss_table, grids=FILM_GRIDS),
)
