"""Topic 'heat of light' of the superfluid film types: light_heating (absorbed light warms solid and film, and the heat
pushes the film waves) and light_drive (a laser in a frequency response or a run in time), their validation."""
# Runtime: light_heating. The heat physics runs before the film as a background physics of the same study; the columns
# are written by the optomechanical_coupling whose light heats, where the quantum studies read them
# (definition_quantum).
import math

from ...core.constants import TETRAHEDRON_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_quantum import LIGHT_HEATING_COLUMNS, LIGHT_HEATING_FEATURE, light_is_absorbed
from ...model.definition_helpers import plain_number
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES, TIME_DEPENDENT_STUDY, FeatureType, Issue,
                             Param, feature_path)
from ..heat.harmonic_heat import cold_library_warning
from . import definition_optomechanics         # not its FEATURES tuples: definition_topics would find them here
from .definition_common import (AXISYMMETRIC_TYPE_NAME, COUPLING_FEATURE, FILM_GRIDS, FILM_TEMPERATURE_FEATURE,
                                FILM_TYPE_NAME, EVAPORATION_FEATURE, LIGHT_DRIVE_FEATURE, _validate_drive, enabled,
                                on_vibrating_solid)
from .definition_corners import CORNER_FEATURE
from .definition_filling import AUTOMATIC, FILLED_FEATURE
from .definition_thermal import _SOLID_PARAMS, SUBSTRATE_FEATURE, heat_physics_texts
from .light_heating import FILM, SOLID, LightDrive, LightHeating
from .light_in_time import NO_HEAT, NO_LIGHT_MODEL, RESTS_COLD, TURNED_LIGHT
from .warm_solid import TEMPERATURE_COUPLING
from .light_rest import ALONG_FILM, FIXED_AMOUNTS, FROM_GAS, GAS_NEEDS, NO_SOLID, LightRest
from .optomechanics import FORWARD
from .typed_light import TYPE_LABEL as TYPED_LIGHT_FEATURE

SCALARS = {**{name: f'last driven frequency, {LIGHT_DRIVE_FEATURE}' for name in ('loop_gain_re', 'loop_gain_im')},
           **{name: f'time-dependent study, {LIGHT_DRIVE_FEATURE}: {text}' for name, text in (
               ('photon_number', 'photons in the resonance now'),
               ('resonance_shift', 'shift of the light resonance by the film now, against that of the film at rest at '
                                   'the start [Hz]'),
               ('absorbed_power', 'light that turns into heat now [W], whole body'),
               ('solid_heating', 'largest temperature of the solid now less the temperature setting [K]'))}}
_LUMPED = ('solid_heat_capacity', 'solid_conductance')
_TWO_PI = 2.0 * math.pi


# ---- feature callbacks ----
def _coupling_of(solver, chosen, label):
    """The optomechanics.FilmOptomechanicalCoupling a light_heating reads."""
    found = [coupling for coupling in solver.optomechanical_couplings
             if not chosen or coupling.name == chosen.rpartition('.')[2]]
    if len(found) != 1:
        raise ValueError(f"{label}: {'coupling names none' if chosen else f'{len(found)} there'}: name one enabled "
                         f'{COUPLING_FEATURE} of this film in its coupling')
    return found[0]


def _apply_heating(ctx, solver, feature_spec, values, selection):
    if solver.light_heating is not None:
        raise ValueError(f'{solver.label}: one {LIGHT_HEATING_FEATURE} per film')
    typed, rate = [values[name] for name in _LUMPED], values['absorption_rate']
    if (typed[0] is None) != (typed[1] is None):
        raise ValueError(f"{LIGHT_HEATING_FEATURE} '{feature_spec.name}': {_HALF_A_SOLID}")
    label = f"{LIGHT_HEATING_FEATURE} '{feature_spec.name}'"
    rest = None if values['steady_photons'] is None else LightRest(
        values['steady_photons'], values['helium_supply'], lambda: ctx.sim.physics,
        lambda: [coupling for coupling in ctx.sim.runner.couplings if hasattr(coupling, 'grid_properties')],
        lambda: [term for coupling in ctx.sim.runner.couplings if getattr(coupling, 'contribution', '') == 'index'
                 for term in coupling.contributors])
    solver.light_heating = heating = LightHeating(
        feature_spec.name, lambda: _coupling_of(solver, values['coupling'], label),
        absorption_rate=None if rate is None else _TWO_PI * rate, surface_share=values['surface_share'],
        surface_heat_to=values['surface_heat_to'],
        heat_solver=(lambda: ctx.sim.physics[values['heat_physics']]) if values['heat_physics'] else None,
        solid=None if typed[0] is None else tuple(typed), index_per_kelvin=values['index_per_kelvin'],
        rest=rest)
    if solver.warm_solid is None or heating.heats:
        solver.warm_solid = heating
    solver.add_linear_term(feature_spec.name, heating.add_terms)
    return heating


def _apply_drive(ctx, solver, feature_spec, values, selection):
    if solver.light_drive is not None:
        raise ValueError(f'{solver.label}: one {LIGHT_DRIVE_FEATURE} per film')

    def heating():
        if solver.light_heating is None:
            raise ValueError(f"{LIGHT_DRIVE_FEATURE} '{feature_spec.name}': {_DRIVE_NEEDS}")
        return solver.light_heating
    solver.light_drive = LightDrive(feature_spec.name, heating, values['photon_number'], values['detuning'],
                                    values['modulation'])
    if solver.time_stepper is not None:
        from .definition_nonlinear import _film_heat
        from .light_in_time import LaserPower, LightInTime
        solver.light_drive.in_time = light = LightInTime(solver.light_drive, heating, LaserPower(
            values['switch_on'], values['rise_time'], values['modulation'], values['modulation_frequency'],
            values['switch_off'], values['fall_time']))
        solver.time_stepper.include(heating().name if solver.light_heating is not None else '')
        solver.time_stepper.set_light(feature_spec.name, light, _film_heat)
    return solver.light_drive


def _drive_result(session, solver, drive, feature_spec, options):
    found = drive if drive.in_time is None else drive.in_time
    if not found.rows:
        raise ResultNotSolved(f'not solved yet: {drive.label} needs a {FREQUENCY_RESPONSE_STUDY} or a '
                              f'{TIME_DEPENDENT_STUDY} study')
    return found.result()


# ---- validation ----
_HALF_A_SOLID = 'a solid of one temperature needs both solid_heat_capacity and solid_conductance'
_DRIVE_NEEDS = (f'needs a {LIGHT_HEATING_FEATURE} feature: it says how much light turns into heat (absorption_rate 0: '
                'none, then only radiation pressure acts)')


def _coupling_spec(physics_spec, chosen):
    """The enabled optomechanical_coupling FeatureSpec a light_heating reads; None unless there is exactly one."""
    found = [feature for feature in enabled(physics_spec, COUPLING_FEATURE)
             if not chosen or f'{physics_spec.name}.{feature.name}' == chosen]
    return found[0] if len(found) == 1 else None


def _validate_heating(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    texts, issues = [], []
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    coupling = _coupling_spec(physics_spec, values['coupling'])
    if len(enabled(physics_spec, LIGHT_HEATING_FEATURE)) > 1:
        texts.append(f'a film has one {LIGHT_HEATING_FEATURE}: disable the others')
    if coupling is None:
        count = len(enabled(physics_spec, COUPLING_FEATURE))
        texts.append(f"needs one {COUPLING_FEATURE} of '{physics_spec.name}', whose light heats "
                     + (f"('{values['coupling']}' is none)" if values['coupling'] else
                        f'({count} there: name one in coupling)' if count else '(add one)'))
    if values['absorption_rate'] == 0.0:                       # no heat: nothing below matters
        return issues + [Issue('error', path, text) for text in texts]
    if vctx.study_type == TIME_DEPENDENT_STUDY and not enabled(physics_spec, LIGHT_DRIVE_FEATURE):
        issues.append(Issue('info', path, f'has no effect in this study without a {LIGHT_DRIVE_FEATURE}, the laser '
                                          'that gives the light'))
    if vctx.study_type == TIME_DEPENDENT_STUDY and values['steady_photons'] is not None:
        texts.append(RESTS_COLD)
    if not enabled(physics_spec, FILM_TEMPERATURE_FEATURE):
        texts.append(f"add a '{FILM_TEMPERATURE_FEATURE}' feature: heat acts on the film by its temperature")
    declared = (definition_optomechanics.FLAT_FEATURES if physics_spec.type == FILM_TYPE_NAME else
                definition_optomechanics.AXISYMMETRIC_FEATURES)[0]
    light = {} if coupling is None else vctx.values(declared.params, coupling.params) or {}
    typed_light, lumped = bool(light.get('typed_resonance')), [values[name] is not None for name in _LUMPED]
    if values['absorption_rate'] is None and light and (typed_light or not light_is_absorbed(vctx)):
        texts.append(('typed light does not tell' if typed_light else 'no material absorbs light, so nothing tells')
                     + ' how much of it turns into heat: type absorption_rate, the absorbed part of the measured '
                       'linewidth'
                     + ('' if typed_light else ', or give the solid a sigma_e'))
    if any(lumped) and not all(lumped):
        texts.append(_HALF_A_SOLID)
    if any(lumped) and values['heat_physics']:
        texts.append('the solid is given twice: leave heat_physics empty, or solid_heat_capacity and solid_conductance')
    vibrates = on_vibrating_solid(vctx, physics_spec) and vctx.study_type != TIME_DEPENDENT_STUDY
    in_solid = values['surface_share'] < 1.0 or values['surface_heat_to'] == SOLID
    order = settings.get('azimuthal_order', 0) if physics_spec.type == AXISYMMETRIC_TYPE_NAME else 0
    turned = light.get('scattering', FORWARD) != FORWARD       # light both ways pushes waves of order 2 M
    if in_solid and (turned or order in (0, '0', None)):
        if turned and any(lumped):
            texts.append('light that runs both ways around the axis warms the solid in as many warm and cold places as '
                         'the film wave has, which a solid of one temperature does not have: name its heat_physics '
                         'instead of solid_heat_capacity and solid_conductance')
        elif not (values['heat_physics'] or any(lumped)):
            texts.append(NO_SOLID if not (turned or vibrates) else
                         'light heats the solid, whose temperature is not solved: name its heat_physics')
        if not enabled(physics_spec, SUBSTRATE_FEATURE):
            texts.append(f"heat reaches the film from the solid through a '{SUBSTRATE_FEATURE}' feature: add one with "
                         'a measured conductance')
    if any((feature.params or {}).get(name) is not None for feature in enabled(physics_spec, SUBSTRATE_FEATURE)
           for name in _SOLID_PARAMS):
        texts.append(f"the solid is given here: leave conductivity, density and specific_heat of '{SUBSTRATE_FEATURE}' "
                     'empty')
    if typed_light and values['heat_physics'] and values['surface_share'] < 1.0:
        texts.append('typed light does not tell where in the solid it is absorbed, which heat_physics needs: set '
                     'surface_share to 1 (all at the coated surface), or give solid_heat_capacity and '
                     'solid_conductance instead')
    if typed_light and values['index_per_kelvin']:
        texts.append('typed light does not tell how much of it is in the solid: index_per_kelvin needs a light model')
    if values['index_per_kelvin'] and not (values['heat_physics'] or any(lumped)):
        texts.append('index_per_kelvin needs the temperature of the solid: name its heat_physics, or give '
                     'solid_heat_capacity and solid_conductance')
    texts += _solid_texts(vctx, physics_spec, values)
    texts += _steady_texts(vctx, physics_spec, values, settings, in_solid and not turned, any(lumped))
    if vibrates and any(lumped):
        texts.append('the solid vibrates under the film, and how a solid of one temperature pushes its own vibration '
                     'is not known: name its heat_physics instead of solid_heat_capacity and solid_conductance')
    if enabled(physics_spec, FILLED_FEATURE) or settings.get('hole_filling') == AUTOMATIC:
        texts.append('not together with holes full of helium: their temperature is not solved')
    if not in_solid and not enabled(physics_spec, EVAPORATION_FEATURE, SUBSTRATE_FEATURE):
        texts.append(f"nothing takes the heat out of the film, so it warms without limit: add '{SUBSTRATE_FEATURE}' or "
                     f"'{EVAPORATION_FEATURE}'")
    temperature = settings.get('temperature')
    if values['heat_physics'] and temperature is not None:
        number = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings)
        cold = cold_library_warning(vctx, float(number['temperature'])) if number else ''
        if cold:
            issues.append(Issue('warning', path, cold))
    return issues + [Issue('error', path, text) for text in texts]


def _steady_texts(vctx, physics_spec, values, settings, in_solid, lumped) -> list:
    """What is wrong with steady_photons and helium_supply."""
    if values['steady_photons'] is None:
        return ['helium_supply needs steady_photons: it says how the film under steady light gets its helium'] if (
            values['helium_supply'] != ALONG_FILM) else []
    texts = []
    resolved = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings)
    if values['helium_supply'] == FROM_GAS and (not enabled(physics_spec, EVAPORATION_FEATURE) or (
            resolved and resolved['filling'] in FIXED_AMOUNTS)):
        texts.append(GAS_NEEDS)
    if in_solid and not (values['heat_physics'] or lumped) and settings.get('azimuthal_order', 0) not in (0, '0', None):
        texts.append(f'steady_photons: {NO_SOLID}')
    if any(coupling.enabled and coupling.target == physics_spec.name and coupling.type == TEMPERATURE_COUPLING
           for coupling in vctx.spec.couplings):
        texts.append(f'steady_photons gives the film the temperature of its solid itself: disable the coupling '
                     f'{TEMPERATURE_COUPLING}')
    return texts


def _solid_texts(vctx, physics_spec, values) -> list:
    """What is wrong with the heat_physics."""
    name = values['heat_physics']
    found, mesh = heat_physics_texts(vctx, physics_spec, name, 'solid_heat_capacity and solid_conductance'), vctx.mesh
    if found or not any(entry.name == name for entry in vctx.spec.physics):
        return found
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and vctx.study_type == TIME_DEPENDENT_STUDY:
        return ['a run in time does not solve the heat of a 3D solid: give solid_heat_capacity and solid_conductance '
                'instead of heat_physics']
    return []


def validate(vctx, physics_spec, values) -> list:
    """Light of a driven film that nothing switches on (a light_heating in time says so itself)."""
    light = enabled(physics_spec, LIGHT_HEATING_FEATURE, TYPED_LIGHT_FEATURE)
    if (vctx.study_type not in (FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY) or not light
            or not vctx.spec.study.solves(physics_spec.name) or enabled(physics_spec, LIGHT_DRIVE_FEATURE)
            or vctx.study_type == TIME_DEPENDENT_STUDY and enabled(physics_spec, LIGHT_HEATING_FEATURE)):
        return []
    return [Issue('warning', feature_path(physics_spec, light[0]),
                  f'the light does nothing in this study without a {LIGHT_DRIVE_FEATURE}, the laser: it neither pushes '
                  f'nor heats nor damps the waves. Add a {LIGHT_DRIVE_FEATURE}, or disable '
                  + ' and '.join(f"'{feature.name}'" for feature in light))]


def _validate_light_drive(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    in_time = vctx.study_type == TIME_DEPENDENT_STUDY
    if not in_time and vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        extra = ' (there a cavity_drive on the light model drives)' if vctx.study_type in OPTOMECHANICAL_STUDIES else ''
        return [Issue(entry.level, path, entry.message + extra)
                for entry in _validate_drive(vctx, physics_spec, feature_spec, values)]
    texts, heating = [], enabled(physics_spec, LIGHT_HEATING_FEATURE)
    if len(enabled(physics_spec, LIGHT_DRIVE_FEATURE)) > 1:
        texts.append(f'a film has one {LIGHT_DRIVE_FEATURE}: disable the others')
    if not heating:
        texts.append(_DRIVE_NEEDS)
    else:
        coupling = _coupling_spec(physics_spec, (heating[0].params or {}).get('coupling'))
        if in_time and coupling is not None and (coupling.params or {}).get('scattering', FORWARD) != FORWARD:
            texts.append(TURNED_LIGHT)
        elif coupling is not None and not (coupling.params or {}).get('typed_resonance'):
            texts.append(f"{NO_LIGHT_MODEL} ('{coupling.name}')")
    if enabled(physics_spec, CORNER_FEATURE):
        texts.append(f'not with {CORNER_FEATURE}: typed light does not know its field there')
    if on_vibrating_solid(vctx, physics_spec) and not in_time:
        texts.append('not on a film whose solid vibrates: remove one of the two')
    if in_time:
        return ([Issue('error', path, text) for text in texts]
                + _in_time_issues(vctx, physics_spec, values, heating, path))
    if values['modulation'] == 0.0 and len(enabled(physics_spec, 'pressure_drive', 'heat_drive')) == 0:
        texts.append('modulation 0 and no other drive: nothing oscillates. Give a modulation, or add a pressure_drive')
    return [Issue('error', path, text) for text in texts]


def _in_time_issues(vctx, physics_spec, values, heating, path) -> list:
    """What a run in time needs of the laser, and the speed of the light as far as the drawing tells."""
    from .definition_estimates import expected_automatic_step
    from .light_in_time import pulse_text, slow_light_text
    from .nonlinear import STEPS_PER_PERIOD
    issues = []
    if values['modulation'] > 1.0:
        issues.append(Issue('error', path, 'a modulation above 1 would make the power of the laser negative for part '
                                           'of the time'))
    text = pulse_text(values['switch_on'], values['rise_time'], values['switch_off'], values['fall_time'])
    if text:
        issues.append(Issue('error', path, text))
    if values['modulation'] and values['modulation_frequency'] is None:
        issues.append(Issue('error', path, 'a run in time needs the modulation_frequency of the modulation'))
    coupling = _coupling_spec(physics_spec, (heating[0].params or {}).get('coupling')) if heating else None
    light = None if coupling is None else (coupling.params or {}).get('typed_resonance')
    light = next((entry for entry in physics_spec.features
                  if light and entry.name == str(light).rpartition('.')[2]), None)
    linewidth = None if light is None else plain_number((light.params or {}).get('linewidth'), vctx.parameters)
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if linewidth and settings is not None and vctx.mesh is not None:
        step = max(expected_automatic_step(settings, vctx.mesh, vctx, physics_spec), settings['time_step'] or 0.0)
        text = slow_light_text(float(linewidth), 1.0 / (STEPS_PER_PERIOD * step))      # 0 Hz: a film not known before
        if text:                                               # smallest elements here, the mean in the run: no refusal
            issues.append(Issue('warning', path, f'{text}. The run refuses this if the mesh is so fine on most of the '
                                                 'film'))
    if heating and (heating[0].params or {}).get('absorption_rate') == 0.0:
        issues.append(Issue('info', path, NO_HEAT))
    return issues


_COLUMN_NAMES = ', '.join(name for name, _ in LIGHT_HEATING_COLUMNS)
FEATURES = (
    FeatureType(
        LIGHT_HEATING_FEATURE, 'Heat of the absorbed light', 'domain_condition', None,
        params=(
            Param('coupling', 'ref', None, label='Light', ref_kind='feature', optional=True,
                  help=f"'film.feature' key of the {COUPLING_FEATURE} whose light heats. Empty: the only one of this "
                       "film.",
                  tip="The 'Optomechanical coupling' whose light heats.\n\nEmpty: the only one there is."),
            Param('absorption_rate', 'float', None, label='Absorption rate', unit='Hz', min=0.0, optional=True,
                  help='kappa_abs / (2 pi), the part of the linewidth that turns into heat. Empty: from the losses of '
                       'the materials (sigma_e, damped poles) in the solved light; needed with typed light or where no '
                       'material absorbs. 0 states that no light turns into heat.',
                  tip='Part of the linewidth of the light that ends as heat.\n\nEmpty: from the losses of the '
                      'materials. 0: no heat at all.'),
            Param('surface_share', 'float', 0.0, label='Share absorbed at the surface', unit='1', min=0.0, max=1.0,
                  help='Part of the absorbed light that is absorbed at the coated surface (adsorbed water, a damaged '
                       'layer), spread there like the squared field; the rest inside the solid.',
                  tip='Which part of the absorbed light is absorbed right at the surface.\n\n0: all of it inside the '
                      'solid.'),
            Param('surface_heat_to', 'choice', SOLID, label='Surface heat goes to', choices=(SOLID, FILM),
                  help='Who takes the heat of surface_share first: the solid, or the film directly. Heat that goes to '
                       'the film directly pushes it several times more strongly.',
                  tip='Whether light absorbed at the surface warms the solid first or the film directly.'),
            Param('heat_physics', 'ref', '', label='Heat physics of the solid', ref_kind='physics', optional=True,
                  help="A 'heat' physics on the same mesh (triangles of an axisymmetric model, or tetrahedra), solved "
                       'before the film: conductivity, density, specific heat and the held faces (where the solid is '
                       'clamped) come from there. Its material values must hold at the temperature of the film.',
                  tip='The heat model of the solid under the film: how it conducts and where it is held cold.'),
            Param('solid_heat_capacity', 'float', None, label='Heat capacity of the solid', unit='J/K', min=0.0,
                  min_exclusive=True, optional=True,
                  help='In place of heat_physics, with solid_conductance: the whole solid has one temperature. Right '
                       'when heat crosses it faster than the wave oscillates.',
                  tip='Instead of a heat model: the heat that warms the whole solid by one kelvin.'),
            Param('solid_conductance', 'float', None, label='Conductance to the cold bath', unit='W/K', min=0.0,
                  min_exclusive=True, optional=True,
                  help='From the solid to its support, with solid_heat_capacity; the ratio of both is its thermal '
                       'time.',
                  tip='Heat that leaves the solid through its support per kelvin.'),
            Param('index_per_kelvin', 'float', 0.0, label='Index change per kelvin', unit='1/K',
                  help='dn/dT of the solids at the temperature of the film: the resonance then follows the temperature '
                       'of the solid too, which feeds the wave back a second time. With steady_photons the shift by '
                       'their steady heat is told too (steady_resonance_shift). Needs a light model.',
                  tip='How much the refractive index of the cold solid changes per kelvin.\n\n0: not at all.'),
            Param('steady_photons', 'float', None, label='Photons that heat steadily', unit='1', min=0.0, optional=True,
                  help='Mean photon number whose steady heat the film at rest has: temperature of solid and film, the '
                       'thickness that goes with it, and the helium of the waves (superfluid fraction, entropy, heat '
                       'capacity, evaporation) at the mean temperature of the film. Typed values stay as typed, '
                       'substrate_conductance follows its temperature_law. A cavity_drive says how many photons it has: '
                       'type that number. Empty: the film rests at the temperature setting, and the heating is only reported. Leave '
                       'it empty in a time_dependent study, where film and solid warm in the run itself.',
                  tip='Mean number of photons whose steady heat warms the film before its waves are solved.\n\n'
                      'Empty: the waves are those of the unheated film.'),
            Param('helium_supply', 'choice', ALONG_FILM, label='Helium of the warm film',
                  choices=(ALONG_FILM, FROM_GAS),
                  choice_labels=((ALONG_FILM, 'Flows in along the film'), (FROM_GAS, 'Only from the gas')),
                  help='Used with steady_photons. film: the film goes on to a cold place that keeps it at the chemical '
                       'potential of the filling, and superflow brings what evaporates: it is thicker where it is warm '
                       '(with a fixed amount of helium, that amount moves to the warm places). gas: an isolated film, '
                       'which has only what it takes from the gas at the temperature setting: it gets thinner when it '
                       'is warm; needs evaporation and a filling that fixes the gas.',
                  tip='Where a warm film gets its helium from: along the film from a cold place, or only from the '
                      'surrounding gas.')),
        summary='Light absorbed in the solid or at its surface warms the film. Warm helium attracts helium, so this '
                'heat pushes the film waves, often much more strongly than the pressure of the light, and can start or '
                'stop them.',
        description=(
            f'Adds to the table of an {COUPLING_FEATURE} (optomechanics and quantum_noise studies), per resonance: '
            f'{_COLUMN_NAMES}. heat_in_phase and heat_delayed are the force of the heat on the wave in units of the '
            'radiation pressure of the same light, taken at the frequency of the wave: the part in phase with the '
            'light shifts the frequency, the delayed part (> 0: it lags) damps or feeds the wave, both on the side of '
            'the resonance and with the size that a cavity_drive in quantum_noise then uses. absorbed_power_per_photon '
            '[W]; heating_per_photon [K]: largest steady warming of film or solid by one photon; onset_photon_number: '
            'photons at half a linewidth beside the resonance from which the wave grows by itself, > 0 for a laser '
            'above the resonance (blue), < 0 below it (red), inf without any effect. The solid under the film warms '
            'with the wave, so frequency and quality factor of the waves are those on a warming solid. The steady '
            'warming is reported and not put into the waves, unless steady_photons says for how many photons: then the '
            'film rests on the solid warmed by them (heat physics with its k(T), or the solid of one temperature), and '
            'all columns are those of that state; the table also has film_temperature, film_temperature_min and _max, '
            'solid_temperature_max [K], steady_absorbed_power [W], steady_thickness_change_min and _max [m]. For waves '
            'of any order it is the heat that light of one direction leaves evenly around the axis (scattering '
            'counter_propagating: count the photons of the driven light wave). Needs '
            f'film_temperature and {SUBSTRATE_FEATURE}, whose conductance is the boundary between solid and film. In a '
            f'frequency_response study add a {LIGHT_DRIVE_FEATURE}. Waves of azimuthal order >= 1 get no net push from '
            'light that runs one way around the axis. Light of scattering counter_propagating heats in a pattern with '
            'the crests of the wave: heat_physics (solved at order 0, taken at the order of the wave) then gives the '
            'push in units of that of the same light, for the wave with the light and the one against it alike, and '
            'onset_photon_number counts photons of the driven light wave with the laser at the best detuning '
            '(film_wave travelling). Such waves are short: the solid under the film needs elements below '
            'radius / order. Not with holes full of helium.\n\n'
            'With vortices or a steady flow every wave gets a push of its own, and of light of scattering '
            'counter_propagating the wave with it and the one against it differ in frequency, damping and push. The '
            'heat of a spot stays in place while the superfluid flows on; heating_per_photon is that without the flow. '
            'With steady_photons the flow is that on the warm film, with the superfluid fraction of each place; the '
            'waves have that of the mean temperature.\n\n'
            f'In a time_dependent study the {LIGHT_DRIVE_FEATURE} heats film and solid step by step (heat_physics of '
            'an axisymmetric model, or a solid of one temperature): the steady warming builds up in the run itself, '
            'from the film at rest without light, so steady_photons is refused there. Not in time: light that runs '
            'both ways around the axis, a solid that vibrates (with a flow or without), vortices that move '
            'on a round film (without vortex_motion one stays where it is and counts as its flow averaged around the '
            'axis), any vortex or flow on a 3D film.\n\nOn a solid that vibrates '
            '(coupling solid_superfluid_motion) the heat pushes film and solid together: the film as above, '
            'the solid by the thermal expansion alpha of its materials, whose strain makes heat too (thermoelastic '
            'damping is then in Q). The push of the heat on both is then compared with that of the light on both. '
            'Needs heat_physics; set it here, not at the solid. steady_photons warm film and solid; vibrations, '
            'stiffness and alpha of the solid stay those before that heat, and its steady expansion is left out (a '
            'note says how large it is).'),
        apply=_apply_heating, validate=_validate_heating, grids=FILM_GRIDS),
    FeatureType(
        LIGHT_DRIVE_FEATURE, 'Laser that drives the film', 'source', None, result_kind='xy',
        params=(
            Param('photon_number', 'float', None, label='Photons in the resonance', unit='1', min=0.0,
                  min_exclusive=True, help='Mean number at the given detuning. In a run in time: with the film at rest '
                                           'and cold; it changes as the film moves the resonance under the laser.',
                  tip='Mean number of photons the laser keeps in the resonance.'),
            Param('detuning', 'float', None, label='Detuning', unit='1',
                  help='Laser minus resonance in linewidths, > 0: laser above (blue). -0.5 and 0.5 are the steepest '
                       'points of the line. In a run in time: from the resonance of the film at rest without light, '
                       'the laser stays there.',
                  tip='How far the laser is from the resonance, in linewidths.\n\n0.5: half a linewidth above it.'),
            Param('modulation', 'float', 0.0, label='Modulation of the power', unit='1', min=0.0,
                  help='Relative peak amplitude m of the laser power, 1 + m cos(omega t), at the frequencies of the '
                       'study; results are linear in it. 0: constant laser, with another drive on the film.',
                  tip='How strongly the laser power is modulated.\n\n0: constant; then something else must drive the '
                      'film.'),
            Param('modulation_frequency', 'float', None, label='Modulation frequency', unit='Hz', min=0.0,
                  min_exclusive=True, optional=True,
                  help='Of a time_dependent study: power x (1 + m sin(2 pi f (t - switch_on))), m = modulation up to '
                       '1. A frequency_response study takes its own frequencies.',
                  tip='How fast the laser power goes up and down in a run in time.'),
            Param('switch_on', 'float', 0.0, label='Switch the laser on at', unit='s', min=0.0,
                  help='Of a time_dependent study: no light before this time.',
                  tip='When the laser starts in a run in time.'),
            Param('rise_time', 'float', 0.0, label='Rise time', unit='s', min=0.0,
                  help='Of a time_dependent study: from switch_on on the power rises as sin^2 over this time. 0: at '
                       'once, which itself starts waves. Several periods of the wave of interest start it gently.',
                  tip='How long the laser takes to reach full power in a run in time.\n\n0: at once.'),
            Param('switch_off', 'float', None, label='Switch the laser off at', unit='s', min=0.0, optional=True,
                  help='Of a time_dependent study: from this time on the power falls to 0 (fall_time), a modulation '
                       'with it. Not before switch_on + rise_time. Empty: the laser stays on. The film goes on: its '
                       'waves ring, the heat flows away.',
                  tip='When the laser starts to go off in a run in time: a light pulse.\n\nEmpty: it stays on.'),
            Param('fall_time', 'float', 0.0, label='Fall time', unit='s', min=0.0,
                  help='Of a time_dependent study: from switch_off on the power falls as cos^2 over this time. 0: at '
                       'once. The steps of the whole run are at most 1/20 of the shorter one of rise_time and '
                       'fall_time.',
                  tip='How long the laser takes to go off in a run in time.\n\n0: at once.')),
        summary='A laser near the light resonance: film waves change the light, the light pushes and warms the film, '
                'and this loop damps the waves or lets them grow.',
        description=(
            f'With {LIGHT_HEATING_FEATURE} and typed light. Frequency_response studies: every drive of the film is '
            'answered with the light in the loop: radiation pressure and heat of the absorbed light follow the shift '
            'of the resonance by the film, through the linewidth of the light. Series vs frequency [Hz]: '
            'photon_modulation (relative change of the photon number), resonance_shift [Hz], loop_gain (light and film '
            'once around; 1: a wave that keeps itself going), solid_heating [K], the largest temperature change in the '
            'solid. Scalars loop_gain_re and loop_gain_im belong to the last frequency. A warning names a wave that '
            'grows by itself: the steady response does not exist then. '
            'Time_dependent studies: the film moves the resonance, the number of photons follows at once (refused '
            'for a linewidth below 20 x the fastest wave of the run), radiation pressure and heat act on the moving '
            'film, and film and solid warm, so a wave that feeds itself grows until it swings steadily, and one '
            'that is cooled dies out. switch_on and switch_off make a pulse. '
            'Series vs time [s]: photon_number, resonance_shift [Hz] against the film at '
            'rest at the start, absorbed_power [W] of the whole body, solid_heating [K], the largest in the solid, '
            'with a vortex_motion vortex_shift [Hz], the part of resonance_shift from the dent that moving vortices '
            'carry through the film (none of slowly drying helium; the film shown keeps the dent of the start); '
            'scalars of these names hold the last values. The notes of the result tell the photon number from which '
            'a wave grows and the swing it should reach. An initial_mode near that swing saves the time of growing. '
            'The balances are in the conservation checks.'),
        apply=_apply_drive, result=_drive_result, validate=_validate_light_drive, grids=FILM_GRIDS),
)
