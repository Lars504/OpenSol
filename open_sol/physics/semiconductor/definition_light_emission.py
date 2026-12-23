"""Model-layer pieces of light emission in drift_diffusion (light_emission.LightEmission,
travelling_light.TravellingLight): the light_emission feature (LED, optical amplifier or laser diode), the light_profile
result along a 3D device, scalar outputs, validation, memory / run-time estimates and solve-method step; imported by
definition.py."""
from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import FLOAT64_BYTES
from ...core.mirror import mirror_faces
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import is_axisymmetric
from ...model.expressions import is_identifier
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from .carrier_models import BOLTZMANN
from .definition_quantum_well import QUANTUM_WELL_FEATURE_TYPE, has_quantum_well
from .definition_transient import is_transient
from .light_emission import (AMPLIFIER, LASER, LED, LIGHT_MODES, LinearGain, LogarithmicGain, TabulatedEmission,
                             TabulatedGain)
from .quantum_well_layer import WellLaw
from .solver import light_scalar_prefixes

LIGHT_FEATURE_TYPE = 'light_emission'
LIGHT_PROFILE_FEATURE = 'light_profile'
_GUIDED = (('mode', (AMPLIFIER, LASER)),)
_LASER = (('mode', (LASER,)),)
_UNIFORM_LIGHT, _TRAVELLING = 'uniform', 'travelling'
_GAUSSIAN, _UNIFORM, _EXPRESSION = 'gaussian', 'uniform', 'expression'
_LOGARITHMIC, _LINEAR, _TABLE, _WELLS = 'logarithmic', 'linear', 'table', 'quantum_well'
_ARRAYS_PER_CELL = 8             # float64 window arrays: mask, profile, loss share, photon row, column, response
_NUMPY_CALLS = 40                 # numpy calls of the light terms per coupled iteration (guess)
_WAVE_NUMPY_CALLS = 100            # ... of light that travels along the device (guess)
_PHOTON_ROW = 'photon balance of the laser (row, column, response; float64)'
_WAVE_ROWS = 'light along the device (a column and a response per plane; float64)'
_WAVE_ARRAYS_PER_PLANE = 3         # window-sized arrays of 3 unknowns per site: B, W and the kept W of the last factor
# report quantities in table order and their units
_UNITS = {'voltage': 'V', 'injected_current': 'A', 'output_power': 'W', 'output_power_left': 'W',
          'output_power_right': 'W', 'input_power': 'W', 'amplifier_gain': '1', 'mode_power': 'W', 'added_power': 'W',
          'modal_gain': '1/m', 'net_gain': '1/m', 'threshold_gain': '1/m', 'confinement': '1',
          'photons_per_length': '1/m', 'density_mean': '1/m^3',
          'density_max': '1/m^3', 'spontaneous_rate': '1/s', 'stimulated_rate': '1/s',
          'active_recombination_rate': '1/s', 'spontaneous_power': 'W', 'internal_quantum_efficiency': '1',
          'wall_plug_efficiency': '1', 'quasi_fermi_separation': 'eV', 'photon_energy': 'eV'}


# ---- feature ----
def _gain_law(values):
    """Gain law of the resolved feature values (None for an LED); ValueError for unusable numbers."""
    if values['mode'] == LED:
        return None
    if values['gain_model'] == _LOGARITHMIC:
        return LogarithmicGain(values['gain_slope'], values['transparency_density'])
    if values['gain_model'] == _LINEAR:
        return LinearGain(values['differential_gain'], values['transparency_density'])
    if values['gain_model'] == _WELLS:
        return WellLaw()   # its table: QuantumWellLayer.prepare
    if not values['gain_table']:
        raise ValueError("gain_model 'table' needs a gain_table")
    return TabulatedGain(*zip(*values['gain_table']))


def _emission_law(values):
    return TabulatedEmission(*zip(*values['spontaneous_table'])) if values['spontaneous_table'] else None


def _options(values) -> dict:
    """Keyword options of light_emission.LightEmission of the resolved feature values."""
    options = {'length': values['length'], 'extraction': values['extraction_efficiency'], 'gain': _gain_law(values),
               'emission': _emission_law(values)}
    if values['mode'] != LED:
        options.update(group_index=values['group_index'], internal_loss=values['internal_loss'],
                       confinement=values['confinement'])
    if values['mode'] == LASER:
        options.update(spontaneous_factor=values['spontaneous_factor'], quality_factor=values['quality_factor'],
                       reflectivities=(values['reflectivity_left'], values['reflectivity_right']))
    elif values['mode'] == AMPLIFIER:
        options['power'] = values['power']
        if _travels(values):
            options['residual_reflectivity'] = values['residual_reflectivity']
    return options


def _travels(values) -> bool:
    """Whether the light of these feature values changes along the device."""
    return values.get('mode', LED) != LED and values.get('longitudinal', _UNIFORM_LIGHT) == _TRAVELLING


def _apply(ctx, solver, feature_spec, values, selection):
    profile = {}
    if values['mode'] != LED:
        profile.update(light_axis=values['light_axis'], travelling=_travels(values))
        if values['mode_profile'] == _GAUSSIAN:
            axes = 'xyz' if ctx.spec.is_3d else 'xy'
            profile['gaussian'] = tuple(tuple(values[f'{name}_{axis}'] for axis in axes)
                                        for name in ('mode', 'mode_width'))
        elif values['mode_profile'] == _EXPRESSION:
            profile['intensity'] = ctx.eval_field(values['mode_intensity'])
    name = solver.set_light_emission(feature_spec.name, ctx.domain_mask(selection.entities), values['mode'],
                                     values['wavelength'], **profile, **_options(values))
    if values['mode'] == AMPLIFIER:
        ctx.follow_parameters(feature_spec.params, values, ('power',), solver.set_light_power, solver,
                              f"feature '{feature_spec.name}'")
    return name


def _result(session, solver, name, feature_spec, options):
    report = solver.light_report()
    columns = [key for key in _UNITS if key in report]
    return {'kind': 'table', 'columns': ['feature'] + columns, 'units': [''] + [_UNITS[key] for key in columns],
            'rows': [[name] + [float(report[key]) for key in columns]], **{key: float(report[key]) for key in columns}}


def _geometry_errors(vctx, physics_spec, settings, values) -> list:
    """Texts of what the model's dimensions cannot hold of a guided mode (set_light_emission and set_planes raise the
    same)."""
    mode, three_d, travels, axis = values['mode'], vctx.spec.is_3d, _travels(values), values['light_axis']
    texts = []
    if is_axisymmetric(settings) and not three_d:
        if mode != LASER or travels or values['quality_factor'] is None:
            texts.append(f"mode '{mode}' needs a planar 2D cross-section (the light travels along z) or a 3D model; an "
                         f"axisymmetric model takes mode '{LED}', or '{LASER}' with a quality_factor")
    elif travels and not three_d:
        texts.append(f"longitudinal '{_TRAVELLING}' needs a 3D model: in a 2D cross-section the light has one power "
                     'along z')
    if travels and mode == LASER and values['quality_factor'] is not None:
        texts.append(f"longitudinal '{_TRAVELLING}' lets the light out through the facets: clear the quality_factor")
    if values['mode_profile'] == _GAUSSIAN:
        for name in 'xyz' if three_d else 'xy':
            if values[f'mode_width_{name}'] is not None and values[f'mode_{name}'] is None:
                texts.append(f'mode_width_{name} needs the mode centre mode_{name}')
        if not three_d and values['mode_width_z'] is not None:
            texts.append('mode_width_z needs a 3D model')
        if three_d and travels and values[f'mode_width_{axis}'] is not None:
            texts.append(f"light that travels along {axis} has no half-width along it: clear mode_width_{axis}")
    images = [face for face in mirror_faces(vctx.spec, physics_spec.name) if face[0] == axis] if three_d else []
    by_mirrors = mode == LASER and values['quality_factor'] is None
    if images and by_mirrors and values['reflectivity_left'] != values['reflectivity_right']:
        texts.append(f'the mirror plane {images[0]} across the light path needs equal reflectivities: the device must '
                     'be the same from both ends')
    if images and travels and mode == AMPLIFIER:
        texts.append(f'the mirror plane {images[0]} lies across the light path: an amplifier with its input at one end '
                     'is not symmetric along the light; draw the whole length')
    if len(images) > 1 and (travels or by_mirrors):
        texts.append('mirror planes at both ends of the light path leave no facet')
    return texts


def _validate(vctx, physics_spec, feature_spec, values):
    """Laws and options as the build makes them (LightEmission raises the same), the needs of the profile and the
    geometry (_geometry_errors), no transient of a laser or of light along the device and no small signal of the latter;
    a warning for Boltzmann statistics at inversion."""
    path = feature_path(physics_spec, feature_spec)
    issues = []

    def error(text):
        issues.append(Issue('error', path, text))

    for law in (_gain_law, _emission_law):
        try:
            law(values)
        except ValueError as exc:
            error(str(exc))
        except ImportError:   # scipy missing: reported by the linear solver's validation
            pass
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    mode = values['mode']
    others = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type == LIGHT_FEATURE_TYPE and feature is not feature_spec]
    if others:
        error(f"one {LIGHT_FEATURE_TYPE} per physics (also {', '.join(others)}): its active region may select several "
              'domains, which share one gain law and one mode')
    if mode == LED:
        return issues
    if values['gain_model'] == _WELLS and not has_quantum_well(physics_spec):
        error(f"gain_model '{_WELLS}' takes the gain of a {QUANTUM_WELL_FEATURE_TYPE} feature on the same domains: "
              'there is none')
    for text in _geometry_errors(vctx, physics_spec, settings, values):
        error(text)
    if values['mode_profile'] == _UNIFORM and values['confinement'] is None:
        error(f"mode_profile '{_UNIFORM}' (over the active region) needs the confinement factor")
    if values['mode_profile'] == _EXPRESSION and values['mode_intensity'] is None:
        error(f"mode_profile '{_EXPRESSION}' needs a mode_intensity")
    if (mode == LASER and values['quality_factor'] is None
            and not values['reflectivity_left'] * values['reflectivity_right'] < 1.0):
        error('one of the mirror reflectivities must be < 1: without a mirror loss no light leaves')
    travels = _travels(values)
    if (mode == LASER or travels) and is_transient(settings, vctx.study_type):
        error(f"mode '{mode}'{' with travelling light' if travels else ''} has no transient: its photon balance is "
              "solved in steady state; use time_stepping 'quasi_static'"
              + ('' if travels else ', or a frequency_response study for the modulation response'))
    if (travels and vctx.study_type == FREQUENCY_RESPONSE_STUDY
            and vctx.spec.study.solves(physics_spec.name)):
        error(f"longitudinal '{_TRAVELLING}' has no small-signal response (the delay of the light along the device is "
              f"not modelled): use longitudinal '{_UNIFORM_LIGHT}' in a {FREQUENCY_RESPONSE_STUDY} study")
    if settings.get('statistics', BOLTZMANN) == BOLTZMANN:
        issues.append(Issue('warning', path, "statistics 'boltzmann': a layer with gain is degenerate (n p far above "
                                             "N_c N_v), so its voltage comes out too low; use 'fermi_dirac'"))
    return issues


LIGHT_FEATURE = FeatureType(
    LIGHT_FEATURE_TYPE, 'Light emission', 'domain_condition', 'domain', result_kind='table',
    params=(
        Param('mode', 'choice', LED, label='Device', choices=LIGHT_MODES,
              choice_labels=((LED, 'LED (spontaneous emission)'), (AMPLIFIER, 'Optical amplifier (given power)'),
                             (LASER, 'Laser (power from the cavity)')),
              help="'led': spontaneous emission only. 'amplifier': one guided mode of the given power takes stimulated "
                   "emission (or is absorbed). 'laser': the power of the mode follows from the photon balance of the "
                   'cavity, solved with the carriers.',
              tip='What the active region is part of: a light-emitting diode, an amplifier for light that is sent in, '
                  'or a laser that makes its own light above threshold.'),
        Param('wavelength', 'float', 1.55e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
              help='Vacuum wavelength of the light; photon energy h c / lambda (LED: the mean of its spectrum). Gain '
                   'tables hold the gain at this wavelength.',
              tip='Wavelength of the emitted light in vacuum.'),
        Param('length', 'float', 3e-4, label='Device length', unit='m', min=0.0, min_exclusive=True,
              help='Planar 2D: length along z; powers, rates and injected_current of the result are the cross-section '
                   "x this length, and a laser's mirror loss is ln(1 / (R_1 R_2)) / (2 length). Contact results stay "
                   'per metre. Unused when axisymmetric or 3D: the whole device is meshed, its length in the mirror '
                   'loss is the model size along light_axis (x 2 for a mirror plane across it).',
              tip='How long the device is out of the drawing plane; for a laser the distance between its mirrors.'),
        Param('extraction_efficiency', 'float', 1.0, label='Extraction efficiency', unit='1', min=0.0, max=1.0,
              help='Share of the spontaneous photons (outside the guided mode) that leaves the device; the rest is '
                   'absorbed as heat (no photon recycling). 1 is the internal emission; one flat face of a chip of '
                   'index n in air lets about 1 / (4 n^2) out (~2 % at n = 3.5).',
              tip='How much of the light made in all directions gets out of the chip instead of heating it.'),
        Param('spontaneous_table', 'table', None, label='Spontaneous emission table', optional=True,
              columns=(('density', '1/m^3'), ('rate', '1/(m^3 s)')), min=0.0,
              help='R_sp(N) at n = p = N, densities increasing (quantum_well.gain_table); R_sp(N) / N^2 then replaces '
                   'the material radiative_recombination in these cells: cubic in ln N, constant below the first '
                   'row. Empty: the emission of the quantum_well feature on these cells, without one the material '
                   'coefficient B.',
              tip='Radiative recombination rate versus carrier density, e.g. from a quantum-well calculation; empty '
                  "uses the quantum wells of these domains, or the material's radiative coefficient."),
        Param('gain_model', 'choice', _LOGARITHMIC, label='Gain law', choices=(_LOGARITHMIC, _LINEAR, _TABLE, _WELLS),
              choice_labels=((_LOGARITHMIC, 'Logarithmic'), (_LINEAR, 'Linear'), (_TABLE, 'Table'),
                             (_WELLS, 'From the quantum wells')), visible_if=_GUIDED,
              help='Material gain g(N) [1/m] of the mode in the selected cells, N = sqrt(n p): logarithmic g_0 ln(N / '
                   'N_tr) (below N_tr its tangent g_0 (N / N_tr - 1)), linear a (N - N_tr), a table, or '
                   "'quantum_well': calculated by the quantum_well feature whose selection holds these cells.",
              tip='How the gain of the active layer grows with the carrier density. Logarithmic suits quantum wells, '
                  'linear thick layers; with a quantum-well feature the gain is calculated from its layers.'),
        Param('gain_slope', 'float', 1.5e5, label='Gain coefficient g0', unit='1/m', min=0.0, min_exclusive=True,
              visible_if=(('gain_model', (_LOGARITHMIC,)),),
              help='g_0 of g_0 ln(N / N_tr), per volume of the wells; also the absorption of the unpumped layer. The '
                   'default is a round number, no material.',
              tip='Gain added each time the carrier density grows by a factor 2.7.'),
        Param('differential_gain', 'float', 5e-20, label='Differential gain', unit='m^2', min=0.0, min_exclusive=True,
              visible_if=(('gain_model', (_LINEAR,)),),
              help='a = dg / dN of the linear law (5e-20 m^2 = 5e-16 cm^2; a round number, no material).',
              tip='Gain added per carrier density.'),
        Param('transparency_density', 'float', 2e24, label='Transparency density', unit='1/m^3', min=0.0,
              min_exclusive=True, visible_if=(('gain_model', (_LOGARITHMIC, _LINEAR)),),
              help='N_tr where the light is neither absorbed nor amplified. At n = p = N_tr the Fermi separation of '
                   'the active material should equal the photon energy: a run warning gives the difference when it is '
                   'over 2 kT (choose band_gap, dos_conduction, dos_valence and n_intrinsic of the well material '
                   'accordingly: quantum_well.well_material).',
              tip='Carrier density at which the active layer stops absorbing and starts to amplify.'),
        Param('gain_table', 'table', None, label='Gain table', optional=True,
              columns=(('density', '1/m^3'), ('gain', '1/m')), visible_if=(('gain_model', (_TABLE,)),),
              help='Rows (N, g) at the wavelength, densities increasing (quantum_well.gain_table makes them): monotone '
                   'cubic in ln N, tangent below the first row; a converged density above the last row is refused '
                   "(model_check 'warning': extrapolated).",
              tip='Gain versus carrier density, e.g. from a quantum-well calculation.'),
        Param('group_index', 'float', 3.8, label='Group index', unit='1', min=1.0, visible_if=_GUIDED,
              help='n_g of the guided mode (v_g = c / n_g), e.g. of em_modes. It sets the photon density at '
                   'a given power, not the steady output power of a laser.',
              tip='Sets how fast the light travels in the waveguide.'),
        Param('internal_loss', 'float', 1000.0, label='Internal loss', unit='1/m', min=0.0, visible_if=_GUIDED,
              help='alpha_i of the mode besides the gain of the active region (free carriers, scattering); its light '
                   'becomes heat where the mode is. 1000 1/m = 10 1/cm.',
              tip='Share of the guided light lost per metre by absorption and scattering.'),
        Param('longitudinal', 'choice', _UNIFORM_LIGHT, label='Light along the device',
              choices=(_UNIFORM_LIGHT, _TRAVELLING),
              choice_labels=((_UNIFORM_LIGHT, 'One power (mean)'), (_TRAVELLING, 'Travelling waves (3D)')),
              visible_if=_GUIDED,
              help="'uniform': one photon number of the whole mode. 'travelling' (3D models, tensor mesh): a wave each "
                   'way along light_axis, dP / dz = (G(z) - alpha_i) P, G(z) the modal gain of each plane of cells at '
                   'the carriers its light leaves there: gain saturation along an amplifier, longitudinal hole burning '
                   'in a laser. One more linear solve per plane and matrix factorisation; use enough planes that the '
                   'power changes by less than 2 in each.',
              tip='Whether the light has the same power everywhere or grows and falls along the device.'),
        Param('light_axis', 'choice', 'z', label='Light axis', choices=('x', 'y', 'z'), visible_if=_GUIDED,
              help='3D models: axis along which the light travels from facet to facet, the left mirror (or the input '
                   'of an amplifier) at its low end; the model spans the device along it. Unused in 2D (z).',
              tip='Direction of the light in a 3D device.'),
        Param('mode_profile', 'choice', _GAUSSIAN, label='Mode profile', choices=(_GAUSSIAN, _UNIFORM, _EXPRESSION),
              choice_labels=((_GAUSSIAN, 'Gaussian'), (_UNIFORM, 'Uniform in the active region'),
                             (_EXPRESSION, 'Expression')), visible_if=_GUIDED,
              help='Transverse intensity phi(x, y), integral 1 over the cross-section: gaussian (mode_x, mode_y, '
                   'mode_width_x, mode_width_y), uniform over these cells (needs confinement), or the expression '
                   'mode_intensity normalised over the drawn cross-section (which must hold the whole mode, else give '
                   'confinement). 3D and axisymmetric: the distribution of the photons in the volume, integral 1; '
                   'a Gaussian has a half-width per axis (none along light_axis: uniform along it), an expression '
                   'is normalised over the volume, with travelling light over every plane across light_axis.',
              tip='Where in the cross-section the guided light is. Wells in the middle of the mode are amplified and '
                  'emptied most.'),
        Param('mode_x', 'float', None, label='Mode centre x', unit='m', optional=True,
              visible_if=(('mode_profile', (_GAUSSIAN,)),), help='Centre of the Gaussian along x.',
              tip='Horizontal position of the brightest point of the mode.'),
        Param('mode_y', 'float', None, label='Mode centre y', unit='m', optional=True,
              visible_if=(('mode_profile', (_GAUSSIAN,)),), help='Centre of the Gaussian along y.',
              tip='Vertical position of the brightest point of the mode.'),
        Param('mode_width_x', 'float', None, label='Mode half-width x', unit='m', min=0.0, min_exclusive=True,
              optional=True, visible_if=(('mode_profile', (_GAUSSIAN,)),),
              help='w_x of exp(-2 (x - mode_x)^2 / w_x^2) (intensity e^-2 half-width); empty: uniform along x over the '
                   'drawn cross-section (a narrow strip of a wide stripe).',
              tip='Horizontal distance over which the light falls to 14 % of its peak; empty means even across the '
                  'drawing.'),
        Param('mode_width_y', 'float', None, label='Mode half-width y', unit='m', min=0.0, min_exclusive=True,
              optional=True, visible_if=(('mode_profile', (_GAUSSIAN,)),), help='w_y, as mode_width_x.',
              tip='Vertical distance over which the light falls to 14 % of its peak; empty means even across the '
                  'drawing.'),
        Param('mode_z', 'float', None, label='Mode centre z', unit='m', optional=True,
              visible_if=(('mode_profile', (_GAUSSIAN,)),), help='3D: centre of the Gaussian along z.',
              tip='Position of the brightest point of the mode along z in a 3D model.'),
        Param('mode_width_z', 'float', None, label='Mode half-width z', unit='m', min=0.0, min_exclusive=True,
              optional=True, visible_if=(('mode_profile', (_GAUSSIAN,)),), help='3D: w_z, as mode_width_x.',
              tip='Distance along z over which the light falls to 14 % of its peak (3D); empty means even along z.'),
        Param('mode_intensity', 'float', None, label='Mode intensity', unit='1', optional=True, field_dependent=True,
              visible_if=(('mode_profile', (_EXPRESSION,)),),
              help='Intensity of x, y >= 0 in any unit, e.g. exp(-2 * ((x - 2e-6) / 1e-6)**2) * exp(-abs(y - 1e-6) / '
                   '2e-7); shape of an em_modes field entered as an expression. A resonance (3D, axisymmetric with x = '
                   'r): index^2 |E|^2, the density of its electric energy, also of z in 3D.',
              tip='Brightness of the mode as a formula of the coordinates; its scale does not matter.'),
        Param('confinement', 'float', None, label='Confinement factor', unit='1', min=0.0, min_exclusive=True, max=1.0,
              optional=True, visible_if=_GUIDED,
              help='Gamma, the share of the mode power in the selected cells, e.g. of an em_modes solution: scales the '
                   'profile there. Empty: the overlap of the profile.',
              tip='Share of the guided light that is inside the active layer; a few percent for quantum wells.'),
        Param('power', 'float', 1e-3, label='Optical power', unit='W', min=0.0, follows_parameters=True,
              visible_if=(('mode', (AMPLIFIER,)),),
              help='Power P of the guided light at this cross-section (both directions together); power empties the '
                   'wells: the modal gain saturates. A length of amplifier: integrate dP / dz = net_gain(P) P over a '
                   "sweep of it. longitudinal 'travelling': the power that enters the guide at the low end of "
                   'light_axis (facet and coupling loss taken off); its sweep gives gain and saturation power. '
                   'Follows reuse_build.',
              tip='Power of the light in the amplifier, or at its input when the light travels along a 3D device.'),
        Param('residual_reflectivity', 'float', 0.0, label='Residual facet reflectivity', unit='1', min=0.0, max=0.99,
              visible_if=(('mode', (AMPLIFIER,)), ('longitudinal', (_TRAVELLING,))),
              help='Power reflectivity of both facets of the amplifier (0: perfect coatings). The powers of the waves '
                   'add, so this is the gain averaged over the ripple of the facets, not the ripple.',
              tip='Share of the light the coated end faces of the amplifier still send back.'),
        Param('reflectivity_left', 'float', 0.32, label='Reflectivity, left mirror', unit='1', min=0.0,
              min_exclusive=True, max=1.0, visible_if=_LASER,
              help='R_1 of the power; a cleaved facet of index n: ((n - 1) / (n + 1))^2, ~0.3 at n = 3.5.',
              tip='Share of the light the first mirror sends back into the laser.'),
        Param('reflectivity_right', 'float', 0.32, label='Reflectivity, right mirror', unit='1', min=0.0,
              min_exclusive=True, max=1.0, visible_if=_LASER, help='R_2 of the power, as reflectivity_left.',
              tip='Share of the light the second mirror sends back into the laser.'),
        Param('quality_factor', 'float', None, label='Quality factor of the resonator', unit='1', min=0.0,
              min_exclusive=True, optional=True, visible_if=_LASER,
              help='Q of a laser without facets (vertical cavity, disk, photonic crystal), instead of the '
                   'reflectivities: alpha_m = 2 pi n_g / (wavelength Q), all of it output. Q of the empty resonator, '
                   'e.g. of an eigenfrequency study with lossless materials; absorption goes to internal_loss. '
                   'group_index is then that of the active material. The way of a laser in an axisymmetric model.',
              tip='How long light stays in a resonator without end mirrors; empty for a laser with two facets.'),
        Param('spontaneous_factor', 'float', 1e-4, label='Spontaneous emission factor', unit='1', min=0.0, max=1.0,
              visible_if=_LASER,
              help='beta: share of the spontaneous photons emitted into the lasing mode (~1e-5 to 1e-4 for edge '
                   'emitters, a rough range); it rounds the threshold and hardly changes the light above it.',
              tip='Share of the randomly emitted light that lands in the laser mode; it starts the laser.')),
    summary='Makes the selected layers of a diode emit light: an LED, an optical amplifier or a laser diode. Reports '
            'power, gain and efficiency; sweep a contact voltage or current for the light-current curve and threshold.',
    description='The selected semiconductor cells recombine radiatively: R_sp = B(N) (n p - n_i^2 gamma) (material B '
                'or spontaneous_table, or that of a quantum_well feature; '
                'replacing the material term), and by stimulated emission into a guided mode, '
                'R_st = g(N) P phi(x, y) / (h nu), N = sqrt(n p), g < 0 absorbing; both in the carrier balance, its '
                'exact Jacobian, field recombination, the contact currents and the heat. mode laser: the power obeys '
                'G = integral of g phi = alpha_i + alpha_m - (spontaneous share), alpha_m = ln(1 / (R_1 R_2)) / (2 '
                'length), solved with the carriers in one Newton system, so a voltage sweep, or a current source of an '
                "external_circuit, crosses the threshold. Result 'table' and extras (whole device, mirror images "
                'included): voltage, injected_current [A], output_power [W] (laser: both facets, with _left / _right; '
                "LED: extracted), with longitudinal 'travelling' of an amplifier input_power, output_power (at the far "
                'end) and amplifier_gain = their ratio, mode_power (guided, mean along the cavity), '
                'added_power (amplifier: net_gain x mode_power x length; travelling: output at both ends - input), '
                'modal_gain, net_gain, threshold_gain [1/m], confinement, photons_per_length, densities, rates [1/s], '
                'internal_quantum_efficiency = q (spontaneous + stimulated rate) / current, wall_plug_efficiency, '
                'quasi_fermi_separation and photon_energy [eV]. Scalars for sweeps: light_power_<name>, '
                'modal_gain_<name>, quantum_efficiency_<name>, amplifier_gain_<name>. Carriers of a well are the '
                'bulk carriers of its material in the drift-diffusion: no subbands and no capture delay, so give '
                'that material a band gap and densities of states with the quasi-Fermi separation of the well '
                '(the feature quantum_well does it, with gain and emission; scripts: '
                'quantum_well.well_material). 3D: the light travels along light_axis, with one photon number of the '
                "mode (longitudinal 'uniform') or, 'travelling', with a forward and a backward wave between the "
                'facets (light_profile gives them along the device); a resonator laser (vertical cavity, disk) has a '
                'quality_factor instead of mirrors, in 3D or axisymmetric models. In 2D light and carriers are the '
                'same all along the length. No standing wave: its hole burning over half a wavelength is averaged. '
                'One mode of one wavelength; no gain compression, no change of the mode by the carriers, no photon '
                'recycling. Heat: electrical power - light (dissipated_power). radiative_escape in '
                'semiconductor_heat_dissipation acts outside these cells only. A laser has no transient '
                "(time_stepping 'transient' is refused); frequency_response with small_signal_response quantity = "
                "this feature's name gives the modulation response of a laser or LED [W]; longitudinal 'travelling' "
                'has neither. Tensor meshes.',
    apply=_apply, result=_result, validate=_validate, grids=(TENSOR_MESH,))


# ---- light along the device ----
_PROFILE_SERIES = {'forward_power': 'W', 'backward_power': 'W', 'modal_gain': '1/m', 'density': '1/m^3'}


def _apply_profile(ctx, solver, feature_spec, values, selection):
    return LIGHT_PROFILE_FEATURE


def _profile_result(session, solver, name, feature_spec, options):
    values = solver.light_along()
    return {'kind': 'xy', 'x': values['position'], 'x_label': f"Position along {values['light_axis']}", 'x_unit': 'm',
            'y_label': 'Light along the device', 'series': {key: values[key] for key in _PROFILE_SERIES},
            'series_units': dict(_PROFILE_SERIES)}


def _validate_profile(vctx, physics_spec, feature_spec, values):
    light = _light_feature(physics_spec)
    if light is None or not _travels(_raw_params(light)):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{LIGHT_PROFILE_FEATURE} reads a {LIGHT_FEATURE_TYPE} of mode '{AMPLIFIER}' or '{LASER}' with "
                      f"longitudinal '{_TRAVELLING}': there is none")]
    return []


LIGHT_PROFILE = FeatureType(
    LIGHT_PROFILE_FEATURE, 'Light along the device', 'monitor', None, params=(), result_kind='xy',
    summary='Power of the light, gain and carrier density along a 3D laser or amplifier.',
    description="Result 'xy' versus the position along the light axis, one point per plane of cells of a "
                f"{LIGHT_FEATURE_TYPE} with longitudinal '{_TRAVELLING}': series forward_power and backward_power [W] "
                '(means over the plane), modal_gain [1/m] and density [1/m^3], the mean of sqrt(n p) over the active '
                'cells of the plane (nan without any).',
    apply=_apply_profile, result=_profile_result, validate=_validate_profile, grids=(TENSOR_MESH,))


# ---- physics level ----
def _light_feature(physics_spec):
    """The first enabled light_emission feature, or None."""
    return next((feature for feature in physics_spec.features
                 if feature.enabled and feature.type == LIGHT_FEATURE_TYPE), None)


def _raw_params(feature) -> dict:
    return feature.params if isinstance(feature.params, dict) else {}


def _mode_of(feature) -> str:
    mode = _raw_params(feature).get('mode', LED)
    return mode if mode in LIGHT_MODES else LED   # another value: reported by validate


def light_scalar_names(physics_spec) -> list:
    """Scalar outputs of the light_emission feature (DriftDiffusionPhysics.scalars)."""
    feature = _light_feature(physics_spec)
    if feature is None or not is_identifier(feature.name):
        return []
    return [f'{prefix}{feature.name}'
            for prefix in light_scalar_prefixes(_mode_of(feature), _travels(_raw_params(feature)))]


def light_output_name(physics_spec):
    """Name of the feature whose light output small_signal_response can report (laser of one photon number, LED), else
    None."""
    feature = _light_feature(physics_spec)
    absent = feature is None or _mode_of(feature) == AMPLIFIER or light_travels(physics_spec)
    return None if absent else feature.name


def light_travels(physics_spec) -> bool:
    """Whether the light of the physics changes along the device (TravellingLight)."""
    feature = _light_feature(physics_spec)
    return feature is not None and _travels(_raw_params(feature))


def photon_columns(physics_spec, mesh) -> int:
    """Photon numbers the carriers see as unknowns, each one more linear solve per factorisation: 0, 1 (laser) or the
    planes of cells along the light axis (mesh: the estimate of the physics' mesh)."""
    feature = _light_feature(physics_spec)
    if feature is None:
        return 0
    if not light_travels(physics_spec):
        return int(_mode_of(feature) == LASER)
    axis = 'xyz'.find(str(_raw_params(feature).get('light_axis', 'z')))
    counts = () if mesh is None else mesh.window_axis_cells
    return int(counts[axis]) if 0 <= axis < len(counts) else 1   # a wrong axis: reported by validate


def light_memory_items(physics_spec, sites, mesh=None) -> list:
    """Host items of the feature's per-site arrays."""
    if _light_feature(physics_spec) is None:
        return []
    columns = photon_columns(physics_spec, mesh)
    items = [(_PHOTON_ROW if columns and not light_travels(physics_spec) else 'light emission arrays (float64)',
              _ARRAYS_PER_CELL * FLOAT64_BYTES * int(sites))]
    if light_travels(physics_spec):
        items.append((_WAVE_ROWS, _WAVE_ARRAYS_PER_PLANE * 3 * FLOAT64_BYTES * int(sites) * columns))
    return items


def light_numpy_calls(physics_spec) -> int:
    if _light_feature(physics_spec) is None:
        return 0
    return _NUMPY_CALLS + _WAVE_NUMPY_CALLS * light_travels(physics_spec)


def photon_solves(iterations, chord_steps, columns=1) -> tuple:
    """(iterations, chord steps) of coupled Newton solves with `columns` photon unknowns: as many more solves on every
    new factor (a solve without a factorisation counts as a chord step)."""
    more = columns * (iterations - chord_steps)
    return iterations + more, chord_steps + more


def _waves_method_step(labels, planes) -> MethodStep:
    return MethodStep(
        'photons', 'Follow the light along the device',
        f'The mean light in each of the {planes} planes of cells along the device and the two waves on their faces are '
        'unknowns of the Newton steps as well. Each new set of factors is used once for the carriers alone and once '
        'per plane for their answer to more light there; a small dense system then gives the light. The gain of a '
        'plane falls where its light has used up carriers.',
        terms=('newton',),
        creates=tuple(HeldObject(label) for label in labels),
        equation=(r'\frac{\mathrm{d} P_{+}}{\mathrm{d} z} &= \left( G(z) - \alpha_{i} \right) P_{+} + \frac{S}{2}, '
                  r'\quad -\frac{\mathrm{d} P_{-}}{\mathrm{d} z} = \left( G(z) - \alpha_{i} \right) P_{-} '
                  r'+ \frac{S}{2} \\ P_{+}(0) &= R_{1} P_{-}(0) + P_{\text{in}}, \quad P_{-}(L) = R_{2} P_{+}(L)'),
        symbols=((r'P_{+}, P_{-}', 'power of the light towards the high and the low end of the light axis'),
                 ('G(z)', 'modal gain of the plane at z: gain of the wells at their carrier density, weighted with the '
                          'mode'),
                 (r'\alpha_{i}', 'internal loss of the mode'),
                 ('S', 'spontaneous light into the mode per metre (a laser)'),
                 (r'R_{1}, R_{2}', 'reflectivities of the facets'),
                 (r'P_{\text{in}}', 'input power of an amplifier')))


def light_method_step(labels, physics_spec, mesh) -> MethodStep:
    """SolveMethod step of the photon balance; labels: the memory items it creates."""
    if light_travels(physics_spec):
        return _waves_method_step(labels, photon_columns(physics_spec, mesh))
    return MethodStep(
        'photons', 'Balance the light in the laser cavity',
        'The number of photons in the cavity is one more unknown of the Newton steps. Each is solved twice with the '
        'same factors: once for the carriers alone and once for their answer to more light; the balance of gain and '
        'loss then gives the new light. Above threshold the gain stays at the cavity loss and the light grows '
        'with the current.',
        terms=('newton',),
        creates=tuple(HeldObject(label) for label in labels),
        equation=(r'\Gamma g(N) + \frac{S(N)}{s} &= \alpha_{i} + \alpha_{m}, \quad \alpha_{m} = \frac{1}{2 L} '
                  r'\mathrm{ln} \frac{1}{R_{1} R_{2}} \\ R_{\text{st}} &= v_{g} \, g(N) \, s \, \phi(x, y)'),
        symbols=((r's', 'photons per metre of the cavity; the guided power is s times photon energy times v_g'),
                 (r'\Gamma g(N)', 'modal gain: gain of the wells at their carrier density N, weighted with the mode'),
                 (r'S(N)', 'spontaneous photons emitted into the mode'),
                 (r'\alpha_{i}, \alpha_{m}', 'internal loss and mirror loss of the cavity of length L'),
                 (r'R_{\text{st}}', 'stimulated recombination, added to the carrier balance'),
                 (r'v_{g}', 'group velocity of the light'), (r'\phi', 'intensity profile of the mode')))
