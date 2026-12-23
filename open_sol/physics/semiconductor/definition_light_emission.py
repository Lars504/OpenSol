"""Model-layer pieces of light emission in drift_diffusion (light_emission.LightEmission): the light_emission feature
(LED, optical amplifier or laser diode), its scalar outputs, validation, memory / run-time estimates and solve-method
step; imported by definition.py."""
from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import FLOAT64_BYTES
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import is_axisymmetric
from ...model.expressions import is_identifier
from ...model.schema import FeatureType, Issue, Param, feature_path
from .carrier_models import BOLTZMANN
from .definition_transient import is_transient
from .light_emission import (AMPLIFIER, LASER, LED, LIGHT_MODES, LinearGain, LogarithmicGain, TabulatedEmission,
                             TabulatedGain)
from .solver import light_scalar_prefixes

LIGHT_FEATURE_TYPE = 'light_emission'
_GUIDED = (('mode', (AMPLIFIER, LASER)),)
_LASER = (('mode', (LASER,)),)
_GAUSSIAN, _UNIFORM, _EXPRESSION = 'gaussian', 'uniform', 'expression'
_LOGARITHMIC, _LINEAR, _TABLE = 'logarithmic', 'linear', 'table'
_ARRAYS_PER_CELL = 8             # float64 window arrays: mask, profile, loss share, photon row, column, response
_NUMPY_CALLS = 40                 # numpy calls of the light terms per coupled iteration (guess)
_PHOTON_ROW = 'photon balance of the laser (row, column, response; float64)'
# report quantities in table order and their units
_UNITS = {'voltage': 'V', 'injected_current': 'A', 'output_power': 'W', 'output_power_left': 'W',
          'output_power_right': 'W', 'mode_power': 'W', 'added_power': 'W', 'modal_gain': '1/m', 'net_gain': '1/m',
          'threshold_gain': '1/m', 'confinement': '1', 'photons_per_length': '1/m', 'density_mean': '1/m^3',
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
        options.update(reflectivities=(values['reflectivity_left'], values['reflectivity_right']),
                       spontaneous_factor=values['spontaneous_factor'])
    elif values['mode'] == AMPLIFIER:
        options['power'] = values['power']
    return options


def _apply(ctx, solver, feature_spec, values, selection):
    profile = {}
    if values['mode'] != LED and values['mode_profile'] == _GAUSSIAN:
        profile['gaussian'] = ((values['mode_x'], values['mode_y']), (values['mode_width_x'], values['mode_width_y']))
    elif values['mode'] != LED and values['mode_profile'] == _EXPRESSION:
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


def _validate(vctx, physics_spec, feature_spec, values):
    """Laws and options as the build makes them (LightEmission raises the same), the needs of the profile, one planar
    2D cross-section for a guided mode, no transient of a laser; a warning for Boltzmann statistics at inversion."""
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
    if vctx.spec.is_3d or is_axisymmetric(settings):
        error(f"mode '{mode}' needs a planar 2D cross-section: the light travels along z; axisymmetric or 3D models "
              f"take only mode '{LED}'")
    if values['mode_profile'] == _UNIFORM and values['confinement'] is None:
        error(f"mode_profile '{_UNIFORM}' (over the active region) needs the confinement factor")
    if values['mode_profile'] == _EXPRESSION and values['mode_intensity'] is None:
        error(f"mode_profile '{_EXPRESSION}' needs a mode_intensity")
    if values['mode_profile'] == _GAUSSIAN:
        for axis in 'xy':
            if values[f'mode_width_{axis}'] is not None and values[f'mode_{axis}'] is None:
                error(f'mode_width_{axis} needs the mode centre mode_{axis}')
    if mode == LASER:
        if not values['reflectivity_left'] * values['reflectivity_right'] < 1.0:
            error('one of the mirror reflectivities must be < 1: without a mirror loss no light leaves')
        if is_transient(settings, vctx.study_type):
            error("mode 'laser' has no transient: its photon balance is solved in steady state; use time_stepping "
                  "'quasi_static', or a frequency_response study for the modulation response")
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
                   'per metre. Unused when axisymmetric or 3D (the whole device is meshed).',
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
                   'row. Empty: the material coefficient B.',
              tip='Radiative recombination rate versus carrier density, e.g. from a quantum-well calculation; empty '
                  "uses the material's radiative coefficient."),
        Param('gain_model', 'choice', _LOGARITHMIC, label='Gain law', choices=(_LOGARITHMIC, _LINEAR, _TABLE),
              choice_labels=((_LOGARITHMIC, 'Logarithmic'), (_LINEAR, 'Linear'), (_TABLE, 'Table')), visible_if=_GUIDED,
              help='Material gain g(N) [1/m] of the mode in the selected cells, N = sqrt(n p): logarithmic g_0 ln(N / '
                   'N_tr) (below N_tr its tangent g_0 (N / N_tr - 1)), linear a (N - N_tr), or a table.',
              tip='How the gain of the active layer grows with the carrier density. Logarithmic suits quantum wells, '
                  'linear thick layers.'),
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
        Param('mode_profile', 'choice', _GAUSSIAN, label='Mode profile', choices=(_GAUSSIAN, _UNIFORM, _EXPRESSION),
              choice_labels=((_GAUSSIAN, 'Gaussian'), (_UNIFORM, 'Uniform in the active region'),
                             (_EXPRESSION, 'Expression')), visible_if=_GUIDED,
              help='Transverse intensity phi(x, y), integral 1 over the cross-section: gaussian (mode_x, mode_y, '
                   'mode_width_x, mode_width_y), uniform over these cells (needs confinement), or the expression '
                   'mode_intensity normalised over the drawn cross-section (which must hold the whole mode, else give '
                   'confinement).',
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
        Param('mode_intensity', 'float', None, label='Mode intensity', unit='1', optional=True, field_dependent=True,
              visible_if=(('mode_profile', (_EXPRESSION,)),),
              help='Intensity of x, y >= 0 in any unit, e.g. exp(-2 * ((x - 2e-6) / 1e-6)**2) * exp(-abs(y - 1e-6) / '
                   '2e-7); shape of an em_modes field entered as an expression.',
              tip='Brightness of the mode as a formula of x and y; its scale does not matter.'),
        Param('confinement', 'float', None, label='Confinement factor', unit='1', min=0.0, min_exclusive=True, max=1.0,
              optional=True, visible_if=_GUIDED,
              help='Gamma, the share of the mode power in the selected cells, e.g. of an em_modes solution: scales the '
                   'profile there. Empty: the overlap of the profile.',
              tip='Share of the guided light that is inside the active layer; a few percent for quantum wells.'),
        Param('power', 'float', 1e-3, label='Optical power', unit='W', min=0.0, follows_parameters=True,
              visible_if=(('mode', (AMPLIFIER,)),),
              help='Power P of the guided light at this cross-section (both directions together); power empties the '
                   'wells: the modal gain saturates. A length of amplifier: integrate dP / dz = net_gain(P) P over a '
                   'sweep of it. Follows reuse_build.',
              tip='Power of the light travelling through the amplifier at this cross-section.'),
        Param('reflectivity_left', 'float', 0.32, label='Reflectivity, left mirror', unit='1', min=0.0,
              min_exclusive=True, max=1.0, visible_if=_LASER,
              help='R_1 of the power; a cleaved facet of index n: ((n - 1) / (n + 1))^2, ~0.3 at n = 3.5.',
              tip='Share of the light the first mirror sends back into the laser.'),
        Param('reflectivity_right', 'float', 0.32, label='Reflectivity, right mirror', unit='1', min=0.0,
              min_exclusive=True, max=1.0, visible_if=_LASER, help='R_2 of the power, as reflectivity_left.',
              tip='Share of the light the second mirror sends back into the laser.'),
        Param('spontaneous_factor', 'float', 1e-4, label='Spontaneous emission factor', unit='1', min=0.0, max=1.0,
              visible_if=_LASER,
              help='beta: share of the spontaneous photons emitted into the lasing mode (~1e-5 to 1e-4 for edge '
                   'emitters, a rough range); it rounds the threshold and hardly changes the light above it.',
              tip='Share of the randomly emitted light that lands in the laser mode; it starts the laser.')),
    summary='Makes the selected layers of a diode emit light: an LED, an optical amplifier or a laser diode. Reports '
            'power, gain and efficiency; sweep a contact voltage or current for the light-current curve and threshold.',
    description='The selected semiconductor cells recombine radiatively: R_sp = B(N) (n p - n_i^2 gamma) (material B '
                'or spontaneous_table; replacing the material term), and by stimulated emission into a guided mode, '
                'R_st = g(N) P phi(x, y) / (h nu), N = sqrt(n p), g < 0 absorbing; both in the carrier balance, its '
                'exact Jacobian, field recombination, the contact currents and the heat. mode laser: the power obeys '
                'G = integral of g phi = alpha_i + alpha_m - (spontaneous share), alpha_m = ln(1 / (R_1 R_2)) / (2 '
                'length), solved with the carriers in one Newton system, so a voltage sweep, or a current source of an '
                "external_circuit, crosses the threshold. Result 'table' and extras (whole device, mirror images "
                'included): voltage, injected_current [A], output_power [W] (laser: both facets, with _left / _right; '
                'LED: extracted), mode_power (guided, mean along the cavity), added_power (amplifier: net_gain x '
                'mode_power x length), modal_gain, net_gain, threshold_gain [1/m], confinement, photons_per_length, '
                'densities, rates [1/s], internal_quantum_efficiency = q (spontaneous + stimulated rate) / current, '
                'wall_plug_efficiency, quasi_fermi_separation and photon_energy [eV]. Scalars for sweeps: '
                'light_power_<name>, modal_gain_<name>, quantum_efficiency_<name>. Carriers of a well are the bulk '
                'carriers of its material in the drift-diffusion: no subbands and no capture delay, so give that '
                'material a band gap and densities of states with the quasi-Fermi separation of the well '
                '(quantum_well.well_material). Light and carriers are the same all along the length; one mode of one '
                'wavelength; no gain compression, no change of the mode by the carriers, no photon recycling. Heat: '
                'electrical power - light (dissipated_power). radiative_escape in semiconductor_heat_dissipation '
                "acts outside these cells only. A laser has no transient (time_stepping 'transient' is refused); "
                "frequency_response with small_signal_response quantity = this feature's name gives the modulation "
                'response of a laser or LED [W]. Tensor meshes; amplifier and laser planar 2D only.',
    apply=_apply, result=_result, validate=_validate, grids=(TENSOR_MESH,))


# ---- physics level ----
def _light_feature(physics_spec):
    """The first enabled light_emission feature, or None."""
    return next((feature for feature in physics_spec.features
                 if feature.enabled and feature.type == LIGHT_FEATURE_TYPE), None)


def _mode_of(feature) -> str:
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('mode', LED)


def light_scalar_names(physics_spec) -> list:
    """Scalar outputs of the light_emission feature (DriftDiffusionPhysics.scalars)."""
    feature = _light_feature(physics_spec)
    if feature is None or not is_identifier(feature.name):
        return []
    return [f'{prefix}{feature.name}' for prefix in light_scalar_prefixes(_mode_of(feature))]


def light_output_name(physics_spec):
    """Name of the feature whose light output small_signal_response can report (laser or LED), else None."""
    feature = _light_feature(physics_spec)
    return None if feature is None or _mode_of(feature) == AMPLIFIER else feature.name


def has_laser(physics_spec) -> bool:
    feature = _light_feature(physics_spec)
    return feature is not None and _mode_of(feature) == LASER


def light_memory_items(physics_spec, sites) -> list:
    """Host items of the feature's per-site arrays."""
    if _light_feature(physics_spec) is None:
        return []
    return [(_PHOTON_ROW if has_laser(physics_spec) else 'light emission arrays (float64)',
             _ARRAYS_PER_CELL * FLOAT64_BYTES * int(sites))]


def light_numpy_calls(physics_spec) -> int:
    return 0 if _light_feature(physics_spec) is None else _NUMPY_CALLS


def photon_solves(iterations, chord_steps) -> tuple:
    """(iterations, chord steps) of coupled Newton solves with the photon row of a laser: one more solve on every new
    factor."""
    return 2 * iterations - chord_steps, iterations


def light_method_step(labels) -> MethodStep:
    """SolveMethod step of the photon balance of a laser; labels: the memory items it creates."""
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
