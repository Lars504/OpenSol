"""Model-layer pieces the two nonlinear solids share (definition_nonlinear_solid.py, definition_nonlinear_solid3d.py):
the Params of the material laws (physics settings and the material_model feature), their translation into
constitutive.Law constants and temperature factors, the choice of published constants of a named alloy (library_law,
inelastic_data.py), the features material_model, temperature_change and solid_average, the validation of the laws a
physics uses, and the reference-temperature check of heat_solid_thermal_strain."""
import math

import numpy as np

from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, uses_time
from ...model.expressions import Expression, ExpressionError, compile_expression, evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .constitutive import (CREEP, HYPERELASTIC, LAWS, MODELS, MOONEY_CONSEQUENCE, RATE_DEPENDENT,
                           SOFTENING_CONSEQUENCE)
from .definition_common import MATERIAL_PROPERTIES, plain_value
from .inelastic_data import INELASTIC_DATA

MATERIAL_MODEL_FEATURE = 'material_model'
DEFAULT_MODEL = 'linear_elastic'
LIBRARY_LAW = 'library'   # material_model choice: law and constants of the inelastic_data record `library_law`
DEFAULT_LIBRARY_LAW = 'sac305_anand'
DEFAULT_REFERENCE_TEMPERATURE = 293.15   # = heat's T0 default
# thermal expansion alpha, alpha_xx, alpha_yy, alpha_zz: the linear solids' own Params (one meaning per name)
EXPANSION_PROPERTIES = tuple(param for param in MATERIAL_PROPERTIES if param.name.startswith('alpha'))
EXPANSION_SCHEMA = {'alpha_xx': 0.0, 'alpha_yy': 0.0, 'alpha_zz': 0.0}
if [param.name for param in EXPANSION_PROPERTIES] != ['alpha', *EXPANSION_SCHEMA]:
    raise AssertionError('definition_common.MATERIAL_PROPERTIES must hold alpha, alpha_xx, alpha_yy, alpha_zz')

_J2 = (('material_model', ('j2_plasticity',)),)
_CHABOCHE = (('material_model', ('chaboche_plasticity',)),)
_PLASTIC = (('material_model', ('j2_plasticity', 'chaboche_plasticity')),)
_MOONEY = (('material_model', ('mooney_rivlin',)),)
_CREEP_VISIBLE = (('material_model', CREEP),)
_ANAND = (('material_model', ('anand',)),)
_LAW_TEXT = (
    'linear_elastic, the plasticity models, the creep models and anand are small strain (geometrically linear: eps = '
    'sym grad u, stress = sigma(eps)); neo_hookean (mu = G, lambda = K - 2G/3 of youngs_modulus / poisson_ratio: '
    'P = mu (F - F^-T) + lambda ln J F^-T) and mooney_rivlin (W = c10 (I1b - 3) + c01 (I2b - 3) + kappa / 2 (J - '
    '1)^2, its own constants) are total Lagrangian at any strain. j2_plasticity: von Mises yield, linear isotropic and '
    'kinematic hardening, radial return with the consistent tangent (uniaxial: sigma = yield_stress + (H_iso + H_kin) '
    'eps_p). '
    'norton_creep: deviatoric creep rate A q^n (q von Mises), garofalo_creep: A sinh(q / sigma_ref)^n; backward Euler, '
    'creep only advances in a time_dependent study (stationary: the elastic response). anand (solders, hot metals; '
    'time_dependent only, like creep): inelastic rate r = A exp(-(Q/R) / T) sinh(xi q / s)^(1/m) without a yield '
    'stress, deformation resistance ds/dt = h0 |1 - s/s*|^a sign(1 - s/s*) r from s0, s* = s_hat (r / A exp(Q/R / '
    'T))^n; q the tensile von Mises stress, T the absolute temperature of the element (reference_temperature + '
    'temperature change); at a constant rate the stress settles at s*/xi asinh((r / A exp(Q/R / T))^m). '
    'chaboche_plasticity: von Mises yield at yield_stress + H_iso p + Q (1 - exp(-b p)) (Voce; p the accumulated '
    'plastic strain) about the sum of up to three back stresses, dX = 2/3 C d eps_p - gamma X dp each (Armstrong-'
    'Frederick; uniaxial saturation C / gamma, gamma 0: linear kinematic hardening); its tangent is symmetrised, so '
    'Newton converges linearly, not quadratically, where the loading direction turns. library: law and constants of '
    'a published fit for one alloy (library_law). ')


def _factor_param(name, label, visible, help_text, tip):
    return Param(name, 'str', '', label=label, unit='1', visible_if=visible,
                 help=f'{help_text} Expression of T [K] and the model parameters, e.g. an Arrhenius term '
                      'exp(-Q / R_gas * (1/T - 1/T_0)) with parameters Q, R_gas, T_0; empty = 1. T = '
                      'reference_temperature + the temperature change of the element at the end of the step.', tip=tip)


# the constants of the laws, shared by the physics settings and the material_model feature (same names)
LAW_CONSTANT_PARAMS = (
    Param('yield_stress', 'float', 250e6, label='Yield stress', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_PLASTIC, help='Initial uniaxial yield stress sigma_y (j2_plasticity, chaboche_plasticity).',
          tip='Uniaxial stress at which the material starts to yield.'),
    Param('isotropic_hardening', 'float', 0.0, label='Isotropic hardening modulus', unit='Pa',
          soft_min=0.0, soft_consequence=SOFTENING_CONSEQUENCE,
          visible_if=_PLASTIC, help='H_iso: the yield stress grows by H_iso x equivalent plastic strain '
                                    '(j2_plasticity, chaboche_plasticity; negative: softening, H_iso + H_kin > -3 G).',
          tip='How fast the yield stress grows with plastic strain.'),
    Param('kinematic_hardening', 'float', 0.0, label='Kinematic hardening modulus', unit='Pa',
          soft_min=0.0, soft_consequence=SOFTENING_CONSEQUENCE,
          visible_if=_J2, help='H_kin: the yield surface centre (back stress) moves by 2/3 H_kin x the plastic strain '
                               'increment (Bauschinger effect; j2_plasticity).',
          tip='How far the yield surface shifts with plastic strain (reverse yielding sooner).'),
    Param('voce_stress', 'float', 0.0, label='Saturating hardening stress', unit='Pa', visible_if=_CHABOCHE,
          help='Q of the Voce part Q (1 - exp(-b p)) of the yield stress (chaboche_plasticity); negative: cyclic '
               'softening towards yield_stress + Q > 0 (where the total hardening turns negative the strain '
               'localises as with a negative H_iso).',
          tip='How much the yield stress grows before the hardening levels off. Negative: the metal softens.'),
    Param('voce_rate', 'float', 0.0, label='Saturation rate of the hardening', unit='1', min=0.0,
          visible_if=_CHABOCHE, help='b of the Voce part Q (1 - exp(-b p)): 63 % of Q is reached at the plastic strain '
                                     '1 / b.',
          tip='How soon the saturating hardening levels off: large values need little plastic strain.'),
    *(param for index, name in enumerate(('first', 'second', 'third'), start=1) for param in (
        Param(f'kinematic_modulus_{index}', 'float', 0.0, label=f'Kinematic modulus, {name} back stress', unit='Pa',
              min=0.0, visible_if=_CHABOCHE,
              help=f'C_{index} of dX_{index} = 2/3 C_{index} d eps_p - gamma_{index} X_{index} dp: the initial slope '
                   'of the uniaxial back stress over the plastic strain; 0 = this back stress is absent.',
              tip=f'How fast the yield surface shifts at the start of plastic flow ({name} of up to three parts). 0: '
                  'part not used.'),
        Param(f'kinematic_recovery_{index}', 'float', 0.0, label=f'Recovery rate, {name} back stress', unit='1',
              min=0.0, visible_if=_CHABOCHE,
              help=f'gamma_{index} of dX_{index} = 2/3 C_{index} d eps_p - gamma_{index} X_{index} dp: the uniaxial '
                   f'back stress saturates at C_{index} / gamma_{index}; 0 = linear kinematic hardening.',
              tip=f'How soon the shift of the yield surface levels off ({name} part). 0: it never does.'))),
    Param('c10', 'float', 0.4e6, label='C10', unit='Pa', visible_if=_MOONEY,
          soft_min=0.0, soft_consequence=MOONEY_CONSEQUENCE,
          help='Mooney-Rivlin C10 (small-strain shear modulus 2 (c10 + c01) > 0).',
          tip='First Mooney-Rivlin constant.'),
    Param('c01', 'float', 0.1e6, label='C01', unit='Pa', visible_if=_MOONEY,
          soft_min=0.0, soft_consequence=MOONEY_CONSEQUENCE,
          help='Mooney-Rivlin C01.', tip='Second Mooney-Rivlin constant.'),
    Param('kappa', 'float', 1e9, label='Bulk modulus', unit='Pa', min=0.0, min_exclusive=True, visible_if=_MOONEY,
          help='Mooney-Rivlin volumetric penalty kappa (U = kappa / 2 (J - 1)^2); >~ 1000 (c10 + c01) is nearly '
               'incompressible: P1 elements lock there, use quadratic.',
          tip='Resistance to volume change of the Mooney-Rivlin material.'),
    Param('creep_coefficient', 'float', 0.0, label='Creep coefficient', unit='1/(s Pa^n)', min=0.0,
          visible_if=_CREEP_VISIBLE,
          help='A of the creep rate: norton_creep A q^n [1/(s Pa^n)], garofalo_creep A sinh(q / sigma_ref)^n [1/s].',
          tip='Scale of the creep strain rate.'),
    Param('creep_exponent', 'float', 1.0, label='Creep exponent', unit='1', min=1.0, visible_if=_CREEP_VISIBLE,
          help='n of the creep rate (>= 1: below 1 the rate has an infinite slope at zero stress, where the implicit '
               'creep update does not converge).', tip='Stress exponent of the creep rate.'),
    Param('creep_reference_stress', 'float', 100e6, label='Creep reference stress', unit='Pa', min=0.0,
          min_exclusive=True, visible_if=(('material_model', ('garofalo_creep',)),),
          help='sigma_ref of garofalo_creep.', tip='Stress scale of the Garofalo (sinh) creep law.'),
    Param('anand_s0', 'float', 45.9e6, label='Initial deformation resistance', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_ANAND, help='s0 of anand. The defaults of the nine constants are those of the library_law '
                                  'sac305_anand; its help text names the source.',
          tip='How strongly the undeformed material resists inelastic flow.'),
    Param('anand_q_over_r', 'float', 7460.0, label='Activation energy over gas constant', unit='K', min=0.0,
          visible_if=_ANAND, help='Q/R of anand: the rate goes as exp(-(Q/R) / T).',
          tip='How strongly the flow speeds up with temperature, as a temperature in kelvin.'),
    Param('anand_rate', 'float', 5.87e6, label='Rate prefactor', unit='1/s', min=0.0, min_exclusive=True,
          visible_if=_ANAND, help='A of anand.', tip='Scale of the flow rate.'),
    Param('anand_xi', 'float', 2.0, label='Stress multiplier', unit='1', min=0.0, min_exclusive=True,
          visible_if=_ANAND, help='xi of anand, inside sinh(xi q / s) with the tensile von Mises stress q. Constants '
                                  'fitted to shear stress and shear rate must be converted first.',
          tip='Multiplies the stress in the flow rate.'),
    Param('anand_m', 'float', 0.0942, label='Rate sensitivity of the stress', unit='1', min=0.0, min_exclusive=True,
          visible_if=_ANAND, help='m of anand: the rate goes as sinh(xi q / s)^(1/m).',
          tip='How much more stress a faster deformation needs: small values mean little.'),
    Param('anand_h0', 'float', 9.35e9, label='Hardening constant', unit='Pa', min=0.0, visible_if=_ANAND,
          help='h0 of anand: the initial growth of the deformation resistance per inelastic strain, before the factor '
               '|1 - s/s*|^a.', tip='How fast the material hardens while it flows.'),
    Param('anand_s_hat', 'float', 58.3e6, label='Saturation coefficient', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_ANAND, help='s_hat of anand: the resistance saturates at s_hat (r / A exp(Q/R / T))^n.',
          tip='Level at which the hardening saturates.'),
    Param('anand_n', 'float', 0.015, label='Rate sensitivity of the saturation', unit='1', min=0.0,
          visible_if=_ANAND, help='n of anand.', tip='How much the saturation level grows with the flow rate.'),
    Param('anand_a', 'float', 1.5, label='Hardening exponent', unit='1', min=1.0, visible_if=_ANAND,
          help='a of anand (>= 1; below 1 the implicit update has no tangent at saturation).',
          tip='How early the hardening slows down on its way to saturation.'),
    _factor_param('yield_stress_factor', 'Yield stress factor of T', _PLASTIC,
                  'Multiplies yield_stress at the temperature of the element (> 0).',
                  'How the yield stress changes with temperature: a factor written with T in kelvin. Empty: '
                  'constant.'),
    _factor_param('hardening_factor', 'Hardening factor of T', _PLASTIC,
                  'Multiplies the hardening (>= 0): j2_plasticity both moduli, the back stress is then 2/3 H_kin(T) x '
                  'the plastic strain; chaboche_plasticity H_iso, Q and every C (b and the gammas stay: they count '
                  'strain), each back stress following its C(T) at once.',
                  'How the hardening moduli change with temperature. Empty = constant.'),
    _factor_param('creep_rate_factor', 'Creep rate factor of T', _CREEP_VISIBLE,
                  'Multiplies creep_coefficient (>= 0). A published rate A exp(-Q / (R T)) needs no reference '
                  'temperature: creep_coefficient = A and the factor exp(-Q_R / T) with Q_R = Q / R in kelvin.',
                  'How the creep rate changes with temperature, usually an Arrhenius term. Empty = constant.'),
)
FACTOR_NAMES = ('yield_stress_factor', 'hardening_factor', 'creep_rate_factor')


LAW_DEFAULTS = {param.name: param.default for param in LAW_CONSTANT_PARAMS}
_LAW_UNITS = {param.name: param.unit for param in LAW_CONSTANT_PARAMS}


def _constants_text(record) -> str:
    """'name = value unit, ...' of an inelastic_data record: the numbers a run uses."""
    def entry(name, value):
        if isinstance(value, str):
            return f'{name} = {value}'
        unit = '1/s' if name == 'creep_coefficient' and record.law == 'garofalo_creep' else _LAW_UNITS[name]
        return f'{name} = {value:.6g}' + ('' if unit == '1' else f' {unit}')
    return ', '.join(entry(name, value) for name, value in record.constants.items())


LIBRARY_LAW_PARAM = Param(
    'library_law', 'choice', DEFAULT_LIBRARY_LAW, label='Published constants', choices=tuple(INELASTIC_DATA),
    choice_labels=tuple((name, record.label) for name, record in INELASTIC_DATA.items()),
    visible_if=(('material_model', (LIBRARY_LAW,)),),
    help='material_model library: the law and all of its constants from one published fit (validation lists them as an '
         'info); to change one, choose that law and type the constants in. E, nu and alpha stay those of the '
         'materials. ' + ' '.join(f'{name}: {record.alloy}, {record.law} with {_constants_text(record)}; '
                                  f'{record.conditions}. Source: {record.reference}.'
                                  for name, record in INELASTIC_DATA.items()),
    tip='Law and constants of a published fit for one alloy. Solder data scatter a lot between sources, so compare '
        'with your own measurements where you have some. The check of the model lists the numbers used.')


def _model_param(help_text, tip):
    return Param('material_model', 'choice', DEFAULT_MODEL, label='Material model', choices=MODELS + (LIBRARY_LAW,),
                 choice_labels=(('linear_elastic', 'Linear elastic'), ('neo_hookean', 'Neo-Hookean (compressible)'),
                                ('mooney_rivlin', 'Mooney-Rivlin'), ('j2_plasticity', 'J2 plasticity'),
                                ('norton_creep', 'Norton creep'), ('garofalo_creep', 'Garofalo creep'),
                                ('anand', 'Anand viscoplasticity (solders)'),
                                ('chaboche_plasticity', 'Chaboche plasticity (saturating hardening)'),
                                (LIBRARY_LAW, 'Published constants of an alloy')),
                 help=help_text, tip=tip)


LAW_SETTINGS = (
    _model_param('Material law of every solid element that no material_model feature names. ' + _LAW_TEXT +
                 'youngs_modulus > 0 marks the solid elements in every model (and sets the contact penalty scale; '
                 'elements of youngs_modulus 0 are void, e.g. the clearance between two contacting bodies).',
                 'How the material responds: elastic, rubber-like at large strain, metal plasticity, or creep. Add a '
                 'Material model feature to give some domains another law.'),
    LIBRARY_LAW_PARAM,
    *LAW_CONSTANT_PARAMS,
    Param('reference_temperature', 'float', DEFAULT_REFERENCE_TEMPERATURE, label='Stress-free temperature', unit='K',
          min=0.0, min_exclusive=True,
          help='Temperature [K] of the undeformed, stress-free body: the temperature factors and anand see T = '
               'reference_temperature + dT (temperature_change features + the coupled temperature_rise). Read only by '
               'them; with heat_solid_thermal_strain it must equal the T0 of the heat physics.',
          tip='Temperature at which the body is stress free. Only the temperature-dependent constants read it.'),
)


# ---- values -> law ----
def resolved_law(values) -> tuple:
    """(model, values) of raw or resolved settings / feature values: a library law's name and constants, else as given
    (an unknown library_law too: the Param check reports it)."""
    model = values.get('material_model') or DEFAULT_MODEL
    record = INELASTIC_DATA.get(values.get('library_law') or DEFAULT_LIBRARY_LAW) if model == LIBRARY_LAW else None
    if record is None:
        return model, values
    return record.law, {**LAW_DEFAULTS, **record.constants, 'material_model': record.law}


def law_constants(model, values) -> dict:
    """constitutive.Parameters names -> numbers of the constants `model` reads, from resolved values."""
    return {name: values['kappa' if name == 'bulk_modulus' else name] for name in LAWS[model].constants}


def law_assignment(values, parameters) -> tuple:
    """(model, constants, temperature factors) of resolved settings / feature values, as the solvers take them."""
    model, values = resolved_law(values)
    return model, law_constants(model, values), temperature_factors(values, parameters)


def _factor_names(model) -> tuple:
    return tuple(dict.fromkeys(LAWS[model].factors.values())) if model in LAWS else ()


def _factor_expression(name, text, parameters):
    """The compiled factor expression, None when empty; ExpressionError for a bad one."""
    text = str(text or '').strip()
    if not text:
        return None
    expression = compile_expression(text)
    expression.check_names(set(parameters) | {'T'}, f'{name} may use the model parameters and T [K]')
    return expression


def temperature_factors(values, parameters) -> dict:
    """{factor name: function of T [K] (number or array)} of the factors the model of `values` reads and that are not
    empty."""
    functions = {}
    for name in _factor_names(values['material_model']):
        expression = _factor_expression(name, values.get(name), parameters)
        if expression is None:
            continue
        namespace = dict(parameters)

        def function(temperature, expression=expression, namespace=namespace):
            return expression.evaluate({**namespace, 'T': temperature}, np)
        functions[name] = function
    return functions


def _time_function(ctx, value):
    """Callable t -> float of a time-dependent value (as definition_nonlinear_solid._time_function)."""
    if not uses_time(value):
        number = ctx.eval_scalar(value) if isinstance(value, (str, Expression)) else float(value)
        return lambda t: number
    namespace = dict(ctx.parameters)
    return lambda t: evaluate_scalar(value, {**namespace, 't': float(t)})


# ---- the laws of a physics ----
def used_laws(physics_spec, settings_values) -> list:
    """[(model, raw or resolved values, feature spec or None)]: the physics' own law, then every enabled material_model
    feature's (library laws with their constants)."""
    laws = [(*resolved_law(settings_values), None)]
    laws += [(*resolved_law(feature.params), feature) for feature in physics_spec.features
             if feature.enabled and feature.type == MATERIAL_MODEL_FEATURE]
    return laws


def linear_elastic_only(physics_spec, settings_values) -> bool:
    """Every law of the physics is linear_elastic: the runtime keeps K and does no element work per iteration."""
    return all(model == 'linear_elastic' for model, _, _ in used_laws(physics_spec, settings_values))


def _constant_issues(path, values, parameters) -> list:
    """Error for a Voce part that takes the whole yield stress; info with the numbers and the source of a library
    law."""
    if values.get('material_model') == 'chaboche_plasticity':
        yield_stress, voce_stress = (plain_value(values.get(name, LAW_DEFAULTS[name]), parameters)
                                     for name in ('yield_stress', 'voce_stress'))
        if None not in (yield_stress, voce_stress) and not yield_stress + voce_stress > 0.0:
            return [Issue('error', path, f'yield_stress + voce_stress = {yield_stress + voce_stress:g} Pa must be > 0: '
                                         'the softening takes the whole yield stress')]
    record = INELASTIC_DATA.get(values.get('library_law') or DEFAULT_LIBRARY_LAW)
    if values.get('material_model') != LIBRARY_LAW or record is None:
        return []
    return [Issue('info', path, f'library_law {record.name} ({record.alloy}) runs {record.law} with '
                                f'{_constants_text(record)}; {record.conditions}. Source: {record.reference}')]


def _factor_issues(path, model, values, parameters, temperature) -> list:
    """Errors of the temperature factors a law reads: bad expressions, and values out of range at the stress-free
    temperature [K] (None: unknown here); infos for the ones it does not read."""
    issues = []
    for name in FACTOR_NAMES:
        text = str(values.get(name) or '').strip()
        if not text:
            continue
        if name not in _factor_names(model):
            issues.append(Issue('info', path, f'{name} is not read by {model}'))
            continue
        try:
            expression = _factor_expression(name, text, parameters)
        except ExpressionError as error:
            issues.append(Issue('error', path, f'{name}: {error}'))
            continue
        if 'T' in parameters and 'T' in expression.names:
            issues.append(Issue('warning', path, f"{name}: T is the temperature of the element here, not the model "
                                                 "parameter 'T'; rename the parameter"))
        if temperature is None:
            continue
        try:
            value = float(expression.evaluate({**parameters, 'T': temperature}, np))
        except (ArithmeticError, TypeError, ValueError) as error:
            issues.append(Issue('error', path, f'{name} at {temperature:g} K: {error}'))
            continue
        positive = name == 'yield_stress_factor'
        if not math.isfinite(value) or value < 0.0 or (positive and value == 0.0):
            issues.append(Issue('error', path, f"{name} must be finite and {'> 0' if positive else '>= 0'}, got "
                                               f'{value:g} at {temperature:g} K'))
    return issues


def law_issues(vctx, physics_spec, settings_values, path) -> list:
    """What the laws of a physics do not do in this study or model: factor errors of the physics' own law (a feature
    reports its own), creep without time, Mooney-Rivlin's constants, small-strain laws beside hyperelastic ones,
    factors without a temperature."""
    laws = used_laws(physics_spec, settings_values)
    models = list(dict.fromkeys(model for model, _, _ in laws))
    temperature = plain_value(settings_values.get('reference_temperature'), vctx.parameters)
    issues = _constant_issues(path, settings_values, vctx.parameters)
    issues += _factor_issues(path, laws[0][0], laws[0][1], vctx.parameters, temperature)
    creep = [model for model in models if model in RATE_DEPENDENT]
    if creep and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, f"{', '.join(creep)}: the flow advances only in a "
                                          f'{TIME_DEPENDENT_STUDY} study; a stationary solve gives the elastic '
                                          'response'))
    if 'mooney_rivlin' in models:
        issues.append(Issue('info', path, 'mooney_rivlin: its stress comes from c10, c01 and kappa; youngs_modulus '
                                          'only marks the solid elements and scales the contact penalty'))
    finite = [model for model in models if model in HYPERELASTIC]
    small = [model for model in models if model in LAWS and model not in HYPERELASTIC]
    if finite and small:
        issues.append(Issue('info', path, f"{', '.join(small)} (small strain) beside {', '.join(finite)} (any strain): "
                                          'sound while the small-strain domains turn by little; a rotation theta adds '
                                          'a spurious strain theta^2 / 2 there (the run reports more than 0.05 rad)'))
    if reads_temperature(physics_spec, settings_values) and not heated(vctx.spec, physics_spec):
        issues.append(Issue('info', path, 'the temperature-dependent constants are taken at reference_temperature '
                                          'everywhere: no temperature_change feature or heat coupling changes the '
                                          'temperature'))
    return issues


def reads_temperature(physics_spec, settings_values) -> bool:
    """A law of the physics reads the absolute temperature (anand) or a non-empty temperature factor."""
    return any((model in LAWS and LAWS[model].reads_temperature)
               or any(str(values.get(name) or '').strip() for name in _factor_names(model))
               for model, values, _ in used_laws(physics_spec, settings_values))


def heated(spec, physics_spec) -> bool:
    """A temperature_change feature or a coupling into the physics may change its temperature."""
    return (any(feature.enabled and feature.type == 'temperature_change' for feature in physics_spec.features)
            or any(coupling.enabled and coupling.target == physics_spec.name for coupling in spec.couplings))


def stress_free_temperature_issues(vctx, coupling_spec, source_default, path) -> list:
    """Error when the target of a heat -> solid coupling reads the temperature and its reference_temperature is not the
    heat physics' T0 (values of parameters; NonlinearSolidPhysics.check_stress_free_temperature judges the build);
    source_default: T0 of a heat physics that does not set it."""
    by_name = {physics.name: physics for physics in vctx.spec.physics}
    source, target = by_name.get(coupling_spec.source), by_name.get(coupling_spec.target)
    if source is None or target is None or not reads_temperature(target, target.settings):
        return []
    stress_free = plain_value(source.settings.get('T0', source_default), vctx.parameters)
    reference = plain_value(target.settings.get('reference_temperature', DEFAULT_REFERENCE_TEMPERATURE),
                            vctx.parameters)
    if stress_free is None or reference is None or math.isclose(stress_free, reference, rel_tol=1e-9):
        return []
    return [Issue('error', path, f"'{target.name}' takes its temperature-dependent constants at reference_temperature "
                                 f"{reference:g} K + dT, but '{source.name}' gives dT above its T0 = {stress_free:g} "
                                 'K: set both to the stress-free temperature')]


# ---- features ----
def _apply_material_model(ctx, solver, feature_spec, values, selection):
    solver.add_material_model(feature_spec.name, ctx.domain_mask(selection.entities),
                              *law_assignment(values, ctx.parameters))


def _validate_material_model(vctx, physics_spec, feature_spec, values):
    temperature = plain_value(physics_spec.settings.get('reference_temperature', DEFAULT_REFERENCE_TEMPERATURE),
                              vctx.parameters)
    path = feature_path(physics_spec, feature_spec)
    return (_constant_issues(path, values, vctx.parameters)
            + _factor_issues(path, *resolved_law(values), vctx.parameters, temperature))


def _apply_temperature_change(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_temperature_change(mask, ctx.eval_field(values['delta_T'], mask=mask),
                                  _time_function(ctx, values['time_factor']))


def _validate_temperature_change(vctx, physics_spec, feature_spec, values):
    """Info when nothing of the physics reads a temperature: no selected material expands and no law follows it."""
    expands = any(properties is None or (material.selection and any(properties.get(param.name) is not None
                                                                    for param in EXPANSION_PROPERTIES))
                  for material, properties, _ in merged_materials(vctx))
    if expands or reads_temperature(physics_spec, physics_spec.settings):
        return []
    return [Issue('info', feature_path(physics_spec, feature_spec), 'no material sets a thermal expansion coefficient '
                  '(alpha) and no law reads the temperature, so the temperature change has no effect')]


def _apply_average(ctx, solver, feature_spec, values, selection):
    return solver.add_average(ctx.domain_mask(selection.entities), values['component'])


def material_features(grid, field_infos, element_outputs) -> tuple:
    """(material_model, temperature_change, solid_average) FeatureTypes of a nonlinear solid on mesh kind `grid` with
    its {name: FieldInfo} and the names of its element outputs."""
    def average_result(session, solver, probe, feature_spec, options):
        return probe_result(probe, unit=field_infos[probe.field_component].unit)

    return (
        FeatureType(MATERIAL_MODEL_FEATURE, 'Material model', 'domain_condition', 'domain',
                    params=(_model_param('Material law of the selected elements. ' + _LAW_TEXT +
                                         'Elastic constants, density and thermal expansion stay those of the '
                                         'materials.',
                                         'How the selected domains respond: elastic, rubber-like, plastic or '
                                         'creeping.'),
                            LIBRARY_LAW_PARAM, *LAW_CONSTANT_PARAMS),
                    summary='Gives the selected domains their own material law, for example creep in a solder joint '
                            'between elastic parts.',
                    description='Another material law with its own constants on the selected elements in place of the '
                                "physics' material_model; a later feature on the same elements wins, the rest keeps "
                                'the setting. Laws of both kinds may meet: every law gives the stress conjugate to '
                                'grad u on the undeformed body, so tractions stay continuous, but a small-strain law '
                                'is right only while its domain turns by little (a rotation theta adds the spurious '
                                'strain theta^2 / 2; reported above 0.05 rad beside a hyperelastic domain). A '
                                'selection without a solid element (youngs_modulus > 0) is an error.',
                    apply=_apply_material_model, validate=_validate_material_model, grids=(grid,)),
        FeatureType('temperature_change', 'Temperature change', 'domain_condition', 'domain',
                    params=(Param('delta_T', 'float', 10.0, label='Temperature change', unit='K', field_dependent=True,
                                  help='Temperature above the stress-free state, may use x, y (z in 3D); several '
                                       'features add. Use time_factor for its course in time.',
                                  tip='How much warmer the selected domains are than when they were stress free.'),
                            Param('time_factor', 'float', 1.0, label='Time factor', unit='1', time_dependent=True,
                                  help='Multiplies delta_T, may use t [s] (e.g. min(t / t_ramp, 1)); evaluated at the '
                                       'end of every step; stationary: at t = 0, ramped over load_steps.',
                                  tip='How the temperature change varies with time t: 1 keeps it constant.')),
                    summary='Heats or cools the selected domains by a given, possibly time-dependent amount without a '
                            'heat physics, so that they expand and their temperature-dependent constants follow.',
                    description='Temperature change dT = delta_T x time_factor above the stress-free state, added to '
                                'the coupled temperature_rise (heat_solid_thermal_strain): thermal strain alpha_i dT '
                                'per axis (secant alpha; axisymmetric: alpha_zz along the hoop direction; plane '
                                'strain: alpha_zz dT is held back out of the plane) and T = reference_temperature + '
                                'dT of the temperature factors and of anand. Small-strain laws subtract it from the '
                                'strain; '
                                'hyperelastic laws split F = F_e diag(1 + alpha_i dT). A stationary solve ramps it '
                                'with the loads.',
                    apply=_apply_temperature_change, validate=_validate_temperature_change, grids=(grid,)),
        FeatureType('solid_average', 'Solid average', 'monitor', 'domain',
                    params=(Param('component', 'choice', 'inelastic_work_density', label='Quantity',
                                  choices=tuple(element_outputs),
                                  choice_labels=tuple((name, field_infos[name].label) for name in element_outputs),
                                  help='Averaged field.', tip='Quantity averaged over the selected domains.'),),
                    result_kind='timeseries',
                    summary='Records the volume average of a stress, strain or inelastic work density over the '
                            'selected domains, as fatigue life models of solder joints need it.',
                    description='Volume mean over the solid elements of the selection (volume of the undeformed body; '
                                'axisymmetric: whole rings) after the stationary solve (t = 0) or every time step (t = '
                                'end of the step). Inelastic work per load cycle = the difference of '
                                'inelastic_work_density over one cycle.',
                    apply=_apply_average, result=average_result, grids=(grid,)),
    )
