"""Model-layer pieces the two nonlinear solids share (definition_nonlinear_solid.py, definition_nonlinear_solid3d.py):
the Params of the material laws (physics settings and the material_model feature), their translation into
constitutive.Law constants and temperature factors, the features material_model, temperature_change and solid_average,
the validation of the laws a physics uses, and the reference-temperature check of heat_solid_thermal_strain."""
import math

import numpy as np

from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, uses_time
from ...model.expressions import Expression, ExpressionError, compile_expression, evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .constitutive import CREEP, HYPERELASTIC, LAWS, MODELS, MOONEY_CONSEQUENCE, SOFTENING_CONSEQUENCE
from .definition_common import MATERIAL_PROPERTIES, plain_value

MATERIAL_MODEL_FEATURE = 'material_model'
DEFAULT_MODEL = 'linear_elastic'
DEFAULT_REFERENCE_TEMPERATURE = 293.15   # = heat's T0 default
# thermal expansion alpha, alpha_xx, alpha_yy, alpha_zz: the linear solids' own Params (one meaning per name)
EXPANSION_PROPERTIES = tuple(param for param in MATERIAL_PROPERTIES if param.name.startswith('alpha'))
EXPANSION_SCHEMA = {'alpha_xx': 0.0, 'alpha_yy': 0.0, 'alpha_zz': 0.0}
if [param.name for param in EXPANSION_PROPERTIES] != ['alpha', *EXPANSION_SCHEMA]:
    raise AssertionError('definition_common.MATERIAL_PROPERTIES must hold alpha, alpha_xx, alpha_yy, alpha_zz')

_J2 = (('material_model', ('j2_plasticity',)),)
_MOONEY = (('material_model', ('mooney_rivlin',)),)
_CREEP_VISIBLE = (('material_model', CREEP),)
_LAW_TEXT = (
    'linear_elastic, j2_plasticity and the creep models are small strain (geometrically linear: eps = sym grad u, '
    'stress = sigma(eps)); neo_hookean (mu = G, lambda = K - 2G/3 of youngs_modulus / poisson_ratio: P = mu (F - '
    'F^-T) + lambda ln J F^-T) and mooney_rivlin (W = c10 (I1b - 3) + c01 (I2b - 3) + kappa / 2 (J - 1)^2, its own '
    'constants) are total Lagrangian at any strain. j2_plasticity: von Mises yield, linear isotropic and kinematic '
    'hardening, radial return with the consistent tangent (uniaxial: sigma = yield_stress + (H_iso + H_kin) eps_p). '
    'norton_creep: deviatoric creep rate A q^n (q von Mises), garofalo_creep: A sinh(q / sigma_ref)^n; backward Euler, '
    'creep only advances in a time_dependent study (stationary: the elastic response). ')


def _factor_param(name, label, visible, help_text, tip):
    return Param(name, 'str', '', label=label, unit='1', visible_if=visible,
                 help=f'{help_text} Expression of T [K] and the model parameters, e.g. an Arrhenius term '
                      'exp(-Q / R_gas * (1/T - 1/T_0)) with parameters Q, R_gas, T_0; empty = 1. T = '
                      'reference_temperature + the temperature change of the element at the end of the step.', tip=tip)


# the constants of the laws, shared by the physics settings and the material_model feature (same names)
LAW_CONSTANT_PARAMS = (
    Param('yield_stress', 'float', 250e6, label='Yield stress', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_J2, help='Initial uniaxial yield stress sigma_y (j2_plasticity).',
          tip='Uniaxial stress at which the material starts to yield.'),
    Param('isotropic_hardening', 'float', 0.0, label='Isotropic hardening modulus', unit='Pa',
          soft_min=0.0, soft_consequence=SOFTENING_CONSEQUENCE,
          visible_if=_J2, help='H_iso: the yield stress grows by H_iso x equivalent plastic strain (j2_plasticity; '
                               'negative: softening, H_iso + H_kin > -3 G).',
          tip='How fast the yield stress grows with plastic strain.'),
    Param('kinematic_hardening', 'float', 0.0, label='Kinematic hardening modulus', unit='Pa',
          soft_min=0.0, soft_consequence=SOFTENING_CONSEQUENCE,
          visible_if=_J2, help='H_kin: the yield surface centre (back stress) moves by 2/3 H_kin x the plastic strain '
                               'increment (Bauschinger effect; j2_plasticity).',
          tip='How far the yield surface shifts with plastic strain (reverse yielding sooner).'),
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
    _factor_param('yield_stress_factor', 'Yield stress factor of T', _J2,
                  'Multiplies yield_stress at the temperature of the element (> 0).',
                  'How the yield stress changes with temperature: a factor written with T in kelvin. Empty: '
                  'constant.'),
    _factor_param('hardening_factor', 'Hardening factor of T', _J2,
                  'Multiplies both hardening moduli (>= 0); the back stress is then 2/3 H_kin(T) x the plastic strain.',
                  'How the hardening moduli change with temperature. Empty = constant.'),
    _factor_param('creep_rate_factor', 'Creep rate factor of T', _CREEP_VISIBLE,
                  'Multiplies creep_coefficient (>= 0).',
                  'How the creep rate changes with temperature, usually an Arrhenius term. Empty = constant.'),
)
FACTOR_NAMES = ('yield_stress_factor', 'hardening_factor', 'creep_rate_factor')


def _model_param(help_text, tip):
    return Param('material_model', 'choice', DEFAULT_MODEL, label='Material model', choices=MODELS,
                 choice_labels=(('linear_elastic', 'Linear elastic'), ('neo_hookean', 'Neo-Hookean (compressible)'),
                                ('mooney_rivlin', 'Mooney-Rivlin'), ('j2_plasticity', 'J2 plasticity'),
                                ('norton_creep', 'Norton creep'), ('garofalo_creep', 'Garofalo creep')),
                 help=help_text, tip=tip)


LAW_SETTINGS = (
    _model_param('Material law of every solid element that no material_model feature names. ' + _LAW_TEXT +
                 'youngs_modulus > 0 marks the solid elements in every model (and sets the contact penalty scale; '
                 'elements of youngs_modulus 0 are void, e.g. the clearance between two contacting bodies).',
                 'How the material responds: elastic, rubber-like at large strain, metal plasticity, or creep. Add a '
                 'Material model feature to give some domains another law.'),
    *LAW_CONSTANT_PARAMS,
    Param('reference_temperature', 'float', DEFAULT_REFERENCE_TEMPERATURE, label='Stress-free temperature', unit='K',
          min=0.0, min_exclusive=True,
          help='Temperature [K] of the undeformed, stress-free body: the temperature factors see T = '
               'reference_temperature + dT (temperature_change features + the coupled temperature_rise). Read only by '
               'the factors; with heat_solid_thermal_strain it must equal the T0 of the heat physics.',
          tip='Temperature at which the body is stress free. Only the temperature-dependent constants read it.'),
)


# ---- values -> law ----
def law_constants(values) -> dict:
    """constitutive.Parameters names -> numbers of resolved settings / feature values."""
    names = ('yield_stress', 'isotropic_hardening', 'kinematic_hardening', 'c10', 'c01', 'creep_coefficient',
             'creep_exponent', 'creep_reference_stress')
    return {**{name: values[name] for name in names}, 'bulk_modulus': values['kappa']}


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
    feature's."""
    laws = [(settings_values.get('material_model') or DEFAULT_MODEL, settings_values, None)]
    laws += [(feature.params.get('material_model', DEFAULT_MODEL), feature.params, feature)
             for feature in physics_spec.features if feature.enabled and feature.type == MATERIAL_MODEL_FEATURE]
    return laws


def linear_elastic_only(physics_spec, settings_values) -> bool:
    """Every law of the physics is linear_elastic: the runtime keeps K and does no element work per iteration."""
    return all(model == 'linear_elastic' for model, _, _ in used_laws(physics_spec, settings_values))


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
    issues = _factor_issues(path, laws[0][0], settings_values, vctx.parameters, temperature)
    creep = [model for model in models if model in CREEP]
    if creep and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, f"{', '.join(creep)}: creep advances only in a {TIME_DEPENDENT_STUDY} study; "
                                          'a stationary solve gives the elastic response'))
    if 'mooney_rivlin' in models:
        issues.append(Issue('info', path, 'mooney_rivlin: its stress comes from c10, c01 and kappa; youngs_modulus '
                                          'only marks the solid elements and scales the contact penalty'))
    finite = [model for model in models if model in HYPERELASTIC]
    small = [model for model in models if model in LAWS and model not in HYPERELASTIC]
    if finite and small:
        issues.append(Issue('info', path, f"{', '.join(small)} (small strain) beside {', '.join(finite)} (any strain): "
                                          'sound while the small-strain domains turn by little; a rotation theta adds '
                                          'a spurious strain theta^2 / 2 there (the run reports more than 0.05 rad)'))
    if uses_factors(physics_spec, settings_values) and not heated(vctx.spec, physics_spec):
        issues.append(Issue('info', path, 'the temperature factors are taken at reference_temperature everywhere: no '
                                          'temperature_change feature or heat coupling changes the temperature'))
    return issues


def uses_factors(physics_spec, settings_values) -> bool:
    """A law of the physics reads a non-empty temperature factor."""
    return any(str(values.get(name) or '').strip()
               for model, values, _ in used_laws(physics_spec, settings_values) for name in _factor_names(model))


def heated(spec, physics_spec) -> bool:
    """A temperature_change feature or a coupling into the physics may change its temperature."""
    return (any(feature.enabled and feature.type == 'temperature_change' for feature in physics_spec.features)
            or any(coupling.enabled and coupling.target == physics_spec.name for coupling in spec.couplings))


def stress_free_temperature_issues(vctx, coupling_spec, source_default, path) -> list:
    """Error when the target of a heat -> solid coupling reads temperature factors and its reference_temperature is not
    the heat physics' T0 (values of parameters; NonlinearSolidPhysics.check_stress_free_temperature judges the build);
    source_default: T0 of a heat physics that does not set it."""
    by_name = {physics.name: physics for physics in vctx.spec.physics}
    source, target = by_name.get(coupling_spec.source), by_name.get(coupling_spec.target)
    if source is None or target is None or not uses_factors(target, target.settings):
        return []
    stress_free = plain_value(source.settings.get('T0', source_default), vctx.parameters)
    reference = plain_value(target.settings.get('reference_temperature', DEFAULT_REFERENCE_TEMPERATURE),
                            vctx.parameters)
    if stress_free is None or reference is None or math.isclose(stress_free, reference, rel_tol=1e-9):
        return []
    return [Issue('error', path, f"'{target.name}' takes its temperature factors at reference_temperature "
                                 f"{reference:g} K + dT, but '{source.name}' gives dT above its T0 = {stress_free:g} "
                                 'K: set both to the stress-free temperature')]


# ---- features ----
def _apply_material_model(ctx, solver, feature_spec, values, selection):
    solver.add_material_model(feature_spec.name, ctx.domain_mask(selection.entities), values['material_model'],
                              law_constants(values), temperature_factors(values, ctx.parameters))


def _validate_material_model(vctx, physics_spec, feature_spec, values):
    temperature = plain_value(physics_spec.settings.get('reference_temperature', DEFAULT_REFERENCE_TEMPERATURE),
                              vctx.parameters)
    return _factor_issues(feature_path(physics_spec, feature_spec), values.get('material_model'), values,
                          vctx.parameters, temperature)


def _apply_temperature_change(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_temperature_change(mask, ctx.eval_field(values['delta_T'], mask=mask),
                                  _time_function(ctx, values['time_factor']))


def _validate_temperature_change(vctx, physics_spec, feature_spec, values):
    """Info when nothing of the physics reads a temperature: no selected material expands and no law has a factor."""
    expands = any(properties is None or (material.selection and any(properties.get(param.name) is not None
                                                                    for param in EXPANSION_PROPERTIES))
                  for material, properties, _ in merged_materials(vctx))
    if expands or uses_factors(physics_spec, physics_spec.settings):
        return []
    return [Issue('info', feature_path(physics_spec, feature_spec), 'no material sets a thermal expansion coefficient '
                  '(alpha) and no law a temperature factor, so the temperature change has no effect')]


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
                            *LAW_CONSTANT_PARAMS),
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
                                'dT of the temperature factors. Small-strain laws subtract it from the strain; '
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
