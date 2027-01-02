"""Model-layer pieces the two nonlinear solids share (definition_nonlinear_solid.py, definition_nonlinear_solid3d.py):
the Params of the material laws (physics settings and the material_model feature), their translation into
constitutive.Law constants and temperature factors, the choice of published constants of a named alloy (library_law,
inelastic_data.py), the features material_model, temperature_change and solid_average, the validation of the laws a
physics uses, and the reference-temperature check of heat_solid_thermal_strain."""
import math

import numpy as np

from ...core.monitors import probe_result
from ...model.definition_helpers import dynamic_material_values, merged_materials, uses_time
from ...model.expressions import Expression, ExpressionError, compile_expression, evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from . import constitutive
from .constitutive import (ANNEALING, CREEP, ELASTIC_FACTORS, HYPERELASTIC, INELASTIC, LAWS, MODELS,
                           MOONEY_CONSEQUENCE, RATE_DEPENDENT, SOFTENING_CONSEQUENCE)
from .definition_common import MATERIAL_PROPERTIES, plain_value
from .inelastic_data import INELASTIC_DATA
from .material_points import ANISOTROPIC_REFUSAL, POSITIVE_FACTORS, SIGNED_FACTORS, elastic_factor_refusal
from .materials import STIFFNESS_TENSOR_ARRAYS_3D
from .viscoelastic_laws import CURE_MODELS, DEFAULTS, GROWTH_MODELS, SHIFT_MODELS, TRANSITION, has_transition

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

FIXED_PROPERTIES = frozenset({'youngs_modulus', 'poisson_ratio', 'rho', *STIFFNESS_TENSOR_ARRAYS_3D})   # one solve on

_J2 = (('material_model', ('j2_plasticity',)),)
_CHABOCHE = (('material_model', ('chaboche_plasticity',)),)
_PLASTIC = (('material_model', ('j2_plasticity', 'chaboche_plasticity')),)
_MOONEY = (('material_model', ('mooney_rivlin',)),)
_CREEP_VISIBLE = (('material_model', CREEP),)
_ANAND = (('material_model', ('anand',)),)
_VISCOELASTIC = (('material_model', ('viscoelastic',)),)
_ELASTIC_CONSTANTS = (('material_model', (*(name for name, law in LAWS.items()
                                            if set(ELASTIC_FACTORS) <= set(law.factors)), LIBRARY_LAW)),)
_SHIFTED = (('shift_model', SHIFT_MODELS[1:]),)
_WLF = (('shift_model', ('wlf', 'wlf_arrhenius')),)
_ARRHENIUS = (('shift_model', ('arrhenius', 'wlf_arrhenius')),)
_CURED = (('cure_model', CURE_MODELS[1:]),)
_GROWING = (('modulus_growth', GROWTH_MODELS[1:]),)
_OWN_DATA = 'No default: take it from the data sheet or a measurement of your product.'
_LAW_TEXT = (
    'linear_elastic: youngs_modulus and poisson_ratio, or in a crystal the c_ij entries of its material (every other '
    'law is isotropic and refuses them), so a crystal domain can sit beside plastic ones. '
    'linear_elastic, the plasticity models, the creep models, anand and viscoelastic are small strain (geometrically '
    'linear: eps = sym grad u, stress = sigma(eps)); neo_hookean (mu = G, lambda = K - 2G/3 of youngs_modulus / '
    'poisson_ratio: P = mu (F - F^-T) + lambda ln J F^-T) and mooney_rivlin (W = c10 (I1b - 3) + c01 (I2b - 3) + kappa '
    '/ 2 (J - 1)^2, its own constants) are total Lagrangian at any strain. j2_plasticity: von Mises yield, linear '
    'isotropic and kinematic hardening, radial return with the consistent tangent (uniaxial: sigma = yield_stress + '
    '(H_iso + H_kin) eps_p). '
    'norton_creep: deviatoric creep rate A q^n (q von Mises), garofalo_creep: A sinh(q / sigma_ref)^n; backward Euler, '
    'creep only advances in a time_dependent study (stationary: the elastic response). anand (solders, hot metals; '
    'time_dependent only, like creep): inelastic rate r = A exp(-(Q/R) / T) sinh(xi q / s)^(1/m) without a yield '
    'stress, deformation resistance ds/dt = h0 |1 - s/s*|^a sign(1 - s/s*) r from s0, s* = s_hat (r / A exp(Q/R / '
    'T))^n; q the tensile von Mises stress, T the absolute temperature of the element (reference_temperature + '
    'temperature change); at a constant rate the stress settles at s*/xi asinh((r / A exp(Q/R / T))^m). '
    'chaboche_plasticity: von Mises yield at yield_stress + H_iso p + Q (1 - exp(-b p)) (Voce; p the accumulated '
    'plastic strain) about the sum of up to three back stresses, dX = 2/3 C d eps_p - gamma X dp each (Armstrong-'
    'Frederick; uniaxial saturation C / gamma, gamma 0: linear kinematic hardening); its tangent is symmetrised, so '
    'Newton converges linearly, not quadratically, where the loading direction turns. '
    'viscoelastic (underfill, mould compound; needs a time_dependent study): generalised Maxwell solid, G(t) = G_0 + '
    'sum G_i exp(-t / tau_i), K(t) = K_0 + sum K_i exp(-t / tau_i) with the RELAXED moduli G_0, K_0 of youngs_modulus '
    '/ poisson_ratio and the rows of relaxation_branches on top, as the frequency-domain viscoelastic material of the '
    'linear solids; the update of a step is exact for a strain linear in the reduced time int dt / a_T, so steps may '
    'be longer than the relaxation times; shift_model shifts all times by a_T(T), expansion_above_transition adds the '
    'second thermal expansion above the glass transition, cure_model a degree of cure with shrinkage and, by '
    'modulus_growth, stiffening. A stationary solve gives the relaxed response (G_0, K_0; no cure, no shrinkage), the '
    'limit of zero frequency; a step of a time_dependent study starts from the instantaneous moduli. library: law and '
    'constants of a published fit for one alloy (library_law). ')


def _factor_param(name, label, visible, help_text, tip):
    return Param(name, 'str', '', label=label, unit='1', visible_if=visible,
                 help=f'{help_text} Expression of T [K] and the model parameters, e.g. an Arrhenius term '
                      'exp(-Q / R_gas * (1/T - 1/T_0)) with parameters Q, R_gas, T_0; empty = 1. T = '
                      'reference_temperature + the temperature change of the element at the end of the step.', tip=tip)


def _viscoelastic_param(name, label, unit, visible, help_text, tip, **options):
    """Float Param of the viscoelastic law with the default of viscoelastic_laws.DEFAULTS (None: optional)."""
    return Param(name, 'float', DEFAULTS[name], label=label, unit=unit, visible_if=visible,
                 optional=DEFAULTS[name] is None, help=help_text, tip=tip, **options)


_VISCOELASTIC_PARAMS = (
    Param('relaxation_branches', 'table', None, label='Relaxation branches', optional=True, visible_if=_VISCOELASTIC,
          columns=(('relaxation_time', 's'), ('shear_modulus', 'Pa'), ('bulk_modulus', 'Pa')), min=0.0,
          help='viscoelastic: rows (tau_i, G_i, K_i) of the Prony series of the shear and the bulk modulus, any '
               'number, at shift_reference_temperature; tau_i > 0, moduli >= 0 with one > 0 (K_i = 0: the bulk part of '
               'this time does not relax). The moduli are absolute and come on top of the relaxed ones of '
               'youngs_modulus / poisson_ratio: data given as fractions g_i of the instantaneous modulus G_g mean G_i '
               '= g_i G_g and G_0 = G_g (1 - sum g_i). A bulk modulus that does not relax is K_0 itself: poisson_ratio '
               'is then that of the relaxed state, close to 0.5 (nu = (3 K_0 - 2 G_0) / (6 K_0 + 2 G_0)).',
          tip='How stiff the material is at once and how fast that extra stiffness fades. Each row holds a time and '
              'the stiffness that is lost around that time, in shear and in compression.'),
    Param('shift_model', 'choice', DEFAULTS['shift_model'], label='Temperature shift', choices=SHIFT_MODELS,
          choice_labels=(('none', 'None'), ('wlf', 'WLF'), ('arrhenius', 'Arrhenius'),
                         ('wlf_arrhenius', 'WLF above, Arrhenius below')),
          visible_if=_VISCOELASTIC,
          help='viscoelastic: time-temperature superposition, every relaxation time becomes tau_i a_T(T). wlf: log10 '
               'a_T = -C1 (T - T_r) / (C2 + T - T_r), meant for T_r = about the glass transition up to some 100 K '
               'above it; below T_r it soon overestimates the times and at T <= T_r - C2 it has no value (the run '
               'refuses). arrhenius: ln a_T = (Q/R) (1/T - 1/T_r). wlf_arrhenius: WLF at and above T_r, Arrhenius '
               'below. The reduced time of a step integrates 1 / a_T over the temperature course of the step in pieces '
               'of about 2 K, at most 64 (logarithmic mean of the end values of a piece), not from its end value. T = '
               'reference_temperature + the temperature change.',
          tip='How temperature speeds up the relaxation. Choose the last entry for a part that is cooled from above to '
              'below its glass transition.'),
    _viscoelastic_param('shift_reference_temperature', 'Reference temperature of the shift', 'K', _SHIFTED,
                        'T_r, the temperature the relaxation times of relaxation_branches belong to (a_T = 1); needed '
                        'by every shift_model but none. For the WLF constants of a glass transition: that transition.',
                        'Temperature at which the relaxation times in the table hold.', min=0.0, min_exclusive=True),
    _viscoelastic_param('wlf_c1', 'WLF constant C1', '1', _WLF,
                        'C1 of the wlf shift (base-10 logarithm). The defaults 17.44 and 51.6 K are the "universal" '
                        'constants of amorphous polymers with T_r = glass transition (Williams, Landel, Ferry, J. Am. '
                        'Chem. Soc. 77 (1955) 3701): a first guess, filled epoxies deviate.',
                        'First constant of the shift law. The default is an average over many polymers: measure yours.',
                        min=0.0, min_exclusive=True),
    _viscoelastic_param('wlf_c2', 'WLF constant C2', 'K', _WLF, 'C2 of the wlf shift; see wlf_c1.',
                        'Second constant of the shift law.', min=0.0, min_exclusive=True),
    _viscoelastic_param('shift_q_over_r', 'Activation temperature of the shift', 'K', _ARRHENIUS,
                        f'Q/R (activation energy over gas constant) of the arrhenius part. {_OWN_DATA}',
                        'How strongly the relaxation speeds up with temperature, as a temperature in kelvin.', min=0.0),
    _viscoelastic_param('glass_transition_temperature', 'Glass transition temperature', 'K', (),
                        'Every material model: T_g of the thermal expansion (read only with '
                        'expansion_above_transition); it does not follow the cooling rate or the cure.',
                        'Temperature above which the material expands faster.', min=0.0, min_exclusive=True),
    _viscoelastic_param('expansion_above_transition', 'Thermal expansion above the transition', '1/K', (),
                        'Every material model, of polymers such as epoxies and underfills: alpha_2, slope of the '
                        'thermal strain above glass_transition_temperature, the same along every axis; the alpha of '
                        'the material is then the slope below it (alpha_1), and the strain is the integral of the '
                        'slope from reference_temperature to the temperature, whatever the way there. '
                        'With library_law too. Empty: alpha at every temperature.',
                        'Thermal expansion coefficient above the glass transition, usually two to four times the one '
                        'below. Empty: one coefficient at all temperatures.'),
    Param('cure_model', 'choice', DEFAULTS['cure_model'], label='Cure', choices=CURE_MODELS,
          choice_labels=(('none', 'None (fully cured)'), ('kamal', 'Autocatalytic (Kamal)')), visible_if=_VISCOELASTIC,
          help='viscoelastic: degree of cure p in [0, 1] of every element, output degree_of_cure. kamal: dp/dt = (k1 + '
               'k2 p^m)(1 - p)^n, k_i = cure_rate_i exp(-cure_q_over_r_i / T), integrated over the temperature course '
               'of the step with its own sub-steps (cure_rate_2 = 0: n-th order kinetics). It advances in a '
               'time_dependent study only. The heat of the reaction, a glass transition that rises with the cure and '
               'relaxation times that depend on it are not modelled.',
          tip='Lets the material harden while it is hot: it shrinks and, if you ask for it, stiffens on the way.'),
    _viscoelastic_param('cure_rate_1', 'Cure rate prefactor 1', '1/s', _CURED,
                        f'A_1 of the uncatalysed rate k1. {_OWN_DATA}', 'Scale of the cure rate at its start.',
                        min=0.0),
    _viscoelastic_param('cure_q_over_r_1', 'Cure activation temperature 1', 'K', _CURED,
                        'Activation energy over gas constant of k1.',
                        'How strongly the start of the cure speeds up with temperature.', min=0.0),
    _viscoelastic_param('cure_rate_2', 'Cure rate prefactor 2', '1/s', _CURED,
                        f'A_2 of the autocatalytic rate k2 p^m; 0: n-th order kinetics. {_OWN_DATA}',
                        'Scale of the part of the cure rate that grows with the cure itself.', min=0.0),
    _viscoelastic_param('cure_q_over_r_2', 'Cure activation temperature 2', 'K', _CURED,
                        'Activation energy over gas constant of k2.',
                        'How strongly the self-accelerating part speeds up with temperature.', min=0.0),
    _viscoelastic_param('cure_order_m', 'Autocatalytic order', '1', _CURED, 'm of p^m.',
                        'How the self-acceleration depends on the cure reached.', min=0.0),
    _viscoelastic_param('cure_order_n', 'Reaction order', '1', _CURED, 'n of (1 - p)^n (> 0).',
                        'How the cure slows down when little is left to react.', min=0.0, min_exclusive=True),
    _viscoelastic_param('initial_degree_of_cure', 'Degree of cure at the start', '1', _CURED,
                        'p_0, 0 <= p_0 < 1; shrinkage counts from it. With cure_rate_1 = 0 it must be > 0.',
                        'How far the material has reacted before the calculation starts.', min=0.0, max=1.0),
    _viscoelastic_param('cure_shrinkage', 'Volume shrinkage of the full cure', '1', _CURED,
                        's: share of the volume lost from p = 0 to 1; free shrinkage strain -(s / 3)(p - p_0) in every '
                        'direction. Shrinkage before the gel point hardly loads the parts: with a constant modulus '
                        '(modulus_growth none) start at the gel point or give only the part after it.',
                        'Share of its volume the material loses while it cures, e.g. 0.01 for one percent.', min=0.0,
                        max=1.0),
    Param('modulus_growth', 'choice', DEFAULTS['modulus_growth'], label='Stiffening by cure', choices=GROWTH_MODELS,
          choice_labels=(('none', 'None'), ('shear', 'Shear stiffness'),
                         ('shear_and_bulk', 'Shear and bulk stiffness')),
          visible_if=_CURED,
          help='The moduli (relaxed ones and branches) of the full cure are multiplied by g(p) = g_0 + (1 - g_0) (<p^2 '
               '- p_gel^2> / (1 - p_gel^2))^e: in shear only, or in shear and bulk. Incremental: a strain increment '
               'meets the moduli of its time, existing stress is not rescaled, so stiffening alone makes no stress and '
               'the strain taken up while soft stays without stress. e = 8/3: Adolf and Martin, J. Compos. Mater. 30 '
               '(1996) 13, stated there for the relaxed shear modulus of a gel; an assumption for the other moduli.',
          tip='Lets the stiffness grow from that of the uncured resin to the full value as the cure proceeds.'),
    _viscoelastic_param('gel_degree_of_cure', 'Degree of cure at the gel point', '1', _GROWING,
                        'p_gel, 0 <= p_gel < 1: below it the moduli stay at g_0 times the full values. 0.5 is a '
                        'placeholder, not a measured value.',
                        'How far the cure must go before the resin turns from a liquid into a solid.', min=0.0,
                        max=1.0),
    _viscoelastic_param('uncured_modulus_fraction', 'Stiffness before the gel point', '1', _GROWING,
                        'g_0, 0 < g_0 <= 1: share of the full moduli below the gel point. A liquid has none; a very '
                        'small value makes the equations badly conditioned.',
                        'Remaining stiffness of the uncured resin as a share of the full one. Small, but not zero.',
                        min=0.0, max=1.0, min_exclusive=True),
    _viscoelastic_param('modulus_growth_exponent', 'Exponent of the stiffening', '1', _GROWING,
                        'e of g(p); see modulus_growth.', 'How late the stiffness builds up after the gel point.',
                        min=0.0, min_exclusive=True),
)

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
    *_VISCOELASTIC_PARAMS,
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
    _factor_param('youngs_modulus_factor', 'Stiffness factor of T', _ELASTIC_CONSTANTS,
                  'Multiplies youngs_modulus of the materials of these elements (> 0), E(T) / E, on a crystal all its '
                  'c_ij entries: every law but '
                  'mooney_rivlin (no E) and viscoelastic (use its shift_model). The stress is C(T) : (strain - thermal '
                  '- inelastic strain) with the present moduli, so a closed temperature cycle of an elastic body '
                  'leaves no stress. Contact penalties and the cohesive zone check keep youngs_modulus itself, '
                  'Rayleigh damping the value at reference_temperature. SAC305 with E = 43.8 GPa at 298 K, E(T) = '
                  '61251 - 58.5 T MPa: (61251 - 58.5*T) / 43800. With library_law too.',
                  'How the stiffness changes with temperature, relative to the value of the material: a factor written '
                  'with T in kelvin. Empty: constant.'),
    _factor_param('poisson_ratio_factor', 'Poisson ratio factor of T', _ELASTIC_CONSTANTS,
                  'Multiplies poisson_ratio (the product within (-1, 0.5)); rules: youngs_modulus_factor. Not on '
                  'elements with c_ij entries (refused).',
                  'How the sideways contraction changes with temperature, relative to the value of the material. '
                  'Usually left empty.'),
    Param(ANNEALING, 'float', None, label='Annealing temperature', unit='K', optional=True, min=0.0,
          min_exclusive=True, visible_if=(('material_model', (*INELASTIC, LIBRARY_LAW)),),
          help='Welding, casting, metal printing: at and above this temperature (the solidus, or the recrystallisation '
               'temperature) the metal forgets its past: accumulated plastic or creep strain, isotropic hardening, back '
               'stress and the deformation resistance of anand go back to those of new material, and stay there '
               '(perfectly plastic, no hardening) until it cools below. Empty: never. Judged for every element by T = '
               'reference_temperature + temperature change at the end of each increment, so a peak between two steps '
               'is missed. The forgetting alone changes no stress: what lies above the yield stress of the new '
               'material flows off, and thermal and elastic strain count from this temperature on when it cools. Metal '
               'above it still carries its yield stress: let yield_stress_factor fall to a few percent there for a '
               'melt (youngs_modulus_factor too, if you like; the stiffening on the way down adds no stress). Pores, '
               'flow of the melt and its latent heat are not modelled. equivalent_*_strain count from the last '
               'annealing, inelastic_work_density goes on.',
          tip='Above this temperature the metal loses its hardening, as when it melts and solidifies again. Use the '
              'melting temperature in a welding or printing model. Empty: the hardening always stays.'),
)
ELASTIC_FACTOR_NAMES = tuple(ELASTIC_FACTORS.values())
FACTOR_NAMES = ('yield_stress_factor', 'hardening_factor', 'creep_rate_factor', *ELASTIC_FACTOR_NAMES)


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
                                ('viscoelastic', 'Viscoelastic (polymers, cure)'),
                                (LIBRARY_LAW, 'Published constants of an alloy')),
                 help=help_text, tip=tip)


LAW_SETTINGS = (
    _model_param('Material law of every solid element that no material_model feature names. ' + _LAW_TEXT +
                 'youngs_modulus > 0 marks the solid elements in every model (and sets the contact penalty scale; '
                 'elements of youngs_modulus 0 are void, e.g. the clearance between two contacting bodies).',
                 'How the material responds: elastic, rubber-like at large strain, metal plasticity, creep, or a '
                 'polymer whose stress relaxes. Add a Material model feature to give some domains another law.'),
    LIBRARY_LAW_PARAM,
    *LAW_CONSTANT_PARAMS,
    Param('reference_temperature', 'float', DEFAULT_REFERENCE_TEMPERATURE, label='Stress-free temperature', unit='K',
          min=0.0, min_exclusive=True,
          help='Temperature [K] of the undeformed, stress-free body: the temperature factors, anand and viscoelastic '
               'see T = reference_temperature + dT (temperature_change features + the coupled temperature_rise). Read '
               'only by them; with heat_solid_thermal_strain it must equal the T0 of the heat physics.',
          tip='Temperature at which the body is stress free. Only the temperature-dependent constants read it.'),
)


# ---- values -> law ----
def resolved_law(values) -> tuple:
    """(model, values) of raw or resolved settings / feature values: a library law's name and constants with the elastic
    factors of values, else as given (an unknown library_law too: the Param check reports it)."""
    model = values.get('material_model') or DEFAULT_MODEL
    record = INELASTIC_DATA.get(values.get('library_law') or DEFAULT_LIBRARY_LAW) if model == LIBRARY_LAW else None
    if record is None:
        return model, values
    kept = (*ELASTIC_FACTOR_NAMES, *TRANSITION, ANNEALING)   # no record has them
    chosen = {name: values[name] for name in kept if values.get(name)}
    return record.law, {**LAW_DEFAULTS, **chosen, **record.constants, 'material_model': record.law}


def law_constants(model, values) -> dict:
    """constitutive.Parameters names -> numbers of the constants `model` reads, from resolved values; the glass
    transition of the thermal strain and the annealing temperature with every law."""
    names = dict.fromkeys((*LAWS[model].constants, *TRANSITION, ANNEALING))
    return {name: values['kappa' if name == 'bulk_modulus' else name] for name in names}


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
    """{factor name: function of T [K] (number or array)} of the factors that are not empty and that the model of
    `values` reads or refuses (the elastic ones: the solver raises)."""
    functions = {}
    for name in dict.fromkeys((*_factor_names(values['material_model']), *ELASTIC_FACTOR_NAMES)):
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
    """Every law of the physics is linear_elastic (no inelastic strain)."""
    return all(model == 'linear_elastic' for model, _, _ in used_laws(physics_spec, settings_values))


def constant_stiffness(physics_spec, settings_values) -> bool:
    """linear_elastic_only without a stiffness factor of T: the runtime keeps K and does no element work per
    iteration."""
    return linear_elastic_only(physics_spec, settings_values) and not any(
        str(values.get(name) or '').strip() for _, values, _ in used_laws(physics_spec, settings_values)
        for name in ELASTIC_FACTOR_NAMES)


def _viscoelastic_constants(values, parameters):
    """The checked constants of a viscoelastic law from raw values; None when a value does not resolve (its Param check
    reports it), ValueError as viscoelastic_laws.checked_viscoelastic."""
    params = (LAW_SETTINGS[0], *_VISCOELASTIC_PARAMS)
    raw = {param.name: values[param.name] for param in params if param.name in values}
    try:
        resolved = resolve_values(params, raw, parameters)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None
    return constitutive.checked_constants('viscoelastic', resolved, None)


def _viscoelastic_issues(path, values, parameters) -> list:
    """Error for constants the law refuses."""
    try:
        _viscoelastic_constants(values, parameters)
    except ValueError as error:
        return [Issue('error', path, str(error))]
    return []


def _viscoelastic_law_issues(vctx, laws, temperature, path) -> list:
    """Over the viscoelastic laws of a physics: the WLF shift below its range at the stress-free temperature [K], what a
    stationary study leaves out, and materials whose instantaneous Poisson ratio is negative (relaxed moduli mistaken
    for the instantaneous ones, or a bulk part forgotten)."""
    issues, checked = [], []
    for model, values, feature in laws:
        if model != 'viscoelastic':
            continue
        try:
            constants = _viscoelastic_constants(values, vctx.parameters)
        except ValueError:   # reported by _viscoelastic_issues
            continue
        if constants is not None:
            checked.append((constants, '' if feature is None else f"'{feature.name}': "))
    for constants, label in checked:
        reference = constants['shift_reference_temperature']
        if constants['shift_model'] != 'wlf' or temperature is None or temperature >= reference:
            continue
        pole = reference - constants['wlf_c2']
        if temperature <= pole:
            issues.append(Issue('error', path, f'{label}the wlf shift has no value at the stress-free temperature '
                                               f'{temperature:g} K (its pole lies at {pole:g} K): use shift_model '
                                               'wlf_arrhenius'))
        else:
            issues.append(Issue('warning', path, f'{label}the stress-free temperature {temperature:g} K lies below '
                                                 f'shift_reference_temperature {reference:g} K, where the wlf shift '
                                                 'overestimates the relaxation times; shift_model wlf_arrhenius goes '
                                                 'over to the Arrhenius law there'))
    if checked and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, 'viscoelastic: a stationary solve gives the relaxed response '
                                          '(youngs_modulus, poisson_ratio without the relaxation branches, as after an '
                                          'infinite time); the cure stays at its start and nothing shrinks. Use a '
                                          f'{TIME_DEPENDENT_STUDY} study for the course in time'))
    for constants, label in checked:
        added_shear, added_bulk = (sum(row[column] for row in constants['relaxation_branches']) for column in (1, 2))
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not material.selection:
                continue
            youngs, poisson = (plain_value(properties.get(name), vctx.parameters)
                               for name in ('youngs_modulus', 'poisson_ratio'))
            if youngs is None or poisson is None or not (youngs > 0.0 and -1.0 < poisson < 0.5):
                continue
            bulk, shear = (float(value) for value in constitutive.lame(youngs, poisson))
            bulk, shear = bulk + added_bulk, shear + added_shear
            instantaneous = (3.0 * bulk - 2.0 * shear) / (6.0 * bulk + 2.0 * shear)
            if instantaneous < 0.0:
                issues.append(Issue('warning', ('material', material.name),
                                    f"{label}with the relaxation branches the instantaneous Poisson ratio of "
                                    f"'{material.name}' is {instantaneous:.3g} (bulk {bulk:.4g} Pa, shear {shear:.4g} "
                                    'Pa) if the viscoelastic law covers it: youngs_modulus and poisson_ratio are the '
                                    'relaxed values here; give a poisson_ratio near 0.5, or bulk moduli in '
                                    'relaxation_branches'))
    return issues


def relaxation_items(laws, points) -> list:
    """[(label, bytes)] of the branch stresses of the viscoelastic laws among `laws` (used_laws) at `points` points: the
    committed and the trial history and three working copies (guess)."""
    rows = [1 + len(values.get('relaxation_branches') or ()) for model, values, _ in laws if model == 'viscoelastic']
    if not rows:
        return []
    return [('nonlinear solid: stresses of the relaxation branches (host, guess)', 5 * 8 * 7 * max(rows) * points)]


def annealing_items(laws, points) -> list:
    """[(label, bytes)] with an annealing temperature in one of `laws` (used_laws) at `points` points: the reference
    strain and its stress (3 x 3 each) of the committed history, of the start of the increment and of the trial one."""
    if not any(values.get(ANNEALING) not in (None, '') for _, values, _ in laws):
        return []
    return [('nonlinear solid: reference state of the annealing (host)', 3 * 2 * 9 * 8 * points)]


def _annealing_issues(path, model, values, parameters, temperature) -> list:
    """Error for a law without anything to anneal; warning where the stress-free temperature is above it."""
    if values.get(ANNEALING) in (None, '') or model not in LAWS:
        return []
    annealing = plain_value(values[ANNEALING], parameters)
    try:
        constitutive.checked_annealing({ANNEALING: 1.0 if annealing is None else annealing}, model)
    except ValueError as error:
        return [Issue('error', path, str(error))]
    if annealing is not None and temperature is not None and temperature >= annealing:
        return [Issue('warning', path, f'{ANNEALING} {annealing:g} K lies at or below the stress-free temperature '
                                       f'{temperature:g} K: the material starts annealed, without hardening until it '
                                       'cools below')]
    return []


def _constant_issues(path, values, parameters) -> list:
    """Error for a Voce part that takes the whole yield stress, for viscoelastic constants the law refuses and for a
    second thermal expansion without a glass transition; info with the numbers and the source of a library law."""
    if values.get('material_model') == 'viscoelastic':
        return _viscoelastic_issues(path, values, parameters)
    if has_transition(values) and values.get('glass_transition_temperature') in (None, ''):
        return [Issue('error', path, 'expansion_above_transition needs glass_transition_temperature')]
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
    """Issues of the annealing temperature; errors of the temperature factors a law reads: bad expressions, and values
    out of range at the stress-free temperature [K] (None: unknown here); infos for the ones it does not read, errors
    for the elastic factors of a law that cannot take them."""
    issues = _annealing_issues(path, model, values, parameters, temperature)
    for name in FACTOR_NAMES:
        text = str(values.get(name) or '').strip()
        if not text:
            continue
        if name in ELASTIC_FACTOR_NAMES and model in LAWS and name not in _factor_names(model):
            issues.append(Issue('error', path, f'{model} takes no {name}: {elastic_factor_refusal(model)}'))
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
        positive, signed = name in POSITIVE_FACTORS, name in SIGNED_FACTORS
        if not math.isfinite(value) or (value < 0.0 and not signed) or (positive and value == 0.0):
            bound = '' if signed else ' and > 0' if positive else ' and >= 0'
            issues.append(Issue('error', path, f'{name} must be finite{bound}, got {value:g} at {temperature:g} K'))
        elif name in ELASTIC_FACTOR_NAMES and not math.isclose(value, 1.0, rel_tol=0.1, abs_tol=0.0):
            issues.append(Issue('info', path, f'{name} is {value:.4g} at the stress-free temperature '
                                              f'{temperature:g} K: the elastic constants of the material are '
                                              f'multiplied by it there too, '
                                              'so it is meant as a ratio near 1, not as a modulus'))
    return issues


def law_issues(vctx, physics_spec, settings_values, path) -> list:
    """What the laws of a physics do not do in this study or model: factor errors of the physics' own law (a feature
    reports its own), creep without time, the viscoelastic laws (_viscoelastic_law_issues), Mooney-Rivlin's constants,
    small-strain laws beside hyperelastic ones, factors without a temperature."""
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
    issues += _viscoelastic_law_issues(vctx, laws, temperature, path)
    issues += _moving_material_issues(vctx, path)
    issues += _anisotropic_issues(vctx, physics_spec, laws)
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


def sets_tensor(properties) -> bool:
    """A merged material sets a c_ij entry (a crystal entry expands to them)."""
    return any(properties.get(name) is not None for name in STIFFNESS_TENSOR_ARRAYS_3D)


def _anisotropic_issues(vctx, physics_spec, laws) -> list:
    """Errors per material with c_ij entries on a domain that a law other than linear_elastic owns. The last
    material_model feature that names the domain (or 'all') decides; with a linear_elastic feature on domains of other
    names, which may cover it, the build judges the elements."""
    issues = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection or not sets_tensor(properties):
            continue
        for name in material.selection:
            owner, elsewhere = laws[0], False
            for law in laws[1:]:
                if 'all' in law[2].selection or name in law[2].selection:
                    owner, elsewhere = law, False
                elif law[0] == 'linear_elastic':
                    elsewhere = True
            if owner[0] == 'linear_elastic' or elsewhere or owner[0] not in LAWS:
                continue
            where = '' if name == 'all' else f" on '{name}'"
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' sets c_ij entries (or a crystal entry){where}, where "
                                f'{physics_spec.name} uses {owner[0]}: {ANISOTROPIC_REFUSAL}'))
    return issues


def _moving_material_issues(vctx, path) -> list:
    """Warning for a stiffness or density written as an expression of a physics field or of time: the solver stops when
    the arrays change after its first solve."""
    names = sorted({name for _, name in dynamic_material_values(vctx.spec, vctx.registry, FIXED_PROPERTIES)})
    if not names:
        return []
    return [Issue('warning', path, f"{', '.join(names)} follow a solved field or the time: a nonlinear solid stops "
                                   'with an error when they change after its first solve (its deformation history '
                                   'cannot follow). For a stiffness of the temperature keep the material constant and '
                                   'set '
                                   'youngs_modulus_factor of the material model, an expression of T')]


def reads_temperature(physics_spec, settings_values) -> bool:
    """A law of the physics reads the absolute temperature (anand, viscoelastic with a shift or a cure, any law with a
    second expansion or an annealing temperature) or a non-empty temperature factor."""
    return any((model in LAWS and constitutive.reads_temperature(model, values))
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
                                       'end of every step; stationary: at t = 0, ramped over load_steps. Thermal '
                                       'cycling: delta_T 1 and temperature_cycle(t, start, low, high, ramp, dwell, '
                                       'cycles) in K above the stress-free state; a table of times and values: '
                                       'interpolate(t, t1, v1, t2, v2, ...). A step that holds a corner of these two '
                                       'is divided there. To store the end of every ramp and dwell, or to give each '
                                       'its own step, type them as rows of the study setting stages.',
                                  tip='How the temperature change varies with time t: 1 keeps it constant.\n\n'
                                      'For a thermal cycling test set the temperature change to 1 K and write '
                                      'temperature_cycle(t, 0, -65, 100, 900, 900, 3) here: from 0 K down to -65 K, '
                                      'then 3 cycles up to 100 K and back with ramps and holding times of 900 s.')),
                    summary='Heats or cools the selected domains by a given, possibly time-dependent amount without a '
                            'heat physics, so that they expand and their temperature-dependent constants follow.',
                    description='Temperature change dT = delta_T x time_factor above the stress-free state, added to '
                                'the coupled temperature_rise (heat_solid_thermal_strain): thermal strain alpha_i dT '
                                'per axis (secant alpha; axisymmetric: alpha_zz along the hoop direction; plane '
                                'strain: alpha_zz dT is held back out of the plane) and T = reference_temperature + '
                                'dT of the temperature factors (stiffness, yield stress, hardening, creep), of anand '
                                'and of viscoelastic. Small-strain laws subtract it from the strain; '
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
