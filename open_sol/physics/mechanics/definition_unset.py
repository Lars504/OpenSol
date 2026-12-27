"""Material values a solid or structure type reads and the user should hear of when they are unset (schema.UnsetValue):
stiffness, Poisson ratio, thermal expansion and the losses. Silent: rho where it matters (the types refuse a missing
one), the optional laws (photoelastic, piezoelectric, viscoelastic, initial stress)."""
from ...model.definition_helpers import evaluates_to, is_gas_or_vacuum, merged_materials, on_tetrahedra, on_triangles
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES, UnsetValue,
                             coupling_writes)

_STIFFNESS = ('youngs_modulus', 'c11', 'shear_modulus', 'bulk_modulus')
_EXPANSION = ('alpha', 'alpha_xx', 'alpha_yy', 'alpha_zz')
_TEMPERATURE_SLOT = 'temperature_rise'
_TEMPERATURE_FEATURES = ('temperature_change', 'thermal_load')
# features of a modal study that take the damping as their own number or need modes without it
_OWN_DAMPING = ('duffing_coefficients', 'kerr_coefficients', 'random_vibration', 'shock_response', 'mechanical_bath',
                'thermoelastic_damping')
# they hold the domain or bring its constants
_REPLACING_FEATURES = ('fixed_domain', 'prescribed_displacement_domain', 'design_region', 'material_model')


def _enabled(physics_spec, names) -> bool:
    return any(feature.enabled and feature.type in names for feature in physics_spec.features)


def _stiff(vctx, material, properties, poles):
    return any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0) for name in _STIFFNESS)


def _solid_without_stiffness(vctx, material, properties, poles):
    """Not a gas, vacuum or liquid (a sound speed or a viscosity without a stiffness)."""
    return not (is_gas_or_vacuum(vctx, properties)
                or any(properties.get(name) is not None for name in ('sound_speed', 'viscosity')))


def _isotropic(vctx, material, properties, poles):
    return evaluates_to(properties.get('youngs_modulus'), vctx.parameters, lambda value: value > 0.0)


def _piezoelectric_level(vctx, physics_spec, settings_values):
    driven = vctx.study_type == FREQUENCY_RESPONSE_STUDY
    return 'warning' if driven and settings_values and settings_values.get('piezoelectric') else ''


def _is_piezoelectric(vctx, material, properties, poles):
    return any(name.startswith('piezo_') and value is not None for name, value in properties.items())


def _expansion_level(vctx, physics_spec, settings_values):
    """A warning when a temperature acts on the solid and some material expands (none at all: the coupling or the
    feature says so)."""
    heated = _enabled(physics_spec, _TEMPERATURE_FEATURES) or any(
        coupling.enabled and coupling.target == physics_spec.name
        and _TEMPERATURE_SLOT in coupling_writes(vctx, coupling) for coupling in vctx.spec.couplings)
    expands = any(properties is not None and material.selection
                  and any(properties.get(name) is not None for name in _EXPANSION)
                  for material, properties, _ in merged_materials(vctx))
    return 'warning' if heated and expands else ''


def _response_loss_level(vctx, physics_spec, settings_values):
    """A warning in a frequency response without Rayleigh damping."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return ''
    settings = settings_values or {}
    return '' if settings.get('rayleigh_alpha') or settings.get('rayleigh_beta') else 'warning'


def _solid_loss_level(vctx, physics_spec, settings_values):
    """_response_loss_level, and a warning for damped modes: triangle / tetrahedron meshes, not piezoelectric, no
    feature with a damping of its own."""
    if vctx.study_type not in (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES):
        return _response_loss_level(vctx, physics_spec, settings_values)
    damped = ((on_triangles(vctx, physics_spec) or on_tetrahedra(vctx, physics_spec))
              and not (settings_values or {}).get('piezoelectric') and not _enabled(physics_spec, _OWN_DAMPING))
    return 'warning' if damped else ''


def _stiffness_unset(assumed, instead=(), covered_by=()):
    return UnsetValue('stiffness', ('youngs_modulus',), assumed,
                      'Set youngs_modulus and poisson_ratio; youngs_modulus = 0 says that empty space is meant.',
                      instead=instead, covered_by=covered_by, concerns=_solid_without_stiffness)


def _poisson_unset(instead=(), level=None, covered_by=()):
    return UnsetValue(
        'Poisson ratio', ('poisson_ratio',), 'it counts as 0 (no sideways contraction)',
        'Set poisson_ratio (most solids 0.17 to 0.35); poisson_ratio = 0 says that 0 is meant.',
        instead=instead, covered_by=covered_by, level=level, concerns=_isotropic)


def _loss_unset(level, instead=(), covered_by=()):
    return UnsetValue(
        'mechanical loss', ('mechanical_loss_factor',),
        'the vibration is not damped there, so the Q factor and the amplitude at a resonance leave it out',
        'Set mechanical_loss_factor (about 1 / Q of the material); 0 says that no loss is meant.',
        instead=instead, covered_by=covered_by, level=level, concerns=_stiff)


def _expansion_unset(instead=_EXPANSION, covered_by=()):
    return UnsetValue('thermal expansion', ('alpha_xx',), 'a temperature change does not strain it',
                      'Set alpha; alpha = 0 says that no expansion is meant.', instead=instead,
                      covered_by=covered_by, level=_expansion_level, concerns=_stiff)


def solid_unset_values(features, linear=True) -> tuple:
    """UnsetValues of a 2D / 3D solid type with these FeatureTypes; linear=False: a nonlinear solid (no shear / bulk
    modulus, no loss)."""
    feature_names = {feature.name for feature in features}
    covered_by = tuple(name for name in _REPLACING_FEATURES if name in feature_names)
    moduli = ('c11', 'shear_modulus', 'bulk_modulus') if linear else ('c11',)
    entries = (
        _stiffness_unset('the solid is empty there: it carries no stress and does not move', moduli, covered_by),
        _poisson_unset(moduli, covered_by=covered_by), _expansion_unset(covered_by=covered_by))
    if not linear:
        return entries
    return entries + (
        _loss_unset(_solid_loss_level, ('viscosity', 'bulk_viscosity', 'shear_relaxation_modulus_1',
                                        'bulk_relaxation_modulus_1'), covered_by),
        UnsetValue('dielectric loss', ('dielectric_loss_tangent',),
                   'the piezoelectric material has no dielectric loss, so the admittance and the Q factor leave it out',
                   'Set dielectric_loss_tangent (1e-4 to 1e-2); 0 says that no loss is meant.',
                   level=_piezoelectric_level, concerns=_is_piezoelectric))


PLATE_UNSET_VALUES = (   # plate, shell; the layers bring their own constants
    _stiffness_unset('the plate or shell has a hole there', covered_by=('layer',)),
    _poisson_unset(covered_by=('layer',)), _loss_unset(_response_loss_level, covered_by=('layer',)))
FRAME_UNSET_VALUES = (_poisson_unset(), _loss_unset(_response_loss_level), _expansion_unset(('alpha',)))
BEAM_UNSET_VALUES = (   # the Euler-Bernoulli theory reads no Poisson ratio
    _poisson_unset(level=lambda vctx, physics_spec, settings_values:
                   'warning' if (settings_values or {}).get('theory') == 'timoshenko' else ''),
    *FRAME_UNSET_VALUES[1:])
VIBRATION_UNSET_VALUES = (   # magnetostrictive vibration
    _poisson_unset(), _loss_unset(lambda vctx, physics_spec, settings_values:
                                  'warning' if vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
                                  else ''))
