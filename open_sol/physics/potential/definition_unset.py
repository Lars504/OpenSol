"""Material values the electrical types read and the user should hear of when they are unset (schema.UnsetValue)."""
from ...model.definition_helpers import conducts, evaluates_to, is_gas_or_vacuum
from ...model.schema import UnsetValue

_PERMITTIVITIES = ('eps_dc', 'eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')


def _solid_or_liquid(vctx, material, properties, poles):
    return not is_gas_or_vacuum(vctx, properties)


def _insulator(vctx, material, properties, poles):
    return not is_gas_or_vacuum(vctx, properties) and not conducts(properties, vctx.parameters, 'sigma_dc')


def _unknown_conductor(vctx, material, properties, poles):
    """Neither a gas nor a dielectric with a known permittivity (taken as an insulator, unless it has carriers)."""
    if properties.get('n_intrinsic') is not None or properties.get('mobility_n') is not None:
        return True
    return not is_gas_or_vacuum(vctx, properties) and not any(
        properties.get(name) is not None for name in (*_PERMITTIVITIES, 'eps_r'))


def _lossless_dielectric(vctx, material, properties, poles):
    """An insulator with a permittivity above 1."""
    return _insulator(vctx, material, properties, poles) and any(
        evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 1.01) for name in _PERMITTIVITIES)


def _alternating_level(vctx, physics_spec, settings_values):
    """A warning unless the frequency is 0 (the permittivity then has no part in the current)."""
    return '' if (settings_values or {}).get('frequency') == 0.0 else 'warning'


def permittivity_unset(covered_by=(), level=None, concerns=_solid_or_liquid):
    """UnsetValue of the static permittivity eps_dc."""
    return UnsetValue('static permittivity', ('eps_dc_xx', 'eps_dc_yy'), 'it counts as 1 (vacuum)',
                      'Set eps_dc (the optical eps_r is not read here); eps_dc = 1 says that 1 is meant.',
                      arrays_3d=('eps_dc_zz',), covered_by=covered_by, level=level, concerns=concerns)


CURRENTS_UNSET_VALUES = (
    UnsetValue('conductivity', ('sigma_dc_xx', 'sigma_dc_yy'), 'no current flows there',
               'Set sigma_dc; sigma_dc = 0 says that an insulator is meant.', arrays_3d=('sigma_dc_zz',),
               concerns=_unknown_conductor),)
ELECTROSTATICS_UNSET_VALUES = (permittivity_unset(('terminal', 'voltage', 'electrolyte')),)
ELECTROSTATICS_BEM_UNSET_VALUES = (permittivity_unset(('conductor',)),)
CURRENTS_AC_UNSET_VALUES = (
    permittivity_unset(level=_alternating_level, concerns=_insulator),
    UnsetValue('dielectric loss', ('eps_dc_loss',),
               'no heat is produced and the current leads the voltage by 90 degrees there',
               'Set eps_dc_loss (loss tangent times eps_dc) or a relaxation; eps_dc_loss = 0 says that no loss is '
               'meant.', instead=('relaxation_delta_eps', 'debye_poles', 'lorentz_poles'),
               level=_alternating_level, concerns=_lossless_dielectric))
CURRENTS_TRANSIENT_UNSET_VALUES = (permittivity_unset(concerns=_insulator),)
