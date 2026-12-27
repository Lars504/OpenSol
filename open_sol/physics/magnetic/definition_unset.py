"""Material values the magnetic field types read and the user should hear of when they are unset (schema.UnsetValue).
Silent: mu_dc = 1, which holds for nearly every material without it, and the laws a material opts into."""
from ...model.definition_helpers import evaluates_to
from ...model.schema import UnsetValue

_CONDUCTIVITIES = ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')
_CURVES = ('bh_curve', 'saturation_polarization')


def _magnetic(vctx, material, properties, poles):
    """A material with a permeability well above 1 or a magnetisation curve."""
    return (any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 1.5)
                for name in ('mu_dc', 'mu_dc_xx', 'mu_dc_yy'))
            or any(properties.get(name) is not None for name in _CURVES))


AC_UNSET_VALUES = (
    UnsetValue('magnetic loss or conductivity', ('mu_dc_loss',),
               'the material has neither eddy currents nor hysteresis loss, so losses and the coil resistance leave it '
               'out', 'Set sigma_dc, mu_dc_loss or a core_loss feature; sigma_dc = 0 says that no loss is meant.',
               instead=_CONDUCTIVITIES, covered_by=('core_loss', 'laminated_core'), concerns=_magnetic),)
TRANSIENT_UNSET_VALUES = (
    UnsetValue('conductivity', ('sigma_dc_xx',), 'no eddy currents flow in the magnetic material',
               'Set sigma_dc; sigma_dc = 0 says that none are meant (a ferrite, laminated steel).',
               instead=_CONDUCTIVITIES, covered_by=('core_loss', 'laminated_core'), concerns=_magnetic),)
