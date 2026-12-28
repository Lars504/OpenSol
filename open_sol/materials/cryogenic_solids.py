"""Low-temperature laws of substrate solids as functions of temperature (specific heat of crystalline silicon, thermal
conductivity and specific heat of silica glass), for models near 1 K, where the room-temperature values of the library
entries are wrong by orders of magnitude."""
# A library entry holds one number per property, so a law is a function here and never overwrites the entry: a heat
# model writes it as an expression of heat_T (silicon: cp = 2.69e-4 * heat_T**3; silica glass: `polynomial_text`, shown
# in the description of `silica`). Not here for want of a checked source: the conductivity of a silicon crystal (limited
# by its size and surfaces: no material constant) and the Kapitza conductance to helium (set by the surface finish, 10
# to 100 times above acoustic mismatch).
#
# Silica glass: the fits printed in arXiv:2208.05660 (supplement II A, figure S5 a and b). As sources of the points it
# names Zaitlin and Anderson, Phys. Rev. B 12, 4475 (1975) for the conductivity and Zeller and Pohl, Phys. Rev. B 4,
# 2029 (1971) for the specific heat; neither was opened here. Range and uncertainty are those of the points in the
# figure, read off it (the curves are drawn up to 1.5 K): the largest distance of a point from the fit, not the error of
# the measurements or the spread between glasses. Table S3 there gives 1.6e-3 W/(m K) and 3.4e-4 J/(kg K) at 0.284 K,
# which the fits return.
# Bulk glass only: the phonons that carry the heat have mean free paths of a few um at 0.5 K (3 k / (rho c v)), so a
# thinner film or disk conducts less.
import math

import numpy as np

from ..core.constants import GAS_CONSTANT

# Debye temperature [K] for T -> 0: "Specific heat of germanium and silicon at low temperatures", Phys. Rev. 113, 33
# (1959), abstract. Handbook tables also give 640 and 645 K (specific heat 2 % and 4 % lower)
SILICON_DEBYE_TEMPERATURE = 636.0
SILICON_MOLAR_MASS = 28.0855e-3       # [kg/mol]
SILICON_T_MAX = 4.2                   # [K] limit set here: natural silicon leaves the T^3 law at about 7 K


def silicon_specific_heat(temperature):
    """Specific heat [J/(kg K)] of undoped crystalline silicon at `temperature` [K], 0 <= T <= 4.2 (ValueError outside):
    the Debye limit 12 pi^4 / 5 (R / M) (T / 636 K)^3 = 2.69e-4 T^3."""
    values = np.asarray(temperature, dtype=float)
    if not np.all((values >= 0.0) & (values <= SILICON_T_MAX)):
        raise ValueError(f'silicon_specific_heat: temperature must lie within 0 to {SILICON_T_MAX:g} K, got '
                         f'{values.min():g} to {values.max():g} K')
    return (12.0 * math.pi ** 4 / 5.0 * GAS_CONSTANT / SILICON_MOLAR_MASS
            * (values / SILICON_DEBYE_TEMPERATURE) ** 3)[()]


# Coefficients of T, T^2, ... with T in K (header)
SILICA_GLASS_CONDUCTIVITY = (4.88638e-5, 0.0212904, -0.00436582, -1.01651e-4)   # W/(m K)
SILICA_GLASS_CONDUCTIVITY_RANGE = (0.11, 1.2)                                  # [K]
SILICA_GLASS_SPECIFIC_HEAT = (1.05e-3, 0.0, 1.8e-3)                            # J/(kg K)
SILICA_GLASS_SPECIFIC_HEAT_RANGE = (0.12, 1.05)                                # [K]


def silica_glass_conductivity(temperature):
    """Thermal conductivity [W/(m K)] of bulk silica glass at `temperature` [K], 0.11 <= T <= 1.2 (ValueError outside):
    fit printed in arXiv:2208.05660, within 6 % of its points; 4.8e-3 at 0.5 K."""
    return _polynomial(temperature, SILICA_GLASS_CONDUCTIVITY, SILICA_GLASS_CONDUCTIVITY_RANGE,
                       'silica_glass_conductivity')


def silica_glass_specific_heat(temperature):
    """Specific heat [J/(kg K)] of silica glass at `temperature` [K], 0.12 <= T <= 1.05 (ValueError outside): fit
    printed in arXiv:2208.05660, within 10 % of its points; 7.5e-4 at 0.5 K."""
    return _polynomial(temperature, SILICA_GLASS_SPECIFIC_HEAT, SILICA_GLASS_SPECIFIC_HEAT_RANGE,
                       'silica_glass_specific_heat')


def _polynomial(temperature, coefficients, limits, name):
    values = np.asarray(temperature, dtype=float)
    if not np.all((values >= limits[0]) & (values <= limits[1])):
        raise ValueError(f'{name}: temperature must lie within {limits[0]:g} to {limits[1]:g} K, got {values.min():g} '
                         f'to {values.max():g} K')
    return np.polynomial.polynomial.polyval(values, (0.0, *coefficients))[()]


def polynomial_text(coefficients, variable='heat_T') -> str:
    """The law as an expression of a model, e.g. '0.00105*heat_T + 0.0018*heat_T**3'."""
    terms = [f"{value!r}*{variable}{'' if power == 1 else f'**{power}'}"
             for power, value in enumerate(coefficients, start=1) if value]
    return ' + '.join(terms).replace('+ -', '- ')
