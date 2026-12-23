"""Low-temperature laws of substrate solids as functions of temperature (specific heat of crystalline silicon), for
models near 1 K, where the room-temperature values of the library entries are wrong by orders of magnitude."""
# A library entry holds one number per property, so a law is a function here and never overwrites the entry: a heat
# model writes it as an expression of heat_T (silicon: cp = 2.69e-4 * heat_T**3). Not here for want of a checked source:
# the specific heat and conductivity of silica glass (two-level systems, k ~ T^1.8 below 1 K: Zeller and Pohl, Phys.
# Rev. B 4, 2029 (1971)), the conductivity of a silicon crystal (limited by its size and surfaces: no material constant)
# and the Kapitza conductance to helium (set by the surface finish, 10 to 100 times above acoustic mismatch).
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
