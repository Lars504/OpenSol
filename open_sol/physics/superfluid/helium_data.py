"""Bulk properties of liquid helium-4 at saturated vapour pressure against temperature (superfluid fraction, density,
entropy, specific heat, latent heat, vapour pressure, surface tension, first sound), numpy in / out.

Conventions
- Temperature [K] on T90, scalar or array, 0 <= T <= T_MAX (2.17 K, just below the lambda point); outside: ValueError.
  A scalar gives a numpy float64, an array an array of its shape. SI, specific quantities per kg.
- Bulk values. Only superfluid_fraction takes the film thickness as an argument (its docstring: what a thin film
  changes).

Sources
- [DB98] R. J. Donnelly and C. F. Barenghi, "The observed properties of liquid helium at the saturated vapor
  pressure", J. Phys. Chem. Ref. Data 27, 1217 (1998): density formula and cubic B-splines (knots, coefficients) of
  the superfluid density, specific heat, latent heat, vapour pressure, surface tension and first sound (most of
  them by way of the open-source package liquid-helium-svp, MIT licence). The digits agree with Tables 1.1, 2.2, 3.2,
  7.2, 9.2, 16.2 and 17.2 of the paper except one: the surface tension knot K(5) is 0.6482413 K here and printed as
  6.482413E-4 in Table 9.2, a misprint of the paper (it gives 3.239e-4 N/m at 1.5 K, where its own Table 9.3 has
  3.322e-4). Coefficients of the ranges above T_MAX are left out.
- [G21] H. Godfrin et al., Phys. Rev. B 103, 104516 (2021), arXiv:2012.09067, Table IV: roton gap, wave number and mass
  at zero pressure (neutron scattering).
- Entropy: the integral of C / T of the [DB98] specific heat (how its Table 8.5 is made). It lies within 3 % of the
  entropy from fountain pressure measurements (Table 8.3), which bounds its accuracy."""
import functools
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, HBAR, K_B, N_A
from .laws import HELIUM_4_MASS

MOLAR_MASS = HELIUM_4_MASS * N_A                     # [kg/mol]
SPECIFIC_GAS_CONSTANT = K_B / HELIUM_4_MASS          # [J/(kg K)]
LAMBDA_TEMPERATURE = 2.1768                          # [K] at saturated vapour pressure, T90 [DB98]
T_MAX = 2.17                                         # [K] upper end of every function here
LATENT_HEAT_ZERO = 59.83 / MOLAR_MASS                # [J/kg] at 0 K: 59.83 J/mol [DB98, chapter 16]

# Roton minimum at saturated vapour pressure and T -> 0 [G21]: gap 0.7418 meV = 8.608 K
ROTON_GAP = 0.7418e-3 * ELEMENTARY_CHARGE / K_B      # [K]
ROTON_WAVE_NUMBER = 1.918e10                         # [1/m]
ROTON_MASS = 0.141 * HELIUM_4_MASS                   # [kg]

# Cubic B-splines (knots, coefficients), scipy.interpolate.BSpline order [DB98]
_SUPERFLUID_DENSITY = (   # [g/cm^3]
    (0.0, 0.0, 0.0, 0.0, 0.443, 0.9012, 1.5419, 1.7540, 1.918, 2.111, 2.156991, 2.173218, 2.175647, 2.176358,
     2.176568),
    (1.451275432822459e-1, 1.451334563362309e-1, 1.449759191497576e-1, 1.455008000684433e-1, 1.4075e-1, 1.095e-1,
     8.15e-2, 5.30e-2, 2.1e-2, 8.904576e-3, 3.053214e-3))
_LOG_SPECIFIC_HEAT = (    # log10 of [J/(mol K)], from 0.01 K
    (1e-2, 1e-2, 1e-2, 1e-2, 2.49738990740e-2, 6.07641105990e-2, 6.36528653770e-2, 1.54157179076e-1,
     2.49299135447e-1, 6.34497077644e-1, 9.04465380669e-1, 1.17474564385, 1.54255910867, 2.06499088720,
     2.16070930746, 2.17157525125, 2.17590629200, 2.17655315900, 2.17672849900),
    (-7.080029, -6.461204, -5.407887, -4.971098, -4.092648, -3.430290, -2.300493, -1.865551, -6.120157e-1,
     1.800753e-1, 8.200057e-1, 1.231093, 1.494099, 1.633977, 1.694854))
_VAPOUR_PRESSURE = (      # [Pa], from 0.5 K
    (0.5, 0.5, 0.5, 0.5, 0.52, 0.53, 0.56, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.92, 1.0, 1.1, 1.25, 1.5, 1.7, 1.85, 2.0,
     2.2, 2.5, 2.7, 3.0),
    (0.00183797, 0.0025, 0.00376, 0.00624, 0.01236, 0.03306, 0.09339, 0.25856, 0.6269, 1.37025, 2.93305, 6.37318,
     15.0042, 38.057, 116.050, 362.7, 990.9, 1886.0, 3194.0, 5569.5, 9279.1))
_SURFACE_TENSION = (      # [N/m]
    (0.0, 0.0, 0.0, 0.0, 0.6482413, 2.004234, 2.176800, 2.176800, 2.178377, 2.412388),
    (3.543998e-4, 3.545090e-4, 3.524383e-4, 3.366694e-4, 2.921292e-4, 2.860852e-4))
_FIRST_SOUND = (          # [100 m/s]
    (0.0, 0.0, 0.0, 0.0, 0.5016077, 0.7021246, 1.002777, 1.804065, 2.004234, 2.154563, 2.169604, 2.1758, 2.1763,
     2.17675, 2.176797),
    (2.3821, 2.382041, 2.382203, 2.382958, 2.375414, 2.36402, 2.270033, 2.221461, 2.187201, 2.18001, 2.176634))
_LATENT_HEAT = (          # [J/mol], cut at the lambda point: its triple knot made fourfold, the first 6 coefficients
    (0.0, 0.0, 0.0, 0.0, 1.268, 1.98063, 2.1768, 2.1768, 2.1768, 2.1768),
    (59.82983, 68.59642, 82.78576, 94.70215, 92.50350, 90.73236))
PHONON_SPEED = 238.21     # [m/s] first sound at 0 K, the first coefficient above

# Total density [g/cm^3] [DB98, Table 1.1]: polynomials, highest power first (numpy.polyval)
_DENSITY_ZERO, _DENSITY_LAMBDA, _DENSITY_BRANCH = 0.1451397, 0.1461087, 1.344   # [g/cm^3], [g/cm^3], [K]
_DENSITY_LOW = tuple(1e-5 * value for value in (8.75342, -16.7461, 7.12413, -1.26935, 0.0, 0.0))    # powers of T
_DENSITY_LOG = tuple(1e-3 * value for value in (6.87483, -7.57537, 0.0))       # powers of t = T - T_lambda, x ln|t|
_DENSITY_HIGH = tuple(1e-3 * value for value in (4.88345, 1.86557, 3.79937, 0.0))                  # powers of t

_PHONON_LIMIT = 1e-2               # [K] start of the specific heat spline; below: phonons, C ~ T^3
_LANDAU_LIMIT = 1.2                # [K] below: normal fraction from the excitations, above: from the spline
_VAPOUR_BLEND = (0.65, 0.85)       # [K] ideal-vapour law below, spline above (they agree to about 1e-3 between)
_LATENT_BLEND = (0.5, 0.7)         # [K] ideal-vapour formula below, spline above (they agree to 3.3e-4 between)
_RIPPLE_BLEND = (0.3, 0.5)         # [K] surface: ripples below, spline above (they agree to 3 % at 0.3 K, 1 % at 0.5 K)
_RIPPLE = 0.417                    # (7 / 9 pi) Gamma(7/3) zeta(7/3): heat capacity of the ripples of a surface
_CALORIC_POINTS = 4001             # of the logarithmic temperature grid of the entropy integral (error ~ 1e-5)


def _checked(temperature, name):
    """float64 array of `temperature` [K]; ValueError naming `name` unless every value lies in 0 .. T_MAX."""
    values = np.asarray(temperature, dtype=float)
    if not np.all((values >= 0.0) & (values <= T_MAX)):   # also refuses nan
        raise ValueError(f'helium-4 {name}: temperature must lie within 0 to {T_MAX:g} K (superfluid helium at '
                         f'saturated vapour pressure; the lambda point is {LAMBDA_TEMPERATURE:g} K), got '
                         f'{values.min():g} to {values.max():g} K')
    return values


@functools.lru_cache(maxsize=None)
def _spline(table):
    """scipy BSpline of one of the (knots, coefficients) tables above."""
    from scipy.interpolate import BSpline
    knots, coefficients = table
    return BSpline(np.array(knots), np.array(coefficients), 3, extrapolate=False)


def density(temperature):
    """Total density of the liquid [kg/m^3] (145.14 at 0 K; formula of [DB98])."""
    values = _checked(temperature, 'density')
    shifted = values - LAMBDA_TEMPERATURE
    low = np.polyval(_DENSITY_LOW, values) + _DENSITY_ZERO
    high = _DENSITY_LAMBDA * (1.0 + np.polyval(_DENSITY_LOG, shifted) * np.log(np.abs(shifted))
                              + np.polyval(_DENSITY_HIGH, shifted))
    return 1e3 * np.where(values < _DENSITY_BRANCH, low, high)[()]


def phonon_entropy(temperature):
    """Entropy of the phonons alone [J/(kg K)], s = 2 pi^2 k_B (k_B T)^3 / (45 hbar^3 c^3 rho): the exact limit T -> 0
    (6.92 T^3; the rotons add more than 1 % above about 0.55 K)."""
    values = _checked(temperature, 'phonon entropy')
    return (2.0 * math.pi ** 2 * K_B * (K_B * values) ** 3
            / (45.0 * (HBAR * PHONON_SPEED) ** 3 * 1e3 * _DENSITY_ZERO))[()]


def excitation_normal_fraction(temperature):
    """Normal fraction rho_n / rho of a dilute gas of phonons and rotons (Landau) with the T -> 0 spectrum:
    phonons 2 pi^2 (k_B T)^4 / (45 hbar^3 c^5), rotons hbar^2 k_0^2 N / (3 k_B T) with the number density
    N = 2 k_0^2 (mu k_B T)^(1/2) exp(-gap / T) / ((2 pi)^(3/2) hbar). Below about 1.2 K; above, the falling roton gap
    makes the true value larger (6 % at 1.2 K, about 10 % at 1.3 K)."""
    values = _checked(temperature, 'normal fraction of the excitations')
    energy = K_B * np.where(values > 0.0, values, 1.0)
    phonons = 2.0 * math.pi ** 2 * energy ** 4 / (45.0 * HBAR ** 3 * PHONON_SPEED ** 5)
    number = (2.0 * ROTON_WAVE_NUMBER ** 2 * np.sqrt(ROTON_MASS * energy) / ((2.0 * math.pi) ** 1.5 * HBAR)
              * np.exp(-ROTON_GAP * K_B / energy))
    rotons = (HBAR * ROTON_WAVE_NUMBER) ** 2 * number / (3.0 * energy)
    return np.where(values > 0.0, (phonons + rotons) / density(values), 0.0)[()]


def _tabulated_normal_fraction(values):
    """rho_n / rho from the superfluid density spline and the density formula (absolute scatter up to 3e-4)."""
    return 1.0 - 1e3 * _spline(_SUPERFLUID_DENSITY)(values) / density(values)


def superfluid_fraction(temperature, thickness=None):
    """Superfluid fraction rho_s / rho of helium-4 at `temperature` [K] in a film of `thickness` [m] (broadcast
    against each other): 1 at 0 K, 0.993 at 1 K, 0.889 at 1.5 K, 0.45 at 2 K.

    THE seam for thin-film behaviour: every film solver takes rho_s from here (or from a function with the same two
    arguments) with its local thickness, and none may assume that the result does not depend on it. At present it does
    not: `thickness` is checked (> 0) and only sets the shape of the result, which is the bulk value. Missing
    physics, wrong for films of a few atomic layers and near the transition: the first solid layer or two that never
    flow, the reduction of rho_s by the healing length, and the Kosterlitz-Thouless jump of the areal superfluid
    density to zero at a transition temperature below 2.1768 K. None: the bulk value, for uses without a film.

    Above 1.2 K the superfluid density spline of [DB98]. Below, where that spline scatters by 3e-4 of rho and does not
    reach 1, the gas of phonons and rotons (excitation_normal_fraction), scaled by a factor that rises smoothly from 1
    at 0 K to the ratio of the two at 1.2 K (about 1.06)."""
    values = _checked(temperature, 'superfluid fraction')
    ratio = float(_tabulated_normal_fraction(_LANDAU_LIMIT) / excitation_normal_fraction(_LANDAU_LIMIT))
    warm = np.maximum(values, _LANDAU_LIMIT)
    normal = np.where(values < _LANDAU_LIMIT,
                      excitation_normal_fraction(values) * ratio ** ((values / _LANDAU_LIMIT) ** 2),
                      _tabulated_normal_fraction(warm))
    fraction = 1.0 - normal
    if thickness is None:
        return fraction[()]
    heights = np.asarray(thickness, dtype=float)
    if not np.all(heights > 0.0):
        raise ValueError('helium-4 superfluid fraction: the film thickness must be > 0')
    return np.broadcast_to(fraction, np.broadcast_shapes(fraction.shape, heights.shape)).copy()[()]


def specific_heat(temperature):
    """Specific heat of the liquid at saturated vapour pressure [J/(kg K)] ([DB98] spline from 0.01 K; below, T^3)."""
    values = _checked(temperature, 'specific heat')
    molar = 10.0 ** _spline(_LOG_SPECIFIC_HEAT)(np.maximum(values, _PHONON_LIMIT))
    return (molar * np.minimum(values / _PHONON_LIMIT, 1.0) ** 3 / MOLAR_MASS)[()]


def _spline_share(values, window):
    """Weight of a spline over `window` = (start, stop) [K]: 0 below, 1 above, smooth between."""
    start, stop = window
    share = np.clip((values - start) / (stop - start), 0.0, 1.0)
    return share ** 2 * (3.0 - 2.0 * share)


@functools.lru_cache(maxsize=1)
def _caloric_table():
    """(ln T, ln s, ln g) on a logarithmic grid from _PHONON_LIMIT to T_MAX: s = integral of C / T [J/(kg K)] and g =
    integral of s dT [J/kg] from 0 K (trapezoids in ln T; below the grid C ~ T^3 exactly: s = C / 3, g = s T / 4)."""
    logarithm = np.linspace(math.log(_PHONON_LIMIT), math.log(T_MAX), _CALORIC_POINTS)
    grid = np.clip(np.exp(logarithm), _PHONON_LIMIT, T_MAX)
    step = logarithm[1] - logarithm[0]

    def integrated(start, integrand):
        return start + np.concatenate(([0.0], np.cumsum(0.5 * step * (integrand[1:] + integrand[:-1]))))

    heat = specific_heat(grid)
    entropies = integrated(heat[0] / 3.0, heat)
    free = integrated(entropies[0] * grid[0] / 4.0, entropies * grid)
    return logarithm, np.log(entropies), np.log(free)


def _caloric(values, column, power):
    """Column (1: s, 2: g) of _caloric_table at `values`, ~ T^power below its grid."""
    table = _caloric_table()
    warm = np.maximum(values, _PHONON_LIMIT)
    return (np.exp(np.interp(np.log(warm), table[0], table[column]))
            * np.minimum(values / _PHONON_LIMIT, 1.0) ** power)


def entropy(temperature):
    """Entropy of the liquid [J/(kg K)] (all of it carried by the normal fluid): 6.92 T^3 below about 0.5 K, about
    52 at 1.2 K, 197 at 1.5 K, 962 at 2 K."""
    return _caloric(_checked(temperature, 'entropy'), 1, 3)[()]


def entropy_integral(temperature):
    """Integral of the entropy from 0 K, int s dT [J/kg]: how far a rise of the temperature lowers the chemical potential
    of the liquid (thermomechanical / fountain effect; 1.73 T^4 below about 0.5 K)."""
    return _caloric(_checked(temperature, 'entropy integral'), 2, 4)[()]


def vapour_pressure(temperature):
    """Saturated vapour pressure [Pa] (0 at 0 K; 0.110 at 0.65 K, 115 at 1.25 K, 3130 at 2 K).

    Below 0.65 K (no scale or table reaches there) equal chemical potentials of the liquid, -(L_0 + integral s dT), and
    of the ideal vapour: p = k_B T (m k_B T / (2 pi hbar^2))^(3/2) exp(-(L_0 + integral s dT) / (R T)). Above 0.85 K the
    [DB98] spline of the ITS-90 vapour pressures; in between a smooth passage from one to the other (they agree to
    about 1e-3)."""
    values = _checked(temperature, 'vapour pressure')
    safe = np.where(values > 0.0, values, 1.0)
    energy = K_B * safe
    logarithm = (np.log(energy) + 1.5 * np.log(HELIUM_4_MASS * energy / (2.0 * math.pi * HBAR ** 2))
                 - (LATENT_HEAT_ZERO + _caloric(safe, 2, 4)) / (SPECIFIC_GAS_CONSTANT * safe))
    share = _spline_share(safe, _VAPOUR_BLEND)
    tabulated = np.log(_spline(_VAPOUR_PRESSURE)(np.maximum(safe, _VAPOUR_BLEND[0])))
    return np.where(values > 0.0, np.exp((1.0 - share) * logarithm + share * tabulated), 0.0)[()]


def latent_heat(temperature):
    """Latent heat of evaporation [J/kg]: 14.95 kJ/kg at 0 K, 20.07 at 1 K, 22.32 at 1.5 K, largest near 1.95 K (23.28),
    22.7 at 2.17 K.

    Above 0.7 K the spline of [DB98] (Table 16.3: 89.35 J/mol at 1.5 K; the measurements behind it start at 1 K and
    differ by up to 0.4 %). Below 0.5 K L = L_0 + 5/2 R T - (enthalpy of the liquid), the enthalpy T s - integral of
    s dT: exact for an ideal vapour, slope 5/2 R at 0 K. In between a smooth passage: the two cross at 0.64 K, the
    formula is 3.3e-4 lower at 0.5 K and 2.7e-4 higher at 0.7 K. In denser vapour it is too high: by 0.3 % at 1 K,
    0.7 % at 1.5 K, 1.9 % at 2 K."""
    values = _checked(temperature, 'latent heat')
    enthalpy = values * _caloric(values, 1, 3) - _caloric(values, 2, 4)
    ideal = LATENT_HEAT_ZERO + 2.5 * SPECIFIC_GAS_CONSTANT * values - enthalpy
    share = _spline_share(values, _LATENT_BLEND)
    return ((1.0 - share) * ideal + share * _spline(_LATENT_HEAT)(values) / MOLAR_MASS)[()]


def surface_tension(temperature):
    """Surface tension against the vapour [N/m]: 3.544e-4 at 0 K, 3.47e-4 at 1 K, 3.32e-4 at 1.5 K ([DB98] spline; its
    0 K value is that of Iino, Suzuki and Ikushima 1985, 354.4 +- 0.5 uN/m). Other measurements are 6 % higher (375 +- 3
    uN/m, Roche et al., J. Low Temp. Phys. 106, 565 (1997)): the absolute value is that uncertain."""
    return _spline(_SURFACE_TENSION)(_checked(temperature, 'surface tension'))[()]


def surface_heat_capacity(temperature):
    """Heat capacity of the free surface [J/(m^2 K)], -T d^2(surface tension)/dT^2: 1.0e-6 at 0.1 K, 8.4e-6 at 0.5 K,
    3.6e-5 at 1 K. In a 10 nm film more than that of the liquid itself below about 0.7 K.

    Above 0.5 K the [DB98] spline. Below 0.3 K its second derivative follows the choice of its end (25 % too high at 0.1 K);
    there thermal ripples of the surface (ripplons, omega^2 = sigma k^3 / rho), _RIPPLE (rho / sigma)^(2/3) k_B^(7/3)
    T^(4/3) / hbar^(4/3); both agree to 1 % at 0.4 and 0.5 K. No film thickness in it: k h of the ripples is about 12 at
    0.5 K and 4 at 0.1 K in 10 nm."""
    values = _checked(temperature, 'surface heat capacity')
    ripples = (_RIPPLE * (float(density(0.0)) / float(surface_tension(0.0))) ** (2.0 / 3.0)
               * K_B ** (7.0 / 3.0) * (values / HBAR) ** (4.0 / 3.0))
    share = _spline_share(values, _RIPPLE_BLEND)
    return ((1.0 - share) * ripples - share * values * _spline(_SURFACE_TENSION).derivative(2)(values))[()]


def first_sound_speed(temperature):
    """Speed of first sound (pressure waves in bulk) [m/s]: 238.2 at 0 K, 237.8 at 1 K ([DB98] spline)."""
    return 1e2 * _spline(_FIRST_SOUND)(_checked(temperature, 'first sound speed'))[()]
