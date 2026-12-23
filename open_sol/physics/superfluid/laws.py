"""Plain formulas of a superfluid helium-4 film: the van der Waals film potential (optionally retarded) with its
derivatives, equilibrium thickness, third-sound speed, dispersion and crossover wavelength. SI numbers or numpy arrays in,
the same out (broadcast)."""
# Film potential (per mass): U'(h) = mu(h) = -(alpha / h^3) / (1 + h / l), alpha = alpha_vdw > 0 [m^5/s^2], l = the
# retardation length (None: infinite, the plain -alpha / h^3). The retarded form interpolates between h^-3 (h << l) and
# h^-4 (h >> l); l depends on the substrate and has no default here. With x = h / l:
#   U     = alpha [1 / (2 h^2) - 1 / (l h) + ln(1 + l / h) / l^2]            (U -> 0 for h -> infinity)
#   U''   =  (alpha / h^4) (3 + 4 x) / (1 + x)^2                             = f, the restoring coefficient
#   U'''  = -(alpha / h^5) (12 + 30 x + 20 x^2) / (1 + x)^3
#   U'''' =  (alpha / h^6) (60 + 216 x + 270 x^2 + 120 x^3) / (1 + x)^4
# Equilibrium: mu(h) = mu_0 - V, V every other potential per mass (g z, optical, thermal), mu_0 = the chemical potential
# of the vapour measured from bulk helium at saturation at z = 0. A film exists for V - mu_0 = p > 0.
# Small waves about h = d with the normal fluid clamped, r = rho_s / rho: omega^2 = r d k^2 (f + sigma k^2 / rho);
# c3^2 = r d f (= 3 r alpha / d^3 without retardation).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import ATOMIC_MASS_UNIT, K_B, PLANCK

HELIUM_4_MASS = 4.002603254 * ATOMIC_MASS_UNIT      # [kg], atomic mass of helium-4 (AME2020)
CIRCULATION_QUANTUM = PLANCK / HELIUM_4_MASS        # kappa_4 = h / m_4 [m^2/s], one quantum of circulation
STANDARD_GRAVITY = 9.80665                          # [m/s^2], defined value (3rd CGPM 1901)
NEWTON_STEPS = 60                                   # of the retarded equilibrium thickness (a few are used)
NEWTON_TOLERANCE = 1e-14
_SERIES_STEP = 1e-3                                 # |step / h| below which energy_remainder of a retarded law expands
_UNIT_GAUSS = tuple(0.5 * (values + shift) for values, shift in zip(np.polynomial.legendre.leggauss(4), (1.0, 0.0)))
#                                                     points and weights on [0, 1]


def _positive(value, name):
    """value as a float64 array; ValueError unless every entry is finite and > 0."""
    value = np.asarray(value, dtype=np.float64)
    if not (np.isfinite(value).all() and (value > 0.0).all()):
        raise ValueError(f'superfluid film: {name} must be finite and > 0')
    return value


@dataclass(frozen=True, eq=False)
class VanDerWaals:
    """Film potential of a substrate: alpha [m^5/s^2] and retardation_length [m] (None: not retarded) as numbers or
    arrays that broadcast with the thickness h [m] given to the methods (e.g. (m, 1) per element against (m, q))."""
    alpha: object
    retardation_length: object = None

    def __post_init__(self):
        object.__setattr__(self, 'alpha', _positive(self.alpha, 'the van der Waals coefficient alpha'))
        if self.retardation_length is not None:
            object.__setattr__(self, 'retardation_length', _positive(self.retardation_length,
                                                                     'the retardation length'))

    def _ratio(self, h):
        """(h as float64, x = h / l; 0.0 without retardation)."""
        h = np.asarray(h, dtype=np.float64)
        return h, 0.0 if self.retardation_length is None else h / self.retardation_length

    def potential_energy(self, h):
        """U(h) [m^3/s^2]: energy of the film per area and density, 0 for an infinitely thick film."""
        h, x = self._ratio(h)
        if self.retardation_length is None:
            return self.alpha / (2.0 * h ** 2)
        return self.alpha / h ** 2 * (0.5 - x + x ** 2 * np.log1p(1.0 / x))

    def chemical_potential(self, h):
        """U'(h) = mu(h) [m^2/s^2], < 0."""
        h, x = self._ratio(h)
        return -self.alpha / (h ** 3 * (1.0 + x))

    def restoring(self, h):
        """f = U''(h) [m/s^2], > 0."""
        h, x = self._ratio(h)
        return self.alpha / h ** 4 * (3.0 + 4.0 * x) / (1.0 + x) ** 2

    def third_derivative(self, h):
        """U'''(h) [1/s^2], < 0."""
        h, x = self._ratio(h)
        return -self.alpha / h ** 5 * (12.0 + 30.0 * x + 20.0 * x ** 2) / (1.0 + x) ** 3

    def fourth_derivative(self, h):
        """U''''(h) [1/(m s^2)], > 0."""
        h, x = self._ratio(h)
        return self.alpha / h ** 6 * (60.0 + 216.0 * x + 270.0 * x ** 2 + 120.0 * x ** 3) / (1.0 + x) ** 4

    def energy_remainder(self, h, step):
        """U(h + step) - U(h) - U'(h) step [m^3/s^2] >= 0 without cancellation for small steps (h, h + step > 0)."""
        h, x = self._ratio(h)
        step = np.asarray(step, dtype=np.float64)
        u = step / h
        if self.retardation_length is None:
            return self.alpha / (2.0 * h ** 2) * u ** 2 * (3.0 + 2.0 * u) / (1.0 + u) ** 2
        series = step ** 2 * (self.restoring(h) / 2.0 + step * (self.third_derivative(h) / 6.0
                                                                + step * self.fourth_derivative(h) / 24.0))
        direct = self.potential_energy(h + step) - self.potential_energy(h) - self.chemical_potential(h) * step
        return np.where(np.abs(u) < _SERIES_STEP, series, direct)

    def _potential_change(self, h, step):
        """U'(h + step) - U'(h) [m^2/s^2] without cancellation for small steps."""
        h, x = self._ratio(h)
        u = step / h
        change = u * (3.0 + u * (3.0 + u))
        if self.retardation_length is None:
            return self.alpha * change / (h * (1.0 + u)) ** 3
        change = change + x * u * (4.0 + u * (6.0 + u * (4.0 + u)))
        return self.alpha * change / ((h * (1.0 + u)) ** 3 * (1.0 + x) * (1.0 + x + x * u))

    def mean_potential_change(self, h, first, last) -> tuple:
        """(D, dD/dlast), D [m^2/s^2] = mean of U'(h + s) - U'(h) over s from `first` to `last` (thickness changes [m], h +
        both > 0). (last - first) D is the change of energy_remainder(h, s): the force of an energy-conserving time step.
        Closed form without retardation, 4 Gauss points with it; no cancellation for small or equal changes."""
        h = np.asarray(h, dtype=np.float64)
        if self.retardation_length is None:
            x, y = first / h, last / h
            both = x + y
            s = both + x * y                                       # 1 + s = (1 + x) (1 + y)
            grown = 1.0 + s
            below = 2.0 * grown ** 2
            force = (2.0 * s * (2.0 + s) - both) / below
            slope = (4.0 * grown * (1.0 + x) * (1.0 - force) - 1.0) / below
            return self.alpha / h ** 3 * force, self.alpha / h ** 4 * slope
        mean, slope = 0.0, 0.0
        for place, weight in zip(*_UNIT_GAUSS):
            step = first + place * (last - first)
            mean = mean + weight * self._potential_change(h, step)
            slope = slope + weight * place * self.restoring(h + step)
        return mean, slope

    def equilibrium_thickness(self, deficit):
        """h [m] with -mu(h) = deficit [m^2/s^2] > 0 (deficit = V - mu_0: how far the film lies below saturation)."""
        cubed = self.alpha / _positive(deficit, 'the chemical-potential deficit (a film exists only below saturation)')
        h = np.cbrt(cubed)
        if self.retardation_length is None:
            return h
        # h^3 (1 + x) = alpha / deficit: the left side is convex, both starts lie above the root, so Newton falls onto it
        length = self.retardation_length
        h = np.minimum(h, (cubed * length) ** 0.25)
        for _ in range(NEWTON_STEPS):
            step = (h ** 3 * (1.0 + h / length) - cubed) / (h ** 2 * (3.0 + 4.0 * h / length))
            h = h - step
            if np.all(np.abs(step) <= NEWTON_TOLERANCE * h):
                return h
        raise RuntimeError('superfluid film: the retarded equilibrium thickness did not converge')


# ---- equilibrium with the vapour ----
def reservoir_deficit(height, gravity=STANDARD_GRAVITY):
    """V - mu_0 = g H [m^2/s^2] of a film a height H [m] > 0 above the level of bulk helium it is connected with."""
    return float(gravity) * _positive(height, 'the height above the helium level')


def pressure_deficit(pressure_ratio, temperature):
    """-mu_0 = (k_B T / m_4) ln(p_sat / p) [m^2/s^2] of helium gas (ideal) at pressure_ratio p / p_sat in (0, 1) and
    temperature T [K]."""
    ratio = _positive(pressure_ratio, 'the pressure ratio p / p_sat')
    if not (ratio < 1.0).all():
        raise ValueError('superfluid film: the pressure ratio p / p_sat must lie below 1 (at saturation the film grows '
                         'without limit: give the thickness or a reservoir height instead)')
    return -K_B * _positive(temperature, 'the temperature') / HELIUM_4_MASS * np.log(ratio)


# ---- waves ----
def third_sound_speed(h, law, density_ratio):
    """c3 [m/s] of long waves on a film of thickness h [m]: sqrt(r h f(h)), density_ratio r = rho_s / rho."""
    h = _positive(h, 'the film thickness')
    return np.sqrt(np.asarray(density_ratio) * h * law.restoring(h))


def dispersion_omega(wavenumber, h, law, density_ratio, surface_tension, density):
    """omega [rad/s] at wavenumber k [rad/m]: sqrt(r h k^2 (f + sigma k^2 / rho)); sigma [N/m], rho [kg/m^3]."""
    h = _positive(h, 'the film thickness')
    k_squared = np.asarray(wavenumber, dtype=np.float64) ** 2
    return np.sqrt(density_ratio * h * k_squared * (law.restoring(h) + surface_tension * k_squared / density))


def dispersion_wavenumber(omega, h, law, density_ratio, surface_tension, density):
    """k [rad/m] of the travelling wave at omega [rad/s] >= 0 (inverse of dispersion_omega)."""
    h = _positive(h, 'the film thickness')
    f = law.restoring(h)
    drive = np.asarray(omega, dtype=np.float64) ** 2 / (density_ratio * h)   # f k^2 + (sigma / rho) k^4
    # the root without cancellation: k^2 = 2 drive / (f + sqrt(f^2 + 4 (sigma / rho) drive))
    return np.sqrt(2.0 * drive / (f + np.sqrt(f ** 2 + 4.0 * surface_tension / density * drive)))


def healing_length(h, law, surface_tension, density):
    """sqrt(sigma / (rho f)) [m]: the distance over which surface tension smooths a step of the equilibrium thickness."""
    return np.sqrt(surface_tension / (density * law.restoring(_positive(h, 'the film thickness'))))


def crossover_wavelength(h, law, surface_tension, density):
    """Wavelength [m] at which surface tension and the van der Waals force restore a wave equally: 2 pi x the healing
    length (shorter waves are ripplon-like, longer ones third sound)."""
    return 2.0 * math.pi * healing_length(h, law, surface_tension, density)


def atomic_layers(h, density):
    """Thickness in atomic layers of (m_4 / rho)^(1/3) each (0.36 nm at the liquid density)."""
    return np.asarray(h, dtype=np.float64) / (HELIUM_4_MASS / float(density)) ** (1.0 / 3.0)
