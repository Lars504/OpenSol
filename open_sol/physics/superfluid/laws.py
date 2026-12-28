"""Plain formulas of a superfluid helium-4 film: the van der Waals film potential (optionally retarded) with its
derivatives, the same on a bent wall with the curvature energy of the liquid surface (SurfaceLaw), equilibrium
thickness, third-sound speed, dispersion and crossover wavelength. SI numbers or numpy arrays in, the same out
(broadcast)."""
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
#
# Bent wall. kappa_1, kappa_2 = principal curvatures of the solid, > 0 where it is concave towards the helium (wall of
# a hole of radius R: 1 / R, 0; outside of a sphere: -1 / R, -1 / R). The liquid surface is the parallel surface at
# distance h, its area per wall area (1 - kappa_1 h) (1 - kappa_2 h). With the film's flat measure (volume = int h dA)
# the energy per area rho [U + s C], s = sigma / rho, C = ln(1 - kappa_1 h) + ln(1 - kappa_2 h), gives the exact
# capillary pressure:
#   C' = -sum k_i,  C'' = -sum k_i^2,  C''' = -2 sum k_i^3,  C'''' = -6 sum k_i^4,   k_i = kappa_i / (1 - kappa_i h).
# f = U'' + s C'' may be < 0: there the film alone is unstable (hole of radius R: 3 alpha / h^4 < s / (R - h)^2) and
# only the bending stiffness sigma |grad h|^2 can hold it. mu(h) rises from -infinity and is concave as long as f > 0,
# so the thin root of mu(h) = mu_0 is approached from below by Newton steps that never pass it.
# Errors: volume and inertia O(kappa h) (flat measure); U is that of a flat wall (bent: mu grows by the factor
# 1 + (3/4) (kappa_1 + kappa_2) h).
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


class NoFiniteFilm(ValueError):
    """A film part has no finite equilibrium thickness: its potential is too low."""


class WallFills(ValueError):
    """No thin film on a concave wall: the helium closes over it."""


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
    free, bends, support = None, (), 0.0       # as SurfaceLaw: no free surface, a flat wall

    @property
    def vdw(self):
        return self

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


@dataclass(frozen=True, eq=False)
class SurfaceLaw:
    """Film potential per mass of a film on a bent wall (module header: U + s C), with the methods of VanDerWaals: vdw
    the substrate; surface_tension [N/m] (0: no curvature term) and density [kg/m^3] numbers; curvatures (..., 2)
    [1/m], e.g. FilmSpace.curvatures (m, q, 2) against h (m, q); free (m,) or (m, 1) bool: elements that are the free
    surface of a filled volume. There h is a height that may be negative, no wall acts and every method returns 0.
    bends: the kappa_i that are not 0 everywhere; support = s sum max(-kappa_i, 0) [m^2/s^2] >= s C'(h) for every h."""
    vdw: VanDerWaals
    surface_tension: float
    density: float
    curvatures: object = None
    free: object = None

    def __post_init__(self):
        tension, density = float(self.surface_tension), float(self.density)
        if not (math.isfinite(tension) and tension >= 0.0 and math.isfinite(density) and density > 0.0):
            raise ValueError(f'superfluid film: need a surface tension >= 0 and a density > 0, got {tension!r}, '
                             f'{density!r}')
        free = None if self.free is None else np.asarray(self.free, dtype=bool)
        if free is not None:
            free = free[:, None] if free.ndim == 1 else free
            free = free if free.any() else None
        bends, support = (), 0.0
        if self.curvatures is not None and tension > 0.0:
            curvatures = np.asarray(self.curvatures, dtype=np.float64)
            if curvatures.shape[-1:] != (2,) or not np.isfinite(curvatures).all():
                raise ValueError('superfluid film: wall curvatures must be finite, (..., 2), got shape '
                                 f'{curvatures.shape}')
            if free is not None:
                curvatures = np.where(free[..., None], 0.0, curvatures)
            bends = tuple(curvatures[..., axis] for axis in (0, 1) if curvatures[..., axis].any())
            if bends:
                support = tension / density * sum(np.maximum(-kappa, 0.0) for kappa in bends)
        for name, value in (('surface_tension', tension), ('density', density), ('free', free), ('bends', bends),
                            ('support', support), ('_s', tension / density)):
            object.__setattr__(self, name, value)

    @classmethod
    def on_space(cls, space, vdw, surface_tension, density, curvature=True):
        """The law of a FilmSpace: with the curvature of its walls (curvature False: without) and its free surfaces; vdw
        itself where neither exists."""
        law = cls(vdw, surface_tension, density, space.curvatures if curvature else None, space.free_surface)
        return law if law.bends or law.free is not None else vdw

    @property
    def alpha(self):
        return self.vdw.alpha

    @property
    def retardation_length(self):
        return self.vdw.retardation_length

    # ---- pieces ----
    def _on_film(self, h, other=1.0):
        """h with `other` in place of the heights of free surfaces."""
        h = np.asarray(h, dtype=np.float64)
        return h if self.free is None else np.where(self.free, other, h)

    def _off_free(self, values):
        return values if self.free is None else np.where(self.free, 0.0, values)

    def _bent(self, h):
        """[kappa_i / (1 - kappa_i h)]; WallFills where the film reaches the axis of the bend."""
        terms = []
        for kappa in self.bends:
            left = 1.0 - kappa * h
            if not (left > 0.0).all():
                raise WallFills('superfluid film: the film on a concave wall is thicker than the radius of its bend: '
                                'the wall fills')
            terms.append(kappa / left)
        return terms

    def bend_fraction(self, h):
        """Largest kappa_i h: thickness over the radius of the concave bend (<= 0: nowhere concave)."""
        h = self._on_film(h, 0.0)
        return np.max([np.broadcast_to(kappa * h, np.broadcast_shapes(kappa.shape, h.shape)) for kappa in self.bends],
                      axis=0)

    def closing_fraction(self, h, step):
        """Largest share of the liquid surface's radius of curvature 1 / kappa_i - h that the thickness change `step`
        takes (<= 0: it recedes)."""
        step = self._on_film(step, 0.0)
        return max(float(np.max(bent * step)) for bent in self._bent(self._on_film(h)))

    # ---- U + s C and its derivatives ----
    def potential_energy(self, h):
        """U(h) + s C(h) [m^3/s^2]."""
        h = self._on_film(h)
        self._bent(h)
        bent = sum(np.log1p(-kappa * h) for kappa in self.bends)
        return self._off_free(self.vdw.potential_energy(h) + self._s * bent)

    def chemical_potential(self, h):
        """mu(h) = U' + s C' [m^2/s^2]."""
        h = self._on_film(h)
        return self._off_free(self.vdw.chemical_potential(h) - self._s * sum(self._bent(h)))

    def restoring(self, h):
        """f = U'' + s C'' [m/s^2], of either sign."""
        h = self._on_film(h)
        return self._off_free(self.vdw.restoring(h) - self._s * sum(bent ** 2 for bent in self._bent(h)))

    def third_derivative(self, h):
        """U''' + s C''' [1/s^2]."""
        h = self._on_film(h)
        return self._off_free(self.vdw.third_derivative(h) - 2.0 * self._s * sum(bent ** 3 for bent in self._bent(h)))

    def fourth_derivative(self, h):
        """U'''' + s C'''' [1/(m s^2)]."""
        h = self._on_film(h)
        return self._off_free(self.vdw.fourth_derivative(h) - 6.0 * self._s * sum(bent ** 4 for bent in self._bent(h)))

    def energy_remainder(self, h, step):
        """Energy at h + step less its tangent at h [m^3/s^2], without cancellation for small steps (C gives ln(1 - w)
        + w, w = k_i step)."""
        h, step = self._on_film(h), self._on_film(step, 0.0)
        total = self.vdw.energy_remainder(h, step)
        if self.bends:
            self._bent(h + step)
            for bent in self._bent(h):
                w = bent * step
                series = -w ** 2 * (0.5 + w * (1.0 / 3.0 + w * (0.25 + 0.2 * w)))
                total = total + self._s * np.where(np.abs(w) < _SERIES_STEP, series, np.log1p(-w) + w)
        return self._off_free(total)

    def mean_potential_change(self, h, first, last) -> tuple:
        """VanDerWaals.mean_potential_change of the whole law; the curvature part by 4 Gauss points."""
        h, first, last = self._on_film(h), self._on_film(first, 0.0), self._on_film(last, 0.0)
        mean, slope = self.vdw.mean_potential_change(h, first, last)
        if self.bends:
            at_rest = self._bent(h)
            for place, weight in zip(*_UNIT_GAUSS):
                step = first + place * (last - first)
                for before, after in zip(at_rest, self._bent(h + step)):
                    mean = mean - weight * self._s * before * after * step               # k(h + s) - k(h) = k k' s
                    slope = slope - weight * place * self._s * after ** 2
        return self._off_free(mean), self._off_free(slope)

    def equilibrium_thickness(self, deficit):
        """h [m] of the thin film with mu(h) = -deficit [m^2/s^2] (may be < 0 on a convex wall); WallFills where none
        exists. Without the bending stiffness: a short wall can hold a thicker film."""
        if not self.bends:
            return self._off_free(self.vdw.equilibrium_thickness(self._on_film(deficit)))
        deficit = self._on_film(deficit, 1.0)
        h = np.broadcast_to(self.vdw.equilibrium_thickness(deficit + self.support),                # below the root
                            np.broadcast_shapes(np.shape(deficit), self.bends[0].shape))
        none = ('superfluid film: a bent wall holds no thin film at this chemical potential (surface tension pulls the '
                'helium together): a concave wall fills')
        for _ in range(NEWTON_STEPS):
            force = self._off_free(self.chemical_potential(h) + deficit)
            slope = np.where(self.free, 1.0, self.restoring(h)) if self.free is not None else self.restoring(h)
            if not (slope > 0.0).all():
                raise WallFills(none)
            step = -force / slope
            if np.all(step <= NEWTON_TOLERANCE * h):                                      # monotone but for round-off
                return self._off_free(h + step)
            h = h + np.maximum(step, 0.0)
        raise RuntimeError('superfluid film: the equilibrium thickness on a bent wall did not converge')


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
def _film_thickness(h, law):
    """h checked to be > 0 off the free surfaces of the law (1 m on them, where the law returns 0)."""
    return _positive(h if law.free is None else np.where(law.free, 1.0, h), 'the film thickness')


def third_sound_speed(h, law, density_ratio):
    """c3 [m/s] of long waves on a film of thickness h [m]: sqrt(r h f(h)), density_ratio r = rho_s / rho; 0 on a free
    surface and where f < 0 (no long waves)."""
    h = _film_thickness(h, law)
    return np.sqrt(np.asarray(density_ratio) * h * np.maximum(law.restoring(h), 0.0))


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
    """sqrt(sigma / (rho f)) [m]: the distance over which surface tension smooths a step of the equilibrium thickness;
    infinite on a free surface and where f <= 0."""
    f = law.restoring(_film_thickness(h, law))
    if (f > 0.0).all():
        return np.sqrt(surface_tension / (density * f))
    return np.sqrt(np.divide(surface_tension, density * f, out=np.full(np.shape(f), np.inf), where=f > 0.0))


def crossover_wavelength(h, law, surface_tension, density):
    """Wavelength [m] at which surface tension and the van der Waals force restore a wave equally: 2 pi x the healing
    length (shorter waves are ripplon-like, longer ones third sound)."""
    return 2.0 * math.pi * healing_length(h, law, surface_tension, density)


def atomic_layers(h, density):
    """Thickness in atomic layers of (m_4 / rho)^(1/3) each (0.36 nm at the liquid density)."""
    return np.asarray(h, dtype=np.float64) / (HELIUM_4_MASS / float(density)) ** (1.0 / 3.0)
