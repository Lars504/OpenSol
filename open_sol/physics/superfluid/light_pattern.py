"""LightPattern: steady light over a flat superfluid film, given as a pattern in the drawing plane. It thins or thickens
the film at rest through its potential on the surface, and with it guides vortices (vortex_traps.py). Host numpy."""
# Potential. Peak phasors E of the light at the film surface, on the vacuum side of it (E_t along, E_n across the
# surface). Helium (eps_h) that replaces vacuum gains the energy per mass
#   V = -(eps0 / (4 rho)) (eps_h - 1) (|E_t|^2 + |E_n|^2 / eps_h)       <= 0: thicker where it is bright,
# the same as optics.py ("Chemical potential") with eps_a = 1 and D_n = eps0 E_n; the outward pressure is -rho V.
# Pattern. V = -v0 g(x, y), g >= 0 with the largest value 1. The strength v0 is given once, as
#   the peak of |E|^2:   v0 = eps0 (eps_h - 1) (1 - q + q / eps_h) |E|^2 / (4 rho),   q = |E_n|^2 / |E|^2 everywhere,
#   N photons or their energy N h f:   v0 = N h f' / (rho int g dA),   f' = -df / d(eta) > 0 [Hz/m]: how far the
#     frequency of the resonance falls per metre of film added evenly on the drawn film. (N photons gain -N h f'
#     int g eta dA / int g dA by a displacement eta: the energy int rho V eta dA. f' holds the polarisation and the
#     depth of the mode; for a field of effective depth L = int eps |E|^2 dz / |E_t|^2 it is f (eps_h - 1) / (2 L).)
# Rings. x = (r - r0) / w, p bright rings: g ~ H_(p-1)(x)^2 exp(-x^2) (1 + C cos(2 M phi + phase)), H Hermite
# polynomials; w is the 1 / e half width of |E|^2 for p = 1. C = 0 one travelling wave exp(-j M phi), C = 1 two equal
# opposite ones whose fields are parallel (with the E_phi part C = (|E|^2 - 2 |E_phi|^2) / |E|^2, optics.py "B_x").
# Left out: the light solved again on the deformed film (its frequency shift by the thickness change is reported), the
# fall of the field over the film thickness (2 gamma d, a few % at 10 nm), and HEAT, by far the largest: light that is
# absorbed warms the film, and helium flows to the warm place (fountain effect, thicker there). A microsphere on its
# stem leads away 4.1e-9 W/K at 0.28 K, 0.24 mK per absorbed pW (arXiv:2208.05660): some nW absorbed are about 1 K. The
# coupling heat_superfluid_temperature adds it to the film at rest, from the absorbed power given to a heat physics;
# vortex_light.py tells what each does to a vortex.
import math

import numpy as np

from ...core.constants import EPS0, PLANCK, C0

PHOTON_NUMBER, STORED_ENERGY, PEAK_FIELD = 'photon_number', 'stored_energy', 'peak_field_squared'
AMOUNTS = (PEAK_FIELD, PHOTON_NUMBER, STORED_ENERGY)
COARSE = 0.1         # difference of the pattern from its interpolation on the mesh above which a warning follows
NEAR_PEAK, PEAK_GRID = 0.7, 12        # where and how finely (parts of an edge) the peak of the pattern is looked for
SHORT = 5.0          # x the film thickness: a pattern that changes over less is outside the thin-film equation
ROUNDING = 1e-12     # x the largest value: negative values of an expression that count as 0
COLUMNS = (('photon_number', '1'), ('stored_energy', 'J'), ('peak_field_squared', 'V^2/m^2'), ('peak_pressure', 'Pa'),
           ('largest_increase', 'm'), ('largest_decrease', 'm'), ('optical_shift', 'Hz'), ('pattern_area', 'm^2'),
           ('power_lost', 'W'))


def ring_pattern(radius, width, bright_rings=1, wave_number=0, contrast=0.0, phase=0.0, centre=None):
    """f(points (.., 2), middle (2,)) -> g of the module header, not normalised; centre None: `middle`; phase [rad]."""
    from numpy.polynomial.hermite import hermval
    order = [0.0] * (int(bright_rings) - 1) + [1.0]

    def pattern(points, middle):
        apart = points - (middle if centre is None else np.asarray(centre, dtype=np.float64))
        x = np.clip((np.hypot(apart[..., 0], apart[..., 1]) - radius) / width, -30.0, 30.0)
        around = 1.0 + contrast * np.cos(2.0 * wave_number * np.arctan2(apart[..., 1], apart[..., 0]) + phase)
        return hermval(x, order) ** 2 * np.exp(-x ** 2) * around
    return pattern


def table_pattern(radii, values, centre=None):
    """The same of values at radii [m] (linear between them, 0 beyond the last), not normalised."""
    radii, values = np.asarray(radii, dtype=np.float64), np.asarray(values, dtype=np.float64)

    def pattern(points, middle):
        apart = points - (middle if centre is None else np.asarray(centre, dtype=np.float64))
        return np.interp(np.hypot(apart[..., 0], apart[..., 1]), radii, values, right=0.0)
    return pattern


class LightPattern:
    """Module header, for one film solver. pattern: f(points (.., 2), middle of the film (2,)) -> g; amount: (AMOUNTS,
    value); frequency_pull f' [Hz/m] or None; normal_fraction q; quality: loaded quality factor of the
    light, for the power it loses."""

    def __init__(self, solver, name, pattern, amount, *, permittivity, wavelength, frequency_pull=None,
                 normal_fraction=0.0, quality=None):
        self.solver, self.name, self.pattern, self.amount = solver, name, pattern, amount
        self.permittivity, self.wavelength, self.frequency_pull = float(permittivity), float(wavelength), frequency_pull
        self.normal_fraction = float(normal_fraction)
        self.quality, self._off, self._slope = quality, False, 0.0
        self._shape = self._dark = None        # (space, g (m, q), int g dA), (profile, thickness without this light)
        solver.add_static_potential(name, self.potential)

    @property
    def label(self) -> str:
        return f"{self.solver.label}: light_pattern '{self.name}'"

    def shape(self, space) -> tuple:
        """(g (m, q), int g dA [m^2]) on the film."""
        if self._shape is None or self._shape[0] is not space:
            middle = (space.weights[..., None] * space.points).sum(axis=(0, 1)) / space.area
            values = np.asarray(self.pattern(space.points, middle), dtype=np.float64)
            nodal = np.asarray(self.pattern(space.dof_points[None], middle), dtype=np.float64)[0]
            if not (np.isfinite(values).all() and np.isfinite(nodal).all()):
                raise ValueError(f'{self.label}: the pattern is not finite everywhere on the film')
            largest = max(float(values.max()), float(nodal.max()))
            lowest = min(float(values.min()), float(nodal.min()))
            if lowest < -ROUNDING * max(largest, -lowest):
                raise ValueError(f'{self.label}: the pattern is negative on the film (down to {lowest:.3g}): it stands '
                                 'for |E|^2, which is never below 0')
            area = space.integral(values)
            if not (largest > 0.0 and area > 0.0):
                raise ValueError(f'{self.label}: no light falls on the film: check the place and size of the pattern')
            largest = self._peak(space, values, middle, largest)
            values, nodal, area = values / largest, nodal / largest, area / largest
            values = np.maximum(values, 0.0)
            self._check(space, values, nodal)
            self._shape = space, values, area
        return self._shape[1:]

    def _peak(self, space, values, middle, largest) -> float:
        """Largest value of the pattern on the film, on a fine grid in the elements that come near it."""
        near = np.flatnonzero(values.max(axis=1) >= NEAR_PEAK * largest)
        steps = np.arange(PEAK_GRID + 1) / PEAK_GRID
        second, third = np.meshgrid(steps, steps, indexing='ij')
        inside = second + third <= 1.0 + 1e-9
        second, third = second[inside], third[inside]
        shares = np.stack([1.0 - second - third, second, third], axis=1)
        corners = space.dof_points[space.element_dofs[near, :3]]
        fine = np.asarray(self.pattern(np.einsum('pk,mkc->mpc', shares, corners), middle), dtype=np.float64)
        return max(largest, float(fine.max(initial=0.0)))

    def _check(self, space, values, nodal) -> None:
        """Warnings of a mesh or a film too coarse for the pattern."""
        error = float(np.abs(space.values_at_quadrature(nodal) - values).max())
        if error > COARSE:
            self.solver.warn_once(f'light mesh {self.name}',
                                  f'{self.label}: the pattern changes within one mesh element (up to '
                                  f'{100.0 * error:.0f} % of its peak between the mesh points): use smaller elements')
        self._slope = float(np.sqrt((space.gradients_at_quadrature(nodal) ** 2).sum(axis=-1)).max())
        if self.solver.filling.kind == 'mean_thickness':
            self._check_scale(self.solver.filling.value)

    def _check_scale(self, thickness) -> None:
        """Warning of a pattern finer than the film equation bears; thickness: largest of the film [m]."""
        if self._slope * SHORT * thickness > 1.0:
            self.solver.warn_once(f'light scale {self.name}',
                                  f'{self.label}: the pattern changes over {1.0 / self._slope:.2g} m, '
                                  'less than a few film thicknesses: the film equation (thickness changing slowly '
                                  'along the surface) does not hold there')

    @property
    def _field_factor(self) -> float:
        """v0 / peak |E|^2."""
        q, eps = self.normal_fraction, self.permittivity
        return EPS0 * (eps - 1.0) * (1.0 - q + q / eps) / (4.0 * self.solver.helium.density)

    def strength(self, space) -> float:
        """v0 [m^2/s^2] of the module header."""
        kind, value = self.amount
        if kind == PEAK_FIELD:
            return self._field_factor * value
        if self.frequency_pull is None:
            raise ValueError(f'{self.label}: {kind} needs frequency_pull (or give {PEAK_FIELD})')
        photons = value if kind == PHOTON_NUMBER else value * self.wavelength / (PLANCK * C0)
        return photons * PLANCK * self.frequency_pull / (self.solver.helium.density * self.shape(space)[1])

    def potential(self, solver, space):
        """V (m, q) [m^2/s^2]."""
        return 0.0 if self._off else -self.strength(space) * self.shape(space)[0]

    def thickness_change(self) -> np.ndarray:
        """(n_dofs,) [m] film at rest with this light - without it (everything else as it is)."""
        solver, profile = self.solver, self.solver.profile
        if self._dark is None or self._dark[0] is not profile:
            self._off = True
            try:
                self._dark = profile, solver.rest_state(start=profile.thickness, warn=False)[0].thickness
            finally:
                self._off = False
        return profile.thickness - self._dark[1]

    def row(self) -> list:
        """COLUMNS; None where frequency_pull is needed and missing."""
        solver, space = self.solver, self.solver.static_space
        change, (shape, area), strength = self.thickness_change(), self.shape(space), self.strength(space)
        self._check_scale(float(solver.profile.thickness.max()))
        density, photons, energy, shift, lost = solver.helium.density, None, None, None, None
        if self.frequency_pull is not None:
            photons = strength * density * area / (PLANCK * self.frequency_pull)
            energy = photons * PLANCK * C0 / self.wavelength
            if self.quality is not None:
                lost = 2.0 * math.pi * C0 / self.wavelength * energy / self.quality
            shift = -self.frequency_pull * float(space.integral(shape * space.values_at_quadrature(change))) / area
        return [photons, energy,
                strength / self._field_factor, density * strength, float(change.max()), float(change.min()), shift,
                float(area), lost]
