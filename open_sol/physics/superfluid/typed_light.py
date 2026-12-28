"""An optical resonance typed by its numbers (frequency, shift per film thickness, linewidth, pattern on the film) in
place of a solved light model, for every film family (host numpy)."""
# The film reads a resonance through optics.SurfaceOpticalSamples alone, so a typed one is written as such samples: with
# G = shift_per_thickness [Hz/m], the shift by an even change of the thickness of the whole film, and the pattern p,
#   pull_density = 2 pi G p / int p dA      (rad/s per m^3; int over the film as weighted in optics.py),
# and an all-tangential field of |E|^2 = p and energy U = -(omega / 2) eps0 (eps_h - eps_a) int p dA / (2 pi G) gives
# exactly this density in every formula of optics.py (pull, force of N photons, light near the film). G < 0: helium in
# place of vacuum lowers a resonance.
#
# Not known, hence refused: the field inside the solid and beside its faces (helium in corners, full holes, light that
# is turned around the axis), its change with the solid (a vibrating wall), the open-cavity form. Nothing is estimated
# for the thickness of the film or sharp edges: the numbers are taken as those of the film as it is.
#
# A 1D model is a strip `width_across` wide, whose matrices are per metre across: samples.mirror_factor (whole / drawn)
# carries the width, so masses and photons count the strip; G is that of the strip.
import math

import numpy as np

from ...core.constants import C0, EPS0
from ..em.eigenfrequency import EigenSolve, Resonance
from .optics import TYPED_LIGHT, SurfaceOpticalSamples

TYPE_LABEL = 'typed_optical_resonance'
_TWO_PI = 2.0 * math.pi


class TypedResonance:
    """A typed optical resonance of one film (module header); stands for the solved optical physics in
    optomechanics.film_samples and FilmOptomechanicalCoupling.evaluate, with resonance 1 as its only one."""
    type_label = TYPE_LABEL

    def __init__(self, solver, optical_frequency, shift_per_thickness, linewidth, light_profile=None, *, name='light',
                 width_across=None):
        self.solver, self.name = solver, name
        self.optical_frequency, self.linewidth = float(optical_frequency), float(linewidth)      # [Hz]
        self.shift_per_thickness = float(shift_per_thickness)                                    # [Hz/m]
        if not (math.isfinite(self.optical_frequency) and self.optical_frequency > 0.0):
            raise ValueError(f'{self.label}: optical_frequency must be > 0 Hz, got {optical_frequency!r}')
        if not (math.isfinite(self.linewidth) and self.linewidth > 0.0):
            raise ValueError(f'{self.label}: linewidth must be > 0 Hz, got {linewidth!r}')
        if not (math.isfinite(self.shift_per_thickness) and self.shift_per_thickness < 0.0):
            raise ValueError(f'{self.label}: shift_per_thickness must be < 0 Hz/m (a thicker film lowers the '
                             f'resonance), got {shift_per_thickness!r}')
        self.light_profile = light_profile
        self.width_across = None if width_across is None else float(width_across)
        omega = complex(_TWO_PI * self.optical_frequency, math.pi * self.linewidth)
        self.eigen_solve = EigenSolve([Resonance(
            omega=omega, wavelength=C0 / self.optical_frequency, q_factor=self.optical_frequency / self.linewidth,
            pml_fraction=0.0, field=np.zeros(0))], {})

    @property
    def label(self) -> str:
        return f"{TYPE_LABEL} '{self.name}'"

    def _refuse_film(self, solver) -> None:
        """ValueError for a film with something this light cannot see (module header)."""
        if solver is not self.solver:
            raise ValueError(f"{self.label} belongs to the film '{self.solver.name}', not to '{solver.name}'")
        for found, what in ((solver.holes is not None or solver.filled is not None, 'holes full of helium'),
                            (solver.corner_helium() is not None, 'helium in inner corners'),
                            (solver.wall_motion is not None, 'a vibrating solid under the film')):
            if found:
                raise ValueError(f'{self.label} does not go with {what}: how that moves the light follows from the '
                                 'solved field only. Use a light model (optical_physics), or leave it out')

    def _pattern(self, space) -> np.ndarray:
        """(m, q) pattern of |E|^2 at the quadrature points of the film."""
        given = self.light_profile
        values = 1.0 if given is None else given(space.points) if callable(given) else given
        values = np.asarray(values, dtype=np.float64)
        if values.ndim and values.shape != space.weights.shape:
            raise ValueError(f'{self.label}: light_profile of shape {values.shape} for a film of {space.weights.shape} '
                             '(elements, points)')
        values = np.broadcast_to(values, space.weights.shape)
        if not np.isfinite(values).all() or values.min() < 0.0 or not values.max() > 0.0:
            raise ValueError(f'{self.label}: light_profile must be finite, >= 0 and not 0 everywhere on the film: it '
                             f'stands for |E|^2 (found {values.min():.4g} to {values.max():.4g})')
        return values

    def samples(self, solver, eps_helium, eps_ambient=None) -> SurfaceOpticalSamples:
        """SurfaceOpticalSamples at the film's own quadrature points, one row per film element, in their order."""
        self._refuse_film(solver)
        space = solver.static_space
        ambient = 1.0 if eps_ambient is None else float(eps_ambient)
        if not eps_helium > ambient:
            raise ValueError(f'{self.label}: the permittivity of helium {eps_helium!r} must be above that outside the '
                             f'film {ambient!r}')
        factor = float(solver.mirror_factor)
        if space.kind == 'line':
            if self.width_across is None:
                raise ValueError(f'{self.label}: a 1D model is a strip: give width_across [m], its size across the '
                                 'line, which the mass of the waves needs')
            factor *= self.width_across
        pattern = self._pattern(space)
        ring = space.kind == 'outline'
        omega = _TWO_PI * self.optical_frequency
        even = float(np.sum(space.weights * pattern))
        energy = -0.5 * omega * EPS0 * (eps_helium - ambient) * even / (_TWO_PI * self.shift_per_thickness)
        tangential = np.zeros(pattern.shape + (2,), dtype=np.complex128)
        tangential[..., 0] = np.sqrt(pattern)
        return SurfaceOpticalSamples(
            mesh=getattr(solver, 'mesh', None), mesh_kind=TYPED_LIGHT, facets=space.element_entities,
            elements=space.outer_elements, reference=space.reference_points, points=space.points, normals=space.normals,
            weights=space.weights, tangential=tangential, normal=np.zeros(pattern.shape, dtype=np.complex128),
            eps_helium=float(eps_helium), eps_ambient=ambient, omega=omega, energy=complex(energy),
            q_factor=self.optical_frequency / self.linewidth, azimuthal_order=0 if ring else None,
            radius=space.points[..., 0] - float(space.mesh.window[0]) if ring else None, mirror_factor=factor)


def typed_resonance(solver, optical_frequency, shift_per_thickness, linewidth, light_profile=None, *, name='light',
                    width_across=None) -> TypedResonance:
    """TypedResonance kept in solver.typed_lights[name], where an optomechanical_coupling finds it. optical_frequency
    [Hz]; shift_per_thickness [Hz/m] < 0 of an even change of the film; linewidth [Hz] = kappa / 2 pi; light_profile:
    relative |E|^2 on the film (None: even), f(points (m, q, d)) -> (m, q), a number or values at the quadrature points;
    width_across [m]: of the strip a 1D model stands for."""
    light = TypedResonance(solver, optical_frequency, shift_per_thickness, linewidth, light_profile, name=name,
                           width_across=width_across)
    solver.typed_lights[name] = light
    return light


def light_share(optical_frequency, shift_per_thickness, eps_helium) -> float:
    """optics.light_near_film of a typed resonance: the share of its energy within a wavelength / 2 pi of the film that
    the shift [Hz/m] stands for, 0.05 to 0.3 for light in the coated body; above 1 the numbers do not belong
    together."""
    return abs(shift_per_thickness) * C0 / (math.pi * optical_frequency ** 2 * (eps_helium - 1.0))
