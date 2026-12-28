"""RoundSites: pinning sites (vortex_pinning.PinSites) on the film of a round body. Host numpy."""
# A site changes the energy of a vortex near it and holds it; it does not change the film nor its flow (nor does it on
# a plane: a thickness_change is only another way to give the depth). So a RoundFilm, which knows round films only, can
# have sites, and stays exact.
#
# Places are the rows of RoundFilm.marks: s along the outline, angle phi, r from the axis, dr / ds. Distance d of a
# vortex (s, phi, r) to a site (s0, phi0, r0, c = |dr / ds| there):
#   d^2 = (s - s0)^2 + r r0 (2 sin(c (phi - phi0) / 2) / c)^2.
# That is the shortest way on the film exactly on level faces (c = 1), on walls along the axis (c = 0, the last factor
# is phi - phi0) and on cones, all of which unroll into a plane. On a round face or rounded rim it is off by about
# (d / R)^2 / 6, R^2 the product of its two bending radii. A sharp bend has no such formula, as the faces on both sides
# do not unroll together: a site keeps its radius away from it (vortices_outline). Force: the slope of the energy with
# this d, so that the energy balance holds everywhere.
#
# Vectors have the components (around the axis, along the outline): with the outward normal a right-handed frame, in
# which the formulas of the plane hold as they are.
import math

import numpy as np

from .vortex_pinning import OVERLAP, PinSites

LEVEL = 0.9                    # |dr / ds| from which a site around the axis is as good as one on a level face


class RoundSites(PinSites):
    """Sites at distances arcs (p,) [m] along the outline of a RoundFilm and angles (p,) [rad]; the rest as in PinSites.
    numbers (p,): 1-based, of all sites of the film."""

    def __init__(self, film, arcs, angles, radii, depths, capture_radii=None, names=None, numbers=None):
        self.u = np.array([film.at_arc(own) for own in arcs])
        self.positions = film.marks(self.u, angles)
        self._take(radii, depths, capture_radii, names)
        self.numbers = np.arange(1, len(self) + 1) if numbers is None else np.asarray(numbers, dtype=np.int64)
        s, _, r, slope = self.positions.T
        # band of u and half width in phi that hold each site, a little more than needed
        self.band = np.array([[film.at_arc(max(own - reach, 0.0)), film.at_arc(min(own + reach, film.length))]
                              for own, reach in zip(s, self.radii * (1.0 + 1e-6))]).T
        radius = np.concatenate([film.points(self.band)[0], r[None]])
        self.widest = radius.max(axis=0)
        chord = self.radii / np.sqrt(radius.min(axis=0) * r)
        half = 0.5 * np.abs(slope) * chord
        level = half > 1e-6
        self.half_angle = np.where(half < 1.0, np.where(level, 2.0 * np.arcsin(np.minimum(half, 1.0)) / np.where(
            level, np.abs(slope), 1.0), chord), math.pi) * (1.0 + 1e-6)
        around = (self.half_angle >= math.pi) & (np.abs(slope) < LEVEL)
        if around.any():
            k = int(np.flatnonzero(around)[0])
            raise ValueError(f"vortex pinning: the site '{self.names[k]}' is so wide ({self.radii[k]:.3g} m) that it "
                             f'reaches around the whole body, {r[k]:.3g} m from the axis: make it smaller')
        self._refuse_overlap(None)

    def distance_error(self, film) -> np.ndarray:
        """(p,) share by which the distances (header) are off at the rim of each site, from how much dr / ds changes in
        it; 0 on level faces, cylinders and cones."""
        slopes = np.stack([film.marks(ends, np.zeros(len(ends)))[:, 3] for ends in self.band])
        change = np.abs(slopes - self.positions[:, 3]).max(axis=0)
        return change * self.radii / (6.0 * np.maximum(self.positions[:, 2], self.radii))

    def _refuse_overlap(self, size) -> None:
        for second in range(1, len(self)):
            others = np.arange(second)
            apart = np.sqrt(self._offset(self.positions[others], np.full(second, second))[1])
            bad = np.flatnonzero(apart < (self.radii[second] + self.radii[others]) * (1.0 - OVERLAP))
            if len(bad):
                places = [f"'{self.names[k]}' at r = {self.positions[k, 2]:.6g} m, "
                          f'{math.degrees(self.positions[k, 1]):.6g} deg' for k in (int(bad[0]), second)]
                raise ValueError(f'vortex pinning: the sites {places[0]} and {places[1]} overlap: move them apart, or '
                                 'draw one site for both')

    def nearest(self, points) -> tuple:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 4)
        count, own = len(points), len(self)
        away = np.sqrt(self._offset(np.repeat(points, own, axis=0), np.tile(np.arange(own), count))[1])
        away = away.reshape(count, own)
        site = np.argmin(away - self.radii, axis=1)
        return site, away[np.arange(count), site]

    def _offset(self, points, site) -> tuple:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 4)
        (s, angle, r, slope), (s0, angle0, r0, slope0) = points.T, self.positions[site].T
        turn = np.remainder(angle - angle0 + math.pi, 2.0 * math.pi) - math.pi
        half = 0.5 * np.abs(slope0) * turn
        chord = turn * np.sinc(half / math.pi)                                               # 2 sin(c turn / 2) / c
        return (np.stack([r0 * chord * np.cos(half), s - s0 + 0.5 * slope * r0 * chord ** 2], axis=1),
                (s - s0) ** 2 + r * r0 * chord ** 2)
