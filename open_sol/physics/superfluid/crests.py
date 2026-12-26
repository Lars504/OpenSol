"""How many crests a film wave has around the middle of the film: the angular Fourier content of a solved shape on
circles about the axis of each film part, for the tables of resonances and splittings. Host numpy, scipy inside
functions."""
# Circles. n_rings points of the film, spread evenly over area and wave energy, are each turned around the axis of their
# film part (through its centre of area; a mirror plane that cuts the part holds the axis). The shape at a turned point
# comes from the nearest quadrature point by value and slope; where no film lies near, it is 0. |a_n|^2 of the Fourier sum
# over a circle, added up over the circles by area, is the share of order n (+n and -n together).
# A number is given only where the wave sees a round film (the film is there on ROUND of its circles) and one order holds
# ROUND of it. In 3D the axis is x, y or z: the one about which the film is round, on a ball the one that sorts the
# waves best.
import math
from typing import NamedTuple

import numpy as np

ROUND = 0.95                   # least share of one order, and of the circles that lie on the film, for a whole number
NEAR = 0.3                     # x the size of an element: farther than this from every quadrature point is off the film
SMALL = 0.02                   # x the largest amplitude: smaller ones decide no change of sign
_AXES = 'xyz'


class Crests(NamedTuple):
    """orders: crests around per wave (None: no single number); shares of its strongest order; circles: node circles of
    a wave on one round flat film (None: not known); axis: '' (plane, outline) or x, y, z."""
    orders: tuple
    shares: tuple
    circles: tuple
    axis: str = ''


def mode_crests(solver, shapes, n_rings=96):
    """Crests of thickness changes (n_dofs, k) of a film solver; None on a film without an axis (1D)."""
    space, count = solver.static_space, shapes.shape[1]
    if space.kind == 'line':
        return None
    if space.kind == 'outline' or not count:
        return Crests((solver.azimuthal_order,) * count, (1.0,) * count, (None,) * count)
    planes = [('xyz'.index(side[0]), side.endswith('lo')) for side in solver.mirror_sides]
    if len({axis for axis, _ in planes}) < len(planes):        # between two parallel mirrors: a row without a middle
        return Crests((None,) * count, (math.nan,) * count, (None,) * count)
    film = _Film(space, shapes, solver.element_sizes, planes, n_rings)
    if space.kind == 'planar':
        return Crests(*film.sorted_about(None)[:3])
    found = [film.sorted_about(axis) for axis in np.eye(3)]
    round_about = [entry[3] for entry in found]
    best = max((axis for axis in (2, 1, 0) if round_about[axis] >= max(round_about) - 0.01),
               key=lambda axis: round(float(np.mean(found[axis][1])), 3))
    return Crests(*found[best][:3], _AXES[best])


def resonance_crests(solver):
    """mode_crests of the resonances of the last eigen solve, computed once per solve."""
    solve = solver.eigen_solve
    if solver.solved_crests is None or solver.solved_crests[0] is not solve:
        shapes = np.stack([mode.eta for mode in solve.modes], axis=1) if solve.modes else np.empty((0, 0))
        solver.solved_crests = solve, mode_crests(solver, shapes)
    return solver.solved_crests[1]


class _Film:
    """Quadrature points, values and slopes of the shapes, and the centres of the film parts."""

    def __init__(self, space, shapes, sizes, planes, n_rings):
        from scipy.spatial import cKDTree
        flat = space.kind == 'planar'
        self.n_rings, self.count, self.planes = n_rings, shapes.shape[1], planes
        self.points = space.points.reshape(-1, space.points.shape[-1])
        self.weights = space.weights.ravel()
        repeat = space.n_points
        self.reach = NEAR * np.repeat(sizes, repeat)
        self.values = np.stack([space.values_at_quadrature(shape).ravel() for shape in shapes.T], axis=1)
        self.slopes = np.stack([space.gradients_at_quadrature(shape).reshape(self.points.shape) for shape in shapes.T],
                               axis=2)                                                             # (points, d, k)
        self.normals = np.zeros((len(self.points), 0)) if flat else space.normals.reshape(-1, 3)
        self.length = float(np.max(sizes))                    # keeps the two faces of a thin body apart in the search
        self.tree = cKDTree(np.column_stack([self.points, self.length * self.normals]))
        self.parts, self.n_parts = np.repeat(space.component_of_element, repeat), space.n_components
        areas = np.bincount(self.parts, self.weights, minlength=self.n_parts)
        self.centres = np.stack([np.bincount(self.parts, self.weights * column, minlength=self.n_parts) / areas
                                 for column in self.points.T], axis=1)
        self.walls = []                                       # (axis, place, which side is drawn) of the mirror planes
        for axis, low in planes:
            column, whole = space.dof_points[:, axis], space.mesh.points[:, axis]
            place, sign = (whole.min(), 1.0) if low else (whole.max(), -1.0)
            touching = np.unique(space.component_of_dof[np.abs(column - place) <= 1e-6 * np.ptp(whole)])
            self.centres[touching, axis] = place
            self.walls.append((axis, place, sign))
        energy = np.abs(self.values) ** 2
        sums = np.maximum(self.weights @ energy, 1e-300)
        self.density = 0.5 / self.weights.sum() + 0.5 * (energy / sums).mean(axis=1)      # of the circles per area

    def sorted_about(self, axis) -> tuple:
        """(orders, shares, node circles, how much of the circles is on the film) about an axis (3,), None: a plane."""
        away = self.points - self.centres[self.parts]
        if axis is None:
            radius, sideways = np.linalg.norm(away, axis=1), np.column_stack([-away[:, 1], away[:, 0]])
        else:
            sideways = np.cross(axis, away)
            radius = np.linalg.norm(sideways, axis=1)
        row = np.argsort(radius, kind='stable')
        level = np.cumsum((self.density * self.weights)[row])
        chosen = row[np.searchsorted(level, (np.arange(self.n_rings) + 0.5) / self.n_rings * level[-1])]
        turning = np.einsum('pc,pck->pk', sideways, self.slopes)
        sizes = np.maximum(self.weights @ np.abs(self.values) ** 2, 1e-300)
        highest = math.sqrt(float((self.weights @ np.abs(turning) ** 2 / sizes).max()))            # rms order
        n_angles = int(min(max(32, 2 ** math.ceil(math.log2(4.0 * (highest + 2.0)))), 2048))
        angles = 2.0 * math.pi * np.arange(n_angles) / n_angles
        values, there = self._around(axis, away[chosen], self.centres[self.parts[chosen]], self.normals[chosen], angles)
        weights = 1.0 / self.density[chosen]
        power = np.abs(values) ** 2
        seen = np.einsum('r,rak->k', weights, power)
        amplitudes = np.fft.fft(values, axis=1) / n_angles                                       # (rings, orders, k)
        content = np.einsum('r,rnk->nk', weights, np.abs(amplitudes) ** 2) * n_angles
        half = n_angles // 2
        folded = content[:half + 1].copy()
        folded[1:half] += content[:half:-1]
        strongest = folded.argmax(axis=0)
        shares = folded.max(axis=0) / np.maximum(seen, 1e-300)
        ring = power.sum(axis=1) / np.maximum(there.sum(axis=1), 1)[:, None] * weights[:, None]
        on_film = (ring * there.mean(axis=1)[:, None]).sum(axis=0) / np.maximum(ring.sum(axis=0), 1e-300)
        known = (shares >= ROUND) & (on_film >= ROUND)
        circles = [None if axis is not None or not known[k] else
                   self._node_circles(amplitudes[:, :, k], int(strongest[k]), np.arctan2(*away[chosen].T[::-1]))
                   for k in range(self.count)]
        return (tuple(int(order) if good else None for order, good in zip(strongest, known)),
                tuple(float(share) for share in np.minimum(shares, 1.0)), tuple(circles), float(there.mean()))

    def _around(self, axis, away, centres, normals, angles) -> tuple:
        """((rings, angles, k) values, bool (rings, angles): on the film) of the chosen points turned by the angles."""
        def turned(vectors):
            cos, sin = np.cos(angles)[None, :, None], np.sin(angles)[None, :, None]
            if axis is None:
                return cos * vectors[:, None] + sin * np.column_stack([-vectors[:, 1], vectors[:, 0]])[:, None]
            along = (vectors @ axis)[:, None] * axis
            return along[:, None] + cos * (vectors - along)[:, None] + sin * np.cross(axis, vectors)[:, None]
        places = (centres[:, None] + turned(away)).reshape(-1, away.shape[1])
        facing = np.zeros((len(places), 0)) if axis is None else turned(normals).reshape(-1, 3)
        for wall, place, side in self.walls:                                  # even waves: the image has the same value
            behind = side * (places[:, wall] - place) < 0.0
            places[behind, wall] = 2.0 * place - places[behind, wall]
            if axis is not None:
                facing[behind, wall] *= -1.0
        nearest = self.tree.query(np.column_stack([places, self.length * facing]))[1]
        step = places - self.points[nearest]
        there = np.linalg.norm(step, axis=1) <= self.reach[nearest]
        values = self.values[nearest] + np.einsum('pc,pck->pk', step, self.slopes[nearest])
        shape = (len(away), len(angles))
        return np.where(there[:, None], values, 0.0).reshape(*shape, self.count), there.reshape(shape)

    def _node_circles(self, amplitudes, order, start):
        """Changes of sign of one order along the radius, start: azimuths of the chosen
        points; None on several films or where the circles are too few."""
        if self.n_parts > 1:
            return None
        turn = np.exp(-1j * order * start)
        one, other = amplitudes[:, order] * turn, amplitudes[:, -order] * turn.conj()
        radial = one if np.abs(one).max() >= np.abs(other).max() else other
        peak = radial[np.abs(radial).argmax()]
        signs = np.sign((radial * np.conj(peak)).real[np.abs(radial) > SMALL * abs(peak)])
        number = int((signs[1:] != signs[:-1]).sum())
        return number if 4 * number <= self.n_rings else None
