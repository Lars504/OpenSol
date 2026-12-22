"""Exact residence times of particle moves per mesh element: a straight move split where it crosses element faces, and
the time laws along it. Used where the deposited charge goes back into the field (a point-sampled deposit jumps by a
whole time step when a path shifts, so the fixed point of the beam could not converge). Host numpy, no
model, no domain."""
# A move start -> end of duration T covers the chord fraction s; the time a particle spends between the fractions s1 and
# s2 is T (tau(s2) - tau(s1)), tau(0) = 0 and tau(1) = 1, so the times of the pieces always add up to T:
#   constant velocity (a Boris step, a wall probe): tau = s;
#   constant acceleration (an adaptive step) s = a tau + (1 - a) tau^2, a = (v0 T) . chord / |chord|^2;
#   the gap of a space-charge-limited emitter from rest at the surface: gap_transit / gap_time_fraction.
# The walk runs on the straight elements and (axisymmetric) on the chord in (r, z): curved edges and the hyperbola of a
# passage beside the axis are off by less than a step, the total time never.
import math

import numpy as np

MAX_CROSSINGS = 1000    # elements per move; the rest of a longer (or round-off trapped) move is booked on the last one
_NEWTON_STEPS = 16      # gap_time_fraction: monotone from s^(1/3), quadratic at the end


class ElementWalk:
    """Straight moves through the free elements of a triangle / tetrahedron mesh. gradient (n, d + 1, d) and origin
    (n, d): barycentric lambda_i(x) = delta_i0 + gradient_i . (x - origin); neighbour (n, d + 1): the free element
    beyond the face opposite vertex i, -1 where it is closed."""

    def __init__(self, mesh, free):
        triangles = hasattr(mesh, 'triangles')
        vertices = mesh.triangles if triangles else mesh.tets
        faces = np.asarray(mesh.element_edges if triangles else mesh.element_faces, dtype=np.int64)
        face_elements = np.asarray(mesh.edge_elements if triangles else mesh.face_elements, dtype=np.int64)
        nodes = np.asarray(mesh.points, dtype=np.float64)[vertices]                    # (n, d + 1, d)
        inverse = np.linalg.inv(np.transpose(nodes[:, 1:] - nodes[:, :1], (0, 2, 1)))   # rows: grad lambda_1..d
        self.origin = nodes[:, 0].copy()
        self.gradient = np.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)
        pairs = face_elements[faces]                                                   # (n, d + 1, 2)
        own = np.arange(len(faces))[:, None]
        other = np.where(pairs[..., 0] == own, pairs[..., 1], pairs[..., 0])
        self.neighbour = np.where((other >= 0) & free[np.maximum(other, 0)], other, -1)

    def pieces(self, element, start, end) -> tuple:
        """(row, element, low, high (m,), cut (k,)) of the moves start -> end ((k, d) plane points, start in `element`):
        chord fractions [low, high] of move `row` in each element it passes, each move covered from 0 to 1; cut: the
        move meets a closed face before its end (the rest is booked on the element before it)."""
        count = len(element)
        row, cell, low = np.arange(count), np.array(element, dtype=np.int64), np.zeros(count)
        cut = np.zeros(count, dtype=bool)
        found = []
        for _ in range(MAX_CROSSINGS):
            if not row.size:
                break
            gradient = self.gradient[cell]
            value = np.einsum('kij,kj->ki', gradient, start[row] - self.origin[cell])
            value[:, 0] += 1.0
            rate = np.einsum('kij,kj->ki', gradient, end[row] - start[row])
            leaving = rate < 0.0
            crossing = np.where(leaving, value / np.where(leaving, -rate, 1.0), np.inf)
            face = np.argmin(crossing, axis=1)
            leave = np.maximum(crossing[np.arange(row.size), face], low)
            beyond = self.neighbour[cell, face]
            last = (leave >= 1.0) | (beyond < 0)
            cut[row] = last & (leave < 1.0 - 1e-9)
            high = np.where(last, 1.0, leave)
            found.append((row, cell, low, high))
            row, cell, low = row[~last], beyond[~last], high[~last]
        if row.size:
            found.append((row, cell, low, np.ones(row.size)))
        if not found:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, np.zeros(0), np.zeros(0), cut
        return (*(np.concatenate(column) for column in zip(*found)), cut)


# ---- time laws ----
def accelerated_time_fraction(fraction, share) -> np.ndarray:
    """tau of chord fractions s under constant acceleration: s = a tau + (1 - a) tau^2, `share` a in [0, 2] (0: from
    rest, 1: constant speed, 2: to rest)."""
    root = np.sqrt(np.maximum(share * share + 4.0 * (1.0 - share) * fraction, 0.0))
    total = share + root
    return np.where(total > 0.0, np.minimum(2.0 * fraction / np.where(total > 0.0, total, 1.0), 1.0), 0.0)


def gap_transit(limit_fraction) -> np.ndarray:
    """theta = T v_d / d of a planar gap d crossed from rest at the current density j J_CL (0 < j <= 1, J_CL the
    Child-Langmuir limit of the gap), v_d the speed at its end: Llewellyn's x = a0 t^2 / 2 + k t^3 / 6, k = q J / (m
    eps0), gives j theta^3 / 54 - theta / 2 + 1 = 0: theta = 2 (no space charge) .. 3 (the limit)."""
    root = np.sqrt(np.clip(limit_fraction, 1e-12, 1.0))
    return 6.0 / root * np.sin(np.arcsin(root) / 3.0)


def gap_time_fraction(fraction, cubic) -> np.ndarray:
    """tau at the gap fraction s = (1 - c) tau^2 + c tau^3, c = theta - 2 (gap_transit; c = 1 at the limit: s^(1/3))."""
    fraction = np.asarray(fraction, dtype=np.float64)
    tau = np.cbrt(fraction)   # >= the root, where the convex law makes Newton monotone
    for _ in range(_NEWTON_STEPS):
        slope = tau * (2.0 * (1.0 - cubic) + 3.0 * cubic * tau)
        excess = tau * tau * ((1.0 - cubic) + cubic * tau) - fraction
        tau = np.where(slope > 0.0, tau - excess / np.where(slope > 0.0, slope, 1.0), tau)
    return np.clip(tau, 0.0, 1.0)


def child_langmuir_perveance(charge, mass, permittivity) -> float:
    """P of the space-charge-limited current density J = P V^(3/2) / d^2 [A/m^2] of a planar gap from rest: (4 eps / 9)
    sqrt(2 |q| / m)."""
    return 4.0 / 9.0 * permittivity * math.sqrt(2.0 * abs(charge) / mass)
