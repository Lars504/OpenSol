"""Springs of a large-rotation frame whose force follows a curve of their travel: one-sided stops and springs given by a
force-travel table, between two nodes or a node and the ground (frame.py add_link, frame_large_rotation.py)."""
# A link acts along a fixed direction n: travel d = n . (motion of one node relative to the other), force f(d) along n.
# So d is linear in the unknowns, the tangent is f'(d) g g^T with d = g . u, and the force derives from a potential. Two
# nodes that slide past each other across n by a distance a carry the couple f a, as plates in frictionless contact do.
# Curves are piecewise cubics with a continuous slope: a path of equilibria (arc_length.py) needs a tangent without
# jumps.
from dataclasses import dataclass

import numpy as np

STOP, TABLE = 'stop', 'table'
STOP_SMOOTHING = 0.02          # travel over which a stop's stiffness builds up, per gap, when none is given
GROUND_LINK, NODE_LINK = 'ground', 'nodes'


@dataclass(frozen=True, eq=False)
class ForceCurve:
    """Force [N] over travel [m]: from breaks[i] on (before breaks[0]: piece 0) the cubic coefficients[i + 1], powers
    0..3 of (travel - origins[i + 1])."""
    breaks: np.ndarray           # (k,)
    origins: np.ndarray          # (k + 1,)
    coefficients: np.ndarray     # (k + 1, 4)

    def slope_at_rest(self) -> float:
        piece = int(np.sum(0.0 >= self.breaks))
        x, c = -self.origins[piece], self.coefficients[piece]
        return float(c[1] + x * (2.0 * c[2] + 3.0 * x * c[3]))


def stop_curve(gap, stiffness, smoothing) -> ForceCurve:
    """0 up to the gap, k x^2 / (2 w) over the travel w = smoothing behind it, then k (x - w / 2)."""
    return ForceCurve(np.array([gap, gap + smoothing]), np.array([gap, gap, gap + smoothing]),
                      np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * stiffness / smoothing, 0.0],
                                [0.5 * stiffness * smoothing, stiffness, 0.0, 0.0]]))


def table_curve(rows) -> ForceCurve:
    """Shape-preserving cubics through the (travel, force) rows (no overshoot between them), straight beyond both ends
    with the slope there; ValueError unless the travel increases and the force at travel 0 is 0."""
    from scipy.interpolate import PchipInterpolator
    travel, force = np.array(rows, dtype=np.float64).T
    if len(travel) < 2 or not np.all(np.isfinite(force)) or not np.all(np.diff(travel) > 0.0):
        raise ValueError('needs two or more rows of finite numbers with increasing travel')
    if not travel[0] <= 0.0 <= travel[-1]:
        raise ValueError(f'must reach over travel 0, got {travel[0]:g} to {travel[-1]:g} m')
    spline = PchipInterpolator(travel, force)
    if abs(float(spline(0.0))) > 1e-9 * np.abs(force).max():
        raise ValueError(f'the force at travel 0 must be 0 (the frame is drawn unloaded), got {float(spline(0.0)):g} N')
    inside = spline.c[::-1].T
    slopes = spline.derivative()(travel[[0, -1]])
    return ForceCurve(travel, np.concatenate([travel[:1], travel[:-1], travel[-1:]]),
                      np.concatenate([[[force[0], slopes[0], 0.0, 0.0]], inside, [[force[-1], slopes[1], 0.0, 0.0]]]))


@dataclass(eq=False)
class FrameLink:
    """One link feature: points [(label, (3,)) or a pair of them], direction (3,) unit vector per link (along which the
    first node moves relative to the second, or to the ground, as the travel grows), the curve; nodes (k, 2) resolved
    at assembly (ground: the node twice)."""
    name: str
    kind: str                    # STOP | TABLE
    between: str                 # GROUND_LINK | NODE_LINK
    points: tuple
    direction: np.ndarray
    curve: ForceCurve
    nodes: np.ndarray = None

    @property
    def n_links(self) -> int:
        return len(self.nodes)


class LinkSet:
    """The links of an assembled frame: dofs (k, 2 dim) and gradient g (k, 2 dim) with travel = g . u[dofs]."""

    def __init__(self, links, per_node, dimensions):
        self.dofs = np.zeros((0, 2 * dimensions), dtype=np.int64)
        self.gradient = np.zeros((0, 2 * dimensions))
        self.slices, curves = {}, []
        dofs, gradients, first = [], [], 0
        for link in links:
            dofs.append((link.nodes[:, :, None] * per_node + np.arange(dimensions)).reshape(link.n_links, -1))
            second = 0.0 if link.between == GROUND_LINK else -1.0
            along = link.direction[:dimensions]
            gradients.append(np.tile(np.concatenate([along, second * along]), (link.n_links, 1)))
            curves += [link.curve] * link.n_links
            self.slices[link.name] = slice(first, first + link.n_links)
            first += link.n_links
        if not curves:
            return
        self.dofs, self.gradient = np.concatenate(dofs), np.concatenate(gradients)
        width = max(len(curve.breaks) for curve in curves)
        self.breaks = np.full((len(curves), width), np.inf)
        self.origins, self.coefficients = np.zeros((len(curves), width + 1)), np.zeros((len(curves), width + 1, 4))
        for row, curve in enumerate(curves):
            count = len(curve.breaks)
            self.breaks[row, :count] = curve.breaks
            self.origins[row, :count + 1], self.coefficients[row, :count + 1] = curve.origins, curve.coefficients

    def __len__(self):
        return len(self.dofs)

    def travel(self, u) -> np.ndarray:
        return np.sum(self.gradient * u[self.dofs], axis=1)

    def _pieces(self, travel) -> tuple:
        rows = np.arange(len(travel))
        piece = np.sum(travel[:, None] >= self.breaks, axis=1)
        return travel - self.origins[rows, piece], self.coefficients[rows, piece]

    def force(self, travel) -> np.ndarray:
        x, c = self._pieces(travel)
        return c[:, 0] + x * (c[:, 1] + x * (c[:, 2] + x * c[:, 3]))

    def slope(self, travel) -> np.ndarray:
        x, c = self._pieces(travel)
        return c[:, 1] + x * (2.0 * c[:, 2] + 3.0 * x * c[:, 3])

    def nodal_forces(self, u) -> np.ndarray:
        """(k, 2 dim) internal forces at dofs."""
        return self.force(self.travel(u))[:, None] * self.gradient

    def blocks(self, u) -> np.ndarray:
        """(k, 2 dim, 2 dim) derivative of nodal_forces."""
        return self.slope(self.travel(u))[:, None, None] * self.gradient[:, :, None] * self.gradient[:, None, :]
