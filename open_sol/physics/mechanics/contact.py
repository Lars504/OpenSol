"""Frictionless contact of the nonlinear solid (nonlinear_solid.py) with a rigid plane: the selected boundary edges of
the solid against the half-space behind a line through a point with an outward normal n (the plane's side the solid
lies on), the plane translated rigidly by a time-dependent motion. Gap g = (x - x_plane(t)) . n at the nodes of the
deformed edges (x = X + u, isoparametric P1 / P2 edges); contact pressure p = <-eps g> (penalty) or p = <lambda -
eps g> with Uzawa updates lambda <- p between Newton solves (augmented Lagrangian, the owner's loop); traction p n on
the solid. eps = penalty_factor x E_max / h (h the mean length of the contact edges at the node). Host numpy."""
# Residual R = f_int - f_ext - f_c, f_c = m_a p_a n per edge node, m_a = int N_a ds the lumped weight (x 2 pi r
# axisymmetric, reference ring weights: small sliding); tangent d(-f_c) / du = eps m_a n (x) n at the active nodes.
# One point per node, not Gauss points: an edge has only r gap values, so 3 / 5 Gauss points over-constrain it. At the
# contact front the pressed neighbour pins the shared node, the front edge has 2 free gap values for 3 active points,
# and the extra pressure pattern only loads the pinned node: Uzawa stalled (Hertz case: 0.005 after 60 rounds, about
# the same at factor 10 and 100). eps per node from the local edge length: on a graded contact mesh the mean length
# made eps ~10x too soft where the contact is. A node of zero weight (P2 vertex on the axis) is inert. The edge blocks
# (k, 2 r, 2 r) are an extra group of the owner's FixedPatternCsr (fem.finite_strain extra_groups). No friction.
import numpy as np

from ...fem.elasticity import RING, vector_dofs
from ...fem.fixed_pattern import scatter_add

CONTACT_METHODS = ('penalty', 'augmented_lagrangian')
CONTACT_TABLE_COLUMNS = ('feature', 'F_x', 'F_y', 'F_n', 'gap_min', 'pressure_max', 'contact_length')
_WEIGHT_POINTS = 5   # Gauss-Legendre points integrating the lumped node weights int N_a (r) ds of an edge


def _edge_basis(order, points) -> tuple:
    """(values (q, r), d / dxi (q, r)) of the 1D Lagrange basis on xi in [0, 1], nodes (end 0, end 1[, midpoint])."""
    xi = np.asarray(points, dtype=np.float64)
    if order == 1:
        return np.stack([1.0 - xi, xi], axis=1), np.stack([-np.ones_like(xi), np.ones_like(xi)], axis=1)
    values = np.stack([(1.0 - xi) * (1.0 - 2.0 * xi), xi * (2.0 * xi - 1.0), 4.0 * xi * (1.0 - xi)], axis=1)
    slopes = np.stack([4.0 * xi - 3.0, 4.0 * xi - 1.0, 4.0 - 8.0 * xi], axis=1)
    return values, slopes


class RigidPlaneContact:
    """One rigid_contact feature: mesh edges, plane point / outward unit normal, motion(t) -> (dx, dy) [m] of the plane,
    penalty_factor, method (CONTACT_METHODS). bind() places the points on the solid map of an assembly; evaluate() gives
    the contact force and tangent blocks of a displacement; `multipliers` are the committed augmented-Lagrangian
    pressures at the points (Pa), `state` (gap, pressure, total force) of the last converged solve."""

    def __init__(self, name, edges, point, normal, motion, penalty_factor, method):
        if method not in CONTACT_METHODS:
            raise ValueError(f"contact '{name}': method must be one of {', '.join(CONTACT_METHODS)}, got {method!r}")
        normal = np.asarray(normal, dtype=np.float64)
        length = float(np.linalg.norm(normal))
        if not (np.all(np.isfinite(normal)) and length > 0.0):
            raise ValueError(f"contact '{name}': the plane normal must be a finite nonzero vector, got {tuple(normal)}")
        if not float(penalty_factor) > 0.0:
            raise ValueError(f"contact '{name}': penalty_factor must be > 0, got {penalty_factor!r}")
        self.name = name
        self.edges = np.unique(np.asarray(edges, dtype=np.int64))
        if not self.edges.size:
            raise ValueError(f"contact '{name}': its selection has no mesh edge")
        self.point = np.asarray(point, dtype=np.float64)
        self.normal = normal / length
        self.motion = motion
        self.penalty_factor = float(penalty_factor)
        self.method = method
        self.group_dofs = None     # (k, 2 r) vector dofs of the edges on the solid map
        self.multipliers = None
        self.state = None

    @property
    def augmented(self) -> bool:
        return self.method == 'augmented_lagrangian'

    def bind(self, dofs, full_dofs, n_global, axisymmetric, youngs_max) -> None:
        """Contact points at the nodes of the edges whose dofs all lie on the solid map `dofs`, lumped weights from the
        full map's (curved P2) edges; resets multipliers and state. ValueError when no edge is on the solid."""
        mesh = dofs.mesh
        local_of_global = np.full(n_global, -1, dtype=np.int64)
        local_of_global[dofs.global_ids] = np.arange(dofs.n_dofs)
        ends = mesh.edges[self.edges].astype(np.int64)
        columns = [ends[:, 0], ends[:, 1]] + ([mesh.n_points + self.edges] if dofs.order == 2 else [])
        global_ids = np.stack(columns, axis=1)
        local = local_of_global[global_ids]
        keep = np.all(local >= 0, axis=1)
        if not keep.any():
            raise ValueError(f"contact '{self.name}': none of its edges lies on the solid (youngs_modulus > 0)")
        local, global_ids = local[keep], global_ids[keep]
        reference_nodes = np.asarray(full_dofs.dof_points()[global_ids], dtype=np.float64)   # (k, r, 2)
        points, gauss_weights = np.polynomial.legendre.leggauss(_WEIGHT_POINTS)
        values, slopes = _edge_basis(dofs.order, 0.5 * (points + 1.0))
        tangents = np.einsum('qr,krd->kqd', slopes, reference_nodes)
        ds = 0.5 * gauss_weights[None, :] * np.hypot(tangents[..., 0], tangents[..., 1])   # (k, q)
        ring = RING * np.einsum('qr,kr->kq', values, reference_nodes[..., 0]) if axisymmetric else 1.0
        if axisymmetric and np.any(ring < 0.0):
            raise ValueError(f"contact '{self.name}': an axisymmetric contact edge reaches r < 0")
        self.lengths = ds @ values                  # lumped int N_a ds per node (k, r): contact_length
        weights = (ds * ring) @ values              # lumped force weight per node (k, r)
        tiny = 1e-9 * float(np.abs(weights).max())
        if np.any(weights < -tiny):
            raise ValueError(f"contact '{self.name}': a contact edge has a negative lumped node weight (a strongly "
                             'curved or distorted P2 edge); refine the mesh along the contact')
        contributing = weights > tiny               # False: P2 vertex on the axis (int N_a r ds = 0), inert
        self.weights = np.where(contributing, weights, 0.0)
        self.basis = np.eye(local.shape[1])         # points = nodes
        self.local = local
        self.reference = reference_nodes
        self.group_dofs = vector_dofs(local)
        chords = np.linalg.norm(reference_nodes[:, 1] - reference_nodes[:, 0], axis=1)
        chord_sum, edge_count = np.zeros(dofs.n_dofs), np.zeros(dofs.n_dofs)
        np.add.at(chord_sum, local, np.broadcast_to(chords[:, None], local.shape))
        np.add.at(edge_count, local, 1.0)
        node_length = chord_sum[local] / edge_count[local]   # mean length of the contact edges at the node (k, r)
        self.penalty = np.where(contributing, self.penalty_factor * float(youngs_max) / node_length, 0.0)
        self.multipliers = np.zeros(self.weights.shape)
        self.state = None

    def gap(self, displacement, t, motion_scale=1.0) -> np.ndarray:
        """(k, q) gap of the deformed points to the plane at time t, its motion x motion_scale (a stationary load
        ramp); negative: penetration."""
        nodal = np.asarray(displacement, dtype=np.float64).reshape(-1, self.normal.size)[self.local]   # (k, r, d)
        current = self.reference + np.einsum('qr,krd->kqd', self.basis, nodal)
        plane = self.point + motion_scale * np.asarray(self.motion(t), dtype=np.float64)
        return np.einsum('kqd,d->kq', current - plane, self.normal)

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        """(contact force on the solid (n_vector,), tangent blocks (k, 2 r, 2 r) of -force, gap (k, q), pressure (k, q))
        with the committed multipliers."""
        gap = self.gap(displacement, t, motion_scale)
        trial = (self.multipliers if self.augmented else 0.0) - self.penalty * gap
        pressure = np.maximum(trial, 0.0)
        local_force = np.einsum('kq,qa,d->kad', self.weights * pressure, self.basis, self.normal)
        force = np.zeros(n_vector)
        scatter_add(force, self.group_dofs, local_force.reshape(len(local_force), -1))
        active = (trial > 0.0) * self.weights * self.penalty
        scalar = np.einsum('kq,qa,qb->kab', active, self.basis, self.basis)
        blocks = np.einsum('kab,de->kadbe', scalar, np.outer(self.normal, self.normal))
        size = scalar.shape[1] * self.normal.size
        return force, blocks.reshape(len(scalar), size, size), gap, pressure

    def multiplier_change(self, pressure) -> float:
        """max |p - lambda| / max(max p, tiny) of the converged pressures against the committed multipliers."""
        scale = max(float(pressure.max(initial=0.0)), 1e-300)
        return float(np.abs(pressure - self.multipliers).max(initial=0.0)) / scale

    def accept(self, gap, pressure, force) -> None:
        """Keep the converged state: gap, pressure (k, q) and this contact's force on the solid (n_vector,)."""
        total = np.asarray(force, dtype=np.float64).reshape(-1, self.normal.size).sum(axis=0)
        self.state = (np.array(gap), np.array(pressure), total)

    def table_row(self) -> list:
        """[name, F_x, F_y, F_n, gap_min, pressure_max, contact_length] of the last converged state (the plane's force
        on the solid: N/m planar, N axisymmetric; contact_length the active (r, z) arc length)."""
        if self.state is None:
            raise RuntimeError(f"contact '{self.name}': no converged solve yet")
        gap, pressure, total = self.state
        return [self.name, float(total[0]), float(total[1]), float(total @ self.normal), float(gap.min()),
                float(pressure.max(initial=0.0)), float(self.lengths[pressure > 0.0].sum())]
