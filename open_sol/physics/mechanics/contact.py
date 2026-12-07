"""Frictionless contact of the nonlinear solid (nonlinear_solid.py) with a rigid plane: the selected boundary edges of
the solid against the half-space behind a line through a point with an outward normal n (the plane's side the solid
lies on), the plane translated rigidly by a time-dependent motion. Gap g = (x - x_plane(t)) . n at the Gauss points of
the deformed edges (x = X + u, isoparametric P1 / P2 edges); contact pressure p = <-eps g> (penalty) or p = <lambda -
eps g> with Uzawa updates lambda <- p between Newton solves (augmented Lagrangian, the owner's loop); traction p n on
the solid. eps = penalty_factor x E_max / h (h the mean contact-edge length). Host numpy."""
# Residual R = f_int - f_ext - f_c, f_c = int p N n ds (x 2 pi r axisymmetric, reference ring weights: small sliding),
# tangent d(-f_c) / du = int eps N_a N_b n (x) n ds over the active points (p > 0). The edge blocks (k, 2 r, 2 r) are an
# extra group of the owner's FixedPatternCsr (fem.finite_strain extra_groups). Friction is not modelled.
import numpy as np

from ...fem.elasticity import COMPONENTS, RING, vector_dofs
from ...fem.fixed_pattern import scatter_add

CONTACT_METHODS = ('penalty', 'augmented_lagrangian')
CONTACT_TABLE_COLUMNS = ('feature', 'F_x', 'F_y', 'F_n', 'gap_min', 'pressure_max', 'contact_length')
_EDGE_POINTS = {1: 3, 2: 5}   # Gauss-Legendre points per contact edge by element order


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
        length = float(np.hypot(*normal))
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
        """Gauss points of the edges whose dofs all lie on the solid map `dofs` (reference positions from the full map's
        dof points: curved P2 edges stay curved); resets multipliers and state. ValueError when no edge is on the
        solid."""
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
        reference_nodes = full_dofs.dof_points()[global_ids]   # (k, r, 2)
        points, weights = np.polynomial.legendre.leggauss(_EDGE_POINTS[dofs.order])
        self.basis, slopes = _edge_basis(dofs.order, 0.5 * (points + 1.0))
        self.local = local
        self.reference = np.einsum('qr,krd->kqd', self.basis, reference_nodes)
        tangents = np.einsum('qr,krd->kqd', slopes, reference_nodes)
        self.lengths = 0.5 * weights[None, :] * np.hypot(tangents[..., 0], tangents[..., 1])   # ds per point (k, q)
        self.weights = self.lengths * (RING * self.reference[..., 0] if axisymmetric else 1.0)
        if np.any(self.weights < 0.0):
            raise ValueError(f"contact '{self.name}': an axisymmetric contact edge reaches r < 0")
        self.group_dofs = vector_dofs(local)
        chords = np.linalg.norm(reference_nodes[:, 1] - reference_nodes[:, 0], axis=1)
        self.penalty = self.penalty_factor * float(youngs_max) / float(np.mean(chords))
        self.multipliers = np.zeros(self.weights.shape)
        self.state = None

    def gap(self, displacement, t, motion_scale=1.0) -> np.ndarray:
        """(k, q) gap of the deformed points to the plane at time t, its motion x motion_scale (a stationary load
        ramp); negative: penetration."""
        nodal = np.asarray(displacement, dtype=np.float64).reshape(-1, COMPONENTS)[self.local]   # (k, r, 2)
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
        size = scalar.shape[1] * COMPONENTS
        return force, blocks.reshape(len(scalar), size, size), gap, pressure

    def multiplier_change(self, pressure) -> float:
        """max |p - lambda| / max(max p, tiny) of the converged pressures against the committed multipliers."""
        scale = max(float(pressure.max(initial=0.0)), 1e-300)
        return float(np.abs(pressure - self.multipliers).max(initial=0.0)) / scale

    def accept(self, gap, pressure, force) -> None:
        """Keep the converged state: gap, pressure (k, q) and this contact's force on the solid (n_vector,)."""
        total = np.asarray(force, dtype=np.float64).reshape(-1, COMPONENTS).sum(axis=0)
        self.state = (np.array(gap), np.array(pressure), total)

    def table_row(self) -> list:
        """[name, F_x, F_y, F_n, gap_min, pressure_max, contact_length] of the last converged state (the plane's force
        on the solid: N/m planar, N axisymmetric; contact_length the active (r, z) arc length)."""
        if self.state is None:
            raise RuntimeError(f"contact '{self.name}': no converged solve yet")
        gap, pressure, total = self.state
        return [self.name, float(total[0]), float(total[1]), float(total @ self.normal), float(gap.min()),
                float(pressure.max(initial=0.0)), float(self.lengths[pressure > 0.0].sum())]
