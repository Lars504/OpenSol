"""Contact of the nonlinear solid (nonlinear_solid.py) with a rigid obstacle: the selected boundary edges of the solid
against a rigid plane (the half-space behind a line through a point with an outward normal n, the plane's side the solid
lies on), a rigid disc (the solid outside a circle) or a rigid bore (the solid inside a circle), translated rigidly by a
time-dependent motion, with optional Coulomb friction. Gap g at the nodes of the deformed edges (x = X + u, isoparametric
P1 / P2 edges); contact pressure p = <-eps g> (penalty) or p = <lambda - eps g> with Uzawa updates lambda <- p between
Newton solves (augmented Lagrangian, the owner's loop); traction p grad g + q grad s on the solid, q the friction
traction along the obstacle coordinate s. eps = penalty_factor x E_max / h (h the mean length of the contact edges at
the node), eps_T = tangential_factor x eps. Also the contact protocol both contact classes (this one and
contact_pair.MortarContactPair) follow, and ContactSearchStale. Planes are dimension-free: contact3d.RigidPlaneContact3D
(nonlinear_solid_3d; planes and the round shapes of round_obstacles3d) reuses evaluate for planes without friction (else
forms of its own: no s in 3D), round_update and accept on faces, contact_pair3d.MortarContactPair3D the rounds. Host numpy."""
# Residual R = f_int - f_ext - f_c, f_c = m_a (p grad g + q grad s) per edge node, m_a = int N_a ds the lumped weight
# (x 2 pi r axisymmetric, reference ring weights: small sliding); tangent d(-f_c) / du = m_a [act eps grad g grad g^T -
# p H_g + stick eps_T grad s grad s^T - q H_s] (symmetric: the 'linear' role factorises symmetric tangents only).
# Obstacle kernels give (g, grad g, H_g, s, grad s, H_s) per point: plane g = (x - x_p) . n, s = (x - x_p) . tau with
# tau = (n_y, -n_x), Hessians 0; disc / bore (sigma +1 / -1, d = x - c, rho = |d|, n = d / rho, tau = (-n_y, n_x)):
# g = sigma (rho - R), H_g = sigma tau tau^T / rho, s = R atan2(d_y, d_x), grad s = R tau / rho, H_s = -R (n tau^T +
# tau n^T) / rho^2, slips s - s_n wrapped to +-pi R. Coulomb friction (Laursen-Simo, symmetrised): the bound b = mu pbar
# is frozen inside each Newton solve (pbar: lambda of the round augmented, the pressure of the previous round penalty;
# the owner runs rounds until they settle), return map per point q_trial = lambda_T - eps_T (s - s_n): stick |q_trial|
# <= b (b > 0): q = q_trial, dq / ds = -eps_T; slip: q = b sign(q_trial), dq / ds = 0. Rounds: lambda_N <- p, lambda_T
# <- q (augmented), pbar <- p; accept: s_n <- s, lambda_T <- q (penalty: the committed traction is the next increment's
# elastic predictor). One point per node, not Gauss points: an edge has only r gap values, so 3 / 5 Gauss points
# over-constrain it. At the contact front the pressed neighbour pins the shared node, the front edge has 2 free gap
# values for 3 active points, and the extra pressure pattern only loads the pinned node: Uzawa stalled (Hertz case:
# 0.005 after 60 rounds, about the same at factor 10 and 100). eps per node from the local edge length: on a graded
# contact mesh the mean length made eps ~10x too soft where the contact is. A node of zero weight (P2 vertex on the
# axis) is inert. The edge blocks (k, 2 r, 2 r) are an extra group of the owner's FixedPatternCsr (fem.finite_strain
# extra_groups).
# Contact protocol (nonlinear_solid calls only these): bind(dofs, full_dofs, n_global, axisymmetric, youngs_max);
# groups (extra pattern groups, vector dofs (k, w) each); evaluate(u, t, n_vector, motion_scale) -> (force on the solid
# (n_vector,), tangent, record), tangent() -> [(members, blocks (n, w, w)) per group] of d(-force) / du, members the n
# group rows the blocks belong to (None: all k), called only where the owner factorises (line-search points and
# converged states need no blocks) and before the next change of multipliers, bounds or candidates; needs_rounds;
# round_update(record) -> relative change; save() / restore(state) (multipliers and bounds of a failed increment); accept(record); table_row();
# refresh_candidates(u) -> True when `groups` changed (the owner rebuilds its pattern). History (s_n, committed
# traction) changes only in accept, multipliers only in round_update / restore.
import math

import numpy as np

from ...fem.elasticity import RING, vector_dofs
from ...fem.fixed_pattern import scatter_add
from ...fem.interface_layers import solid_side_dofs

CONTACT_METHODS = ('penalty', 'augmented_lagrangian')
CONTACT_TOLERANCE = 1e-3   # default of contact_tolerance: the settings of both nonlinear solids and their constructors
CONTACT_SHAPES = ('plane', 'disc', 'bore')   # disc: the solid outside the circle; bore: the solid inside it
CONTACT_TABLE_COLUMNS = ('feature', 'F_x', 'F_y', 'F_n', 'gap_min', 'pressure_max', 'contact_length', 'F_t',
                         'stick_length')
_WEIGHT_POINTS = 5   # Gauss-Legendre points integrating the lumped node weights int N_a (r) ds of an edge
_CIRCLE_SIGN = {'disc': 1.0, 'bore': -1.0}


class ContactSearchStale(Exception):
    """A contact node moved more than half the search margin since the last candidate search, or slid too far round a
    rigid sphere (the owner cuts the increment, whose start searches again)."""


class ContactCrowded(ValueError):
    """A contact node has more candidates at the searched state than its row holds; the pair's candidates are then of no
    state, so it has to be searched again. At a converged state the settings of the pair are wrong; at a predicted one
    the prediction may be (nonlinear_solid._refresh_contacts)."""


def edge_basis(order, points) -> tuple:
    """(values (q, r), d / dxi (q, r), d2 / dxi2 (q, r)) of the 1D Lagrange basis on xi (any shape (q,)) in [0, 1],
    nodes (end 0, end 1[, midpoint])."""
    xi = np.asarray(points, dtype=np.float64)
    if order == 1:
        zero = np.zeros_like(xi)
        return (np.stack([1.0 - xi, xi], axis=-1), np.stack([-np.ones_like(xi), np.ones_like(xi)], axis=-1),
                np.stack([zero, zero], axis=-1))
    values = np.stack([(1.0 - xi) * (1.0 - 2.0 * xi), xi * (2.0 * xi - 1.0), 4.0 * xi * (1.0 - xi)], axis=-1)
    slopes = np.stack([4.0 * xi - 3.0, 4.0 * xi - 1.0, 4.0 - 8.0 * xi], axis=-1)
    curvatures = np.broadcast_to(np.array([4.0, 4.0, -8.0]), values.shape).copy()
    return values, slopes, curvatures


def edge_weights(order, reference_nodes, axisymmetric, what) -> tuple:
    """(lumped lengths int N_a ds (k, r), lumped force weights int N_a ds (x 2 pi r) (k, r)) of edges with reference
    nodes (k, r, 2); ValueError for an axisymmetric edge reaching r < 0 or a negative lumped weight."""
    points, gauss_weights = np.polynomial.legendre.leggauss(_WEIGHT_POINTS)
    values, slopes, _ = edge_basis(order, 0.5 * (points + 1.0))
    tangents = np.einsum('qr,krd->kqd', slopes, reference_nodes)
    ds = 0.5 * gauss_weights[None, :] * np.hypot(tangents[..., 0], tangents[..., 1])   # (k, q)
    ring = RING * np.einsum('qr,kr->kq', values, reference_nodes[..., 0]) if axisymmetric else 1.0
    if axisymmetric and np.any(ring < 0.0):
        raise ValueError(f'{what}: an axisymmetric contact edge reaches r < 0')
    lengths = ds @ values
    weights = (ds * ring) @ values
    tiny = 1e-9 * float(np.abs(weights).max(initial=0.0))
    if np.any(weights < -tiny):
        raise ValueError(f'{what}: a contact edge has a negative lumped node weight (a strongly curved or distorted P2 '
                         'edge); refine the mesh along the contact')
    return lengths, weights


def mean_edge_length(local, chords, n_dofs) -> np.ndarray:
    """(k, r) mean chord length of the edges (local scalar dofs (k, r), chords (k,)) meeting at each node."""
    chord_sum = np.bincount(local.ravel(), weights=np.broadcast_to(chords[:, None], local.shape).ravel(),
                            minlength=n_dofs)
    edge_count = np.bincount(local.ravel(), minlength=n_dofs).astype(np.float64)
    return chord_sum[local] / edge_count[local]


def plane_kernel(current, point, normal) -> tuple:
    """(g, grad g, H_g (None: 0), s, grad s, H_s (None)) of a plane through `point` with unit normal at points (..., d);
    in 3D (d = 3, contact3d without friction) the plane has no single tangent: s = grad s = None."""
    relative = current - point
    shape = current.shape
    if normal.size != 2:
        return relative @ normal, np.broadcast_to(normal, shape), None, None, None, None
    tangent = np.array([normal[1], -normal[0]])
    return (relative @ normal, np.broadcast_to(normal, shape), None, relative @ tangent,
            np.broadcast_to(tangent, shape), None)


def circle_kernel(current, centre, radius, sign) -> tuple:
    """Obstacle kernel of a circle (sign +1 disc: the solid outside, -1 bore: the solid inside) at points (..., 2)."""
    relative = current - centre
    rho = np.maximum(np.hypot(relative[..., 0], relative[..., 1]), 1e-12 * radius)   # a point at the centre: no NaN
    normal = relative / rho[..., None]
    tangent = np.stack([-normal[..., 1], normal[..., 0]], axis=-1)
    tangent_outer = tangent[..., :, None] * tangent[..., None, :]
    mixed = normal[..., :, None] * tangent[..., None, :]
    hessian_s = -radius * (mixed + np.swapaxes(mixed, -1, -2)) / (rho * rho)[..., None, None]
    return (sign * (rho - radius), sign * normal, sign * tangent_outer / rho[..., None, None],
            radius * np.arctan2(relative[..., 1], relative[..., 0]), radius * tangent / rho[..., None], hessian_s)


def coulomb_return(slip, multipliers, penalty, bound) -> tuple:
    """(q, stick) of the frozen-bound return map q_trial = multipliers - penalty slip: stick where |q_trial| <= bound
    and bound > 0 (q = q_trial), else q = bound sign(q_trial)."""
    trial = multipliers - penalty * slip
    stick = (np.abs(trial) <= bound) & (bound > 0.0)
    return np.where(stick, trial, bound * np.sign(trial)), stick


class RigidPlaneContact:
    """One rigid_contact feature: mesh edges, plane point (circle: centre) and outward unit normal (towards the solid;
    unused by circles), motion(t) -> (dx, dy) [m] of the obstacle, penalty_factor, method (CONTACT_METHODS), friction
    coefficient mu >= 0, tangential_factor (eps_T / eps), shape (CONTACT_SHAPES), radius [m] of a circle. bind() places
    the points on the solid map of an assembly; the contact protocol (module header) does the rest. `multipliers` are
    the augmented-Lagrangian pressures at the points (Pa), `state` the record of the last converged solve."""

    shapes = CONTACT_SHAPES   # the 3D subclass: round_obstacles3d.CONTACT_SHAPES_3D

    def __init__(self, name, edges, point, normal, motion, penalty_factor, method, friction=0.0, tangential_factor=1.0,
                 shape='plane', radius=None):
        if method not in CONTACT_METHODS:
            raise ValueError(f"contact '{name}': method must be one of {', '.join(CONTACT_METHODS)}, got {method!r}")
        if shape not in self.shapes:
            raise ValueError(f"contact '{name}': shape must be one of {', '.join(self.shapes)}, got {shape!r}")
        normal = np.asarray(normal, dtype=np.float64)
        length = float(np.linalg.norm(normal))
        if shape == 'plane' and not (np.all(np.isfinite(normal)) and length > 0.0):
            raise ValueError(f"contact '{name}': the plane normal must be a finite nonzero vector, got {tuple(normal)}")
        if shape != 'plane' and not (radius is not None and math.isfinite(float(radius)) and float(radius) > 0.0):
            raise ValueError(f"contact '{name}': a {shape} needs a finite radius > 0, got {radius!r}")
        if not float(penalty_factor) > 0.0:
            raise ValueError(f"contact '{name}': penalty_factor must be > 0, got {penalty_factor!r}")
        if not (math.isfinite(float(friction)) and float(friction) >= 0.0):
            raise ValueError(f"contact '{name}': the friction coefficient must be >= 0, got {friction!r}")
        if not float(tangential_factor) > 0.0:
            raise ValueError(f"contact '{name}': tangential_factor must be > 0, got {tangential_factor!r}")
        self.name = name
        self.edges = np.unique(np.asarray(edges, dtype=np.int64))
        if not self.edges.size:
            raise ValueError(f"contact '{name}': its selection has no mesh edge")
        self.point = np.asarray(point, dtype=np.float64)
        self.normal = normal / length if length > 0.0 else normal
        self.motion = motion
        self.penalty_factor = float(penalty_factor)
        self.method = method
        self.friction = float(friction)
        self.tangential_factor = float(tangential_factor)
        self.shape = shape
        self.radius = None if radius is None else float(radius)
        self.group_dofs = None     # (k, 2 r) vector dofs of the edges on the solid map
        self.multipliers = None
        self.state = None

    @property
    def augmented(self) -> bool:
        return self.method == 'augmented_lagrangian'

    @property
    def needs_rounds(self) -> bool:
        """Augmented-Lagrangian updates or a frozen friction bound to settle: the owner runs rounds of Newton solves."""
        return self.augmented or self.friction > 0.0

    @property
    def curved(self) -> bool:
        """A round obstacle: its geometric stiffness makes the tangent indefinite (LDL^T, not Cholesky)."""
        return self.shape != 'plane'

    @property
    def groups(self) -> list:
        return [self.group_dofs]

    def bind(self, dofs, full_dofs, n_global, axisymmetric, youngs_max) -> None:
        """Contact points at the nodes of the edges whose dofs all lie on the solid map `dofs`, lumped weights from the
        full map's (curved P2) edges; resets multipliers, friction history and state. ValueError when no edge is on the
        solid."""
        mesh = dofs.mesh
        local_of_global = np.full(n_global, -1, dtype=np.int64)
        local_of_global[dofs.global_ids] = np.arange(dofs.n_dofs)
        ends = mesh.edges[self.edges].astype(np.int64)
        columns = [ends[:, 0], ends[:, 1]] + ([mesh.n_points + self.edges] if dofs.order == 2 else [])
        global_ids = np.stack(columns, axis=1)
        local = solid_side_dofs(dofs, self.edges, global_ids, local_of_global[global_ids])
        keep = np.all(local >= 0, axis=1)
        if not keep.any():
            raise ValueError(f"contact '{self.name}': none of its edges lies on the solid (youngs_modulus > 0)")
        local, global_ids = local[keep], global_ids[keep]
        reference_nodes = np.asarray(full_dofs.dof_points()[global_ids], dtype=np.float64)   # (k, r, 2)
        self.lengths, weights = edge_weights(dofs.order, reference_nodes, axisymmetric, f"contact '{self.name}'")
        tiny = 1e-9 * float(np.abs(weights).max())
        contributing = weights > tiny               # False: P2 vertex on the axis (int N_a r ds = 0), inert
        self.weights = np.where(contributing, weights, 0.0)
        self.local = local
        self.reference = reference_nodes
        self.group_dofs = vector_dofs(local)
        chords = np.linalg.norm(reference_nodes[:, 1] - reference_nodes[:, 0], axis=1)
        node_length = mean_edge_length(local, chords, dofs.n_dofs)
        self.penalty = np.where(contributing, self.penalty_factor * float(youngs_max) / node_length, 0.0)
        self.tangential_penalty = self.tangential_factor * self.penalty
        self.multipliers = np.zeros(self.weights.shape)        # lambda_N
        self.tangential = np.zeros(self.weights.shape)         # lambda_T (penalty: the committed traction)
        self.bound_pressure = np.zeros(self.weights.shape)     # pbar of the friction bound mu pbar
        self.committed_s = self._kernel(reference_nodes, 0.0, 0.0)[3]   # s_n: the reference against the obstacle at rest
        self.state = None

    def _kernel(self, current, t, motion_scale) -> tuple:
        """Obstacle kernel at points (k, r, 2) with the obstacle moved by motion(t) x motion_scale."""
        origin = self.point + (motion_scale * np.asarray(self.motion(t), dtype=np.float64) if motion_scale else 0.0)
        if self.shape == 'plane':
            return plane_kernel(current, origin, self.normal)
        return circle_kernel(current, origin, self.radius, _CIRCLE_SIGN[self.shape])

    def _current(self, displacement) -> np.ndarray:
        dimension = self.reference.shape[-1]   # 2; 3 for contact3d.RigidPlaneContact3D
        nodal = np.asarray(displacement, dtype=np.float64).reshape(-1, dimension)[self.local]   # (k, r, d)
        return self.reference + nodal

    def gap(self, displacement, t, motion_scale=1.0) -> np.ndarray:
        """(k, r) gap of the deformed nodes to the obstacle at time t, its motion x motion_scale (a stationary load
        ramp); negative: penetration."""
        return self._kernel(self._current(displacement), t, motion_scale)[0]

    def _slip(self, s) -> np.ndarray:
        slip = s - self.committed_s
        if self.shape != 'plane':   # the angle coordinate jumps by 2 pi R across the branch cut
            period = 2.0 * math.pi * self.radius
            slip = np.mod(slip + 0.5 * period, period) - 0.5 * period
        return slip

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        """(contact force on the solid (n_vector,), tangent() -> [(None, blocks (k, 2 r, 2 r) of -force)], record) with
        the current multipliers and friction bounds (contact protocol)."""
        gap, grad_g, hessian_g, s, grad_s, hessian_s = self._kernel(self._current(displacement), t, motion_scale)
        trial = (self.multipliers if self.augmented else 0.0) - self.penalty * gap
        pressure = np.maximum(trial, 0.0)
        active = trial > 0.0
        if self.friction > 0.0:
            traction, stick = coulomb_return(self._slip(s), self.tangential, self.tangential_penalty,
                                             self.friction * self.bound_pressure)
        else:
            traction, stick = np.zeros_like(pressure), np.zeros(pressure.shape, dtype=bool)
        weights = self.weights
        surface = pressure[..., None] * grad_g
        if self.friction > 0.0:
            surface = surface + traction[..., None] * grad_s
        local_force = weights[..., None] * surface   # (k, r, d)
        force = np.zeros(n_vector)
        scatter_add(force, self.group_dofs, local_force.reshape(len(local_force), -1))
        dimension = grad_g.shape[-1]

        def tangent():
            normal_scale = weights * np.where(active, self.penalty, 0.0)
            node = normal_scale[..., None, None] * grad_g[..., :, None] * grad_g[..., None, :]
            if hessian_g is not None:
                node = node - (weights * pressure)[..., None, None] * hessian_g
            if self.friction > 0.0:
                tangential_scale = weights * np.where(stick, self.tangential_penalty, 0.0)
                node = node + tangential_scale[..., None, None] * grad_s[..., :, None] * grad_s[..., None, :]
                if hessian_s is not None:
                    node = node - (weights * traction)[..., None, None] * hessian_s
            k, r = gap.shape
            return [(None, np.einsum('kade,ab->kadbe', node, np.eye(r)).reshape(k, r * dimension, r * dimension))]

        record = {'gap': gap, 'pressure': pressure, 'traction': traction, 'stick': stick, 's': s,
                  'total': local_force.reshape(-1, dimension).sum(axis=0)}
        return force, tangent, record

    def round_update(self, record) -> float:
        """One round of the owner's loop: lambda_N <- p, lambda_T <- q (augmented), pbar <- p; returns max(|p -
        lambda_N|, |q - lambda_T|) (penalty: |p - pbar|) / max(max p, tiny)."""
        pressure, traction = record['pressure'], record['traction']
        scale = max(float(pressure.max(initial=0.0)), 1e-300)
        if self.augmented:
            change = max(float(np.abs(pressure - self.multipliers).max(initial=0.0)),
                         float(np.abs(traction - self.tangential).max(initial=0.0)))
            self.multipliers = pressure.copy()
            if self.friction > 0.0:
                self.tangential = traction.copy()
        else:
            change = float(np.abs(pressure - self.bound_pressure).max(initial=0.0))
        self.bound_pressure = pressure.copy()
        return change / scale

    def multiplier_change(self, pressure) -> float:
        """max |p - lambda| / max(max p, tiny) of pressures against the current multipliers."""
        scale = max(float(pressure.max(initial=0.0)), 1e-300)
        return float(np.abs(pressure - self.multipliers).max(initial=0.0)) / scale

    def save(self) -> tuple:
        return (self.multipliers.copy(), self.tangential.copy(), self.bound_pressure.copy())

    def restore(self, state) -> None:
        self.multipliers, self.tangential, self.bound_pressure = (value.copy() for value in state)

    def refresh_candidates(self, displacement) -> bool:
        """Rigid obstacles keep their points: never changed."""
        return False

    def accept(self, record) -> None:
        """Keep a converged state: s_n <- s, lambda_T <- q (the committed traction), pbar <- p (penalty)."""
        if self.friction > 0.0:
            self.committed_s = np.array(record['s'])
            self.tangential = np.array(record['traction'])
        if not self.augmented:
            self.bound_pressure = np.array(record['pressure'])
        self.state = {name: None if value is None else np.array(value) for name, value in record.items()}

    def table_row(self) -> list:
        """CONTACT_TABLE_COLUMNS of the last converged state: the obstacle's force on the solid F_x, F_y and its normal
        / tangential sums F_n = sum m p, F_t = sum m q (along +s: plane tau = (n_y, -n_x), circle counter-clockwise),
        N/m planar, N axisymmetric; contact_length / stick_length the active / sticking (r, z) arc length."""
        if self.state is None:
            raise RuntimeError(f"contact '{self.name}': no converged solve yet")
        state = self.state
        pressure, total = state['pressure'], state['total']
        touching = pressure > 0.0
        return [self.name, float(total[0]), float(total[1]), float(np.sum(self.weights * pressure)),
                float(state['gap'].min()), float(pressure.max(initial=0.0)), float(self.lengths[touching].sum()),
                float(np.sum(self.weights * state['traction'])), float(self.lengths[touching & state['stick']].sum())]
