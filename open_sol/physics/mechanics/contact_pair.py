"""Deformable-to-deformable contact of the nonlinear solid (nonlinear_solid.py): MortarContactPair, single-pass
segment-to-segment mortar contact of slave boundary edges against master boundary edges of the same solid map
(frictionless or Coulomb friction), on the contact protocol of contact.py. Multipliers at the slave nodes; weighted gap
G_A = int N_A g dS over the slave edges (reference measure, ring-weighted axisymmetric), g = (x_s - xbar) . n_m by
closest-point projection onto the master edge; pressure p_A = <lambda_A - eps_A G_A / m_A> (penalty: lambda 0), m_A the
reference lumped weight int N_A dS over the slave edges with a candidate pair (refreshed with them). Host numpy,
vectorised over (pair, Gauss point)."""
# Segments: per candidate (slave edge, master edge) pair the slave parameter range where the master end-node normals
# (averaged over the master edges at each master vertex, so neighbouring segments neither gap nor overlap; at a corner,
# where an edge's own end normal is more than _CORNER_ANGLE off that average, the edge keeps its own: a side face's
# normal would tilt the contact face's segment end off the corner) cut the slave chord, clipped to [0, 1]; 4 Gauss
# points each; the ends are frozen in the linearisation (`frozen_segments` keeps them fixed for a finite-difference
# check); Gauss points with a projection off the master's reach or a penetration deeper than the margin (a projection
# through the body) drop out, open gaps never. A P2 corner basis is negative on the far half of its edge, so an edge
# only partly covered by segments (its far part dropped, or no candidate master there: the edge of the searched zone)
# can give G_A < 0 with every gap open (a node 0.1 mm away 'active', its multiplier growing every round): a P2 node is
# active only where its segments cover m_A (within _COVER_TOLERANCE), so a P2 slave reaching past the master's end has
# no pressure on its overhanging nodes (make the smaller surface the slave). Force f_c = sum_A p_A dG_A; tangent K_c =
# sum_A act (eps_A / m_A) v_A v_A^T - sum_gp w p_h Hg, v_A = dG_A = sum_gp w N_A dg, p_h = sum_A N_A p_A. Gauss-point
# kinematics on local dofs L = 2 (r_s + r_m) (slave nodes, then master nodes, interleaved components): a = [N_s,
# -N_m(xibar)], T1 = [0, N_m'], T2 = [0, N_m''],
# tau = xbar', kap = xbar'', D = tau.tau - g n.kap: dxi = (tau^T a + g n^T T1) / D, dg = n^T a, dtau = T1 + kap (x) dxi,
# dd = a - tau (x) dxi; Hg = g / tau.tau (n^T dtau)^T (n^T dtau) - sym2[(n^T T1)^T dxi] - (n.kap) dxi^T dxi; Hxi =
# {sym2[dd^T dtau] - sym2[(tau^T T1)^T dxi] - (kap.tau) dxi^T dxi + g sym2[(n^T T2)^T dxi]} / D (sym2[A] = A + A^T).
# Friction: s is the master's reference arc-length chain coordinate S(xibar) (chains of oriented master edges, a closed
# outline wraps); weighted slip dT_A = sum_gp w N_A [S(u) - S(u_n)], u_n the committed displacement, the same Gauss
# points projected onto the same master edge in the committed configuration (no converged projection: slip 0); ds =
# J_ref dxi, Hs = J_ref Hxi + J_ref' dxi^T dxi; the return map and rounds as contact.py with dT_A / m_A for s - s_n.
# Pattern: two extra groups, the pair blocks (n_pairs, L) and one row per slave node: the distinct dofs of its candidate
# pairs (its slave edges share most master edges, neighbouring masters a node: far fewer than pairs x L), padded to the
# widest row W by its own x dof with zero values (duplicates sum correctly). Candidates come from
# contact_search at bind and at refresh_candidates (the start of every increment, margin search_distance or twice the
# longest edge); evaluate raises contact.ContactSearchStale when a contact node moved more than margin / 2 since, so the
# owner cuts the increment and searches again (never a pattern rebuild mid-Newton).
import math
from types import SimpleNamespace

import numpy as np

from ...fem.elasticity import COMPONENTS, RING, vector_dofs
from ...fem.fixed_pattern import scatter_add
from ...fem.interface_layers import solid_side_dofs
from .contact import CONTACT_METHODS, ContactCrowded, ContactSearchStale, coulomb_return, edge_basis, edge_weights
from .contact_search import candidate_pairs, chord_normals, edge_boxes, oriented_edges

MAX_MASTERS_PER_NODE = 45        # candidate master edges of one slave node (row width W ~ 192 dofs P2, 98 P1)
_GAUSS_POINTS = 4                # per mortar segment
_ARC_POINTS = 5                  # Gauss points of the reference arc length int_0^xi |X'| of a P2 master edge
_PROJECTION_STEPS = 5            # Newton steps of the P2 closest-point projection (P1: exact in one)
_PROJECTION_TOLERANCE = 1e-9     # |phi| / |tau|^2 of a converged projection (parameter units)
_PARAMETER_REACH = 0.5           # projections beyond [-0.5, 1.5] of a master edge belong to no segment
_SEARCH_EDGES = 2.0              # default margin: this many longest reference edge lengths
_COVER_TOLERANCE = 1e-6         # P2: a node counts only where its segments cover all but this fraction of m_A
_CORNER_ANGLE = math.radians(30.0)   # own end normal this far off the vertex average: a corner (edges meet at > 60 deg)


def _outer(left, right) -> np.ndarray:
    return left[..., :, None] * right[..., None, :]


def _sym2(matrix) -> np.ndarray:
    return matrix + np.swapaxes(matrix, -1, -2)


class MortarContactPair:
    """One contact_pair feature: slave mesh edges (the selection), master mesh edges, penalty_factor, method
    (contact.CONTACT_METHODS), friction coefficient mu >= 0, tangential_factor (eps_T / eps), search_distance [m]
    (None: twice the longest contact edge). bind() places it on the solid map; the contact protocol (contact.py header)
    does the rest. `state` is the record of the last converged solve."""

    curved = True   # geometric stiffness of the projection: the tangent is indefinite (LDL^T)
    single_surface = False   # self_contact.SelfContact: slave and master are the same edges

    def __init__(self, name, slave_edges, master_edges, penalty_factor, method, friction=0.0, tangential_factor=1.0,
                 search_distance=None):
        if method not in CONTACT_METHODS:
            raise ValueError(f"contact pair '{name}': method must be one of {', '.join(CONTACT_METHODS)}, got "
                             f'{method!r}')
        if not float(penalty_factor) > 0.0:
            raise ValueError(f"contact pair '{name}': penalty_factor must be > 0, got {penalty_factor!r}")
        if not (math.isfinite(float(friction)) and float(friction) >= 0.0):
            raise ValueError(f"contact pair '{name}': the friction coefficient must be >= 0, got {friction!r}")
        if not float(tangential_factor) > 0.0:
            raise ValueError(f"contact pair '{name}': tangential_factor must be > 0, got {tangential_factor!r}")
        if search_distance is not None and not (math.isfinite(float(search_distance)) and float(search_distance) > 0):
            raise ValueError(f"contact pair '{name}': search_distance must be > 0, got {search_distance!r}")
        self.name = name
        self.slave_edges = np.unique(np.asarray(slave_edges, dtype=np.int64))
        self.master_edges = np.unique(np.asarray(master_edges, dtype=np.int64))
        if not self.slave_edges.size:
            raise ValueError(f"contact pair '{name}': its selection has no mesh edge")
        if not self.master_edges.size:
            raise ValueError(f"contact pair '{name}': its master has no mesh edge")
        if not self.single_surface and np.intersect1d(self.slave_edges, self.master_edges).size:
            raise ValueError(f"contact pair '{name}': slave and master share edges (one surface against itself: "
                             'self_contact)')
        self.penalty_factor = float(penalty_factor)
        self.method = method
        self.friction = float(friction)
        self.tangential_factor = float(tangential_factor)
        self.search_distance = None if search_distance is None else float(search_distance)
        self.frozen_segments = None   # (lo, hi, valid) per pair: evaluate keeps these segment ends (checks)
        self.last_segments = None
        self.state = None

    @property
    def augmented(self) -> bool:
        return self.method == 'augmented_lagrangian'

    @property
    def needs_rounds(self) -> bool:
        return self.augmented or self.friction > 0.0

    @property
    def groups(self) -> list:
        return [self.pair_dofs, self.row_dofs]

    # ---- binding ----
    def bind(self, dofs, full_dofs, n_global, axisymmetric, youngs_max) -> None:
        """Oriented slave / master edges on the solid map, lumped slave weights, penalties, master chains and the
        candidates of the reference configuration; resets multipliers, friction history and state. ValueError for
        edges inside the solid, shared slave / master nodes (welded bodies), no edge on the solid or more than
        MAX_MASTERS_PER_NODE candidate master edges at a slave node."""
        what = f"contact pair '{self.name}'"
        mesh = dofs.mesh
        solid = np.zeros(mesh.n_elements, dtype=bool)
        solid[dofs.elements] = True
        slave_edges, slave_ends = oriented_edges(mesh, self.slave_edges, solid, f'{what} (slave)')
        master_edges, master_ends = oriented_edges(mesh, self.master_edges, solid, f'{what} (master)')
        if not slave_edges.size or not master_edges.size:
            raise ValueError(f'{what}: its {"slave" if not slave_edges.size else "master"} edges do not bound the '
                             'solid (youngs_modulus > 0)')
        if not self.single_surface and np.intersect1d(slave_ends, master_ends).size:
            raise ValueError(f'{what}: slave and master share mesh nodes (touching bodies are welded); draw them with a '
                             'void clearance (elements of youngs_modulus 0) between them')
        self.order = dofs.order
        local_of_global = np.full(n_global, -1, dtype=np.int64)
        local_of_global[dofs.global_ids] = np.arange(dofs.n_dofs)

        def node_ids(edges, ends):
            columns = [ends[:, 0], ends[:, 1]] + ([mesh.n_points + edges] if dofs.order == 2 else [])
            return np.stack(columns, axis=1)

        slave_global, master_global = node_ids(slave_edges, slave_ends), node_ids(master_edges, master_ends)
        self.slave_local, self.master_local = (
            solid_side_dofs(dofs, edges, ids, local_of_global[ids])
            for edges, ids in ((slave_edges, slave_global), (master_edges, master_global)))
        if np.any(self.slave_local < 0) or np.any(self.master_local < 0):
            raise ValueError(f'{what}: a contact edge has a node off the solid map')
        points = full_dofs.dof_points()
        self.slave_reference = np.asarray(points[slave_global], dtype=np.float64)     # (k_s, r, 2)
        self.master_reference = np.asarray(points[master_global], dtype=np.float64)   # (k_m, r, 2)
        self.axisymmetric = bool(axisymmetric)
        self.slave_nodes, inverse = np.unique(self.slave_local, return_inverse=True)
        self.slave_node_of = inverse.reshape(self.slave_local.shape)
        n_nodes = self.slave_nodes.size
        self.edge_lengths, self.edge_weights = edge_weights(dofs.order, self.slave_reference, axisymmetric, what)
        chords = np.linalg.norm(self.slave_reference[:, 1] - self.slave_reference[:, 0], axis=1)
        self.slave_chords = chords
        self._youngs_max = float(youngs_max)
        self.master_vertex, vertex_inverse = np.unique(self.master_local[:, :2], return_inverse=True)
        self.master_vertex_of = vertex_inverse.reshape(-1, 2)
        master_chords = np.linalg.norm(self.master_reference[:, 1] - self.master_reference[:, 0], axis=1)
        self.margin = (self.search_distance if self.search_distance is not None
                       else _SEARCH_EDGES * float(max(chords.max(), master_chords.max())))
        self._chains(master_ends, edge_weights(dofs.order, self.master_reference, False, what)[0].sum(axis=1))
        self.n_vector = COMPONENTS * dofs.n_dofs
        self.multipliers = np.zeros(n_nodes)        # lambda_N
        self.tangential = np.zeros(n_nodes)         # lambda_T (penalty: the committed traction)
        self.bound_pressure = np.zeros(n_nodes)     # pbar of the friction bound mu pbar
        self.committed = np.zeros(self.n_vector)    # u_n of the slip
        self.frozen_segments = self.last_segments = None
        self.state = None
        self._search(self.committed)

    def _chains(self, ends, arc_lengths) -> None:
        """Chain coordinate of every oriented master edge: start S0 (m), chain index, chain length and closed flag
        (edges linked end node -> start node; a node starting two edges continues with the first)."""
        n_edges = len(ends)
        order = np.argsort(ends[:, 0], kind='stable')
        position = np.searchsorted(ends[order, 0], ends[:, 1])
        found = (position < n_edges) & (ends[order[np.minimum(position, n_edges - 1)], 0] == ends[:, 1])
        successor = np.where(found, order[np.minimum(position, n_edges - 1)], -1)
        has_predecessor = np.zeros(n_edges, dtype=bool)
        has_predecessor[successor[successor >= 0]] = True
        start = np.zeros(n_edges)
        chain = np.full(n_edges, -1, dtype=np.int64)
        lengths, closed = [], []
        heads = list(np.flatnonzero(~has_predecessor)) + list(range(n_edges))   # open chains first, then loops
        for head in heads:   # once at bind, over the master edges
            if chain[head] >= 0:
                continue
            index, edge, total = len(lengths), int(head), 0.0
            while edge >= 0 and chain[edge] < 0:
                chain[edge], start[edge] = index, total
                total += float(arc_lengths[edge])
                edge = int(successor[edge])
            lengths.append(total)
            closed.append(edge == head)
        self.chain_start, self.chain_of = start, chain
        self.chain_length, self.chain_closed = np.array(lengths), np.array(closed, dtype=bool)

    # ---- search ----
    def _positions(self, displacement) -> tuple:
        nodal = np.asarray(displacement, dtype=np.float64).reshape(-1, COMPONENTS)
        return self.slave_reference + nodal[self.slave_local], self.master_reference + nodal[self.master_local]

    def _search(self, displacement) -> None:
        """Candidate pairs, the pair dofs and the slave node rows (distinct dofs, padded) at a displacement."""
        slave_nodes, master_nodes = self._positions(displacement)
        pair_slave, pair_master = candidate_pairs(edge_boxes(slave_nodes), edge_boxes(master_nodes),
                                                  chord_normals(slave_nodes), chord_normals(master_nodes), self.margin)
        pair_slave, pair_master = self._select_pairs(pair_slave, pair_master, slave_nodes)
        r = self.slave_local.shape[1]
        n_pairs, n_nodes = len(pair_slave), self.slave_nodes.size
        scalar = np.concatenate([self.slave_local[pair_slave], self.master_local[pair_master]], axis=1)   # (n_p, 2 r)
        pair_dofs = vector_dofs(scalar) if n_pairs else np.zeros((0, 4 * r), dtype=np.int64)
        pair_nodes = self.slave_node_of[pair_slave]                                        # (n_p, r)
        n_masters = len(self.master_local)
        node_masters = np.unique(pair_nodes * n_masters + pair_master[:, None])
        most = int(np.bincount(node_masters // n_masters, minlength=n_nodes).max())
        if most > MAX_MASTERS_PER_NODE:
            raise ContactCrowded(
                f"contact pair '{self.name}': a slave node has {most} candidate master edges (at most "
                f'{MAX_MASTERS_PER_NODE}); set a smaller search_distance (now {self.margin:.4g} m) or a coarser mesh '
                'on the master side')
        keys = (pair_nodes[:, :, None] * self.n_vector + pair_dofs[:, None, :]).ravel()    # (n_p r L,) (node, dof)
        row_keys, entry = np.unique(keys, return_inverse=True)
        row_node, row_dof = np.divmod(row_keys, self.n_vector)
        counts = np.bincount(row_node, minlength=n_nodes)
        width = max(int(counts.max()), 1)
        column = np.arange(row_keys.size) - np.repeat(np.cumsum(counts) - counts, counts)
        row_dofs = np.repeat(COMPONENTS * self.slave_nodes[:, None], width, axis=1)        # padding: own x dof
        row_dofs[row_node, column] = row_dof
        self._node_measures(pair_slave)
        self.pair_slave, self.pair_master = pair_slave, pair_master
        self.pair_dofs = np.ascontiguousarray(pair_dofs)
        self.row_dofs = row_dofs
        self.row_slots = (row_node * width + column)[entry]   # flat row position of every (pair, slave node, dof)
        self._searched = (slave_nodes, master_nodes)
        self.frozen_segments = None

    def _select_pairs(self, pair_slave, pair_master, nodes) -> tuple:
        """The candidate pairs in use: all of them (self_contact.SelfContact drops some)."""
        return pair_slave, pair_master

    def _fully_covered(self, covered) -> np.ndarray:
        """P2: the slave nodes that may carry pressure at the covered weights int N_A dS of the segments (header)."""
        return covered >= (1.0 - _COVER_TOLERANCE) * self.node_weight

    def _node_measures(self, pair_slave) -> None:
        """Lumped weight m_A, length and penalty eps_A of the slave nodes over the slave edges with a candidate pair
        (an edge facing away, e.g. a side meeting the contact face at a corner, adds nothing: the patch test holds);
        nodes without one (and P2 vertices on the axis) do not contribute: pressure 0."""
        n_nodes = self.slave_nodes.size
        searched = np.zeros(len(self.slave_local), dtype=bool)
        searched[pair_slave] = True
        nodes = self.slave_node_of[searched].ravel()
        self.node_weight = np.bincount(nodes, weights=self.edge_weights[searched].ravel(), minlength=n_nodes)
        self.node_length = np.bincount(nodes, weights=self.edge_lengths[searched].ravel(), minlength=n_nodes)
        self.contributing = self.node_weight > 1e-9 * float(self.edge_weights.max())   # False: P2 vertex on the axis
        self._inverse_weight = np.where(self.contributing, 1.0 / np.where(self.contributing, self.node_weight, 1.0),
                                        0.0)
        chord_sum = np.bincount(nodes, minlength=n_nodes,
                                weights=np.broadcast_to(self.slave_chords[searched][:, None],
                                                        self.slave_node_of[searched].shape).ravel())
        node_mean = chord_sum / np.maximum(np.bincount(nodes, minlength=n_nodes), 1)
        self.penalty = np.where(self.contributing,
                                self.penalty_factor * self._youngs_max / np.where(self.contributing, node_mean, 1.0),
                                0.0)
        self.tangential_penalty = self.tangential_factor * self.penalty

    def refresh_candidates(self, displacement) -> bool:
        """Search again at a displacement (the start of an increment); True when the groups changed."""
        before = (self.pair_dofs, self.row_dofs)
        self._search(displacement)
        return not (before[0].shape == self.pair_dofs.shape and before[1].shape == self.row_dofs.shape
                    and np.array_equal(before[0], self.pair_dofs) and np.array_equal(before[1], self.row_dofs))

    # ---- kinematics ----
    def _project(self, points, master_nodes) -> tuple:
        """(xibar (n_p, q), converged (n_p, q)) closest points of points (n_p, q, 2) on master edges (n_p, r, 2)
        extended beyond [0, 1] (chord start, then Newton for P2); unconverged entries hold 0.5."""
        start, end = master_nodes[:, 0], master_nodes[:, 1]
        chord = end - start
        xi = np.einsum('pqd,pd->pq', points - start[:, None, :], chord) / np.einsum('pd,pd->p', chord, chord)[:, None]
        if self.order == 1:
            converged = np.isfinite(xi)
            return np.where(converged, xi, 0.5), converged
        with np.errstate(divide='ignore', invalid='ignore'):
            for step in range(_PROJECTION_STEPS + 1):
                values, slopes, curvatures = edge_basis(2, xi)
                distance = points - np.einsum('pqr,prd->pqd', values, master_nodes)
                tangent = np.einsum('pqr,prd->pqd', slopes, master_nodes)
                curvature = np.einsum('pqr,prd->pqd', curvatures, master_nodes)
                square = np.einsum('pqd,pqd->pq', tangent, tangent)
                residual = np.einsum('pqd,pqd->pq', distance, tangent)
                denominator = square - np.einsum('pqd,pqd->pq', distance, curvature)
                if step == _PROJECTION_STEPS:   # the last pass only tests convergence
                    converged = (np.isfinite(xi) & (denominator > 0.0)
                                 & (np.abs(residual) <= _PROJECTION_TOLERANCE * square))
                    break
                xi = xi + residual / denominator   # Newton on phi = (x - xbar) . tau, dphi / dxi = -D
        return np.where(converged, xi, 0.5), converged

    def _arc(self, edges, xi, master_reference) -> tuple:
        """(chain coordinate S (n_p, q), J_ref = |X'| (n_p, q), J_ref' = X'.X'' / |X'|) of master edges at xi."""
        _, slopes, curvatures = edge_basis(self.order, xi)
        tangent = np.einsum('pqr,prd->pqd', slopes, master_reference)
        jacobian = np.hypot(tangent[..., 0], tangent[..., 1])
        if self.order == 1:
            arc = jacobian * xi
            slope = np.zeros_like(xi)
        else:
            points, gauss_weights = np.polynomial.legendre.leggauss(_ARC_POINTS)
            sub = xi[..., None] * (0.5 * (points + 1.0))                     # (n_p, q, a)
            sub_slopes = edge_basis(2, sub)[1]
            sub_tangent = np.einsum('pqar,prd->pqad', sub_slopes, master_reference)
            arc = 0.5 * xi * np.einsum('a,pqa->pq', gauss_weights,
                                       np.hypot(sub_tangent[..., 0], sub_tangent[..., 1]))
            second = np.einsum('pqr,prd->pqd', curvatures, master_reference)
            slope = np.einsum('pqd,pqd->pq', tangent, second) / jacobian
        return self.chain_start[edges][:, None] + arc, jacobian, slope

    def _segments(self, slave_nodes, master_nodes) -> tuple:
        """(lo, hi, valid) slave parameter range per pair where the averaged master end-node normals cut the slave
        chord, clipped to [0, 1]."""
        _, end_slopes, _ = edge_basis(self.order, np.array([0.0, 1.0]))
        end_tangents = np.einsum('jr,krd->kjd', end_slopes, master_nodes)                 # (k_m, 2, 2)
        end_normals = np.stack([end_tangents[..., 1], -end_tangents[..., 0]], axis=-1)
        end_normals /= np.maximum(np.linalg.norm(end_normals, axis=-1, keepdims=True), 1e-300)
        n_vertices = self.master_vertex.size
        summed = np.stack([np.bincount(self.master_vertex_of.ravel(), weights=end_normals[..., d].ravel(),
                                       minlength=n_vertices) for d in range(COMPONENTS)], axis=1)
        summed /= np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-300)
        averaged = summed[self.master_vertex_of]                                           # (k_m, 2, 2)
        corner = np.einsum('kjd,kjd->kj', averaged, end_normals) < math.cos(_CORNER_ANGLE)
        vertex_normals = np.where(corner[..., None], end_normals, averaged)[self.pair_master]   # (n_p, 2, 2)
        slave = slave_nodes[self.pair_slave]
        master = master_nodes[self.pair_master]
        chord = slave[:, 1] - slave[:, 0]
        chord_length = np.hypot(chord[:, 0], chord[:, 1])
        crossings, valid = [], np.ones(len(chord), dtype=bool)
        for j in range(2):
            normal = vertex_normals[:, j]
            offset = master[:, j] - slave[:, 0]
            denominator = chord[:, 0] * normal[:, 1] - chord[:, 1] * normal[:, 0]
            usable = np.abs(denominator) > 1e-9 * chord_length
            valid &= usable
            crossings.append((offset[:, 0] * normal[:, 1] - offset[:, 1] * normal[:, 0])
                             / np.where(usable, denominator, 1.0))
        lo = np.clip(np.minimum(*crossings), 0.0, 1.0)
        hi = np.clip(np.maximum(*crossings), 0.0, 1.0)
        valid &= hi > lo
        return np.where(valid, lo, 0.0), np.where(valid, hi, 0.0), valid

    def _local_operators(self, slave_values, master_values, master_slopes, master_curvatures) -> tuple:
        """a, T1, T2 (n_p, q, 2, L) of the Gauss points (module header)."""
        n_p, q, r = slave_values.shape
        width = 2 * COMPONENTS * r
        a, first, second = (np.zeros((n_p, q, COMPONENTS, width)) for _ in range(3))
        offset = COMPONENTS * r
        for d in range(COMPONENTS):
            a[..., d, d:offset:COMPONENTS] = slave_values
            a[..., d, offset + d::COMPONENTS] = -master_values
            first[..., d, offset + d::COMPONENTS] = master_slopes
            second[..., d, offset + d::COMPONENTS] = master_curvatures
        return a, first, second

    def _empty(self, displacement) -> tuple:
        width = self.pair_dofs.shape[1]
        n_nodes = self.slave_nodes.size
        zeros = np.zeros(n_nodes)
        record = {'pressure': zeros, 'traction': zeros, 'stick': np.zeros(n_nodes, dtype=bool),
                  'gap': np.full(n_nodes, np.inf), 'total': np.zeros(COMPONENTS), 'weight': zeros,
                  'length': zeros, 'u': displacement}
        nobody = np.zeros(0, dtype=np.int64)
        row_width = self.row_dofs.shape[1]
        return np.zeros(self.n_vector), lambda: [(nobody, np.zeros((0, width, width))),
                                                 (nobody, np.zeros((0, row_width, row_width)))], record

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        """(contact force on the solid (n_vector,), tangent() -> _tangent_blocks, record) with the current multipliers
        and friction bounds (contact protocol; t and motion_scale unused: both sides deform). ContactSearchStale when
        a node moved more than margin / 2 since the search."""
        displacement = np.asarray(displacement, dtype=np.float64)
        slave_nodes, master_nodes = self._positions(displacement)
        moved = max(float(np.abs(slave_nodes - self._searched[0]).max(initial=0.0)),
                    float(np.abs(master_nodes - self._searched[1]).max(initial=0.0)))
        if moved > 0.5 * self.margin:
            raise ContactSearchStale(f"contact pair '{self.name}': a contact node moved {moved:.3g} m since the "
                                     f'candidate search (margin {self.margin:.3g} m)')
        if not len(self.pair_slave):
            return self._empty(displacement)
        segments = self.frozen_segments if self.frozen_segments is not None else self._segments(slave_nodes,
                                                                                                 master_nodes)
        self.last_segments = segments
        lo, hi, valid = segments
        span = hi - lo
        unit_points, unit_weights = np.polynomial.legendre.leggauss(_GAUSS_POINTS)
        xi = lo[:, None] + span[:, None] * (0.5 * (unit_points + 1.0))                   # (n_p, q)
        slave_values, slave_slopes, _ = edge_basis(self.order, xi)
        slave = slave_nodes[self.pair_slave]
        master = master_nodes[self.pair_master]
        slave_reference = self.slave_reference[self.pair_slave]
        points = np.einsum('pqr,prd->pqd', slave_values, slave)
        reference_tangent = np.einsum('pqr,prd->pqd', slave_slopes, slave_reference)
        weights = (0.5 * unit_weights[None, :] * span[:, None]
                   * np.hypot(reference_tangent[..., 0], reference_tangent[..., 1]))
        if self.axisymmetric:
            weights = weights * RING * np.einsum('pqr,pr->pq', slave_values, slave_reference[..., 0])
        xibar, converged = self._project(points, master)
        master_values, master_slopes, master_curvatures = edge_basis(self.order, xibar)
        xbar = np.einsum('pqr,prd->pqd', master_values, master)
        tau = np.einsum('pqr,prd->pqd', master_slopes, master)
        kap = np.einsum('pqr,prd->pqd', master_curvatures, master)
        square = np.einsum('pqd,pqd->pq', tau, tau)
        normal = np.stack([tau[..., 1], -tau[..., 0]], axis=-1) / np.sqrt(square)[..., None]
        gap = np.einsum('pqd,pqd->pq', points - xbar, normal)
        normal_curvature = np.einsum('pqd,pqd->pq', normal, kap)
        determinant = square - gap * normal_curvature
        keep = (valid[:, None] & converged & (np.abs(xibar - 0.5) <= 0.5 + _PARAMETER_REACH)
                & (gap >= -self.margin) & (determinant > 0.0))
        weights = np.where(keep, weights, 0.0)
        determinant = np.where(keep, determinant, square)
        a, first, second = self._local_operators(slave_values, master_values, master_slopes, master_curvatures)
        dg = np.einsum('pqd,pqdl->pql', normal, a)
        n_first = np.einsum('pqd,pqdl->pql', normal, first)
        dxi = (np.einsum('pqd,pqdl->pql', tau, a) + gap[..., None] * n_first) / determinant[..., None]
        node_index = self.slave_node_of[self.pair_slave]                                    # (n_p, r)
        n_nodes = self.slave_nodes.size
        weighted_basis = weights[..., None] * slave_values                                  # (n_p, q, r)
        weighted_gap = np.bincount(node_index.ravel(), minlength=n_nodes,
                                   weights=np.einsum('pqa,pq->pa', weighted_basis, gap).ravel())
        covered = np.bincount(node_index.ravel(), minlength=n_nodes, weights=weighted_basis.sum(axis=1).ravel())
        trial = (self.multipliers if self.augmented else 0.0) - self.penalty * weighted_gap * self._inverse_weight
        active = self.contributing & (trial > 0.0)
        if self.order == 2:   # partial cover: the negative far half of a corner basis can make G_A < 0 (header)
            active &= self._fully_covered(covered)
        pressure = np.where(active, trial, 0.0)
        normal_vectors = np.einsum('pqa,pql->pal', weighted_basis, dg)                     # v_A per pair (n_p, r, L)
        local_force = np.einsum('pa,pal->pl', pressure[node_index], normal_vectors)
        traction, stick = np.zeros(n_nodes), np.zeros(n_nodes, dtype=bool)
        gauss_arrays = {'slave_values': slave_values, 'weights': weights, 'gap': gap, 'square': square,
                        'normal_curvature': normal_curvature, 'n_first': n_first, 'dxi': dxi}
        tangential_vectors = None
        if self.friction > 0.0:
            slip, jacobian, jacobian_slope = self._slip(slave_values, xibar)
            gauss_arrays.update(tau=tau, kap=kap, normal=normal, determinant=determinant, a=a, first=first,
                                second=second, jacobian=jacobian, jacobian_slope=jacobian_slope)
            weighted_slip = np.bincount(node_index.ravel(), minlength=n_nodes,
                                        weights=np.einsum('pqa,pq->pa', weighted_basis, slip).ravel())
            traction, stick = coulomb_return(weighted_slip * self._inverse_weight, self.tangential,
                                             self.tangential_penalty, self.friction * self.bound_pressure)
            traction, stick = np.where(self.contributing, traction, 0.0), stick & self.contributing
            tangential_vectors = np.einsum('pqa,pql->pal', weighted_basis, jacobian[..., None] * dxi)   # ds = J_ref dxi
            local_force = local_force + np.einsum('pa,pal->pl', traction[node_index], tangential_vectors)
        force = np.zeros(n_vector)
        scatter_add(force, self.pair_dofs, local_force)
        r = self.slave_local.shape[1]
        total = local_force[:, :COMPONENTS * r].reshape(-1, COMPONENTS).sum(axis=0)   # on the slave body
        with np.errstate(divide='ignore', invalid='ignore'):
            node_gap = np.where(covered > 0.0, weighted_gap / covered, np.inf)
        record = {'pressure': pressure, 'traction': traction, 'stick': stick, 'gap': node_gap, 'total': total,
                  'weight': self.node_weight, 'length': self.node_length, 'u': displacement}
        return force, lambda: self._tangent_blocks(gauss_arrays, pressure, traction, active, stick, normal_vectors,
                                                   tangential_vectors), record

    def _tangent_blocks(self, gauss_arrays, pressure, traction, active, stick, normal_vectors,
                        tangential_vectors) -> list:
        """[(loaded pairs, blocks (n, L, L)), (active or sticking slave nodes, row blocks (n, W, W))] of d(-force) / du;
        every block left out is zero. gauss_arrays: evaluate's Gauss-point arrays (n_p, q, ...) by name."""
        node_index = self.slave_node_of[self.pair_slave]                                    # (n_p, r)
        node_pressure, node_traction = pressure[node_index], traction[node_index]
        pairs = np.flatnonzero(np.any((node_pressure != 0.0) | (node_traction != 0.0), axis=1))
        loaded = SimpleNamespace(**{name: values[pairs] for name, values in gauss_arrays.items()})
        gauss_pressure = np.einsum('pqa,pa->pq', loaded.slave_values, node_pressure[pairs])
        pair_blocks = -np.einsum('pq,pqjk->pjk', loaded.weights * gauss_pressure, self._gap_hessian(loaded))
        nodes = np.flatnonzero(active | stick)
        row_scale = (np.where(active, self.penalty, 0.0) * self._inverse_weight)[nodes]
        row_vectors = self._rows(normal_vectors)[nodes]
        row_blocks = row_scale[:, None, None] * _outer(row_vectors, row_vectors)
        if tangential_vectors is not None:
            gauss_traction = np.einsum('pqa,pa->pq', loaded.slave_values, node_traction[pairs])
            pair_blocks -= np.einsum('pq,pqjk->pjk', loaded.weights * gauss_traction, self._slip_hessian(loaded))
            stick_scale = (np.where(stick, self.tangential_penalty, 0.0) * self._inverse_weight)[nodes]
            stick_vectors = self._rows(tangential_vectors)[nodes]
            row_blocks += stick_scale[:, None, None] * _outer(stick_vectors, stick_vectors)
        return [(pairs, pair_blocks), (nodes, row_blocks)]

    @staticmethod
    def _gap_hessian(points) -> np.ndarray:
        """Hg (n, q, L, L) of the Gauss points (module header)."""
        n_first, dxi, curvature = points.n_first, points.dxi, points.normal_curvature
        n_dtau = n_first + curvature[..., None] * dxi
        return ((points.gap / points.square)[..., None, None] * _outer(n_dtau, n_dtau) - _sym2(_outer(n_first, dxi))
                - curvature[..., None, None] * _outer(dxi, dxi))

    @staticmethod
    def _slip_hessian(points) -> np.ndarray:
        """Hs = J_ref Hxi + J_ref' dxi^T dxi (n, q, L, L) of the Gauss points (module header)."""
        tau, kap, dxi = points.tau, points.kap, points.dxi
        dtau = points.first + kap[..., :, None] * dxi[..., None, :]
        dd = points.a - tau[..., :, None] * dxi[..., None, :]
        t_first = np.einsum('pqd,pqdl->pql', tau, points.first)
        n_second = np.einsum('pqd,pqdl->pql', points.normal, points.second)
        hessian_xi = (_sym2(np.einsum('pqdj,pqdk->pqjk', dd, dtau)) - _sym2(_outer(t_first, dxi))
                      - np.einsum('pqd,pqd->pq', kap, tau)[..., None, None] * _outer(dxi, dxi)
                      + points.gap[..., None, None] * _sym2(_outer(n_second, dxi))
                      ) / points.determinant[..., None, None]
        return (points.jacobian[..., None, None] * hessian_xi
                + points.jacobian_slope[..., None, None] * _outer(dxi, dxi))

    def _rows(self, vectors) -> np.ndarray:
        """(n_A, W) node row vectors on row_dofs: the per-pair vectors (n_p, r, L) of each slave node summed per dof."""
        return np.bincount(self.row_slots, weights=vectors.ravel(),
                           minlength=self.row_dofs.size).reshape(self.row_dofs.shape)

    def _slip(self, slave_values, xibar) -> tuple:
        """(slip S(u) - S(u_n), J_ref, J_ref') (n_p, q) each of the Gauss points (module header)."""
        edges = self.pair_master
        master_reference = self.master_reference[edges]
        arc, jacobian, jacobian_slope = self._arc(edges, xibar, master_reference)
        committed_slave, committed_master = self._positions(self.committed)
        committed_points = np.einsum('pqr,prd->pqd', slave_values, committed_slave[self.pair_slave])
        committed_xi, committed_converged = self._project(committed_points, committed_master[edges])
        committed_arc = self._arc(edges, committed_xi, master_reference)[0]
        slip = arc - committed_arc
        chain = self.chain_of[edges]
        period = self.chain_length[chain][:, None]
        wrapped = np.mod(slip + 0.5 * period, np.where(period > 0.0, period, 1.0)) - 0.5 * period
        slip = np.where(self.chain_closed[chain][:, None], wrapped, slip)
        reached = committed_converged & (np.abs(committed_xi - 0.5) <= 0.5 + _PARAMETER_REACH)
        return np.where(reached, slip, 0.0), jacobian, jacobian_slope

    # ---- rounds and history ----
    def round_update(self, record) -> float:
        """As contact.RigidPlaneContact.round_update, per slave node."""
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

    def save(self) -> tuple:
        return (self.multipliers.copy(), self.tangential.copy(), self.bound_pressure.copy())

    def restore(self, state) -> None:
        self.multipliers, self.tangential, self.bound_pressure = (value.copy() for value in state)

    def accept(self, record) -> None:
        """Keep a converged state: u_n <- u, lambda_T <- q, pbar <- p (penalty)."""
        if self.friction > 0.0:
            self.committed = np.array(record['u'], dtype=np.float64)
            self.tangential = np.array(record['traction'])
        if not self.augmented:
            self.bound_pressure = np.array(record['pressure'])
        self.state = {name: np.array(value) for name, value in record.items() if name != 'u'}

    def table_row(self) -> list:
        """contact.CONTACT_TABLE_COLUMNS of the last converged state: the master's force on the slave body F_x, F_y,
        F_n = sum m_A p_A, F_t = sum m_A q_A (along the master chain direction, the master body on its right), gap_min
        the smallest covered slave node gap int N_A g / int N_A, contact_length / stick_length the lumped (r, z) length
        of the pressed / sticking slave nodes."""
        if self.state is None:
            raise RuntimeError(f"contact pair '{self.name}': no converged solve yet")
        state = self.state
        pressure = state['pressure']
        touching = pressure > 0.0
        gaps = state['gap'][np.isfinite(state['gap'])]
        return [self.name, float(state['total'][0]), float(state['total'][1]),
                float(np.sum(state['weight'] * pressure)), float(gaps.min()) if gaps.size else math.nan,
                float(pressure.max(initial=0.0)), float(state['length'][touching].sum()),
                float(np.sum(state['weight'] * state['traction'])),
                float(state['length'][touching & state['stick']].sum())]
