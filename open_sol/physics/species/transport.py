"""Conservative box scheme of dilute species on linear triangles: host numpy, no model or solver state.

One species on the elements where its diffusivity D > 0: the unknowns are the concentrations c at the mesh nodes, node i
owns the box volume V_i = int phi_i dV (lumped mass) and gives its neighbour j, per edge,

    N_ij = a c_i - b c_j   [mol/s, planar mol/(m s), axisymmetric per radian]
    G = sum over the edge's elements of D w,  w = -int grad phi_i . grad phi_j   (cot weights; axisymmetric x r)
    Q = sum over the edge's elements of w u . (x_j - x_i)     volume flow i -> j through the box face
    F = Q + G z (phi_i - phi_j) / V_T,  X = F / G             flow plus drift of the charge number z
    s = G |X| / (exp |X| - 1),  a = s + max(F, 0),  b = s + max(-F, 0)

(exponential fitting, Scharfetter-Gummel). What leaves i enters j, so the amount is conserved exactly; a, b >= 0, so an
implicit Euler step makes no over- or undershoot at any cell Peclet number |X|; the 1D convection-diffusion profile
along a mesh line and the Boltzmann distribution c exp(z phi / V_T) = const of any nodal potential are exact. Large
|X| acts like upwinding: extra diffusion of up to |u . e| / 2 along every edge e with w != 0. On irregular triangles
that spreads across the flow as well and converges slowly (first order); rows of right triangles along the flow
(boundary layers of the mesh, uniform rectangles) have no weight on their diagonals and spread along the flow alone.

G < 0 (an obtuse angle opposite an edge on a boundary or on a material interface): the diffusion and drift keep the
formula (consistent, equilibrium still exact), the flow Q is taken upwind; sign guarantees are lost there
(`negative_edges` counts them).

Flow balance: sum_j Q_ij + B_i must vanish (B_i the volume leaving through the boundary at node i), else a uniform
concentration would not stay uniform. A velocity interpolated from another mesh or averaged per element only does so to
its own accuracy: `balanced_flow` adds g (chi_i - chi_j), g the edge weights w, chi = 0 on the open nodes (held
concentration or outflow), the smallest change of the flow in the norm of g; B_i of an open node is what then remains,
and 0 on every other surface."""
from dataclasses import dataclass

import numpy as np

from ...fem.assembly import p1_edge_weights, p1_gradients, p1_lumped_weights

_RELATIVE_ZERO = 1e-9    # edge weights below this share of the largest count as zero in the diagnostics
_LARGEST_EXPONENT = 500.0
_ROUNDOFF = 1e-12        # flow imbalance of a box below this share of the largest edge flow is left alone


def fitted_coefficients(diffusion, flow, drift) -> tuple:
    """(a, b) of N = a c_i - b c_j per edge (module header): diffusion G, flow Q, drift = z (phi_i - phi_j) / V_T."""
    regular = diffusion > 0.0
    total = np.where(regular, flow, 0.0) + diffusion * drift   # F
    size = np.abs(diffusion)
    exponent = np.divide(np.abs(total), size, out=np.full_like(total, _LARGEST_EXPONENT), where=size > 0.0)
    exponent = np.minimum(exponent, _LARGEST_EXPONENT)
    fitted = diffusion * np.divide(exponent, np.expm1(exponent), out=np.ones_like(exponent), where=exponent > 0.0)
    forward = np.where(regular, np.maximum(total, 0.0), np.minimum(total, 0.0) + np.maximum(flow, 0.0))
    backward = np.where(regular, np.maximum(-total, 0.0), np.minimum(-total, 0.0) + np.maximum(-flow, 0.0))
    return fitted + forward, fitted + backward


@dataclass(frozen=True, eq=False)
class FlowBalance:
    """Corrected volume flow per edge of a SpeciesDomain, the volume leaving per node through the open boundaries and
    the size of the correction relative to the flow (sums of magnitudes)."""
    flow: np.ndarray
    outflow: np.ndarray
    correction: float


class SpeciesDomain:
    """Box geometry of one species: its elements (diffusivity > 0), the mesh edges and nodes they touch, box volumes
    and edge diffusion coefficients. Axisymmetric (x = r): per radian."""

    def __init__(self, mesh, diffusivity, axisymmetric=False):
        diffusivity = np.asarray(diffusivity, dtype=np.float64)
        self.mesh = mesh
        self.axisymmetric = bool(axisymmetric)
        self.active = diffusivity > 0.0
        self.elements = np.flatnonzero(self.active)
        self.diffusivity = diffusivity[self.elements]
        self.unit_weights = p1_edge_weights(mesh, self.elements, axisymmetric=self.axisymmetric)     # (m, 3)
        local_edges = np.asarray(mesh.element_edges, dtype=np.int64)[self.elements]
        self.edges, self._edge_slots = np.unique(local_edges, return_inverse=True)
        self._edge_slots = self._edge_slots.reshape(-1)
        self.ends = np.asarray(mesh.edges, dtype=np.int64)[self.edges]                              # (n_edges, 2)
        self.nodes = np.unique(self.ends)
        self.volumes = self.box_volumes(None)
        self.weights = self._sum(self.unit_weights)
        self.diffusion = self._sum(self.unit_weights * self.diffusivity[:, None])
        self._along = self._local_edge_vectors()

    def _sum(self, values) -> np.ndarray:
        """Sum per domain edge of values (m, 3) per element and local edge."""
        return np.bincount(self._edge_slots, weights=values.ravel(), minlength=len(self.edges))

    def _local_edge_vectors(self) -> np.ndarray:
        """(m, 3, 2) vectors of the local edges from the lower to the higher node index (= mesh.edges)."""
        corners = self.mesh.points[self.mesh.triangles[self.elements]]
        vectors = np.roll(corners, -2, axis=1) - np.roll(corners, -1, axis=1)
        return vectors * np.asarray(self.mesh.edge_signs, dtype=np.float64)[self.elements][..., None]

    def box_volumes(self, mask) -> np.ndarray:
        """(n_points,) box volume of the nodes inside the domain elements of a mesh element mask (None: all)."""
        elements = self.elements if mask is None else self.elements[mask[self.elements]]
        if not elements.size:
            return np.zeros(self.mesh.n_points)
        return np.bincount(self.mesh.triangles[elements].ravel(),
                           weights=p1_lumped_weights(self.mesh, elements, self.axisymmetric).ravel(),
                           minlength=self.mesh.n_points)

    def nodal_mean(self, corner_values) -> np.ndarray:
        """(n_points,) box-volume mean of values (n_elements, 3) per element corner (a jump between elements keeps the
        amount), 0 off the domain."""
        weights = p1_lumped_weights(self.mesh, self.elements, self.axisymmetric)
        total = np.bincount(self.mesh.triangles[self.elements].ravel(),
                            weights=(weights * corner_values[self.elements]).ravel(), minlength=self.mesh.n_points)
        return np.divide(total, self.volumes, out=np.zeros_like(total), where=self.volumes > 0.0)

    @property
    def negative_edges(self) -> int:
        """Edges whose diffusion coefficient is negative (module header)."""
        return int((self.diffusion < -_RELATIVE_ZERO * self.diffusion.max()).sum())

    def edge_differences(self, nodal) -> np.ndarray:
        """phi_i - phi_j per domain edge of a nodal array (n_points,)."""
        return nodal[self.ends[:, 0]] - nodal[self.ends[:, 1]]

    def leaving(self, edge_values) -> np.ndarray:
        """(n_points,) sum over a node's edges of what an antisymmetric edge quantity (i -> j) takes out of it."""
        size = self.mesh.n_points
        return (np.bincount(self.ends[:, 0], weights=edge_values, minlength=size)
                - np.bincount(self.ends[:, 1], weights=edge_values, minlength=size))

    # ---- flow ----
    def _projected(self, velocity) -> np.ndarray:
        """(m, 3) u . (x_j - x_i) of an element velocity (n_elements, 2)."""
        return np.einsum('mka,ma->mk', self._along, velocity[self.elements])

    def edge_flow(self, velocity) -> np.ndarray:
        """Q per edge of an element velocity (n_elements, 2) [m/s]."""
        return self._sum(self.unit_weights * self._projected(velocity))

    def cell_peclet(self, velocity) -> float:
        """Largest |u . edge| / D over the element edges."""
        if not self.elements.size:
            return 0.0
        return float((np.abs(self._projected(velocity)) / self.diffusivity[:, None]).max())

    def balanced_flow(self, velocity, open_nodes, factorize) -> FlowBalance:
        """The edge flow made divergence free on every box off the open nodes (bool (n_points,)); factorize(host CSR) ->
        an object with solve_host."""
        flow = self.edge_flow(velocity)
        gross = float(np.abs(flow).sum())
        if gross == 0.0:
            return FlowBalance(flow, np.zeros(self.mesh.n_points), 0.0)
        excess = self.leaving(flow)
        potential = self._correction_potential(excess, open_nodes, _ROUNDOFF * float(np.abs(flow).max()), factorize)
        change = self.weights * self.edge_differences(potential)
        flow = flow + change
        outflow = np.where(open_nodes, -self.leaving(flow), 0.0)
        return FlowBalance(flow, outflow, float(np.abs(change).sum()) / gross)

    def _correction_potential(self, excess, open_nodes, tolerance, factorize) -> np.ndarray:
        """chi (n_points,): the unit P1 Laplacian of it = -excess off the open nodes, chi = 0 there; a connected region
        without an open node holds one node at 0 (its excess sums to 0). An excess below tolerance is left."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        size = self.mesh.n_points
        first, second = self.ends.T
        link = scipy.sparse.csr_matrix((np.ones(len(first)), (first, second)), shape=(size, size))
        _, labels = connected_components(link, directed=False)
        opened = np.zeros(int(labels.max()) + 1, dtype=bool)
        opened[labels[np.flatnonzero(open_nodes & (self.volumes > 0.0))]] = True
        free = np.zeros(size, dtype=bool)
        free[self.nodes] = True
        free[open_nodes] = False
        _, lowest = np.unique(labels[self.nodes], return_index=True)
        pins = self.nodes[lowest]
        free[pins[~opened[labels[pins]]]] = False
        potential = np.zeros(size)
        if not free.any() or np.abs(excess[free]).max() <= tolerance:
            return potential
        weights = self.weights
        rows = np.concatenate([first, second, first, second])
        columns = np.concatenate([first, second, second, first])
        laplacian = scipy.sparse.csr_matrix((np.concatenate([weights, weights, -weights, -weights]), (rows, columns)),
                                            shape=(size, size))
        kept = np.flatnonzero(free)
        factor = factorize(laplacian[kept][:, kept].tocsr())
        try:
            potential[kept] = -np.asarray(factor.solve_host(excess[kept]), dtype=np.float64).reshape(-1)
        finally:
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
        return potential

    # ---- facets ----
    def facet_sides(self, facets) -> np.ndarray:
        """(k, 2) bool: domain elements on the two sides of mesh edges."""
        pairs = np.asarray(self.mesh.edge_elements)[facets]
        return (pairs >= 0) & self.active[np.maximum(pairs, 0)]

    def facet_trace(self, facets) -> tuple:
        """(nodes (k, 2), weights (k, 2)): int of phi over each mesh edge (axisymmetric: x r, per radian)."""
        nodes = np.asarray(self.mesh.edges, dtype=np.int64)[facets]
        ends = self.mesh.points[nodes]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)[:, None]
        if not self.axisymmetric:
            return nodes, np.repeat(0.5 * length, 2, axis=1)
        radius = ends[:, :, 0]
        return nodes, length / 6.0 * (2.0 * radius + radius[:, ::-1])

    def nodal_facet_weights(self, facets, density=None) -> np.ndarray:
        """(n_points,) int of phi_i (x a density per edge) over mesh edges."""
        nodes, weights = self.facet_trace(facets)
        if density is not None:
            weights = weights * density[:, None]
        return np.bincount(nodes.ravel(), weights=weights.ravel(), minlength=self.mesh.n_points)

    def drift_outflow(self, facets, potential) -> np.ndarray:
        """(n_points,) int phi_i D n . grad phi over boundary mesh edges, n out of the domain (nodal potential phi;
        times -z / V_T: the volume flow of the drift out of the node)."""
        sides = self.facet_sides(facets)
        owner = np.where(sides[:, 0], self.mesh.edge_elements[facets, 0], self.mesh.edge_elements[facets, 1])
        corners = self.mesh.triangles[owner]
        nodes, weights = self.facet_trace(facets)
        # n . grad phi of a linear element: along the normal, from its gradient
        gradients, _ = p1_gradients(self.mesh, owner)
        field = np.einsum('kna,kn->ka', gradients, potential[corners])
        ends = self.mesh.points[nodes]
        tangent = ends[:, 1] - ends[:, 0]
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1) / np.linalg.norm(tangent, axis=1)[:, None]
        inward = self.mesh.points[corners].mean(axis=1) - ends.mean(axis=1)
        normal[np.einsum('ka,ka->k', normal, inward) > 0.0] *= -1.0
        diffusivity = np.zeros(len(self.active))
        diffusivity[self.elements] = self.diffusivity
        rate = diffusivity[owner] * np.einsum('ka,ka->k', field, normal)
        return np.bincount(nodes.ravel(), weights=(weights * rate[:, None]).ravel(), minlength=self.mesh.n_points)
