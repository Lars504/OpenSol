"""Self-contact of the 2D nonlinear solid (nonlinear_solid.py): SelfContact, the mortar pair of contact_pair.py with the
same boundary edges (one outline, or the outlines of several bodies) as slave and master: a folding strip, a closing
slot or hole. Every opposing edge pair is used in one direction only, by an order of the edges along the outline."""
# Direction: single-pass mortar constrains each stretch of a contact zone once, by the multipliers of one side. With both
# directions of a pair the two sides' multipliers would constrain the same gap twice. Here the edges have a rank, chain
# (one connected outline) by chain, then the reference arc length from the chain's origin; a pair is kept with the edge of
# lower rank as the slave. The two arms of a fold lie on both sides of its crease, so one arm is the slave throughout;
# the direction flips only opposite the origin of a closed outline, which costs the P2 nodes at the flip (a slave edge
# partly covered, contact_pair) their pressure. The origin is therefore the vertex with the longest free way across the
# void in front of it, chosen again at every search until the first touch (a round hole shows only as it flattens where
# it will close) and fixed from then on, for the multipliers and the friction history belong to the slave nodes.
# Neighbours: edges of one chain with no reference arc length between their nearest ends (a shared node) never pair: at a
# sharp notch they face each other, but the node already joins them. One short edge between them (the end of a narrow
# slot) is enough to pair.
# Walls: opposed normals also fit the two faces of a thin wall, with the solid between them and a "gap" of minus its
# thickness, which would press them apart. A pair is dropped where the midpoint of each edge lies behind the line of the
# other by more than _THROUGH of the slave length + the P2 sagittas. Of two touching surfaces, flat or curved, at least
# one of two edges is always in front of the other, also at an offset along the contact. A touching pair overlaps by p /
# eps only (about p / (penalty_factor E) edge lengths); an accepted state with more than that limit is refused, since the
# next search would take it for a wall and let the faces pass through each other.
# P2 cover: a P2 node carries pressure only where the segments cover its whole weight (contact_pair). At the end of a
# closing slot nodes gain and lose their cover from one Newton iteration to the next, which costs iterations (about 30 %
# more on an elliptic hole) and may cycle. So the set of covered nodes is frozen from the search on, like the friction
# bound, and brought up to date by the owner's rounds; a node dropped in an increment stays off until the next search,
# so the rounds end.
import math

import numpy as np

from ...fem.elasticity import COMPONENTS
from .contact_pair import MortarContactPair
from .contact_search import FACING, chord_normals

_THROUGH = 0.05          # of the slave edge length: an overlap beyond this is a wall, not a contact
_NEIGHBOUR = 1e-6        # of the longer edge: a separation below this is a shared node
_ORIGIN_SAMPLES = 200    # vertices per chain tried as its origin
_ORIGIN_GAIN = 2.0       # a new origin must be this much freer than the present one (each change is a new pattern)


class SelfContact(MortarContactPair):
    """One self_contact feature on mesh edges `edges`; the other arguments and the contact protocol as in
    MortarContactPair. Edges with the solid on both sides (inside the body) take no part."""

    single_surface = True

    def __init__(self, name, edges, penalty_factor, method, friction=0.0, tangential_factor=1.0, search_distance=None):
        super().__init__(name, edges, edges, penalty_factor, method, friction=friction,
                         tangential_factor=tangential_factor, search_distance=search_distance)
        self.edges = self.slave_edges

    def bind(self, dofs, full_dofs, n_global, axisymmetric, youngs_max) -> None:
        mesh = dofs.mesh
        solid = np.zeros(mesh.n_elements + 1, dtype=bool)   # the last entry: no element
        solid[dofs.elements] = True
        surface = solid[mesh.edge_elements[self.edges]].sum(axis=1) == 1
        self.slave_edges = self.master_edges = self.edges[surface]
        self._origin = None      # (n_chains,) arc length of each chain's origin
        self._touched = False    # a pressed state was accepted: the origins stay
        super().bind(dofs, full_dofs, n_global, axisymmetric, youngs_max)

    # ---- cover of the P2 nodes ----
    @property
    def needs_rounds(self) -> bool:
        return self.order == 2 or super().needs_rounds

    def _search(self, displacement) -> None:
        super()._search(displacement)
        self._carrying = None                # the P2 nodes that may carry pressure
        if self.order == 2:
            self.evaluate(displacement, 0.0, self.n_vector)   # sets it at the searched state
            self._dropped = np.zeros(self.slave_nodes.size, dtype=bool)

    def _fully_covered(self, covered) -> np.ndarray:
        self._cover = super()._fully_covered(covered)
        if self._carrying is None:
            self._carrying = self._cover
        return self._carrying

    def round_update(self, record) -> float:
        """MortarContactPair.round_update (with multipliers or friction) and the cover of the P2 nodes at the converged
        state: 1 when their set changed."""
        change = super().round_update(record) if super().needs_rounds else 0.0
        if self.order == 2 and self._carrying is not None:
            self._dropped |= self._carrying & ~self._cover
            carrying = self._cover & ~self._dropped
            if not np.array_equal(carrying, self._carrying):
                self._carrying = carrying
                change = max(change, 1.0)
        return change

    # ---- edge order ----
    def _arc_lengths(self) -> np.ndarray:
        """Arc length of every edge of the chains (P2: along the curve)."""
        return self.edge_lengths.sum(axis=1)

    def _rank_order(self) -> np.ndarray:
        """Integer rank of every edge: chain, then arc length from the chain's origin."""
        length = self.chain_length[self.chain_of]
        start = self.chain_start - self._origin[self.chain_of]
        start = np.where(self.chain_closed[self.chain_of] & (start < -1e-9 * length), start + length, start)
        rank = np.empty(len(start), dtype=np.int64)
        rank[np.lexsort((start, self.chain_of))] = np.arange(len(start))
        return rank

    def _free_way(self, vertices, nodes) -> np.ndarray:
        """Distance of the start vertex of each edge `vertices` to the nearest edge midpoint that faces it across the
        void (inf: none)."""
        normals = chord_normals(nodes)
        ends = self.slave_local
        incoming = np.empty(int(ends[:, :2].max()) + 1, dtype=np.int64)
        incoming[ends[:, 1]] = np.arange(len(ends))
        normal = normals[vertices] + normals[incoming[ends[vertices, 0]]]
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
        way = 0.5 * (nodes[:, 0] + nodes[:, 1])[None] - nodes[vertices, 0][:, None]        # (v, k, 2)
        faces = ((np.einsum('vkd,vd->vk', way, normal) > 0.0) & (np.einsum('vkd,kd->vk', way, normals) < 0.0)
                 & (normal @ normals.T < -FACING))
        return np.where(faces, np.linalg.norm(way, axis=2), np.inf).min(axis=1)

    def _choose_origins(self, nodes) -> None:
        """The freest start vertex of every closed chain (module header); an open chain starts at its end."""
        origin = np.zeros(len(self.chain_length)) if self._origin is None else self._origin
        for chain in np.flatnonzero(self.chain_closed):
            edges = np.flatnonzero(self.chain_of == chain)
            tried = edges[::max(1, math.ceil(len(edges) / _ORIGIN_SAMPLES))]
            ways = self._free_way(tried, nodes)
            if self._origin is not None:
                present = edges[np.argmin(np.abs(self.chain_start[edges] - origin[chain]))]
                if not ways.max() > _ORIGIN_GAIN * self._free_way(np.array([present]), nodes)[0]:
                    continue
            origin[chain] = self.chain_start[tried[np.argmax(ways)]]
        self._origin = origin

    # ---- pairs ----
    def _separation(self, first, second) -> np.ndarray:
        """Reference arc length between the nearest ends of two edges (inf on different chains)."""
        lengths = self._arc_lengths()
        ahead = self.chain_start[second] - self.chain_start[first]
        low = np.where(ahead >= 0.0, first, second)
        between = np.abs(ahead) - lengths[low]
        chain = self.chain_of[first]
        around = self.chain_length[chain] - np.abs(ahead) - lengths[np.where(ahead >= 0.0, second, first)]
        between = np.where(self.chain_closed[chain], np.minimum(between, around), between)
        return np.where(chain == self.chain_of[second], between, np.inf)

    def _select_pairs(self, pair_slave, pair_master, nodes) -> tuple:
        """The candidate pairs with the slave of lower rank, neither neighbours nor the two faces of a wall."""
        if not self._touched:
            self._choose_origins(nodes)
        rank = self._rank_order()
        lengths = self._arc_lengths()
        keep = ((rank[pair_slave] < rank[pair_master])
                & (self._separation(pair_slave, pair_master)
                   > _NEIGHBOUR * np.maximum(lengths[pair_slave], lengths[pair_master])))
        pair_slave, pair_master = pair_slave[keep], pair_master[keep]
        normals = chord_normals(nodes)
        sagitta = (np.zeros(len(nodes)) if self.order == 1
                   else np.linalg.norm(nodes[:, 2] - 0.5 * (nodes[:, 0] + nodes[:, 1]), axis=1))
        middle = 0.5 * (nodes[:, 0] + nodes[:, 1])
        way = middle[pair_master] - middle[pair_slave]
        depth = np.minimum(-np.einsum('nd,nd->n', way, normals[pair_slave]),   # the master behind the slave ...
                           np.einsum('nd,nd->n', way, normals[pair_master]))   # ... and the slave behind the master
        open_way = depth <= _THROUGH * lengths[pair_slave] + sagitta[pair_slave] + sagitta[pair_master]
        return pair_slave[open_way], pair_master[open_way]

    # ---- history ----
    def accept(self, record) -> None:
        """MortarContactPair.accept; ValueError for a pressed node deeper in the other side than the search can tell
        from a wall (module header)."""
        pressed = record['pressure'] > 0.0
        if pressed.any():
            self._touched = True
            node_length = np.full(self.slave_nodes.size, np.inf)
            np.minimum.at(node_length, self.slave_node_of.ravel(),
                          np.repeat(self._arc_lengths(), self.slave_node_of.shape[1]))
            depth = np.where(pressed, -record['gap'], 0.0) / node_length
            if depth.max() > _THROUGH:
                node = self.slave_reference.reshape(-1, COMPONENTS)[
                    np.flatnonzero(self.slave_node_of.ravel() == np.argmax(depth))[0]]
                raise ValueError(f"self-contact '{self.name}': the surfaces overlap by {depth.max():.3g} edge lengths near "
                                 f'({node[0]:.4g}, {node[1]:.4g}) m (at most {_THROUGH:g}: deeper, the two sides cannot '
                                 'be told from the faces of a thin wall); raise penalty_factor or use the augmented '
                                 'Lagrangian method')
        super().accept(record)
