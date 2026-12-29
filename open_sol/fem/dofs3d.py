"""Degree-of-freedom maps on a TetrahedronMesh: Lagrange P1 / P2 and Nedelec first kind
degree 1 / 2 over the whole mesh, a dof = its mesh entity; periodic dof partners and the Bloch masters / phases (em3d,
the tetrahedra solid). Host numpy."""
# Numbering: Lagrange P0 element, P1 node, P2 node or n_points + edge; Nedelec degree 1 edge, degree 2 2 edge + slot (slot 0 =
# L_lo W, 1 = L_hi W), then 2 n_edges + 2 face + slot (fem.elements3d face functions). Element subsets (PEC regions)
# are the assembler's business: every mesh entity keeps its dof, unused ones are pinned by the caller.
from dataclasses import dataclass, field

import numpy as np

from .elements3d import LAGRANGE_COUNTS_3D, LOCAL_EDGES, LOCAL_FACES, NEDELEC_COUNTS_3D
from .dofs import bloch_master_map
from .mesh import pair_entities, side_members
from .mesh3d import periodic_node_partners, wrapped_node_partners

_LOCAL_EDGE_OF = {pair: index for index, pair in enumerate(LOCAL_EDGES)}
_FACE_EDGE_TABLE = np.array([[_LOCAL_EDGE_OF[(a, b)], _LOCAL_EDGE_OF[(a, c)], _LOCAL_EDGE_OF[(b, c)]]
                             for a, b, c in LOCAL_FACES])   # local edges of local face k


@dataclass(frozen=True, eq=False)
class DofMap3D:
    """Dofs of one element family on every element: element_dofs[e] in the local order of fem.elements3d."""
    mesh: object
    family: str                   # 'lagrange' | 'nedelec'
    order: int                    # Lagrange 0 / 1 / 2, Nedelec degree 1 / 2
    element_dofs: np.ndarray      # int64 (n_elements, n_local)
    n_dofs: int
    # copies of an interface split (fem.interface_layers: Lagrange entities, Nedelec dofs of sheet faces): dof
    # entity_count + i is a copy of entity / dof copy_origin[i] (numbered after every mesh entity); None: no copies, a
    # dof = its mesh entity
    copy_origin: np.ndarray | None = None
    # bool per element: the set the sides of that split were grouped on (InterfaceSplit.elements); None without copies
    split_elements: np.ndarray | None = None
    # Lagrange P2 on a curved mesh: 2 = the P2 geometry map of fem.curved3d in its curved elements (isoparametric), 1 =
    # straight elements on every mesh (the corner nodes; the Nedelec maps always follow the mesh)
    geometry_order: int = 1
    face_quadrature: dict = field(default_factory=dict, init=False, repr=False)   # assembly3d's face term cache
    # elasticity3d's host J^-1 per element (element_inverse_jacobians_3d; a device copy is never kept), read-only
    element_geometry: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def n_local(self) -> int:
        return int(self.element_dofs.shape[1])

    @property
    def isoparametric(self) -> bool:
        """True when the Lagrange integrals of this map run through the P2 geometry of its mesh's curved elements."""
        return self.geometry_order == 2 and self.mesh.curved

    @property
    def entity_count(self) -> int:
        """Dofs of the unsplit numbering, the first copy dof of an interface split: Lagrange P1 / P2 entities of the
        mesh (n_points (+ n_edges)), Nedelec n_edges (degree 1) / 2 (n_edges + n_faces) (degree 2)."""
        mesh = self.mesh
        if self.family == 'nedelec':
            return int(mesh.n_edges) if self.order == 1 else 2 * int(mesh.n_edges + mesh.n_faces)
        return mesh.n_points + (mesh.n_edges if self.order == 2 else 0)

    def entity_ids(self) -> np.ndarray:
        """Int64 (n_dofs,) mesh entity of every dof (interface copies mapped to their original; Nedelec: the original
        dof)."""
        ids = np.arange(self.n_dofs, dtype=np.int64)
        if self.copy_origin is not None:
            ids[self.entity_count:] = self.copy_origin
        return ids

    def face_dofs(self, faces) -> np.ndarray:
        """Sorted int64 dofs with a tangential (Nedelec) / nonzero (Lagrange) trace on mesh faces: their nodes, edges
        (and P2 edge nodes / degree-2 face dofs)."""
        mesh = self.mesh
        faces = np.asarray(faces, dtype=np.int64)
        if faces.size == 0:
            return np.zeros(0, dtype=np.int64)
        if self.family == 'lagrange' and self.order == 0:
            raise ValueError('face_dofs: a P0 map has no face trace')
        face_edges = _face_edges(mesh, faces)
        if self.family == 'lagrange':
            ids = [mesh.faces[faces].ravel().astype(np.int64)]
            if self.order == 2:
                ids.append(mesh.n_points + face_edges.ravel())
        elif self.order == 1:
            ids = [face_edges.ravel()]
        else:
            ids = [2 * face_edges.ravel(), 2 * face_edges.ravel() + 1,
                   2 * mesh.n_edges + 2 * faces, 2 * mesh.n_edges + 2 * faces + 1]
        ids = np.unique(np.concatenate(ids))
        if self.copy_origin is not None:   # every side of a split entity (interface copies)
            ids = np.union1d(ids, self.entity_count + np.flatnonzero(np.isin(self.copy_origin, ids)))
        return ids

    def face_local_dofs(self, faces, elements=None) -> np.ndarray:
        """(k, 3 | 6) int64 Lagrange P1 / P2 dofs of mesh faces in the face-local order: the face nodes ascending (a,
        b, c), then (P2) the edges ab, ac, bc (fem.assembly3d face integrals). With interface copies (copy_origin) the
        trace is read from an element holding each face: the side of a split entity that element uses (`elements`
        (k,), default member_side in the split set: beside an unsolved region the solved element, not the other one,
        which keeps the original entities whatever block the face belongs to)."""
        if self.family != 'lagrange' or self.order not in (1, 2):
            raise ValueError('face_local_dofs needs a Lagrange P1 / P2 map')
        faces = np.asarray(faces, dtype=np.int64)
        entities = face_entities(self.mesh, self.order, faces)
        if self.copy_origin is None and elements is None:
            return entities
        if elements is None:
            elements = member_side(self.mesh.face_elements[faces], self.split_elements)
        elements = np.asarray(elements, dtype=np.int64)
        local = element_entities(self.mesh, self.order, elements)   # (k, n_local) entities in local order
        slots = np.argmax(local[:, None, :] == entities[:, :, None], axis=2)
        if not (np.take_along_axis(local, slots, axis=1) == entities).all():
            raise ValueError('face_local_dofs: a face is not a face of the element given for it')
        return self.element_dofs[elements[:, None], slots]

    def element_dofs_of(self, elements) -> np.ndarray:
        """Sorted int64 dofs of mesh elements (int indices or a bool mask)."""
        return np.unique(self.element_dofs[np.asarray(elements)].ravel())

    def dof_points(self) -> np.ndarray:
        """(n_dofs, 3) entity centres: nodes, edge midpoints (on the curved edges with geometry_order 2), face centroids
        (P0: element centroids); an interface copy at its entity."""
        mesh = self.mesh
        if self.family == 'lagrange' and self.order == 0:
            return mesh.centroids()
        edge_centres = mesh.edge_midpoints if self.isoparametric else mesh.points[mesh.edges].mean(axis=1)
        if self.family == 'lagrange':
            points = mesh.points.copy() if self.order == 1 else np.concatenate([mesh.points, edge_centres])
            return points if self.copy_origin is None else np.concatenate([points, points[self.copy_origin]])
        if self.order == 1:
            points = edge_centres
        else:
            face_centres = mesh.points[mesh.faces].mean(axis=1)
            points = np.concatenate([np.repeat(edge_centres, 2, axis=0), np.repeat(face_centres, 2, axis=0)])
        return points if self.copy_origin is None else np.concatenate([points, points[self.copy_origin]])


def member_side(pairs, member) -> np.ndarray:
    """(k,) int64 element of each facet (pairs (k, 2): face_elements / edge_elements rows) whose trace stands for it:
    the first one, the second where only that lies in `member` (bool per element; None: the first everywhere)."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if member is None:
        return pairs[:, 0]
    first, second = side_members(pairs, member)
    return np.where(second & ~first, pairs[:, 1], pairs[:, 0])


def face_entities(mesh, order, faces) -> np.ndarray:
    """(k, 3 | 6) int64 Lagrange entities of mesh faces in the face-local order (nodes ascending, then P2 n_points +
    the edges ab, ac, bc)."""
    nodes = mesh.faces[faces].astype(np.int64)
    if order == 1:
        return nodes
    return np.concatenate([nodes, mesh.n_points + _face_edges(mesh, faces)], axis=1)


def element_entities(mesh, order, elements) -> np.ndarray:
    """(m, 4 | 10) int64 Lagrange P1 / P2 entities of mesh elements in the local order of lagrange_dofs_3d."""
    nodes = mesh.tets[elements].astype(np.int64)
    if order == 1:
        return nodes
    return np.concatenate([nodes, mesh.n_points + mesh.element_edges[elements].astype(np.int64)], axis=1)


def _face_edges(mesh, faces) -> np.ndarray:
    """(k, 3) int64 mesh edges of mesh faces (through one adjacent element's local maps)."""
    owners = mesh.face_elements[faces, 0].astype(np.int64)
    local_face = np.argmax(mesh.element_faces[owners] == np.asarray(faces)[:, None], axis=1)
    return mesh.element_edges[owners[:, None], _FACE_EDGE_TABLE[local_face]].astype(np.int64)


def _entity_lookup(keys, wanted, what) -> np.ndarray:
    """int64 indices of `wanted` int64 keys among the entity keys; ValueError naming `what` when one is missing."""
    order = np.argsort(keys, kind='stable')
    position = np.minimum(np.searchsorted(keys, wanted, sorter=order), max(len(keys) - 1, 0))
    found = order[position]
    missing = int((keys[found] != wanted).sum())
    if missing:
        raise ValueError(f'periodic dofs: {missing} {what}s of the hi side have no partner on the lo side; the two sides '
                         'are meshed differently')
    return found.astype(np.int64)


def nedelec_degree_prolongation(dofs):
    """Host CSR float64 P (n_dofs, n_edges) embedding degree-1 Nedelec coefficients into a degree-2 map (exact: the
    degree-1 space lies in the degree-2 one): W_ab = (L_a + L_b + L_c + L_d) W_ab, so an edge's coefficient goes to both
    its slots, and per face (p, q, r) (ascending) slot 0 gets w_qr - w_pq, slot 1 -w_pr - w_pq (L_p W_qr = F0, L_q
    W_pr = -F1, L_r W_pq = -F0 - F1). The p-multigrid prolongation of solvers.nedelec_krylov."""
    import scipy.sparse
    if dofs.family != 'nedelec' or dofs.order != 2:
        raise ValueError('nedelec_degree_prolongation needs a degree-2 Nedelec map')
    mesh = dofs.mesh
    n_edges, n_faces = mesh.n_edges, mesh.n_faces
    edges = np.arange(n_edges, dtype=np.int64)
    face_edges = _face_edges(mesh, np.arange(n_faces))                  # (n_faces, 3): pq, pr, qr
    slot0 = 2 * n_edges + 2 * np.arange(n_faces, dtype=np.int64)
    rows = np.concatenate([2 * edges, 2 * edges + 1, slot0, slot0, slot0 + 1, slot0 + 1])
    columns = np.concatenate([edges, edges, face_edges[:, 2], face_edges[:, 0], face_edges[:, 1], face_edges[:, 0]])
    values = np.concatenate([np.ones(2 * n_edges), np.ones(n_faces), -np.ones(n_faces), -np.ones(n_faces),
                             -np.ones(n_faces)])
    return scipy.sparse.csr_matrix((values, (rows, columns)), shape=(dofs.n_dofs, n_edges))


def nedelec_gradient_matrix(dofs):
    """Host CSR float64 G (n_dofs, n_lagrange) with grad phi_j = sum_i G_ij W_i exactly, phi the Lagrange basis of the
    same degree (P1 into degree 1, P2 into degree 2; columns = lagrange_dofs_3d numbering): the local coefficients come
    from the reference element by least squares (exact: grad P_p lies in Nedelec degree p) and are the same on every
    element, straight or curved (covariant Piola maps W and grad phi alike; ascending nodes: no signs). The potential
    space of the hybrid smoother of solvers.nedelec_krylov; ValueError when the reference fit is not exact."""
    import scipy.sparse

    from .elements3d import lagrange_basis_3d, nedelec_basis_3d
    from .quadrature3d import tetrahedron_rule
    if dofs.family != 'nedelec':
        raise ValueError('nedelec_gradient_matrix needs a Nedelec map')
    order = dofs.order
    lagrange = lagrange_dofs_3d(dofs.mesh, order)
    points = tetrahedron_rule(2 * order + 2).points                       # enough points: 3 q >> n equations
    vectors, _ = nedelec_basis_3d(order, points)                          # (q, n, 3)
    _, gradients = lagrange_basis_3d(order, points)                       # (q, l, 3)
    n_local, l_local = vectors.shape[1], gradients.shape[1]
    system = np.ascontiguousarray(vectors.transpose(0, 2, 1)).reshape(-1, n_local)
    target = np.ascontiguousarray(gradients.transpose(0, 2, 1)).reshape(-1, l_local)
    local, *_ = np.linalg.lstsq(system, target, rcond=None)               # (n, l)
    misfit = float(np.abs(system @ local - target).max())
    if misfit > 1e-10 * float(np.abs(target).max()):
        raise ValueError(f'nedelec_gradient_matrix: the reference gradients are not exact in the Nedelec basis '
                         f'(misfit {misfit:.3g})')
    local[np.abs(local) < 1e-12 * float(np.abs(local).max())] = 0.0
    used = np.nonzero(local)
    rows = dofs.element_dofs[:, used[0]].ravel()
    columns = lagrange.element_dofs[:, used[1]].ravel()
    values = np.broadcast_to(local[used], (dofs.mesh.n_elements, used[0].size)).ravel()
    keys = rows * np.int64(lagrange.n_dofs) + columns
    _, first = np.unique(keys, return_index=True)   # shared entities: every element gives the same coefficient
    return scipy.sparse.csr_matrix((values[first], (rows[first], columns[first])), shape=(dofs.n_dofs, lagrange.n_dofs))


def axis_dof_partners(dofs, axis) -> tuple:
    """(periodic_dof_partners of an axis of the mesh of a DofMap3D, wrapped (n_dofs,) bool or None): what
    dofs.bloch_master_map asks of partners_of."""
    wrapped = wrapped_node_partners(dofs.mesh, axis)
    return periodic_dof_partners(dofs, periodic_node_partners(dofs.mesh, axis), wrapped, with_wrapped=True)


def periodic_dof_partners(dofs, node_partners, wrapped_partners=None, with_wrapped=False):
    """int64 (n_dofs,): the dof of the partner entity of every dof on the hi side (node_partners of
    fem.mesh3d.periodic_node_partners, wrapped_partners of its wrapped_node_partners on a slanted cell), -1 elsewhere;
    with_wrapped: (that, bool per dof beyond the fold of a slanted cell or None). ValueError when a partner edge / face
    is missing or (Nedelec) the pairs do not keep the node order (orientation-reversing pairs would need dof signs;
    Lagrange dofs have none)."""
    mesh = dofs.mesh
    if dofs.family == 'lagrange' and dofs.order == 0:
        raise ValueError('periodic_dof_partners: a P0 map has no face trace')
    node_partners = np.asarray(node_partners, dtype=np.int64)
    hi_nodes = np.flatnonzero(node_partners >= 0)
    n_points, n_edges = mesh.n_points, mesh.n_edges
    edges = mesh.edges.astype(np.int64)
    edge_keys = edges[:, 0] * n_points + edges[:, 1]
    hi_edges, paired, beyond = pair_entities(edges, node_partners, wrapped_partners)
    # a slanted cell keeps the order within every edge and face (what the signs ask), not across its fold
    turned = ((np.diff(node_partners[hi_nodes]) <= 0).any() if wrapped_partners is None
              else (np.diff(paired, axis=1) <= 0).any())
    if dofs.family != 'lagrange' and turned:
        raise ValueError('periodic_dof_partners: the periodic node pairs do not keep the node order (the hi side is '
                         'numbered unlike the lo side), so edge / face dofs would need signs')
    paired = np.sort(paired, axis=1)   # a no-op when the pairs keep the node order
    edge_partners = _entity_lookup(edge_keys, paired[:, 0] * n_points + paired[:, 1], 'edge')
    partners = np.full(dofs.n_dofs, -1, dtype=np.int64)
    wrapped = np.zeros(dofs.n_dofs, dtype=bool)

    def result():
        return (partners, None if wrapped_partners is None else wrapped) if with_wrapped else partners

    if dofs.family == 'lagrange':
        partners[hi_nodes] = node_partners[hi_nodes]
        if wrapped_partners is not None:
            wrapped[hi_nodes] = wrapped_partners[hi_nodes] == node_partners[hi_nodes]
        if dofs.order == 2:
            partners[n_points + hi_edges] = n_points + edge_partners
            wrapped[n_points + hi_edges] = beyond
        return result()
    if dofs.order == 1:
        partners[hi_edges], wrapped[hi_edges] = edge_partners, beyond
        return result()
    faces = mesh.faces.astype(np.int64)
    face_keys = _entity_lookup(edge_keys, faces[:, 0] * n_points + faces[:, 1], 'edge') * n_points + faces[:, 2]
    hi_faces, paired, faces_beyond = pair_entities(faces, node_partners, wrapped_partners)
    if (np.diff(paired, axis=1) <= 0).any():
        raise ValueError('periodic_dof_partners: the periodic faces do not keep the node order')
    paired_edges = _entity_lookup(edge_keys, paired[:, 0] * n_points + paired[:, 1], 'edge')
    face_partners = _entity_lookup(face_keys, paired_edges * n_points + paired[:, 2], 'face')
    for slot in (0, 1):
        partners[2 * hi_edges + slot] = 2 * edge_partners + slot
        partners[2 * n_edges + 2 * hi_faces + slot] = 2 * n_edges + 2 * face_partners + slot
        wrapped[2 * hi_edges + slot], wrapped[2 * n_edges + 2 * hi_faces + slot] = beyond, faces_beyond
    return result()


def bloch_masters(dofs, wavenumbers) -> tuple:
    """dofs.bloch_master_map of a tetrahedron DofMap3D's Bloch-periodic axes {axis 0 / 1 / 2: k [rad/m]}; ValueError
    when the mesh sides do not match."""
    bounds = dofs.mesh.bounds
    return bloch_master_map(dofs.n_dofs, [bounds[3 + axis] - bounds[axis] for axis in range(3)], wavenumbers,
                            lambda axis: axis_dof_partners(dofs, axis), dofs.mesh.periodic_shift)


def lagrange_dofs_3d(mesh, order, geometry_order=1) -> DofMap3D:
    """Lagrange P0 (one dof per element: per-element state, D12) / P1 / P2 dofs of every element; geometry_order 2 (P2
    only: a linear field on a quadratic map cannot hold a uniform gradient): integrals and samples through the mesh's
    curved elements (DofMap3D.isoparametric)."""
    if order not in LAGRANGE_COUNTS_3D:
        raise ValueError(f'lagrange_dofs_3d: order must be 0, 1 or 2, got {order!r}')
    if geometry_order not in (1, 2) or (geometry_order == 2 and order != 2):
        raise ValueError(f'lagrange_dofs_3d: geometry_order must be 1, or 2 with order 2, got {geometry_order!r} with '
                         f'order {order}')
    if order == 0:
        return DofMap3D(mesh=mesh, family='lagrange', order=0,
                        element_dofs=np.arange(mesh.n_elements, dtype=np.int64)[:, None], n_dofs=mesh.n_elements)
    local = mesh.tets.astype(np.int64)
    n_dofs = mesh.n_points
    if order == 2:
        local = np.concatenate([local, mesh.n_points + mesh.element_edges.astype(np.int64)], axis=1)
        n_dofs += mesh.n_edges
    return DofMap3D(mesh=mesh, family='lagrange', order=order, element_dofs=local, n_dofs=int(n_dofs),
                    geometry_order=int(geometry_order))


def nedelec_dofs_3d(mesh, degree) -> DofMap3D:
    """Nedelec first-kind dofs of degree 1 (one per edge) or 2 (two per edge, two per face) of every element."""
    if degree not in NEDELEC_COUNTS_3D:
        raise ValueError(f'nedelec_dofs_3d: degree must be 1 or 2, got {degree!r}')
    element_edges = mesh.element_edges.astype(np.int64)
    if degree == 1:
        return DofMap3D(mesh=mesh, family='nedelec', order=1, element_dofs=element_edges, n_dofs=mesh.n_edges)
    edge_dofs = np.stack([2 * element_edges, 2 * element_edges + 1], axis=2).reshape(mesh.n_elements, 12)
    element_faces = mesh.element_faces.astype(np.int64)
    face_dofs = np.stack([2 * mesh.n_edges + 2 * element_faces, 2 * mesh.n_edges + 2 * element_faces + 1],
                         axis=2).reshape(mesh.n_elements, 8)
    return DofMap3D(mesh=mesh, family='nedelec', order=2, element_dofs=np.concatenate([edge_dofs, face_dofs], axis=1),
                    n_dofs=int(2 * mesh.n_edges + 2 * mesh.n_faces))
