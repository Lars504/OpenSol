"""Linear mesh motion around a deforming body: vertex displacements of the body's elements extended into the elements
beside it by a stiffened Laplacian (MeshExtension), its transpose for nodal forces, and the vertex trace of a P1 / P2
displacement on the body's surface (BodyTrace)."""
# The extension S is linear in the body's displacement and built on the mesh at rest, so forces go back by S^T (the
# exact gradient of an energy evaluated on the moved mesh). Vertices are held at rest where the caller says so, on
# elements that are neither body nor moving, and along the normal of the window's axis-parallel outer faces (they slide
# in the face; other outline facets are held). `walls` marks those normal components on the body's vertices too: the
# caller keeps them at 0 on both sides (motion and force), or the field would pull the body out of the window, whose
# energy grows with its size. Host numpy; factorize(CSR) -> (factor with solve_host_block, release).
import numpy as np

from .dofs3d import face_entities
from .mesh import one_sided

_NORMAL_TOLERANCE = 1e-9   # |n| of the other components of an axis-parallel facet, relative


def _barycentric_gradients(points, cells) -> tuple:
    """(measure (m,), gradients (m, d + 1, d)) of straight simplices."""
    corners = points[cells]
    spans = corners[:, 1:] - corners[:, :1]
    det = np.linalg.det(spans)
    if not np.all(det != 0.0):
        raise ValueError('mesh extension: the mesh has degenerate elements')
    inner = np.swapaxes(np.linalg.inv(spans), 1, 2)
    measure = np.abs(det) / (2.0 if cells.shape[1] == 3 else 6.0)
    return measure, np.concatenate([-inner.sum(axis=1, keepdims=True), inner], axis=1)


class MeshExtension:
    """Extension of vertex displacements given on `masters` (sorted node ids) into the `moving` elements (bool per
    element) of a TriangleMesh / TetrahedronMesh; `body` bool per element (its vertices are not smoothed), `window` bool
    per element, `rest` bool per node (held at rest unless a master)."""

    def __init__(self, mesh, masters, moving, body, window, rest, factorize):
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        tetrahedral = hasattr(mesh, 'tets')
        self.dimension = d = 3 if tetrahedral else 2
        self.n_points = n = mesh.n_points
        self.masters = np.asarray(masters, dtype=np.int64)
        cells = np.asarray(mesh.tets if tetrahedral else mesh.triangles, dtype=np.int64)
        facets = np.asarray(mesh.faces if tetrahedral else mesh.edges, dtype=np.int64)
        pairs = mesh.face_elements if tetrahedral else mesh.edge_elements
        moving = np.asarray(moving, dtype=bool)
        used = np.zeros(n, dtype=bool)
        used[cells[moving].ravel()] = True
        still = np.asarray(rest, dtype=bool).copy()
        still[cells[~(moving | np.asarray(body, dtype=bool))].ravel()] = True
        held = np.repeat(still[:, None], d, axis=1)
        outline = np.flatnonzero(one_sided(pairs, np.asarray(window, dtype=bool)))
        corners = mesh.points[facets[outline]]
        spread = np.ptp(corners, axis=1)                     # 0 along the normal of an axis-parallel facet
        flat = spread <= _NORMAL_TOLERANCE * spread.max(axis=1, keepdims=True)
        slides = flat.sum(axis=1) == 1
        self.walls = np.zeros((n, d), dtype=bool)   # components along the normal of an axis-parallel outer face
        for component in range(d):
            stopped = outline[~slides | flat[:, component]]
            held[facets[stopped].ravel(), component] = True
            self.walls[facets[outline[slides & flat[:, component]]].ravel(), component] = True
        is_master = np.zeros(n, dtype=bool)
        is_master[self.masters] = True
        self._parts = []        # per component (free nodes, factor, A_fm CSR, release)
        elements = np.flatnonzero(moving)
        if elements.size:
            measure, gradients = _barycentric_gradients(mesh.points, cells[elements])
            weight = np.full(elements.size, measure.mean())  # measure x (mean measure / measure): small elements stiff
            blocks = np.einsum('m,mac,mbc->mab', weight, gradients, gradients)
            local = cells[elements]
            size = local.shape[1]
            operator = scipy.sparse.coo_matrix(
                (blocks.ravel(), (np.repeat(local, size, axis=1).ravel(), np.tile(local, (1, size)).ravel())),
                shape=(n, n)).tocsr()
        for component in range(d):
            free = np.flatnonzero(used & ~is_master & ~held[:, component])
            if not free.size:
                self._parts.append(None)
                continue
            inner = operator[free][:, free]
            known = np.flatnonzero(used & (is_master | held[:, component]))
            anchored = np.asarray(abs(operator[free][:, known]).sum(axis=1)).ravel() > 0.0
            _, region = connected_components(inner, directed=False)   # regions no known node touches stay at rest
            reached = np.zeros(region.max() + 1, dtype=bool)
            reached[region[anchored]] = True
            free = free[reached[region]]
            if not free.size:
                self._parts.append(None)
                continue
            rows = operator[free]
            factor, release = factorize(rows[:, free].tocsr())
            self._parts.append((free, factor, rows[:, self.masters].tocsr(), release))

    def extend(self, values) -> np.ndarray:
        """Vertex displacements (n_points, d, k) of master displacements `values` (n_masters, d, k)."""
        result = np.zeros((self.n_points,) + values.shape[1:])
        result[self.masters] = values
        for component, part in enumerate(self._parts):
            if part is not None:
                free, factor, coupling, _ = part
                result[free, component] = -np.asarray(factor.solve_host_block(
                    np.asarray(coupling @ values[:, component])))
        return result

    def pull_back(self, forces) -> np.ndarray:
        """Master forces (n_masters, d, k) of vertex forces (n_points, d, k): the transpose of extend."""
        result = forces[self.masters].copy()
        for component, part in enumerate(self._parts):
            if part is not None:
                free, factor, coupling, _ = part
                result[:, component] -= np.asarray(coupling.T @ np.asarray(factor.solve_host_block(
                    forces[free, component])))
        return result

    def moving_nodes(self) -> np.ndarray:
        """Bool (n_points,): masters and smoothed vertices."""
        mask = np.zeros(self.n_points, dtype=bool)
        mask[self.masters] = True
        for part in self._parts:
            if part is not None:
                mask[part[0]] = True
        return mask

    def release(self) -> None:
        for part in self._parts:
            if part is not None:
                part[3](part[1])
        self._parts = [None] * self.dimension


class BodyTrace:
    """Vertex displacements d of a body from its P1 / P2 displacement u (entities: nodes, then n_points + edge): its
    values at the vertices; P2 on the surface `facets` the L2 projection M1 d = M12 u of the trace onto the P1 surface
    (its transpose turns the nodal forces of a uniform traction into the consistent P2 load of that traction, which the
    vertex values alone would put on the corners). nodes: the vertices d is wanted on (sorted), holding the facets'."""

    def __init__(self, mesh, order, nodes, facets, factorize):
        import scipy.sparse
        self.nodes = nodes = np.asarray(nodes, dtype=np.int64)
        self._factor = self._release = None
        facets = np.asarray(facets, dtype=np.int64)
        n = nodes.size
        identity = scipy.sparse.csr_matrix((np.ones(n), (np.arange(n), nodes)), shape=(n, self._entities(mesh, order)))
        if order == 1 or not facets.size:
            self.matrix = identity
            return
        if hasattr(mesh, 'tets'):
            entities = face_entities(mesh, 2, facets)        # corners a, b, c, then edges ab, ac, bc
            corners = mesh.points[entities[:, :3]]
            normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            measure = 0.5 * np.linalg.norm(normal, axis=1)
            mass = (np.ones((3, 3)) + np.eye(3)) / 12.0
            own, other, near, far = 1.0 / 30.0, -1.0 / 60.0, 2.0 / 15.0, 1.0 / 15.0
            mixed = np.array([[own, other, other, near, near, far],
                              [other, own, other, near, far, near],
                              [other, other, own, far, near, near]])
        else:
            pairs = mesh.edges[facets].astype(np.int64)
            entities = np.concatenate([pairs, mesh.n_points + facets[:, None]], axis=1)
            corners = mesh.points[pairs]
            measure = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
            mass = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
            mixed = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 2.0]]) / 6.0
        n_corner = mass.shape[0]
        rows = np.searchsorted(nodes, entities[:, :n_corner])
        if not np.array_equal(nodes[np.minimum(rows, n - 1)], entities[:, :n_corner]):
            raise ValueError('BodyTrace: a surface facet has a vertex outside the traced nodes')
        # weighted by 1 / mean measure: the identity rows of the interior vertices sit beside entries of order 1
        scale = measure / measure.mean()
        on_surface = np.zeros(n, dtype=bool)
        on_surface[rows.ravel()] = True

        def assembled(local, columns, n_columns):
            values = np.einsum('f,ab->fab', scale, local)
            return scipy.sparse.coo_matrix(
                (values.ravel(), (np.repeat(rows, columns.shape[1], axis=1).ravel(),
                                  np.tile(columns, (1, n_corner)).ravel())), shape=(n, n_columns)).tocsr()

        inner = scipy.sparse.diags(np.where(on_surface, 0.0, 1.0))
        self.matrix = assembled(mixed, entities, identity.shape[1]) + inner @ identity
        self._factor, self._release = factorize((assembled(mass, rows, n) + inner).tocsr())

    @staticmethod
    def _entities(mesh, order) -> int:
        return mesh.n_points + (mesh.n_edges if order == 2 else 0)

    def _solve(self, values) -> np.ndarray:
        if self._factor is None:
            return values
        shape = values.shape
        return np.asarray(self._factor.solve_host_block(values.reshape(shape[0], -1))).reshape(shape)

    def apply(self, entity_values) -> np.ndarray:
        """(n_nodes, k) vertex values of (n_entities, k) values of the body's basis."""
        return self._solve(np.asarray(self.matrix @ entity_values))

    def transpose(self, node_values) -> np.ndarray:
        """(n_entities, k) of (n_nodes, k): the transpose of apply."""
        return np.asarray(self.matrix.T @ self._solve(node_values))

    def dense(self, columns) -> np.ndarray:
        """(n_nodes, len(columns)) dense apply on the unit values of the entities `columns`."""
        return self._solve(self.matrix[:, columns].toarray())

    def columns(self) -> np.ndarray:
        """Sorted entities apply reads."""
        return np.unique(self.matrix.indices)

    def release(self) -> None:
        if self._factor is not None:
            self._release(self._factor)
        self._factor = None
