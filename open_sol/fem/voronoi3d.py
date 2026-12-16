"""Circumcentric (Voronoi) dual of affine tetrahedra for vertex-centred finite volumes (the box method): per element the
P1 gradients and volumes, the signed dual facet area over the edge length of each of its six edges and the signed
dual-cell share of each corner. Host numpy float64, physics-neutral; curved edges as chords."""
# Per element K and edge ij (d = x_j - x_i, length l, midpoint m) the dual facet piece is the planar quadrilateral m,
# c_ijk, c, c_ijl in the bisector plane of ij (c the circumcentre of K, c_ijk / c_ijl those of its two faces at ij):
# signed area s = 0.5 sign(d . (x_k - m) x (x_l - m)) (d / l) . (c - m) x (c_ijl - c_ijk), positive while c lies inside
# K, negative pieces where K is obtuse (caps, slivers); the edge weight is w = s / l. The corner share V_i = sum_j
# l_ij^2 w_ij / 6 (the pyramids from x_i over its three pieces) is signed too; the shares of K sum to |K|.
# Not the P1 stiffness (-|K| grad L_i . grad L_j, the cotangent formula, p1_gradients_3d): the dual is not exact for
# linear fields element by element, but summed over the elements of an interior node its pieces close around the node
# (sum_j W_ij d_ij = 0, so a linear field has zero box residual), and on a Kuhn split (orthoschemes, any grading) it is
# exactly the node-centred tensor finite-volume scheme: 1/4 of each cube face per axis edge, 0 on the diagonals.
# Delaunay meshes are not enough for non-negative pieces (only for non-negative summed weights in the interior of one
# material); the box method's consumers judge the signs (physics.semiconductor drift_diffusion_tet).
import numpy as np

from .elements3d import LOCAL_EDGES, LOCAL_FACES
from .mesh3d import span_adjugate

# the two local nodes off each local edge (k < l): faces (i, j, k) and (i, j, l) are those opposite l and k
_OTHER_NODES = tuple(tuple(node for node in range(4) if node not in edge) for edge in LOCAL_EDGES)


def _element_indices(mesh, elements):
    """Int64 element indices of None (all), indices or a bool mask."""
    if elements is None:
        return np.arange(mesh.n_elements)
    elements = np.asarray(elements)
    return np.flatnonzero(elements) if elements.dtype == bool else elements.astype(np.int64)


def _corners(mesh, elements):
    """(m, 4, 3) corner coordinates [m] of the elements (chords of curved edges)."""
    return mesh.points[mesh.tets[_element_indices(mesh, elements)]]


def p1_gradients_3d(mesh, elements=None) -> tuple:
    """(gradients (m, 4, 3) of the affine P1 basis [1/m], volumes (m,) [m^3]) of mesh elements (None = all, indices or a
    bool mask) on their corner nodes (mesh3d.span_adjugate: no per-matrix LAPACK)."""
    corners = _corners(mesh, elements)
    determinant, adjugate = span_adjugate(corners[:, 1:, :] - corners[:, :1, :])
    upper = np.transpose(adjugate, (0, 2, 1)) / determinant[:, None, None]   # row k: grad L_(k + 1)
    gradients = np.concatenate([-upper.sum(axis=1, keepdims=True), upper], axis=1)
    return gradients, np.abs(determinant) / 6.0


def _triangle_circumcentres(a, b, c):
    """(m, 3) circumcentres of the triangles a, b, c (m, 3) in components: a + ((|u|^2 v - |v|^2 u) x (u x v)) / (2 |u x
    v|^2), u = b - a, v = c - a."""
    u, v = b - a, c - a
    normal = np.cross(u, v)
    numerator = np.cross(np.einsum('mc,mc->m', u, u)[:, None] * v - np.einsum('mc,mc->m', v, v)[:, None] * u, normal)
    return a + numerator / (2.0 * np.einsum('mc,mc->m', normal, normal))[:, None]


def dual_edge_weights(mesh, elements=None) -> np.ndarray:
    """(m, 6) signed dual facet area / edge length w = s / l [m] of each element edge in elements3d.LOCAL_EDGES order
    (module header); the box-method coefficient of edge ij is the sum over its elements of w x the element's
    coefficient."""
    corners = _corners(mesh, elements)
    spans = corners[:, 1:, :] - corners[:, :1, :]
    determinant, adjugate = span_adjugate(spans)
    # circumcentre: 2 (x_k - x_0) . (c - x_0) = |x_k - x_0|^2 for k = 1..3, solved by the adjugate (mesh3d quality rule)
    centre = corners[:, 0] + (np.einsum('mij,mj->mi', adjugate, np.einsum('mkc,mkc->mk', spans, spans))
                              / (2.0 * determinant)[:, None])
    face_centres = [_triangle_circumcentres(*(corners[:, node] for node in face)) for face in LOCAL_FACES]
    weights = np.empty((corners.shape[0], len(LOCAL_EDGES)))
    for edge, ((i, j), (k, l)) in enumerate(zip(LOCAL_EDGES, _OTHER_NODES)):
        tail, head = corners[:, i], corners[:, j]
        direction = head - tail
        midpoint = 0.5 * (tail + head)
        orientation = np.sign(np.einsum('mc,mc->m', direction,
                                        np.cross(corners[:, k] - midpoint, corners[:, l] - midpoint)))
        # c_ijl - c_ijk: the circumcentre of the face opposite k minus that of the face opposite l
        area = np.einsum('mc,mc->m', direction, np.cross(centre - midpoint, face_centres[k] - face_centres[l]))
        weights[:, edge] = 0.5 * orientation * area / np.einsum('mc,mc->m', direction, direction)
    return weights


def dual_node_volumes(mesh, elements=None, weights=None) -> np.ndarray:
    """(m, 4) signed dual-cell share [m^3] of each element corner, V_i = sum_j l_ij^2 w_ij / 6 (sums to the element
    volume); weights: dual_edge_weights of the same elements when already computed."""
    corners = _corners(mesh, elements)
    if weights is None:
        weights = dual_edge_weights(mesh, elements)
    shares = np.zeros((corners.shape[0], 4))
    for edge, (i, j) in enumerate(LOCAL_EDGES):
        direction = corners[:, j] - corners[:, i]
        pyramid = np.einsum('mc,mc->m', direction, direction) * weights[:, edge] / 6.0
        shares[:, i] += pyramid
        shares[:, j] += pyramid
    return shares
