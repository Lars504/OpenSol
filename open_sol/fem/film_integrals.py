"""Integrals of a thin gas film on the boundary of a solid: on edges of a triangle solid (P1 / P2, planar per m of depth
or whole rings) the matrices of the Reynolds equation along them, its coupling to the normal displacement, its end nodes
and the mass of the normal or tangential displacement; on faces of tetrahedra the mass of the tangential displacement.
Host numpy, scipy inside functions."""
# The film pressure lives on the solid's own dofs of the edges (its P1 / P2 trace; arc-length derivative, so a curved
# outline carries a conformal film, gap << radius). Every matrix is indexed by the solid dof map: n_dofs rows, vector
# columns components d + c. n is the unit normal out of the solid, w = -u . n the opening of a gap outside it.
import math

import numpy as np

from .assembly import (_edge_sides, _edge_terms, _to_csr, append_blocks, assemble_edge_mass, assemble_edge_stiffness)
from .elements import edge_geometry
from .mesh import one_sided
from .quadrature import gauss_line

RING = 2.0 * math.pi   # axisymmetric integrals are whole rings, as the solid's


def film_edges(dofs, edges) -> np.ndarray:
    """Sorted int64 edges of a selection with exactly one element of the solid map beside them."""
    edges = np.unique(np.asarray(edges, dtype=np.int64).ravel())
    return edges[one_sided(dofs.mesh.edge_elements[edges], dofs.element_position >= 0)] if edges.size else edges


def _outward_normals(dofs, edges, degree) -> tuple:
    """(k, q, 2) unit normals out of the solid at the points of assembly's edge rule of `degree` (edges of
    film_edges)."""
    kept, positions, _, _ = _edge_sides(dofs, edges)
    t, _ = gauss_line(degree + (2 if dofs.geometry_order == 2 else 0))
    points, _, tangents = edge_geometry(dofs.mesh, kept, t, dofs.geometry_order)
    normals = np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1)
    inside = dofs.mesh.centroids()[dofs.elements[positions]]
    inward = np.einsum('kqc,kqc->k', normals, inside[:, None, :] - points) > 0.0
    return np.where(inward[:, None, None], -normals, normals)


def _directed_blocks(dofs, edges, coefficient, axisymmetric, components, normal, both):
    """CSR of int_edges c phi_i phi_j d_a d_b ds over vector dofs (both) or of int c phi_i phi_j d_b ds with scalar
    rows; d the outward normal or the tangent."""
    edges = np.ascontiguousarray(edges, dtype=np.int64)
    degree = 2 * dofs.order + int(axisymmetric)
    element_dofs, values, weights = _edge_terms(dofs, edges, coefficient, degree, axisymmetric)
    directions = _outward_normals(dofs, edges, degree)
    if not normal:
        directions = np.stack([-directions[..., 1], directions[..., 0]], axis=-1)
    if axisymmetric:
        weights = weights * RING
    size = values.shape[2]
    vector_dofs = (components * element_dofs[:, :, None] + np.arange(2)).reshape(len(element_dofs), 2 * size)
    vector_values = (values[..., None] * directions[:, :, None, :]).reshape(*values.shape[:2], 2 * size)
    rows, columns, blocks = [], [], []
    n_vector = components * dofs.n_dofs
    if both:
        append_blocks(rows, columns, blocks, vector_dofs,
                      np.einsum('kqi,kqj,kq->kij', vector_values, vector_values, weights))
        return _to_csr(rows, columns, blocks, (n_vector, n_vector))
    append_blocks(rows, columns, blocks, element_dofs, np.einsum('kqi,kqj,kq->kij', values, vector_values, weights),
                  column_dofs=vector_dofs)
    return _to_csr(rows, columns, blocks, (dofs.n_dofs, n_vector))


def edge_directions(dofs, edges) -> np.ndarray:
    """(k, 2) unit normals out of the solid at the middle of film_edges."""
    return _outward_normals(dofs, edges, 1)[:, 0]


def film_end_nodes(mesh, edges) -> np.ndarray:
    """Int64 mesh nodes at the ends of the edge chains (one selected edge touches them); ValueError at a branch."""
    nodes, counts = np.unique(mesh.edges[np.asarray(edges, dtype=np.int64)].ravel(), return_counts=True)
    if (counts > 2).any():
        raise ValueError(f'{int((counts > 2).sum())} node(s) join more than two film edges: a line film follows one '
                         'outline without branches')
    return nodes[counts == 1].astype(np.int64)


def line_film_blocks(dofs, edges, conductance, compressibility=0.0, leak=0.0, *, components=2,
                     axisymmetric=False) -> tuple:
    """(K_p, C_p, B) over the solid's scalar rows: int a p' q' ds + int g p q ds, int c p q ds (None for c = 0) and the
    coupling B u = int q w ds, w = -u . n (header), of the film of film_edges."""
    scale = RING if axisymmetric else 1.0
    stiffness = assemble_edge_stiffness(dofs, edges, conductance * scale, axisymmetric=axisymmetric)
    if leak:
        stiffness = (stiffness + assemble_edge_mass(dofs, edges, leak * scale, axisymmetric=axisymmetric)).tocsr()
    storage = (assemble_edge_mass(dofs, edges, compressibility * scale, axisymmetric=axisymmetric)
               if compressibility else None)
    coupling = -_directed_blocks(dofs, edges, 1.0, axisymmetric, components, True, False)
    return stiffness, storage, coupling.tocsr()


def edge_component_mass(dofs, edges, *, normal, components=2, axisymmetric=False):
    """CSR X over the vector dofs, u^H X u = int |u . n|^2 ds (normal) or int |u . t|^2 ds of film_edges."""
    return _directed_blocks(dofs, edges, 1.0, axisymmetric, components, normal, True)


def edge_measure(dofs, edges, axisymmetric=False) -> float:
    """Length [m] of the edges, whole-ring area [m^2] when axisymmetric."""
    _, _, weights = _edge_terms(dofs, np.ascontiguousarray(edges, dtype=np.int64), 1.0, 2 + int(axisymmetric),
                                axisymmetric)
    return float(weights.sum()) * (RING if axisymmetric else 1.0)


# ---- faces of tetrahedra ----
def face_tangential_mass(dofs, faces) -> tuple:
    """(CSR X over the interleaved dofs 3 d + c of a P1 / P2 map with u^H X u = int |u - (u . n) n|^2 dA, area [m^2]) of
    mesh faces; n per flat face (curved elements: the plane through its corners)."""
    from .assembly3d import _face_terms
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    local, basis, weights = _face_terms(dofs, faces, 1.0, 2 * dofs.order)
    corners = dofs.mesh.points[dofs.mesh.faces[faces].astype(np.int64)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = normals / np.linalg.norm(normals, axis=1)[:, None]
    projector = np.eye(3)[None] - normals[:, :, None] * normals[:, None, :]            # (k, 3, 3)
    scalar = np.einsum('qi,qj,kq->kij', basis, basis, weights)                         # (k, n, n)
    count, size = scalar.shape[:2]
    blocks = np.einsum('kij,kcd->kicjd', scalar, projector).reshape(count, 3 * size, 3 * size)
    vector_dofs = (3 * np.asarray(local, dtype=np.int64)[:, :, None] + np.arange(3)).reshape(count, 3 * size)
    rows, columns, values = [], [], []
    append_blocks(rows, columns, values, vector_dofs, blocks)
    n_vector = 3 * dofs.n_dofs
    return _to_csr(rows, columns, values, (n_vector, n_vector)), float(weights.sum())
