"""Film space on faces of a tetrahedron mesh: the coated surface of a 3D solid, flat or curved elements, any number of
separate parts, around edges and corners. Host numpy."""
# Reference coordinates: barycentrics (L_a, L_b, L_c) of the ascending face nodes; parameters (xi, eta) = (L_b, L_c).
# Local dofs a, b, c, then the edges ab, ac, bc (fem.dofs3d.face_entities). With the tangents x_1 = dx/dxi, x_2 = dx/deta
# and the metric g_ab = x_a . x_b the dual vectors are G^a = sum_b (g^-1)_ab x_b (tangent, G^a . x_b = delta_ab) and
# dA = |x_1 x x_2| dxi deta. The surface divergence theorem needs no curvature term for tangential fluxes, so the flat
# weak forms of the space header hold unchanged; the curvature energy of the liquid on a bent wall is a term of the film
# law (laws.SurfaceLaw), fed by `curvatures`: with the outward normal n and b_ab = n . x_ab (second derivatives of the
# quadratic face, constant on it) the eigenvalues of g^-1 b, > 0 where the wall is concave towards the helium (wall of
# a hole of radius R: 1 / R, 0; outside of a sphere: -1 / R twice). Flat faces have none, so walls of a mesh without
# curved elements have none; sharp convex edges: convex_edges.py.
# Edges of the solid share their dofs (two faces, or more where solids touch along an edge: the flux then balances over
# all of them).
import numpy as np

from .space import (CURVED_RULE_DEGREE, STRAIGHT_RULE_DEGREE, FilmSpace, checked_order, compressed_dofs, filled_facets,
                    volume_links)

FLAT_TOLERANCE = 1e-9         # curvature x size of a face below which it is flat (round-off of its midpoints)
_CARRY_NEAR = 24              # nearest Gauss points of the other film that carry_matrix looks at
_SECOND_DERIVATIVES = np.array([[4.0, 4.0, 0.0, -8.0, 0.0, 0.0],       # xi xi, xi eta, eta eta of the quadratic basis
                                [4.0, 0.0, 0.0, -4.0, -4.0, 4.0],
                                [4.0, 0.0, 4.0, 0.0, -8.0, 0.0]])


class SurfaceFilmSpace(FilmSpace):
    """Film on faces of a TetrahedronMesh (module header); gradient components Cartesian, tangent to the surface; points
    and normals (m, q, 3), normals out of the solid; mesh: the TetrahedronMesh; element_entities index mesh.faces."""
    kind = 'surface'
    gradient_names = ('x', 'y', 'z')

    def __init__(self, *, mesh, **data):
        super().__init__(**data)
        self.mesh = mesh

    def _basis_at(self, reference) -> np.ndarray:
        from ...fem.assembly3d import _face_basis
        flat = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
        return _face_basis(self.order, flat).reshape(np.shape(reference)[:-1] + (-1,))

    def normal_gradient(self) -> np.ndarray:
        """(m, q, 3, 3) grad_s n = -sum_ab b_ab G^a G^b (module header), symmetric, eigenvalues -curvatures; 0 on flat
        faces."""
        from ...fem.dofs3d import face_entities
        mesh, result = self.mesh, np.zeros(self.normals.shape + (3,))
        bent = np.flatnonzero(self.curvatures.any(axis=(1, 2)))
        if bent.size:
            entities = face_entities(mesh, 2, self.element_entities[bent])
            nodes = np.concatenate([mesh.points[entities[:, :3]], mesh.edge_midpoints[entities[:, 3:] - mesh.n_points]],
                                   axis=1)
            second = np.einsum('kqc,sn,knc->kqs', self.normals[bent], _SECOND_DERIVATIVES, nodes, optimize=True)
            form = second[..., [[0, 1], [1, 2]]]
            result[bent] = -np.einsum('kqab,kqac,kqbd->kqcd', form, self._dual[bent], self._dual[bent], optimize=True)
        return result


def _principal_curvatures(nodes, normals, g11, g12, g22, determinant) -> np.ndarray:
    """(k, q, 2) eigenvalues of g^-1 b (module header) of quadratic faces: nodes (k, 6, 3), outward normals (k, q, 3);
    metric and its determinant (k, q)."""
    second = np.einsum('sn,knc->ksc', _SECOND_DERIVATIVES, nodes)
    b11, b12, b22 = np.moveaxis(np.einsum('kqc,ksc->kqs', normals, second), -1, 0)
    s11, s12 = (g22 * b11 - g12 * b12) / determinant, (g22 * b12 - g12 * b22) / determinant
    s21, s22 = (g11 * b12 - g12 * b11) / determinant, (g11 * b22 - g12 * b12) / determinant
    mean = 0.5 * (s11 + s22)
    spread = np.sqrt(np.maximum((0.5 * (s11 - s22)) ** 2 + s12 * s21, 0.0))       # real: g^-1 b is self-adjoint in g
    result = np.stack([mean + spread, mean - spread], axis=-1)
    result[np.abs(result) * determinant[..., None] ** 0.25 < FLAT_TOLERANCE] = 0.0
    return result


def surface_film_space(mesh, film_faces, solid_elements, *, order=2, degree=None,
                       filled_elements=None) -> SurfaceFilmSpace:
    """SurfaceFilmSpace on film_faces (int mesh faces, e.g. space.exposed_facets(mesh.face_elements, ...)) of a
    TetrahedronMesh; solid_elements: bool per element, the coated solid (exactly one side of every face); degree None:
    the triangle rule 4, 6 when a film face is curved. filled_elements: bool per element, volumes full of helium;
    film_faces then hold their free surfaces too (exposed facets of solid | filled), which become free_surface elements,
    and the parts a volume touches are joined."""
    from ...fem.assembly3d import _face_basis, _face_basis_derivatives
    from ...fem.dofs3d import face_entities
    from ...fem.quadrature3d import triangle_face_rule
    order = checked_order(order)
    faces = np.unique(np.asarray(film_faces, dtype=np.int64))
    if not faces.size:
        raise ValueError('superfluid film: no mesh face carries the film (choose objects with a free surface)')
    solid, outer, free_surface = filled_facets(mesh.face_elements, faces, solid_elements, filled_elements)
    quadratic = face_entities(mesh, 2, faces)                                # (m, 6): a, b, c, then ab, ac, bc
    face_edges = quadratic[:, 3:] - mesh.n_points
    curved = order == 2 and mesh.curved and bool(mesh.curved_edges()[face_edges].any())
    element_dofs, entities = compressed_dofs(quadratic if order == 2 else quadratic[:, :3])

    bary, rule_weights = triangle_face_rule((CURVED_RULE_DEGREE if curved else STRAIGHT_RULE_DEGREE) if degree is None
                                            else degree)
    corners = mesh.points[mesh.faces[faces]]                                 # (m, 3, 3)
    nodes = np.concatenate([corners, mesh.edge_midpoints[face_edges]], axis=1) if curved else corners
    map_order = 2 if curved else 1
    slopes = _face_basis_derivatives(map_order, bary)                        # (q, n, 2)
    points = np.einsum('qn,mnc->mqc', _face_basis(map_order, bary), nodes)
    tangents = np.einsum('qna,mnc->mqac', slopes, nodes)                     # (m, q, 2, 3)
    cross = np.cross(tangents[:, :, 0], tangents[:, :, 1])
    surface_element = np.linalg.norm(cross, axis=-1)
    if not (surface_element > 0.0).all():
        raise ValueError('superfluid film: a film face of the tetrahedron mesh has no area')
    chord = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    away = corners[:, 0] - mesh.centroids(solid)                             # from inside the solid to the face
    outward = np.where(np.einsum('mc,mc->m', chord, away) > 0.0, 1.0, -1.0)
    if curved and (np.einsum('mqc,mc->mq', cross, chord) <= 0.0).any():
        raise ValueError('superfluid film: a curved film face folds over; refine the mesh there')

    first, second = tangents[:, :, 0], tangents[:, :, 1]
    g11, g12, g22 = (np.einsum('mqc,mqc->mq', a, b) for a, b in ((first, first), (first, second), (second, second)))
    determinant = surface_element ** 2
    dual = np.stack([(g22[..., None] * first - g12[..., None] * second) / determinant[..., None],
                     (g11[..., None] * second - g12[..., None] * first) / determinant[..., None]], axis=2)

    normals = cross / surface_element[..., None] * outward[:, None, None]
    curvatures = np.zeros(surface_element.shape + (2,))
    bent = np.flatnonzero(mesh.curved_edges()[face_edges].any(axis=1)) if mesh.curved else np.empty(0, dtype=np.int64)
    if bent.size:                                                            # whatever the order of the space
        curvatures[bent] = _principal_curvatures(
            np.concatenate([corners[bent], mesh.edge_midpoints[face_edges[bent]]], axis=1), normals[bent], g11[bent],
            g12[bent], g22[bent], determinant[bent])

    is_node = entities < mesh.n_points
    dof_points = np.empty((len(entities), 3))
    dof_points[is_node] = mesh.points[entities[is_node]]
    middle_edges = entities[~is_node] - mesh.n_points
    dof_points[~is_node] = (mesh.edge_midpoints[middle_edges] if curved
                            else mesh.points[mesh.edges[middle_edges]].mean(axis=1))
    return SurfaceFilmSpace(
        mesh=mesh, order=order, element_dofs=element_dofs, dof_entities=entities, dof_points=dof_points,
        basis=_face_basis(order, bary), derivatives=_face_basis_derivatives(order, bary),
        weights=0.5 * surface_element * rule_weights, dual_vectors=dual, points=points, normals=normals,
        reference_points=bary, element_entities=faces, parent_elements=solid, outer_elements=outer,
        free_surface=free_surface, curvatures=curvatures,
        links=volume_links(mesh.tets, filled_elements, entities, mesh.n_points))


def carry_matrix(source, target):
    """scipy.sparse (target dofs, source dofs): film values of one film mesh (light, temperature, thickness solved with
    a volume mesh) at the dofs of another of the same solid (MeshSpec.film_only), read on the nearest source element
    that faces the same way. ValueError where it is farther than half an element, or no element there faces that way."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    from .solver_surface import _nearest_on_triangles
    first = np.unique(target.element_dofs, return_index=True)[1]
    element, local = np.divmod(first, target.element_dofs.shape[1])
    share = np.concatenate([np.eye(3), [[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]])[local]
    places, ways = target.dof_points, target.normals[element, np.argmax(share @ target.reference_points.T, axis=1)]
    corners = source.dof_points[source.element_dofs[:, :3]]
    sizes = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    count = min(_CARRY_NEAR, len(corners))
    near = cKDTree(source.points.reshape(-1, 3)).query(places, k=count)[1].reshape(-1, count) // source.n_points
    distance, shares = _nearest_on_triangles(np.repeat(places, count, axis=0), corners[near.ravel()])
    distance, shares = distance.reshape(-1, count), shares.reshape(-1, count, 3)
    facing = np.einsum('dkc,dc->dk', source.normals[near].mean(axis=2), ways) > 0.5
    distance = np.where(facing, distance, np.inf)
    best = np.argmin(distance, axis=1)
    rows = np.arange(len(places))
    chosen, away = near[rows, best], distance[rows, best]
    lost = np.flatnonzero(away > 0.5 * sizes[chosen])
    if lost.size:
        x, y, z = places[lost[0]]
        raise ValueError(f'values cannot be carried from one film to the other: {lost.size:,} places, the first at '
                         f'({x:.4g}, {y:.4g}, {z:.4g}) m, have no film element of the other mesh beside them that '
                         'faces the same way. The two films must lie on the same solid; refine the coarser mesh there')
    values = source._basis_at(shares[rows, best])
    return csr_matrix((values.ravel(), (np.repeat(rows, values.shape[1]), source.element_dofs[chosen].ravel())),
                      shape=(target.n_dofs, source.n_dofs))
