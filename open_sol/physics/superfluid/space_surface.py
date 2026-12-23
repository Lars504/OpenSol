"""Film space on faces of a tetrahedron mesh: the coated surface of a 3D solid, flat or curved elements, any number of
separate parts, around edges and corners. Host numpy."""
# Reference coordinates: barycentrics (L_a, L_b, L_c) of the ascending face nodes; parameters (xi, eta) = (L_b, L_c).
# Local dofs a, b, c, then the edges ab, ac, bc (fem.dofs3d.face_entities). With the tangents x_1 = dx/dxi, x_2 = dx/deta
# and the metric g_ab = x_a . x_b the dual vectors are G^a = sum_b (g^-1)_ab x_b (tangent, G^a . x_b = delta_ab) and
# dA = |x_1 x x_2| dxi deta. The surface divergence theorem needs no curvature term for tangential fluxes, so the flat
# weak forms of the space header hold unchanged; the mean curvature of a bent substrate (a constant pressure sigma x
# curvature, and the film's own weight change with area) is not in them.
# Edges of the solid share their dofs (two faces, or more where solids touch along an edge: the flux then balances over
# all of them).
import numpy as np

from .space import (CURVED_RULE_DEGREE, STRAIGHT_RULE_DEGREE, FilmSpace, checked_order, compressed_dofs, facet_sides)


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


def surface_film_space(mesh, film_faces, solid_elements, *, order=2, degree=None) -> SurfaceFilmSpace:
    """SurfaceFilmSpace on film_faces (int mesh faces, e.g. space.exposed_facets(mesh.face_elements, ...)) of a
    TetrahedronMesh; solid_elements: bool per element, the coated solid (exactly one side of every face); degree None:
    the triangle rule 4, 6 when a film face is curved."""
    from ...fem.assembly3d import _face_basis, _face_basis_derivatives
    from ...fem.dofs3d import face_entities
    from ...fem.quadrature3d import triangle_face_rule
    order = checked_order(order)
    faces = np.unique(np.asarray(film_faces, dtype=np.int64))
    if not faces.size:
        raise ValueError('superfluid film: no mesh face carries the film (choose objects with a free surface)')
    solid, outer = facet_sides(mesh.face_elements, faces, solid_elements)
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

    is_node = entities < mesh.n_points
    dof_points = np.empty((len(entities), 3))
    dof_points[is_node] = mesh.points[entities[is_node]]
    middle_edges = entities[~is_node] - mesh.n_points
    dof_points[~is_node] = (mesh.edge_midpoints[middle_edges] if curved
                            else mesh.points[mesh.edges[middle_edges]].mean(axis=1))
    return SurfaceFilmSpace(
        mesh=mesh, order=order, element_dofs=element_dofs, dof_entities=entities, dof_points=dof_points,
        basis=_face_basis(order, bary), derivatives=_face_basis_derivatives(order, bary),
        weights=0.5 * surface_element * rule_weights, dual_vectors=dual, points=points,
        normals=cross / surface_element[..., None] * outward[:, None, None], reference_points=bary,
        element_entities=faces, parent_elements=solid, outer_elements=outer)
