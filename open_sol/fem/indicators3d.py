"""Both sides of tetrahedron faces for the face-jump error indicators (the 3D twin of indicators.EdgeSides): face_sides
pairs the elements beside mesh faces and samples points, weights and unit normals, lagrange_on_faces evaluates a vector
Lagrange field and its gradients on one side; straight and isoparametric P2 maps. Host numpy."""
# A face keeps its nodes ascending in both elements (elements3d.LOCAL_FACES), so one barycentric rule on the face gives
# the same physical points on both sides and only four reference point sets exist: the basis is tabulated per local
# face, never per element. h_F (`lengths`, the name indicators.add_edge_terms reads) is the side of the equilateral
# triangle of the straight face's area.
import math
from dataclasses import dataclass

import numpy as np

from .assembly3d import _face_basis, curved_face_geometry, curved_faces
from .curved3d import p2_geometry
from .elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D, lagrange_basis_3d, tetrahedron_geometry
from .quadrature3d import triangle_face_rule


@dataclass(frozen=True, eq=False)
class FaceSides:
    """Mesh faces sampled at the points of one face rule with the elements on both sides (second -1: one-sided, the
    surface of the element set), normals out of side 0."""
    facets: np.ndarray        # int64 (k,) mesh faces
    elements: np.ndarray      # int64 (k, 2)
    local: np.ndarray         # int64 (k, 2) local face index in each side's element (-1 without)
    barycentric: np.ndarray   # (q, 3) face rule points (weights of the ascending face nodes)
    points: np.ndarray        # (k, q, 3) [m]
    weights: np.ndarray       # (k, q) [m^2] (sum = face area)
    normals: np.ndarray       # (k, q, 3)
    lengths: np.ndarray       # (k,) h_F [m]

    @property
    def two_sided(self) -> np.ndarray:
        return self.elements[:, 1] >= 0

    def trace_values(self, order, nodal) -> np.ndarray:
        """(k, q, ...) values at the points of P1 / P2 trace node values (k, 3 | 6, ...) (face_local_dofs order)."""
        return np.einsum('qn,kn...->kq...', _face_basis(order, self.barycentric), nodal)

    def reference_points(self, side, rows=None) -> np.ndarray:
        """(k, q, 3) reference points of the sample points in the element of `side` of the rows (None = all; rows of a
        missing side are invalid)."""
        local = np.maximum(self.local[:, side] if rows is None else self.local[rows, side], 0)
        return _reference_tables(self.barycentric)[local]

    def select(self, rows) -> 'FaceSides':
        """The rows `rows` (int indices or bool mask) as a FaceSides."""
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows, dtype=np.int64)
        return FaceSides(facets=self.facets[rows], elements=self.elements[rows], local=self.local[rows],
                         barycentric=self.barycentric, points=self.points[rows], weights=self.weights[rows],
                         normals=self.normals[rows], lengths=self.lengths[rows])


def _reference_tables(barycentric) -> np.ndarray:
    """(4, q, 3) element reference coordinates of face points per local face."""
    return np.stack([barycentric @ REFERENCE_VERTICES_3D[list(nodes)] for nodes in LOCAL_FACES])


def face_sides(dofs, faces, inside, degree) -> FaceSides:
    """FaceSides of mesh faces with at least one element in the bool element set `inside` (others dropped): side 0 an
    element of the set, side 1 the other one when it is in the set too; faces with a bent edge follow the P2 map of an
    isoparametric Lagrange map `dofs`; degree: of the face rule (exact on straight faces)."""
    mesh = dofs.mesh
    faces = np.asarray(faces, dtype=np.int64)
    inside = np.asarray(inside, dtype=bool)
    pairs = mesh.face_elements[faces].astype(np.int64)
    first_in = inside[pairs[:, 0]]
    second_in = (pairs[:, 1] >= 0) & inside[np.maximum(pairs[:, 1], 0)]
    keep = first_in | second_in
    faces, pairs, first_in, second_in = faces[keep], pairs[keep], first_in[keep], second_in[keep]
    side0 = np.where(first_in, pairs[:, 0], pairs[:, 1])
    elements = np.stack([side0, np.where(first_in & second_in, pairs[:, 1], -1)], axis=1)
    local = np.full(elements.shape, -1, dtype=np.int64)
    for side in (0, 1):
        present = elements[:, side] >= 0
        local[present, side] = np.argmax(mesh.element_faces[elements[present, side]] == faces[present, None], axis=1)
    barycentric, rule = triangle_face_rule(degree)
    corners = mesh.points[mesh.faces[faces]]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    doubled = np.linalg.norm(cross, axis=1)
    if curved_faces(dofs, faces):
        points, areas, normals = curved_face_geometry(dofs, faces, barycentric)
    else:
        points = np.einsum('qi,kic->kqc', barycentric, corners)
        areas = np.broadcast_to(0.5 * doubled[:, None], points.shape[:2])
        normals = np.broadcast_to((cross / doubled[:, None])[:, None, :], points.shape)
    outward = corners.mean(axis=1) - mesh.points[mesh.tets[side0]].mean(axis=1)
    normals = normals * np.where(np.einsum('kc,kc->k', cross, outward) < 0.0, -1.0, 1.0)[:, None, None]
    return FaceSides(facets=faces, elements=elements, local=local, barycentric=barycentric, points=points,
                     weights=areas * rule[None, :], normals=normals,
                     lengths=np.sqrt(2.0 / math.sqrt(3.0) * doubled))


def lagrange_on_faces(dofs, coefficients, sides, side, rows) -> tuple:
    """(values (k, q, c), physical gradients d u_c / d x_d (k, q, c, d)) of a Lagrange field (n_dofs, c) at the sample
    points of the FaceSides rows `rows` in their element on `side`."""
    rows = np.asarray(rows, dtype=np.int64)
    elements, local = sides.elements[rows, side], sides.local[rows, side]
    coefficients = np.asarray(coefficients)
    nodal = coefficients[dofs.element_dofs[elements]]                          # (k, n, c)
    q, components = len(sides.barycentric), coefficients.shape[1]
    values = np.empty((rows.size, q, components), dtype=nodal.dtype)
    slopes = np.empty((rows.size, q, components, 3), dtype=nodal.dtype)        # by the reference coordinates
    tables = _reference_tables(sides.barycentric)
    for face in range(4):
        chosen = np.flatnonzero(local == face)
        basis, gradients = lagrange_basis_3d(dofs.order, tables[face])
        values[chosen] = np.einsum('qn,knc->kqc', basis, nodal[chosen], optimize=True)
        slopes[chosen] = np.einsum('qnj,knc->kqcj', gradients, nodal[chosen], optimize=True)
    inverse = tetrahedron_geometry(dofs.mesh, elements).inverse               # (k, 3, 3) d xi_j / d x_d
    result = np.einsum('kqcj,kjd->kqcd', slopes, inverse, optimize=True)
    if dofs.isoparametric:
        bent = np.flatnonzero(dofs.mesh.curved_elements()[elements])
        if bent.size:
            curved_inverse = p2_geometry(dofs.mesh, elements[bent], tables[local[bent]])[3]
            result[bent] = np.einsum('kqcj,kqjd->kqcd', slopes[bent], curved_inverse, optimize=True)
    return values, result
