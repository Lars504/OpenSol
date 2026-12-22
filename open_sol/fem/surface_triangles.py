"""Flat triangles of tetrahedron-mesh surfaces for the boundary-element (pressure_acoustics_bem_3d,
electrostatics_bem, the FEM-BEM exterior of fem.bem_coupling) and ray (ray_acoustics_3d) types: mesh faces split into
4^level sub-triangles on the (curved, P2) face, oriented away from a side element. Host numpy."""
# Sub-triangles come from the barycentric lattice of 2^level divisions per face edge, mapped by the face's P2 geometry
# (fem.curved3d.p2_face_geometry) on faces with a curved edge, else affinely: at level 1 every sub-triangle corner of a
# curved face lies on its analytic surface (corners and projected edge midpoints). The lattice triangles keep the
# orientation of the face's ascending nodes (a, b, c); faces whose chord normal points into the side element swap the
# second and third corner of every sub-triangle, so the corner order is counter-clockwise about the returned normal.
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MAX_LEVEL = 3


@dataclass(frozen=True, eq=False)
class SurfaceTriangles:
    """Flat triangles (host float64): corners (n, 3, 3) counter-clockwise about the unit normals (n, 3), areas (n,),
    centroids (n, 3), longest edges (n,) and the row of the parent face in the faces argument (n,); flipped (k,) bool
    per parent face: its sub-triangles swap the second and third corner of the lattice triangles."""
    corners: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    centroid: np.ndarray
    diameter: np.ndarray
    face_row: np.ndarray
    flipped: np.ndarray

    @property
    def count(self) -> int:
        return int(self.area.size)


@lru_cache(maxsize=None)
def lattice(level) -> tuple:
    """(barycentric points (P, 3) of the lattice of 2^level divisions (L_a, L_b, L_c), sub-triangles (s, 3) of point
    indices, counter-clockwise in (L_b, L_c)); read-only."""
    level = int(level)
    if not 0 <= level <= MAX_LEVEL:
        raise ValueError(f'surface subdivision level must lie in [0, {MAX_LEVEL}], got {level}')
    m = 2 ** level
    index, points = {}, []
    for j in range(m + 1):
        for i in range(m + 1 - j):
            index[(i, j)] = len(points)
            points.append((1.0 - (i + j) / m, i / m, j / m))
    triangles = []
    for j in range(m):
        for i in range(m - j):
            triangles.append((index[(i, j)], index[(i + 1, j)], index[(i, j + 1)]))
            if i + j < m - 1:
                triangles.append((index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]))
    points, triangles = np.array(points, dtype=np.float64), np.array(triangles, dtype=np.int64)
    points.flags.writeable = False
    triangles.flags.writeable = False
    return points, triangles


def surface_triangles(mesh, faces, side_elements, level) -> SurfaceTriangles:
    """Sub-triangles of mesh faces (int (k,)) at subdivision `level` (module header), normals pointing away from
    side_elements (int (k,), one adjacent element per face; -1: the chord normal of the ascending nodes is kept).
    ValueError on a degenerate sub-triangle."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1)
    side_elements = np.asarray(side_elements, dtype=np.int64).reshape(-1)
    if side_elements.size != faces.size:
        raise ValueError(f'surface_triangles: {side_elements.size} side elements for {faces.size} faces')
    bary, triangles = lattice(level)
    nodes = mesh.faces[faces].astype(np.int64)                        # (k, 3) ascending a, b, c
    corners = mesh.points[nodes]                                      # (k, 3, 3)
    points = (bary[None, :, 0, None] * corners[:, None, 0] + bary[None, :, 1, None] * corners[:, None, 1]
              + bary[None, :, 2, None] * corners[:, None, 2])         # (k, P, 3)
    if int(level) > 0 and mesh.edge_midpoints is not None and faces.size:
        from .curved3d import p2_face_geometry
        from .dofs3d import _face_edges
        edges = _face_edges(mesh, faces)
        curved = np.flatnonzero(mesh.curved_edges()[edges].any(axis=1))
        if curved.size:
            points[curved], _, _ = p2_face_geometry(mesh, nodes[curved], edges[curved], bary)
    chord = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    has_side = side_elements >= 0
    toward = np.zeros_like(chord)
    if np.any(has_side):
        toward[has_side] = (mesh.centroids(side_elements[has_side]) - corners[has_side].mean(axis=1))
    flip = np.sum(chord * toward, axis=1) > 0.0
    sub = points[:, triangles]                                        # (k, s, 3, 3)
    sub[flip] = sub[flip][:, :, (0, 2, 1)]
    count = triangles.shape[0]
    sub = sub.reshape(-1, 3, 3)
    normal = np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    if not np.all(double_area > 0.0):
        raise ValueError('a surface triangle has zero area')
    edges = np.stack([sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 1], sub[:, 0] - sub[:, 2]], axis=1)
    return SurfaceTriangles(corners=sub, normal=normal / double_area[:, None], area=0.5 * double_area,
                            centroid=sub.mean(axis=1), diameter=np.linalg.norm(edges, axis=2).max(axis=1),
                            face_row=np.repeat(np.arange(faces.size, dtype=np.int64), count), flipped=flip)
