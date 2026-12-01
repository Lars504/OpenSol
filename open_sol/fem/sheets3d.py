"""Zero-thickness sheets on a TetrahedronMesh: the planar polygons a mesher embeds (Sheet), their triangles found among
the mesh faces with an area check (sheet_faces -> SheetFaces, the TetrahedronMesh.sheets entries) and the dofs whose
tangential (Nedelec) / nonzero (Lagrange) trace lies on the sheets of given kinds (sheet_dofs: the dofs a PEC sheet
fixes). Host numpy."""
# A sheet's triangles are the mesh faces whose three nodes lie on its plane (plane_slack of the mesh bounds) and whose
# centroid lies inside its polygon (even-odd, plane coordinates): the mesher made the faces conform to the sheet
# (gmsh3d fragments the sheet surface with the volumes; a Kuhn split conforms when the plane and every polygon edge
# lie on grid lines), so a face centroid never sits on the polygon outline. sheet_faces refuses a sheet whose faces do
# not cover its polygon clipped to the mesh bounds (relative AREA_RTOL): a mesh that does not conform to it fails
# loudly instead of a PEC sheet with holes. Plane axes per normal axis follow model.geometry.plane_axes: normal z ->
# (x, y), x -> (y, z), y -> (x, z).
from dataclasses import dataclass

import numpy as np

from ..core.constants import PEC_SHEET, SHEET_KINDS
from .mesh3d import plane_slack

SHEET_PLANE_AXES = {2: (0, 1), 0: (1, 2), 1: (0, 2)}   # normal axis -> (first, second) in-plane model axes
AREA_RTOL = 1e-6          # sheet faces' area vs the polygon area clipped to the mesh bounds


@dataclass(frozen=True)
class Sheet:
    """A planar zero-thickness sheet: kind (SHEET_KINDS), the plane normal to axis 0 / 1 / 2 at coordinate [m], a
    simple polygon ((u, v), ...) [m] in its in-plane axes (SHEET_PLANE_AXES), implicitly closed."""
    label: str
    kind: str
    axis: int
    coordinate: float
    polygon: tuple

    def __post_init__(self):
        if self.kind not in SHEET_KINDS:
            raise ValueError(f"Sheet {self.label!r}: kind must be one of {', '.join(SHEET_KINDS)}, got {self.kind!r}")
        if self.axis not in SHEET_PLANE_AXES:
            raise ValueError(f'Sheet {self.label!r}: axis must be 0, 1 or 2, got {self.axis!r}')
        vertices = np.asarray(self.polygon, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or not np.isfinite(vertices).all():
            raise ValueError(f'Sheet {self.label!r}: polygon needs >= 3 finite (u, v) vertices, got shape '
                             f'{vertices.shape}')

    @property
    def vertices(self) -> np.ndarray:
        """Float64 (n, 2) polygon vertices in the plane axes."""
        return np.asarray(self.polygon, dtype=np.float64)

    def points_3d(self) -> np.ndarray:
        """Float64 (n, 3) polygon vertices in model coordinates [m]."""
        first, second = SHEET_PLANE_AXES[self.axis]
        points = np.empty((len(self.polygon), 3), dtype=np.float64)
        points[:, first], points[:, second] = self.vertices[:, 0], self.vertices[:, 1]
        points[:, self.axis] = self.coordinate
        return points

    def contains(self, u, v) -> np.ndarray:
        """Bool per in-plane point (equal-shaped u, v [m]) inside the polygon (even-odd)."""
        u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        vertices = self.vertices
        inside = np.zeros(u.shape, dtype=bool)
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            straddles = (v < start[1]) != (v < end[1])
            rise = end[1] - start[1] if end[1] != start[1] else 1.0
            inside ^= straddles & (u < start[0] + (v - start[1]) * (end[0] - start[0]) / rise)
        return inside

    def clipped_area(self, low, high) -> float:
        """Area [m^2] of the polygon inside the box low (3,) .. high (3,) [m] (0 when its plane misses the box)."""
        if not low[self.axis] <= self.coordinate <= high[self.axis]:
            return 0.0
        first, second = SHEET_PLANE_AXES[self.axis]
        clipped = _clip_to_rectangle(self.vertices, (low[first], low[second]), (high[first], high[second]))
        return 0.0 if len(clipped) < 3 else abs(_signed_area(clipped))


@dataclass(frozen=True, eq=False)
class SheetFaces:
    """Triangles of one sheet on a TetrahedronMesh (TetrahedronMesh.sheets[label]): kind (SHEET_KINDS), faces int32
    sorted mesh face indices, nodes int32 (n, 3) their ascending node ids (= mesh.faces[faces]), area [m^2]."""
    kind: str
    faces: np.ndarray
    nodes: np.ndarray
    area: float


def find_sheet_faces(mesh, sheet) -> np.ndarray:
    """Sorted int64 mesh faces of a Sheet: all three nodes on its plane (plane_slack of the mesh bounds), centroid
    inside its polygon (module header)."""
    slack = plane_slack(mesh.bounds)
    face_points = mesh.points[mesh.faces]                                     # (n_faces, 3, 3)
    on_plane = (np.abs(face_points[:, :, sheet.axis] - sheet.coordinate) <= slack).all(axis=1)
    candidates = np.flatnonzero(on_plane)
    first, second = SHEET_PLANE_AXES[sheet.axis]
    centroids = face_points[candidates].mean(axis=1)
    return candidates[sheet.contains(centroids[:, first], centroids[:, second])].astype(np.int64)


def face_areas(mesh, faces) -> np.ndarray:
    """Float64 areas [m^2] of mesh faces."""
    corners = mesh.points[mesh.faces[np.asarray(faces, dtype=np.int64)]]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


def sheet_faces(mesh, sheets) -> dict:
    """{label: SheetFaces} of Sheets on a mesh that conforms to them; ValueError naming a sheet whose faces do not
    cover its polygon clipped to the mesh bounds (relative AREA_RTOL; module header) or that misses the mesh."""
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    found = {}
    for sheet in sheets:
        faces = find_sheet_faces(mesh, sheet)
        area = float(face_areas(mesh, faces).sum())
        expected = sheet.clipped_area(bounds[:3], bounds[3:])
        if expected <= 0.0:
            raise ValueError(f'sheet {sheet.label!r}: its polygon lies outside the meshed box {tuple(bounds)}')
        if abs(area - expected) > AREA_RTOL * expected:
            raise ValueError(f'sheet {sheet.label!r}: the mesh faces on it cover {area:.6g} m^2 of its '
                             f'{expected:.6g} m^2: the mesh does not conform to the sheet (gmsh fragments sheets '
                             'with the volumes; a builtin Kuhn split only when the plane and every edge lie on grid '
                             'lines)')
        found[sheet.label] = SheetFaces(kind=sheet.kind, faces=faces.astype(np.int32),
                                        nodes=mesh.faces[faces].astype(np.int32), area=area)
    return found


def sheet_face_ids(mesh, kinds=SHEET_KINDS) -> np.ndarray:
    """Sorted int64 mesh faces of every sheet of the given kinds on the mesh (TetrahedronMesh.sheets; none -> empty)."""
    unknown = sorted(set(kinds) - set(SHEET_KINDS))
    if unknown:
        raise ValueError(f"sheet kinds must be among {', '.join(SHEET_KINDS)}, got {unknown}")
    parts = [entry.faces for entry in (mesh.sheets or {}).values() if entry.kind in kinds]
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(parts).astype(np.int64))


def sheet_dofs(dofs, kinds=(PEC_SHEET,)) -> np.ndarray:
    """Sorted int64 global dofs of a fem.dofs3d.DofMap3D (Nedelec degree 1 / 2, Lagrange P1 / P2) with a tangential /
    nonzero trace on the sheets of the given kinds of its mesh (DofMap3D.face_dofs of their faces: edges, and on
    degree 2 both edge slots and both face slots); the dofs a PEC sheet fixes. Empty without such sheets."""
    return dofs.face_dofs(sheet_face_ids(dofs.mesh, kinds))


def _signed_area(vertices) -> float:
    """Shoelace signed area of a closed (n, 2) polygon."""
    following = np.roll(vertices, -1, axis=0)
    return 0.5 * float(np.sum(vertices[:, 0] * following[:, 1] - following[:, 0] * vertices[:, 1]))


def _clip_to_rectangle(vertices, low, high) -> np.ndarray:
    """Sutherland-Hodgman clip of a simple (n, 2) polygon to the rectangle low (2,) .. high (2,); (k, 2), k may be 0."""
    points = np.asarray(vertices, dtype=np.float64)
    for axis in (0, 1):
        for sign, bound in ((1.0, low[axis]), (-1.0, high[axis])):
            if len(points) == 0:
                return points
            distance = sign * (points[:, axis] - bound)
            following = np.roll(np.arange(len(points)), -1)
            kept = []
            for index, next_index in zip(range(len(points)), following):
                here, there = distance[index], distance[next_index]
                if here >= 0.0:
                    kept.append(points[index])
                if (here >= 0.0) != (there >= 0.0):
                    kept.append(points[index] + (here / (here - there)) * (points[next_index] - points[index]))
            points = np.array(kept, dtype=np.float64).reshape(-1, 2)
    return points
