"""Which mesh facets of drawn objects (2D edges, 3D faces) a condition on their surface acts on: loads, supports,
springs, contacts and gas films of the solids, temperatures and heat exchange, moisture records. The tags of an object's
outline include every place where the drawn part of the model cuts through it; the body goes on there, so a cut is no
surface. share_off_drawing: does the mesh follow the drawn surface at all. Host numpy."""
import numpy as np

from ..core.backend import to_host
from ..core.constants import TETRAHEDRON_MESH
from ..core.mirror import mirror_faces
from .curved3d import p2_face_geometry
from .dofs3d import _face_edges
from .mesh import side_members

_SIDE_TOLERANCE = 1e-9   # of the mesh extent: a node on a periodic side; of the window width: x_lo on the axis r = 0


def _window_facets(solver, face) -> np.ndarray:
    """Mesh facets of the window on an outer face."""
    system = solver.system
    return system.face_faces(face) if solver.domain.grid_kind == TETRAHEDRON_MESH else system.face_edges(face)


def surface_facets(solver, facets, mirror_planes=()) -> np.ndarray:
    """The outline facets that are surface: beside a window element (not inside an absorbing layer) and off every cut:
    the model's mirror planes (outer faces `mirror_planes`), the axis r = 0 and the physics' periodic sides
    (`solver.periodic`, bool per axis). The other outer faces are surface, a Roller or insulated face included.
    ValueError when none is left."""
    mesh = solver.domain.mesh
    volumetric = solver.domain.grid_kind == TETRAHEDRON_MESH
    facets = np.asarray(facets, dtype=np.int64)
    first, second = side_members((mesh.face_elements if volumetric else mesh.edge_elements)[facets],
                                 np.asarray(to_host(solver.domain.window_elements()), dtype=bool))
    keep = first | second
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    for axis in np.flatnonzero(getattr(solver, 'periodic', ())):   # most physics have no periodic axes
        corners = mesh.points[(mesh.faces if volumetric else mesh.edges)[facets], axis]
        for side in (low[axis], high[axis]):
            keep &= ~(np.abs(corners - side) <= _SIDE_TOLERANCE * (high[axis] - low[axis])).all(axis=1)
    cuts = set(mirror_planes)
    if getattr(solver, 'axisymmetric', False):   # a hollow body drawn from r > 0 has a surface on x_lo
        r_lo, _, r_hi, _ = mesh.window
        if abs(r_lo) <= _SIDE_TOLERANCE * (r_hi - r_lo):
            cuts.add('x_lo')
    for face in cuts:
        keep &= ~np.isin(facets, _window_facets(solver, face))
    if not keep.any():
        kind = 'face' if volumetric else 'edge'
        raise ValueError(f"'{solver.name}': a condition on objects has no {kind} to act on: their whole outline "
                         'lies on mirror planes, the axis, periodic sides or in an absorbing layer, where the '
                         'drawn part is cut and has no surface. Select an outer face or an object with an outline '
                         'inside the window')
    return facets[keep]


def object_facets(ctx, solver, objects) -> np.ndarray:
    """The surface part of the selected objects' outlines, off the mirror planes of the whole model (whichever physics
    makes them)."""
    drawn = ctx.boundary_faces if solver.domain.grid_kind == TETRAHEDRON_MESH else ctx.boundary_edges
    return surface_facets(solver, drawn(objects), mirror_faces(ctx.spec))


def selected_facets(ctx, solver, selection) -> np.ndarray:
    """Sorted facets of a boundary selection: its outer faces whole, of its objects the surface part."""
    parts = [np.asarray(_window_facets(solver, face), dtype=np.int64) for face in selection.outer_faces]
    if selection.objects:
        parts.append(object_facets(ctx, solver, selection.objects))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


# ---- does the mesh follow the drawing? ----
OFF_DRAWING = 0.02          # share of an area on faces off the drawn surfaces above which its size is wrong
_PROBE_REACH = 0.15         # x sqrt(2 face area): a face this close to a drawn surface lies on it (round ones: chords)
STAIRCASE_REMEDY = ("The mesher 'builtin' cuts such objects into steps, whose area is too large at any element size. "
                    "Flat faces: set the mesh mode to 'nonuniform' and refine the object to an element size slightly "
                    'below that of the mesh, then they become element faces; or take a size of which every face '
                    "position is a multiple. Round or slanted faces: mesher 'gmsh', with 8 elements or more around a "
                    'circle')


def share_off_drawing(mesh, faces, holders) -> tuple:
    """(share of the area of tetrahedron mesh faces that lies off the drawn surfaces, that area [m^2]): a face is on one
    where a holder (points (n, 3) -> bool: inside a drawn object) changes across its middle. Elements tagged one by one
    make steps there, whose area does not converge. Faces on the window sides and in the PML shell are left out."""
    faces = np.asarray(faces, dtype=np.int64)
    pairs = mesh.face_elements[faces]
    faces = faces[(pairs >= 0).all(axis=1) & mesh.window_elements()[pairs].all(axis=1)]
    corners = mesh.points[mesh.faces[faces]]                                                     # (k, 3, 3)
    normals = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    if not areas.size:
        return 0.0, 0.0
    middles = (corners.mean(axis=1) if mesh.edge_midpoints is None else
               p2_face_geometry(mesh, mesh.faces[faces], _face_edges(mesh, faces), np.full((1, 3), 1.0 / 3.0))[0][:, 0])
    steps = (_PROBE_REACH * np.sqrt(2.0 / areas))[:, None] * normals
    off = np.arange(len(faces))
    for holder in holders:
        if not off.size:
            break
        off = off[holder(middles[off] + steps[off]) == holder(middles[off] - steps[off])]
    return float(areas[off].sum() / areas.sum()), float(areas.sum())
