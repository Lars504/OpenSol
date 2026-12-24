"""Which mesh facets of drawn objects (2D edges, 3D faces) the loads, supports, springs, contacts and gas films of the
solids on element meshes act on (solid_mechanics, solid_mechanics_3d, nonlinear_solid, nonlinear_solid_3d). The tags of
an object's outline include every place where the drawn part of the model cuts through it; the body goes on there, so a
cut is no surface. Host numpy."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...fem.mesh import side_members

_SIDE_TOLERANCE = 1e-9   # of the mesh extent: a node on a periodic side; of the window width: x_lo on the axis r = 0


def _window_facets(solver, face) -> np.ndarray:
    """Mesh facets of the window on an outer face."""
    system = solver.system
    return system.face_faces(face) if solver.domain.grid_kind == TETRAHEDRON_MESH else system.face_edges(face)


def surface_facets(solver, facets, mirror_planes=()) -> np.ndarray:
    """The outline facets that are surface: beside a window element (not inside an absorbing layer) and off every cut:
    the model's mirror planes (outer faces `mirror_planes`), the axis r = 0 and the solid's periodic sides. The other
    outer faces are surface, a Roller face included. ValueError when none is left."""
    mesh = solver.domain.mesh
    volumetric = solver.domain.grid_kind == TETRAHEDRON_MESH
    facets = np.asarray(facets, dtype=np.int64)
    first, second = side_members((mesh.face_elements if volumetric else mesh.edge_elements)[facets],
                                 np.asarray(to_host(solver.domain.window_elements()), dtype=bool))
    keep = first | second
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    for axis in np.flatnonzero(getattr(solver, 'periodic', ())):   # the nonlinear solids have no periodic axes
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
        raise ValueError(f'{solver._label()}: a load, support, contact or film on objects has no {kind} to act on: '
                         'their whole outline lies on mirror planes, the axis, periodic sides or in an absorbing '
                         'layer, where the drawn part is cut and has no surface. Select an outer face or an object '
                         'with an outline inside the window')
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
