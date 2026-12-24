"""Pressure along the normal of the drawn outlines of the linear triangle solid (solver_fem.SolidMechanicsFEMPhysics,
feature boundary_load), and which mesh edges of an object's outline are part of its surface. A pressure p > 0 pushes into
the solid: traction -p n with the outward unit normal n of the undeformed solid at every point (on a P2 map along the
curved edge), 2 pi r weighted axisymmetric. It acts only on edges with the solid on exactly one side: an edge between
two solid elements is no surface. A dead load, also with geometric_nonlinearity. The 3D twin is
SolidMechanicsFEMPhysics3D.add_surface_pressure. Host numpy."""
import numpy as np

from ...fem.elasticity import assemble_edge_pressure
from ...fem.mesh import side_members

_SIDE_TOLERANCE = 1e-9   # of the mesh extent: a node on a periodic side


def surface_edges(solver, edges, mirror_faces=()) -> np.ndarray:
    """The edges of an object's outline a load or support may act on: those beside a window element (not inside an
    absorbing ring) and off every cut through the body: the model's mirror planes (outer faces `mirror_faces`), the
    axis r = 0 and the periodic sides. The other outer faces are surface. ValueError when none is left."""
    mesh = solver.domain.mesh
    edges = np.asarray(edges, dtype=np.int64)
    first, second = side_members(mesh.edge_elements[edges], solver._window_elements)
    keep = first | second
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    for axis in np.flatnonzero(solver.periodic):
        ends = mesh.points[mesh.edges[edges], axis]   # (k, 2)
        slack = _SIDE_TOLERANCE * (high[axis] - low[axis])
        for side in (low[axis], high[axis]):
            keep &= ~(np.abs(ends - side) <= slack).all(axis=1)
    for face in {*mirror_faces, *(('x_lo',) if solver.axisymmetric else ())}:
        keep &= ~np.isin(edges, solver.system.face_edges(face))
    if not keep.any():
        raise ValueError(f'{solver._label()}: a load or support on objects has no edge to act on: their whole outline '
                         'lies on mirror planes, the axis, periodic sides or in an absorbing layer, where the drawn '
                         'part is cut and has no surface. Select an outer face or an object with an outline inside '
                         'the window')
    return edges[keep]


class EdgePressures:
    """The pressures of one solid: entries [mesh edges, p [Pa]], one per edge set (a sweep or time follower adds its
    changes to the same entry)."""

    def __init__(self, solver):
        self.solver = solver
        self.entries = []

    def add(self, edges, pressure) -> None:
        edges = np.asarray(edges, dtype=np.int64)
        for entry in self.entries:
            if entry[0] is edges or np.array_equal(entry[0], edges):
                entry[1] += float(pressure)
                return
        self.entries.append([edges, float(pressure)])

    @property
    def loaded(self) -> bool:
        return any(pressure for _, pressure in self.entries)

    def exposed(self, edges) -> tuple:
        """(edges with the solid on exactly one side, bool per edge: the solid's outward normal is (t_y, -t_x) of the
        tangent from the lower to the higher node). None left: ValueError, except in a process step whose solid is not
        there yet (process_steps warns)."""
        solver, mesh = self.solver, self.solver.domain.mesh
        pairs = mesh.edge_elements[edges].astype(np.int64)
        first, second = side_members(pairs, solver._solid)
        exposed = first != second
        if not exposed.any() and solver.process_steps is None:
            raise ValueError(f'{solver._label()}: a pressure load has no edge with the solid on exactly one side (a '
                             'pressure acts on the surface of the solid): select an object whose outline borders void, '
                             'or an outer face of the solid')
        beside = np.where(first, pairs[:, 0], pairs[:, 1])[exposed]
        edges = edges[exposed]
        ends = mesh.points[mesh.edges[edges]]
        chord = ends[:, 1] - ends[:, 0]
        inward = mesh.points[mesh.triangles[beside]].mean(axis=1) - ends[:, 0]
        return edges, chord[:, 1] * inward[:, 0] - chord[:, 0] * inward[:, 1] < 0.0

    def add_load(self, load) -> None:
        """Add the nodal forces to the load vector (2 n,) of the solid map."""
        solver = self.solver
        for edges, pressure in self.entries:
            load += assemble_edge_pressure(solver.system.dofs, *self.exposed(edges), pressure,
                                           axisymmetric=solver.axisymmetric)
