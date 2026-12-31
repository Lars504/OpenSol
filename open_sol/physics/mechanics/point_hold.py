"""Single points of a solid held in place (feature point_constraint of the FEM solids): PointHolds, their part that
finds the mesh nodes and tells a point that carries a real force. Host numpy."""
# In a continuum the displacement at a point force is infinite (1 / distance in 3D, its logarithm in 2D and at a ring),
# so on a mesh it grows with every refinement and the whole body hangs on it. A point that only takes a rigid motion
# away carries nothing but the round-off and the small unbalance of the loads.
import numpy as np

from ...core.backend import to_host
from ...core.solver_base import ResultNotSolved

POINT_SHARE = 1e-3   # of the sum of the nodal loads or internal forces: a point below it only takes a rigid motion away


def _corners(mesh) -> np.ndarray:
    return np.asarray(mesh.triangles if hasattr(mesh, 'triangles') else mesh.tets)


def solid_nodes(domain) -> np.ndarray:
    """Host bool per mesh node: a corner of an element with stiffness."""
    stiff = np.zeros(int(domain.n_elements), dtype=bool)
    for name in ('youngs_modulus', 'c11'):
        values = getattr(domain.materials, name, None)
        if values is not None:
            stiff |= np.asarray(to_host(values)).reshape(-1) > 0.0
    mesh = domain.mesh
    nodes = np.zeros(int(mesh.n_points), dtype=bool)
    nodes[_corners(mesh)[stiff].reshape(-1)] = True
    return nodes


def nearest_solid_node(domain, position, name) -> int:
    """The mesh node of the solid nearest to `position`; ValueError where the point lies off the solid (farther from
    that node than any of its elements is long)."""
    mesh = domain.mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    nodes = np.flatnonzero(solid_nodes(domain))
    if not nodes.size:
        raise ValueError(f"point '{name}' cannot be held: no element of the solid has stiffness")
    distances = np.linalg.norm(points[nodes] - np.asarray(position, dtype=np.float64), axis=1)
    node = int(nodes[np.argmin(distances)])
    elements = _corners(mesh)
    around = points[elements[(elements == node).any(axis=1)]]
    longest = float(np.linalg.norm(around[:, :, None] - around[:, None], axis=-1).max())
    if distances.min() > longest:
        raise ValueError(f"point '{name}' lies off the solid: its nearest node is {distances.min():.3g} m away; put it "
                         'on or in a part with stiffness')
    return node


class PointHolds:
    """Part of the FEM solids: point_holds, the SupportRegions of single points."""

    point_holds = ()
    _driven_warnings = ()   # texts of the solves themselves (solver_fem3d)

    def register_point_hold(self, region):
        self.point_holds = (*self.point_holds, region)
        return self.register_support(region)

    def _force_sizes(self) -> tuple:
        """(sum of the nodal loads, of the nodal internal forces) of the last solve, in the unit of `reaction`."""
        load, internal = self.system.force_sizes()
        depth = getattr(self, 'thickness', None)
        depth = 1.0 if depth is None else float(depth)
        return load * depth, internal * depth

    def point_hold_warnings(self) -> list:
        """One text on the points that carry more than POINT_SHARE of the forces in the solid; [] when none does and
        without a static state."""
        if not self.point_holds:
            return []
        try:
            forces = [float(np.linalg.norm(self.reaction(region))) for region in self.point_holds]
            load, internal = self._force_sizes()
        except ResultNotSolved:
            return []
        unit = getattr(self, 'force_unit', 'N')
        loaded = [f"'{region.name}' with {force:.3g} {unit}" for region, force in zip(self.point_holds, forces)
                  if force > POINT_SHARE * max(load, internal)]
        if not loaded:
            return []
        return [f'{self._label()}: single points carry a force: {", ".join(loaded)}; in all the loads are {load:.3g} '
                f'{unit} and the internal forces {internal:.3g} {unit} (sums over the nodes). The displacement at a '
                'point that carries a force depends on the mesh and grows without limit as it is refined, so the solid '
                'moves too far. Hold a small face or an object there instead, or balance the loads']

    @property
    def runtime_warnings(self) -> list:
        """What the study logs when it appears."""
        return [*self._driven_warnings, *self.point_hold_warnings()]
