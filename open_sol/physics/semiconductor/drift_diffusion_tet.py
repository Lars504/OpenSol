"""Drift-diffusion on a tetrahedron mesh: TetDriftDiffusionSystem, the box method on the P1 nodes of the window
elements with the circumcentric dual of each element (fem.voronoi3d: signed facet area / edge length x the element's
eps or mobility, Scharfetter-Gummel along the edge; control volumes = the signed dual shares). Everything else
(statistics, recombination, contacts, gates, element-based field generation, outputs) is FEMDriftDiffusionSystem's.
Host numpy float64."""
# Sign policy (no clipping): a node whose dual volume is <= 0, or whose semiconductor share is <= 0 while it touches a
# semiconductor element, is refused at set_inputs (ValueError: the continuity rows would divide by it); negative
# summed Poisson / carrier coefficients are counted (negative_faces) and the physics warns once. The builtin Kuhn
# split has no negative piece; swept prisms are fine on a per-material Delaunay footprint; gmsh meshes may be obtuse.
import numpy as np

from ...core.constants import EPS0
from ...fem.elements3d import LOCAL_EDGES
from ...fem.mesh3d import span_adjugate
from ...fem.voronoi3d import dual_edge_weights, dual_node_volumes, p1_gradients_3d
from .drift_diffusion_fem import FEMDriftDiffusionSystem

_WEIGHTED_EDGE_RTOL = 1e-9   # |w| above this x the element's largest |w|: the edge carries flux
_OFF_AXIS_TOLERANCE = 1e-12  # 1 - max_c t_c^2 above this: the edge is not along x, y or z


class TetDriftDiffusionSystem(FEMDriftDiffusionSystem):
    """Drift-diffusion on the nodes of the window elements of a fem TetrahedronMesh (mesh3d): sites = those nodes,
    faces = mesh edges of window elements; doping / contacts / gates per element; outputs nodal and per element
    (x, y, z components). Cartesian only (currents in A, charges in C)."""

    _corners = 4
    _local_edge_nodes = LOCAL_EDGES
    _axes = 'xyz'

    def __init__(self, mesh, label, tolerance=1e-8, max_newton_iterations=50, max_bias_step=0.1, axisymmetric=False,
                 linear_solver=None):
        if axisymmetric:
            raise ValueError(f'{label()}: a tetrahedron mesh is Cartesian 3D, not axisymmetric')
        super().__init__(mesh, label, tolerance, max_newton_iterations, max_bias_step, False, linear_solver)
        self._facets = None   # _element_facets

    @staticmethod
    def _window_corners(mesh) -> tuple:
        """(window element indices, their (m, 4) ascending mesh nodes): elements whose centroid lies in the window."""
        elements = np.flatnonzero(mesh.window_elements())
        return elements, mesh.tets[elements]

    def _build_geometry(self):
        """FEMDriftDiffusionSystem._build_geometry on tetrahedra: unit_weights = the dual facet area / edge length per
        LOCAL_EDGES edge, lumped = the signed dual shares, the P1 gradients and the (m, 3, 6) least-squares edge map
        (3 x 3 normal matrices inverted by their adjugate, no per-matrix LAPACK)."""
        mesh, elements = self.mesh, self.elements
        self.unit_weights = dual_edge_weights(mesh, elements)
        self.lumped = dual_node_volumes(mesh, elements, weights=self.unit_weights)
        self.gradients, _ = p1_gradients_3d(mesh, elements)
        tangents = self.face_tangent[self.element_faces]   # (m, 6, 3)
        determinant, adjugate = span_adjugate(np.einsum('mkc,mkd->mcd', tangents, tangents))
        self._tangent_solve = np.einsum('mcd,mkd->mck', adjugate / determinant[:, None, None], tangents)
        # anisotropic eps: eps_e = t . diag(eps) . t per edge, exact only when no weighted edge of an element with
        # unequal components is off-axis (_poisson_weights refuses that: model_check)
        self._edge_axis_squares = tangents * tangents     # (m, 6, 3)
        magnitude = np.abs(self.unit_weights)
        weighted = magnitude > _WEIGHTED_EDGE_RTOL * magnitude.max(axis=1, keepdims=True)
        off_axis = 1.0 - self._edge_axis_squares.max(axis=2) > _OFF_AXIS_TOLERANCE
        self._oblique_flux = (weighted & off_axis).any(axis=1)   # bool per window element

    def _poisson_weights(self, values):
        """(m, 6) Poisson coefficients [F]: eps0 t . diag(eps_xx, eps_yy, eps_zz) . t x the dual weight per edge;
        refused (model_check) when an element with unequal components has a weighted edge off the axes (the dual scheme
        carries only the edge projection of eps)."""
        components = np.stack([values['eps_dc_xx'], values['eps_dc_yy'], values['eps_dc_zz']], axis=1)
        anisotropic = (components != components[:, :1]).any(axis=1)
        refused = anisotropic & self._oblique_flux
        if refused.any():
            self.model_check.refuse(
                f'{self.label()}: {int(refused.sum()):,} tetrahedra with unequal eps_dc_xx / yy / zz have an oblique '
                'edge carrying flux; anisotropic permittivity on tetrahedra needs elements whose weighted edges lie '
                'along x, y or z (the builtin Kuhn mesher)',
                'each edge takes the permittivity along its own direction, so the potential there is only roughly '
                'right and does not converge with the mesh (the error grows with the ratio of the components)')
        return EPS0 * np.einsum('mec,mc->me', self._edge_axis_squares, components) * self.unit_weights

    def _element_facets(self):
        """The triangular faces of the window elements, a third of the area per node (built once)."""
        if self._facets is None:
            sites = np.sort(self.element_sites, axis=1)
            if not np.array_equal(sites, self.element_sites):
                raise RuntimeError(f'{self.label()}: tetrahedra with unsorted nodes')
            corners = [[other for other in range(4) if other != corner] for corner in range(4)]
            triples = sites[:, corners].reshape(-1, 3)
            nodes, facet = np.unique(triples, axis=0, return_inverse=True)
            points = self.mesh.points[self.nodes[nodes]]
            normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            areas = np.repeat(np.linalg.norm(normal, axis=1)[:, None] / 6.0, 3, axis=1)
            self._facets = (facet.reshape(-1, 4), nodes, areas)
        return self._facets

    def set_inputs(self, materials, generation, thermal_voltage):
        """FEMDriftDiffusionSystem.set_inputs after the sign policy (module header): ValueError for a node with dual
        volume <= 0 or with a semiconductor share <= 0 at a semiconductor element."""
        flat = np.flatnonzero(self.cell_area <= 0.0)
        if flat.size:
            raise ValueError(f'{self.label()}: {flat.size:,} mesh node(s) have a dual (box) volume <= 0 (obtuse '
                             f'tetrahedra around them; first at {self.mesh.points[self.nodes[flat[0]]].tolist()} m); '
                             'use the builtin mesher (Kuhn split) or a mesh without slivers and caps')
        semiconductor_elements = np.asarray(materials['n_intrinsic'], dtype=np.float64)[self.elements] > 0.0
        share = self._site_sum(np.where(semiconductor_elements[:, None], self.lumped, 0.0))
        touched = self._site_sum(np.repeat(semiconductor_elements[:, None], self._corners, axis=1)) > 0.0
        empty = np.flatnonzero(touched & (share <= 0.0))
        if empty.size:
            raise ValueError(f'{self.label()}: {empty.size:,} mesh node(s) at semiconductor tetrahedra have a '
                             'semiconductor dual share <= 0 (obtuse tetrahedra at a material interface; first at '
                             f'{self.mesh.points[self.nodes[empty[0]]].tolist()} m); use the builtin mesher or refine '
                             'at the interface')
        super().set_inputs(materials, generation, thermal_voltage)
