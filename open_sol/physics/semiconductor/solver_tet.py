"""drift_diffusion on a tetrahedron mesh: TetDriftDiffusionPhysics, the FEMDriftDiffusionPhysics API over the
box-method TetDriftDiffusionSystem (P1 nodes of the window elements, circumcentric dual). State arrays per element (V,
N, P, phi at the centroid, E / J element vectors with z components); V, N, P, phi_n, phi_p, E_c, E_v rendered nodal
(P1), the rest per element; Cartesian 3D (currents in A, charges in C)."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...fem.diffusion3d import shell_dof_locations
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.mesh3d import plane_slack, sliver_warnings
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from ...solvers.direct_estimates import diffusion_size_issue
from ...solvers.sparse_direct import HOST_FACTOR_BACK_ENDS
from .drift_diffusion import COMPONENTS
from .drift_diffusion_tet import TetDriftDiffusionSystem
from .renderer import SEMICONDUCTOR_3D_FIELD_INFOS, SEMICONDUCTOR_FIELD_INFOS
from .solver_fem import FEMDriftDiffusionPhysics

TET_FIELD_INFOS = {**SEMICONDUCTOR_FIELD_INFOS, **SEMICONDUCTOR_3D_FIELD_INFOS}


def tet_linear_size_issue(back_end, n_nodes):
    """(level, text) of the 3-unknown nodal system of n_nodes P1 nodes on the 'linear' back end, or None: cusolver_qr
    refused (no grid index order); the host factor back ends take the 3D rule (diffusion_size_issue: n^(4/3) fill,
    uncalibrated for drift-diffusion); cuDSS unchecked here (its device estimate guards it). CPU only."""
    if back_end == 'cusolver_qr':
        return 'error', ("the sparse_direct back end 'cusolver_qr' needs a 2D tensor mesh (a grid index order); on "
                         "tetrahedra use Automatic or back_end 'auto' / 'scipy_splu' / cuDSS")
    if back_end not in HOST_FACTOR_BACK_ENDS:
        return None
    return diffusion_size_issue(COMPONENTS * int(n_nodes), dimensions=3, back_end=back_end,
                                unknowns_label='unknowns (3 per mesh node: potential, electrons, holes)')


class TetDriftDiffusionPhysics(FEMDriftDiffusionPhysics):
    """3D stationary drift-diffusion on a fem.domain3d.TetrahedronDomain (box method on the P1 nodes, circumcentric
    dual); the feature API, results and counters of DriftDiffusionPhysics. finalize warns on slivers."""

    dimensions = 3
    _grid_kind = TETRAHEDRON_MESH
    _field_infos = TET_FIELD_INFOS
    _system_class = TetDriftDiffusionSystem
    _negative_cause = 'obtuse tetrahedra whose circumcentres lie outside them, typically at a material interface'

    def prepare(self, domain) -> None:
        if self.axisymmetric:
            raise ValueError(f"drift_diffusion '{self.name}': a tetrahedron mesh is Cartesian 3D (geometry 'planar'), "
                             'not axisymmetric')
        self.finalize_warnings = []
        super().prepare(domain)

    def finalize(self) -> None:
        """FEMDriftDiffusionPhysics.finalize (the 3D size rule) + the sliver warning of the mesh."""
        super().finalize()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def renderer(self):
        return LagrangeSampleRenderer(self, 'semiconductor', self._shown_fields(), lambda: f'solve {self.n_solves}')

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host float64 coefficients) for fem.renderer3d: fem_field."""
        return self.fem_field(component)

    @staticmethod
    def _dof_maps(mesh) -> tuple:
        return lagrange_dofs_3d(mesh, 1), lagrange_dofs_3d(mesh, 0)

    @staticmethod
    def _linear_size_issue(back_end, n_nodes):
        return tet_linear_size_issue(back_end, n_nodes)

    def _shell_locations(self) -> tuple:
        """(ids, (elements, reference)) of the nodes in a PML shell and of their positions clamped into the window."""
        ids, elements, reference = shell_dof_locations(self.full)
        return ids, (elements, reference)

    def _evaluate_nodal(self, values, location):
        elements, reference = location
        return evaluate_lagrange_3d(self.full, values, elements, reference, gradients=False)[0]

    def _element_nodes(self):
        return self.domain.mesh.tets

    def _touched_faces(self, member) -> set:
        """Mirror faces whose window plane holds a `member` node (bool per site; mesh3d.plane_slack)."""
        mesh = self.domain.mesh
        tolerance = plane_slack(mesh.window)
        points = mesh.points[self.system.nodes[np.asarray(member, dtype=bool)]]
        touched = set()
        for face in self.mirror_faces:
            axis = 'xyz'.index(face[0])
            plane = mesh.window[axis + (3 if face.endswith('hi') else 0)]
            if bool((np.abs(points[:, axis] - plane) <= tolerance).any()):
                touched.add(face)
        return touched
