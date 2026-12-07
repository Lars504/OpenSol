"""Coupling transforms of the moving mesh (coupling/definitions_ale.py builds the CouplingTerms): each calls a hook of
its target and returns None (nothing injected into a slot), so the partners are duck-typed:

- SolidDisplacementTransfer (solid_mechanics -> moving_mesh): the solid's nodal u_x / u_y (fem_field, 0 off the solid)
  -> target.set_coupled_displacement (coupled_x / coupled_y of the mesh constraints);
- MeshDeformationTransfer (moving_mesh -> coefficient_form_pde): nodal_displacement() -> target.set_mesh_displacement;
- MaxwellStressTraction (coefficient_form_pde -> solid_mechanics): the electrostatic traction of the potential u on the
  interface between the PDE's solved elements and the rest -> target.set_coupled_traction.

All partners share one triangle mesh (no mesh transfer)."""
import numpy as np

from ...core.constants import EPS0


def nodal_values(dofs, coefficients, n_points) -> np.ndarray:
    """float64 (n_points,) node values of Lagrange coefficients on DofMap dofs (0 at nodes the map lacks)."""
    nodes = np.arange(n_points, dtype=np.int64)
    global_ids = dofs.global_ids
    found = np.minimum(np.searchsorted(global_ids, nodes), len(global_ids) - 1)
    hit = global_ids[found] == nodes
    values = np.zeros(n_points)
    values[hit] = np.asarray(coefficients, dtype=np.float64)[found[hit]]
    return values


def _same_mesh(first, second) -> bool:
    """True when two meshes are one (the same object, or equal node and triangle arrays)."""
    if first is second:
        return True
    return (first.points.shape == second.points.shape and first.triangles.shape == second.triangles.shape
            and np.array_equal(first.points, second.points) and np.array_equal(first.triangles, second.triangles))


class SolidDisplacementTransfer:
    """Transform of solid_moving_mesh: the solid displacement at every mesh node into the moving mesh."""

    def __init__(self, coupling_name):
        self.coupling_name = coupling_name

    def __call__(self, field, source_solver, target_solver):
        n_points = target_solver.mesh.n_points
        if not _same_mesh(source_solver.domain.mesh, target_solver.mesh):
            raise ValueError(f"coupling '{self.coupling_name}': the solid and the moving mesh must share one triangle "
                             'mesh')
        components = []
        for name in ('u_x', 'u_y'):
            dofs, coefficients = source_solver.fem_field(name)
            components.append(nodal_values(dofs, coefficients, n_points))
        target_solver.set_coupled_displacement(*components)
        return None


class MeshDeformationTransfer:
    """Transform of moving_mesh_deformation: the mesh displacement into a coefficient_form_pde (None while zero)."""

    def __init__(self, coupling_name):
        self.coupling_name = coupling_name

    def __call__(self, field, source_solver, target_solver):
        if not _same_mesh(source_solver.mesh, target_solver.mesh):
            raise ValueError(f"coupling '{self.coupling_name}': the moving mesh and the PDE must share one mesh")
        displacement = source_solver.nodal_displacement()
        target_solver.set_mesh_displacement(displacement if displacement.any() else None)
        return None


class MaxwellStressTraction:
    """Transform of pde_solid_electrostatic_force: with u the electric potential [V] of a medium of relative
    permittivity eps_r, the traction on the solid side of every interface edge (two elements, exactly one solved by the
    PDE) is t = eps0 eps_r (E (E . n) - |E|^2 n / 2), E = -grad u at the edge's quadrature points on the deformed
    geometry, n the unit normal out of the solid (into the PDE's domain); per edge its force over the edge's reference
    length goes to the solid (a constant traction per edge: the edge's total force exact). total_force (2,) [N/m] is
    the last transfer's sum."""

    def __init__(self, coupling_name, relative_permittivity, variable):
        self.coupling_name = coupling_name
        self.permittivity = EPS0 * float(relative_permittivity)
        self.variable = int(variable)
        self.edges = None
        self.total_force = np.zeros(2)

    def _interface_edges(self, pde):
        mesh = pde.mesh
        pairs = mesh.edge_elements
        two_sided = (pairs >= 0).all(axis=1)
        active = pde.space.active
        solved = np.where(pairs >= 0, active[np.maximum(pairs, 0)], False)
        edges = np.flatnonzero(two_sided & (solved.sum(axis=1) == 1))
        if not len(edges):
            raise ValueError(f"coupling '{self.coupling_name}': no interface edge between the elements solved by "
                             f"'{pde.name}' and the others (the PDE must not cover the solid)")
        return edges

    def __call__(self, field, source_solver, target_solver):
        if not _same_mesh(source_solver.mesh, target_solver.domain.mesh):
            raise ValueError(f"coupling '{self.coupling_name}': the PDE and the solid must share one triangle mesh")
        if self.edges is None:
            self.edges = self._interface_edges(source_solver)
        edges, _, weights, normals, _, gradients = source_solver.boundary_field(self.edges, self.variable)
        electric = -gradients                                   # (k, q, 2)
        outward = -normals                                      # out of the solid, into the PDE domain
        normal_part = np.einsum('kqd,kqd->kq', electric, outward)
        squared = np.einsum('kqd,kqd->kq', electric, electric)
        traction = self.permittivity * (electric * normal_part[..., None] - 0.5 * squared[..., None] * outward)
        force = np.einsum('kq,kqd->kd', weights, traction)    # N/m per edge (per unit depth)
        mesh = target_solver.domain.mesh
        ends = mesh.points[mesh.edges[edges]]
        lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        traction_x = np.zeros(len(mesh.edges))
        traction_y = np.zeros(len(mesh.edges))
        traction_x[edges] = force[:, 0] / lengths
        traction_y[edges] = force[:, 1] / lengths
        if not (np.isfinite(traction_x).all() and np.isfinite(traction_y).all()):
            raise ValueError(f"coupling '{self.coupling_name}': the electrostatic traction is not finite")
        self.total_force = force.sum(axis=0)
        target_solver.set_coupled_traction(edges, traction_x, traction_y)
        return None
