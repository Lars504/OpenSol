"""Coupling transforms of the moving mesh (coupling/definitions_ale.py builds the CouplingTerms): each calls a hook of
its target and returns None (nothing injected into a slot), so the partners are duck-typed:

- SolidDisplacementTransfer (solid_mechanics, nonlinear_solid, their 3D types -> moving_mesh): nodal u_x / u_y (/ u_z)
  (fem_field / lagrange_field, 0 off the solid) -> target.set_coupled_displacement (coupled_x / _y / _z of the mesh
  constraints);
- MeshDeformationTransfer (moving_mesh -> coefficient / general / weak form PDE, electrostatics, electric_currents,
  electric_currents_ac, electric_currents_transient, heat): nodal_displacement() -> target.set_mesh_displacement (the
  target re-assembles on the deformed elements);
- MaxwellStressTraction (coefficient_form_pde -> solid_mechanics, nonlinear_solid; triangles): the electrostatic
  traction of the potential u on the interface between the PDE's solved elements and the rest ->
  target.set_coupled_traction;
- ElectrostaticForceTraction (electrostatics -> the same solids): the Maxwell stress of the
  electrostatics physics on the facets between the solid's elements and the solved non-solid elements ->
  target.set_coupled_traction.

All partners share one mesh (no mesh transfer)."""
import numpy as np

from ...core.constants import EPS0
from ...fem.elements import lagrange_basis, physical_gradients
from ...fem.quadrature import gauss_line
from ...fem.quadrature3d import triangle_face_rule
from ...fem.sampling3d import evaluate_lagrange_3d


def nodal_values(dofs, coefficients, n_points) -> np.ndarray:
    """float64 (n_points,) node values of Lagrange coefficients on a DofMap (0 at nodes the map lacks) or a full-mesh
    DofMap3D (dof d < n_points is node d)."""
    if not hasattr(dofs, 'global_ids'):   # DofMap3D: full-mesh numbering, nodes first
        if dofs.order == 0 or dofs.n_dofs < n_points:
            raise ValueError('nodal_values: a P1 / P2 full-mesh map is needed')
        return np.asarray(coefficients, dtype=np.float64)[:n_points].copy()
    nodes = np.arange(n_points, dtype=np.int64)
    global_ids = dofs.global_ids
    found = np.minimum(np.searchsorted(global_ids, nodes), len(global_ids) - 1)
    hit = global_ids[found] == nodes
    values = np.zeros(n_points)
    values[hit] = np.asarray(coefficients, dtype=np.float64)[found[hit]]
    return values


def mesh_cells(mesh) -> np.ndarray:
    """Element node array of a mesh: tets (tetrahedra) or triangles."""
    return mesh.tets if hasattr(mesh, 'tets') else mesh.triangles


def _same_mesh(first, second) -> bool:
    """True when two meshes are one (the same object, or equal node and element arrays)."""
    if first is second:
        return True
    if hasattr(first, 'tets') != hasattr(second, 'tets'):
        return False
    cells_first, cells_second = mesh_cells(first), mesh_cells(second)
    return (first.points.shape == second.points.shape and cells_first.shape == cells_second.shape
            and np.array_equal(first.points, second.points) and np.array_equal(cells_first, cells_second))


class SolidDisplacementTransfer:
    """Transform of solid_moving_mesh: the solid displacement at every mesh node into the moving mesh."""

    def __init__(self, coupling_name):
        self.coupling_name = coupling_name

    def __call__(self, field, source_solver, target_solver):
        n_points = target_solver.mesh.n_points
        if not _same_mesh(source_solver.domain.mesh, target_solver.mesh):
            raise ValueError(f"coupling '{self.coupling_name}': the solid and the moving mesh must share one mesh")
        tetrahedral = hasattr(target_solver.mesh, 'tets')
        read = source_solver.lagrange_field if tetrahedral else source_solver.fem_field
        components = []
        for name in ('u_x', 'u_y', 'u_z')[:3 if tetrahedral else 2]:
            dofs, coefficients = read(name)
            components.append(nodal_values(dofs, coefficients, n_points))
        target_solver.set_coupled_displacement(*components)
        return None


class MeshDeformationTransfer:
    """Transform of moving_mesh_deformation: the mesh displacement into a physics with set_mesh_displacement
    (the targets of the header; None while zero)."""

    def __init__(self, coupling_name):
        self.coupling_name = coupling_name

    def __call__(self, field, source_solver, target_solver):
        if not _same_mesh(source_solver.mesh, target_solver.domain.mesh):
            raise ValueError(f"coupling '{self.coupling_name}': the moving mesh and its target must share one mesh")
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


def interface_facets(facet_elements, solid, field) -> tuple:
    """(facets (k,), field-side elements (k,)) of the mesh edges / faces with a `solid` element on one side and a
    `field` element that is not solid on the other (bool masks per element; facet_elements rows (first, second or
    -1))."""
    pairs = np.asarray(facet_elements, dtype=np.int64)
    present = pairs >= 0
    safe = np.maximum(pairs, 0)
    is_solid = np.where(present, solid[safe], False)
    is_field = np.where(present, field[safe] & ~solid[safe], False)
    first = is_solid[:, 0] & is_field[:, 1]
    second = is_solid[:, 1] & is_field[:, 0]
    facets = np.flatnonzero(first | second)
    return facets, np.where(first[facets], pairs[facets, 1], pairs[facets, 0])


def _triangle_edge_field(system, edges, elements) -> tuple:
    """(weights (k, q), unit normals (k, q, 2) into `elements`, gradients (k, q, 2)) of the solution of a
    fem.diffusion.FEMDiffusionSystem on mesh edges, evaluated inside the triangles `elements` beside them on the
    system's current (deformed) geometry: Gauss points on the edge chords, the straight-sided map of each element
    (isoparametric P2 elements: their chord map, as coefficient_form_pde's boundary_field)."""
    view, mesh = system.geometry, system.mesh
    order = system.order
    t, rule_weights = gauss_line(2 * order + 2)
    ends = view.points[mesh.edges[edges]]                                     # (k, 2, 2)
    chord = ends[:, 1] - ends[:, 0]
    lengths = np.linalg.norm(chord, axis=1)
    points = ends[:, None, 0, :] + t[None, :, None] * chord[:, None, :]       # (k, q, 2)
    weights = lengths[:, None] * rule_weights[None, :]
    corners = view.points[mesh.triangles[elements]]                           # (k, 3, 2)
    jacobian = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)   # (k, 2, 2)
    determinant = jacobian[:, 0, 0] * jacobian[:, 1, 1] - jacobian[:, 0, 1] * jacobian[:, 1, 0]
    inverse = np.empty_like(jacobian)
    inverse[:, 0, 0] = jacobian[:, 1, 1]
    inverse[:, 1, 1] = jacobian[:, 0, 0]
    inverse[:, 0, 1] = -jacobian[:, 0, 1]
    inverse[:, 1, 0] = -jacobian[:, 1, 0]
    inverse /= determinant[:, None, None]
    reference = np.einsum('kab,kqb->kqa', inverse, points - corners[:, None, 0, :])
    _, reference_gradients = lagrange_basis(order, reference)                 # (k, q, n, 2)
    gradients = physical_gradients(reference_gradients, inverse[:, None, :, :])
    local = system.values[system.full.element_dofs[elements]]                 # (k, n)
    field_gradients = np.einsum('kqna,kn->kqa', gradients, local)
    normal = np.stack([chord[:, 1], -chord[:, 0]], axis=1) / lengths[:, None]
    flip = np.einsum('kd,kd->k', normal, corners.mean(axis=1) - 0.5 * (ends[:, 0] + ends[:, 1])) < 0.0
    normal[flip] *= -1.0                                                       # into the field element
    return weights, np.broadcast_to(normal[:, None, :], points.shape), field_gradients


def _tetrahedron_face_field(system, faces, elements) -> tuple:
    """(weights (k, q), unit normals (k, q, 3) into `elements`, gradients (k, q, 3)) of the solution of a
    fem.diffusion3d.FEMDiffusionSystem3D on mesh faces, evaluated inside the tetrahedra `elements` beside them on the
    system's current (deformed) geometry (its `full` map lives on the view)."""
    full = system.full
    view, mesh = full.mesh, system.mesh
    bary, rule_weights = triangle_face_rule(2 * system.order + 2)
    corners = view.points[mesh.faces[faces]]                                  # (k, 3, 3)
    points = np.einsum('qc,kcd->kqd', bary, corners)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    weights = 0.5 * twice_area[:, None] * rule_weights[None, :]
    normal = cross / twice_area[:, None]
    tet_corners = view.points[mesh.tets[elements]]                            # (k, 4, 3)
    flip = np.einsum('kd,kd->k', normal, tet_corners.mean(axis=1) - corners.mean(axis=1)) < 0.0
    normal[flip] *= -1.0                                                       # into the field element
    spans = tet_corners[:, 1:, :] - tet_corners[:, :1, :]                     # rows x_k - x_0 = columns of J
    # J^-1 rows = (x_2 - x_0) x (x_3 - x_0), ... / det (closed form: no per-element LAPACK)
    adjugate = np.stack([np.cross(spans[:, 1], spans[:, 2]), np.cross(spans[:, 2], spans[:, 0]),
                         np.cross(spans[:, 0], spans[:, 1])], axis=1)
    determinant = np.einsum('mc,mc->m', spans[:, 0], adjugate[:, 0, :])
    inverse = adjugate / determinant[:, None, None]
    reference = np.einsum('kab,kqb->kqa', inverse, points - tet_corners[:, None, 0, :])
    k, q = points.shape[:2]
    _, field_gradients = evaluate_lagrange_3d(full, system.values, np.repeat(elements, q),
                                              reference.reshape(k * q, 3), gradients=True)
    return weights, np.broadcast_to(normal[:, None, :], points.shape), field_gradients.reshape(k, q, 3)


class ElectrostaticForceTraction:
    """Transform of electrostatic_solid_force: with V the potential of an electrostatics physics (FEM, triangles or
    tetrahedra) and D = eps0 eps_dc E, every facet (edge / face) between a solid element of the target and a
    non-solid element the electrostatics solves gets the Maxwell stress traction t = E (D . n) - (E . D) n / 2
    (isotropic: eps (E (E . n) - |E|^2 n / 2)), E = -grad V from the field-side element at the facet's quadrature
    points on the deformed geometry, n the unit normal out of the solid; per facet its total force over the facet's
    reference length / area goes to the solid as a uniform traction (the facet's total force exact). total_force (d,)
    [N/m planar, N in 3D] is the last transfer's sum."""

    def __init__(self, coupling_name):
        self.coupling_name = coupling_name
        self.total_force = None
        self._interface = None   # (solid mask, field mask, facets, field elements) of the last transfer

    def _facets(self, mesh, solid, field) -> tuple:
        kept = self._interface
        if kept is not None and np.array_equal(kept[0], solid) and np.array_equal(kept[1], field):
            return kept[2], kept[3]
        tetrahedral = hasattr(mesh, 'tets')
        facets, elements = interface_facets(mesh.face_elements if tetrahedral else mesh.edge_elements, solid, field)
        if not len(facets):
            raise ValueError(f"coupling '{self.coupling_name}': no {'face' if tetrahedral else 'edge'} between the "
                             "solid's elements and the elements the electrostatics solves outside the solid (the "
                             'medium around the solid needs eps_dc > 0 and no stiffness)')
        self._interface = (solid.copy(), field.copy(), facets, elements)
        return facets, elements

    def __call__(self, field, source_solver, target_solver):
        system = source_solver.system
        mesh = system.mesh
        label = f"coupling '{self.coupling_name}'"
        if not _same_mesh(mesh, target_solver.domain.mesh):
            raise ValueError(f'{label}: the electrostatics and the solid must share one mesh')
        if getattr(source_solver, 'kind', None) != 'electrostatics':
            raise ValueError(f'{label}: the source must be an electrostatics physics')
        if source_solver.axisymmetric:
            raise ValueError(f'{label}: an axisymmetric electrostatics is not supported (planar force per depth)')
        tensor = source_solver.operator_tensor()
        if system.n_solves == 0 or tensor is None:
            raise RuntimeError(f'{label}: the electrostatics has not been solved yet')
        if target_solver.solid_elements is None:   # before the first step of a dynamic solid
            target_solver.assemble_start()
        solid = target_solver.solid_elements
        tetrahedral = hasattr(mesh, 'tets')
        window = np.asarray(source_solver.domain.window_elements(), dtype=bool)
        solved = np.asarray(system.active, dtype=bool) if tetrahedral else system.dofs.element_position >= 0
        facets, elements = self._facets(mesh, np.asarray(solid, dtype=bool) & window, solved)
        if tetrahedral:
            weights, normals, gradients = _tetrahedron_face_field(system, facets, elements)
        else:
            weights, normals, gradients = _triangle_edge_field(system, facets, elements)
        outward = normals          # the helpers' normals point into the field element = out of the solid
        electric = -gradients                                      # (k, q, d)
        flux = np.einsum('kab,kqb->kqa', np.asarray(tensor)[elements], electric)
        normal_flux = np.einsum('kqd,kqd->kq', flux, outward)
        energy = np.einsum('kqd,kqd->kq', electric, flux)
        traction = electric * normal_flux[..., None] - 0.5 * energy[..., None] * outward
        force = np.einsum('kq,kqd->kd', weights, traction)
        if not np.isfinite(force).all():
            raise ValueError(f'{label}: the electrostatic traction is not finite')
        if tetrahedral:
            corners = mesh.points[mesh.faces[facets]]
            measure = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                                           axis=1)
            count = int(mesh.n_faces)
        else:
            ends = mesh.points[mesh.edges[facets]]
            measure = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
            count = len(mesh.edges)
        components = []
        for axis in range(force.shape[1]):
            values = np.zeros(count)
            values[facets] = force[:, axis] / measure
            components.append(values)
        self.total_force = force.sum(axis=0)
        target_solver.set_coupled_traction(facets, *components)
        return None
