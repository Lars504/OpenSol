"""Heat transfer in fluids on element meshes: FEMHeatFluidPhysics (triangles, planar or axisymmetric) and
FEMHeatFluidPhysics3D (tetrahedra), the FEM heat physics plus the convection rho cp u . grad T of a per-element velocity
by edge-based exponential fitting (or edge upwinding) on P1 Lagrange elements.

Edge-based exponential fitting (Xu and Zikatanov's EAFE in the advective form): every element K couples its nodes i, j
along the edge e = x_j - x_i with the P1 stiffness weight w = -int_K k grad phi_i . grad phi_j (x r axisymmetric) and
the edge Peclet number Pe = rho cp u . e / k_e (k_e = e . k e / |e|^2); row i takes w B(Pe) (T_i - T_j), B the
Bernoulli function of solver_fluid (the tensor scheme's face rule along each edge). The convection rows are the
difference to the stiffness, w (B(Pe) - 1) (T_i - T_j): zero row sums (exact for uniform T, anchoring nothing), and for
uniform u, constant isotropic k and no source exact at the nodes of any mesh (exp(rho cp u . x / k) solves every row,
since the P1 stiffness annihilates linear functions away from Dirichlet nodes and walls parallel to u). Upwind: w +
|w| max(-Pe, 0). Monotone where the stiffness weights are >= 0 (Delaunay triangles, non-obtuse tetrahedra). The rows
join the FEM diffusion operator through FEMDiffusionSystemCommon.extra_operator, so every heat feature works
unchanged; the operator is nonsymmetric: host SuperLU only."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...solvers.diffusion_direct import DiffusionDirectSolver
from ...solvers.sparse_direct import SparseDirectSolver
from .solver_fem import FEMHeatPhysics
from .solver_fem3d import FEMHeatPhysics3D
from .solver_fluid import STABILIZATIONS, bernoulli, velocity_slot_parts


def simplex_gradients(corners) -> tuple:
    """(gradients (m, d + 1, d) of the P1 barycentric functions, measure (m,): area / volume) of straight simplices
    (corners (m, d + 1, d), d = 2 counter-clockwise triangles or 3 tetrahedra; components written out, no per-element
    LAPACK). ValueError for a degenerate element."""
    dimension = corners.shape[2]
    spans = corners[:, 1:, :] - corners[:, :1, :]   # rows e_k = x_k - x_0
    gradients = np.empty(corners.shape[:2] + (dimension,))
    if dimension == 2:
        (a0, a1), (b0, b1) = (spans[:, 0, 0], spans[:, 0, 1]), (spans[:, 1, 0], spans[:, 1, 1])
        determinant = a0 * b1 - a1 * b0
        gradients[:, 1, 0], gradients[:, 1, 1] = b1, -b0
        gradients[:, 2, 0], gradients[:, 2, 1] = -a1, a0
        measure = 0.5 * np.abs(determinant)
    elif dimension == 3:
        a, b, c = spans[:, 0], spans[:, 1], spans[:, 2]
        bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)   # adjugate columns: spans @ adj = det I
        determinant = np.einsum('mi,mi->m', a, bc)
        gradients[:, 1], gradients[:, 2], gradients[:, 3] = bc, ca, ab
        measure = np.abs(determinant) / 6.0
    else:
        raise ValueError(f'simplex_gradients: 2 or 3 dimensions, got {dimension}')
    if not np.all(np.abs(determinant) > 0.0):
        raise ValueError(f'simplex_gradients: {int(np.sum(determinant == 0.0))} degenerate element(s) (zero measure)')
    gradients[:, 1:] /= determinant[:, None, None]
    gradients[:, 0] = -gradients[:, 1:].sum(axis=1)
    return gradients, measure


def edge_convection_blocks(corners, tensor, weight_scale, capacity, velocity, flowing, stabilization) -> tuple:
    """(blocks (m, n, n), largest |edge Peclet number|) of the convection rows of P1 simplices (module docstring):
    corners (m, n, d) [m], tensor (m, d, d) k [W/(m K)], weight_scale (m,) the stiffness weight factor (1 planar / 3D,
    the centroid r axisymmetric), capacity (m,) rho cp [J/(m^3 K)], velocity (m, d) [m/s], flowing (m,) bool.
    ValueError for a flowing element whose k vanishes along one of its edges (its convection would vanish too)."""
    if stabilization not in STABILIZATIONS:
        raise ValueError(f"stabilization must be one of {', '.join(STABILIZATIONS)}, got {stabilization!r}")
    gradients, measure = simplex_gradients(corners)
    count, n_local, dimension = gradients.shape
    flux = np.zeros_like(gradients)   # k grad phi_j
    for a in range(dimension):
        for b in range(dimension):
            flux[:, :, a] += tensor[:, a, b, None] * gradients[:, :, b]
    weight = np.zeros((count, n_local, n_local))   # w_ij = -int k grad phi_i . grad phi_j
    for a in range(dimension):
        weight -= gradients[:, :, a, None] * flux[:, None, :, a]
    weight *= (measure * weight_scale)[:, None, None]
    edges = corners[:, None, :, :] - corners[:, :, None, :]   # (m, i, j, d): x_j - x_i
    off_diagonal = ~np.eye(n_local, dtype=bool)
    length_sq = np.einsum('mijd,mijd->mij', edges, edges)
    directional = np.zeros((count, n_local, n_local))   # e . k e
    for a in range(dimension):
        for b in range(dimension):
            directional += edges[..., a] * tensor[:, a, b, None, None] * edges[..., b]
    advance = np.zeros((count, n_local, n_local))       # rho cp u . e
    for a in range(dimension):
        advance += edges[..., a] * (capacity * velocity[:, a])[:, None, None]
    moving = flowing[:, None, None] & off_diagonal[None] & (advance != 0.0)
    conducting = directional > 0.0
    if np.any(moving & ~conducting):
        bad = int(np.sum(np.any(moving & ~conducting, axis=(1, 2))))
        raise ValueError(f'heat_fluid convection: {bad} flowing element(s) have no conductivity along an edge (k = '
                         '0 there); give the fluid material a thermal conductivity')
    peclet = np.where(moving, advance * length_sq / np.where(conducting, directional, 1.0), 0.0)
    if stabilization == 'exponential_fitting':
        extra = weight * (bernoulli(peclet) - 1.0)
    else:
        extra = np.abs(weight) * np.maximum(-peclet, 0.0)
    extra = np.where(moving, extra, 0.0)
    blocks = -extra
    blocks[:, np.arange(n_local), np.arange(n_local)] = extra.sum(axis=2)
    largest = float(np.max(np.abs(peclet))) if peclet.size else 0.0
    return blocks, largest


class FEMConvectionMixin:
    """The convection of FEMHeatFluidPhysics[3D] over a FEMHeatMixin physics (P1 only): per-element velocity (u per
    axis, float32, run backend) and flowing elements (velocity given there; rho cp > 0 checked at assembly) from the
    velocity feature (set_velocity) or the 'velocity' slot (fluid_heat_fluid_velocity); any change re-assembles (the
    conduction terms are kept), the convection rows built by `_convection_operator` through the system's
    extra_operator."""

    name = 'heat_fluid'
    storage_materials = frozenset()   # the flow carries rho cp T in the steady state too
    slot_names = ('volumetric_power', 'velocity')
    _element_nodes = 'triangles'   # mesh attribute of the element node indices

    def _init_convection(self, domain, stabilization) -> tuple:
        """Checked stabilization, the host SuperLU linear solver (the operator is nonsymmetric) to hand to the FEM
        heat constructor; velocity arrays come with prepare."""
        if stabilization not in STABILIZATIONS:
            raise ValueError(f"stabilization must be one of {', '.join(STABILIZATIONS)}, got {stabilization!r}")
        self.stabilization = stabilization
        self.velocity = None          # per axis (n_elements,) float32 [m/s] (prepare)
        self.velocity_given = None    # (n_elements,) bool: elements whose velocity a feature or the coupling set
        self.largest_peclet = 0.0     # largest |edge Peclet number| of the last assembly
        self.n_convection_builds = 0
        return DiffusionDirectSolver(SparseDirectSolver('scipy_splu', backend=domain.backend.name))

    def _bind_convection(self) -> None:
        """After the FEM heat constructor: the nonsymmetric solver flags and the operator hook (P1 required)."""
        system = self.system
        if system.order != 1:
            raise ValueError(f"heat_fluid '{self.name}': edge-based convection needs linear (P1) elements, got order "
                             f'{system.order}')
        system.linear_solver.symmetric_known = False   # FEMDiffusionSystemCommon vouched for its own terms only
        system.linear_solver.positive_definite = False
        system.extra_operator = self._convection_operator

    @property
    def velocity_axes(self) -> int:
        """Velocity components the 'velocity' slot takes (2 on triangles, 3 on tetrahedra)."""
        return self.domain.mesh.points.shape[1]

    def prepare(self, domain) -> None:
        """FEM heat prepare, then zero velocity arrays (kept across a re-prepare of the same mesh)."""
        super().prepare(domain)
        count = domain.mesh.n_elements
        if self.velocity is None or self.velocity[0].shape != (count,):
            self.velocity = [self.xp.zeros(count, dtype=DTYPE) for _ in range(self.velocity_axes)]
            self.velocity_given = self.xp.zeros(count, dtype=np.bool_)

    def materials_changed(self, names) -> None:
        """FEM heat's rule, plus a re-assembly when rho or cp change (the convection reads rho cp)."""
        super().materials_changed(names)
        if {'rho', 'cp'} & set(names):
            self.system.operator_dirty = True

    def set_velocity(self, mask, components) -> None:
        """Velocity [m/s] on the per-element bool mask: components per axis (numbers or per-element arrays, as
        heat_source Q); a later call wins on its elements."""
        if len(components) != self.velocity_axes:
            raise ValueError(f"heat_fluid '{self.name}': {self.velocity_axes} velocity components needed, got "
                             f'{len(components)}')
        xp = self.xp
        mask = xp.asarray(self.element_mask(mask))
        for axis, value in enumerate(components):
            self.velocity[axis][...] = xp.where(mask, xp.asarray(value, dtype=DTYPE), self.velocity[axis])
        self.velocity_given |= mask
        self.system.operator_dirty = True

    def inject_source(self, name: str, array) -> None:
        """'velocity': one (n_axes + 1, n_elements) array (solver_fluid.velocity_slot_parts) replaces the velocity and
        the flowing elements everywhere; 'volumetric_power' as heat."""
        if name != 'velocity':
            super().inject_source(name, array)
            return
        xp = self.xp
        components, given = velocity_slot_parts(xp, array, self.velocity_axes, self.velocity[0].shape, self.name)
        for axis, value in enumerate(components):
            xp.copyto(self.velocity[axis], value, casting='same_kind')
        xp.copyto(self.velocity_given, given)
        self.system.operator_dirty = True

    def _before_mesh_motion(self) -> None:
        """A moving mesh (set_mesh_displacement, inherited from the FEM diffusion physics) is refused: the convection
        rows read the reference mesh points and the velocity is not relative to the mesh (no ALE term)."""
        raise RuntimeError(f"heat_fluid '{self.name}': a moving mesh is not supported (the edge convection is built on "
                           'the reference mesh and has no mesh-velocity term); moving_mesh_deformation targets heat, '
                           'not heat_fluid')

    def _flow(self) -> tuple:
        """Host (rho cp (m,), velocity (m, d), flowing (m,) bool) of all elements."""
        materials = self.domain.materials
        capacity = (np.asarray(to_host(materials.rho), dtype=np.float64)
                    * np.asarray(to_host(materials.cp), dtype=np.float64))
        velocity = np.stack([np.asarray(to_host(component), dtype=np.float64) for component in self.velocity], axis=1)
        return capacity, velocity, np.asarray(to_host(self.velocity_given), dtype=bool) & (capacity > 0.0)

    def _convection_vector(self):
        capacity, velocity, flowing = self._flow()
        return np.where(flowing[:, None], capacity[:, None] * velocity, 0.0)

    def _convection_operator(self, elements, element_dofs, n_dofs, tensor):
        """Host CSR (n_dofs, n_dofs) of the convection rows of the active elements (every one kept, zeros included,
        so the summed pattern repeats while the active set does)."""
        import scipy.sparse
        mesh = self.domain.mesh
        corners = mesh.points[getattr(mesh, self._element_nodes)[elements]]
        capacity, velocity, flowing = (values[elements] for values in self._flow())
        scale = corners[:, :, 0].mean(axis=1) if getattr(self.system, 'axisymmetric', False) else np.ones(len(elements))
        blocks, self.largest_peclet = edge_convection_blocks(
            corners, np.asarray(tensor, dtype=np.float64)[elements], scale, capacity, velocity, flowing,
            self.stabilization)
        n_local = element_dofs.shape[1]
        rows = np.repeat(element_dofs, n_local, axis=1).ravel()
        columns = np.tile(element_dofs, (1, n_local)).ravel()
        self.n_convection_builds += 1
        return scipy.sparse.coo_matrix((blocks.ravel(), (rows, columns)), shape=(n_dofs, n_dofs)).tocsr()

    def work_counters(self) -> dict:
        return dict(self.system.linear_solver.work_counters(), convection_builds=self.n_convection_builds)

    def solve_summary(self) -> str:
        return (f'convection-diffusion on P1 elements (edge {self.stabilization}, host SuperLU), largest edge '
                f'Peclet number {self.largest_peclet:.3g}')


class FEMHeatFluidPhysics(FEMConvectionMixin, FEMHeatPhysics):
    """heat_fluid on a fem.domain.TriangleDomain (planar or axisymmetric (r, z), P1): FEMHeatPhysics plus the
    edge-based convection of a per-element velocity (u_x, u_y; axisymmetric u_r, u_z)."""

    def __init__(self, domain, T0: float = 293.15, time_mode: str = 'stationary', time_step: float = math.inf,
                 axisymmetric: bool = False, stabilization: str = 'exponential_fitting'):
        solver = self._init_convection(domain, stabilization)
        super().__init__(domain, T0=T0, order=1, time_mode=time_mode, time_step=time_step,
                         axisymmetric=axisymmetric, linear_solver=solver)
        self._bind_convection()


class FEMHeatFluidPhysics3D(FEMConvectionMixin, FEMHeatPhysics3D):
    """heat_fluid on a fem.domain3d.TetrahedronDomain (P1): FEMHeatPhysics3D plus the edge-based convection of a
    per-element velocity (u_x, u_y, u_z)."""

    _element_nodes = 'tets'

    def __init__(self, domain, T0: float = 293.15, time_mode: str = 'stationary', time_step: float = math.inf,
                 stabilization: str = 'exponential_fitting'):
        solver = self._init_convection(domain, stabilization)
        super().__init__(domain, T0=T0, order=1, time_mode=time_mode, time_step=time_step, linear_solver=solver)
        self._bind_convection()
