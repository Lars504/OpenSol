"""ElasticFEMSystem3D: the host float64 vector P1 / P2 elasticity of a solid on a tetrahedron mesh (fem.elasticity3d):
holds on the full-mesh dof ids, the active dofs of the solid elements, the 6 x 6 Gram rigid-mode check per solid region,
one factorisation of K_ff per assembly by the 'linear' sparse_direct runtime (through
diffusion_direct.DiffusionDirectSolver, the operator handed over on the run backend), solves, Newton tangent solves
(geometric nonlinearity), reactions and the consistent mass. Static solves of an elastic PML take the shell as an
unstretched clamped elastic continuation (`static_operator`), those of a Bloch cell the phase-1 periodic cell with gauge
pins on its free rigid motions (the relaxed prestress of the pencils). A mesh with curved elements (geometry_order 2)
takes the isoparametric map with P2 displacements; P1 ones keep the straight elements. numpy at module level, scipy
inside functions."""
import math
import time

import numpy as np

from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.assembly import pattern_sum
from ...fem.elasticity3d import COMPONENTS, assemble_elastic_mass_3d, assemble_elastic_stiffness_3d
from ...fem.mesh3d import window_faces
from ...fem.dofs import bloch_prolongation
from .bloch3d import bloch_cell_3d, periodic_bodies
from .pml3d import ring_only_dofs
from .system3d import RIGID_RANK_TOLERANCE, rigid_motion_text
from .system_fem import DirectElasticSystem, factor_text


class ElasticFEMSystem3D(DirectElasticSystem):
    """Vector Lagrange elasticity of one TetrahedronMesh on the full-mesh scalar map `full` (P1 nodes; P2 nodes, then
    n_points + edge): `held` / `held_values` (n_dofs, 3), `operator` K (host CSR, dof 3 d + component), `active` (scalar
    dofs of the solid elements), `free` (bool over the vector dofs), `unknown` (host (n_dofs, 3)). K_ff is factorised
    lazily by the first solve after an assembly. `bloch` (bloch3d.BlochCell3D, set by the caller) makes the rigid-mode
    check periodic; with `rigid_motions_allowed` the free rigid motions are counted (n_rigid_motions), not refused."""

    components = COMPONENTS
    _release_solution = True       # the free-dof solution vector lives on the run backend (device memory)
    _reaction_components = COMPONENTS

    def __init__(self, mesh, order, label, linear_solver=None, backend='cpu'):
        from ...solvers.diffusion_direct import DiffusionDirectSolver
        from ...solvers.pcg import PCGSolver
        from ...solvers.sparse_direct import SparseDirectSolver
        if order not in (1, 2):
            raise ValueError(f'{label()}: element order must be 1 or 2, got {order!r}')
        if linear_solver is None:   # scripts: the tetrahedra Automatic (host SuperLU)
            linear_solver = SparseDirectSolver(backend=backend)
        self.iterative = isinstance(linear_solver, PCGSolver)   # CG with the multigrid of iterative_solid3d
        if not (self.iterative or isinstance(linear_solver, SparseDirectSolver)):
            raise ValueError(f'{label()}: a solid on a tetrahedron mesh solves with the sparse_direct linear solver '
                             f'(or pcg with multigrid), got {type(linear_solver).__name__}: assign Automatic or a '
                             'sparse_direct node')
        if linear_solver.backend != backend:
            raise ValueError(f'{label()}: the linear solver runs on the {linear_solver.backend} backend, the mesh on the '
                             f'{backend} one')
        if self.iterative:
            from ...solvers.elastic_multigrid import ElasticMultigridSolver
            self.runtime = self.linear_solver = ElasticMultigridSolver(linear_solver)
        else:
            self.runtime = linear_solver
            self.linear_solver = DiffusionDirectSolver(linear_solver)   # PCGSolver protocol: factorize / solve
        self.linear_solver.label = label
        self.mesh = mesh
        self.order = int(order)
        self.label = label
        self.backend = backend
        # P2 on the mesh's own P2 map (a straight mesh: the affine elements); a P1 displacement on a curved map would
        # not hold a uniform strain, so linear solids stay on the straight tetrahedra (validation warns)
        self.full = lagrange_dofs_3d(mesh, self.order, geometry_order=2 if self.order == 2 and mesh.curved else 1)
        self.n_dofs = self.full.n_dofs
        self.held = np.zeros((self.n_dofs, COMPONENTS), dtype=bool)
        self.held_values = np.zeros((self.n_dofs, COMPONENTS))
        self.unknown = np.zeros((self.n_dofs, COMPONENTS))
        self.operator = None
        self.surface_terms = []       # interface_terms.SurfaceTerm: springs to ground, interface layers
        self.solid = None
        self.active = None
        self.free = None
        self.load = None              # full load vector (3 n_dofs) of the last static solve
        self.residual = None          # f_int - f_ext (3 n_dofs) of a nonlinear static solve: its reactions
        self.operator_dirty = True
        self.assembly_seconds = {}    # part -> wall s of the last assemble (the physics' finalize note)
        self.n_solves = 0             # static solves (coupling revision counter)
        self._solution = None         # run-backend free-dof solution of the linear solver
        self._factor_holds_operator = False   # the linear solver's factor is K_ff (not a Newton tangent)
        self._tangent_held = False            # the linear solver holds the factor of the last tangent solve
        self._window_faces = {}
        self.bloch = None                    # bloch3d.BlochCell3D of the periodic axes (None: no periodic face)
        self.rigid_motions_allowed = False   # modes about a target > 0 (free body, Bloch cell): rigid motions counted
        self.n_rigid_motions = 0             # free rigid motions of the last assembly (rigid_motions_allowed only)
        self.pml = None                      # pml3d.ElasticPMLShell3D (set by the caller): shell elements stretched
        self._material = None                # (n_elements, 6, 6) of the last assembly (the caller keeps it unchanged)
        self._static_operator = None         # PML: real unstretched K of the static solves (lazy, per assembly)
        self._periodic_static = None         # Bloch: (P, kept) of the phase-1 static cell (lazy, per assembly)
        self.prolongation = None             # rigid connectors: CSR x = P x_r of the last assembly (not Bloch cells)

    # ---- interfaces ----
    def split_interfaces(self, facets, elements) -> None:
        """Double the dofs along interior mesh faces between two elements of the solid (bool mask `elements`), copies
        last in the full map (fem.interface_layers); before any hold is applied (a hold taken before holds every
        side)."""
        from ...fem.interface_layers import split_dof_map_3d
        split = self._split_interfaces(facets, elements)
        self.full = split_dof_map_3d(self.full, split)
        self.n_dofs = self.full.n_dofs
        self.unknown = np.zeros((self.n_dofs, COMPONENTS))

    def dofs_of_faces(self, faces) -> np.ndarray:
        """Sorted scalar dofs on mesh faces; with interface layers the sides their solid elements use."""
        faces = np.asarray(faces, dtype=np.int64)
        if self.interface_split is None:
            return self.full.face_dofs(faces)
        return self._side_dofs(self.full, faces, self.mesh.face_elements[faces].astype(np.int64))

    # ---- geometry of holds and loads ----
    def face_faces(self, face) -> np.ndarray:
        """Int64 mesh faces of the window on an outer face (fem.mesh3d.window_faces, cached)."""
        cached = self._window_faces.get(face)
        if cached is None:
            cached = self._window_faces[face] = window_faces(self.mesh, face)
        return cached

    def hold(self, dof_ids, u_x=None, u_y=None, u_z=None) -> np.ndarray:
        """Hold components [m] (None = free) on full-mesh scalar dof ids (later holds win the value); returns the held
        dof mask (n_dofs, 3)."""
        dof_ids = np.asarray(dof_ids, dtype=np.int64).reshape(-1)
        dof_mask = np.zeros((self.n_dofs, COMPONENTS), dtype=bool)
        for component, value in enumerate((u_x, u_y, u_z)):
            if value is not None:
                dof_mask[dof_ids, component] = True
                self.held_values[dof_ids, component] = float(value)
                self.drop_constant_hold(dof_ids, component)
        self.held |= dof_mask
        self.operator_dirty = True
        return dof_mask

    # ---- assembly and solve ----
    @property
    def operator(self):
        """K (host CSR) of the last assembly; a deferred one (assemble(defer_operator=True)) is assembled here at first
        use (a geometric-nonlinear static solve never reads it: Newton uses the tangent assembler, reactions the
        residual)."""
        if self._operator is None and self._operator_build is not None:
            build, self._operator_build = self._operator_build, None
            started = time.perf_counter()
            self._operator = build()
            self.assembly_seconds['stiffness K'] = time.perf_counter() - started
        return self._operator

    @operator.setter
    def operator(self, value):
        self._operator, self._operator_build = value, None

    def _operator_missing(self) -> bool:
        return self._operator is None and self._operator_build is None

    def assemble(self, material, solid, defer_operator=False) -> None:
        """K of the solid elements (host bool (n_elements,)) from the per-element Voigt stiffness (n_elements, 6, 6),
        the free set and the rigid-mode check (K_ff is factorised by the next solve); with `pml` the shell's solid
        elements stretched (complex symmetric K). defer_operator: K is assembled at the first read of `operator`
        (the caller keeps material unchanged until then)."""
        solid = np.asarray(solid, dtype=bool)
        if not solid.any():
            raise ValueError(f'{self.label()}: no element of the physical window has stiffness (youngs_modulus or '
                             'c11 > 0)')
        full = self.full
        self.solid = solid.copy()
        if self.interface_split is not None:
            self._check_split_solid(solid)
        surface_terms = tuple(self.surface_terms)
        self._attach_surface_terms(full, self.solid)
        self._material = material
        self._static_operator = self._periodic_static = None
        started = time.perf_counter()
        pml, solid_elements = self.pml, self.solid

        def build():
            if pml is None:
                matrix = assemble_elastic_stiffness_3d(full, material, elements=solid_elements).tocsr()
                return pattern_sum([matrix, *(term.matrix() for term in surface_terms)]) if surface_terms else matrix
            if surface_terms:
                raise ValueError(f'{self.label()}: springs and interface layers are not available with an elastic PML')
            window = self.mesh.window_elements()
            # pattern_sum: a scipy `+` would drop entries summing to 0, so the pencils' patterns would follow the values
            return pattern_sum([assemble_elastic_stiffness_3d(full, material, elements=solid_elements & window),
                                assemble_elastic_stiffness_3d(full, material, elements=solid_elements & ~window,
                                                              stretch=pml.stretches)])
        self.operator = None if defer_operator else build()
        if defer_operator:
            self._operator_build = build
        assembled = time.perf_counter()
        active = np.zeros(self.n_dofs, dtype=bool)
        active[full.element_dofs[solid].ravel()] = True
        self.active = active
        if self.bloch is not None:
            self.bloch = self.bloch.between_solid(active)
        if self.connectors:
            self._place_connectors(np.where(active, np.arange(self.n_dofs), -1), full.dof_points(),
                                   self.held & active[:, None])
        self._check_rigid_modes(self.held & active[:, None])
        self.assembly_seconds = ({} if defer_operator else {'stiffness K': assembled - started})
        self.assembly_seconds['rigid-mode check'] = time.perf_counter() - assembled
        free = (active[:, None] & ~self.held).reshape(-1)
        if not (free.any() or self.all_held_allowed):
            raise ValueError(f'{self.label()}: every displacement is held, nothing is solved')
        self.free = free
        self._eliminate_connectors()
        self._solution = None   # factorised by the first solve (an eigenfrequency study never factorises K alone)
        self.unknown = self.fixed_values().reshape(-1, COMPONENTS)
        self.operator_dirty = False

    @property
    def device_tangent(self) -> bool:
        """Newton tangents assembled and factorised on the GPU: the gpu backend with a cuDSS 'linear' back
        end (SuperLU factors on the host, so its tangents stay host) and no curved elements (host assembler)."""
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS
        return (self.backend == 'gpu' and self.runtime.back_end in CUDSS_BACK_ENDS
                and not self.full.isoparametric)

    def solve_tangent_device(self, values, indptr, indices, rhs) -> np.ndarray:
        """Host free-dof solution x of T_ff x = rhs for the free-free tangent as device values on the host canonical
        pattern (indptr, indices) of a device TangentAssembler3D: cuDSS refreshes its factor on the device."""
        self._require_assembled()
        n_free = int(np.count_nonzero(self.free))
        if len(indptr) != n_free + 1:
            raise ValueError(f'{self.label()}: reduced tangent of {len(indptr) - 1} rows, expected {n_free}')
        # the solve right after is the factor's check (a reused plan skips its probe solves)
        self.linear_solver.factorize_device_values(values, indptr, indices, defer_check=True)
        return self._tangent_solution(rhs)

    @property
    def static_operator(self):
        """Host real CSR K of the static solves: the operator, or with an elastic PML the unstretched K of every solid
        element (the shell a clamped elastic continuation; built at first use per assembly)."""
        if self.pml is None:
            return self.operator
        if self._static_operator is None:
            self._require_assembled()
            started = time.perf_counter()
            self._static_operator = assemble_elastic_stiffness_3d(self.full, self._material,
                                                                  elements=self.solid).tocsr()
            self.assembly_seconds['static stiffness (PML continuation)'] = time.perf_counter() - started
        return self._static_operator

    def _static_matrix(self):
        return self.static_operator

    def _solve_free(self, rhs) -> np.ndarray:
        if not self.iterative:
            return super()._solve_free(rhs)
        from .iterative_solid3d import solve_free
        return solve_free(self, rhs)

    def _periodic_layout(self):
        """A Bloch cell (any phase): (P, kept) of the phase-1 periodic static cell (the relaxed prestress is periodic:
        the pencils' phase is that of the vibration, not of the static state), with gauge pins on its free rigid
        motions (built at first use per assembly)."""
        if self.bloch is None:   # rigid connectors: x = P x_r, every column kept
            return (self.prolongation, None) if self.connectors else None
        if self._periodic_static is None:
            self._require_assembled()
            cell = bloch_cell_3d(self.full, self.bloch.periodic, (0.0, 0.0, 0.0)).between_solid(self.active)
            columns, prolongation = bloch_prolongation(*cell.vector_masters(COMPONENTS), self.free)
            kept = np.ones(columns.size, dtype=bool)
            kept[self._gauge_columns(cell, columns)] = False
            self._periodic_static = (prolongation.tocsr(), kept)
        return self._periodic_static

    def _gauge_columns(self, cell, columns) -> np.ndarray:
        """Reduced columns (free vector masters of the phase-1 cell) pinned at 0 to fix the free rigid motions of each
        solid region: per region r of its free motions (null basis of _rigid_regions) chosen among the free master dofs
        of up to 8 extreme nodes by QR with column pivoting on the rigid-motion values there; RuntimeError when they
        cannot fix them."""
        import scipy.linalg
        column_of = np.full(COMPONENTS * self.n_dofs, -1, dtype=np.int64)
        column_of[columns] = np.arange(columns.size)
        pins = []
        for members, null_basis, centroid, scale, points in self._rigid_regions(self.held & self.active[:, None], cell):
            count = null_basis.shape[1]
            if not count:
                continue
            nodes = members[cell.master[members] == members]   # nodes standing for themselves
            coordinates = points[nodes]
            picks = [np.argmin(coordinates, axis=0), np.argmax(coordinates, axis=0),
                     np.array([np.argmin(coordinates.sum(axis=1)), np.argmax(coordinates.sum(axis=1))])]
            candidates = nodes[np.unique(np.concatenate(picks))]
            dofs = (COMPONENTS * candidates[:, None] + np.arange(COMPONENTS)).reshape(-1)
            dofs = dofs[column_of[dofs] >= 0]
            node, component = np.divmod(dofs, COMPONENTS)
            relative = (points[node] - centroid) / scale
            rows = np.zeros((dofs.size, 6))
            rows[np.arange(dofs.size), component] = 1.0
            rows[:, 3:] = np.cross(relative, np.eye(3)[component])
            values = rows @ null_basis   # (dofs, count): the free rigid motions at the candidate dofs
            if dofs.size < count:
                raise RuntimeError(f'{self.label()}: {dofs.size} free master dof(s) for the {count} gauge pins of a '
                                   'free periodic region')
            _, triangle, pivots = scipy.linalg.qr(values.T, mode='economic', pivoting=True)
            diagonal = np.abs(np.diag(triangle))
            if diagonal[count - 1] <= RIGID_RANK_TOLERANCE * diagonal[0]:
                raise RuntimeError(f'{self.label()}: the extreme nodes of a free periodic region do not fix its '
                                   f'{count} free rigid motion(s) (pivot ratio {diagonal[count - 1] / diagonal[0]:.3g})')
            pins.append(column_of[dofs[pivots[:count]]])
        return np.concatenate(pins) if pins else np.zeros(0, dtype=np.int64)

    def fixed_values(self) -> np.ndarray:
        """Flat (3 n_dofs,) held values on the held active dofs and prescribed connector motions, 0 elsewhere."""
        values = np.where(self.held & self.active[:, None], self.held_values, 0.0).reshape(-1)
        for connector in self.connectors:
            connector.add_prescribed(values)
        return values

    def _reaction_mask(self, dof_mask) -> np.ndarray:
        return np.asarray(dof_mask, dtype=bool) & self.held & self.active[:, None]

    def solve_homogeneous(self, load) -> np.ndarray:
        """Host (n_dofs, 3) K^-1 load on the free dofs with every held dof at 0, on the static factor of the last
        assembly (the relaxed initial stress of a frequency response's prestress; PML / Bloch: static_operator / the
        phase-1 cell); not a static solve (n_solves unchanged)."""
        return self._homogeneous(load).reshape(-1, COMPONENTS)

    def mass(self, density):
        """Host CSR consistent mass of the solid elements (density per mesh element [kg/m^3]); with `pml` the shell's
        part weighted by the stretch Jacobian s_x s_y s_z (complex)."""
        if self.pml is None:
            mass = assemble_elastic_mass_3d(self.full, density, elements=self.solid)
            if self.connectors:   # with the point masses they carry
                from .rigid_connector import with_connector_masses
                return with_connector_masses(mass, self.connectors)
            return mass
        window = self.mesh.window_elements()
        density = np.asarray(density, dtype=np.float64)

        def stretched_density(points, elements):
            return density[elements][:, None] * self.pml.jacobian(points)

        # each part on the scalar pattern of its own kept K block pattern (window, stretched shell), then x I3
        shell = assemble_elastic_mass_3d(self.full, stretched_density, elements=self.solid & ~window,
                                         degree=2 * self.order + 2)
        return pattern_sum([assemble_elastic_mass_3d(self.full, density, elements=self.solid & window), shell])

    def shell_only_dofs(self) -> np.ndarray:
        """Host bool over the vector dofs: dofs of shell elements that no window element touches (the PML share of a
        mode)."""
        return ring_only_dofs(self.full.element_dofs, self.mesh.window_elements(), self.n_dofs, COMPONENTS)

    def solve_summary(self) -> str:
        """One line: elements, free dofs and the factor of the last assembly ('' before one)."""
        if self.free is None:
            return ''
        solved = self.linear_solver.summary() if self.iterative else factor_text(self.runtime)
        return (f'P{self.order} elasticity on {int(self.solid.sum()):,} tetrahedra: {int(self.free.sum()):,} free dofs, '
                f'{solved}')

    # ---- rigid-mode check ----
    def _rigid_regions(self, held, bloch):
        """Per solid region (solid elements joined through shared dofs and the periodic partners of bloch): (member
        scalar dofs, null basis (6, r) of its free rigid motions (t, w) at the scaled points (x - centroid) / scale,
        centroid, scale, x (n_dofs, 3): with the pieces of a region moved together across the periodic faces); the
        6 x 6 Gram matrix of the rows (e_a, x~ x e_a) at its held dofs plus w x g = 0 of its windings g (bloch3d header)
        and the rows of springs to ground and of prescribed connector motions (bonded interface layers and rigid
        connectors join regions); r = 0: none free, a region without any support or winding: all 6."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        full = self.full
        local = full.element_dofs[self.solid]
        first = np.broadcast_to(local[:, :1], local.shape).ravel()   # every element dof joined to its first dof
        second = local.ravel()
        if self.surface_terms:
            joined = [term.joined_dofs() for term in self.surface_terms]
            first = np.concatenate([first, *(pair[0] for pair in joined)])
            second = np.concatenate([second, *(pair[1] for pair in joined)])
        for connector in self.connectors:   # joins the regions of its nodes
            first, second = (np.concatenate(parts) for parts in zip((first, second), connector.joined_dofs()))
        springs = [rows for rows in (term.support_rows() for term in self.surface_terms) if rows is not None]
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, second)), shape=(self.n_dofs, self.n_dofs))
        _, labels = connected_components(graph, directed=False)
        points = full.dof_points()
        bodies = None
        if bloch is not None:   # a region continues across its periodic faces
            bodies = periodic_bodies(np.where(self.active, labels, -1), bloch, points)
            labels, points = bodies.body, points + bodies.offset
            springs = [(anchor, at + bodies.offset[anchor], along) for anchor, at, along in springs]
        active = np.flatnonzero(self.active)   # node indices per region (one sort, no full pass per region)
        region_of = labels[active]
        order = np.argsort(region_of, kind='stable')
        boundaries = np.flatnonzero(np.diff(region_of[order])) + 1
        for members in (np.split(active[order], boundaries) if active.size else []):
            node, component = np.nonzero(held[members])
            node = members[node]
            spring = [(at[labels[anchor] == labels[members[0]]], along[labels[anchor] == labels[members[0]]])
                      for anchor, at, along in springs]
            guides = [connector for connector in self.connectors
                      if labels[connector.anchor] == labels[members[0]] and not connector.free.all()]
            position = points[node] if node.size else points[members]
            centroid = position.mean(axis=0)
            scale = float(np.sqrt(np.mean(np.sum((position - centroid) ** 2, axis=1)))) or 1.0
            windings = np.zeros((0, 3)) if bodies is None else bodies.windings[labels[members[0]]]
            if bodies is not None and bodies.locked[labels[members[0]]]:
                yield members, np.zeros((6, 0)), centroid, scale, points
                continue
            if node.size == 0 and not (len(windings) or guides) and not any(len(along) for _, along in spring):
                yield members, np.eye(6), centroid, scale, points
                continue
            relative = (points[node] - centroid) / scale
            rows = np.zeros((node.size, 6))
            rows[np.arange(node.size), component] = 1.0
            rows[:, 3:] = np.cross(relative, np.eye(3)[component])   # u_a = t_a + omega . (x x e_a)
            for winding in windings:   # w x g = 0, comparable weight
                turning = np.cross(np.eye(3), winding / np.linalg.norm(winding)).T
                rows = np.concatenate([rows, math.sqrt(max(node.size, 1)) * np.hstack([np.zeros((3, 3)), turning])])
            if spring:
                rows = np.concatenate([rows, *(np.hstack([along, np.cross((at - centroid) / scale, along)])
                                               for at, along in spring)])
            if guides:   # the prescribed components of rigid connectors
                rows = np.concatenate([rows, *(math.sqrt(max(node.size, 1)) * connector.guide_rows(centroid, scale)
                                               for connector in guides)])
            eigenvalues, eigenvectors = np.linalg.eigh(rows.T @ rows)
            threshold = RIGID_RANK_TOLERANCE * eigenvalues[-1]
            yield members, eigenvectors[:, eigenvalues <= threshold], centroid, scale, points

    def _check_rigid_modes(self, held):
        """ValueError for a solid region (_rigid_regions) whose held dofs and windings leave a rigid motion free. With
        rigid_motions_allowed the free motions are counted in n_rigid_motions instead."""
        self.n_rigid_motions = 0
        bloch = self.bloch
        extent = float(np.max(np.array(self.mesh.window[3:]) - np.array(self.mesh.window[:3])))
        for members, null_basis, centroid, scale, points in self._rigid_regions(held, bloch):
            if not null_basis.shape[1]:
                continue
            if self.rigid_motions_allowed:
                self.n_rigid_motions += null_basis.shape[1]
                continue
            if not held[members].any() and null_basis.shape[1] == 6:
                reason = 'it has no support at all'
            else:
                reason = (f'{null_basis.shape[1]} rigid motion(s) stay free, e.g. '
                          + rigid_motion_text(null_basis, centroid, scale, extent))
            low, high = points[members].min(axis=0), points[members].max(axis=0)
            where = ', '.join(f'{axis} {low[index]:.4g} .. {high[index]:.4g} m' for index, axis in enumerate('xyz'))
            remedy = ('; a Bloch cell with free rigid motions (every periodic phase 1, e.g. k = 0, or a piece that '
                      'does not continue into the neighbouring cells) solves only about an eigenfrequency '
                      'target_frequency > 0, where its rigid modes are dropped' if bloch is not None else
                      '; a free body (free-free) solves only for its vibration modes in an eigenfrequency study with '
                      'target_frequency > 0, where its rigid-body modes are dropped, or in a frequency response')
            raise ValueError(f'{self.label()}: the solid region at {where} (elements with youngs_modulus or c11 > 0 '
                             f'joined through shared nodes) can move as a rigid body, so the solve is singular: '
                             f'{reason}. Hold '
                             'every solid region with Fixed, Roller or Displacement supports or a Fixed (domain) '
                             f'region, e.g. rollers on x_lo, y_lo and z_lo{remedy}.')
