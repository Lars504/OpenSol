"""ElasticFEMSystem: the host float64 vector P1 / P2 elasticity of a solid on a triangle mesh: dofs on the solid window
elements, holds kept on the full-mesh dof ids (nodes, P2 edge nodes), assembly by fem.elasticity, rigid-mode check per
solid region, one factorisation of K_ff per assembly by the 'linear' sparse_direct runtime (through
diffusion_direct.DiffusionDirectSolver, lazily at the first solve), solves, Newton tangent solves (geometric
nonlinearity), reactions and the consistent mass; an elastic PML ring (stretched pencil operators) and the azimuthal
order m >= 1 form (three components, K7). numpy at module level, scipy inside functions."""
import warnings

import numpy as np

from ...core.backend import array_module, sparse_module, to_host
from ...core.solver_base import ResultNotSolved
from ...fem.assembly import pattern_sum
from ...fem.dofs import bloch_prolongation, lagrange_dofs
from ...fem.mesh import side_members
from ...fem.elasticity import (AZIMUTHAL_COMPONENTS, COMPONENTS, assemble_azimuthal_geometric_stiffness,
                               assemble_azimuthal_mass, assemble_azimuthal_stiffness, assemble_elastic_mass,
                               assemble_elastic_stiffness, assemble_geometric_stiffness)
from .pml2d import ring_only_dofs

_RANK_TOLERANCE = 1e-8   # smallest / largest singular value of the held rigid-mode rows of a region
_FACE_AXES = {'x_lo': (0, 0), 'x_hi': (0, 2), 'y_lo': (1, 1), 'y_hi': (1, 3)}   # face -> (coordinate, window index)


def _members(labels, count) -> list:
    """Dof indices per region 0 .. count - 1 of labels (one sort, not a full-length comparison per region: arrays of
    many pillars)."""
    order = np.argsort(labels, kind='stable')
    return np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1])


def factor_text(runtime) -> str:
    """'factor ... MiB of host memory (SuperLU) / device memory (cuDSS) in ... s' of a sparse_direct runtime's last
    factorisation (a cuDSS factor leaves host_bytes 0; also after an 'auto' SuperLU fallback the bytes tell)."""
    if not runtime.host_bytes and runtime.cudss_device_bytes:
        where = f'{runtime.cudss_device_bytes / 2 ** 20:.4g} MiB of device memory (cuDSS)'
    else:
        where = f'{runtime.host_bytes / 2 ** 20:.4g} MiB of host memory'
    return f'factor {where} in {runtime.last_factor_seconds or 0.0:.3g} s'


class DirectElasticSystem:
    """Factor / solve layer of ElasticFEMSystem and ElasticFEMSystem3D: K_ff factorised on demand by the 'linear'
    runtime, Newton tangent factors, static solves and reactions over the flat free mask `free` (c n) and
    fixed_values(); hooks _check_static(), _reaction_mask(dof_mask), _static_matrix() (the real K of static solves: 3D
    with a PML the unstretched shell continuation) and periodic_layout() (the phase-1 cell of the static solves on K_r =
    P^T K P of its masters, the free rigid motions fixed by bloch3d.CellGauge) with _rigid_regions."""

    _release_solution = False   # release_factor also drops the free-dof solution vector (3D: device memory)
    _reaction_components = 2    # components a reaction reports (F_x, F_y; 3D F_z too)
    interface_split = None      # fem.interface_layers.InterfaceSplit of the doubled interface dofs (split_interfaces)
    all_held_allowed = False    # process_steps: a structure without a free dof may be assembled (never solved)
    constant_held = None        # held_values of the constant loads alone (a linear buckling solve with some)
    bloch = None                # bloch3d.BlochCell3D of a periodic cell
    dead_load = None            # the body forces and tractions (c n,) in the next load, set by the solver (None: all)
    _static_cell = None         # (P, bloch3d.CellGauge or None) of its static solves, per assembly
    warn = staticmethod(lambda text: warnings.warn(text, RuntimeWarning, stacklevel=2))   # the solver sets its own
    connectors = ()             # rigid_connector.RigidConnector (add_connector): eliminated by `prolongation`

    def _split_interfaces(self, facets, elements):
        """InterfaceSplit of the interior facets (doubled dofs, sides grouped on the bool element mask `elements`: the
        solid), the held rows extended to the copies; before the first assembly, once."""
        from ...fem.interface_layers import split_interface
        if self.interface_split is not None or self.free is not None:
            raise RuntimeError(f'{self.label()}: interfaces are split once, before the first assembly')
        if self.pml is not None or self.bloch is not None or getattr(self, 'periodic', None) is not None:
            raise ValueError(f'{self.label()}: an interface layer is not available with an elastic PML or periodic '
                             'axes')
        split = split_interface(self.mesh, self.order, facets, elements, label=f'{self.label()}, interface layer')
        if split is None:
            raise ValueError(f'{self.label()}: an interface layer has no facet between two solid elements')
        self.held = np.concatenate([self.held, self.held[split.origin]])
        self.held_values = np.concatenate([self.held_values, self.held_values[split.origin]])
        self.interface_split = split
        return split

    def _check_split_solid(self, solid) -> None:
        """ValueError when the solid elements differ from those the interface sides were grouped on."""
        if not np.array_equal(np.asarray(solid, dtype=bool), self.interface_split.elements):
            raise ValueError(f'{self.label()}: the solid elements changed since the interface layers were built (a '
                             'state-dependent stiffness reaching 0?): their two sides are fixed at the build')

    def _side_dofs(self, dofs, facets, pairs) -> np.ndarray:
        """Sorted full-map dofs on mesh facets as their own solid elements see them (pairs (k, 2): the elements beside
        them): a facet that only ends on an interface names its side there, a facet of the interface both sides."""
        from ...fem.interface_layers import facet_trace_dofs
        present = pairs >= 0
        inside = present & self.interface_split.elements[np.maximum(pairs, 0)]
        inside = np.where(inside.any(axis=1)[:, None], inside, present)   # beside no solid: whatever is there
        ids = [facet_trace_dofs(dofs, facets[inside[:, side]], pairs[inside[:, side], side]).ravel()
               for side in (0, 1) if inside[:, side].any()]
        return np.unique(np.concatenate(ids)) if ids else np.zeros(0, dtype=np.int64)

    def add_connector(self, connector) -> None:
        """Nodes that move as one rigid body (rigid_connector.RigidConnector); the free set changes."""
        self.connectors = (*self.connectors, connector)
        self.operator_dirty = True

    def _place_connectors(self, numbers, points, held) -> None:
        """Connectors on the dof map of this assembly (before the rigid-mode check)."""
        if self.connectors:
            from .rigid_connector import attach_connectors
            attach_connectors(self.connectors, numbers, points, held, self.label())

    def _eliminate_connectors(self) -> None:
        """free without the connector nodes and `prolongation` P: x = P x_r + fixed_values()."""
        if self.connectors:
            from .rigid_connector import connector_prolongation
            self.free, self.prolongation = connector_prolongation(self.connectors, self.free)
            if not self.prolongation.shape[1]:
                raise ValueError(f'{self.label()}: every displacement is held, nothing is solved')

    def _attach_surface_terms(self, dofs, solid) -> None:
        for term in self.surface_terms:
            term.attach(dofs, solid, getattr(self, 'axisymmetric', False))

    def _static_matrix(self):
        """Hook: host real CSR K of the static solves (the operator; 3D with an elastic PML its unstretched twin)."""
        return self.operator

    def _scalar_cell(self):
        """Hook: (phase-1 BlochCell3D of the static solves, held (n, c) on its scalar dofs)."""
        raise NotImplementedError

    def _rigid_regions(self, held, cell):
        """Hook: (member scalar dofs, null basis of the free rigid motions, centre, scale, points) per solid region of
        the periodic `cell` (bloch3d.cell_gauge)."""
        raise NotImplementedError

    def static_gauge(self):
        """bloch3d.CellGauge of a periodic cell's static solves, None when every region is held or without a periodic
        cell."""
        return None if self.bloch is None else self.periodic_layout()[1]

    def periodic_layout(self):
        """(P host real CSR (c n, n_r) over the free dofs, CellGauge or None) of a static solve on a periodic cell,
        built at first use per assembly: phase 1 whatever the phase of the vibration (bloch3d header), forces on a hi
        side join its master. Rigid connectors: their P. None without either."""
        if self.bloch is None:
            return (self.prolongation, None) if self.connectors else None
        if self._static_cell is None:
            self._require_assembled()
            from .bloch3d import cell_gauge
            cell, held = self._scalar_cell()
            columns, prolongation = bloch_prolongation(*cell.vector_masters(self.components), self.free)
            self._static_cell = (prolongation.tocsr(), cell_gauge(self._rigid_regions(held, cell), cell, columns,
                                                                  self.components, self.label(), self.warn))
        return self._static_cell

    def _operator_missing(self) -> bool:
        """No K of an assembly (3D: neither assembled nor deferred; reading `operator` there would assemble it)."""
        return self.operator is None

    def expect_order(self, runtime, prolongation=None, free=None) -> None:
        """The counted elimination order (fem.dissection) of the operator on the free dofs (or on the mask `free`), or
        of x = P x_r, for the SuperLU factorisations of a runtime."""
        from ...fem.dissection import expect_order, free_rows, prolongation_rows
        rows = (prolongation_rows(prolongation) if prolongation is not None
                else free_rows(self.free if free is None else free))
        expect_order(runtime, self.dof_map(), rows, components=self.components, elements=self._solid_elements())

    def cell_order(self, prolongation):
        """The order of expect_order for x = P x_r itself (None: minimum degree)."""
        from ...fem.dissection import elimination_order, prolongation_rows
        return elimination_order(self.dof_map(), prolongation_rows(prolongation), prolongation.shape[1],
                                 components=self.components, elements=self._solid_elements())

    def dof_map(self):
        """Hook: the DofMap of the operator (2D: that of the solid elements)."""
        return self.dofs

    def _solid_elements(self):
        """Hook: bool per mesh element of the operator, None where its map says it."""

    def _require_assembled(self) -> None:
        if self.operator_dirty or self._operator_missing():
            raise RuntimeError(f'{self.label()}: assemble before solve')

    def _check_static(self) -> None:
        """Hook: raise when the system has no static solve (2D: an azimuthal order)."""

    def _reaction_mask(self, dof_mask) -> np.ndarray:
        """Hook: bool (solid dofs, c) of the held dofs of dof_mask a reaction sums over."""
        raise NotImplementedError

    def drop_constant_hold(self, dofs, component) -> None:
        """A support set new values on these dofs (rows of held_values): their constant part in a linear buckling solve
        (constant_held, buckling_loads) is 0 again, unless that part itself is being set."""
        if self.constant_held is not None and self.constant_held is not self.held_values:
            self.constant_held[dofs, component] = 0.0

    def release_factor(self) -> None:
        """Free the linear solver's factor (K_ff or a tangent; cuDSS device memory) before another large factorisation;
        the next solve factorises again (2D keeps the solution vector, so solve_summary still names the factor)."""
        self.linear_solver.release_factor()
        self._factor_released()

    def hand_over_factor(self):
        """The linear solver's K_ff factor (None unless it holds one), detached for a pencil of the same free pattern to
        refactorise as previous= (the caller owns it: releases it when unused); the next solve factorises again. A
        periodic K_r or the unstretched K of a PML continuation is never the pencil's pattern: released."""
        same_pattern = self.periodic_layout() is None and self._static_matrix() is self.operator
        factor = self.linear_solver.detach_factor() if self._factor_holds_operator and same_pattern else None
        if factor is None:
            self.release_factor()   # a tangent or nothing: freed as before
            return None
        self._factor_released()
        return factor

    def _factor_released(self) -> None:
        if self._release_solution:
            self._solution = None
        self._factor_holds_operator = False
        self._tangent_held = False

    def _solve_free(self, rhs) -> np.ndarray:
        """Host float64 K_ff^-1 rhs (free-dof vector), factorising K_ff on the run backend first when needed (the
        'linear' runtime counts it; also after a Newton tangent took the factor)."""
        from ...fem.fixed_pattern import free_restriction
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_DIRECT_BACK_ENDS
        xp = array_module(self.backend)
        if self._solution is None or not self._factor_holds_operator:
            free = np.flatnonzero(self.free)
            # canonical, by the restriction loop; kept, so the modal pencil's K (+ K_sigma) of this pattern takes it (R3)
            reduced = free_restriction(self._static_matrix(), self.free)
            self.runtime.hint_unknowns(reduced.shape[0])   # a cpu 'auto' decides its library before the branch
            if self.runtime.back_end in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS:
                # K_ff is symmetric by construction: planned from the host CSR, only its equilibrated lower triangle
                # goes to the device (no device CSR, index maps or symmetry check: ~60 B per entry of pool); a later
                # K_ff or tangent on this pattern refreshes the plan on the device. MUMPS / PARDISO: the same canonical
                # CSR by its values, no asymmetry check (3D P2: ~0.85 s of a single-threaded scan)
                if not reduced.has_canonical_format:
                    reduced.sum_duplicates()
                self.linear_solver.factorize_host_operator(reduced, symmetric_known=True)
            else:
                self.linear_solver.factorize(sparse_module(self.backend).csr_matrix(reduced))
            self._factor_holds_operator = True
            self._tangent_held = False
            if self._solution is None:
                self._solution = xp.zeros(free.size, dtype=np.float64)
        self.linear_solver.solve(xp.asarray(rhs), self._solution, 'rhs')
        return np.array(to_host(self._solution), dtype=np.float64)

    def solve(self, load) -> None:
        """unknown = K^-1 load on the free dofs with the held values lifted (one back substitution; a periodic cell:
        fixed + P x_r)."""
        self._require_assembled()
        self._check_static()
        load = np.asarray(load, dtype=np.float64)
        fixed = self.fixed_values()
        solution = fixed + self._static_correction(load - self._static_matrix() @ fixed)
        self.unknown = solution.reshape(-1, self.components)
        self.load = load
        self.residual = None
        self.n_solves += 1

    def _homogeneous(self, load) -> np.ndarray:
        """Flat (c n,) K^-1 load with every held dof at 0 on the K factor of the last assembly (not a static solve)."""
        self._require_assembled()
        self._check_static()
        return self._static_correction(np.asarray(load, dtype=np.float64))

    def _static_correction(self, rhs) -> np.ndarray:
        """Flat (c n,) x of K x = rhs with x = 0 on the held dofs: K_ff^-1 rhs_f, or on a periodic cell P x_r with
        K_r x_r = P^T rhs (free rigid motions: bloch3d.CellGauge, ValueError for loads that do not balance)."""
        layout = self.periodic_layout()
        solution = np.zeros(self.free.size)
        if layout is None:
            free = np.flatnonzero(self.free)
            solution[free] = self._solve_free(rhs[free])
            return solution
        prolongation, gauge = layout
        reduced_rhs = np.asarray(prolongation.T @ rhs, dtype=np.float64)
        if gauge is None:
            return prolongation @ self._solve_periodic(prolongation, None, reduced_rhs)
        magnitude = prolongation.T @ np.abs(rhs)   # P is 0 / 1 at phase 1
        dead = magnitude if self.dead_load is None else prolongation.T @ np.abs(self.dead_load)
        reduced_rhs = gauge.balanced(reduced_rhs, magnitude, dead)
        kept = gauge.kept()
        reduced = np.zeros(reduced_rhs.size)
        reduced[kept] = self._solve_periodic(prolongation, kept, reduced_rhs[kept])
        return prolongation @ gauge.centred(reduced)

    def _solve_periodic(self, prolongation, kept, rhs) -> np.ndarray:
        """Host float64 K_r^-1 rhs of the phase-1 cell (K_r = P_k^T K P_k over the kept columns), factorised once per
        assembly by the 'linear' runtime."""
        xp = array_module(self.backend)
        if self._solution is None or not self._factor_holds_operator:
            columns = prolongation if kept is None else prolongation[:, np.flatnonzero(kept)]
            self.expect_order(self.runtime, columns)
            reduced = (columns.T @ self._static_matrix() @ columns).tocsr()
            self.linear_solver.factorize(sparse_module(self.backend).csr_matrix(reduced))
            self._factor_holds_operator = True
            self._tangent_held = False
            self._solution = xp.zeros(reduced.shape[0], dtype=np.float64)
        self.linear_solver.solve(xp.asarray(rhs), self._solution, 'rhs')
        return np.array(to_host(self._solution), dtype=np.float64)

    def _tangent_solution(self, rhs) -> np.ndarray:
        """Host free-dof solution of rhs on the tangent the runtime just factorised (marks the tangent held)."""
        self._factor_holds_operator = False
        self._tangent_held = True
        xp = array_module(self.backend)
        if self._solution is None:
            self._solution = xp.zeros(int(np.count_nonzero(self.free)), dtype=np.float64)
        self.linear_solver.solve(xp.asarray(np.asarray(rhs, dtype=np.float64)), self._solution, 'rhs')
        return np.array(to_host(self._solution), dtype=np.float64)

    def solve_tangent_reduced(self, reduced, rhs) -> np.ndarray:
        """Host free-dof solution x of T_ff x = rhs for the host canonical free-free tangent CSR of the fem tangent
        assembler (handed to the factor as it is: no slicing, no device round trip)."""
        self._require_assembled()
        self._check_static()
        n_free = int(np.count_nonzero(self.free))
        if reduced.shape != (n_free, n_free):
            raise ValueError(f'{self.label()}: reduced tangent of shape {reduced.shape}, expected ({n_free}, {n_free})')
        # host direct: a value refresh of the kept analysis, checked by the solve right after (no probe solves)
        self.linear_solver.factorize_host_operator(reduced, symmetric_known=True, defer_check=True)
        return self._tangent_solution(rhs)

    def solve_last_tangent(self, rhs) -> np.ndarray:
        """Host free-dof solution on the tangent factor of the latest tangent solve (modified Newton: one back
        substitution); the caller guarantees no other factorisation on the runtime since."""
        if self.operator_dirty or self._operator_missing() or self._solution is None or not self._tangent_held:
            raise RuntimeError(f'{self.label()}: no tangent factor to reuse (solve_tangent_reduced first)')
        xp = array_module(self.backend)
        self.linear_solver.solve(xp.asarray(np.asarray(rhs, dtype=np.float64)), self._solution, 'rhs')
        return np.array(to_host(self._solution), dtype=np.float64)

    def accept_solution(self, displacement, load, residual=None) -> None:
        """Take a static solution solved outside the K factor (a nonlinear Newton solve, the 3D piezoelectric coupled
        solve): unknown = displacement (n, c), the kept load (c n,), residual f_int - f_ext (c n,) for the reactions
        (None = K u - f); one more static solve."""
        self._require_assembled()
        self.unknown = np.asarray(displacement, dtype=np.float64).reshape(-1, self.components)
        self.load = np.asarray(load, dtype=np.float64)
        self.residual = None if residual is None else np.asarray(residual, dtype=np.float64).reshape(-1)
        self.n_solves += 1

    def force_sizes(self) -> tuple:
        """(sum over the nodes of |f_ext|, of |f_int|) of the last static solve (thermal loads count as f_ext of a
        linear solve)."""
        if self.load is None:
            raise ResultNotSolved(f'{self.label()}: forces need a static solve first')
        internal = (self._static_matrix() @ self.unknown.reshape(-1) if self.residual is None
                    else self.residual + self.load)
        return tuple(float(np.linalg.norm(np.asarray(vector).reshape(-1, self.components), axis=1).sum())
                     for vector in (self.load, internal))

    def reaction(self, dof_mask) -> tuple:
        """(F_x, F_y[, F_z]): sum of K u - f (a nonlinear solve: of its residual f_int - f_ext, the nominal force) over
        the held dofs of dof_mask in the last static solve (the force the support exerts on the solid)."""
        if self.load is None:
            raise ResultNotSolved(f'{self.label()}: reactions need a static solve first')
        residual = (self._static_matrix() @ self.unknown.reshape(-1) - self.load if self.residual is None
                    else self.residual).reshape(-1, self.components)
        totals = np.where(self._reaction_mask(dof_mask), residual, 0.0).sum(axis=0)
        return tuple(float(value) for value in totals[:self._reaction_components])


class ElasticFEMSystem(DirectElasticSystem):
    """Vector Lagrange elasticity of one TriangleMesh: `held` / `held_values` (n_global, c) on the full-mesh dof ids of
    the order (P1: nodes; P2: nodes, then n_points + edge; c = `components`: 2, or 3 for an azimuthal order m >= 1:
    U_r, U_z, U_phi), the solid dof map `dofs` (DofMap of the last assembly), `operator` K (host real CSR, c dof +
    component; with a PML ring the ring as an unstretched elastic continuation: the static prestress state), `free`
    (bool over the vector dofs), `prolongation` (m = 1 axis ties u_phi = -u_r or rigid connectors: CSR x = P x_r over
    the free dofs and the free connector motions, else None), `unknown` (host (n_dofs, c) of the last solve or shown
    mode). K_ff is factorised by the first solve after an
    assembly (an eigenfrequency or frequency-response study never factorises K alone). `pml` (fem.pml.PMLStretch, set
    by the caller) stretches the pencil operators (stiffness(stretched=True), mass, geometric_stiffness; the caller's
    viscoelastic group and mixed u-p terms through stretch_arguments). `periodic`
    ((periodic_x, periodic_y), (k_x, k_y)) set by the caller makes every assembly build `bloch` (bloch2d BlochCell3D of
    the solid map) and the rigid-mode check periodic."""

    def __init__(self, mesh, order, axisymmetric, label, linear_solver=None, backend='cpu', azimuthal_order=0):
        from ...solvers.diffusion_direct import DiffusionDirectSolver
        from ...solvers.sparse_direct import SparseDirectSolver
        if order not in (1, 2):
            raise ValueError(f'ElasticFEMSystem: order must be 1 or 2, got {order!r}')
        azimuthal_order = int(azimuthal_order)
        if azimuthal_order < 0 or (azimuthal_order and not axisymmetric):
            raise ValueError(f'ElasticFEMSystem: an azimuthal order (got {azimuthal_order}) needs >= 0 and, above 0, '
                             'an axisymmetric solid')
        if linear_solver is None:   # scripts: the triangles Automatic (host SuperLU)
            linear_solver = SparseDirectSolver(backend=backend)
        if not isinstance(linear_solver, SparseDirectSolver):
            raise ValueError(f'{label()}: a solid on a triangle mesh solves with the sparse_direct linear solver, got '
                             f'{type(linear_solver).__name__}: assign Automatic or a sparse_direct node')
        if linear_solver.backend != backend:
            raise ValueError(f'{label()}: the linear solver runs on the {linear_solver.backend} backend, the mesh on the '
                             f'{backend} one')
        self.runtime = linear_solver
        self.linear_solver = DiffusionDirectSolver(linear_solver)   # PCGSolver protocol: factorize / solve
        self.linear_solver.label = label
        self.backend = backend
        self.mesh = mesh
        self.order = int(order)
        self.axisymmetric = bool(axisymmetric)
        self.azimuthal_order = azimuthal_order
        self.components = AZIMUTHAL_COMPONENTS if azimuthal_order else COMPONENTS
        self.label = label                       # () -> "solid mechanics 'solid'"
        self.full_dofs = lagrange_dofs(mesh, self.order)   # every element: display / state numbering
        self.n_global = self.full_dofs.n_dofs
        self.held = np.zeros((self.n_global, self.components), dtype=bool)
        self.held_values = np.zeros((self.n_global, self.components))
        self.surface_terms = []                  # interface_terms.SurfaceTerm: springs to ground, interface layers
        self.dofs = None
        self.operator = None
        self.free = None
        self.prolongation = None
        self.unknown = None
        self.load = None                         # full load vector (c n_dofs) of the last static solve
        self.residual = None                     # f_int - f_ext (c n_dofs) of a nonlinear static solve: its reactions
        self.pml = None                         # fem.pml.PMLStretch of an elastic PML ring (set by the caller)
        self.periodic = None                     # ((periodic_x, periodic_y), (k_x, k_y)) of a Bloch cell (caller)
        self.bloch = None                        # bloch3d.BlochCell3D of the solid map of the last assembly
        self._axis_ties = None                   # full-mesh ids of the m = 1 axis nodes (u_phi = -u_r there)
        self._solution = None                    # run-backend free-dof solution; None = nothing factorised
        self._factor_holds_operator = False      # the linear solver's factor is K_ff (not a Newton tangent)
        self._tangent_held = False               # the linear solver holds the factor of the last solve_tangent_reduced
        self.operator_dirty = True
        self.n_solves = 0                        # static solves (coupling revision counter)
        self.rigid_motions_allowed = False       # free body (modes about a target > 0, frequency response): counted
        self.n_rigid_motions = 0                 # free rigid motions of the last assembly (rigid_motions_allowed only)
        self.bodies = None                       # bloch3d.PeriodicBodies of the last assembly of a Bloch cell
        x0, y0, x1, y1 = mesh.window
        self._window = (x0, y0, x1, y1)
        self._tolerance = 1e-9 * max(x1 - x0, y1 - y0)

    # ---- interfaces ----
    def split_interfaces(self, facets, elements) -> None:
        """Double the dofs along interior mesh edges between two elements of the solid (bool mask `elements`), copies
        last in the full map (fem.interface_layers); before any hold is applied (a hold taken before holds every
        side)."""
        from ...fem.interface_layers import split_dof_map
        if self.azimuthal_order:
            raise ValueError(f'{self.label()}: an interface layer needs azimuthal_order 0')
        split = self._split_interfaces(facets, elements)
        full = split_dof_map(self.full_dofs, split)
        if full.n_dofs != split.n_dofs or not np.array_equal(full.global_ids, np.arange(split.n_dofs)):
            raise RuntimeError(f'{self.label()}: the split full map is not numbered by its global ids')
        self.full_dofs, self.n_global = full, full.n_dofs

    # ---- geometry of holds and loads ----
    def global_ids_of_edges(self, edges) -> np.ndarray:
        """Sorted full-mesh dof ids on mesh edges (their nodes, P2 also the edge node); with interface layers the sides
        their solid elements use."""
        edges = np.asarray(edges, dtype=np.int64)
        if self.interface_split is not None:
            return self._side_dofs(self.full_dofs, edges, self.mesh.edge_elements[edges].astype(np.int64))
        ids = [self.mesh.edges[edges].ravel().astype(np.int64)]
        if self.order == 2:
            ids.append(self.mesh.n_points + edges)
        return np.unique(np.concatenate(ids))

    def global_ids_of_elements(self, element_mask) -> np.ndarray:
        """Sorted full-mesh dof ids of the elements under a host bool mask (n_elements,)."""
        elements = np.flatnonzero(element_mask)
        if self.interface_split is not None:   # the elements' own side
            return np.unique(self.full_dofs.element_dofs[elements])
        ids = [self.mesh.triangles[elements].ravel().astype(np.int64)]
        if self.order == 2:
            ids.append(self.mesh.n_points + self.mesh.element_edges[elements].ravel().astype(np.int64))
        return np.unique(np.concatenate(ids))

    def face_edges(self, face) -> np.ndarray:
        """Mesh edges on an outer face of the physical window (both nodes on its line, an adjacent window element):
        the window edge also when a PML layer ring surrounds it."""
        if face not in _FACE_AXES:
            raise ValueError(f"unknown face {face!r}; expected one of {', '.join(_FACE_AXES)}")
        axis, index = _FACE_AXES[face]
        line = self._window[index]
        other_low, other_high = self._window[1 - axis], self._window[3 - axis]
        tolerance = self._tolerance
        points = self.mesh.points
        on_line = ((np.abs(points[:, axis] - line) <= tolerance) & (points[:, 1 - axis] >= other_low - tolerance)
                   & (points[:, 1 - axis] <= other_high + tolerance))
        edges = self.mesh.edges
        candidates = on_line[edges[:, 0]] & on_line[edges[:, 1]]
        first, second = side_members(self.mesh.edge_elements, self.mesh.pml_faces == 0)
        return np.flatnonzero(candidates & (first | second))

    def hold(self, global_ids, u_x=None, u_y=None, u_z=None) -> np.ndarray:
        """Hold u_x and / or u_y [m] (and u_z = U_phi of an azimuthal order m >= 1; ignored with two components; None =
        free) on full-mesh dof ids (later holds win the value); a value is a number or a callable of the (n, 2)
        drawing-plane points [m] of the held dofs (P2 edge nodes on curved edges) returning their (n,) values (a
        rigid rotation, ...); returns the held dof mask (n_global, c)."""
        dof_mask = np.zeros((self.n_global, self.components), dtype=bool)
        global_ids = np.asarray(global_ids, dtype=np.int64)
        points = None
        for component, value in tuple(enumerate((u_x, u_y, u_z)))[:self.components]:
            if value is None:
                continue
            if callable(value):
                if points is None:   # the full map numbers every dof by its global id
                    points = self.full_dofs.dof_points()[global_ids]
                values = np.broadcast_to(np.asarray(value(points), dtype=np.float64), global_ids.shape)
                if not np.all(np.isfinite(values)):
                    raise ValueError(f'{self.label()}: a prescribed displacement {("u_x", "u_y", "u_z")[component]} '
                                     'is not finite at some held node')
            else:
                values = float(value)
            dof_mask[global_ids, component] = True
            self.held_values[global_ids, component] = values
            self.drop_constant_hold(global_ids, component)
        self.held |= dof_mask
        self.operator_dirty = True   # the free set changes
        return dof_mask

    def tie_axis(self, global_ids) -> None:
        """Azimuthal order 1: tie u_phi = -u_r on these full-mesh dof ids (the axis nodes; regularity of the m = 1
        field), applied by `prolongation` at every assembly."""
        if self.azimuthal_order != 1:
            raise ValueError('tie_axis applies to azimuthal order 1 only')
        self._axis_ties = np.unique(np.asarray(global_ids, dtype=np.int64))
        self.operator_dirty = True

    # ---- assembly and solve ----
    def stiffness(self, coefficients, stretched=False):
        """Host CSR K of the solid map from per-element coefficients (fem.elasticity); stretched: the PML ring's
        complex form (pml set), else the real unstretched one."""
        stretch = self.stretch_arguments() if stretched else {}
        if self.azimuthal_order:
            return assemble_azimuthal_stiffness(self.dofs, coefficients, self.azimuthal_order, **stretch)
        return assemble_elastic_stiffness(self.dofs, coefficients, axisymmetric=self.axisymmetric, **stretch)

    def assemble(self, coefficients, solid) -> None:
        """K of the solid elements (host bool (n_elements,)) from per-element coefficients (fem.elasticity), the
        free set (m = 1: the axis ties) and the rigid-mode check (K_ff is factorised by the next solve)."""
        if not solid.any():
            raise ValueError(f'{self.label()}: no element of the physical window has stiffness (youngs_modulus or c11 '
                             '> 0)')
        self.dofs = lagrange_dofs(self.mesh, self.order, elements=solid)
        if self.interface_split is not None:
            from ...fem.interface_layers import split_dof_map
            self._check_split_solid(solid)
            self.dofs = split_dof_map(self.dofs, self.interface_split)
        self._static_cell = None
        self.bloch = self._solid_cell()
        self.operator = self.stiffness(coefficients)
        if self.surface_terms:
            self._attach_surface_terms(self.dofs, np.asarray(solid, dtype=bool))
            self.operator = pattern_sum([self.operator, *(term.matrix() for term in self.surface_terms)])
        held = self.held[self.dofs.global_ids]
        if self.connectors:
            numbers = np.full(self.n_global, -1, dtype=np.int64)
            numbers[self.dofs.global_ids] = np.arange(self.dofs.n_dofs)
            self._place_connectors(numbers, self.dofs.dof_points(), held)
        self._check_rigid_modes(held)
        self.free = ~held.reshape(-1)
        self.prolongation = self._tie_prolongation()
        if not (self.free.any() or self.all_held_allowed):
            raise ValueError(f'{self.label()}: every displacement is held, nothing is solved')
        self._eliminate_connectors()
        self._solution = None
        self._factor_holds_operator = False
        self.unknown = self.fixed_values().reshape(-1, self.components)
        self.operator_dirty = False
        self.expect_order(self.runtime, self.prolongation)

    def _solid_cell(self):
        """The BlochCell3D of `periodic` on the solid map, None without periodic axes."""
        if self.periodic is None:
            return None
        from .bloch2d import triangle_bloch_cell
        try:
            return triangle_bloch_cell(self.full_dofs, *self.periodic).on_solid_map(self.dofs.global_ids)
        except ValueError as exc:
            raise ValueError(f'{self.label()}: {exc}') from None

    def set_bloch_k(self, wavenumbers) -> None:
        """New wavenumbers (k_x, k_y) [rad/m] of the periodic axes: on an assembled cell its phases and the free rigid
        motions (ValueError as the assembly's); K and the static cell (phase 1) stay."""
        self.periodic = (self.periodic[0], wavenumbers)
        if not self.operator_dirty:
            self.bloch = self._solid_cell()
            self._check_rigid_modes(self.held[self.dofs.global_ids])

    def fixed_values(self) -> np.ndarray:
        """Flat (c n_dofs,) held values of the solid dofs and prescribed connector motions (0 on free ones)."""
        ids = self.dofs.global_ids
        values = np.where(self.held[ids], self.held_values[ids], 0.0).reshape(-1)
        for connector in self.connectors:
            connector.add_prescribed(values)
        return values

    def _check_static(self) -> None:
        if self.prolongation is not None and not self.connectors:
            raise RuntimeError(f'{self.label()}: an azimuthal order has no static solve')

    def _scalar_cell(self):
        return self.bloch.at_phase_one(), self.held[self.dofs.global_ids]

    def _rigid_regions(self, held, cell):
        """Per solid region of a planar cell: (members, null basis (3, r) of planar_null_basis, centre, scale, points
        with its pieces moved together)."""
        from .bloch2d import planar_null_basis
        from .bloch3d import periodic_bodies
        if self.surface_terms:
            raise ValueError(f'{self.label()}: springs and interface layers are not available with periodic axes')
        points = self.dofs.dof_points()
        bodies = periodic_bodies(self._regions()[1], cell, points)
        points = points + bodies.offset
        for region, members in enumerate(_members(bodies.body, len(bodies.windings))):
            held_x, held_y = (points[members[held[members, component]]] for component in range(2))
            basis, centre, scale = planar_null_basis(held_x, held_y, len(bodies.windings[region]) > 0,
                                                     points[members].mean(axis=0))
            yield members, basis, centre, scale, points

    def _reaction_mask(self, dof_mask) -> np.ndarray:
        return (np.asarray(dof_mask, dtype=bool) & self.held)[self.dofs.global_ids]

    def solve_homogeneous(self, load) -> np.ndarray:
        """Flat (c n_dofs,) K^-1 load with every held dof at 0 on the factor of the last assembly (generalized plane
        strain unit terms; not a static solve)."""
        return self._homogeneous(load)

    def mass(self, density):
        """Host CSR consistent mass of the solid dofs (density per mesh element [kg/m^3]); with `pml` the ring's part
        weighted by the stretch Jacobian (complex)."""
        stretch = self.stretch_arguments()
        if self.azimuthal_order:
            return assemble_azimuthal_mass(self.dofs, density, **stretch)
        mass = assemble_elastic_mass(self.dofs, density, axisymmetric=self.axisymmetric, **stretch)
        if self.connectors:   # with the point masses they carry
            from .rigid_connector import with_connector_masses
            return with_connector_masses(mass, self.connectors)
        return mass

    def geometric_stiffness(self, stress):
        """Host CSR K_sigma of a fem.elasticity.StressField on the solid map (with `pml` the ring stretched as K; an
        azimuthal order: the order-m form of a prescribed axisymmetric stress)."""
        stretch = self.stretch_arguments()
        if self.azimuthal_order:
            return assemble_azimuthal_geometric_stiffness(self.dofs, stress, self.azimuthal_order, **stretch).tocsr()
        return assemble_geometric_stiffness(self.dofs, stress, axisymmetric=self.axisymmetric, **stretch).tocsr()

    def ring_only_dofs(self) -> np.ndarray:
        """Host bool over the vector dofs: dofs of PML ring elements no window element touches (the PML share of a
        mode)."""
        dofs = self.dofs
        return ring_only_dofs(dofs.element_dofs, dofs.mesh.pml_faces[dofs.elements] == 0, dofs.n_dofs,
                              self.components)

    def solve_summary(self) -> str:
        """One line: free dofs and the factor of the last assembly ('' before one)."""
        if self.free is None:
            return ''
        factor = ('nothing factorised (no static solve)' if self._solution is None else factor_text(self.runtime))
        order = f', azimuthal order {self.azimuthal_order}' if self.azimuthal_order else ''
        ring = f', elastic PML ring ({self.pml.text()})' if self.pml is not None else ''
        return (f"P{self.order} elasticity on {len(self.dofs.elements):,} triangles{order}{ring}: "
                f'{int(self.free.sum()):,} free dofs, {factor}')

    def stretch_arguments(self) -> dict:
        """stretch= / radial_ratio= of the fem.elasticity / fem.mixed_elasticity assemblers ({} without a PML ring):
        every pencil term of the ring takes them (K, mass, K_sigma, loss, viscoelastic groups, mixed blocks)."""
        if self.pml is None:
            return {}
        return {'stretch': self.pml.stretches, 'radial_ratio': self.pml.radial_ratio if self.axisymmetric else None}

    # ---- internals ----
    def _tie_prolongation(self):
        """Azimuthal order 1: CSR P (c n_dofs, n_reduced) over the free dofs with u_phi = -u_r on the tied axis nodes
        (their u_phi taken out of `free`; a held u_r holds u_phi at 0 too); None without ties on the solid map."""
        from scipy.sparse import csr_matrix

        if self._axis_ties is None:
            return None
        ids = self.dofs.global_ids
        positions = np.searchsorted(ids, self._axis_ties)
        inside = positions < ids.size
        positions = positions[inside]
        nodes = positions[ids[positions] == self._axis_ties[inside]]
        if not nodes.size:
            return None
        components = self.components
        radial, azimuthal = components * nodes, components * nodes + 2
        free = self.free.copy()
        tied = free[radial] & free[azimuthal]   # a held u_r or u_phi keeps both at their held 0
        free[azimuthal] = False
        self.free = free
        columns = np.cumsum(free) - 1
        free_rows = np.flatnonzero(free)
        rows = np.concatenate([free_rows, azimuthal[tied]])
        cols = np.concatenate([columns[free_rows], columns[radial[tied]]])
        data = np.concatenate([np.ones(free_rows.size), -np.ones(int(tied.sum()))])
        return csr_matrix((data, (rows, cols)), shape=(free.size, int(free.sum())))

    def _regions(self) -> tuple:
        """(number of solid regions, region (n_dofs,) of each scalar dof): elements joined through shared dofs, bonded
        layers and connectors."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        dofs = self.dofs
        local = dofs.element_dofs
        first = np.broadcast_to(local[:, :1], local.shape).ravel()   # every element dof joined to its first dof
        second = local.ravel()
        if self.surface_terms:
            joined = [term.joined_dofs() for term in self.surface_terms]
            first = np.concatenate([first, *(pair[0] for pair in joined)])
            second = np.concatenate([second, *(pair[1] for pair in joined)])
        for connector in self.connectors:   # joins the regions of its nodes
            first, second = (np.concatenate(parts) for parts in zip((first, second), connector.joined_dofs()))
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, second)),
                           shape=(dofs.n_dofs, dofs.n_dofs))
        return connected_components(graph, directed=False)

    def _check_rigid_modes(self, held):
        """ValueError for a solid region (elements joined through nodes) whose held dofs leave a rigid motion free:
        planar the rank of the (1, 0), (0, 1), (-y, x) rows at its held dofs must be 3, axisymmetric it needs a held
        u_z (u_r strains the hoop); azimuthal order 1: the (U_r, U_z, U_phi) rows of the lateral translation (1, 0, -1)
        and the tilt (z, -r, -z) need rank 2, order >= 2 has no rigid motion. A Bloch cell (`bloch`): regions join
        through periodic partners (`bodies`, bloch3d header); one that continues into its own image cannot rotate and
        keeps no motion where that image has a phase != 1, else its unheld translations. Springs of the surface terms
        support like holds, bonded layers join their two regions. With rigid_motions_allowed the free motions are
        counted in n_rigid_motions."""
        self.n_rigid_motions = 0
        if self.azimuthal_order >= 2:
            return
        dofs = self.dofs
        n_regions, labels = self._regions()
        points = dofs.dof_points()
        self.bodies = bodies = None
        if self.bloch is not None:   # a region continues across its periodic sides
            from .bloch3d import periodic_bodies
            self.bodies = bodies = periodic_bodies(labels, self.bloch, points)
            labels, n_regions, points = bodies.body, len(bodies.windings), points + bodies.offset
        scale = max(self._window[2] - self._window[0], self._window[3] - self._window[1])
        remedy = ('; a free body (free-free) solves only for its vibration modes in an eigenfrequency study with '
                  'target_frequency > 0 (triangle mesh), where its rigid-body modes are dropped, or in a frequency '
                  'response')
        groups = _members(labels, n_regions)
        springs = [rows for rows in (term.support_rows() for term in self.surface_terms) if rows is not None]
        if bodies is not None:
            springs = [(anchor, at + bodies.offset[anchor], along) for anchor, at, along in springs]
        for region, members in enumerate(groups):
            where = self._region_text(points[members])
            if bodies is not None and bodies.locked[region]:
                continue
            if bodies is not None and len(bodies.windings[region]):
                free = [name for component, name in enumerate('xy') if not held[members, component].any()]
                if not free:
                    continue
                if self.rigid_motions_allowed:
                    self.n_rigid_motions += len(free)
                    continue
                raise ValueError(f"{self.label()}: the periodic solid region {where} holds no u_{', u_'.join(free)}, "
                                 f"so with every periodic phase 1 (bloch_k 0) it can slide along {', '.join(free)}: "
                                 'add a support, set a bloch_k != 0, or solve about an eigenfrequency target_frequency '
                                 '> 0, where its rigid modes are dropped')
            if self.azimuthal_order == 1:
                inside = np.zeros(dofs.n_dofs, dtype=bool)
                inside[members] = True
                rank = self._azimuthal_rank(held, inside, points, scale)
                if rank == 2:
                    continue
                if self.rigid_motions_allowed:
                    self.n_rigid_motions += 2 - rank
                    continue
                raise ValueError(f'{self.label()}: the solid region {where} can translate sideways or tilt (azimuthal '
                                 'order 1: hold u_r or u_z at two heights, e.g. a Fixed face or a Fixed (domain) '
                                 f'region){remedy}')
            held_x, held_y = members[held[members, 0]], members[held[members, 1]]   # dof indices
            # points (n, 2) and directions (n, 2) in which springs to ground hold this region
            spring = [(where_at[labels[anchor] == region], along[labels[anchor] == region])
                      for anchor, where_at, along in springs]
            if self.axisymmetric:
                if not held_y.size and not any(np.any(np.abs(along[:, 1]) > _RANK_TOLERANCE) for _, along in spring):
                    if self.rigid_motions_allowed:
                        self.n_rigid_motions += 1
                        continue
                    raise ValueError(f'{self.label()}: the solid region {where} holds no u_z (u_y), so it can slide '
                                     f'along the axis: add a support holding u_y on it{remedy}')
                continue
            guides = [connector for connector in self.connectors
                      if labels[connector.anchor] == region and not connector.free.all()]
            rank = 0
            if guides:
                from .rigid_connector import planar_guided_rank
                rank = planar_guided_rank(points, held_x, held_y, spring, guides, points[members].mean(axis=0), scale,
                                          _RANK_TOLERANCE)
            elif any(len(along) for _, along in spring):
                rank = self._sprung_rank(points, held_x, held_y, spring, scale)
            elif held_x.size or held_y.size:
                held_points = np.concatenate([points[held_x], points[held_y]])
                centre = held_points.mean(axis=0)
                rows = np.zeros((len(held_points), 3))
                n_x = int(held_x.size)
                rows[:n_x, 0] = 1.0
                rows[:n_x, 2] = -(points[held_x, 1] - centre[1]) / scale
                rows[n_x:, 1] = 1.0
                rows[n_x:, 2] = (points[held_y, 0] - centre[0]) / scale
                singular = np.linalg.svd(rows, compute_uv=False)
                rank = int(np.count_nonzero(singular > _RANK_TOLERANCE * singular[0]))
            if rank == 3:
                continue
            if self.rigid_motions_allowed:
                self.n_rigid_motions += 3 - rank
                continue
            if guides:
                raise ValueError(f'{self.label()}: the supports and the prescribed motions of the rigid connectors on '
                                 f'the solid region {where} leave {3 - rank} rigid motion(s) free: prescribe more '
                                 f'components of the connector or add a support{remedy}')
            if any(len(along) for _, along in spring):
                raise ValueError(f'{self.label()}: the springs and supports of the solid region {where} leave '
                                 f'{3 - rank} rigid motion(s) free (a spring holds only along its stiffness): give the '
                                 f'springs a stiffness in the missing direction or add a support{remedy}')
            if not held_x.size or not held_y.size:
                missing = 'x' if not held_x.size else 'y'
                raise ValueError(f'{self.label()}: the solid region {where} holds no u_{missing}, so it can slide '
                                 f'along {missing}: add a support holding u_{missing} on it{remedy}')
            raise ValueError(f'{self.label()}: the supports of the solid region {where} let it rotate (every held '
                             'u_x on one line along x and every held u_y on one line along y, or a single held '
                             f'point): hold u_x at two heights or u_y at two positions{remedy}')

    @staticmethod
    def _sprung_rank(points, held_x, held_y, spring, scale) -> int:
        """Rank of the planar rigid motions (1, 0), (0, 1), (-y, x) seen by the held dofs and by the springs' (points,
        directions): a direction d at x moves d . (t + theta x (x - c))."""
        where = np.concatenate([points[held_x], points[held_y], *(at for at, _ in spring)])
        along = np.concatenate([np.tile([1.0, 0.0], (held_x.size, 1)), np.tile([0.0, 1.0], (held_y.size, 1)),
                                *(direction for _, direction in spring)])
        arm = (where - where.mean(axis=0)) / scale
        rows = np.column_stack([along, along[:, 1] * arm[:, 0] - along[:, 0] * arm[:, 1]])
        singular = np.linalg.svd(rows, compute_uv=False)
        return int(np.count_nonzero(singular > _RANK_TOLERANCE * singular[0]))

    @staticmethod
    def _azimuthal_rank(held, inside, points, scale) -> int:
        """Rank of the m = 1 rigid rows (translation, tilt) at the held (U_r, U_z, U_phi) dofs of a region."""
        held_r, held_z, held_phi = (held[:, component] & inside for component in range(3))
        if not (held_r.any() or held_z.any() or held_phi.any()):
            return 0
        heights = points[:, 1] / scale
        rows = np.concatenate([np.column_stack([np.ones(int(held_r.sum())), heights[held_r]]),
                               np.column_stack([np.zeros(int(held_z.sum())), -points[held_z, 0] / scale]),
                               np.column_stack([-np.ones(int(held_phi.sum())), -heights[held_phi]])])
        singular = np.linalg.svd(rows, compute_uv=False)
        if not singular[0] > 0.0:
            return 0
        return int(np.count_nonzero(singular > _RANK_TOLERANCE * singular[0]))

    @staticmethod
    def _region_text(points):
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        return f'x {x_min:.4g} .. {x_max:.4g} m, y {y_min:.4g} .. {y_max:.4g} m'
