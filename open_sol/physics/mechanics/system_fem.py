"""ElasticFEMSystem: the host float64 vector P1 / P2 elasticity of a solid on a triangle mesh: dofs on the solid window
elements, holds kept on the full-mesh dof ids (nodes, P2 edge nodes), assembly by fem.elasticity, rigid-mode check per
solid region, one factorisation of K_ff per assembly by the 'linear' sparse_direct runtime (through
diffusion_direct.DiffusionDirectSolver, lazily at the first solve), solves, Newton tangent solves (geometric
nonlinearity), reactions and the consistent mass; an elastic PML ring (stretched pencil operators) and the azimuthal
order m >= 1 form (three components, K7). numpy at module level, scipy inside functions."""
import numpy as np

from ...core.backend import array_module, sparse_module, to_host
from ...core.solver_base import ResultNotSolved
from ...fem.dofs import bloch_prolongation, lagrange_dofs
from ...fem.mesh import side_members
from ...fem.elasticity import (AZIMUTHAL_COMPONENTS, COMPONENTS, assemble_azimuthal_geometric_stiffness,
                               assemble_azimuthal_mass, assemble_azimuthal_stiffness, assemble_elastic_mass,
                               assemble_elastic_stiffness, assemble_geometric_stiffness)
from .pml2d import ring_only_dofs

_RANK_TOLERANCE = 1e-8   # smallest / largest singular value of the held rigid-mode rows of a region
_FACE_AXES = {'x_lo': (0, 0), 'x_hi': (0, 2), 'y_lo': (1, 1), 'y_hi': (1, 3)}   # face -> (coordinate, window index)


def factor_text(runtime) -> str:
    """'factor ... MiB of host memory (SuperLU) / device memory (cuDSS) in ... s' of a sparse_direct runtime's last
    factorisation (a cuDSS factor leaves host_bytes 0; also after an 'auto' SuperLU fallback the bytes tell)."""
    if not runtime.host_bytes and runtime.cudss_device_bytes:
        where = f'{runtime.cudss_device_bytes / 2 ** 20:.4g} MiB of device memory (cuDSS)'
    else:
        where = f'{runtime.host_bytes / 2 ** 20:.4g} MiB of host memory'
    return f'factor {where} in {runtime.last_factor_seconds or 0.0:.3g} s'


def _solution_part(name, doc):
    """Property of one part of the last solution (DirectElasticSystem): its host array, taken from the reader of a
    solution kept elsewhere (defer_solution) at the first read; writing it drops the reader."""
    stored = f'_{name}'

    def read(self):
        if self._deferred and name in self._deferred:
            setattr(self, stored, self._deferred[name]())   # a reader that raises stays: the next read raises again
            del self._deferred[name]
        return getattr(self, stored)

    def write(self, value):
        if self._deferred:
            self._deferred.pop(name, None)
        setattr(self, stored, value)
    return property(read, write, doc=doc)


class DirectElasticSystem:
    """Factor / solve layer of ElasticFEMSystem and ElasticFEMSystem3D: K_ff factorised on demand by the 'linear'
    runtime, Newton tangent factors, static solves and reactions over the flat free mask `free` (c n) and
    fixed_values(); hooks _check_static(), _reaction_mask(dof_mask), _static_matrix() (the real K of static solves: 3D
    with a PML the unstretched shell continuation) and _periodic_layout() (a phase-1 periodic cell: the static solves
    on K_r = P^T K P of its masters, gauge columns pinned)."""

    _release_solution = False   # release_factor also drops the free-dof solution vector (3D: device memory)
    _reaction_components = 2    # components a reaction reports (F_x, F_y; 3D F_z too)
    # largest |reaction| at the gauge pins of a free periodic cell / max |P^T f|: the loads balance
    GAUGE_BALANCE_TOLERANCE = 1e-6
    _deferred = None   # {part of the last solution: its reader} (defer_solution), None: every part is on the host
    unknown = _solution_part('unknown', 'Host (n, c) displacement of the last solve, accepted solution or shown mode.')
    load = _solution_part('load', 'Host flat (c n,) load of the last static solve; None before one.')
    residual = _solution_part('residual', 'Host flat (c n,) f_int - f_ext of a solution solved outside the K factor '
                                          '(None: K u - f).')

    def _static_matrix(self):
        """Hook: host real CSR K of the static solves (the operator; 3D with an elastic PML its unstretched twin)."""
        return self.operator

    def _periodic_layout(self):
        """Hook: (P host real CSR (c n, n_r) over the free dofs, kept bool (n_r,) or None = every column) of a
        phase-1 periodic static solve (forces on a hi-side dof join its master; columns not kept: the gauge pins of a
        free cell, held at 0); None = no periodic cell."""
        return None

    def _operator_missing(self) -> bool:
        """No K of an assembly (3D: neither assembled nor deferred; reading `operator` there would assemble it)."""
        return self.operator is None

    def _require_assembled(self) -> None:
        if self.operator_dirty or self._operator_missing():
            raise RuntimeError(f'{self.label()}: assemble before solve')

    def _check_static(self) -> None:
        """Hook: raise when the system has no static solve (2D: an azimuthal order)."""

    def _reaction_mask(self, dof_mask) -> np.ndarray:
        """Hook: bool (solid dofs, c) of the held dofs of dof_mask a reaction sums over."""
        raise NotImplementedError

    def release_factor(self) -> None:
        """Free the linear solver's factor (K_ff or a tangent; cuDSS device memory) before another large factorisation;
        the next solve factorises again (2D keeps the solution vector, so solve_summary still names the factor)."""
        self.linear_solver.release_factor()
        self._factor_released()

    def hand_over_factor(self):
        """The linear solver's K_ff factor (None unless it holds one), detached for a pencil of the same free pattern to
        refactorise as previous= (the caller owns it: releases it when unused); the next solve factorises again. A
        periodic K_r or the unstretched K of a PML continuation is never the pencil's pattern: released."""
        same_pattern = self._periodic_layout() is None and self._static_matrix() is self.operator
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
            self.runtime.hint_unknowns(reduced.shape[0])   # a cpu 'auto' decides SuperLU / PARDISO before the branch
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
        K_r x_r = P^T rhs over the kept columns (gauge pins at 0, their reactions checked: _check_gauge)."""
        layout = self._periodic_layout()
        solution = np.zeros(self.free.size)
        if layout is None:
            free = np.flatnonzero(self.free)
            solution[free] = self._solve_free(rhs[free])
            return solution
        prolongation, kept = layout
        reduced_rhs = np.asarray(prolongation.T @ rhs, dtype=np.float64)
        reduced = np.zeros(prolongation.shape[1])
        if kept is None:
            reduced[...] = self._solve_periodic(prolongation, None, reduced_rhs)
        else:
            reduced[kept] = self._solve_periodic(prolongation, kept, reduced_rhs[kept])
            self._check_gauge(prolongation, kept, reduced, reduced_rhs)
        return prolongation @ reduced

    def _solve_periodic(self, prolongation, kept, rhs) -> np.ndarray:
        """Host float64 K_r^-1 rhs of the phase-1 cell (K_r = P_k^T K P_k over the kept columns), factorised once per
        assembly by the 'linear' runtime."""
        xp = array_module(self.backend)
        if self._solution is None or not self._factor_holds_operator:
            columns = prolongation if kept is None else prolongation[:, np.flatnonzero(kept)]
            reduced = (columns.T @ self._static_matrix() @ columns).tocsr()
            self.linear_solver.factorize(sparse_module(self.backend).csr_matrix(reduced))
            self._factor_holds_operator = True
            self._tangent_held = False
            self._solution = xp.zeros(reduced.shape[0], dtype=np.float64)
        self.linear_solver.solve(xp.asarray(rhs), self._solution, 'rhs')
        return np.array(to_host(self._solution), dtype=np.float64)

    def _check_gauge(self, prolongation, kept, reduced, reduced_rhs) -> None:
        """ValueError when the gauge pins of a free periodic cell carry a reaction: the loads have a net resultant
        (or moment about a periodic axis) that no support takes, so the static state does not exist."""
        pinned = ~kept
        if not pinned.any():
            return
        scale = float(np.abs(reduced_rhs).max()) if reduced_rhs.size else 0.0
        if not scale > 0.0:
            return
        reaction = (prolongation.T @ (self._static_matrix() @ (prolongation @ reduced)) - reduced_rhs)[pinned]
        share = float(np.abs(reaction).max()) / scale
        if share > self.GAUGE_BALANCE_TOLERANCE:
            raise ValueError(f'{self.label()}: the loads on the free periodic cell do not balance (net force or '
                             f'moment {share:.3g} of the largest nodal load at the {int(pinned.sum())} gauge pin(s) of '
                             'its free rigid motions): no static state exists. Balance the body forces and tractions '
                             'over the cell, or add supports')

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

    @property
    def device_tangent(self) -> bool:
        """Newton tangents assembled and factorised on the GPU: the gpu backend with a cuDSS 'linear' back
        end (SuperLU factors on the host, so its tangents stay host)."""
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS
        return self.backend == 'gpu' and self.runtime.back_end in CUDSS_BACK_ENDS

    def solve_tangent_device(self, values, indptr, indices, rhs) -> np.ndarray:
        """Host free-dof solution x of T_ff x = rhs for the free-free tangent as device values on the host canonical
        pattern (indptr, indices) of a device tangent assembler: cuDSS refreshes its factor on the device."""
        self._require_assembled()
        self._check_static()
        n_free = int(np.count_nonzero(self.free))
        if len(indptr) != n_free + 1:
            raise ValueError(f'{self.label()}: reduced tangent of {len(indptr) - 1} rows, expected {n_free}')
        # the solve right after is the factor's check (a reused plan skips its probe solves)
        self.linear_solver.factorize_device_values(values, indptr, indices, defer_check=True)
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

    def defer_solution(self, unknown, load, residual) -> None:
        """accept_solution of a solution another object holds (the device integrator of structural dynamics): one
        reader per part, returning the arrays accept_solution takes, called when `unknown`, `load` or `residual` is
        first read. The holder defers again before it changes the state the readers see, or settles first."""
        self._require_assembled()
        self._deferred = {'unknown': lambda: np.asarray(unknown(), dtype=np.float64).reshape(-1, self.components),
                          'load': load, 'residual': residual}
        self.n_solves += 1

    def settle_solution(self) -> None:
        """Read every deferred part now (their holder is about to drop or change the state behind them)."""
        for name in tuple(self._deferred or ()):
            getattr(self, name)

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
    (bool over the vector dofs), `prolongation` (m = 1 axis ties u_phi = -u_r: CSR x = P x_r over the free dofs, else
    None), `unknown` (host (n_dofs, c) of the last solve or shown mode). K_ff is factorised by the first solve after an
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
        self._periodic_p = None                  # its real prolongation of a static solve (trivial phase)
        self._axis_ties = None                   # full-mesh ids of the m = 1 axis nodes (u_phi = -u_r there)
        self._solution = None                    # run-backend free-dof solution; None = nothing factorised
        self._factor_holds_operator = False      # the linear solver's factor is K_ff (not a Newton tangent)
        self._tangent_held = False               # the linear solver holds the factor of the last solve_tangent_reduced
        self.operator_dirty = True
        self.n_solves = 0                        # static solves (coupling revision counter)
        self.rigid_motions_allowed = False       # free body (modes about a target > 0, frequency response): counted
        self.n_rigid_motions = 0                 # free rigid motions of the last assembly (rigid_motions_allowed only)
        x0, y0, x1, y1 = mesh.window
        self._window = (x0, y0, x1, y1)
        self._tolerance = 1e-9 * max(x1 - x0, y1 - y0)

    # ---- geometry of holds and loads ----
    def global_ids_of_edges(self, edges) -> np.ndarray:
        """Sorted full-mesh dof ids on mesh edges (their nodes, P2 also the edge node)."""
        edges = np.asarray(edges, dtype=np.int64)
        ids = [self.mesh.edges[edges].ravel().astype(np.int64)]
        if self.order == 2:
            ids.append(self.mesh.n_points + edges)
        return np.unique(np.concatenate(ids))

    def global_ids_of_elements(self, element_mask) -> np.ndarray:
        """Sorted full-mesh dof ids of the elements under a host bool mask (n_elements,)."""
        elements = np.flatnonzero(element_mask)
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
        self.bloch = None
        self._periodic_p = None
        if self.periodic is not None:
            from .bloch2d import triangle_bloch_cell
            try:
                self.bloch = triangle_bloch_cell(self.dofs, *self.periodic)
            except ValueError as exc:
                raise ValueError(f'{self.label()}: {exc}') from None
        self.operator = self.stiffness(coefficients)
        held = self.held[self.dofs.global_ids]
        self._check_rigid_modes(held)
        self.free = ~held.reshape(-1)
        self.prolongation = self._tie_prolongation()
        if not self.free.any():
            raise ValueError(f'{self.label()}: every displacement is held, nothing is solved')
        self._solution = None
        self._factor_holds_operator = False
        self.unknown = self.fixed_values().reshape(-1, self.components)
        self.operator_dirty = False

    def fixed_values(self) -> np.ndarray:
        """Flat (c n_dofs,) held values of the solid dofs (0 on free ones)."""
        ids = self.dofs.global_ids
        return np.where(self.held[ids], self.held_values[ids], 0.0).reshape(-1)

    def _check_static(self) -> None:
        if self.prolongation is not None:
            raise RuntimeError(f'{self.label()}: an azimuthal order has no static solve')
        if self.bloch is not None and not self.bloch.trivial:
            raise RuntimeError(f'{self.label()}: periodic axes with a bloch_k != 0 (a Bloch phase) have no static '
                               'solve; a plain periodic cell (every bloch_k 0) has')

    def _periodic_layout(self):
        """A plain periodic cell (bloch trivial, _check_static): (P, None), the static solves on K_r = P^T K P of the
        periodic masters (supports required by the rigid-mode check: no gauge)."""
        return None if self.bloch is None else (self._periodic_prolongation(), None)

    def _periodic_prolongation(self):
        """Real host CSR P (c n_dofs, n_r) of a trivial-phase cell over the free dofs (kept until the next assembly)."""
        if self._periodic_p is None:
            self._periodic_p = bloch_prolongation(*self.bloch.vector_masters(self.components), self.free)[1].tocsr()
        return self._periodic_p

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
        return assemble_elastic_mass(self.dofs, density, axisymmetric=self.axisymmetric, **stretch)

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

    def _check_rigid_modes(self, held):
        """ValueError for a solid region (elements joined through nodes) whose held dofs leave a rigid motion free:
        planar the rank of the (1, 0), (0, 1), (-y, x) rows at its held dofs must be 3, axisymmetric it needs a held
        u_z (u_r strains the hoop); azimuthal order 1: the (U_r, U_z, U_phi) rows of the lateral translation (1, 0, -1)
        and the tilt (z, -r, -z) need rank 2, order >= 2 has no rigid motion. A Bloch cell (`bloch`): regions join
        through periodic partners; a wrapping one cannot rotate and keeps no motion at a non-trivial phase, its unheld
        translations at a trivial one. With rigid_motions_allowed the free motions are counted in n_rigid_motions."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        self.n_rigid_motions = 0
        if self.azimuthal_order >= 2:
            return
        dofs = self.dofs
        local = dofs.element_dofs
        first = np.broadcast_to(local[:, :1], local.shape).ravel()   # every element dof joined to its first dof
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, local.ravel())),
                           shape=(dofs.n_dofs, dofs.n_dofs))
        n_regions, labels = connected_components(graph, directed=False)
        wraps = None
        if self.bloch is not None:   # a region continues across its periodic sides
            from .bloch2d import joined_regions, wrapping_regions
            labels = joined_regions(labels, self.bloch.master)
            n_regions = int(labels.max()) + 1
            wraps = wrapping_regions(labels, self.bloch.master)
        points = dofs.dof_points()
        scale = max(self._window[2] - self._window[0], self._window[3] - self._window[1])
        remedy = ('; a free body (free-free) solves only for its vibration modes in an eigenfrequency study with '
                  'target_frequency > 0 (triangle mesh), where its rigid-body modes are dropped, or in a frequency '
                  'response')
        # dof indices per region (one sort, not a full-length comparison per region: arrays of many pillars)
        order = np.argsort(labels, kind='stable')
        groups = np.split(order, np.cumsum(np.bincount(labels, minlength=n_regions))[:-1])
        for region, members in enumerate(groups):
            where = self._region_text(points[members])
            if wraps is not None and wraps[region]:
                if not self.bloch.trivial:
                    continue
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
            if self.axisymmetric:
                if not held_y.size:
                    if self.rigid_motions_allowed:
                        self.n_rigid_motions += 1
                        continue
                    raise ValueError(f'{self.label()}: the solid region {where} holds no u_z (u_y), so it can slide '
                                     f'along the axis: add a support holding u_y on it{remedy}')
                continue
            rank = 0
            if held_x.size or held_y.size:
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
            if not held_x.size or not held_y.size:
                missing = 'x' if not held_x.size else 'y'
                raise ValueError(f'{self.label()}: the solid region {where} holds no u_{missing}, so it can slide '
                                 f'along {missing}: add a support holding u_{missing} on it{remedy}')
            raise ValueError(f'{self.label()}: the supports of the solid region {where} let it rotate (every held '
                             'u_x on one line along x and every held u_y on one line along y, or a single held '
                             f'point): hold u_x at two heights or u_y at two positions{remedy}')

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
