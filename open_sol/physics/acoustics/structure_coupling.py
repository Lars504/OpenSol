"""Two-way acoustic-structure interaction of pressure_acoustics (triangles) with a solid_mechanics FEM solid in the
frequency_response study (feature structure_coupling): one monolithic complex symmetric system per frequency of the
solid's free displacements u and the fluid's free pressures p; host numpy (scipy inside functions). Acoustics imports
mechanics, never the reverse: the solid only carries the hook harmonic_coupling (solver_fem) and harmonic_parts()."""
# Interface Gamma: mesh edges between a selected solid element (the feature's domains, also rigid obstacles of the
# fluid) and an active fluid element; n the unit normal out of the solid (into the fluid), per quadrature point (curved
# P2 edges). S[(i, c), j] = int_Gamma N_i n_c phi_j ds (x r axisymmetric: the acoustics' per-radian weight), N the
# solid's Lagrange trace, phi the fluid's, both evaluated on the same edge parameter (fem.elements: lower -> higher
# global node). w = 2 pi axisymmetric (the solid integrates whole rings, fem.elasticity RING), 1 planar (per metre).
#   solid (whole-ring rows):  A_s(omega) u + w S p_tot = f_s      (traction -p_tot n on the solid, p_tot = p + p_b)
#   fluid (per-radian rows):  A_f(omega) p + omega^2 S^T u = b_f   (int phi a_in ds with a_in = -omega^2 u . n)
# The fluid rows x w / omega^2 make the block matrix [[A_s, w S], [w S^T, (w / omega^2) A_f]] complex symmetric (A_s,
# A_f are: exp(+j omega t), losses / PML / impedance included); it is factorised by the acoustics' 'linear' runtime
# (factorize_host symmetric, row_scale R = |diag|^-1/2 with scale_superlu: the solid rows ~ E, the fluid rows ~ 1 /
# (rho omega^2) differ by orders of magnitude). Held solid displacements and held fluid pressures (Dirichlet, background
# offsets) lift into the rhs; the background p_b loads the solid by -w S p_b (the fluid side already carries the rigid
# obstacle flux of p_b through the void source terms of the background preparation). The solid's product row A_s u + w
# S p_tot is handed back as its A x, so its residual (A x - f) holds the support reactions with the fluid traction an
# external load. One solve per frequency serves both physics (whichever the study calls first solves; each takes its
# part once). Periodic cells and sound ports of the fluid (joined_solve header): the same ties with the same Bloch wave
# vector on both sides, P = diag(P_s, P_f), and the port waves on the fluid rows with E / (w / omega^2); the solid's own
# bloch_k is not used. Refused: an azimuthal order m >= 1, the mixed formulation, generalized plane strain, periodic
# axes the fluid does not share, physics drives on the solid, different meshes or geometries, reduced sweeps; plane
# stress unless overridden (core.model_check).
import math
import time

import numpy as np

from ...core.model_check import model_check_of
from ...fem.dissection import dof_sites, expect_order
from ...fem.elements import edge_geometry, edge_reference_points, lagrange_values
from ...fem.quadrature import gauss_line
from ...solvers.cudss_factor import release_factor
from ..mechanics.solver import PLANE_STRAIN, PLANE_STRESS
from ..mechanics.solver_fem import SolidMechanicsFEMPhysics
from .definition_coupling import PLANE_STRESS_CONSEQUENCE
from .joined_solve import PeriodicTies, joined_load, joined_matrix, spread_solution, tied_rows

_PARTS = ('solid', 'fluid')


class StructureCoupling:
    """Runtime of one structure_coupling feature (module header): the solid physics `solid_name` of the simulation's
    live physics mapping is bound at the acoustics' reset_frequency_response (bind), its free / held split and the
    interface matrix S kept while their assemblies stay, one monolithic factor per frequency (the previous one handed on
    as previous: a cuDSS plan reused)."""

    def __init__(self, name, solid_name, members, physics):
        self.name = str(name)
        self.solid_name = str(solid_name)
        self.members = np.asarray(members, dtype=bool)   # the selected solid domains (per mesh element)
        self._physics = physics           # live {name: solver} of the simulation (read at bind)
        self.acoustics = None             # the pressure_acoustics solver (add_structure_coupling)
        self.model_check = None           # ModelCheck of a plane-stress solid (None: the acoustics domain's)
        self.solid = None                 # the bound SolidMechanicsFEMPhysics
        self._interface = None            # (acoustic system, solid dof map, S CSR (solid unknowns x system dofs))
        self._solid_blocks = None         # (key, free, held, [(free x free, free x held, full) per part]) of the solid
        self._coupling_blocks = None      # (key, w S[free_s][:, free_f], w S[free_s] (all fluid columns))
        self._solid_ties = None           # (solid dof map, joined_solve.PeriodicTies of its displacements)
        self._factor = None
        self._cached = None               # {'omega', 'solid', 'fluid', 'pending'} of the last monolithic solve
        self.n_solves = 0                 # monolithic solves (one factorisation each)
        self.factor_seconds = 0.0         # host wall time of the factorisations and solves
        self.n_interface_edges = 0
        self.n_unknowns = 0               # rows of the last monolithic system

    def _label(self) -> str:
        owner = '' if self.acoustics is None else f'{self.acoustics._label()}: '
        return f"{owner}structure_coupling '{self.name}'"

    # --- binding ------------------------------------------------------------
    hook = 'harmonic_coupling'   # the solid's class attribute this coupling sets (transient: transient_coupling)

    def bind(self) -> None:
        """Resolve and check the solid, set its `hook` attribute to this coupling (a stale coupling of the same
        acoustics is replaced; another acoustics' coupling refuses), drop the cached solve and the factor."""
        solid = self._checked_solid()
        current = getattr(solid, self.hook)
        if current is not None and current is not self and getattr(current, 'acoustics', None) is not self.acoustics:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' is already coupled by "
                             f"{current._label()}: one structure_coupling per solid")
        setattr(solid, self.hook, self)
        self.solid = solid
        self._cached = None
        self.release()

    def _checked_solid(self):
        """The solid physics, checked against the acoustics (module header refusals)."""
        solid = self._physics.get(self.solid_name)
        if solid is None:
            raise ValueError(f"{self._label()}: no physics named '{self.solid_name}' in the model")
        if not isinstance(solid, SolidMechanicsFEMPhysics):
            raise ValueError(f"{self._label()}: '{self.solid_name}' is a {type(solid).__name__}, not a solid_mechanics "
                             'physics on triangles')
        acoustics = self.acoustics
        if solid.domain.mesh is not acoustics.mesh:
            raise ValueError(f"{self._label()}: '{self.solid_name}' runs on another mesh: both physics need one mesh")
        if bool(solid.axisymmetric) != bool(acoustics.axisymmetric):
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' and the fluid need the same geometry "
                             '(both planar or both axisymmetric)')
        if solid.azimuthal_order:
            raise ValueError(f'{self._label()}: an azimuthal order m >= 1 of the solid is not coupled (the fluid is '
                             'm = 0)')
        if not solid.axisymmetric and solid.out_of_plane != PLANE_STRAIN:
            text = (f'{self._label()}: a planar solid needs out_of_plane plane_strain (the fluid is per metre of '
                    f'depth), got {solid.out_of_plane}')
            if solid.out_of_plane != PLANE_STRESS:
                raise ValueError(text)
            (self.model_check or model_check_of(acoustics.domain)).refuse(text, PLANE_STRESS_CONSEQUENCE)
        if tuple(solid.periodic) != self._fluid_periodic()[:2]:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' and the fluid need the same periodic "
                             'axes (periodic_x, periodic_y)')
        self._check_sides()
        if solid.physics_drives:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' has physics drives (brillouin_scattering): "
                             'not with a structure coupling')
        return solid

    def _fluid_periodic(self) -> tuple:
        """(x, y, z) periodic flags of the fluid (the transient fluid has none)."""
        return tuple(getattr(self.acoustics, 'periodic_axes', (False, False, False)))

    def _check_sides(self) -> None:
        """ValueError where a periodic side joins the solid to the fluid: their interface would lie on the cell's
        side, where no coupling acts."""
        acoustics = self.acoustics
        if not any(self._fluid_periodic()):
            return
        full = acoustics.full
        solid, fluid = np.zeros(full.n_dofs, dtype=bool), np.zeros(full.n_dofs, dtype=bool)
        solid[full.element_dofs[self.members].ravel()] = True
        fluid[full.element_dofs[np.asarray(acoustics.fluid_elements, dtype=bool)].ravel()] = True
        master = acoustics._bloch_cell((0.0, 0.0, 0.0)[:acoustics.dimensions]).master
        only_solid, only_fluid = solid & ~fluid, fluid & ~solid
        if ((only_solid & only_fluid[master]) | (only_fluid & only_solid[master])).any():
            raise ValueError(f'{self._label()}: the solid on one periodic side meets the fluid on the other: move the '
                             'cell so that both sides cut the structure alike')

    @property
    def periodic_cell(self) -> bool:
        """The coupled solve ties the periodic sides itself (the solid's frequency response of a cell asks)."""
        return any(self._fluid_periodic())

    def release(self) -> None:
        """Drop the monolithic factor (cuDSS / MUMPS / PARDISO memory outside the pools released)."""
        factor, self._factor = self._factor, None
        release_factor(factor)

    # --- the two sides' entries ---------------------------------------------
    def solid_solution(self, omega, load=None, operators=None) -> tuple:
        """SolidMechanicsFEMPhysics.harmonic_coupling hook: (x over every solid unknown, A_s x + w S p_tot) at omega
        [rad/s] (load / operators: the solid's own, the monolithic solve reads them again through harmonic_parts)."""
        return self._take('solid', omega)

    def fluid_solution(self, omega) -> np.ndarray:
        """Complex acoustic system-numbering solution (held values included) at omega [rad/s]."""
        return self._take('fluid', omega)

    def _take(self, part, omega):
        omega = float(omega)
        cached = self._cached
        if cached is None or cached['omega'] != omega or part not in cached['pending']:
            if self.solid is None:
                raise RuntimeError(f'{self._label()}: not bound (the acoustics binds it at reset_frequency_response)')
            cached = self._cached = self._solve(omega)
        cached['pending'].discard(part)
        value = cached[part]
        if not cached['pending']:
            self._cached = None
        return value

    # --- assembly pieces ------------------------------------------------------
    def _interface_matrix(self, system):
        """S (CSR, solid unknowns x acoustic system dofs; module header), kept while the acoustic system and the solid
        dof map stay; ValueError without an interface edge or with an element both solid and fluid."""
        dofs = self.solid.system.dofs
        kept = self._interface
        if kept is not None and kept[0] is system and kept[1] is dofs:
            return kept[2]
        import scipy.sparse
        acoustics, solid = self.acoustics, self.solid
        mesh = acoustics.mesh
        fluid = np.asarray(acoustics.fluid_elements, dtype=bool)
        solid_elements = dofs.element_position >= 0
        overlap = fluid & solid_elements
        if overlap.any():
            raise ValueError(f'{self._label()}: {int(overlap.sum()):,} elements are both fluid (rho, sound_speed > 0, '
                             f"not selected) and stiff elements of '{self.solid_name}': select them in the coupling")
        missing = self.members & ~solid_elements
        if missing.any():
            raise ValueError(f"{self._label()}: {int(missing.sum()):,} selected elements are no elements of the solid "
                             f"'{self.solid_name}' (no stiffness there, or outside its window)")
        pairs = mesh.edge_elements
        first, second = pairs[:, 0], pairs[:, 1]
        inside = second >= 0
        other = np.maximum(second, 0)
        solid_first = self.members[first] & inside & fluid[other]
        solid_second = inside & self.members[other] & fluid[first]
        edges = np.flatnonzero(solid_first | solid_second)
        if not edges.size:
            raise ValueError(f'{self._label()}: the selected solid domains share no edge with the fluid')
        solid_side = np.where(solid_first[edges], first[edges], second[edges])
        fluid_side = np.where(solid_first[edges], second[edges], first[edges])
        axisymmetric = bool(acoustics.axisymmetric)
        geometry_order = max(int(dofs.geometry_order), int(acoustics.full.geometry_order))
        degree = int(solid.system.order) + int(acoustics.order) + 2 + int(axisymmetric)
        t, weights = gauss_line(degree + (2 if geometry_order == 2 else 0))
        points, lengths, tangents = edge_geometry(mesh, edges, t, geometry_order)
        normals = np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1)   # (k, q, 2) unit
        toward = mesh.centroids()[solid_side] - points.mean(axis=1)
        flip = np.einsum('kd,kd->k', toward, normals.mean(axis=1)) > 0.0
        normals[flip] = -normals[flip]                                     # out of the solid, into the fluid
        line = weights[None, :] * lengths
        if axisymmetric:
            line = line * points[..., 0]

        def trace(elements, order):
            local = np.argmax(mesh.element_edges[elements] == edges[:, None], axis=1)
            signs = mesh.edge_signs[elements, local]
            return lagrange_values(order, edge_reference_points(signs, local, t))   # (k, q, n)

        solid_values = trace(solid_side, int(solid.system.order))
        fluid_values = trace(fluid_side, int(acoustics.order))
        components = int(solid.system.components)
        solid_dofs = dofs.element_dofs[dofs.element_position[solid_side]]             # (k, n_s) solid numbering
        full_ids = acoustics.full.element_dofs[fluid_side]                             # (k, n_f) full numbering
        fluid_dofs = np.searchsorted(system.global_ids, full_ids)
        if not np.array_equal(system.global_ids[np.minimum(fluid_dofs, system.global_ids.size - 1)], full_ids):
            raise RuntimeError(f'{self._label()}: an interface fluid dof is not in the acoustic system')
        # (k, c, n_s, n_f) int N_i n_c phi_j ds per edge
        blocks = np.einsum('kqi,kqj,kqc,kq->kcij', solid_values, fluid_values, normals[..., :components], line)
        rows = components * solid_dofs[:, None, :, None] + np.arange(components)[None, :, None, None]
        columns = np.broadcast_to(fluid_dofs[:, None, None, :], blocks.shape)
        rows = np.broadcast_to(rows, blocks.shape)
        n_solid = components * int(dofs.n_dofs)
        matrix = scipy.sparse.coo_matrix((blocks.ravel(), (rows.ravel(), columns.ravel())),
                                         shape=(n_solid, int(system.global_ids.size))).tocsr()
        matrix.sum_duplicates()
        self._interface = (system, dofs, matrix)
        self._coupling_blocks = None
        self.n_interface_edges = int(edges.size)
        return matrix

    def _solid_parts(self, operators, operator) -> tuple:
        """(free int64, held int64, [(coefficient(omega), X_ff, X_fh, X) per part]) of the solid pencil, the blocks
        kept while the operators and the operator stay."""
        key = (operators, operator)
        kept = self._solid_blocks
        if kept is not None and all(old is new for old, new in zip(kept[0], key)):
            return kept[1:]
        if operators.column_map is not None:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' solves on a column map (azimuthal axis "
                             'ties or the mixed formulation): not coupled')
        if operators.pressure is not None:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' uses the mixed u-p formulation: set "
                             'formulation displacement for a structure coupling')
        free_mask = np.asarray(operators.free, dtype=bool)
        free, held = np.flatnonzero(free_mask), np.flatnonzero(~free_mask)
        parts = [(lambda omega: 1.0, operator), (lambda omega: -omega * omega, operators.mass)]
        if operators.loss is not None:
            parts.append((lambda omega: 1j, operators.loss))
        parts += [(term.coefficient, term.matrix) for term in operators.terms]
        blocks = []
        for coefficient, matrix in parts:
            matrix = matrix.tocsr()
            rows = matrix[free]
            blocks.append((coefficient, rows[:, free].tocsr(), rows[:, held].tocsr(), matrix))
        self._solid_blocks = (key, free, held, blocks)
        self._coupling_blocks = None
        return free, held, blocks

    def _coupling(self, interface, solid_free, fluid_free, ring) -> tuple:
        """(w S[free_s][:, free_f], w S[free_s] over every fluid column), kept with the interface and the free sets."""
        key = (interface, solid_free, fluid_free)
        kept = self._coupling_blocks
        if kept is not None and all(old is new for old, new in zip(kept[0], key)):
            return kept[1:]
        rows = (ring * interface[solid_free]).tocsr()
        self._coupling_blocks = (key, rows[:, fluid_free].tocsr(), rows)
        return self._coupling_blocks[1:]

    def _ties(self):
        """PeriodicTies of the solid's displacement unknowns, None without periodic axes; kept with its dof map."""
        if not any(self.solid.periodic):
            return None
        system = self.solid.system
        if self._solid_ties is None or self._solid_ties[0] is not system.dofs:
            from ..mechanics.bloch2d import triangle_bloch_cell
            ties = PeriodicTies(lambda wavenumbers: triangle_bloch_cell(
                system.full_dofs, self.solid.periodic, wavenumbers).on_solid_map(system.dofs.global_ids),
                self.solid.periodic)
            self._solid_ties = (system.dofs, ties.repeated(int(system.components)))
        return self._solid_ties[1]

    def _joined_terms(self, omega, solid_free, solid_held, held_values, scale) -> tuple:
        """(P over [solid free | fluid free] or None, its solid columns or None, border waves or None, the fluid's
        CellTerms state) of periodic cells and sound ports; (None, None, None, None) without any."""
        import scipy.sparse
        cell = self.acoustics._cell_terms
        if cell is None:
            return None, None, None, None
        state, ties = cell.at(omega), self._ties()
        prolongation = columns = waves = None
        if ties is not None:
            free = np.zeros(ties.master.size, dtype=bool)
            free[solid_free] = True
            columns, solid_part, phase = ties.prolongation(state['wave_vector'], free)
            ties.check_held(solid_held, held_values[solid_held], phase, self._label())
            prolongation = scipy.sparse.block_diag([solid_part, state['prolongation']], format='csr')
        if state['waves'] is not None:
            vectors, compliance = state['waves']
            above = scipy.sparse.csr_matrix((solid_free.size, vectors.shape[1]))
            waves = scipy.sparse.vstack([above, vectors], format='csr'), compliance / scale
        return prolongation, columns, waves, state

    def _expect_order(self, runtime, solid_free, system, columns, state, n_rows) -> None:
        """The counted elimination order (fem.dissection) of the block system for a runtime's SuperLU: the solid
        unknowns solid_free, then the free pressures of the acoustic `system`, tied dofs as one (columns: the solid's
        tie columns), the border of the ports last."""
        solid, fluid = self.solid.system, self.acoustics.full
        dofs = solid.dof_map()
        n_solid = solid.components * dofs.n_dofs
        rows = np.full(n_solid + fluid.n_dofs, -1, dtype=np.int64)
        ties, cell = self._ties(), self.acoustics._cell_terms
        rows[:n_solid] = tied_rows(n_solid, solid_free, columns, None if ties is None else ties.master)
        pressures = tied_rows(system.global_ids.size, system.pencil.free, None if state is None else state['columns'],
                              None if cell is None or cell.ties is None else cell.ties.master)
        pressures[pressures >= 0] += solid_free.size if columns is None else columns.size
        rows[n_solid + system.global_ids] = pressures
        sites = np.concatenate([np.repeat(dof_sites(dofs), solid.components), dof_sites(fluid)])
        expect_order(runtime, max(dofs, fluid, key=lambda one: one.order), rows, n_rows=n_rows, site_of_dof=sites,
                     elements=np.ones(fluid.mesh.n_elements, dtype=bool))

    # --- the monolithic solve -------------------------------------------------
    def _solve(self, omega) -> dict:
        """One monolithic factorisation and solve at omega [rad/s] (module header) -> the cache entry."""
        import scipy.sparse
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{self._label()}: a coupled solve needs an angular frequency > 0, got {omega!r}')
        acoustics, solid = self.acoustics, self.solid
        system, background = acoustics.coupled_inputs(omega)
        system.ensure_assembled()
        pencil = system.pencil
        load_s, operators, held_values, operator = solid.harmonic_parts()
        solid_free, solid_held, parts = self._solid_parts(operators, operator)
        interface = self._interface_matrix(system)
        if interface.shape[0] != load_s.size:
            raise RuntimeError(f'{self._label()}: the interface has {interface.shape[0]} solid rows, the solid '
                               f'{load_s.size} unknowns')
        ring = 2.0 * math.pi if acoustics.axisymmetric else 1.0
        scale = ring / (omega * omega)
        coupling_free, coupling_rows = self._coupling(interface, solid_free, pencil.free, ring)
        coefficients = [complex(coefficient(omega)) for coefficient, *_ in parts]
        solid_block = sum(c * free_free for c, (_, free_free, _, _) in zip(coefficients, parts))
        held_solid = held_values[solid_held]
        rhs_solid = load_s[solid_free].astype(np.complex128)
        if np.any(held_solid != 0.0):
            for c, (_, _, free_held, _) in zip(coefficients, parts):
                rhs_solid -= c * (free_held @ held_solid)
        # fluid: the pencil's free block and lift, plus the loss frequency terms (fem.harmonic solve)
        fluid_held = np.asarray(system.fixed_value, dtype=np.complex128)
        fluid_block = pencil.reduced(omega)
        load_f = system.load_vector()
        extra_matrix, extra_load = system.frequency_terms(omega)
        if extra_load is not None:
            load_f = load_f + extra_load
        rhs_fluid = np.array(load_f[pencil.free], dtype=np.complex128)
        if extra_matrix is not None:
            extra_rows = extra_matrix.tocsr()[pencil.free]
            fluid_block = fluid_block + extra_rows[:, pencil.free]
        if pencil.fixed.size and np.any(fluid_held != 0.0):
            lift = pencil.coupling(omega) @ fluid_held
            if extra_matrix is not None:
                lift = lift + extra_rows[:, pencil.fixed] @ fluid_held
            rhs_fluid -= lift
        rhs_fluid *= scale
        held_full = np.zeros(load_s.size, dtype=np.complex128)
        held_full[solid_held] = held_solid
        if np.any(held_solid != 0.0):   # -w S^T u_h on the fluid rows
            rhs_fluid -= ring * (interface.T @ held_full)[pencil.free]
        pressure_known = np.zeros(system.global_ids.size, dtype=np.complex128)   # held p and the background p_b
        pressure_known[pencil.fixed] = fluid_held
        if background is not None:
            pressure_known += background
        if np.any(pressure_known != 0.0):
            rhs_solid -= coupling_rows @ pressure_known
        matrix = scipy.sparse.bmat([[solid_block, coupling_free], [coupling_free.T, scale * fluid_block]],
                                   format='csr')
        prolongation, columns, waves, state = self._joined_terms(omega, solid_free, solid_held, held_values, scale)
        n_waves = 0 if waves is None else waves[1].size
        matrix, symmetric, row_scale = joined_matrix(matrix, prolongation, waves)
        started = time.perf_counter()
        runtime = system.linear_solver
        self._expect_order(runtime, solid_free, system, columns, state, matrix.shape[0])
        self._factor = runtime.factorize_host(matrix, symmetric=symmetric, row_scale=row_scale, scale_superlu=True,
                                              previous=self._factor)
        load = joined_load(np.concatenate([rhs_solid, rhs_fluid]), prolongation, n_waves)
        solution = spread_solution(np.asarray(self._factor.solve_host(load), dtype=np.complex128), prolongation,
                                   n_waves)
        self.factor_seconds += time.perf_counter() - started
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self._label()}: the monolithic solve at {omega / (2.0 * math.pi):.6g} Hz is not finite '
                             '(a singular coupled system: an unheld free solid or an enclosed fluid without a held '
                             'pressure at a resonance?)')
        n_free = solid_free.size
        displacement = held_full
        displacement[solid_free] = solution[:n_free]
        pressure = np.zeros(system.global_ids.size, dtype=np.complex128)
        pressure[pencil.fixed] = fluid_held
        pressure[pencil.free] = solution[n_free:]
        product = sum(c * (full @ displacement) for c, (_, _, _, full) in zip(coefficients, parts))
        product = product + ring * (interface @ (pressure if background is None else pressure + background))
        self.n_solves += 1
        self.n_unknowns = int(matrix.shape[0])
        return {'omega': omega, 'solid': (displacement, product), 'fluid': pressure, 'pending': set(_PARTS)}

    def text(self) -> str:
        return (f"structure coupling '{self.name}' with '{self.solid_name}': {self.n_interface_edges:,} interface "
                'edges')
