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
# A_f are: exp(+j omega t), losses / PML / impedance included); it is factorised by the acoustics' 'linear' runtime,
# row_scale R = |diag|^-1/2 with scale_superlu (the solid rows ~ E, the fluid rows ~ 1 / (rho omega^2) differ by orders
# of magnitude). Two routes, the same matrix to round-off (_takes_pencil decides): cuDSS and MUMPS / PARDISO refactorise
# a coupled_pencil.CoupledPencil built once per assembly of the two sides (only coefficients, the frequency-dependent
# rest and R per frequency; the rhs and the products stay on the host), host SuperLU and cusolver_qr factor a host
# matrix summed and stacked per frequency. Held solid displacements and held fluid pressures (Dirichlet, background
# offsets) lift into the rhs; the background p_b loads the solid by -w S p_b (the fluid side already carries the rigid
# obstacle flux of p_b through the void source terms of the background preparation). The solid's product row A_s u + w
# S p_tot is handed back as its A x, so its residual (A x - f) holds the support reactions with the fluid traction an
# external load. One solve per frequency serves both physics (whichever the study calls first solves; each takes its
# part once). Refused: an azimuthal order m >= 1, the mixed formulation, periodic cells, plane stress / generalized
# plane strain, physics drives on the solid, different meshes or geometries, reduced sweeps.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...fem.elements import edge_geometry, edge_reference_points, lagrange_values
from ...fem.quadrature import gauss_line
from ...solvers.cudss_factor import CudssAccuracyError, release_factor
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS, HostDirectAccuracyError
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from ..mechanics.solver import PLANE_STRAIN
from ..mechanics.solver_fem import SolidMechanicsFEMPhysics
from .coupled_pencil import CONSTANT, MASS, TERM, CoupledPencil, SolidPart, equilibration_scale

_PARTS = ('solid', 'fluid')


@dataclass
class _Frequency:
    """The pieces of the monolithic system at omega [rad/s] (module header notation)."""
    omega: float
    ring: float                 # w
    system: object              # the acoustic system
    pencil: object              # its fem.harmonic.HarmonicPencil
    background: object          # complex128 p_b per system dof, or None
    parts: list                 # coupled_pencil.SolidPart per part of A_s
    coefficients: list          # their complex c(omega)
    solid_free: np.ndarray
    interface: object           # S (every solid unknown x every system dof)
    coupling_free: object       # w S, free x free
    coupling_rows: object       # w S, free solid rows x every system dof
    fluid_loss: object          # the fluid's frequency_terms matrix (system numbering), or None
    fluid_load: object          # its load, or None
    load_s: np.ndarray
    held_solid: np.ndarray      # u at the held solid unknowns
    held_full: np.ndarray       # the same over every solid unknown, 0 at the free ones
    fluid_held: np.ndarray      # complex128 p at the held fluid dofs
    rhs: object = None          # complex128 (n_unknowns,): _right_hand_side

    @property
    def n_unknowns(self) -> int:
        return int(self.solid_free.size + self.pencil.free.size)


def _same_matrix(kept, new) -> bool:
    """The same sparse matrix: one object, or CSRs of equal pattern and values (a prestressed solid sums its K + K_sigma
    into a new object for every frequency)."""
    if kept is new:
        return True
    return (kept.format == new.format == 'csr' and kept.shape == new.shape
            and np.array_equal(kept.indptr, new.indptr) and np.array_equal(kept.indices, new.indices)
            and np.array_equal(kept.data, new.data))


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
        self.solid = None                 # the bound SolidMechanicsFEMPhysics
        self._interface = None            # (acoustic system, solid dof map, S CSR (solid unknowns x system dofs))
        self._solid_blocks = None         # ((operators, operator), free, held, [SolidPart]) of the solid
        self._coupling_blocks = None      # (key, w S[free_s][:, free_f], w S[free_s] (all fluid columns))
        self._coupled = None              # (key, CoupledPencil) of _pencil_of, or None
        self._factor = None
        self._cached = None               # {'omega', 'solid', 'fluid', 'pending'} of the last monolithic solve
        self.n_solves = 0                 # monolithic solves (one factorisation each)
        self.n_pencil_solves = 0          # those refactorised from the coupled pencil (the others: a host matrix)
        self.n_pencil_builds = 0          # coupled pencils made (one per assembly of the two sides)
        self.factor_seconds = 0.0         # host wall time of the factorisations and solves
        self.n_interface_edges = 0
        self.n_unknowns = 0               # rows of the last monolithic system

    def _label(self) -> str:
        owner = '' if self.acoustics is None else f'{self.acoustics._label()}: '
        return f"{owner}structure_coupling '{self.name}'"

    # --- binding ------------------------------------------------------------
    hook = 'harmonic_coupling'   # the solid's class attribute this coupling sets (transient: transient_coupling)
    _pencil_allowed = True   # False (profiler, self-tests): the host matrix route on every back end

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
            raise ValueError(f'{self._label()}: a planar solid needs out_of_plane plane_strain (the fluid is per metre '
                             f'of depth), got {solid.out_of_plane}')
        if solid.physics_drives:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' has physics drives (brillouin_scattering): "
                             'not with a structure coupling')
        return solid

    def release(self) -> None:
        """Drop the monolithic factor (cuDSS / MUMPS / PARDISO memory outside the pools released) and the coupled
        pencil (its device terms)."""
        factor, self._factor = self._factor, None
        release_factor(factor)
        self._coupled = None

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
        """(free int64, held int64, [coupled_pencil.SolidPart]) of the solid pencil, the blocks kept while the operators
        and the operator stay (_same_matrix)."""
        kept = self._solid_blocks
        if kept is not None and kept[0][0] is operators and _same_matrix(kept[0][1], operator):
            return kept[1:]
        if operators.column_map is not None:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' solves on a column map (azimuthal axis "
                             'ties or the mixed formulation): not coupled')
        if operators.pressure is not None:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' uses the mixed u-p formulation: set "
                             'formulation displacement for a structure coupling')
        free_mask = np.asarray(operators.free, dtype=bool)
        free, held = np.flatnonzero(free_mask), np.flatnonzero(~free_mask)
        parts = [(CONSTANT, lambda omega: 1.0, operator), (MASS, lambda omega: -omega * omega, operators.mass)]
        if operators.loss is not None:
            parts.append((CONSTANT, lambda omega: 1j, operators.loss))
        parts += [(TERM, term.coefficient, term.matrix) for term in operators.terms]
        blocks = []
        for role, coefficient, matrix in parts:
            matrix = matrix.tocsr()
            rows = matrix[free]
            blocks.append(SolidPart(role, coefficient, rows[:, free].tocsr(), rows[:, held].tocsr(), matrix))
        self._solid_blocks = ((operators, operator), free, held, blocks)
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

    # --- the monolithic solve -------------------------------------------------
    def _solve(self, omega) -> dict:
        """One monolithic factorisation and solve at omega [rad/s] (module header) -> the cache entry."""
        frequency = self._right_hand_side(self._frequency(omega))
        solution = self._solution(frequency)
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self._label()}: the monolithic solve at {omega / (2.0 * math.pi):.6g} Hz is not finite '
                             '(a singular coupled system: an unheld free solid or an enclosed fluid without a held '
                             'pressure at a resonance?)')
        self.n_solves += 1
        self.n_unknowns = frequency.n_unknowns
        return self._unpacked(frequency, solution)

    def _frequency(self, omega) -> '_Frequency':
        """The two sides' pieces at omega [rad/s], each checked and its kept parts reused."""
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{self._label()}: a coupled solve needs an angular frequency > 0, got {omega!r}')
        acoustics, solid = self.acoustics, self.solid
        system, background = acoustics.coupled_inputs(omega)
        system.ensure_assembled()
        load_s, operators, held_values, operator = solid.harmonic_parts()
        solid_free, solid_held, parts = self._solid_parts(operators, operator)
        interface = self._interface_matrix(system)
        if interface.shape[0] != load_s.size:
            raise RuntimeError(f'{self._label()}: the interface has {interface.shape[0]} solid rows, the solid '
                               f'{load_s.size} unknowns')
        ring = 2.0 * math.pi if acoustics.axisymmetric else 1.0
        coupling_free, coupling_rows = self._coupling(interface, solid_free, system.pencil.free, ring)
        fluid_loss, fluid_load = system.frequency_terms(omega)
        held_solid = held_values[solid_held]
        held_full = np.zeros(load_s.size, dtype=np.complex128)
        held_full[solid_held] = held_solid
        return _Frequency(
            omega=omega, ring=ring, system=system, pencil=system.pencil, background=background, parts=parts,
            coefficients=[complex(part.coefficient(omega)) for part in parts], solid_free=solid_free,
            interface=interface, coupling_free=coupling_free, coupling_rows=coupling_rows, fluid_loss=fluid_loss,
            fluid_load=fluid_load, load_s=load_s, held_solid=held_solid, held_full=held_full,
            fluid_held=np.asarray(system.fixed_value, dtype=np.complex128))

    def _right_hand_side(self, frequency) -> '_Frequency':
        """frequency with rhs (complex128 (n_unknowns,): free solid rows, then the scaled free fluid rows): the loads
        less the lifts of the held displacements and pressures and the background's traction."""
        pencil, system, omega = frequency.pencil, frequency.system, frequency.omega
        held_solid, fluid_held, fluid_loss = frequency.held_solid, frequency.fluid_held, frequency.fluid_loss
        solid_is_held = np.any(held_solid != 0.0)
        rhs_solid = frequency.load_s[frequency.solid_free].astype(np.complex128)
        if solid_is_held:
            for coefficient, part in zip(frequency.coefficients, frequency.parts):
                rhs_solid -= coefficient * (part.free_held @ held_solid)
        # fluid: the pencil's lift, plus the loss frequency terms (fem.harmonic solve)
        load_f = system.load_vector()
        if frequency.fluid_load is not None:
            load_f = load_f + frequency.fluid_load
        rhs_fluid = np.array(load_f[pencil.free], dtype=np.complex128)
        pressure_known = np.zeros(system.global_ids.size, dtype=np.complex128)   # held p, then + the background p_b
        pressure_known[pencil.fixed] = fluid_held
        if pencil.fixed.size and np.any(fluid_held != 0.0):
            lift = pencil.coupling(omega) @ fluid_held
            if fluid_loss is not None:
                lift = lift + (fluid_loss @ pressure_known)[pencil.free]
            rhs_fluid -= lift
        rhs_fluid *= frequency.ring / (omega * omega)
        if solid_is_held:   # -w S^T u_h on the fluid rows
            rhs_fluid -= frequency.ring * (frequency.interface.T @ frequency.held_full)[pencil.free]
        if frequency.background is not None:
            pressure_known += frequency.background
        if np.any(pressure_known != 0.0):
            rhs_solid -= frequency.coupling_rows @ pressure_known
        frequency.rhs = np.concatenate([rhs_solid, rhs_fluid])
        return frequency

    def _takes_pencil(self, runtime, n_unknowns) -> bool:
        """The one switch between the two routes: a coupled_pencil.CoupledPencil refactorised per frequency on a cuDSS
        (gpu backend) or MUMPS / PARDISO back end; host SuperLU (the cpu default, and an 'auto' that fell back to it)
        and cusolver_qr, which take no pencil, factor the host matrix of each frequency (_host_matrix)."""
        if not (self._pencil_allowed and isinstance(runtime, SparseDirectSolver)):
            return False
        runtime.hint_unknowns(n_unknowns)
        return runtime.back_end in HOST_DIRECT_BACK_ENDS or (runtime.backend == 'gpu'
                                                             and runtime.back_end in CUDSS_BACK_ENDS)

    def _solution(self, frequency) -> np.ndarray:
        """Complex128 (n_unknowns,) solution: the frequency factorised and solved; a refreshed factor whose accuracy
        check fails at this solve falls back once where the runtime may (an 'auto' one: host SuperLU from then on)."""
        runtime = frequency.system.linear_solver
        for attempt in range(2):
            pencil_route = self._takes_pencil(runtime, frequency.n_unknowns)
            matrix = self._pencil_of(frequency, runtime) if pencil_route else self._host_matrix(frequency)
            started = time.perf_counter()
            if pencil_route:
                self._factorize_pencil(frequency, runtime, matrix)
            else:
                self._factorize_matrix(runtime, matrix)
            try:
                solution = self._solve_factor(frequency)
            except (CudssAccuracyError, HostDirectAccuracyError) as error:
                if attempt or not runtime.fall_back(error, frequency.n_unknowns):
                    raise
                self.release()
                continue
            finally:
                self.factor_seconds += time.perf_counter() - started
            return solution
        raise AssertionError('unreachable')

    def _pencil_of(self, frequency, runtime) -> CoupledPencil:
        """The coupled pencil of the current operators, kept while the solid's parts, the interface block and the
        fluid's pencil stay (its arrays are uploaded, analysed and checked for symmetry once)."""
        key = (frequency.parts, frequency.coupling_free, frequency.pencil, runtime)
        kept = self._coupled
        if kept is not None and all(old is new for old, new in zip(kept[0], key)) and (
                kept[1].has_fluid_loss == (frequency.fluid_loss is not None)):
            return kept[1]
        self._coupled = None   # the previous device terms go before the next ones are made
        coupled = CoupledPencil(frequency.parts, frequency.coupling_free, frequency.pencil, frequency.ring,
                                fluid_loss=frequency.fluid_loss, label=self._label())
        coupled.attach(runtime)
        self.n_pencil_builds += 1
        self._coupled = (key, coupled)
        return coupled

    def _factorize_pencil(self, frequency, runtime, coupled) -> None:
        self._factor = coupled.factorize(runtime, frequency.omega, previous=self._factor,
                                         fluid_loss=frequency.fluid_loss)
        self.n_pencil_solves += 1

    def _host_matrix(self, frequency):
        """Host complex CSR of the monolithic matrix at one frequency (the back ends without a pencil)."""
        import scipy.sparse
        self._coupled = None   # a fall-back left the pencil's back end for good
        pencil = frequency.pencil
        solid_block = sum(coefficient * part.free_free
                          for coefficient, part in zip(frequency.coefficients, frequency.parts))
        fluid_block = pencil.reduced(frequency.omega)
        if frequency.fluid_loss is not None:
            fluid_block = fluid_block + frequency.fluid_loss.tocsr()[pencil.free][:, pencil.free]
        scale = frequency.ring / (frequency.omega * frequency.omega)
        matrix = scipy.sparse.bmat([[solid_block, frequency.coupling_free],
                                    [frequency.coupling_free.T, scale * fluid_block]], format='csr')
        matrix.sum_duplicates()
        return matrix

    def _factorize_matrix(self, runtime, matrix) -> None:
        self._factor = runtime.factorize_host(matrix, symmetric=True,
                                              row_scale=equilibration_scale(matrix.diagonal(), self._label()),
                                              scale_superlu=True, previous=self._factor)

    def _solve_factor(self, frequency) -> np.ndarray:
        return np.asarray(self._factor.solve_host(frequency.rhs), dtype=np.complex128)

    def _unpacked(self, frequency, solution) -> dict:
        """The cache entry of a solution: (displacement, A_s u + w S p_tot) over every solid unknown and the acoustic
        system-numbering pressure, held values included."""
        solid_free, pencil, background = frequency.solid_free, frequency.pencil, frequency.background
        displacement = frequency.held_full.copy()
        displacement[solid_free] = solution[:solid_free.size]
        pressure = np.zeros(frequency.system.global_ids.size, dtype=np.complex128)
        pressure[pencil.fixed] = frequency.fluid_held
        pressure[pencil.free] = solution[solid_free.size:]
        product = sum(coefficient * (part.full @ displacement)
                      for coefficient, part in zip(frequency.coefficients, frequency.parts))
        product = product + frequency.ring * (frequency.interface
                                              @ (pressure if background is None else pressure + background))
        return {'omega': frequency.omega, 'solid': (displacement, product), 'fluid': pressure, 'pending': set(_PARTS)}

    def text(self) -> str:
        return (f"structure coupling '{self.name}' with '{self.solid_name}': {self.n_interface_edges:,} interface "
                'edges')
