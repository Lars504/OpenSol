"""Conductivity laws sigma_dc(|E|) inside electric_currents_ac: ACFieldLaws, driven by
solver_ac_fem.PotentialACFEMPhysics, on the iteration of field_law_iteration.py; DescribingLaw, the conductivity a
sinusoidal field sees.

Material model (single harmonic). The field is E(t) = E1 sin(omega t) in every element, E1 the amplitude; the current
sigma(|E|) E is not a sine, and the solver takes its in-phase fundamental,
    sigma_eff(E1) = (4 / pi) int_0^(pi / 2) sigma(E1 sin t) sin^2 t dt   (the describing function),
which holds the loss of that field exactly: sigma_eff E1^2 / 2 is the period mean of sigma(|E|) E^2. A conductivity
without memory has no quadrature part. J ~ E^n gives sigma_eff = 2 Gamma(n / 2 + 1) / (sqrt(pi) Gamma((n + 3) / 2)) x
sigma(E1) (0.75 at n = 3, 0.28 at n = 31). Harmonics of the current, and the distortion of the field they make where
the law carries much of the current, are left out: electric_currents_transient has them. At 0 Hz the values are DC
values and sigma_eff = sigma.

Amplitude of a phasor: E1^2 = sum over the axes |E_k|^2, the peak of a linearly polarised field. For an elliptical one
(axes a >= b) it lies above the peak a by the factor sqrt(1 + b^2 / a^2), so the field at a given current comes out too
small, at most by that factor: in a rotating field (b = a) by 13 % for J ~ E^3, 26 % for J ~ E^31, 29 % for the
steepest law. The loss-weighted mean of the bound is reported above ELLIPTIC_WARNING.

Equations. V = a + j b as one real unknown (a, b): the element flux is c(e) K V with e^2 = (a^T K a + b^T K b) / |K|
and, with g = (K a, K b), its tangent c diag(K, K) + tau g g^T, real symmetric, positive definite for a rising flux:
FieldLawIteration on 2 n local dofs. The linear rest (other materials, eps, films, shells) is the complex symmetric M,
in (a, b) [[Re M, -Im M], [Im M, Re M]]: not symmetric, but its symmetric part Re M is that of a passive medium, so the
sum is monotone and has one solution wherever c e rises. Each linear solve is one real sparse LU of twice the size,
with a and b of one node side by side (the band and the fill of the complex pattern in 2 x 2 blocks). Row pair i is
turned by the conjugate phase of the complex diagonal (an exact change of the equations): mostly capacitive rows would
have a vanishing real diagonal, and pivots off it cost fill.

An external circuit (linear, omega > 0) closes every linear solve: I = I0 + S V at its ports, bordered onto the LU by
2 p more right-hand sides; the port currents travel with V, so a damped step keeps the circuit's equations.

Fallback. The operator has no energy (M is not symmetric), so the line search of a stalled iteration works on the
residual norm instead: the Newton direction lowers every fixed norm of it, and each step takes the length (halved or
doubled from 1) that lowers it most. For a rising law beside a passive rest the tangent is regular everywhere, so this
converges from any start; not for laws whose flux falls, nor with controlled sources in the circuit that make it
active. What does not converge is reported as an unconverged solve.

Solution. After convergence the complex operator is built with c = sigma_eff per element and solved once more, exactly
like a linear material: terminal currents are its reactions and sum to zero, joule_loss equals the power fed in, and
the external circuit records its state."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import DTYPE
from ...core.iteration_log import active_log
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.diffusion import ReducedSplit, SlotSum
from ...solvers.direct_estimates import SPLU_3D_LIMIT_UNKNOWNS, SPLU_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from ..magnetic.circuit import RecycledFactor
from .field_law import FieldLaw, FieldLaws
from .field_law_iteration import FLOOR_FRACTION, START_FRACTION, FieldLawIteration, LawDofs, unit_blocks

CONDUCTIVITY_LAW = 'sigma_dc'
QUADRATURE_POINTS = 20       # over a quarter period: relative error ~1e-9 for J ~ E^50, ~1e-3 at a kink of the law
TOLERANCE = 1e-6             # flux error and field change
DISPLACEMENT_SHARE = 1e-6    # x the linear (displacement) flux of the law elements: least flux an error is relative to
ELLIPTIC_WARNING = 0.05      # loss-weighted relative bound of the field error by elliptical polarisation
SHORTEST_STEP = 1e-10        # of the residual line search
SUFFICIENT_DECREASE = 1e-4   # Armijo fraction of the first accepted step


def _quarter_period():
    """(sin t, weights) of (4 / pi) int_0^(pi / 2) f(sin t) sin^2 t dt; the weights sum to 1."""
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_POINTS)
    sines = np.sin(0.25 * math.pi * (nodes + 1.0))
    return sines, weights * sines ** 2


_SINES, _WEIGHTS = _quarter_period()


class DescribingLaw(FieldLaw):
    """sigma_eff(E1) of a FieldLaw sigma(|E|) (module docstring), itself with `stationary`; reads the law's inputs and
    hands its solved values on to the law's own check and store. A sigma that is negative or not finite somewhere on the
    way up to E1 gives such a value (never averaged away)."""

    def __init__(self, law):
        super().__init__(law.name, law.elements, law.evaluate, check=law.check, store=law.store,
                         needs_inputs=law.needs_inputs, property_name=law.property_name)
        self.law = law
        self.stationary = False

    def set_inputs(self, inputs) -> None:
        self.law.set_inputs(inputs)

    def raw_values(self, field) -> np.ndarray:
        if self.stationary:
            return self.law.raw_values(field)
        total, lowest = np.zeros(field.shape), np.zeros(field.shape)
        with np.errstate(all='ignore'):
            for sine, weight in zip(_SINES, _WEIGHTS):
                values = self.law.raw_values(sine * field)
                total += weight * values
                np.minimum(lowest, values, out=lowest)
        return np.where(lowest < 0.0, lowest, total)


class ACFieldLaws(FieldLawIteration):
    """The conductivity laws of one PotentialACFEMPhysics (module docstring). The solver calls linear_part and
    set_rest at each host build (the operator without the laws) and solve before each of its own solves, which then
    run on the operator with the solved conductivities."""

    def __init__(self, solver):
        super().__init__()
        self.solver = solver
        self._law_list = []
        self.n_unconverged = 0
        self.last_warning = None
        self.last_converged = True
        self.n_law_solves = 0
        self.last_iterations = 0
        self._factor = RecycledFactor(solver.host_solver, real=True, symmetric=False)
        self._revision = 0            # of the real operator: a new one per linear solve
        self._rest = None             # host system without the laws' conductivity
        self._dofs = None             # the dof map _blocks, _element_dofs and _law_dofs belong to
        self._element_dofs = self._law_dofs = None
        self._split = self._sum = self._operator_sum = None
        self._pattern = None          # (indptr, indices, row of each entry, slot of each diagonal entry)
        self._rest_data = self._empty = None   # M on the pattern of M + laws; a zero matrix on M's own
        self._held = self._rhs = None
        self._ports = None            # (reduced columns, voltage scales, I0, S, z0) of the circuit, None without
        self._values = None           # V (full numbering) and the port currents of the last linear solve
        self._merit_weight = None
        self._warned_elliptic = False

    # --- set-up ---------------------------------------------------------------------
    def add(self, law) -> None:
        solver = self.solver
        if law.property_name != CONDUCTIVITY_LAW:
            raise NotImplementedError(f"{solver._label()}: field law '{law.name}' gives {law.property_name!r}; only "
                                      f'{CONDUCTIVITY_LAW} laws are solved here')
        if not solver.window[law.elements].all():
            raise ValueError(f"{solver._label()}: field law '{law.name}' holds elements outside the window")
        self._law_list.append(DescribingLaw(law))
        self.laws = FieldLaws(self._law_list)
        self._dofs = None
        self.warm = False

    @property
    def names(self) -> str:
        return ', '.join(law.name for law in self._law_list)

    def linear_part(self, sigma, dispersion) -> np.ndarray:
        """sigma (n_elements, d) with 0 in the law elements. NotImplementedError for what the laws do not go with."""
        solver, elements = self.solver, self.laws.elements
        off = solver._layer_elements()
        drude = None if dispersion is None else dispersion.drude_tau
        for present, text in (
                (solver._resistivity_change is not None, 'a piezoresistive conductivity change'),
                (off is not None and off[elements].any(), 'infinite elements in its material'),
                (drude is not None and (drude[elements] > 0.0).any(),
                 'drude_tau in its material (carrier inertia of a conductivity that varies within the period)')):
            if present:
                raise NotImplementedError(f'{solver._label()}: a field-dependent conductivity solved in the physics '
                                          f'({self.names}) takes no {text}')
        sigma = sigma.copy()
        sigma[elements] = 0.0
        return sigma

    def set_rest(self, host) -> None:
        """The newly built host system without the laws; from it the start coefficient and the floor of the laws.
        ValueError over the size limit of a host factorisation (2 real unknowns per complex one)."""
        solver = self.solver
        limit = SPLU_3D_LIMIT_UNKNOWNS if solver.dimensions == 3 else SPLU_LIMIT_UNKNOWNS
        size = 2 * host.n_unknowns
        if size > limit and runtime_superlu_sized(solver.host_solver, size):
            raise ValueError(f'{solver._label()}: the field-dependent {self.names} needs {size:,} real unknowns (2 per '
                             f'potential), over the {limit:,} limit of the host direct solver: coarsen the mesh, use '
                             'linear elements or run on the gpu with cuDSS, or take '
                             f'{host_library_remedy()}')
        self._rest = host
        linear = np.abs(host.admittivity[solver.window])
        linear = linear[linear > 0.0]
        smallest, largest = (float(linear.min()), float(linear.max())) if linear.size else (None, 1.0)
        self._start = 1.0 if smallest is None else START_FRACTION * smallest
        self.laws.floor = FLOOR_FRACTION * largest
        self._pattern = None

    def _update_elements(self) -> None:
        """Dofs, unit stiffness and measures of the law elements (kept while the dof map repeats)."""
        solver, laws = self.solver, self.laws
        dofs = solver.dofs
        if self._dofs is dofs:
            return
        rows = laws.elements if solver.dimensions == 3 else dofs.element_position[laws.elements]
        self._element_dofs = dofs.element_dofs[rows]
        self._law_dofs = LawDofs(self._element_dofs, dofs.n_dofs)
        shape = () if solver.dimensions == 3 else (solver.axisymmetric, dofs.geometry_order)
        self._blocks, self._measure = unit_blocks(dofs.mesh, laws.elements, dofs.n_local, solver.order,
                                                  solver.dimensions, *shape)
        self._split, self._sum, self._operator_sum = ReducedSplit(), SlotSum(), SlotSum()
        self._pattern = None
        self._dofs = dofs
        self.warm = False

    def _law_matrix(self, blocks):
        """Reduced CSR of element blocks (m, n, n) of the laws."""
        host = self._rest
        matrix, _ = self._split.split(blocks_csr(self._law_dofs, self._law_dofs.rows, blocks), host.free, host.fixed)
        return host.reduction.reduce(matrix)

    def _update_pattern(self) -> None:
        """M on the pattern of M + laws, once per host build."""
        from scipy.sparse import csr_matrix
        if self._pattern is not None:
            return
        matrix = self._rest.matrix
        total = self._sum.sum([matrix, self._law_matrix(np.zeros(self._blocks.shape))])
        n = total.shape[0]
        rows = np.repeat(np.arange(n), np.diff(total.indptr))
        diagonal = np.flatnonzero(rows == total.indices)
        if diagonal.size != n:
            raise RuntimeError(f'{self._label()}: the assembled operator lacks {n - diagonal.size} diagonal entries')
        self._pattern = (total.indptr, total.indices, rows, diagonal)
        self._rest_data = total.data.astype(np.complex128)
        self._empty = csr_matrix((np.zeros(matrix.nnz, dtype=np.complex128), matrix.indices, matrix.indptr),
                                 shape=matrix.shape)

    def _circuit_relation(self, host):
        """What the external circuit asks of its field ports, I = I0 + S V as (1 + z0 S) I - S V = I0 (probed with a
        resistance z0 in series, so ports without a current path of their own stay solvable); None without one."""
        solver, circuit = self.solver, self.solver.circuit
        if circuit is None:
            return None
        if solver.stationary:
            raise NotImplementedError(f'{solver._label()}: a field-dependent conductivity ({self.names}) with an '
                                      'external circuit is not solved at 0 Hz: use electric_currents for the DC '
                                      'operating point, or a frequency > 0')
        system = circuit.system
        nonlinear = system.netlist.nonlinear_elements
        if nonlinear:
            raise ValueError(f"{solver._label()}: {', '.join(element.name for element in nonlinear)}: the AC solve "
                             'takes linear netlists only; use electric_currents_transient')
        ports = circuit._ports(solver, host)
        if not ports:
            return None
        columns = np.stack([port.column for port in ports], axis=1)   # (n, p), one entry each
        scales = np.array([port.voltage_scale for port in ports])
        diagonal = np.abs(host.matrix.diagonal())
        reference = scales * ((columns.real ** 2).T @ (1.0 / np.where(diagonal > 0.0, diagonal, 1.0)))
        impedance = np.diag(reference)

        def currents(voltages, sources=None):
            return system.port_currents(system.harmonic(solver.omega, impedance, voltages, sources=sources))
        count = len(ports)
        source_current = currents(np.zeros(count))
        quiet = np.zeros(len(system.sources))
        response = np.stack([currents(unit, quiet) for unit in np.eye(count)], axis=1)
        return columns, scales, source_current, response, reference

    # --- FieldLawIteration hooks ----------------------------------------------------
    def _times_blocks(self, local) -> np.ndarray:
        """diag(K, K) of local rows (a, b)."""
        parts = local.reshape(len(local), 2, -1)
        return np.einsum('mij,mkj->mki', self._blocks, parts).reshape(local.shape)

    def _solve_linear(self, coefficient, tau=None, direction=None, load=None) -> None:
        """One real LU of M + laws. A real-linear map of V is held as two complex matrices, its columns for a and for
        b: P = c K + tau G g_a^T and Q = j c K + tau G g_b^T with G = g_a + j g_b (M: M and j M)."""
        from scipy.sparse import bsr_matrix
        host = self._rest
        n_local = self._blocks.shape[1]
        stiffness = coefficient[:, None, None] * self._blocks
        held = self._held[self._element_dofs]
        local = -np.einsum('mij,mj->mi', stiffness, held)
        blocks = [stiffness.astype(np.complex128), 1j * stiffness]
        if direction is not None:
            parts = direction[:, :n_local], direction[:, n_local:]
            vector = parts[0] + 1j * parts[1]
            scaled = tau[:, None] * vector
            for block, part in zip(blocks, parts):
                block += scaled[:, :, None] * part[:, None, :]
            along = np.einsum('mn,mn->m', parts[0], held.real) + np.einsum('mn,mn->m', parts[1], held.imag)
            local += (load - tau * along)[:, None] * vector
        indptr, indices, rows, diagonal = self._pattern
        first, second = (self._sum.sum([self._empty, self._law_matrix(block)]).data for block in blocks)
        first += self._rest_data
        second += 1j * self._rest_data
        pivots = 0.5 * (first[diagonal] - 1j * second[diagonal])
        sizes = np.abs(pivots)
        turn = np.where(sizes > 0.0, np.conj(pivots) / np.where(sizes > 0.0, sizes, 1.0), 1.0)
        first *= turn[rows]
        second *= turn[rows]
        data = np.empty((indices.size, 2, 2))
        data[:, 0, 0], data[:, 0, 1], data[:, 1, 0], data[:, 1, 1] = first.real, second.real, first.imag, second.imag
        size = 2 * (indptr.size - 1)
        matrix = bsr_matrix((data, indices, indptr), shape=(size, size)).tocsr()
        rhs = self._rhs + host.reduction.restrict(scatter_local(host.held.size, self._element_dofs, local)[host.free])
        self._revision += 1
        solution = np.asarray(self._factor.solve(matrix, _interleaved(turn * rhs), self._revision), dtype=np.float64)
        currents = np.zeros(0, dtype=np.complex128)
        if self._ports is not None:
            solution, currents = self._closed(turn, solution)
        values = self._held.copy()
        values[host.free] = host.reduction.prolong(np.ascontiguousarray(solution).view(np.complex128))
        self._values = np.concatenate([values, currents])

    def _closed(self, turn, solution) -> tuple:
        """(solution, port currents) with the external circuit closed on the present factor."""
        columns, scales, source_current, response, reference = self._ports
        count = scales.size
        unit = turn[:, None] * columns
        block = np.stack([_interleaved(column) for column in (*unit.T, *(1j * unit.T))], axis=1)
        reactions = np.asarray(self._factor.factorization.solve_host_block(block), dtype=np.float64)
        weights = scales[:, None] * columns.real.T
        open_voltage = weights @ (solution[0::2] + 1j * solution[1::2])
        fed = weights @ (reactions[0::2] + 1j * reactions[1::2])   # port voltages per ampere of Re I and Im I
        series = np.eye(count) + response * reference
        equations = np.concatenate([series, 1j * series], axis=1) - response @ fed
        target = source_current + response @ open_voltage
        currents = np.linalg.solve(np.concatenate([equations.real, equations.imag]),
                                   np.concatenate([target.real, target.imag]))
        return solution + reactions @ currents, currents[:count] + 1j * currents[count:]

    def _solution(self) -> np.ndarray:
        return self._values

    def _local(self, values) -> np.ndarray:
        """(a, b) of the law elements: (m, 2 n) real."""
        local = values[self._element_dofs]
        return np.concatenate([local.real, local.imag], axis=1)

    def _linear_step(self, point=None, coefficient=None) -> dict:
        self._reference_flux = 0.0
        if point is not None:   # the displacement (and other linear) flux of the law elements at the last point
            stiffness = np.abs(self._times_blocks(point)).sum(axis=1)
            own = np.abs(self._rest.admittivity[self.laws.elements]).max(axis=1)
            self._reference_flux = DISPLACEMENT_SHARE * float(own @ stiffness)
        return super()._linear_step(point, coefficient)

    def _tolerance(self) -> float:
        return TOLERANCE

    def _current_driven(self) -> bool:
        """At 0 Hz only: else the start's flux runs through the displacement path of the law elements."""
        return self.solver.stationary and not np.any(self._held)

    def _label(self) -> str:
        return self.solver._label()

    def _stream_label(self) -> str:
        return self.solver.name

    def _line_search(self, values, iteration, handover=0.0) -> tuple:
        self._merit_weight = None   # one norm per search
        return super()._line_search(values, iteration, handover)

    def _step_length(self, point, difference, step) -> float:
        """The length that lowers the residual norm sum |R_i|^2 / d_i of the reduced equations most among halvings or
        doublings of 1 (d: the diagonal at the start of the search); 0.0 without a decrease."""
        host, laws = self._rest, self.laws
        n_local = self._blocks.shape[1]

        def gathered(local):
            return scatter_local(host.held.size, self._element_dofs, local)[host.free]
        if self._merit_weight is None:
            own = step['coefficient'][:, None] * np.einsum('mii->mi', self._blocks)
            diagonal = np.abs(host.matrix.diagonal()) + host.reduction.restrict_absolute(gathered(own))
            self._merit_weight = 1.0 / np.where(diagonal > 0.0, diagonal, 1.0)
        values = self._values - difference
        start = self._linear_flux(values) - self._rhs
        change = self._linear_flux(difference)
        local = self._local(difference)
        stiffness = self._times_blocks(local)

        def merit(length):
            flux = step['direction'] + length * stiffness
            with np.errstate(all='ignore'):
                coefficient = laws.values(self._clamped(self._field(point + length * local, flux)))[:, None]
                flux = coefficient * (flux[:, :n_local] + 1j * flux[:, n_local:])
                residual = start + length * change + host.reduction.restrict(gathered(flux))
                value = float((np.abs(residual) ** 2 * self._merit_weight).sum())
            return value if math.isfinite(value) else math.inf

        present = merit(0.0)
        if not (0.0 < present < math.inf):
            return 0.0
        length, reached = 1.0, merit(1.0)
        if reached <= (1.0 - 2.0 * SUFFICIENT_DECREASE) * present:
            factor = 2.0
        else:
            factor = 0.5
            while reached > (1.0 - 2.0 * SUFFICIENT_DECREASE * length) * present:
                length *= 0.5
                if length < SHORTEST_STEP:
                    return 0.0
                reached = merit(length)
        while SHORTEST_STEP < length < 1.0 / SHORTEST_STEP:
            trial = merit(factor * length)
            if not trial < reached:
                break
            length, reached = factor * length, trial
        return length

    def _linear_flux(self, values) -> np.ndarray:
        """M V - columns I of a full-numbering vector with its port currents."""
        host = self._rest
        n_dofs = host.held.size
        flux = host.matrix @ host.reduction.masters(values[:n_dofs][host.free])
        return flux if self._ports is None else flux - self._ports[0] @ values[n_dofs:]

    # --- solve ----------------------------------------------------------------------
    def solve(self):
        """The laws at the present inputs and drives: returns the host system with their solved conductivities (also
        written to the material arrays); not converged: with those of the last iteration, counted and worded."""
        solver, host = self.solver, self._rest
        self._update_elements()
        self._update_pattern()
        for law in self._law_list:
            law.stationary = solver.stationary
        self._held, _, self._rhs = solver._right_hand_side(host)
        self._ports = self._circuit_relation(host)
        self._log = active_log()
        self.n_law_solves += 1
        start = self.n_iterations
        try:
            step, converged = self._iterate()
        finally:
            if solver.host_solver.back_end not in CUDSS_BACK_ENDS:   # its memory; a cuDSS factor keeps its plan
                self._factor.drop()
        self.last_iterations = self.n_iterations - start
        self.last_converged = converged
        largest = float(step['field'].max())
        if largest == 0.0:   # no drive reaches the laws
            values = self.laws.values(np.zeros(len(self.laws)))
            coefficient = np.where(np.isfinite(values), values, self._start)
        elif converged:
            field = self._clamped(step['field'])
            coefficient = self.laws.used_values(field)
            self.laws.check_solved(field, coefficient)
            solver.runtime_warnings.extend(filter(None, (self.monotone_warning(field),
                                                         self._elliptic_warning(step, coefficient))))
        else:
            coefficient = step['coefficient']
            self.n_unconverged += 1
            self.last_warning = (
                f'{self._label()}: the Newton solve of the field-dependent {self.names} did not converge in '
                f'{self.last_iterations} linear solves (relative flux error {step["flux_error"]:.2e}, field change '
                f'{step["change"]:.2e}): the fields and currents shown do NOT satisfy the material law. Check that '
                'value x |E| rises smoothly with |E| (no jumps), and refine the mesh in that layer')
        self.warm = converged and largest > 0.0
        self.laws.store(np.maximum(coefficient, float(np.finfo(DTYPE).tiny)))
        return self._with_conductivity(host, coefficient)

    def _with_conductivity(self, host, coefficient):
        """The host system with sigma = coefficient in the law elements."""
        solver = self.solver
        law = blocks_csr(self._law_dofs, self._law_dofs.rows, coefficient[:, None, None] * self._blocks)
        operator = self._operator_sum.sum([host.operator, law])
        matrix, coupling = solver._split.split(operator, host.free, host.fixed)
        admittivity = host.admittivity.copy()
        admittivity[self.laws.elements] += coefficient[:, None]
        return replace(host, operator=operator, coupling=coupling, matrix=host.reduction.reduce(matrix),
                       admittivity=admittivity)

    def _elliptic_warning(self, step, coefficient) -> str:
        """Text when the loss-weighted mean of 1 - sqrt((1 + k) / 2), k = |E . E| / |E|^2 (1 linear, 0 circular), the
        most the elliptical polarisation can lower the field, is above ELLIPTIC_WARNING; once, and none at 0 Hz."""
        if self._warned_elliptic or self.solver.stationary:
            return ''
        n_local = self._blocks.shape[1]
        local, stiffness = self._local(self._values), step['stiffness']
        in_phase, quadrature = (np.einsum('mn,mn->m', local[:, part], stiffness[:, part])
                                for part in (slice(n_local), slice(n_local, None)))
        mixed = 2.0 * np.einsum('mn,mn->m', local[:, :n_local], stiffness[:, n_local:])
        total = in_phase + quadrature
        weight = coefficient * total
        used = total > 0.0
        shape = np.hypot(in_phase - quadrature, mixed)[used] / total[used]
        bound = float((1.0 - np.sqrt(0.5 * (1.0 + shape))) @ weight[used] / weight.sum())
        if not bound > ELLIPTIC_WARNING:
            return ''
        self._warned_elliptic = True
        return (f'the field turns within the period in the field-dependent {self.names} (elliptical polarisation): the '
                'conductivity is taken at the amplitude sqrt(sum |E_k|^2), which is exact for a field along one line, '
                f'so the field strength there can be too low by up to about {100.0 * bound:.0f} % (loss-weighted '
                'mean); electric_currents_transient solves it with the instantaneous field')

    def work_counters(self) -> dict:
        return {'field_law_solves': self.n_law_solves, 'field_law_iterations': self.n_iterations,
                'field_law_last_iterations': self.last_iterations, 'field_law_unconverged': self.n_unconverged}


def _interleaved(vector) -> np.ndarray:
    """(2 n,) float64 (Re, Im) pairs of a complex vector."""
    return np.ascontiguousarray(vector, dtype=np.complex128).view(np.float64)


__all__ = ('CONDUCTIVITY_LAW', 'ELLIPTIC_WARNING', 'QUADRATURE_POINTS', 'ACFieldLaws', 'DescribingLaw')
