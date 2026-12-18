"""Periodic steady state of magnetic_fields_transient (MagneticTransientFEMPhysics: planar A_z or axisymmetric A_phi
on P1 triangles) solved directly by harmonic balance, for the periodic_steady_state study: the unknowns are the
harmonics A_k (k on the kept orders of the base frequency f0 of the commensurate drive tones) of the solve's field
unknowns (the free dofs, or their class roots under periodic / sector ties), of the current-driven conductors' border
rows and of an external circuit's MNA unknowns; the saturating law enters through the alternating frequency-time
transform (the transient solver's own _constitutive at equally spaced samples of one period, so every single-valued
law it knows works here unchanged); Newton on the harmonic residual with GMRES on the harmonic Jacobian (the
time-varying tangent dH/dB through the AFT, matrix-free), right-preconditioned by the block-diagonal operator of the
time-mean tangent (one direct factor per kept order: K(mean nu_d) + S_k + j k omega0 M_sigma reduced by the ties, the
dc block real; with a circuit its Schur complement on the circuit rows per order), kept across Newton iterations while
GMRES converges in few iterations.

Residual of order k (field rows, restricted P^T with ties): F_k(A) + j k omega0 M A_k + S_k A_k - v_k coupling - sum_p
I_p,k load_p - L_k with F_k the k-th harmonic of the internal force int Q^T H(B(t)) dV, S_k the exact surface terms at
omega_k = k omega0 (thin layers: thin_layers.layer_admittances / backed_admittance, the frequency-domain two-port the
transient's low-order sheet approximates; thin gaps: their constant stiffness; impedance boundaries:
surface_admittance, 0 at dc, the omega -> 0 limit of the Leontovich term), L_k the coil / applied-face /
voltage-driven conductor loads, v_k = j k omega0 w_k the conductor drive of a current-driven conductor (border unknown
w, the transient's symmetric scaling; the dc row holds v_0 itself), I_p,k the branch current of the circuit's field
port p (a circuit-driven coil, load_p its load per ampere). Circuit rows (CircuitSystem.harmonic_operator):
(G + j omega_k C) x_k + S s_k - E V_k with s_k the sources' harmonics (harmonic_balance.source_spectrum: SIN / PULSE /
PWM in their steady periodic state) and V_p,k = m_p (R_p I_p,k + depth j omega_k load_p . A_k) the coil's terminal
voltage (m its mirror factor). A linear model reduces order by order to magnetic_fields_ac's system (one Newton step,
one GMRES iteration on the exact preconditioner). Refused: Jiles-Atherton hysteresis (a path-dependent H(B): run the
time-dependent study to its periodic steady state), demagnetizing magnets, superconductors, the moving band, nonlinear
circuit elements (D / S / M / Q), expression waveforms; a ramped start is ignored (a transient). Thin layers beside
periodic ties stay refused by the solver's layout (_bind_surfaces)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.circuit_mna import HarmonicResult
from ...core.constants import DTYPE
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly import blocks_csr
from ...fem.indicators import lagrange_at
from ...fem.interface_layers import edge_trace_mass
from ...fem.magnetostatics import curl_tangent_blocks
from .harmonic_balance import (AFT, RealPacking, at_time, base_frequency, gmres, kept_orders, mean_product,
                               source_fundamental, source_spectrum, spectrum_orders, time_points, waveform_spectrum)
from .solver_transient_fem import FIELD_ROUNDING, MIN_STEP, RESIDUAL_DECREASE, TRANSIENT_FIELD_NAMES
from .thin_layers import (SurfaceBlocks, ThinGap, ThinLayer, backed_admittance, blocks_matrix, layer_admittances,
                          surface_admittance)

PERIODIC_OPTIONS = ('period', 'highest_order', 'harmonics', 'time_points', 'n_samples', 'newton_tolerance',
                    'newton_max_iterations')   # the study params handed to solve_periodic_steady_state
REFRESH_ITERATIONS = 10     # GMRES iterations of a Newton step above which the next step refactorises the blocks
GMRES_MAX_ITERATIONS = 400  # per Newton step (the step is still taken when it lowers the residual)
FORCING_MAX = 0.1           # GMRES relative tolerance of a Newton step: min(FORCING_MAX, sqrt(relative residual)), not
FORCING_FLOOR = 0.1         # below FORCING_FLOOR x newton_tolerance / relative residual (no over-solving)
MAX_CORE_CYCLES = 1000      # periods fed to a core-loss window longer than the period


@dataclass(frozen=True)
class PeriodicOutcome:
    """What the study shows of one solve: labels (one text per stored sample over the period, sample k at k T / n)
    and the log summary."""
    labels: tuple
    summary: str


@dataclass(eq=False)
class _State:
    """Harmonic state at the unknowns u (n_orders, field + border + circuit): full nodal harmonics A (held values
    included), the internal-force harmonics F, the residual (n_orders, size), the norms of its field + border rows and
    of its circuit rows with the sizes of their terms (scale, circuit_scale), the saturating points' tangents per
    sample (n_time, c, q, 3: xx, xy, yy; None without saturating elements) and the stored energy per depth per sample
    (n_time,)."""
    unknowns: np.ndarray
    A: np.ndarray
    F: np.ndarray
    residual: np.ndarray
    norm: float
    scale: float
    circuit_norm: float
    circuit_scale: float
    tangents: np.ndarray
    energies: np.ndarray

    @property
    def relative(self) -> float:
        """hypot of the field + border and the circuit residual, each relative to the size of its terms."""
        return math.hypot(self.norm / max(self.scale, 1e-300), self.circuit_norm / max(self.circuit_scale, 1e-300))

    def at_floor(self) -> bool:
        """Both residual parts at the rounding floor of their terms."""
        return self.norm <= FIELD_ROUNDING * self.scale and self.circuit_norm <= FIELD_ROUNDING * self.circuit_scale

    def weight(self) -> float:
        """Factor on the circuit rows that puts them on the field rows' scale (GMRES and the line search), 1 when
        either side has no size yet."""
        return self.scale / self.circuit_scale if self.scale > 0.0 and self.circuit_scale > 0.0 else 1.0

    def merit(self, weight) -> float:
        return math.hypot(self.norm, weight * self.circuit_norm)


class PeriodicSteadyState:
    """Harmonic-balance periodic steady state of one MagneticTransientFEMPhysics (built and finalized): __init__ binds
    the drives (spectra, base frequency, kept orders, AFT size; an external circuit's sources and ports) and the
    per-order operators, solve() runs Newton-Krylov and publishes the harmonic tables, select_sample(k) shows the field
    at t = k T / n_samples."""

    def __init__(self, solver, period=0.0, highest_order=15, harmonics='auto', time_points=0, n_samples=8,
                 newton_tolerance=1e-8, newton_max_iterations=50):
        if not (math.isfinite(newton_tolerance) and newton_tolerance > 0.0 and int(newton_max_iterations) >= 1):
            raise ValueError('periodic steady state: needs newton_tolerance > 0 and newton_max_iterations >= 1')
        if int(n_samples) < 1:
            raise ValueError(f'periodic steady state: n_samples must be >= 1, got {n_samples}')
        if not (math.isfinite(period) and period >= 0.0):
            raise ValueError(f'periodic steady state: period must be finite and >= 0 s, got {period}')
        self.solver = solver
        self.tolerance = float(newton_tolerance)
        self.max_iterations = int(newton_max_iterations)
        self.n_samples = int(n_samples)
        if solver._linear_dirty:
            solver._build_linear()
        self._refuse()
        self._bind_drives(float(period), highest_order, harmonics, int(time_points))
        self._bind_operators()
        self._factors = {}
        self._schur = {}
        self.counters = {'newton_iterations': 0, 'gmres_iterations': 0, 'line_search_steps': 0,
                         'preconditioner_refreshes': 0, 'aft_evaluations': 0}
        self.relative_residual = math.nan
        self.selected = None
        self.results = None

    # --- binding -----------------------------------------------------------------------------------------------
    def _refuse(self) -> None:
        solver = self.solver
        label = solver._label()
        if solver._ja is not None:
            raise ValueError(f'{label}: Jiles-Atherton hysteresis in a periodic steady-state study: harmonic balance '
                             'needs single-valued B-H laws (H of a hysteretic element depends on the path); run the '
                             'time-dependent study with a harmonic_analysis (stop_at_steady_state) instead')
        if solver._magnet is not None:
            raise ValueError(f'{label}: a magnet with irreversible demagnetization (magnet_coercivity) in a periodic '
                             'steady-state study: its state depends on the history; run the time-dependent study')
        if solver.superconductors:
            raise ValueError(f'{label}: a superconductor (E-J power law) in a periodic steady-state study: harmonic '
                             'balance treats only the B-H law as nonlinear; run the time-dependent study')
        if solver.band is not None:
            raise ValueError(f"{label}: moving band '{solver.band.name}' in a periodic steady-state study (the turning "
                             'rotor changes the operator through the period): run the time-dependent study')
        circuit = solver.circuit
        if circuit is None:
            undriven = [coil.name for coil in solver.coils if coil.drive != 'current']
            if undriven:
                raise ValueError(f"{label}: coil(s) {', '.join(undriven)} are driven by an external circuit, but the "
                                 'model has none')
        else:
            nonlinear = [element.name for element in circuit.netlist.nonlinear_elements]
            if nonlinear:
                raise ValueError(f"{label}: external circuit '{circuit.label}' has the nonlinear elements "
                                 f"{', '.join(nonlinear)} (D / S / M / Q): the periodic steady-state study closes "
                                 'linear netlists only (R L C K V I E F G H X; a diode or switch would need its own '
                                 'frequency-time transform): run the time-dependent study')
        if not solver.elements.size:
            raise ValueError(f'{label}: no FEM element')

    def _bind_drives(self, period, highest_order, harmonics, requested_points) -> None:
        """Spectra of every drive (current waveforms, applied faces, the external field, the circuit's sources), the
        base frequency, the kept orders and the AFT, the load / held / border harmonics, the circuit ports, the layout
        of the unknowns (field: the solve's unknowns, border, circuit) and the dc check."""
        solver = self.solver
        label = solver._label()
        circuit = solver.circuit
        sources = () if circuit is None else tuple(circuit.system.sources)
        source_labels = [f"external circuit '{circuit.label}' source {element.name}" for element in sources]
        drives = []   # (kind, object, spectrum)
        try:
            for coil in solver.coils:
                if coil.drive == 'current':
                    drives.append(('coil', coil, waveform_spectrum(coil.waveform, coil.amplitude)))
            for conductor in solver.conductors:
                drives.append(('conductor', conductor, waveform_spectrum(conductor.waveform, conductor.amplitude)))
            for boundary in solver.boundaries:
                drives.append(('boundary', boundary, waveform_spectrum(boundary.waveform)))
            if solver.external is not None:
                drives.append(('external', solver.external, waveform_spectrum(solver.external.waveform)))
            frequencies = [frequency for *_, (_, tones) in drives for frequency, _ in tones]
            frequencies += [source_fundamental(element.source, what) for element, what in zip(sources, source_labels)]
            self.base = base_frequency(frequencies, period)
            source_spectra = [source_spectrum(element.source, self.base, int(highest_order), what)
                              for element, what in zip(sources, source_labels)]
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.period = 1.0 / self.base
        self.omega = 2.0 * math.pi * self.base
        spectra = [(kind, item, spectrum_orders(spectrum, self.base)) for kind, item, spectrum in drives]
        drive_orders = {order for *_, orders in spectra for order in orders if order > 0}
        drive_orders |= {order for spectrum in source_spectra for order in spectrum if order > 0}
        dc_needed = (any(0 in orders for *_, orders in spectra) or any(0 in spectrum for spectrum in source_spectra)
                     or solver._linear_remanence is not None)
        try:
            self.orders = kept_orders(harmonics, highest_order, drive_orders, dc_needed)
            self.aft = AFT(self.orders, time_points(self.orders, requested_points))
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.slopes = 1j * self.omega * self.orders.astype(np.float64)   # d/dt of each order
        index = {int(order): position for position, order in enumerate(self.orders)}
        n_orders, n_dofs = self.orders.size, solver.dofs.n_dofs
        self.field_load = np.zeros((n_orders, n_dofs), dtype=np.complex128)       # current coils + applied faces
        self.conductor_load = np.zeros((n_orders, n_dofs), dtype=np.complex128)   # voltage-driven conductors
        self.held = np.zeros((n_orders, n_dofs), dtype=np.complex128)
        self.coil_currents = {id(coil): np.zeros(n_orders, dtype=np.complex128) for coil in solver.coils}
        self.conductor_drives = {}   # id -> (n_orders,) v of a voltage-driven conductor, net current I (drawn) else
        for conductor in solver.conductors:
            self.conductor_drives[id(conductor)] = np.zeros(n_orders, dtype=np.complex128)
        for kind, item, orders in spectra:
            for order, value in orders.items():
                if order not in index:
                    raise ValueError(f"{label}: the drive '{item.name}' has harmonic order {order} of {self.base:g} "
                                     f'Hz, which the kept orders {self.orders.tolist()} leave out')
                k = index[order]
                if kind == 'coil':
                    self.coil_currents[id(item)][k] += value
                    self.field_load[k] += value * item.load
                elif kind == 'boundary':
                    self.field_load[k] += value * item.load
                elif kind == 'external':
                    self.held[k, item.dofs] += value * item.profile
                elif item.drive == 'voltage':
                    drive = value / solver.depth
                    self.conductor_drives[id(item)][k] += drive
                    self.conductor_load[k] += drive * item.coupling
                else:   # the drawn part's share of the unfolded current (as SolidConductor.prescribed)
                    self.conductor_drives[id(item)][k] += value / item.current_factor
        self.load = self.field_load + self.conductor_load
        self.source_values = np.zeros((n_orders, len(sources)), dtype=np.complex128)   # CircuitSystem.sources order
        for column, spectrum in enumerate(source_spectra):
            for order, value in spectrum.items():
                if order not in index:
                    raise ValueError(f'{label}: {source_labels[column]} has harmonic order {order} of {self.base:g} '
                                     f"Hz, which the kept orders {self.orders.tolist()} leave out (harmonics 'odd' "
                                     "beside a source with even harmonics or a dc part: use 'all' or 'auto')")
                self.source_values[index[order], column] = value
        self._bind_ports(circuit, label)
        # layout of the unknowns per order: [field (free dofs / tie roots) | conductor border | circuit]
        self.free = solver._free
        self.reduction = solver._reduction
        self.restriction = None if self.reduction is None else self.reduction.prolongation.T.tocsr()
        self.bordered = list(solver._bordered)
        self.n_field = solver._n_unknowns
        self.n_fb = self.n_field + len(self.bordered)
        self.size = self.n_fb + self.n_circuit
        self.packing = RealPacking(self.orders, self.size)
        self.border_columns = (np.stack([solver._restrict(conductor.coupling[self.free])
                                         for conductor in self.bordered])
                               if self.bordered else np.zeros((0, self.n_field)))
        self.border_conductance = np.array([conductor.conductance for conductor in self.bordered], dtype=np.float64)
        self.port_columns = (np.stack([solver._restrict(load[self.free]) for load in self.port_loads])
                             if self.port_coils else np.zeros((0, self.n_field)))
        self.surface_parts = self._surface_parts()
        if self.orders[0] == 0:
            self._check_dc(label)

    def _bind_ports(self, circuit, label) -> None:
        """The circuit's field ports (X elements in CircuitSystem.port_names order) on the circuit-driven coils: their
        branch rows in x, loads per ampere (p, n_dofs), series m R and voltage factor m depth (V_p = series I_p +
        factor d(load_p . A)/dt)."""
        solver = self.solver
        self.circuit = circuit
        self.port_coils = []
        self.port_rows = np.zeros(0, dtype=np.intp)
        self.n_circuit = 0
        if circuit is not None:
            system = circuit.system
            names = list(system.port_names)
            coils = {coil.name: coil for coil in solver.coils if coil.drive == 'circuit'}
            if len(set(names)) != len(names):
                raise ValueError(f"{label}: external circuit '{circuit.label}' names one coil by two X elements")
            missing, extra = sorted(set(names) - set(coils)), sorted(set(coils) - set(names))
            if missing or extra:
                raise ValueError(f"{label}: the X elements of external circuit '{circuit.label}' name "
                                 f"{', '.join(missing) or '-'} but no circuit-driven coil has that name; "
                                 f"circuit-driven coils {', '.join(extra) or '-'} are named by no X element")
            self.port_coils = [coils[name] for name in names]
            self.port_rows = np.asarray(system.port_rows, dtype=np.intp)
            self.n_circuit = int(system.size)
        self.port_loads = (np.stack([coil.load for coil in self.port_coils]) if self.port_coils
                           else np.zeros((0, solver.dofs.n_dofs)))
        self.port_series = np.array([coil.mirror_factor * coil.resistance for coil in self.port_coils],
                                    dtype=np.float64)
        self.port_voltage = np.array([coil.mirror_factor * solver.depth for coil in self.port_coils], dtype=np.float64)

    def _check_dc(self, label) -> None:
        """A kept dc order needs the constant of A fixed: a held window dof (insulation, the axis, an external field,
        a pinned tie class), the solver's pin, antiperiodic ties or an outer thin layer backed by insulation (A = 0
        behind it; the dc of every other surface term leaves the constant free); ValueError otherwise."""
        solver = self.solver
        held = solver._held
        anchored = (bool(held[solver._local_dofs].any()) or self.free.size < int((~held).sum())
                    or (solver._periodic_ties is not None and solver._periodic_ties.antiperiodic)
                    or any(kind == 'outer' and term.feature.backing == 'insulation'
                           for term, kind, _ in self.surface_parts))
        if not anchored:
            raise ValueError(f'{label}: the dc order of a model whose faces are all natural (no insulation face, no '
                             'external field) leaves A undetermined up to a constant (conducting regions, sheets and '
                             'impedance boundaries carry no dc current to fix it): hold one face (magnetic '
                             "insulation) or keep the odd orders only (harmonics 'odd')")

    def _surface_parts(self) -> list:
        """[(SurfaceTerm, kind, trace mass M (k, n, n) or None)] in solver._surfaces.terms order: kind 'interior' /
        'outer' (a ThinLayer's two-sided and one-sided terms, as sheet_terms lays them out), 'gap', 'impedance'."""
        solver = self.solver
        surfaces = solver._surfaces
        if surfaces is None:
            return []
        terms = list(surfaces.terms)
        kinds = []
        for item in solver._layers:
            if isinstance(item, ThinLayer):
                kinds += [(item, kind, edges) for kind, edges in (('interior', item.edges), ('outer', item.outer_edges))
                          if edges.size]
            else:
                kinds.append((item, 'gap' if isinstance(item, ThinGap) else 'impedance', None))
        if len(kinds) != len(terms) or any(term.feature is not item for term, (item, _, _) in zip(terms, kinds)):
            raise RuntimeError(f'{solver._label()}: the surface terms do not follow the thin-layer features '
                               '(transient_surfaces layout changed: update PeriodicSteadyState._surface_parts)')
        parts = []
        for term, (item, kind, edges) in zip(terms, kinds):
            if kind in ('interior', 'outer'):
                mass = edge_trace_mass(solver.dofs, edges, solver.axisymmetric)
            else:
                mass = None if kind == 'gap' else term.trace / item.kappa
            parts.append((term, kind, mass))
        return parts

    def _surface_blocks(self, part, order) -> np.ndarray:
        """Complex (k, m, m) blocks of one surface term at order `order` (exact per frequency; module header)."""
        term, kind, mass = part
        feature = term.feature
        omega = self.omega * float(order)
        if kind == 'gap':
            return term.stiffness.astype(np.complex128)
        if kind == 'impedance':
            if order == 0:   # the omega -> 0 limit of the Leontovich term
                return np.zeros(mass.shape, dtype=np.complex128)
            return surface_admittance(omega, feature.sigma, feature.mu_r) * mass
        if kind == 'interior':
            own, mutual = layer_admittances(omega, feature.sigma, feature.mu_r, feature.thickness)
            return np.block([[own * mass, -mutual * mass], [-mutual * mass, own * mass]]).astype(np.complex128)
        return (backed_admittance(omega, feature.sigma, feature.mu_r, feature.thickness, feature.backing)
                * mass).astype(np.complex128)

    def _bind_operators(self) -> None:
        """K of the linear elements, the eddy mass, the saturating points' curl map G (rows: point x component,
        columns: the saturating elements' dofs), the per-order surface blocks and matrices S_k (dc real), the circuit's
        G + j omega_k C and source rows S s_k."""
        import scipy.sparse   # lazy (the module imports without scipy)
        solver = self.solver
        n_dofs = solver.dofs.n_dofs
        self.stiffness = blocks_csr(solver.dofs, solver.elements, solver._linear_blocks)
        self.mass = solver._mass
        self.surface_blocks, self.surface_ops = [], []
        for position, order in enumerate(self.orders):
            blocks = [self._surface_blocks(part, order) for part in self.surface_parts]
            self.surface_blocks.append(blocks)
            surface = None
            if blocks:
                surface = blocks_matrix([SurfaceBlocks(part[0].local, block, part[0].heated)
                                         for part, block in zip(self.surface_parts, blocks)], n_dofs).tocsr()
                if order == 0:
                    surface = surface.real.tocsr()
            self.surface_ops.append(surface)
        if self.circuit is not None:
            system = self.circuit.system
            operators = [system.harmonic_operator(float(order) * self.omega) for order in self.orders]
            self.circuit_ops = np.stack([operator for operator, _ in operators])        # (n_orders, n_c, n_c)
            self.source_rows = self.source_values @ operators[0][1].T                    # (n_orders, n_c): S s_k
        else:
            self.circuit_ops = np.zeros((self.orders.size, 0, 0), dtype=np.complex128)
            self.source_rows = np.zeros((self.orders.size, 0), dtype=np.complex128)
        positions = solver._curve_positions
        self.curve = positions.size > 0
        if not self.curve:
            return
        operator = solver._operator[positions]                     # (c, q, 2, 3)
        local = solver._local_dofs[positions]                      # (c, 3)
        self.curve_dofs, inverse = np.unique(local, return_inverse=True)
        inverse = inverse.reshape(local.shape)
        count, points = operator.shape[:2]
        rows = np.broadcast_to(np.arange(count * points * 2).reshape(count, points, 2, 1), operator.shape)
        columns = np.broadcast_to(inverse[:, None, None, :], operator.shape)
        self.curl = scipy.sparse.csr_matrix((operator.ravel(), (rows.ravel(), columns.ravel())),
                                            shape=(count * points * 2, self.curve_dofs.size))
        self.curl_transpose = self.curl.T.tocsr()
        self.curve_weights = solver._weights[positions]            # (c, q)

    # --- harmonic algebra --------------------------------------------------------------------------------------
    def _prolong(self, field) -> np.ndarray:
        """(n_orders, n_free) free-set harmonics of the field unknowns (P y with ties)."""
        reduction = self.reduction
        return field if reduction is None else field[:, reduction.column] * reduction.sign

    def _restrict(self, rows) -> np.ndarray:
        """(n_orders, n_field) of free-set rows (P^T r with ties)."""
        return rows if self.restriction is None else (self.restriction @ rows.T).T

    def _norm(self, values) -> float:
        """2-norm of harmonics as RealPacking packs them (the dc's real part only)."""
        if self.packing.has_dc:
            return math.hypot(float(np.linalg.norm(values[0].real)), float(np.linalg.norm(values[1:])))
        return float(np.linalg.norm(values))

    def _full(self, unknowns) -> np.ndarray:
        """Nodal harmonics (n_orders, n_dofs): the held harmonics with the free entries of the unknowns."""
        A = self.held.copy()
        A[:, self.free] = self._prolong(unknowns[:, :self.n_field])
        return A

    def _drives(self, unknowns) -> np.ndarray:
        """(n_orders, n_bordered) conductor drive v of the border unknowns: v_0 = w_0, v_k = j k omega0 w_k."""
        border = unknowns[:, self.n_field:self.n_fb]
        return np.where((self.orders == 0)[:, None], border, self.slopes[:, None] * border)

    def _border_currents(self) -> np.ndarray:
        """(n_orders, n_bordered) prescribed net currents (drawn part) of the current-driven conductors."""
        return np.stack([self.conductor_drives[id(conductor)] for conductor in self.bordered], axis=1) \
            if self.bordered else np.zeros((self.orders.size, 0), dtype=np.complex128)

    def _port_currents(self, unknowns) -> np.ndarray:
        """(n_orders, n_ports) branch currents of the circuit's field ports."""
        return unknowns[:, self.n_fb + self.port_rows]

    def _circuit_rows(self, unknowns, A, sources=True) -> tuple:
        """(circuit rows (n_orders, n_c): (G + j omega_k C) x_k (+ S s_k) - E V_k, port voltages V (n_orders,
        n_ports)) at nodal harmonics A (held part included; a Jacobian passes the change, sources False)."""
        x = unknowns[:, self.n_fb:]
        rows = np.einsum('kij,kj->ki', self.circuit_ops, x)
        if sources:
            rows += self.source_rows
        voltages = (self.port_series * x[:, self.port_rows]
                    + self.port_voltage * self.slopes[:, None] * (A @ self.port_loads.T))
        rows[:, self.port_rows] -= voltages
        return rows, voltages

    def _surface_force(self, A) -> np.ndarray | None:
        """(n_orders, n_dofs) S_k A_k of the surface terms, None without any."""
        if not self.surface_parts:
            return None
        return np.stack([operator @ A[position] for position, operator in enumerate(self.surface_ops)])

    def _evaluate(self, unknowns) -> _State:
        """Samples of A over one period, the transient solver's _constitutive at each (forces, the saturating points'
        tangents, energies), the force harmonics and the residual."""
        solver = self.solver
        A = self._full(unknowns)
        samples = self.aft.samples(A)
        n_time = self.aft.n_time
        forces = np.empty_like(samples)
        energies = np.empty(n_time)
        tangents = None
        if self.curve:
            count, points = self.curve_weights.shape
            tangents = np.empty((n_time, count, points, 3))
        for n in range(n_time):
            evaluation = solver._constitutive(samples[n])
            forces[n] = evaluation.force
            energies[n] = float(evaluation.energy.sum())
            if tangents is not None:
                tangent = evaluation.curve_tangent
                tangents[n, ..., 0] = tangent[..., 0, 0]
                tangents[n, ..., 1] = 0.5 * (tangent[..., 0, 1] + tangent[..., 1, 0])
                tangents[n, ..., 2] = tangent[..., 1, 1]
        self.counters['aft_evaluations'] += n_time
        F = self.aft.harmonics(forces)
        rates = self.slopes[:, None] * A
        mass_rate = (self.mass @ rates.T).T
        rows = F + mass_rate - self.load
        free = self.free
        terms = [F, mass_rate, self.load]
        surface = self._surface_force(A)
        if surface is not None:
            rows += surface
            terms.append(surface)
        if self.port_coils:
            port_force = self._port_currents(unknowns) @ self.port_loads
            rows -= port_force
            terms.append(port_force)
        drives = self._drives(unknowns)
        currents = self._border_currents()
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - rates @ conductor.coupling - currents[:, b]
        circuit, voltages = self._circuit_rows(unknowns, A)
        residual = np.concatenate((self._restrict(rows[:, free]), border, circuit), axis=1)
        scale = sum(float(np.linalg.norm(term[:, free])) for term in terms) + float(np.linalg.norm(currents))
        circuit_scale = 0.0
        if self.n_circuit:
            circuit_scale = (float(np.linalg.norm(self.source_rows)) + float(np.linalg.norm(voltages))
                             + float(np.linalg.norm(np.einsum('kij,kj->ki', self.circuit_ops,
                                                              unknowns[:, self.n_fb:]))))
        return _State(unknowns, A, F, residual, self._norm(residual[:, :self.n_fb]), scale,
                      self._norm(residual[:, self.n_fb:]), circuit_scale, tangents, energies)

    def _jacobian(self, state, change) -> np.ndarray:
        """J change (n_orders, size) at `state`: K_lin + j k omega0 M + S_k per order, the saturating points'
        dH/dB(t) through the AFT, the border rows, the port loads and the circuit rows."""
        free = self.free
        dA = np.zeros((self.orders.size, self.solver.dofs.n_dofs), dtype=np.complex128)
        dA[:, free] = self._prolong(change[:, :self.n_field])
        rows = (self.stiffness @ dA.T).T + self.slopes[:, None] * (self.mass @ dA.T).T
        surface = self._surface_force(dA)
        if surface is not None:
            rows += surface
        if self.curve:
            n_time = self.aft.n_time
            tangents = state.tangents
            local = self.aft.samples(dA[:, self.curve_dofs])                        # (n, d)
            flux = (self.curl @ local.T).T.reshape(n_time, *self.curve_weights.shape, 2)
            field = np.empty_like(flux)
            field[..., 0] = tangents[..., 0] * flux[..., 0] + tangents[..., 1] * flux[..., 1]
            field[..., 1] = tangents[..., 1] * flux[..., 0] + tangents[..., 2] * flux[..., 1]
            field *= self.curve_weights[None, :, :, None]
            forces = (self.curl_transpose @ field.reshape(n_time, -1).T).T          # (n, d)
            rows[:, self.curve_dofs] += self.aft.harmonics(forces)
        if self.port_coils:
            rows -= self._port_currents(change) @ self.port_loads
        drives = self._drives(change)
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - (self.slopes[:, None] * dA) @ conductor.coupling
        circuit, _ = self._circuit_rows(change, dA, sources=False)
        return np.concatenate((self._restrict(rows[:, free]), border, circuit), axis=1)

    def _reduced_block(self, operator):
        """CSR of the free dofs of a full-numbering operator, reduced by the ties (P^T K P)."""
        block = operator.tocsr()[self.free][:, self.free].tocsr()
        return block if self.reduction is None else self.reduction.reduce(block)

    def _factorize(self, state) -> None:
        """One direct factor per kept order of K(mean tangent) + S_k + j k omega0 M (field block reduced by the ties,
        bordered by the current-driven conductors; the dc block real, its border rows by substitution) and, with a
        circuit, its Schur complement on the circuit rows (_circuit_schur); the previous factors released."""
        solver = self.solver
        self._release()
        blocks = solver._linear_blocks.copy()
        if self.curve:
            mean = state.tangents.mean(axis=0)
            tangent = np.empty(mean.shape[:-1] + (2, 2))
            tangent[..., 0, 0], tangent[..., 0, 1], tangent[..., 1, 1] = mean[..., 0], mean[..., 1], mean[..., 2]
            tangent[..., 1, 0] = mean[..., 1]
            blocks[solver._curve_positions] += curl_tangent_blocks([solver._curve_block], [tangent])[0]
        stiffness = blocks_csr(solver.dofs, solver.elements, blocks).tocsr()
        host = solver.host_solver
        for position, slope in enumerate(self.slopes):
            surface = self.surface_ops[position]
            if self.orders[position] == 0:
                operator = stiffness if surface is None else stiffness + surface
                factor = host.factorize_host(self._reduced_block(operator), real=True, symmetric=True)
            else:
                operator = stiffness + slope * self.mass
                matrix = self._reduced_block(operator if surface is None else operator + surface)
                if self.bordered:
                    matrix = solver._with_border(matrix, slope)
                factor = host.factorize_host(matrix, real=False, symmetric=True)
            self._factors[position] = factor
            if self.n_circuit:
                self._schur[position] = self._circuit_schur(position, factor)
        self.counters['preconditioner_refreshes'] += 1

    def _circuit_schur(self, position, factor) -> tuple:
        """(port responses X = F^-1 [C; 0] (n_fb, n_ports) or None at dc, port voltage factors m depth j omega_k
        (n_ports,), inverse of T = G + j omega_k C - E (diag(m R) + diag(factors) C^T X) E^T) of one order: the circuit
        rows with the field (its factor F) eliminated through the ports (C the restricted port loads). ValueError
        when T is singular."""
        order = int(self.orders[position])
        operator = self.circuit_ops[position].copy()
        rows = self.port_rows
        n_ports = rows.size
        responses = None
        scale = np.zeros(n_ports, dtype=np.complex128)
        impedance = np.diag(self.port_series).astype(np.complex128)
        if order != 0 and n_ports:
            padded = np.zeros((self.n_fb, n_ports), dtype=np.complex128)
            padded[:self.n_field] = self.port_columns.T
            responses = np.stack([np.asarray(factor.solve_host(padded[:, port])) for port in range(n_ports)], axis=1)
            scale = self.port_voltage * self.slopes[position]
            impedance = impedance + scale[:, None] * (self.port_columns @ responses[:self.n_field])
        if n_ports:
            operator[np.ix_(rows, rows)] -= impedance
        try:
            inverse = np.linalg.inv(operator)
        except np.linalg.LinAlgError:
            inverse = None
        if inverse is None or not np.all(np.isfinite(inverse)):
            raise ValueError(f"{self.solver._label()}: the equations of external circuit '{self.circuit.label}' "
                             f'closed through the coils are singular at harmonic order {order} '
                             f'({order * self.base:g} Hz): a node reached only through capacitors or current sources '
                             "has no dc solution (add a resistor to ground, or keep the odd orders: harmonics 'odd'), "
                             'or a loop of voltage sources / inductors short-circuits')
        return responses, scale, inverse

    def _release(self) -> None:
        for factor in self._factors.values():
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
        self._factors = {}
        self._schur = {}

    def _precondition(self, residual) -> np.ndarray:
        """The block-diagonal solve per order: its factor, with a circuit through the Schur complement (y0 = F^-1 r_f,
        T x = r_c + E (factors C^T y0), y = y0 + X I); the dc: circuit rows first (no field term in a dc port
        voltage), the border rows G w = r, then K w- and I-substituted."""
        out = np.empty_like(residual)
        n_field, n_fb = self.n_field, self.n_fb
        rows = self.port_rows
        for position in range(self.orders.size):
            factor = self._factors[position]
            if self.orders[position] != 0:
                values = np.asarray(factor.solve_host(residual[position, :n_fb]))
                if self.n_circuit:
                    responses, scale, inverse = self._schur[position]
                    rhs = residual[position, n_fb:].copy()
                    if rows.size:
                        rhs[rows] += scale * (self.port_columns @ values[:n_field])
                    x = inverse @ rhs
                    if rows.size:
                        values = values + responses @ x[rows]
                    out[position, n_fb:] = x
                out[position, :n_fb] = values
                continue
            real = residual[position].real
            rhs = real[:n_field].copy()
            if self.n_circuit:
                x = np.real(self._schur[position][2] @ real[n_fb:])
                rhs += x[rows] @ self.port_columns
                out[position, n_fb:] = x
            border = real[n_field:n_fb] / self.border_conductance
            rhs += border @ self.border_columns
            out[position, :n_field] = np.real(factor.solve_host(rhs))
            out[position, n_field:n_fb] = border
        return out

    # --- Newton-Krylov -----------------------------------------------------------------------------------------
    def _weighted(self, values, weight) -> np.ndarray:
        """Harmonics (n_orders, size) with the circuit rows x weight."""
        if not self.n_circuit or weight == 1.0:
            return values
        out = values.copy()
        out[:, self.n_fb:] *= weight
        return out

    def solve(self) -> PeriodicOutcome:
        """Newton on the harmonic residual from A = the held harmonics (the first step, on the factors of the rest
        tangent, solves the linearised problem), GMRES on the AFT Jacobian with the block-diagonal mean-tangent
        preconditioner (refactorised after the first step and whenever GMRES needed > REFRESH_ITERATIONS), a
        residual-norm line search (halving down to MIN_STEP: then RuntimeError); converged when the field + border
        residual is <= newton_tolerance x the size of its terms (forces, eddy and surface terms, loads, port loads,
        conductor currents) and the circuit residual likewise of its terms (hypot of both relative residuals), or at
        the rounding floor. The circuit rows [V] enter GMRES and the line search x the field / circuit scale ratio of
        the step's start (State.weight)."""
        solver = self.solver
        log = active_log()
        newton_stream = IterationStream(
            f'{solver.name}/periodic_newton', solver.name, 'solving the periodic steady state (harmonic balance)',
            'Newton-Krylov: GMRES on the harmonic Jacobian, block-diagonal mean-reluctivity preconditioner',
            'relative residual |R| / |forces + eddy terms + loads| (circuit rows likewise)', tolerance=self.tolerance,
            solve_label='periodic solve')
        gmres_stream = IterationStream(
            f'{solver.name}/periodic_gmres', solver.name, 'solving one Newton step of the harmonic balance',
            'GMRES, right-preconditioned by one direct factor per harmonic', 'relative GMRES residual',
            nested=True)
        packing = self.packing
        state = self._evaluate(np.zeros((self.orders.size, self.size), dtype=np.complex128))
        self._factorize(state)
        last_gmres = 0
        iteration = 0
        while True:
            relative = state.relative
            if log is not None:
                log.add(newton_stream, iteration, relative)
            if relative <= self.tolerance or state.at_floor():
                break
            if iteration >= self.max_iterations:
                self._release()
                raise RuntimeError(f'{solver._label()}: the harmonic-balance Newton loop did not converge in '
                                   f'{self.max_iterations} iterations (relative residual {relative:.3g} > '
                                   f'{self.tolerance:g}); raise newton_max_iterations, highest_order or time_points')
            if self.curve and (iteration == 1 or last_gmres > REFRESH_ITERATIONS):
                self._factorize(state)
            iteration += 1
            self.counters['newton_iterations'] += 1
            forcing = max(min(FORCING_MAX, math.sqrt(relative)), FORCING_FLOOR * self.tolerance / relative, 1e-14)
            weight = state.weight()

            def record(step, value, _log=log):
                if _log is not None:
                    _log.add(gmres_stream, step, value)

            direction, last_gmres, _ = gmres(
                lambda vector, _w=weight, _s=state: packing.pack(self._weighted(
                    self._jacobian(_s, packing.unpack(vector)), _w)),
                lambda vector, _w=weight: packing.pack(self._precondition(self._weighted(packing.unpack(vector),
                                                                                        1.0 / _w))),
                -packing.pack(self._weighted(state.residual, weight)), forcing, GMRES_MAX_ITERATIONS, record=record)
            self.counters['gmres_iterations'] += last_gmres
            change = packing.unpack(direction)
            merit = state.merit(weight)
            floor = FIELD_ROUNDING * math.hypot(state.scale, weight * state.circuit_scale)
            step = 1.0
            trial = self._evaluate(state.unknowns + change)
            while trial.merit(weight) > (1.0 - RESIDUAL_DECREASE * step) * merit + floor and step > MIN_STEP:
                step *= 0.5
                self.counters['line_search_steps'] += 1
                trial = self._evaluate(state.unknowns + step * change)
            if trial.merit(weight) > merit + floor:
                self._release()
                raise RuntimeError(f'{solver._label()}: the harmonic-balance line search found no decrease down to '
                                   f'step {MIN_STEP:g} (residual norm {merit:.3g} -> {trial.merit(weight):.3g}); raise '
                                   'highest_order or time_points')
            state = trial
        self._release()
        self.relative_residual = state.relative
        self._publish(state, iteration)
        labels = tuple(f't = {self._sample_time(number):.6g} s ({number} / {self.n_samples} of the period)'
                       for number in range(1, self.n_samples + 1))
        return PeriodicOutcome(labels, self.summary())

    # --- results -----------------------------------------------------------------------------------------------
    def _sample_time(self, number) -> float:
        return number * self.period / self.n_samples

    def _publish(self, state, iterations) -> None:
        """Harmonics of every result (coils with the circuit ports' currents, conductors, element fields, probes),
        period means (eddy and surface loss, input power, stored energy), the core-loss windows, the harmonic_analysis
        tables and the external circuit's period (FieldCircuit.set_periodic: its series and circuit_probe samples at
        the AFT times)."""
        solver = self.solver
        orders, slopes = self.orders, self.slopes
        A = state.A
        rates = slopes[:, None] * A
        self.A, self.rates = A, rates
        port_currents = self._port_currents(state.unknowns)
        for port, coil in enumerate(self.port_coils):
            self.coil_currents[id(coil)] = port_currents[:, port].copy()
        drives = self._drives(state.unknowns)
        conductor_drive, conductor_current = {}, {}
        for conductor in solver.conductors:
            key = id(conductor)
            if conductor.drive == 'current':
                v = drives[:, self.bordered.index(conductor)]
                current = self.conductor_drives[key]
            else:
                v = self.conductor_drives[key]
                current = conductor.conductance * v - rates @ conductor.coupling
            conductor_drive[key], conductor_current[key] = v, current
        self.conductor_drive, self.conductor_current = conductor_drive, conductor_current
        depth = solver.depth
        coil_values = {}
        for coil in solver.coils:
            current = self.coil_currents[id(coil)]
            linkage = depth * (A @ coil.load)
            coil_values[id(coil)] = (current, coil.resistance * current + slopes * linkage, linkage)
        self.coil_values = coil_values
        # period means per depth (scalars: x depth x the window mirror factor)
        mass_rate = (self.mass @ rates.T).T
        loss = mean_product(rates, mass_rate, orders)
        supplied = mean_product(self.field_load, rates, orders)
        for port, coil in enumerate(self.port_coils):   # the circuit's power into the field through the coil
            supplied += mean_product(port_currents[:, port], rates @ coil.load, orders)
        for conductor in solver.conductors:
            v, current = conductor_drive[id(conductor)], conductor_current[id(conductor)]
            loss += conductor.conductance * mean_product(v, v, orders) - 2.0 * mean_product(
                v, rates @ conductor.coupling, orders)
            supplied += mean_product(v, current, orders)
        if solver.external is not None:   # the work of the held potential: its reaction . dA_held / dt
            ids = solver.external.dofs
            reaction = state.F[:, ids] + mass_rate[:, ids] - self.load[:, ids]   # load: the voltage-driven ones
            for conductor in self.bordered:
                reaction -= conductor_drive[id(conductor)][:, None] * conductor.coupling[None, ids]
            if self.port_coils:
                reaction -= port_currents @ self.port_loads[:, ids]
            surface = self._surface_force(A)
            if surface is not None:
                reaction += surface[:, ids]
            supplied += mean_product(reaction, rates[:, ids], orders)
        surface_loss, surface_energy = self._surface_values(A)
        self.loss, self.supplied = depth * loss, depth * supplied
        self.surface_loss = depth * surface_loss
        self.stored = depth * (float(state.energies.mean()) + surface_energy)
        # element harmonics
        local = A[:, solver._local_dofs]                                            # (k, w, 3)
        self.mean_flux = np.einsum('wcn,kwn->kwc', solver._mean_operator, local)     # (k, w, 2)
        element_drive = np.zeros((orders.size, solver.elements.size), dtype=np.complex128)
        for conductor in solver.conductors:
            element_drive[:, conductor.mask[solver.elements]] = conductor_drive[id(conductor)][:, None]
        self.element_drive = element_drive
        mean_rate = np.einsum('wn,kwn->kw', solver._basis, rates[:, solver._local_dofs]) / solver._measure
        density = np.zeros((orders.size, solver.window.size), dtype=np.complex128)
        for coil in solver.coils:
            density[:, coil.winding] += (coil.direction * coil.turns / coil.area) * self.coil_currents[id(coil)][:, None]
        density[:, solver.elements] += solver._sigma_eddy * (solver._mean_drive * element_drive - mean_rate)
        self.density = density
        self._core_losses()
        self._fill_harmonic_analysis()
        if self.circuit is not None:
            x = state.unknowns[:, self.n_fb:]
            empty = np.zeros(0, dtype=bool)
            self.circuit.set_periodic([HarmonicResult(float(order) * self.omega, x[position].copy(), empty, (),
                                                      self.source_values[position].copy())
                                       for position, order in enumerate(orders)], self.period, self.aft.n_time)
        self.results = {'iterations': iterations}

    def _surface_values(self, A) -> tuple:
        """(loss, stored energy) period means per depth of the surface terms at nodal harmonics A, and per feature
        self.layer_values {feature: [loss, energy]} per depth: per order (omega_k / 2) Im(a^H B_k a) and Re(a^H B_k
        a) / 4, the dc 0.5 a^T B_0 a (thin_layers.surface_loss_and_energy per harmonic)."""
        self.layer_values = {}
        total_loss = total_energy = 0.0
        for index, (term, _, _) in enumerate(self.surface_parts):
            values = A[:, term.local]                                                  # (n_orders, k, m)
            loss = energy = 0.0
            for position, order in enumerate(self.orders):
                product = complex(np.einsum('ki,kij,kj->', values[position].conj(),
                                            self.surface_blocks[position][index], values[position]))
                if order == 0:
                    energy += 0.5 * product.real
                else:
                    loss += 0.5 * self.omega * float(order) * product.imag
                    energy += 0.25 * product.real
            entry = self.layer_values.setdefault(term.feature, [0.0, 0.0])
            entry[0] += loss
            entry[1] += energy
            total_loss += loss
            total_energy += energy
        return total_loss, total_energy

    def layer_results(self, layer) -> dict:
        """Of a thin layer, gap or impedance boundary, period means x depth and the window mirror factor: loss [W]
        (None for a gap), energy [J] (mean stored), dissipated [J] (loss x period; None for a gap)."""
        if self.results is None or layer not in self.layer_values:
            raise RuntimeError(f"{self.solver._label()}: no periodic surface values of '{layer.name}'")
        loss, energy = self.layer_values[layer]
        scale = self.solver.depth * self.solver.window_mirror_factor
        gap = isinstance(layer, ThinGap)
        return {'loss': None if gap else scale * loss, 'energy': scale * energy,
                'dissipated': None if gap else scale * loss * self.period}

    def _mean_field_harmonics(self, positions) -> np.ndarray:
        """(n_orders, len(positions), 2) harmonics of the element-mean H at FEM element positions (one more pass of
        _constitutive over the samples)."""
        samples = self.aft.samples(self.A)
        values = np.empty((self.aft.n_time, positions.size, 2))
        for n in range(self.aft.n_time):
            values[n] = self.solver._constitutive(samples[n]).mean_field[positions]
        self.counters['aft_evaluations'] += self.aft.n_time
        return self.aft.harmonics(values)

    def _core_losses(self) -> None:
        """Feed the core-loss windows (core_loss.TimeDomainCoreLoss) the element-mean B over whole periods, until
        every region's window closed once; q_core = the densities."""
        solver = self.solver
        core = solver._core_time
        self.core_density = None
        if core is None:
            return
        positions = solver._core_positions
        flux = np.real(self.aft.samples(self.mean_flux[:, positions]))                # (n, c, 2)
        weights = solver._measure[positions] * solver.depth * solver.window_mirror_factor
        dt = self.period / self.aft.n_time
        core.reset(flux[0])
        cycles = int(math.ceil(float(core.periods.max()) / self.period * (1.0 + 1e-9)))
        if cycles > MAX_CORE_CYCLES:
            raise ValueError(f'{solver._label()}: a core_loss period of {float(core.periods.max()):g} s spans more '
                             f'than {MAX_CORE_CYCLES} periods of the steady state ({self.period:g} s)')
        previous = flux[0]
        for _ in range(cycles):
            for n in range(1, self.aft.n_time + 1):
                current = flux[n % self.aft.n_time]
                core.accept(current, previous, dt, weights)
                previous = current
        self.core_density = np.zeros(solver.window.size)
        self.core_density[solver.elements[positions]] = core.total_density

    def _element_field_harmonics(self, name) -> np.ndarray:
        """(n_orders, n_elements) harmonics of an element field of the harmonic_analysis (HARMONIC_FIELD_CHOICES)."""
        solver = self.solver
        out = np.zeros((self.orders.size, solver.window.size), dtype=np.complex128)
        if name in ('B_x', 'B_y'):
            out[:, solver.elements] = self.mean_flux[..., 'xy'.index(name[-1])]
        elif name in ('H_x', 'H_y'):
            field = self._mean_field_harmonics(np.arange(solver.elements.size))
            out[:, solver.elements] = field[..., 'xy'.index(name[-1])]
        elif name == 'J_z':
            out = self.density.copy()
        elif name == 'A_z':
            out = self.A[:, solver.dofs.element_dofs].mean(axis=-1)
        else:
            raise ValueError(f'{solver._label()}: no harmonics of the field {name!r}')
        return out

    def _probe_harmonics(self, component, element, reference) -> np.ndarray:
        """(n_orders,) harmonics of a probe series (B_abs, H_x, H_y through the samples)."""
        solver = self.solver
        if component == 'A_z':
            values = [lagrange_at(solver.dofs, self.A[k], np.array([element]), reference[None, None, :])[0][0, 0]
                      for k in range(self.orders.size)]
            return np.array(values, dtype=np.complex128)
        if component == 'J_z':
            return self.density[:, element].copy()
        position = int(np.searchsorted(solver.elements, element))
        if position >= solver.elements.size or solver.elements[position] != element:
            raise ValueError(f'{solver._label()}: probe element {element} is no FEM element')
        if component in ('B_x', 'B_y'):
            return self.mean_flux[:, position, 'xy'.index(component[-1])].copy()
        if component in ('H_x', 'H_y'):
            return self._mean_field_harmonics(np.array([position]))[:, 0, 'xy'.index(component[-1])]
        flux = np.real(self.aft.samples(self.mean_flux[:, position]))                 # (n, 2) B_abs
        return self.aft.harmonics(np.hypot(flux[:, 0], flux[:, 1]))

    def _signal_harmonics(self) -> dict:
        """{signal: (n_orders,) harmonics} of the harmonic_analysis series (solver._signal_names order): terminal coil
        current / voltage / flux linkage, conductor current / voltage, probes."""
        solver = self.solver
        values = {}
        for coil in solver.coils:
            current, voltage, linkage = self.coil_values[id(coil)]
            values.update({f'{coil.name}_current': current, f'{coil.name}_voltage': coil.mirror_factor * voltage,
                           f'{coil.name}_flux_linkage': coil.mirror_factor * linkage})
        for conductor in solver.conductors:
            values.update({f'{conductor.name}_current': conductor.current_factor
                           * self.conductor_current[id(conductor)],
                           f'{conductor.name}_voltage': solver.depth * self.conductor_drive[id(conductor)]})
        for probe, element, reference, name in solver.probes:
            values[name] = self._probe_harmonics(probe.field_component, element, reference)
        return values

    def _fill_harmonic_analysis(self) -> None:
        """The harmonic_analysis feature (if any) gets these harmonics as its one closed window (its period a whole
        multiple n of the steady state's: its order m = n x the order here; ValueError otherwise)."""
        recorder = self.solver.harmonics
        if recorder is None:
            return
        ratio = recorder.period / self.period
        multiple = int(round(ratio))
        if multiple < 1 or abs(ratio - multiple) > 1e-9 * ratio:
            raise ValueError(f"{self.solver._label()}: harmonic_analysis '{recorder.name}' has period "
                             f'{recorder.period:g} s, no whole multiple of the steady state period {self.period:g} s')

        def coefficients(harmonics):
            harmonics = np.asarray(harmonics)
            out = np.zeros((recorder.n_harmonics + 1,) + harmonics.shape[1:], dtype=np.complex128)
            for position, order in enumerate(self.orders):
                target = int(order) * multiple
                if target <= recorder.n_harmonics:
                    out[target] = harmonics[position]
            return out

        signals = self._signal_harmonics()
        recorder.set_periodic(coefficients(self._element_field_harmonics(recorder.field)),
                              {name: coefficients(signals[name]) for name in recorder.signal_names},
                              recorder.period * recorder.n_periods, self.relative_residual)

    def select_sample(self, number) -> None:
        """Show the steady state at t = number x T / n_samples (1-based; n_samples = the period's end): nodal A, the
        element fields as the time step publishes them (B, H, J_z, instantaneous q_eddy; w_hyst 0, q_core the period's
        core-loss density), coil and conductor values, a probe sample at that time."""
        solver = self.solver
        if self.results is None:
            raise ValueError(f'{solver._label()}: select_periodic_sample before solve_periodic_steady_state')
        if not 1 <= int(number) <= self.n_samples:
            raise ValueError(f'{solver._label()}: periodic sample {number} outside 1..{self.n_samples}')
        time = self._sample_time(int(number))
        orders, omega = self.orders, self.omega
        values = at_time(self.A, orders, omega, time)
        rate = at_time(self.rates, orders, omega, time)
        evaluation = solver._constitutive(values)
        drive = at_time(self.element_drive, orders, omega, time)
        for coil in solver.coils:
            current, voltage, linkage = (float(at_time(series, orders, omega, time))
                                         for series in self.coil_values[id(coil)])
            coil.current, coil.voltage, coil.flux_linkage = current, voltage, linkage
        for conductor in solver.conductors:
            v = float(at_time(self.conductor_drive[id(conductor)], orders, omega, time))
            conductor.drive_value, conductor.voltage = v, v * solver.depth
            conductor.current = float(at_time(self.conductor_current[id(conductor)], orders, omega, time))
        solver._element_drive[...] = drive
        count, elements = solver.window.size, solver.elements
        fields = {}
        mean_B, mean_H = evaluation.mean_flux, evaluation.mean_field
        for name, value in (('B_x', mean_B[:, 0]), ('B_y', mean_B[:, 1]), ('B_abs', np.hypot(mean_B[:, 0],
                                                                                              mean_B[:, 1])),
                            ('H_x', mean_H[:, 0]), ('H_y', mean_H[:, 1])):
            fields[name] = np.zeros(count)
            fields[name][elements] = value
        fields['J_z'] = at_time(self.density, orders, omega, time)
        # instantaneous q_eddy: the formula of the transient _finish_step (keep both in step)
        sigma = solver._sigma_eddy
        local_rate = rate[solver._local_dofs]
        q_eddy = np.zeros(count)
        if solver.axisymmetric:
            gap = drive[:, None] * solver._drive_points - local_rate @ solver._basis_values.T
            q_eddy[elements] = sigma * np.einsum('wq,wq->w', solver._weights, gap * gap) / solver._measure
        else:
            rate_sum = local_rate.sum(axis=1)
            q_eddy[elements] = sigma * ((np.einsum('wi,wi->w', local_rate, local_rate) + rate_sum ** 2) / 12.0
                                        - 2.0 * drive * rate_sum / 3.0 + drive ** 2)
        fields['q_eddy'] = q_eddy
        fields['w_hyst'] = np.zeros(count)
        fields['q_core'] = self.core_density if self.core_density is not None else np.zeros(count)
        solver._element_values = fields
        solver.values = values
        solver.time = time
        xp = solver.xp
        for name in TRANSIENT_FIELD_NAMES:
            solver._state[name][...] = xp.asarray(fields[name], dtype=DTYPE)
        solver._record_probes(time)
        self.selected = int(number)

    def scalars(self) -> dict:
        """Periodic-mode scalars of the type's names (x the window mirror factor): eddy_loss = the period-mean eddy
        loss [W], eddy_energy / input_energy the energies per period [J], magnetic_energy the period-mean stored
        energy [J] (surface terms included), energy_balance_error = (input - eddy loss - surface loss) x period (the
        harmonic truncation / aliasing), hysteresis_energy and numerical_dissipation 0; per thin layer / impedance
        boundary <feature>_loss [W] (period mean) and with them surface_loss_energy [J] (per period); coil / conductor
        values of the shown sample; core-loss region totals; the harmonic_analysis scalars."""
        solver = self.solver
        if self.results is None:
            return {}
        factor = solver.window_mirror_factor
        values = {'hysteresis_energy': 0.0, 'eddy_energy': factor * self.loss * self.period,
                  'eddy_loss': factor * self.loss, 'input_energy': factor * self.supplied * self.period,
                  'magnetic_energy': factor * self.stored, 'numerical_dissipation': 0.0,
                  'energy_balance_error': factor * (self.supplied - self.loss - self.surface_loss) * self.period}
        lossy = [feature for feature in self.layer_values if not isinstance(feature, ThinGap)]
        if lossy:
            values['surface_loss_energy'] = factor * self.surface_loss * self.period
            values.update({f'{feature.name}_loss': self.layer_results(feature)['loss'] for feature in lossy})
        values.update({f'{region.name}_loss': region.loss for region in solver._core_losses.regions})
        for coil in solver.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in solver.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.voltage})
        if solver.harmonics is not None:
            values.update(solver.harmonics.scalars())
        return values

    def work_counters(self) -> dict:
        return {f'periodic_{name}': value for name, value in self.counters.items()}

    def summary(self) -> str:
        counters = self.counters
        return (f'harmonic balance on {self.orders.size} orders of {self.base:.6g} Hz (highest '
                f'{int(self.orders.max())}), {self.aft.n_time} time samples per period, '
                f"{counters['newton_iterations']} Newton iterations, {counters['gmres_iterations']} GMRES iterations, "
                f"{counters['preconditioner_refreshes']} preconditioner set-ups ({self.orders.size} factors each), "
                f'relative residual {self.relative_residual:.2e}; eddy loss '
                f'{self.solver.window_mirror_factor * self.loss:.6g} W (period mean)'
                + (f', surface loss {self.solver.window_mirror_factor * self.surface_loss:.6g} W'
                   if self.surface_parts else '')
                + (f", external circuit '{self.circuit.label}' ({self.n_circuit} unknowns per order)"
                   if self.circuit is not None else '')
                + (f', {self.n_field} tied unknowns' if self.reduction is not None else ''))
