"""Periodic steady state of magnetic_fields_transient_3d (MagneticTransientFEMPhysics3D: A on Nedelec edge elements)
solved directly by harmonic balance, for the periodic_steady_state study. PeriodicSteadyState3D takes the Newton-Krylov
driver of the 2D study (periodic_fem.PeriodicSteadyState: Newton with a residual line search, GMRES on the harmonic
Jacobian, the refresh rule of the per-order factors, tolerances and floors; harmonic_balance's spectra, AFT, packing)
and replaces everything that knows the element: the drives, the residual, the Jacobian, the factors and the results.

Unknowns per kept order k of the base frequency f0 (x(t) = X_0 + Re sum_k>0 X_k exp(j k omega0 t), s_k = j k omega0; a
sine drive of phase phi is X = -j exp(j phi)): the free edge dofs A_k (with periodic ties their class roots y_k), the
drive w_k of every current-driven solid conductor (the driver's border) and the current I_k of every voltage-driven coil
(the driver's circuit rows, in volts). Residual of order k, on the free rows
    F_k(A) + (K + M_alpha) A_k + s_k M_sigma A_k + sum_b V_b,k c_b - sum_c I_c,k load_c - L_k = 0
with F_k the k-th harmonic of the saturating elements' force int H(B(t)) . curl W dV (the time steps' own
_nonlinear_terms at the AFT samples), K the linear elements' curl matrix, M_alpha the gauge mass, M_sigma the eddy mass
and L_k the current-driven coils (I load), the applied-field faces and, at k = 0, the remanence load int nu B_r . curl
W. An external field's held lift f_k A0 is part of A_k. Voltage-driven coils (drawn winding, m its mirror factor):
    R I_k + s_k load . A_k - V_k / m = 0,    at dc I_0 = V_0 / (m R).

Solid conductors with terminals (SolidConductor3D; E = -dA/dt - V grad phi0, g = G phi0, c = M_sigma g, G_c = g . c; the
sign of the coupling is the time steps', opposite to the 2D class): the drawn net current that enters at plus is
    I_k = G_c V_k + s_k c . A_k    (A_k with its held part).
Voltage drive: V_k = V_terminal,k / voltage_factor is known and only loads the field rows. Current drive: this is the
border row with I_k = I_terminal,k / current_factor prescribed and V_k = s_k w_k (V_0 = w_0): the matrix
[[K + s M, s c], [s c^T, s G_c]] of the time steps' _bordered_matrix, complex symmetric. At dc the rate of A is 0, so A
does not enter the row at all: I_0 = G_c V_0 with G_c > 0, always solvable, and the field follows from its load -V_0 c
with the unbordered dc factor. c is orthogonal to the gradient of every potential that is 0 on the terminals, so the
gauge argument below holds with conductors too, as long as insulation faces join the two terminals: they are the return
path of the net current. Without one (free faces or periodic cuts all around) a free gradient, 1 on one terminal and 0
on the other, sees the net current and only M_alpha holds it: _check_return_path refuses that solution.

Periodic / sector conditions of either sign (NedelecMagnetics3D's ties x_free = P y, one class root per tied dof set)
hold at every time, so for each harmonic alike: the residual and the Jacobian are formed on all dofs and restricted once
(_restrict: P^T), the unknowns prolonged once (_prolong: P; at degree 2 a row of P may hold two entries), the factors
are those of P^T (K + s M) P. The totals count the copies through the window mirror factor.

Gauge: the time steps' own regularisation, alpha A with alpha = gauge_regularization nu0 / (mu_e L^2) on every element,
enters every order unchanged and real, as in the step operator. At dc the eddy term vanishes, conducting regions
included, and the curl-curl matrix alone is singular (every gradient is in its kernel); K + M_alpha is symmetric
positive definite, and every load (coil curl T, n x H, remanence) is orthogonal to the discrete gradients, so the
gradient part of A_0 is 0 and the field does not depend on alpha beyond its relative size: no anchor and no pin is
needed whatever the faces are (2D: _check_dc). magnetic_fields_ac_3d has the same term without the factor 1 / mu_e: the
two agree to order gauge_regularization.

Preconditioner per order: one complex symmetric direct factor F_k of K(period-mean tangent) + M_alpha + s_k M_sigma with
the current-driven conductors' border (dc: real, without it), and the Schur complement Z_k = R + s_k C^T F_k^-1 C on the
voltage coils (C their restricted loads). A linear model thus solves in one Newton step, order by order
magnetic_fields_ac_3d's system. The factors dominate the memory (orders x one complex 3D factor) and the time of a
set-up.

The Jacobian keeps the tangent pulled back to the reference tetrahedron, T = P^T dH/dB P |det J| w (P = J / det J; 6
values), per saturating element, rule point and time sample; degree 1 (constant curl) sums it over the rule points."""
import math

import numpy as np

from ...core.model_check import model_check_of
from ...fem.assembly3d import nedelec_curl_tangent_blocks_3d, rule_values_3d
from ...fem.elements3d import tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.cudss_factor import release_factor
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .harmonic_balance import (AFT, RealPacking, at_time, base_frequency, kept_orders, mean_product, spectrum_orders,
                               time_points, waveform_spectrum)
from .nedelec_common3d import AXES, POST_CHUNK
from .periodic_fem import MAGNITUDE_SAMPLES, PeriodicSteadyState, _State, magnitude_harmonics
from .periodic_scope3d import PERIODIC_3D_REFUSALS
from .solver_transient_fem3d import ENERGY_NAMES, NONLINEAR_CHUNK
from .transient_points3d import rule_basis

_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))   # fem.assembly3d order of a symmetric tensor's 6 values
# largest share of the gauge term in the work A . (forces) of a solved field with solid conductors: a well-posed one has
# about gauge_regularization, a net current without a return path about 1 (_check_return_path)
_GAUGE_SHARE = 0.5


def _congruence(maps) -> np.ndarray:
    """(m, 6, 6) G with (P^T D P)_i = sum_j G_ij D_j in _PAIRS order, for maps P (m, 3, 3)."""
    out = np.empty((maps.shape[0], 6, 6))
    for row, (a, b) in enumerate(_PAIRS):
        for column, (c, d) in enumerate(_PAIRS):
            out[:, row, column] = maps[:, c, a] * maps[:, d, b]
            if c != d:
                out[:, row, column] += maps[:, d, a] * maps[:, c, b]
    return out


class _PortState(_State):
    """A Newton state; while its field is still at rest (voltage drives only: no field term yet) `rest_weight()` gives
    the circuit rows' weight."""
    rest_weight = None

    def weight(self) -> float:
        if self.scale > 0.0 or self.rest_weight is None:
            return super().weight()
        return self.rest_weight()


class PeriodicSteadyState3D(PeriodicSteadyState):
    """Harmonic-balance periodic steady state of one MagneticTransientFEMPhysics3D (module header). Interface as the 2D
    class: __init__(solver, **options) binds, solve() -> PeriodicOutcome, select_sample(k), scalars(), summary()."""

    # --- binding -----------------------------------------------------------------------------------------------
    def _ensure_built(self) -> None:
        if self.solver._host_dirty:
            self.solver._build()

    def _refuse(self) -> None:
        solver = self.solver
        refused = [entry.message() for entry in PERIODIC_3D_REFUSALS if entry.built(solver)]
        if refused:
            raise ValueError(f'{solver._label()}: ' + '; '.join(refused))
        if not solver.elements.size:
            raise ValueError(f'{solver._label()}: no FEM element')

    def _bind_drives(self, period, highest_order, harmonics, requested_points) -> None:
        """Spectra of the coils, applied-field faces, external fields and solid conductors, the base frequency, the kept
        orders and the AFT, the harmonics of the loads, the held lift, the coil and conductor drives, the layout of the
        unknowns."""
        solver = self.solver
        label = solver._label()
        self.port_coils = list(solver._voltage_coils)
        ports = {id(coil): position for position, coil in enumerate(self.port_coils)}
        try:
            drives = [(coil, waveform_spectrum(coil.waveform, coil.amplitude)) for coil in solver.coils]
            drives += [(boundary, waveform_spectrum(boundary.waveform)) for boundary in solver.boundaries
                       if boundary.load is not None]
            drives += [(external, waveform_spectrum(external.waveform)) for external in solver.external_fields]
            drives += [(conductor, waveform_spectrum(conductor.waveform, conductor.amplitude))
                       for conductor in solver.conductors]
            self.base = base_frequency([frequency for _, (_, tones) in drives for frequency, _ in tones], period)
            spectra = [(item, spectrum_orders(spectrum, self.base)) for item, spectrum in drives]
            # the isotropic B-H laws are odd in B: only a dc drive or a remanence brings even orders
            even_needed = any(0 in orders for _, orders in spectra) or solver._remanence_load is not None
            self.orders = kept_orders(harmonics, highest_order,
                                      {order for _, orders in spectra for order in orders if order > 0}, even_needed)
            self.aft = AFT(self.orders, time_points(self.orders, requested_points))
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.period = 1.0 / self.base
        self.omega = 2.0 * math.pi * self.base
        self.slopes = 1j * self.omega * self.orders.astype(np.float64)   # d/dt of each order
        index = {int(order): position for position, order in enumerate(self.orders)}
        n_orders, n_dofs = self.orders.size, solver.dofs.n_dofs
        self.load = np.zeros((n_orders, n_dofs), dtype=np.complex128)
        self.held = np.zeros((n_orders, n_dofs), dtype=np.complex128)
        self.coil_currents = {id(coil): np.zeros(n_orders, dtype=np.complex128) for coil in solver.coils}
        self.port_drive = np.zeros((n_orders, len(self.port_coils)), dtype=np.complex128)   # V_k / m of the drawn coil
        externals = {id(external) for external in solver.external_fields}
        # solid conductors, drawn part: the known terminal voltages (0 for the bordered ones) and the net currents
        conductors = {id(conductor): position for position, conductor in enumerate(solver.conductors)}
        self.bordered = list(solver._bordered)   # current drive (circuit drives are refused)
        self.bordered_positions = np.array([conductors[id(conductor)] for conductor in self.bordered], dtype=np.int64)
        self.known_voltages = np.zeros((n_orders, len(conductors)), dtype=np.complex128)
        self.conductor_drives = {id(conductor): np.zeros(n_orders, dtype=np.complex128) for conductor in self.bordered}
        for item, orders in spectra:
            for order, value in orders.items():
                if order not in index:
                    raise ValueError(f"{label}: the drive '{item.name}' has harmonic order {order} of {self.base:g} "
                                     f'Hz, which the kept orders {self.orders.tolist()} leave out')
                k = index[order]
                if id(item) in ports:
                    self.port_drive[k, ports[id(item)]] += value / item.mirror_factor
                elif id(item) in externals:
                    self.held[k] += value * item.lift
                elif id(item) in self.conductor_drives:
                    self.conductor_drives[id(item)][k] += value / item.current_factor
                elif id(item) in conductors:
                    self.known_voltages[k, conductors[id(item)]] += value / item.voltage_factor
                else:
                    self.load[k] += value * item.load
                    if id(item) in self.coil_currents:
                        self.coil_currents[id(item)][k] += value
        self.port_resistance = np.array([coil.resistance for coil in self.port_coils], dtype=np.float64)
        self.has_dc = bool(self.orders[0] == 0)
        if self.has_dc:
            ideal = [coil.name for coil in self.port_coils if not coil.resistance > 0.0]
            if ideal:
                raise ValueError(f"{label}: voltage-driven coil(s) {', '.join(ideal)} have no resistance (no sigma_dc "
                                 'on the winding), so their dc current is undetermined: give the winding material '
                                 "sigma_dc, or keep the odd orders only (harmonics 'odd', without a dc drive or "
                                 'remanence)')
            if solver._remanence_load is not None:
                self.load[0] += solver._remanence_load
        # unknowns per order: [free dofs or their class roots | current-driven conductors' drives w | voltage-coil
        # currents], the last ones as the driver's circuit rows
        self.free = solver._free
        self.reduction = solver._reduction
        self.prolongation = None if self.reduction is None else self.reduction.prolongation   # P, x_free = P y
        self.restriction = None if self.prolongation is None else self.prolongation.T.tocsr()
        self.n_field = int(solver._n_unknowns)
        self.n_fb = self.n_field + len(self.bordered)
        self.n_circuit = len(self.port_coils)
        self.size = self.n_fb + self.n_circuit
        self.packing = RealPacking(self.orders, self.size)
        self.port_loads = (np.stack([coil.load for coil in self.port_coils]) if self.port_coils
                           else np.zeros((0, n_dofs)))
        self.port_columns = np.zeros((self.n_circuit, self.n_fb))   # on the factors' rows (0 on the border)
        self.port_columns[:, :self.n_field] = self._restrict(self.port_loads[:, self.free])
        self.couplings = np.array([conductor.coupling for conductor in solver.conductors],
                                  dtype=np.float64).reshape(len(conductors), n_dofs)
        self.conductances = np.array([conductor.conductance for conductor in solver.conductors], dtype=np.float64)
        self.border_couplings = self.couplings[self.bordered_positions]
        self.border_columns = self._restrict(self.border_couplings[:, self.free])
        self.border_conductance = self.conductances[self.bordered_positions]
        # driver branches this study does not have yet (periodic_scope3d)
        self.circuit = self.devices = self.band = self.hysteresis = None
        self.magnets = self.dc_only = False

    def _bind_operators(self) -> None:
        """The constant matrices of the build's pattern and the saturating elements' reference data."""
        solver = self.solver
        dofs = solver.dofs
        self.stiffness_data = solver._curl_data + solver._gauge_data
        self.stiffness = solver._pattern.full(self.stiffness_data)
        self.mass = solver._sigma_matrix
        nonlinear = solver._nonlinear
        self.curve = bool(nonlinear.size)
        self.curve_groups = [nonlinear[start:start + NONLINEAR_CHUNK]
                             for start in range(0, nonlinear.size, NONLINEAR_CHUNK)]   # = the solver's groups
        if not self.curve:
            return
        rule, _, curls = rule_basis(solver.order, 2 * solver.order)
        self.rule_weights = rule.weights
        points = 1 if solver.order == 1 else rule.weights.size   # a constant curl: the rule summed into one tangent
        self.reference_curls = np.ascontiguousarray(curls[:points].transpose(0, 2, 1)).reshape(-1, dofs.n_local)
        self.tangent_points = points
        self.curve_dofs = np.unique(dofs.element_dofs[nonlinear])
        self.curve_index = [np.searchsorted(self.curve_dofs, dofs.element_dofs[chunk]) for chunk in self.curve_groups]
        self.curve_maps = []   # per group (m, 6, 6): D -> P^T D P |det J|
        for chunk in self.curve_groups:
            geometry = tetrahedron_geometry(dofs.mesh, chunk)
            maps = geometry.jacobian / geometry.determinant[:, None, None]
            self.curve_maps.append(_congruence(maps) * np.abs(geometry.determinant)[:, None, None])

    # --- harmonic algebra --------------------------------------------------------------------------------------
    def _prolong(self, field) -> np.ndarray:
        """(n_orders, n_free) free-set harmonics of the field unknowns: P y with ties, whose rows may hold two entries
        at degree 2 (the driver's column / sign form knows one)."""
        return field if self.prolongation is None else (self.prolongation @ field.T).T

    def _voltages(self, unknowns) -> np.ndarray:
        """(n_orders, solid conductors) drawn terminal voltages: the prescribed ones and the border unknowns'."""
        voltages = self.known_voltages.copy()
        voltages[:, self.bordered_positions] = self._drives(unknowns)
        return voltages

    def _pulled_tangent(self, group, tangent) -> np.ndarray:
        """(m, p, 6) reference-frame weighted tangent of a group's dH/dB (m, q, 6)."""
        pulled = np.einsum('mij,mqj->mqi', self.curve_maps[group], tangent) * self.rule_weights[None, :, None]
        return pulled if self.tangent_points > 1 else pulled.sum(axis=1, keepdims=True)

    def _curve_vector(self, samples) -> np.ndarray:
        """(n_dofs,) A on the saturating elements from its entries on self.curve_dofs (0 elsewhere: never read)."""
        values = np.zeros(self.solver.dofs.n_dofs)
        values[self.curve_dofs] = samples
        return values

    def _saturating_force(self, A) -> tuple:
        """(harmonics (n_orders, n_dofs) of int H(B(t)) . curl W dV of the saturating elements, (pulled tangents per
        group (n_time, m, p, 6), period-mean dH/dB per group (m, q, 6)), their stored energy per sample (n_time,))."""
        n_time = self.aft.n_time
        samples = self.aft.samples(A[:, self.curve_dofs])
        forces, energies = np.empty_like(samples), np.empty(n_time)
        pulled = [np.empty((n_time, chunk.size, self.tangent_points, 6)) for chunk in self.curve_groups]
        means = [0.0] * len(self.curve_groups)
        for n in range(n_time):
            force, energies[n], tangents, _ = self.solver._nonlinear_terms(self._curve_vector(samples[n]),
                                                                           tangents=True)
            forces[n] = force[self.curve_dofs]
            for group, tangent in enumerate(tangents):
                pulled[group][n] = self._pulled_tangent(group, tangent)
                means[group] = means[group] + tangent / n_time
        self.counters['aft_evaluations'] += n_time
        F = np.zeros(A.shape, dtype=np.complex128)
        F[:, self.curve_dofs] = self.aft.harmonics(forces)
        return F, (pulled, means), energies

    def _tangent_force(self, pulled, dA) -> np.ndarray:
        """(n_orders, curve dofs) harmonics of int (dH/dB(t) curl dA(t)) . curl W dV of the saturating elements."""
        n_time, n_curve = self.aft.n_time, self.curve_dofs.size
        samples = self.aft.samples(dA[:, self.curve_dofs])
        forces = np.zeros(samples.shape)   # C-contiguous: scatter_add writes through its flat views
        for index, tangents in zip(self.curve_index, pulled):
            block = max(1, NONLINEAR_CHUNK // index.shape[0])   # samples at once: bounded (rows, 3 p) temporaries
            for start in range(0, n_time, block):
                stop = min(start + block, n_time)
                shape = (stop - start, index.shape[0], self.tangent_points, 3)
                curl = np.einsum('tmn,rn->tmr', samples[start:stop][:, index], self.reference_curls).reshape(shape)
                part = tangents[start:stop]
                field = np.empty(shape)
                field[..., 0] = part[..., 0] * curl[..., 0] + part[..., 3] * curl[..., 1] + part[..., 4] * curl[..., 2]
                field[..., 1] = part[..., 3] * curl[..., 0] + part[..., 1] * curl[..., 1] + part[..., 5] * curl[..., 2]
                field[..., 2] = part[..., 4] * curl[..., 0] + part[..., 5] * curl[..., 1] + part[..., 2] * curl[..., 2]
                rows = index[None] + n_curve * np.arange(stop - start)[:, None, None]
                scatter_add(forces[start:stop].reshape(-1), rows,
                            np.einsum('tmr,rn->tmn', field.reshape(shape[0], shape[1], -1), self.reference_curls))
        return self.aft.harmonics(forces)

    def _port_rows(self, currents, A) -> tuple:
        """(R I_k, s_k load . A_k) (n_orders, voltage coils) of the drawn windings."""
        return self.port_resistance * currents, self.slopes[:, None] * (A @ self.port_loads.T)

    def _evaluate(self, unknowns, start=False) -> _State:
        A = self._full(unknowns)
        stiff = (self.stiffness @ A.T).T
        rates = self.slopes[:, None] * A
        mass_rate = (self.mass @ rates.T).T
        currents = unknowns[:, self.n_fb:]
        rows = stiff + mass_rate - self.load
        terms = [stiff, mass_rate, self.load]
        F, tangents, energies = None, None, np.zeros(1)
        if self.curve:
            F, tangents, energies = self._saturating_force(A)
            rows += F
            terms.append(F)
        border, net = np.zeros((self.orders.size, 0), dtype=np.complex128), self._border_currents()
        if self.solver.conductors:   # V c on the field rows, the bordered ones' G V + c . dA/dt - I
            voltages = self._voltages(unknowns)
            applied = voltages @ self.couplings
            rows += applied
            terms.append(applied)
            border = (self.border_conductance * voltages[:, self.bordered_positions]
                      + rates @ self.border_couplings.T - net)
        circuit_scale = 0.0
        if self.n_circuit:
            port = currents @ self.port_loads
            rows -= port
            terms.append(port)
        resistive, induced = self._port_rows(currents, A)
        circuit = resistive + induced - self.port_drive
        if self.n_circuit:
            circuit_scale = sum(float(np.linalg.norm(term)) for term in (resistive, induced, self.port_drive))
        residual = np.concatenate((self._restrict(rows[:, self.free]), border, circuit), axis=1)
        scale = sum(float(np.linalg.norm(term[:, self.free])) for term in terms) + float(np.linalg.norm(net))
        state = _PortState(unknowns, A, F, residual, self._norm(residual[:, :self.n_fb]), scale,
                           self._norm(residual[:, self.n_fb:]), circuit_scale, tangents, energies)
        if self.n_circuit:
            state.rest_weight = self._rest_weight
        return state

    def _rest_weight(self) -> float:
        """Field-row size per volt of the ports on the current factors: the largest |C Z_k^-1| over the orders (the coil
        load their currents make), so the line search weighs both sides alike from the first step on."""
        inverses = [inverse for _, inverse in self._schur.values()]
        if self.has_dc:
            inverses.append(np.diag(1.0 / self.port_resistance))
        return max(float(np.linalg.norm(self.port_columns.T @ inverse, 2)) for inverse in inverses)

    def _jacobian(self, state, change) -> np.ndarray:
        dA = np.zeros((self.orders.size, self.solver.dofs.n_dofs), dtype=np.complex128)
        dA[:, self.free] = self._prolong(change[:, :self.n_field])
        rows = (self.stiffness @ dA.T).T + self.slopes[:, None] * (self.mass @ dA.T).T
        if self.curve:
            rows[:, self.curve_dofs] += self._tangent_force(state.tangents[0], dA)
        border = np.zeros((self.orders.size, 0), dtype=np.complex128)
        if self.bordered:
            drives = self._drives(change)
            rows += drives @ self.border_couplings
            border = self.border_conductance * drives + self.slopes[:, None] * (dA @ self.border_couplings.T)
        currents = change[:, self.n_fb:]
        if self.n_circuit:
            rows -= currents @ self.port_loads
        resistive, induced = self._port_rows(currents, dA)
        return np.concatenate((self._restrict(rows[:, self.free]), border, resistive + induced), axis=1)

    def _factorize(self, state) -> None:
        """One direct factor per kept order of the free block (P^T K P with periodic ties) of K(mean tangent) + M_alpha
        + s_k M_sigma, bordered by the current-driven conductors (dc: real, unbordered) and, with voltage-driven coils,
        their responses and inverse Schur complement. A refresh refactorises on the order's kept plan / analysis (its
        pattern is the same in every set-up); SuperLU factors are dropped first."""
        solver = self.solver
        pattern, host = solver._pattern, solver.host_solver
        data = self.stiffness_data
        if self.curve:
            data = data.copy()
            for group, chunk in enumerate(self.curve_groups):
                pattern.add(data, group, nedelec_curl_tangent_blocks_3d(solver.dofs, state.tangents[1][group], chunk,
                                                                        2 * solver.order))
        for position, slope in enumerate(self.slopes):
            dc = bool(self.orders[position] == 0)
            matrix = (solver._reduced(data) if dc else
                      solver._bordered_matrix(solver._reduced(data + slope * solver._sigma_data), slope))
            previous = self._factors.pop(position, None)
            if host.back_end not in CUDSS_BACK_ENDS and host.back_end not in HOST_DIRECT_BACK_ENDS:
                release_factor(previous)
                previous = None
            factor = host.factorize_host(matrix, real=dc, symmetric=True, previous=previous)
            self._factors[position] = factor
            if self.n_circuit and not dc:
                self._schur[position] = self._port_schur(position, factor)
        self.counters['preconditioner_refreshes'] += 1

    def _port_schur(self, position, factor) -> tuple:
        """(responses X = F^-1 C (n_fb, coils), inverse of Z = R + s C^T X) of one order's voltage-driven coils."""
        responses = np.stack([np.asarray(factor.solve_host(column.astype(np.complex128)))
                              for column in self.port_columns], axis=1)
        impedance = np.diag(self.port_resistance) + self.slopes[position] * (self.port_columns @ responses)
        inverse = np.linalg.inv(impedance)
        if not np.all(np.isfinite(inverse)):
            raise RuntimeError(f'{self.solver._label()}: the impedance matrix of the voltage-driven coils is singular '
                               f'at harmonic order {int(self.orders[position])}')
        return responses, inverse

    def _precondition(self, residual) -> np.ndarray:
        """Block solve per order on the field + border rows: y0 = F^-1 r_f, I = Z^-1 (r_c - s C^T y0), y = y0 + X I; dc:
        I = r_c / R and V = r_b / G_c first (no induced voltage, no eddy current), then the field with both."""
        out = np.empty_like(residual)
        n, n_field = self.n_fb, self.n_field
        for position, slope in enumerate(self.slopes):
            factor = self._factors[position]
            rows, circuit = residual[position, :n], residual[position, n:]
            if self.orders[position] == 0:
                currents = circuit.real / self.port_resistance
                drives = rows[n_field:].real / self.border_conductance
                out[position, :n_field] = np.real(factor.solve_host(
                    rows[:n_field].real + currents @ self.port_columns[:, :n_field] - drives @ self.border_columns))
                out[position, n_field:n] = drives
                out[position, n:] = currents
                continue
            values = np.asarray(factor.solve_host(rows))
            if self.n_circuit:
                responses, inverse = self._schur[position]
                currents = inverse @ (circuit - slope * (self.port_columns @ values))
                values = values + responses @ currents
                out[position, n:] = currents
            out[position, :n] = values
        return out

    # --- results -----------------------------------------------------------------------------------------------
    def _publish(self, state, iterations) -> None:
        """Harmonics of A and of the coils' and solid conductors' terminals, the period means (eddy loss, input power,
        stored energy), the harmonic_analysis tables and the B-H loops. With E = -(dA/dt + V g) the loss is <dA/dt .
        M_sigma dA/dt> + 2 <V c . dA/dt> + <G_c V^2> and the input <load . dA/dt> + <V I>: equal for an exact
        solution."""
        solver, orders = self.solver, self.orders
        A = state.A
        rates = self.slopes[:, None] * A
        self.A, self.rates = A, rates
        currents = state.unknowns[:, self.n_fb:]
        for position, coil in enumerate(self.port_coils):
            self.coil_currents[id(coil)] = currents[:, position].copy()
        self.coil_values = {}   # id -> (current, voltage, flux linkage) harmonics of the drawn winding
        for coil in solver.coils:
            current, linkage = self.coil_currents[id(coil)], A @ coil.load
            self.coil_values[id(coil)] = (current, coil.resistance * current + self.slopes * linkage, linkage)
        voltages = self._voltages(state.unknowns)
        emf_currents = rates @ self.couplings.T   # c . dA/dt per conductor
        currents_net = self.conductances * voltages + emf_currents
        self.voltages = voltages   # (n_orders, solid conductors), drawn part
        self.conductor_values = {id(conductor): (currents_net[:, position], voltages[:, position])
                                 for position, conductor in enumerate(solver.conductors)}
        mass_rate = (self.mass @ rates.T).T
        self.loss = (mean_product(rates, mass_rate, orders) + 2.0 * mean_product(voltages, emf_currents, orders)
                     + mean_product(self.conductances * voltages, voltages, orders))
        load = self.load + currents @ self.port_loads   # (the remanence load is constant: no work over a period)
        self.supplied = mean_product(load, rates, orders) + mean_product(voltages, currents_net, orders)
        if solver._lift_rows is not None:   # the held faces' reaction x dA_held / dt (_bookkeeping, per period)
            held = solver._lift_rows
            reaction = ((self.stiffness[held] @ A.T).T + mass_rate[:, held] + voltages @ self.couplings[:, held]
                        - load[:, held])
            if state.F is not None:
                reaction += state.F[:, held]
            self.supplied += mean_product(reaction, rates[:, held], orders)
        curl = solver._pattern.full(solver._curl_data)   # without the gauge term, as the time steps' energy
        self.stored = 0.5 * mean_product(A, (curl @ A.T).T, orders) + float(state.energies.mean())
        if solver._remanence_load is not None:   # w = nu |B|^2 / 2 - nu B_r . B
            self.stored -= float(A[0].real @ solver._remanence_load)
        self._check_return_path(state)
        self._fill_harmonic_analysis()
        self._fill_bh_loops()
        self.results = {'iterations': iterations}

    def _check_return_path(self, state) -> None:
        """Refuse a field in which only the gauge term balances a solid conductor's net current (module header): the
        gauge share <A . M_alpha A> of the work <A . (M_alpha A + K_curl A + F)> above _GAUGE_SHARE."""
        solver = self.solver
        if not solver.conductors:
            return
        A = state.A
        gauge = mean_product(A, (solver._gauge_matrix @ A.T).T, self.orders)
        work = mean_product(A, (self.stiffness @ A.T).T, self.orders)
        if state.F is not None:
            work += mean_product(A, state.F, self.orders)
        if gauge <= _GAUGE_SHARE * work:   # (both 0: no drive)
            return
        names = ', '.join(conductor.name for conductor in solver.conductors)
        model_check_of(solver.domain).refuse(
            f'{solver._label()}: the net current of the solid conductors ({names}) has no return path: no magnetic '
            'insulation face (n x A = 0) joins the plus and minus terminals of one of them, and the periodic / natural '
            'faces around it carry no return current. Put magnetic_insulation on a window side that joins the two '
            'terminals, or draw the return conductor and drive it with the opposite current',
            'the gauge regularisation carries the return current: the flux density, the inductive voltage and the '
            'forces depend on gauge_regularization; only the dc resistance and the dc current density are meaningful',
            key=(solver.name, 'conductor return path'))

    def _element_means(self, harmonics, elements, axis, curls=True) -> np.ndarray:
        """(n_orders, elements) complex element means along `axis` of the curl (or the vectors) of edge harmonics
        (n_orders, n_dofs) on sorted elements."""
        solver = self.solver
        out = np.empty((self.orders.size, elements.size), dtype=np.complex128)
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            for position, row in enumerate(harmonics):
                parts = []
                for part in (row.real, row.imag):
                    vectors, curl, weights = rule_values_3d(solver.dofs, part, chunk, 2 * solver.order)
                    parts.append(np.einsum('mq,mq->m', (curl if curls else vectors)[..., axis], weights)
                                 / weights.sum(axis=1))
                out[position, start:start + chunk.size] = parts[0] + 1j * parts[1]
        return out

    def _coil_density(self, elements, axis) -> np.ndarray:
        """(n_orders, elements) harmonics of the coils' J = I curl T along `axis` on sorted elements."""
        solver = self.solver
        out = np.zeros((self.orders.size, elements.size), dtype=np.complex128)
        for coil in solver.coils:
            inside = np.flatnonzero(coil.winding[elements])
            if inside.size:
                _, curls, _ = rule_values_3d(solver.edge_map, coil.per_ampere, elements[inside], 1)
                out[:, inside] += np.outer(self.coil_currents[id(coil)], curls[:, 0, axis])
        return out

    def _applied_field(self, elements, axis) -> np.ndarray:
        """(n_orders, elements) harmonics of the solid conductors' V grad phi0 along `axis` (element means; 0 outside
        them) on sorted elements."""
        solver = self.solver
        out = np.zeros((self.orders.size, elements.size), dtype=np.complex128)
        owners = solver._conductor_of[elements]
        for index, conductor in enumerate(solver.conductors):
            inside = np.flatnonzero(owners == index)
            for start in range(0, inside.size, POST_CHUNK):
                rows = inside[start:start + POST_CHUNK]
                gradient, _, weights = rule_values_3d(solver.dofs, conductor.gradient, elements[rows], 2 * solver.order)
                mean = np.einsum('mq,mq->m', gradient[..., axis], weights) / weights.sum(axis=1)
                out[:, rows] = np.outer(self.voltages[:, index], mean)
        return out

    def _field_samples(self, elements, axis) -> np.ndarray:
        """(n_time, elements) element-mean H along `axis` at the AFT samples on sorted elements: nu (B - B_r) of the
        linear ones, the B-H laws at the rule points of the saturating ones."""
        solver = self.solver
        flux = self._element_means(self.A, elements, axis)
        field = self.aft.samples(solver._reluctivity[elements, axis] * flux)
        if solver._remanent is not None:
            field -= solver._remanent[elements, axis]
        if not self.curve:
            return field
        positions = np.searchsorted(solver._nonlinear, elements)
        inside = np.flatnonzero(np.isin(elements, solver._nonlinear))
        if not inside.size:
            return field
        samples = self.aft.samples(self.A[:, self.curve_dofs])
        for n in range(self.aft.n_time):
            values = self._curve_vector(samples[n])
            for start in range(0, inside.size, POST_CHUNK):
                rows = inside[start:start + POST_CHUNK]
                _, points, weights = rule_values_3d(solver.dofs, values, elements[rows], 2 * solver.order)
                point_field, _, _ = solver._points(elements[rows], positions[rows], points)
                field[n, rows] = np.einsum('mq,mq->m', point_field[..., axis], weights) / weights.sum(axis=1)
        return field

    def _element_field_harmonics(self, name) -> np.ndarray:
        """(n_orders, solved elements) harmonics of a harmonic_analysis field B_ / H_ / J_ x, y, z (element means)."""
        solver, axis = self.solver, AXES.index(name[-1])
        elements = solver.elements
        if name[0] == 'B':
            return self._element_means(self.A, elements, axis)
        if name[0] == 'H':
            return self.aft.harmonics(self._field_samples(elements, axis))
        rate = self._element_means(self.rates, elements, axis, curls=False)
        if solver.conductors:
            rate += self._applied_field(elements, axis)   # E = -(dA/dt + V grad phi0)
        return self._coil_density(elements, axis) - solver._sigma_eddy[elements, axis] * rate

    def _probe_harmonics(self, component, element, reference) -> tuple:
        """(orders, their harmonics) of a probe series: the kept orders of a component; a magnitude (B_abs, J_abs) has a
        mean and even orders even where only odd ones are kept, so all orders of a finely sampled period."""
        solver = self.solver
        place = np.array([element]), reference[None, :]
        if component == 'J_abs':
            rate = np.stack([evaluate_nedelec_3d(solver.dofs, row, *place)[0][0] for row in self.rates])
            owner = solver._conductor_of[element]
            if owner >= 0:   # V grad phi0 at the point
                gradient = evaluate_nedelec_3d(solver.dofs, solver.conductors[owner].gradient, *place)[0][0]
                rate = rate + np.outer(self.voltages[:, owner], gradient)
            density = np.stack([self._coil_density(place[0], axis)[:, 0] for axis in range(3)], axis=1)
            values = density - solver._sigma_eddy[element] * rate
        else:
            values = np.stack([evaluate_nedelec_3d(solver.dofs, row, *place)[1][0] for row in self.A])
            if component != 'B_abs':
                return self.orders, values[:, AXES.index(component[-1])]
        return magnitude_harmonics(AFT(self.orders, max(self.aft.n_time, MAGNITUDE_SAMPLES)).samples(values))

    def _signal_harmonics(self) -> dict:
        """{signal: (orders, their harmonics)} of the harmonic_analysis series (HarmonicAnalysis3D.sources)."""
        solver = self.solver
        scalars = {}
        for coil in solver.coils:
            current, voltage, linkage = self.coil_values[id(coil)]
            scalars.update({f'{coil.name}_current': current, f'{coil.name}_voltage': coil.mirror_factor * voltage,
                            f'{coil.name}_flux_linkage': coil.mirror_factor * linkage})
        for conductor in solver.conductors:
            current, voltage = self.conductor_values[id(conductor)]
            scalars.update({f'{conductor.name}_current': conductor.current_factor * current,
                            f'{conductor.name}_voltage': conductor.voltage_factor * voltage})
        values = {}
        for name, (kind, key) in solver._harmonics.sources.items():
            if kind == 'probe':
                probe, element, reference = solver.probes[key]
                values[name] = self._probe_harmonics(probe.field_component, element, reference)
            else:
                values[name] = self.orders, scalars[key]
        return values

    def _fill_harmonic_analysis(self) -> None:
        """These harmonics as the one closed window of the harmonic_analysis feature (its period a whole multiple n of
        the steady state's: its order m = n x the order here; ValueError otherwise)."""
        solver, analysis = self.solver, self.solver._harmonics
        if analysis is None:
            return
        if analysis.sources is None:
            raise RuntimeError(f"{solver._label()}: harmonic analysis '{analysis.name}' is not bound (finalize first)")
        ratio = analysis.resolved_period / self.period
        multiple = int(round(ratio))
        if multiple < 1 or abs(ratio - multiple) > 1e-9 * ratio:
            raise ValueError(f"{solver._label()}: harmonic_analysis '{analysis.name}' has period "
                             f'{analysis.resolved_period:g} s, no whole multiple of the steady state period '
                             f'{self.period:g} s')

        def coefficients(orders, harmonics):
            out = np.zeros((analysis.n_harmonics + 1,) + harmonics.shape[1:], dtype=np.complex128)
            for position, order in enumerate(orders):
                if int(order) * multiple <= analysis.n_harmonics:
                    out[int(order) * multiple] = harmonics[position]
            return out

        analysis.set_periodic(coefficients(self.orders, self._element_field_harmonics(analysis.field)),
                              {name: coefficients(*values) for name, values in self._signal_harmonics().items()},
                              analysis.resolved_period * analysis.n_periods, self.relative_residual)
        solver._publish_harmonic_fields()

    def _fill_bh_loops(self) -> None:
        """The bh_loop recorders: H and B (element means) over the steady period at the time samples, closed at T."""
        times = [n * self.period / self.aft.n_time for n in range(self.aft.n_time + 1)]
        for loop in self.solver.bh_loops:
            element = np.array([loop.element])
            loop.clear()
            flux = self.aft.samples(self._element_means(self.A, element, loop.axis)[:, 0])
            for series, values in ((loop.H, self._field_samples(element, loop.axis)[:, 0]), (loop.B, flux)):
                series.extend(float(value) for value in values)
                series.append(float(values[0]))
            loop.times.extend(times)

    def select_sample(self, number) -> None:
        """Show the steady state at t = number x T / n_samples (1-based; n_samples = the period's end): A, dA/dt, the
        coil and conductor values, the element fields and Lorentz totals of the time steps' own _publish, a probe
        sample. The B-H loops and the per-period scalars stay those of the whole period."""
        solver = self.solver
        if self.results is None:
            raise ValueError(f'{solver._label()}: select_periodic_sample before solve_periodic_steady_state')
        if not 1 <= int(number) <= self.n_samples:
            raise ValueError(f'{solver._label()}: periodic sample {number} outside 1..{self.n_samples}')
        time = self._sample_time(int(number))
        orders, omega = self.orders, self.omega
        solver.values = at_time(self.A, orders, omega, time)
        solver._previous = solver.values   # _publish's step quantities (dt 0, no change) are 0
        solver._rate = at_time(self.rates, orders, omega, time)
        for coil in solver.coils:
            coil.current, coil.voltage, coil.flux_linkage = (float(at_time(series, orders, omega, time))
                                                             for series in self.coil_values[id(coil)])
            coil.circuit_current = complex(coil.current)
        for conductor in solver.conductors:   # drawn part; _publish reads the voltage for E
            conductor.current, conductor.voltage = (float(at_time(series, orders, omega, time))
                                                    for series in self.conductor_values[id(conductor)])
        solver.time = time
        loops, solver.bh_loops = solver.bh_loops, []   # _publish would append this sample to them
        try:
            solver._publish(0.0)
        finally:
            solver.bh_loops = loops
        solver._energies = {**dict.fromkeys(ENERGY_NAMES, 0.0), **self._period_energies()}
        solver._record_probes(time)
        self.selected = int(number)

    def _period_energies(self) -> dict:
        """The drawn window's mean stored energy [J] and eddy loss [W], eddy and input energy per period [J]."""
        return {'energy': self.stored, 'eddy_loss': self.loss, 'eddy_energy': self.loss * self.period,
                'input_energy': self.supplied * self.period}

    def scalars(self) -> dict:
        """The type's scalars in periodic mode (x the window mirror factor): energy the period-mean stored energy [J],
        eddy_loss the period-mean loss [W], eddy_energy / input_energy per period [J], energy_balance_error = (input -
        eddy loss) x period (the residual, the truncation and aliasing of the saturating law), the hysteresis,
        mechanical and numerical ones 0; coil and conductor values and Lorentz totals of the shown sample; the
        harmonic_analysis scalars."""
        if self.results is None:
            return {}
        solver = self.solver
        values = {name: 0.0 for name in ('energy', 'eddy_loss', 'eddy_energy', 'hysteresis_energy', 'mechanical_power',
                                         'mechanical_energy', 'input_energy', 'numerical_dissipation')}
        values.update({name: solver.window_mirror_factor * value for name, value in self._period_energies().items()})
        values['energy_balance_error'] = values['input_energy'] - values['eddy_energy']
        values.update(solver.lorentz_scalars())
        for coil in solver.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in solver.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.terminal_voltage})
        if solver._harmonics is not None:
            values.update(solver._harmonics.scalars())
        return values

    def summary(self) -> str:
        counters = self.counters
        return (f'harmonic balance on {self.orders.size} orders of {self.base:.6g} Hz (highest '
                f'{int(self.orders.max())}), {self.n_field:,} edge unknowns'
                + (' (after the periodic ties)' if self.reduction is not None else '')
                + (f', {len(self.bordered)} current-driven conductor voltage(s)' if self.bordered else '')
                + (f', {self.n_circuit} voltage-driven coil current(s)' if self.n_circuit else '') + ' per order, '
                + (f'{self.aft.n_time} time samples per period, ' if self.curve else 'linear materials, ')
                + f"{counters['newton_iterations']} Newton iterations, "
                f"{counters['gmres_iterations']} GMRES iterations, "
                f"{counters['preconditioner_refreshes']} preconditioner set-ups ({self.orders.size} factors each), "
                f'relative residual {self.relative_residual:.2e}; eddy loss '
                f'{self.solver.window_mirror_factor * self.loss:.6g} W (period mean)')
