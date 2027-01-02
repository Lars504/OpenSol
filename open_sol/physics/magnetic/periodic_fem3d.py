"""Periodic steady state of magnetic_fields_transient_3d (MagneticTransientFEMPhysics3D: A on Nedelec edge elements)
solved directly by harmonic balance, for the periodic_steady_state study. PeriodicSteadyState3D takes the Newton-Krylov
driver of the 2D study (periodic_fem.PeriodicSteadyState: Newton with a residual line search, GMRES on the harmonic
Jacobian, the refresh rule of the per-order factors, tolerances and floors; harmonic_balance's spectra, AFT, packing;
the rows of a linear circuit and periodic_circuit's circuit with devices) and replaces everything that knows the
element: the drives, the residual, the Jacobian, the factors and the results.

Unknowns per kept order k of the base frequency f0 (x(t) = X_0 + Re sum_k>0 X_k exp(j k omega0 t), s_k = j k omega0; a
sine drive of phase phi is X = -j exp(j phi)): the free edge dofs A_k (with periodic ties their class roots y_k), the
drive w_k of every current- or circuit-driven solid conductor (the driver's border), the current of every voltage-driven
coil and the external circuit's unknowns (together the driver's circuit rows). Residual of order k, on the free rows
    F_k(A) + (K + M_alpha) A_k + s_k M_sigma A_k + sum_b V_b,k c_b - sum_c I_c,k load_c - L_k = 0
with F_k the k-th harmonic of the saturating elements' force int H(B(t)) . curl W dV (the time steps' own
_nonlinear_terms at the AFT samples), K the linear elements' curl matrix, M_alpha the gauge mass, M_sigma the eddy mass
and L_k the current-driven coils (I load), the applied-field faces and, at k = 0, the remanence load int nu B_r . curl
W. An external field's held lift f_k A0 is part of A_k.

Solid conductors with terminals (SolidConductor3D; E = -dA/dt - V grad phi0, g = G phi0, c = M_sigma g, G_c = g . c; the
sign of the coupling is the time steps', opposite to the 2D class): the drawn net current that enters at plus is
    I_k = G_c V_k + s_k c . A_k    (A_k with its held part).
Voltage drive: V_k = V_terminal,k / voltage_factor is known and only loads the field rows. Current or circuit drive:
this is the border row with I_k = I_terminal,k / current_factor prescribed (circuit: the port current) and V_k = s_k w_k
(V_0 = w_0): the matrix [[K + s M, s c], [s c^T, s G_c]] of the time steps' _bordered_matrix, complex symmetric. At dc
the rate of A is 0, so A does not enter the row at all: I_0 = G_c V_0 with G_c > 0, always solvable, and the field
follows from its load -V_0 c with the unbordered dc factor. c is orthogonal to the gradient of every potential that is 0
on the terminals, so the gauge argument below holds with conductors too, as long as insulation faces join the two
terminals: they are the return path of the net current. Without one (free faces or periodic cuts all around) a free
gradient, 1 on one terminal and 0 on the other, sees the net current and only M_alpha holds it: _check_return_path
refuses that solution.

Ports: the voltage-driven coils first, then the external circuit's X elements in netlist order (coils and conductors of
drive 'circuit'). Port p of unfolded current I_p has the terminal voltage (m mirror_factor, c_f current_factor, v_f
voltage_factor; a voltage-driven coil is counted per drawn winding, m = 1)
    coil:       V_p,k = m R I_p,k + m s_k load_p . A_k         (loads the field rows with -I_p load_p)
    conductor:  V_p,k = v_f V_drawn,k                          (loads its border row with -I_p / c_f),
so with one column C_p per port (its restricted load, 1 / c_f on its border row) and the factor a_p = m or v_f c_f
V_p,k = series_p I_p,k + a_p s_k C_p . (A_k, w_k) at k > 0 and at dc V_p,0 = series_p I_p,0 + a_p V_drawn,0 / c_f: a
coil's resistance and a conductor's v_f / (c_f G_c). The drawn-part factors are those of the solver's circuit_ports.
    voltage-driven coil   V_k / m - V_p,k = 0                  (V_k its drive; dc I_0 = V_0 / (m R))
    linear circuit        (G + s_k C) x_k + S src_k - E V_k = 0    (core.circuit's rows, the 2D class's _circuit_rows)
with src_k the sources' exact Fourier coefficients and E the ports' branch rows, whose unknown is I_p.
A circuit with diodes, switches or transistors is solved in time over the period (periodic_circuit's module header): its
unknowns here are the port emfs E_k = V_k - Z_inf,k I_k, its port currents I(E) those of that period, and its rows
V_k - Z_inf,k I_k - E_k = 0 (the voltage-driven coils' then V_p,k - V_k / m = 0). Z_inf closes the ports for the orders
the field does not carry with the impedance the circuit sees at the highest one: the voltage-driven coils, fed by ideal
sources, eliminated. A solid conductor's is R_inf + j k omega0 L_inf there: its skin effect stops growing.

Open boundaries. An infinite-element layer: its mapped curl and gauge blocks are in the build's matrices, without a
mass. A BEM exterior (edge_exterior3d): its unknowns u have no history and no eddy term, so their rows, one constant
real block, hold for each harmonic alike. The residual and the Jacobian eliminate them, u_k = D^-1 C A_k by a dense
Cholesky factor, as the force C^T u_k / mu0 on A_k (positive semidefinite, linear); every order's factor, the dc one
too, takes the bordered indefinite matrix, the dense block in each. No unknown of the Newton iteration is added.
An external field is applied at infinity beside either, with the harmonics f_k of its waveform:
- layer: A is the total potential inside and the reduced one, r_k = A_k - f_k g, on the layer's own dofs (g = A0 on the
  inner region's dofs, solver_transient_fem3d's header): the load f_k background holds K_layer g, the insulation faces
  of the inner region hold f_k g. Stored energy and everything shown of the layer read r.
- exterior: no held face; the load f_k (-(1 / mu0) int (n x B0) . W) and the right-hand side f_k (s / mu0) C A0 of its
  rows. Its energy is that of the scattered field, 1/2 <x . (s^2 / mu0) D x>.
Input power = <L . dA/dt> + the held faces' reaction <R . dA_held/dt>, beside an exterior less <f' x . (s / mu0) C A0>
(the work of the applied field that its rows carry): equal to the losses, since <A' . K A> and <u' . D u> are 0.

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
the current- and circuit-driven conductors' border (dc: real, without it), the ports' responses X_k = F_k^-1 C and
impedances Z_k = diag(series) + diag(a) s_k C^T X_k, and the inverse of the circuit rows with the field eliminated, G +
s_k C - E Z_k E^T (a voltage-driven coil alone: -Z_k); with circuit devices one real system over all orders instead
(_prepare_devices). At dc a port voltage holds no A: circuit and border rows first, then the field. A linear model
beside a linear circuit thus solves in one Newton step, order by order magnetic_fields_ac_3d's system. The factors
dominate the memory (orders x one complex 3D factor) and the time of a set-up.

The Jacobian keeps the tangent pulled back to the reference tetrahedron, T = P^T dH/dB P |det J| w (P = J / det J; 6
values), per saturating element, rule point and time sample; degree 1 (constant curl) sums it over the rule points.

Jiles-Atherton hysteresis (component model; periodic_hysteresis.PeriodicLoops, its header has the law, the closure and
the derivative; periodic_fem's header the reasons): H_c(t_n) of every law row (HysteresisPoints3D: per element at degree
1, per rule point at degree 2; three components) is the closed loop of that row's B_c over the whole period, a function
of the iterate's waveform alone, so nothing is committed and the solver's own Jiles-Atherton state stays at rest. The
solver's passes read the loops of one instant through a stand-in (_laws, _LoopPoints).
- With the sparse map B = R A on the law rows and w their measure the Jacobian adds, per order, R^T w dH_k with dH(t) =
  LoopCycle.field_change of the samples of R dA: exact over the whole waveform. The preconditioner takes the period
  mean of the branch slopes, floored as the time steps' tangent. A Newton step that a kink of the loops spoils is
  followed by one along the preconditioned residual (the driver).
- H(-B) = -H(B) for whole waveforms: odd orders stay enough without a dc drive, remanence or circuit device; with one
  the loops are the accommodated, biased ones.
- Loss: the period mean of H . dB/dt from the harmonics, what the discrete equations take from the field, so
  energy_balance_error stays at the Newton residual. The stored energy leaves the hysteretic elements out, as the time
  steps do.
- Refused: hysteresis_model 'vector' and an initial magnetisation (periodic_scope3d).

Nonlinear magnets (magnet_law.MagnetLaw, one row per rule point at either degree; periodic_fem's header has the meaning
of the state): over the steady cycle a point stays on the recoil line J = J_a m + L(H) along its easy axis e of the cap
m = min(m_start, tanh((H_low + H_k) / H_w)), H_low the lowest H_par of its cycle (harmonic_balance.period_minimum of
B_par = P A, not only at the samples). Its H in F_k holds the magnet source; the dc order is always kept.
- dH_par(t) = (dB_par(t) - share dB_par(t_low)) / (mu0 + dL/dH(t)), share = s / (mu0 + dL/dH + s) with the knee slope
  s = J_a (1 - m^2) / H_w where the cycle lowers the cap, else 0. The first part is the points' recoil tangent, the
  second adds -P^T w share (1 / (mu0 + dL/dH))_k Re sum_j dB_par,j exp(j j omega0 t_low) to order k: with a constant
  recoil slope to the dc order alone, where the preconditioner has its mean value; beside no other nonlinear element
  only the dc factor is then set up anew.
- The first Newton step runs on the lines of the committed caps without a knee. The converged caps are committed (never
  raised), so every later solve starts from them. No loss per period: the demagnetisation happens once.

Core loss (core_loss.TimeDomainCoreLoss, the time steps' windows): a post-process of the converged period, not part of
the energy balance. The element-mean B is summed from its harmonics at the samples of whole periods, all three
components, until each region's window closed once: its trajectory diameter and |dB/dt| see the full waveform, minor
loops, dc offset and rotation included (_core_losses)."""
import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from ...core.circuit_mna import HarmonicResult
from ...core.constants import MU0
from ...core.model_check import model_check_of
from ...fem.assembly3d import nedelec_curl_tangent_blocks_3d, rule_values_3d
from ...fem.elements3d import tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.cudss_factor import release_factor
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .core_loss import core_loss_samples
from .harmonic_balance import (AFT, MIN_TIME_POINTS, RealPacking, at_time, base_frequency, kept_orders, mean_product,
                               period_minimum, source_fundamental, source_spectrum, spectrum_orders, time_points,
                               waveform_spectrum, whole_multiple)
from .nedelec_common3d import AXES, POST_CHUNK
from .periodic_circuit import PeriodicCircuit, real_blocks
from .periodic_fem import (CLOSURE_CHANGE, LOOP_AREA_WARNING, MAGNITUDE_SAMPLES, PeriodicSteadyState,
                           _feed_core_loss, _MagnetCycle, _State, circuit_port_items, magnitude_harmonics)
from .periodic_hysteresis import HYSTERESIS_TIME_POINTS, PeriodicLoops
from .periodic_scope3d import PERIODIC_3D_REFUSALS
from .solver_transient_fem import MIN_TANGENT_FRACTION
from .solver_transient_fem3d import ENERGY_NAMES, NONLINEAR_CHUNK
from .transient_points3d import rule_basis

_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))   # fem.assembly3d order of a symmetric tensor's 6 values
# largest share of the gauge term in the work A . (forces) of a solved field with solid conductors: a well-posed one has
# about gauge_regularization, a net current without a return path about 1 (_check_return_path)
_GAUGE_SHARE = 0.5
CORE_ORDER_SHARE = 1e-6   # share of a region's |B|^2 above which an order counts for the length of its loss window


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
    """A Newton state; while its field is still at rest (voltages only: no field term yet) `rest_weight(state)` gives
    the circuit rows' weight."""
    rest_weight = None

    def weight(self) -> float:
        if self.scale > 0.0 or self.rest_weight is None:
            return super().weight()
        return self.rest_weight(self)


class _LoopPoints:
    """Stands for the solver's HysteresisPoints3D (`points`) at one instant: H and the branch slopes of the closed loops
    (LoopSample `sample`, rows of the JA model), whatever B the caller evaluates (it is the instant's own)."""
    state = None

    def __init__(self, points, sample):
        self.points, self.sample = points, sample

    def begin(self, *_args, **_options) -> None:
        """No trial to start."""

    def _at(self, values, positions) -> np.ndarray:
        """(m, points, 3) rows of the hysteretic positions (m,)."""
        return values[self.points.rows(positions)].reshape(-1, self.points.points, 3)

    def evaluate(self, positions, flux) -> tuple:
        """HysteresisPoints3D.evaluate: (H (m, q, 3), tangent (m, q, 6), diagonal and not floored)."""
        tangent = np.zeros(flux.shape[:2] + (6,))
        tangent[..., :3] = self._at(self.sample.slopes, positions)
        return np.broadcast_to(self._at(self.sample.field, positions), flux.shape).copy(), tangent

    def accepted(self, _state, positions) -> tuple:
        """HysteresisPoints3D.accepted for a _publish without a step: the same (0, H) at both ends, no step work."""
        field = self._at(self.sample.field, positions)
        return np.zeros_like(field), field


class _RecoilLaw:
    """Stands for the solver's MagnetLaw at one instant of an iterate's cycle: the law with the caps `caps` (n,), its
    tangent that of the recoil line (at the sample that touches the knee round-off would decide which side's slope
    MagnetLaw.evaluate takes; the knee's part is _MagnetCycle.share), whose along-axis value 1 / (mu0 + dL/dH) goes to
    `reluctivity` (n,). shift (n,) [T] or None: the lines without a knee of the first Newton step, the law at the cap -1
    with B less shift = J_a (1 + m) along the axis (its energies are not meaningful)."""

    def __init__(self, law, caps, shift, reluctivity):
        self.law, self.caps, self.shift, self.reluctivity = law, caps, shift, reluctivity

    def evaluate(self, rows, flux, tangent=True) -> tuple:
        """MagnetLaw.evaluate for rows (m, q): (H (m, q, 3), dH/dB (m, q, 3, 3) or None, w (m, q), H_par (m, q))."""
        law = self.law
        axis = law.axis[rows]
        if self.shift is not None:
            flux = flux - self.shift[rows][..., None] * axis
        field, _, density, along = law.evaluate(rows, flux, tangent=False, cap=self.caps)
        if not tangent:
            return field, None, density, along
        reluctivity = 1.0 / (MU0 + law.reversible(along, rows)[1])
        self.reluctivity[rows] = reluctivity
        transverse = 1.0 / (MU0 * law.recoil[rows])
        stiffness = (transverse[..., None, None] * np.eye(3)
                     + (reluctivity - transverse)[..., None, None] * axis[..., :, None] * axis[..., None, :])
        return field, stiffness, density, along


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
        if solver.circuit is None:
            undriven = [item.name for item in (*solver.coils, *solver.conductors) if item.drive == 'circuit']
            if undriven:
                raise ValueError(f"{solver._label()}: {', '.join(undriven)} are driven by an external circuit, but the "
                                 'model has none')
        if not solver.elements.size:
            raise ValueError(f'{solver._label()}: no FEM element')

    def _bind_drives(self, period, highest_order, harmonics, requested_points) -> None:
        """Spectra of the coils, applied-field faces, external fields, solid conductors and circuit sources, the base
        frequency, the kept orders and the AFT, the harmonics of the loads, the held lift, the coil and conductor
        drives, the layout of the unknowns, the ports."""
        solver, circuit = self.solver, self.solver.circuit
        label = solver._label()
        with_devices = circuit is not None and bool(circuit.netlist.nonlinear_elements)
        sources = () if circuit is None else tuple(circuit.system.sources)
        source_labels = [f"external circuit '{circuit.label}' source {element.name}" for element in sources]
        if with_devices and harmonics == 'odd':
            names = ', '.join(element.name for element in circuit.netlist.nonlinear_elements)
            raise ValueError(f"{label}: harmonics 'odd' beside the elements {names} of external circuit "
                             f"'{circuit.label}': diodes, switches and transistors break the half-wave symmetry (dc "
                             "and even orders of the current): use 'all' or 'auto'")
        self.voltage_coils = list(solver._voltage_coils)
        ports = {id(coil): position for position, coil in enumerate(self.voltage_coils)}
        try:
            drives = [(item, waveform_spectrum(item.waveform, item.amplitude))
                      for item in (*solver.coils, *solver.conductors) if item.drive != 'circuit']
            drives += [(boundary, waveform_spectrum(boundary.waveform)) for boundary in solver.boundaries
                       if boundary.load is not None]
            drives += [(external, waveform_spectrum(external.waveform)) for external in solver.external_fields]
            fundamentals = [source_fundamental(element.source, what) for element, what in zip(sources, source_labels)]
            if with_devices:   # its sources and gate waveforms enter in time (PeriodicCircuit): no spectra
                fundamentals += [source_fundamental(switch.source, f"external circuit '{circuit.label}' switch "
                                                                   f'{switch.name}')
                                 for switch in circuit.system.switches if switch.source is not None]
                sources = ()
            self.base = base_frequency([frequency for _, (_, tones) in drives for frequency, _ in tones]
                                       + fundamentals, period)
            spectra = [(item, spectrum_orders(spectrum, self.base)) for item, spectrum in drives]
            source_spectra = [source_spectrum(element.source, self.base, int(highest_order), what)
                              for element, what in zip(sources, source_labels)]
            drive_orders = {order for orders in (*(orders for _, orders in spectra), *source_spectra)
                            for order in orders}
            if with_devices:
                drive_orders |= {whole_multiple(frequency, self.base) for frequency in fundamentals if frequency > 0.0}
            # the B-H laws and the closed hysteresis loops are odd in B: only a dc drive, a magnet or a circuit device
            # brings even orders
            even_needed = (with_devices or 0 in drive_orders or solver._remanence_load is not None
                           or solver._magnet is not None)
            self.orders = kept_orders(harmonics, highest_order, {order for order in drive_orders if order > 0},
                                      even_needed)
            self.aft = AFT(self.orders, time_points(self.orders, requested_points, MIN_TIME_POINTS
                                                    if solver._hysteresis is None else HYSTERESIS_TIME_POINTS))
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
        self.voltage_drives = np.zeros((n_orders, len(self.voltage_coils)), dtype=np.complex128)   # V_k / m
        externals = {id(external): position for position, external in enumerate(solver.external_fields)}
        self.applied = np.zeros((n_orders, len(externals)), dtype=np.complex128)   # f_k of the external fields
        # solid conductors, drawn part: the known terminal voltages (0 for the bordered ones) and the prescribed net
        # currents (0 for the circuit-driven ones: _evaluate adds their port currents)
        conductors = {id(conductor): position for position, conductor in enumerate(solver.conductors)}
        self.bordered = list(solver._bordered)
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
                    self.voltage_drives[k, ports[id(item)]] += value / item.mirror_factor
                elif id(item) in externals:
                    self.applied[k, externals[id(item)]] += value
                    if item.lift is not None:   # (None beside a BEM exterior: no held face)
                        self.held[k] += value * item.lift
                    if item.background is not None:   # applied at infinity (module header)
                        self.load[k] += value * item.background
                elif id(item) in self.conductor_drives:
                    self.conductor_drives[id(item)][k] += value / item.current_factor
                elif id(item) in conductors:
                    self.known_voltages[k, conductors[id(item)]] += value / item.voltage_factor
                else:
                    self.load[k] += value * item.load
                    if id(item) in self.coil_currents:
                        self.coil_currents[id(item)][k] += value
        self.source_values = np.zeros((n_orders, len(sources)), dtype=np.complex128)   # CircuitSystem.sources order
        for column, spectrum in enumerate(source_spectra):
            for order, value in spectrum.items():
                if order not in index:
                    raise ValueError(f'{label}: {source_labels[column]} has harmonic order {order} of {self.base:g} '
                                     f"Hz, which the kept orders {self.orders.tolist()} leave out (harmonics 'odd' "
                                     "beside a source with even harmonics or a dc part: use 'all' or 'auto')")
                self.source_values[index[order], column] = value
        self.has_dc = bool(self.orders[0] == 0)
        if self.has_dc:
            ideal = [coil.name for coil in self.voltage_coils if not coil.resistance > 0.0]
            if ideal:
                raise ValueError(f"{label}: voltage-driven coil(s) {', '.join(ideal)} have no resistance (no sigma_dc "
                                 'on the winding), so their dc current is undetermined: give the winding material '
                                 "sigma_dc, or keep the odd orders only (harmonics 'odd', without a dc drive or "
                                 'remanence)')
            if solver._remanence_load is not None:
                self.load[0] += solver._remanence_load
        # unknowns per order: [free dofs or their class roots | bordered conductors' drives w | the driver's circuit
        # rows: voltage-coil currents, then the circuit's unknowns (with devices the port emfs)]
        self.free = solver._free
        self.reduction = solver._reduction
        self.prolongation = None if self.reduction is None else self.reduction.prolongation   # P, x_free = P y
        self.restriction = None if self.prolongation is None else self.prolongation.T.tocsr()
        self.n_field = int(solver._n_unknowns)
        self.n_fb = self.n_field + len(self.bordered)
        self.couplings = np.array([conductor.coupling for conductor in solver.conductors],
                                  dtype=np.float64).reshape(len(conductors), n_dofs)
        self.conductances = np.array([conductor.conductance for conductor in solver.conductors], dtype=np.float64)
        self.border_couplings = self.couplings[self.bordered_positions]
        self.border_columns = self._restrict(self.border_couplings[:, self.free])
        self.border_conductance = self.conductances[self.bordered_positions]
        self._bind_ports(circuit, label, with_devices)
        self.size = self.n_fb + self.n_circuit
        self.packing = RealPacking(self.orders, self.size)
        self._bind_open_boundaries()
        self.band = None            # a driver branch this study does not have (periodic_scope3d)
        self.magnets = self.dc_only = False   # these three: bound with the operators
        self.hysteresis = self.magnet_loss = None

    def _bind_open_boundaries(self) -> None:
        """The BEM exterior (None without) and the right-hand sides of its rows per order; beside an infinite-element
        layer the harmonics of the external fields' lift g (None without a layer or a field), `in_layer` its elements
        (module header)."""
        solver = self.solver
        self.exterior, self.layer_lift, self.exterior_loads = solver._exterior, None, None
        self.in_layer = None if solver._infinite is None else solver._infinite.layer
        if not solver.external_fields:
            return
        if self.exterior is not None:
            self.exterior_loads = self.applied @ np.stack([item.exterior for item in solver.external_fields])
        elif self.in_layer is not None:
            self.layer_lift = self.applied @ np.stack([item.inner for item in solver.external_fields])

    def _bind_ports(self, circuit, label, with_devices) -> None:
        """The ports (module header: the voltage-driven coils, then the circuit's): their rows in the circuit block,
        loads (p, n_dofs), border shares 1 / c_f (p, bordered), both as columns on the factors' rows (p, n_fb), series
        (n_orders, p) and voltage factors a_p. A circuit with devices: its PeriodicCircuit, the circuit block then one
        unknown per port."""
        solver = self.solver
        self.circuit, self.devices = circuit, None
        self.circuit_items = [] if circuit is None else circuit_port_items(
            circuit, (*solver.coils, *solver.conductors), 'coil or solid conductor', label)
        self.port_items = self.voltage_coils + self.circuit_items
        n_voltage, n_ports = len(self.voltage_coils), len(self.port_items)
        self.n_voltage = n_voltage
        if with_devices:
            self.devices = PeriodicCircuit(circuit, self.base, self.orders, self.aft.n_time, label)
            self.port_rows = np.arange(n_ports)
            self.n_circuit = n_ports
            self.closure = None      # (n_orders, p, p) Z_inf,k once closed (0 on the voltage-driven coils)
            self.port_impedances = np.zeros((self.orders.size, n_ports, n_ports), dtype=np.complex128)
            self.port_packing = RealPacking(self.orders, n_ports)
        else:
            rows = () if circuit is None else circuit.system.port_rows
            self.port_rows = np.concatenate((np.arange(n_voltage), n_voltage + np.asarray(rows, dtype=np.intp)))
            self.n_circuit = n_voltage + (0 if circuit is None else int(circuit.system.size))
        self.port_loads = np.zeros((n_ports, solver.dofs.n_dofs))
        self.port_border = np.zeros((n_ports, len(self.bordered)))
        self.port_series = np.zeros((self.orders.size, n_ports), dtype=np.complex128)
        self.port_voltage = np.ones(n_ports)
        border = {id(conductor): position for position, conductor in enumerate(self.bordered)}
        for port, item in enumerate(self.port_items):
            if id(item) in border:
                self.port_border[port, border[id(item)]] = 1.0 / item.current_factor
                self.port_voltage[port] = item.voltage_factor * item.current_factor
                continue
            factor = 1.0 if port < n_voltage else item.mirror_factor
            self.port_loads[port] = item.load
            self.port_series[:, port] = factor * item.resistance
            self.port_voltage[port] = factor
        self.port_columns = np.hstack((self._restrict(self.port_loads[:, self.free]), self.port_border))

    def _bind_operators(self) -> None:
        """The constant matrices of the build's pattern, the linear circuit rows and the saturating elements' reference
        data."""
        solver = self.solver
        dofs = solver.dofs
        self.stiffness_data = solver._curl_data + solver._gauge_data
        self.stiffness = solver._pattern.full(self.stiffness_data)
        self.mass = solver._sigma_matrix
        if self.n_circuit and self.devices is None:
            n_voltage, n_rows = self.n_voltage, self.n_circuit
            self.circuit_ops = np.zeros((self.orders.size, n_rows, n_rows), dtype=np.complex128)
            self.source_rows = np.zeros((self.orders.size, n_rows), dtype=np.complex128)
            self.source_rows[:, :n_voltage] = self.voltage_drives
            if self.circuit is not None:
                operators = [self.circuit.system.harmonic_operator(float(order) * self.omega) for order in self.orders]
                self.circuit_ops[:, n_voltage:, n_voltage:] = np.stack([operator for operator, _ in operators])
                self.source_rows[:, n_voltage:] = self.source_values @ operators[0][1].T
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
        # per group the positions of its hysteretic elements (their Jacobian is that of the loops) and of the others
        self.loop_rows = [np.flatnonzero(solver._hysteretic_position[chunk] >= 0) for chunk in self.curve_groups]
        self.point_rows = [np.flatnonzero(solver._hysteretic_position[chunk] < 0) if rows.size else slice(None)
                           for chunk, rows in zip(self.curve_groups, self.loop_rows)]
        self.curve_index, self.curve_maps = [], []   # per group of the others: dofs; (m, 6, 6) D -> P^T D P |det J|
        for chunk, rows in zip(self.curve_groups, self.point_rows):
            self.curve_index.append(np.searchsorted(self.curve_dofs, dofs.element_dofs[chunk[rows]]))
            geometry = tetrahedron_geometry(dofs.mesh, chunk[rows])
            maps = geometry.jacobian / geometry.determinant[:, None, None]
            self.curve_maps.append(_congruence(maps) * np.abs(geometry.determinant)[:, None, None])
        self._bind_hysteresis()
        self._bind_magnets()

    def _flux_map(self, elements, points, directions) -> tuple:
        """(csr map (rows, curve dofs) from A on self.curve_dofs to B along `directions` (m, points, r, 3) at the first
        `points` rule points of `elements`, rows element x point x direction; |det J| x rule weight (m, points), the
        rule summed at one point: a constant curl)."""
        import scipy.sparse
        dofs = self.solver.dofs
        _, _, curls = rule_basis(self.solver.order, 2 * self.solver.order)
        geometry = tetrahedron_geometry(dofs.mesh, elements)
        maps = geometry.jacobian / geometry.determinant[:, None, None]
        values = np.einsum('mprd,pnd->mprn', np.einsum('mprc,mcd->mprd', directions, maps), curls[:points])
        index = np.searchsorted(self.curve_dofs, dofs.element_dofs[elements])
        columns = np.broadcast_to(index[:, None, None, :], values.shape)
        n_rows, n_local = values.size // dofs.n_local, dofs.n_local
        flux = scipy.sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n_rows + 1) * n_local),
                                       shape=(n_rows, self.curve_dofs.size))
        weights = self.rule_weights if points > 1 else self.rule_weights.sum(keepdims=True)
        return flux, np.abs(geometry.determinant)[:, None] * weights

    def _bind_hysteresis(self) -> None:
        """The Jiles-Atherton elements: their closed loops (None without any), the map from A on the curve dofs to B on
        their law rows (HysteresisPoints3D's points x component: one point per element at degree 1, whose curl is
        constant, the rule points at degree 2), whose transpose gives the forces, and the rows' measures."""
        points = self.solver._hysteresis
        if points is None:
            return
        directions = np.broadcast_to(np.eye(3), (points.size, points.points, 3, 3))
        self.loop_flux, weights = self._flux_map(points.elements, points.points, directions)
        self.loop_measure = np.repeat(weights.ravel(), 3)
        self.hysteresis = PeriodicLoops(points.model, f'{self.solver._label()} Jiles-Atherton')
        self.counters['hysteresis_marches'] = self.counters['fixed_point_steps'] = 0

    def _bind_magnets(self) -> None:
        """The nonlinear magnets (solver._magnet, one law row per rule point at either degree): the map from A on the
        curve dofs to B along the easy axis at their points, whose transpose gives forces along it, the weights, the
        axis products (magnet, point, pair) and, per group, the magnets in it; dc_only: only the dc factor changes
        between Newton steps (no other nonlinear element, no magnet_saturation: the recoil slope is constant and the
        caps act on the dc force alone)."""
        solver = self.solver
        law = solver._magnet
        self.magnets = law is not None
        if not self.magnets:
            return
        elements, points = solver._magnet_elements, solver._magnet_points
        self.dc_only = bool(elements.size == solver._nonlinear.size and not law._saturating.any())
        axis = law.axis.reshape(elements.size, points, 3)
        self.magnet_rows = np.arange(law.size)
        self.magnet_flux, weights = self._flux_map(elements, points, axis[:, :, None, :])
        self.magnet_weights = weights.ravel()
        self.magnet_axes = np.stack([axis[..., first] * axis[..., second] for first, second in _PAIRS], axis=-1)
        self.magnet_groups = [np.flatnonzero(solver._magnet_index[chunk] >= 0) for chunk in self.curve_groups]

    @contextmanager
    def _laws(self, loop=None, magnet=None):
        """The solver's constitutive passes on the hysteretic elements' closed loops at one instant (LoopSample `loop`)
        instead of trials from its own, resting Jiles-Atherton state, and with `magnet` (_RecoilLaw) on an iterate's
        recoil lines instead of the committed caps."""
        solver = self.solver
        kept = solver._hysteresis, solver._magnet
        if kept[0] is not None:
            if loop is None:
                raise RuntimeError(f'{solver._label()}: a hysteretic evaluation without its closed loop')
            solver._hysteresis = _LoopPoints(kept[0], loop)
        if magnet is not None:
            solver._magnet = magnet
        try:
            yield
        finally:
            solver._hysteresis, solver._magnet = kept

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

    def _saturating_force(self, A, start) -> tuple:
        """(harmonics (n_orders, n_dofs) of int H(B(t)) . curl W dV of the nonlinear elements, their _State fields):
        tangents (pulled ones per group (n_time, m, p, 6), without its hysteretic elements; period-mean dH/dB per group
        (m, q, 6)), energies (n_time,) the stored energy of the single-valued ones, loops the hysteretic elements'
        closed loops, magnet the nonlinear magnets' cycle, loop_scale the size of int (B / mu0) . curl W on both (their
        H = B / mu0 - M: its round-off). start: the magnets on the lines of the committed caps, without a knee."""
        n_time = self.aft.n_time
        samples = self.aft.samples(A[:, self.curve_dofs])
        forces, energies = np.empty_like(samples), np.empty(n_time)
        pulled = [np.empty((n_time, index.shape[0], self.tangent_points, 6)) for index in self.curve_index]
        means = [0.0] * len(self.curve_groups)
        loops, law, largest = None, None, 0.0
        if self.hysteresis is not None:
            loops = self.hysteresis.solve((self.loop_flux @ samples.T).T)
            self.counters['hysteresis_marches'] = self.hysteresis.marches
            largest = float(np.abs(loops.induction).max())
        if self.magnets:
            law, rows = self.solver._magnet, self.magnet_rows
            flux = (self.magnet_flux @ A[:, self.curve_dofs].T).T
            flux_samples = self.aft.samples(flux)
            largest = max(largest, float(np.abs(flux_samples).max()) / MU0)
            lowest, phasors = period_minimum(flux, self.orders, flux_samples)
            caps, share = law.cycle_caps(rows, lowest)
            reluctivity = np.empty((n_time, law.size))
            line = caps, None
            if start:
                share = np.zeros_like(share)
                line = -np.ones_like(law.cap), law.amplitude * (1.0 + law.cap)
        for n in range(n_time):
            with self._laws(None if loops is None else loops.sample(n),
                            None if law is None else _RecoilLaw(law, *line, reluctivity[n])):
                force, energies[n], tangents, _ = self.solver._nonlinear_terms(self._curve_vector(samples[n]),
                                                                               tangents=True)
            forces[n] = force[self.curve_dofs]
            for group, tangent in enumerate(tangents):
                pulled[group][n] = self._pulled_tangent(group, tangent[self.point_rows[group]])
                means[group] = means[group] + tangent / n_time
        for mean, rows in zip(means, self.loop_rows):   # the mean branch slopes, floored as the time steps' tangent
            if rows.size:
                mean[rows, :, :3] = np.maximum(mean[rows, :, :3], MIN_TANGENT_FRACTION / MU0)
        self.counters['aft_evaluations'] += n_time
        F = np.zeros(A.shape, dtype=np.complex128)
        F[:, self.curve_dofs] = self.aft.harmonics(forces)
        magnet = None if law is None else _MagnetCycle(caps, share, phasors, self.aft.harmonics(reluctivity))
        return F, {'tangents': (pulled, means), 'energies': energies, 'loops': loops, 'magnet': magnet,
                   'loop_scale': largest * self.solver._remanent_curl_mass[1]}

    def _tangent_force(self, pulled, dA) -> np.ndarray:
        """(n_orders, curve dofs) harmonics of int (dH/dB(t) curl dA(t)) . curl W dV of the single-valued elements."""
        n_time, n_curve = self.aft.n_time, self.curve_dofs.size
        samples = self.aft.samples(dA[:, self.curve_dofs])
        forces = np.zeros(samples.shape)   # C-contiguous: scatter_add writes through its flat views
        for index, tangents in zip(self.curve_index, pulled):
            if not index.shape[0]:
                continue   # a group of hysteretic elements alone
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

    def _port_currents(self, unknowns, period=None) -> np.ndarray:
        """(n_orders, ports) currents of the ports; those of a circuit with devices from its period (0 before the ports
        are closed)."""
        if self.devices is None:
            return super()._port_currents(unknowns)
        currents = np.zeros((self.orders.size, len(self.port_items)), dtype=np.complex128)
        currents[:, :self.n_voltage] = unknowns[:, self.n_fb:self.n_fb + self.n_voltage]
        if period is not None:
            currents[:, self.n_voltage:] = period.currents
        return currents

    def _conductor_ports(self, unknowns) -> np.ndarray:
        """(n_orders, ports) terminal voltages v_f V_drawn of the ports on solid conductors (0 on coils)."""
        return self.port_voltage * (self._drives(unknowns) @ self.port_border.T)

    def _circuit_rows(self, unknowns, A, sources=True) -> tuple:
        """The 2D class's rows of a linear circuit, here with the voltage-driven coils' V_k / m - V_p,k before them,
        and with the ports on solid conductors, whose voltage is a border unknown."""
        rows, voltages = super()._circuit_rows(unknowns, A, sources)
        applied = self._conductor_ports(unknowns)
        rows[:, self.port_rows] -= applied
        return rows, voltages + applied

    def _port_emfs(self, unknowns, sources=True) -> np.ndarray:
        """(n_orders, ports) beside a circuit with devices: the voltage-driven coils' V_k / m, the circuit ports' E_k (a
        Jacobian passes the change, sources False)."""
        emfs = unknowns[:, self.n_fb:].copy()
        emfs[:, :self.n_voltage] = self.voltage_drives if sources else 0.0
        return emfs

    def _evaluate(self, unknowns, start=False) -> _State:
        """The state at the unknowns (module header); with circuit devices the circuit's period first
        (PeriodicCircuitError without one; no port currents before _close_ports). start: the first Newton step beside
        nonlinear magnets (_saturating_force)."""
        period = None
        if self.devices is not None and self.closure is not None:
            period = self.devices.solve(unknowns[:, self.n_fb + self.n_voltage:])
        A = self._full(unknowns)
        stiff = (self.stiffness @ A.T).T
        rates = self.slopes[:, None] * A
        mass_rate = (self.mass @ rates.T).T
        rows = stiff + mass_rate - self.load
        terms = [stiff, mass_rate, self.load]
        if self.exterior is not None:
            outside = self.exterior.edge_force(self.exterior.eliminate(A, self.exterior_loads)[0])
            rows += outside
            terms.append(outside)
        F, laws = None, {'tangents': None, 'energies': np.zeros(1)}
        if self.curve:
            F, laws = self._saturating_force(A, start)
            rows += F
            terms.append(F)
        currents = self._port_currents(unknowns, period) if self.n_circuit else None
        border, net = np.zeros((self.orders.size, 0), dtype=np.complex128), self._net_currents(currents)
        if self.solver.conductors:   # V c on the field rows, the bordered ones' G V + c . dA/dt - I
            voltages = self._voltages(unknowns)
            applied = voltages @ self.couplings
            rows += applied
            terms.append(applied)
            border = (self.border_conductance * voltages[:, self.bordered_positions]
                      + rates @ self.border_couplings.T - net)
        circuit, circuit_scale = np.zeros((self.orders.size, self.n_circuit), dtype=np.complex128), 0.0
        linkage = None
        if self.n_circuit:
            port = currents @ self.port_loads
            rows -= port
            terms.append(port)
            if self.devices is None:
                circuit, port_voltages = self._circuit_rows(unknowns, A)
                circuit_scale = (float(np.linalg.norm(self.source_rows)) + float(np.linalg.norm(port_voltages))
                                 + float(np.linalg.norm(np.einsum('kij,kj->ki', self.circuit_ops,
                                                                  unknowns[:, self.n_fb:]))))
            else:
                linkage = self._linkage(A) + self._conductor_ports(unknowns)
                if period is not None:
                    circuit, circuit_scale = self._emf_rows(currents, linkage, self._port_emfs(unknowns))
        residual = np.concatenate((self._restrict(rows[:, self.free]), border, circuit), axis=1)
        scale = sum(float(np.linalg.norm(term[:, self.free])) for term in terms) + float(np.linalg.norm(net))
        state = _PortState(unknowns, A, F, residual, self._norm(residual[:, :self.n_fb]), scale,
                           self._norm(residual[:, self.n_fb:]), circuit_scale, period=period, linkage=linkage, **laws)
        if self.devices is None or self.n_voltage:
            state.rest_weight = self._rest_weight
        return state

    def _net_currents(self, currents) -> np.ndarray:
        """(n_orders, n_bordered) net currents (drawn part) the bordered conductors must carry: the prescribed ones and
        the shares of the port currents (None: no port)."""
        net = self._border_currents()
        return net if currents is None else net + currents @ self.port_border

    def _close_ports(self, state) -> _State:
        """As the 2D class, beside voltage-driven coils: Z_inf from the circuit ports' impedance at the highest order
        with those coils' currents eliminated (their source is a short circuit there), E = V - Z_inf I at the state's
        port voltages and currents, the circuit solved for it, its currents exchanged in the residual."""
        n_voltage, n_fb = self.n_voltage, self.n_fb
        impedance = self.port_impedances[-1]
        own = impedance[n_voltage:, n_voltage:]
        if n_voltage:
            own = own - impedance[n_voltage:, :n_voltage] @ np.linalg.solve(impedance[:n_voltage, :n_voltage],
                                                                            impedance[:n_voltage, n_voltage:])
        closed = self.devices.closure
        if closed is not None and np.linalg.norm(own - closed) <= CLOSURE_CHANGE * np.linalg.norm(closed):
            return state
        self.devices.close(own)
        self.closure = np.zeros_like(self.port_impedances)
        self.closure[:, n_voltage:, n_voltage:] = self.devices.closure_impedances()
        before = self._port_currents(state.unknowns, state.period)
        emf = self._emf_rows(before, state.linkage, 0.0)[0][:, n_voltage:]
        period = self.devices.settle(emf)
        unknowns = state.unknowns.copy()
        unknowns[:, n_fb + n_voltage:] = emf
        after = self._port_currents(unknowns, period)
        residual = state.residual.copy()
        residual[:, :n_fb] += (before - after) @ self.port_columns
        residual[:, n_fb:], circuit_scale = self._emf_rows(after, state.linkage, self._port_emfs(unknowns))
        loads = self.port_loads[:, self.free]
        sizes = [float(np.linalg.norm(currents @ loads)) + float(np.linalg.norm(self._net_currents(currents)))
                 for currents in (before, after)]
        out = replace(state, unknowns=unknowns, residual=residual, norm=self._norm(residual[:, :n_fb]),
                      scale=state.scale - sizes[0] + sizes[1], circuit_norm=self._norm(residual[:, n_fb:]),
                      circuit_scale=circuit_scale, period=period)
        out.rest_weight = state.rest_weight   # (no field: replace() leaves it out)
        return out

    def _rest_weight(self, state) -> float:
        """Field-row size per volt of the ports on the current factors: the largest |C Z_k^-1| over the orders (the port
        load their currents make), at least the load per circuit residual that this state's own first correction makes
        (a circuit's current sources), so the line search weighs both sides alike from the first step on."""
        if self.devices is not None:   # the circuit's port currents are 0: the voltage-driven coils alone
            own = slice(0, self.n_voltage)
            return max(float(np.linalg.norm(self.port_columns[own].T @ np.linalg.inv(impedance[own, own]), 2))
                       for impedance in self.port_impedances)
        rows = self.port_rows
        if not rows.size:
            return 1.0
        weight, loads = 0.0, []
        for position, (_, _, inverse) in self._schur.items():
            weight = max(weight, float(np.linalg.norm(self.port_columns.T @ inverse[np.ix_(rows, rows)], 2)))
            loads.append(float(np.linalg.norm((inverse[rows] @ state.residual[position, self.n_fb:])
                                              @ self.port_columns)))
        return max(weight, math.hypot(*loads) / max(state.circuit_norm, 1e-300))

    def _jacobian(self, state, change) -> np.ndarray:
        dA = np.zeros((self.orders.size, self.solver.dofs.n_dofs), dtype=np.complex128)
        dA[:, self.free] = self._prolong(change[:, :self.n_field])
        rows = (self.stiffness @ dA.T).T + self.slopes[:, None] * (self.mass @ dA.T).T
        if self.exterior is not None:
            rows += self.exterior.edge_force(self.exterior.eliminate(dA)[0])
        if self.curve:
            rows[:, self.curve_dofs] += self._tangent_force(state.tangents[0], dA)
        if self.hysteresis is not None:   # dH(t) of the closed loops for the whole waveform change
            waveform = self.aft.samples((self.loop_flux @ dA[:, self.curve_dofs].T).T)
            field = self.aft.harmonics(state.loops.field_change(waveform) * self.loop_measure)
            rows[:, self.curve_dofs] += (self.loop_flux.T @ field.T).T
        if self.magnets:   # dH = -share dB_par(t_low) / (mu0 + dL/dH) along the axis at every instant
            magnet = state.magnet
            lowest = ((self.magnet_flux @ dA[:, self.curve_dofs].T).T * magnet.phasors).real.sum(axis=0)
            field = magnet.reluctivity * (magnet.share * lowest * self.magnet_weights)
            rows[:, self.curve_dofs] -= (self.magnet_flux.T @ field.T).T
        border = np.zeros((self.orders.size, 0), dtype=np.complex128)
        if self.bordered:
            drives = self._drives(change)
            rows += drives @ self.border_couplings
            border = self.border_conductance * drives + self.slopes[:, None] * (dA @ self.border_couplings.T)
        circuit = np.zeros((self.orders.size, 0), dtype=np.complex128)
        if self.n_circuit:
            if self.devices is None:
                currents = self._port_currents(change)
                circuit, _ = self._circuit_rows(change, dA, sources=False)
            else:
                currents = self._device_currents(change[:, self.n_fb:])
                circuit, _ = self._emf_rows(currents, self._linkage(dA) + self._conductor_ports(change),
                                            self._port_emfs(change, sources=False))
            rows -= currents @ self.port_loads
            if self.bordered:
                border = border - currents @ self.port_border
        return np.concatenate((self._restrict(rows[:, self.free]), border, circuit), axis=1)

    def _device_currents(self, change) -> np.ndarray:
        """(n_orders, ports) change of the port currents with the unknowns [voltage-coil currents | emfs] of a circuit
        with devices, at the state of _prepare_devices."""
        packing = self.port_packing
        return packing.unpack(self._device_step[0] @ packing.pack(change))

    def _prepare_devices(self, state) -> None:
        """J = d(port currents) / d u of the unknowns u = [voltage-coil currents | emfs] (the identity, the period's
        Phi') and the inverse of the rows Z J u - Z_inf J u - K u with the field eliminated (K = 1 on the emfs, 0 on the
        voltage coils), negated, over all orders (packed; the preconditioner's only: a singular one is left to
        GMRES)."""
        length = self.port_packing.length
        positions = np.arange(length).reshape(-1, len(self.port_items))
        own, driven = positions[:, :self.n_voltage].ravel(), positions[:, self.n_voltage:].ravel()
        currents = np.zeros((length, length))
        currents[own, own] = 1.0
        currents[np.ix_(driven, driven)] = self.devices.tangent(state.period)
        system = -real_blocks(self.port_impedances - self.closure) @ currents
        system[driven, driven] += 1.0
        try:
            inverse = np.linalg.inv(system)
        except np.linalg.LinAlgError:
            inverse = np.eye(length)
        self._device_step = (currents, inverse)

    def _factorize(self, state) -> None:
        """One direct factor per kept order of the free block (P^T K P with periodic ties) of K(mean tangent) + M_alpha
        + s_k M_sigma, bordered by the current- and circuit-driven conductors (dc: real, unbordered) and by a BEM
        exterior's rows (all orders; _factor_solve) and, with ports, their responses and the inverse circuit rows
        (circuit devices: their impedances). A refresh refactorises on the order's kept plan / analysis (its pattern is
        the same in every set-up); SuperLU factors are dropped first.
        Nonlinear magnets: the dc matrix has their caps' share in it (module header); with dc_only (_bind_magnets) a
        refresh refactorises that order alone."""
        solver = self.solver
        pattern, host = solver._pattern, solver.host_solver
        data = self.stiffness_data
        if self.curve:
            data = data.copy()
            for group, chunk in enumerate(self.curve_groups):
                pattern.add(data, group, nedelec_curl_tangent_blocks_3d(solver.dofs, state.tangents[1][group], chunk,
                                                                        2 * solver.order))
        dc_data = data
        if self.magnets and state.magnet.share.any():   # (order 0 is always kept beside magnets)
            dc_data = data.copy()
            shared = (state.magnet.share * state.magnet.reluctivity[0].real).reshape(self.magnet_axes.shape[:2])
            for group, (chunk, rows) in enumerate(zip(self.curve_groups, self.magnet_groups)):
                if rows.size:
                    index = solver._magnet_index[chunk[rows]]
                    pattern.add(dc_data, group, nedelec_curl_tangent_blocks_3d(
                        solver.dofs, -shared[index][..., None] * self.magnet_axes[index], chunk[rows],
                        2 * solver.order), elements=rows)
        for position, slope in enumerate(self.slopes):
            dc = bool(self.orders[position] == 0)
            if self.dc_only and not dc and position in self._factors:
                continue
            matrix = (solver._reduced(dc_data) if dc else
                      solver._bordered_matrix(solver._reduced(data + slope * solver._sigma_data), slope))
            if self.exterior is not None:
                matrix = self.exterior.extend(matrix, self.free)
            previous = self._factors.pop(position, None)
            if host.back_end not in CUDSS_BACK_ENDS and host.back_end not in HOST_DIRECT_BACK_ENDS:
                release_factor(previous)
                previous = None
            solver._expect_order(solver._free, matrix.shape[0] - self.n_field)
            factor = host.factorize_host(matrix, real=dc, symmetric=True, previous=previous)
            self._factors[position] = factor
            if self.devices is not None:
                self._schur[position] = self._port_responses(position, factor)
                self.port_impedances[position] = self._schur[position][2]
            elif self.n_circuit:
                self._schur[position] = self._circuit_schur(position, factor)
        self.counters['preconditioner_refreshes'] += 1

    def _factor_solve(self, factor, rows) -> np.ndarray:
        """One order's factor on its field (+ border) rows; a BEM exterior's rows, 0, appended and dropped again."""
        if self.exterior is None:
            return np.asarray(factor.solve_host(rows))
        extended = np.zeros(rows.size + self.exterior.n_rows, dtype=rows.dtype)
        extended[:rows.size] = rows
        return np.asarray(factor.solve_host(extended))[:rows.size]

    def _port_responses(self, position, factor) -> tuple:
        """(responses X = F^-1 C (n_fb, ports), None at dc; factors a_p s_k (ports,), at dc a_p; port impedances Z
        (ports, ports)) of one order (module header: at dc the resistances)."""
        n_ports = len(self.port_items)
        impedance = np.diag(self.port_series[position])
        if self.orders[position] == 0:
            shares = (self.port_border / self.border_conductance) @ self.port_border.T
            return None, self.port_voltage, impedance + self.port_voltage[:, None] * shares
        responses = (np.stack([self._factor_solve(factor, column.astype(np.complex128))
                               for column in self.port_columns], axis=1) if n_ports
                     else np.zeros((self.n_fb, 0), dtype=np.complex128))
        scale = self.port_voltage * self.slopes[position]
        return responses, scale, impedance + scale[:, None] * (self.port_columns @ responses)

    def _circuit_schur(self, position, factor) -> tuple:
        """As the 2D class; without an external circuit the voltage-driven coils alone: the inverse of -Z."""
        if self.circuit is not None:
            return super()._circuit_schur(position, factor)
        responses, scale, impedance = self._port_responses(position, factor)
        inverse = np.linalg.inv(-impedance)
        if not np.all(np.isfinite(inverse)):
            raise RuntimeError(f'{self.solver._label()}: the impedance matrix of the voltage-driven coils is singular '
                               f'at harmonic order {int(self.orders[position])}')
        return responses, scale, inverse

    def _field_solve(self, position, rows) -> np.ndarray:
        """One order's factor on field + border rows (n_fb,); the dc real: V = r_b / G_c first (no induced voltage, no
        eddy current), then the field with it."""
        factor = self._factors[position]
        if self.orders[position] != 0:
            return self._factor_solve(factor, rows)
        drives = rows[self.n_field:].real / self.border_conductance
        field = np.real(self._factor_solve(factor, rows[:self.n_field].real - drives @ self.border_columns))
        return np.concatenate((field, drives))

    def _open_voltages(self, position, rows, values) -> np.ndarray:
        """(ports,) voltages less their Z I of one order at the field solve `values` of the rows `rows` (dc: the border
        rows' alone, `values` None)."""
        scale = self._schur[position][1]
        if self.orders[position] != 0:
            return scale * (self.port_columns @ values)
        return scale * (self.port_border @ (rows[self.n_field:].real / self.border_conductance))

    def _precondition(self, residual) -> np.ndarray:
        """Block solve per order: the field at zero port currents y0 = F^-1 r_f, the circuit rows with the field
        eliminated x = T^-1 (r_c + E a s C^T y0), y = y0 + X I; dc: the circuit rows first, then the field with their
        currents. With circuit devices _device_precondition."""
        if self.devices is not None:
            return self._device_precondition(residual)
        out = np.empty_like(residual)
        n, ports = self.n_fb, self.port_rows
        for position in range(self.orders.size):
            rows = residual[position, :n]
            dc = bool(self.orders[position] == 0)
            values = None if dc else self._field_solve(position, rows)
            if self.n_circuit:
                responses, _, inverse = self._schur[position]
                circuit = residual[position, n:].copy()
                circuit[ports] += self._open_voltages(position, rows, values)
                x = inverse @ circuit
                if dc:
                    x = x.real
                    rows = rows + x[ports] @ self.port_columns
                else:
                    values = values + responses @ x[ports]
                out[position, n:] = x
            out[position, :n] = self._field_solve(position, rows) if dc else values
        return out

    def _device_precondition(self, residual) -> np.ndarray:
        """_precondition beside a circuit with devices: the condensed rows of all orders at once (_prepare_devices),
        between the field at zero port currents and its response to theirs."""
        out = np.zeros_like(residual)
        n = self.n_fb
        rhs = -residual[:, n:]
        for position in range(self.orders.size):
            rows = residual[position, :n]
            if self.orders[position] != 0:
                out[position, :n] = self._field_solve(position, rows)
            rhs[position] += self._open_voltages(position, rows, out[position, :n])
        packing = self.port_packing
        unknowns = packing.unpack(self._device_step[1] @ packing.pack(rhs))
        currents = self._device_currents(unknowns)
        for position in range(self.orders.size):
            if self.orders[position] != 0:
                out[position, :n] += self._schur[position][0] @ currents[position]
            else:
                out[position, :n] = self._field_solve(position,
                                                      residual[position, :n] + currents[position] @ self.port_columns)
        out[:, n:] = unknowns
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
        self.reduced = A if self.layer_lift is None else A - self.layer_lift   # what the layer's elements read
        currents = self._port_currents(state.unknowns, state.period)
        for position, item in enumerate(self.port_items):
            if id(item) in self.coil_currents:
                self.coil_currents[id(item)] = currents[:, position].copy()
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
        if self.layer_lift is not None:   # the layer's share is that of its reduced field
            self.stored += self._layer_energy_change()
        self.exterior_unknowns, self.exterior_energy = None, 0.0
        if self.exterior is not None:
            solution, residuals = self.exterior.eliminate(A, self.exterior_loads)
            self.exterior_unknowns = solution
            self.exterior_energy = 0.5 * mean_product(solution, residuals, orders)
            self.stored += self.exterior_energy
            if self.exterior_loads is not None:
                self.supplied -= mean_product(self.slopes[:, None] * self.exterior_loads, solution, orders)
        if solver._remanence_load is not None:   # w = nu |B|^2 / 2 - nu B_r . B
            self.stored -= float(A[0].real @ solver._remanence_load)
        self._publish_hysteresis(state)
        self._core_losses()
        self._check_return_path(state)
        self._fill_harmonic_analysis()
        self._fill_bh_loops()
        if self.devices is not None:
            self._publish_devices(state)
        elif self.circuit is not None:
            x = state.unknowns[:, self.n_fb + self.n_voltage:]
            empty = np.zeros(0, dtype=bool)
            self.circuit.set_periodic([HarmonicResult(float(order) * self.omega, x[position].copy(), empty, (),
                                                      self.source_values[position].copy())
                                       for position, order in enumerate(orders)], self.period, self.aft.n_time)
        self.results = {'iterations': iterations}

    def _layer_energy_change(self) -> float:
        """1/2 <r . K_layer r> - 1/2 <A . K_layer A> of the infinite-element layer beside external fields [J]."""
        layer = self.solver._layer_curl
        return 0.5 * (mean_product(self.reduced, (layer @ self.reduced.T).T, self.orders)
                      - mean_product(self.A, (layer @ self.A.T).T, self.orders))

    def _publish_hysteresis(self, state) -> None:
        """The converged closed loops (self.loops, None without hysteresis) and their loss, the period mean of H . dB/dt
        from the harmonics (what the discrete equations take from the field): per hysteretic element [W/m^3] and total
        [W]; the warning when the loops' polygon areas through the samples say otherwise (LOOP_AREA_WARNING)."""
        self.loops, self.hysteresis_density, self.hysteresis_loss = state.loops, None, 0.0
        if self.hysteresis is None:
            return
        solver = self.solver
        rates = self.slopes[:, None] * (self.loop_flux @ state.A[:, self.curve_dofs].T).T   # (dc: 0)
        loss = 0.5 * np.einsum('kr,kr->r', self.aft.harmonics(state.loops.field), rates.conj()).real
        shape = (solver._hysteresis.size, -1)
        measure = self.loop_measure.reshape(shape)
        power = (loss.reshape(shape) * measure).sum(axis=1)
        self.hysteresis_density = 3.0 * power / measure.sum(axis=1)   # (each volume counted once per component)
        self.hysteresis_loss = float(power.sum())
        polygon = float(state.loops.areas() @ self.loop_measure) / self.period
        if abs(polygon - self.hysteresis_loss) > LOOP_AREA_WARNING * abs(self.hysteresis_loss):
            label = solver._label()
            model_check_of(solver.domain).warn(
                f'{label}: the hysteresis loss of the harmonics ({self.hysteresis_loss:.4g} W) and the area of the '
                f'loops through the {self.aft.n_time} time samples ({polygon:.4g} W) differ',
                'the samples do not resolve the loops; raise time_points', key=(label, 'loop area'))

    def _core_losses(self) -> None:
        """Feed the core-loss windows whole periods of the element-mean B, as in the 2D class (_feed_core_loss), here
        synthesised from its harmonics on core_loss_samples points: B is their exact sum, so a finer grid than that of
        the B-H laws costs little. The windows then hold the losses of the closed period (q_core, the region totals).
        """
        solver = self.solver
        core = solver._core_time
        if core is None:
            return
        flux = np.stack([self._flux_means(core.items, axis) for axis in range(3)], axis=2)   # (orders, items, 3)
        self._check_core_windows(core, flux)
        n_time = core_loss_samples(int(self.orders.max()), self.aft.n_time)
        phases = np.exp(2j * math.pi / n_time * np.outer(np.arange(n_time), self.orders))
        flat = flux.reshape(self.orders.size, -1)
        _feed_core_loss(core, lambda n: ((phases[n].real @ flat.real - phases[n].imag @ flat.imag)
                                         .reshape(core.items.size, 3)),
                        n_time, self.period, solver._core_weights, solver._label())

    def _check_core_windows(self, core, flux) -> None:
        """Warn of a core_loss window that holds no whole number of repeats of its region's B, or, with the Steinmetz
        model, which reads 1 / window as the frequency, more than one: from the orders that carry more than
        CORE_ORDER_SHARE of the region's |B|^2."""
        power = np.einsum('kic,kic->ki', flux, flux.conj()).real
        power[self.orders == 0] = 0.0
        for index, region in enumerate(core.set.regions):
            shares = power[:, core.set.region_of[core.items] == index].sum(axis=1)
            orders = self.orders[shares > CORE_ORDER_SHARE * shares.sum()]
            if not orders.size:   # no alternating field
                continue
            window = float(core.periods[index])
            repeats = orders * window / self.period
            whole = np.rint(repeats)
            if (np.abs(repeats - whole) > 1e-6 * repeats).any():
                text = f'is no whole number of repeats of its flux density (base period {self.period:.6g} s)'
            elif region.parameters.model == 'steinmetz' and np.gcd.reduce(whole.astype(np.int64)) > 1:
                text = (f'holds {int(np.gcd.reduce(whole.astype(np.int64)))} repeats of its flux density, but the '
                        'Steinmetz model takes 1 / period as the frequency')
            else:
                continue
            label = self.solver._label()
            model_check_of(self.solver.domain).warn(
                f"{label}: the period {window:g} s of core_loss '{region.name}' {text}",
                'the loss of that region is not the loss per cycle: set its period to the repeat time of the drives',
                key=(label, region.name, 'core window'))

    def _port_power(self) -> float:
        """Period-mean power [W] the circuit's field ports take, of the unfolded devices."""
        total = 0.0
        for item in self.circuit_items:
            if id(item) in self.coil_values:
                factor, (current, voltage, _) = item.mirror_factor, self.coil_values[id(item)]
            else:
                factor, (current, voltage) = item.current_factor * item.voltage_factor, self.conductor_values[id(item)]
            total += factor * mean_product(current, voltage, self.orders)
        return total

    def _check_return_path(self, state) -> None:
        """Refuse a field in which only the gauge term balances a solid conductor's net current (module header): the
        gauge share <A . M_alpha A> of the work <A . (M_alpha A + K_curl A + F)> (an infinite-element layer's on its
        reduced field, twice the energy beyond a BEM exterior) above _GAUGE_SHARE."""
        solver = self.solver
        if not solver.conductors:
            return
        A = state.A
        gauge = mean_product(A, (solver._gauge_matrix @ A.T).T, self.orders)
        work = mean_product(A, (self.stiffness @ A.T).T, self.orders) + 2.0 * self.exterior_energy
        if self.layer_lift is not None:
            work += 2.0 * self._layer_energy_change()
        if state.F is not None:
            work += mean_product(A, state.F, self.orders)
        if self.magnets:   # F holds the nonlinear magnets' source nu J_a m, elsewhere a load: taken out of the work
            law = solver._magnet
            work += float((self.magnet_flux @ A[0].real[self.curve_dofs])
                          @ (self.magnet_weights * law.amplitude * law.cap / (MU0 * law.recoil)))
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

    def _flux_means(self, elements, axis) -> np.ndarray:
        """(n_orders, elements) harmonics of the element-mean B along `axis` on sorted elements: in an infinite-element
        layer the pulled-back B of the reduced field, as the time steps show it."""
        flux = self._element_means(self.A, elements, axis)
        if self.layer_lift is not None:
            inside = np.flatnonzero(self.in_layer[elements])
            flux[:, inside] = self._element_means(self.reduced, elements[inside], axis)
        return flux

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
        linear ones, the B-H laws and closed loops at the rule points of the nonlinear ones; 0 in an infinite-element
        layer, as the time steps show it."""
        solver = self.solver
        flux = self._flux_means(elements, axis)
        field = self.aft.samples(solver._reluctivity[elements, axis] * flux)
        if solver._remanent is not None:
            field -= solver._remanent[elements, axis]
        if self.in_layer is not None:
            field[:, self.in_layer[elements]] = 0.0
        if not self.curve:
            return field
        positions = np.searchsorted(solver._nonlinear, elements)
        inside = np.flatnonzero(np.isin(elements, solver._nonlinear))
        if not inside.size:
            return field
        samples = self.aft.samples(self.A[:, self.curve_dofs])
        for n in range(self.aft.n_time):
            values = self._curve_vector(samples[n])
            with self._laws(None if self.loops is None else self.loops.sample(n)):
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
            return self._flux_means(elements, axis)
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
            source = self.reduced if self.in_layer is not None and self.in_layer[element] else self.A
            values = np.stack([evaluate_nedelec_3d(solver.dofs, row, *place)[1][0] for row in source])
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
            flux = self.aft.samples(self._flux_means(element, loop.axis)[:, 0])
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
        if self.layer_lift is not None:   # _publish, the probes and the snapshots read A - g with it
            solver._layer_lift = at_time(self.layer_lift, orders, omega, time)
        if self.exterior is not None:
            self.exterior.store(at_time(self.exterior_unknowns, orders, omega, time))
        for coil in solver.coils:
            coil.current, coil.voltage, coil.flux_linkage = (float(at_time(series, orders, omega, time))
                                                             for series in self.coil_values[id(coil)])
            coil.circuit_current = complex(coil.current)
        for conductor in solver.conductors:   # drawn part; _publish reads the voltage for E
            conductor.current, conductor.voltage = (float(at_time(series, orders, omega, time))
                                                    for series in self.conductor_values[id(conductor)])
            if conductor.drive == 'circuit':
                conductor.circuit_current = complex(conductor.terminal_current)
        solver.time = time
        loop = None
        if self.loops is not None:   # H on the way from the sample before; w_hyst per period (_publish adds no work)
            loop = self.hysteresis.between(self.loops, int(number) * self.aft.n_time // self.n_samples,
                                           self.loop_flux @ solver.values[self.curve_dofs])
            density = np.zeros(solver.window.size)
            density[solver._hysteresis.elements] = self.hysteresis_density * self.period
            solver._element_values = {**solver._element_values, 'w_hyst': density}
        recorders, solver.bh_loops = solver.bh_loops, []   # _publish would append this sample to them
        try:
            with self._laws(loop):
                solver._publish(0.0)
        finally:
            solver.bh_loops = recorders
        solver._energies = {**dict.fromkeys(ENERGY_NAMES, 0.0), **self._period_energies()}
        solver._record_probes(time)
        self.selected = int(number)

    def _period_energies(self) -> dict:
        """The drawn window's mean stored energy [J] and eddy loss [W], eddy, hysteresis and input energy per period
        [J]."""
        return {'energy': self.stored, 'eddy_loss': self.loss, 'eddy_energy': self.loss * self.period,
                'hysteresis_energy': self.hysteresis_loss * self.period, 'input_energy': self.supplied * self.period}

    def scalars(self) -> dict:
        """The type's scalars in periodic mode (x the window mirror factor): energy the period-mean stored energy [J]
        (without the hysteretic elements, as in the time steps; an infinite-element layer and the space beyond a BEM
        exterior included, with an external field the scattered field's there), eddy_loss the period-mean loss [W],
        eddy_energy / hysteresis_energy / input_energy per period [J], energy_balance_error = (input - eddy loss -
        hysteresis loss) x period (the residual, the truncation and aliasing of the saturating law), the mechanical and
        numerical ones 0; with coils winding_loss [W] (the period mean of their resistive loss) and winding_energy [J]
        (per period); coil and conductor values and Lorentz totals of the shown sample; the core-loss region totals
        <region>_loss [W]; the harmonic_analysis scalars."""
        if self.results is None:
            return {}
        solver = self.solver
        values = {name: 0.0 for name in ('energy', 'eddy_loss', 'eddy_energy', 'hysteresis_energy', 'mechanical_power',
                                         'mechanical_energy', 'input_energy', 'numerical_dissipation')}
        values.update({name: solver.window_mirror_factor * value for name, value in self._period_energies().items()})
        values['energy_balance_error'] = (values['input_energy'] - values['eddy_energy']
                                          - values['hysteresis_energy'])
        values.update(solver.lorentz_scalars())
        if solver.coils:
            currents = [(coil.resistance, self.coil_currents[id(coil)]) for coil in solver.coils]
            values['winding_loss'] = solver.window_mirror_factor * sum(
                resistance * mean_product(current, current, self.orders) for resistance, current in currents)
            values['winding_energy'] = values['winding_loss'] * self.period
        for coil in solver.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in solver.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.terminal_voltage})
        values.update({f'{region.name}_loss': region.loss for region in solver._core_losses.regions})   # unfolded
        if solver._harmonics is not None:
            values.update(solver._harmonics.scalars())
        return values

    def summary(self) -> str:
        counters = self.counters
        return (f'harmonic balance on {self.orders.size} orders of {self.base:.6g} Hz (highest '
                f'{int(self.orders.max())}), {self.n_field:,} edge unknowns'
                + (' (after the periodic ties)' if self.reduction is not None else '')
                + (f', {len(self.bordered)} current- or circuit-driven conductor voltage(s)' if self.bordered
                   else '')
                + (f', {self.n_voltage} voltage-driven coil current(s)' if self.n_voltage else '')
                + (f", {self.n_circuit - self.n_voltage} unknowns of external circuit '{self.circuit.label}'"
                   if self.circuit is not None else '') + ' per order, '
                + (f'BEM exterior on {self.exterior.n_rows} trace unknowns eliminated (dense block in every factor), '
                   if self.exterior is not None else '')
                + (f'{self.aft.n_time} time samples per period, ' if self.curve else 'linear materials, ')
                + f"{counters['newton_iterations']} Newton iterations, "
                f"{counters['gmres_iterations']} GMRES iterations, "
                f"{counters['preconditioner_refreshes']} preconditioner set-ups ({self.orders.size} factors each"
                + (', from the second on the dc one alone' if self.dc_only else '') + '), '
                f'relative residual {self.relative_residual:.2e}; eddy loss '
                f'{self.solver.window_mirror_factor * self.loss:.6g} W (period mean)'
                + (f', hysteresis loss {self.solver.window_mirror_factor * self.hysteresis_loss:.6g} W '
                   f"({counters['hysteresis_marches']} marches over the period)" if self.loops is not None else '')
                + ''.join(f", core loss of '{region.name}' {region.loss:.6g} W"
                          for region in self.solver._core_losses.regions)
                + self._device_summary()
                + (f'; nonlinear magnets: the cycle demagnetises them by up to {100.0 * self.magnet_loss[0]:.3g} % of '
                   f'B_r (volume mean {100.0 * self.magnet_loss[1]:.3g} %)' if self.magnet_loss is not None else ''))
