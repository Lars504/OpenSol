"""Periodic steady state of magnetic_fields_transient (MagneticTransientFEMPhysics: planar A_z or axisymmetric A_phi
on P1 triangles) solved directly by harmonic balance, for the periodic_steady_state study: the unknowns are the
harmonics A_k (k on the kept orders of the base frequency f0 of the commensurate drive tones) of the solve's field
unknowns (the free dofs, or their class roots under periodic / sector ties), of the current-driven conductors' border
rows and of an external circuit's MNA unknowns; the saturating law enters through the alternating frequency-time
transform (the transient solver's own _constitutive at equally spaced samples of one period, so every single-valued
law it knows works here unchanged; Jiles-Atherton elements by their closed loops, below); Newton on the harmonic
residual with GMRES on the harmonic Jacobian (the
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
voltage (m its mirror factor; a litz coil's R times its exact strand skin factor z(j omega_k) =
sigma litz_strand_resistivity, 1 at dc). A circuit with diodes, switches or transistors (D / S / M / Q / J) is
solved in time instead (below). Laminated cores and litz windings (the transient's DispersiveRegions) are
exact per order: their elements' blocks D_k = sum_c nu_c(omega_k) int Q_c^T Q_c dV with the frequency-domain laws the
time-domain series approximate (transient_homogenization.exact_reluctivity: lamination_permeabilities,
litz_proximity_permeability; dc their omega -> 0 limits), D_k in every order's Jacobian and factor and D_k - D_0 in the
residual (the AFT force holds the dc law D_0 there, the model being linear in them); their loss per order (omega_k /
2) Im(a_k^H D_k a_k). A moving band turning at a prescribed speed commensurate with f0 adds its angle-mean
block to K and its rotor-stator coupling as an exact shift between time orders (periodic_band.PeriodicBand, which also
corrects the preconditioner by Woodbury on the band amplitudes). A linear model reduces order by order to
magnetic_fields_ac's system (one Newton step, one GMRES iteration on the exact preconditioner; a turning band couples
the orders, its preconditioner stays exact). An infinite-element layer's constant blocks or a BEM exterior's dense one
(real, the same at every order: no eddy current outside) join K (the solver's _blocks_matrix) and their force and
energy come with _constitutive. An external field f(t) B0 beside either is applied at infinity as in the time steps:
f_k the harmonics of its waveform, g the solver's unit lift, a its applied load, K_o the open boundary's matrix; the
force reads K_o (A - f(t) g) at every sample (_evaluate), so F_k holds K_o (A_k - f_k g), L_k gains f_k a and the held
dofs of the modelled region take f_k g; the Jacobian does not change. Mean input power: <f a . dA/dt> - <f' g . K_o (A -
f g)>, the second what the internal work <dA/dt . K_o (A - f g)> keeps beside the closed cycle of the reduced field's
energy (_finish_step books the same per step).

Nonlinear magnets (magnet_law, magnet_coercivity): once the drive has cycled, each rule point moves on one recoil line
J = J_a m + L(H), whose cap m the cycle itself fixes: m = min(m_start, tanh((H_low + H_k) / H_w)), H_low the lowest H
along the easy axis over the period, m_start the committed cap the solve starts from. H(B) is monotone, so H_low
belongs to the lowest B_par(t), found on the trigonometric polynomial itself (harmonic_balance.period_minimum), not on
the samples: its error is that of the harmonic truncation. m is thus an explicit, Lipschitz function of the unknown
waveform and the equations hold it exactly. Not done: outer passes that solve at a frozen cap, commit and solve again;
each books for good what an unconverged cycle loses (its truncation error, its way back up through the knee).
- Tangent: on the recoil line dH(t) = (dB_par(t) - share dB_par(t_low)) / (mu0 + L'(t)) (MagnetLaw.cycle_caps; share 0
  where m_start holds): a part per sample like the saturating points', and a coupling of every order to t_low whose
  force is a dc one (magnet_saturation aside). The dc block takes the along-axis tangent x (1 - share), so the
  block-diagonal preconditioner is off by a triangular part only (a second GMRES iteration in an otherwise linear
  model).
- Newton is semismooth there (t_low may jump between equal minima). The first step solves the magnets on the recoil
  lines of m_start, extended below their knees (at A = 0 the law itself would read them as reversed); a drive that
  stays above the knee is then done. Every iterate starts again from m_start and nothing is committed before
  convergence, so a poor iterate leaves no trace; the line search and the iteration limit raise as for the saturating
  laws.
- Meaning: no point has lost more than its own steady cycle demands. For one uniform magnet without eddy currents the
  lowest point is the static load line's, m is unique and the least demagnetised state consistent with the cycle. A
  switch-on whose transient overshoots the steady cycle loses more (step it in time).

Circuits with diodes, switches or transistors (periodic_circuit.PeriodicCircuit; its header has the reasons and the
discretisation): the unknowns of the circuit block are the p port emfs E_k = V_p,k - Z_inf,k I_k (Z_inf,k = R_inf + j k
omega0 L_inf, from the ports' field impedance at the highest kept order, taken anew when a set-up of the factors moves
it by more than CLOSURE_CHANGE); the circuit, solved over the period with its coils as the branches v = R_inf i + L_inf
di/dt + e(t), gives the port currents I = Phi(E) and their dense real Jacobian Phi', and the circuit rows are
V_k(A, I) - Z_inf,k I_k - E_k = 0 [V].
- Preconditioner: with Z_k the port impedances of the per-order factors and y0 = F^-1 r_f, the condensed system
  (1 - (Z - Z_inf) Phi') dE = j omega_k m depth C^T y0 - r_c, a dense real one of p (2 H + 1) unknowns; exact for a
  linear field (beside a turning band the condensed Z_k leave its order coupling to GMRES). In a linear field Newton
  thus only iterates the circuit's own nonlinearity in the smooth part E of the port voltages.
- An iterate the circuit has no solution for halves the line-search step. Voltage-controlled switches keep their flip
  times within a Newton solve; the solve repeats, from its solution, until they stay (SWITCH_ROUNDS).
- 'odd' orders are refused (a device breaks the half-wave symmetry), 'auto' keeps every order.
- Truncation: the field sees the port currents up to the highest kept order; a runtime warning names highest_order when
  their rest or the power balance (sources - resistors - devices - coils) exceeds TRUNCATION_WARNING.

Jiles-Atherton hysteresis (periodic_hysteresis.PeriodicLoops; its header has the law, the closure and the derivative):
H(t) of a hysteretic element at the samples is the closed loop of the element-mean B over the whole period, a function
of the iterate's waveform alone (the loop that repeating it for ever ends on, whatever the start), so nothing is
committed between iterates and the solver's own Jiles-Atherton state stays at rest.
- Tangent: exact, dH(t) = D(t) dB(t) - C(t) ds(t) with the change ds of the irreversible magnetisation carried round the
  period sample by sample (LoopCycle.field_change), so Newton converges as for the saturating laws. The preconditioner
  takes the period mean of dH / dB at an unchanged past (the slope of the branch). The first step, from A = 0, is that
  of the anhysteretic curve.
- H(B) has kinks (turning points, the onset of pinning). A Newton step the line search cannot use is followed by one try
  along the preconditioned residual (a damped fixed-point step with the mean tangent); without a decrease there
  either the solve raises.
- Loss per element: the period mean of H . dB/dt from the harmonics (= what the discrete equations take from the field,
  so energy_balance_error stays at the Newton residual), hysteresis_energy its sum over a period, w_hyst its density
  [J/m^3 per period]. The polygon area of the loops through the samples must agree within LOOP_AREA_WARNING, else a
  warning asks for more time_points.
- Refused: hysteresis_model 'vector' (its state under a rotating B has no such scalar form) and an initial
  magnetisation (ja_initial_m_*: the steady cycle has forgotten it; a magnet needs magnet_coercivity or a remanence).

Refused: superconductors, a dynamic moving band, a circuit without a periodic drive (a self-oscillating one has no known
period), expression waveforms; a ramped start is ignored (a transient).
Thin layers beside periodic ties stay refused by the solver's layout (_bind_surfaces), saturating laws in laminated
cores / litz windings by its _bind_dispersive (as in the time-dependent study)."""
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.circuit_mna import SWITCH_ROUNDS, HarmonicResult
from ...core.constants import DTYPE, MU0
from ...core.iteration_log import IterationStream, active_log
from ...core.model_check import model_check_of
from ...fem.indicators import lagrange_at
from ...fem.interface_layers import edge_trace_mass
from ...fem.assembly import pattern_sum
from ...fem.magnetostatics import curl_tangent_blocks
from ...solvers.cudss_factor import release_factor
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .harmonic_balance import (AFT, MIN_TIME_POINTS, RealPacking, at_time, base_frequency, gmres, kept_orders,
                               mean_product, period_minimum, source_fundamental, source_spectrum, spectrum_orders,
                               time_points, waveform_spectrum, whole_multiple)
from .homogenization import litz_strand_resistivity
from .periodic_band import WOODBURY_LIMIT, PeriodicBand, band_requirement, band_tone
from .periodic_circuit import CircuitPeriod, PeriodicCircuit, PeriodicCircuitError, real_blocks
from .periodic_hysteresis import HYSTERESIS_TIME_POINTS, LoopCycle, LoopSample, PeriodicLoops
from .solver_transient_fem import (FIELD_ROUNDING, MIN_STEP, MIN_TANGENT_FRACTION, RESIDUAL_DECREASE,
                                   TRANSIENT_FIELD_NAMES)
from .thin_layers import (SurfaceBlocks, ThinGap, ThinLayer, backed_admittance, blocks_matrix, layer_admittances,
                          surface_admittance)
from .transient_homogenization import exact_reluctivity

PERIODIC_OPTIONS = ('period', 'highest_order', 'harmonics', 'time_points', 'n_samples', 'newton_tolerance',
                    'newton_max_iterations')   # the study params handed to solve_periodic_steady_state
REFRESH_ITERATIONS = 10     # GMRES iterations of a Newton step above which the next step refactorises the blocks
GMRES_MAX_ITERATIONS = 400  # per Newton step (the step is still taken when it lowers the residual)
FORCING_MAX = 0.1           # GMRES relative tolerance of a Newton step: min(FORCING_MAX, sqrt(relative residual)), not
FORCING_FLOOR = 0.1         # below FORCING_FLOOR x newton_tolerance / relative residual (no over-solving)
CLOSURE_CHANGE = 0.05       # relative move of the ports' impedance at the highest order that sets Z_inf anew (it only
                            # shapes the orders the field does not carry: no need to follow it at every set-up)
TRUNCATION_WARNING = 0.01   # rms share of a port current above the highest order / power balance error that warns
LOOP_AREA_WARNING = 0.05    # hysteresis loss of the harmonics against the loops' polygon area through the samples
MAX_CORE_CYCLES = 1000      # periods fed to a core-loss window longer than the period
MAGNITUDE_SAMPLES = 1024    # least samples per period of a probed |B| / |J| (kinks where the vector passes 0)
_BAND_FIELDS = ('B_x', 'B_y', 'H_x', 'H_y', 'B_abs')   # PeriodicBand.fields columns (B_abs: of the first two)


def circuit_port_items(circuit, candidates, kind, label) -> list:
    """The circuit-driven devices of `candidates` (coils, in 3D solid conductors too; `kind`: their name in the texts)
    in the order of the circuit's field ports (CircuitSystem.port_names); ValueError unless the X elements and they
    name each other one to one."""
    names = list(circuit.system.port_names)
    items = {item.name: item for item in candidates if item.drive == 'circuit'}
    if len(set(names)) != len(names):
        raise ValueError(f"{label}: external circuit '{circuit.label}' names one {kind} by two X elements")
    missing, extra = sorted(set(names) - set(items)), sorted(set(items) - set(names))
    if missing or extra:
        raise ValueError(f"{label}: the X elements of external circuit '{circuit.label}' name "
                         f"{', '.join(missing) or '-'} but no circuit-driven {kind} has that name; "
                         f"circuit-driven {kind}(s) {', '.join(extra) or '-'} are named by no X element")
    return [items[name] for name in names]


def magnitude_harmonics(components) -> tuple:
    """(orders, their harmonics) of |v(t)| from the samples (n_time, components) of v over one period: all orders below
    n_time / 2, since a magnitude has a mean and even orders even where v keeps odd ones only."""
    n_time = components.shape[0]
    orders = np.arange(n_time // 2)
    return orders, AFT(orders, n_time).harmonics(np.sqrt(np.sum(components ** 2, axis=1)))


@dataclass(frozen=True)
class PeriodicOutcome:
    """What the study shows of one solve: labels (one text per stored sample over the period, sample k at k T / n)
    and the log summary."""
    labels: tuple
    summary: str


@dataclass(frozen=True, eq=False)
class _MagnetCycle:
    """The nonlinear magnets on the recoil lines of one iterate's cycle, per law row (r,): their caps, share =
    d(J_a m) / d(lowest B_par), the phasors exp(j k omega0 t_low) (n_orders, r) of the lowest point and the harmonics
    (n_orders, r) of the along-axis tangent 1 / (mu0 + dL/dH)."""
    caps: np.ndarray
    share: np.ndarray
    phasors: np.ndarray
    reluctivity: np.ndarray


@dataclass(eq=False)
class _State:
    """Harmonic state at the unknowns u (n_orders, field + border + circuit): full nodal harmonics A (held values
    included), the internal-force harmonics F, the residual (n_orders, size), the norms of its field + border rows and
    of its circuit rows with the sizes of their terms (scale, circuit_scale), the saturating and nonlinear-magnet
    points' tangents per sample (n_time, c, q, 3: xx, xy, yy; None without such elements), the stored energy per depth
    per sample (n_time,) and the magnets' cycle (None without nonlinear magnets). Beside a circuit with devices its
    period (None before the ports are closed) and the ports' linkage part j omega_k m depth load . A_k of V (n_orders,
    p)."""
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
    magnet: _MagnetCycle = None
    period: CircuitPeriod = None
    linkage: np.ndarray = None
    loops: LoopCycle = None      # the hysteretic elements' closed loops (None without any) ...
    loop_scale: float = 0.0      # ... and the size of int (B / mu0) . curl phi there (H = B / mu0 - M: its round-off)

    @property
    def relative(self) -> float:
        """hypot of the field + border and the circuit residual, each relative to the size of its terms."""
        return math.hypot(self.norm / max(self.scale, 1e-300), self.circuit_norm / max(self.circuit_scale, 1e-300))

    def at_floor(self, start_norm=0.0) -> bool:
        """The residuals are the round-off of their terms; start_norm: the residual norm the solve started from, which
        the solution cancels (a uniform field between held faces: every term of it is 0 by itself)."""
        return (self.norm <= FIELD_ROUNDING * (self.scale + self.loop_scale + start_norm)
                and self.circuit_norm <= FIELD_ROUNDING * self.circuit_scale)

    def weight(self) -> float:
        """Factor on the circuit rows that puts them on the field rows' scale (GMRES and the line search), 1 when
        either side has no size yet."""
        return self.scale / self.circuit_scale if self.scale > 0.0 and self.circuit_scale > 0.0 else 1.0

    def merit(self, weight) -> float:
        return math.hypot(self.norm, weight * self.circuit_norm)


def _feed_core_loss(core, sample, n_time, period, weights, label) -> None:
    """Reset the windows of `core` (core_loss.TimeDomainCoreLoss) and feed them the closed waveform sample(n) (items,
    components) [T], n = 0 .. n_time - 1 the points of one period, over whole periods until every region's window closed
    once; weights as TimeDomainCoreLoss.accept. ValueError for a window beyond MAX_CORE_CYCLES periods."""
    cycles = int(math.ceil(float(core.periods.max()) / period * (1.0 - 5e-10)))   # (a window closes 1e-9 early)
    if cycles > MAX_CORE_CYCLES:
        raise ValueError(f'{label}: a core_loss period of {float(core.periods.max()):g} s spans more than '
                         f'{MAX_CORE_CYCLES} periods of the steady state ({period:g} s)')
    dt = period / n_time
    previous = sample(0)
    core.reset(previous)
    for _ in range(cycles):
        for n in range(1, n_time + 1):
            current = sample(n % n_time)
            core.accept(current, previous, dt, weights)
            previous = current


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
        self._ensure_built()
        self._refuse()
        self.counters = {'newton_iterations': 0, 'gmres_iterations': 0, 'line_search_steps': 0,
                         'preconditioner_refreshes': 0, 'aft_evaluations': 0}
        self._bind_drives(float(period), highest_order, harmonics, int(time_points))
        self._bind_operators()
        self._factors = {}
        self._schur = {}             # per order: _circuit_schur, or with circuit devices _port_responses
        self._device_step = None     # (Phi', inverse of the condensed emf system) of the present Newton step
        self.relative_residual = math.nan
        self.selected = None
        self.results = None

    # --- binding -----------------------------------------------------------------------------------------------
    def _ensure_built(self) -> None:
        """The solver's per-build operators, before anything is bound to them."""
        if self.solver._linear_dirty:
            self.solver._build_linear()

    def _refuse(self) -> None:
        solver = self.solver
        label = solver._label()
        if solver._ja is not None and solver.hysteresis_model != 'component':
            raise ValueError(f"{label}: hysteresis_model '{solver.hysteresis_model}' in a periodic steady-state study: "
                             "the closed loops are those of the 'component' model (x and y separately); choose it, or "
                             'run the time-dependent study with a harmonic_analysis (stop_at_steady_state)')
        if solver._ja_initial is not None:
            raise ValueError(f'{label}: an initial Jiles-Atherton magnetisation (ja_initial_m_*) in a periodic '
                             'steady-state study: the steady cycle has forgotten the start state; remove it (a magnet: '
                             'a remanence or magnet_coercivity), or run the time-dependent study')
        if solver.superconductors:
            raise ValueError(f'{label}: a superconductor (E-J power law) in a periodic steady-state study: harmonic '
                             'balance treats only the B-H law as nonlinear; run the time-dependent study')
        if solver.band is not None and solver.band.linear:
            raise ValueError(f"{label}: linear moving band '{solver.band.name}' in a periodic steady-state study is "
                             'not supported (its results are those of a turning rotor); run the time-dependent study')
        if solver.band is not None and solver.band.dynamic:
            raise ValueError(f"{label}: moving band '{solver.band.name}' with motion 'dynamic' in a periodic "
                             'steady-state study: its speed follows the torque (no periodic drive); prescribe the '
                             'steady speed (motion prescribed) or run the time-dependent study')
        circuit = solver.circuit
        if circuit is None:
            undriven = [coil.name for coil in solver.coils if coil.drive != 'current']
            if undriven:
                raise ValueError(f"{label}: coil(s) {', '.join(undriven)} are driven by an external circuit, but the "
                                 'model has none')
        if not solver.elements.size:
            raise ValueError(f'{label}: no FEM element')

    def _bind_drives(self, period, highest_order, harmonics, requested_points) -> None:
        """Spectra of every drive (current waveforms, applied faces, the external field, the circuit's sources), the
        base frequency, the kept orders and the AFT, the load / held / border harmonics, the circuit ports, the layout
        of the unknowns (field: the solve's unknowns, border, circuit) and the dc check."""
        solver = self.solver
        label = solver._label()
        circuit = solver.circuit
        with_devices = circuit is not None and bool(circuit.netlist.nonlinear_elements)
        sources = () if circuit is None else tuple(circuit.system.sources)
        source_labels = [f"external circuit '{circuit.label}' source {element.name}" for element in sources]
        if with_devices and harmonics == 'odd':
            names = ', '.join(element.name for element in circuit.netlist.nonlinear_elements)
            raise ValueError(f"{label}: harmonics 'odd' beside the elements {names} of external circuit "
                             f"'{circuit.label}': diodes, switches and transistors break the half-wave symmetry "
                             "(dc and even orders of the current): use 'all' or 'auto'")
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
            fundamentals = [source_fundamental(element.source, what) for element, what in zip(sources, source_labels)]
            if with_devices:   # its sources and gate waveforms enter in time (PeriodicCircuit): no spectra
                fundamentals += [source_fundamental(element.source, f"external circuit '{circuit.label}' switch "
                                                                    f'{element.name}')
                                 for element in circuit.system.switches if element.source is not None]
                sources = ()
            frequencies += fundamentals
            tone = 0.0 if solver.band is None else band_tone(solver.band)
            try:   # a turning band adds its lowest order x f_m (periodic_band module header)
                self.base = base_frequency(frequencies + ([tone] if tone else []), period)
            except ValueError as error:
                if not tone:
                    raise
                raise ValueError(f'{error}; {band_requirement(solver.band)}') from None
            source_spectra = [source_spectrum(element.source, self.base, int(highest_order), what)
                              for element, what in zip(sources, source_labels)]
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.period = 1.0 / self.base
        self.omega = 2.0 * math.pi * self.base
        spectra = [(kind, item, spectrum_orders(spectrum, self.base)) for kind, item, spectrum in drives]
        drive_orders = {order for *_, orders in spectra for order in orders if order > 0}
        drive_orders |= {order for spectrum in source_spectra for order in spectrum if order > 0}
        if with_devices:
            drive_orders |= {whole_multiple(frequency, self.base) for frequency in fundamentals if frequency > 0.0}
        dc_needed = (with_devices or any(0 in orders for *_, orders in spectra)
                     or any(0 in spectrum for spectrum in source_spectra)
                     or solver._linear_remanence is not None or solver._hysteretic_remanence is not None
                     or solver._magnet is not None)
        self.band = None if solver.band is None else PeriodicBand(solver, self.base, label)
        band_even = self.band is not None and self.band.odd_shift
        if band_even and harmonics == 'odd':
            raise ValueError(f"{label}: harmonics 'odd' beside moving band '{solver.band.name}', whose rotation "
                             f'shifts the time orders by odd amounts (m = {self.band.ratio}): the stator\'s odd orders '
                             "are the rotor's even ones (a synchronous rotor's field is dc in its own frame): use "
                             "'all' or 'auto'")
        try:
            self.orders = kept_orders(harmonics, highest_order, drive_orders, dc_needed or band_even)
            self.aft = AFT(self.orders, time_points(self.orders, requested_points, MIN_TIME_POINTS if solver._ja is None
                                                    else HYSTERESIS_TIME_POINTS))
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        if self.band is not None:
            self.band.bind(self.orders, self.aft.n_time)
        self.slopes = 1j * self.omega * self.orders.astype(np.float64)   # d/dt of each order
        index = {int(order): position for position, order in enumerate(self.orders)}
        n_orders, n_dofs = self.orders.size, solver.dofs.n_dofs
        # current coils, applied faces, the external field at infinity
        self.field_load = np.zeros((n_orders, n_dofs), dtype=np.complex128)
        self.conductor_load = np.zeros((n_orders, n_dofs), dtype=np.complex128)   # voltage-driven conductors
        self.held = np.zeros((n_orders, n_dofs), dtype=np.complex128)
        self.applied = np.zeros(n_orders, dtype=np.complex128)   # f_k of the external field's waveform
        self.coil_currents = {id(coil): np.zeros(n_orders, dtype=np.complex128) for coil in solver.coils}
        self.conductor_drives = {}   # id -> (n_orders,) v of a voltage-driven conductor, net current I (drawn) else
        self.conductors = [*solver.conductors, *solver._passive]   # + the isolated passive pieces (_bind_pieces)
        for conductor in self.conductors:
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
                    self.applied[k] += value
                    self.held[k, item.dofs] += value * item.profile
                    if solver._applied_load is not None:   # applied at infinity (module header)
                        self.field_load[k] += value * solver._applied_load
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
        self._bind_ports(circuit, label, with_devices)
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
        if self.band is not None:
            self.band.bind_unknowns(*solver._band_unknowns())
        if self.orders[0] == 0:
            self._check_dc(label)

    def _bind_ports(self, circuit, label, with_devices) -> None:
        """The circuit's field ports (X elements in CircuitSystem.port_names order) on the circuit-driven coils: their
        branch rows in x, loads per ampere (p, n_dofs), series m R and voltage factor m depth (V_p = series I_p +
        factor d(load_p . A)/dt). A circuit with devices: its PeriodicCircuit, the circuit block one emf per port."""
        solver = self.solver
        self.coil_impedance = self._coil_impedances()
        self.circuit = circuit
        self.devices = None
        self.port_coils = []
        self.port_rows = np.zeros(0, dtype=np.intp)
        self.n_circuit = 0
        if circuit is not None:
            system = circuit.system
            self.port_coils = circuit_port_items(circuit, solver.coils, 'coil', label)
            self.port_rows = np.asarray(system.port_rows, dtype=np.intp)
            self.n_circuit = int(system.size)
            if with_devices:
                n_ports = len(self.port_coils)
                self.devices = PeriodicCircuit(circuit, self.base, self.orders, self.aft.n_time, label)
                self.port_rows = np.arange(n_ports)
                self.n_circuit = n_ports
                self.closure = None      # (n_orders, p, p) Z_inf,k once closed
                self.port_impedances = np.zeros((self.orders.size, n_ports, n_ports), dtype=np.complex128)
        self.port_loads = (np.stack([coil.load for coil in self.port_coils]) if self.port_coils
                           else np.zeros((0, solver.dofs.n_dofs)))
        self.port_series = (np.stack([coil.mirror_factor * self.coil_impedance[id(coil)] for coil in self.port_coils],
                                     axis=1) if self.port_coils
                            else np.zeros((self.orders.size, 0), dtype=np.complex128))   # (n_orders, n_ports)
        self.port_voltage = np.array([coil.mirror_factor * solver.depth for coil in self.port_coils], dtype=np.float64)

    def _coil_impedances(self) -> dict:
        """{id(coil): (n_orders,) complex series resistance of the drawn winding}: R_dc, a litz winding's times its
        exact skin factor z(j omega_k) = sigma litz_strand_resistivity (the strands' internal impedance and local
        field; 1 at dc), which the transient's SkinLadder approximates."""
        out = {}
        for coil in self.solver.coils:
            impedance = np.full(self.orders.size, coil.resistance, dtype=np.complex128)
            if coil.winding_model == 'litz':
                sigma = coil.strand_conductivity
                for position, order in enumerate(self.orders):
                    if order:
                        impedance[position] *= sigma * litz_strand_resistivity(
                            self.omega * float(order), sigma, coil.strand_radius, coil.litz_fill)
            out[id(coil)] = impedance
        return out

    def _check_dc(self, label) -> None:
        """A kept dc order needs the constant of A fixed: a held window dof (insulation, the axis, an external field,
        a pinned tie class, the outer surface of an infinite-element layer), the solver's pin, a BEM exterior (A = 0 at
        its return distance, its insulation plane or, axisymmetric, infinity), antiperiodic ties or an outer thin layer
        backed by insulation (A = 0 behind it; the dc of every other surface term leaves the constant free);
        ValueError otherwise."""
        solver = self.solver
        held = solver._held
        anchored = (solver._holds_level(held) or self.free.size < int((~held).sum())
                    or bool(solver.bem_faces)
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
        """K of the linear elements, the eddy mass, the curl map G of the saturating and nonlinear-magnet points (in
        this order; rows: point x component, columns: their elements' dofs), the per-order surface blocks and matrices
        S_k (dc real), the circuit's G + j omega_k C and source rows S s_k, the magnets' operators."""
        import scipy.sparse   # lazy (the module imports without scipy)
        solver = self.solver
        n_dofs = solver.dofs.n_dofs
        self.stiffness = solver._blocks_matrix(solver._linear_blocks)   # an infinite-element layer's blocks too
        if self.band is not None:   # its angle-mean (standstill: whole) block in every order
            self.stiffness = (self.stiffness + self.band.fixed).tocsr()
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
        if self.circuit is not None and self.devices is None:
            system = self.circuit.system
            operators = [system.harmonic_operator(float(order) * self.omega) for order in self.orders]
            self.circuit_ops = np.stack([operator for operator, _ in operators])        # (n_orders, n_c, n_c)
            self.source_rows = self.source_values @ operators[0][1].T                    # (n_orders, n_c): S s_k
        else:
            self.circuit_ops = np.zeros((self.orders.size, 0, 0), dtype=np.complex128)
            self.source_rows = np.zeros((self.orders.size, 0), dtype=np.complex128)
        self._bind_dispersive()
        self._bind_magnets()
        self._bind_hysteresis()
        positions = np.concatenate((solver._curve_positions, solver._magnet_positions))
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

    def _bind_magnets(self) -> None:
        """The nonlinear magnets (solver._magnet, one law row per rule point): the map from nodal A to B along the easy
        axis at their points and its transpose (forces along the axis), the axis products (xx, xy, yy), the weights;
        dc_only: only the dc block changes between Newton steps (no saturating curve, no magnet_saturation: the recoil
        slope is constant and the caps act on the dc force alone)."""
        import scipy.sparse
        solver = self.solver
        law = solver._magnet
        self.magnets = law is not None
        self.magnet_loss = None
        self.dc_only = (self.magnets and not solver._curve_positions.size and not law._saturating.any()
                        and solver._ja is None)
        if not self.magnets:
            return
        positions, rows = solver._magnet_positions, solver._magnet_rows
        axis = law.axis[rows]                                                                  # (m, q, 2)
        along = np.einsum('mqc,mqcn->mqn', axis, solver._operator[positions])
        columns = np.broadcast_to(solver._local_dofs[positions][:, None, :], along.shape)
        self.magnet_rows = rows.ravel()
        self.magnet_flux = scipy.sparse.csr_matrix(
            (along.ravel(), (np.repeat(np.arange(rows.size), along.shape[2]), columns.ravel())),
            shape=(rows.size, solver.dofs.n_dofs))
        self.magnet_force = self.magnet_flux.T.tocsr()
        self.magnet_axes = np.stack([axis[..., 0] ** 2, axis[..., 0] * axis[..., 1], axis[..., 1] ** 2], axis=-1)
        self.magnet_weights = solver._weights[positions].ravel()
        self.magnet_curl_norm = solver._curl_mass_norm(positions)   # (x B / mu0: the round-off of their force)

    def _bind_hysteresis(self) -> None:
        """The Jiles-Atherton elements (solver._hysteretic: H constant per element, a function of the mean B): their
        closed loops (None without any), the map from nodal A to the mean B (rows element x component) with its
        transpose (forces) and the rows' measures."""
        import scipy.sparse
        solver = self.solver
        self.hysteresis = None
        if solver._ja is None:
            return
        positions = solver._hysteretic
        operator = solver._mean_operator[positions]                                            # (h, 2, 3)
        rows = np.broadcast_to(np.arange(2 * positions.size).reshape(-1, 2, 1), operator.shape)
        columns = np.broadcast_to(solver._local_dofs[positions][:, None, :], operator.shape)
        self.loop_flux = scipy.sparse.csr_matrix((operator.ravel(), (rows.ravel(), columns.ravel())),
                                                 shape=(2 * positions.size, solver.dofs.n_dofs))
        self.loop_force = self.loop_flux.T.tocsr()
        self.loop_measure = np.repeat(solver._measure[positions], 2)
        self.hysteresis = PeriodicLoops(solver._ja, f'{solver._label()} Jiles-Atherton')
        self.counters['hysteresis_marches'] = self.counters['fixed_point_steps'] = 0

    def _bind_dispersive(self) -> None:
        """The laminated cores and litz windings (solver._dispersive) per kept order: their exact complex reluctivities
        (n_orders, e, 2) per region (transient_homogenization.exact_reluctivity at omega_k; the dc the series' dc
        value, the law the AFT force evaluates), element blocks D_k (e, 3, 3) = sum_c nu_c int Q_c^T Q_c dV per region,
        the matrices D_k (Jacobian, factors; dc real) and D_k - D_0 (the residual's correction of the AFT force; None at
        dc), the regions' FEM element positions and a lookup position -> row among them (-1 elsewhere)."""
        solver = self.solver
        regions = list(solver._dispersive)
        self.dispersive = regions
        self.dispersive_nu, self.dispersive_blocks, self.dispersive_ops, self.dispersive_shifts = [], [], [], []
        self.dispersive_positions = (np.concatenate([region.positions for region in regions]) if regions
                                     else np.zeros(0, dtype=np.int64))
        self.dispersive_rows = np.full(solver.elements.size, -1, dtype=np.int64)
        self.dispersive_rows[self.dispersive_positions] = np.arange(self.dispersive_positions.size)
        self.dispersive_density = None
        self._dispersive_field = None
        if not regions:
            return
        n_dofs = solver.dofs.n_dofs
        local = [solver._local_dofs[region.positions] for region in regions]
        nus = [np.stack([exact_reluctivity(region, self.omega * float(order)) for order in self.orders])
               for region in regions]
        self.dispersive_nu = nus
        dc_blocks = [np.einsum('ec,ecij->eij', region.dc, region.gram) for region in regions]
        for position, order in enumerate(self.orders):
            blocks = [np.einsum('ec,ecij->eij', nu[position], region.gram) for nu, region in zip(nus, regions)]
            self.dispersive_blocks.append(blocks)
            operator = blocks_matrix([SurfaceBlocks(rows, block, None) for rows, block in zip(local, blocks)],
                                     n_dofs).tocsr()
            if order == 0:
                self.dispersive_ops.append(operator.real.tocsr())
                self.dispersive_shifts.append(None)
                continue
            self.dispersive_ops.append(operator)
            self.dispersive_shifts.append(blocks_matrix(
                [SurfaceBlocks(rows, block - dc, None) for rows, block, dc in zip(local, blocks, dc_blocks)],
                n_dofs).tocsr())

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
        """(n_orders, n_ports) branch currents of the field ports of a linear circuit."""
        return unknowns[:, self.n_fb + self.port_rows]

    def _state_currents(self, state) -> np.ndarray:
        """(n_orders, n_ports) port currents of a state (with circuit devices: of its period, 0 before the closure)."""
        if self.devices is None:
            return self._port_currents(state.unknowns)
        if state.period is None:
            return np.zeros((self.orders.size, self.n_circuit), dtype=np.complex128)
        return state.period.currents

    def _linkage(self, A) -> np.ndarray:
        """(n_orders, n_ports) j omega_k m depth load_p . A_k: the ports' voltage less their series drop."""
        return self.port_voltage * self.slopes[:, None] * (A @ self.port_loads.T)

    def _emf_rows(self, currents, linkage, emf) -> tuple:
        """(V_k - Z_inf,k I_k - E_k (n_orders, n_ports), size of these terms) of a circuit with devices; a Jacobian
        passes the changes."""
        voltages = self.port_series * currents + linkage
        closed = np.einsum('kpq,kq->kp', self.closure, currents)
        return voltages - closed - emf, sum(float(np.linalg.norm(term)) for term in (voltages, closed, emf))

    def _circuit_rows(self, unknowns, A, sources=True) -> tuple:
        """(circuit rows (n_orders, n_c): (G + j omega_k C) x_k (+ S s_k) - E V_k, port voltages V (n_orders,
        n_ports)) at nodal harmonics A (held part included; a Jacobian passes the change, sources False)."""
        x = unknowns[:, self.n_fb:]
        rows = np.einsum('kij,kj->ki', self.circuit_ops, x)
        if sources:
            rows += self.source_rows
        voltages = self.port_series * x[:, self.port_rows] + self._linkage(A)
        rows[:, self.port_rows] -= voltages
        return rows, voltages

    def _surface_force(self, A) -> np.ndarray | None:
        """(n_orders, n_dofs) S_k A_k of the surface terms, None without any."""
        if not self.surface_parts:
            return None
        return np.stack([operator @ A[position] for position, operator in enumerate(self.surface_ops)])

    def _dispersive_force(self, A, shift) -> np.ndarray | None:
        """(n_orders, n_dofs) of the laminated cores and litz windings at nodal harmonics A: D_k A_k (shift False:
        the Jacobian's whole term) or (D_k - D_0) A_k (shift True: the residual's correction of the AFT dc law); None
        without any."""
        if not self.dispersive:
            return None
        operators = self.dispersive_shifts if shift else self.dispersive_ops
        out = np.zeros(A.shape, dtype=np.complex128)
        for position, operator in enumerate(operators):
            if operator is not None:
                out[position] = operator @ A[position]
        return out

    def _loop_waveform(self, values) -> np.ndarray:
        """B the hysteretic law takes, B - B_r of the element means (..., rows) from nodal A (..., n_dofs)."""
        flux = (self.loop_flux @ values.T).T
        remanence = self.solver._hysteretic_remanence
        return flux if remanence is None else flux - remanence.ravel()

    def _constitutive(self, values, loop=None, magnet_caps=None, lift=None):
        """The solver's _constitutive at nodal A; beside hysteresis the Jiles-Atherton elements take the closed loop's
        LoopSample `loop` instead of a trial from the solver's own (resting) state. lift: the applied potential f(t) g
        an open boundary subtracts (force and layer_energy; None: the solver's committed one)."""
        solver = self.solver
        if self.hysteresis is None:
            return solver._constitutive(values, lift, magnet_caps=magnet_caps)
        if not isinstance(loop, LoopSample):
            raise RuntimeError(f'{solver._label()}: a hysteretic evaluation without its closed loop')
        model = solver._ja
        solver._ja = loop
        try:
            return solver._constitutive(values, lift, magnet_caps=magnet_caps)
        finally:
            solver._ja = model

    def _evaluate(self, unknowns, start=False) -> _State:
        """Samples of A over one period, the transient solver's _constitutive at each (forces, the saturating and
        magnet points' tangents, energies; the magnets on the recoil lines and the hysteretic elements on the closed
        loops of this waveform), the force harmonics and the residual. start: the nonlinear magnets on the
        lines of the committed caps instead, without a knee (the first Newton step; its energies are not meaningful).
        With circuit devices the circuit's period first (PeriodicCircuitError without one; no currents before
        _close_ports)."""
        solver = self.solver
        period = None
        if self.devices is not None and self.closure is not None:
            period = self.devices.solve(unknowns[:, self.n_fb:])
        A = self._full(unknowns)
        samples = self.aft.samples(A)
        n_time = self.aft.n_time
        forces = np.empty_like(samples)
        energies = np.empty(n_time)
        tangents = None
        if self.curve:
            count, points = self.curve_weights.shape
            tangents = np.empty((n_time, count, points, 3))
        magnet, caps, magnet_scale = None, None, 0.0
        if self.magnets:
            law, rows = solver._magnet, self.magnet_rows
            flux = (self.magnet_flux @ A.T).T
            flux_samples = self.aft.samples(flux)
            magnet_scale = float(np.abs(flux_samples).max()) / MU0 * self.magnet_curl_norm
            lowest, phasors = period_minimum(flux, self.orders, flux_samples)
            caps, share = law.cycle_caps(rows, lowest)
            reluctivity = np.empty((n_time, lowest.size))
            if start:   # J = J_a m + L(H) at every H: the law at the cap -1 (no knee left), B less J_a (1 + m)
                share = np.zeros_like(share)
                reversed_caps, shift = -np.ones_like(law.cap), law.amplitude[rows] * (1.0 + law.cap[rows])
        curves = solver._curve_positions.size
        loops, loop_scale = None, 0.0
        if self.hysteresis is not None:
            loops = self.hysteresis.solve(self._loop_waveform(samples))
            self.counters['hysteresis_marches'] = self.hysteresis.marches
            loop_scale = float(np.abs(loops.induction).max()) * solver._hysteretic_curl_norm
        waveform = None if solver._lift_unit is None else self.aft.samples(self.applied)   # f(t_n), no start ramp
        for n in range(n_time):
            evaluation = self._constitutive(samples[n], None if loops is None else loops.sample(n), caps,
                                            None if waveform is None else waveform[n] * solver._lift_unit)
            forces[n] = evaluation.force
            energies[n] = float(evaluation.energy.sum()) + evaluation.layer_energy   # (+ an infinite-element layer)
            if self.dispersive:   # less the dc-law energy of the dispersive elements: theirs comes per order
                energies[n] -= float(evaluation.energy[self.dispersive_positions].sum())
            if curves:
                tangent = evaluation.curve_tangent
                tangents[n, :curves, :, 0] = tangent[..., 0, 0]
                tangents[n, :curves, :, 1] = 0.5 * (tangent[..., 0, 1] + tangent[..., 1, 0])
                tangents[n, :curves, :, 2] = tangent[..., 1, 1]
            if self.magnets:
                along = evaluation.magnet_along
                if start:
                    line = law.field_along(flux_samples[n] - shift, rows, cap=reversed_caps)
                    forces[n] += self.magnet_force @ (self.magnet_weights * (line - along.ravel()))
                    along = line.reshape(along.shape)
                reluctivity[n], tangents[n, curves:] = self._recoil_tangent(along)
        if self.magnets:
            magnet = _MagnetCycle(caps, share, phasors, self.aft.harmonics(reluctivity))
        self.counters['aft_evaluations'] += n_time
        F = self.aft.harmonics(forces)
        rates = self.slopes[:, None] * A
        mass_rate = (self.mass @ rates.T).T
        rows = F + mass_rate - self.load
        free = self.free
        terms = [F, mass_rate, self.load]
        if self.band is not None:   # the band annulus is no FEM element: its block and turning coupling
            band_force = self.band.force(A)
            rows += band_force
            terms.append(band_force)
        surface = self._surface_force(A)
        if surface is not None:
            rows += surface
            terms.append(surface)
        dispersive = self._dispersive_force(A, True)
        if dispersive is not None:
            rows += dispersive
            terms.append(dispersive)
        if self.port_coils and (self.devices is None or period is not None):
            port_force = (self._port_currents(unknowns) if period is None else period.currents) @ self.port_loads
            rows -= port_force
            terms.append(port_force)
        drives = self._drives(unknowns)
        currents = self._border_currents()
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - rates @ conductor.coupling - currents[:, b]
        linkage, circuit_scale = None, 0.0
        if self.devices is None:
            circuit, voltages = self._circuit_rows(unknowns, A)
        else:
            linkage, circuit = self._linkage(A), np.zeros((self.orders.size, self.n_circuit), dtype=np.complex128)
            if period is not None:
                circuit, circuit_scale = self._emf_rows(period.currents, linkage, unknowns[:, self.n_fb:])
        residual = np.concatenate((self._restrict(rows[:, free]), border, circuit), axis=1)
        scale = sum(float(np.linalg.norm(term[:, free])) for term in terms) + float(np.linalg.norm(currents))
        if self.n_circuit and self.devices is None:
            circuit_scale = (float(np.linalg.norm(self.source_rows)) + float(np.linalg.norm(voltages))
                             + float(np.linalg.norm(np.einsum('kij,kj->ki', self.circuit_ops,
                                                              unknowns[:, self.n_fb:]))))
        return _State(unknowns, A, F, residual, self._norm(residual[:, :self.n_fb]), scale,
                      self._norm(residual[:, self.n_fb:]), circuit_scale, tangents, energies, magnet, period, linkage,
                      loops, loop_scale + magnet_scale)

    def _close_ports(self, state) -> _State:
        """The state with the circuit's ports closed on the present factors' impedance at the highest order: Z_inf set
        (first time, or moved by more than CLOSURE_CHANGE), E = V - Z_inf I at the state's own port voltages and
        currents, the circuit solved for it and its currents' loads exchanged in the residual (the field part, and so
        the material evaluation, is unchanged)."""
        impedance = self.port_impedances[-1]
        closed = self.devices.closure
        if closed is not None and np.linalg.norm(impedance - closed) <= CLOSURE_CHANGE * np.linalg.norm(closed):
            return state
        before = self._state_currents(state)
        self.devices.close(impedance)
        self.closure = self.devices.closure_impedances()
        emf, _ = self._emf_rows(before, state.linkage, 0.0)
        period = self.devices.settle(emf)
        unknowns = state.unknowns.copy()
        unknowns[:, self.n_fb:] = emf
        residual = state.residual.copy()
        residual[:, :self.n_field] += (before - period.currents) @ self.port_columns
        residual[:, self.n_fb:], circuit_scale = self._emf_rows(period.currents, state.linkage, emf)
        loads = self.port_loads[:, self.free]
        scale = state.scale + float(np.linalg.norm(period.currents @ loads)) - float(np.linalg.norm(before @ loads))
        return replace(state, unknowns=unknowns, residual=residual, norm=self._norm(residual[:, :self.n_fb]),
                       scale=scale, circuit_norm=self._norm(residual[:, self.n_fb:]), circuit_scale=circuit_scale,
                       period=period)

    def _recoil_tangent(self, along) -> tuple:
        """(1 / (mu0 + dL/dH) (r,) along the axis, dH/dB (m, q, 3: xx, xy, yy)) of the magnet points on their recoil
        lines at H_par = along (m, q). Not the tangent of MagnetLaw.evaluate: at the sample that touches the knee
        round-off would decide which side's slope it takes, and the knee's part is _MagnetCycle.share."""
        law, rows = self.solver._magnet, self.solver._magnet_rows
        reluctivity = 1.0 / (MU0 + law.reversible(along, rows)[1])
        transverse = 1.0 / (MU0 * law.recoil[rows])
        tangent = (reluctivity - transverse)[..., None] * self.magnet_axes
        tangent[..., 0] += transverse
        tangent[..., 2] += transverse
        return reluctivity.ravel(), tangent

    def _jacobian(self, state, change) -> np.ndarray:
        """J change (n_orders, size) at `state`: K_lin + j k omega0 M + S_k per order, the saturating points'
        dH/dB(t) (and the nonlinear magnets') through the AFT, the magnets' cap change with their lowest B_par, the
        closed loops' dH(t) of the whole waveform change, the border rows, the port loads and the circuit rows."""
        free = self.free
        dA = np.zeros((self.orders.size, self.solver.dofs.n_dofs), dtype=np.complex128)
        dA[:, free] = self._prolong(change[:, :self.n_field])
        rows = (self.stiffness @ dA.T).T + self.slopes[:, None] * (self.mass @ dA.T).T
        surface = self._surface_force(dA)
        if surface is not None:
            rows += surface
        dispersive = self._dispersive_force(dA, False)
        if dispersive is not None:
            rows += dispersive
        if self.band is not None and self.band.turning:   # its fixed block is in self.stiffness
            rows += self.band.turning_force(dA)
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
        if self.magnets:   # dH = -share dB_par(t_low) / (mu0 + dL/dH) along the axis at every instant
            magnet = state.magnet
            change_low = ((self.magnet_flux @ dA.T).T * magnet.phasors).real.sum(axis=0)
            field = magnet.reluctivity * (magnet.share * change_low * self.magnet_weights)
            rows -= (self.magnet_force @ field.T).T
        if self.hysteresis is not None:
            field = state.loops.field_change(self.aft.samples((self.loop_flux @ dA.T).T)) * self.loop_measure
            rows += (self.loop_force @ self.aft.harmonics(field).T).T
        if self.port_coils:
            if self.devices is None:
                port_change = self._port_currents(change)
            else:
                port_change = self._device_currents(change[:, self.n_fb:])
            rows -= port_change @ self.port_loads
        drives = self._drives(change)
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - (self.slopes[:, None] * dA) @ conductor.coupling
        if self.devices is None:
            circuit, _ = self._circuit_rows(change, dA, sources=False)
        else:
            circuit, _ = self._emf_rows(port_change, self._linkage(dA), change[:, self.n_fb:])
        return np.concatenate((self._restrict(rows[:, free]), border, circuit), axis=1)

    def _device_currents(self, emf_change) -> np.ndarray:
        """dI = Phi' dE (n_orders, n_ports) of the circuit with devices at the state of _prepare_devices."""
        packing = self.devices.packing
        return packing.unpack(self._device_step[0] @ packing.pack(emf_change))

    def _prepare_devices(self, state) -> None:
        """Phi' of the state's period and the inverse of the condensed emf system 1 - (Z - Z_inf) Phi' (module header;
        the preconditioner's only: a singular one is left to GMRES)."""
        tangent = self.devices.tangent(state.period)
        system = np.eye(tangent.shape[0]) - real_blocks(self.port_impedances - self.closure) @ tangent
        try:
            inverse = np.linalg.inv(system)
        except np.linalg.LinAlgError:
            inverse = np.eye(tangent.shape[0])
        self._device_step = (tangent, inverse)

    def _reduced_block(self, operator):
        """CSR of the free dofs of a full-numbering operator, reduced by the ties (P^T K P)."""
        block = operator.tocsr()[self.free][:, self.free].tocsr()
        return block if self.reduction is None else self.reduction.reduce(block)

    def _factorize(self, state) -> None:
        """One direct factor per kept order of K(mean tangent) + S_k + j k omega0 M (field block reduced by the ties,
        bordered by the current-driven conductors; the dc block real, its border rows by substitution) and, with a
        circuit, its Schur complement on the circuit rows (_circuit_schur). A refresh refactorises each order's factor
        in place (previous=: the cuDSS plan / MUMPS-PARDISO analysis of the unchanged pattern reused, the operators
        summed by pattern_sum so the pattern never depends on the values); SuperLU factors are dropped before their
        order is factorised again (no second factor alive). Nonlinear magnets: the dc block has their caps' share in it
        (module header); with dc_only (_bind_magnets) a refresh refactorises that order alone."""
        solver = self.solver
        blocks = solver._linear_blocks.copy()

        def assembled():
            matrix = solver._blocks_matrix(blocks).tocsr()
            return matrix if self.band is None else pattern_sum([matrix, self.band.fixed])

        def add_tangent(positions, block, values):   # values (m, q, 3): xx, xy, yy
            tangent = np.empty(values.shape[:-1] + (2, 2))
            tangent[..., 0, 0], tangent[..., 0, 1], tangent[..., 1, 1] = values[..., 0], values[..., 1], values[..., 2]
            tangent[..., 1, 0] = values[..., 1]
            blocks[positions] += curl_tangent_blocks([block], [tangent])[0]

        curves = solver._curve_positions.size
        if self.curve:
            mean = state.tangents.mean(axis=0)
            if curves:
                add_tangent(solver._curve_positions, solver._curve_block, mean[:curves])
            if self.magnets:
                add_tangent(solver._magnet_positions, solver._magnet_block, mean[curves:])
        if self.hysteresis is not None:   # the mean branch slopes, floored as clamped_tangent does
            slopes = np.maximum(state.loops.mean_slope(), MIN_TANGENT_FRACTION / MU0).reshape(-1, 2)
            positions = solver._hysteretic
            operator = solver._mean_operator[positions]
            blocks[positions] += solver._measure[positions, None, None] * np.einsum('hci,hc,hcj->hij', operator,
                                                                                    slopes, operator)
        stiffness = dc_stiffness = assembled()
        if self.magnets:   # (order 0 is always kept beside magnets)
            shared = -(state.magnet.share * state.magnet.reluctivity[0].real).reshape(solver._magnet_rows.shape)
            add_tangent(solver._magnet_positions, solver._magnet_block, shared[..., None] * self.magnet_axes)
            dc_stiffness = assembled()
        host = solver.host_solver
        for position, slope in enumerate(self.slopes):
            dc = bool(self.orders[position] == 0)
            if self.dc_only and not dc and position in self._factors:
                continue
            terms = [dc_stiffness] if dc else [stiffness, slope * self.mass]
            if self.surface_ops[position] is not None:
                terms.append(self.surface_ops[position])
            if self.dispersive:   # the laminated cores' and litz windings' D_k (no element block of their own here)
                terms.append(self.dispersive_ops[position])
            matrix = self._reduced_block(terms[0] if len(terms) == 1 else pattern_sum(terms))
            if not dc and self.bordered:
                matrix = solver._with_border(matrix, slope)
            previous = self._factors.pop(position, None)
            if host.back_end not in CUDSS_BACK_ENDS and host.back_end not in HOST_DIRECT_BACK_ENDS:
                release_factor(previous)   # SuperLU (also after an 'auto' fall_back) refactorises nothing in place
                previous = None
            factor = host.factorize_host(matrix, real=dc, symmetric=True, previous=previous)
            self._factors[position] = factor
            if self.devices is not None:
                self._schur[position] = self._port_responses(position, factor)
                self.port_impedances[position] = self._schur[position][2]
            elif self.n_circuit:
                self._schur[position] = self._circuit_schur(position, factor)
        if self.band is not None:   # Woodbury on the band amplitudes (PeriodicBand.prepare)
            self.band.prepare(self._base_precondition if self.devices is None else self._field_precondition,
                              (self.orders.size, self.size))
        self.counters['preconditioner_refreshes'] += 1

    def _port_responses(self, position, factor) -> tuple:
        """(port responses X = F^-1 [C; 0] (n_fb, n_ports) or None at dc, port voltage factors m depth j omega_k
        (n_ports,), port impedances diag(m R) + diag(factors) C^T X (n_ports, n_ports)) of one order's factor F (C the
        restricted port loads)."""
        n_ports = self.port_rows.size
        responses = None
        scale = np.zeros(n_ports, dtype=np.complex128)
        impedance = np.diag(self.port_series[position]).astype(np.complex128)
        if int(self.orders[position]) != 0 and n_ports:
            padded = np.zeros((self.n_fb, n_ports), dtype=np.complex128)
            padded[:self.n_field] = self.port_columns.T
            responses = np.stack([np.asarray(factor.solve_host(padded[:, port])) for port in range(n_ports)], axis=1)
            scale = self.port_voltage * self.slopes[position]
            impedance = impedance + scale[:, None] * (self.port_columns @ responses[:self.n_field])
        return responses, scale, impedance

    def _circuit_schur(self, position, factor) -> tuple:
        """(port responses X, port voltage factors (_port_responses), inverse of T = G + j omega_k C - E Z E^T, Z
        the port impedances) of one order of a linear circuit: the circuit rows with the field (its factor F) eliminated
        through the ports. ValueError when T is singular."""
        order = int(self.orders[position])
        operator = self.circuit_ops[position].copy()
        rows = self.port_rows
        responses, scale, impedance = self._port_responses(position, factor)
        if rows.size:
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
            release_factor(factor)
        self._factors = {}
        self._schur = {}
        self._device_step = None
        if self.band is not None:
            self.band.release()

    def _precondition(self, residual) -> np.ndarray:
        """The preconditioner: _base_precondition, beside a turning band corrected by Woodbury on its amplitudes
        (PeriodicBand.precondition: exact for the band's linear coupling), or with circuit devices
        _device_precondition."""
        if self.devices is not None:
            return self._device_precondition(residual)
        if self.band is None:
            return self._base_precondition(residual)
        return self.band.precondition(self._base_precondition, residual)

    def _base_precondition(self, residual) -> np.ndarray:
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

    def _field_precondition(self, residual) -> np.ndarray:
        """The field + border rows' block-diagonal solve per order at given port currents (the circuit rows 0)."""
        out = np.zeros_like(residual)
        for position in range(self.orders.size):
            out[position, :self.n_fb] = self._field_solve(position, residual[position, :self.n_fb])
        return out

    def _field_solve(self, position, rows) -> np.ndarray:
        """One order's factor on field + border rows (n_fb,); the dc real, its border rows G w = r substituted."""
        factor = self._factors[position]
        if self.orders[position] != 0:
            return np.asarray(factor.solve_host(rows))
        border = rows[self.n_field:].real / self.border_conductance
        field = np.real(factor.solve_host(rows[:self.n_field].real + border @ self.border_columns))
        return np.concatenate((field, border))

    def _device_precondition(self, residual) -> np.ndarray:
        """The preconditioner beside a circuit with devices (module header): the field at the port currents as they are,
        the condensed emf system, the field's response to the change of the currents (stored per order; the dc, whose
        ports see no field, solved once with it; beside a band a second corrected solve)."""
        n_field, n_fb = self.n_field, self.n_fb
        band = self.band
        if band is None:
            out = np.zeros_like(residual)
            for position in range(1, self.orders.size):
                out[position, :n_fb] = self._field_solve(position, residual[position, :n_fb])
        else:
            out = band.precondition(self._field_precondition, residual)
        rhs = -residual[:, n_fb:]
        for position in range(1, self.orders.size):
            rhs[position] += self._schur[position][1] * (self.port_columns @ out[position, :n_field])
        packing = self.devices.packing
        emf = packing.unpack(self._device_step[1] @ packing.pack(rhs))
        currents = self._device_currents(emf)
        if band is None:
            for position in range(1, self.orders.size):
                out[position, :n_fb] += self._schur[position][0] @ currents[position]
            loaded = residual[0, :n_fb].copy()
            loaded[:n_field] += currents[0] @ self.port_columns
            out[0, :n_fb] = self._field_solve(0, loaded)
        else:
            loaded = residual.copy()
            loaded[:, :n_field] += currents @ self.port_columns
            out = band.precondition(self._field_precondition, loaded)
        out[:, n_fb:] = emf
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
        """_solve; a failed or cancelled one leaves no factor behind (one per order)."""
        try:
            return self._solve()
        except BaseException:
            self._release()
            raise

    def _solve(self) -> PeriodicOutcome:
        """Newton on the harmonic residual from A = the held harmonics (the first step, on the factors of the rest
        tangent, solves the linearised problem, nonlinear magnets on the lines they start from), GMRES on the AFT
        Jacobian with the block-diagonal mean-tangent preconditioner (refactorised after the first step and whenever
        GMRES needed > REFRESH_ITERATIONS), a residual-norm line search (halving down to MIN_STEP: then RuntimeError;
        beside hysteresis one more along the preconditioned residual first);
        converged when the field + border residual is <= newton_tolerance x the size of its terms (forces, eddy and
        surface terms, loads, port loads, conductor currents) and the circuit residual likewise of its terms (hypot of
        both relative residuals), or at the rounding floor. Then the nonlinear magnets' caps are committed
        (_commit_magnets). The circuit rows [V] enter GMRES and the line search x the field / circuit scale ratio of
        the step's start (State.weight). With circuit devices (module header) every set-up of the factors may close the
        ports anew, and convergence is only accepted once the voltage-controlled switches keep their flip times."""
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
        start = self.magnets   # the first step beside nonlinear magnets (_evaluate)
        state = self._evaluate(np.zeros((self.orders.size, self.size), dtype=np.complex128), start)
        start_norm = state.norm   # (at_floor)
        self._factorize(state)
        if self.devices is not None:
            state = self._close_ports(state)
        last_gmres = 0
        iteration = 0
        switch_rounds = 0
        while True:
            if start and (iteration == 1 or state.relative <= self.tolerance or state.at_floor(start_norm)):
                start = False   # from here on the magnets' own law
                state = self._evaluate(state.unknowns)
            relative = state.relative
            if log is not None:
                log.add(newton_stream, iteration, relative)
            if relative <= self.tolerance or state.at_floor(start_norm):
                if self.devices is None or not self.devices.update_switches(state.period):
                    break
                switch_rounds += 1
                if switch_rounds > SWITCH_ROUNDS:
                    raise PeriodicCircuitError(
                        f'{solver._label()}: the voltage-controlled switches of external circuit '
                        f"'{self.circuit.label}' do not settle: "
                        f'their flip times still move after {SWITCH_ROUNDS} rounds of the periodic '
                        'solve (a circuit that oscillates by itself or at a subharmonic has no steady state of this '
                        "period; else a switch on its own feedback needs hysteresis VH > 0): set the study's period "
                        'to the common period or run the time-dependent study')
                state = self._evaluate(state.unknowns, start)
                continue
            if iteration >= self.max_iterations:
                self._release()
                raise RuntimeError(f'{solver._label()}: the harmonic-balance Newton loop did not converge in '
                                   f'{self.max_iterations} iterations (relative residual {relative:.3g} > '
                                   f'{self.tolerance:g}); raise newton_max_iterations, highest_order or time_points')
            if (self.curve or self.hysteresis is not None) and (iteration == 1 or last_gmres > REFRESH_ITERATIONS):
                self._factorize(state)
                if self.devices is not None:
                    state = self._close_ports(state)
                    relative = max(state.relative, 1e-300)
            if self.devices is not None:
                self._prepare_devices(state)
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
            floor = FIELD_ROUNDING * math.hypot(state.scale + state.loop_scale + start_norm,
                                                weight * state.circuit_scale)
            trial, failure = self._line_search(state, change, weight, merit, floor, start)
            if self.hysteresis is not None and (trial is None or trial.merit(weight) > merit + floor):
                self.counters['fixed_point_steps'] += 1   # a kink of the loops (module header)
                trial, failure = self._line_search(state, self._precondition(-state.residual), weight, merit, floor,
                                                   start)
            if trial is None:
                raise failure
            if trial.merit(weight) > merit + floor:
                self._release()
                raise RuntimeError(f'{solver._label()}: the harmonic-balance line search found no decrease down to '
                                   f'step {MIN_STEP:g} (residual norm {merit:.3g} -> {trial.merit(weight):.3g}); raise '
                                   'highest_order or time_points')
            state = trial
        self._release()
        self.relative_residual = state.relative
        if self.magnets:
            self._commit_magnets(state.magnet)
        self._publish(state, iteration)
        labels = tuple(f't = {self._sample_time(number):.6g} s ({number} / {self.n_samples} of the period)'
                       for number in range(1, self.n_samples + 1))
        return PeriodicOutcome(labels, self.summary())

    def _line_search(self, state, change, weight, merit, floor, start) -> tuple:
        """_trial of the largest step (1, halved down to MIN_STEP) along `change` that lowers the merit enough, else of
        the smallest one tried."""
        step = 1.0
        trial, failure = self._trial(state.unknowns + change, start)
        while (trial is None or trial.merit(weight) > (1.0 - RESIDUAL_DECREASE * step) * merit + floor) \
                and step > MIN_STEP:
            step *= 0.5
            self.counters['line_search_steps'] += 1
            trial, failure = self._trial(state.unknowns + step * change, start)
        return trial, failure

    def _trial(self, unknowns, start) -> tuple:
        """(state, None) of a line-search point, or (None, the error) where the circuit's devices have no solution."""
        try:
            return self._evaluate(unknowns, start), None
        except PeriodicCircuitError as error:
            return None, error

    def _commit_magnets(self, cycle) -> None:
        """Accept the converged cycle's caps (every later _constitutive call of the results reads them) and keep the
        loss of remanence against the state before, relative to B_r: magnet_loss = (largest, volume mean)."""
        law = self.solver._magnet
        before = law.remanent_polarization()
        law.commit(cycle.caps)
        loss = (before - law.remanent_polarization()) / law.remanence
        self.magnet_loss = (float(loss.max()), float(np.average(loss[self.magnet_rows], weights=self.magnet_weights)))

    # --- results -----------------------------------------------------------------------------------------------
    def _sample_time(self, number) -> float:
        return number * self.period / self.n_samples

    def _publish(self, state, iterations) -> None:
        """Harmonics of every result (coils with the circuit ports' currents, conductors, element fields, probes),
        period means (eddy and surface loss, input power, stored energy), the core-loss windows, the harmonic_analysis
        tables and the external circuit's period (FieldCircuit.set_periodic: its series and circuit_probe samples at
        the AFT times; with devices _publish_devices)."""
        solver = self.solver
        orders, slopes = self.orders, self.slopes
        A = state.A
        rates = slopes[:, None] * A
        self.A, self.rates = A, rates
        port_currents = self._state_currents(state)
        for port, coil in enumerate(self.port_coils):
            self.coil_currents[id(coil)] = port_currents[:, port].copy()
        drives = self._drives(state.unknowns)
        conductor_drive, conductor_current = {}, {}
        for conductor in self.conductors:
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
        coil_values, self.coil_ohmic = {}, {}
        for coil in solver.coils:
            current = self.coil_currents[id(coil)]
            linkage = depth * (A @ coil.load)
            resistive = self.coil_impedance[id(coil)] * current
            coil_values[id(coil)] = (current, resistive + slopes * linkage, linkage)
            self.coil_ohmic[id(coil)] = mean_product(resistive, current, orders)   # drawn winding [W]
        self.coil_values = coil_values
        # period means per depth (scalars: x depth x the window mirror factor)
        mass_rate = (self.mass @ rates.T).T
        loss = mean_product(rates, mass_rate, orders)
        supplied = mean_product(self.field_load, rates, orders)
        for port, coil in enumerate(self.port_coils):   # the circuit's power into the field through the coil
            supplied += mean_product(port_currents[:, port], rates @ coil.load, orders)
        for conductor in self.conductors:
            v, current = conductor_drive[id(conductor)], conductor_current[id(conductor)]
            loss += conductor.conductance * mean_product(v, v, orders) - 2.0 * mean_product(
                v, rates @ conductor.coupling, orders)
            supplied += mean_product(v, current, orders)
        if solver._lift_unit is not None:   # applied at infinity: less <f' g . K_o (A - f g)> (module header)
            lift = self.applied[:, None] * solver._lift_unit
            open_force = (solver._layer_matrix @ solver._layer_values(A, lift).T).T
            supplied -= mean_product(slopes[:, None] * lift, open_force, orders)
        if solver.external is not None and solver.external.dofs.size:   # the held potential's reaction . dA_held / dt
            ids = solver.external.dofs
            reaction = state.F[:, ids] + mass_rate[:, ids] - self.load[:, ids]   # load: the voltage-driven ones
            for conductor in self.bordered:
                reaction -= conductor_drive[id(conductor)][:, None] * conductor.coupling[None, ids]
            if self.port_coils:
                reaction -= port_currents @ self.port_loads[:, ids]
            for extra in (self._surface_force(A), self._dispersive_force(A, True)):
                if extra is not None:
                    reaction += extra[:, ids]
            supplied += mean_product(reaction, rates[:, ids], orders)
        surface_loss, surface_energy = self._surface_values(A)
        homogenized_loss, homogenized_energy = self._dispersive_values(A)
        self.loss, self.supplied = depth * loss, depth * supplied
        self.surface_loss = depth * surface_loss
        self.homogenized_loss = depth * homogenized_loss
        self.stored = depth * (float(state.energies.mean()) + surface_energy + homogenized_energy)
        if self.band is not None:
            self.stored += self._publish_band(A)
        # element harmonics
        local = A[:, solver._local_dofs]                                            # (k, w, 3)
        self.mean_flux = np.einsum('wcn,kwn->kwc', solver._mean_operator, local)     # (k, w, 2)
        self._dispersive_field = None
        element_drive = np.zeros((orders.size, solver.elements.size), dtype=np.complex128)
        for conductor in self.conductors:
            element_drive[:, conductor.mask[solver.elements]] = conductor_drive[id(conductor)][:, None]
        self.element_drive = element_drive
        mean_rate = np.einsum('wn,kwn->kw', solver._basis, rates[:, solver._local_dofs]) / solver._measure
        density = np.zeros((orders.size, solver.window.size), dtype=np.complex128)
        for coil in solver.coils:
            density[:, coil.winding] += (coil.direction * coil.turns / coil.area) * self.coil_currents[id(coil)][:, None]
        density[:, solver.elements] += solver._sigma_eddy * (solver._mean_drive * element_drive - mean_rate)
        self.density = density
        self._publish_hysteresis(state)
        self._core_losses()
        self._fill_harmonic_analysis()
        self._fill_bh_loops()
        if self.devices is not None:
            self._publish_devices(state)
        elif self.circuit is not None:
            x = state.unknowns[:, self.n_fb:]
            empty = np.zeros(0, dtype=bool)
            self.circuit.set_periodic([HarmonicResult(float(order) * self.omega, x[position].copy(), empty, (),
                                                      self.source_values[position].copy())
                                       for position, order in enumerate(orders)], self.period, self.aft.n_time)
        self.results = {'iterations': iterations}

    def _publish_hysteresis(self, state) -> None:
        """The converged closed loops (self.loops, None without hysteresis), their loss: period-mean density per
        hysteretic element [W/m^3] (H . dB/dt of the harmonics; module header) and total [W]; the warning when the
        loops' polygon areas through the samples say otherwise (LOOP_AREA_WARNING)."""
        self.loops, self.hysteresis_density, self.hysteresis_loss = state.loops, None, 0.0
        if self.hysteresis is None:
            return
        solver = self.solver
        positions = solver._hysteretic
        field = self.aft.harmonics(state.loops.field).reshape(self.orders.size, -1, 2)
        rates = self.slopes[:, None, None] * self.mean_flux[:, positions]   # (dc: 0)
        self.hysteresis_density = 0.5 * np.einsum('khc,khc->h', field, rates.conj()).real
        self.hysteresis_loss = solver.depth * float(self.hysteresis_density @ solver._measure[positions])
        polygon = solver.depth * float(state.loops.areas() @ self.loop_measure) / self.period
        if abs(polygon - self.hysteresis_loss) > LOOP_AREA_WARNING * abs(self.hysteresis_loss):
            label = solver._label()
            model_check_of(solver.domain).warn(
                f'{label}: the hysteresis loss of the harmonics ({self.hysteresis_loss:.4g} W) and the area of the '
                f'loops through the {self.aft.n_time} time samples ({polygon:.4g} W) differ',
                'the samples do not resolve the loops; raise time_points', key=(label, 'loop area'))

    def _fill_bh_loops(self) -> None:
        """The bh_loop recorders: the steady period, H and B (element means) at the time samples, closed at T."""
        solver = self.solver
        if not solver.bh_loops:
            return
        positions = np.searchsorted(solver.elements, [loop.element for loop in solver.bh_loops])
        field = self._mean_field_samples(positions)
        if self.dispersive:   # the samples hold their dc law: their exact per-order H instead
            rows = self.dispersive_rows[positions]
            inside = rows >= 0
            if inside.any():
                field[:, inside] = self.aft.samples(self._dispersive_mean_field()[:, rows[inside]])
        flux = self.aft.samples(self.mean_flux[:, positions])
        times = [n * self.period / self.aft.n_time for n in range(self.aft.n_time + 1)]
        for index, loop in enumerate(solver.bh_loops):
            loop.clear()
            for series, values in ((loop.H, field), (loop.B, flux)):
                column = values[:, index, loop.axis]
                series.extend(float(value) for value in column)
                series.append(float(column[0]))
            loop.times.extend(times)

    def _port_power(self) -> float:
        """Period-mean power [W] the circuit's field ports take, of the unfolded devices."""
        return sum(coil.mirror_factor * mean_product(*self.coil_values[id(coil)][:2], self.orders)
                   for coil in self.port_coils)

    def _publish_devices(self, state) -> None:
        """The circuit's period at its own stage times with the period-mean powers (PeriodicCircuit.publish) and the
        truncation warnings (module header)."""
        means = self.devices.publish(self.circuit, state.period, self._port_power())
        self.circuit_means = means
        self.circuit_tail = self.devices.truncation(state.period)
        throughput = max(abs(means['source_power']), abs(means['resistor_loss']) + abs(means['device_loss'])
                         + abs(means['field_power']))
        label = f"{self.solver._label()}: external circuit '{self.circuit.label}'"
        check = model_check_of(self.solver.domain)
        if self.circuit_tail > TRUNCATION_WARNING:
            check.warn(f'{label}: {100.0 * self.circuit_tail:.2g} % (rms) of a coil current lies above the highest '
                       f'kept order {int(self.orders[-1])}', 'the field does not carry that ripple (losses, forces and '
                       'voltages miss it); raise highest_order', key=(label, 'current truncation'))
        if abs(means['power_balance_error']) > TRUNCATION_WARNING * throughput:
            check.warn(f"{label}: the period's power balance is off by {means['power_balance_error']:.3g} W of "
                       f'{throughput:.3g} W', 'the harmonics or the time samples do not resolve the switching; raise '
                       'highest_order (or time_points)', key=(label, 'power balance'))

    def _publish_band(self, A) -> float:
        """The band's period at its own samples (PeriodicBand: no aliasing of the products): the torque waveform, its
        mean and peak-to-peak ripple, its harmonics, the mechanical power (mean torque x omega_m, whole machine), the
        band series (one closed period: times, torque, angle, speed); -> the mean band energy [J] of the drawn window."""
        solver, periodic = self.solver, self.band
        band = solver.band
        samples = periodic.samples(A)
        torques = periodic.torques(samples, solver.thickness)
        self.band_samples, self._band_fields = samples, None   # fields on demand (_band_field_harmonics)
        self.band_torque = float(torques.mean())
        self.band_ripple = float(torques.max() - torques.min())
        self.band_torque_harmonics = periodic.aft.harmonics(torques)
        self.mechanical_power = self.band_torque * periodic.omega
        band.clear()
        for time, theta, torque in zip(periodic.times, periodic.thetas, torques):
            band.record(time, theta, torque)
        band.record(self.period, periodic.theta_at(self.period), torques[0])   # the period closed
        band.torque = self.band_torque
        band.mechanical_work = self.mechanical_power * self.period
        return solver.depth * float(periodic.energies(samples).mean())

    def _band_field_samples(self) -> np.ndarray:
        """(n_time, band elements, 4) B_x, B_y, H_x, H_y at the band samples, computed on demand."""
        if self._band_fields is None:
            self._band_fields = self.band.fields(self.band_samples)
        return self._band_fields

    def _band_field_harmonics(self, positions, column) -> np.ndarray:
        """(n_orders, len(positions)) harmonics of B_x, B_y, H_x, H_y (column 0..3) at band elements (positions into the
        band elements, ascending window indices), from the band samples."""
        return self.band.aft.harmonics(self._band_field_samples()[:, positions, column])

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

    def add_loose_currents(self) -> None:
        """Every harmonic's currents into the solver's loose pieces (_add_loose)."""
        for position in range(self.orders.size):
            sheets = [-np.einsum('kij,kj->k', self.surface_blocks[position][index], self.A[position, term.local])
                      for index, (term, _, _) in enumerate(self.surface_parts)]
            self.solver._add_loose(self.density[position], sheets, [
                coil.turns * self.coil_currents[id(coil)][position] for coil in self.solver.coils] + [
                self.conductor_current[id(conductor)][position] for conductor in self.solver.conductors])

    def _dispersive_values(self, A) -> tuple:
        """(loss, stored energy) period means per depth of the laminated cores and litz windings at nodal harmonics
        A, as _surface_values per element block: per order (omega_k / 2) Im(a^H D_k a) and Re(a^H D_k a) / 4, the dc
        0.5 a^T D_0 a; per region self.region_losses {name: loss per depth} and the elements' period-mean loss density
        self.dispersive_density [W/m^3] (dispersive_positions order; q_eddy of select_sample)."""
        self.region_losses = {}
        if not self.dispersive:
            return 0.0, 0.0
        solver = self.solver
        total_loss = total_energy = 0.0
        densities = []
        for index, region in enumerate(self.dispersive):
            values = A[:, solver._local_dofs[region.positions]]                    # (n_orders, e, 3)
            loss = np.zeros(region.positions.size)
            energy = 0.0
            for position, order in enumerate(self.orders):
                product = np.einsum('ei,eij,ej->e', values[position].conj(), self.dispersive_blocks[position][index],
                                    values[position])
                if order == 0:
                    energy += 0.5 * float(product.real.sum())
                else:
                    loss += 0.5 * self.omega * float(order) * product.imag
                    energy += 0.25 * float(product.real.sum())
            self.region_losses[region.name] = float(loss.sum())
            densities.append(loss / solver._measure[region.positions])
            total_loss += float(loss.sum())
            total_energy += energy
        self.dispersive_density = np.concatenate(densities)
        return total_loss, total_energy

    def _dispersive_mean_field(self) -> np.ndarray:
        """(n_orders, d, 2) harmonics of the element-mean H at dispersive_positions: nu_k (constant per element and
        component) x the element-mean B_k (cached per solve)."""
        if self._dispersive_field is None:
            self._dispersive_field = np.concatenate(
                [nu * self.mean_flux[:, region.positions] for nu, region in zip(self.dispersive_nu, self.dispersive)],
                axis=1)
        return self._dispersive_field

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

    def _mean_field_samples(self, positions) -> np.ndarray:
        """(n_time, len(positions), 2) element-mean H at FEM element positions (one more pass of _constitutive over the
        samples; laminated cores and litz windings: their dc law)."""
        samples = self.aft.samples(self.A)
        values = np.empty((self.aft.n_time, positions.size, 2))
        for n in range(self.aft.n_time):
            loop = None if self.loops is None else self.loops.sample(n)
            values[n] = self._constitutive(samples[n], loop).mean_field[positions]
        self.counters['aft_evaluations'] += self.aft.n_time
        return values

    def _mean_field_harmonics(self, positions) -> np.ndarray:
        """(n_orders, len(positions), 2) harmonics of the element-mean H at FEM element positions."""
        harmonics = self.aft.harmonics(self._mean_field_samples(positions))
        if self.dispersive:   # the AFT gives their dc law: their exact per-order H instead
            rows = self.dispersive_rows[positions]
            inside = rows >= 0
            if inside.any():
                harmonics[:, inside] = self._dispersive_mean_field()[:, rows[inside]]
        return harmonics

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
        _feed_core_loss(core, flux.__getitem__, self.aft.n_time, self.period, weights, solver._label())
        self.core_density = np.zeros(solver.window.size)
        self.core_density[solver.elements[positions]] = core.total_density

    def _element_field_harmonics(self, name) -> np.ndarray:
        """(n_orders, n_elements) harmonics of an element field of the harmonic_analysis (HARMONIC_FIELD_CHOICES)."""
        solver = self.solver
        if name == 'J_z':
            return self.density.copy()
        if name == 'A_z':
            return self.A[:, solver.dofs.element_dofs].mean(axis=-1)
        if name not in _BAND_FIELDS:
            raise ValueError(f'{solver._label()}: no harmonics of the field {name!r}')
        out = np.zeros((self.orders.size, solver.window.size), dtype=np.complex128)
        if name in ('B_x', 'B_y'):
            out[:, solver.elements] = self.mean_flux[..., 'xy'.index(name[-1])]
        else:
            field = self._mean_field_harmonics(np.arange(solver.elements.size))
            out[:, solver.elements] = field[..., 'xy'.index(name[-1])]
        if self.band is not None:   # the band annulus (its analytic field, stator frame)
            inside = np.flatnonzero(solver._band_elements)
            out[:, inside] = self._band_field_harmonics(np.arange(inside.size), _BAND_FIELDS.index(name))
        return out

    def _probe_harmonics(self, component, element, reference) -> tuple:
        """(orders, their harmonics) of a probe series: the kept orders (H_x, H_y through the samples); B_abs all orders
        of a sampled period (magnitude_harmonics)."""
        solver = self.solver
        if component == 'A_z':
            values = [lagrange_at(solver.dofs, self.A[k], np.array([element]), reference[None, None, :])[0][0, 0]
                      for k in range(self.orders.size)]
            return self.orders, np.array(values, dtype=np.complex128)
        if component == 'J_z':
            return self.orders, self.density[:, element].copy()
        if self.band is not None and solver._band_elements[element]:   # in the band annulus (stator frame)
            if component not in _BAND_FIELDS:   # air: no loss density there
                return self.orders, np.zeros(self.orders.size, dtype=np.complex128)
            position = int(np.searchsorted(np.flatnonzero(solver._band_elements), element))
            if component == 'B_abs':
                return magnitude_harmonics(self._band_field_samples()[:, position, :2])
            return self.orders, self._band_field_harmonics(np.array([position]), _BAND_FIELDS.index(component))[:, 0]
        position = int(np.searchsorted(solver.elements, element))
        if position >= solver.elements.size or solver.elements[position] != element:
            raise ValueError(f'{solver._label()}: probe element {element} is no FEM element')
        if component in ('B_x', 'B_y'):
            return self.orders, self.mean_flux[:, position, 'xy'.index(component[-1])].copy()
        if component in ('H_x', 'H_y'):
            return self.orders, self._mean_field_harmonics(np.array([position]))[:, 0, 'xy'.index(component[-1])]
        n_time = max(self.aft.n_time, MAGNITUDE_SAMPLES)   # B_abs
        return magnitude_harmonics(AFT(self.orders, n_time).samples(self.mean_flux[:, position]))

    def _signal_harmonics(self) -> dict:
        """{signal: (orders, their harmonics)} of the harmonic_analysis series (solver._signal_names order): terminal
        coil current / voltage / flux linkage, conductor current / voltage, probes."""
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
        if self.band is not None:
            values[f'{solver.band.name}_torque'] = self.band_torque_harmonics
        values = {name: (self.orders, series) for name, series in values.items()}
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

        def coefficients(orders, harmonics):
            harmonics = np.asarray(harmonics)
            out = np.zeros((recorder.n_harmonics + 1,) + harmonics.shape[1:], dtype=np.complex128)
            for position, order in enumerate(orders):
                target = int(order) * multiple
                if target <= recorder.n_harmonics:
                    out[target] = harmonics[position]
            return out

        signals = self._signal_harmonics()
        recorder.set_periodic(coefficients(self.orders, self._element_field_harmonics(recorder.field)),
                              {name: coefficients(*signals[name]) for name in recorder.signal_names},
                              recorder.period * recorder.n_periods, self.relative_residual)

    def select_sample(self, number) -> None:
        """Show the steady state at t = number x T / n_samples (1-based; n_samples = the period's end): nodal A, the
        element fields as the time step publishes them (B, H, J_z, instantaneous q_eddy, in laminated cores and litz
        windings their period-mean loss density; w_hyst the hysteresis loss per period and volume, q_core the period's
        core-loss density; H of a hysteretic element on its closed loop), coil and conductor
        values, a probe sample at that time."""
        solver = self.solver
        if self.results is None:
            raise ValueError(f'{solver._label()}: select_periodic_sample before solve_periodic_steady_state')
        if not 1 <= int(number) <= self.n_samples:
            raise ValueError(f'{solver._label()}: periodic sample {number} outside 1..{self.n_samples}')
        time = self._sample_time(int(number))
        orders, omega = self.orders, self.omega
        values = at_time(self.A, orders, omega, time)
        rate = at_time(self.rates, orders, omega, time)
        if solver._lift_unit is not None:   # exterior_current and the snapshots read A - f(t) g with it
            solver._layer_lift = float(at_time(self.applied, orders, omega, time)) * solver._lift_unit
        loop = None
        if self.loops is not None:   # from the last time sample at or before `time`
            loop = self.hysteresis.between(self.loops, int(number) * self.aft.n_time // self.n_samples,
                                           self._loop_waveform(values))
        evaluation = self._constitutive(values, loop)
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
        if self.dispersive:   # their exact per-order H at that time (the constitutive call gives the dc law)
            mean_H = mean_H.copy()
            mean_H[self.dispersive_positions] = at_time(self._dispersive_mean_field(), orders, omega, time)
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
        if self.dispersive:   # laminated cores / litz windings: their period-mean loss density (no eddy current)
            q_eddy[elements[self.dispersive_positions]] += self.dispersive_density
        fields['q_eddy'] = q_eddy
        fields['w_hyst'] = np.zeros(count)
        if self.hysteresis_density is not None:
            fields['w_hyst'][elements[solver._hysteretic]] = self.hysteresis_density * self.period
        fields['q_core'] = self.core_density if self.core_density is not None else np.zeros(count)
        if self.band is not None:   # the band annulus at that rotor angle (stator frame), as _finish_step
            theta = self.band.theta_at(time)
            solver.band.theta = theta
            inside = solver._band_elements
            flux_x, flux_y = solver.band.flux(values, theta)
            for name, value in (('B_x', flux_x), ('B_y', flux_y), ('B_abs', np.hypot(flux_x, flux_y)),
                                ('H_x', flux_x / MU0), ('H_y', flux_y / MU0)):
                fields[name][inside] = value
        solver._element_values = fields
        solver.values = values
        solver.time = time
        solver.warn_net_current(fields['J_z'])
        xp = solver.xp
        for name in TRANSIENT_FIELD_NAMES:
            solver._state[name][...] = xp.asarray(fields[name], dtype=DTYPE)
        solver._record_probes(time)
        self.selected = int(number)

    def scalars(self) -> dict:
        """Periodic-mode scalars of the type's names (x the window mirror factor): eddy_loss = the period-mean eddy
        loss [W], eddy_energy / input_energy the energies per period [J], magnetic_energy the period-mean stored
        energy [J] (surface terms, laminated cores, litz windings and the band included; not the hysteretic elements),
        hysteresis_energy the hysteresis loss per period [J], energy_balance_error = (input - eddy loss - hysteresis
        loss - surface loss - homogenized loss - mechanical power) x period (the harmonic truncation / aliasing),
        numerical_dissipation 0; per thin layer / impedance boundary <feature>_loss
        [W] (period mean) and with them surface_loss_energy [J] (per period); per laminated core <feature>_loss and per
        litz coil <coil>_proximity_loss [W] (period means, exact per harmonic) with homogenized_loss_energy [J] (their
        loss per period), per litz coil <coil>_ohmic_loss [W] (period mean of Re(R_dc z(j omega_k)) |I_k|^2 / 2: R_dc
        and the exact strand skin effect); with coils winding_loss [W] (the period mean of their resistive loss) and
        winding_energy [J] (per period); coil / conductor values of the shown sample; core-loss region totals; a
        planar BEM exterior's exterior_current [A] of the shown sample; a moving band's _torque (the period mean
        [N m], whole machine), _angle [deg] at the shown sample, _speed [rpm],
        _mechanical_work [J] per period and _mechanical_power [W] (mean torque x omega_m); the harmonic_analysis
        scalars."""
        solver = self.solver
        if self.results is None:
            return {}
        factor = solver.window_mirror_factor
        values = {'hysteresis_energy': factor * self.hysteresis_loss * self.period,
                  'eddy_energy': factor * self.loss * self.period,
                  'eddy_loss': factor * self.loss, 'input_energy': factor * self.supplied * self.period,
                  'magnetic_energy': factor * self.stored, 'numerical_dissipation': 0.0,
                  'energy_balance_error': factor * (self.supplied - self.loss - self.hysteresis_loss - self.surface_loss
                                                    - self.homogenized_loss) * self.period}
        lossy = [feature for feature in self.layer_values if not isinstance(feature, ThinGap)]
        if lossy:
            values['surface_loss_energy'] = factor * self.surface_loss * self.period
            values.update({f'{feature.name}_loss': self.layer_results(feature)['loss'] for feature in lossy})
        if self.dispersive:   # region losses per depth (a core's and a litz coil's region carry the feature name)
            scale = factor * solver.depth
            values['homogenized_loss_energy'] = factor * self.homogenized_loss * self.period
            values.update({f'{core.name}_loss': scale * self.region_losses[core.name] for core in solver.laminations})
            for coil in solver.coils:
                if coil.winding_model == 'litz':
                    values[f'{coil.name}_proximity_loss'] = scale * self.region_losses[coil.name]
                    values[f'{coil.name}_ohmic_loss'] = factor * self.coil_ohmic[id(coil)]
        values.update({f'{region.name}_loss': region.loss for region in solver._core_losses.regions})
        if solver.coils:
            values['winding_loss'] = factor * sum(self.coil_ohmic.values())
            values['winding_energy'] = values['winding_loss'] * self.period
        for coil in solver.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in solver.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.voltage})
        if solver.bem_faces and not solver.axisymmetric:
            values['exterior_current'] = solver.exterior_current
        if self.band is not None:
            band = solver.band
            values.update({f'{band.name}_torque': self.band_torque, f'{band.name}_angle': math.degrees(band.theta),
                           f'{band.name}_speed': band.speed * 60.0 / (2.0 * math.pi),
                           f'{band.name}_mechanical_work': self.mechanical_power * self.period,
                           f'{band.name}_mechanical_power': self.mechanical_power})
            values['energy_balance_error'] -= self.mechanical_power * self.period
        if solver.harmonics is not None:
            values.update(solver.harmonics.scalars())
        return values

    def work_counters(self) -> dict:
        counters = self.counters if self.devices is None else {**self.counters, **self.devices.counters}
        return {f'periodic_{name}': value for name, value in counters.items()}

    def _band_summary(self) -> str:
        band, periodic = self.solver.band, self.band
        coupling = ('at standstill (its block at the initial angle)' if not periodic.turning else
                    f'shifting the time orders by m = {periodic.ratio} per lowest band order (up to '
                    f'{periodic.spread}), ' + ('the preconditioner exact on its coupling'
                                              if periodic.length <= WOODBURY_LIMIT else
                                              f'its turning coupling preconditioned by the angle mean only ('
                                              f'{periodic.length} packed amplitudes > {WOODBURY_LIMIT})'))
        return (f"; moving band '{band.name}' {coupling}: mean torque {self.band_torque:.6g} N m, ripple "
                f'{self.band_ripple:.3g} N m peak-to-peak over {periodic.aft.n_time} samples, mechanical power '
                f'{self.mechanical_power:.6g} W')

    def _device_summary(self) -> str:
        if self.devices is None or self.results is None:
            return ''
        means, counters = self.circuit_means, self.devices.counters
        return (f"; external circuit '{self.circuit.label}' solved in time on {self.devices.starts.size} intervals per "
                f"period ({counters['circuit_newton_iterations']} period Newton iterations, "
                f"{counters['circuit_marches']} marched periods, {counters['circuit_switch_rounds']} switch rounds), "
                f"period means: sources {means['source_power']:.6g} W = resistors {means['resistor_loss']:.6g} W + "
                f"devices {means['device_loss']:.6g} W + coils {means['field_power']:.6g} W + error "
                f"{means['power_balance_error']:.2g} W; {100.0 * self.circuit_tail:.2g} % (rms) of the coil currents "
                'above the highest order')

    def summary(self) -> str:
        counters = self.counters
        return (f'harmonic balance on {self.orders.size} orders of {self.base:.6g} Hz (highest '
                f'{int(self.orders.max())}), {self.aft.n_time} time samples per period, '
                f"{counters['newton_iterations']} Newton iterations, {counters['gmres_iterations']} GMRES iterations, "
                f"{counters['preconditioner_refreshes']} preconditioner set-ups ({self.orders.size} factors each"
                + (', from the second on the dc one alone' if self.dc_only else '') + '), '
                f'relative residual {self.relative_residual:.2e}; eddy loss '
                f'{self.solver.window_mirror_factor * self.loss:.6g} W (period mean)'
                + (f', hysteresis loss '
                   f'{self.solver.window_mirror_factor * self.hysteresis_loss:.6g} W '
                   f"({counters['hysteresis_marches']} marches over the period)" if self.loops is not None else '')
                + (f', surface loss {self.solver.window_mirror_factor * self.surface_loss:.6g} W'
                   if self.surface_parts else '')
                + (f', laminated core / litz proximity loss '
                   f'{self.solver.window_mirror_factor * self.homogenized_loss:.6g} W' if self.dispersive else '')
                + (f", external circuit '{self.circuit.label}' ({self.n_circuit} unknowns per order)"
                   if self.circuit is not None and self.devices is None else self._device_summary())
                + (f', {self.n_field} tied unknowns' if self.reduction is not None else '')
                + (f'; nonlinear magnets: the cycle demagnetises them by up to {100.0 * self.magnet_loss[0]:.3g} % of '
                   f'B_r (volume mean {100.0 * self.magnet_loss[1]:.3g} %)' if self.magnet_loss is not None else '')
                + (self._band_summary() if self.band is not None and self.results is not None else ''))
