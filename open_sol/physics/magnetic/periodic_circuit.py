"""Periodic steady state of an external circuit with diodes, switches or transistors (netlist kinds D, S, M, Q, J)
between the harmonics of the field's coils (periodic_fem.PeriodicSteadyState): the field stays in harmonics, the
circuit is solved in time over one period. A linear netlist never comes here (its rows close per harmonic order
in periodic_fem, a transmission line's exactly); lines beside devices are refused (the collocation has no delay).

Why in time. A diode or switch makes the node voltages jump and, with inductive loads, the current leave zero at an
instant the solution itself fixes. Node voltages as harmonics (the alternating frequency-time transform of the
saturating law) ring by ~9 % of every jump whatever the order, which an exponential junction law turns into large false
currents; and one Newton iterate of all instants at once moves such an instant by about one sample only. So the circuit
is collocated in time with stage points on every ideal edge, and globalised by marching in time (each step a small
Newton problem from its predecessor, as in a transient run) with a shooting step per period; only the coil currents,
which the inductance smooths, and the smooth rest E of the coil voltages (next) are exchanged as harmonics.

Interface with the field. Every port obeys the field exactly at the kept orders k <= H, V_k = Z_inf,k I_k + E_k
with Z_inf,k = R_inf + j k omega0 L_inf and E_k = V_k(field) - Z_inf,k I_k the unknown of the field Newton loop. In the
circuit the port is thus the branch v = R_inf i + L_inf di/dt + e(t), e the series of E_k: the orders above H, which
the field does not carry, see R_inf + j k omega0 L_inf, not a short circuit or an open one.
R_inf = Re Z_H, L_inf = Im Z_H / (H omega0) from the field's port impedance at order H, which must have a positive
inductance. A coil with constant R and L has E_k = 0 or its other sources' voltage: nothing is truncated there.

Discretisation. F(x, t) + dQ(x)/dt = 0 (core.circuit_mna, time_form and device_samples: the core's own device models,
their junction charges, SPICE limiting and gmin included) by the 2-stage Radau IIA method (c = 1/3, 1; order 3,
L-stable, stiffly accurate: no ringing of the algebraic node voltages, charges conserved over the period to round-off):
with A its matrix, per interval h and stage j
    F(X_j) + (1 / h) [sum_l (A^-1)_jl Q(X_l) - (A^-1 1)_j Q_previous] = 0,
Q_previous the charges at the previous interval's end, the first interval's those of the last (periodicity). Intervals:
INTERVALS_PER_SAMPLE per time sample of the field's transform, with a node on every source corner, every crossing of a
time-controlled switch and every flip of a voltage-controlled one; ideal edges are left-continuous (a node sees the
level before the edge, its successor the one after it). Device turn-on and turn-off between nodes is resolved to a
fraction of an interval. Port currents to harmonics: exact Fourier integrals of the piecewise quadratic through the
stage points.

Solve (solve()): Newton on all intervals at once with the periodicity closed by the recursion of dQ over the period
(the shooting matrix 1 - monodromy, one small dense system per iteration), from the previous solution; without one or
when it does not converge, marches over the period (step Newton, then gmin stepping, with the core's constants) from the
charges of a shooting step, or of the period before when that did not help. Netlists with switches only are linear per
interval: one iteration, no march. Anything unconverged raises PeriodicCircuitError with the time, the unknown and the
limiting devices.

Voltage-controlled switches: their flip times are frozen in a solve and re-read from the control voltages after it
(update_switches: the state machine of circuit_devices.switch_next_state over the period, crossings by linear
interpolation), until they stay (periodic_fem repeats its Newton loop); a pattern that does not settle or does not
repeat with the period raises (a self-oscillating circuit has no drive to be periodic with)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core import circuit_devices as devices
from ...core.circuit_mna import (ABSTOL, CONTINUATION_SOLVES, EVENT_FRACTION, GMIN, GMIN_STEP_FACTOR, GMIN_STEP_START,
                                 RELTOL, STAGE_ITERATIONS, SWITCH_ROUNDS, VNTOL)
from ...core.circuit_netlist import NONLINEAR_KINDS
from .harmonic_balance import RealPacking

INTERVALS_PER_SAMPLE = 4     # circuit intervals per time sample of the field's transform (>= 16 per period of order
                             # H: relative error of its d/dt ~ (2 pi / 16)^3 / 72 ~ 1e-3, of order k (k / H)^3 of it)
NODE_GAP = 1e-2              # a uniform node closer than this fraction of a uniform interval to an event is left out
EVENT_MERGE = 1e-9           # events closer than this fraction of the period are one node
EDGE_OFFSET = 1e-12          # fraction of the period before a node at which its sources are read (the level before it)
NEWTON_ITERATIONS = 15       # iterations of the all-interval Newton before marching (quadratic near a solution)
MAX_MARCHES = 60             # periods marched before giving up
CURRENT_CHANGE = 1e-8        # last update of any current / largest current: what is left after it is its square
GAUSS_POINTS = 6             # per interval of the Fourier integrals (quadratic x harmonic over <= 0.8 rad: ~1e-10)
DAMPING_GAP = 0.5            # a shooting step is repeated while it shrinks the charge gap by this factor
_INVERSE = np.array([[1.5, 0.5], [-4.5, 2.5]])     # A^-1 of Radau IIA, stage points 1/3 and 1
_START = np.array([-2.0, 2.0])                     # -A^-1 1
_WEIGHTS = np.array([0.75, 0.25])                  # its quadrature
_SOURCES = 'VIEFGH'                                # element kinds of the power balance (beside NONLINEAR_KINDS)


class PeriodicCircuitError(RuntimeError):
    """The circuit has no solution over one period for the coil voltages of an iterate, or none was found."""


def real_blocks(blocks) -> np.ndarray:
    """Dense real matrix on RealPacking vectors of complex per-order blocks (n_orders, p, p), order 0 first (its real
    part only)."""
    n_orders, p = blocks.shape[:2]
    out = np.zeros(((2 * n_orders - 1) * p,) * 2)
    out[:p, :p] = blocks[0].real
    for k in range(1, n_orders):
        first, second = slice((2 * k - 1) * p, 2 * k * p), slice(2 * k * p, (2 * k + 1) * p)
        out[first, first] = out[second, second] = blocks[k].real
        out[second, first] = blocks[k].imag
        out[first, second] = -blocks[k].imag
    return out


@dataclass(eq=False)
class CircuitPeriod:
    """One solved period: unknowns x (intervals, 2 stages, n), the port emf e at the stages (intervals, 2, p), the port
    currents' harmonics (n_orders, p) and (PeriodicCircuit.tangent) d currents / d emf on packed harmonics."""
    x: np.ndarray
    emf: np.ndarray
    currents: np.ndarray
    tangent: np.ndarray = None


@dataclass(eq=False)
class _Linear:
    """The linearised period: solved = J^-1 [-residual | -dR / dQ_previous | -dR / de] (intervals, 2 n, 1 + dynamic + 2
    p), rates the charges' Jacobian at the interval ends (dynamic rows), transfer dQ_end / dQ_previous per interval and
    chain their products from the first interval, charge at the last end, device samples (None: linear)."""
    solved: np.ndarray
    rates: np.ndarray
    transfer: np.ndarray
    chain: np.ndarray
    charge: np.ndarray
    samples: object


class PeriodicCircuit:
    """The period of one FieldCircuit with D / S / M / Q / J elements on the kept orders 0..H of `base` [Hz] (module
    header): close() with the field's port impedance at H, solve(emf harmonics) -> CircuitPeriod, tangent(),
    update_switches(), publish()."""

    def __init__(self, circuit, base, orders, n_time, label):
        system = circuit.system
        self.system = system
        self.label = f"{label}: external circuit '{circuit.label}'"
        if system.netlist.lines:
            raise ValueError(f'{self.label}: transmission lines ({", ".join(e.name for e in system.netlist.lines)}) '
                             'beside diodes, switches or transistors have no periodic steady state here: run a '
                             'time-dependent study')
        self.period = 1.0 / float(base)
        self.orders = np.asarray(orders, dtype=np.int64)
        if not np.array_equal(self.orders, np.arange(self.orders.size)) or self.orders.size < 2:
            raise ValueError(f'{self.label}: a circuit with diodes, switches or transistors needs every harmonic order '
                             f'from the dc up, got {self.orders.tolist()}')
        self.ports = np.asarray(system.port_rows, dtype=np.intp)
        if not self.ports.size:
            raise ValueError(f'{self.label} drives no coil (no X element)')
        self.packing = RealPacking(self.orders, self.ports.size)
        self.n_intervals = INTERVALS_PER_SAMPLE * int(n_time)
        # a whole number of periods past every delay: the sources in their steady periodic state
        specs = [element.source for element in (*system.sources, *system.switches) if element.source is not None]
        delay = max((float(spec.sin[3] if spec.sin is not None else spec.pulse[2] if spec.pulse is not None
                           else 0.0 if spec.pwm is None else spec.pwm[4]) for spec in specs), default=0.0)
        periods = math.ceil(delay / self.period) + 1
        self.origin = periods * self.period
        self.offset = max(EDGE_OFFSET, 64.0 * float(np.finfo(np.float64).eps) * (periods + 1)) * self.period
        self.corners = np.asarray(system.breakpoints(self.origin, self.origin + self.period)) - self.origin
        form = system.time_form()
        self.linear_conductance, self.linear_capacitance, self.source_matrix = form
        self.controlled = system.controlled_switches
        self.initial = np.zeros(self.controlled.size, dtype=bool)   # controlled switches' states at the period's start
        self.flips = []             # their flips over the period: (time, position in controlled, new state), per switch
        self.capacitance = self.conductance = self.stage_matrix = self.closure = None
        self.warm = None            # x of the last solution on the present grid
        self.counters = {'circuit_newton_iterations': 0, 'circuit_marches': 0, 'circuit_switch_rounds': 0}
        self._build_grid()

    # --- grid --------------------------------------------------------------------------------------------------
    def _basis(self, times) -> np.ndarray:
        """(m, 2 H + 1) values of the packed harmonics' basis 1, cos k w t, -sin k w t, ... at `times`."""
        angles = (2.0 * math.pi / self.period) * np.asarray(times)[:, None] * self.orders[None, 1:]
        out = np.empty((angles.shape[0], 2 * self.orders.size - 1))
        out[:, 0] = 1.0
        out[:, 1::2] = np.cos(angles)
        out[:, 2::2] = -np.sin(angles)
        return out

    def _build_grid(self) -> None:
        """Intervals over (0, period] (the first starts at the last node less the period), switch states, sources,
        harmonic synthesis and projection at the stage points; the solution kept is interpolated onto them."""
        period, system = self.period, self.system
        step = period / self.n_intervals
        events = np.concatenate((self.corners, [time for time, _, _ in self.flips]))
        events = np.sort(np.where(events < EVENT_MERGE * period, period, np.minimum(events, period)))
        uniform = step * np.arange(1, self.n_intervals + 1)
        uniform[-1] = period
        if events.size:
            events = events[np.concatenate(([True], np.diff(events) > EVENT_MERGE * period))]
            ring = np.concatenate((events[-1:] - period, events, events[:1] + period))
            place = np.searchsorted(ring, uniform)
            gap = np.minimum(uniform - ring[place - 1], ring[np.minimum(place, ring.size - 1)] - uniform)
            uniform = uniform[gap > NODE_GAP * step]
        ends = np.sort(np.concatenate((events, uniform)))
        starts = np.concatenate((ends[-1:] - period, ends[:-1]))
        previous = None if self.warm is None else self.stages
        self.lengths = ends - starts
        self.starts = starts
        self.stages = np.stack((starts + self.lengths / 3.0, ends), axis=1)      # (intervals, 2) in (-, period]
        self.at_event = np.isin(starts, np.concatenate((events, events - period)))
        self.samples = self.origin + self.stages
        self.samples[:, 1] -= self.offset
        middle = starts + 0.5 * self.lengths
        self.states = system.timed_states(self.origin + middle)
        for position, switch in enumerate(self.controlled):
            column = np.full(middle.size, self.initial[position])
            for time, which, state in self.flips:
                if which == position:
                    column[middle > time] = state
            self.states[:, switch] = column
        count, n = ends.size, system.size
        self.switch_matrices = np.zeros((1, n, n))
        self.pattern = np.zeros(count, dtype=np.intp)
        if self.states.shape[1]:
            patterns, index = np.unique(self.states, axis=0, return_inverse=True)
            self.switch_matrices = np.stack([system.switch_conductance(states) for states in patterns])
            self.pattern = np.asarray(index).reshape(-1)
        self.source_terms = (system.source_waveforms(self.samples.ravel()) @ self.source_matrix.T).reshape(count, 2, n)
        self.theta = self._basis(self.stages.ravel())
        self.projection = self._projection()
        if self.warm is not None:
            old, new = previous.ravel(), self.stages.ravel()
            values = self.warm.reshape(-1, n)
            self.warm = np.stack([np.interp(new, old, values[:, i], period=period) for i in range(n)],
                                 axis=1).reshape(count, 2, n)
        if self.closure is not None:
            self._build_matrices()

    def _projection(self) -> np.ndarray:
        """(2 H + 1, 2 x intervals) packed Fourier coefficients of the piecewise quadratic through the stage values (its
        points per interval: the previous end, 1/3 and the end)."""
        nodes, weights = np.polynomial.legendre.leggauss(GAUSS_POINTS)
        s, weights = 0.5 * (nodes + 1.0), 0.5 * weights
        shapes = np.stack((3.0 * (s - 1.0 / 3.0) * (s - 1.0), -4.5 * s * (s - 1.0), 1.5 * s * (s - 1.0 / 3.0)))
        count = self.starts.size
        basis = self._basis((self.starts[:, None] + self.lengths[:, None] * s).ravel()).reshape(count, s.size, -1)
        parts = np.einsum('jg,m,mgo->mjo', shapes * weights, self.lengths, basis)
        parts *= np.where(np.arange(basis.shape[2]) == 0, 1.0, 2.0) / self.period
        return np.stack((parts[:, 1], parts[:, 2] + np.roll(parts[:, 0], -1, axis=0)), axis=1).reshape(2 * count, -1).T

    # --- closure through the field ports -----------------------------------------------------------------------
    def close(self, impedance) -> None:
        """R_inf + j k omega0 L_inf of the ports from their impedance matrix (p, p) at the highest kept order."""
        impedance = np.asarray(impedance, dtype=np.complex128)
        inductance = impedance.imag / (2.0 * math.pi / self.period * float(self.orders[-1]))
        if not float(np.linalg.eigvals(inductance).real.min()) > 0.0:
            raise ValueError(f'{self.label}: the coils {", ".join(self.system.port_names)} show no inductance at '
                             f'harmonic order {int(self.orders[-1])}: a circuit with diodes, switches or transistors '
                             'needs coils whose field smooths the current')
        self.closure = impedance
        self.resistance, self.inductance = impedance.real.copy(), inductance
        self._build_matrices()

    def closure_impedances(self) -> np.ndarray:
        """(n_orders, p, p) R_inf + j k omega0 L_inf."""
        slopes = 2j * math.pi / self.period * self.orders
        return self.resistance[None] + slopes[:, None, None] * self.inductance[None]

    def _build_matrices(self) -> None:
        """Conductance per switch pattern, capacitance and the linear part of every interval's stage matrix with the
        ports closed; the rows that hold charge."""
        ports = np.ix_(self.ports, self.ports)
        conductance = self.linear_conductance + self.switch_matrices
        conductance[(slice(None), *ports)] -= self.resistance
        capacitance = self.linear_capacitance.copy()
        capacitance[ports] -= self.inductance
        n, count = capacitance.shape[0], self.starts.size
        self.conductance = conductance[self.pattern]
        self.capacitance = capacitance
        holds = np.any(capacitance != 0.0, axis=1)
        if not self.system.linear:
            holds |= np.any(self.system.device_samples(np.zeros((1, n))).capacitance[0] != 0.0, axis=1)
        self.dynamic = np.flatnonzero(holds)
        matrix = np.zeros((count, 2 * n, 2 * n))
        for j in range(2):
            for m in range(2):
                block = matrix[:, j * n:(j + 1) * n, m * n:(m + 1) * n]
                block += (_INVERSE[j, m] / self.lengths)[:, None, None] * capacitance
                if j == m:
                    block += self.conductance
        self.stage_matrix = matrix

    # --- the linearised period ---------------------------------------------------------------------------------
    def _charges(self, x) -> np.ndarray:
        """(m, n) row charges Q(x) at x (m, n), the ports' -L_inf i included."""
        charge = x @ self.capacitance.T
        return charge if self.system.linear else charge + self.system.device_samples(x).charge

    def _linearise(self, x, junctions, emf) -> _Linear:
        """Residuals and Jacobians of every interval at x (intervals, 2, n), solved (numpy's LinAlgError when a stage
        matrix is singular)."""
        count, _, n = x.shape
        lengths, ports, dynamic = self.lengths, self.ports, self.dynamic
        charge = x @ self.capacitance.T
        residual = self.source_terms + np.einsum('mij,msj->msi', self.conductance, x)
        residual[:, :, ports] -= emf
        matrix, capacitance, samples = self.stage_matrix, self.capacitance[None, dynamic], None
        if not self.system.linear:
            samples = self.system.device_samples(x.reshape(-1, n), junctions)
            residual += samples.current.reshape(x.shape)
            charge = charge + samples.charge.reshape(x.shape)
            conductances = samples.conductance.reshape(count, 2, n, n)
            capacitances = samples.capacitance.reshape(count, 2, n, n)
            capacitance = capacitance + capacitances[:, 1][:, dynamic]
            matrix = matrix.copy()
            for j in range(2):
                for m in range(2):
                    block = matrix[:, j * n:(j + 1) * n, m * n:(m + 1) * n]
                    block += (_INVERSE[j, m] / lengths)[:, None, None] * capacitances[:, m]
                    if j == m:
                        block += conductances[:, j]
        previous = np.roll(charge[:, 1], 1, axis=0)
        residual += (np.einsum('jl,mli->mji', _INVERSE, charge)
                     + _START[None, :, None] * previous[:, None, :]) / lengths[:, None, None]
        n_dynamic, n_ports = dynamic.size, ports.size
        rhs = np.zeros((count, 2 * n, 1 + n_dynamic + 2 * n_ports))
        rhs[:, :, 0] = -residual.reshape(count, -1)
        for j in range(2):
            rhs[:, j * n + dynamic, 1 + np.arange(n_dynamic)] = -(_START[j] / lengths)[:, None]
            rhs[:, j * n + ports, 1 + n_dynamic + j * n_ports + np.arange(n_ports)] = 1.0
        solved = np.linalg.solve(matrix, rhs)
        rates = np.broadcast_to(capacitance, (count, n_dynamic, n))
        transfer = rates @ solved[:, n:, 1:1 + n_dynamic]
        chain = np.empty_like(transfer)
        product = np.eye(n_dynamic)
        for i in range(count):
            product = transfer[i] @ product
            chain[i] = product
        return _Linear(solved, rates, transfer, chain, charge[-1, 1], samples)

    def _respond(self, linear, particular) -> tuple:
        """(change of the stages (intervals, 2 n, m), change (dynamic, m) of the charges at the period's end) for the
        intervals' own responses `particular` (intervals, 2 n, m) at fixed starting charges, the period closed."""
        n = self.capacitance.shape[0]
        source = linear.rates @ particular[:, n:]
        total = np.empty_like(source)
        running = np.zeros(source.shape[1:])
        for i in range(source.shape[0]):
            running = source[i] + linear.transfer[i] @ running
            total[i] = running
        last = np.linalg.solve(np.eye(self.dynamic.size) - linear.chain[-1], running)
        previous = np.empty_like(total)
        previous[0] = last
        previous[1:] = total[:-1] + linear.chain[:-1] @ last
        return particular + linear.solved[:, :, 1:1 + self.dynamic.size] @ previous, last

    def _settled(self, linear, x, change) -> bool:
        """The last update leaves no error: nothing limited, voltages within the core's tolerance, every branch and
        device current within CURRENT_CHANGE (Newton's next update is its square)."""
        if linear.samples is None:
            return True
        if linear.samples.limited:
            return False
        n_voltages = self.system.n_voltages
        after = x + change
        voltage = np.abs(change[:, :, :n_voltages])
        largest = np.maximum(np.abs(x[:, :, :n_voltages]), np.abs(after[:, :, :n_voltages]))
        if np.any(voltage > RELTOL * largest + VNTOL):
            return False
        moved, scale = self.system.device_current_change(linear.samples, change.reshape(-1, x.shape[2]))
        scale = max(scale, float(np.abs(after[:, :, n_voltages:]).max(initial=0.0)))
        moved = max(moved, float(np.abs(change[:, :, n_voltages:]).max(initial=0.0)))
        return moved <= CURRENT_CHANGE * scale + ABSTOL

    def _newton(self, x, emf) -> tuple:
        """(x, None, '') of the all-interval Newton from x, or (None, the starting charges the first update gives (a
        shooting step when x is a marched period; None: singular), what stopped it)."""
        start, junctions, linear = None, None, None
        for _ in range(NEWTON_ITERATIONS):
            self.counters['circuit_newton_iterations'] += 1
            try:
                linear = self._linearise(x, junctions, emf)
                change, last = self._respond(linear, linear.solved[:, :, :1])
            except np.linalg.LinAlgError:
                return None, start, ('the equations over one period are singular: a node or loop whose charge or flux '
                                     'nothing fixes in the mean (a capacitor without a dc path, an inductor loop '
                                     'without resistance)')
            change = change[:, :, 0].reshape(x.shape)
            if not np.all(np.isfinite(change)):
                return None, start, 'the Newton update over one period is not finite'
            if start is None:
                start = linear.charge.copy()
                start[self.dynamic] += last[:, 0]
            settled = self._settled(linear, x, change)
            x = x + change
            if settled:
                return x, None, ''
            junctions = linear.samples.junctions
        place = np.unravel_index(int(np.argmax(np.abs(change))), change.shape)
        limiting = linear.samples.limited
        return None, start, (f'Newton over one period did not converge in {NEWTON_ITERATIONS} iterations: last update '
                             f'largest at t = {self.stages[place[0], place[1]]:.6g} s in '
                             f'{self.system.unknown_label(place[2])}'
                             + (f', limiting still active in {", ".join(limiting[:6])}' if limiting else ''))

    # --- marching ----------------------------------------------------------------------------------------------
    def _step(self, interval, constant, start, shunt=0.0) -> tuple:
        """(x (2, n), device charges at the interval's end) of one interval's stage equations matrix x + constant +
        devices = 0 by Newton from `start` (core tolerances and limiting); (None, reason) unconverged. shunt [S] from
        every node to ground (gmin stepping)."""
        system, h = self.system, self.lengths[interval]
        n = system.size
        linear = self.stage_matrix[interval]
        if shunt:
            linear = linear.copy()
            nodes = np.arange(system.n_voltages)
            for j in range(2):
                linear[j * n + nodes, j * n + nodes] += shunt
        tolerance = np.where(np.arange(n) < system.n_voltages, VNTOL, ABSTOL)
        x, junctions = start, None
        samples, ratios = None, None
        for _ in range(STAGE_ITERATIONS):
            samples = system.device_samples(x, junctions)
            residual = linear @ x.ravel() + constant + (samples.current + _INVERSE @ samples.charge / h).ravel()
            matrix = linear.copy()
            for j in range(2):
                for m in range(2):
                    block = matrix[j * n:(j + 1) * n, m * n:(m + 1) * n]
                    block += (_INVERSE[j, m] / h) * samples.capacitance[m]
                    if j == m:
                        block += samples.conductance[j]
            try:
                change = -np.linalg.solve(matrix, residual).reshape(2, n)
            except np.linalg.LinAlgError:
                return None, 'the stage equations are singular'
            if not np.all(np.isfinite(change)):
                return None, 'the Newton iterate is not finite'
            after = x + change
            ratios = np.abs(change) / (RELTOL * np.maximum(np.abs(x), np.abs(after)) + tolerance)
            if float(ratios.max()) <= 1.0 and not samples.limited:
                return after, samples.charge[1] + samples.capacitance[1] @ change[1]
            x, junctions = after, samples.junctions
        worst = np.unravel_index(int(np.argmax(ratios)), ratios.shape)
        return None, (f'no convergence in {STAGE_ITERATIONS} iterations, worst unknown '
                      f'{system.unknown_label(worst[1])}, {float(ratios[worst]):.3g} x its tolerance'
                      + (f', limiting still active in {", ".join(samples.limited[:6])}' if samples.limited else ''))

    def _stepped(self, interval, constant, start) -> tuple:
        """_step by gmin stepping: the node shunts from GMIN_STEP_START down to 0, each from the last solution."""
        shunt, factor, good, x = GMIN_STEP_START, GMIN_STEP_FACTOR, None, start
        reason = ''
        for _ in range(CONTINUATION_SOLVES):
            solved, extra = self._step(interval, constant, x, shunt)
            if solved is not None:
                if shunt == 0.0:
                    return solved, extra
                x, good = solved, shunt
                shunt = shunt / factor
            else:
                reason = extra
                factor = math.sqrt(factor)
                if good is None or factor < 1.01:
                    break
                shunt = good / factor
            if 0.0 < shunt < GMIN:
                shunt = 0.0
        return None, reason

    def _march(self, charge, end, emf, guess) -> np.ndarray:
        """x (intervals, 2, n) of one period stepped from the row charges `charge` and unknowns `end`; every interval
        starts from its solution in `guess` (None: none), then from the end of the previous one."""
        count, n = self.starts.size, self.system.size
        x = np.empty((count, 2, n))
        constants = self.source_terms.copy()
        constants[:, :, self.ports] -= emf
        for i in range(count):
            constant = (constants[i] + (_START / self.lengths[i])[:, None] * charge).ravel()
            flat = np.stack((end, end))
            solved = extra = None
            for start in ((flat,) if guess is None else (guess[i], flat)):
                solved, extra = self._step(i, constant, start)
                if solved is not None:
                    break
            if solved is None:
                reason = extra
                solved, extra = self._stepped(i, constant, flat)
                if solved is None:
                    raise PeriodicCircuitError(
                        f'{self.label}: no circuit solution at t = {self.stages[i, 1]:.6g} s of the period (interval '
                        f'{self.lengths[i]:.3g} s): {reason}; gmin stepping: {extra}')
            x[i] = solved
            end = solved[1]
            charge = self.capacitance @ end + extra
        return x

    def _shoot(self, emf) -> np.ndarray:
        """x of the period by marching (module header): from rest, or from the end of the last solution."""
        n = self.system.size
        end = np.zeros(n) if self.warm is None else self.warm[-1, 1]
        charge = self._charges(end[None])[0]
        guess, previous, shot, reason = self.warm, math.inf, None, ''
        for _ in range(MAX_MARCHES):
            self.counters['circuit_marches'] += 1
            try:
                x = self._march(charge, end, emf, guess)
            except PeriodicCircuitError:
                if shot is None:
                    raise
                charge, shot, previous = shot, None, math.inf   # the shooting step led nowhere: plain time stepping
                continue
            solution, start, reason = self._newton(x, emf)
            if solution is not None:
                return solution
            end = x[-1, 1]
            along = self._charges(x.reshape(-1, n))
            arrived = along[-1]
            gap = float((np.abs(arrived - charge) / (np.abs(along).max(axis=0) + 1e-300)).max())
            if start is not None and np.all(np.isfinite(start)) and gap <= DAMPING_GAP * previous:
                charge, shot, previous = start, arrived, gap
            else:
                charge, shot, previous = arrived, None, math.inf
            guess = x
        raise PeriodicCircuitError(f'{self.label}: no periodic state after {MAX_MARCHES} marched periods (the charges '
                                   f'still change by {gap:.2g} of their largest value per period): {reason}')

    # --- solve -------------------------------------------------------------------------------------------------
    def solve(self, emf) -> CircuitPeriod:
        """The period for the port emf harmonics (n_orders, p) (module header), at the present switch pattern;
        PeriodicCircuitError without a solution."""
        count, n, n_ports = self.starts.size, self.system.size, self.ports.size
        stage_emf = (self.theta @ self.packing.pack(emf).reshape(-1, n_ports)).reshape(count, 2, n_ports)
        x = None
        if self.system.linear:
            x, _, reason = self._newton(np.zeros((count, 2, n)), stage_emf)
            if x is None:
                raise PeriodicCircuitError(f'{self.label}: {reason}')
        elif self.warm is not None:
            x, _, _ = self._newton(self.warm, stage_emf)
        if x is None:
            x = self._shoot(stage_emf)
        self.warm = x
        packed = self.projection @ x.reshape(-1, n)[:, self.ports]
        return CircuitPeriod(x, stage_emf, self.packing.unpack(packed.ravel()))

    def tangent(self, solution) -> np.ndarray:
        """d(packed port-current harmonics) / d(packed emf harmonics) at a solution of the present grid (kept in it)."""
        if solution.tangent is None:
            count, _, n = solution.x.shape
            n_ports = self.ports.size
            try:
                linear = self._linearise(solution.x, None, solution.emf)
                unit = linear.solved[:, :, 1 + self.dynamic.size:].reshape(count, 2 * n, 2, n_ports)
                particular = np.einsum('mrlq,mlo->mroq', unit, self.theta.reshape(count, 2, -1), optimize=True)
                change, _ = self._respond(linear, particular.reshape(count, 2 * n, -1))
            except np.linalg.LinAlgError:
                raise PeriodicCircuitError(f'{self.label}: the linearised equations over one period are singular') \
                    from None
            currents = change.reshape(2 * count, n, -1)[:, self.ports]
            solution.tangent = np.tensordot(self.projection, currents, axes=(1, 0)).reshape(self.packing.length, -1)
        return solution.tangent

    # --- voltage-controlled switches ---------------------------------------------------------------------------
    def settle(self, emf) -> CircuitPeriod:
        """solve() with the voltage-controlled switches brought to their own pattern at a fixed emf, as far as
        SWITCH_ROUNDS go (the first iterate of the field loop, which checks the pattern itself at its end)."""
        solution = self.solve(emf)
        for _ in range(SWITCH_ROUNDS):
            if not self.update_switches(solution):
                break
            solution = self.solve(emf)
        return solution

    def update_switches(self, solution) -> bool:
        """Read the flips of the voltage-controlled switches off a solution's control voltages; True (and a new grid)
        when they differ from the ones it was solved with."""
        if not self.controlled.size:
            return False
        control = self.system.control_voltages(solution.x)                       # (intervals, 2, n_controlled)
        first, last = control[:, 0], control[:, 1]
        before = np.roll(last, 1, axis=0)
        # right limit of an interval: extrapolated where an event lets the control jump, else the end before it
        right = 1.5 * first - 0.5 * last
        jumps = self.at_event[:, None] & (np.abs(right - before) > np.abs(last - first))
        values = np.stack((np.where(jumps, right, before), first, last), axis=1).reshape(-1, self.controlled.size)
        times = np.column_stack((self.starts, self.stages)).ravel()
        tolerance = EVENT_FRACTION * self.period / self.n_intervals
        flips, initial = [], np.zeros(self.controlled.size, dtype=bool)
        for position, switch in enumerate(self.controlled):
            model = self.system.switches[switch].model
            _, state = self._passage(times, values[:, position], False, model, switch)
            passed, end = self._passage(times, values[:, position], state, model, switch)
            if end != state:
                raise PeriodicCircuitError(f'{self.label}: switch {self.system.switch_names[switch]} does not return '
                                           'to its state after one period: the circuit does not repeat with the drives '
                                           '(set the period to a multiple of it)')
            initial[position] = state
            for time, new in passed:
                if time <= tolerance:      # at its start or in the first interval's wrapped part: the period's end
                    initial[position] = new
                    time = min(time + self.period, self.period)
                flips.append((time, position, new))
        flips.sort(key=lambda flip: (flip[1], flip[0]))   # per switch: complementary ones flip at the same time
        same = (np.array_equal(initial, self.initial) and [flip[1:] for flip in flips] == [
            flip[1:] for flip in self.flips] and all(abs(new[0] - old[0]) <= tolerance
                                                     for new, old in zip(flips, self.flips)))
        if same:
            return False
        self.counters['circuit_switch_rounds'] += 1
        self.initial, self.flips = initial, flips
        self._build_grid()
        return True

    def _passage(self, times, values, state, model, switch) -> tuple:
        """([(time, new state)], state at the end) of one voltage-controlled switch through the samples of a period."""
        turns_on = devices.switch_next_state(values, False, model)
        turns_off = ~devices.switch_next_state(values, True, model)
        flips, index = [], 0
        while True:
            hits = np.flatnonzero((turns_off if state else turns_on)[index:])
            if not hits.size:
                return flips, state
            index += int(hits[0])
            time = float(times[index])
            if index:
                low, high = values[index - 1], values[index]
                fraction = 1.0 if high == low else (float(devices.switch_threshold(state, model)) - low) / (high - low)
                time = float(times[index - 1] + min(max(fraction, 0.0), 1.0) * (times[index] - times[index - 1]))
            state = not state
            flips.append((time, state))
            if len(flips) > self.n_intervals:
                raise PeriodicCircuitError(f'{self.label}: switch {self.system.switch_names[switch]} flips more often '
                                           f'than {self.n_intervals} times per period (chattering: give its model '
                                           'hysteresis VH > 0, or raise highest_order)')

    # --- results -----------------------------------------------------------------------------------------------
    def truncation(self, solution) -> float:
        """Largest share (over the ports) of a port current's rms that lies above the highest kept order: what the
        field does not see."""
        currents = solution.x.reshape(-1, solution.x.shape[2])[:, self.ports]
        kept = self.theta @ self.packing.pack(solution.currents).reshape(-1, self.ports.size)
        weights = (self.lengths[:, None] * _WEIGHTS).ravel()
        total = np.sqrt(weights @ currents ** 2)
        floor = max(1e-6 * float(total.max()), 1e-300)   # (a port that carries nothing beside the others)
        return float((np.sqrt(weights @ (currents - kept) ** 2) / np.maximum(total, floor)).max())

    def publish(self, circuit, solution, field_power) -> dict:
        """The period into circuit (FieldCircuit.set_periodic_samples: the stage points, closed at t = 0 and the
        period) with the period means [W]: average_power per element (result rows' order; what it takes from the
        circuit), source_power (delivered by the V I E F G H), resistor_loss, device_loss (D S M Q), field_power (given:
        what the coils' harmonics take), power_balance_error = source_power less the three; -> these means."""
        count, _, n = solution.x.shape
        x = solution.x.reshape(-1, n)
        charges = self.system.element_charges(x).reshape(count, 2, -1)
        rates = (np.einsum('jl,mli->mji', _INVERSE, charges)
                 + _START[None, :, None] * np.roll(charges[:, 1], 1, axis=0)[:, None, :]) / self.lengths[:, None, None]
        voltages, currents, powers = self.system.element_waveforms(
            self.samples.ravel(), x, np.repeat(self.states, 2, axis=0), rates.reshape(2 * count, -1))
        average = (self.lengths[:, None] * _WEIGHTS).ravel() @ powers / self.period
        kinds = np.array([element.kind for element in circuit.netlist.elements])
        means = {'average_power': average.tolist(),
                 'source_power': -float(average[np.isin(kinds, list(_SOURCES))].sum()),
                 'resistor_loss': float(average[kinds == 'R'].sum()),
                 'device_loss': float(average[np.isin(kinds, list(NONLINEAR_KINDS))].sum()),
                 'field_power': float(field_power)}
        means['power_balance_error'] = (means['source_power'] - means['resistor_loss'] - means['device_loss']
                                        - means['field_power'])
        times = self.stages.ravel()
        times = np.where(times <= 0.0, times + self.period, times)
        order = np.argsort(times)
        columns = [values[order] for values in (voltages, currents, x[:, :len(circuit.netlist.nodes)])]
        times = times[order]
        if times[-1] < self.period:      # no node at the period's end: between its neighbours
            share = (self.period - times[-1]) / (times[0] + self.period - times[-1])
            columns = [np.concatenate((values, (1.0 - share) * values[-1:] + share * values[:1])) for values in columns]
            times = np.append(times, self.period)
        circuit.set_periodic_samples(np.concatenate(([0.0], times)),
                                     *(np.concatenate((values[-1:], values)) for values in columns), means)
        return means
