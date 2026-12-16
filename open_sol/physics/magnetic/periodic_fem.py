"""Periodic steady state of magnetic_fields_transient (MagneticTransientFEMPhysics: planar A_z or axisymmetric A_phi
on P1 triangles) solved directly by harmonic balance, for the periodic_steady_state study: the unknowns are the
harmonics A_k (k on the kept orders of the base frequency f0 of the commensurate drive tones) of the free dofs and of
the current-driven conductors' border rows; the saturating law enters through the alternating frequency-time transform
(the transient solver's own _constitutive at equally spaced samples of one period, so every single-valued law it
knows works here unchanged); Newton on the harmonic residual with GMRES on the harmonic Jacobian (the time-varying
tangent dH/dB through the AFT, matrix-free), right-preconditioned by the block-diagonal operator of the time-mean
tangent (one direct factor per kept order: K(mean nu_d) + j k omega0 M_sigma, the dc block real), kept across Newton
iterations while GMRES converges in few iterations.

Residual of order k (free rows): F_k(A) + j k omega0 M A_k - v_k coupling - L_k with F_k the k-th harmonic of the
internal force int Q^T H(B(t)) dV, L_k the coil / applied-face / voltage-driven conductor loads, v_k = j k omega0 w_k
the conductor drive of a current-driven conductor (border unknown w, the transient's symmetric scaling; the dc row
holds v_0 itself). A linear model reduces order by order to magnetic_fields_ac's system (one Newton step, one GMRES
iteration on the exact preconditioner). Refused: Jiles-Atherton hysteresis (a path-dependent H(B): run the
time-dependent study to its periodic steady state), the moving band, external circuits, expression waveforms; a ramped
start is ignored (a transient)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import DTYPE
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly import blocks_csr
from ...fem.indicators import lagrange_at
from ...fem.magnetostatics import curl_tangent_blocks
from .harmonic_balance import (AFT, RealPacking, at_time, base_frequency, gmres, kept_orders, mean_product,
                               spectrum_orders, time_points, waveform_spectrum)
from .solver_transient_fem import FIELD_ROUNDING, MIN_STEP, RESIDUAL_DECREASE, TRANSIENT_FIELD_NAMES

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
    """Harmonic state at the unknowns u (n_orders, free + border): full nodal harmonics A (held values included), the
    internal-force harmonics F, the residual (n_orders, free + border), its norm and rounding floor, the saturating
    points' tangents per sample (n_time, c, q, 3: xx, xy, yy; None without saturating elements) and the stored energy
    per depth per sample (n_time,)."""
    unknowns: np.ndarray
    A: np.ndarray
    F: np.ndarray
    residual: np.ndarray
    norm: float
    scale: float
    tangents: np.ndarray
    energies: np.ndarray


class PeriodicSteadyState:
    """Harmonic-balance periodic steady state of one MagneticTransientFEMPhysics (built and finalized): __init__ binds
    the drives (spectra, base frequency, kept orders, AFT size), solve() runs Newton-Krylov and publishes the harmonic
    tables, select_sample(k) shows the field at t = k T / n_samples."""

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
        if solver._periodic_ties is not None:
            raise ValueError(f'{label}: a periodic / sector condition in a periodic steady-state study is not supported '
                             '(the harmonic balance does not reduce the tied dofs): run the time-dependent study')
        if solver._magnet is not None:
            raise ValueError(f'{label}: a magnet with irreversible demagnetization (magnet_coercivity) in a periodic '
                             'steady-state study: its state depends on the history; run the time-dependent study')
        if solver.superconductors:
            raise ValueError(f'{label}: a superconductor (E-J power law) in a periodic steady-state study: harmonic '
                             'balance treats only the B-H law as nonlinear; run the time-dependent study')
        if solver.band is not None:
            raise ValueError(f"{label}: moving band '{solver.band.name}' in a periodic steady-state study (the turning "
                             'rotor changes the operator through the period): run the time-dependent study')
        if solver.circuit is not None or any(coil.drive != 'current' for coil in solver.coils):
            raise ValueError(f'{label}: an external circuit in a periodic steady-state study is not supported (drive '
                             'the coils by a current waveform, or the conductors by a voltage)')
        if not solver.elements.size:
            raise ValueError(f'{label}: no FEM element')

    def _bind_drives(self, period, highest_order, harmonics, requested_points) -> None:
        """Spectra of every drive, the base frequency, the kept orders and the AFT, the load / held / border harmonics."""
        solver = self.solver
        label = solver._label()
        drives = []   # (kind, object, spectrum)
        try:
            for coil in solver.coils:
                drives.append(('coil', coil, waveform_spectrum(coil.waveform, coil.amplitude)))
            for conductor in solver.conductors:
                drives.append(('conductor', conductor, waveform_spectrum(conductor.waveform, conductor.amplitude)))
            for boundary in solver.boundaries:
                drives.append(('boundary', boundary, waveform_spectrum(boundary.waveform)))
            if solver.external is not None:
                drives.append(('external', solver.external, waveform_spectrum(solver.external.waveform)))
            frequencies = [frequency for *_, (_, tones) in drives for frequency, _ in tones]
            self.base = base_frequency(frequencies, period)
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.period = 1.0 / self.base
        self.omega = 2.0 * math.pi * self.base
        spectra = [(kind, item, spectrum_orders(spectrum, self.base)) for kind, item, spectrum in drives]
        drive_orders = {order for *_, orders in spectra for order in orders if order > 0}
        dc_needed = (any(0 in orders for *_, orders in spectra) or solver._linear_remanence is not None)
        try:
            self.orders = kept_orders(harmonics, highest_order, drive_orders, dc_needed)
            self.aft = AFT(self.orders, time_points(self.orders, requested_points))
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from None
        self.slopes = 1j * self.omega * self.orders.astype(np.float64)   # d/dt of each order
        index = {int(order): position for position, order in enumerate(self.orders)}
        n_orders, n_dofs = self.orders.size, solver.dofs.n_dofs
        self.field_load = np.zeros((n_orders, n_dofs), dtype=np.complex128)       # coils + applied faces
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
        self.free = solver._free
        self.bordered = list(solver._bordered)
        self.size = self.free.size + len(self.bordered)
        self.packing = RealPacking(self.orders, self.size)
        if self.orders[0] == 0 and not solver._held[solver._local_dofs].any() and (solver._sigma_eddy > 0.0).any():
            raise ValueError(f'{label}: the dc order of a model whose faces are all natural (no insulation face, no '
                             'external field) leaves A undetermined up to a constant: hold one face (magnetic '
                             "insulation) or keep the odd orders only (harmonics 'odd')")

    def _bind_operators(self) -> None:
        """K of the linear elements, the eddy mass, and the saturating points' curl map G (rows: point x component,
        columns: the saturating elements' dofs)."""
        import scipy.sparse   # lazy (the module imports without scipy)
        solver = self.solver
        self.stiffness = blocks_csr(solver.dofs, solver.elements, solver._linear_blocks)
        self.mass = solver._mass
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
    def _full(self, unknowns) -> np.ndarray:
        """Nodal harmonics (n_orders, n_dofs): the held harmonics with the free entries of the unknowns."""
        A = self.held.copy()
        A[:, self.free] = unknowns[:, :self.free.size]
        return A

    def _drives(self, unknowns) -> np.ndarray:
        """(n_orders, n_bordered) conductor drive v of the border unknowns: v_0 = w_0, v_k = j k omega0 w_k."""
        border = unknowns[:, self.free.size:]
        return np.where((self.orders == 0)[:, None], border, self.slopes[:, None] * border)

    def _border_currents(self) -> np.ndarray:
        """(n_orders, n_bordered) prescribed net currents (drawn part) of the current-driven conductors."""
        return np.stack([self.conductor_drives[id(conductor)] for conductor in self.bordered], axis=1) \
            if self.bordered else np.zeros((self.orders.size, 0), dtype=np.complex128)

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
        drives = self._drives(unknowns)
        currents = self._border_currents()
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - rates @ conductor.coupling - currents[:, b]
        residual = np.concatenate((rows[:, self.free], border), axis=1)
        free = self.free
        scale = sum(float(np.linalg.norm(term[:, free])) for term in (F, mass_rate, self.load))
        scale += float(np.linalg.norm(currents))
        return _State(unknowns, A, F, residual, float(np.linalg.norm(self.packing.pack(residual))), scale, tangents,
                      energies)

    def _jacobian(self, state, change) -> np.ndarray:
        """J change (n_orders, free + border) at `state`: K_lin + j k omega0 M per order, the saturating points'
        dH/dB(t) through the AFT, the border rows."""
        free = self.free
        dA = np.zeros((self.orders.size, self.solver.dofs.n_dofs), dtype=np.complex128)
        dA[:, free] = change[:, :free.size]
        rows = (self.stiffness @ dA.T).T + self.slopes[:, None] * (self.mass @ dA.T).T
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
        drives = self._drives(change)
        border = np.empty((self.orders.size, len(self.bordered)), dtype=np.complex128)
        for b, conductor in enumerate(self.bordered):
            rows -= drives[:, b, None] * conductor.coupling[None, :]
            border[:, b] = conductor.conductance * drives[:, b] - (self.slopes[:, None] * dA) @ conductor.coupling
        return np.concatenate((rows[:, free], border), axis=1)

    def _factorize(self, state) -> None:
        """One direct factor per kept order of K(mean tangent) + j k omega0 M (free block, bordered by the
        current-driven conductors; the dc block real, its border rows by substitution); the previous factors
        released."""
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
        free = self.free
        host = solver.host_solver
        for position, slope in enumerate(self.slopes):
            if self.orders[position] == 0:
                matrix = stiffness[free][:, free].tocsr()
                self._factors[position] = host.factorize_host(matrix, real=True, symmetric=True)
                continue
            matrix = (stiffness + slope * self.mass).tocsr()[free][:, free].tocsr()
            if self.bordered:
                matrix = solver._with_border(matrix, slope)
            self._factors[position] = host.factorize_host(matrix, real=False, symmetric=True)
        self.counters['preconditioner_refreshes'] += 1

    def _release(self) -> None:
        for factor in self._factors.values():
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
        self._factors = {}

    def _precondition(self, residual) -> np.ndarray:
        """The block-diagonal solve: per order its factor (the dc: border rows G w = r first, then K w-substituted)."""
        out = np.empty_like(residual)
        n_free = self.free.size
        for position in range(self.orders.size):
            factor = self._factors[position]
            if self.orders[position] != 0:
                out[position] = factor.solve_host(residual[position])
                continue
            rows = residual[position].real
            border = np.array([rows[n_free + b] / conductor.conductance for b, conductor in enumerate(self.bordered)])
            rhs = rows[:n_free].copy()
            for b, conductor in enumerate(self.bordered):
                rhs += border[b] * conductor.coupling[self.free]
            out[position, :n_free] = np.real(factor.solve_host(rhs))
            out[position, n_free:] = border
        return out

    # --- Newton-Krylov -----------------------------------------------------------------------------------------
    def solve(self) -> PeriodicOutcome:
        """Newton on the harmonic residual from A = the held harmonics (the first step, on the factors of the rest
        tangent, solves the linearised problem), GMRES on the AFT Jacobian with the block-diagonal mean-tangent
        preconditioner (refactorised after the first step and whenever GMRES needed > REFRESH_ITERATIONS), a
        residual-norm line search (halving down to MIN_STEP: then RuntimeError); converged when |R| <= newton_tolerance
        x the size of its terms (forces, eddy terms, loads, conductor currents) or at the rounding floor."""
        solver = self.solver
        log = active_log()
        newton_stream = IterationStream(
            f'{solver.name}/periodic_newton', solver.name, 'solving the periodic steady state (harmonic balance)',
            'Newton-Krylov: GMRES on the harmonic Jacobian, block-diagonal mean-reluctivity preconditioner',
            'relative residual |R| / |forces + eddy terms + loads|', tolerance=self.tolerance,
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
            floor = FIELD_ROUNDING * state.scale
            relative = state.norm / max(state.scale, 1e-300)
            if log is not None:
                log.add(newton_stream, iteration, relative)
            if relative <= self.tolerance or state.norm <= floor:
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

            def record(step, value, _log=log):
                if _log is not None:
                    _log.add(gmres_stream, step, value)

            direction, last_gmres, _ = gmres(
                lambda vector: packing.pack(self._jacobian(state, packing.unpack(vector))),
                lambda vector: packing.pack(self._precondition(packing.unpack(vector))),
                -packing.pack(state.residual), forcing, GMRES_MAX_ITERATIONS, record=record)
            self.counters['gmres_iterations'] += last_gmres
            change = packing.unpack(direction)
            step = 1.0
            trial = self._evaluate(state.unknowns + change)
            while trial.norm > (1.0 - RESIDUAL_DECREASE * step) * state.norm + floor and step > MIN_STEP:
                step *= 0.5
                self.counters['line_search_steps'] += 1
                trial = self._evaluate(state.unknowns + step * change)
            if trial.norm > state.norm + floor:
                self._release()
                raise RuntimeError(f'{solver._label()}: the harmonic-balance line search found no decrease down to '
                                   f'step {MIN_STEP:g} (residual norm {state.norm:.3g} -> {trial.norm:.3g}); raise '
                                   'highest_order or time_points')
            state = trial
        self._release()
        self.relative_residual = state.norm / max(state.scale, 1e-300)
        self._publish(state, iteration)
        labels = tuple(f't = {self._sample_time(number):.6g} s ({number} / {self.n_samples} of the period)'
                       for number in range(1, self.n_samples + 1))
        return PeriodicOutcome(labels, self.summary())

    # --- results -----------------------------------------------------------------------------------------------
    def _sample_time(self, number) -> float:
        return number * self.period / self.n_samples

    def _publish(self, state, iterations) -> None:
        """Harmonics of every result (coils, conductors, element fields, probes), period means (eddy loss, input
        power, stored energy), the core-loss windows and the harmonic_analysis tables."""
        solver = self.solver
        orders, slopes = self.orders, self.slopes
        A = state.A
        rates = slopes[:, None] * A
        self.A, self.rates = A, rates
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
            supplied += mean_product(reaction, rates[:, ids], orders)
        self.loss, self.supplied = depth * loss, depth * supplied
        self.stored = depth * float(state.energies.mean())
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
        self.results = {'iterations': iterations}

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
        energy [J], energy_balance_error = (input - eddy loss) x period (the harmonic truncation / aliasing),
        hysteresis_energy and numerical_dissipation 0; coil / conductor values of the shown sample; core-loss region
        totals; the harmonic_analysis scalars."""
        solver = self.solver
        if self.results is None:
            return {}
        factor = solver.window_mirror_factor
        values = {'hysteresis_energy': 0.0, 'eddy_energy': factor * self.loss * self.period,
                  'eddy_loss': factor * self.loss, 'input_energy': factor * self.supplied * self.period,
                  'magnetic_energy': factor * self.stored, 'numerical_dissipation': 0.0,
                  'energy_balance_error': factor * (self.supplied - self.loss) * self.period}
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
                f'{self.solver.window_mirror_factor * self.loss:.6g} W (period mean)')
