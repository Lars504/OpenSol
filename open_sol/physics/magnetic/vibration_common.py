"""VibrationStudies: the studies both magnetostrictive vibration solvers share (magnetostrictive_vibration on triangles,
magnetostrictive_vibration_3d on tetrahedra), written on the system vector x = [u (n_vector); A (n_potential)] of a
vibration_system / vibration_system3d system: one material law per distinct material tuple, the Newton loop of the
static bias, the linearised operator K(omega) about it, voltage-driven coils, coil impedances, the frequency_response
and stationary hooks and the shown state; the coil / probe records and choices. Host numpy / scipy."""
# Voltage-driven coils: V = R I + j omega m (l . A) of the unfolded coil (m mirror_factor, l linkage), I unknown and
# entering the A rows as I l. The currents are eliminated (_solve_harmonic): K [x0, Y] = [load, l_k] in one block solve
# on the factor K has anyway, then the small dense S I = V - j omega m l . A0, S = diag(R) + j omega m l^T Y. A bordered
# system would add rows dense over each coil, break the one CSR pattern its parts and refreshed factors share, and carry
# a zero diagonal at R = 0 that the 1 / sqrt|diag| row scaling cannot take.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from .vibration_system import LinearMagnetoelasticLaw, magnetostrictive_law

DISCRETIZATIONS = {'linear': 1, 'quadratic': 2}
COIL_DRIVES = ('current', 'voltage')     # small-signal drive of a coil (its DC bias is always a current)
SINGULAR_COILS = 1e-12          # the equilibrated coil equations are singular below this smallest singular value
LINE_SEARCH_HALVINGS = 10       # Newton step halvings before the bias solve gives up
# magnetostriction material values: any non-zero entry makes an element group magnetostrictive (law of Phase 2)
MAGNETOSTRICTION_ARRAYS = ('magnetostriction', 'lambda_100', 'lambda_111')
OPTIONAL_ARRAYS = ('saturation_polarization',) + MAGNETOSTRICTION_ARRAYS


@dataclass(eq=False)
class VibrationCoil:
    """A stranded coil: window element mask, turns, x-y (r-z) area [m^2], DC bias current and small-signal drive
    phasor (drive 'current': current [A]; 'voltage': voltage [V] behind the series resistance [Ohm], both of the
    unfolded coil, current unused), tone, the scalar-dof linkage vector g (int N turns / area dV: flux linkage = g . A,
    load = I g), mirror_factor (2 per model mirror plane it reaches: its image in series), the harmonic record of Z,
    Z_blocked, Z_motional and, voltage-driven, its position among the voltage-driven coils and the record of its
    solved current."""
    name: str
    elements: np.ndarray
    turns: float
    area: float
    current_bias: float
    current: complex
    tone: str
    drive: str = 'current'
    voltage: complex = 0j
    resistance: float = 0.0
    linkage: np.ndarray = None
    mirror_factor: float = 1.0
    record: HarmonicProbeRecord = None
    bias_flux_linkage: float = math.nan
    loop: int = None
    current_record: HarmonicProbeRecord = None

    @property
    def driven(self) -> bool:
        return (self.voltage if self.drive == 'voltage' else self.current) != 0.0


class VibrationStudies:
    """Mixin of both vibration solvers (module header). The class gives type_label / _label(), material_schema, domain,
    `system` (n_vector, n_potential, n_unknowns, elements, set_laws, residual, energy), linear_solver, the study
    settings (frequency, rayleigh_alpha, rayleigh_beta, nonlinear_tolerance, nonlinear_max_iterations,
    blocked_impedance), `tones` and permeability_names; `_reset_studies` at prepare; at finalize the held indices and
    values, the loads (bias, per tone), `_set_laws()` and the coil linkages; and the hooks _newton_system,
    _linearised_operator, _state_norms, _window_mirror_factor, _probe_value, _stationary_extras."""

    axisymmetric = False
    tones = ('all',)
    permeability_names = ('mu_dc_xx', 'mu_dc_yy')

    # --- set-up ----------------------------------------------------------------
    def _check_settings(self, positive=(), non_negative=()) -> None:
        """ValueError unless the (label, value) settings are finite and > 0 / >= 0."""
        for label, value in positive:
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'{self.type_label}: {label} must be finite and > 0, got {value!r}')
        for label, value in non_negative:
            if not (math.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f'{self.type_label}: {label} must be finite and >= 0, got {value!r}')

    def _reset_studies(self) -> None:
        """Nothing held, loaded or solved on self.system (prepare)."""
        n = self.system.n_unknowns
        self._held = np.zeros(n, dtype=bool)
        self._held_bias = np.zeros(n)
        self._held_ac = np.zeros((len(self.tones), n), dtype=np.complex128)
        self._load_bias = np.zeros(n)
        self._load_ac = np.zeros((len(self.tones), n), dtype=np.complex128)
        self.coils = []
        self._voltage_coils = []         # the coils of drive 'voltage' (VibrationCoil.loop indexes them)
        self.probes = []
        self.bias_probes = []
        self.selected_resonance = None
        self._bias = None                # converged bias system vector (host float64)
        self._stationary_solved = False
        self._operator = None            # (free, held, K_ff parts, K_fh parts) of _linearised_operator, with the bias
        self._factor = None
        self._blocked_factor = None
        self._shown = np.zeros(n, dtype=np.complex128)
        self._shown_omega = 0.0
        self._shown_label = None
        self._outputs = None
        self._finalized = False
        self.n_bias_solves = self.n_newton_iterations = self.n_harmonic_solves = 0
        self.runtime_warnings = []

    @property
    def _potential(self) -> slice:
        """The A part of a system vector."""
        return slice(self.system.n_vector, self.system.n_unknowns)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return {}

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary: the bias, then (frequency > 0) the first-order response at the frequency setting and the type's
        further products; probes recorded."""
        quasi_static_step(t, dt, not self._stationary_solved, self._stationary_solve, self._record_probes)

    def _coil_drive(self, name, turns, current, phase_deg, drive, voltage, resistance) -> tuple:
        """(current [A], source voltage [V] phasors, resistance [Ohm]) of a coil's small-signal drive: 'current'
        prescribes `current` (voltage and resistance unused), 'voltage' the source `voltage` in series with `resistance`
        (current unused)."""
        if drive not in COIL_DRIVES:
            raise ValueError(f"{self._label()}: coil '{name}': drive must be one of {', '.join(COIL_DRIVES)}, got "
                             f'{drive!r}')
        if not (math.isfinite(float(turns)) and float(turns) > 0.0):
            raise ValueError(f"{self._label()}: coil '{name}' needs turns > 0, got {turns!r}")
        phase = np.exp(1j * math.radians(float(phase_deg)))
        if drive == 'current':
            return complex(float(current) * phase), 0j, 0.0
        if not (math.isfinite(float(resistance)) and float(resistance) >= 0.0):
            raise ValueError(f"{self._label()}: coil '{name}' needs a finite resistance >= 0, got {resistance!r}")
        return 0j, complex(float(voltage) * phase), float(resistance)

    def _register_coil(self, coil):
        """Add a coil: its records and, voltage-driven, its loop index."""
        coil.record = HarmonicProbeRecord(('impedance', 'impedance_blocked', 'motional_impedance'), unit='Ohm',
                                          label=f'{coil.name} impedance')
        if coil.drive == 'voltage':
            coil.loop = len(self._voltage_coils)
            coil.current_record = HarmonicProbeRecord('current', unit='A', label=f'{coil.name} current')
            self._voltage_coils.append(coil)
        self.coils.append(coil)
        self._invalidate_bias()
        return coil

    # --- the hooks of the two solvers --------------------------------------------
    def _newton_system(self, x, loads, free) -> tuple:
        """(residual (n,), static tangent CSR of the free rows / columns) at a state x."""
        raise NotImplementedError

    def _linearised_operator(self, x) -> tuple:
        """(free indices, held indices, six K_ff parts, six K_fh parts) of the operator at the bias x, the parts in the
        order elastic, elastic x loss factor, coupling, magnetic, inertia, eddy (one pattern per tuple); the held
        indices must hold every one with a non-zero small-signal value."""
        raise NotImplementedError

    def _state_norms(self, x) -> tuple:
        """Sizes of the displacement and potential parts of a system vector (Newton convergence)."""
        raise NotImplementedError

    def _window_mirror_factor(self) -> float:
        raise NotImplementedError

    def _probe_value(self, x, omega, probe) -> complex:
        raise NotImplementedError

    def _bias_start(self) -> np.ndarray:
        """First Newton iterate of the bias: the held values, 0 elsewhere."""
        x = np.zeros(self.system.n_unknowns)
        x[self._held] = self._held_bias[self._held]
        return x

    def _stationary_extras(self) -> None:
        """What a stationary solve computes after the response (2D: the mixing products)."""

    # --- materials and records -----------------------------------------------------
    def materials_changed(self, names) -> None:
        if set(names) & (set(self.material_schema) | set(OPTIONAL_ARRAYS)):
            if self._finalized:
                self._set_laws()
            self._invalidate_bias()

    def work_counters(self) -> dict:
        return {'bias_solves': self.n_bias_solves, 'newton_iterations': self.n_newton_iterations,
                'harmonic_solves': self.n_harmonic_solves}

    def scalars(self) -> dict:
        """bias_energy [J] (the free energy int psi dV of the bias, x the mirror images; planar per thickness)."""
        if self._bias is None:
            return {}
        return {'bias_energy': self._bias_energy()}

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: the shown phasor (the bias stays live)."""
        return {'shown': self._shown.copy(), 'omega': self._shown_omega, 'label': self._shown_label}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self.selected_resonance = None
        self._show(state['shown'], state['omega'], state['label'])

    def _material_values(self, name) -> np.ndarray:
        """Host float64 per-element values of a material array (0 for an unallocated optional one)."""
        materials = self.domain.materials
        if name not in materials.property_names():
            return np.zeros(self.domain.mesh.n_elements)
        return np.asarray(to_host(materials.device_array(name)), dtype=np.float64).reshape(-1)

    def _set_laws(self) -> None:
        """One law per distinct material tuple of the window elements: LinearMagnetoelasticLaw where every
        magnetostriction value is 0, else vibration_system.magnetostrictive_law (isotropic: magnetostriction;
        cubic along the model axes: lambda_100 / lambda_111; axisymmetric refused, overridable)."""
        names = ('youngs_modulus', 'poisson_ratio', *self.permeability_names, 'saturation_polarization',
                 *MAGNETOSTRICTION_ARRAYS)
        columns = np.stack([self._material_values(name) for name in names], axis=1)
        elements = self.system.elements
        unique, inverse = np.unique(columns[elements], axis=0, return_inverse=True)
        laws = []
        for row in unique:
            values = dict(zip(names, (float(value) for value in row)))
            lambda_s, lambda_100, lambda_111 = (values[name] for name in MAGNETOSTRICTION_ARRAYS)
            permeabilities = [values[name] for name in self.permeability_names]
            if lambda_s == 0.0 and lambda_100 == 0.0 and lambda_111 == 0.0:
                laws.append(LinearMagnetoelasticLaw(values['youngs_modulus'], values['poisson_ratio'],
                                                    *permeabilities))
                continue
            if len(set(permeabilities)) > 1:
                raise ValueError(f"{self._label()}: a magnetostrictive material needs "
                                 f"{' = '.join(self.permeability_names)} (isotropic initial permeability), got "
                                 f"{' / '.join(map(str, permeabilities))}")
            if not values['youngs_modulus'] > 0.0:
                raise ValueError(f'{self._label()}: a magnetostrictive material needs youngs_modulus > 0')
            cubic = lambda_100 != 0.0 or lambda_111 != 0.0
            if cubic and lambda_s != 0.0:
                raise ValueError(f'{self._label()}: set either magnetostriction (isotropic) or lambda_100 / '
                                 '_111 (cubic), not both, in one material')
            if cubic and self.axisymmetric:
                model_check_of(self.domain).refuse(
                    f'{self._label()}: a cubic magnetostrictive crystal has no axisymmetric form (its axes do not turn '
                    'with phi): use the isotropic magnetostriction',
                    'the crystal axes follow r, z and phi around the ring: a radial texture, not one crystal')
            laws.append(magnetostrictive_law(
                values['youngs_modulus'], values['poisson_ratio'], values['mu_dc_xx'],
                values['saturation_polarization'], magnetostriction=None if cubic else lambda_s,
                magnetostriction_100=lambda_100 if cubic else None, magnetostriction_111=lambda_111 if cubic else None))
        index = np.full(self.domain.mesh.n_elements, -1, dtype=np.int64)
        index[elements] = inverse.reshape(-1)
        self.system.set_laws(laws, index)
        self._linear = all(getattr(law, 'linear', False) for law in laws)

    # --- bias ------------------------------------------------------------------
    def _invalidate_bias(self) -> None:
        self._bias = None
        self._operator = None
        self._stationary_solved = False

    def _scaled_norm(self, residual, scale) -> float:
        return float(np.linalg.norm(residual * scale))

    def solve_bias(self) -> str:
        """Newton on the static coupled problem (energy-consistent tangent, residual-norm line search on the
        diagonally scaled residual); converged when the u and A parts of the step are each <= nonlinear_tolerance x
        their state (a linear model: one solve); else refused, overridable (the last iterate). Builds the bias
        tangent. -> log text."""
        if not self._finalized:
            raise RuntimeError(f'{self._label()}: not finalized')
        started = time.perf_counter()
        system = self.system
        free = np.flatnonzero(~self._held)
        x = self._bias_start()
        loads = self._load_bias
        iterations, converged, reference = 0, False, None
        while iterations < self.nonlinear_max_iterations:
            residual, restricted = self._newton_system(x, loads, free)
            diagonal = np.abs(restricted.diagonal())
            if not np.all(diagonal > 0.0):
                raise ValueError(f'{self._label()}: the bias tangent has a zero diagonal entry (an unsupported or '
                                 'disconnected part)')
            scale = 1.0 / np.sqrt(diagonal)
            factor = self.linear_solver.factorize_host(restricted, real=True, symmetric=True, row_scale=scale,
                                                       scale_superlu=True)
            step = -np.real(factor.solve_host(residual[free]))
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
            iterations += 1
            if self._linear:
                x[free] += step
                converged = True
                break
            norm0 = self._scaled_norm(residual[free], scale)
            if reference is None:
                reference = norm0
            length, trial_norm = 1.0, norm0
            for _ in range(LINE_SEARCH_HALVINGS):
                trial = x.copy()
                trial[free] += length * step
                trial_norm = self._scaled_norm(system.residual(trial, loads)[free], scale)
                if norm0 == 0.0 or trial_norm <= (1.0 - 1e-4 * length) * norm0:
                    break
                length *= 0.5
            x[free] += length * step
            full_step = np.zeros(system.n_unknowns)
            full_step[free] = length * step
            # converged: each part's step small against its state, or the scaled residual small against the first
            if trial_norm <= self.nonlinear_tolerance * reference or all(
                    step_size <= self.nonlinear_tolerance * size
                    for step_size, size in zip(self._state_norms(full_step), self._state_norms(x))):
                converged = True
                break
        self.n_newton_iterations += iterations
        if not converged:
            message = (f'{self._label()}: the bias Newton loop did not converge in {iterations} iterations (raise '
                       'nonlinear_max_iterations, or lower the bias: the law may be near saturation)')
            if not np.isfinite(x).all():
                raise ValueError(f'{message}; its last iterate is not finite')
            model_check_of(self.domain).refuse(
                message, 'the last iterate is taken as the bias: vibrations, resonances, impedances and mixing '
                         'products are linearised about a state that is not in equilibrium',
                key=f'{self._label()}: bias Newton loop')
        self._bias = x
        self._operator = self._linearised_operator(x)
        self.n_bias_solves += 1
        self._outputs = None
        for coil in self.coils:
            coil.bias_flux_linkage = coil.mirror_factor * float(coil.linkage @ x[self._potential])
        return (f'bias: {iterations} Newton iteration(s), {free.size:,} free unknowns, '
                f'{time.perf_counter() - started:.3g} s')

    def _ensure_bias(self) -> None:
        if self._bias is None:
            self.solve_bias()

    # --- PrestressSolver (eigenfrequency / frequency_response call it after their background stage) ---
    prestressed = True

    def solve_static_state(self, with_loads):
        """The bias (every bias drive, whatever with_loads: the small-signal studies linearise about it)."""
        return self.solve_bias()

    def _bias_energy(self) -> float:
        return self.system.energy(self._bias) * self._window_mirror_factor()

    # --- harmonic solves -------------------------------------------------------
    def _operator_at(self, omega, part):
        """(K_ff, K_fh) of K(omega) restricted to the free rows (part 0) / free x held columns (part 1); omega = 0: the
        real static tangent (a loss factor is a property of vibration, not of a DC state)."""
        matrices = self._operator[2 + part]
        coefficients = (1.0 + 1j * omega * self.rayleigh_beta, 1j, 1.0, 1.0,
                        -omega * omega + 1j * omega * self.rayleigh_alpha, 1j * omega)
        if omega == 0.0:
            coefficients = (1.0, 0.0, 1.0, 1.0, 0.0, 0.0)
        return _combine(matrices, coefficients)

    def _solve_harmonic(self, omega, load, held_values, voltages=None, blocked=False):
        """(complex system vector, currents [A] of the voltage-driven coils) of K(omega) x = load + sum_k I_k l_k with x
        = held_values on the held indices and the coil equations of the source phasors voltages [V] (module header);
        voltages None: those coils open (I = 0). omega = 0: I = 0, the steady state of a loop with R > 0 and no DC
        source; at R = 0 the current of a static state is undetermined and taken as 0 too. blocked: u held at 0 (the
        magnetic block alone, for the blocked impedance)."""
        import scipy.sparse
        free, held = self._operator[0], self._operator[1]
        K_ff = self._operator_at(omega, 0)
        rhs = np.asarray(load, dtype=np.complex128)[free]
        if np.any(held_values[held] != 0.0):
            rhs = rhs - self._operator_at(omega, 1) @ held_values[held]
        keep = np.arange(free.size)
        if blocked:
            keep = np.flatnonzero(free >= self.system.n_vector)
            K_ff = K_ff[keep][:, keep].tocsr()
            rhs = rhs[keep]
        diagonal = np.abs(_combine(self._operator[2], (1.0, 0.0, 1.0, 1.0, omega * omega, 0.0)).diagonal())[keep]
        if not np.all(diagonal > 0.0):
            raise ValueError(f'{self._label()}: zero diagonal in the harmonic operator')
        scale = 1.0 / np.sqrt(diagonal)
        real = not np.iscomplexobj(K_ff.data) or not np.any(K_ff.data.imag)
        matrix = scipy.sparse.csr_matrix(K_ff.real) if real else K_ff
        previous = self._blocked_factor if blocked else self._factor
        factor = self.linear_solver.factorize_host(matrix, real=real, symmetric=True, row_scale=scale,
                                                   scale_superlu=True, previous=previous)
        if blocked:
            self._blocked_factor = factor
        else:
            self._factor = factor
        rhs = rhs.astype(np.complex128)
        unknowns = free[keep]
        currents = np.zeros(len(self._voltage_coils), dtype=np.complex128)
        x = np.array(held_values, dtype=np.complex128)
        if blocked:
            x[free[free < self.system.n_vector]] = 0.0
        if voltages is None or omega == 0.0 or not self._voltage_coils:
            x[unknowns] = np.asarray(factor.solve_host(rhs), dtype=np.complex128)
        else:
            linkages = self._linkage_columns(unknowns)
            solutions = np.asarray(factor.solve_host_block(np.column_stack([rhs, linkages])), dtype=np.complex128)
            x[unknowns] = solutions[:, 0]
            currents = self._loop_currents(omega, voltages, linkages, solutions[:, 1:], x)
            x[unknowns] += solutions[:, 1:] @ currents
        self.n_harmonic_solves += 1
        return x, currents

    def _linkage_columns(self, unknowns) -> np.ndarray:
        """(n, k) linkage vectors of the voltage-driven coils on the system indices `unknowns` (0 on the u rows)."""
        potential = unknowns - self.system.n_vector
        rows = np.flatnonzero(potential >= 0)
        columns = np.zeros((unknowns.size, len(self._voltage_coils)))
        for coil in self._voltage_coils:
            columns[rows, coil.loop] = coil.linkage[potential[rows]]
        return columns

    def _loop_currents(self, omega, voltages, linkages, responses, open_state) -> np.ndarray:
        """(k,) currents of the voltage-driven coils: S I = V - j omega m l . A of open_state (every such coil open),
        S = diag(R) + j omega m l^T Y, responses Y = K^-1 l. S is judged and solved scaled by the sizes its diagonal
        would have without cancellation; ValueError when it is singular."""
        coils = self._voltage_coils
        weights = omega * np.array([coil.mirror_factor for coil in coils])
        resistances = np.array([coil.resistance for coil in coils])
        sizes = resistances + weights * np.einsum('nk,nk->k', np.abs(linkages), np.abs(responses))
        names = ', '.join(f"'{coil.name}'" for coil in coils)
        message = (f'{self._label()}: V = R I + j omega (flux linkage) does not determine the currents of the '
                   f'voltage-driven coil(s) {names} at {omega / (2.0 * math.pi):.6g} Hz. A coil with resistance 0 '
                   'needs an impedance of its own: not A held over its whole section, not two such coils on the same '
                   'region, not a lossless series resonance. Set resistance > 0')
        if not np.all(sizes > 0.0):
            raise ValueError(message)
        scale = 1.0 / np.sqrt(sizes)
        matrix = np.diag(resistances) + 1j * weights[:, None] * (linkages.T @ responses)
        matrix = scale[:, None] * matrix * scale
        if not np.linalg.svd(matrix, compute_uv=False)[-1] > SINGULAR_COILS:
            raise ValueError(message)
        induced = np.array([self._coil_voltage(coil, open_state, omega) for coil in coils])
        return scale * np.linalg.solve(matrix, scale * (np.asarray(voltages) - induced))

    def _drive(self, tones):
        """(load, held values, source voltages of the voltage-driven coils) of the small-signal drives of the tones
        (indices into self.tones); a coil of another tone keeps its loop closed at V = 0."""
        voltages = np.array([coil.voltage if self.tones.index(coil.tone) in tones else 0j
                             for coil in self._voltage_coils], dtype=np.complex128)
        return (self._load_ac[list(tones)].sum(axis=0), self._held_ac[list(tones)].sum(axis=0), voltages)

    def _coil_voltage(self, coil, x, omega) -> complex:
        """Induced voltage j omega m l . A of the unfolded coil (no resistance: V_source = R I + this)."""
        return complex(1j * omega * coil.mirror_factor * (coil.linkage @ x[self._potential]))

    def solve_response(self, frequency) -> np.ndarray:
        """First-order response to every small-signal drive at frequency [Hz] (> 0): shown, probes and coil records
        (Z = induced voltage / I of the unfolded coil, Z_blocked with u held at 0 and the same coil currents, Z_motional
        = Z - Z_blocked; a voltage-driven coil with its solved I, also recorded): Z does not depend on the drive."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a small-signal solve needs a frequency > 0 Hz, got {frequency!r}')
        self._ensure_bias()
        omega = 2.0 * math.pi * frequency
        load, held, voltages = self._drive(range(len(self.tones)))
        x, loop_currents = self._solve_harmonic(omega, load, held, voltages)
        blocked = None
        if self.blocked_impedance and any(coil.driven for coil in self.coils):
            # the solved currents as loads: every coil carries the current of x, whatever drives it
            for coil in self._voltage_coils:
                load[self._potential] += loop_currents[coil.loop] * coil.linkage
            blocked, _ = self._solve_harmonic(omega, load, held, blocked=True)
        for coil in self.coils:
            current = coil.current if coil.loop is None else complex(loop_currents[coil.loop])
            if coil.current_record is not None:
                coil.current_record.record(frequency, current)
            if not coil.driven or current == 0.0:   # V = 0 through R: V_induced / I = -R, no property of the coil
                values = {name: complex(math.nan, math.nan) for name in coil.record.components}
            else:
                impedance = self._coil_voltage(coil, x, omega) / current
                blocked_impedance = (self._coil_voltage(coil, blocked, omega) / current if blocked is not None
                                     else complex(math.nan, math.nan))
                values = {'impedance': impedance, 'impedance_blocked': blocked_impedance,
                          'motional_impedance': impedance - blocked_impedance}
            coil.record.record(frequency, values)
        for probe in self.probes:
            probe.record.record(frequency, self._probe_value(x, omega, probe))
        self.selected_resonance = None
        self._show(x, omega, f'f = {frequency:.6g} Hz (small signal)')
        return x

    # --- FrequencyResponseSolver -------------------------------------------------
    def reset_frequency_response(self):
        for coil in self.coils:
            coil.record.clear()
            if coil.current_record is not None:
                coil.current_record.clear()
        for probe in self.probes:
            probe.record.clear()

    def solve_frequency_response(self, frequency):
        self.solve_response(frequency)

    # --- stationary ----------------------------------------------------------------
    def _stationary_solve(self) -> None:
        self.solve_bias()
        if self.frequency > 0.0:
            self.solve_response(self.frequency)
        else:
            self.selected_resonance = None
            self._show(np.zeros(self.system.n_unknowns, dtype=np.complex128), 0.0, 'bias (static)')
        self._stationary_extras()
        self._stationary_solved = True

    def _record_probes(self, time_value, replace_same_time) -> None:
        """Probes record per frequency (solve_response); nothing per time."""

    def _show(self, vector, omega, label) -> None:
        self._shown = np.asarray(vector, dtype=np.complex128)
        self._shown_omega = float(omega)
        self._shown_label = label
        self._outputs = None


def _combine(matrices, coefficients):
    """CSR sum c_k M_k of the restricted operator parts (one pattern: data arrays only, real when every c_k is)."""
    import scipy.sparse

    first = matrices[0]
    same = all((matrix.indices is first.indices and matrix.indptr is first.indptr)   # 3D: one shared pattern
               or (matrix.indices.size == first.indices.size and np.array_equal(matrix.indptr, first.indptr)
                   and np.array_equal(matrix.indices, first.indices)) for matrix in matrices[1:])
    complex_sum = any(np.iscomplexobj(value) and np.imag(value) != 0.0 for value in coefficients)
    dtype = np.complex128 if complex_sum else np.float64
    if not same:
        from ...fem.assembly import pattern_sum
        return pattern_sum([(coefficient if complex_sum else float(np.real(coefficient))) * matrix.astype(dtype)
                            for matrix, coefficient in zip(matrices, coefficients)])
    data = np.zeros(first.data.size, dtype=dtype)
    for matrix, coefficient in zip(matrices, coefficients):
        if coefficient != 0.0:
            data += (coefficient if complex_sum else float(np.real(coefficient))) * matrix.data
    return scipy.sparse.csr_matrix((data, first.indices, first.indptr), shape=first.shape)
