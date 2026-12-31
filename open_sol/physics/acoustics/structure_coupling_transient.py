"""Two-way acoustic-structure interaction in time: pressure_acoustics_transient (Newmark) with a solid_mechanics FEM
solid (feature structure_coupling of the transient type), one monolithic Newmark system of the solid displacements u
and the fluid pressures p; host numpy / scipy. Acoustics imports mechanics, never the reverse: the solid only carries
the hook transient_coupling (its step delegates to solid_step) and the public harmonic_parts() / show_dynamic_state()."""
# Equations (structure_coupling header for S, n out of the solid, w = 2 pi axisymmetric / 1 planar):
#   solid (whole-ring rows):  M_s u'' + K_s u + w S p = s(t) f_s          (traction -p n on the solid)
#   fluid (per-radian rows):  M_f p'' + C_f p' + K_f p - S^T u'' = f_f(t)  (int phi a_in ds, a_in = u'' . n)
# so M = [[M_s, 0], [-S^T, M_f]], C = diag(0, C_f), K = [[K_s, w S], [0, K_f]] (unsymmetric; the frequency-domain
# version x w / omega^2 on the fluid rows is the complex symmetric block of structure_coupling). Average-acceleration
# Newmark (beta 1/4, gamma 1/2) over the free unknowns of x = [u; p], the held ones (solid prescribed displacements x
# s(t), fluid held pressures) following the same kinematics from their exact initial rate and acceleration, as in
# solver_transient_fem: A = c0 M_FF + c3 C_FF + K_FF, one real LU per step size by the acoustics' 'linear' role
# (row-equilibrated |diag|^-1/2: the solid rows ~ E, the fluid rows ~ 1 / rho), the initial acceleration from one M_FF
# solve (M_FF block lower triangular, M_s and M_f positive definite).
# Stability: the undamped pencil K - omega^2 M has real omega^2 >= 0 and a full set of modes (it is the conservative
# coupled vibration problem: its x w / omega^2 row scaling is the real symmetric harmonic block at every real omega),
# and the trapezoidal rule is A-stable on every mode x'' + omega^2 x = 0, so the monolithic step is unconditionally
# stable without numerical damping (no staggering, no added-mass instability for light solids in heavy fluids); C_f
# (impedance walls) only dissipates. Phase error ~(omega dt)^2 / 12 per radian as in the fluid alone.
# The solid's loads f_s and prescribed displacements are amplitudes x the feature's signal s(t) (none: they must be
# 0); no mechanical loss factor, viscoelastic terms, PML, mixed formulation or column map (no time-domain form here).
# The acoustics' own energy tally does not hold for the coupled system (skipped with that reason).
import math
import time
from types import SimpleNamespace

import numpy as np

from .structure_coupling import StructureCoupling
from .solver_transient_fem import NEWMARK_BETA, NEWMARK_GAMMA, STEP_RTOL, SUBSTEP_RTOL

TIME_RTOL = 1e-9   # two times closer than this x the step size are the same time


class TransientStructureCoupling(StructureCoupling):
    """Runtime of a transient structure_coupling (module header): bound at the acoustics' finalize (the solid's
    transient_coupling hook), the monolithic operators built at the first step, stepped by whichever physics the
    study steps first (advance_to), the solid published at its own step."""

    hook = 'transient_coupling'

    def __init__(self, name, solid_name, members, physics, signal=None):
        super().__init__(name, solid_name, members, physics)
        self.signal = signal          # signals.Signal of the solid loads / prescribed displacements, or None
        self._operators = None        # dict of the built monolithic system
        self._newmark = None          # (dt, factor, A_FH)
        self._mass_factor = None
        self._state = None            # (x, v, a) over [u; p]
        self.time = 0.0
        self._solid_published = None  # time of the last solid publish
        self.n_steps = 0              # monolithic Newmark sub-steps
        self.n_factorizations = 0
        self.step_seconds = 0.0

    # --- lifecycle -------------------------------------------------------------
    def bind(self) -> None:
        super().bind()
        self.reset()

    def reset(self) -> None:
        """Back to t = 0: drop the operators, factors and state (rebuilt at the next step)."""
        self.release()
        self._operators = self._newmark = self._state = None
        self._solid_published = None
        self.time = 0.0

    def release(self) -> None:
        super().release()
        for attribute in ('_newmark', '_mass_factor'):
            held = getattr(self, attribute, None)
            factor = held[1] if isinstance(held, tuple) else held
            setattr(self, attribute, None)
            release = getattr(factor, 'release', None)
            if release is not None:
                release()

    # --- the two sides' entries ---------------------------------------------
    def solid_step(self, t, dt) -> None:
        """SolidMechanicsFEMPhysics.step hook: advance the coupled system to t + dt (a no-op when the fluid already
        did; dt inf: the flush, nothing to advance) and publish the solid there."""
        if dt is not None and math.isfinite(dt):
            self.advance_to(float(t) + float(dt))
        elif self._state is None:
            self._build()
        if self._solid_published is None or self._solid_published != self.time:
            self._publish_solid()

    def advance_to(self, t_end) -> None:
        """Monolithic Newmark sub-steps (at most the acoustics' dt_limit each) from the coupled time to t_end; the
        fluid probes record every sub-step."""
        if self._state is None:
            self._build()
        acoustics = self.acoustics
        span = float(t_end) - self.time
        limit = acoustics.dt_limit()
        if span <= TIME_RTOL * limit:
            return
        count = max(1, int(math.ceil(span / limit - SUBSTEP_RTOL)))
        sub_dt = span / count
        start = self.time
        for index in range(count):
            self._step(sub_dt)
            self.time = start + (index + 1) * sub_dt
            acoustics.time = self.time
            acoustics.n_substeps += 1
            acoustics._record_probes()

    # --- build -----------------------------------------------------------------
    def _solid_operators(self):
        """(load, free mask, held values, K_s, M_s) of the solid (harmonic_parts), refusing what has no time form."""
        load, operators, held_values, operator = self.solid.harmonic_parts()
        refusals = []
        if operators.column_map is not None or operators.pressure is not None:
            refusals.append('a column map (azimuthal axis ties) or the mixed u-p formulation')
        if operators.terms or operators.scale_terms:
            refusals.append('frequency-dependent (viscoelastic) moduli')
        if operators.loss is not None and operators.loss.count_nonzero():
            refusals.append('a mechanical loss factor (hysteretic: no time-domain form; set it 0)')
        if np.iscomplexobj(operator.data) or np.iscomplexobj(operators.mass.data):
            refusals.append('complex operators (an elastic PML)')
        if refusals:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' has {'; '.join(refusals)}: not coupled in "
                             'time')
        free = np.asarray(operators.free, dtype=bool)
        load = np.asarray(load, dtype=np.float64)
        held_values = np.asarray(held_values, dtype=np.float64)
        if self.signal is None and (np.any(load != 0.0) or np.any(held_values[~free] != 0.0)):
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' has loads or prescribed displacements "
                             'but the coupling has no solid drive signal: turn solid_drive on (they are amplitudes x '
                             'that signal) or remove them')
        return load, free, held_values, operator.tocsr(), operators.mass.tocsr()

    def _build(self) -> None:
        """The monolithic M, C, K, free / held sets, loads and the initial state at the acoustics' time (module
        header)."""
        import scipy.sparse
        acoustics = self.acoustics
        if acoustics.scheme != 'newmark':
            raise ValueError(f'{self._label()}: a structure coupling steps with the newmark scheme only')
        if acoustics._dirty or not acoustics._built:
            acoustics._build()
            acoustics._initialize(acoustics.time)
        load_s, solid_free, held_values, stiffness_s, mass_s = self._solid_operators()
        interface = self._interface_matrix(SimpleNamespace(global_ids=acoustics._ids))
        n_s, n_f = load_s.size, acoustics._n_active
        if interface.shape != (n_s, n_f):
            raise RuntimeError(f'{self._label()}: the interface is {interface.shape}, the unknowns ({n_s}, {n_f})')
        ring = 2.0 * math.pi if acoustics.axisymmetric else 1.0
        mass = scipy.sparse.bmat([[mass_s, None], [-interface.T, acoustics._mass]], format='csr')
        stiffness = scipy.sparse.bmat([[stiffness_s, ring * interface], [None, acoustics._stiffness]], format='csr')
        damping = None
        if acoustics._damping is not None:
            damping = scipy.sparse.block_diag((scipy.sparse.csr_matrix((n_s, n_s)), acoustics._damping), format='csr')
        held = np.concatenate([np.flatnonzero(~solid_free), n_s + acoustics._held]).astype(np.int64)
        free = np.concatenate([np.flatnonzero(solid_free), n_s + acoustics._free]).astype(np.int64)
        self._operators = {
            'mass': mass, 'stiffness': stiffness, 'damping': damping, 'free': free, 'held': held,
            'n_s': n_s, 'load_s': load_s, 'held_s': held_values[~solid_free], 'n_held_s': int(np.count_nonzero(
                ~solid_free)), 'mass_free_rows': mass[free], 'damping_free_rows': None if damping is None
            else damping[free], 'interface': interface, 'ring': ring, 'stiffness_s': stiffness_s, 'mass_s': mass_s}
        self._newmark = None
        self._expect_order(acoustics.linear_solver, np.flatnonzero(solid_free), acoustics._ids[acoustics._free])
        self._initial_state()
        acoustics._balance_broken = ('structure-coupled: the fluid energy alone is not conserved (it exchanges work '
                                     'with the solid)')

    def _held_values(self, t, order) -> np.ndarray:
        """Held unknowns at time t: solid prescribed displacements x s^(order)(t), the fluid held pressures."""
        ops = self._operators
        if self.signal is None:
            solid = np.zeros(ops['n_held_s'])
        else:
            solid = ops['held_s'] * float(self.signal.evaluate(t)[order])
        return np.concatenate([solid, self.acoustics._held_signal_values(t, order)])

    def _load(self, t) -> np.ndarray:
        """f(t) over [u; p]: s(t) f_s and the fluid loads."""
        ops = self._operators
        scale = 0.0 if self.signal is None else float(self.signal.evaluate(t)[0])
        return np.concatenate([scale * ops['load_s'], self.acoustics._load(t)])

    def _initial_state(self) -> None:
        """x = [0 (+ held u); the acoustics' p], v = [0; its v] (held: exact rates), a from M_FF a_F = f - K x - C v
        - M_FH a_H (one factor, skipped at rest) at the coupled time."""
        ops = self._operators
        acoustics = self.acoustics
        t0 = acoustics.time
        n_s = ops['n_s']
        free, held = ops['free'], ops['held']
        x = np.concatenate([np.zeros(n_s), acoustics._p])
        v = np.concatenate([np.zeros(n_s), acoustics._v])
        a = np.zeros(x.size)
        x[held], v[held], a[held] = (self._held_values(t0, order) for order in range(3))
        residual = self._load(t0) - ops['stiffness'] @ x - ops['mass'][:, held] @ a[held]
        if ops['damping'] is not None:
            residual -= ops['damping'] @ v
        if np.any(residual[free]):
            matrix = ops['mass'][free][:, free].tocsr()
            self._mass_factor = self.acoustics.linear_solver.factorize_host(
                matrix, real=True, symmetric=False, row_scale=_equilibration(matrix), scale_superlu=True)
            try:
                a[free] = self._mass_factor.solve_host(residual[free])
            finally:
                release = getattr(self._mass_factor, 'release', None)
                self._mass_factor = None
                if release is not None:
                    release()
        self._state = (x, v, a)
        self.time = t0
        self._write_fluid(x, v, a)

    def _newmark_factor(self, dt):
        """(dt, LU of A_FF, A_FH) of the Newmark matrix A = c0 M + c3 C + K, refreshed per step size (not named
        _factor: the base class keeps its harmonic factor in that attribute)."""
        kept = self._newmark
        if kept is not None and abs(dt - kept[0]) <= STEP_RTOL * kept[0]:
            return kept
        ops = self._operators
        c0, c3 = 1.0 / (NEWMARK_BETA * dt * dt), NEWMARK_GAMMA / (NEWMARK_BETA * dt)
        system = c0 * ops['mass'] + ops['stiffness']
        if ops['damping'] is not None:
            system = system + c3 * ops['damping']
        rows = system.tocsr()[ops['free']]
        block = rows[:, ops['free']].tocsr()
        started = time.perf_counter()
        factor = self.acoustics.linear_solver.factorize_host(
            block, real=True, symmetric=False, row_scale=_equilibration(block), scale_superlu=True,
            previous=None if kept is None else kept[1])
        self.step_seconds += time.perf_counter() - started
        self.n_factorizations += 1
        self._newmark = (dt, factor, rows[:, ops['held']].tocsr() if ops['held'].size else None)
        return self._newmark

    # --- stepping --------------------------------------------------------------
    def _step(self, dt) -> None:
        """One monolithic Newmark step of dt from the coupled time (module header)."""
        started = time.perf_counter()
        ops = self._operators
        _, factor, coupling = self._newmark_factor(dt)
        beta, gamma = NEWMARK_BETA, NEWMARK_GAMMA
        c0, c1, c2 = 1.0 / (beta * dt * dt), 1.0 / (beta * dt), 0.5 / beta - 1.0
        c3, c4, c5 = gamma / (beta * dt), gamma / beta - 1.0, dt * (0.5 * gamma / beta - 1.0)
        x, v, a = self._state
        free, held = ops['free'], ops['held']
        t_new = self.time + dt
        rhs = self._load(t_new)[free] + ops['mass_free_rows'] @ (c0 * x + c1 * v + c2 * a)
        if ops['damping_free_rows'] is not None:
            rhs += ops['damping_free_rows'] @ (c3 * x + c4 * v + c5 * a)
        x_new = np.empty_like(x)
        if held.size:
            x_new[held] = self._held_values(t_new, 0)
            rhs -= coupling @ x_new[held]
        x_new[free] = factor.solve_host(rhs)
        if not np.all(np.isfinite(x_new[free])):
            raise ValueError(f'{self._label()}: the coupled Newmark step at t = {t_new:.6g} s is not finite (a singular '
                             'system: a solid without supports and an enclosed fluid?)')
        a_new = c0 * (x_new - x) - c1 * v - c2 * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        acoustics = self.acoustics
        n_s = ops['n_s']
        acoustics._integral += 0.5 * dt * (x[n_s:] + x_new[n_s:])
        self._state = (x_new, v_new, a_new)
        self._write_fluid(x_new, v_new, a_new)
        acoustics._load_now = self._load(t_new)[n_s:]
        self.n_steps += 1
        self.step_seconds += time.perf_counter() - started

    def _write_fluid(self, x, v, a) -> None:
        n_s = self._operators['n_s']
        acoustics = self.acoustics
        acoustics._p, acoustics._v, acoustics._a = x[n_s:].copy(), v[n_s:].copy(), a[n_s:].copy()

    def _publish_solid(self) -> None:
        """The solid's displacement, load and dynamic residual M_s a + K_s u + w S p - f_s at the coupled time."""
        ops = self._operators
        x, _, a = self._state
        n_s = ops['n_s']
        u, p = x[:n_s], x[n_s:]
        scale = 0.0 if self.signal is None else float(self.signal.evaluate(self.time)[0])
        load = scale * ops['load_s']
        residual = ops['mass_s'] @ a[:n_s] + ops['stiffness_s'] @ u + ops['ring'] * (ops['interface'] @ p) - load
        self.solid.show_dynamic_state(u.reshape(-1, self.solid.system.components), load, residual, self.time)
        self._solid_published = self.time

    def counters(self) -> dict:
        return {'coupled_steps': self.n_steps, 'coupled_factorizations': self.n_factorizations,
                'coupled_seconds': self.step_seconds, 'interface_edges': self.n_interface_edges}


def _equilibration(matrix) -> np.ndarray:
    """|diag|^-1/2 row scale (zero diagonals: the smallest nonzero one)."""
    diagonal = np.abs(matrix.diagonal())
    positive = diagonal > 0.0
    if not positive.any():
        raise ValueError('the coupled system has a zero diagonal')
    diagonal[~positive] = diagonal[positive].min()
    return 1.0 / np.sqrt(diagonal)
