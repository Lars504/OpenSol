"""Solve schedules of the NLFD-chi channels: the undepleted rank-ordered cascade, the pump-depleted block Gauss-Seidel
fixed point with under-relaxation, Anderson acceleration and source continuation, and the
pump-depleted Newton-Krylov solve (stage 3b)."""
# Pump-depleted fixed point x -> G(x): x = the ChannelFieldStore vector (what the nonlinear sources read), G = one sweep
# solving every channel in solve order with the newest stored fields (Kerr operator terms updated before their channel),
# each solve captured into the store. Mixing (relaxation, Anderson) writes the store only, never a channel solution, and
# the loop stops right after a sweep: the final store and every channel solution come from that sweep.
# Newton-Krylov: root of F(x) = x - G_J(x), G_J = every channel solved from the same stored x (block Jacobi, the
# channels' own factors as left preconditioner). The sources are polynomials in E and conj(E), so F is real-linear
# differentiable only: GMRES runs in the real inner product Re <u, v> on the complex vectors (= GMRES on the real 2N
# system), J v = v - dG_J(x)[v] exact (sources.NewtonLinearization: one solve per channel with a tangent source), per
# channel scaled by 1 / ||G_k|| of the step's first evaluation (re-weighted once a channel 0 there has grown: generated
# channels from x = 0); Eisenstat-Walker forcing, Armijo backtracking on the scaled ||F||. Kerr stays in the rhs (no lagged operator term): every solve reuses the channel factor.
import bisect
import math
from dataclasses import dataclass

# Vectors are the run backend's (the store's module: cupy or numpy); every function takes the module of its inputs.
import numpy as np

from ...core.backend import array_module_of, to_host

_LSTSQ_RCOND = 1e-12   # Anderson least squares: singular values below this x the largest are dropped
# Anderson history (the (depth, N) ring buffers dX, dF): complex64 by default (AndersonMixer(single_history=True)).
# Error argument: the history only chooses the next trial iterate x+ = x + beta f - (dX + beta dF) gamma; the store,
# x, f = G(x) - x and the convergence test stay complex128, so rounding the differences (6e-8 relative) perturbs a step
# by ~6e-8 of its history correction (an inexact Anderson step): no floor on the attainable residual, hence no
# tolerance limit to refuse. The weighted Gram / rhs are summed in float64 from float32 chunks of ANDERSON_GRAM_CHUNK
# reals (a float32 Gram, the normal equations squaring the conditioning, would turn every singular value of dF below
# ~3e-4 of the largest into rounding noise), and the float32 history drops singular values of dF below 1e-5 of the
# largest (Gram rcond 1e-10, not 1e-12): the 6e-8 rounding then moves each kept one by <= 6e-3 relative. Checked
# against the complex128 history by (e) of nlfd_newton_tangent.
ANDERSON_HISTORY_DTYPE = np.complex64
ANDERSON_GRAM_CHUNK = 1 << 20
_SINGLE_LSTSQ_RCOND = 1e-10
ITERATION_METHODS = ('picard', 'newton')
GMRES_RESTART = 20           # Krylov vectors per GMRES cycle (each a store-sized device vector)
GMRES_MAX_ITERATIONS = 60    # Jacobian products per Newton step at most (each one solve per nonlinear channel)
NEWTON_BUFFERS = 12          # store-sized vectors of the Newton loop besides the Krylov basis (memory estimate)
# real_gmres(single_basis=True), the Newton steps: complex64 basis rows (half the GMRES_RESTART + 1 store vectors of
# the largest Newton buffer), projections by float32 GEMVs on a complex64 copy of the float64 work vector, which keeps
# its float64 subtraction and norm; apply gets complex128 rows. The Arnoldi relation then holds to ~1e-7 of |H| (fp32
# rows and coefficients), so the computed residual is trusted only above this tolerance (ValueError below): the
# Newton forcing term is raised to it. An inexact Newton step needs eta < 1 only and the float64 F decides
# convergence (||F|| still drops >= 1e6-fold per step near the root). The adjoint GMRES (tolerance = the iteration
# tolerance, 1e-8) keeps complex128.
GMRES_SINGLE_MIN_TOLERANCE = 1e-6
_FORCING_INITIAL, _FORCING_MAX, _FORCING_GAMMA = 0.1, 0.5, 0.9   # Eisenstat-Walker choice 2 (eta_0, eta_max, gamma)
_ARMIJO = 1e-4               # sufficient decrease of the scaled ||F|| per unit step length
_MAX_BACKTRACKS = 8          # step halvings before a step is taken anyway
# The Newton loop gives up (per continuation step; CascadeRecord.stop_reason) when over _STALL_STEPS steps
# (_FAILED_SEARCHES if no halving made the last ones better) and _STALL_MAPS evaluations or Jacobian products neither
# the largest channel change nor the scaled ||F|| fell below _STALL_SHARE of its best earlier value. The work counts
# because a Newton solve near a fold (a Kerr cavity just above its turning power) can rest 15 cheap steps before it
# leaves for the other branch; a stalled one takes up to 70 maps per step.
_STALL_STEPS, _STALL_MAPS, _STALL_SHARE = 8, 200, 0.9
_FAILED_SEARCHES = 3


@dataclass(frozen=True)
class CascadeRecord:
    """Summary of one nonlinear solve (study log / summary.json 'nonlinear_solve')."""
    mode: str                 # 'undepleted' | 'pump_depleted'
    order: tuple              # channel names in solve order
    channel_solves: int       # FDFD solves (each one back-substitution, a recycled GMRES or a factorisation)
    sweeps: int               # passes over the channels (undepleted: 1; newton: Newton steps incl. the last check)
    converged: bool = True
    residual: float = 0.0     # last max over channels ||x_new - x|| / ||x_new|| (undepleted: 0)
    tolerance: float = 0.0
    residual_history: tuple = ()
    continuation_steps: int = 1
    method: str = ''          # pump_depleted: 'picard' | 'newton' ('' undepleted)
    gmres_iterations: int = 0     # newton: Jacobian products summed over the steps
    backtracks: int = 0           # newton: step halvings of the line search
    stop_reason: str = ''         # not converged: why the iteration ended

    def unconverged_text(self) -> str:
        """What an unconverged solve says of itself, with the reason."""
        return (f'the pump-depleted solve did NOT converge (residual {self.residual:.2e} > tolerance '
                f'{self.tolerance:.1e}): {self.stop_reason}')

    def remedy(self) -> str:
        """What to try after an unconverged solve."""
        ramp = f'continuation_steps > {self.continuation_steps} (raises the sources gradually)'
        if self.method == 'newton':
            return f'try {ramp} or a lower drive (source amplitudes)'
        return f"try relaxation < 1, {ramp}, iteration_method 'newton', more max_iterations or a lower drive"


@dataclass(frozen=True)
class PumpDepletedSettings:
    """Iteration settings of coupling_mode 'pump_depleted' (ValueError on invalid values)."""
    tolerance: float = 1e-8
    max_iterations: int = 50
    relaxation: float = 1.0
    anderson_depth: int = 5
    continuation_steps: int = 1
    iteration_method: str = 'picard'

    def __post_init__(self):
        if self.iteration_method not in ITERATION_METHODS:
            raise ValueError(f"iteration_method must be one of {', '.join(ITERATION_METHODS)}, got "
                             f"{self.iteration_method!r}")
        if not (math.isfinite(self.tolerance) and self.tolerance > 0.0):
            raise ValueError(f'tolerance must be finite and > 0, got {self.tolerance!r}')
        if not (0.0 < self.relaxation <= 1.0):
            raise ValueError(f'relaxation must be in (0, 1], got {self.relaxation!r}')
        for name in ('max_iterations', 'continuation_steps'):
            if int(getattr(self, name)) != getattr(self, name) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be an integer >= 1, got {getattr(self, name)!r}')
        if int(self.anderson_depth) != self.anderson_depth or self.anderson_depth < 0:
            raise ValueError(f'anderson_depth must be an integer >= 0, got {self.anderson_depth!r}')


def solve_undepleted(channel_physics, channels, order, store, before_channel=None):
    """Solve every channel once in `order` (mixing.solve_order: sources rank below their targets), capturing each into
    `store`; before_channel(channel) runs before each solve (study progress; raising there cancels) -> CascadeRecord."""
    for index in order:
        if before_channel is not None:
            before_channel(channels[index])
        physics = channel_physics[index]
        physics.solve_harmonic(physics.omega)
        store.capture(index, physics)
    return CascadeRecord(mode='undepleted', order=tuple(channels[index].name for index in order),
                         channel_solves=len(order), sweeps=1)


class ScaledSource:
    """A linear channel source times `scale` (continuation ramp); every other attribute passes through."""

    def __init__(self, source, scale):
        self._source = source
        self.scale = float(scale)

    def __getattr__(self, name):
        return getattr(self._source, name)

    def add_to_rhs(self, rhs, physics, system):
        part = array_module_of(rhs).zeros_like(rhs)
        self._source.add_to_rhs(part, physics, system)
        part *= self.scale
        rhs += part

    def face_currents(self, physics, system):
        if not hasattr(self._source, 'face_currents'):
            return None, None
        return tuple(None if faces is None else self.scale * faces
                     for faces in self._source.face_currents(physics, system))


def _real_view(vector, dtype=np.complex128):
    """Real view (real, imaginary parts interleaved) of a contiguous complex128 vector (float64; dtype complex64: of a
    complex64 one, float32, the single GMRES basis): Re <u, v> = view dot; TypeError for any other dtype (a view of the
    wrong width would silently pair the wrong numbers)."""
    xp = array_module_of(vector)
    if vector.dtype != np.dtype(dtype):
        raise TypeError(f'store-vector algebra needs {np.dtype(dtype)} vectors, got {vector.dtype}')
    return vector.view(xp.float32 if np.dtype(dtype) == np.complex64 else xp.float64)


def block_norms(vectors, blocks):
    """[[||vector[block]|| per channel block] per complex128 store-layout vector] as host floats, one device -> host
    transfer for all of them."""
    if not vectors or not blocks:
        return [[] for _ in vectors]
    xp = array_module_of(vectors[0])
    squares = []
    for vector in vectors:
        real = _real_view(xp.ascontiguousarray(vector))
        for block in blocks:
            part = real[2 * block.start:2 * block.stop]
            squares.append(part @ part)
    host = to_host(xp.stack(squares))
    count = len(blocks)
    return [[math.sqrt(max(float(value), 0.0)) for value in host[start:start + count]]
            for start in range(0, len(host), count)]


def _relative_change(norms, differences):
    """max over channels differences_k / norms_k of host block norms (0 for a channel staying 0)."""
    ratios = [difference / size if size > 0.0 else (0.0 if difference == 0.0 else math.inf)
              for size, difference in zip(norms, differences)]
    return max(ratios) if ratios else 0.0


def channel_residual(change, values, blocks):
    """(max over channels ||change_k|| / ||values_k|| (0 for a channel staying 0), [||values_k||]) (one host sync)."""
    norms, differences = block_norms((values, change), blocks)
    return _relative_change(norms, differences), norms


def block_weights(norms):
    """Per-channel weights 1 / ||g_k||; a zero channel takes the largest of them (1 when every channel is 0), never 1
    itself: fields are ~1e8 V/m, so weight 1 would make a generated channel dominate every scaled norm."""
    weights = [1.0 / size for size in norms if size > 0.0]
    fallback = max(weights) if weights else 1.0
    return [1.0 / size if size > 0.0 else fallback for size in norms]


def _set_continuation_sources(channel_physics, originals, step, steps, nonlinear_types):
    """Every channel's linear sources scaled by step / steps (the originals at the last step)."""
    for physics, sources in zip(channel_physics, originals):
        physics.sources = sources if step == steps else [
            source if isinstance(source, nonlinear_types) else ScaledSource(source, step / steps)
            for source in sources]


class AndersonMixer:
    """Anderson acceleration (Walker-Ni form, depth m; 0 = relaxed Picard) of the store fixed point, least squares
    weighted per channel by 1 / ||g_k|| of the first sweep, relaxation beta: x+ = x + beta f - (dX + beta dF) gamma;
    single_history: the differences dX, dF in ANDERSON_HISTORY_DTYPE (its comment), else complex128."""

    def __init__(self, blocks, depth, relaxation, single_history=True):
        self.blocks = tuple(blocks)
        self.depth = int(depth)
        self.relaxation = float(relaxation)
        self.history_dtype = np.dtype(ANDERSON_HISTORY_DTYPE if single_history else np.complex128)
        self._x = self._f = self._x_previous = self._f_previous = None
        self._dx = self._df = None    # (depth, N) ring buffers of differences (history_dtype)
        self._count = self._next = 0
        self._weights = None

    def begin(self, values):
        """Copy the stored fields x before a sweep."""
        xp = array_module_of(values)
        if self._x is None:
            self._x = xp.empty_like(values)
        xp.copyto(self._x, values)

    def residual(self, values):
        """max over channels ||g_k - x_k|| / ||g_k|| of the swept fields g (0 for a channel staying 0); sets f."""
        xp = array_module_of(values)
        if self._f is None:
            self._f = xp.empty_like(values)
        xp.subtract(values, self._x, out=self._f)
        residual, norms = channel_residual(self._f, values, self.blocks)
        if self._weights is None:
            self._weights = block_weights(norms)
        return residual

    def update(self):
        """Next stored fields (new vector), or None to keep the swept fields (beta 1 without history)."""
        x, f = self._x, self._f
        xp = array_module_of(x)
        if self.depth > 0:
            if self._f_previous is not None:
                if self._df is None:
                    self._df = xp.empty((self.depth, x.size), dtype=self.history_dtype)
                    self._dx = xp.empty((self.depth, x.size), dtype=self.history_dtype)
                column = self._next % self.depth
                # complex128 differences, rounded on write into a complex64 history (same_kind)
                xp.subtract(f, self._f_previous, out=self._df[column])
                xp.subtract(x, self._x_previous, out=self._dx[column])
                self._next += 1
                self._count = min(self._count + 1, self.depth)
            # keep x, f as the previous pair; their old buffers take the next sweep's x, f
            self._x, self._x_previous = self._x_previous, x
            self._f, self._f_previous = self._f_previous, f
        if self._count == 0:
            return None if self.relaxation == 1.0 else x + self.relaxation * f
        df, dx = self._df[:self._count], self._dx[:self._count]
        # gamma is real: the history combination is two real GEMVs on the history's real views (no (depth, N)
        # temporary; gamma in the history's real type, so a float32 history is never copied to float64 by matmul,
        # its (2 N) float32 product subtracted into the float64 mix elementwise)
        real_dtype = _real_view(df, self.history_dtype).dtype
        gamma = xp.asarray(self._coefficients(df, f), dtype=real_dtype)
        mixed = xp.multiply(f, self.relaxation)
        mixed += x
        mixed_real = _real_view(mixed)
        mixed_real -= gamma @ _real_view(dx, self.history_dtype)
        mixed_real -= (self.relaxation * gamma) @ _real_view(df, self.history_dtype)
        return mixed

    def _coefficients(self, df, f):
        """Real gamma of min || W (f - dF^T gamma) || (host normal equations of Re <u, v>, blockwise weighted Gram from
        real-view GEMMs, one transfer): the map conjugates fields (only real-linear), so complex gamma would mix
        differences by phases it does not respect. A complex64 history: float64 sums over float64 copies of
        ANDERSON_GRAM_CHUNK-real column chunks, rcond _SINGLE_LSTSQ_RCOND (ANDERSON_HISTORY_DTYPE comment)."""
        xp = array_module_of(df)
        count = df.shape[0]
        single = self.history_dtype == np.complex64
        df_real, f_real = _real_view(df, self.history_dtype), _real_view(f)
        gram = xp.zeros((count, count), dtype=xp.float64)
        rhs = xp.zeros(count, dtype=xp.float64)
        for block, weight in zip(self.blocks, self._weights):
            if not single:
                part = slice(2 * block.start, 2 * block.stop)
                columns = df_real if len(self.blocks) == 1 else xp.ascontiguousarray(df_real[:, part])
                gram += (weight ** 2) * (columns @ columns.T)
                rhs += (weight ** 2) * (columns @ f_real[part])
                continue
            for start in range(2 * block.start, 2 * block.stop, ANDERSON_GRAM_CHUNK):
                part = slice(start, min(start + ANDERSON_GRAM_CHUNK, 2 * block.stop))
                columns = df_real[:, part].astype(xp.float64)   # (count, chunk) float64 copy
                gram += (weight ** 2) * (columns @ columns.T)
                rhs += (weight ** 2) * (columns @ f_real[part])
                del columns
        system = to_host(xp.concatenate((gram.ravel(), rhs)))
        return np.linalg.lstsq(system[:count * count].reshape(count, count), system[count * count:],
                               rcond=_SINGLE_LSTSQ_RCOND if single else _LSTSQ_RCOND)[0]


def solve_pump_depleted(channel_physics, channels, order, store, kerr_terms, settings, nonlinear_types,
                        before_channel=None, after_sweep=None):
    """Block Gauss-Seidel sweeps in `order` to the fixed point of every mixing term (store residual <= tolerance),
    per continuation step with the linear sources scaled by step / steps (warm-started); kerr_terms {index:
    KerrOperatorTerm} update before their channel's solve; channels record their monitors once at the end.
    before_channel(channel) before each solve, after_sweep(step, sweep, residual) after each sweep -> CascadeRecord;
    RuntimeError for non-finite fields."""
    originals = [list(physics.sources) for physics in channel_physics]
    history, solves, sweeps, residual, converged = [], 0, 0, math.inf, False
    steps = settings.continuation_steps
    try:
        for step in range(1, steps + 1):
            _set_continuation_sources(channel_physics, originals, step, steps, nonlinear_types)
            mixer = AndersonMixer(store.blocks, settings.anderson_depth, settings.relaxation)
            converged = False
            for sweep in range(1, settings.max_iterations + 1):
                mixer.begin(store.vector())
                for index in order:
                    if before_channel is not None:
                        before_channel(channels[index])
                    physics = channel_physics[index]
                    if index in kerr_terms:
                        kerr_terms[index].update(physics)
                    physics._solve(record_monitors=False)
                    store.capture(index, physics)
                    solves += 1
                sweeps += 1
                residual = mixer.residual(store.vector())
                history.append(residual)
                if after_sweep is not None:
                    after_sweep(step, sweep, residual)
                if not math.isfinite(residual):
                    raise RuntimeError(f'pump-depleted iteration: the channel fields became non-finite in sweep {sweep} '
                                       f'of continuation step {step}; lower the source amplitudes, set relaxation < 1 '
                                       'or use continuation_steps > 1')
                if residual <= settings.tolerance:
                    converged = True
                    break
                if sweep == settings.max_iterations:
                    break
                mixed = mixer.update()
                if mixed is not None:
                    store.write(mixed)
                del mixed
    finally:
        for physics, sources in zip(channel_physics, originals):
            physics.sources = sources
    for physics in channel_physics:
        physics.record_monitors()
    return CascadeRecord(mode='pump_depleted', order=tuple(channels[index].name for index in order),
                         channel_solves=solves, sweeps=sweeps, converged=converged, residual=float(residual),
                         tolerance=float(settings.tolerance), residual_history=tuple(float(value) for value in history),
                         continuation_steps=steps, method='picard',
                         stop_reason='' if converged else _limit_text('sweeps', settings.max_iterations))


def _limit_text(unit, limit):
    return f'the limit of {limit} {unit} (max_iterations) was reached'


def _real_dot(first, second):
    """Re <first, second> of two complex128 vectors (host float; real-view dot)."""
    xp = array_module_of(first)
    return float(_real_view(xp.ascontiguousarray(first)) @ _real_view(xp.ascontiguousarray(second)))


def real_gmres(apply, rhs, relative_tolerance, restart=GMRES_RESTART, max_iterations=GMRES_MAX_ITERATIONS,
               rhs_norm=None, single_basis=False):
    """Restarted GMRES from 0 for a real-linear `apply` (complex128 vectors of the rhs' module, real inner product Re
    <u, v> = dots of the real views, real Hessenberg; classical Gram-Schmidt twice, one host transfer per column;
    rhs_norm = sqrt Re <rhs, rhs> when the caller has it, else one sync; single_basis: complex64 basis rows,
    relative_tolerance >= GMRES_SINGLE_MIN_TOLERANCE, else ValueError) -> (solution, products, relative residual)."""
    xp = array_module_of(rhs)
    if single_basis and not relative_tolerance >= GMRES_SINGLE_MIN_TOLERANCE:
        raise ValueError(f'real_gmres: a complex64 basis needs a relative tolerance >= {GMRES_SINGLE_MIN_TOLERANCE:g}, '
                         f'got {relative_tolerance!r}')
    if rhs_norm is None:
        rhs_norm = math.sqrt(max(_real_dot(rhs, rhs), 0.0))
    rhs_norm = float(rhs_norm)
    solution = xp.zeros_like(rhs)
    if rhs_norm == 0.0:
        return solution, 0, 0.0
    basis_dtype = np.dtype(np.complex64 if single_basis else np.complex128)
    basis = xp.empty((restart + 1, rhs.size), dtype=basis_dtype)
    # (restart + 1, 2 N): Re <v_i, w> = basis_real[i] . w_real; float32 rows meet only float32 operands (a float64
    # operand would make matmul copy the rows to float64)
    basis_real = _real_view(basis, basis_dtype)
    coefficient_dtype = basis_real.dtype
    residual_vector, products, relative = rhs, 0, 1.0
    while products < max_iterations:
        # the first cycle starts from the rhs (its norm known); a restart measures its Arnoldi residual vector
        beta = rhs_norm if residual_vector is rhs else math.sqrt(max(_real_dot(residual_vector, residual_vector), 0.0))
        xp.multiply(residual_vector, 1.0 / beta, out=basis[0])   # complex64 rows: cast on write (same_kind)
        hessenberg = np.zeros((restart + 1, restart))
        columns, finished, least_squares = 0, False, np.zeros(0)
        for column in range(restart):
            row = basis[column] if not single_basis else basis[column].astype(np.complex128)
            work = xp.ascontiguousarray(apply(row), dtype=xp.complex128)
            del row
            products += 1
            work_real = _real_view(work)
            projections = None
            for _ in range(2):   # CGS2: re-orthogonalise once (row-major basis: GEMVs without transpose copies)
                # single: the projection reads a complex64 copy of w, the subtraction stays float64 (mixed elementwise)
                operand = work_real if not single_basis else work.astype(np.complex64).view(coefficient_dtype)
                projection = basis_real[:column + 1] @ operand   # Re <v_i, w>
                del operand
                work_real -= projection @ basis_real[:column + 1]
                projections = projection if projections is None else projections + projection
            if single_basis:
                projections = projections.astype(np.float64)
            coefficients = to_host(xp.concatenate((projections, xp.reshape(work_real @ work_real, (1,)))))
            hessenberg[:column + 1, column] = coefficients[:-1]
            norm = math.sqrt(max(float(coefficients[-1]), 0.0))
            hessenberg[column + 1, column] = norm
            columns = column + 1
            target = np.zeros(columns + 1)
            target[0] = beta
            least_squares = np.linalg.lstsq(hessenberg[:columns + 1, :columns], target, rcond=None)[0]
            remainder = target - hessenberg[:columns + 1, :columns] @ least_squares
            relative = float(np.linalg.norm(remainder)) / rhs_norm
            finished = relative <= relative_tolerance or norm <= 1e-14 * beta or products >= max_iterations
            if finished:
                break
            xp.multiply(work, 1.0 / norm, out=basis[column + 1])
            del work, work_real
        # real coefficients: real GEMVs on the real views (no complex cast of y; single: float32 y, the float32 step
        # added into the float64 solution elementwise)
        solution_real = _real_view(solution)
        solution_real += xp.asarray(least_squares, dtype=coefficient_dtype) @ basis_real[:columns]
        del solution_real
        if finished:
            break
        # restart: r = V_{m+1} (beta e1 - H y) (Arnoldi relation, no extra product)
        residual_real = xp.asarray(remainder, dtype=coefficient_dtype) @ basis_real[:columns + 1]
        residual_vector = residual_real.astype(np.float64, copy=False).view(xp.complex128)
        del residual_real
    return solution, products, relative


def _scale_blocks(vector, blocks, factors):
    """vector[block] *= factor per channel block, in place; returns vector."""
    for block, factor in zip(blocks, factors):
        vector[block] *= factor
    return vector


def _weighted_norm(sizes, weights):
    """sqrt(sum_k w_k^2 ||v_k||^2) of host block norms ||v_k||."""
    return math.sqrt(sum((weight * size) ** 2 for size, weight in zip(sizes, weights)))


def _forcing(previous, norm, previous_norm, tolerance):
    """Eisenstat-Walker choice 2 forcing term with its safeguards and the oversolving floor 0.5 tol / ||F||."""
    if previous_norm is None:
        eta = _FORCING_INITIAL
    else:
        eta = _FORCING_GAMMA * (norm / previous_norm) ** 2
        safeguard = _FORCING_GAMMA * previous ** 2
        if safeguard > 0.1:
            eta = max(eta, safeguard)
    eta = min(_FORCING_MAX, eta)
    return min(_FORCING_MAX, max(eta, 0.5 * tolerance / norm)) if norm > 0.0 else eta


class _StallTest:
    """Gives up on a Newton iteration that gets nowhere (_STALL_STEPS): reason(residual, maps) before each step, maps =
    evaluations + Jacobian products so far -> '' or why; taken(ratio, improved) after it: ratio = scaled ||F_k+1|| /
    ||F_k|| in one set of weights."""

    def __init__(self):
        self.residuals, self.norms = [], [1.0]   # ||F_k|| / ||F_0|| from the ratios: free of the re-weighting
        self.maps, self.failed_searches = [], 0

    def taken(self, ratio, improved):
        self.norms.append(self.norms[-1] * ratio)
        self.failed_searches = 0 if improved else self.failed_searches + 1

    def reason(self, residual, maps):
        self.residuals.append(residual)
        self.maps.append(maps)
        failing = self.failed_searches >= _FAILED_SEARCHES
        earlier = min(bisect.bisect_right(self.maps, maps - _STALL_MAPS),   # entries of at least _STALL_MAPS ago
                      len(self.residuals) - (_FAILED_SEARCHES if failing else _STALL_STEPS))
        if earlier < 1 or any(min(values[earlier:]) <= _STALL_SHARE * min(values[:earlier])
                              for values in (self.residuals, self.norms)):
            return ''
        recent = f'over the last {len(self.residuals) - earlier} Newton steps'
        return f'the residual has not fallen {recent}' + (
            f', the last {self.failed_searches} of them even halved {_MAX_BACKTRACKS} times' if failing else '')


class ChannelMap:
    """The block-Jacobi map G_J of the channels (all solved from one stored x) and its exact Jacobian products, shared
    by solve_newton_krylov and the source power sweeps (continuation.py); solves = channel solves so far.
    before_channel(channel) runs before each solve (study progress; raising there cancels)."""

    def __init__(self, channel_physics, channels, order, store, linearization, before_channel=None):
        self.channel_physics = channel_physics
        self.channels = channels
        self.order = order
        self.store = store
        self.linearization = linearization
        self.before_channel = before_channel
        self.solves = 0

    def solve_channel(self, index):
        if self.before_channel is not None:
            self.before_channel(self.channels[index])
        self.channel_physics[index]._solve(record_monitors=False)
        self.solves += 1

    def evaluate(self, x, out):
        """out = G_J(x): the store takes x, every channel is solved from it (channel solutions = G_J(x))."""
        self.store.write(x)
        for index in self.order:
            self.solve_channel(index)
            self.store.read(index, self.channel_physics[index], out)

    def solve_sources(self, index, sources, out):
        """Channel `index` solved with `sources` in place of its own, read into its block of the store-layout `out`."""
        physics = self.channel_physics[index]
        own_sources = physics.sources
        physics.sources = sources
        try:
            self.solve_channel(index)
            # read before restoring: hz face_fields adds the face currents of physics.sources at read time
            self.store.read(index, physics, out)
        finally:
            physics.sources = own_sources

    def jacobian_product(self, tangent):
        """J v = v - dG_J(x)[v] at the stored x (one solve per channel with an applied phasor)."""
        context = self.linearization.tangent_context(tangent)
        product = tangent.copy()
        derivative = self.store.xp.empty_like(tangent)
        blocks = self.store.blocks
        for index in self.order:
            source = self.linearization.source(index, context)
            if source is None:
                continue
            self.solve_sources(index, [source], derivative)
            product[blocks[index]] -= derivative[blocks[index]]
            del source
        return product


def solve_newton_krylov(channel_physics, channels, order, store, linearization, settings, nonlinear_types,
                        before_channel=None, after_sweep=None):
    """Newton-Krylov root of x = G_J(x) per continuation step (warm-started): GMRES on J d = G_J(x) - x preconditioned
    by the channel factors, Armijo backtracking; stops when max over channels ||G_k - x_k|| / ||G_k|| <= tolerance, or
    unconverged after max_iterations steps or a stall (_StallTest; the next continuation step still tries: it may lie
    beyond a fold), then the store takes G_J(x) (store and channel solutions agree) and the monitors record once.
    before_channel / after_sweep(step, newton step, residual) as solve_pump_depleted -> CascadeRecord; RuntimeError
    when non-finite."""
    originals = [list(physics.sources) for physics in channel_physics]
    blocks = store.blocks
    channel_map = ChannelMap(channel_physics, channels, order, store, linearization, before_channel)
    evaluate, jacobian_product = channel_map.evaluate, channel_map.jacobian_product
    history, sweeps, products, backtracks, residual, converged = [], 0, 0, 0, math.inf, False
    steps = settings.continuation_steps

    try:
        for step in range(1, steps + 1):
            _set_continuation_sources(channel_physics, originals, step, steps, nonlinear_types)
            x = store.vector().copy()
            values = store.xp.empty_like(x)
            evaluate(x, values)
            update = values - x                                  # G_J(x) - x = -F(x)
            # one transfer per evaluation: the block norms of G_J(x) and of the update give the residual and ||F||
            norms, update_norms = block_norms((values, update), blocks)
            residual = _relative_change(norms, update_norms)
            weights = block_weights(norms)
            zero_channels = [size == 0.0 for size in norms]
            norm, previous_norm, eta = _weighted_norm(update_norms, weights), None, _FORCING_INITIAL
            converged, stop_reason, stall = False, '', _StallTest()
            for newton_step in range(1, settings.max_iterations + 1):
                sweeps += 1
                history.append(residual)
                if after_sweep is not None:
                    after_sweep(step, newton_step, residual)
                if not math.isfinite(residual):
                    raise RuntimeError(f'Newton-Krylov iteration: the channel fields became non-finite in Newton step '
                                       f'{newton_step} of continuation step {step}; lower the source amplitudes or use '
                                       'continuation_steps > 1')
                converged = residual <= settings.tolerance
                if converged:
                    break
                stop_reason = stall.reason(residual, sweeps + backtracks + products)
                if not stop_reason and newton_step == settings.max_iterations:
                    stop_reason = _limit_text('Newton steps', settings.max_iterations)
                if stop_reason:
                    break
                if any(zero and size > 0.0 for zero, size in zip(zero_channels, norms)):
                    # a channel 0 at the first evaluation (a generated channel from x = 0) has grown: re-weight by the
                    # current sizes, keeping the forcing ratio ||F_k|| / ||F_k-1|| of the old weights
                    ratio = norm / previous_norm
                    weights = block_weights(norms)
                    zero_channels = [size == 0.0 for size in norms]
                    norm = _weighted_norm(update_norms, weights)
                    previous_norm = norm / ratio
                eta = _forcing(eta, norm, previous_norm, settings.tolerance)
                inverse = [1.0 / weight for weight in weights]

                def scaled_product(scaled):
                    return _scale_blocks(jacobian_product(_scale_blocks(scaled.copy(), blocks, inverse)), blocks,
                                         weights)

                # complex64 Krylov basis (GMRES_SINGLE_MIN_TOLERANCE): the forcing term raised to its floor
                scaled_step, step_products, _ = real_gmres(scaled_product,
                                                           _scale_blocks(update.copy(), blocks, weights),
                                                           max(eta, GMRES_SINGLE_MIN_TOLERANCE), rhs_norm=norm,
                                                           single_basis=True)   # ||W update|| = the scaled ||F||
                products += step_products
                direction = _scale_blocks(scaled_step, blocks, inverse)
                del scaled_step
                length = 1.0
                for attempt in range(_MAX_BACKTRACKS + 1):
                    trial = x + length * direction
                    evaluate(trial, values)
                    trial_update = values - trial
                    trial_norms, trial_update_norms = block_norms((values, trial_update), blocks)
                    trial_norm = _weighted_norm(trial_update_norms, weights)
                    if trial_norm <= (1.0 - _ARMIJO * length) * norm or attempt == _MAX_BACKTRACKS:
                        break
                    backtracks += 1
                    length *= 0.5
                    del trial, trial_update
                stall.taken(trial_norm / norm, trial_norm <= (1.0 - _ARMIJO * length) * norm)
                previous_norm, norm = norm, trial_norm
                x, update = trial, trial_update   # noqa: F821 (the accepted attempt breaks before the del)
                # the accepted evaluation's norms are the next step's residual (values holds G_J(trial))
                norms, update_norms = trial_norms, trial_update_norms
                residual = _relative_change(norms, update_norms)
                del direction
            for index in order:   # the store takes G_J(x): every channel solution comes from the last evaluation
                store.capture(index, channel_physics[index])
            del x, values, update
    finally:
        for physics, sources in zip(channel_physics, originals):
            physics.sources = sources
    for physics in channel_physics:
        physics.record_monitors()
    return CascadeRecord(mode='pump_depleted', order=tuple(channels[index].name for index in order),
                         channel_solves=channel_map.solves, sweeps=sweeps, converged=converged,
                         residual=float(residual), tolerance=float(settings.tolerance),
                         residual_history=tuple(float(value) for value in history), continuation_steps=steps,
                         method='newton', gmres_iterations=products, backtracks=backtracks, stop_reason=stop_reason)
