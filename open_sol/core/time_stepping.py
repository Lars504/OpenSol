"""Shared implicit time stepping of the field and circuit solvers (numpy only): scheme names, the BDF / TR-BDF2 stage
coefficients of the charge (flux) form F(x, t) + dQ(x)/dt = 0, local-error estimates with their weighted norm, and
StepController, the adaptive step-size controller (lands on breakpoints without slivers, rejects on the error norm,
shrinks after a Newton failure, restarts by backward Euler after a kink)."""
# Stage form: every implicit stage solves F(x) + c Q(x) + h = 0 at its stage time, the time derivative there being
# D(Q) = c Q + h (c [1/s]; h a weighted sum of history charges and, for the trapezoidal stage, of the rate at t_n):
#   backward Euler       c = 1 / dt,                          h = -Q_n / dt
#   BDF2 (w = dt/dt_prev) c = (1 + 2 w) / ((1 + w) dt),        h = (-(1 + w) Q_n + w^2 / (1 + w) Q_n-1) / dt
#   TR-BDF2 (gamma = 2 - sqrt 2), stage 1 (trapezoidal to t_g = t_n + gamma dt):
#                        c = 2 / (gamma dt),                   h = -c Q_n - Q'_n
#   stage 2 (BDF2 on t_n, t_g, t_n+1):
#                        c = (2 - gamma) / ((1 - gamma) dt),   h = (-Q_g / (gamma (1 - gamma)) + (1 - gamma) Q_n / gamma) / dt
# The same formulas as physics/semiconductor/transient.py (which keeps its own copy inside TransientIntegrator).
# Local error (of whatever the caller measures: charges, states): BDF1 dt^2 [x_n+1, x_n, x_n-1], BDF2
# (1 + w)^2 / (w (1 + 2 w)) dt^3 [x_n+1, ..., x_n-2] (divided differences; = 2/9 dt^3 x''' at w = 1), TR-BDF2
# 2 k dt (Q'_n / gamma - Q'_g / (gamma (1 - gamma)) + Q'_n+1 / (1 - gamma)) (Bank et al. 1985), with
# k = (-3 gamma^2 + 4 gamma - 2) / (12 (2 - gamma)).
import math

import numpy as np

BDF_SCHEMES = ('backward_euler', 'bdf2')        # single-stage schemes of bdf_coefficients (the magnetic solvers')
TIME_SCHEMES = BDF_SCHEMES + ('tr_bdf2',)       # every scheme of the stage form (the circuit engine's)
SCHEME_ORDER = {'backward_euler': 1, 'bdf2': 2, 'tr_bdf2': 2}
TR_GAMMA = 2.0 - math.sqrt(2.0)                 # TR-BDF2 stage fraction (L-stable, equal Jacobian scale per stage)
TR_ERROR_CONSTANT = (-3.0 * TR_GAMMA ** 2 + 4.0 * TR_GAMMA - 2.0) / (12.0 * (2.0 - TR_GAMMA))
BDF2_STABLE_RATIO = 1.0 + math.sqrt(2.0)        # variable-step BDF2 is zero-stable for step ratios below this

SAFETY = 0.9                 # factor of the error-based step proposal
GROWTH_LIMIT = 2.0           # largest step growth per accepted step
STRETCH = 0.1                # a step may lengthen by this fraction to land on its target (no sliver behind it)
RATIO_LIMIT = GROWTH_LIMIT * (1.0 + STRETCH)    # hard cap of dt / dt_prev of a BDF2 step (< BDF2_STABLE_RATIO)
REJECT_FLOOR = 0.1           # smallest shrink factor of an error rejection
NEWTON_SHRINK = 0.25         # step factor after a Newton failure
RESTART_FRACTION = 0.1       # adaptive: the step after a restart is this fraction of the controller's proposal
INITIAL_FRACTION = 1e-3      # adaptive, no initial_step: the first step is this fraction of min(max_step, span)
MIN_STEP_FRACTION = 1e-9     # default min_step: this fraction of max_step
LAND_FRACTION = 1e-9         # times closer than this fraction of max(|t|, min_step) count as equal

assert RATIO_LIMIT < BDF2_STABLE_RATIO


# --- stage coefficients ----------------------------------------------------------------------------------------------

def bdf_coefficients(dt, dt_previous, scheme) -> tuple:
    """(c0, w_n, w_previous) of dA/dt ~ (c0 a_n+1 - w_n a_n - w_previous a_n-1) / dt: backward Euler (1, 1, 0) for
    'backward_euler' or without a previous step (dt_previous None), else variable-step BDF2 with r = dt / dt_previous:
    ((1 + 2 r) / (1 + r), 1 + r, -r^2 / (1 + r)). scheme one of BDF_SCHEMES (ValueError otherwise, 'tr_bdf2' too:
    its stages come from tr_bdf2_stages)."""
    if scheme not in BDF_SCHEMES:
        raise ValueError(f'time_scheme must be one of {BDF_SCHEMES}, got {scheme!r}')
    if scheme == 'backward_euler' or dt_previous is None:
        return 1.0, 1.0, 0.0
    ratio = dt / dt_previous
    return (1.0 + 2.0 * ratio) / (1.0 + ratio), 1.0 + ratio, -ratio * ratio / (1.0 + ratio)


def bdf_stage(dt, dt_previous, scheme) -> tuple:
    """(c, w_n, w_previous) of the stage form of one BDF step to t_n + dt: solve F(x) + c Q(x) + h = 0 with
    h = w_n Q_n + w_previous Q_n-1 (c, weights in 1/s; backward Euler for dt_previous None: w_previous 0). The
    bdf_coefficients divided by dt, history signs folded in."""
    c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, scheme)
    return c0 / dt, -weight / dt, -weight_previous / dt


def tr_stage(dt) -> tuple:
    """(t_fraction, c, w_n, w_rate) of the trapezoidal first TR-BDF2 stage to t_n + gamma dt (t_fraction = TR_GAMMA):
    h = w_n Q_n + w_rate Q'_n, Q'_n = D(Q) of the step that reached t_n (c Q + h there)."""
    c = 2.0 / (TR_GAMMA * dt)
    return TR_GAMMA, c, -c, -1.0


def tr_bdf2_stage(dt) -> tuple:
    """(c, w_g, w_n) of the BDF2 second TR-BDF2 stage to t_n + dt: h = w_g Q_g + w_n Q_n (Q_g the first stage's
    charges at t_n + gamma dt)."""
    gamma = TR_GAMMA
    return ((2.0 - gamma) / ((1.0 - gamma) * dt), -1.0 / (gamma * (1.0 - gamma) * dt), (1.0 - gamma) / (gamma * dt))


# --- local error -----------------------------------------------------------------------------------------------------

def divided_difference(times, values):
    """Newton divided difference [x_0, ..., x_k] of k + 1 points (times distinct, values arrays or scalars of equal
    shape); x^(k) / k! for smooth x."""
    if len(times) != len(values) or len(times) < 1:
        raise ValueError(f'divided_difference: {len(times)} times for {len(values)} values')
    table = [np.asarray(value, dtype=np.float64) for value in values]
    for level in range(1, len(times)):
        table = [(table[i] - table[i + 1]) / (times[i] - times[i + level]) for i in range(len(table) - 1)]
    return table[0]


def bdf_local_error(order, times, values):
    """Signed local-error estimate of the newest of `values` (arrays at `times`, NEWEST FIRST: t_n+1, t_n, t_n-1,
    t_n-2; only points since the last restart). order 1 (backward Euler): dt^2 [x_n+1, x_n, x_n-1] with three points,
    the pessimistic x_n+1 - x_n with two. order 2 (variable BDF2, w = dt / dt_prev): (1 + w)^2 / (w (1 + 2 w))
    dt^3 [x_n+1, ..., x_n-2] with four points, the order-1 estimate with fewer (conservative)."""
    if order not in (1, 2):
        raise ValueError(f'bdf_local_error: order must be 1 or 2, got {order}')
    count = len(times)
    if count != len(values) or count < 2:
        raise ValueError(f'bdf_local_error needs >= 2 points (newest first), got {count} times, {len(values)} values')
    dt = times[0] - times[1]
    if order == 2 and count >= 4:
        omega = dt / (times[1] - times[2])
        constant = (1.0 + omega) ** 2 / (omega * (1.0 + 2.0 * omega))
        return constant * dt ** 3 * divided_difference(times[:4], values[:4])
    if count >= 3:
        return dt * dt * divided_difference(times[:3], values[:3])
    return np.asarray(values[0], dtype=np.float64) - np.asarray(values[1], dtype=np.float64)


def tr_bdf2_local_error(dt, rate_n, rate_g, rate_new):
    """Signed TR-BDF2 local-error estimate of Q from the stage rates D(Q) at t_n, t_n + gamma dt and t_n+1
    (Bank et al. 1985): 2 k dt (Q'_n / gamma - Q'_g / (gamma (1 - gamma)) + Q'_n+1 / (1 - gamma)). Needs Q'_n of the
    step that reached t_n: after a restart the first step is backward Euler (bdf_local_error order 1)."""
    gamma = TR_GAMMA
    return 2.0 * TR_ERROR_CONSTANT * dt * (np.asarray(rate_n) / gamma - np.asarray(rate_g) / (gamma * (1.0 - gamma))
                                           + np.asarray(rate_new) / (1.0 - gamma))


def error_norm(error, x_new, x_old=None, rtol=1e-3, atol=None, kind='max', mask=None) -> float:
    """Weighted norm of a local-error estimate, 1 = on tolerance: |error| / (rtol max(|x_new|, |x_old|) + atol) over
    the entries (mask: bool of the entries that count), their max ('max') or root mean square ('rms'). atol (scalar or
    per entry, in the units of x) must be > 0: no zero weight. A non-finite value gives inf (a rejection). 0 for no
    entry."""
    if kind not in ('max', 'rms'):
        raise ValueError(f"error_norm: kind must be 'max' or 'rms', got {kind!r}")
    if atol is None or not np.all(np.asarray(atol) > 0.0) or not rtol >= 0.0:
        raise ValueError(f'error_norm needs rtol >= 0 and atol > 0, got rtol {rtol}, atol {atol}')
    scale = np.abs(x_new) if x_old is None else np.maximum(np.abs(x_new), np.abs(x_old))
    ratio = np.abs(error) / (rtol * scale + atol)
    if mask is not None:
        ratio = ratio[mask]
    if ratio.size == 0:
        return 0.0
    value = float(np.max(ratio)) if kind == 'max' else math.sqrt(float(np.mean(ratio * ratio)))
    return value if math.isfinite(value) else math.inf


def step_factor(error, order) -> float:
    """Next-step factor of an error norm (1 = on tolerance) of a step of `order`: SAFETY error^(-1/(order + 1))
    within [REJECT_FLOOR, GROWTH_LIMIT]; GROWTH_LIMIT for error 0, REJECT_FLOOR for a non-finite error."""
    if not math.isfinite(error):
        return REJECT_FLOOR
    if error <= 0.0:
        return GROWTH_LIMIT
    return min(GROWTH_LIMIT, max(REJECT_FLOOR, SAFETY * error ** (-1.0 / (order + 1))))


# --- step controller -------------------------------------------------------------------------------------------------

def bdf_history(dt, dt_previous):
    """dt_previous of a BDF2 step of dt, None (backward Euler) without one or when the step grows beyond RATIO_LIMIT:
    the scheme extrapolates the last rate over dt, which amplifies what has decayed within the shorter step."""
    return None if dt_previous is None or dt > RATIO_LIMIT * dt_previous * (1.0 + 1e-9) else dt_previous


class StepController:
    """Step sizes of one implicit time integration (host floats; no arrays). Cycle: reset(t0); then per attempt
    dt = propose(t_end, breakpoints), solve the step with stage coefficients for (dt, previous_step) of scheme
    (`restart` True: backward Euler, no usable history), then exactly one of judge(error) (adaptive: accept or reject
    by the error norm), accept(error), reject(error), newton_failed() or discard() (retake, e.g. landing on an
    interpolated switching time passed as a breakpoint). accept returns the new time.

    propose lands exactly on t_end and on the first breakpoint before it: it stretches the step by up to STRETCH to
    reach the target and otherwise splits the last two steps evenly (no sliver); landing on a breakpoint (also one
    within tolerance of t_end) sets `restart`. mark_restart() does the same after an event at the current time.
    adaptive=False: no error control (accept(None)), steps of max_step (or initial_step at the start), still landing,
    shrinking after Newton failures and growing back by GROWTH_LIMIT. A BDF2 step is capped at RATIO_LIMIT x the
    previous step (zero-stability). ladder=True rounds non-landing steps down to max_step / 2^k (few distinct dt for
    factor caches). A controller step below min_step raises (a landing step may be shorter)."""

    def __init__(self, scheme, max_step, *, adaptive=True, initial_step=None, min_step=None, ladder=False, label=''):
        if scheme not in TIME_SCHEMES:
            raise ValueError(f'{label}: time_scheme must be one of {TIME_SCHEMES}, got {scheme!r}')
        if not (math.isfinite(max_step) and max_step > 0.0):
            raise ValueError(f'{label}: StepController needs a finite max_step > 0, got {max_step}')
        if initial_step is not None and not 0.0 < initial_step <= max_step:
            raise ValueError(f'{label}: initial_step must be in (0, max_step = {max_step}], got {initial_step}')
        min_step = MIN_STEP_FRACTION * max_step if min_step is None else float(min_step)
        if not 0.0 < min_step <= max_step:
            raise ValueError(f'{label}: min_step must be in (0, max_step = {max_step}], got {min_step}')
        self.scheme = scheme
        self.order = SCHEME_ORDER[scheme]
        self.max_step = float(max_step)
        self.adaptive = bool(adaptive)
        self.initial_step = None if initial_step is None else float(initial_step)
        self.min_step = min_step
        self.ladder = bool(ladder)
        self.label = label
        self.reset(0.0)
        self.t = None   # reset(t0) before the first propose

    def reset(self, t) -> None:
        """Start at time t: no history (restart), the initial step next, counters cleared."""
        self.t = float(t)
        self.previous_step = None    # last accepted step since the last restart; None: restart (backward Euler)
        self.steps_since_restart = 0
        self._next = None            # proposal of the next step; None: the initial step
        self._pending = None         # (dt, t_new, lands on a breakpoint, wanted dt) of the proposed step
        self.accepted = 0
        self.rejected = 0
        self.newton_failures = 0
        self.discarded = 0
        self.restarts = 0
        self.last_error = 0.0

    def change_max_step(self, max_step) -> bool:
        """Another longest step from the next step on (a stage of the run, PhysicsSolver.set_time_step); min_step keeps
        its fraction of it. Adaptive steps go on from their proposal. Without adaptivity the next step is the new one;
        True: it is too long for BDF2 after the last step (RATIO_LIMIT), so the caller restarts (mark_restart and its
        own history)."""
        if self._pending is not None:
            raise RuntimeError(f'{self.label}: change_max_step with a proposed step pending')
        if not (math.isfinite(max_step) and max_step > 0.0):
            raise ValueError(f'{self.label}: StepController needs a finite max_step > 0, got {max_step}')
        self.min_step *= max_step / self.max_step
        self.max_step = float(max_step)
        if self.initial_step is not None:
            self.initial_step = min(self.initial_step, self.max_step)
        if self._next is not None:
            self._next = min(self._next, self.max_step) if self.adaptive else self.max_step
        return not self.adaptive and self.scheme == 'bdf2' and bdf_history(self.max_step, self.previous_step) is None

    @property
    def restart(self) -> bool:
        """The next step starts without history (backward Euler; BDF2 / TR-BDF2 from the step after it)."""
        return self.previous_step is None

    @property
    def step_order(self) -> int:
        """Order of the proposed step: 1 at a restart, else the scheme's."""
        return 1 if self.previous_step is None else self.order

    def _tolerance(self, t) -> float:
        return LAND_FRACTION * max(abs(t), self.min_step)

    def _proposal(self, span) -> float:
        """The controller's step proposal (span: t_end - t): after a step its error / Newton / growth rule, at a start
        initial_step or (adaptive) INITIAL_FRACTION x min(max_step, span), floored at min_step; non-adaptive
        max_step."""
        if self._next is not None:
            return self._next
        if self.initial_step is not None:
            return self.initial_step
        if not self.adaptive:
            return self.max_step
        return max(INITIAL_FRACTION * min(self.max_step, span), self.min_step)

    def _capped(self, dt) -> float:
        """dt capped by max_step and the BDF2 ratio limit, rounded down onto the ladder."""
        dt = min(dt, self._cap())
        if self.ladder:
            levels = max(0, math.ceil(math.log2(self.max_step / dt) - 1e-12))
            dt = self.max_step * 2.0 ** -levels
        return dt

    def _cap(self) -> float:
        if self.scheme == 'bdf2' and self.previous_step is not None:
            return min(self.max_step, RATIO_LIMIT * self.previous_step)
        return self.max_step

    def propose(self, t_end, breakpoints=()) -> float:
        """The step to try from t toward t_end, landing on the first of `breakpoints` (any order; those within
        tolerance of t are passed) before it; RuntimeError below min_step."""
        if self.t is None:
            raise RuntimeError(f'{self.label}: StepController.reset(t0) before propose')
        if self._pending is not None:
            raise RuntimeError(f'{self.label}: the proposed step at t = {self.t:.6g} s was neither accepted, '
                               'rejected nor discarded')
        t, t_end = self.t, float(t_end)
        tolerance = self._tolerance(t)
        if not t_end - t > tolerance:
            raise ValueError(f'{self.label}: nothing to step from t = {t:.9g} s to t_end = {t_end:.9g} s')
        target, at_breakpoint = t_end, False
        points = np.asarray(breakpoints, dtype=np.float64).ravel()
        if points.size:
            later = points[points > t + tolerance]
            if later.size:
                first = float(later.min())
                if first < t_end - tolerance:
                    target, at_breakpoint = first, True
                elif first <= t_end + tolerance:
                    at_breakpoint = True
        proposal = self._proposal(t_end - t)
        if proposal < self.min_step:   # shrunk by rejections / Newton failures (a capped or landing step may be less)
            raise RuntimeError(f'{self.label}: the time step fell to {proposal:.3g} s below min_step '
                               f'{self.min_step:.3g} s at t = {t:.9g} s ({self.newton_failures} Newton failures, '
                               f'{self.rejected} error rejections): an input jumps too far for Newton (give it a rise '
                               'time), or loosen the time tolerance')
        span = target - t
        wanted = self._capped(proposal)
        reach = min(wanted * (1.0 + STRETCH), self._cap())
        if span <= reach + tolerance:   # a target a round-off past max_step (accumulated times) lands, not split
            self._pending = (span, target, at_breakpoint, wanted)
            return span
        dt = 0.5 * span if span < 2.0 * wanted else wanted
        self._pending = (dt, t + dt, False, wanted)
        return dt

    @property
    def pending_step(self):
        """(dt, t_new) of the proposed step, None without one."""
        return None if self._pending is None else self._pending[:2]

    def _take(self) -> tuple:
        if self._pending is None:
            raise RuntimeError(f'{self.label}: no proposed step at t = {self.t} (propose first)')
        pending, self._pending = self._pending, None
        return pending

    def judge(self, error) -> bool:
        """Accept (True) the proposed step when its error norm is <= 1, else reject it (adaptive only; a NaN norm
        rejects)."""
        if error is None:
            raise ValueError(f'{self.label}: judge needs an error norm')
        if error <= 1.0:
            self.accept(error)
            return True
        self.reject(error)
        return False

    def accept(self, error=None) -> float:
        """Take the proposed step (error: its norm, <= 1; None only without adaptivity); returns the new time. A
        breakpoint landing restarts (backward Euler next; adaptive: RESTART_FRACTION of the proposal, or
        initial_step)."""
        dt, t_new, at_breakpoint, wanted = self._take()
        if self.adaptive:
            if error is None or not error <= 1.0:
                raise ValueError(f'{self.label}: accept needs an error norm <= 1 with adaptive steps, got {error}')
            following = dt * step_factor(error, self.step_order)
            if dt < wanted:   # a shortened (landing / split) step: its accuracy does not bound the proposal
                following = max(following, wanted)
        else:
            following = min(self.max_step, GROWTH_LIMIT * max(dt, wanted))
        self.last_error = 0.0 if error is None else float(error)
        self.t = t_new
        self.previous_step = dt
        self.steps_since_restart += 1
        self.accepted += 1
        self._next = following
        if at_breakpoint:
            self.mark_restart()
        return t_new

    def reject(self, error) -> None:
        """Refuse the proposed step on its error norm (> 1 or NaN; adaptive only): the next step shrinks by
        step_factor."""
        if not self.adaptive:
            raise RuntimeError(f'{self.label}: an error rejection needs adaptive steps')
        if error is None or error <= 1.0:
            raise ValueError(f'{self.label}: reject needs an error norm > 1, got {error} (use accept)')
        dt, _, _, _ = self._take()
        self.rejected += 1
        self.last_error = float(error) if math.isfinite(error) else math.inf
        self._next = dt * step_factor(self.last_error, self.step_order)

    def newton_failed(self) -> None:
        """Refuse the proposed step after a Newton failure: the next step is NEWTON_SHRINK of it."""
        dt, _, _, _ = self._take()
        self.newton_failures += 1
        self._next = dt * NEWTON_SHRINK

    def discard(self) -> None:
        """Drop the proposed step without judging it (a retake, e.g. to an interpolated switching time given to the
        next propose as a breakpoint); the step proposal stays."""
        self._take()
        self.discarded += 1

    def mark_restart(self) -> None:
        """Restart at the current time (a kink: breakpoint, switching event, outside input change): backward Euler
        next and history dropped; adaptive: the next step is initial_step, or RESTART_FRACTION of the proposal."""
        if self._pending is not None:
            raise RuntimeError(f'{self.label}: mark_restart with a proposed step pending (accept or discard it first)')
        self.previous_step = None
        self.steps_since_restart = 0
        self.restarts += 1
        if self.adaptive and self._next is not None:
            self._next = self.initial_step if self.initial_step is not None else RESTART_FRACTION * self._next

    def counters(self) -> dict:
        return {'accepted_steps': self.accepted, 'rejected_steps': self.rejected,
                'newton_failures': self.newton_failures, 'discarded_steps': self.discarded,
                'restarts': self.restarts}
