"""Start states of the total-Lagrangian Newton of the nonlinear solids (2D triangles, 3D tetrahedra): a sweep seed of
another build, the last converged state of the same assembly or u = 0, the load ramp from that state (a cold ramp also
brings the fixed stress sigma0 - beta dT in with the loads; an increment that does not converge is halved from the last
converged state, up to max_cuts times per ramp, and grows back after each converged one), and the cold-ramp fallback
when a warm start does not converge. numpy only."""
import numpy as np

from .snap_through import JUMP_RATIO, SMALLEST_JUMP, locate_jump

COLD_START = 'cold start'
SEED_START = 'warm start (sweep seed)'
LAST_START = 'warm start (last solution)'
FAILED_START = 'warm start failed: cold ramp'
# what a failed load increment may raise inside the Newton loop (a non-finite update, a singular or rejected factor)
_WARM_FAILURES = (ArithmeticError, RuntimeError, ValueError)
MAX_STEP_CUTS = 8      # halvings of the load increment per ramp before the ramp is given up (the smallest 1/256 step)
LIMIT_RATE = 1.0 / 0.3   # first update per load against the ramp's first increment's: at a limit point
_FULL_LOAD_EPS = 1e-12   # a ramp position this close below 1 is the full load


class NonlinearStart:
    """Warm-start record of one nonlinear solid on its solver vectors (flat, solver numbering): `seed` (with_loads, u,
    external load, held values) of another build, taken once by a solve of the same kind; `last` the latest converged
    state of this assembly (the owner calls forget_last at every assembly: the solid / held sets may change)."""

    def __init__(self):
        self.seed = None
        self.last = None
        self.note = ''   # why the last sweep seed was ignored ('' = none)
        self.step_cuts = 0   # load-increment halvings of the last solve_from_start (every ramp it ran)
        self.increments = 0  # converged load increments of the last solve_from_start
        self.on_jump = None  # (low, high, size, left): the last ramp jumped there (fractions of its load; _find_jump)

    def set_seed(self, with_loads, displacement, external, held_values) -> None:
        self.seed = (bool(with_loads), *(np.array(part, dtype=np.float64).reshape(-1)
                                         for part in (displacement, external, held_values)))
        self.note = ''

    def forget_last(self) -> None:
        self.last = None

    def remember(self, with_loads, state, external, held_values) -> None:
        self.last = (bool(with_loads), *(np.array(part, dtype=np.float64).reshape(-1)
                                         for part in (state, external, held_values)))

    def candidate(self, with_loads, size):
        """(origin, u, external, held values) to start a solve of this kind from: the seed (taken), else the last
        converged state; None = a cold start. A seed of another size is dropped with a note."""
        for origin, entry in ((SEED_START, self.seed), (LAST_START, self.last)):
            if entry is None or entry[0] != bool(with_loads):
                continue
            if origin == SEED_START:
                self.seed = None
            if all(part.shape == (size,) for part in entry[1:]):
                return (origin,) + tuple(entry[1:])
            if origin == SEED_START:
                self.note = f'the sweep seed has {entry[1].size} unknowns, this solid {size}: ignored'
        return None


def _find_jump(newton, propose_at, scale, before, after, low, high, on_retry):
    """snap_through.locate_jump of the ramp's increment [low, high] -> (low, high, largest |displacement change|, left)
    in fractions of the load, None without a jump; the counters of unconverged solves are taken back."""
    unconverged = newton.n_unconverged, newton.last_warning

    def advance(start, first, last):
        state = start.copy()
        if on_retry is not None:
            on_retry()
        try:
            converged = newton.run(state, propose_at(low + last * (high - low)), scale)
        except _WARM_FAILURES:
            return None
        return state if converged else None
    jump = locate_jump(advance, before.copy(), after.copy(), lambda a, b: float(np.abs(a - b).max(initial=0.0)))
    newton.n_unconverged, newton.last_warning = unconverged
    if on_retry is not None:
        on_retry()
    if jump is None:
        return None
    size = float(np.abs(jump.after - jump.before).max())
    if size < SMALLEST_JUMP * float(np.abs(jump.after).max(initial=0.0)):
        return None
    return low + jump.low * (high - low), low + jump.high * (high - low), size, jump.left


def ramp(newton, load_steps, propose_for, scale, state, start_load, start_held, external, target, ramp_stress=False,
         max_cuts=MAX_STEP_CUTS, on_retry=None, on_jump=None) -> tuple:
    """Newton (core.damped_iteration, full steps) on state in
    place over load_steps increments from (start_load, start_held) to (external, target); propose_for(load, held values,
    stress fraction) -> propose (ramp_stress: the fraction of the fixed stress follows the load, a cold ramp; else 1).
    An increment that does not converge (or raises _WARM_FAILURES) restarts from the last converged state at half the
    increment (on_retry() first: drop a held factor; its unconverged count taken back), the increment growing back to
    1 / load_steps after each converged one; after max_cuts halvings (none from a non-finite start) the ramp gives up
    with the failed increment's unconverged state (a raising one: the last converged state). on_jump(low, high, size,
    left): an increment jumped to another equilibrium (_find_jump, looked for where it went much further than its first
    update, or started where the solid gives way much faster than before). -> (converged, warning or None, halvings,
    converged increments)."""
    load_steps = int(load_steps)
    if load_steps < 1:
        raise ValueError(f'a Newton ramp needs load_steps >= 1, got {load_steps}')
    base = 1.0 / load_steps
    increment, position = base, 0.0
    cuts = increments = 0
    saved = state.copy()   # the last converged state of the ramp
    if not np.all(np.isfinite(saved)):   # a non-finite start (a bad seed) is not retried: the caller falls back
        max_cuts = 0
    first_rate = last_rate = 0.0   # max |first update| per load fraction of the first and the last increment

    def propose_at(fraction):
        return propose_for(start_load + fraction * (external - start_load),
                           start_held + fraction * (target - start_held), fraction if ramp_stress else 1.0)
    while position < 1.0:
        fraction = position + increment
        if fraction >= 1.0 - _FULL_LOAD_EPS:
            fraction = 1.0
        advanced, first_update = propose_at(fraction), []

        def propose(iterate, advanced=advanced, first_update=first_update):
            proposal = advanced(iterate)
            if not first_update:
                first_update.append(float(np.abs(proposal - iterate).max(initial=0.0)))
            return proposal
        unconverged_before = newton.n_unconverged
        raised = False
        try:
            converged = newton.run(state, propose, scale)
            failure = None if converged else newton.last_warning
        except _WARM_FAILURES as error:
            converged, failure, raised = False, f'{type(error).__name__}: {error}', True
        rate = first_update[0] / (fraction - position) if first_update else 0.0
        if converged:
            if on_jump is not None and rate > 0.0 and (
                    float(np.abs(state - saved).max(initial=0.0)) > JUMP_RATIO * first_update[0]
                    or rate > JUMP_RATIO * last_rate > 0.0):
                found = _find_jump(newton, propose_at, scale, saved, state, position, fraction, on_retry)
                if found is not None:
                    on_jump(*found)
            first_rate, last_rate = first_rate or rate, rate
            position = fraction
            increments += 1
            saved[...] = state
            increment = min(base, 2.0 * increment)
            continue
        if cuts >= max_cuts:
            if raised:
                state[...] = saved
                newton.n_unconverged = unconverged_before + 1
            limit = (f'; the solid gives way {rate / first_rate:.2g} times faster than at first, so it snaps, buckles '
                     'or collapses at about this load, where no nearby static state exists and more load_steps cannot '
                     'help. nonlinear_solid takes a load_path study, which follows the path beyond it; a prescribed '
                     'displacement in place of the load holds the solid there'
                     if first_rate > 0.0 and rate > LIMIT_RATE * first_rate else '')
            return False, (f'load increment {position:.4g} -> {fraction:.4g} of the full load (load_steps '
                           f'{load_steps}, {cuts} halving(s) of the increment): {failure}{limit}'), cuts, increments
        newton.n_unconverged = unconverged_before   # retried: the halved increment decides
        state[...] = saved
        increment *= 0.5
        cuts += 1
        if on_retry is not None:
            on_retry()
    return True, None, cuts, increments


def solve_from_start(start, with_loads, newton, load_steps, propose_for, scale, external, target,
                     on_cold_ramp=None, active=None, cold_fallback=True, max_cuts=MAX_STEP_CUTS) -> tuple:
    """(state (n,), (converged, warning, Newton iterations, origin text)): the Newton ramp from start.candidate (the
    warm ramp starts at its load and held values with the full fixed stress; active: bool (n,), a candidate's u zeroed
    off it), on failure (unconverged after max_cuts halvings) on_cold_ramp() and the cold ramp from u = 0 (the fixed
    stress ramped with the loads; the failed attempt's unconverged count is taken back); a converged state is
    remembered; start.step_cuts / start.increments: the halvings and converged increments of every ramp run.
    on_cold_ramp also runs before each halved retry. cold_fallback False (duffing_coefficients: a cold ramp may land on
    another equilibrium branch): a failed warm start returns unconverged with origin FAILED_START, no cold ramp."""
    external = np.asarray(external, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    size = external.size
    candidate = start.candidate(with_loads, size)
    iterations_before = newton.total_iterations
    origin = COLD_START if not start.note else f'{COLD_START} ({start.note})'
    start.note = ''
    start.step_cuts = start.increments = 0
    if candidate is not None:
        origin, initial, start_load, start_held = candidate
        state = initial.copy()
        if active is not None:   # a seed of another solid set on the same mesh: values off this solid never move
            state[~active] = 0.0
        unconverged_before = newton.n_unconverged
        converged, warning, cuts, increments = ramp(newton, load_steps, propose_for, scale, state, start_load,
                                                    start_held, external, target, max_cuts=max_cuts,
                                                    on_retry=on_cold_ramp, on_jump=start.on_jump)
        start.step_cuts += cuts
        start.increments += increments
        if converged:
            start.remember(with_loads, state, external, target)
            return state, (True, None, newton.total_iterations - iterations_before, origin)
        newton.n_unconverged = unconverged_before   # the cold ramp (or the caller, without one) decides convergence
        origin = FAILED_START
        if not cold_fallback:
            return state, (False, warning, newton.total_iterations - iterations_before, origin)
        if on_cold_ramp is not None:
            on_cold_ramp()
    state = np.zeros(size)
    zeros = np.zeros(size)
    converged, warning, cuts, increments = ramp(newton, load_steps, propose_for, scale, state, zeros, zeros, external,
                                                target, ramp_stress=True, max_cuts=max_cuts, on_retry=on_cold_ramp,
                                                on_jump=start.on_jump)
    start.step_cuts += cuts
    start.increments += increments
    if converged:
        start.remember(with_loads, state, external, target)
    return state, (converged, warning, newton.total_iterations - iterations_before, origin)
