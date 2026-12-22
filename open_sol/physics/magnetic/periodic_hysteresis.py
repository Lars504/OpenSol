"""Closed Jiles-Atherton loops of periodic flux-density waveforms for the harmonic balance (periodic_fem, two
components; periodic_fem3d, three): H(t) of the steady cycle at the time samples of one period, its derivative with
respect to the whole waveform and its loss.

Law: hysteresis.JilesAtherton (component-wise: every element and component is one row, a scalar law), written in the
effective field x = He = H + alpha M with s = Mirr, beta = 1 - alpha and Man(x) = Ms L(x / a):
    dMirr / dx = (Man - s) / (k delta), 0 when (Man - s) delta < 0, delta = sign(dx) = sign(dB),
    M = (1 - c) s + c Man(x)   (dM = (1 - c) dMirr + c dMan integrated from the demagnetised state),
    B / mu0 = x + beta M,  H = x - alpha M.
The state behind a given B is thus the one number s. JilesAtherton's own explicit increments are not used here: they
integrate M beside Mirr, and the drift of M against (1 - c) s + c Man(x), harmless over a few cycles, keeps a biased
loop from ever closing; in saturation they are beyond their stability limit, which leaves no smooth H(B) for Newton. The
two agree up to the size of those increments (about 1 % of B_max, selftests_transient).

Path between two samples: B moves straight (one-dimensional, so where the samples lie does not matter, only a turning
point between two of them is cut: about (pi / N)^2 / 2 of the amplitude for N samples of a sine). x runs over SUB_STEPS
equal parts, Man linear in each, for which the law has a closed solution (_advance), including the point inside a part
where the pinning lets go: stable at any length (k is far below a sub-step in saturation) and continuous in both ends
and in s. The end x follows from B by a bracketed Newton iteration (B rises with x).

Which loop: the one the point settles on when the waveform repeats for ever. For this law it does not depend on the
start state: with B given, a larger s means a smaller x and Man, so two histories only approach each other, strictly so
while either moves irreversibly. Symmetric waveforms get a symmetric loop, biased ones the accommodated loop, to which
a time-stepped run from the demagnetised state creeps over many cycles when its ripple is small against k (a waveform
of vanishing ripple ends on the anhysteretic curve, which rows that do not move, STILL_SWING, take directly). An
initial magnetisation therefore leaves no trace: periodic_fem refuses one.

Closure: one march over the period gives the end value s_N(s_0) and its derivative P (the product of the intervals'
factors, 0 <= P <= 1); s_0 follows by Newton on s_N - s_0, a decreasing function, inside a bracket (bisection where
Newton leaves it), so small minor loops close in a few marches and not in 1 / (1 - P) cycles. The start is the last
waveform's loop moved by its own derivative; a closed row leaves the march. No closure raises.

Derivative (LoopCycle.field_change): with g = 1 + beta c Man' and w = beta (1 - c) / g,
    ds_n+1 = keep_n ds_n + before_n dB_n + after_n dB_n+1  around the period (ds_0 = the forced part / (1 - P)),
    dH_n = reversible_n dB_n - coupling_n ds_n,  reversible = (1 - alpha c Man') / (g mu0),  coupling = (1 - c) / g,
the exact derivative of the marched loop wherever it has one (kinks: a sample on a turning point, the onset of the
irreversible part), one multiplication per sample and row for each GMRES iteration. slope(n) = reversible - coupling
after_n-1 is dH_n / dB_n at an unchanged past, the branch's differential slope (its period mean preconditions).

Plain numpy, vectorised over the rows; no state per sub-step is kept."""
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0

SUB_STEPS = 4             # parts of the path between two time samples (Man linear in each)
HYSTERESIS_TIME_POINTS = 64   # automatic time samples per period: at least this many beside hysteresis (the turning
                          # points of a sine are then cut by about 1e-3 of its amplitude at most)
STILL_SWING = 1e-8        # rows whose B swings by less than this x mu0 Ms over the period do not move
ROOT_TOLERANCE = 1e-13    # residual of B / mu0 relative to |B| / mu0 + Ms (one more Newton correction follows)
ROOT_ITERATIONS = 120
ROOT_BISECTION = 12       # iterations after which every second one bisects
CLOSURE_TOLERANCE = 1e-11   # change of s_0 / Ms that ends the closure (one linear correction follows) ...
CLOSURE_ROUNDING = 1e-13    # ... plus this over 1 - P (round-off of one march)
CLOSURE_ITERATIONS = 80
_SERIES_ARGUMENT = 0.1    # |x| below which L(x) and L'(x) use their series


def _langevin(x) -> tuple:
    """(L(x), L'(x)), smooth to round-off (the residuals converge far below hysteresis.langevin's 1e-12)."""
    small = np.abs(x) < _SERIES_ARGUMENT
    safe = np.where(small, 1.0, x)
    square = np.where(small, x * x, 0.0)
    coth, inverse = 1.0 / np.tanh(safe), 1.0 / safe
    value = np.where(small, x * (1.0 / 3.0 - square * (1.0 / 45.0 - square * (2.0 / 945.0 - square * (
        1.0 / 4725.0 - square * 2.0 / 93555.0)))), coth - inverse)
    slope = np.where(small, 1.0 / 3.0 - square * (1.0 / 15.0 - square * (2.0 / 189.0 - square * (
        1.0 / 675.0 - square * 2.0 / 10395.0))), inverse * inverse + 1.0 - coth * coth)
    return value, slope


@dataclass(frozen=True)
class _Law:
    """Parameters (rows,) of the scalar law."""
    ms: np.ndarray
    a: np.ndarray
    k: np.ndarray
    c: np.ndarray
    alpha: np.ndarray

    def take(self, rows):
        if rows.size == self.ms.size:   # (ascending distinct rows: all of them)
            return self
        return _Law(self.ms[rows], self.a[rows], self.k[rows], self.c[rows], self.alpha[rows])

    def anhysteretic(self, x) -> tuple:
        """(Man, dMan / dx) at x (..., rows)."""
        value, slope = _langevin(x / self.a)
        return self.ms * value, self.ms / self.a * slope


def _advance(law, x0, x1, s0) -> tuple:
    """(s1, ds1 / dx0, ds1 / dx1, ds1 / ds0) of the path x0 -> x1 from Mirr = s0. In y = delta x, u = delta s (y
    rises) and e = Man - u: du / dy = e / k where e > 0, else 0. On a part of length h with Man rising by D, the share
    zeta of it past the point where Man reaches u (1 when e >= 0 at its start) and q = zeta h / k:
    u += zeta D (1 - (1 - exp(-q)) / q) + max(e, 0) (1 - exp(-q))."""
    direction = np.where(x1 >= x0, 1.0, -1.0)
    start, travel = direction * x0, np.abs(x1 - x0)
    u = direction * s0
    ratio = travel / (SUB_STEPS * law.k)       # h / k, its derivative with respect to the ends -+ rate
    rate = 1.0 / (SUB_STEPS * law.k)
    from_start, from_end, memory = np.zeros_like(u), np.zeros_like(u), np.ones_like(u)
    value0, slope0 = law.anhysteretic(start)
    fraction0 = 0.0
    for part in range(1, SUB_STEPS + 1):
        fraction1 = part / SUB_STEPS
        value1, slope1 = law.anhysteretic(start + fraction1 * travel)
        lag, rise = value0 - u, value1 - value0
        share = np.where(lag >= 0.0, 1.0,
                         np.clip((value1 - u) / np.where(rise > 0.0, rise, 1.0), 0.0, 1.0))
        q = share * ratio
        safe = np.where(q > 0.0, q, 1.0)
        closed = -np.expm1(-q)                                         # 1 - exp(-q)
        decay = 1.0 - closed
        mean = np.where(q > 0.0, closed / safe, 1.0)                   # (1 - exp(-q)) / q
        bend = np.where(q > 1e-5, (decay - mean) / safe, q / 3.0 - 0.5)   # its derivative
        climb, lag = share * rise, np.maximum(lag, 0.0)
        u = u + climb * (1.0 - mean) + lag * closed
        by_value0 = (mean - decay) * share
        by_value1 = closed - by_value0
        by_ratio = lag * decay - bend * climb * share
        from_end = (decay * from_end + by_value1 * slope1 * fraction1 + by_value0 * slope0 * fraction0
                    + by_ratio * rate)
        from_start = (decay * from_start + by_value1 * slope1 * (1.0 - fraction1)
                      + by_value0 * slope0 * (1.0 - fraction0) - by_ratio * rate)
        memory = decay * memory
        value0, slope0, fraction0 = value1, slope1, fraction1
    return direction * u, from_start, from_end, memory


def _root(residual, low, high, guess, tolerance, label) -> np.ndarray:
    """x (n,) in [low, high] with residual(x, rows) -> (value, slope) of an increasing function at its zero: Newton,
    bisecting where it leaves the shrinking bracket; |value| <= tolerance ends a row (after its last correction)."""
    low, high = low.copy(), high.copy()
    x = np.clip(guess, low, high)
    pending = np.arange(x.size)
    for iteration in range(ROOT_ITERATIONS):
        here = x[pending]
        value, slope = residual(here, pending)
        below = value < 0.0
        lower = low[pending] = np.where(below, here, low[pending])
        upper = high[pending] = np.where(below, high[pending], here)
        done = np.abs(value) <= tolerance[pending]
        proposal = here - value / slope
        inside = (proposal >= lower) & (proposal <= upper)
        if iteration >= ROOT_BISECTION and iteration % 2:
            inside &= done
        x[pending] = np.where(inside, proposal, np.where(done, here, 0.5 * (lower + upper)))
        pending = pending[~done]
        if not pending.size:
            return x
    raise RuntimeError(f'{label}: H of {pending.size} hysteretic row(s) not found from B in {ROOT_ITERATIONS} '
                       'iterations (check the Jiles-Atherton parameters)')


@dataclass(frozen=True)
class LoopSample:
    """Stands for the hysteresis model in solver_transient_fem._constitutive at one time sample: the closed loop's H
    (h, components) and slopes (h, components) there, whatever B the caller evaluates (it is the sample's own)."""
    field: np.ndarray
    slopes: np.ndarray

    def evaluate(self, _flux) -> tuple:
        return self.field, self.slopes, None


@dataclass(frozen=True, eq=False)
class LoopCycle:
    """The closed loops of one waveform: per time sample n and row (n_time, rows) B / mu0 [A/m], x, s = Mirr, H and the
    derivative's coefficients (module header; before / after / keep: of the interval n -> n + 1, product: of keep over
    0..n - 1), 1 - P per row and the rows that do not move; components: field components per point (rows components x
    point + component)."""
    induction: np.ndarray
    x: np.ndarray
    irreversible: np.ndarray
    field: np.ndarray
    keep: np.ndarray
    before: np.ndarray
    after: np.ndarray
    reversible: np.ndarray
    coupling: np.ndarray
    product: np.ndarray
    closure: np.ndarray
    still: np.ndarray
    components: int = 2

    def memory_change(self, change) -> np.ndarray:
        """ds (n_time, rows) of a waveform change dB (n_time, rows) [T]."""
        drive = self.before * change + self.after * np.roll(change, -1, axis=0)
        out = np.empty_like(drive)
        running = np.zeros(drive.shape[1])
        for n in range(drive.shape[0]):
            out[n] = running
            running = self.keep[n] * running + drive[n]
        out += self.product * (running / self.closure)
        return out

    def field_change(self, change) -> np.ndarray:
        """dH (n_time, rows) [A/m] of a waveform change dB (n_time, rows) [T]."""
        return self.reversible * change - self.coupling * self.memory_change(change)

    def slope(self, n) -> np.ndarray:
        """dH_n / dB_n (rows,) at an unchanged past."""
        return self.reversible[n] - self.coupling[n] * self.after[n - 1]

    def mean_slope(self) -> np.ndarray:
        """Period mean (rows,) of slope."""
        return sum(self.slope(n) for n in range(self.field.shape[0])) / self.field.shape[0]

    def sample(self, n) -> LoopSample:
        shape = (-1, self.components)
        return LoopSample(self.field[n].reshape(shape), self.slope(n).reshape(shape))

    def areas(self) -> np.ndarray:
        """Loop areas (rows,) [J/m^3] of the polygons through the samples (trapezoid int H dB)."""
        steps = np.roll(self.induction, -1, axis=0) - self.induction
        return 0.5 * MU0 * np.einsum('nr,nr->r', self.field + np.roll(self.field, -1, axis=0), steps)


class PeriodicLoops:
    """The closed loops of the elements (3D degree 2: rule points) of a hysteresis.JilesAtherton model of c components
    (rows c e .. c e + c - 1 of element e); keeps the last solved cycle as the next start."""

    def __init__(self, model, label):
        self.components = int(model.components)
        self.law = _Law(*(np.repeat(np.asarray(value)[:, 0], self.components)
                          for value in (model.ms, model.a, model.k, model.c, model.alpha)))
        self.label = label
        self.marches = 0     # periods marched (each over the rows still open)
        self._last = None

    def solve(self, flux) -> LoopCycle:
        """The LoopCycle of the waveforms flux (n_time, rows) [T] at equally spaced samples of one period;
        RuntimeError for non-finite values or a loop that does not close."""
        induction = np.asarray(flux, dtype=np.float64) / MU0
        if not np.isfinite(induction).all():
            raise RuntimeError(f'{self.label}: non-finite flux density in a hysteretic element')
        law = self.law
        x, begin = self._predicted(induction)
        still = np.ptp(induction, axis=0) <= STILL_SWING * law.ms
        shape = induction.shape
        cycle = LoopCycle(induction, x, *(np.empty(shape) for _ in range(8)), np.ones(shape[1]), still,
                          self.components)
        self._fill_still(cycle)
        rows = np.flatnonzero(~still)
        low, high = -law.ms, law.ms.copy()
        for _ in range(CLOSURE_ITERATIONS):
            if not rows.size:
                break
            start = begin[rows]
            end, product = self._march(cycle, rows, start)
            self.marches += 1
            closure = np.maximum(1.0 - product, 1e-14)
            cycle.closure[rows] = closure
            gap = end - start
            done = np.abs(gap) <= closure * CLOSURE_TOLERANCE * law.ms[rows] + CLOSURE_ROUNDING * law.ms[rows]
            above = gap > 0.0
            low[rows] = np.where(above, start, low[rows])
            high[rows] = np.where(above, high[rows], start)
            proposal = start + gap / closure
            inside = (proposal > low[rows]) & (proposal < high[rows])
            begin[rows] = np.where(inside, proposal, 0.5 * (low[rows] + high[rows]))
            if done.any():   # the last Newton correction, linear (the march itself is not repeated)
                closed = rows[done]
                shift = cycle.product[:, closed] * np.where(inside, gap / closure, 0.0)[done]
                cycle.irreversible[:, closed] += shift
                cycle.field[:, closed] -= cycle.coupling[:, closed] * shift
                cycle.x[:, closed] -= cycle.coupling[:, closed] * (1.0 - law.alpha[closed]) * shift
            rows = rows[~done]
        if rows.size:
            raise RuntimeError(f'{self.label}: the hysteresis loops of {rows.size} element component(s) do not close '
                               f'within {CLOSURE_ITERATIONS} marches over the period (check the Jiles-Atherton '
                               'parameters, raise time_points)')
        self._last = cycle
        return cycle

    def _predicted(self, induction) -> tuple:
        """(x (n_time, rows), s_0 (rows,)) to start from: the last cycle moved by its derivative, or rest."""
        last, law = self._last, self.law
        if last is None:
            return np.zeros(induction.shape), np.zeros(induction.shape[1])
        change = induction - last.induction
        memory = last.memory_change(MU0 * change)
        x = last.x + last.coupling * (change / (1.0 - law.c) - (1.0 - law.alpha) * memory)
        return x, np.clip(last.irreversible[0] + memory[0], -law.ms, law.ms)

    def _on_anhysteretic(self, law, induction, guess) -> np.ndarray:
        """x (n,) of the anhysteretic curve: x + beta Man(x) = induction."""
        beta = 1.0 - law.alpha

        def residual(x, rows):
            part = law.take(rows)
            value, slope = part.anhysteretic(x)
            return x + beta[rows] * value - induction[rows], 1.0 + beta[rows] * slope

        reach = beta * law.ms
        return _root(residual, induction - reach, induction + reach, guess,
                     ROOT_TOLERANCE * (np.abs(induction) + law.ms), self.label)

    def _start_field(self, law, induction, memory, guess) -> np.ndarray:
        """x (n,) at Mirr = memory: x + beta ((1 - c) memory + c Man(x)) = induction."""
        beta = 1.0 - law.alpha
        offset = induction - beta * (1.0 - law.c) * memory
        weight = beta * law.c

        def residual(x, rows):
            value, slope = law.take(rows).anhysteretic(x)
            return x + weight[rows] * value - offset[rows], 1.0 + weight[rows] * slope

        reach = weight * law.ms
        return _root(residual, offset - reach, offset + reach, guess, ROOT_TOLERANCE * (np.abs(induction) + law.ms),
                     self.label)

    def _end_field(self, law, x0, memory, target, guess) -> np.ndarray:
        """x (n,) at the end of the path from (x0, Mirr = memory) to B / mu0 = target (x moves at most as far as
        B / mu0 from its value at x0; 1 % slack for the discrete path)."""
        beta = 1.0 - law.alpha
        start = x0 + beta * ((1.0 - law.c) * memory + law.c * law.anhysteretic(x0)[0])
        reach = x0 + 1.01 * (target - start)

        def residual(x, rows):
            part = law.take(rows)
            irreversible, _, from_end, _ = _advance(part, x0[rows], x, memory[rows])
            value, slope = part.anhysteretic(x)
            return (x + beta[rows] * ((1.0 - part.c) * irreversible + part.c * value) - target[rows],
                    1.0 + beta[rows] * ((1.0 - part.c) * from_end + part.c * slope))

        return _root(residual, np.minimum(x0, reach), np.maximum(x0, reach), guess,
                     ROOT_TOLERANCE * (np.abs(target) + law.ms), self.label)

    def _march(self, cycle, rows, begin) -> tuple:
        """One period of `rows` from Mirr = begin at sample 0 (cycle.x: the guesses): their samples and coefficients
        written into the cycle; -> (Mirr at the period's end, its derivative with respect to begin)."""
        law = self.law.take(rows)
        beta = 1.0 - law.alpha
        induction = cycle.induction[:, rows]
        n_time = induction.shape[0]
        memory = begin
        x = self._start_field(law, induction[0], memory, cycle.x[0, rows])
        value, slope = law.anhysteretic(x)
        gain = 1.0 / (1.0 + beta * law.c * slope)                       # 1 / g
        product = np.ones(rows.size)
        for n in range(n_time):
            following = (n + 1) % n_time
            cycle.x[n, rows], cycle.irreversible[n, rows], cycle.product[n, rows] = x, memory, product
            cycle.field[n, rows] = x - law.alpha * ((1.0 - law.c) * memory + law.c * value)
            cycle.reversible[n, rows] = (1.0 - law.alpha * law.c * slope) * gain / MU0
            cycle.coupling[n, rows] = (1.0 - law.c) * gain
            x_end = self._end_field(law, x, memory, induction[following], cycle.x[following, rows])
            memory_end, from_start, from_end, kept = _advance(law, x, x_end, memory)
            value, slope = law.anhysteretic(x_end)
            gain_end = 1.0 / (1.0 + beta * law.c * slope)
            coupled = beta * (1.0 - law.c)
            scale = 1.0 / (1.0 + from_end * coupled * gain_end)
            keep = (kept - from_start * coupled * gain) * scale
            cycle.keep[n, rows] = keep
            cycle.before[n, rows] = from_start * gain * scale / MU0
            cycle.after[n, rows] = from_end * gain_end * scale / MU0
            product = product * keep
            x, memory, gain = x_end, memory_end, gain_end
        return memory, product

    def _fill_still(self, cycle) -> None:
        """The rows that do not move: on the anhysteretic curve, s = Man(x) (module header), single-valued."""
        rows = np.flatnonzero(cycle.still)
        if not rows.size:
            return
        law = self.law.take(rows)
        beta = 1.0 - law.alpha
        for n in range(cycle.x.shape[0]):
            x = self._on_anhysteretic(law, cycle.induction[n, rows], cycle.x[n, rows])
            value, slope = law.anhysteretic(x)
            gain = 1.0 / (1.0 + beta * law.c * slope)
            cycle.x[n, rows], cycle.irreversible[n, rows] = x, value
            cycle.field[n, rows] = x - law.alpha * value
            cycle.reversible[n, rows] = (1.0 - law.alpha * law.c * slope) * gain / MU0
            cycle.coupling[n, rows] = (1.0 - law.c) * gain
            cycle.keep[n, rows] = cycle.before[n, rows] = 0.0
            cycle.after[n - 1, rows] = slope / (MU0 * (1.0 + beta * slope))
            cycle.product[n, rows] = 0.0 if n else 1.0

    def between(self, cycle, n, flux) -> LoopSample:
        """The loop at flux (rows,) [T] on the way from sample n to the next one."""
        law = self.law
        n = n % cycle.field.shape[0]
        induction = np.asarray(flux, dtype=np.float64) / MU0
        x = np.empty_like(induction)
        memory = np.empty_like(induction)
        for still in (False, True):
            rows = np.flatnonzero(cycle.still == still)
            if not rows.size:
                continue
            part, guess = law.take(rows), cycle.x[n, rows]
            if still:
                x[rows] = self._on_anhysteretic(part, induction[rows], guess)
                memory[rows] = part.anhysteretic(x[rows])[0]
            else:
                x[rows] = self._end_field(part, guess, cycle.irreversible[n, rows], induction[rows], guess)
                memory[rows] = _advance(part, guess, x[rows], cycle.irreversible[n, rows])[0]
        magnetisation = (1.0 - law.c) * memory + law.c * law.anhysteretic(x)[0]
        shape = (-1, self.components)
        return LoopSample((x - law.alpha * magnetisation).reshape(shape), cycle.slope(n).reshape(shape))
