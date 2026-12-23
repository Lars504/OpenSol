"""Fatigue life laws and cycle counting on plain numbers: rainflow counting of one history or of many at once, the
Miner sum, stress life (Basquin with Goodman, Gerber, Morrow or Smith-Watson-Topper mean stress), strain life (Basquin +
Coffin-Manson, Morrow or Smith-Watson-Topper), Coffin-Manson on the inelastic strain range, Morrow's energy law,
Darveaux crack initiation and growth, and the Norris-Landzberg acceleration factor. SI units, numpy only."""
# N counts cycles, 2 N reversals; amplitude = range / 2; tension > 0; every exponent is typed with its sign (< 0 where
# life falls with load). A law returns inf cycles for a load without damage and 0 for a static failure (mean stress at
# or above the strength of the mean-stress rule).
# Stress life: sigma_ar = sigma_f' (2 N)^b with the fully reversed amplitude sigma_ar of the same life: goodman
# sigma_a / (1 - m / S_u), gerber sigma_a / (1 - (m / S_u)^2), morrow sigma_a / (1 - m / sigma_f'), swt
# sqrt(sigma_max sigma_a). A compressive mean m < 0 counts as 0 in the first three (no credit for compression; Gerber's
# square would even count it as damage); swt gives inf where the stress never gets positive.
# Strain life: eps_a = (sigma_f' - m) / E (2 N)^b + eps_f' (2 N)^c (morrow, m with its sign; none: m = 0); swt:
# sigma_max eps_a = sigma_f'^2 / E (2 N)^(2 b) + sigma_f' eps_f' (2 N)^(b + c). Solved for x = ln(2 N) by Newton on
# ln(sum of the two powers) - ln(target): convex and falling in x, started where the larger power alone equals the
# target (never beyond the root, at most ln 2 above it), so the iterates rise monotonically and converge quadratically.
# Darveaux: N_0 = K1 (dW / W_ref)^K2 cycles to a crack, da / dN = K3 (dW / W_ref)^K4, N = N_0 + a / (da / dN), with dW
# the inelastic work density of one cycle averaged over the volume of an interface layer. The reference W_ref makes the
# units of K1 (cycles) and K3 (m per cycle) independent of the exponents: constants published for dW in psi and lengths
# in inches keep K1, K2, K4, take W_ref = PSI and K3 x INCH (darveaux_imperial); published for MPa and mm: W_ref = 1e6,
# K3 x 1e-3.
import copy
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

PSI = 6894.757293168361   # Pa (= J/m^3)
INCH = 0.0254             # m
STRESS_MEAN_RULES = ('none', 'goodman', 'gerber', 'morrow', 'swt')
STRAIN_MEAN_RULES = ('none', 'morrow', 'swt')
STACK_DEPTH = 8           # turning points per history a RainflowCounter starts with (doubled when one needs more)
_NEWTON_STEPS = 50        # of the strain-life inversion (~6 are used)
_NEWTON_TOLERANCE = 1e-13   # of 1 + |ln 2 N|; round-off is |ln target| x 1e-16 / |b|


def _require(owner, positive=(), negative=()) -> None:
    """ValueError unless the named numbers are finite and > 0 (positive) or < 0 (negative)."""
    for sign, names in ((1.0, positive), (-1.0, negative)):
        for name in names:
            value = getattr(owner, name)
            if value is None or not (math.isfinite(value) and sign * value > 0.0):
                raise ValueError(f'{type(owner).__name__}: {name} must be a finite number {">" if sign > 0 else "<"} '
                                 f'0, got {value!r}')


# ---- cycle counting ----
class Cycles(NamedTuple):
    """Counted cycles of one history: amplitudes, means, counts (1 or 0.5) and the sample indices of their two turning
    points."""
    amplitude: np.ndarray
    mean: np.ndarray
    count: np.ndarray
    first: np.ndarray
    second: np.ndarray


def turning_points(values) -> np.ndarray:
    """Sample indices of the reversals of a history, its first and last value included (a plateau: its first
    sample)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(values)):
        raise ValueError('a history for cycle counting must be finite')
    if not values.size:
        return np.zeros(0, dtype=np.int64)
    index = np.flatnonzero(np.concatenate(([True], np.diff(values) != 0.0)))
    if index.size < 3:
        return index
    rising = np.diff(values[index]) > 0.0
    return index[np.concatenate(([True], rising[1:] != rising[:-1], [True]))]


def rainflow_cycles(values) -> Cycles:
    """Rainflow count of one history (ASTM E1049): four-point rule (of four turning points in a row the inner range is a
    full cycle when neither neighbour is smaller), what is left as half cycles. The totals per range and mean are those
    of the three-point rule of the standard."""
    values = np.asarray(values, dtype=np.float64).ravel()
    pairs, counts, stack = [], [], []
    for index in turning_points(values).tolist():
        stack.append(index)
        while len(stack) >= 4:
            a, b, c, d = (values[item] for item in stack[-4:])
            if abs(b - c) > min(abs(a - b), abs(c - d)):
                break
            pairs.append((stack[-3], stack[-2]))
            counts.append(1.0)
            del stack[-3:-1]
    pairs += list(zip(stack[:-1], stack[1:]))
    counts += [0.5] * (len(pairs) - len(counts))
    first, second = np.array(pairs, dtype=np.int64).reshape(-1, 2).T
    return Cycles(0.5 * np.abs(values[first] - values[second]), 0.5 * (values[first] + values[second]),
                  np.array(counts), first, second)


class RainflowCounter:
    """Rainflow count of `n` histories sampled together, without storing them: push(values (n,)) keeps per history only
    the turning points no cycle has used up and hands each closed cycle to closed(rows, amplitude, mean, count) (the
    subclass' hook; no row twice in a call). residue() hands out what is left as half cycles and leaves the state as it
    is. The same cycles as rainflow_cycles of each history."""
    # The last stacked value is provisional (the running extreme). A cycle that closes on it stays closed: a longer
    # last range keeps the condition.

    def __init__(self, n, depth=STACK_DEPTH):
        self.n = int(n)
        self._stack = np.zeros((self.n, max(int(depth), 4)))
        self._size = np.zeros(self.n, dtype=np.int64)
        self._rows = np.arange(self.n)
        self._started = False

    def closed(self, rows, amplitude, mean, count) -> None:
        raise NotImplementedError

    def push(self, values) -> None:
        """The next sample of every history."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.n,):
            raise ValueError(f'expected one value per history ({self.n}), got shape {values.shape}')
        if not np.all(np.isfinite(values)):
            raise ValueError('a history for cycle counting must be finite')
        size = self._size
        if not self._started:
            self._stack[:, 0] = values
            size[:] = 1
            self._started = True
            return
        last = self._stack[self._rows, size - 1]
        before = self._stack[self._rows, np.maximum(size - 2, 0)]
        moved = values != last
        turned = moved & ((size == 1) | ((values > last) != (last > before)))
        extended = np.flatnonzero(moved & ~turned)
        self._stack[extended, size[extended] - 1] = values[extended]
        turned = np.flatnonzero(turned)
        if turned.size:
            if int(size[turned].max()) == self._stack.shape[1]:
                self._stack = np.concatenate([self._stack, np.zeros_like(self._stack)], axis=1)
            self._stack[turned, size[turned]] = values[turned]
            size[turned] += 1
        active = np.flatnonzero(moved & (size >= 4))
        while active.size:
            top = size[active]
            a, b, c, d = (self._stack[active, top - back] for back in (4, 3, 2, 1))
            inner = np.abs(b - c)
            closes = (inner <= np.abs(a - b)) & (inner <= np.abs(c - d))
            active, top = active[closes], top[closes]
            if not active.size:
                break
            self.closed(active, 0.5 * inner[closes], 0.5 * (b[closes] + c[closes]), 1.0)
            self._stack[active, top - 3] = d[closes]
            size[active] -= 2
            active = active[size[active] >= 4]

    def residue(self) -> None:
        """The remaining ranges as half cycles, handed to closed()."""
        for column in range(int(self._size.max(initial=0)) - 1):
            rows = np.flatnonzero(self._size > column + 1)
            low, high = self._stack[rows, column], self._stack[rows, column + 1]
            self.closed(rows, 0.5 * np.abs(high - low), 0.5 * (high + low), 0.5)


class RainflowDamage(RainflowCounter):
    """RainflowCounter that sums the Miner damage count / N(amplitude, mean) of a law with cycles(amplitude, mean) and
    keeps per history the most damaging cycle (peak_amplitude, peak_mean) and the number of cycles."""

    def __init__(self, n, law, depth=STACK_DEPTH):
        super().__init__(n, depth)
        self.law = law
        self.damage, self.cycle_count = np.zeros(self.n), np.zeros(self.n)
        self.peak_amplitude, self.peak_mean = np.zeros(self.n), np.zeros(self.n)
        self._peak_damage = np.full(self.n, -1.0)

    def closed(self, rows, amplitude, mean, count) -> None:
        each = damage_per_cycle(self.law.cycles(amplitude, mean))
        self.damage[rows] += count * each
        self.cycle_count[rows] += count
        # without damage (below an endurance limit) the largest amplitude is the one to show
        worse = ((each > self._peak_damage[rows])
                 | ((each == self._peak_damage[rows]) & (amplitude > self.peak_amplitude[rows])))
        rows = rows[worse]
        self._peak_damage[rows] = each[worse]
        self.peak_amplitude[rows], self.peak_mean[rows] = amplitude[worse], mean[worse]

    def finished(self, last=None):
        """A copy with the sample `last` (None: none) pushed and the residue counted; this counter goes on."""
        result = copy.deepcopy(self)
        if last is not None:
            result.push(last)
        result.residue()
        return result


# ---- damage ----
def damage_per_cycle(cycles) -> np.ndarray:
    """1 / N: 0 for an infinite life, inf for a static failure (N = 0)."""
    cycles = np.asarray(cycles, dtype=np.float64)
    return np.divide(1.0, cycles, out=np.full(cycles.shape, math.inf), where=cycles > 0.0)


def miner_sum(counts, lives) -> float:
    """Palmgren-Miner damage sum(n_i / N_i): failure at 1 (or at the critical sum of the tests the lives come from)."""
    return float(np.sum(np.asarray(counts, dtype=np.float64) * damage_per_cycle(lives)))


# ---- laws of a counted cycle ----
@dataclass(frozen=True)
class StressLife:
    """Basquin stress life (header): fatigue_strength_coefficient sigma_f' [Pa], fatigue_strength_exponent b < 0,
    mean_stress one of STRESS_MEAN_RULES, ultimate_strength S_u [Pa] (goodman, gerber), endurance_limit [Pa]: a fully
    reversed amplitude up to it does no damage (0 = none)."""
    fatigue_strength_coefficient: float
    fatigue_strength_exponent: float
    mean_stress: str = 'none'
    ultimate_strength: float | None = None
    endurance_limit: float = 0.0

    def __post_init__(self):
        if self.mean_stress not in STRESS_MEAN_RULES:
            raise ValueError(f"StressLife: mean_stress must be one of {', '.join(STRESS_MEAN_RULES)}, got "
                             f'{self.mean_stress!r}')
        _require(self, positive=('fatigue_strength_coefficient',), negative=('fatigue_strength_exponent',))
        if self.mean_stress in ('goodman', 'gerber'):
            _require(self, positive=('ultimate_strength',))
        if not (math.isfinite(self.endurance_limit) and self.endurance_limit >= 0.0):
            raise ValueError(f'StressLife: endurance_limit must be finite and >= 0, got {self.endurance_limit!r}')

    def reversed_amplitude(self, amplitude, mean=0.0) -> np.ndarray:
        """Fully reversed amplitude [Pa] of the same life; inf for a mean stress at or above the static strength."""
        amplitude, mean = np.broadcast_arrays(np.asarray(amplitude, dtype=np.float64), mean)
        if self.mean_stress == 'none':
            return np.array(amplitude)
        if self.mean_stress == 'swt':
            return np.sqrt(np.maximum(amplitude + mean, 0.0) * amplitude)
        strength = (self.fatigue_strength_coefficient if self.mean_stress == 'morrow' else self.ultimate_strength)
        share = np.maximum(mean, 0.0) / strength
        reserve = 1.0 - (share * share if self.mean_stress == 'gerber' else share)
        return np.divide(amplitude, reserve, out=np.full(amplitude.shape, math.inf), where=reserve > 0.0)

    def cycles(self, amplitude, mean=0.0) -> np.ndarray:
        """Cycles to failure of a stress amplitude about a mean [Pa]."""
        reversed_amplitude = self.reversed_amplitude(amplitude, mean)
        with np.errstate(divide='ignore', over='ignore'):
            cycles = 0.5 * (reversed_amplitude / self.fatigue_strength_coefficient) ** (
                1.0 / self.fatigue_strength_exponent)
        return np.where(reversed_amplitude <= self.endurance_limit, math.inf, cycles)

    def amplitude(self, cycles) -> np.ndarray:
        """Fully reversed amplitude [Pa] that fails after `cycles`."""
        return self.fatigue_strength_coefficient * (2.0 * np.asarray(cycles, dtype=np.float64)
                                                    ) ** self.fatigue_strength_exponent


def _two_power_cycles(target, first, first_exponent, second, second_exponent) -> np.ndarray:
    """N with first (2 N)^first_exponent + second (2 N)^second_exponent = target (header: Newton in ln 2 N); inf for a
    target <= 0, 0 for first <= 0 < target."""
    target, first, second = np.broadcast_arrays(np.asarray(target, dtype=np.float64), first, second)
    result = np.where(target > 0.0, 0.0, math.inf)
    solved = np.flatnonzero((target > 0.0) & (first > 0.0))
    if not solved.size:
        return result
    level, log_first = np.log(target.ravel()[solved]), np.log(first.ravel()[solved])
    with np.errstate(divide='ignore'):
        log_second = np.log(second.ravel()[solved])   # -inf without a second power
    x = np.maximum((level - log_first) / first_exponent, (level - log_second) / second_exponent)
    for _ in range(_NEWTON_STEPS):
        total = np.logaddexp(log_first + first_exponent * x, log_second + second_exponent * x)
        share = np.exp(log_first + first_exponent * x - total)
        step = (total - level) / (first_exponent * share + second_exponent * (1.0 - share))
        x = x - step
        if float(np.abs(step).max()) <= _NEWTON_TOLERANCE * (1.0 + float(np.abs(x).max())):
            break
    else:
        raise RuntimeError('the strain-life equation did not converge')
    with np.errstate(over='ignore'):
        result.reshape(-1)[solved] = 0.5 * np.exp(x)
    return result


@dataclass(frozen=True)
class StrainLife:
    """Basquin + Coffin-Manson strain life (header): fatigue_strength_coefficient sigma_f' [Pa] and exponent b < 0,
    fatigue_ductility_coefficient eps_f' >= 0 and exponent c < 0, youngs_modulus E [Pa], mean_stress one of
    STRAIN_MEAN_RULES."""
    fatigue_strength_coefficient: float
    fatigue_strength_exponent: float
    fatigue_ductility_coefficient: float
    fatigue_ductility_exponent: float
    youngs_modulus: float
    mean_stress: str = 'none'

    def __post_init__(self):
        if self.mean_stress not in STRAIN_MEAN_RULES:
            raise ValueError(f"StrainLife: mean_stress must be one of {', '.join(STRAIN_MEAN_RULES)}, got "
                             f'{self.mean_stress!r}')
        _require(self, positive=('fatigue_strength_coefficient', 'youngs_modulus'),
                 negative=('fatigue_strength_exponent', 'fatigue_ductility_exponent'))
        ductility = self.fatigue_ductility_coefficient
        if ductility is None or not (math.isfinite(ductility) and ductility >= 0.0):
            raise ValueError(f'StrainLife: fatigue_ductility_coefficient must be finite and >= 0, got {ductility!r}')

    def cycles(self, amplitude, mean=0.0, largest=None) -> np.ndarray:
        """Cycles to failure of a strain amplitude with the mean stress (morrow) or the largest stress (swt) [Pa] of
        the cycle."""
        strength, modulus = self.fatigue_strength_coefficient, self.youngs_modulus
        b, c = self.fatigue_strength_exponent, self.fatigue_ductility_exponent
        amplitude = np.asarray(amplitude, dtype=np.float64)
        if self.mean_stress == 'swt':
            if largest is None:
                raise ValueError('StrainLife: the swt mean stress rule needs the largest stress of every cycle')
            return _two_power_cycles(np.maximum(largest, 0.0) * amplitude, strength * strength / modulus, 2.0 * b,
                                     strength * self.fatigue_ductility_coefficient, b + c)
        mean = np.asarray(mean if self.mean_stress == 'morrow' else 0.0, dtype=np.float64)
        return _two_power_cycles(amplitude, (strength - mean) / modulus, b, self.fatigue_ductility_coefficient, c)

    def amplitude(self, cycles, mean=0.0) -> np.ndarray:
        """Strain amplitude that fails after `cycles` (rules none and morrow)."""
        reversals = 2.0 * np.asarray(cycles, dtype=np.float64)
        mean = mean if self.mean_stress == 'morrow' else 0.0
        return ((self.fatigue_strength_coefficient - mean) / self.youngs_modulus
                * reversals ** self.fatigue_strength_exponent
                + self.fatigue_ductility_coefficient * reversals ** self.fatigue_ductility_exponent)


# ---- laws of a stabilised cycle: life(change per cycle) -> {'life', ...} ----
def _power_cycles(load, exponent) -> np.ndarray:
    """load^(1 / exponent), exponent < 0; inf for a load <= 0."""
    load = np.maximum(np.asarray(load, dtype=np.float64), 0.0)
    with np.errstate(divide='ignore', over='ignore'):
        return load ** (1.0 / exponent)


@dataclass(frozen=True)
class CoffinManson:
    """Inelastic strain range of a cycle: d_eps_in / 2 = eps_f' (2 N)^c, eps_f' > 0, c < 0. A fit N = C / eps_acc of
    the strain accumulated per cycle is c = -1, eps_f' = C with that strain put in place of the range."""
    fatigue_ductility_coefficient: float
    fatigue_ductility_exponent: float

    def __post_init__(self):
        _require(self, positive=('fatigue_ductility_coefficient',), negative=('fatigue_ductility_exponent',))

    def life(self, strain_range) -> dict:
        load = 0.5 * np.asarray(strain_range, dtype=np.float64) / self.fatigue_ductility_coefficient
        return {'life': 0.5 * _power_cycles(load, self.fatigue_ductility_exponent)}


@dataclass(frozen=True)
class MorrowEnergy:
    """Inelastic work density of a cycle: dW = W_0 N^c, W_0 > 0 [J/m^3] (the work that fails in one cycle), c < 0."""
    energy_coefficient: float
    energy_exponent: float

    def __post_init__(self):
        _require(self, positive=('energy_coefficient',), negative=('energy_exponent',))

    def life(self, work) -> dict:
        return {'life': _power_cycles(np.asarray(work, dtype=np.float64) / self.energy_coefficient,
                                      self.energy_exponent)}


@dataclass(frozen=True)
class Darveaux:
    """Crack initiation and growth through a joint (header): k1 [cycles], k2 < 0, k3 [m per cycle], k4 > 0,
    reference_energy W_ref [J/m^3] and the crack length a [m] to failure."""
    k1: float
    k2: float
    k3: float
    k4: float
    reference_energy: float
    crack_length: float

    def __post_init__(self):
        _require(self, positive=('k1', 'k3', 'k4', 'reference_energy', 'crack_length'), negative=('k2',))

    def life(self, work) -> dict:
        """initiation_life, growth_life and their sum of an averaged work density per cycle [J/m^3]."""
        ratio = np.maximum(np.asarray(work, dtype=np.float64), 0.0) / self.reference_energy
        with np.errstate(divide='ignore', over='ignore'):
            initiation = self.k1 * ratio ** self.k2
            growth = self.crack_length / (self.k3 * ratio ** self.k4)
        return {'life': initiation + growth, 'initiation_life': initiation, 'growth_life': growth}


def darveaux_imperial(k1, k2, k3, k4, crack_length) -> Darveaux:
    """Darveaux of constants published as K1 [cycles / psi^K2], K3 [inch / cycle / psi^K4]; crack_length in m."""
    return Darveaux(k1=k1, k2=k2, k3=k3 * INCH, k4=k4, reference_energy=PSI, crack_length=crack_length)


def norris_landzberg(test_swing, use_swing, test_frequency, use_frequency, test_peak, use_peak, swing_exponent,
                     frequency_exponent, activation_temperature) -> float:
    """Acceleration factor N_use / N_test = (dT_test / dT_use)^n (f_use / f_test)^m exp(T_a (1 / T_use - 1 / T_test)) of
    a thermal cycling test: temperature swings [K], cycle frequencies (one unit), peak temperatures [K], T_a = E_a / k_B
    [K]. The exponents belong to one alloy and package family."""
    values = (test_swing, use_swing, test_frequency, use_frequency, test_peak, use_peak)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError(f'norris_landzberg: swings, frequencies and peak temperatures must be > 0, got {values}')
    return float((test_swing / use_swing) ** swing_exponent * (use_frequency / test_frequency) ** frequency_exponent
                 * math.exp(activation_temperature * (1.0 / use_peak - 1.0 / test_peak)))
