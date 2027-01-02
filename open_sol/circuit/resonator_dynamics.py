"""One Kerr resonator in time: drives and detunings that vary (numbers, samples or functions of time), thermal noise,
and the count of states lost to it; behind KerrResonator.evolve and state_loss (host numpy, runs vectorised)."""
# Frame of the drive (resonators header): db/dt = L b + N(b, t),  L = -j Delta_ref - kappa / 2,
#   N = j K |b|^2 b - j (Delta(t) - Delta_ref) b + f(t),   f = sqrt(kappa_in) s, or sqrt(R) exp(j phase) of a force.
# Step: fourth-order exponential Runge-Kutta ETDRK4 (Cox and Matthews, J. Comput. Phys. 176, 430 (2002)). It costs per
# step what RK4 costs, L is exact and so are the fixed points; a linear mode under a drive that is a straight line
# between samples is exact in one step. Near resonance it needs about the steps of RK4; far off, or with a weak Kerr
# shift, only the shift counts and it takes 10 to 100 times fewer. The step h is a power of 1/2 of the interval between
# two output times (so that its coefficients are kept), shared by the batch, the largest with
#   h (3 |K| (|b| + |f| h + noise)^2 + |Delta - Delta_ref|) <= STEP    (errors about 1e-6 to 1e-5 of the amplitude)
# and, for a drive given as a function, |f0 - 2 f(h / 2) + f1| <= CURVATURE x the largest |f| (down to 2^-JUMP_LEVELS of
# the interval, where a jump is left).
# network_dynamics takes the same step (_etdrk4, with matrices for L) and _Signal; its noise enters the stages.
# Noise: complex white Langevin force of variance kappa k_B T (all channels at T: <|b|^2> = k_B T, correlation
# exp(-kappa |t| / 2 - j Delta t)), as kicks before and after each step of variance k_B T tanh(kappa h / 2) each, the
# neighbours drawn as one. With E = exp(-kappa h), E (V + v) + v = V has the solution V = k_B T for every h: a linear
# mode has its exact statistics at any step, the Kerr case is second order in h. White classical noise in the rotating
# frame needs hbar omega0 << k_B T (n_th hbar omega0 = k_B T - hbar omega0 / 2 + ...; with the half quantum of
# open_sol.quantum's symmetrised spectra the difference is (hbar omega0 / k_B T)^2 / 12).
# Loss of a state: the basin of the other state is the test (the run settled without noise), not a threshold of the
# energy, which a ringing upper state crosses without being lost.
# Rate: M looks at runs still in their state, k of them lost: p = k / M per interval, rate = -ln(1 - p) / interval.
import math

import numpy as np

from ..core.constants import HBAR, K_B

STEP = 0.25                 # largest h x rate of the terms that the step does not take exactly
CURVATURE = 0.02            # of a drive or detuning given as a function, over one step
JUMP_LEVELS = 12            # halvings of an interval to follow a function of time
_MAX_LEVELS = 40            # halvings of an interval at all
_MAX_TURN = 1.0             # rad between samples of a drive: two such intervals in a row are not resolved
_NOISE_REACH = 4.0          # standard deviations of the noise within a step that the step size allows for
_LOOK, _SETTLE = 5.0, 20.0  # state_loss: time between looks, time without noise that tells the basin [1 / kappa]
_KEPT_STEPS = 64            # step sizes whose coefficients are kept


# ---- drives over time ----
class _Signal:
    """A number, samples over the output times, or a function of time; values() of one interval between two times."""

    def __init__(self, name, value, times, nonnegative=False, dtype=np.float64):
        self.name, self.times, self.nonnegative, self.dtype = name, times, nonnegative, dtype
        self.function = value if callable(value) else None
        if self.function is not None:
            self.samples = self._called(times)
        else:
            self.samples = self._checked(value)
            if self.samples.ndim and self.samples.shape[0] not in (1, times.size):
                raise ValueError(f'{name}: an array needs one entry per time ({times.size}) along its first axis, got '
                                 f'shape {self.samples.shape}; one constant per run is an array of shape (1, runs)')
            if self.samples.ndim == 0:
                self.samples = self.samples[None]
        self.is_constant = self.function is None and self.samples.shape[0] == 1

    def _checked(self, value):
        if self.dtype is np.float64 and np.iscomplexobj(value):
            raise ValueError(f'{self.name} must be real')
        array = np.asarray(value, dtype=self.dtype)
        if not np.all(np.isfinite(array)):
            raise ValueError(f'{self.name} must be finite')
        if self.nonnegative and np.any(array < 0.0):
            raise ValueError(f'{self.name} must be >= 0')
        return array

    def _called(self, times):
        array = self._checked(self.function(times))
        if array.ndim == 0:
            array = np.broadcast_to(array, times.shape)
        if array.shape[0] != times.size:
            raise ValueError(f'{self.name}: the function got {times.size} times and returned the shape {array.shape}')
        return array

    def align(self, n_batch_axes):
        """Samples (n,) for all runs get the batch axes."""
        self.n_axes = n_batch_axes + 1
        self.samples = self._aligned(self.samples)

    def _aligned(self, array):
        missing = self.n_axes - array.ndim
        if missing and array.ndim > 1:
            array = array.reshape(array.shape[:1] + (1,) * missing + array.shape[1:])
        return array.reshape(array.shape + (1,) * missing) if missing and array.ndim == 1 else array

    def values(self, index, fractions):
        """(m, *batch) at fractions (m,) of the interval index (0-based)."""
        if self.is_constant:
            return self.samples
        if self.function is None:
            weights = fractions.reshape((-1,) + (1,) * (self.n_axes - 1))
            return (1.0 - weights) * self.samples[index] + weights * self.samples[index + 1]
        start, stop = self.times[index], self.times[index + 1]
        return self._aligned(self._called(start + fractions * (stop - start)))


def _check_turning(samples, model_check, owner) -> None:
    """Refuse samples (n, *batch) of a drive whose phase turns too far between neighbours."""
    if samples.shape[0] > 2:
        turned = np.abs(np.angle(samples[1:] * np.conj(samples[:-1]))) > _MAX_TURN
        if np.any(turned[1:] & turned[:-1]):
            model_check.refuse(f'{owner}: the phase of the drive turns by more than 1 rad between samples; give more '
                               'times, a function of time, or the turning rate as detuning',
                               'straight lines between such samples are a weaker drive at another frequency')


class _Forcing:
    """f(t) [sqrt(J)/s] and the incoming wave s(t) [sqrt(W)] of the drive arguments of evolve."""

    def __init__(self, resonator, times, power, drive_rate, wave, phase):
        given = [(name, value) for name, value in (('power', power), ('drive_rate', drive_rate), ('wave', wave))
                 if value is not None]
        if len(given) != 1:
            raise ValueError('give exactly one of power [W], wave [sqrt(W)] (both at the input port) and drive_rate '
                             '[W] (a force on the mode)')
        (self.kind, value), = given
        self.phase = _Signal('phase', phase, times)
        if self.kind == 'wave' and (self.phase.function is not None or np.any(self.phase.samples)):
            raise ValueError('wave is complex and has its phase already: phase goes with power or drive_rate')
        self.size = _Signal(self.kind, value, times, self.kind != 'wave',
                            np.complex128 if self.kind == 'wave' else np.float64)
        self.coupling = 1.0 if self.kind == 'drive_rate' else math.sqrt(resonator._port())
        self.signals = (self.size,) if self.kind == 'wave' else (self.size, self.phase)
        self.is_function = any(signal.function is not None for signal in self.signals)
        self.is_constant = all(signal.is_constant for signal in self.signals)

    def align(self, n_batch_axes, model_check):
        for signal in self.signals:
            signal.align(n_batch_axes)
        self.samples = self._combined(*(signal.samples for signal in self.signals))
        if not self.is_function:
            _check_turning(self.samples, model_check, 'KerrResonator.evolve')
        self.line = _Signal('drive', self.samples, self.size.times, dtype=np.complex128)
        self.line.align(n_batch_axes)

    def _combined(self, size, phase=None):
        return self.coupling * size if phase is None else self.coupling * np.sqrt(size) * np.exp(1j * phase)

    def values(self, index, fractions):
        if not self.is_function:
            return self.line.values(index, fractions)
        return self._combined(*(signal.values(index, fractions) for signal in self.signals))

    def wave(self):
        """The incoming wave at the output times."""
        return np.zeros_like(self.samples) if self.kind == 'drive_rate' else self.samples / self.coupling


# ---- steps ----
def _phi_functions(z):
    """phi_1, phi_2, phi_3 of complex z: phi_1 = (e^z - 1) / z, phi_k+1 = (phi_k - 1 / k!) / z; series for small |z|."""
    small = np.abs(z) < 0.5
    safe = np.where(small, 1.0, z)
    first = np.expm1(safe) / safe
    second = (first - 1.0) / safe
    found = [first, second, (second - 0.5) / safe]
    for order in (1, 2, 3):
        series = np.zeros_like(z)
        for k in range(16, -1, -1):
            series = series * z + 1.0 / math.factorial(k + order)
        found[order - 1] = np.where(small, series, found[order - 1])
    return found


def _step_weights(h, first, second, third) -> tuple:
    """Weights of N at the start, middle and end of a step h from phi_1, phi_2, phi_3."""
    return h * (first - 3.0 * second + 4.0 * third), 2.0 * h * (second - 2.0 * third), h * (4.0 * third - second)


def _etdrk4(b, coefficients, rest, apply=np.multiply, kicks=None) -> tuple:
    """(b in the middle, b at the end) of one step of db/dt = L b + rest(b, place), place 0, 1, 2 = start, middle, end.
    coefficients: e^(L h / 2), e^(L h), weight of the inner stages and _step_weights; apply(coefficient, vector): of one
    mode a product, of several a matrix-vector product. kicks: what noise adds to a linear mode within the first and
    the second half of the step; the stages see it."""
    half, whole, inner, at_start, at_middle, at_end = coefficients
    n0 = rest(b, 0)
    decayed = apply(half, b)
    if kicks is not None:
        decayed = decayed + kicks[0]
    first = decayed + apply(inner, n0)
    n1 = rest(first, 1)
    middle = decayed + apply(inner, n1)
    n2 = rest(middle, 1)
    last = apply(half, first) + apply(inner, 2.0 * n2 - n0)
    end = apply(whole, b) + apply(at_start, n0) + apply(at_middle, n1 + n2)
    if kicks is not None:
        last = last + kicks[1]
        end = end + apply(half, kicks[0]) + kicks[1]
    return middle, end + apply(at_end, rest(last, 2))


class _Stepper:
    """Steps of one batch of runs: reference detunings (broadcast with b), k_B T [J] and its random generator."""

    def __init__(self, resonator, detuning, thermal_energy=0.0, generator=None, max_step=math.inf):
        self.kerr, self.kappa = resonator.kerr, resonator.kappa
        self.linear = -1j * detuning - 0.5 * resonator.kappa
        self.thermal_energy, self.generator, self.max_step = thermal_energy, generator, max_step
        self._steps = {}

    def _coefficients(self, h):
        """(e^(L h / 2), e^(L h), weights of the inner stages and of N at the start, middle and end)."""
        found = self._steps.get(h)
        if found is None:
            if len(self._steps) >= _KEPT_STEPS:
                self._steps.clear()
            z = np.asarray(self.linear * h)
            first, second, third = _phi_functions(z)
            found = self._steps[h] = (np.exp(0.5 * z), np.exp(z), 0.5 * h * _phi_functions(0.5 * z)[0],
                                      *_step_weights(h, first, second, third))
        return found

    def _step(self, b, h, forcing, offset):
        """One step from the drive at its start, middle and end (offset: Delta - Delta_ref there, or None)."""
        kerr = 1j * self.kerr

        def rest(x, place):
            shift = kerr * (x.real * x.real + x.imag * x.imag)
            if offset is not None:
                shift = shift - 1j * offset[place]
            return shift * x + forcing[place]

        return _etdrk4(b, self._coefficients(h), rest)[1]

    def _kick(self, b, variance):
        sigma = math.sqrt(0.5 * variance)
        draws = self.generator.standard_normal((2,) + b.shape)
        return b + sigma * (draws[0] + 1j * draws[1])

    def advance(self, b, span, forcing, offset=None, scales=None):
        """b after the time span; forcing / offset: functions of an array of fractions (m,) of the span giving (m or 1,
        *batch); scales: the largest sizes of the two so far where they come from functions of time, whose curvature
        the step then resolves."""
        position, level, full = 0, 0, 1 << _MAX_LEVELS
        pending = 0.0        # variance of the noise after the last step, drawn with that before the next one
        while position < full:
            largest = float(np.max(np.abs(b)))
            if not math.isfinite(largest):
                raise ArithmeticError('KerrResonator: the amplitude is not finite')
            level = max(level - 1, 0)
            while True:
                unit = full >> level
                h = span * unit / full
                if position % unit == 0 and h <= self.max_step:
                    fractions = np.array([position, position + unit // 2, position + unit]) / full
                    drive = self._three(forcing(fractions))
                    shift = None if offset is None else self._three(offset(fractions))
                    if self._fits(h, largest, drive, shift) and (
                            scales is None or level >= JUMP_LEVELS or not self._bent((drive, shift), scales)):
                        break
                level += 1
                if level >= _MAX_LEVELS:
                    raise ArithmeticError(f'KerrResonator: steps below {h:.3g} s are needed: the drive or the Kerr '
                                          'shift is far out of range')
            if self.thermal_energy:
                share = self.thermal_energy * math.tanh(0.5 * self.kappa * h)
                b = self._kick(b, pending + share)
                pending = share
            b = self._step(b, h, drive, shift)
            position += unit
        return self._kick(b, pending) if pending else b

    @staticmethod
    def _three(values):
        return (values[0],) * 3 if values.shape[0] == 1 else values

    def _fits(self, h, largest, drive, shift):
        force = max(float(np.max(np.abs(value))) for value in (drive if drive[0] is not drive[1] else drive[:1]))
        noise = _NOISE_REACH * math.sqrt(self.thermal_energy * min(1.0, self.kappa * h))
        rate = 3.0 * abs(self.kerr) * (largest + force * min(h, 2.0 / self.kappa) + noise) ** 2
        if shift is not None:
            rate += max(float(np.max(np.abs(value))) for value in shift)
        return h * rate <= STEP

    @staticmethod
    def _bent(signals, scales):
        bent = False
        for place, values in enumerate(signals):
            if values is None or values[0] is values[1]:
                continue
            scales[place] = max(scales[place], *(float(np.max(np.abs(value))) for value in values))
            bent |= float(np.max(np.abs(values[0] - 2.0 * values[1] + values[2]))) > CURVATURE * scales[place]
        return bent


def _thermal_energy(omega0, temperature, model_check, owner='KerrResonator') -> float:
    """k_B T [J] of a mode at omega0 [rad/s]; refuses where its noise is quantum noise."""
    temperature = float(temperature)
    if not (math.isfinite(temperature) and temperature >= 0.0):
        raise ValueError(f'temperature must be finite and >= 0 K, got {temperature!r}')
    thermal, quantum = K_B * temperature, HBAR * omega0
    if thermal and quantum > thermal:
        model_check.refuse(f'{owner}: hbar omega0 = {quantum:.3g} J is above k_B T = {thermal:.3g} J at '
                           f'{temperature:g} K: the noise of this mode is quantum noise (open_sol.quantum)',
                           'classical noise of energy k_B T is used, too weak by the zero-point motion')
    return thermal


# ---- runs ----
def evolve(resonator, times, power, drive_rate, wave, phase, detuning, initial, runs, temperature, seed, max_step,
           model_check) -> dict:
    """KerrResonator.evolve."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError('times must be at least two finite, strictly ascending numbers [s]')
    if max_step is not None and not (math.isfinite(max_step) and max_step > 0.0):
        raise ValueError(f'max_step must be finite and > 0, got {max_step!r}')
    if runs is not None and (int(runs) != runs or runs < 1):
        raise ValueError(f'runs must be a whole number >= 1, got {runs!r}')
    forcing = _Forcing(resonator, times, power, drive_rate, wave, phase)
    detuned = _Signal('detuning', detuning, times)
    start = np.asarray(initial, dtype=np.complex128)
    if not np.all(np.isfinite(start)):
        raise ValueError('initial must be finite')
    signals = (*forcing.signals, detuned)
    batch = np.broadcast_shapes(*(signal.samples.shape[1:] for signal in signals), start.shape if runs is None else ())
    if runs is not None:
        batch = np.broadcast_shapes((int(runs),) + batch, start.shape)
    forcing.align(len(batch), model_check)
    detuned.align(len(batch))
    offset = None
    reference = detuned.samples[0]
    if not detuned.is_constant:
        reference = 0.5 * (np.min(detuned.samples, axis=0) + np.max(detuned.samples, axis=0))

    stepper = _Stepper(resonator, reference, _thermal_energy(resonator.omega0, temperature, model_check),
                       np.random.default_rng(seed), math.inf if max_step is None else float(max_step))
    scales = None
    if forcing.is_function or detuned.function is not None:
        scales = [float(np.max(np.abs(forcing.samples))), float(np.max(np.abs(detuned.samples - reference)))]
    b = np.broadcast_to(start, batch).astype(np.complex128)
    amplitude = np.empty((times.size,) + batch, dtype=np.complex128)
    amplitude[0] = b
    spans = np.diff(times)
    even = (times[-1] - times[0]) / spans.size
    if np.max(np.abs(spans - even)) <= 1e-9 * even:   # an even grid but for round-off: one step size, kept
        spans = np.full(spans.size, even)
    for index, span in enumerate(spans.tolist()):
        if not detuned.is_constant:
            def offset(fractions, index=index):
                return detuned.values(index, fractions) - reference
        b = stepper.advance(b, span, lambda fractions, index=index: forcing.values(index, fractions), offset, scales)
        amplitude[index + 1] = b
    incoming = np.broadcast_to(forcing.wave(), amplitude.shape)
    return {'time': times, 'amplitude': amplitude, 'energy': np.abs(amplitude) ** 2, 'wave': incoming,
            **resonator.outgoing_waves(amplitude, incoming)}


def state_loss(resonator, detuning, duration, temperature, power, drive_rate, branch, runs, seed, model_check) -> dict:
    """KerrResonator.state_loss."""
    branches = {'lower': 0, 'upper': 2}
    if branch not in branches:
        raise ValueError(f"branch must be 'lower' or 'upper', got {branch!r}")
    if int(runs) != runs or runs < 1:
        raise ValueError(f'runs must be a whole number >= 1, got {runs!r}')
    if not (math.isfinite(duration) and duration > 0.0):
        raise ValueError(f'duration must be finite and > 0 s, got {duration!r}')
    thermal = _thermal_energy(resonator.omega0, temperature, model_check)
    if not thermal:
        raise ValueError('state_loss: without noise (temperature 0) no state is lost')
    steady = resonator.steady_state(detuning, power, drive_rate)
    if np.ndim(steady['n_roots']):
        raise ValueError('state_loss: one detuning and one drive at a time')
    if steady['n_roots'] != 3:
        raise ValueError('state_loss: the mode has only one state at this detuning and drive (fold_powers, '
                         'fold_detunings give the range with two)')
    own, other = steady['amplitude'][branches[branch]], steady['amplitude'][2 - branches[branch]]
    delta, force = float(detuning), np.sqrt(resonator.drive_rates(power, drive_rate))[None]
    noisy = _Stepper(resonator, delta, thermal, np.random.default_rng(seed))
    quiet = _Stepper(resonator, delta)

    def forcing(fractions):
        return force

    looks = max(1, math.ceil(duration * resonator.kappa / _LOOK))
    interval = duration / looks
    loss_time = np.full(int(runs), np.nan)
    active = np.arange(int(runs))
    b = np.full(int(runs), own, dtype=np.complex128)
    watched = 0
    for look in range(1, looks + 1):
        watched += active.size
        b = noisy.advance(b, interval, forcing)
        near_other = np.flatnonzero(np.abs(b - other) < np.abs(b - own))
        if near_other.size == 0:
            continue
        settled = quiet.advance(b[near_other], _SETTLE / resonator.kappa, forcing)
        lost = near_other[np.abs(settled - other) < np.abs(settled - own)]
        loss_time[active[lost]] = look * interval
        b, active = np.delete(b, lost), np.delete(active, lost)
        if active.size == 0:
            break
    count = int(runs) - active.size
    fraction, share = count / runs, count / watched
    rate = -math.log1p(-share) / interval if share < 1.0 else math.inf
    rate_error = (math.sqrt(share / ((1.0 - share) * watched)) / interval if 0.0 < share < 1.0
                  else math.inf if count else 1.0 / (watched * interval))
    return {'lost': count, 'runs': int(runs), 'fraction': fraction,
            'fraction_error': math.sqrt(fraction * (1.0 - fraction) / runs), 'rate': rate, 'rate_error': rate_error,
            'loss_time': loss_time}
