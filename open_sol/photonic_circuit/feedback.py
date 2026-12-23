"""Lasers of a link that returning light acts on (laser_dynamics), followed in time together with the circuit.

The link (its module header) finds the waves that repeat with the pattern for lasers whose light is given. A laser that
reacts to its own light has a phase and, when it is unstable, a power that do not repeat, so its light cannot be found
that way: `react` makes it first, step by step from the moment the light begins to return to a laser that ran freely.

Method. Between the lasers and the driven modulators the circuit does not change in time. Its S matrix S_ij(f) among
their ports, all reflections in it, becomes a response over the lags m of the time step,
    x_i(k) = sum_{m >= 0} h_ij(m) y_j(k - m),
x the waves into lasers and modulators, y those out of them. Each step takes the known past from the sums, solves the
linear equations of the modulators at that moment (a ring: its mode equation, integrated exactly as in photonic_link)
and moves every laser on by Runge-Kutta steps, the light it receives linear in between. Where light returns within the
same step the laser is repeated until both agree. The cost grows with steps x length of the responses, whatever the
delay and strength of the feedback; nothing has to converge over the record.
  - S has the band of the samples; the responses are taken without its outer half (falling smoothly from 1/4 of the
    sampling rate to 0 at 1/2, or at the end of a part's data): a delay that is no whole number of steps would ring
    before its time otherwise. The laser follows such fast light hardly at all.
  - What is left before its time, for echoes of less than about 8 steps, is moved to lags 0 and 1 by linear
    extrapolation in the frame of the laser. That keeps S and dS/df there, hence phase, delay and strength C of the
    feedback; the error is of second order in the change of the light over a step.
  - Echoes longer than 3/4 of the pattern cannot be told from shorter ones on its spectral lines: a finer look at the
    slope of S finds and refuses them.

The laser runs for whole periods of the pattern, laser_run_in or longer, then one period is kept as its light and the
link solved for it as for any laser. There the period repeats: its phase is closed by a frequency shift of at most half
a spectral line, as the frequency offset of any laser is rounded to one, and with noise or an unstable laser its two
ends do not meet, which `skip` leaves out. Noise: laser_dynamics, drawn anew in every step."""
import math
from dataclasses import dataclass

import numpy as np

from .document import LINK
from .parts import TwoWayFactor, TwoWayRing

_NO_LIGHT = 1e-9                         # |S| below which a path is dropped (-180 dB)
_CONSTANT = 1e-12                        # |S| the same at all frequencies: no delay, no filter needed
_DROPPED = 1e-6                          # of the sum of a response: its tail that is cut
_BEFORE = 0.25                           # part of the period that counts as lags before 0
_LATER = 1e-5                            # |echo| later than the lags after 0 that is refused (-100 dB)
_PROBES = 17
_STEP_RATE = 0.2                         # Runge-Kutta step x fastest rate of the laser
_SWEEPS, _AGREED = 60, 1e-11             # repeats of a step with light that returns at once; change of the field
_GROWN = 1e4                             # power over the free-running one no laser reaches
_REPEATS = 1e-2                          # largest rms difference of two periods of a settled laser


@dataclass(frozen=True, eq=False)
class LaserReaction:
    """A laser under feedback, over the period that is kept. frequency_shift: mean, from the free-running laser [Hz];
    power_ratio: mean power over the free-running one; power_deviation: rms change of the power over its mean, pattern
    and noise included; difference: rms difference of the fields of the last two periods over their size, but for one
    constant phase; settled: whether that is small, None with noise (a linewidth). returned (n,): the wave that acted on
    the laser, with the phase closed as that of the light; estimate: laser_dynamics.FeedbackEstimate or None."""
    frequency_shift: float
    power_ratio: float
    power_deviation: float
    difference: float
    settled: bool
    returned: np.ndarray
    estimate: object = None

    def to_dict(self) -> dict:
        """Plain values, without `returned`; 'estimate': FeedbackEstimate.to_dict() or None."""
        return {'frequency_shift': self.frequency_shift, 'power_ratio': self.power_ratio,
                'power_deviation': self.power_deviation, 'difference': self.difference, 'settled': self.settled,
                'estimate': None if self.estimate is None else self.estimate.to_dict()}


def run_in_periods(checked, period) -> int:
    """Whole patterns of `period` [s] before the one that is kept."""
    return max(1, math.ceil(checked.settings['laser_run_in'] / period * (1.0 - 1e-9)))


# ---- the circuit as responses ----
def _pass_band(checked, step) -> float:
    """Offset from the carrier [Hz] at which the responses end; they are untouched up to half of it."""
    edge = 0.5 / step
    for part in checked.parts.values():
        if part.table is not None:
            edge = min(edge, checked.frequency - part.table[0], part.table[1] - checked.frequency)
    return edge


def _causal(response, turn, behind) -> tuple:
    """(lag 0, lags 1 ..) of a response (n,) whose last `behind` values lie before 0: those act on the light to come,
    taken as u(t + a) = u(t) + a (u(t) - u(t - 1)), u = y exp(-j turn t) with the phase `turn` per step."""
    ahead = np.arange(1, behind + 1)
    early = response[-ahead] * np.exp(1j * turn * ahead)
    later = response[1:response.size - behind].copy()
    later[0] -= np.exp(1j * turn) * np.sum(early * ahead)
    return response[0] + np.sum(early * (1.0 + ahead)), later


def _responses(s, paths, index, edge, step, turns) -> tuple:
    """(now (q, q), {(i, j): lags 1 .. of the response}, {(i, j): d S / d (2 pi f) (n,) as the responses have it})."""
    size, count = s.shape[0], paths.shape[0]
    behind = max(1, int(_BEFORE * size))
    fall = np.clip(2.0 * np.abs(np.fft.fftfreq(size, step)) / edge - 1.0, 0.0, 1.0)
    window = 1.0 - fall ** 4 * (35.0 - 84.0 * fall + 70.0 * fall ** 2 - 20.0 * fall ** 3)
    lags = step * np.where(np.arange(size) < size - behind, np.arange(size), np.arange(size) - size)
    now, later, slopes = np.zeros((count, count), dtype=np.complex128), {}, {}
    for i, j in np.argwhere(paths):
        if i not in index or j not in index:               # two modulators joined to each other
            now[i, j] = 1.0
            continue
        column = s[:, index[i], index[j]]
        if np.max(np.abs(column - column[0])) <= _CONSTANT:
            now[i, j] = column[0]
            slopes[i, j] = np.zeros(size, dtype=np.complex128)
            continue
        response = np.fft.ifft(column * window)
        slopes[i, j] = np.fft.fft(-1j * lags * response)
        first, rest = _causal(response, turns[j], behind)
        remaining = np.cumsum(np.abs(rest)[::-1])[::-1]
        least = _DROPPED * (remaining[0] + abs(first))
        now[i, j] = first if abs(first) > least else 0.0
        later[i, j] = rest[:max(1, np.count_nonzero(remaining > least))]
    return now, later, slopes


def _check_echoes(checked, probe, index, slopes, edge, offsets, period):
    """Refuse echoes later than the period: they turn S faster with the frequency than the responses do."""
    lines = np.round(np.concatenate((np.linspace(-0.48, 0.48, _PROBES) * edge, offsets)) * period).astype(np.int64)
    lines = np.unique(lines[np.abs(lines) < 0.49 * edge * period])
    nudge = 1e-4 / period
    s = probe((lines[:, None] / period + nudge * np.array([-1.0, 1.0])).ravel())
    steep = (s[1::2] - s[0::2]) / (4.0 * math.pi * nudge)
    missed = max((float(np.max(np.abs(steep[:, index[i], index[j]] - slope[lines])))
                  for (i, j), slope in slopes.items()), default=0.0)
    if missed > _LATER * period:
        checked.add('error', ('analysis', LINK, 'pattern_order'),
                    f'light comes back to a laser later than {(1.0 - _BEFORE) * period:.3g} s, or keeps circulating '
                    f'that long, and the pattern repeats after {period:.3g} s: a laser that reacts to it needs a '
                    'longer pattern, or an isolator that keeps this light away')
        checked.raise_errors()


# ---- the modulators ----
def _modulators(operators, faces, size) -> tuple:
    """(modulation (n, r, r): y = modulation x + what the rings held before; rings (growth, held, ramp (modes, n),
    fed_by, leaves_by (modes, 2) ports or -1, couplings (modes, 2))). A mode takes a(k) = growth a(k - 1) + held
    s(k - 1) + ramp s(k), s the coupled light, index k: the step that ends at sample k."""
    modulation, modes = np.zeros((size, faces, faces), dtype=np.complex128), []
    for operator, ports in operators:
        start = ports.start
        if isinstance(operator, TwoWayFactor):
            modulation[:, start, start + 1] = modulation[:, start + 1, start] = operator.factor
            continue
        if not isinstance(operator, TwoWayRing):
            raise TypeError(f'no step form of the modulator {type(operator).__name__}')
        response, couplings = operator.response, operator.couplings
        growth, flat, ramp = (np.roll(values, 1) for values in (response.growth, response.flat, response.ramp))
        ramp = response.time_step * ramp
        held = response.time_step * flat - ramp
        missing = [-1] * (2 - len(couplings))
        for side in (0, 1):                                # as TwoWayRing.apply: the ports that feed one mode
            fed = [start + side + 2 * index for index in range(len(couplings))]
            left = [start + 1 - side + 2 * index for index in range(len(couplings))]
            for i, port in enumerate(left):
                modulation[:, port, fed[i]] += 1.0
                for j, other in enumerate(fed):
                    modulation[:, port, other] -= couplings[i] * couplings[j] * ramp
            modes.append((growth, held, ramp, fed + missing, left + missing, [*couplings, *([0.0] * len(missing))]))
    if not modes:
        nothing, no_ports = np.zeros((0, size), dtype=np.complex128), np.zeros((0, 2), dtype=np.int64)
        return modulation, (nothing, nothing, nothing, no_ports, no_ports, np.zeros((0, 2)))
    growth, held, ramp, fed, left, couplings = zip(*modes)
    return modulation, (*(np.array(values, dtype=np.complex128) for values in (growth, held, ramp)),
                        *(np.array(values, dtype=np.int64) for values in (fed, left)),
                        np.array(couplings, dtype=np.float64))


# ---- time loop ----
def _march(history, returned, kernels, active, now, inverse, modulation, growth, held, ramp, fed_by, leaves_by,
           couplings, numbers, reacts, rotation, kicks, explicit, step, substeps):
    """Fill history (q, lags + samples) of the waves out of lasers and modulators from sample 1 on (sample 0 and the
    light of given lasers are in it) and returned (lasers, samples) into the lasers. kernels (q, q, lags): lag `lags`
    first; inverse (n, r, r): (1 - now modulation)^-1 among the modulators; numbers (lasers, 8): 1 / tau_p, alpha / 2,
    c, 1 / tau_n, eps, kappa, P0, mean power of a kick; rotation (lasers, samples): phase factor of the free-running
    laser; explicit: no light returns to a laser within a step. Returns the first sample that did not settle, or -1."""
    ports, lags = kernels.shape[0], kernels.shape[2]
    lasers, period, modes = reacts.shape[0], modulation.shape[0], growth.shape[0]
    faces, samples = ports - lasers, history.shape[1] - lags
    past = np.zeros(ports, dtype=np.complex128)
    rest, right = np.zeros(faces, dtype=np.complex128), np.zeros(faces, dtype=np.complex128)
    into, out = np.zeros(faces, dtype=np.complex128), np.zeros(faces, dtype=np.complex128)
    emitted, amplitude = np.zeros(lasers, dtype=np.complex128), np.zeros(lasers, dtype=np.complex128)
    received, before = np.zeros(lasers, dtype=np.complex128), np.zeros(lasers, dtype=np.complex128)
    next_amplitude = np.zeros(lasers, dtype=np.complex128)
    gain, next_gain = np.zeros(lasers), np.zeros(lasers)
    stored, coupled = np.zeros(modes, dtype=np.complex128), np.zeros(modes, dtype=np.complex128)
    kept = np.zeros(modes, dtype=np.complex128)
    for l in range(lasers):
        if reacts[l]:
            amplitude[l] = history[l, lags] * np.conj(rotation[l, 0])
    for k in range(1, samples):
        place, phase = lags + k, k % period
        for i in range(ports):
            total = 0.0 + 0.0j
            for j in range(ports):
                if active[i, j]:
                    total += np.dot(kernels[i, j], history[j, place - lags:place])
            past[i] = total
        for i in range(faces):
            rest[i] = 0.0
        for m in range(modes):
            kept[m] = growth[m, phase] * stored[m] + held[m, phase] * coupled[m]
            for p in range(2):
                if leaves_by[m, p] >= 0:
                    rest[leaves_by[m, p]] = -couplings[m, p] * kept[m]
        for l in range(lasers):
            emitted[l] = amplitude[l] * rotation[l, k] if reacts[l] else history[l, place]
        change, agreed = np.inf, False
        for sweep in range(_SWEEPS):
            if faces > 0:
                for i in range(faces):
                    total = past[lasers + i]
                    for j in range(lasers):
                        total += now[lasers + i, j] * emitted[j]
                    for j in range(faces):
                        total += now[lasers + i, lasers + j] * rest[j]
                    right[i] = total
                into = np.dot(inverse[phase], right)
                out = np.dot(modulation[phase], into) + rest
            for l in range(lasers):
                if reacts[l]:
                    total = past[l]
                    for j in range(lasers):
                        total += now[l, j] * emitted[j]
                    for j in range(faces):
                        total += now[l, lasers + j] * out[j]
                    received[l] = total * np.conj(rotation[l, k])
            if sweep > 0 and (explicit or change <= _AGREED):
                agreed = True
                break
            change = 0.0
            for l in range(lasers):
                if not reacts[l]:
                    continue
                loss, half_alpha, load, recovery = numbers[l, 0], numbers[l, 1], numbers[l, 2], numbers[l, 3]
                compression, kappa, free, added = numbers[l, 4], numbers[l, 5], numbers[l, 6], numbers[l, 7]
                field, carriers = amplitude[l], gain[l]
                for m in range(substeps):
                    slope_field, slope_carriers = 0.0 + 0.0j, 0.0
                    sum_field, sum_carriers = 0.0 + 0.0j, 0.0
                    for stage in range(4):
                        ahead = 0.0 if stage == 0 else (1.0 if stage == 3 else 0.5)
                        weight = 1.0 / 6.0 if (stage == 0 or stage == 3) else 1.0 / 3.0
                        a = field + ahead * step * slope_field
                        n = carriers + ahead * step * slope_carriers
                        light = before[l] + (received[l] - before[l]) * ((m + ahead) / substeps)
                        power = a.real * a.real + a.imag * a.imag
                        growing = (loss * (1.0 + compression * free) + n) / (1.0 + compression * power)
                        slope_field = (0.5 * (growing - loss) + 1j * (half_alpha * n)) * a + kappa * light
                        slope_carriers = -recovery * n - load * (growing * power - loss * free)
                        sum_field += weight * slope_field
                        sum_carriers += weight * slope_carriers
                    field += step * sum_field
                    carriers += step * sum_carriers
                power = field.real * field.real + field.imag * field.imag
                field += kicks[l, k]
                gained = field.real * field.real + field.imag * field.imag - power
                next_gain[l] = carriers - load * (gained - added)
                next_amplitude[l] = field
                light = field * rotation[l, k]
                change = max(change, abs(light - emitted[l]) / math.sqrt(free))
                emitted[l] = light
        if not agreed:
            return k
        for l in range(lasers):
            history[l, place] = emitted[l]
            returned[l, k] = received[l] * rotation[l, k]
            if reacts[l]:
                amplitude[l], gain[l], before[l] = next_amplitude[l], next_gain[l], received[l]
        for i in range(faces):
            history[lasers + i, place] = out[i]
        for m in range(modes):
            total = 0.0 + 0.0j
            for p in range(2):
                if fed_by[m, p] >= 0:
                    total += couplings[m, p] * into[fed_by[m, p]]
            stored[m] = kept[m] + ramp[m, phase] * total
            coupled[m] = total
    return -1


def _march_numba(numba):
    return numba.njit(cache=True)(_march)


# ---- the run ----
def react(checked, sources, operators, faces, rows, between, s, probe, step, estimates) -> dict:
    """{laser: (its light over one period (n,), its frequency offset on a spectral line [Hz], LaserReaction)} of the
    lasers that react. sources {laser: envelope (n,)}: the light of all others. operators: (parts.TwoWayFactor or
    TwoWayRing, slice of its faces) of the driven modulators with together `faces` ports. s (n, l + m, l + m), FFT
    order: the S matrix of everything else, out of and into the l lasers and the m faces `rows`; probe(offsets [Hz],
    ascending) -> the same there; between: pairs (i, j) of faces joined to each other; estimates {laser:
    FeedbackEstimate} go into the results."""
    from ..core.kernels import host_twin
    lights = [checked.parts[name].light for name in sources]
    lasers, size, period = len(lights), s.shape[0], s.shape[0] * step
    offsets, edge = np.array([light.frequency_offset for light in lights]), _pass_band(checked, step)
    reacts = np.array([light.dynamics is not None for light in lights])
    modulation, rings = _modulators(operators, faces, size)

    # the paths that end at a reacting laser, over the modulators
    index = {int(port): place for place, port in enumerate((*range(lasers), *(lasers + rows)))}
    paths = np.zeros((lasers + faces,) * 2, dtype=bool)
    placed = np.array(list(index), dtype=np.intp)
    paths[np.ix_(placed, placed)] = np.abs(s).max(axis=0) > _NO_LIGHT
    for i, j in between:
        paths[lasers + i, lasers + j] = True
    through = np.any(modulation != 0.0, axis=0)
    leads = np.concatenate((reacts, np.zeros(faces, dtype=bool)))
    for _ in range(faces):
        useful = np.any(paths & leads[:, None], axis=0)[lasers:]
        leads[lasers:] = np.any(through & useful[:, None], axis=0)
    paths &= leads[:, None]

    powers = np.array([light.power for light in lights])
    turns = 2.0 * math.pi * step * np.concatenate((offsets, np.full(faces, float(powers @ offsets) / powers.sum())))
    now, later, slopes = _responses(s, paths, index, edge, step, turns)
    if slopes:
        _check_echoes(checked, probe, index, slopes, edge, offsets, period)
    lags = max((response.size for response in later.values()), default=1)
    kernels = np.zeros((lasers + faces, lasers + faces, lags), dtype=np.complex128)
    for (i, j), response in later.items():
        kernels[i, j, lags - response.size:] = response[::-1]
    active = np.any(kernels != 0.0, axis=2)
    laser, face = slice(None, lasers), slice(lasers, None)
    try:
        inverse = np.linalg.inv(np.eye(faces) - now[face, face] @ modulation)
    except np.linalg.LinAlgError:
        _fail(checked, ('analysis',), 'light circulates through a modulator without any loss: add loss or move the '
                                      'wavelength')
    at_once = now[laser, laser] + now[laser, face] @ modulation @ inverse @ now[face, laser]
    explicit = bool(np.max(np.abs(at_once[:, reacts][:, :, reacts])) <= 1e-13)

    before = run_in_periods(checked, period) * size
    samples = before + size + 1                            # the last one closes the period
    rotation = np.exp(2j * math.pi * step * offsets[:, None] * (np.arange(samples) - before))
    history = np.zeros((lasers + faces, lags + samples), dtype=np.complex128)
    returned, kicks = np.zeros((lasers, samples), dtype=np.complex128), np.zeros((lasers, samples),
                                                                                 dtype=np.complex128)
    numbers, fastest = np.zeros((lasers, 8)), 0.0
    for place, (name, light) in enumerate(zip(sources, lights)):
        dynamics = light.dynamics
        if dynamics is None:
            history[place, lags:] = np.resize(sources[name], samples)
            continue
        added = dynamics.emission * step
        numbers[place] = (dynamics.loss, 0.5 * dynamics.linewidth_enhancement, dynamics.load,
                          1.0 / dynamics.carrier_lifetime, dynamics.compression, dynamics.coupling, dynamics.power,
                          added)
        fastest = max(fastest, dynamics.damping + 2.0 * math.pi * dynamics.relaxation_frequency
                      + dynamics.coupling * dynamics.enhancement)
        history[place, lags] = math.sqrt(dynamics.power) * rotation[place, 0]
        if added > 0.0:
            drawn = np.random.default_rng((checked.settings['seed'], 0, place)).standard_normal((samples, 2))
            kicks[place] = math.sqrt(0.5 * added) * (drawn[:, 0] + 1j * drawn[:, 1])
    substeps = int(math.ceil(step * fastest / _STEP_RATE))
    with np.errstate(over='ignore', invalid='ignore'):     # judged below
        stopped = host_twin('photonic_circuit.laser_feedback', _march, _march_numba)(
            history, returned, kernels, active, now, inverse, modulation, *rings, numbers, reacts, rotation, kicks,
            explicit, step / substeps, substeps)
    if stopped >= 0:
        _fail(checked, ('analysis', LINK, 'samples_per_symbol'),
              f'the light that returns within one time step and {", ".join(checked.reacting_lasers)} did not agree at '
              f'{stopped * step:.4g} s: more samples per symbol, or weaker reflections next to the laser')
    result = {}
    for place, (name, light) in enumerate(zip(sources, lights)):
        if light.dynamics is None:
            continue
        waves = history[place, lags:]
        if not np.max(np.abs(waves)) ** 2 <= _GROWN * light.power:                              # nan too
            _fail(checked, ('instances', name), 'the light of this laser grows without bound: so much light comes back '
                                                'that its rate equations do not hold')
        result[name] = _kept(light, waves, returned[place], before, size, step, estimates.get(name))
    return result


def _kept(light, waves, returned, before, size, step, estimate) -> tuple:
    """(light, frequency offset, LaserReaction) of a laser from its last two periods."""
    last, previous = waves[before:before + size + 1], waves[before - size:before]
    advance = float(np.sum(np.angle(last[1:] * last[:-1].conj())))
    line = round(advance / (2.0 * math.pi))
    closing = np.exp(-1j * (advance - 2.0 * math.pi * line) * np.arange(size) / size)
    last = last[:-1]
    power = np.abs(last) ** 2
    mean = float(np.mean(power))
    sizes = np.linalg.norm(last), np.linalg.norm(previous)
    difference = math.sqrt(max(0.0, float(sizes[0] ** 2 + sizes[1] ** 2 - 2.0 * abs(np.vdot(previous, last))))) / float(
        sizes[0])
    noisy = light.dynamics.emission > 0.0
    reaction = LaserReaction(advance / (2.0 * math.pi * size * step) - light.frequency_offset, mean / light.power,
                             float(np.std(power)) / mean, difference, None if noisy else difference <= _REPEATS,
                             returned[before:before + size] * closing, estimate)
    return last * closing, line / (size * step), reaction


def check_band(checked, step):
    """Issues where the responses, 0 at the end of the band of the samples or of a part's data and whole up to half of
    it, would lose what a laser reacts to (validation calls it for a link)."""
    edge = _pass_band(checked, step)
    for name, light in checked.reacting_lasers.items():
        needed = 2.0 * (abs(light.frequency_offset) + 4.0 * light.dynamics.relaxation_frequency)
        if edge <= 0.0:
            checked.add('error', ('instances', name), 'the data of a component do not reach the frequency of the '
                                                      'analysis on both sides: this laser cannot react to its echo')
        elif edge < needed:
            try:
                checked.model_check(('instances', name)).refuse(
                    f'the response of the circuit is known to {edge:.4g} Hz from the frequency of the analysis; the '
                    f'reaction of this laser needs {needed:.4g} Hz: more samples per symbol, or data over more '
                    'wavelengths', 'light that comes back loses its faster changes and acts on the laser too weakly')
            except ValueError as error:
                checked.add('error', ('instances', name), str(error))


def _fail(checked, path, message):
    checked.add('error', path, message)
    checked.raise_errors()


def march_bytes(checked, lasers, faces, size, step) -> int:
    """Memory of `react` at most: responses as long as the pattern."""
    samples = (run_in_periods(checked, size * step) + 2) * size
    ports = lasers + faces
    return 16 * (ports * samples + 4 * lasers * samples + 2 * ports ** 2 * size + 4 * size * faces ** 2)
