"""Analysis of a received pattern (host numpy, scipy.special): delay against the sent pattern, eye diagram, levels,
extinction ratio and Q factors, bit error rate estimated from the noise-free signal and its noise, or counted with a
confidence interval.

Waveforms (n,) or, for repeats of the pattern with fresh noise, (repeats, n), n = symbols x samples_per_symbol, hold the
repeating pattern `symbols` (0 .. L - 1, all of them present) after some delay, found as the largest correlation with
the sent levels: no clock recovery. The correlation also gives the polarity (`inverted`: a higher symbol gives a lower
signal, a falling modulator slope). Extinction ratio and modulation amplitude compare the highest with the lowest level,
whichever symbol that is: they have no sign, and only `inverted` tells the polarity.
After the delay, sample p of every symbol belongs to `phase` p. `skip` leaves out that many symbols at each end of the
pattern, where a record that is not periodic does not fit itself (signals header).

Estimated bit error rate. The noise-free sample x of every symbol of the pattern, with the intersymbol interference it
carries, has Gaussian noise of its own standard deviation. A threshold t_j between the levels j - 1 and j is crossed
the wrong way with Phi(+-(t_j - x) / sigma), and each one crossed changes the number of wrong bits by a fixed w_cj, so
    BER = 1 / (M log2 L) sum_symbols sum_j w_cj Phi(+-(t_j - x) / sigma)
with w_cj for the sent level c from the Gray code (negative for some far crossings): exact for Gaussian noise. Each t_j
minimises its own crossings, for every phase, and the phase with the lowest rate counts. Logarithms keep rates below
1e-300.

Polarity. An inverted eye counts as good (EITHER). A receiver that expects the other sign samples the same eye at the
same moment and thresholds, as these follow from the signal alone, and gives L - 1 - d where d would be right:
`mirrored`. Its rate counts the wrong bits w(c, L - 1 - d) between what was sent and that, first those without any
crossing, then the change at each one as above: 1 - BER with two levels, 1/2 in a clear eye with four (Gray code: one of
the two bits turns over).

The pattern must hold every sequence of symbols the memory of the link can tell apart: 2^7 - 1 bits for up to 7 bits of
it. Noise is taken as known at each sample; what the envelope itself carries (drawn laser noise) acts like interference
and needs a pattern long enough to sample it."""
import math
from dataclasses import dataclass

import numpy as np

from .signals import GRAY, drive_waveform, real_waveform

EITHER, NORMAL, INVERTED = 'either', 'normal', 'inverted'
POLARITIES = (EITHER, NORMAL, INVERTED)  # of the eye a receiver takes; normal: a higher symbol gives more signal
_AMBIGUOUS = 0.9                         # correlation at another delay over the best one
_ZOOMS, _CANDIDATES = 4, 16              # threshold search: 16 intervals, then twice one of them, ...


@dataclass(frozen=True, eq=False)
class EyeLevels:
    """Sampling point, decision thresholds and level statistics there; per level (L,), per eye between neighbouring
    levels (L - 1,)."""
    delay: int                           # samples from the start of the record to the first symbol
    phase: int                           # sample within the symbol
    inverted: bool                       # a higher symbol gives a lower signal
    means: np.ndarray
    deviations: np.ndarray               # interference, and noise where the waveform or `noise` holds it
    thresholds: np.ndarray
    mirrored: bool = False               # decided by a receiver of the other polarity (header)

    @property
    def q_factors(self):
        """|mean difference| / (sum of the standard deviations) of each eye."""
        return np.abs(np.diff(self.means)) / (self.deviations[1:] + self.deviations[:-1])

    @property
    def extinction_ratio(self):
        """Highest over lowest mean level, >= 1 for either polarity; of an optical power, not of a signal with an offset
        or without zero frequency."""
        return float(np.max(self.means) / np.min(self.means))

    @property
    def modulation_amplitude(self):
        """Highest minus lowest mean level, >= 0 for either polarity (outer OMA of an optical power)."""
        return float(np.ptp(self.means))


@dataclass(frozen=True, eq=False)
class BitErrorEstimate:
    """Bit error rate from Gaussian noise (module header) at the best phase and thresholds."""
    log10_ber: float
    levels: EyeLevels                    # with the optimised thresholds: the decision for count_errors
    phase_log10_ber: np.ndarray          # (samples_per_symbol,), the bathtub curve; inf: levels out of order

    @property
    def ber(self):
        """0 below the smallest float."""
        return 10.0 ** self.log10_ber

    @property
    def equivalent_q(self):
        """Q of 1/2 erfc(Q / sqrt(2)) = ber."""
        from scipy.special import ndtri_exp
        return -float(ndtri_exp(self.log10_ber * math.log(10.0)))


@dataclass(frozen=True)
class BitErrorCount:
    """Counted errors with the exact (Clopper-Pearson) confidence interval of the rate."""
    errors: int
    bits: int
    lower: float
    upper: float

    @property
    def ber(self):
        return self.errors / self.bits


@dataclass(frozen=True, eq=False)
class EyeDiagram:
    """Folded waveform: traces (m, t) over times (t,) in symbol periods around the sampling point, and their histogram
    (t, bins) between amplitude edges (bins + 1,)."""
    times: np.ndarray
    traces: np.ndarray
    edges: np.ndarray
    histogram: np.ndarray


# ---- pattern ----
def _pattern(waveform, symbols, samples):
    """Validated (waveform (..., n), symbols (M,), number of levels)."""
    waveform, symbols = real_waveform('waveform', waveform), np.asarray(symbols)
    if symbols.ndim != 1 or symbols.size < 2 or not np.issubdtype(symbols.dtype, np.integer) or np.min(symbols) < 0:
        raise ValueError('symbols must be a 1D array of at least 2 integers >= 0')
    if samples != int(samples) or samples < 2 or waveform.shape[-1] != symbols.size * samples:
        raise ValueError(f'the waveform has {waveform.shape[-1]} samples, the pattern {symbols.size} symbols of '
                         f'{samples!r} samples')
    levels = 2 if np.max(symbols) < 2 else 4
    if np.max(symbols) > 3:
        raise ValueError(f'symbols must lie in 0 .. 3, got {np.max(symbols)}')
    return waveform, symbols, levels


def find_delay(waveform, symbols, samples_per_symbol):
    """(delay in samples, inverted) of the pattern in a waveform; ValueError if another delay fits almost as well."""
    waveform, symbols, levels = _pattern(waveform, symbols, samples_per_symbol)
    mean = waveform.reshape(-1, waveform.shape[-1]).mean(axis=0)
    sent = np.fft.rfft(drive_waveform(symbols, np.arange(levels) - np.mean(symbols), samples_per_symbol))
    correlation = np.fft.irfft(np.fft.rfft(mean - np.mean(mean)) * sent.conj(), mean.size)
    delay = int(np.argmax(np.abs(correlation)))
    peak = correlation[delay]
    if not abs(peak) > 1e-12 * mean.size * np.max(np.abs(mean)):
        raise ValueError('find_delay: the waveform does not follow the pattern (constant signal?)')
    lags = delay + samples_per_symbol * np.arange(symbols.size)
    alike = np.abs(correlation[lags % mean.size]) > _AMBIGUOUS * abs(peak)
    spectrum = np.fft.rfft(symbols - np.mean(symbols))
    repeats = np.fft.irfft(spectrum.real ** 2 + spectrum.imag ** 2, symbols.size)       # its own maxima: equal patterns
    alike &= repeats < (1.0 - 1e-9) * repeats[0]
    if np.any(alike):
        raise ValueError(f'find_delay: the pattern fits as well {int(np.argmax(alike))} symbols later (or inverted): '
                         'send one without such symmetry (prbs), or pass the delay')
    return delay, bool(peak < 0.0)


def _folded(waveform, delay, symbols, samples, skip):
    """(samples (..., M', samples), symbols (M',)) without the skipped ones."""
    if skip != int(skip) or skip < 0 or 2 * skip >= symbols.size - 1:
        raise ValueError(f'skip must be an integer >= 0 that leaves symbols, got {skip!r} of {symbols.size}')
    kept = slice(int(skip), symbols.size - int(skip))
    folded = np.roll(waveform, -int(delay), axis=-1).reshape(waveform.shape[:-1] + (symbols.size, int(samples)))
    return folded[..., kept, :], symbols[kept]


def _statistics(folded, symbols, levels, noise=None):
    """Mean and standard deviation (L, samples) of each level."""
    means, deviations = np.empty((2, levels, folded.shape[-1]))
    for level in range(levels):
        chosen = symbols == level
        if not np.any(chosen):
            raise ValueError(f'the pattern (without the skipped symbols) holds no symbol {level}: use a longer one')
        values = folded[..., chosen, :].reshape(-1, folded.shape[-1])
        means[level] = values.mean(axis=0)
        variance = values.var(axis=0)
        if noise is not None:
            variance = variance + np.mean(noise[chosen] ** 2, axis=0)
        deviations[level] = np.sqrt(variance)
    return means, deviations


# ---- levels and eye ----
def eye_levels(waveform, symbols, samples_per_symbol, noise=None, delay=None, skip=0) -> EyeLevels:
    """Level statistics at the phase with the largest smallest Q factor, of an optical power, a noise-free signal (with
    `noise` (n,) its standard deviations) or noisy repeats. Thresholds where both neighbouring levels have the same
    distance in standard deviations. delay: (samples, inverted) instead of find_delay."""
    waveform, symbols, levels = _pattern(waveform, symbols, samples_per_symbol)
    delay, inverted = find_delay(waveform, symbols, samples_per_symbol) if delay is None else delay
    folded, sent = _folded(waveform, delay, symbols, samples_per_symbol, skip)
    if noise is not None:
        noise, _ = _folded(_noise(noise, symbols.size * samples_per_symbol), delay, symbols, samples_per_symbol, skip)
    means, deviations = _statistics(folded, sent, levels, noise)
    gaps = np.diff(means, axis=0) * (-1.0 if inverted else 1.0)
    floor = 1e-9 * np.max(np.abs(gaps))                                      # a noise-free eye without interference
    spread = deviations + floor
    quality = np.min(gaps / (spread[1:] + spread[:-1]), axis=0)
    phase = int(np.argmax(quality))
    if not quality[phase] > 0.0:
        raise ValueError(f'eye_levels: the mean levels {means[:, phase]} do not follow the order of the symbols (a '
                         'modulator driven over its maximum?)')
    lower, upper = means[:-1, phase], means[1:, phase]
    left, right = spread[:-1, phase], spread[1:, phase]
    return EyeLevels(int(delay), phase, bool(inverted), means[:, phase], deviations[:, phase],
                     (lower * right + upper * left) / (left + right))


def eye_diagram(waveform, samples_per_symbol, levels, span=2, bins=128, skip=0) -> EyeDiagram:
    """Traces of `span` symbol periods centred on the sampling point of `levels` (EyeLevels), one per symbol, and
    their histogram with `bins` amplitude bins."""
    waveform, samples = real_waveform('waveform', waveform), int(samples_per_symbol)
    count, size = waveform.shape[-1] // samples, waveform.shape[-1]
    half, bins = int(round(0.5 * span * samples)), int(bins)
    if size != count * samples or not 1 <= half <= size or bins < 1 or not 0 <= 2 * skip < count:
        raise ValueError(f'eye_diagram: {size} samples do not make symbols of {samples_per_symbol!r}, or span '
                         f'{span!r}, bins {bins!r}, skip {skip!r} do not fit')
    shifts = np.arange(-half, half + 1)
    index = levels.delay + levels.phase + samples * np.arange(int(skip), count - int(skip))[:, None] + shifts
    traces = waveform[..., index % size].reshape(-1, shifts.size)
    edges = np.linspace(np.min(traces), np.max(traces), bins + 1)
    width = edges[-1] - edges[0]
    row = np.minimum((traces - edges[0]) * (bins / width if width > 0.0 else 0.0), bins - 1).astype(np.int64)
    histogram = np.bincount((np.arange(shifts.size) * bins + row).ravel(), minlength=shifts.size * bins)
    return EyeDiagram(shifts / samples, traces, edges, histogram.reshape(shifts.size, bins))


# ---- bit error rate ----
def _noise(noise, size) -> np.ndarray:
    noise = np.asarray(noise, dtype=np.float64)
    if noise.shape not in ((), (size,)) or not np.all(np.isfinite(noise)) or np.any(noise < 0.0):
        raise ValueError(f'noise must hold finite standard deviations >= 0, one or ({size},), got shape {noise.shape}')
    return np.broadcast_to(noise, (size,))


def _wrong_bits(levels, mirrored=False) -> np.ndarray:
    """(sent, decided) number of wrong bits; mirrored: decided counts the levels from the wrong end."""
    codes = GRAY[:levels]
    wrong = np.bitwise_count(codes[:, None] ^ codes[None, :]).astype(np.int64)
    return wrong[:, ::-1] if mirrored else wrong


def _crossing_weights(wrong, sent) -> np.ndarray:
    """w_cj of the header: (thresholds, symbols, 1)."""
    change = np.diff(wrong, axis=1)                        # of the wrong bits from decision j - 1 to j
    return np.array([np.where(sent >= j, -change[sent, j - 1], change[sent, j - 1])
                     for j in range(1, wrong.shape[1])])[:, :, None]


def _log_mean_crossing(threshold, values, noise, side):
    """log of the mean probability to cross `threshold` (samples,) the wrong way."""
    from scipy.special import log_ndtr, logsumexp
    return logsumexp(log_ndtr(side * (threshold - values) / noise), axis=0) - math.log(values.shape[0])


def estimate_ber(signal, noise, symbols, samples_per_symbol, delay=None, skip=0, polarity=EITHER) -> BitErrorEstimate:
    """Bit error rate (module header) of a noise-free signal (n,) with the standard deviations `noise` ((n,) or one
    number), both as Receiver.detect gives them. delay: (samples, inverted) instead of find_delay. polarity: of the eye
    the receiver takes (POLARITIES); one of the other sign has the rate of its mirrored decisions."""
    from scipy.special import log_ndtr
    if polarity not in POLARITIES:
        raise ValueError(f"estimate_ber: polarity must be one of {', '.join(POLARITIES)}, got {polarity!r}")
    signal, symbols, levels = _pattern(signal, symbols, samples_per_symbol)
    if signal.ndim != 1:
        raise ValueError('estimate_ber: the signal must be one noise-free period (n,)')
    noise = _noise(noise, signal.size)
    if not np.min(noise) > 0.0:
        raise ValueError('estimate_ber: a signal without noise has no error rate (Receiver.noise_current)')
    delay, inverted = find_delay(signal, symbols, samples_per_symbol) if delay is None else delay
    values, sent = _folded(signal, delay, symbols, samples_per_symbol, skip)
    noise, _ = _folded(noise, delay, symbols, samples_per_symbol, skip)
    means, deviations = _statistics(values, sent, levels, noise)
    turn = -1.0 if inverted else 1.0
    values, thresholds, crossings = turn * values, [], []
    for j in range(1, levels):
        side = np.where(sent >= j, 1.0, -1.0)[:, None]
        low, high = turn * means[j - 1], turn * means[j]
        for _ in range(_ZOOMS):
            grid = low + (high - low) * (np.arange(_CANDIDATES + 1) / _CANDIDATES)[:, None]
            rates = np.array([_log_mean_crossing(threshold, values, noise, side) for threshold in grid])
            best, column = np.argmin(rates, axis=0), np.arange(rates.shape[1])
            low = grid[np.maximum(best - 1, 0), column]
            high = grid[np.minimum(best + 1, _CANDIDATES), column]
        thresholds.append(grid[best, column])
        crossings.append(log_ndtr(side * (thresholds[-1] - values) / noise))
    crossings, weights = np.array(crossings), _crossing_weights(_wrong_bits(levels), sent)
    largest = np.max(crossings, axis=(0, 1))
    total = np.sum(weights * np.exp(crossings - largest), axis=(0, 1))
    ordered = np.all(turn * np.diff(means, axis=0) > 0.0, axis=0) & (total > 0.0)
    if not np.any(ordered):
        raise ValueError('estimate_ber: the mean levels do not follow the order of the symbols at any phase (a '
                         'modulator driven over its maximum?)')
    rates = np.where(ordered, (largest + np.log(np.where(ordered, total, 1.0))
                               - math.log(sent.size * (levels // 2))) / math.log(10.0), math.inf)
    phase, mirrored = int(np.argmin(rates)), polarity != EITHER and inverted != (polarity == INVERTED)
    if mirrored:                                           # as `total`, and what is wrong without any crossing
        wrong = _wrong_bits(levels, True)
        total = np.sum(wrong[sent, sent]) + np.sum(_crossing_weights(wrong, sent) * np.exp(crossings), axis=(0, 1))
        rates = np.where(ordered, np.log10(np.where(ordered, total, 1.0) / (sent.size * (levels // 2))), math.inf)
    at = EyeLevels(int(delay), phase, bool(inverted), means[:, phase], deviations[:, phase],
                   turn * np.array(thresholds)[:, phase], mirrored)
    return BitErrorEstimate(float(rates[phase]), at, rates)


def count_errors(waveform, symbols, samples_per_symbol, levels, skip=0, confidence=0.95) -> BitErrorCount:
    """Decide a noisy waveform ((n,) or (repeats, n)) at the sampling point and thresholds of `levels` (EyeLevels, best
    of estimate_ber or of another noise record: thresholds fitted to the same few errors count too few) and count wrong
    bits. The interval holds the rate with the given confidence when the errors are independent; without errors
    `upper` is the bound."""
    from scipy.special import betaincinv
    waveform, symbols, count = _pattern(waveform, symbols, samples_per_symbol)
    if not 0.0 < confidence < 1.0:
        raise ValueError(f'confidence must lie in (0, 1), got {confidence!r}')
    turn = -1.0 if levels.inverted else 1.0
    thresholds = turn * np.asarray(levels.thresholds)
    if thresholds.shape != (count - 1,) or np.any(np.diff(thresholds) <= 0.0):
        raise ValueError(f'count_errors: {count} levels need {count - 1} thresholds in the order of the levels, got '
                         f'{levels.thresholds}')
    folded, sent = _folded(waveform, levels.delay, symbols, samples_per_symbol, skip)
    decided = np.searchsorted(thresholds, turn * folded[..., levels.phase])
    errors = int(np.sum(_wrong_bits(count, levels.mirrored)[sent, decided]))
    bits, tail = decided.size * (count // 2), 0.5 * (1.0 - confidence)
    return BitErrorCount(errors, bits,
                         0.0 if errors == 0 else float(betaincinv(errors, bits - errors + 1, tail)),
                         1.0 if errors == bits else float(betaincinv(errors + 1, bits - errors, 1.0 - tail)))


def sensitivity(envelope, time_step, receiver, symbols, samples_per_symbol, powers, relative_intensity_noise=0.0,
                skip=0) -> np.ndarray:
    """log10 of the estimated bit error rate at mean received powers [W] (k,), the envelope attenuated to each; the
    power at a target rate is np.interp(-12, result[::-1], powers[::-1]) of a falling curve."""
    mean = float(np.mean(np.abs(np.asarray(envelope)) ** 2))
    if not mean > 0.0:
        raise ValueError('sensitivity: the envelope is dark')
    rates, delay = [], None
    for power in np.atleast_1d(np.asarray(powers, dtype=np.float64)):
        detected = receiver.detect(np.asarray(envelope) * math.sqrt(power / mean), time_step, relative_intensity_noise)
        if delay is None:
            delay = find_delay(detected.signal, symbols, samples_per_symbol)
        rates.append(estimate_ber(detected.signal, detected.noise, symbols, samples_per_symbol, delay, skip).log10_ber)
    return np.array(rates)
