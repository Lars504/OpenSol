"""Peak searches: where a number y(x) is largest or smallest inside a range, with the line's height, width and Q, in few
evaluations. PeakSearch proposes one x at a time (ask / tell); SweepSpec.peak_value runs it on a parameter sweep,
api.find_peak on a model and api.find_function_peak on any function. numpy only."""
import math

import numpy as np

from .analytic import fano_line, fano_line_values, line_extrema

PEAK_KINDS = ('max', 'min')
# 'line': one resonance over a smooth background (analytic.fano_line: Lorentzian or Fano); 'smooth': any single hump
# (parabolas around the extremum, width at half the height)
PEAK_SHAPES = ('line', 'smooth')
PEAK_START_VALUES = {'line': 5, 'smooth': 3}   # fewest start values of a shape
LINE_MISFIT = 0.02      # a settled line may miss a sample by this share of its height; above it is no single line
_WINDOWS = (4.0, 2.5, 1.5)   # samples within this many linewidths of the centre are fitted: the first that fits
_LINE_REACH = 4.0       # half linewidths around the centre that the settled line must describe
_ENOUGH_SAMPLES = 12    # over the line: a fit misses them by what the line differs from the form
_TARGETS = (0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 4.0, -4.0, 3.0, -3.0, 1.5, -1.5)   # offsets in half linewidths
_TARGET_ROOM = 0.35     # a target closer than this [half linewidths] to a sample tells nothing new
_ENDPOINT_SHARE = 1e-9  # x closer than this share of the range are the same


class PeakError(ValueError):
    """No peak could be told: none in the range, at its edge, more than one line, or not settled in the allowed runs."""


class PeakSearch:
    """Proposes the x to evaluate next: value = ask() (None: finished), then tell(value, y) (y nan: it failed), until
    ask() returns None; record() is the peak. The range is that of the start values; the search stays inside it.

    tolerance: share of the linewidth within which position, centre and width must repeat from one fit to the next.
    max_runs: evaluations after the start values. Every failure raises PeakError from ask(), with what the samples
    showed."""

    def __init__(self, start_values, kind='max', shape='line', tolerance=0.01, max_runs=20):
        problem = peak_settings_problem(kind, shape, tolerance, max_runs)
        if problem is not None:
            raise ValueError(problem)
        start = sorted({float(value) for value in start_values})
        if len(start) < PEAK_START_VALUES[shape] or not all(math.isfinite(value) for value in start):
            raise ValueError(f'a peak search (shape {shape}) needs at least {PEAK_START_VALUES[shape]} different '
                             f'finite start values, got {len(start)}')
        self.kind, self.shape, self.tolerance, self.max_runs = kind, shape, float(tolerance), int(max_runs)
        self.lower, self.upper = start[0], start[-1]
        self._open = start
        self._sign = 1.0 if kind == 'max' else -1.0
        self._samples = {}      # x -> sign * y (larger is better), finite ones only
        self._failed = []
        self._newest = None     # the last x told
        self._runs = 0          # evaluations after the start values
        self._last = None       # the record of the fit before
        self._record = None
        self._half_heights = {}

    def tell(self, x, y):
        """The value y at x (nan or not finite: the evaluation failed; it is left out and not asked again)."""
        x, y = float(x), float(y)
        if x in self._open:
            self._open.remove(x)
        else:
            self._runs += 1
        self._newest = x
        if math.isfinite(y):
            self._samples[x] = self._sign * y
        else:
            self._failed.append(x)

    def ask(self):
        """The next x, or None when the peak is known (record())."""
        if self._open:
            return self._open[0]
        if self._record is not None:
            return None
        if len(self._samples) < PEAK_START_VALUES[self.shape]:
            raise PeakError(f'only {len(self._samples)} values could be computed, a peak search (shape {self.shape}) '
                            f'needs {PEAK_START_VALUES[self.shape]}')
        x = np.array(sorted(self._samples))
        y = np.array([self._samples[value] for value in x])
        if not float(np.ptp(y)) > 1e-12 * float(np.max(np.abs(y))):
            raise PeakError(f'there is no peak: the value is {self._sign * y[0]:g} everywhere in {self._range_text()}')
        proposal = (self._line_step if self.shape == 'line' else self._smooth_step)(x, y)
        if proposal is not None and self._runs >= self.max_runs:
            k = int(np.argmax(y))
            best = f'{self._sign * y[k]:g} at {x[k]:g}'
            raise PeakError(f'the peak did not settle within {self.max_runs} further runs (best value so far {best}'
                            + (f'; the last line fitted: centre {self._last["center"]:g}, width '
                               f'{self._last["fwhm"]:g}, largest misfit {self._last["misfit"]:.1%} of its height: a '
                               'large one means more than one line' if self._last is not None
                               and 'misfit' in self._last else '') + ')')
        if proposal is not None and not self._is_new(proposal):
            raise PeakError(f'the search needs the value at {proposal:g}, where the run failed or nothing new is found')
        return proposal

    def record(self) -> dict:
        """The peak: position and height (extremum of the curve), center, fwhm and q = |center| / fwhm of the line (shape
        'smooth': center = position; fwhm and q None where the curve does not fall to half the height inside the
        range), last_change (of position, centre or width between the last two fits, whichever is largest), misfit, line
        (the fano_line; None for 'smooth'), runs (start values included)."""
        if self._record is None:
            raise ValueError('the peak search is not finished')
        return dict(self._record)

    # ---- one line ----
    def _line_step(self, x, y):
        """The next x for a line; None (and the record) once it is settled."""
        fitted = self._fitted_line(x, y)
        if fitted is None:   # no line yet: halve the wider gap beside the best sample
            self._last = None
            return self._beside_best(x, y)
        line, used, (position, height) = fitted
        half = 0.5 * line['fwhm']
        found = {**line, 'position': position, 'height': height}
        before, self._last = self._last, found
        s = (x - line['center']) / half
        contrast = math.hypot(line['amplitude'], line['skew'])
        if before is not None:
            change = max(abs(found[name] - before[name]) for name in ('position', 'center', 'fwhm'))
            shift = (position - line['center']) / half   # the curve is bracketed around the peak and over the line
            bracketed = (np.any(np.abs(s - shift) <= 0.5) and np.any(s <= shift - 0.5) and np.any(s >= shift + 0.5)
                         and np.count_nonzero(np.abs(s) <= 8.0) >= 5
                         and self._newest in x[used])   # else the fit before says nothing new
            for end, side in ((self.lower, 'lower'), (self.upper, 'upper')):
                if change <= 0.2 * line['fwhm'] and abs(position - end) <= 0.5 * half:
                    raise PeakError(f'the peak at {position:g} lies at the {side} edge of {self._range_text()}, which '
                                    f'cuts its line (width {line["fwhm"]:g}): move or widen the range')
            # a line that the fit describes less well than the tolerance: more samples, which allow a narrower window
            described = (line['misfit'] <= self.tolerance
                         or np.count_nonzero(np.abs(s) <= _LINE_REACH) >= _ENOUGH_SAMPLES)
            if change <= self.tolerance * line['fwhm'] and bracketed and described:
                over = np.abs(s) <= _LINE_REACH   # every sample over the line, fitted or not
                line['misfit'] = max(line['misfit'], float(np.max(np.abs(
                    fano_line_values(line, x[over]) - y[over]))) / contrast)
                if line['misfit'] > LINE_MISFIT:
                    raise PeakError(
                        f'the samples around {position:g} do not follow one line: a Lorentzian or Fano line on a '
                        f'straight background misses them by up to {line["misfit"]:.1%} of its height (centre '
                        f'{line["center"]:g}, width {line["fwhm"]:g}). Two lines overlap, or this is no resonance: '
                        "narrow the range to one line, or use the shape 'smooth'")
                best = int(np.argmax(y))
                if y[best] > height + LINE_MISFIT * contrast:
                    raise PeakError(f'the line at {position:g} ({self._sign * height:g}) is not the extremum of the '
                                    f'range: {self._sign * y[best]:g} at {x[best]:g}; narrow the range to the line '
                                    'that is wanted')
                self._record = {'position': position, 'height': self._sign * height, 'center': line['center'],
                                'fwhm': line['fwhm'], 'q': line['q'], 'last_change': change, 'misfit': line['misfit'],
                                'line': {**line, **{name: self._sign * line[name] for name in
                                                    ('amplitude', 'skew', 'offset', 'slope')}},
                                'kind': self.kind, 'shape': self.shape,
                                'runs': len(self._samples) + len(self._failed)}
                return None
        shift = (position - line['center']) / half
        for target in _TARGETS:
            value = line['center'] + half * (target + shift)
            if (self.lower <= value <= self.upper and np.min(np.abs(x - value)) >= _TARGET_ROOM * half
                    and self._is_new(value)):
                return float(value)
        # every target has its sample: between the two widest neighbours over the line
        inside = np.nonzero(np.abs(s) <= 2.0 * _LINE_REACH)[0]
        if inside.size < 2:
            return self._beside_best(x, y)
        gap = int(inside[int(np.argmax(np.diff(x[inside])))])
        return 0.5 * float(x[gap] + x[gap + 1])

    def _fitted_line(self, x, y):
        """(line, indices of its samples, (position, height)) of the samples around the last centre (first: all, then
        those nearest to the best one), None while no line with an extremum of the kind inside the range fits."""
        windows = []
        if self._last is not None:
            distance = np.abs(x - self._last['center'])
            for reach in _WINDOWS:   # narrower where a wide one holds more than the line
                near = np.nonzero(distance <= reach * self._last['fwhm'])[0]
                windows.append(near if near.size >= 7 else np.sort(np.argsort(distance, kind='stable')[:7]))
        else:
            distance = np.abs(x - x[int(np.argmax(y))])
            windows += [np.arange(x.size), np.sort(np.argsort(distance, kind='stable')[:7])]
        fallback = None
        for used in windows:
            skewed, sloped = used.size >= 6, used.size >= 8   # always one sample more than numbers
            try:
                line = fano_line(x[used], y[used], skewed, sloped)
            except ValueError:
                continue
            peak = line_extrema(line)[0]
            if peak is None or not self.lower <= peak[0] <= self.upper or not (
                    abs(peak[0] - line['center']) <= 1.5 * line['fwhm']):
                continue   # a dip, a line outside the range or a hump of the background
            contrast = math.hypot(line['amplitude'], line['skew'])
            if peak[1] < y.max() - LINE_MISFIT * contrast and self._last is None:
                continue   # another feature than the best sample's
            if line['misfit'] <= self.tolerance:
                return line, used, peak
            if fallback is None or line['misfit'] < fallback[0]['misfit']:
                fallback = line, used, peak
        return fallback

    def _beside_best(self, x, y):
        """Middle of the wider gap beside the best sample; PeakError when that sample is the end of the range."""
        k = int(np.argmax(y))
        if k in (0, x.size - 1):
            end = 'lower' if k == 0 else 'upper'
            raise PeakError(f'the {"largest" if self.kind == "max" else "smallest"} value lies at the {end} edge of '
                            f'{self._range_text()} ({self._sign * y[k]:g} at {x[k]:g}) and the samples show no line '
                            'inside: move or widen the range, or give more start values')
        left, right = x[k] - x[k - 1], x[k + 1] - x[k]
        if max(left, right) <= _ENDPOINT_SHARE * (self.upper - self.lower):
            raise PeakError(f'the samples around {x[k]:g} do not resolve a line')
        return float(x[k] + 0.5 * right if right >= left else x[k] - 0.5 * left)

    # ---- any single hump ----
    def _smooth_step(self, x, y):
        """The next x for a hump: parabolas through the best sample and its neighbours, then the half heights."""
        k = int(np.argmax(y))
        if k in (0, x.size - 1):
            return self._beside_best(x, y)   # raises: the edge
        left, right = x[k - 1] - x[k], x[k + 1] - x[k]
        rise_left, rise_right = y[k - 1] - y[k], y[k + 1] - y[k]
        bend = (rise_left / left - rise_right / right) / (left - right)   # y = y_k + slope d + bend d^2
        slope = rise_left / left - bend * left
        if not bend < 0.0:
            return self._beside_best(x, y)
        offset = float(np.clip(-0.5 * slope / bend, left, right))
        position, height = float(x[k] + offset), float(y[k] + slope * offset + bend * offset * offset)
        scale = math.sqrt(max(height - min(y[k - 1], y[k + 1]), 0.0) / -bend)   # half width of the parabola's cap
        width = self._half_width(x, y, height)
        if width is not None:
            scale = min(scale, width[1] - width[0])
        before, self._last = self._last, {'position': position, 'center': position, 'height': height}
        allowed = self.tolerance * (width[1] - width[0] if width is not None else scale)
        change = math.inf if before is None else abs(position - before['position'])
        if change > allowed:
            # a sample at the top, or (that one exists) in the middle of the wider side: a parabola around a sample
            # far off its top is pulled by the steeper side
            if np.min(np.abs(x - position)) >= max(allowed, 0.1 * min(-left, right)):
                return position
            return float(x[k] + 0.5 * right if right >= -left else x[k] + 0.5 * left)
        if self.kind == 'max' and width is not None:   # the two crossings of half the height
            for side in (0, 1):
                inner, outer = width[2 + side]
                if abs(x[inner] - x[outer]) > 2.0 * allowed and abs(
                        width[side] - self._half_heights.get(side, math.inf)) > allowed:
                    self._half_heights[side] = width[side]
                    nearest = np.min(np.abs(x - width[side]))
                    return width[side] if nearest >= 0.5 * allowed else 0.5 * float(x[inner] + x[outer])
        fwhm = None if self.kind != 'max' or width is None else width[1] - width[0]
        self._record = {'position': position, 'height': self._sign * height, 'center': position, 'fwhm': fwhm,
                        'q': None if fwhm is None else abs(position) / fwhm, 'last_change': change, 'misfit': None,
                        'line': None, 'kind': self.kind, 'shape': self.shape,
                        'runs': len(self._samples) + len(self._failed)}
        return None

    @staticmethod
    def _half_width(x, y, height):
        """(lower, upper crossing of half the height, their (inner, outer) samples), or None without both."""
        half, k = 0.5 * height, int(np.argmax(y))
        below_left, below_right = np.nonzero(y[:k] <= half)[0], np.nonzero(y[k + 1:] <= half)[0]
        if not height > 0.0 or below_left.size == 0 or below_right.size == 0:
            return None
        i, j = int(below_left[-1]), int(k + 1 + below_right[0])
        crossings = [float(x[a] + (half - y[a]) * (x[b] - x[a]) / (y[b] - y[a])) for a, b in ((i, i + 1), (j, j - 1))]
        return crossings[0], crossings[1], (i + 1, i), (j - 1, j)

    # ---- helpers ----
    def _is_new(self, value):
        span = self.upper - self.lower
        return all(abs(value - known) > _ENDPOINT_SHARE * span for known in [*self._samples, *self._failed])

    def _range_text(self):
        return f'the range {self.lower:g} .. {self.upper:g}'


def peak_settings_problem(kind, shape, tolerance, max_runs):
    """Message for the settings of a PeakSearch that cannot be (None when they can)."""
    if kind not in PEAK_KINDS:
        return f"the kind of a peak search is {' or '.join(map(repr, PEAK_KINDS))}, got {kind!r}"
    if shape not in PEAK_SHAPES:
        return f"the shape of a peak search is {' or '.join(map(repr, PEAK_SHAPES))}, got {shape!r}"
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0.0 < tolerance < 1.0:
        return f'the tolerance of a peak search is a share of the linewidth between 0 and 1, got {tolerance!r}'
    if isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1:
        return f'the further runs of a peak search are a whole number of at least 1, got {max_runs!r}'
    return None


def peak_text(record, value_name, parameter):
    """One line for the log: '<value> is largest at <parameter> = ...'."""
    width = ('' if record['fwhm'] is None
             else f", width {record['fwhm']:.6g}, Q (centre / width) {record['q']:.6g}")
    line = '' if record['line'] is None else f", line centre {record['center']:.10g}"
    return (f"peak search: {value_name} is {'largest' if record['kind'] == 'max' else 'smallest'} at {parameter} = "
            f"{record['position']:.10g}: {record['height']:.8g}{line}{width} (repeats within {record['last_change']:.2g}, "
            f"{record['runs']} runs)")
