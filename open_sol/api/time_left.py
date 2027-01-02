"""The time a run still takes, from its own pace: the lines 'about 12 min left (measured from the first 3 of 41
frequencies)' of ProgressPrinter. Only pieces whose number is known beforehand count (sweep values, Progress.counted:
frequencies, wavelengths, the runs of a parameter study, time steps): an iteration, a pulse or a search ends when it is
done. Nothing is said before the pieces take about the same time, and seldom after that; pieces that take longer and
longer get one line without a time."""
from ..model.study import Progress, SweepStep, run_clock

_MIN_LEFT = 20.0          # s: a shorter rest is not worth a line
_MIN_MEASURED = 5.0       # s of pieces measured before the first line
_LONG_PIECE = 60.0        # s: from this on one piece is enough (its start-up share is small)
_SAME_PACE = 1.25         # the two halves of the recent pieces may differ by this factor, else no time is said
_START_UP = 3.0           # the first piece may take this times the second
_GROWTH = 1.05            # between those halves, with three pieces in a row longer: a growing cost
_MIN_PAUSE = 10.0         # s between two lines
_MAX_SAMPLES = 256        # of a pace; then every second one is dropped


def rounded_duration(seconds) -> str:
    """'40 s', '12 min', '2.5 h', '3 days': as coarse as the estimate behind it."""
    if seconds < 90.0:
        return f'{max(round(seconds / 10.0), 1) * 10} s'
    minutes = seconds / 60.0
    if minutes < 90.0:
        return f'{round(minutes) if minutes < 20.0 else 5 * round(minutes / 5.0)} min'
    hours = minutes / 60.0
    if hours < 48.0:
        return f'{hours:.1f} h' if hours < 10.0 else f'{hours:.0f} h'
    return f'{hours / 24.0:.0f} days'


class _Pace:
    """When how many pieces of one kind were done, and what was last said about the rest."""

    def __init__(self):
        self._samples = []   # (pieces done, seconds)
        self._said = None    # (seconds left, when) of the last line
        self._warned = False  # the line about a growing cost was given

    def _per_piece(self, first, last):
        (done_0, seconds_0), (done_1, seconds_1) = self._samples[first], self._samples[last]
        return (seconds_1 - seconds_0) / (done_1 - done_0)

    def _left(self, total) -> tuple:
        """(seconds left or None, seconds of the last piece where they take longer and longer, else None)."""
        last = len(self._samples) - 1
        rest = total - self._samples[-1][0]
        if last < 1:
            return None, None
        if last == 1:
            piece = self._per_piece(0, 1)
            return (rest * piece if piece >= _LONG_PIECE else None), None
        if last == 2:   # the first piece also pays the start-up: the second one counts, unless the two differ much
            first, second = self._per_piece(0, 1), self._per_piece(1, 2)
            return (rest * second if first <= _START_UP * second and second <= _SAME_PACE * first else None), None
        start = max(1, last - max(2, last // 2))   # the recent half, without the first piece
        middle = (start + last) // 2
        older, newer = self._per_piece(start, middle), self._per_piece(middle, last)
        if last >= 4 and newer > _GROWTH * older:
            three = [self._per_piece(index - 1, index) for index in (last - 2, last - 1, last)]
            if three[0] < three[1] < three[2]:
                return None, three[2]
        if newer <= _SAME_PACE * older and older <= _SAME_PACE * newer:
            return rest * self._per_piece(start, last), None
        return None, None

    def line(self, done, total, noun, seconds, part='') -> str | None:
        """The line to print now that `done` of `total` pieces are done, or None."""
        if self._samples and done <= self._samples[-1][0]:
            return None
        self._samples.append((done, seconds))
        if len(self._samples) > _MAX_SAMPLES:
            del self._samples[1:-1:2]
        if seconds - self._samples[0][1] < _MIN_MEASURED:
            return None
        left, last_piece = self._left(total)
        if last_piece is not None and not self._warned and last_piece * (total - done) >= _MIN_LEFT:
            self._warned = True
            return (f'  no time left is told: the {noun} take longer and longer ({done:,} of {total:,} done, the last in '
                    f'{last_piece:.3g} s)')
        if left is None or left < _MIN_LEFT:
            return None
        if self._said is not None:
            said, when = self._said
            expected = said - (seconds - when)
            if seconds - when < _MIN_PAUSE or (left > 0.5 * said and left < expected + 0.5 * said):
                return None
        self._said = (left, seconds)
        return f'  about {rounded_duration(left)} left{part} (measured from the first {done:,} of {total:,} {noun})'


class TimeLeft:
    """Called with every event of a run: the line about the time left that is due now, or None. A sweep is measured by
    its values; until the first one is done, the pieces inside it give the time left of that value. Cases beside each
    other (Progress.at_once) are measured by as many as run at once: they end in bursts."""

    def __init__(self, clock=run_clock):
        self._clock = clock
        self._sweep = None      # _Pace of the sweep's values
        self._inner = None      # (total, noun, _Pace) of the pieces of the run or sweep value
        self._sweep_done = 0
        self._beside = None     # _Pace of cases beside each other
        self._beside_done = 0

    def __call__(self, event) -> str | None:
        if isinstance(event, Progress) and event.at_once:
            done, total, noun = event.counted
            if self._beside is None:
                self._beside = _Pace()
            elif done < self._beside_done + event.at_once:
                return None
            self._beside_done = done
            return self._beside.line(done, total, noun, event.wall_elapsed)
        if self._beside is not None:
            return None
        if isinstance(event, SweepStep):
            self._inner, self._sweep_done = None, event.index
            if self._sweep is None:
                self._sweep = _Pace()
            return None if event.searching else self._sweep.line(event.index, event.count, 'values of the sweep',
                                                                 self._clock())
        if not isinstance(event, Progress) or not event.counted or self._sweep_done:
            return None
        done, total, noun = event.counted
        if self._inner is None or self._inner[:2] != (total, noun):
            self._inner = (total, noun, _Pace())
        return self._inner[2].line(done, total, noun, event.wall_elapsed,
                                   '' if self._sweep is None else ' of this sweep value')
