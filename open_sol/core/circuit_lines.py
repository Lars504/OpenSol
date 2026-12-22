"""Ideal lossless transmission lines (T elements) of the external circuits (numpy only, no MNA): DelayLines, the method
of characteristics of every line of a circuit in time (the waves sent into the lines, kept over the longest delay and
read back one delay later; arrivals of their jumps; reading error), and step_divisions, how a time step is divided for
them.

Waves. Port 1 (a+, a-) and port 2 (b+, b-) of a line with impedance Z0 and delay TD have the voltage v = v(+) - v(-) and
the current i from + into the line. With w = v + Z0 i, the wave a port sends (twice its forward voltage), the lossless
line equations are exactly (Branin 1967)
    v_1 - Z0 i_1 = w_2(t - TD),   v_2 - Z0 i_2 = w_1(t - TD):
at a step both ports are a resistor Z0 behind a source known from the past, for any time scheme (no charge, no dy/dt,
no stage coefficient). At a frequency w(t - TD) is w exp(-j omega TD), at dc w itself, which gives v_1 = v_2 and
i_1 = -i_2: a through connection of the port voltages and currents. With the port currents as unknowns the two rows are
independent at every angle, omega TD = k pi included, where the admittance form (cot, csc) is singular. The return
conductor carries the opposite current and there is no common mode: nodes that reach ground only through a line float.

History. commit() keeps the waves of every accepted step end; between two of them they are linear (interpolation never
amplifies: a passive circuit stays stable; second order like BDF2, but every pass through the line adds h^2 w'' / 8:
error() measures it for adaptive steps). A step may not be longer than the shortest delay (incoming() raises: the wave
is still unknown); drivers take steps of at most `limit` = TD / STEPS_PER_DELAY, so that three steps after a jump are
known before it arrives.

Corners. At an ideal source edge or a switching a wave is double-valued: the committed point holds the left limit, as
everywhere in core.circuit_mna. From the (up to) three steps after a corner _decide() extrapolates back to it: a line
whose waves jumped or turned there by more than KINK of their largest value so far (beyond what their curvature
explains, so a smooth drive does not count) gets an arrival one delay later, a breakpoint of the drivers, and a jump
its right limit at the same time, so it stays a jump and does not become a ramp over the first step. (Only one step
between two corners: the ramp it is read as.) The echo of an echo is the next such corner; echoes end when they are
smaller than KINK. Between ports that reflect everything they never end and the steps land on each."""
import math
from bisect import bisect_left, insort

import numpy as np

KINK = 1e-4               # smallest jump of a wave followed to its arrival, relative to the wave's largest value
KINK_FLOOR = 1e-9         # [V] and at least this
CURVED = 0.25             # x |w'' / 2| (three steps)^2: extrapolation error of a smooth wave, not taken as a jump
STEPS_PER_DELAY = 4       # steps of a driver per delay at least (module header)
MAX_DIVISIONS = 1000      # sub-steps per time step beyond which a field solver refuses a line
_POINTS = 3               # steps after a corner that decide on it
_EPS = 8.0 * float(np.finfo(np.float64).eps)     # times this close (relative) are the same
_TRIM = 256               # history points older than the longest delay kept before they are dropped


def step_divisions(step, limit, halve=False) -> int:
    """Smallest n with step / n <= limit (halve: a power of two, which keeps a ladder step / 2^k)."""
    ratio = step / limit * (1.0 - 1e-9)
    if ratio <= 1.0:
        return 1
    return 2 ** math.ceil(math.log2(ratio)) if halve else math.ceil(ratio)


class DelayLines:
    """The waves of a circuit's lines over time (module header); arrays of waves are [2 n]: port 1 and 2 of the first
    line, of the second, ... reset(time, waves) starts from waves that have been constant before `time`; commit() adds
    accepted steps; committed arrays are never written in place (snapshot() shares them)."""

    def __init__(self, delays, names, label):
        self.delays = np.asarray(delays, dtype=np.float64)
        self.names = tuple(names)
        self.label = label
        self.partner = np.arange(2 * self.delays.size) ^ 1    # the other port of the line
        self.limit = float(self.delays.min()) / STEPS_PER_DELAY
        self.reset(0.0, np.zeros(2 * self.delays.size))

    def reset(self, time, waves) -> None:
        self._times, self._values = [float(time)], [np.array(waves, dtype=np.float64)]
        self._arrivals = []         # sorted times of jumps on their way
        self._since = 0             # committed points after the last corner (0: the newest point is one)
        self._open = True           # _decide() has not looked at that corner yet
        self._scale = self._largest(self._values[0], 0.0)    # [n] largest wave of each line so far

    def snapshot(self) -> tuple:
        return (tuple(self._times), tuple(self._values), tuple(self._arrivals), self._since, self._open, self._scale)

    def restore(self, snapshot) -> None:
        times, values, arrivals, self._since, self._open, self._scale = snapshot
        self._times, self._values, self._arrivals = list(times), list(values), list(arrivals)

    @staticmethod
    def _largest(waves, least) -> np.ndarray:
        """[n] the larger |wave| of each line's two ports, at least `least`."""
        return np.maximum(np.abs(waves).reshape(-1, 2).max(axis=1), least)

    def incoming(self, time) -> np.ndarray:
        """[2 n] the wave arriving at each port at `time`: what its line's other port sent one delay earlier (at a jump
        the left limit). ValueError when that is later than the last committed step."""
        times, values = self._times, self._values
        arriving = np.empty(2 * self.delays.size)
        for k, delay in enumerate(self.delays):
            tolerance = _EPS * max(abs(time), delay)
            sent = time - delay
            if sent > times[-1] + tolerance:
                raise ValueError(f'{self.label}: the step from t = {times[-1]:.9g} s to {time:.9g} s is longer than '
                                 f'the delay {delay:.6g} s of the transmission line {self.names[k]}: its waves are not '
                                 'known yet (take steps of at most CircuitSystem.step_limit)')
            i = min(bisect_left(times, sent - tolerance), len(times) - 1)
            if i == 0 or times[i] <= sent + tolerance:
                wave = values[i]
            else:
                share = (sent - times[i - 1]) / (times[i] - times[i - 1])
                wave = (1.0 - share) * values[i - 1] + share * values[i]
            arriving[2 * k], arriving[2 * k + 1] = wave[2 * k + 1], wave[2 * k]
        return arriving

    @property
    def corner(self) -> bool:
        """The last committed point is a corner (or the start): the waves may jump right after it."""
        return self._since == 0

    def mark_corner(self) -> None:
        """The last committed point became a corner (switches flipped there)."""
        if self._open and self._since:
            self._decide()
        self._since, self._open = 0, True

    def restarted(self) -> None:
        """The step about to be committed restarted the scheme: its start is a corner (one of the field's drives)
        unless the last corner is still undecided (a scheme that takes several steps to start)."""
        if not self._open:
            self.mark_corner()

    def commit(self, time, waves, corner, window) -> None:
        """Accept a step that ends at `time` with `waves` sent; corner: the waves may jump right after it. Arrivals up
        to `window` past `time` are passed (they count as landed on)."""
        waves = np.array(waves, dtype=np.float64)
        self._times.append(float(time))
        self._values.append(waves)
        self._scale = self._largest(waves, self._scale)
        self._since += 1
        if self._open and self._since == _POINTS:
            self._decide()
        if corner:
            self.mark_corner()
        self._arrivals = [arrival for arrival in self._arrivals if arrival > time + window]
        passed = bisect_left(self._times, time - float(self.delays.max())) - 2
        if passed > _TRIM:
            del self._times[:passed], self._values[:passed]

    def _decide(self) -> None:
        """Arrivals and right limit of the last corner from the 1 .. _POINTS steps since (module header)."""
        times, values, count = self._times, self._values, self._since
        self._open = False
        k = len(times) - 1 - count                      # the corner (left limit)
        corner, left, first = times[k], values[k], values[k + 1]
        h1 = times[k + 1] - corner
        slope, h0 = 0.0, 0.0                            # chord before the corner (at rest before the start)
        if k > 0 and corner > times[k - 1]:
            h0 = corner - times[k - 1]
            slope = (left - values[k - 1]) / h0
        floor = np.repeat(KINK * self._scale + KINK_FLOOR, 2)
        if count == 1:
            turned = np.abs(first - left - slope * h1) > floor
        else:
            h2 = times[k + 2] - times[k + 1]
            chord = (values[k + 2] - first) / h2
            curvature = 0.0                             # w'' / 2 after the corner
            if count == 3:
                h3 = times[k + 3] - times[k + 2]
                curvature = ((values[k + 3] - values[k + 2]) / h3 - chord) / (h2 + h3)
                floor = floor + CURVED * np.abs(curvature) * (h1 + h2 + h3) ** 2
            right = first - chord * h1 + curvature * h1 * (h1 + h2)
            bound = np.abs(first - left)                # at most as far beyond the first step as that from the left
            right = np.clip(right, first - bound, first + bound)
            jumped = np.abs(right - left) > floor
            bend = chord - curvature * (2.0 * h1 + h2) - (slope + curvature * h0)
            turned = jumped | (np.abs(bend) * h1 > floor)
            if jumped.any():
                times.insert(k + 1, corner)
                values.insert(k + 1, np.where(jumped, right, left))
        for delay in self.delays[turned.reshape(-1, 2).any(axis=1)]:
            arrival = corner + float(delay)
            if all(abs(arrival - other) > _EPS * abs(arrival) for other in self._arrivals):
                insort(self._arrivals, arrival)

    def arrivals(self, t0, t1) -> np.ndarray:
        """Sorted times in (t0, t1] (ends within rounding, as SourceSpec.breakpoints) at which a jump arrives."""
        return np.array([time for time in self._arrivals if t0 + _EPS * abs(t0) < time <= t1 + _EPS * abs(t1)])

    def error(self, time, waves, rtol, atol) -> float:
        """Error of reading the waves back linearly over the pending step to `time` (h^2 / 8 of their second
        derivative, from the last three points), 1 = rtol (+ KINK, the jumps not followed) of the line's largest wave +
        atol [V]; 0 until two points after a corner."""
        if self._since < 2:
            return 0.0
        (t2, t1), (w2, w1) = self._times[-2:], self._values[-2:]
        step = time - t1
        curvature = ((waves - w1) / step - (w1 - w2) / (t1 - t2)) / (time - t2)
        error = 0.25 * step * step * self._largest(curvature, 0.0)
        return float(np.max(error / ((rtol + KINK) * self._largest(waves, self._scale) + atol)))
