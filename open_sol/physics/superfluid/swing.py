"""The swing of a vibrating solid under a planar film with vortices: how its direction turns, and what splitting of its
joint waves that says. PairSwing follows the slow envelope over a film at rest, SwingRecord reads a run in time. Host
numpy."""
# Swing. A mode of order m of the solid has two standing partners x and y, y the motion x turned by a quarter wave / m
# (face_motion.py). Phasors a_x, a_y (exp(+j omega t)) [m], each at the place where the solid moves most:
#   a_ccw = (a_x + j a_y) / 2,   a_cw = (a_x - j a_y) / 2        the waves that run counter-clockwise and clockwise,
#   m x direction = arg(a_ccw a_cw*) / 2   (modulo pi),          ellipse = (|a_ccw| - |a_cw|) / (|a_ccw| + |a_cw|),
# ellipse: short axis / long axis, > 0 when it runs counter-clockwise; long axis |a_ccw| + |a_cw|. Vortices pull the two
# frequencies apart by df (vortices.py "Splitting": > 0 when the counter-clockwise wave is the faster one), so a flat
# swing turns like a Foucault pendulum,
#   m d(direction) / dt = pi df.
# Within the time 1 / gamma in which it falls to 1 / e, m x direction turns by df / (full line width gamma / pi). A
# steady force on resonance holds the swing at tan(m x turn) = df / line width.
# Check: a rigid disk on a spring that holds it in the middle and lets it tilt, spin L_z of the liquid, moment of
# inertia I: df = L_z / (2 pi I).
#
# Envelope (PairSwing). c (2,): the two real waves of a pair in the scaled basis of vortices.py, energy omega |c|^2 / 4.
# M(t): vortex_signal.pair_matrices for the vortices where they are at t. s = (a_x, a_y) = S c, S = `axes`:
#   c' = [j (M(t) - w_0) - gamma] c - j S^T F,
# F (2,) [N] a force w_0 on the solid where it moves most, along that motion. Per interval of the record exact for the
# mean of M at its ends. Right for vortices that move slowly against the distance to the next joint line, and for waves
# so low that their height does not change their frequency.
#
# Run in time (SwingRecord). z = x + j y holds a_ccw at +f and a_cw* at -f. Joint lines lie side by side, so each pair
# is read by itself through a Hann window of LINES_APART / (distance to the next). The implicit midpoint rule moves
# every frequency f to atan(pi f a) / (pi a), a = step: read back by its inverse, small differences and rates by its
# slope.
import math
from dataclasses import dataclass

import numpy as np

SEEN_TURN = 0.1                # [rad] of m x direction that counts as seen
LINES_APART = 4.0              # window x distance of two lines: the second side lobe of a Hann window, 0 there
LEAST_PERIODS = 8              # of a window
LEAST_SHARE = 0.01             # of the strongest line, in amplitude: weaker ones have no row
MOST_RECORDS = 4000            # read from a run: more are thinned
UNEVEN = 0.3                   # splitting at rest / that of the vortices above which the swing goes to and fro
SHAPES_DIFFER = 0.02           # part of the motion of a pair that is no turned copy of the other wave
STEEP_FILM = 1.0 / 30.0        # thickness change / film above which its height moves the frequency
RESOLVED, SHORT, WIDE, NEITHER = 'yes', 'run too short', 'line too wide', 'run too short, line too wide'
MIXED = 'joint lines not told apart'


def circular(x, y) -> tuple:
    """(a_ccw, a_cw) of phasors along x and y."""
    return 0.5 * (x + 1j * y), 0.5 * (x - 1j * y)


def turned_angle(ccw, cw, order=1) -> np.ndarray:
    """(t,) [rad] direction of the long axis in the plane, followed without jumps; nan where nothing swings. The first
    one lies in (-pi / 2, pi / 2] / order."""
    product = ccw * np.conj(cw)
    there = np.abs(product) > 1e-24 * max(float(np.abs(product).max(initial=0.0)), 1e-300)
    result = np.full(len(product), math.nan)
    result[there] = 0.5 * np.unwrap(np.angle(product[there])) / order
    return result


def ellipse(ccw, cw) -> np.ndarray:
    """(t,) short / long axis, > 0: runs counter-clockwise; nan where nothing swings."""
    first, second = np.abs(ccw), np.abs(cw)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (first - second) / (first + second)


def smallest_splitting(duration, line_width) -> float:
    """[Hz] that turns the swing by SEEN_TURN within the duration and within the ring time."""
    return max(SEEN_TURN / (math.pi * duration), SEEN_TURN * line_width)


def resolved(splitting, duration, line_width) -> str:
    """Whether a splitting is seen in the turning of a swing."""
    short, wide = abs(splitting) * math.pi * duration < SEEN_TURN, abs(splitting) < SEEN_TURN * line_width
    return NEITHER if short and wide else SHORT if short else WIDE if wide else RESOLVED


# ---- the slow envelope ----
@dataclass(frozen=True, eq=False)
class PairSwing:
    """One pair of joint waves (module header)."""
    number: int                # resonance_at_rest
    order: int                 # m
    matrices: np.ndarray       # M (t, 2, 2) [rad/s], Hermitian
    damping: float             # gamma [1/s]
    axes: np.ndarray           # S (2, 2) [m]
    heights: np.ndarray        # (2,) largest thickness change [m] of each wave for c = 1

    def follow(self, times, reference, start=(0.0, 0.0), force=(0.0, 0.0)) -> np.ndarray:
        """(t, 2) phasors a_x, a_y [m] about the angular frequency `reference`: start [m] at times[0], force [N]."""
        state, push = np.linalg.solve(self.axes, np.asarray(start, dtype=np.complex128)), -1j * (self.axes.T @ force)
        steps, means = np.diff(times), 0.5 * (self.matrices[1:] + self.matrices[:-1])
        levels, vectors = np.linalg.eigh(means)
        rates = 1j * (levels - reference) - self.damping                                                  # (t - 1, 2)
        grown = np.exp(rates * steps[:, None])
        with np.errstate(divide='ignore', invalid='ignore'):
            added = np.where(np.abs(rates * steps[:, None]) > 1e-9, (grown - 1.0) / rates, steps[:, None])
        result = np.empty((len(times), 2), dtype=np.complex128)
        result[0] = state
        for step, basis in enumerate(vectors):
            own = grown[step] * (basis.conj().T @ state) + added[step] * (basis.conj().T @ push)
            result[step + 1] = state = basis @ own
        return result @ self.axes.T

    def height(self, swing) -> float:
        """Largest thickness change [m] of the film along the phasors (t, 2)."""
        return float((np.abs(np.linalg.solve(self.axes, swing.T)) * self.heights[:, None]).sum(axis=0).max())


def pair_axes(response, number, modes) -> tuple:
    """(S (2, 2) [m], part of the motion that S leaves out, largest thickness changes (2,) [m] at c = 1) of a pair of a
    SplittingResponse on a solid with FaceModes."""
    basis = next(basis for own, basis, _ in response.pairs if own == number)
    moved = (response.moved @ basis).reshape(2, -1,
                                             2)                                 # partner, mode of the solid, wave
    left, sizes, _ = np.linalg.svd(moved.transpose(1, 0, 2).reshape(moved.shape[1], -1), full_matrices=False)
    shape = left[:, 0]
    largest = modes.largest_displacement(np.concatenate([shape, np.zeros_like(shape)]))
    lost = math.sqrt(max(1.0 - sizes[0] ** 2 / float((sizes ** 2).sum()), 0.0))
    return largest * np.einsum('n,pnw->pw', shape, moved), lost, np.abs(response.eta @ basis).max(axis=0)


# ---- a run in time ----
class SwingRecord:
    """Displacements (n,) [m] of the two partners at times (n,) [s] of a run with steps of the film of length `step`."""

    def __init__(self, times, x, y, rate_x, rate_y, step, order=1):
        times = np.asarray(times, dtype=np.float64)
        if len(times) < 16:
            raise ValueError(f'{len(times)} records are too few to read a swing')
        self.step, self.order = float(step), int(order)
        spacing = float(np.median(np.diff(times)))
        count = max(int(round((times[-1] - times[0]) / spacing)), 1)
        self.times = np.linspace(times[0], times[-1], count + 1)
        self.spacing = float(self.times[1] - self.times[0])
        z, rate = np.asarray(x) + 1j * np.asarray(y), np.asarray(rate_x) + 1j * np.asarray(rate_y)
        if len(times) != count + 1 or np.abs(times - self.times).max() > 1e-6 * spacing:
            z = _hermite(self.times, times, z, rate)
        self.signal = z

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])

    # the frequencies of the run and those of the exact equations
    def in_run(self, frequency) -> float:
        return math.atan(math.pi * frequency * self.step) / (math.pi * self.step)

    def exact(self, frequency) -> float:
        return math.tan(math.pi * frequency * self.step) / (math.pi * self.step)

    def stretch(self, frequency) -> float:
        """d exact / d run at a frequency of the run."""
        return 1.0 + math.tan(math.pi * frequency * self.step) ** 2

    def strongest(self) -> float:
        """[Hz] in the run: the largest line of both senses."""
        count = len(self.signal)
        power = np.abs(np.fft.fft(self.signal * np.hanning(count + 1)[:count], 4 * count)) ** 2
        half = len(power) // 2
        both = power[1:half] + power[:half:-1]
        return float((int(np.argmax(both)) + 1) / (len(power) * self.spacing))

    def lines(self, frequency, window) -> tuple:
        """(times (t,), a_ccw, a_cw) [m]: the phasors about a frequency [Hz] of the run, through a Hann window of length
        `window` [s] that lies fully inside the record."""
        turn = np.exp(-2j * np.pi * frequency * (self.times - self.times[0]))
        times, ccw = self.averaged(self.signal * turn, window)
        return times, ccw, self.averaged(np.conj(self.signal) * turn, window)[1]

    def averaged(self, values, window) -> tuple:
        """(times (t,), means (t,) of values at self.times through that window)."""
        half = max(int(round(0.5 * window / self.spacing)), 1)
        if 2 * half + 2 >= len(self.times):
            raise ValueError(f'a window of {2 * half * self.spacing:.3g} s does not fit into a record of '
                             f'{self.duration:.3g} s')
        weights = np.hanning(2 * half + 1)
        stride = max((len(self.times) - 2 * half) // MOST_RECORDS, 1)
        return self.times[half:len(self.times) - half][::stride], _smooth(values, weights / weights.sum())[::stride]


def _smooth(values, weights) -> np.ndarray:
    """Convolution where the weights lie fully inside."""
    count = len(values) + len(weights) - 1
    size = 1 << (count - 1).bit_length()
    full = np.fft.ifft(np.fft.fft(values, size) * np.fft.fft(weights, size))
    return full[len(weights) - 1:len(values)]


def _hermite(wanted, times, values, rates) -> np.ndarray:
    """Values at other times from the cubic through values and rates."""
    at = np.clip(np.searchsorted(times, wanted, side='right') - 1, 0, len(times) - 2)
    length = times[at + 1] - times[at]
    t = (wanted - times[at]) / length
    return ((1 + 2 * t) * (1 - t) ** 2 * values[at] + t * (1 - t) ** 2 * length * rates[at]
            + t ** 2 * (3 - 2 * t) * values[at + 1] + t ** 2 * (t - 1) * length * rates[at + 1])


def slope(times, values, weights=None) -> float:
    """Slope of the best straight line."""
    weights = np.ones(len(times)) if weights is None else weights
    middle = times - np.average(times, weights=weights)
    return float((weights * middle) @ values / ((weights * middle) @ middle))


def _integral(times, values) -> np.ndarray:
    """(t,) integral from the first time on."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(times))])


def decay_rate(times, ccw, cw) -> float:
    """gamma [1/s] of a free swing, from the fall of its energy."""
    size = np.abs(ccw) ** 2 + np.abs(cw) ** 2
    return -0.5 * slope(times, np.log(size), size / size.max())


def window_for(record, frequencies, index, wanted=None) -> float:
    """[s] of the window that parts line `index` from the others at frequencies [Hz] of the run."""
    if wanted is not None:
        return float(wanted)
    apart = np.abs(np.delete(np.asarray(frequencies), index) - frequencies[index])
    return max(LEAST_PERIODS / frequencies[index], LINES_APART / float(apart.min()) if len(apart) else 0.0)


# ---- results ----
@dataclass(eq=False)
class SwingReading:
    """What a `swing` feature shows: times [s], rows of COLUMNS (+ RUN_COLUMNS in a run in time), series {name: (unit,
    values)}, notes and warnings."""
    times: np.ndarray
    rows: list
    series: dict
    notes: list
    warnings: list


COLUMNS = (('resonance_at_rest', '1'), ('frequency', 'Hz'), ('solid_share', '1'), ('splitting', 'Hz'),
           ('splitting_expected', 'Hz'), ('direction_turned', 'deg'), ('direction_end', 'deg'),
           ('ellipse_largest', '1'), ('line_width', 'Hz'), ('splitting_over_line_width', '1'),
           ('smallest_splitting', 'Hz'), ('resolved', '1'), ('amplitude_start', 'm'), ('amplitude_end', 'm'))
RESOLVED_AT = [name for name, _ in COLUMNS].index('resolved') - 2         # in a row without number and solid_share
RUN_COLUMNS = (('frequency_in_run', 'Hz'), ('splitting_in_run', 'Hz'))
START_AMPLITUDE = 1e-12        # [m] of a swing without a drive when none is typed
STILL_SAMPLES = 400            # instants of a swing over vortices that stay
MOST_FLOWS = 1000              # instants of a run in time whose vortices give the expected splitting
WAVES_IN_RUN = 6               # joint waves at rest found for a run in time
MOST_SHOWN = 6                 # pairs with curves
DISAGREE = 0.1                 # of the expected turn, above which a warning follows


class Swing:
    """Settings of one swing feature (definition_swing.py) and its last SwingReading."""

    def __init__(self, solver, values):
        self.values, self.label = values, f'{solver.label}: swing'
        self._read, self._of = None, None

    def reading(self, solver) -> SwingReading | None:
        """None: nothing solved yet."""
        live = solver.time_stepper is not None
        key = (solver.time_stepper, solver.time_stepper.time) if live else (solver.eigen_solve, solver._profile)
        if not live and (solver.eigen_solve is None or solver.splitting_record is None
                         or solver.splitting_record.solve is not solver.eigen_solve):
            return None
        if self._of is None or any(new is not old and new != old for new, old in zip(key, self._of)):
            self._read, self._of = (self._in_time if live else self._over_rest)(solver), key
        return self._read

    # ---- over the film at rest ----
    def _over_rest(self, solver) -> SwingReading:
        values, record, vortices = self.values, solver.splitting_record, solver.vortices
        response, notes, warnings = vortices.response, [], []
        if response is None or response.wall is None:
            reasons = '; '.join(record.notes) or 'no pair of joint waves was found'
            raise ValueError(f'{self.label}: cannot follow the swing: {reasons}')
        history = None if vortices.path is None else vortices.path.history(solver)
        if history is None:
            times = np.linspace(0.0, values['duration'], STILL_SAMPLES + 1)
            flows = np.repeat(vortices.present_flows(response), len(times), axis=0)
        else:
            times, flows = np.array(history.times), response.flows_along(history)
        mixed, order = response.splittings(flows)[1], solver.solid_face.order
        matrices = response.pair_matrices(flows)
        expected = {number: response.turning(number, own) for number, own in matrices.items()}
        totals = {row[0]: row for row in record.rows if row[2] == 'total'}
        shares = {number: totals[number][7 + len(vortices.no_place) + 1] for number in totals}
        chosen, incomplete = self._chosen(totals, shares, notes, warnings), []
        rows, series = [], {}
        for number in chosen:
            waves = vortices.solved_waves.get(number, ())              # also one behind the resonances of the study
            if len(waves) < 2:
                incomplete.append(number)
                continue
            swing, row, curves = self._followed(response, solver, number, order, times, matrices[number],
                                                expected[number], waves, notes, warnings)
            rows.append([number, 0.5 * (waves[0].frequency + waves[1].frequency), shares[number], *row])
            if len(rows) <= MOST_SHOWN:
                series.update(curves)
        if incomplete:
            warnings.append(f"no row for the pairs {', '.join(map(str, incomplete))}: the study did not find both of "
                            'their waves, so their losses are not known: ask it for more resonances, unless '
                            'vortex_splitting tells that the flow mixes them')
        if mixed and set(mixed) & set(chosen):
            warnings.append(f"other waves mix into the pairs {', '.join(map(str, mixed))} at some places of the "
                            'vortices: there the swing is that of the pair alone')
        if history is not None:
            warnings += _unresolved(history, {number: expected[number] for number in chosen})
        notes.append(f"starts from {self._text()}. Every row is a swing of that pair of waves alone. Vortices are "
                     + (f'where they are at the start, for {times[-1]:.4g} s' if history is None else
                        f'where vortex_motion has them, over {times[-1]:.4g} s') + '; losses are those of the solved '
                     'waves')
        return SwingReading(times, rows, series, notes + solver.wall_notes(), warnings)

    def _text(self) -> str:
        values = self.values
        if values['drive_force'] is None:
            return f"an amplitude of {self._start():.4g} m along {values['start_direction']:g} deg"
        at = ('the middle frequency of each pair at the start' if values['drive_frequency'] is None else
              f"{values['drive_frequency']:.9g} Hz")
        begins = 'rest' if not self._start() else f"{self._start():.4g} m along {values['start_direction']:g} deg"
        return f"{begins}, driven by {values['drive_force']:.4g} N along {values['drive_direction']:g} deg at {at}"

    def _start(self) -> float:
        given = self.values['start_amplitude']
        if given is not None:
            return given
        return START_AMPLITUDE if self.values['drive_force'] is None else 0.0

    def _chosen(self, totals, shares, notes, warnings) -> list:
        from .wall_motion import SOLID_SHARE
        wanted = self.values['resonance']
        if wanted is not None:
            if wanted not in totals:
                raise ValueError(f'{self.label}: there is no pair of waves {wanted}; the pairs found have the numbers '
                                 f"{', '.join(map(str, totals)) or 'none'} (resonance_at_rest of vortex_splitting)")
            return [wanted]
        chosen = [number for number in totals if shares[number] > SOLID_SHARE]
        left = [number for number in totals if number not in chosen]
        if left:
            notes.append(f"left out: the pairs {', '.join(map(str, left))}, less than {100.0 * SOLID_SHARE:g} % of "
                         'whose energy is in the solid (resonance shows one of them)')
        if not chosen:
            warnings.append('no pair of joint waves moves the solid, so nothing swings: bring target_frequency closer '
                            'to the solid')
        return chosen

    def _followed(self, response, solver, number, order, times, matrices, expected, waves, notes, warnings) -> tuple:
        """(PairSwing, the columns behind solid_share, series) of one pair."""
        values, duration = self.values, float(times[-1])
        axes, lost, heights = pair_axes(response, number, solver.solid_modes)
        if lost > SHAPES_DIFFER:
            warnings.append(f'pair {number}: {lost:.2g} of its motion is no turned copy of the partner (an uneven '
                            'film): its direction is read from the rest')
        rates = np.array([wave.omega.imag for wave in waves])
        damping, middle = float(rates.mean()), math.pi * (waves[0].frequency + waves[1].frequency)
        if damping < 0.0:
            raise ValueError(f'{self.label}: the waves of pair {number} grow by themselves: a swing has no slow '
                             'envelope')
        # the solved waves also know what damping does to their frequency
        matrices = matrices + (middle - 0.5 * np.trace(matrices[0]).real) * np.eye(2)
        pair = PairSwing(number, order, matrices, damping, axes, heights)
        reference = middle if values['drive_frequency'] is None else 2.0 * math.pi * values['drive_frequency']
        begin, along = (order * math.radians(values[name]) for name in ('start_direction', 'drive_direction'))
        start = self._start() * np.array([math.cos(begin), math.sin(begin)])
        push = (values['drive_force'] or 0.0) * np.array([math.cos(along), math.sin(along)])
        swing = pair.follow(times, reference, start, push)
        ccw, cw = circular(*swing.T)
        angle, driven = turned_angle(ccw, cw, order), values['drive_force'] is not None
        size, narrow = np.abs(ccw) + np.abs(cw), ellipse(ccw, cw)
        there = angle[np.isfinite(angle)]
        turn = float(there[-1] - there[0]) if there.size else 0.0
        mean = float(np.trapezoid(expected, times) / duration)
        read = math.nan if driven else order * turn / (math.pi * duration)
        width = damping / math.pi
        self._judge(number, pair.height(swing), solver, float(np.nanmax(np.abs(narrow), initial=0.0)), mean, middle,
                    warnings)
        rest = np.linalg.eigvalsh(pair_rest(response, number))
        still = float(np.ptp(rest)) / (2.0 * math.pi)
        if still > UNEVEN * abs(mean) and math.pi * duration * still > SEEN_TURN and mean:
            warnings.append(f'pair {number}: the shape of film or mesh alone holds its two waves {still:.4g} Hz '
                            f'apart, the vortices {abs(mean):.4g} Hz: the swing also goes to and fro and becomes an '
                            'ellipse, its turn alone does not say the splitting (splitting_expected does)')
        curves = {f'direction_{number}': ('deg', np.degrees(angle)),
                  **({} if driven else {f'splitting_{number}': ('Hz', order * np.gradient(angle, times) / math.pi)}),
                  f'splitting_expected_{number}': ('Hz', expected),
                  f'amplitude_{number}': ('m', size), f'ellipse_{number}': ('1', narrow),
                  **self._waves(number, ccw, cw, [np.unwrap(np.angle(part)) for part in (ccw, cw)])}
        if driven:
            notes.append(f'pair {number}: a steady drive on resonance turns the swing away from the force by '
                         f"{'' if order == 1 else f'1 / {order} of '}arctan(splitting / line width), here at the end "
                         f"by {math.degrees(_nearest(angle[-1] - along / order, math.pi / order)):.4g} deg")
        return pair, [read, mean, math.degrees(turn), math.degrees(_nearest(angle[-1], math.pi / order)),
                      float(np.nanmax(np.abs(narrow), initial=0.0)), width, _ratio(mean, width),
                      smallest_splitting(duration, width), resolved(mean, duration, width), float(size[0]),
                      float(size[-1])], curves

    def _waves(self, number, ccw, cw, phases) -> dict:
        """The curves of the two running waves, if wanted."""
        if not self.values['both_waves']:
            return {}
        return {f'{what}_{name}_{number}': (unit, values) for name, wave, phase in zip(('ccw', 'cw'), (ccw, cw), phases)
                for what, unit, values in (('amplitude', 'm', np.abs(wave)), ('phase', 'deg', np.degrees(phase)))}

    def _judge(self, number, height, solver, narrow, splitting, omega, warnings) -> None:
        """Waves so high that their height moves their frequency."""
        film = float(solver.vortices.mean_thickness())
        if height <= STEEP_FILM * film:
            return
        text = (f'pair {number}: the film changes its thickness by up to {height:.3g} m, {height / film:.2g} of '
                'itself: its frequency then depends on the height')
        shift = abs(2.0 * narrow) * omega / (2.0 * math.pi) * (height / film) ** 2
        if shift > DISAGREE * abs(splitting):
            text += (f', and a swing that is an ellipse of {narrow:.2g} turns by itself, like {shift:.2g} Hz of '
                     'splitting or less (an estimate)')
        warnings.append(f'{text}. A lower swing shows the vortices alone')

    # ---- in a run in time ----
    def _in_time(self, solver) -> SwingReading | None:
        wall, vortices = getattr(solver.time_stepper, 'wall', None), solver.vortices
        if wall is None:
            raise ValueError(f'{self.label}: this run has no vibrating solid under the film')
        history = wall.history
        data, main, order = history.arrays(), int(history.main), int(history.order)
        begin = self.values['read_from'] or 0.0
        used = data['t'] >= begin * (1.0 - 1e-12)
        if used.sum() < 16:
            return None
        unit = np.zeros(len(solver.solid_modes.numbers))
        unit[main] = 1.0
        largest = solver.solid_modes.largest_displacement(unit)                  # of one partner, at its largest swing
        scale = largest / float(history.largest[main])
        try:
            record = SwingRecord(data['t'][used], *(scale * data[name][used, main] for name in ('a_x', 'a_y', 'v_x',
                                                                                                'v_y')),
                                 history.step, order)
        except ValueError as error:
            raise ValueError(f'{self.label}: {error}') from None
        if not np.abs(record.signal).max():
            raise ValueError(f'{self.label}: the solid does not move in this run: it needs a load or a wave that '
                             'pushes it')
        notes, warnings = [], []
        found, shares, told = vortices.response_at(record.exact(record.strongest()), WAVES_IN_RUN)
        warnings += told
        if found is None or not found.pairs:
            raise ValueError(f'{self.label}: no pair of joint waves near {record.exact(record.strongest()):.6g} Hz, '
                             'the '
                             f"strongest line of the solid: {'; '.join(told) or 'only waves without a partner'}")
        middles = [float(np.trace(pair_rest(found, own[0]))) / (4.0 * math.pi) for own in found.pairs]
        inside = [record.in_run(frequency) for frequency in middles]
        lines = self._lines(record, found, inside, shares, notes, warnings)
        flows, instants, places = self._flows(solver, found, record)
        expected = {number: found.turning(number, own) for number, own in found.pair_matrices(flows).items()}
        rows, series, common = [], {}, None
        for index, times, ccw, cw, window in lines:
            number = found.pairs[index][0]
            apart = window >= window_for(record, inside, index)
            known = record.averaged(np.interp(record.times, instants, expected[number]), window)[1].real
            row, curves = self._read_line(record, solver, found, number, main, inside[index], window, times, ccw, cw,
                                          known, largest, apart, warnings)
            if not apart:
                row[RESOLVED_AT] = MIXED
            rows.append([number, row[0], shares[index], *row[1:]])
            if common is None:
                common = times
            if len(rows) <= MOST_SHOWN:                  # windows may differ: on the times of the first line
                series.update({name: (unit, np.interp(common, times, values, left=math.nan, right=math.nan))
                               for name, (unit, values) in curves.items()})
        first = inside[lines[0][0]]
        notes += [f'read from mode {main + 1} of the solid, from t = {record.times[0]:.4g} s on; {places}',
                  f'steps of {record.step:.4g} s slow every oscillation: frequency, splitting and line_width are put '
                  f'right (at {first:.6g} Hz x {record.stretch(first):.5g} for differences), frequency_in_run and '
                  'splitting_in_run are as in the run, direction too']
        return SwingReading(np.zeros(0) if common is None else common, rows, series, notes + solver.wall_notes(),
                            warnings)

    def _lines(self, record, found, inside, shares, notes, warnings) -> list:
        """[(index of the pair, times, a_ccw, a_cw, window)] of the lines strong enough to read."""
        wanted, chosen, rough = self.values['resonance'], [], []
        longest = 0.5 * record.duration
        for index, (number, _, _) in enumerate(found.pairs):
            needed = window_for(record, inside, index, self.values['window'])
            window = min(needed, longest) if self.values['window'] is None else needed
            rough.append((needed, window, *self._windowed(record, inside[index], window)))
        strengths = [float((np.abs(ccw) + np.abs(cw)).max()) for _, _, _, ccw, cw in rough]
        weak = []
        for index, (needed, window, times, ccw, cw) in enumerate(rough):
            number = found.pairs[index][0]
            if wanted is not None and number != wanted:
                continue
            if wanted is None and strengths[index] < LEAST_SHARE * max(strengths):
                weak.append(number)
                continue
            if window < needed:
                warnings.append(f'pair {number}: a window of {needed:.3g} s is needed to tell it from the next joint '
                                f'line, the record of {record.duration:.3g} s allows {window:.3g} s: the lines may '
                                'mix. Run longer, or read from an earlier time')
            chosen.append((index, times, ccw, cw, window))
        if weak:
            names = ', '.join(map(str, weak))
            notes.append(f'left out: the pairs {names}, weaker than {100.0 * LEAST_SHARE:g} % of the strongest')
        if not chosen:
            raise ValueError(f'{self.label}: there is no pair {wanted}; the joint waves near the strongest line have '
                             'the '
                             f"numbers {', '.join(str(own[0]) for own in found.pairs)}")
        return chosen

    def _windowed(self, record, frequency, window) -> tuple:
        try:
            return record.lines(frequency, window)
        except ValueError as error:
            raise ValueError(f'{self.label}: {error}: give a shorter window or a longer run') from None

    def _flows(self, solver, found, record) -> tuple:
        """(H_ab of the flow (t, k, k), its times, where the vortices are taken from)."""
        vortices = solver.vortices
        history = vortices.history
        if len(history.times) < 2:
            return (np.repeat(vortices.present_flows(found), 2, axis=0), record.times[[0, -1]], 'the vortices stay')
        times = np.array(history.times)
        near = np.flatnonzero((times >= record.times[0]) & (times <= record.times[-1]))
        near = near[::max(len(near) // MOST_FLOWS, 1)]
        if len(near) < 2:
            near = np.arange(len(times))
        flows = found.matrices(np.array([history.positions[at] for at in near]),
                               np.array([history.quanta_at(times[at]) for at in near]),
                               np.array([history.hole_quanta[at] for at in near], dtype=np.float64))
        return flows, times[near], 'splitting_expected from the places of the vortices in the run'

    def _read_line(self, record, solver, found, number, main, inside, window, times, ccw, cw, expected, largest,
                   apart, warnings) -> tuple:
        """(the columns behind resonance_at_rest without solid_share, series) of one line."""
        order, span = record.order, float(times[-1] - times[0])
        angle, size, narrow = turned_angle(ccw, cw, order), np.abs(ccw) + np.abs(cw), ellipse(ccw, cw)
        weights = np.abs(ccw) * np.abs(cw)
        phases = [np.unwrap(np.angle(part)) for part in (ccw, cw)]
        found_at = inside + sum(slope(times, phase, weights) for phase in phases) / (4.0 * math.pi)
        stretch = record.stretch(found_at)
        in_run = order * slope(times, angle, weights) / math.pi
        falls = decay_rate(times, ccw, cw) * stretch
        # the same straight line through the turn that the vortices alone would give: as splitting, also while they move
        width, mean = falls / math.pi, slope(times, _integral(times, expected), weights)
        if falls <= 0.0:
            width = math.nan
            warnings.append(f'pair {number}: the swing does not fall while it is read, so it has no line_width here: '
                            'read it after the drive has ended (read_from), or give the solid or the film a loss')
        ring = 0.0 if math.isnan(width) else width
        basis = next(basis for own, basis, _ in found.pairs if own == number)
        moved = (found.moved @ basis).reshape(2, -1, 2)[:, main] * largest
        coefficients = np.abs(np.linalg.solve(moved, np.stack([ccw + cw, -1j * (ccw - cw)])))
        height = float((coefficients * np.abs(found.eta @ basis).max(axis=0)[:, None]).sum(axis=0).max())
        flat = float(np.abs(narrow).max())
        self._judge(number, height, solver, flat, mean, 2.0 * math.pi * record.exact(found_at), warnings)
        splitting, wanted = in_run * stretch, abs(mean) * math.pi * span
        missed = abs(splitting - mean) * math.pi * span
        if apart and missed > max(DISAGREE * wanted, 0.5 * SEEN_TURN):               # else warned of already
            warnings.append(f'pair {number}: the swing turns like a splitting of {splitting:.4g} Hz, the vortices '
                            f'alone would give {mean:.4g} Hz. Something else turns it too: an ellipse in a high wave, '
                            'an uneven film, or a drive that still acts (read_from)')
        reach = max(int(round(0.5 * window / (times[1] - times[0]))), 1)
        ahead = np.minimum(np.arange(len(times)) + reach, len(times) - 1)
        behind = np.maximum(np.arange(len(times)) - reach, 0)
        local = order * stretch * (angle[ahead] - angle[behind]) / (times[ahead] - times[behind]) / math.pi
        curves = {f'direction_{number}': ('deg', np.degrees(angle)), f'splitting_{number}': ('Hz', local),
                  f'splitting_expected_{number}': ('Hz', expected), f'amplitude_{number}': ('m', size),
                  f'ellipse_{number}': ('1', narrow), **self._waves(number, ccw, cw, phases)}
        return [record.exact(found_at), splitting, mean, math.degrees(angle[-1] - angle[0]),
                math.degrees(_nearest(angle[-1], math.pi / order)), flat, width, _ratio(splitting, width),
                smallest_splitting(span, ring), resolved(splitting, span, ring), float(size[0]), float(size[-1]),
                found_at, in_run], curves


def pair_rest(response, number) -> np.ndarray:
    """(2, 2) [rad/s] matrix of a pair without flow."""
    basis = next(basis for own, basis, _ in response.pairs if own == number)
    return basis.T @ (response.omega[:, None] * basis)


def _nearest(angle, period) -> float:
    """The angle modulo a period, in (-period / 2, period / 2]."""
    return float(angle - period * math.ceil(angle / period - 0.5)) if math.isfinite(angle) else math.nan


def _ratio(splitting, width) -> float:
    return math.nan if math.isnan(width) else math.inf if width == 0.0 and splitting else (
        0.0 if not splitting else abs(splitting) / width)


def _unresolved(history, expected) -> list:
    """A warning where a vortex goes round too fast for the record and the splitting depends on where it is."""
    turned = np.array(history.turned, dtype=np.float64)
    if not turned.size or not np.isfinite(turned).any():
        return []
    fast = np.nan_to_num(np.abs(np.diff(turned, axis=0))).max(axis=1) > 1.0
    texts = []
    for number, values in expected.items():
        jump = np.abs(np.diff(values))[fast]
        scale = float(np.abs(values).max(initial=0.0))
        if jump.size and scale and float(jump.max()) > DISAGREE * scale:
            texts.append(f'pair {number}: a vortex turns by more than 1 rad between two records and the splitting '
                         f'changes by up to {float(jump.max()):.3g} Hz from one to the next: raise samples of '
                         'vortex_motion, else the turn is that of chance places')
    return texts
