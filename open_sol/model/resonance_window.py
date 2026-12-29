"""A frequency window around a resonance of the model (study settings frequency_range 'resonance' of frequency_response
and quantum_noise; nonlinear_vibration: detunings from it, detuned_range): the shared Params and their checks, the range
from the resonance found, the same vibration followed
from run to run of a sweep by its shape, and what the driven response tells about the choice."""
import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.memory_estimate import EIGEN_SOLVE_PHASE, MemoryEstimate
from .definition_helpers import AROUND_RESONANCE, RANGE_PARAM, START_STOP, around_resonance
from .schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY, Issue, Param,
                     ResolvedSolver, resolve_values, resolved_solvers)
from .study import LogEvent

LINEWIDTHS, HERTZ = 'linewidths', 'hertz'
FIXED_ONLY = ((RANGE_PARAM, (START_STOP,)),)              # visible_if of frequency_start / frequency_stop
WINDOW_ONLY = ((RANGE_PARAM, (AROUND_RESONANCE,)),)
RESONANCE_SOURCE = 'resonance'    # record loss_from: the linewidth is that of the resonance itself
SAME_SHAPE = 0.8            # share of a common shape from which a followed resonance counts as recognised
OTHER_SHAPE = 0.5           # below it no resonance of the list is the followed one
PARTNER_DISTANCE = 1e-3     # relative distance of two frequencies whose shapes count together (a split pair)
MAX_Q = 1e11                # above it the imaginary part of a computed frequency is round-off, not a loss
LEAST_SHARE = 0.01          # share of the driven motion in the shape of the mode below which its peak is not judged
HALF_POWER = math.sqrt(0.5)
UNCLEAR_SHARE = 0.1         # two resonances on either side of the target, their distances to it closer than this share of
                            # their spacing: which one is number 1 is chance (the mesh decides)
_SEARCH_STUDIES = (FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY)   # studies whose estimates price the search


def range_param(what) -> Param:
    """The choice between a typed range and a window; `what` names the frequencies ('frequencies of the sweep')."""
    return Param(
        RANGE_PARAM, 'choice', START_STOP, label='Frequency range', choices=(START_STOP, AROUND_RESONANCE),
        choice_labels=((START_STOP, 'From start to stop'), (AROUND_RESONANCE, 'Around a resonance')),
        help=f"'{START_STOP}': frequency_start to frequency_stop. '{AROUND_RESONANCE}': the run first finds the "
             'resonances of window_physics and puts the window symmetrically around number window_mode, '
             'window_linewidths linewidths or window_width Hz wide in total. The log and summary resonance_window '
             'give the resonance (physics, mode, frequency and linewidth [Hz], q_factor), the range and what the check '
             'of the response found. In a sweep the same vibration is followed by its shape (share of the previous '
             'shape in the new one, the mass as weight): a warning when its number changes or less than '
             f'{SAME_SHAPE:g} of the shape is found again, an error of that value below {OTHER_SHAPE:g}.',
        tip=f'Where the {what} lie.\n\n'
            "- From start to stop: the two frequencies you type.\n"
            '- Around a resonance: the resonances are computed first, and the window is laid around the one you '
            'choose. It then follows that resonance when a sweep moves it.')


def resonance_params(count=None, used='the window follows') -> tuple:
    """The Params that name the resonance: physics, number and (count: its default) how many are searched; `used`: what
    the study does with it."""
    number = () if count is None else (
        Param('window_modes', 'int', count, label='Number of resonances searched', min=1, max=100,
              visible_if=WINDOW_ONLY,
              help=f'Resonances of window_physics nearest its target_frequency that are computed to find the one {used}, '
                   'before the drive and in the static state the drive starts from. More of them let a sweep follow the '
                   'vibration further.',
              tip=f'How many resonances are computed to find the one {used}, starting closest to the target frequency '
                  'of that physics.'),)
    return (
        Param('window_physics', 'ref', '', label='Resonance of', ref_kind='physics', optional=True,
              visible_if=WINDOW_ONLY,
              help=f'Physics whose resonance {used}; may stay empty when only one can give it.',
              tip='The physics whose resonance is used. Leave empty when the model has only one.'),
        Param('window_mode', 'int', 1, label='Resonance number', min=1, visible_if=WINDOW_ONLY,
              help='Number as in an eigenfrequency study of the same settings: 1 = nearest target_frequency of the '
                   'physics (0 Hz: the lowest). In a sweep the number at the first value; later values follow the '
                   'vibration.',
              tip="Which resonance: 1 is the one closest to the 'Target frequency' of that physics, 2 the next one."),
        *number)


def window_params(count=None) -> tuple:
    """The Params of the window; count: a study that searches the resonances for the window alone takes its number of
    them from this default (window_modes)."""
    return (
        *resonance_params(count),
        Param('window_unit', 'choice', LINEWIDTHS, label='Width given in', choices=(LINEWIDTHS, HERTZ),
              choice_labels=((LINEWIDTHS, 'Linewidths'), (HERTZ, 'Hertz')), visible_if=WINDOW_ONLY,
              help='linewidths: multiples of f0 / Q (full width at half maximum), which needs a loss in the model; '
                   'hertz: window_width.',
              tip='- Linewidths: multiples of the width of the resonance peak; needs a loss in the model.\n'
                  '- Hertz: a fixed width.'),
        Param('window_linewidths', 'float', 10.0, label='Window width', unit='linewidths', min=0.0, min_exclusive=True,
              visible_if=WINDOW_ONLY,
              help='Used with window_unit linewidths. Total width in units of f0 / Q; 10 reaches 5 linewidths to '
                   'either side.',
              tip='Total width of the window in linewidths of the resonance, used when the width is given in '
                  'linewidths.'),
        Param('window_width', 'float', None, label='Window width in hertz', unit='Hz', min=0.0, min_exclusive=True,
              optional=True, visible_if=WINDOW_ONLY,
              help='Used with window_unit hertz, needed then. Total width, half of it to either side of the resonance.',
              tip='Total width of the window in hertz, used when the width is given in hertz.'),
    )


# ---- validation ----
def window_issues(vctx, values, candidates, refused, modes, what='the frequency window follows') -> list:
    """Errors of a window's settings and an info naming the resonance (`what` it is for). candidates {physics name:
    PhysicsSpec} that can give it, refused {physics name: why not}, modes: number of resonances the study computes."""
    if not around_resonance(values):
        return []
    path, issues = ('study',), []
    name = values['window_physics'] or ''
    if values['frequencies']:
        issues.append(Issue('error', path, 'the frequency list and a window around a resonance exclude each other: '
                                           f"empty the list, or set {RANGE_PARAM} '{START_STOP}'"))
    if name in refused or not (name or candidates):
        problem = (f"the window cannot follow '{name}': {refused[name]}" if name else
                   'no physics of this study can give the window a resonance'
                   + ''.join(f"; '{other}': {reason}" for other, reason in refused.items()))
        issues.append(Issue('error', path, f"{problem}. Set {RANGE_PARAM} '{START_STOP}' and type the frequencies "
                                           f'(from an eigenfrequency study)'))
    elif name and name not in candidates:
        issues.append(Issue('error', path, f"window_physics '{name}' is not solved by this study for its resonances"
                                           + (f"; choose {' or '.join(candidates)}" if candidates else '')))
    elif not name and len(candidates) > 1:
        issues.append(Issue('error', path, f"window_physics: choose whose resonance the window follows: "
                                           f"{' or '.join(candidates)}"))
    if values['window_mode'] > modes:
        issues.append(Issue('error', path, f"window_mode {values['window_mode']} is above the {modes} resonances that "
                                           f'are computed: compute more of them'))
    if values.get('window_unit') == HERTZ and values['window_width'] is None:
        issues.append(Issue('error', path, 'window_width is empty: set the width of the window in Hz'))
    if not issues:
        followed = candidates[name or next(iter(candidates))]
        target = vctx.values(vctx.registry.physics_type(followed.type).settings, followed.settings)
        target = None if target is None else target.get('target_frequency')
        issues.append(Issue('info', path, (
            f"{what} resonance {values['window_mode']} of '{followed.name}'"
            + ('' if target is None else f' (counted from its target frequency {float(target):.6g} Hz)')
            + ', found in the run: the range is not known before')))
    return issues


# ---- the run ----
@dataclass
class ResonanceWindow:
    """The window of one run: its range [Hz], summary record and the followed shape (points, values, weights), None
    for a physics without; pair: the shapes of the resonances at the same frequency, itself included."""
    frequency_start: float
    frequency_stop: float
    record: dict
    shape: tuple | None = None
    pair: tuple = ()

    def values(self, values) -> dict:
        """The study's settings with this range typed in (definition_helpers.study_frequencies)."""
        return {**values, RANGE_PARAM: START_STOP, 'frequency_start': self.frequency_start,
                'frequency_stop': self.frequency_stop}


def open_window(session, values, name, eigen_solve, shapes, emit, quality) -> ResonanceWindow:
    """The window around the resonance of physics `name` that the settings name or, in a later run of a sweep, that has
    the shape followed so far (session.followed_modes, renewed). shapes: solver_hooks mode_shape of each resonance, or
    None. quality(mode number) -> (Q, inf: no loss, its source). ValueError where no window can be given."""
    resonances = list(eigen_solve.resonances)
    number, share = _chosen(session, name, values, resonances, shapes, emit)
    frequency, q_factor, source, linewidth = _line_of(resonances[number - 1], number, quality)
    lossless = not linewidth
    if values['window_unit'] == HERTZ:
        width = float(values['window_width'])
    elif lossless:
        raise ValueError(
            f"resonance {number} of '{name}' at {frequency:.6g} Hz "
            + ('grows instead of decaying, so it' if q_factor < 0.0 else 'was found without a loss and')
            + " has no linewidth: set window_unit 'hertz' and window_width, or give the material a loss (damping that "
              'only the drive has does not count)')
    else:
        width = float(values['window_linewidths']) * linewidth
    if width >= 2.0 * frequency:
        most = 2.0 * frequency
        raise ValueError(f"a window of {width:.6g} Hz around resonance {number} of '{name}' at {frequency:.6g} Hz "
                         f'reaches down to 0 Hz: make it narrower than {most:.6g} Hz'
                         + ('' if lossless else f' ({most / linewidth:.4g} linewidths)'))
    start, stop = frequency - 0.5 * width, frequency + 0.5 * width
    record = {'physics': name, 'mode': number, 'frequency': frequency, 'linewidth': None if lossless else linewidth,
              'q_factor': None if lossless else q_factor, 'loss_from': None if lossless else source,
              'frequency_start': start, 'frequency_stop': stop, 'shape_share': share,
              'others': _others(name, number, resonances, start, stop, linewidth, emit)}
    emit(LogEvent('info', f"Frequency window: {start:.8g} to {stop:.8g} Hz around resonance {number} of '{name}' at "
                          f'{frequency:.8g} Hz'
                          + (', no loss' if lossless else f', linewidth {linewidth:.4g} Hz (Q = {q_factor:.4g}, from '
                                                          f'the {source}), {width / linewidth:.4g} linewidths wide')
                          + ('' if share is None else f'; {share:.0%} of the shape followed so far')))
    _spacing_issues(values, frequency, linewidth, start, stop, emit)
    reach = _searched_reach(eigen_solve, resonances)
    if reach is not None and (start < reach[0] or stop > reach[1]):
        emit(LogEvent('info', f'the {len(resonances)} resonances computed cover {max(reach[0], 0.0):.6g} to '
                              f'{reach[1]:.6g} Hz: more of them may lie in the rest of the window'))
    return ResonanceWindow(start, stop, record, *_remember(session, name, number, resonances, shapes))


def detuned_range(session, values, name, eigen_solve, shapes, emit, quality, detunings) -> ResonanceWindow:
    """As open_window, but the range from detunings = (first, last) [linewidths f0 / Q above the resonance, negative
    below], equal for one frequency. ValueError also where the choice of the resonance is chance."""
    resonances = list(eigen_solve.resonances)
    number, share = _chosen(session, name, values, resonances, shapes, emit)
    frequency, q_factor, source, linewidth = _line_of(resonances[number - 1], number, quality)
    if not linewidth:
        raise ValueError(
            f"resonance {number} of '{name}' at {frequency:.6g} Hz "
            + ('grows instead of decaying' if q_factor < 0.0 else 'was found without a loss')
            + f': no linewidth to count a detuning in. Give the film a loss, or type the frequencies ({RANGE_PARAM} '
              f"'{START_STOP}')")
    if share is None:   # in a later run of a sweep the shape decides, not the distance to the target
        _refuse_chance(name, number, resonances, eigen_solve.info.get('target_frequency'), linewidth)
    start, stop = (frequency + float(detuning) * linewidth for detuning in detunings)
    if not start > 0.0:
        raise ValueError(f"a detuning of {detunings[0]:.6g} linewidths ({linewidth:.6g} Hz) from resonance {number} of "
                         f"'{name}' at {frequency:.6g} Hz lies below 0 Hz")
    others = _others(name, number, resonances, min(start, frequency), max(stop, frequency), linewidth, emit,
                     f'also lie between resonance {number} and the frequencies of the drive: the states can belong to '
                     f'several vibrations, the detuning is counted from number {number}')
    record = {'physics': name, 'mode': number, 'frequency': frequency, 'linewidth': linewidth, 'q_factor': q_factor,
              'loss_from': source, 'frequency_start': start, 'frequency_stop': stop, 'shape_share': share,
              'others': others, 'detuning_start': float(detunings[0]), 'detuning_stop': float(detunings[1])}
    span = (f'{start:.9g} Hz, {detunings[0]:+.4g} linewidths from' if start == stop else
            f'{start:.9g} to {stop:.9g} Hz, {detunings[0]:+.4g} to {detunings[1]:+.4g} linewidths from')
    emit(LogEvent('info', f"Drive frequency: {span} resonance {number} of '{name}' at {frequency:.9g} Hz, linewidth "
                          f'{linewidth:.4g} Hz (Q = {q_factor:.4g})'
                          + ('' if share is None else f'; {share:.0%} of the shape followed so far')))
    return ResonanceWindow(start, stop, record, *_remember(session, name, number, resonances, shapes))


def _chosen(session, name, values, resonances, shapes, emit) -> tuple:
    """_followed of the number the settings name; ValueError when fewer resonances were found."""
    asked = int(values['window_mode'])
    if asked > len(resonances):
        raise ValueError(f"the window should follow resonance {asked} of '{name}', but {len(resonances) or 'none'} "
                         f"{'was' if len(resonances) == 1 else 'were'} found{_list_text(resonances)}. Move the target "
                         f"frequency of '{name}' near the resonance, or compute more resonances")
    return _followed(session, name, asked, resonances, shapes, emit)


def _line_of(resonance, number, quality) -> tuple:
    """(frequency [Hz], Q, its source, linewidth f / Q [Hz], 0: no loss or growth)."""
    q_factor, source = quality(number)
    frequency, q_factor = float(resonance.frequency), float(q_factor)
    return frequency, q_factor, source, frequency / q_factor if 0.0 < q_factor < MAX_Q else 0.0


def _refuse_chance(name, number, resonances, target, linewidth) -> None:
    """ValueError when a resonance on the other side of the target [Hz] lies about as near it as the chosen one."""
    if target is None:
        return
    chosen = resonances[number - 1].frequency - target
    for other, resonance in enumerate(resonances, 1):
        distance = resonance.frequency - target
        spacing = abs(distance - chosen)
        if (other != number and distance * chosen <= 0.0 and spacing > UNCLEAR_SHARE * linewidth
                and abs(abs(distance) - abs(chosen)) < UNCLEAR_SHARE * spacing):
            raise ValueError(
                f"unclear which resonance of '{name}' is number {number}: number {number} at "
                f'{resonances[number - 1].frequency:.9g} Hz and number {other} at {resonance.frequency:.9g} Hz lie about '
                f'equally far from the target frequency {target:.9g} Hz, so another mesh could swap them. Move the target '
                f"frequency of '{name}' to the one that is meant")


def _remember(session, name, number, resonances, shapes) -> tuple:
    """(shape, pair) of ResonanceWindow, the shape kept for the next run of a sweep."""
    pair = () if shapes is None else tuple(shapes[index] for index in np.flatnonzero(near_partners(resonances, number)))
    shape = None if shapes is None else shapes[number - 1]
    last = session.followed_modes.get(name)
    session.followed_modes[name] = {   # a split pair comes in any mix of its two shapes: the earlier shape stays
        'mode': number, 'shape': last['shape'] if last is not None and len(pair) > 1 else shape}
    return shape, pair


def frequency_of(resonance) -> float:
    """[Hz] of a resonance of any solver (optical ones have omega alone)."""
    if hasattr(resonance, 'frequency'):
        return float(resonance.frequency)
    return float(resonance.omega.real) / (2.0 * math.pi)


def near_partners(resonances, number):
    """bool per resonance: at the frequency of resonance `number` within PARTNER_DISTANCE (itself included)."""
    frequencies = np.array([frequency_of(resonance) for resonance in resonances])
    return np.abs(frequencies - frequencies[number - 1]) <= PARTNER_DISTANCE * frequencies[number - 1]


def _list_text(resonances) -> str:
    return '' if not resonances else ': ' + ', '.join(f'{number} at {resonance.frequency:.6g} Hz'
                                                      for number, resonance in enumerate(resonances, 1))


def _followed(session, name, asked, resonances, shapes, emit) -> tuple:
    """(number of the resonance to follow, share of the shape followed so far or None in the first run)."""
    last = session.followed_modes.get(name)
    if last is None:
        return asked, None
    if shapes is None or last['shape'] is None:
        emit(LogEvent('warning', f"the window follows resonance number {asked} of '{name}', whose shape this solver "
                                 f'does not give: if two resonances have changed places in the sweep, this is another '
                                 'vibration. Compare the frequencies of the values'))
        return asked, None
    overlaps = np.array([shape_share(last['shape'], shape) for shape in shapes])
    number = int(np.argmax(overlaps)) + 1
    share = float(overlaps[near_partners(resonances, number)].sum())
    if share < OTHER_SHAPE:
        raise ValueError(
            f"the vibration of '{name}' the window follows is not among the {len(resonances)} resonances computed "
            f"here: the "
            f'most similar one, number {number}, has {share:.0%} of its shape. Compute more resonances, let the target '
            f"frequency of '{name}' move with the swept parameter, or take smaller steps")
    if share < SAME_SHAPE:
        emit(LogEvent('warning', f"the window follows resonance {number} of '{name}' at "
                                 f'{resonances[number - 1].frequency:.6g} Hz, '
                                 f'which has only {share:.0%} of the shape followed before: two vibrations may be '
                                 f'mixing here. Take smaller steps of the swept parameter to tell them apart'))
    if number != last['mode']:
        emit(LogEvent('warning', f"the vibration of '{name}' the window follows is now resonance {number}, it was "
                                 f"resonance {last['mode']}: other settings that name a resonance by its number do not "
                                 'follow it'))
    return number, share


def shape_share(old, new) -> float:
    """Share |<a, b>|^2 / (|a|^2 |b|^2) of two mode shapes (points (n, d), values (n, c), weights (n,)) on the nodes of
    the new one (moved_values)."""
    return field_overlaps(moved_values(old, new), new[1], new[2])[0]


def moved_values(old, new) -> np.ndarray:
    """The values of the mode shape `old` on the nodes of `new`: read at the nearest node, both bodies scaled to the
    same box; 0 where the two have other components or dimensions."""
    points, values, weights = new
    old_points, old_values, old_weights = old
    if values.shape[1] != old_values.shape[1] or points.shape[1] != old_points.shape[1]:
        return np.zeros(values.shape)
    if old_points.shape == points.shape and np.array_equal(old_points, points):
        return old_values
    from scipy.spatial import cKDTree
    held, body = old_weights > 0.0, weights > 0.0   # the nodes that move: those of the vibrating body
    moved = np.zeros(values.shape, dtype=old_values.dtype)
    moved[body] = old_values[held][cKDTree(_in_box(old_points[held])).query(_in_box(points[body]))[1]]
    return moved


def _in_box(points):
    low, size = points.min(axis=0), np.ptp(points, axis=0)
    return (points - low) / np.where(size > 0.0, size, 1.0)


def _share(a, b, weights) -> float:
    return field_overlaps(a, b, weights)[0]


def field_overlaps(a, b, weights) -> tuple:
    """(share |<b, a>|^2 / (|a|^2 |b|^2), complex factor <b, a> / |b|^2 of b in a) of values (n, c)."""
    product = weights[:, None] * a
    own, other = float(np.vdot(a, product).real), float(np.vdot(b, weights[:, None] * b).real)
    if not own * other > 0.0:
        return 0.0, 0.0
    overlap = np.vdot(b, product)
    return float(abs(overlap) ** 2 / (own * other)), overlap / other


def _others(name, number, resonances, start, stop, linewidth, emit,
            told='also lie in the window: the curve can show several peaks. A narrower window shows one') -> list:
    """[mode numbers] of the other resonances found inside the range, told to the log."""
    own = resonances[number - 1].frequency
    inside = [(other, resonance.frequency) for other, resonance in enumerate(resonances, 1)
              if other != number and start <= resonance.frequency <= stop]
    close = max(PARTNER_DISTANCE * own, linewidth)
    for level, entries, tail in (
            ('info', [entry for entry in inside if abs(entry[1] - own) <= close], 'lie at nearly the same frequency'),
            ('warning', [entry for entry in inside if abs(entry[1] - own) > close],
             told)):
        if entries:
            found = ', '.join(f'{other} ({frequency:.6g} Hz)' for other, frequency in entries)
            emit(LogEvent(level, f"resonances of '{name}' {found} {tail}"))
    return [other for other, _ in inside]


def _spacing_issues(values, frequency, linewidth, start, stop, emit) -> None:
    count = int(values['n_frequencies'])
    step = (stop - start) / max(count - 1, 1)
    if count > 1 and linewidth and step > 1.001 * linewidth:   # 11 frequencies over 10 linewidths: none
        emit(LogEvent('warning', f'the frequencies of the window are {step:.4g} Hz apart, more than the linewidth of '
                                 f'{linewidth:.4g} Hz: the curve can miss the peak. Take more frequencies or a '
                                 f'narrower window'))
    if not linewidth and count % 2 and not values['log_spacing']:
        emit(LogEvent('warning', f'the middle frequency of the window is the resonance itself ({frequency:.6g} Hz), '
                                 f'which '
                                 'has no loss here: without a loss in the drive the answer there has no limit. Take an '
                                 'even number of frequencies or give the material a loss'))


def _searched_reach(eigen_solve, resonances):
    """(lowest, highest) frequency [Hz] inside which a search from one target found every resonance; None unknown."""
    target = eigen_solve.info.get('target_frequency')
    if target is None or not math.isfinite(target):
        return None
    distance = max(abs(resonance.frequency - target) for resonance in resonances)
    return target - distance, target + distance


def judge_lines(window, lines, emit) -> None:
    """Record and check the lines [(frequency, full linewidth)] [Hz] the driven resonance has: outside or at the edge of
    the window, or wider than it."""
    record = window.record
    record['driven_lines'] = [[float(frequency), float(width)] for frequency, width in lines]
    for frequency, width in lines:
        if not window.frequency_start < frequency < window.frequency_stop:
            text = 'lies outside the window'
        elif width > window.frequency_stop - window.frequency_start:
            text = 'is wider than the window'
        else:
            continue
        emit(LogEvent('warning', f"with the light, the line of resonance {record['mode']} of '{record['physics']}' at "
                                 f'{frequency:.8g} Hz with a width of {width:.4g} Hz {text} '
                                 f'({window.frequency_start:.8g} '
                                 f'to {window.frequency_stop:.8g} Hz): take a wider window'))


class ResponseCheck:
    """The driven motion in the shape of the followed resonance (of a split pair: in both shapes) at every frequency,
    then what it tells about the window (finish)."""

    def __init__(self, window, solver, emit):
        self.window, self.solver, self.emit = window, solver, emit
        self.weights = window.shape[2]
        self.weighted = []   # per shape: weights * conj(shape), of norm 1
        for _, shape, weights in window.pair:
            weighted = weights[:, None] * np.conj(shape)
            self.weighted.append(weighted / math.sqrt(float(np.sum(weighted * shape).real)))
        self.frequencies, self.amplitudes, self.shares = [], [], []

    def sample(self, frequency) -> None:
        """After solve_frequency_response(frequency) with its fields."""
        values = self.solver.response_shape()
        amplitude = math.sqrt(sum(abs(np.sum(weighted * values)) ** 2 for weighted in self.weighted))
        total = float(np.sum(self.weights[:, None] * np.abs(values) ** 2))
        self.frequencies.append(float(frequency))
        self.amplitudes.append(float(amplitude))
        self.shares.append(float(amplitude ** 2 / total) if total > 0.0 else 0.0)

    def finish(self) -> None:
        """Fill the window's record (response_peak [Hz], response_share) and warn when the drive hardly moves the mode,
        or its peak is at the edge of the window or wider than it."""
        if len(self.frequencies) < 3:
            return
        order = np.argsort(self.frequencies)
        frequencies, amplitudes = np.array(self.frequencies)[order], np.array(self.amplitudes)[order]
        record, best, share = self.window.record, int(np.argmax(amplitudes)), max(self.shares)
        record['response_share'] = share
        mode = f"resonance {record['mode']} of '{record['physics']}'"
        if share < LEAST_SHARE:
            self.emit(LogEvent('warning', f'the drive hardly moves {mode}: at most {share:.2g} of the driven motion '
                                          f'has its '
                                          'shape, so the window shows little of it. Drive where this vibration moves, '
                                          'or follow another resonance'))
            return
        record['response_peak'] = float(frequencies[best])
        width = self.window.frequency_stop - self.window.frequency_start
        if best in (0, len(frequencies) - 1):
            text = (f"is largest at the {'last' if best else 'first'} frequency, {frequencies[best]:.8g} Hz: the peak "
                    'lies at the edge of the window or outside')
        elif (width >= 2.0 * (record['linewidth'] or 0.0)
              and min(amplitudes[0], amplitudes[-1]) > HALF_POWER * amplitudes[best]):
            text = 'does not fall to half its power inside the window: the driven peak is wider than the window'
        else:
            return
        self.emit(LogEvent('warning', f'the driven motion in the shape of {mode} {text}. Usually the drive has losses '
                                      f'or loads that the resonance alone does not have. Take a wider window'))


# ---- estimates: the search as the physics' own eigenfrequency study prices it ----
def _window_search(spec, registry, physics_spec, parameters):
    """(spec of the search as an eigenfrequency study, its solvers) of the physics the window of a study of
    _SEARCH_STUDIES follows; None for every other physics and study."""
    if spec.study.type not in _SEARCH_STUDIES:
        return None
    try:
        values = resolve_values(registry.study_type(spec.study.type).params, spec.study.settings or {}, parameters)
    except (KeyError, ValueError, TypeError):   # reported by validate
        return None
    physics_type = registry.physics_type(physics_spec.type)
    if not around_resonance(values) or not physics_type.resonance_window_grids or values['window_physics'] not in (
            '', None, physics_spec.name):
        return None
    view = copy.copy(spec)
    view.study = copy.copy(spec.study)
    view.study.type, view.study.settings = EIGENFREQUENCY_STUDY, {'n_resonances': values['window_modes']}
    solvers = resolved_solvers(view, registry, physics_spec, EIGENFREQUENCY_STUDY, parameters)
    if not physics_type.solver_roles['eigen'].used_in(spec.study.type):   # the solver's own host default
        arpack = registry.solver_type('arpack_shift_invert')
        solvers['eigen'] = ResolvedSolver(arpack, resolve_values(arpack.params, {}, {}), None)
    return view, solvers


def window_memory(spec, registry, physics_spec, parameters, estimate_of, driven) -> MemoryEstimate:
    """What the search needs beyond the driven solves (it is over before them): estimate_of(spec, solvers) -> the
    physics' MemoryEstimate, driven: that of the sweep."""
    search = _window_search(spec, registry, physics_spec, parameters)
    if search is None:
        return MemoryEstimate()
    found = estimate_of(*search)
    label = 'resonance search of the window, beyond the driven solves'
    return MemoryEstimate.from_items(
        host_items=((label, max(found.host - driven.host, 0)),),
        transient_items=((EIGEN_SOLVE_PHASE, label, max(found.device_peak - driven.device_peak, 0)),))


def window_time(context, estimate_of):
    """TimeEstimate of the search, or None: the 'eigen' items of estimate_of(context) in an eigenfrequency study
    (time_estimate.TimeContext); its matrices are those of the driven solves."""
    from ..core.time_estimate import TimeEstimate
    from .time_estimate import StudyCounts
    search = _window_search(context.spec, context.registry, context.physics_spec, context.parameters)
    if search is None:
        return None
    view, solvers = search
    study_type = context.registry.study_type(EIGENFREQUENCY_STUDY)
    values = resolve_values(study_type.params, view.study.settings, context.parameters)
    found = estimate_of(replace(context, spec=view, solvers=solvers,
                                study=StudyCounts(EIGENFREQUENCY_STUDY, values, study_type.time_counts(values))))
    return TimeEstimate(tuple(
        replace(item, label=f'{item.label} (resonance for the window)', counter=(), seconds_counter=())
        for item in found.items if item.role == 'eigen'))
