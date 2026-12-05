"""Iterations result view both GUIs can share (browser web.iterations_api; the Qt GUI shows none yet): the
core.iteration_log snapshot of a run turned into plot groups for a first-time user, one per recorded loop (its title in
plain words with the method as a side note, the latest and previous solve, the tolerance, the solves of a repeated
loop) plus a short reading of each curve (how fast it falls, flattening, growing). Qt-free; plain Python lists."""
import math

from .results_plots import REFERENCE_COLOR, SERIES_COLORS
from .results_text import physics_text

ITERATIONS_INTRO = ('Each point measures how far the current guess is from satisfying the equations; the solver stops '
                    'when the curve drops below the dashed tolerance. A straight steep fall is fast; a curve that '
                    'flattens or rises shows why a run is slow or fails.')
ITERATIONS_EMPTY = ('No iterative solver has reported in this run: direct solvers, explicit time stepping and '
                    'eigenvalue searches by ARPACK finish without iterations to show.')
ITERATIONS_WAITING = 'Running: the curves appear as soon as the first iterative solver of this run reports.'
ITERATIONS_NONE = 'No run yet: Compute shows here, while it runs, how each iterative solver converges.'
ITERATIONS_STALE = 'The model changed since this run (New / Open): run it again to see its iterations.'
TOLERANCE_SERIES = 'tolerance'
PREVIOUS_SUFFIX = ' (previous)'
PER_SOLVE_TIP = ('How much work each repeated solve took over the run: a count that climbs means the problem gets '
                 'harder as the run goes on (a stiffer state, a growing time step, a bias near breakdown).')
# drawing of each curve of a group (OSPlot series keys): the latest solve strong, the previous one grey dotted, the
# tolerance a dashed level, the per-solve counts with markers
SERIES_STYLE = {'latest': {'color': SERIES_COLORS[0], 'dash': 'solid', 'width': 2},
                'previous': {'color': REFERENCE_COLOR, 'dash': 'dot', 'width': 1.5},
                'tolerance': {'color': SERIES_COLORS[1], 'dash': 'dash', 'width': 1.5},
                'per_solve': {'color': SERIES_COLORS[2], 'dash': 'solid', 'width': 1.5, 'marker': 'o',
                              'markerSize': 5}}
_X_UNITS = {'time': 's'}
_FLAT_SHARE = 0.25          # last share of a curve's points judged for flattening
_FLAT_GAIN = 0.5            # ... flattened when it fell by less than this factor over that share
_MIN_RATE_POINTS = 3        # points (beyond the first) a rate needs
_GROWTH = 10.0              # 'grows' only when the latest value is this many times the first (CG residuals wander)
_MIN_GROWTH_POINTS = 8      # ... and the solve has this many points (a solve just started says nothing yet)
_Y_LABEL_CHARS = 36         # a longer quantity is the 'Plotted:' line alone (a vertical axis label would be cut)
PLOTTED_PREFIX = 'Plotted: '


def _number(value) -> str:
    return 'not a number' if not math.isfinite(value) else f'{value:.3g}'


def _plural(count, word) -> str:
    return f'{count:g} {word}' + ('' if count == 1 else 's')


def stream_physics_text(spec, registry, physics) -> str:
    """'name (type label)' of a stream's physics; a coupled loop lists its physics; '' = the study itself."""
    if not physics:
        return 'Study'
    names = [name.strip() for name in physics.split(',')]
    if spec is None or registry is None:
        return physics
    texts = []
    for name in names:
        try:
            spec.physics_by_name(name)
        except KeyError:
            texts.append(name)
            continue
        texts.append(physics_text(spec, registry, name))
    return ', '.join(texts) if len(texts) > 1 else texts[0]


def _reading(stream, x, y):
    """Plain-words reading of the current curve: below / above the tolerance, the average factor per x unit and the
    iterations still needed at that rate, flattening or growth (the why of a slow or failing loop)."""
    tolerance = stream['tolerance']
    finite = [(px, py) for px, py in zip(x, y) if math.isfinite(py)]
    if len(finite) < len(y):
        return 'The value became infinite or not a number: the iteration broke down (diverged).'
    if not finite:
        return ''
    last_x, last_y = finite[-1]
    unit = stream['x_label']
    if stream['x_kind'] == 'time':
        if tolerance is not None and last_y <= tolerance:
            return f'Below the dashed level at t = {_number(last_x)} s: the run could stop here.'
        return ''
    texts = []
    if tolerance is not None and last_y <= tolerance:
        texts.append(f'Converged: below the tolerance after {_plural(last_x, unit)}.')
    first_x, first_y = finite[0]
    if not stream['log_y'] or len(finite) <= _MIN_RATE_POINTS or not (first_y > 0.0 and last_y > 0.0):
        return ' '.join(texts)
    span = last_x - first_x
    if span <= 0.0:
        return ' '.join(texts)
    if last_y > first_y:
        if last_y > _GROWTH * first_y and len(finite) >= _MIN_GROWTH_POINTS:
            texts.append(f'The value is now {last_y / first_y:.3g} times its first one: the iteration is not '
                         'converging (a smaller step, relaxation below 1 or a better starting guess can help).')
        return ' '.join(texts)
    factor = (last_y / first_y) ** (1.0 / span)
    if tolerance is not None and last_y > tolerance and factor < 1.0:
        more = math.log(tolerance / last_y) / math.log(factor)
        texts.append(f'On average each {unit} multiplies the value by {factor:.3g}: about {more:.3g} more '
                     f'{unit}s to reach the tolerance at this rate.')
    elif factor < 1.0 and not texts:
        texts.append(f'On average each {unit} multiplies the value by {factor:.3g}.')
    tail = finite[int(len(finite) * (1.0 - _FLAT_SHARE)):]
    if (len(tail) > _MIN_RATE_POINTS and tolerance is not None and last_y > tolerance
            and tail[-1][1] > _FLAT_GAIN * tail[0][1]):
        texts.append('The curve has flattened: each step gains little now (for a linear solver: a stronger '
                     'preconditioner such as multigrid, or a direct solver; for a nonlinear loop: relaxation or a '
                     'smaller load or bias step).')
    return ' '.join(texts)


def iteration_groups(snapshot, spec=None, registry=None) -> list:
    """One plot group per stream of a core.iteration_log snapshot (outer loops first): {key, title, method, quantity,
    plotted (the 'Plotted: quantity' line), y_label (the quantity when short, else ''), x_label, x_unit,
    log_y, tolerance, tolerance_text, status, reading, latest {name, x, y}, previous {name, x, y} | None, per_solve
    {title, x_label, y_label, tip, x, y} | None}; spec / registry (the built model) name the physics."""
    groups = []
    # the outer loops first (study, nonlinear), then the solves nested in them (linear / eigen runtimes); stable
    streams = sorted(snapshot.get('streams', ()), key=lambda stream: (not stream['key'].startswith('study/'),
                                                                       bool(stream.get('nested'))))
    for stream in streams:
        solve_label = stream['solve_label']
        x_label = stream['x_label']
        current, previous = stream['current'], stream['previous']
        tolerance = stream['tolerance']
        title = f"{stream_physics_text(spec, registry, stream['physics'])} — {stream['task']}"
        latest = {'name': f"{solve_label} {current['solve']}", 'x': current['x'], 'y': current['y']}
        if previous is not None and previous['x']:
            previous = {'name': f"{solve_label} {previous['solve']}{PREVIOUS_SUFFIX}", 'x': previous['x'],
                        'y': previous['y']}
        else:
            previous = None
        last_x = current['x'][-1] if current['x'] else math.nan
        last_y = current['y'][-1] if current['y'] else math.nan
        if stream['x_kind'] == 'time':
            where = f't = {_number(last_x)} s'
        else:
            where = _plural(last_x, x_label)
        status = f"{solve_label.capitalize()} {current['solve']}"
        if stream['solves'] > 1:
            status += f" of {stream['solves']}"
        status += f': {where}, latest value {_number(last_y)}'
        if tolerance is not None:
            status += f', tolerance {tolerance:g}'
        per_solve = None
        rows = stream['per_solve']
        if stream['solves'] > 1 and stream['x_kind'] != 'time':
            per_solve = {'title': f'{x_label.capitalize()}s per {solve_label} over the run',
                         'x_label': f'{solve_label} number', 'y_label': f'{x_label}s', 'tip': PER_SOLVE_TIP,
                         'x': rows['solve'], 'y': rows['last_x']}
        groups.append({
            'key': stream['key'], 'title': title, 'method': f"Method: {stream['method']}",
            'quantity': stream['quantity'], 'plotted': PLOTTED_PREFIX + stream['quantity'],
            'y_label': stream['quantity'] if len(stream['quantity']) <= _Y_LABEL_CHARS else '', 'x_label': x_label, 'x_unit': _X_UNITS.get(stream['x_kind'], ''),
            'log_y': bool(stream['log_y']), 'tolerance': tolerance,
            'tolerance_text': f'{TOLERANCE_SERIES} {tolerance:g}' if tolerance is not None else '',
            'status': status, 'reading': _reading(stream, current['x'], current['y']),
            'latest': latest, 'previous': previous, 'per_solve': per_solve, 'version': stream['version']})
    return groups
