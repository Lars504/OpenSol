"""What a comparison says: the times of a case, the choice that is fastest with the same results, how time and memory
grow with the mesh, and the files of it (compare.json, .csv, .html, and lines for the terminal). Also the times of one
run as JSON or CSV. Reads the plain record of runner.py, so a stored compare.json gives the same report."""
import csv
import io
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds
from ..io.results_io import write_json
from ..solvers.residual_check import CHECK_PHASE
from .differences import SAME_LIMIT

JSON_FILE, CSV_FILE, PAGE_FILE = 'compare.json', 'compare.csv', 'compare.html'
STATUS_TEXTS = {'planned': 'waiting', 'running': 'running', 'ok': 'done', 'not_converged': 'not converged',
                'failed': 'failed', 'refused': 'cannot run', 'out_of_memory': 'out of memory', 'killed': 'killed',
                'crashed': 'crashed', 'timeout': 'over the time limit', 'slower': 'much slower, stopped',
                'skipped': 'skipped', 'cancelled': 'cancelled'}
TIME_NAMES = ('total', 'build', 'study', 'output', 'box')
# Times this close count as equal: of several runs a part, or their spread; of single runs, whose spread is not known, a
# larger part; and always what a machine does in passing [s]
AS_FAST, AS_FAST_SINGLE, AS_FAST_SECONDS = 0.05, 0.15, 0.01
DISTURBED = 'something else computed meanwhile: its time does not count'
_BROKEN = ('failed', 'crashed', 'killed', 'out_of_memory', 'refused')
LEAST_MEMORY = 8 * 2 ** 20   # a run that adds less than this says nothing about growth
MIN_GROWTH_SIZES = 3
_LEAST_BOX_SHARE = 0.1    # below this part of the run, another solver changes little


# ---- one run ----
def steps_of(summary) -> dict:
    """The 'steps' of a run's times, {} for a run without them (another version of the program)."""
    return (summary.get('run_times') or {}).get('steps') or {}


def run_record(run, summary, step) -> dict:
    """The times of one run: total = the wall time of the run, build / study as the program counts them, output the
    rest, box the seconds of the step (None: that step was not timed). The check of the solves, which only a
    comparison makes, is taken off."""
    total, build, study = (_seconds(summary.get(name)) for name in ('wall_time', 'build_seconds_total',
                                                                    'study_seconds'))
    timed = steps_of(summary)
    check = ((timed.get('output') or {}).get('phases') or {}).get(CHECK_PHASE)
    if check is not None and None not in (total, build, study):
        total, build = total - check['seconds'], build - check['build_seconds']
        study -= check['seconds'] - check['build_seconds']
    rest = None if None in (total, build, study) else max(total - build - study, 0.0)
    return {'folder': run.get('folder', ''), 'status': run.get('status', ''), 'cold': bool(run.get('cold')),
            'total': total, 'build': build, 'study': study, 'output': rest,
            'box': _seconds((timed.get(step) or {}).get('seconds')), 'cpu_seconds': _seconds(run.get('cpu_seconds')),
            'process_seconds': _seconds(run.get('process_seconds'))}


def _seconds(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def summarise(runs) -> dict:
    """{name of TIME_NAMES: {'median', 'min', 'max', 'count'}} over the completed warm runs (only a cold one: over
    that), 'warm': whether they are warm, 'cold_total', 'threads': processor time over wall time."""
    done = [run for run in runs if run['status'] == 'completed']
    warm = [run for run in done if not run['cold']]
    used = warm or done
    result = {'warm': bool(warm), 'cold_total': next((run['total'] for run in done if run['cold']), None)}
    for name in TIME_NAMES:
        values = [run[name] for run in used if run[name] is not None]
        result[name] = {'median': statistics.median(values), 'min': min(values), 'max': max(values),
                        'count': len(values)} if values else None
    wall = sum(run['process_seconds'] or 0.0 for run in used)
    result['threads'] = sum(run['cpu_seconds'] or 0.0 for run in used) / wall if wall else None
    return result


def memory_record(runs, watched=0) -> dict | None:
    """The memory of a case: 'peak_bytes' of the whole program (watched: what the runner saw, all there is of a killed
    child) with how it is known ('method', PeakMemory), and 'run_bytes', what its last warm run added to the loaded
    program (None: there is none, or the system tells only a bound)."""
    records = [run['memory'] for run in runs if run.get('memory')]
    peaks = [record['peak_bytes'] for record in records] + ([watched] if watched else [])
    if not peaks:
        return None
    warm = [run['memory'] for run in runs if run.get('memory') and not run['cold']]
    exact = [record for record in warm if record['method'] in ('reset', 'raised')]
    return {'peak_bytes': max(peaks), 'method': records[0]['method'] if records else 'process',
            'run_bytes': max(exact[-1]['peak_bytes'] - exact[-1]['baseline_bytes'], 0) if exact else None}


def solver_record(summary, box) -> dict | None:
    """What the solver job was in a run: {'type', 'backend', 'precision', 'settings', 'counters'} of summary.json."""
    physics = (summary.get('solvers') or {}).get(box.physics) or {}
    return (physics.get('roles') or {}).get(box.role)


def library_of(solver) -> str:
    """The library a solver job ran with ('' where it uses none)."""
    return (solver.get('counters') or {}).get('back_end') or ''


def unused_library(solver) -> str:
    """Remark where the library a choice names factorised nothing (a physics that solves the systems of its modes
    itself, or a study without such a system), '' else: the choices of libraries then differ in nothing."""
    counters = (solver or {}).get('counters') or {}
    made = [counters[name] for name in ('factorizations', 'eigen_factorizations') if name in counters]
    if not library_of(solver or {}) or not made or any(made):
        return ''
    return f'{library_of(solver)} was not used: this step factorised nothing'


def unconverged(summary) -> str:
    """Why the results of a run are not converged, '' when nothing says so."""
    for physics, record in (summary.get('solvers') or {}).items():
        for role, solver in (record.get('roles') or {}).items():
            for name in ('unconverged_solves', 'eigen_unconverged'):
                count = (solver.get('counters') or {}).get(name)
                if count:
                    return f'{physics}, {role}: {count} solve{"s" if count != 1 else ""} did not converge'
    message = ' '.join((summary.get('message') or '').split())
    return message if 'not converge' in message else ''


# ---- judgement ----
def median(case, name='total'):
    entry = (case.get('times') or {}).get(name)
    return None if entry is None else entry['median']


def spread(case, name='total') -> float:
    """Half the range of the runs over their median."""
    entry = (case.get('times') or {}).get(name)
    return 0.5 * (entry['max'] - entry['min']) / entry['median'] if entry and entry['median'] else 0.0


def is_same(case) -> bool:
    """Whether the case may be called better: it ran to its end, converged, and its results are those of the reference
    (which is the measure itself)."""
    return case['status'] == 'ok' and (case['reference'] is None
                                       or bool(case['difference'] and case['difference']['same']))


def verdict(case, record) -> tuple:
    """(text, level '' | 'good' | 'warning') about the results of a case."""
    if case['reference'] is None:
        return ('the reference', '') if case['status'] == 'ok' else ('', '')
    if case['status'] not in ('ok', 'not_converged'):
        return '', ''
    difference = case['difference']
    if case['status'] == 'not_converged':
        return 'not converged, not to be trusted', 'warning'
    if difference is None or difference['largest'] is None:
        return 'nothing to compare', 'warning'
    if difference['same']:
        return 'same results', 'good'
    reference, own = median(record['cases'][case['reference']]), median(case)
    faster = own is not None and reference is not None and own < reference
    return ('faster, but other results' if faster else 'other results'), 'warning'


def conclusion(record, plain=False) -> dict:
    """{'text': [sentences], 'sizes': [{'size', 'fastest' (case number or None), 'equal': [numbers], 'least_memory'}],
    'growth': [growth entries]} of the cases so far. plain: the sentences name a method in the words of the settings
    form, not by its label."""
    sizes, sentences = [], []
    for index in range(len(record['sizes'])):
        entry = _best_of(record, [case for case in record['cases'] if case['size'] == index])
        sizes.append({'size': index, **entry})
    growths = growth(record)
    if record['state'] in ('planned', 'running'):
        return {'text': [], 'sizes': sizes, 'growth': growths}
    done = [entry for entry in sizes if entry['fastest'] is not None]
    if record['state'] != 'finished':
        sentences.append('The comparison was stopped before it was done.')
    if not done:
        sentences.append('No case ran to its end with results to rely on.')
    elif record['settings']['checkout']:
        sentences += [text for case in record['cases'] if (text := _version_sentence(record, case, plain))]
    else:
        sentences += [_best_sentence(record, entry, plain) for entry in done]
        sentences += _memory_sentence(record, done[-1], plain)
        sentences += _one_size_sentence(record, done)
    sentences += _doubtful_sentences(record, plain)
    names = {case['row']: _name(record, case, plain) for case in record['cases']}
    sentences += [_growth_sentence(entry, names[entry['row']]) for entry in growths if entry['time'] is not None]
    if done:
        sentences += _share_sentence(record, done[-1])
    return {'text': sentences, 'sizes': sizes, 'growth': growths}


def _best_of(record, cases) -> dict:
    able = [case for case in cases if is_same(case) and not case.get('disturbed') and median(case) is not None]
    fastest = min(able, key=median, default=None)
    if fastest is None:
        return {'fastest': None, 'equal': [], 'least_memory': None}
    equal = [case['number'] for case in able if case is not fastest and _as_fast(case, fastest)]
    with_memory = [case for case in able if peak(case) is not None]
    least = min(with_memory, key=peak, default=None)
    return {'fastest': fastest['number'], 'equal': equal, 'least_memory': None if least is None else least['number']}


def _as_fast(case, other) -> bool:
    """Whether two cases cannot be told apart by their times."""
    single = min(entry['times']['total']['count'] for entry in (case, other)) < 2
    part = max(AS_FAST_SINGLE if single else AS_FAST, spread(case) + spread(other))
    low, high = sorted((median(case), median(other)))
    return high - low <= max(part * low, AS_FAST_SECONDS)


def peak(case):
    return (case.get('memory') or {}).get('peak_bytes')


def card_peak(case):
    """Peak bytes on the graphics card (app_state.run_compare.card_peak); None: a case on the processor, or not
    known, as in an older record, whose 'gpu_peak_bytes' was the build alone."""
    return case.get('card_peak_bytes')


def run_memory(case):
    """Memory a run adds to the program with its libraries loaded, None where it is not known."""
    return (case.get('memory') or {}).get('run_bytes')


def _at(record, size) -> str:
    """'at this mesh size (32,000 cells)': what a sentence about one size holds for."""
    size, one = record['sizes'][size], len(record['sizes']) == 1
    place = 'at this mesh size' if one else {'written': 'at the mesh as written', 'scan': f"with {size['label']}"}.get(
        size['kind'], f"at {size['label']}")
    return place + _count_text(size)


def _name(record, case, plain) -> str:
    """A method in a sentence: its label, or (plain) the quoted words of the settings form."""
    if not plain:
        return case['row']
    place = {'cpu': ' on the processor', 'gpu': ' on the graphics card'}[case['backend']]
    return f"'{case['text']}'" + (place if len(record['settings']['backends']) > 1 else '') + (
        ' (in use)' if case['baseline'] else '')


def _times_text(ratio) -> str:
    return f'{ratio:.0f} times' if ratio >= 9.5 else f'{ratio:.2g} times'


def _best_sentence(record, entry, plain) -> str:
    cases = record['cases']
    fastest = cases[entry['fastest']]
    reference = next(case for case in cases if case['size'] == entry['size'] and case['baseline'])
    at, name = _at(record, entry['size']), _name(record, fastest, plain)
    n_same = sum(1 for case in cases if case['size'] == entry['size'] and is_same(case))
    if n_same == 1 and fastest is reference:
        return f'Only the model as written ({format_seconds(median(reference))}) gave results to rely on {at}.'
    if fastest is reference:
        text = f'The solver in use is the fastest {at}: {format_seconds(median(reference))}.'
        return text + _equal_text(record, entry, plain)
    if reference['number'] in entry['equal']:
        return (f'{name} ({format_seconds(median(fastest))}) is not clearly faster than the solver in use '
                f'({format_seconds(median(reference))}) {at}.')
    if median(reference) is None:
        return f'{name} is the fastest {at}: {format_seconds(median(fastest))}. The model as written has no time.'
    return (f'{name} is the fastest {at}: {format_seconds(median(fastest))}, '
            f"{_times_text(median(reference) / median(fastest))} as fast as the solver in use "
            f"({format_seconds(median(reference))}), with the same results."
            + _equal_text(record, entry, plain))


def _equal_text(record, entry, plain) -> str:
    names = [_name(record, record['cases'][number], plain) for number in entry['equal']]
    return f" As fast: {', '.join(names)}." if names else ''


def _one_size_sentence(record, done) -> list:
    """The order of the methods was seen on one mesh only."""
    if len(done) > 1 or sum(1 for case in record['cases'] if case['size'] == done[0]['size'] and is_same(case)) < 2:
        return []
    example = ', e.g. multigrid gains with size' if any('multigrid' in case['row'] for case in record['cases']) else ''
    return [f"The order can change on finer meshes{example}: 'Mesh sizes' 1, 2, 4 shows it (--refine 1 2 4)."]


def _version_sentence(record, case, plain) -> str:
    if case['reference'] is None:
        return ''
    other = record['cases'][case['reference']]
    own, old = median(case), median(other)
    head = f"{_name(record, case, plain)} {_at(record, case['size'])}: "
    if own is None or old is None or case['status'] != 'ok' or other['status'] != 'ok':
        return f"{head}no comparison (here {STATUS_TEXTS[case['status']]}, there {STATUS_TEXTS[other['status']]})."
    change = own / old - 1.0
    text = 'as fast as' if _as_fast(case, other) else (f'{abs(change):.0%} ' + ('slower' if change > 0 else 'faster')
                                                        + ' than')
    results = 'the same results' if is_same(case) else 'other results' if case['difference'] and (
        case['difference']['same'] is False) else 'results that could not be compared'
    return f'{head}this version is {text} the other one ({format_seconds(own)}, {format_seconds(old)}), with {results}.'


def _memory_sentence(record, entry, plain) -> list:
    if entry['least_memory'] is None or entry['least_memory'] == entry['fastest']:
        return []
    least, fastest = (record['cases'][entry[name]] for name in ('least_memory', 'fastest'))
    if peak(fastest) is None or peak(least) > 0.9 * peak(fastest):
        return []
    return [f"{_name(record, least, plain)} needs the least main memory {_at(record, entry['size'])}: "
            f'{format_bytes(peak(least))} instead of {format_bytes(peak(fastest))}.']


def _doubtful_sentences(record, plain) -> list:
    rows = {}
    for case in record['cases']:
        text, level = verdict(case, record)
        if level == 'warning':
            rows.setdefault(text, []).append(_name(record, case, plain) + ('' if len(record['sizes']) == 1 else
                                                            f" ({record['sizes'][case['size']]['label']})"))
    return [f"{text[0].upper()}{text[1:]}: {', '.join(names)}." for text, names in rows.items()]


def _share_sentence(record, entry) -> list:
    reference = next(case for case in record['cases'] if case['size'] == entry['size'] and case['baseline']
                     and case['code'] == 'this')
    box, total = median(reference, 'box'), median(reference)
    if box is None or not total or box / total >= _LEAST_BOX_SHARE:
        return []
    return [f"The step took {box / total:.0%} of the run as written {_at(record, entry['size'])}: another solver for "
            'it cannot make this model much faster.']


# ---- growth ----
def growth(record) -> list:
    """[{'row', 'points', 'unit' ('cells' / 'elements'), 'time', 'box', 'memory': exponent or None}] of every choice
    with at least MIN_GROWTH_SIZES sizes: value ~ (cells) ** exponent, a straight line through the logarithms."""
    entries = []
    if len(record['sizes']) < MIN_GROWTH_SIZES:
        return entries
    unit = 'elements' if any(size['elements'] for size in record['sizes']) else 'cells'
    for row, code in dict.fromkeys((case['row'], case['code']) for case in record['cases']):
        cases = [case for case in record['cases'] if (case['row'], case['code']) == (row, code)
                 and case['status'] == 'ok' and case[unit]]
        counts = [case[unit] for case in cases]
        if len(set(counts)) < MIN_GROWTH_SIZES:
            continue
        entries.append({'row': row, 'code': code, 'unit': unit, 'points': len(set(counts)),
                        **{name: _exponent(counts, [value(case) for case in cases])
                           for name, value in (('time', median), ('box', lambda case: median(case, 'box')))},
                        'memory': _exponent(counts, [value if (value := run_memory(case)) and value >= LEAST_MEMORY
                                                     else None for case in cases])})
    return entries


def _exponent(counts, values):
    pairs = [(count, value) for count, value in zip(counts, values) if value]
    if len({count for count, _ in pairs}) < MIN_GROWTH_SIZES:
        return None
    x, y = np.log(np.asarray(pairs, dtype=np.float64)).T
    return float(np.polyfit(x, y, 1)[0])


def _growth_sentence(entry, name=None) -> str:
    parts = [f"the run time grows with {entry['unit']} to the power {entry['time']:.2f}"]
    if entry['box'] is not None:
        parts.append(f"that of the step to the power {entry['box']:.2f}")
    if entry['memory'] is not None:
        parts.append(f"the memory it adds to the power {entry['memory']:.2f}")
    version = ' in the other checkout' if entry['code'] == 'checkout' else ''
    return f"{name or entry['row']}{version}: {', '.join(parts)} ({entry['points']} sizes)."


# ---- table ----
TABLE_COLUMNS = ('Method', 'State', 'Whole run', 'This step', 'Against the reference', 'Peak memory', 'Difference',
                 'True residual', 'Results')


def table(record) -> list:
    """[{'number', 'size', 'texts' (one per TABLE_COLUMNS), 'level', 'reason', 'best', 'choice', 'text' (the method in
    the words of the settings form)}] of the cases, every text ready to show."""
    best = {entry['fastest'] for entry in (record.get('conclusion') or {}).get('sizes', ())}
    rows = []
    for case in record['cases']:
        reference = None if case['reference'] is None else record['cases'][case['reference']]
        text, level = verdict(case, record)
        difference = (case['difference'] or {}).get('largest')
        own, other = median(case), None if reference is None else median(reference)
        detail = case['difference'] or {}
        skipped = case['status'] == 'skipped'
        state = f"skipped: {case['reason']}" if skipped else STATUS_TEXTS[case['status']]
        notes = ['' if skipped else case['reason'], case.get('remark'), DISTURBED if case.get('disturbed') else '',
                 *detail.get('notes', ())]
        if detail.get('same') is False:
            notes += [part['text'] for part in (detail[name] for name in ('derived', 'eigenvalues', 'fields'))
                      if part and part['largest'] == difference and part['text']]
        rows.append({
            'number': case['number'], 'size': case['size'], 'choice': case['choice'], 'best': case['number'] in best,
            'level': 'warning' if case['status'] in _BROKEN else level,
            'reason': '; '.join(note for note in notes if note), 'text': case['text'],
            'texts': [_row_text(case), state, _time_text(case, 'total'),
                      _time_text(case, 'box') or ('not timed' if own is not None else ''),
                      _ratio_text(own, other), _memory_text(case),
                      '' if difference is None else f'{difference:.1e}', _residual_text(case), text]})
    return rows


def _residual_text(case) -> str:
    """The largest ||b - A x|| / ||b|| of the solves of the step in the first run."""
    if median(case) is None:
        return ''
    return f"{case['residual']['largest']:.1e}" if case.get('residual') else 'not known'


def _ratio_text(own, other) -> str:
    if own is None or not other:
        return ''
    return f'{other / own:.3g}x as fast' if own <= other else f'{own / other:.3g}x as long'


def _row_text(case) -> str:
    text = case['row'] + ('' if case.get('ran_as') in (None, '') else f" ({case['ran_as']})")
    if case['code'] == 'checkout':
        text += ' [other checkout]'
    return text


def _time_text(case, name) -> str:
    entry = (case.get('times') or {}).get(name)
    if entry is None:
        return ''
    half = spread(case, name)
    return format_seconds(entry['median']) + (f' ±{half:.0%}' if entry['count'] > 1 else '') + (
        '' if case['times']['warm'] else ' (first run)')


def _memory_text(case) -> str:
    if peak(case) is None and not case['runs']:
        return ''
    text = 'not known' if peak(case) is None else format_bytes(peak(case))
    if case['backend'] != 'gpu':
        return text
    return text + ', graphics card ' + ('not known' if card_peak(case) is None else format_bytes(card_peak(case)))


def plan_lines(record, planned, seconds) -> list:
    """The lines a user sees before anything runs."""
    step, n_runs = record['step'], 1 + record['settings']['repeats']
    time_text = ('no time estimate: measure this machine once with python -m open_sol profile' if seconds is None else
                 f'about {format_seconds(seconds)} of computing in all (estimate), and the start of a program for each')
    lines = [f"{step['key']}: {step['title']}; in use: {step['in_use']}"
             + (' (Automatic)' if step['automatic'] else ''),
             f"{_cases_text(record, planned)}, each of {n_runs} run{'s' if n_runs != 1 else ''}, one after the other; "
             f'{time_text}']
    if _may_skip(record):
        lines.append('a method that fails, does not converge or is much slower on one mesh is not run on finer ones')
    for case in record['cases']:
        if case['status'] == 'refused':
            lines.append(f"  cannot run: {case['row']}: {one_line(case['reason'])}")
    return lines


def _may_skip(record) -> bool:
    return (len(record['sizes']) > 1 and not record['settings'].get('all_sizes')
            and all(size['kind'] != 'scan' for size in record['sizes']))


def _cases_text(record, planned) -> str:
    """'up to 18 cases = 6 methods (the one in use and 5 others) x 3 mesh sizes'."""
    head = f"{'up to ' if _may_skip(record) else ''}{len(planned)} case{'s' if len(planned) != 1 else ''}"
    rows = {case['row']: case for case in record['cases']}.values()
    by_backend = {name: sum(1 for case in rows if case['backend'] == name) for name in ('cpu', 'gpu')}
    places = [f'{count} on the {place}' for count, place in
              zip(by_backend.values(), ('processor', 'graphics card')) if count]
    methods = f"{len(rows)} method{'s' if len(rows) != 1 else ''}"
    if len(rows) > 1:
        methods += (f" (the one in use and {len(rows) - 1} other{'s' if len(rows) > 2 else ''}"
                    + (f"; {', '.join(places)}" if len(places) > 1 else '') + ')')
    n_sizes, parts = len(record['sizes']), [methods]
    if n_sizes > 1:
        name = record['sizes'][0]['name']
        parts.append(f'{n_sizes} values of {name}' if name else f'{n_sizes} mesh sizes')
    if record['settings']['checkout']:
        parts.append('2 versions')
    n_refused = sum(1 for case in record['cases'] if case['status'] == 'refused')
    head += ' = ' if len(parts) > 1 else ': '
    return f"{head}{' x '.join(parts)}" + (f', less {n_refused} that cannot run' if n_refused else '')


def choice_lines(record) -> list:
    """The choices of the box, marked: * in use, + can run, - cannot (why)."""
    lines = []
    for choice in record['choices']:
        mark = '*' if choice['in_use'] else '-' if choice['reason'] else '+'
        lines.append(f"  {mark} {choice['row']:<34} {choice['text']}"
                     + (f"\n      {one_line(choice['reason'].splitlines()[0])}" if choice['reason'] else ''))
    return lines


def one_line(text, limit=220) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + '...'


def case_name(record, case) -> str:
    """'pcg:double/jacobi, mesh x2'."""
    return _row_text(case) + (f", {record['sizes'][case['size']]['label']}" if len(record['sizes']) > 1 else '')


def size_title(size) -> str:
    """'mesh x2 (12,000 cells)'."""
    return size['label'] + _count_text(size)


def _count_text(size) -> str:
    count = size['elements'] or size['cells']
    return f" ({count:,} {'elements' if size['elements'] else 'cells'})" if count else ''


def case_line(record, case) -> str:
    """'2/6 pcg:double/jacobi, mesh x2: done, 1.2 s' while a comparison runs."""
    text = f"{case['number'] + 1}/{len(record['cases'])} {case_name(record, case)}"
    details = [part for part in (_time_text(case, 'total'), one_line(case['reason'])) if part]
    return f"{text}: {', '.join([STATUS_TEXTS[case['status']], *details])}"


def lines(record) -> list:
    """The report for a terminal: a table per size, then what follows from it."""
    rows, result = table(record), []
    for index, size in enumerate(record['sizes']):
        if len(record['sizes']) > 1 or size['elements'] or size['cells']:
            result.append(size_title(size))
        own = [row for row in rows if row['size'] == index]
        texts = [TABLE_COLUMNS, *(row['texts'] for row in own)]
        widths = [max(len(text[column]) for text in texts) for column in range(len(TABLE_COLUMNS))]
        for row, text in zip([None, *own], texts):
            mark = '>' if row is not None and row['best'] else ' '
            result.append(f'{mark} ' + '  '.join(cell.ljust(width) for cell, width in zip(text, widths)).rstrip())
            if row is not None and row['reason']:
                result.append(f"      {one_line(row['reason'])}")
        if size['from_finest'] and size['from_finest']['largest'] is not None:
            result.append(f"  model as written against its finest mesh: {size['from_finest']['largest']:.1e} "
                          f"({size['from_finest']['where']}); fields not compared, the meshes differ")
    stored = record['stored']
    if stored:
        result += stored_lines(record)
    return result + (record['conclusion'] or {}).get('text', [])


def stored_lines(record) -> list:
    stored = record['stored']
    box = (stored['steps'].get(record['step']['key']) or {}).get('seconds')
    text = f"stored run {stored['folder']}: {format_seconds(stored['run']['total'] or math.nan)}"
    result = [text + (f', this step {format_seconds(box)}' if box is not None else ', this step not timed')]
    differences = stored['model_differences']
    result += [f'  other there: {one_line(note)}' for note in differences[:10]]
    if len(differences) > 10:
        result.append(f'  and {len(differences) - 10} more ({JSON_FILE})')
    for case in stored.get('cases', ()):
        result.append(f"  there, {case['name']}: {format_seconds(case['total'])}"
                      + (f", {case['step']} {format_seconds(case['box'])}" if case['box'] is not None else ''))
    return result


# ---- files ----
def write_report(out_dir, record) -> None:
    out_dir = Path(out_dir)
    write_json(out_dir / JSON_FILE, record)
    (out_dir / CSV_FILE).write_text(csv_text(record), encoding='utf-8', newline='')
    if any(median(case) is not None for case in record['cases']):
        write_page(out_dir / PAGE_FILE, record)


def csv_text(record) -> str:
    """One line per case, box and phase (seconds of its last run); the line with an empty box is the whole case."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(['case', 'method', 'backend', 'code', 'size', 'cells', 'elements', 'status', 'step', 'phase',
                     'calls',
                     'seconds', 'cold_seconds', 'peak_memory_bytes', 'card_peak_bytes', 'difference', 'residual_last',
                     'residual_largest', 'reason'])
    for case in record['cases']:
        head = [case['number'], case['row'], case['backend'], case['code'], record['sizes'][case['size']]['label'],
                case['cells'], case['elements'], case['status']]
        difference, residual = (case['difference'] or {}).get('largest'), case.get('residual') or {}
        writer.writerow([*head, '', 'whole run', len(case['runs']), median(case),
                         (case['times'] or {}).get('cold_total'),
                         peak(case), card_peak(case), difference, residual.get('last'),
                         residual.get('largest'), one_line(case['reason'], 1000)])
        for step, phase, calls, seconds, _ in _phase_rows(case['steps']):
            writer.writerow([*head, step, phase, calls, seconds, '', '', '', '', '', '', ''])
    return text.getvalue()


def _phase_rows(steps):
    for step, entry in steps.items():
        for phase, times in entry['phases'].items():
            yield step, phase, times['calls'], times['seconds'], times['clock']


def write_page(path, record) -> str:
    """The comparison as one web page: the table, the boxes of every case, and time and memory against the size."""
    from ..viz.curve_viewer import CurvePlot, write_curve_viewer
    text = list((record['conclusion'] or {}).get('text', ()))
    if record['state'] in ('planned', 'running'):
        text = ['The comparison is not finished.']
    elif record['state'] != 'finished':
        text = [record['message'], *text] if record['message'] else text
    notes = ['Difference: the largest relative difference of the derived values, eigenvalues and final fields from '
             f'the reference; above {SAME_LIMIT:g} the results count as different.',
             'True residual: ||b - A x|| / ||b|| of the linear systems of the step, the largest of the first run, by '
             'one more product with the matrix (its time is taken off, the memory for it is in the peak). Not known: '
             'the solver has no matrix at hand, the right-hand side is zero, or the step solves for eigenvalues.',
             'Times: the median of the runs after the first one, which also loads the libraries. Whole run: from the '
             'model to its results, without starting the program.',
             'Peak memory: of the whole program, its libraries included. Its growth with the size is that of what a '
             'run adds to the loaded program.',
             'Graphics card: the most memory of a run there, build and study, arrays and direct-solver factors. Not '
             'known: the run failed, or it built the model several times (a sweep without reuse_build).',
             *(record['stored'] and stored_lines(record) or ())]
    plots = [CurvePlot('Methods', _page_table(record), notes=[*text, *notes])]
    boxes = _box_table(record)
    if boxes['rows']:
        plots.append(CurvePlot('Time by step', boxes, notes=['Seconds of the last run of every case.']))
    for name, unit, value in (('Whole run against the size', 's', median),
                              ('This step against the size', 's', lambda case: median(case, 'box')),
                              ('Memory of a run against the size', 'B', run_memory)):
        curves = _size_curves(record, unit, value)
        if curves is not None:
            plots.append(CurvePlot(name, curves, notes=[_growth_sentence(entry) for entry in growth(record)
                                                        if entry['time'] is not None]))
    model, step = record['model'], record['step']
    machine = record['machine']
    subtitle = ', '.join(str(part) for part in (step['title'], record['created'].replace('T', ' '), machine['cpu'],
                                                machine.get('gpu')) if part)
    return write_curve_viewer(path, plots, f"Methods compared: {model['title'] or model['name']}", subtitle)


def _page_table(record) -> dict:
    columns = ['method', 'size', 'state', 'whole_run', 'first_run', 'build', 'study', 'this_step', 'speed_up',
               'peak_memory', 'graphics_card', 'difference', 'true_residual', 'results', 'remark', 'description']
    units = ['', '', '', 's', 's', 's', 's', 's', '1', 'MiB', 'MiB', '1', '1', '', '', '']
    rows = []
    for case, shown in zip(record['cases'], table(record)):
        other = None if case['reference'] is None else median(record['cases'][case['reference']])
        own, difference = median(case), (case['difference'] or {}).get('largest')
        rows.append([shown['texts'][0], record['sizes'][case['size']]['label'], shown['texts'][1], _number(own),
                     _number((case['times'] or {}).get('cold_total')), _number(median(case, 'build')),
                     _number(median(case, 'study')), _number(median(case, 'box')),
                     _number(other / own if own and other else None),
                     *(_number(None if value is None else value / 2 ** 20) for value in (peak(case), card_peak(case))),
                     _number(difference),
                     _number((case.get('residual') or {}).get('largest')), shown['texts'][-1],
                     one_line(shown['reason']), case['text']])
    return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows}


def _number(value):
    return math.nan if value is None else float(value)


def _box_table(record) -> dict:
    """Seconds of every box (rows) in every case (columns)."""
    cases = [case for case in record['cases'] if case['steps']]
    keys = list(dict.fromkeys(key for case in cases for key in case['steps']))
    shown = table(record)
    names = [shown[case['number']]['texts'][0] + ('' if len(record['sizes']) == 1 else
                                                  f", {record['sizes'][case['size']]['label']}") for case in cases]
    return {'kind': 'table', 'columns': ['step', *names], 'units': ['', *['s'] * len(cases)],
            'rows': [[key, *(_number((case['steps'].get(key) or {}).get('seconds')) for case in cases)]
                     for key in keys]}


def _size_curves(record, unit, value):
    """An 'xy' result of value(case) against the cells / elements, one curve per method with two sizes or more."""
    count_name = 'elements' if any(size['elements'] for size in record['sizes']) else 'cells'
    series, abscissas = {}, {}
    for number, row in enumerate(table(record)):
        case = record['cases'][number]
        if case['status'] == 'ok' and case[count_name] and value(case):
            abscissas.setdefault(row['texts'][0], []).append(float(case[count_name]))
            series.setdefault(row['texts'][0], []).append(float(value(case)))
    names = [name for name in series if len(set(abscissas[name])) > 1]
    if not names:
        return None
    x = np.unique(np.concatenate([abscissas[name] for name in names]))
    values = {name: np.full(x.size, np.nan) for name in names}
    for name in names:
        values[name][np.searchsorted(x, abscissas[name])] = series[name]
    return {'kind': 'xy', 'x': x, 'x_label': count_name, 'x_unit': '1', 'series': values,
            'series_units': {name: unit for name in names}, 'log_x': True, 'log_y': True}


# ---- the times of one run ----
def run_times_json(summary) -> str:
    return json.dumps(_run_times(summary), indent=2, allow_nan=False) + '\n'


def run_times_csv(summary) -> str:
    """One line per box and phase of a run: box, phase, calls, seconds, seconds of the build, clock, processor and wait
    seconds (above timing 'basic'); last the time no box covers."""
    record = _run_times(summary)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(['step', 'phase', 'calls', 'seconds', 'build_seconds', 'clock', 'cpu_seconds', 'wait_seconds'])
    for step, entry in record['steps'].items():
        for phase, times in entry['phases'].items():
            writer.writerow([step, phase, times['calls'], times['seconds'], times['build_seconds'], times['clock'],
                             times.get('cpu_seconds'), times.get('wait_seconds')])
    writer.writerow(['not covered', '', '', record['not_covered_seconds'], '', '', '', ''])
    return text.getvalue()


def _run_times(summary) -> dict:
    record = summary.get('run_times')
    if not record:
        raise ValueError('this run has no times by box: it was stored by an older version, or it never started')
    return record


def largest_steps(summary, count=5) -> list:
    """['solver:heat:linear 1.2 s (43%)', ...] of the boxes that took most of a run."""
    record = summary.get('run_times') or {}
    wall = record.get('wall_seconds')
    if not wall:
        return []
    steps = sorted(record['steps'].items(), key=lambda item: -item[1]['seconds'])[:count]
    texts = [f"{key} {format_seconds(step['seconds'])} ({step['seconds'] / wall:.0%})" for key, step in steps]
    rest = record['not_covered_seconds']
    return texts + ([f'in no step {format_seconds(rest)} ({rest / wall:.0%})'] if rest > 0.01 * wall else [])
