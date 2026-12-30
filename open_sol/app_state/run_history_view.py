"""Rules and texts of the Performance view (the browser's page of the run history: web.performance_api): which runs are
listed, how they are ordered, what is told about a change, and the sums of a module.

Input is the result of times_report.history.query (plain JSON data); this module imports nothing of times_report. An
item is one row of a list: a model with one of its solvers. Runs that cannot be compared, that did not complete and
first runs are sections of their own: they enter no sum and no order by change. Every text is made here, the drawings
are run_history_charts'. Qt-free."""
import csv
import html
import io
import math
from dataclasses import dataclass

from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds

SLOWER, FASTER, SAME = 'slower', 'faster', 'same'
NOT_COMPARABLE, NOT_COMPLETED, NO_EARLIER = 'not comparable', 'not completed', 'no earlier run'
COMPARED = (SLOWER, SAME, FASTER)
# verdict of the history: (sign, word); the sign tells them apart without a colour
VERDICTS = {SLOWER: ('▲', 'slower'), FASTER: ('▼', 'faster'), SAME: ('=', 'within the noise'),
            NOT_COMPARABLE: ('≠', 'not comparable'), NOT_COMPLETED: ('✕', 'did not complete'),
            NO_EARLIER: ('•', 'first run')}
SECTIONS = (((NOT_COMPLETED,), 'The last run did not complete'), (COMPARED, None),
            ((NOT_COMPARABLE,), 'Not comparable with the earlier run: in no sum and no order'),
            ((NO_EARLIER,), 'First run: nothing to compare with yet'))
ALL, MODULE, MODEL = 'all', 'module', 'model'
PREVIOUS, FIRST = 'previous', 'first'
AGAINST_WORDS = {PREVIOUS: 'the previous run', FIRST: 'the first run'}
QUANTITIES = {'seconds': 'Run time', 'device_bytes': 'Graphics card memory', 'memory_bytes': 'Main memory',
              'iterations': 'Iterations'}
OTHER_BAND = 1.05        # memory and iterations have no measured noise: from this ratio on they count as changed
ROWS_PER_PAGE = 40
LISTED = 8               # models of a list of the page of all modules
SMALL_SHARE = 0.01       # boxes below this share of the run, and not changed, are summed in one line
NO_MODULE = 'other'      # models whose physics types this version does not know
GROUPS = {'': 'All models', 'example': 'Examples', 'selftest': 'Self-tests', 'file': 'Own models'}
# kind of the solver that did most of the work, by solver type; it chooses the colour
SOLVER_KINDS = {'sparse_direct': 'direct', 'line_block': 'direct', 'banded': 'direct', 'pcg': 'iterative',
                'nedelec_krylov': 'iterative', 'arpack_shift_invert': 'eigen', 'block_eigen': 'eigen'}
KIND_TEXTS = {'direct': 'Direct solver', 'iterative': 'Iterative solver', 'eigen': 'Eigenvalue solver',
              'other': 'Time stepping or no solver'}
CONTROLS = {
    'against': ('Compare with', {PREVIOUS: 'Previous run', FIRST: 'First run'}),
    'show': ('Show', {'': 'All', SLOWER: '▲ Slower', FASTER: '▼ Faster', SAME: '= Within the noise',
                      NOT_COMPLETED: '✕ Did not complete', NOT_COMPARABLE: '≠ Not comparable', NO_EARLIER: '• First run'}),
    'order': ('Order', {SLOWER: 'Slower first', FASTER: 'Faster first', 'time': 'Longest first', 'name': 'By name'}),
    'group': ('Models', GROUPS),
    'solvers': ('Solvers', {'every': 'Every solver that ran', 'written': 'As the model has them'}),
    'quantity': ('Quantity', QUANTITIES),
    'axis': ('Axis', {'change': 'Change', 'value': 'Value'}),
}
SCOPE_CONTROLS = {MODEL: ('against',), 'list': tuple(CONTROLS), ALL: ('against', 'order', 'group')}
TITLE = 'Performance'
FILTER_TIP = 'Words in the name, title, physics or solver; -word leaves out'
READING = ('A ratio is the time now divided by the time before: ×2 took twice as long, ×0.5 half as long. The grey band is '
           'the noise: what two runs of the same program differ by, at least {floor}. Runs that '
           'cannot be compared (another machine or mesh, for example) stand apart with the reason and are in no sum.')
MODULE_NOTE = 'A model with the physics of two modules counts in both. Sums hold only runs that can be compared.'
EMPTY_TITLE = 'No runs are recorded yet'
EMPTY_LINES = (
    'Every run of a model that has a file is recorded on this computer, and this page then shows its first, previous and '
    'current run. To fill it:',
    ('Compute', 'press Compute (F8) with a saved model or an example open'),
    ('python -m open_sol run MODEL.json', 'run a model from the command line'),
    ('python -m open_sol run --module heat', 'run every example of a module once (all: of every module)'),
    ('python -m open_sol selftest', 'run all self-tests and all examples: this fills every module'))
OFF_TITLE = 'The run history is switched off'
OFF_LINES = ('The variable OPEN_SOL_RUN_HISTORY is set to off. Remove it, or let it name a file, and start open_sol again.',)
RENEW_NOTE = 'New times of every example of this module: python -m open_sol run --module {name}'
NO_MATCH = 'No model fits these choices.'
MODEL_NOT_RUN = 'The open model has no recorded run yet. Compute it (saved, or opened as an example) and it shows here.'

e = html.escape


# ---- what the page asks for ----
@dataclass(frozen=True)
class Choice:
    """The choices of the page; `parsed` checks them."""
    scope: str = ALL
    name: str = ''             # module name or model key
    against: str = PREVIOUS
    show: str = ''             # one verdict
    order: str = SLOWER
    group: str = ''
    solvers: str = 'every'
    quantity: str = 'seconds'
    axis: str = 'change'
    text: str = ''
    page: int = 0
    listed: bool = False       # scope all: the models instead of the modules
    solver: str = ''           # scope model: 'choice|backend' of the solver whose boxes are shown
    problem: str = ''          # scope model: an earlier form of the model

    @property
    def is_list(self) -> bool:
        return self.scope == MODULE or self.scope == ALL and (self.listed or bool(self.show or self.text.strip()))


def parsed(values) -> Choice:
    """Choice from the texts of a query; ValueError for a value the page does not have."""
    known = {}
    for name, value in values.items():
        if name in ('scope', 'name', 'text', 'solver', 'problem'):
            known[name] = value
        elif name in CONTROLS:
            if value not in CONTROLS[name][1]:
                raise ValueError(f'{name} must be one of {", ".join(map(repr, CONTROLS[name][1]))}, got {value!r}')
            known[name] = value
        elif name == 'page':
            known[name] = max(0, int(value))
        elif name == 'listed':
            known[name] = value == '1'
        else:
            raise ValueError(f'unknown choice {name!r}')
    choice = Choice(**known)
    if choice.scope not in (ALL, MODULE, MODEL):
        raise ValueError(f'scope must be all, module or model, got {choice.scope!r}')
    return choice


def controls(choice) -> list:
    """[{name, label, value, options [[value, text]]}] of the filter row."""
    names = SCOPE_CONTROLS['list' if choice.is_list else choice.scope]
    return [{'name': name, 'label': CONTROLS[name][0], 'value': getattr(choice, name),
             'options': [list(option) for option in CONTROLS[name][1].items()]} for name in names]


def crumbs(choice, result) -> list:
    """[{text, scope, name, listed}] from all modules down to what is shown."""
    found = [{'text': 'All modules', 'scope': ALL, 'name': '', 'listed': False}]
    if choice.scope == ALL and choice.is_list:
        found.append({'text': 'All models', 'scope': ALL, 'name': '', 'listed': True})
    if choice.scope == MODULE:
        found.append({'text': choice.name, 'scope': MODULE, 'name': choice.name, 'listed': False})
    if choice.scope == MODEL and result['models']:
        entry = result['models'][0]
        found += [{'text': module, 'scope': MODULE, 'name': module, 'listed': False} for module in entry['modules'][:1]]
        found.append({'text': entry['name'], 'scope': MODEL, 'name': entry['model'], 'listed': False})
    return found


# ---- items ----
@dataclass(frozen=True, eq=False)
class Item:
    """One model with one of its solvers, in one quantity."""
    entry: dict
    series: dict
    verdict: str
    ratio: 'float | None'
    now: 'float | None'
    base: 'float | None'       # of the run it is compared with, also when it cannot be compared
    other: 'float | None'      # of the third run (first or previous), None unless it can be compared too
    against: dict

    @property
    def compared(self) -> bool:
        return self.verdict in COMPARED

    @property
    def key(self) -> str:
        return self.entry['model']


def item_of(entry, series, against, quantity='seconds') -> Item:
    told, other = series[f'against_{against}'], FIRST if against == PREVIOUS else PREVIOUS
    now, base, third = (value_of(series[name], quantity) for name in ('current', against, other))
    verdict, ratio = told['verdict'], told['ratio']
    if quantity != 'seconds':
        ratio = now / base if now is not None and base else None
        if verdict in COMPARED:
            verdict = (NO_EARLIER if ratio is None else SLOWER if ratio > OTHER_BAND else
                       FASTER if ratio < 1.0 / OTHER_BAND else SAME)
    told_other = series[f'against_{other}']['verdict']
    return Item(entry, series, verdict, ratio, now, base, third if told_other in (*COMPARED, NOT_COMPLETED) else None, told)


def value_of(run, quantity):
    value = None if run is None else run[quantity]
    return value if value is None or math.isfinite(value) else None


def items_of(models, choice) -> list:
    """The rows of a list before its verdict filter: the group, solver and word filters applied, without completed runs that
    did not record the quantity."""
    wanted, unwanted = [], []
    for word in choice.text.lower().split():
        if word != '-':
            (unwanted if word.startswith('-') else wanted).append(word.removeprefix('-'))
    found = []
    for entry in models:
        if choice.group and entry['group'] != choice.group:
            continue
        for series in entry['series']:
            if choice.solvers == 'written' and not series['as_written']:
                continue
            if wanted or unwanted:
                told = ' '.join((entry['name'], entry['title'] or '', *entry['types'], *entry['modules'], series['solver'],
                                 series['backend'], *series['current']['ran'].values())).lower()
                if any(word in told for word in unwanted) or not all(word in told for word in wanted):
                    continue
            now = series['current']
            if value_of(now, choice.quantity) is not None or now['status'] != 'completed':
                found.append(item_of(entry, series, choice.against, choice.quantity))
    return found


def sections(items, choice) -> list:
    """[(heading or None, items in order)]: the compared ones apart from the others."""
    found = []
    for verdicts, heading in SECTIONS:
        chosen = [item for item in items if item.verdict in verdicts and choice.show in ('', item.verdict)]
        if chosen:
            found.append((heading, _ordered(chosen, choice.order if verdicts is COMPARED or choice.order in ('time', 'name')
                                            else 'name')))
    if len(found) > 1:
        found = [(heading or 'Compared', chosen) for heading, chosen in found]
    return found


def _ordered(items, order) -> list:
    if order == 'name':
        return sorted(items, key=lambda item: (item.entry['name'], not item.series['as_written']))
    if order == 'time':
        return sorted(items, key=lambda item: -(item.now or 0.0))
    place = {SLOWER: 0, SAME: 1, FASTER: 2} if order == SLOWER else {FASTER: 0, SAME: 1, SLOWER: 2}
    sign = -1.0 if order == SLOWER else 1.0
    return sorted(items, key=lambda item: (place.get(item.verdict, 3), sign * (item.ratio or 1.0)))


def page_of(parts, page) -> tuple:
    """(the sections cut to one page, {page, pages, text} or None)."""
    count = sum(len(items) for _heading, items in parts)
    if count <= ROWS_PER_PAGE:
        return parts, None
    pages = -(-count // ROWS_PER_PAGE)
    page = min(page, pages - 1)
    low, high, at, cut = page * ROWS_PER_PAGE, (page + 1) * ROWS_PER_PAGE, 0, []
    for heading, items in parts:
        chosen = items[max(0, low - at):max(0, high - at)]
        if chosen:
            cut.append((heading, chosen))
        at += len(items)
    return cut, {'page': page, 'pages': pages, 'text': f'{low + 1} to {min(high, count)} of {count}'}


def counts_of(items) -> dict:
    counts = dict.fromkeys(VERDICTS, 0)
    for item in items:
        counts[item.verdict] += 1
    return counts


def sums_of(items) -> tuple:
    """(number, before, now) of what can be compared."""
    pairs = [(item.base, item.now) for item in items if item.compared and None not in (item.base, item.now)]
    return len(pairs), math.fsum(pair[0] for pair in pairs), math.fsum(pair[1] for pair in pairs)


def modules_of(models, choice) -> list:
    """[{name, items, counts, sum}] of every module: each model with the solvers it has now."""
    found = {}
    for entry in models:
        own = entry['series'][0]
        if own['as_written'] and choice.group in ('', entry['group']):
            item = item_of(entry, own, choice.against)
            for name in entry['modules'] or [NO_MODULE]:
                found.setdefault(name, []).append(item)
    rows = [{'name': name, 'items': items, 'counts': counts_of(items), 'sum': sums_of(items)}
            for name, items in found.items()]

    def ratio(row):
        return row['sum'][2] / row['sum'][1] if row['sum'][1] else 1.0
    order = {'name': lambda row: row['name'], 'time': lambda row: -row['sum'][2], SLOWER: lambda row: -ratio(row),
             FASTER: ratio}[choice.order]
    return sorted(rows, key=order)


# ---- words ----
def quantity_text(value, quantity='seconds') -> str:
    if value is None:
        return 'not recorded'
    if quantity == 'seconds':
        return format_seconds(value)
    return format_bytes(value) if quantity.endswith('bytes') else f'{value:,.0f}'


def ratio_text(ratio) -> str:
    if ratio is None:
        return ''
    return f'×{ratio:.2f}' if ratio < 9.95 else f'×{ratio:.0f}'


def verdict_word(verdict, quantity='seconds') -> str:
    if quantity != 'seconds':
        return {SLOWER: 'more', FASTER: 'less', SAME: 'the same'}.get(verdict, VERDICTS[verdict][1])
    return VERDICTS[verdict][1]


def change_text(item, quantity='seconds') -> str:
    """'▲ ×1.90 slower', '= ×1.02', '✕ failed'."""
    sign = VERDICTS[item.verdict][0]
    if item.verdict == NOT_COMPLETED:
        return f"{sign} {item.series['current']['status']}"
    if item.verdict == SAME:
        return f'{sign} {ratio_text(item.ratio)}'
    return ' '.join(filter(None, (sign, ratio_text(item.ratio) if item.compared else '', verdict_word(item.verdict, quantity))))


def short_name(entry, module='') -> str:
    return entry['name'].removesuffix('.json').removeprefix(f'{module}/')


def solver_kind(series) -> str:
    """Kind (KIND_TEXTS) of the solver that took most of the time in the newest run that has one."""
    for run in (series['current'], series[PREVIOUS], series[FIRST]):
        if run is not None and run['ran']:
            return SOLVER_KINDS.get(run['ran'][_main_box(run)].split()[0].rstrip(','), 'other')
    return 'other'


def main_solver_box(series) -> 'str | None':
    return _main_box(series['current']) if series['current']['ran'] else None


def _main_box(run) -> str:
    return max(run['ran'], key=lambda key: (run['steps'].get(key) or {}).get('seconds', 0.0))


def solver_text(series) -> str:
    """What was asked for, and of an Automatic what ran: 'Automatic: pcg multigrid, double, gpu'."""
    ran = next((run['ran'] for run in (series['current'], series[PREVIOUS], series[FIRST]) if run and run['ran']), {})
    if series['solver'] != 'Automatic':
        return f"{series['solver']}, {series['backend']}"
    return 'Automatic: ' + ' + '.join(dict.fromkeys(ran.values())) if ran else f"Automatic, {series['backend']}"


def reasons(item) -> str:
    """Why two runs cannot be compared, in words."""
    return '; '.join(entry['text'] for entry in item.against['differs'] if entry['blocks'])


def item_tip(item, choice) -> str:
    """The lines shown at the pointer: the three runs with their dates, the change, what else differed."""
    lines = [item.entry['title'] or item.entry['name'], solver_text(item.series)]
    for name in (FIRST, PREVIOUS, 'current'):
        lines.append(run_line(item.series, name, choice.quantity))
    lines.append(change_text(item, choice.quantity) + ('' if item.verdict in (NOT_COMPLETED, NO_EARLIER) else
                                                       f' against {AGAINST_WORDS[choice.against]}'))
    if choice.quantity == 'seconds' and item.compared:
        lines.append(noise_text(item.series))
    return '\n'.join([*lines, *(entry['text'] for entry in item.against['differs'])])


def run_line(series, name, quantity='seconds') -> str:
    run = series[name]
    if run is None:
        return f'{name}: none'
    if name != 'current' and run['id'] == series['current']['id']:
        return f'{name}: this run'
    status = '' if run['status'] == 'completed' else f", {run['status']}"
    return f"{name}: {quantity_text(value_of(run, quantity), quantity)}{status} ({run['measured'][:16]})"


def noise_text(series) -> str:
    return f"noise: up to {ratio_text(series['noise_ratio'])} between two equal runs ({series['noise_from']})"


# ---- one model ----
def shown_entry(result, choice) -> dict:
    """The form of the model that is shown: the one asked for, else the model file's own (the first)."""
    return next((entry for entry in result['models'] if entry['problem'] == choice.problem), result['models'][0])


def shown_series(entry, choice) -> dict:
    return next((series for series in entry['series'] if series_key(series) == choice.solver), entry['series'][0])


def series_key(series) -> str:
    return f"{series['choice']}|{series['backend']}"


def boxes_of(series, choice) -> tuple:
    """([{key, title, solver, now, base, other, ratio, verdict, iterations, iterations_base}] by time, (number, seconds) of
    the small ones left out). base and other are None when the runs cannot be compared."""
    told = series[f'against_{choice.against}']
    changed = {entry['step']: entry for entry in told['steps']}
    third = FIRST if choice.against == PREVIOUS else PREVIOUS
    now = series['current']['steps']
    base = series[choice.against]['steps'] if told['verdict'] in COMPARED else {}
    other = series[third]['steps'] if series[f'against_{third}']['verdict'] in COMPARED else {}
    total = sum(step['seconds'] for step in now.values())
    rows, small = [], []
    for key in dict.fromkeys((*now, *base)):
        step, before = now.get(key), base.get(key)
        entry = changed.get(key)
        seconds = step['seconds'] if step else 0.0
        row = {'key': key, 'title': (step or before)['title'], 'solver': key.startswith('solver:'), 'now': seconds,
               'base': before['seconds'] if before else None, 'other': (other.get(key) or {}).get('seconds'),
               'ratio': seconds / before['seconds'] if before and before['seconds'] > 0.0 else None,
               'verdict': entry['verdict'] if entry else SAME if before else None,
               'iterations': (step or {}).get('iterations'), 'iterations_base': (before or {}).get('iterations'),
               'method': (step or before).get('method')}
        (small if entry is None and seconds < SMALL_SHARE * total else rows).append(row)
    if len(small) == 1:
        rows, small = rows + small, []
    return sorted(rows, key=lambda row: -max(row['now'], row['base'] or 0.0)), (len(small), sum(row['now'] for row in small))


def box_change(row) -> str:
    """'▲ ×2.41', '= ×1.01', 'new', '' without a run to compare with."""
    if row['verdict'] is None:
        return ''
    sign = VERDICTS[row['verdict'] if row['verdict'] in VERDICTS else SAME][0]
    return f'{sign} {ratio_text(row["ratio"])}'.strip() if row['ratio'] is not None else f'{sign} new'


def iterations_text(row) -> str:
    if row['iterations'] is None:
        return ''
    now = f"{row['iterations']:,.0f}"
    before = row['iterations_base']
    return now if before is None or before == row['iterations'] else f'{before:,.0f} → {now}'


def explanation(series, choice) -> tuple:
    """(one sentence on the change, [what else differed, ...])."""
    item = item_of({'model': ''}, series, choice.against)
    told, word, now = item.against, AGAINST_WORDS[choice.against], series['current']
    base = series[choice.against]
    if item.verdict == NOT_COMPLETED:
        last = next((series[name] for name in (PREVIOUS, FIRST) if series[name]), None)
        text = f"✕ The last run did not complete ({now['status']}, after {format_seconds(now['seconds'])})."
        return text + (f" The last one that did took {format_seconds(last['seconds'])} ({last['measured'][:16]})." if last
                       else ' No run of it has completed yet.'), []
    if item.verdict == NO_EARLIER:
        return f"• First run with this solver ({now['measured'][:16]}): nothing to compare with yet.", []
    times = f"{format_seconds(now['seconds'])} now, {format_seconds(base['seconds'])} on {base['measured'][:16]}"
    if item.verdict == NOT_COMPARABLE:
        text = f'≠ Not comparable with {word} ({times}): {reasons(item)}.'
        return text, [entry['text'] for entry in told['differs'] if not entry['blocks']]
    if item.verdict == SAME:
        text = f'= As fast as {word}, within the noise: {times}, {ratio_text(item.ratio)}.'
    else:
        sign, name = VERDICTS[item.verdict]
        text = f'{sign} {name.capitalize()} than {word}, beyond the noise: {times}, {ratio_text(item.ratio)}.'
        most = [entry for entry in told['steps'] if entry['verdict'] == item.verdict][:2]
        if most:
            text += ' Most of the change: ' + ', '.join(
                f"{entry['title']} ({signed_seconds(entry['seconds'] - entry['seconds_before'])})" for entry in most) + '.'
    differs = [entry['text'] for entry in told['differs']]
    return text, differs or ['nothing else that the history records: same machine, version, mesh and solvers']


def signed_seconds(seconds) -> str:
    return ('+' if seconds >= 0.0 else '−') + format_seconds(abs(seconds))


# ---- HTML around the drawings (every text of a model escaped) ----
def tiles_html(counts, choice, models) -> str:
    """The numbers of each verdict as buttons that filter the list (from all modules: to a list that counts the same)."""
    solvers = '' if choice.is_list else ' data-solvers="written"'
    runs, word = sum(counts.values()), 'model' if models == 1 else 'models'
    with_runs = '' if runs == models else f', {runs} with each solver'
    cells = [f'<div class="perf-tile"><b>{models}</b><span>{word}{with_runs}</span></div>']
    for verdict, (sign, _word) in VERDICTS.items():
        word = verdict_word(verdict, choice.quantity)
        pressed = ' aria-pressed="true"' if choice.show == verdict else ''
        cells.append(f'<button class="perf-tile" data-show="{verdict}"{solvers}{pressed}{"" if counts[verdict] else " disabled"}>'
                     f'<b>{counts[verdict]}</b><span><i class="v-{verdict.split()[-1]}">{sign}</i> {word}</span></button>')
    return f'<div class="perf-tiles">{"".join(cells)}</div>'


def sum_html(items, choice) -> str:
    number, before, now = sums_of(items)
    if not number or choice.quantity != 'seconds':
        return ''
    return (f'<p class="perf-sum">Together the {number} runs that can be compared took <b>{format_seconds(now)}</b>, '
            f'{format_seconds(before)} in {AGAINST_WORDS[choice.against].replace("run", "runs")} '
            f'({ratio_text(now / before) if before else "no time"}).</p>')


def notes_html(notes) -> str:
    return ''.join(f'<p class="perf-note">{e(note[:1].upper() + note[1:])}</p>' for note in notes)


def empty_html(off) -> str:
    if off:
        return f'<div class="perf-empty"><h3>{OFF_TITLE}</h3><p>{OFF_LINES[0]}</p></div>'
    ways = ''.join(f'<dt><code>{e(way)}</code></dt><dd>{e(text)}</dd>' for way, text in EMPTY_LINES[1:])
    return f'<div class="perf-empty"><h3>{EMPTY_TITLE}</h3><p>{EMPTY_LINES[0]}</p><dl>{ways}</dl></div>'


def lists_html(models, choice) -> str:
    """The models with the largest changes and those that did not complete, over all modules."""
    items = [item_of(entry, entry['series'][0], choice.against) for entry in models
             if entry['series'][0]['as_written'] and choice.group in ('', entry['group'])]
    found = []
    for verdict, title in ((SLOWER, 'Slower: the largest changes'), (FASTER, 'Faster: the largest changes'),
                           (NOT_COMPLETED, 'The last run did not complete')):
        chosen = _ordered([item for item in items if item.verdict == verdict], verdict if verdict in COMPARED else 'name')
        if not chosen:
            continue
        rows = ''.join(
            f'<tr data-scope="model" data-name="{e(item.key)}" tabindex="0" data-tip="{e(item_tip(item, choice))}">'
            f'<td class="name">{e(short_name(item.entry))}</td><td class="num">{change_text(item)}</td>'
            f'<td class="num">{quantity_text(item.base)} → {quantity_text(item.now)}</td></tr>' for item in chosen[:LISTED])
        more = (f'<button data-show="{verdict}" data-solvers="written">All {len(chosen)}…</button>' if len(chosen) > LISTED else '')
        found.append(f'<section><h4>{VERDICTS[verdict][0]} {title}</h4><table class="perf-table">{rows}</table>{more}</section>')
    return f'<div class="perf-lists">{"".join(found)}</div>' if found else ''


def model_html(result, entry, series, choice) -> str:
    """Heading of one model: title, what changed in the file, its earlier forms, first / previous / current side by side
    in every quantity, and the change in words."""
    where = {'example': 'Example', 'selftest': 'Self-test', 'file': 'Own model'}[entry['group']]
    parts = [f'<h3>{e(entry["title"] or entry["name"])}</h3>',
             f'<p class="perf-where">{where} {e(entry["name"])} · {e(machine_text(series["current"]))}</p>']
    own = result['models'][0]
    if own['changed']:
        parts.append(f'<p class="perf-warn">{e(own["changed"][:1].upper() + own["changed"][1:])}: these runs are of the '
                     'model as it was.</p>')
    if len(result['models']) > 1:
        options = ''.join(
            f'<option value="{e(other["problem"])}"{" selected" if other is entry else ""}>{e(form_text(other, place))}</option>'
            for place, other in enumerate(result['models']))
        parts.append(f'<label class="perf-forms">Model <select data-choice="problem">{options}</select> other forms of it '
                     'are never compared</label>')
    parts.append(runs_table(series, choice))
    sentence, differs = explanation(series, choice)
    parts.append(f'<p class="perf-verdict">{e(sentence)}</p>')
    if differs:
        parts.append(f'<p class="perf-differs"><b>What else differed:</b> {e("; ".join(differs))}.</p>')
    parts.append(f'<p class="perf-note">{e(noise_text(series)[:1].upper() + noise_text(series)[1:])}. '
                 f'{series["runs"]} run{"s" if series["runs"] != 1 else ""} of this solver kept.</p>')
    return ''.join(parts)


def form_text(entry, place) -> str:
    last = entry['series'][0]['current']['measured'][:16]
    word = (('as it was' if entry['changed'] else 'as it is now') if place == 0 else 'an earlier form') if entry['as_file'] else 'with other values'
    return f'{word}, last run {last}'


def machine_text(run) -> str:
    """'Made-up GPU, 16 threads, version 0.3.0 4444444d'."""
    machine = run['machine']
    parts = [machine.get('cpu'), machine.get('gpu'), f"{machine['threads']} thread{'s' if machine['threads'] != 1 else ''}" if machine.get('threads') else None]
    version = ' '.join(filter(None, (run['version'], run['commit'], 'with edits' if run['uncommitted'] else None)))
    return ', '.join([*filter(None, parts), f'version {version}'])


def model_rows(series, choice) -> list:
    """[(quantity text, first, previous, current, change)] of one solver, as shown and in the picture."""
    rows = []
    for quantity, title in QUANTITIES.items():
        item = item_of({'model': ''}, series, choice.against, quantity)
        values = [value_of(series[name], quantity) for name in (FIRST, PREVIOUS, 'current')]
        if all(value is None for value in values):
            continue
        texts = ['none' if series[name] is None else quantity_text(value, quantity)
                 for name, value in zip((FIRST, PREVIOUS, 'current'), values)]
        if quantity == 'seconds' and series['current']['status'] != 'completed':
            texts[-1] = f'{VERDICTS[NOT_COMPLETED][0]} after {texts[-1]}'
        rows.append((title, *texts, change_text(item, quantity) if quantity == 'seconds' or item.compared else ''))
    return rows


def runs_table(series, choice) -> str:
    head = ['<th></th>']
    for name in (FIRST, PREVIOUS, 'current'):
        run = series[name]
        when = 'none' if run is None else 'the current one' if name != 'current' and run['id'] == series['current']['id'] \
            else run['measured'][:16]
        blocked = name != 'current' and series[f'against_{name}']['verdict'] == NOT_COMPARABLE
        head.append(f'<th>{name.capitalize()}<small>{when}{"<br>not comparable" if blocked else ""}</small></th>')
    word = 'Against previous' if choice.against == PREVIOUS else 'Against first'
    body = ''.join(f'<tr><th>{title}</th>' + ''.join(f'<td>{e(text)}</td>' for text in texts) + '</tr>'
                   for title, *texts in model_rows(series, choice))
    return (f'<div class="perf-scroll"><table class="perf-table perf-runs"><thead><tr>{"".join(head)}<th>{word}</th></tr>'
            f'</thead><tbody>{body}</tbody></table></div>')


# ---- tables and files ----
def list_table(parts, choice) -> str:
    quantity = choice.quantity
    rows = []
    for heading, items in parts:
        if heading:
            rows.append(f'<tr><th colspan="7" class="perf-heading">{heading}</th></tr>')
        for item in items:
            cells = [quantity_text(value_of(item.series[name], quantity), quantity) if item.series[name] else 'none'
                     for name in (FIRST, PREVIOUS, 'current')]
            differs = '; '.join(entry['text'] for entry in item.against['differs'])
            rows.append(f'<tr data-scope="model" data-name="{e(item.key)}" data-solver="{e(series_key(item.series))}" '
                        f'tabindex="0"><td class="name">{e(short_name(item.entry))}</td><td>{e(solver_text(item.series))}</td>'
                        + ''.join(f'<td class="num">{cell}</td>' for cell in cells)
                        + f'<td class="num">{change_text(item, quantity)}</td><td class="wide">{e(differs)}</td></tr>')
    return _table(('Model', 'Solver', 'First', 'Previous', 'Current', 'Change', 'What else differed'), rows)


def modules_table(rows) -> str:
    body = []
    for row in rows:
        number, before, now = row['sum']
        body.append(f'<tr data-scope="module" data-name="{e(row["name"])}" tabindex="0"><td class="name">{e(row["name"])}</td>'
                    f'<td class="num">{len(row["items"])}</td><td class="num">{number}</td>'
                    f'<td class="num">{format_seconds(before)}</td><td class="num">{format_seconds(now)}</td>'
                    f'<td class="num">{ratio_text(now / before) if before else ""}</td>'
                    + ''.join(f'<td class="num">{row["counts"][verdict]}</td>' for verdict in VERDICTS) + '</tr>')
    heads = [f'{sign} {word}' for sign, word in VERDICTS.values()]
    return _table(('Module', 'Models', 'Compared', 'Before', 'Now', 'Ratio', *heads), body)


def boxes_table(series, choice) -> str:
    rows, (small, seconds) = boxes_of(series, choice)
    third = FIRST if choice.against == PREVIOUS else PREVIOUS
    body = []
    for row in rows:
        body.append(f'<tr data-box="{e(row["key"])}" tabindex="0"><td class="name">{e(row["title"])}</td>'
                    f'<td>{e(row["method"] or "")}</td>'
                    + ''.join(f'<td class="num">{"" if value is None else format_seconds(value)}</td>'
                              for value in (row['other'], row['base'], row['now']))
                    + f'<td class="num">{box_change(row)}</td><td class="num">{iterations_text(row)}</td></tr>')
    if small:
        body.append(f'<tr><td class="name">{small} small boxes together</td><td colspan="3"></td>'
                    f'<td class="num">{format_seconds(seconds)}</td><td colspan="2"></td></tr>')
    return _table(('Box of the solve flow', 'Method', third.capitalize(), choice.against.capitalize(), 'Current', 'Change',
                   'Iterations'), body)


def _table(heads, rows) -> str:
    return (f'<div class="perf-scroll"><table class="perf-table"><thead><tr>{"".join(f"<th>{e(head)}</th>" for head in heads)}'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def csv_text(result, choice) -> str:
    """The numbers of the view: one row per box of a model, else one per model and solver (all pages). `result` without
    the folders of the user (history.shared)."""
    out = io.StringIO()
    write = csv.writer(out, lineterminator='\n').writerow
    if choice.scope == MODEL:
        write(['model', 'form', 'solver', 'backend', 'box', 'title', 'method', 'first_seconds', 'previous_seconds',
               'current_seconds', 'first_iterations', 'previous_iterations', 'current_iterations'])
        for place, entry in enumerate(result['models']):
            for series in entry['series']:
                runs = [series[name] for name in (FIRST, PREVIOUS, 'current')]
                every = [(run or {}).get('steps') or {} for run in runs]
                for key in dict.fromkeys(key for steps in every for key in steps):
                    cells = [steps.get(key) or {} for steps in every]
                    known = next(cell for cell in cells if cell)
                    write([entry['name'], form_text(entry, place), series['solver'], series['backend'], key, known['title'],
                           known.get('method', ''), *(cell.get('seconds', '') for cell in cells),
                           *(cell.get('iterations', '') for cell in cells)])
                write([entry['name'], form_text(entry, place), series['solver'], series['backend'], '', 'whole run', '',
                       *('' if run is None else run['seconds'] for run in runs),
                       *('' if run is None or run['iterations'] is None else run['iterations'] for run in runs)])
        return out.getvalue()
    names = ('first', 'previous', 'current')
    write(['model', 'group', 'modules', 'title', 'solver', 'backend', 'as_written', 'verdict_against_' + choice.against,
           'ratio', 'noise_ratio', 'runs', 'status', 'cells', 'version', 'commit',
           *(f'{name}_{what}' for what in ('measured', 'seconds', 'device_bytes', 'memory_bytes', 'iterations')
             for name in names), 'what_else_differed'])
    for _heading, items in sections(items_of(result['models'], choice), choice):
        for item in items:
            series, now = item.series, item.series['current']
            told = series[f'against_{choice.against}']
            write([item.entry['name'], item.entry['group'], ' '.join(item.entry['modules']), item.entry['title'],
                   series['solver'], series['backend'], series['as_written'], told['verdict'],
                   told['ratio'] if told['verdict'] in COMPARED else '', series['noise_ratio'], series['runs'],
                   now['status'], now['cells'], now['version'], now['commit'],
                   *('' if series[name] is None or series[name][what] is None else series[name][what]
                     for what in ('measured', 'seconds', 'device_bytes', 'memory_bytes', 'iterations') for name in names),
                   '; '.join(entry['text'] for entry in told['differs'])])
    return out.getvalue()
