"""The files and the print of `times --history`: history.json (history.query, without the folders of the user), history.csv
(one row per solver series) and history.html (the first, the previous and the current run of every series)."""
import csv
import io
from pathlib import Path

from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds
from ..io.results_io import write_json
from . import history, tables
from .output import page_table, text_table

FILES = ('history.json', 'history.csv', 'history.html')
_COLUMNS = ('model', 'solver', 'backend', 'as_written', 'first', 'previous', 'current', 'against_previous', 'verdict',
            'against_first', 'verdict_first', 'noise', 'iterations_previous', 'iterations', 'memory_previous', 'memory',
            'device_memory', 'cells', 'measured_first', 'measured_previous', 'measured', 'by', 'version', 'remark')
_STEP_COLUMNS = ('model', 'solver', 'backend', 'step', 'title', 'method', 'first', 'previous', 'current', 'iterations')
_UNITS = {'first': 's', 'previous': 's', 'current': 's', 'memory_previous': 'B', 'memory': 'B', 'device_memory': 'B'}
_VERDICT_ORDER = {name: rank for rank, name in enumerate(history.VERDICTS)}


def write(folder, result) -> list:
    """The three files in folder -> their paths (no page without a run)."""
    folder, result = Path(folder), history.shared(result)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in FILES]
    write_json(paths[0], result)
    text = io.StringIO()
    writer = csv.DictWriter(text, _COLUMNS, lineterminator='\n', restval='')
    writer.writeheader()
    writer.writerows(series_rows(result))
    paths[1].write_text(text.getvalue(), encoding='utf-8', newline='')
    if not result['models']:
        paths[2].unlink(missing_ok=True)   # of an earlier call
        return paths[:2]
    _write_page(paths[2], result)
    return paths


def series_rows(result) -> list:
    """[{column: value or None}] of the series, those that changed most first."""
    rows = []
    for entry in result['models']:
        for series in entry['series']:
            first, previous, current = (series[name] or {} for name in history.SERIES_RUNS)
            against = series['against_previous']
            other = [difference['text'] for difference in against['differs']]
            if current['unconverged']:
                other.insert(0, f"solves that did not converge: {current['unconverged']}")
            if entry['changed']:
                other.insert(0, entry['changed'])
            if not entry['as_file']:
                other.insert(0, 'not the model file as it is: other parameters or another mesh')
            rows.append({
                'model': entry['name'], 'solver': series['solver'], 'backend': series['backend'],
                'as_written': 'yes' if series['as_written'] else 'no', 'first': _done(first), 'previous': _done(previous),
                'current': _done(current), 'against_previous': against['ratio'],
                'verdict': _verdict(against, current), 'against_first': series['against_first']['ratio'],
                'verdict_first': _verdict(series['against_first'], current), 'noise': series['noise_ratio'],
                'iterations_previous': previous.get('iterations'), 'iterations': current['iterations'],
                'memory_previous': previous.get('memory_bytes'), 'memory': current['memory_bytes'],
                'device_memory': current['device_bytes'], 'cells': current['cells'],
                'measured_first': first.get('measured'), 'measured_previous': previous.get('measured'),
                'measured': current['measured'], 'by': current['via'],
                'version': ' '.join(filter(None, (current['version'], current['commit'],
                                                  'with edits' if current['uncommitted'] else None))),
                'remark': '; '.join(other) or None})
    return sorted(rows, key=lambda row: (_VERDICT_ORDER.get(row['verdict'], 0),
                                         -abs((row['current'] or 0.0) - (row['previous'] or 0.0))))


def _done(run):
    return run.get('seconds') if run.get('status') == 'completed' else None


def _verdict(against, current) -> str:
    if against['verdict'] == history.NOT_COMPLETED:
        return f"{current['status']} after {format_seconds(current['seconds'])}"
    return against['verdict']


def _step_rows(result) -> list:
    rows = []
    for entry in result['models']:
        for series in entry['series']:
            runs = {name: (series[name] or {}).get('steps') or {} for name in history.SERIES_RUNS}
            keys = sorted({key for steps in runs.values() for key in steps},
                          key=lambda key: -(runs['current'].get(key) or {}).get('seconds', 0.0))
            for key in keys:
                shown = runs['current'].get(key) or runs['previous'].get(key) or runs['first'][key]
                rows.append({'model': entry['name'], 'solver': series['solver'], 'backend': series['backend'], 'step': key,
                             'title': shown['title'], 'method': shown.get('method'), 'iterations': shown.get('iterations'),
                             **{name: (steps.get(key) or {}).get('seconds') for name, steps in runs.items()}})
    return rows


def _table(title, note, columns, rows) -> dict:
    entry = tables.table(title, note, columns, rows)
    entry['units'] = {name: _UNITS[name] for name in columns if name in _UNITS}
    return entry


# ---- the page ----
def _write_page(path, result):
    from ..viz.curve_viewer import CurvePlot, write_curve_viewer
    runs = _table('First, previous and current run', '', _COLUMNS, series_rows(result))
    steps = _table('The steps of the solve flow', '', _STEP_COLUMNS, _step_rows(result))
    note = ('First: the oldest run that can be compared with the current one, or the one declared the first. against_...: '
            'current / earlier, a change beyond the noise is a verdict. Other machine, mesh or timing level: not compared.')
    plots = [CurvePlot(runs['title'], page_table(runs, history.SERIES_RUNS),
                       notes=[*summary_lines(result), note, *result['notes']])]
    if steps['rows']:
        plots.append(CurvePlot(steps['title'], page_table(steps, history.SERIES_RUNS)))
    write_curve_viewer(path, plots, f"Run history: {result['scope']['name']}", result['created'])


# ---- the terminal ----
def summary_lines(result) -> list:
    summary = result['summary']
    lines = [f"{result['scope']['name']}: {_models(summary['models'])} in the run history"]
    counts = [f'{count} {name}' for name, count in summary['verdicts'].items() if count]
    if counts:
        lines.append(f"as written, against the previous run: {', '.join(counts)}")
    for name in ('previous', 'first'):
        entry = summary[f'against_{name}']
        if entry['models']:
            lines.append(f"sum of the {_models(entry['models'])} that can be compared with the {name} run: "
                         f"{format_seconds(entry['seconds_before'])} then, {format_seconds(entry['seconds'])} now")
    return lines


def _models(count) -> str:
    return f'{count} model' if count == 1 else f'{count} models'


def text(result, top=30) -> str:
    """What the terminal shows: the sums, the series that changed most first, for one model also its steps, the notes."""
    lines = summary_lines(result) if result['models'] else []
    rows = [{**row, **{f'{name}_text': format_seconds(row[name]) if row[name] is not None else '-'
                       for name in history.SERIES_RUNS},
             'change': f"x {row['against_previous']:.3g}" if row['against_previous'] else '',
             'since_first': f"x {row['against_first']:.3g}" if row['against_first'] else '',
             'memory_text': format_bytes(row['memory']) if row['memory'] else ''} for row in series_rows(result)]
    if rows:
        columns = {'model': 'model', 'solver': 'solver', 'backend': 'on', 'first_text': 'first', 'previous_text': 'previous',
                   'current_text': 'current', 'change': 'to previous', 'verdict': 'verdict', 'since_first': 'to first',
                   'iterations': 'iterations', 'memory_text': 'memory'}
        shown = [{title: row[name] for name, title in columns.items()} for row in rows]
        lines += ['', *text_table(tables.table('', '', columns.values(), shown), columns.values(), top)]
        remarks = {}
        for row in rows[:top]:
            if row['remark']:
                remarks.setdefault(row['remark'], []).append(row['model'])
        lines += [f"  {', '.join(dict.fromkeys(names)) if len(set(names)) < 4 else f'{len(set(names))} models'}: {remark}"
                  for remark, names in list(remarks.items())[:10]]
    if result['scope']['kind'] == 'model' and result['models']:
        steps = [{**row, **{name: format_seconds(row[name]) if row[name] is not None else '-'
                            for name in history.SERIES_RUNS}} for row in _step_rows(result)]
        lines += ['', 'The steps of the solve flow:',
                  *text_table(tables.table('', '', _STEP_COLUMNS, steps),
                              ('solver', 'backend', 'title', 'method', *history.SERIES_RUNS, 'iterations'), top)]
        lines += [f"another problem of this model, last run {other['last']}: {format_seconds(other['seconds'])}"
                  for other in result['models'][0]['earlier']]
    return '\n'.join([*lines, *(f'note: {note}' for note in result['notes'])])
