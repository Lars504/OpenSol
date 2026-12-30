"""The files and the print of `times`: times.json (tables.build), times.csv (one row per run, step and phase) and
times.html (every table, and time against size)."""
import csv
import io
import math
from pathlib import Path

import numpy as np

from ..core import run_times
from ..core.time_estimate import format_seconds
from ..io.results_io import write_json
from . import tables

FILES = ('times.json', 'times.csv', 'times.html')
_CSV_COLUMNS = ('run', 'group', 'measured', 'session', 'position', 'status', 'study', 'backend', 'dimensions',
                'wall_seconds', 'step', 'title', 'method', 'phase', 'calls', 'seconds', 'clock', 'size', 'size_kind',
                'iterations')
# the columns the page draws first
_DRAWN = {'solvers': ('seconds', 'factorise', 'solve'), 'slower_than_peers': ('seconds', 'expected_seconds'),
          'scaling': ('exponent',), 'prices': ('ratio', 'ratio_low', 'ratio_high'),
          'price_kinds': ('ratio', 'ratio_low', 'ratio_high'), 'changes': ('seconds_before', 'seconds'),
          'functions': ('own_seconds',)}
_PRINTED = 8   # rows of a table on the terminal


def quoted(path) -> str:
    text = str(path)
    return f'"{text}"' if ' ' in text else text


def write(folder, report, times) -> list:
    """The three files in folder -> their paths."""
    folder = Path(folder)
    paths = [folder / name for name in FILES]
    write_json(paths[0], report)
    paths[1].write_text(_csv_text(times, report), encoding='utf-8', newline='\n')
    _write_page(paths[2], report)
    return paths


def _csv_text(times, report) -> str:
    """Every completed run of the report, the short ones too; the time in no step and the first imports as rows."""
    text = io.StringIO()
    writer = csv.DictWriter(text, _CSV_COLUMNS, lineterminator='\n', restval='')
    writer.writeheader()
    for run in times.latest().values():
        if report['only'] not in (None, run['group']):
            continue
        record = run['record']
        shared = {'run': tables.run_name(run), 'wall_seconds': record['wall_seconds'], 'study': record['study'],
                  'backend': record['backend'], 'dimensions': record['dimensions'],
                  **{name: run[name] for name in ('group', 'measured', 'session', 'position', 'status')}}
        for step in tables.steps_of(run):
            for name, phase in step.phases.items():
                writer.writerow({**shared, 'step': step.key, 'title': step.title, 'method': step.method, 'phase': name,
                                 'calls': phase.get('calls'), 'seconds': phase['seconds'], 'clock': phase['clock'],
                                 'size': step.size, 'size_kind': step.size_kind if step.size else None,
                                 'iterations': step.counters.get('cg_iterations') if name == run_times.SOLVE else None})
        writer.writerow({**shared, 'step': run_times.NOT_COVERED, 'title': run_times.NOT_COVERED,
                         'seconds': record['not_covered_seconds'], 'clock': 'exact'})
        loading = record['first_call'].get('imports_seconds')
        if loading:
            writer.writerow({**shared, 'step': run_times.MODEL_STEP, 'title': 'first imports',
                             'phase': run_times.LOADING_PHASE, 'seconds': loading, 'clock': 'exact'})
    return text.getvalue()


# ---- the page ----
def _write_page(path, report):
    from ..viz.curve_viewer import CurvePlot, write_curve_viewer
    entries, notes = report['tables'], report['notes']
    commands = [f"{number}. {command['command']}" for number, command in enumerate(report['commands'])]

    def table_plot(name):
        return CurvePlot(entries[name]['title'], page_table(entries[name], _DRAWN.get(name, ('seconds',))),
                         notes=[entries[name]['note']])
    plots = [CurvePlot('What to look at next', page_table(_command_table(report), ('seconds',)),
                       notes=[*overview_lines(report), *commands, *notes])]
    plots += [table_plot(name) for name in ('largest', 'slower_than_peers', 'solvers', 'steps', 'phases', 'scaling')]
    for title, unit, curves in _curve_groups(report['curves']):
        plots.append(CurvePlot(title, _curve_result(curves, unit), notes=[
            'One point per run, joined in the order of the size: a peak is a run slower than its neighbours. The runs '
            'are different models.']))
    plots += [table_plot(name) for name in ('iterations', 'price_kinds', 'prices', 'changes', 'functions')
              if name in entries]
    sessions = report['sessions']
    subtitle = '; '.join(', '.join(str(part) for part in (session['session'], session['version'], session['commit'],
                                                          session['machine'].get('cpu'), session['machine'].get('gpu'))
                                   if part) for session in sessions[:3])
    if len(sessions) > 3:
        subtitle += f'; and {len(sessions) - 3} more'
    write_curve_viewer(path, [plot for plot in plots if plot.result['kind'] == 'xy' or plot.result['rows']],
                       'Where the time of the runs went', subtitle)


def _command_table(report) -> dict:
    return tables.table('What to look at next', '', ('run', 'step', 'seconds', 'why', 'command', 'get_model'),
                        report['commands'])


def page_table(entry, drawn) -> dict:
    """A table as the viewer takes it (a column of numbers has no None), opening on the columns `drawn`."""
    columns, rows = entry['columns'], entry['rows']
    numbers = {name for name in columns if all(isinstance(row[name], (int, float, type(None))) for row in rows)
               and any(row[name] is not None for row in rows)}
    return {'kind': 'table', 'opens_on': drawn, 'columns': columns, 'units': [entry['units'].get(name, '1' if name in numbers else '')
                                                           for name in columns],
            'rows': [[(math.nan if row[name] is None else float(row[name])) if name in numbers else
                      '' if row[name] is None else str(row[name]) for name in columns] for row in rows]}


def _curve_groups(curves) -> list:
    """[(title, unit text, curves)]: factorisations, iterations and steps have axes of their own."""
    found = {}
    for curve in curves:
        found.setdefault((curve['phase'], curve['unit'], curve['size_kind']), []).append(curve)
    return [(f'{phase}, per {unit}, against {size_kind}', size_kind, members)
            for (phase, unit, size_kind), members in found.items()]


def _curve_result(curves, size_kind) -> dict:
    series, own = {}, {}
    for curve in curves:
        name = curve['what'] + (f", {curve['dimensions']}D" if curve['dimensions'] else '')
        series[name] = np.array(curve['seconds_per_unit'])
        own[name] = np.array(curve['sizes'])
    return {'kind': 'xy', 'x': np.unique(np.concatenate(list(own.values()))), 'x_label': size_kind, 'x_unit': '1',
            'y_label': f"seconds per {curves[0]['unit']}", 'series': series, 'series_x': own, 'series_units': dict.fromkeys(series, 's'), 'log_x': True, 'log_y': True}


# ---- the terminal ----
def overview_lines(report) -> list:
    overview = report['overview']
    names = {'selftest': 'self-tests', 'example': 'examples', 'run': 'runs'}
    groups = ', '.join(f"{names[name]} {entry['runs']} run{'s' if entry['runs'] != 1 else ''} {format_seconds(entry['seconds'])}"
                       for name, entry in overview['groups'].items())
    return [f"{groups or 'no completed runs'}; the tables hold {overview['runs']} runs, "
            f"{format_seconds(overview['seconds'])}",
            f"apart from them: first imports {format_seconds(overview['first_imports_seconds'])}"
            + (f", the checks and references of the self-tests {format_seconds(overview['check_seconds'])}"
               if overview['check_seconds'] else '')]


def text(report) -> str:
    """What the terminal shows: the sums, the head of the main tables, what to do next, the notes."""
    lines = overview_lines(report)
    entries = report['tables']
    for name, columns in (('solvers', ('method', 'seconds', 'share', 'runs', 'worst_run')),
                          ('steps', ('step', 'seconds', 'share', 'runs', 'worst_run')),
                          ('largest', ('run', 'step', 'what', 'seconds', 'size', 'remark')),
                          ('slower_than_peers', ('run', 'step', 'phase', 'seconds', 'expected_seconds', 'ratio')),
                          ('iterations', ('run', 'step', 'finding', 'value', 'typical')),
                          ('price_kinds', ('price', 'backend', 'runs', 'ratio', 'ratio_low', 'ratio_high')),
                          ('changes', ('run', 'step', 'seconds_before', 'seconds', 'verdict'))):
        entry = entries[name]
        if entry['rows']:
            lines += ['', f"{entry['title']}:", *text_table(entry, columns)]
    changes = entries['changes']
    if changes.get('compared_runs'):   # said also when no step changed: with what, and what differs
        lines += [] if changes['rows'] else ['', f"{changes['title']}: no step beyond the noise"]
        lines.append(f"  {changes['note']}")
    if report['commands']:
        lines += ['', 'A closer look where most is to gain:']
        for command in report['commands'][:_PRINTED]:
            lines.append(f"  {command['command']}   ({format_seconds(command['seconds'])}, {command['why']})")
            if command['get_model']:
                lines.append(f"      its model file is gone; this writes it again: {command['get_model']}")
    if report['notes']:
        lines += ['', *(f'note: {note}' for note in report['notes'])]
    return '\n'.join(lines)


def text_table(entry, columns, count=_PRINTED) -> list:
    rows = [[_cell(name, row[name]) for name in columns] for row in entry['rows'][:count]]
    widths = [max(len(row[index]) for row in [list(columns), *rows]) for index in range(len(columns))]
    lines = ['  ' + '  '.join(text.ljust(width) for text, width in zip(row, widths)).rstrip()
             for row in [list(columns), *rows]]
    more = len(entry['rows']) - len(rows)
    return lines + ([f'  and {more} more'] if more > 0 else [])


def _cell(name, value) -> str:
    if value is None:
        return ''
    if isinstance(value, str):
        return value if len(value) <= 60 else value[:57] + '...'
    if name == 'share':
        return f'{100.0 * value:.1f} %'
    if name in tables.UNITS:
        return format_seconds(value)
    return f'{value:,}' if isinstance(value, int) else f'{value:.3g}'
