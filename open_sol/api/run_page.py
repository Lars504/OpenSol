"""The page of a whole run (Results.export_html without what; run --html, show --html): `write_results_page` chooses
what viz.run_page shows of a Results, live, closed or loaded: the field player with the cases of a sweep, the curves, the
derived values with their references and limits, the errors and warnings. The players are made by export_html itself."""
import warnings
from pathlib import Path

import numpy as np

from ..app_state.markdown_html import markdown_html
from ..model.derived_units import derived_temperatures, derived_units
from ..model.expressions import error_message
from ..model.field_data import display_data
from ..model.kept_fields import KEPT_RUNS
from ..model.shape_starts import starts_table
from ..model.parameter_study import CORNERS, GRID, result_verdicts, run_label, scatter_xy
from ..viz.common import ZERO_CELSIUS
from ..viz.curve_viewer import CurvePlot, curve_page_data, write_curve_viewer
from ..viz.field_viewer import time_label
from ..viz.film_viewer import FILM_VIEW_KIND
from ..viz.mode_player import ModePageTooLarge
from ..viz.page_common import PageParts, figure_settings
from ..viz.run_page import MET, MISSED, UNKNOWN, ByUnit, Column, Dots, Number, RunPage, limits_text, write_run_page
from .curve_pages import page_plots, study_plots, sweep_derived_plots

RUN_PAGE_ENDING = 'page'       # of its file name: '<model file stem>_page.html'
MAX_PAGE_BYTES = 50_000_000    # of the field players of a page together, as embedded (base64)
_LEAST_CASE_BYTES = 2_000_000  # a case gets no less, unless it has less: fewer cases are shown instead
_CODES_PER_BYTE = 0.6          # part_bytes per embedded byte: base64 (3/4) with the flow vectors beside (4/5)
_MAX_ROWS = 200                # cases in the table of values
_MAX_NAMED_RUNS = 40           # runs of a parameter study drawn as points with their names
_VERDICTS = {1: MET, 0: MISSED, -1: UNKNOWN}


def write_results_page(results, path, title=None, geometry=True, max_bytes=None, **options) -> tuple:
    """Write the page of the whole run -> (written path, [(level, text)] of what it shows coarser, in part or not at
    all; the page says it too). options: planes, figure, fields, samples of export_html for the field player (one that
    does not apply raises); max_bytes: MAX_PAGE_BYTES."""
    summary, spec = results._data.summary, results.spec
    model_file = (summary.get('model') or {}).get('file')
    first, _, rest = str(getattr(spec, 'description', None) or '').strip().replace('\r\n', '\n').partition('\n\n')
    page = RunPage(title=results._page_title(title) or Path(model_file or 'Results').stem, facts=_facts(results),
                   description=(markdown_html(first), markdown_html(rest)), errors=_errors(summary),
                   warnings=_counted(summary.get('warnings') or []))
    parts, told = PageParts(), []
    options = {name: value for name, value in options.items() if value is not None}
    if 'temperature_unit' in (options.get('figure') or {}):      # of the whole page, which tells its players
        figure = dict(options['figure'])
        page.temperature_unit = figure_settings({'temperature_unit': figure.pop('temperature_unit')})['temperature_unit']
        options = {**options, 'figure': figure} if figure else {
            name: value for name, value in options.items() if name != 'figure'}
    shown = _add_player(results, page, parts, told, geometry, max_bytes or MAX_PAGE_BYTES, options)
    units, temperatures = derived_units(spec, summary), derived_temperatures(spec, summary)
    _add_curves(results, page, parts, told, units, temperatures)
    _add_values(results, page, units, temperatures)
    _add_search_tables(summary, page)
    page.footer = _footer(results, shown)
    if not (parts.parts or page.rows or page.tables or page.errors):
        page.footer.append('This run stored no field, no curve and no derived value.')
    return write_run_page(path, page, parts), told


# ---- texts ----
def _facts(results) -> list:
    summary = results._data.summary
    model, sweep, study = summary.get('model') or {}, summary.get('sweep'), summary.get('parameter_study')
    facts = [str(model.get('study_type') or '').replace('_', ' ')]
    if sweep:
        facts.append(f"{len(sweep['values'])} values of {sweep['parameter']}")
    if study:
        facts.append(f"parameter study ({study['method'].replace('_', ' ')}): {study['message']}")
    facts.append(f'{results.status}')
    if summary.get('wall_time') is not None:
        facts.append(f"{summary['wall_time']:.3g} s")
    return [text for text in facts + [Path(model['file']).name if model.get('file') else '',
                                      f"open_sol {summary.get('open_sol_version') or ''}".strip()] if text]


def _counted(texts) -> list:
    """Each text once, 'text (3 times)' where every build of a sweep told it again."""
    counts = {}
    for text in texts:
        counts[str(text)] = counts.get(str(text), 0) + 1
    return [text if count == 1 else f'{text} ({count} times)' for text, count in counts.items()]


def _errors(summary) -> list:
    """Why the run did not complete, then the errors and the refused settings that this does not tell already."""
    texts = [str(summary['message'])] if summary.get('message') and summary.get('status') != 'completed' else []
    found = [str(text) for text in summary.get('errors') or []]
    found += [f"{issue['node']}: {issue['message']}" for issue in summary.get('issues') or []
              if issue['level'] == 'error']
    for text in found:
        if not any(text in told for told in texts):
            texts.append(text)
    return texts


def _footer(results, shown) -> list:
    summary = results._data.summary
    others = [key for key in summary.get('stored_fields') or [] if key not in shown and key in results.field_names()]
    others += [key for key in results._results_of(results._result_kinds(), 'dft_fields') if key not in shown]
    if not others:
        return []
    if results.out_dir is None:
        return [f"Further fields of this run: {', '.join(others)}."]
    return [f"Further fields of this run: {', '.join(others)}. A page of one: python -m open_sol show {results.out_dir} --html "
            '--what NAME']


# ---- the field player ----
def _add_player(results, page, parts, told, geometry, max_bytes, options) -> list:
    """Put the film view, the mode shapes or the first field of the run on the page, of a sweep or parameter
    study every value or run whose fields were kept -> the keys shown."""
    kinds = results._result_kinds()
    keys = results._results_of(kinds, FILM_VIEW_KIND) or results._results_of(kinds, 'mode_shapes')
    if not keys:
        keys = results._shown_maps()[:1]
        if results._lacks_mode_shapes():      # (a film has its film_view without asking)
            _tell(page.field_notes, told, 'info', results._modes_lost_text())
    elif not options and any(results._data.case_snapshots) and (
            kinds[keys[0]] == FILM_VIEW_KIND or results._data.summary.get('parameter_study')):
        keys += results._shown_maps()[:1]   # the film (of a study the modes too) is of the last case, the field of all
    if not keys and (options or max_bytes != MAX_PAGE_BYTES):
        raise ValueError(f"{', '.join(options) or 'max_bytes'}: this run has no field, no mode shapes and no film to "
                         f'apply it to{results._outcome_text()}')
    caught = []
    for key in keys:
        name = f'{key}, ' if len(keys) > 1 else ''
        cases = _cases(results, key, parts, geometry, options, max_bytes // len(keys), page.field_notes, told)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            indices = _make_cases(key, cases, parts, max_bytes // len(keys), page.field_notes, told, bool(options))
        caught += [str(warning.message) for warning in seen]
        page.cases += [(f'{name}{cases[index][0]}'.rstrip(', '), part) for index, part in indices]
    for text in dict.fromkeys(caught):
        _tell(page.field_notes, told, 'info', text)
    sweep = results._data.summary.get('sweep')
    if len(keys) > 1:
        page.case_name = 'Show'
    elif len(page.cases) > 1:
        page.case_name = sweep['parameter'] if sweep else 'Run'
    return keys


def _tell(notes, told, level, text):
    notes.append(text)
    told.append((level, text))


def _cases(results, key, parts, geometry, options, max_bytes, notes, told) -> list:
    """[(label, make, snapshots)] of what can be drawn of key: every sweep value or run of a
    parameter study whose fields were kept, else the one state there is, named where others were computed; make() adds its page to parts. The values
    that are missing go to notes."""
    data, summary, kind = results._data, results._data.summary, results._result_kinds().get(key)
    sweep, study = summary.get('sweep'), summary.get('parameter_study')
    is_field = bool(results._field_matches(key, None))

    def export(**more):
        results.export_html(parts, key, geometry=geometry, **options, **more)

    def modes():
        try:
            export(max_bytes=max_bytes)
        except ModePageTooLarge as too_large:
            if 'fields' in options:
                raise
            groups, held = [], too_large.sizes.pop('displacement')
            for group, size in too_large.sizes.items():
                if held + size <= max_bytes:
                    groups, held = [*groups, group], held + size
            left_out = ', '.join(group for group in too_large.sizes if group not in groups)
            _tell(notes, told, 'info', f'{key}: {held / 1e6:.0f} MB of mode shapes' + (
                f', without their {left_out} to keep the page near {max_bytes / 1e6:.0f} MB; show --html --what {key} '
                'has them.' if left_out else '.'))
            export(fields=groups)
    shown = modes if kind == 'mode_shapes' and not is_field else export
    if sweep or study:
        if sweep:
            last, chosen = summary.get('sweep_index'), 'sweep_index'
            names = [f"{sweep['parameter']} = {value:.6g}" for value in sweep['values']]
        else:
            last, chosen = study['run_index'], 'run'
            names = [run_label(study, index) for index in range(len(study['table']['label']))]
        found, cases = [], []
        if is_field:
            kept = [(index, [entry for entry in snapshots if key in entry.fields])
                    for index, snapshots in enumerate(data.case_snapshots)]
            # the last value of a live 3D run has its whole field, the others their cuts
            whole = last if results.is_live and results.spec.domain.size_z is not None else None
            cases = [(names[index], export if index == whole else lambda index=index: export(**{chosen: index}),
                      None if index == whole else held) for index, held in kept if held]
            found = [index for index, held in kept if held]
        elif sweep and kind == 'mode_shapes':             # the player shows every value itself
            return [('', modes, None)]
        if cases:
            missing = [name for index, name in enumerate(names) if index not in found]
            if study and len(names) > KEPT_RUNS:
                _tell(notes, told, 'info', f'The fields of {len(found)} evenly chosen runs of the {len(names)} were kept '
                                           'and are shown; the derived values are there for all.')
            elif missing:
                notes.append(f"No picture was kept of {', '.join(missing)}.")
            return cases
        notes.append(f"{key}: of the last {'value' if sweep else 'run'} only, a "
                     f"{'sweep' if sweep else 'parameter study'} keeps no other.")
        return [(names[last] if last is not None and last < len(names) else
                 'last value of the sweep' if sweep else run_label(study, last), shown, None)]
    return [('', shown, None)]


def _make_cases(key, cases, parts, max_bytes, notes, told, strict) -> list:
    """Add the cases to parts within max_bytes -> [(case index, part index)]. The largest case is made first: where that
    many of its size pass the limit every case is thinned to its share, and where the share would leave too little of
    each, fewer cases are shown, evenly chosen. Both are told, and a case that cannot be drawn (strict: it raises)."""
    made = {}

    def make(index) -> int:
        """Bytes of the case's page, 0 when it could not be drawn."""
        before, parts.case = len(parts.parts), cases[index][0]
        try:
            cases[index][1]()
        except Exception as exc:   # one picture must not cost the page
            del parts.parts[before:]
            if strict:
                raise
            _tell(notes, told, 'warning', f'{", ".join(filter(None, [key, cases[index][0]]))} is not shown: '
                                          f'{error_message(exc)}')
            return 0
        made[index] = before
        return len(parts.parts[before][1])

    left = list(range(len(cases)))
    sizes = [_samples(snapshots, key) for _, _, snapshots in cases]
    whole = [index for index in left if sizes[index] is None]      # no snapshots to count, or to thin
    while left:
        largest = whole[0] if whole else max(left, key=sizes.__getitem__)
        if size := make(largest):
            break
        left.remove(largest)
        whole = [index for index in whole if index != largest]
    if len(left) > 1:
        if len(whole) == 1:        # the whole 3D field of the last value beside the cuts of the others
            left.remove(largest)
            max_bytes = max(max_bytes - size, max_bytes // 2)
            largest = max(left, key=sizes.__getitem__)
            size = make(largest)
        if len(left) * size > max_bytes:
            thinnable = not whole or len(whole) == 1
            least = min(size, max(_LEAST_CASE_BYTES, *(_least_bytes(cases[index][2], key) for index in left))) \
                if thinnable else size
            keep = max(1, min(len(left), int(max_bytes // least)))
            if keep < len(left):
                chosen = np.unique(np.round(np.linspace(0, len(left) - 1, keep)).astype(int))
                _tell(notes, told, 'info', f'{key}: {len(chosen)} of {len(left)} cases are shown, evenly chosen, to '
                                           f'keep their fields within {max_bytes / 1e6:.0f} MB.')
                left = [left[position] for position in chosen]
            share = max_bytes // len(left)
            if thinnable and size > share:
                _tell(notes, told, 'info', f'{key}: each of the {len(left)} cases is thinned to about '
                                           f'{share / 1e6:.1f} MB (coarser cells or flow arrows, or fewer states).')
                parts.part_bytes = int(_CODES_PER_BYTE * share)
            if largest in made and (parts.part_bytes is not None or largest not in left):
                parts.parts.pop(made.pop(largest))             # the last one added
        for index in left:
            if index not in made:
                make(index)
    parts.part_bytes, parts.case = None, ''
    return sorted(made.items())


def _layers(snapshot, key):
    return [display_data(fields[key]) for fields in (snapshot.fields, *snapshot.cuts) if key in fields]


def _samples(snapshots, key):
    """Samples of a case over all its states, None when it has no snapshots to count."""
    return None if not snapshots else len(snapshots) * sum(np.size(layer.values) for layer in _layers(snapshots[-1], key))


def _least_bytes(snapshots, key) -> int:
    """Embedded bytes of a case whose mesh is drawn as it is (triangles are never thinned) with one of its states."""
    meshes = [layer.triangulation for layer in _layers(snapshots[-1], key) if layer.triangulation is not None]
    return int(sum(18 * len(nodes) + 4 * np.size(triangles) for nodes, triangles, *_ in meshes) / _CODES_PER_BYTE)


# ---- the curves ----
def _add_curves(results, page, parts, told, units, temperatures):
    """The curves of the run on one curve page: the derived values over the sweep or the studied parameter with the
    limits first, then every other curve and table."""
    summary, plots = results._data.summary, []
    if (summary.get('sweep') or {}).get('derived'):
        plots += sweep_derived_plots(summary['sweep'], units, temperatures)
    study = summary.get('parameter_study')
    plots += study_plots(results).values()
    swept = (study or {}).get('sweeps') or ()
    if 0 < len(swept) < len(study['table']['label'] if study else ()):
        page.curve_notes.append(f"The curves over {swept[0]['parameter']} are of {len(swept)} of the "
                                f"{len(study['table']['label'])} runs, evenly chosen.")
    if study and len(study['names']) == 1 and study['method'] not in (CORNERS, GRID):
        limited = ((study.get('yield') or {}).get('results') or {})
        for name in sorted(study['statistics'], key=lambda name: name not in limited):      # those with limits first
            xy = scatter_xy(study, name, study['names'][0], units.get(name, ''))
            if xy is not None:
                xy['temperature'] = name in temperatures
                plots.append(CurvePlot(f"{name} vs {study['names'][0]}", xy))
    more, failed = page_plots(results)
    if study and results._result_kinds() and any(not plot.label.startswith('Spread of') for plot in more):
        page.curve_notes.append('Results of one run (probes, spectra, tables and the like) are of the last one, '
                                f"{run_label(study, study['run_index'])}.")
    elif more and summary.get('sweep'):
        page.curve_notes.append(f"Curves that do not name {summary['sweep']['parameter']} are of the last value of the "
                                'sweep.')
    plots += more
    if plots:
        try:
            write_curve_viewer(parts, plots, title=page.title)
        except Exception:              # one result must not cost the others: find it
            usable = []
            for plot in plots:
                try:
                    curve_page_data([plot])
                except Exception as exc:
                    failed.append(f'{plot.label}: {error_message(exc)}')
                else:
                    usable.append(plot)
            if usable:
                write_curve_viewer(parts, usable, title=page.title)
            plots = usable
        page.curves = len(parts.parts) - 1 if plots else None
    for text in failed:
        _tell(page.curve_notes, told, 'warning', f'not drawn: {text}')


# ---- the values ----
def _add_values(results, page, units, temperatures):
    summary = results._data.summary
    sweep, study, across = (summary.get(key) for key in ('sweep', 'parameter_study', 'across_sweep'))
    if across and across['derived']:
        page.across = (f"Derived values across the sweep of {across['parameter']}", *_value_table(
            across['derived'], across.get('reference') or {}, across.get('error') or {}, {}, units, temperatures))
    if sweep:
        failed = {entry['index'] for entry in sweep.get('failed') or ()}
        states = ['failed' if index in failed else 'not converged' if converged is False else ''
                  for index, converged in enumerate(sweep.get('converged') or [None] * len(sweep['values']))]
        _case_table(page, units, [Column(sweep['parameter'])], [[Number(value)] for value in sweep['values']], sweep,
                    states, {}, None, temperatures)
    elif study:
        add_study_values(page, study, units, temperatures)
    else:
        page.columns, page.rows = _value_table(
            *(summary.get(key) or {} for key in ('derived', 'derived_reference', 'derived_error', 'derived_extremes')),
            units, temperatures)
        for name, digest in (summary.get('results') or {}).items():      # a probe of a stationary run: one number
            if digest.get('kind') == 'timeseries' and digest.get('n_samples') == 1:
                temperature = bool(digest.get('temperature'))
                cells = {'Value': name, '': Number(digest.get('final'), '', temperature),
                         'Unit': _unit(digest.get('unit') or '', temperature)}
                page.rows.append([cells.get(column.name, '') for column in page.columns])


def _add_search_tables(summary, page):
    """The fitted parameters of a parameter estimation, the starts of a shape search."""
    fit = summary.get('estimation')
    if fit:
        errors, shares = fit.get('standard_errors') or {}, fit.get('own_shares') or {}
        columns = [Column('Parameter', text=True), Column('Fitted'), *([Column('Standard error')] if errors else []),
                   *([Column('Own share', '1 = independent of the others')] if shares else []), Column('Start'),
                   Column('Lower bound'), Column('Upper bound')]
        bounds = [[Number(fit[side][name]) if fit[side][name] is not None else 'none' for side in ('lower', 'upper')]
                  for name in fit['fitted']]
        rows = [[name, Number(value), *([Number(errors.get(name))] if errors else []),
                 *([Number(shares.get(name))] if shares else []), Number(fit['initial'][name]), *limits]
                for (name, value), limits in zip(fit['fitted'].items(), bounds)]
        page.tables.append(('Fitted parameters', columns, rows,
                            [fit['message'], *([fit['statistics_note']] if fit.get('statistics_note') else [])]))
    table = starts_table(summary.get('optimization'))
    if table:
        heading, names, rows = table
        if summary.get('sweep'):
            heading += ', last sweep value'
        page.tables.append((heading, [Column(name, text=name in ('Start', 'Stopped')) for name in names],
                            [[cell if isinstance(cell, str) else Number(cell) for cell in row] for row in rows], []))


def add_study_values(page, study, units, temperatures=(), file='summary.json'):
    """The table of the runs of a parameter study report with their verdicts and, of a few chosen runs, a point each.
    units {derived value: unit}, temperatures: the derived values that are absolute ones, file: has every run."""
    table, limits = study['table'], ((study.get('yield') or {}).get('results') or {})
    limits = {name: (record['lower'], record['upper']) for name, record in limits.items()}
    parameters = list(table['parameters'])
    heads = [[label, *(Number(table['parameters'][name][index]) for name in parameters)]
             for index, label in enumerate(table['label'])]
    states = ['' if state == 'completed' else state.replace('_', ' ') for state in table['status']]
    _case_table(page, units, [Column('Run', text=True), *map(Column, parameters)], heads, table, states, limits,
                table['within_limits'] if limits else None, temperatures, file)
    if limits:
        page.table_notes.insert(0, study['message'])
    if (len(parameters) > 1 or study['method'] == CORNERS) and 'sample' not in table['kind'] \
            and 1 < len(heads) <= _MAX_NAMED_RUNS:
        page.dots = [Dots(name, _small(units.get(name, ''), limits.get(name), name in temperatures, 'limit: '),
                          *limits.get(name, (None, None)),
                          [(run_label(study, index) if table['kind'][index] not in ('corner', 'nominal')
                            else heads[index][0], number)
                           for index, number in enumerate(_numbers(column, limits.get(name), states,
                                                                  name in temperatures))])
                     for name, column in table['derived'].items()]


def _value_table(derived, references, errors, extremes, units, temperatures) -> tuple:
    """(columns, rows) of derived values that are one number each."""
    columns = [Column('Value', text=True), Column(''), Column('Unit', text=True),
               *([Column('Reference'), Column('Relative error')] if references else []),
               *([Column('At', text=True)] if extremes else [])]
    return columns, [[name, Number(value, '', name in temperatures), _unit(units.get(name, ''), name in temperatures),
                      *([Number(references[name], '', name in temperatures), Number(errors.get(name))] if name in references
                        else ['', ''] if references else []),
                      *([_extreme_text(extremes.get(name))] if extremes else [])] for name, value in derived.items()]


def _extreme_text(record) -> str:
    """'t = 1.2 s' of a derived value taken over the run."""
    return '' if not record or record.get('time') is None else time_label(record['time'])


def _unit(unit, temperature):
    return ByUnit(unit, '°C') if temperature else '' if unit == '1' else unit


def _small(unit, limits, temperature, word=''):
    """'K, limit: at most 373.15': the unit and the limits of a derived value, of a temperature in both units."""
    def text(unit, limits):
        limited = limits_text(*limits) if limits else ''
        return ', '.join(filter(None, [unit, limited and f'{word}{limited}']))
    if not temperature:
        return text(unit, limits)
    shifted = [None if value is None else round(value - ZERO_CELSIUS, 9) for value in limits or ()]
    return ByUnit(text(unit, limits), text('°C', shifted))


def _numbers(column, limits, states, temperature=False) -> list:
    """Numbers of a derived value per case, with their verdict where it has limits (a case with a state: not known)."""
    values = [None if value is None else float(value) for value in column]
    if not limits:
        return [Number(value, '', temperature) for value in values]
    verdicts = result_verdicts([np.nan if value is None else value for value in values], limits,
                               [not state for state in states])
    return [Number(value, _VERDICTS[int(verdict)], temperature) for value, verdict in zip(values, verdicts)]


def _case_table(page, units, head_columns, heads, table, states, limits, within, temperatures,
                file='summary.json'):
    """Columns and rows of the values of many cases: a row per case; table: its 'derived', 'reference' and 'error'."""
    columns, cells = list(head_columns), [list(head) for head in heads]

    def add(column, entries):
        columns.append(column)
        for row, entry in zip(cells, entries):
            row.append(entry)
    for name, values in table['derived'].items():
        temperature = name in temperatures
        add(Column(name, _small(units.get(name, ''), limits.get(name), temperature)),
            _numbers(values, limits.get(name), states, temperature))
        if name in (table.get('reference') or {}):
            add(Column('reference', name), _numbers(table['reference'][name], None, states, temperature))
            add(Column('relative error', name), _numbers(table['error'][name], None, states))
    if within is not None:
        add(Column('All limits', text=True), ['not known' if value is None else 'met' if value else 'missed' for value in within])
    if any(states):
        add(Column('State', text=True), [state or 'completed' for state in states])
    if len(columns) == len(head_columns):
        return                                    # no derived value and nothing to say of a case
    page.columns, page.rows = columns, cells[:_MAX_ROWS]
    if len(cells) > _MAX_ROWS:
        page.table_notes.append(f'The first {_MAX_ROWS} of {len(cells)} cases; {file} has them all.')

