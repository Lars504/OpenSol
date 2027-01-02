"""Parameter study rules and texts (StudySpec.parameter_study) of the GUI: the switch-on blocker, the on / off
edit, the settings as text tables (one line per parameter, correlation, corner or limit) with their parsers, and the
Parameter study result tab (summary 'parameter_study'): info line, tables and plots. Its form is web.forms_schema's."""
import re

from ..model.across_sweep import study_sweep_plots
from ..model.kept_fields import KEPT_RUNS
from ..model.parameter_study import CORNERS, GRID, LIST, histogram_xy, scatter_xy, study_conflicts, yield_text
from ..model.result_views import count_text
from ..model.sampling import DISTRIBUTIONS, SAMPLING_METHODS
from ..model.spec import CornerSpec, ParameterStudySpec, ResultLimitSpec, VariedParameterSpec
from ..model.expressions import evaluate_parameters
from .form_text import parse_number_or_text, split_top_level, value_text
from .results_study import CONVERGED_COLOR, NOT_CONVERGED_COLOR, table_number

PARAMETER_STUDY_LABEL = 'Parameter study'
PARAMETER_STUDY_HINT = ('Repeat the study for sets of several parameters: random samples of their tolerances, '
                        'corners, a grid or a list.')
PARAMETER_STUDY_TIP = ('Runs the study once per set of parameter values and reports how far each derived value spreads '
                       'and how many runs stay within its limits (the yield).\n\n'
                       'The results are in the Parameter study tab of Results; the fields shown are those of the last '
                       'run.')
METHOD_LABELS = {'monte_carlo': 'Random samples (Monte Carlo)', 'latin_hypercube': 'Random samples (Latin hypercube)',
                 CORNERS: 'Corners', GRID: 'Grid (every combination)', LIST: 'List (one run per row)'}
METHOD_TIP = ('Random samples: values drawn from the tolerances. Latin hypercube spreads them evenly over each '
              'tolerance, so averages need fewer runs.\n'
              'Corners: chosen sets at the ends of the tolerances.\n'
              'Grid: every combination of the listed values; the last parameter changes fastest.\n'
              'List: run 1 takes the first value of every parameter, run 2 the second, and so on.')
TOLERANCES_TIP = ('One parameter per line: name, distribution, spread. The nominal value is the value of the parameter '
                  'in the model.\n\n'
                  'Distributions: normal (spread = standard deviation), uniform (nominal ± spread), lognormal (always '
                  'positive) and truncated normal, followed by its lowest and highest value.\n'
                  'A spread with % is relative to the nominal value. A value such as -3 sigma counts spreads from the '
                  'nominal value.')
TOLERANCES_PLACEHOLDER = 'width, normal, 5 %\nindex, uniform, 0.01\nheight, truncated normal, 2*nm, -3 sigma, 3 sigma'
VALUES_TIP = 'One parameter per line: its name, a colon and its values separated by commas (numbers or expressions).'
VALUES_PLACEHOLDER = 'width: 400*nm, 450*nm, 500*nm\nheight: 200*nm, 220*nm, 240*nm'
CORRELATIONS_TIP = ('One pair per line: parameter, parameter, coefficient from -1 to 1. Pairs that are not listed vary '
                    'independently.')
CORNERS_TIP = ('One corner per line: its name, a colon and the values of its parameters. A value such as 3 sigma '
               'counts spreads from the nominal value; parameters left out keep their nominal value.')
CORNERS_PLACEHOLDER = 'thin: width = -3 sigma, height = -3 sigma\nhot: temperature = 350'
LIMITS_TIP = ('One derived value per line: name, lowest accepted value, highest accepted value. Leave a value empty '
              'for no limit on that side.')
LIMITS_PLACEHOLDER = 'resistance, 95, 105\nloss, , 0.2'
CORNER_SIGMA_TIP = ('Also run every combination of all parameters this many spreads below and above their nominal '
                    'values: 2 runs for one parameter, 4 for two, 8 for three. Empty = only the corners listed.')
SAMPLES_TIP = ('Number of random runs. A yield is known to about ±10 % from 100 runs and to about ±3 % from 1000 (95 % '
               'confidence).')
SEED_TIP = 'Start of the random numbers: the same seed gives the same samples again.'
NOMINAL_TIP = 'First run the model at its nominal values. This run is listed but not counted in the statistics.'
KEEP_RUN_FIELDS_LABEL = 'Keep fields of every run'
KEEP_RUN_FIELDS_TIP = ('Keep the stored snapshots of every run, not only those of the last one: the Field tab, the Viewer '
                       f'and the result page then show each of them. Of more than {KEPT_RUNS} runs only {KEPT_RUNS} evenly '
                       'chosen ones keep them. Uses host memory and disk space for each run.')
REUSE_TIP = ('Build the model once and only change the loads and settings for each run. Works when the varied '
             'parameters change only values the build can re-set; any other use is reported as an error.')
MAX_SAMPLES_EDIT, MAX_SEED = 100_000, 2 ** 31 - 1

# ---- result tab ----
NO_PARAMETER_STUDY = 'No parameter study in the last run (Study settings: Parameter study).'
PARAMETER_STUDY_EMPTY = 'run a parameter study first'
STATISTICS_COLUMNS = ('Result', 'Runs used', 'Mean', 'Standard deviation', 'Error of the mean', 'Minimum', '5 %',
                      'Median', '95 %', 'Maximum', 'Limits', 'Within limits')
STATISTICS_TIP = ('One row per derived value. Runs that failed or did not converge are left out of the statistics but '
                  'count as outside the limits. The range in brackets is the 95 % confidence interval of the yield.')
SENSITIVITY_COLUMNS = ('Result', 'Parameter', 'Standardised effect', 'Uncertainty', 'Slope', 'Linear part')
SENSITIVITY_TIP = ('From a straight-line fit through all samples.\n\n'
                   '- Standardised effect: standard deviations the result changes by when the parameter changes by '
                   'one\n'
                   '- Linear part: share of the spread the line explains (R²); far below 1 the effects are no good '
                   'summary')
UNUSED_COLUMNS = ('Run', 'State', 'Message')
UNUSED_TIP = 'Runs that are in no statistic'
_MAX_UNUSED_ROWS = 50
_PERCENT_FACTOR = re.compile(r'\((.*)\)/100')


# ---- switch ----
def parameter_study_blocker(spec) -> str:
    """Why a parameter study cannot be switched on for spec (validation's rules), '' when it can."""
    conflicts = study_conflicts(spec)
    if conflicts:
        return f'Not available: {conflicts[0]}.'
    if not spec.parameters:
        return 'Add a parameter first: the study varies model parameters.'
    if not spec.derived_values:
        return 'Add a derived value first: the study reports how it spreads.'
    return ''


def parameter_study_toggle(checked):
    """apply(spec) switching StudySpec.parameter_study on (the first parameter with 5 %; ValueError with the blocker) or
    off."""
    def apply(spec):
        if not checked:
            spec.study.parameter_study = None
        elif spec.study.parameter_study is None:
            blocker = parameter_study_blocker(spec)
            if blocker:
                raise ValueError(blocker)
            first = spec.parameters[0].name
            relative = bool(evaluate_parameters(spec.parameters, errors={}).get(first))   # 0: no share of it
            spec.study.parameter_study = ParameterStudySpec(
                parameters=[VariedParameterSpec(first, spread=0.05 if relative else 1.0, relative=relative)])
    return apply


def parameter_study_edit(attribute, value):
    """apply(spec) of 'Set parameter study <attribute>'."""
    def apply(spec):
        study = spec.study.parameter_study
        if study is None:
            raise KeyError('the study has no parameter study')
        setattr(study, attribute, value)
    return apply


def varied_parameters_edit(items, names):
    """apply(spec) setting the varied parameters to the parsed items: only the attributes `names` this table shows, the
    others kept from the entry of the same parameter."""
    def apply(spec):
        study = spec.study.parameter_study
        if study is None:
            raise KeyError('the study has no parameter study')
        kept = {item.name: item for item in _items(study.parameters, VariedParameterSpec)}
        merged = []
        for item in items:
            entry = kept.get(item.name) or VariedParameterSpec(item.name)
            for name in names:
                setattr(entry, name, getattr(item, name))
            merged.append(entry)
        study.parameters = merged
    return apply


TOLERANCE_ATTRIBUTES = ('distribution', 'spread', 'relative', 'lower', 'upper')
VALUE_ATTRIBUTES = ('values',)


def parameter_study_preview(study) -> str:
    """'101 runs' of the settings, '' while they give no count."""
    try:
        count = study.run_count()
    except (TypeError, ValueError, AttributeError):   # reported by validation
        return ''
    return f"{count:,} run{'' if count == 1 else 's'} of the study" if isinstance(count, int) and count > 0 else ''


# ---- text tables ----
def _items(items, item_class) -> list:
    return [item for item in items if isinstance(item, item_class)] if isinstance(items, list) else []


def _optional_text(value) -> str:
    return '' if value is None else value_text(value)


def _optional_value(text):
    return parse_number_or_text(text) if text else None


def _spread_text(item) -> str:
    if item.spread is None or not item.relative:
        return _optional_text(item.spread)
    if isinstance(item.spread, str):
        inner = _PERCENT_FACTOR.fullmatch(item.spread)
        return f"{inner.group(1) if inner else f'100*({item.spread})'} %"
    return f'{100.0 * item.spread:.12g} %'


def _spread_value(text) -> tuple:
    """(spread, relative) of '5 %', '2*nm' or ''."""
    if not text.endswith('%'):
        return _optional_value(text), False
    value = parse_number_or_text(text[:-1].strip())
    return (f'({value})/100' if isinstance(value, str) else value / 100.0), True


def _parsed_lines(text, parse_line) -> tuple:
    """([parse_line(line)] of the non-empty lines, None) or (None, 'line k: problem') at the first ValueError."""
    parsed = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                parsed.append(parse_line(line.strip()))
            except ValueError as exc:
                return None, f'line {number}: {exc}'
    return parsed, None


def tolerances_text(study) -> str:
    lines = []
    for item in _items(study.parameters, VariedParameterSpec):
        cells = [str(item.name), str(item.distribution).replace('_', ' '), _spread_text(item),
                 _optional_text(item.lower), _optional_text(item.upper)]
        while len(cells) > 3 and not cells[-1]:
            cells.pop()
        lines.append(', '.join(cells).rstrip(', '))
    return '\n'.join(lines)


def parse_tolerances(text) -> tuple:
    """([VariedParameterSpec], None) of 'name, distribution, spread[, lower, upper]' lines, or (None, problem)."""
    def parse_line(line):
        cells = split_top_level(line, ',')
        if len(cells) > 5 or not cells[0]:
            raise ValueError("expected 'name, distribution, spread' and for a truncated normal ', lowest, highest'")
        name, distribution, spread, lower, upper = [*cells, '', '', '', ''][:5]
        kind = '_'.join(distribution.lower().split()) or 'normal'
        if kind not in DISTRIBUTIONS:
            raise ValueError(f"distribution '{distribution}' is not one of "
                             f"{', '.join(name.replace('_', ' ') for name in DISTRIBUTIONS)}")
        value, relative = _spread_value(spread)
        return VariedParameterSpec(name, kind, value, relative, _optional_value(lower), _optional_value(upper))
    return _parsed_lines(text, parse_line)


def values_text(study) -> str:
    return '\n'.join(f"{item.name}: {', '.join(value_text(value) for value in item.values)}"
                     for item in _items(study.parameters, VariedParameterSpec) if isinstance(item.values, list))


def parse_values(text) -> tuple:
    """([VariedParameterSpec], None) of 'name: value, value, ...' lines, or (None, problem)."""
    def parse_line(line):
        name, separator, values = (part.strip() for part in line.partition(':'))
        if not separator or not name:
            raise ValueError("expected 'name: value, value, ...'")
        return VariedParameterSpec(name, values=[parse_number_or_text(part)
                                                 for part in split_top_level(values, ',') if part])
    return _parsed_lines(text, parse_line)


def correlations_text(study) -> str:
    return '\n'.join(', '.join(value_text(cell) for cell in pair) for pair in study.correlations
                     if isinstance(pair, (list, tuple))) if isinstance(study.correlations, list) else ''


def parse_correlations(text) -> tuple:
    """([[name, name, coefficient]], None) of 'name, name, coefficient' lines, or (None, problem)."""
    def parse_line(line):
        cells = split_top_level(line, ',')
        if len(cells) != 3 or not all(cells):
            raise ValueError("expected 'parameter, parameter, coefficient'")
        return [cells[0], cells[1], parse_number_or_text(cells[2])]
    return _parsed_lines(text, parse_line)


def corners_text(study) -> str:
    return '\n'.join(f"{item.name}: {', '.join(f'{name} = {value_text(raw)}' for name, raw in item.values.items())}"
                     for item in _items(study.corners, CornerSpec) if isinstance(item.values, dict))


def parse_corners(text) -> tuple:
    """([CornerSpec], None) of 'corner: name = value, name = value' lines, or (None, problem)."""
    def parse_line(line):
        corner, separator, values = (part.strip() for part in line.partition(':'))
        if not separator or not corner:
            raise ValueError("expected 'corner: parameter = value, parameter = value'")
        entries = {}
        for part in split_top_level(values, ','):
            name, equals, value = (cell.strip() for cell in part.partition('='))
            if not equals or not name or not value:
                raise ValueError(f"expected 'parameter = value', got '{part}'")
            if name in entries:
                raise ValueError(f"'{name}' is given twice")
            entries[name] = parse_number_or_text(value)
        return CornerSpec(corner, entries)
    return _parsed_lines(text, parse_line)


def limits_text(study) -> str:
    return '\n'.join(f'{item.result}, {_optional_text(item.lower)}, {_optional_text(item.upper)}'.rstrip(', ')
                     for item in _items(study.limits, ResultLimitSpec))


def parse_limits(text) -> tuple:
    """([ResultLimitSpec], None) of 'result, lowest, highest' lines (an empty cell: no limit), or (None, problem)."""
    def parse_line(line):
        cells = split_top_level(line, ',')
        if not 2 <= len(cells) <= 3 or not cells[0] or not any(cells[1:]):
            raise ValueError("expected 'derived value, lowest, highest' (one of the two may be empty)")
        return ResultLimitSpec(cells[0], *(_optional_value(cell) for cell in cells[1:]))
    return _parsed_lines(text, parse_line)


def shown_tables(method) -> tuple:
    """(attribute, label, text of the study, parse, tip, placeholder) of the tables a method uses, in form order."""
    limits = ('limits', 'Limits', limits_text, parse_limits, LIMITS_TIP, LIMITS_PLACEHOLDER)
    if method in (GRID, LIST):
        return (('values', 'Values', values_text, parse_values, VALUES_TIP, VALUES_PLACEHOLDER), limits)
    tables = [('tolerances', 'Tolerances', tolerances_text, parse_tolerances, TOLERANCES_TIP, TOLERANCES_PLACEHOLDER)]
    if method in SAMPLING_METHODS:
        tables.append(('correlations', 'Correlations', correlations_text, parse_correlations, CORRELATIONS_TIP,
                       'width, height, 0.5'))
    if method == CORNERS:
        tables.append(('corners', 'Corners', corners_text, parse_corners, CORNERS_TIP, CORNERS_PLACEHOLDER))
    return (*tables, limits)


# ---- results ----
def parameter_study_report(summary):
    """summary 'parameter_study' of a study, None without one."""
    return (summary or {}).get('parameter_study') or None


def parameter_study_info(report) -> tuple:
    """(info line, colour); (NO_PARAMETER_STUDY, '') without a report."""
    if not report:
        return NO_PARAMETER_STUDY, ''
    counts = report['counts']
    complete = counts['completed'] == counts['runs'] and not report['partial']
    method = METHOD_LABELS.get(report['method'], report['method'])
    seed = '' if report['seed'] is None else f", seed {report['seed']}"
    return f"{method}{seed}: {report['message']}.", CONVERGED_COLOR if complete else NOT_CONVERGED_COLOR


def statistics_rows(report, units=None) -> list:
    """STATISTICS_COLUMNS rows, one per derived value (units: {name: unit}); the yield of all limits together last."""
    if not report:
        return []
    yields = report['yield'] or {'results': {}}
    rows = []
    for name, record in report['statistics'].items():
        percentiles = record.get('percentiles') or {}
        limit = yields['results'].get(name)
        unit = (units or {}).get(name)
        rows.append([f'{name} ({unit})' if unit else name, str(record['n']),
                     *(table_number(record.get(key)) for key in ('mean', 'std', 'standard_error', 'min')),
                     *(table_number(percentiles.get(key)) for key in ('5', '50')), table_number(percentiles.get('95')),
                     table_number(record.get('max')),
                     '' if limit is None else f"{table_number(limit['lower']) or 'none'} .. "
                                              f"{table_number(limit['upper']) or 'none'}",
                     '' if limit is None else yield_text(limit)])
    if len(yields['results']) > 1:
        rows.append(['All limits together', *[''] * 10, yield_text(yields['all'])])
    return rows


def sensitivity_rows(report) -> list:
    """SENSITIVITY_COLUMNS rows, the strongest parameter of each result first; one row with the reason where the fit is
    not determined."""
    rows = []
    for name, record in ((report or {}).get('sensitivity') or {}).items():
        if record['coefficients'] is None:
            rows.append([name, '', record['note'], '', '', ''])
            continue
        for parameter, entry in sorted(record['coefficients'].items(), key=lambda item: -abs(item[1]['standardised'])):
            rows.append([name, parameter, table_number(entry['standardised'], 3),
                         table_number(entry['standard_error'], 2), table_number(entry['slope']),
                         table_number(record['r_squared'], 4)])
    return rows


def unused_run_rows(report) -> list:
    """UNUSED_COLUMNS rows of the failed and not converged runs (the first _MAX_UNUSED_ROWS)."""
    if not report:
        return []
    table = report['table']
    runs = zip(table['label'], table['status'], table['message'])
    rows = [[label, status.replace('_', ' '), message] for label, status, message in runs if status != 'completed']
    if len(rows) > _MAX_UNUSED_ROWS:
        more = len(rows) - _MAX_UNUSED_ROWS
        rows = [*rows[:_MAX_UNUSED_ROWS], [f"and {count_text(more, 'more run')}", '', 'see parameter_study.csv']]
    return rows


def parameter_study_plots(report, units=None, temperatures=(), spec=None) -> list:
    """[(name, xy)] (units {derived value: unit} and temperatures of model.derived_units): the histogram of every derived
    value, then every derived value against every parameter; of the run's spec with a sweep in every run also the curves
    over the sweep."""
    if not report:
        return []
    results, parameters = list(report['statistics']), list(report['names'])
    sampled = report['seed'] is not None
    units = units or {}
    plots = ([(f'Spread of {name}', histogram_xy(report, name, units.get(name, ''))) for name in results]
             if sampled else [])
    for name in results:
        for parameter in parameters:
            xy = scatter_xy(report, name, parameter, units.get(name, ''))
            if xy is not None and name in temperatures:
                xy['temperatures'] = tuple(xy['series'])
            plots.append((f'{name} over {parameter}', xy))
    plots += [(f'{name} over {parameter}', xy) for name, parameter, xy in study_sweep_plots(spec, report, units)]
    return [(name, xy) for name, xy in plots if xy is not None]
