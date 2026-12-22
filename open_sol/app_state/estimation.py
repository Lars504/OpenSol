"""Parameter estimation rules (StudySpec.estimation) both GUIs share: the switch-on blocker, the on / off edit, the tree
label and overview, the estimation node form's Params, tips and texts, measured data parsing and the estimation edits
as document.mutate apply functions (gui.estimation_form imports them, web.forms_schema describes its form with them)."""
import itertools
import math
import os
import re

from ..model.analytic import CURVE_RESULT_KINDS, RESULT_SAMPLE_NAMES
from ..model.result_views import count_text
from ..model.schema import Param
from ..model.spec import EstimatedParameterSpec, EstimationCurveSpec, EstimationSpec, EstimationTargetSpec
from .form_text import display_number, format_number

ESTIMATION_METHOD_LABELS = {'least_squares': 'Least squares (finite-difference derivatives)',
                            'nelder_mead': 'Nelder-Mead (no derivatives, for noisy results)'}
ESTIMATION_TIP = ('Adjusts model parameters until the results match measured values and curves (industry-standard '
                  'parameter estimation). Each try is a full build and run of the study; the search ends with a run at '
                  'the best parameters, whose results stay shown.\n\n'
                  'The fitted values, their standard errors and the misfit of every run are in the Estimation tab of '
                  'Results.')


def estimation_blocker(spec) -> str:
    """Why a parameter estimation cannot be switched on for spec (validation's rules), '' when it can."""
    if spec.study.sweep is not None:
        return 'Not available together with a parameter sweep.'
    if spec.study.adaptation is not None:
        return 'Not available together with mesh refinement.'
    if spec.study.parameter_study is not None:
        return 'Not available together with a parameter study.'
    if not spec.parameters:
        return 'Add a parameter first: the estimation adjusts model parameters.'
    return ''


def estimation_toggle(enabled):
    """apply(spec) of the study edit switching StudySpec.estimation on (a new_estimation; ValueError with the
    estimation_blocker reason) or off: the tree menus and the estimation form share it."""
    def apply(spec):
        if not enabled:
            spec.study.estimation = None
        elif spec.study.estimation is None:
            blocker = estimation_blocker(spec)
            if blocker:
                raise ValueError(blocker)
            spec.study.estimation = new_estimation(spec)
    return apply


def estimation_entries(estimation, kind) -> list:
    """The list estimation.<kind> ([] for a malformed value)."""
    items = getattr(estimation, kind, None)
    return items if isinstance(items, list) else []


def estimated_parameter_names(estimation) -> list:
    """Names of the estimated parameters (malformed entries skipped)."""
    return [item.name for item in estimation_entries(estimation, 'parameters')
            if isinstance(item, EstimatedParameterSpec)]


def estimation_overview_text(estimation) -> str:
    """'Estimates k, h from 1 measured value and 1 measured curve; least squares, at most 50 runs.'"""
    names = estimated_parameter_names(estimation)
    method = ESTIMATION_METHOD_LABELS.get(estimation.method, str(estimation.method)).split(' (')[0].lower()
    return (f"Estimates {', '.join(names) or 'no parameter yet'} from "
            f"{count_text(len(estimation_entries(estimation, 'targets')), 'measured value')} and "
            f"{count_text(len(estimation_entries(estimation, 'curves')), 'measured curve')}; {method}, at most "
            f"{estimation.max_evaluations} runs.")


def estimation_tree_label(estimation) -> str:
    """Model tree label of ESTIMATION_NODE: 'Parameter estimation (k, h)'."""
    names = estimated_parameter_names(estimation)
    return f"Parameter estimation ({', '.join(names)})" if names else 'Parameter estimation'


def new_estimation(spec) -> EstimationSpec:
    """EstimationSpec of a newly switched-on estimation: the first parameter, and the first derived value as a measured
    value (its reference, else 0) when there is one."""
    targets = [new_target(spec)] if spec.derived_values else []
    return EstimationSpec(parameters=[EstimatedParameterSpec(name=spec.parameters[0].name)], targets=targets)


def new_target(spec, taken=()):
    """Measured value of the first derived value not in taken (else the first), value = its reference or 0."""
    derived = next((item for item in spec.derived_values if item.name not in taken), spec.derived_values[0])
    return EstimationTargetSpec(derived=derived.name, value=derived.reference if derived.reference is not None else 0.0)


ESTIMATION_INTRO = 'Fit model parameters to measured values or curves.'
DATA_FILE_SUFFIXES = ('.csv', '.txt', '.dat', '.tsv')   # Load measured data file types
ITEM_WORDS = {'parameters': 'parameter', 'targets': 'measured value', 'curves': 'measured curve'}
SETTING_ROWS = {   # EstimationSpec attribute -> (row label, tooltip)
    'method': ('Method', 'How the search picks the next parameters to try.\n\n'
                         '- Least squares: estimates how each result changes with each parameter (one extra run per '
                         'parameter) and steps toward the best fit; fast for smooth results and gives standard '
                         'errors.\n'
                         '- Nelder-Mead: compares runs only, with no derivatives; slower, but robust when the results '
                         'jump a little between nearby parameters (for example a geometry parameter that remeshes).'),
    'max_evaluations': ('Maximum number of runs', 'Study runs the search may use; the final run at the best '
                                                  'parameters comes on top. Reaching it gives a warning.'),
    'diff_step': ('Derivative step (relative)', 'Least squares: relative change of each parameter used to estimate '
                                                'how the results depend on it, for example 0.01 for 1 %. Larger steps '
                                                'average over mesh noise; smaller ones are more exact for smooth '
                                                'results.'),
    'tolerance': ('Tolerance (relative)', 'The search stops when the misfit or the parameters change by less than '
                                          'this, relative to their size.'),
}
PARAMETERS_TIP = ('Model parameters the search adjusts. Each starts at its start value (empty: its value in the '
                   'Parameters node) and stays within its bounds (empty: no bound).')
TARGETS_TIP = ('Measured values of derived values (Result settings > Derived values). The misfit of each is (model - '
                'measured) / uncertainty.')
CURVES_TIP = ('Measured curves compared with a result curve or a derived curve. The model curve is interpolated '
               'linearly onto the measured x, which must lie within the computed range.')
SOURCE_TIP = ('Model curve compared with the data: the name of a derived curve, or "physics.feature:sample" of a '
               'result, for example "heat.probe1:values" (a probe trace versus time) or "em.flux1:power" (a spectrum '
               'versus wavelength).\n\n'
               'The measured x must be in the unit of the curve\'s horizontal axis: time in s, wavelength in m, '
               'otherwise the unit of the result\'s or derived curve\'s x.')
DATA_TIP = ('Measured samples, one per line: "x, y", or "x, y, sigma" with an uncertainty per sample. Commas, tabs '
             'or spaces separate the numbers; lines starting with # are ignored. Load… reads such a text or CSV file '
             '(header lines are skipped).')
PARAMETER_NAME_TIP = 'Model parameter (Parameters node) that the search adjusts.'
TARGET_NAME_TIP = 'Derived value whose computed value is compared with the measured one.'
INITIAL = Param('initial', 'float', None, label='Start value', optional=True,
                 help='Value of the first run (number or expression of parameters); empty = the parameter value',
                 tip='Value of the parameter in the first run: a number or an expression of the other parameters. '
                     'Empty: its value in the Parameters node.')
LOWER = Param('lower', 'float', None, label='Lower bound', optional=True,
               help='Smallest value the search may try; empty = no bound',
               tip='Smallest value the search may try (a number or an expression of parameters). Empty: no bound. '
                   'The start value must lie strictly inside the bounds.')
UPPER = Param('upper', 'float', None, label='Upper bound', optional=True,
               help='Largest value the search may try; empty = no bound',
               tip='Largest value the search may try (a number or an expression of parameters). Empty: no bound. '
                   'The start value must lie strictly inside the bounds.')
TARGET_VALUE = Param('value', 'float', None, label='Measured value',
                      help='Measured value of the derived value (number or expression of parameters)',
                      tip='Measured value of the derived value, in its unit: a number or an expression of parameters.')
TARGET_SIGMA = Param('sigma', 'float', None, label='Uncertainty (sigma)', optional=True, min=0.0, min_exclusive=True,
                      help='Standard deviation of the measured value; empty = |measured value| (a relative misfit)',
                      tip='Uncertainty (one standard deviation) of the measured value, in its unit. It weights this '
                          'value against the others and sets the standard errors of the fit.\n\n'
                          'Empty: the size of the measured value, so the misfit is relative.')
CURVE_SIGMA = Param('sigma', 'float', None, label='Uncertainty (sigma)', optional=True, min=0.0, min_exclusive=True,
                     help='Standard deviation of every sample; empty = the RMS of the measured y',
                     tip='Uncertainty (one standard deviation) of every measured y, in its unit. A third data column '
                         'gives one per sample instead.\n\n'
                         'Empty: the RMS of the measured y, so the misfit is relative to the size of the curve.')


# ---- estimation node form helpers ----
def curve_source_entries(document) -> list:
    """[(source, description)] a measured curve can be compared with: the derived curves, then the samples of the
    feature results ('physics.feature:' alone for xy / table results, whose sample names come from the result)."""
    entries = [(curve.name, f'derived curve {curve.name}') for curve in document.spec.derived_curves]
    for key, kind in document.result_features(CURVE_RESULT_KINDS):
        abscissa, sample_names = RESULT_SAMPLE_NAMES[kind]
        if sample_names is None:
            entries.append((f'{key}:', f"{key}: followed by a {'series' if kind == 'xy' else 'column'} name"))
        else:
            entries.extend((f'{key}:{sample}', f'{key}:{sample} versus {abscissa}')
                           for sample in sample_names if sample != abscissa)
    return entries


def new_estimation_item(spec, kind, sources=()):
    """New entry of estimation.<kind> ('parameters' | 'targets' | 'curves'); ValueError when nothing fits.
    sources: curve_source_entries values (the first complete one becomes a new curve's source)."""
    estimation = spec.study.estimation
    if kind == 'parameters':
        listed = set(estimated_parameter_names(estimation))
        free = [parameter.name for parameter in spec.parameters if parameter.name not in listed]
        if not free:
            raise ValueError('every model parameter is estimated already; add a parameter first')
        return EstimatedParameterSpec(name=free[0])
    if kind == 'targets':
        if not spec.derived_values:
            raise ValueError('add a derived value first (Result settings > Derived values)')
        return new_target(spec, {item.derived for item in estimation_entries(estimation, 'targets')
                                  if isinstance(item, EstimationTargetSpec)})
    source = next((value for value in sources if not value.endswith(':')), next(iter(sources), ''))
    return EstimationCurveSpec(source=source)


def estimation_item(spec, kind, index):
    """estimation.<kind>[index]; KeyError when the study has no estimation or no such entry (forms then rebuild)."""
    estimation = spec.study.estimation
    items = estimation_entries(estimation, kind) if estimation is not None else []
    if not 0 <= index < len(items):
        raise KeyError(f'the parameter estimation has no {ITEM_WORDS[kind]} {index + 1}')
    return items[index]


def study_estimation(spec):
    """spec.study.estimation; KeyError when the study has none."""
    if spec.study.estimation is None:
        raise KeyError('the study has no parameter estimation')
    return spec.study.estimation


def measured_data_text(x, y, sigma=None) -> str:
    """Editor text of measured samples: 'x, y' per line, 'x, y, sigma' with a per-sample sigma list."""
    columns = [x if isinstance(x, list) else [], y if isinstance(y, list) else []]
    if isinstance(sigma, list):
        columns.append(sigma)
    return '\n'.join(', '.join('' if value is None else format_number(value) if isinstance(value, (int, float))
                               else str(value) for value in row)
                     for row in itertools.zip_longest(*columns))


def parse_measured_data(text) -> tuple:
    """((x, y, sigma list or None), None) of measured-sample text (2 or 3 plain numbers per line; '#' lines and blank
    lines skipped), or (None, problem)."""
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        parts = [part for part in re.split(r'[,;\s]+', stripped) if part]
        try:
            values = [float(part) for part in parts]
        except ValueError:
            return None, f'line {number}: expected plain numbers "x, y" or "x, y, sigma"'
        if not all(math.isfinite(value) for value in values):
            return None, f'line {number}: a value is not finite'
        if len(values) not in (2, 3):
            return None, f'line {number}: expected 2 or 3 numbers, got {len(values)}'
        rows.append(values)
    if len({len(row) for row in rows}) > 1:
        return None, 'every line needs the same number of columns (x, y or x, y, sigma)'
    sigma = [row[2] for row in rows] if rows and len(rows[0]) == 3 else None
    if sigma is not None and not all(value > 0.0 for value in sigma):
        return None, 'every sigma must be > 0'
    return ([row[0] for row in rows], [row[1] for row in rows], sigma), None


def read_measured_data(path) -> tuple:
    """(x, y, sigma list or None) of a text / CSV file: its lines of 2 or 3 numbers (headers and other lines are
    skipped); ValueError when none or when the column counts differ."""
    with open(path, encoding='utf-8-sig', errors='replace') as handle:
        lines = handle.read().splitlines()
    kept = []
    for line in lines:
        value, problem = parse_measured_data(line)
        if problem is None and value[0]:   # a line of numbers (blank, comment and header lines skipped)
            kept.append(line)
    name = os.path.basename(path)
    if not kept:
        raise ValueError(f'{name}: no line of 2 or 3 numbers (x, y or x, y, sigma)')
    value, problem = parse_measured_data('\n'.join(kept))
    if problem is not None:
        raise ValueError(f'{name}: {problem}')
    return value


ESTIMATION_FORM_INTRO = (f'{ESTIMATION_INTRO} Each try builds and runs the study; Results > Estimation shows the '
                         'fitted values, their standard errors and the misfit of every run.')
LOAD_DATA_TIP = ('Read the measured samples from a text or CSV file: the lines of 2 (x, y) or 3 (x, y, sigma) numbers; '
                 'header lines are skipped.')
NO_DERIVED_VALUE_HINT = ('Add a derived value first (Result settings > Derived values): a measured value is compared '
                         'with one.')
NO_CURVE_SOURCE_HINT = ('No result curve in the model yet: add a probe, flux monitor or other curve result, or a derived '
                        'curve.')
EDIT_ESTIMATION_TIP = ('Measured values and curves, estimated parameters and search settings (the Parameter estimation '
                       'node under Study)')
REMOVE_ESTIMATION_TIP = 'Run the study once again, without fitting (Undo brings the estimation back)'
MAX_ESTIMATION_RUNS = 100_000   # 'Maximum number of runs' range: 1 .. this
ESTIMATION_REBUILDING_SETTINGS = frozenset({'method'})   # the method shows / hides the derivative step


def measured_data_info(value) -> str:
    """'n samples[, each with its own sigma]' of parsed measured data."""
    return count_text(len(value[0]), 'sample') + (', each with its own sigma' if value[2] is not None else '')


def estimation_setting_rows(estimation) -> list:
    """EstimationSpec attributes shown in the Search group (Nelder-Mead takes no derivatives: no step row)."""
    return [attribute for attribute in SETTING_ROWS
            if attribute != 'diff_step' or estimation.method == 'least_squares']


def initial_placeholder(parameters, name) -> str:
    value = parameters.get(name)
    return 'model value' if value is None else f'model value ({display_number(value)})'


def curve_sigma_state(curve) -> tuple:
    """(shown value, enabled, placeholder) of a measured curve's common sigma (a per-sample list disables it)."""
    per_sample = isinstance(curve.sigma, list)
    return (None if per_sample else curve.sigma, not per_sample,
            'per sample: third data column' if per_sample else 'RMS of the measured y')


# ---- edits: apply(spec) functions of document.mutate (section 'study') ----
def estimation_setting_edit(attribute, value):
    """(apply, label) setting one EstimationSpec search setting."""
    if attribute not in SETTING_ROWS:
        raise ValueError(f'unknown estimation setting {attribute!r}')

    def apply(spec):
        setattr(study_estimation(spec), attribute, value)
    return apply, f'Set estimation {SETTING_ROWS[attribute][0].lower()}'


def estimation_value_edit(kind, index, attribute, value):
    """(apply, label) setting one field of estimation.<kind>[index]."""
    def apply(spec):
        setattr(estimation_item(spec, kind, index), attribute, value)
    return apply, f'Set estimation {ITEM_WORDS[kind]} {index + 1} {attribute}'


def curve_data_edit(index, value):
    """(apply, label) storing measured samples (x, y, sigma list or None); a list sigma is replaced, or dropped
    without one."""
    x, y, sigma = value

    def apply(spec):
        curve = estimation_item(spec, 'curves', index)
        curve.x, curve.y = list(x), list(y)
        if sigma is not None:
            curve.sigma = list(sigma)
        elif isinstance(curve.sigma, list):
            curve.sigma = None
    return apply, f'Set estimation measured curve {index + 1} data'


def add_estimation_item_edit(document, kind):
    """(apply, label) appending a new estimation.<kind> entry (reads the curve sources now, outside the mutate)."""
    sources = [value for value, _ in curve_source_entries(document)] if kind == 'curves' else ()

    def apply(spec):
        study_estimation(spec)
        getattr(spec.study.estimation, kind).append(new_estimation_item(spec, kind, sources))
    return apply, f'Add estimation {ITEM_WORDS[kind]}'


def remove_estimation_item_edit(kind, index):
    def apply(spec):
        estimation_item(spec, kind, index)
        del getattr(spec.study.estimation, kind)[index]
    return apply, f'Remove estimation {ITEM_WORDS[kind]} {index + 1}'
