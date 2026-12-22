"""App over a model (ModelSpec.app, an AppSpec): validation of its inputs and outputs, the input values of one run
(defaults, range checks), the spec of that run and the input grid of an HTML app page. CPU only and GUI-thread safe
(module level: model expressions / schema / spec only); the outputs of a finished run are read on the worker by
model.app_outputs; the layout tree and the input controls live in model.app_layout. Front ends: api.run_app /
api.app_page, `python -m open_sol app`, gui.app_form."""
import itertools
import math
import numbers

import numpy as np

from .app_layout import (app_layout, discrete_values, input_control, input_widget, layout_plain, layout_problems,
                         snap_choice, widget_problems)
from .expressions import ExpressionError, evaluate_parameters, evaluate_scalar, is_identifier
from .schema import Issue
from .spec import AppInputSpec, AppOutputSpec

APP_OUTPUT_KINDS = ('value', 'field', 'curve')   # AppOutputSpec.kind
MAX_GRID_RUNS = 64          # runs of one app page (product of the grid points of every input)
DEFAULT_GRID_POINTS = 5     # grid points per input of an app page
_PATH = ('app',)            # validation node path


def require_app(spec):
    """spec.app; ValueError when the model declares none."""
    if spec.app is None:
        raise ValueError("the model declares no app: add an 'app' object with inputs and outputs (describe: "
                         'ModelSpec.app)')
    return spec.app


def app_title(spec) -> str:
    """AppSpec.title, else the model title, else 'open_sol app'."""
    return (spec.app.title if spec.app is not None and spec.app.title else spec.title) or 'open_sol app'


def input_label(app_input) -> str:
    return app_input.label or app_input.parameter


def output_label(output) -> str:
    return output.label or output.name


def _number(value) -> bool:
    return (isinstance(value, numbers.Real) and not isinstance(value, bool)) and math.isfinite(float(value))


# ---- validation ----
def app_issues(spec, registry, parameters) -> list:
    """Issues of spec.app at path ('app',) ([] without one); parameters: the evaluated parameters (failing ones absent,
    reported by the parameter check)."""
    app = spec.app
    if app is None:
        return []
    issues = []

    def error(message):
        issues.append(Issue('error', _PATH, message))

    if not app.inputs and not app.outputs:
        issues.append(Issue('warning', _PATH, 'the app declares no inputs and no outputs'))
    seen = set()
    for index, app_input in enumerate(app.inputs):
        if not isinstance(app_input, AppInputSpec):
            error(f'input {index + 1}: expected an AppInputSpec, got {type(app_input).__name__}')
            continue
        name = app_input.parameter
        where = f"input {index + 1} ({name!r})"
        if name in seen:
            error(f'{where}: parameter {name!r} is already an input')
            continue
        seen.add(name)
        if not any(parameter.name == name for parameter in spec.parameters):
            known = ', '.join(parameter.name for parameter in spec.parameters) or 'none'
            error(f'{where}: no parameter {name!r}; parameters: {known}')
            continue
        bounds = {}
        for key in ('min', 'max', 'step'):
            value = getattr(app_input, key)
            if value is None:
                continue
            if not _number(value):
                error(f'{where}: {key} must be a finite number or null, got {value!r}')
            else:
                bounds[key] = float(value)
        if 'min' in bounds and 'max' in bounds and not bounds['min'] < bounds['max']:
            error(f"{where}: min {bounds['min']:g} must be below max {bounds['max']:g}")
        if 'step' in bounds and bounds['step'] <= 0.0:
            error(f"{where}: step must be > 0, got {bounds['step']:g}")
        default = parameters.get(name)
        if default is not None and not _in_range(app_input, default):
            issues.append(Issue('warning', _PATH, f'{where}: the default {default:g} (the parameter value) lies '
                                                  f'outside {_range_text(app_input)}'))
        for level, text in widget_problems(app_input, None if default is None else float(default)):
            issues.append(Issue(level, _PATH, f'{where}: {text}'))
    if app.inputs and spec.study.sweep is not None:
        issues.append(Issue('info', _PATH, 'app runs drop the study sweep (each run solves the model once at the '
                                           'input values)'))
    if app.inputs and spec.study.parameter_study is not None:
        issues.append(Issue('info', _PATH, 'app runs drop the parameter study (each run solves the model once at the '
                                           'input values)'))
    names = set()
    for index, output in enumerate(app.outputs):
        if not isinstance(output, AppOutputSpec):
            error(f'output {index + 1}: expected an AppOutputSpec, got {type(output).__name__}')
            continue
        where = f"output '{output.name}'"
        if not is_identifier(output.name):
            error(f'output {index + 1}: name {output.name!r} must be an identifier')
        elif output.name in names:
            error(f'{where}: the name is already used by another output')
        names.add(output.name)
        if output.kind not in APP_OUTPUT_KINDS:
            error(f"{where}: kind {output.kind!r} must be one of {', '.join(APP_OUTPUT_KINDS)}")
            continue
        problem = _source_problem(spec, registry, output)
        if problem:
            error(f'{where}: {problem}')
    if app.layout is not None and not isinstance(app.layout, list):
        error(f'layout must be a list of layout items or null, got {type(app.layout).__name__}')
    else:
        issues.extend(Issue(level, _PATH, text) for level, text in layout_problems(app))
    return issues


def _range_text(app_input) -> str:
    """'[min, max]' of an input, -inf / inf for missing bounds."""
    low = f'{float(app_input.min):g}' if _number(app_input.min) else '-inf'
    high = f'{float(app_input.max):g}' if _number(app_input.max) else 'inf'
    return f'[{low}, {high}]'


def _source_problem(spec, registry, output) -> str:
    """Why the output's source does not resolve ('' when it does or when its physics type is unknown: the physics
    check reports that)."""
    source = output.source
    if not isinstance(source, str) or not source:
        return 'give a source'
    if output.kind == 'value':
        if any(derived.name == source for derived in spec.derived_values):
            return ''
        known = ', '.join(derived.name for derived in spec.derived_values) or 'none'
        return f'no derived value {source!r}; derived values: {known}'
    if output.kind == 'curve' and '.' not in source:
        if any(curve.name == source for curve in spec.derived_curves):
            return ''
        known = ', '.join(curve.name for curve in spec.derived_curves) or 'none'
        return f"no derived curve {source!r} (or give 'physics.feature'); derived curves: {known}"
    physics_name, _, rest = source.partition('.')
    physics_spec = next((physics for physics in spec.physics if physics.name == physics_name), None)
    if physics_spec is None or not rest or '.' in rest:
        known = ', '.join(physics.name for physics in spec.physics) or 'none'
        what = 'physics.component' if output.kind == 'field' else 'physics.feature'
        return f"source {source!r} must be '{what}' of a physics; physics: {known}"
    try:
        physics_type = registry.physics_type(physics_spec.type)
    except KeyError:
        return ''
    if output.kind == 'field':
        names = [info.name for info in physics_type.output_fields]
        if rest in names:
            return ''
        return f"physics '{physics_name}' has no output field {rest!r}; output fields: {', '.join(names) or 'none'}"
    feature = next((item for item in physics_spec.features if item.name == rest), None)
    if feature is None:
        known = ', '.join(item.name for item in physics_spec.features) or 'none'
        return f"physics '{physics_name}' has no feature {rest!r}; features: {known}"
    if not feature.enabled:
        return f"feature '{source}' is disabled"
    try:
        feature_type = physics_type.feature_type(feature.type)
    except KeyError:
        return ''
    if feature_type.result_kind is None:
        return f"feature '{source}' ({feature.type}) produces no result to plot"
    return ''


# ---- input values and run specs ----
def _in_range(app_input, value) -> bool:
    low = float(app_input.min) if _number(app_input.min) else -math.inf
    high = float(app_input.max) if _number(app_input.max) else math.inf
    return low <= value <= high


def app_defaults(spec) -> dict:
    """{parameter: value} of every app input: its parameter's evaluated value (ValueError when the parameters fail)."""
    app = require_app(spec)
    try:
        values = evaluate_parameters(spec.parameters)
    except ExpressionError as exc:
        raise ValueError(f'the model parameters do not evaluate: {exc}') from None
    return {app_input.parameter: float(values[app_input.parameter]) for app_input in app.inputs}


def app_values(spec, values=None) -> dict:
    """{parameter: float} of one app run: the defaults (app_defaults) updated by values {parameter: number or
    expression of the model parameters}; ValueError for a name that is no app input, a value that does not evaluate
    to a finite number, or one outside the input's [min, max]."""
    app = require_app(spec)
    result = app_defaults(spec)
    if not values:
        return result
    inputs = {app_input.parameter: app_input for app_input in app.inputs}
    base = evaluate_parameters(spec.parameters)
    for name, value in values.items():
        if name not in inputs:
            raise ValueError(f"{name!r} is not an app input; inputs: {', '.join(inputs) or 'none'}")
        try:
            number = evaluate_scalar(value, base)
        except ExpressionError as exc:
            raise ValueError(f'app input {name}: {exc}') from None
        app_input = inputs[name]
        if not _in_range(app_input, number):
            raise ValueError(f'app input {name} = {number:g} lies outside {_range_text(app_input)}')
        result[name] = snap_choice(app_input, number)   # combo / checkbox: one of its values
    return result


def app_run_spec(spec, values=None):
    """Copy of spec for one app run: each input parameter's expression replaced by its number (app_values; parameters
    depending on it follow) and the study sweep and parameter study removed."""
    checked = app_values(spec, values)
    run = spec.copy()
    for parameter in run.parameters:
        if parameter.name in checked:
            parameter.expression = checked[parameter.name]
    run.study.sweep = run.study.parameter_study = None
    return run


def input_step(app_input, default) -> float:
    """GUI spin-box step (AppInputSpec.step)."""
    if _number(app_input.step):
        return float(app_input.step)
    if _number(app_input.min) and _number(app_input.max):
        return (float(app_input.max) - float(app_input.min)) / 100.0
    return abs(default) / 100.0 if default != 0.0 else 1.0


def app_grid(spec, points=DEFAULT_GRID_POINTS):
    """({parameter: [grid values]}, [values dict per run]) of an app page: `points` evenly spaced values over [min, max]
    of every slider / number input (each needs both bounds; points >= 2), every value of a combo / checkbox input;
    runs = their product in input order (the last input varies fastest); ValueError beyond MAX_GRID_RUNS runs, for an
    invalid layout or input control (before any run)."""
    app = require_app(spec)
    if isinstance(points, bool) or not isinstance(points, numbers.Integral) or points < 2:
        raise ValueError(f'grid points per input must be an integer >= 2, got {points!r}')
    app_layout(app)
    defaults = app_defaults(spec)
    axes = {}
    for app_input in app.inputs:
        input_control(app_input, defaults[app_input.parameter])
        values = discrete_values(app_input)
        if values is not None:
            axes[app_input.parameter] = values
            continue
        if not (_number(app_input.min) and _number(app_input.max)):
            raise ValueError(f"app input {app_input.parameter}: an app page needs both min and max (its slider grid)")
        axes[app_input.parameter] = [float(value) for value in
                                     np.linspace(float(app_input.min), float(app_input.max), int(points))]
    n_runs = math.prod(len(values) for values in axes.values())
    if n_runs > MAX_GRID_RUNS:
        raise ValueError(f'{n_runs} runs for {len(axes)} inputs x {points} points: more than {MAX_GRID_RUNS}; give '
                         'fewer points or fewer inputs')
    runs = [dict(zip(axes, combination)) for combination in itertools.product(*axes.values())]
    return axes, runs


def app_page_data(spec, axes, runs, markdown) -> dict:
    """The page dict of viz.app_page.write_app_page: axes from app_grid, runs the page runs in grid order, markdown:
    callable text -> safe HTML for the layout's markdown blocks (app_state.markdown_html). 'layout' is None for the
    flat app, else model.app_layout.layout_plain (ValueError for an invalid layout or input control)."""
    app = require_app(spec)
    defaults = app_defaults(spec)
    layout = app_layout(app)
    inputs = []
    for item in app.inputs:
        input_control(item, defaults[item.parameter])
        values = axes[item.parameter]
        labels = None
        if input_widget(item) == 'combo':
            labels = list(item.choice_labels) or [f'{value:g}' for value in values]
        inputs.append({'parameter': item.parameter, 'label': input_label(item), 'unit': item.unit,
                       'description': item.description, 'widget': input_widget(item), 'labels': labels,
                       'values': values, 'start': _nearest(values, defaults[item.parameter])})
    return {'title': app_title(spec), 'description': app.description, 'inputs': inputs,
            'outputs': [{'name': output.name, 'kind': output.kind, 'label': output_label(output), 'unit': output.unit}
                        for output in app.outputs],
            'layout': None if layout is None else layout_plain(layout, markdown),
            'runs': list(runs)}


def _nearest(values, target):
    """Index of the grid value nearest target (0 for a non-finite target)."""
    return min(range(len(values)), key=lambda index: abs(values[index] - target)) if math.isfinite(target) else 0
