"""Outputs of one app run (ModelSpec.app) read from a live session: the value outputs (derived values, with their
reference) and the PNG images of the field and curve outputs (viz.result_plots), returned as a JSON-able host dict.
Runs where the session lives (worker thread: gui.app_form through WorkerBridge.call; api.run_app on the calling
thread); one path for every front end."""
import math
from pathlib import Path

from ..viz.result_plots import save_field_figure, save_result_figure
from .analytic import derived_curve_plots, derived_references, split_key
from .app import output_label, require_app

_OUTPUT_ERRORS = (ValueError, KeyError, TypeError, RuntimeError)   # one failing output must not cost the others


def collect_app_outputs(session, directory, spec=None) -> dict:
    """{'values': {name: {'label', 'unit', 'value', 'reference'}}, 'images': {name: {'label', 'path'}}, 'errors':
    {name: message}, 'parameters': {name: value}} of the app outputs of spec (default session.spec, the run spec) in
    AppSpec order; images are written as <directory>/<name>.png. A value that fails is NaN with an error entry, an
    image that fails is left out with one; the caller reports errors (the CLI exits 1)."""
    spec = session.spec if spec is None else spec
    app = require_app(spec)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parameters = dict(session.parameters)
    collected = {'values': {}, 'images': {}, 'errors': {}, 'parameters': parameters}
    value_outputs = [output for output in app.outputs if output.kind == 'value']
    if value_outputs:
        derived = session.derived_values()   # NaN (and a logged warning) for entries that fail
        references, _errors, messages = derived_references(spec.derived_values, parameters, derived)
        for output in value_outputs:
            value = float(derived.get(output.source, math.nan))
            reference = references.get(output.source)
            collected['values'][output.name] = {'label': output_label(output), 'unit': output.unit, 'value': value,
                                                'reference': None if reference is None else float(reference)}
            if not math.isfinite(value):
                collected['errors'][output.name] = (f"derived value '{output.source}' did not evaluate (see the run "
                                                    'log)')
        for message in messages:
            collected['errors'].setdefault('references', message)
    several_meshes = len(spec.used_meshes()) > 1
    curve_fetches = {}

    def fetch(key):   # each feature result fetched once for every derived curve output
        if key not in curve_fetches:
            curve_fetches[key] = session.feature_result(*split_key(key))
        return curve_fetches[key]

    for output in app.outputs:
        if output.kind == 'value':
            continue
        path = directory / f'{output.name}.png'
        try:
            if output.kind == 'field':
                physics, component = split_key(output.source, 'physics.component')
                save_field_figure(session.field(component, physics=physics), path, title=output.label,
                                  show_mesh=several_meshes)
            elif '.' in output.source:
                save_result_figure(fetch(output.source), path, title=output.label or output.source)
            else:
                curve = spec.derived_curve(output.source)
                ((_plot, result, errors),) = derived_curve_plots([curve], fetch, parameters)
                if result is None:
                    raise ValueError(errors.get(curve.name, 'the derived curve did not evaluate'))
                save_result_figure(result, path, title=output.label or curve.label or curve.name)
        except _OUTPUT_ERRORS as exc:
            collected['errors'][output.name] = f'{type(exc).__name__}: {exc}'
            continue
        collected['images'][output.name] = {'label': output_label(output), 'path': str(path)}
    return collected
