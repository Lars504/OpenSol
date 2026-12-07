"""Apps over a model (ModelSpec.app; model.app): run_app solves the model once at the app input values and collects
the app outputs (model.app_outputs) into app_result.json and app/<name>.png beside the run's files; app_page runs the
input grid (model.app.app_grid) and writes one self-contained HTML page (viz.app_page). GPU on the calling thread,
like run (never next to a GUI BackendWorker in one process)."""
import base64
import json
import math
from pathlib import Path

from ..io.results_io import json_safe
from ..model.app import (DEFAULT_GRID_POINTS, app_defaults, app_grid, app_run_spec, app_title, app_values,
                         input_label, output_label, require_app)
from ..model.app_outputs import collect_app_outputs
from ..viz.app_page import write_app_page
from .common import _as_spec
from .run_pipeline import run

APP_RESULT_FILE = 'app_result.json'
APP_IMAGE_FOLDER = 'app'


def run_app(model, out_dir, values=None, progress=None, backend=None, max_wall_time=None) -> dict:
    """Run the app of model (ModelSpec, dict or model file path) once: values {parameter: number or expression} over
    the input defaults (model.app.app_values: ValueError for a name that is no input or a value out of range), the run
    directory out_dir (summary.json, log.txt, model.json of the run spec; no arrays), the images in out_dir/app and
    app_result.json = the returned record {'title', 'status', 'message', 'inputs', 'values', 'images', 'errors',
    'out_dir'} (images: {name: {'label', 'path'}}; errors: per output, plus 'run' for a run that did not complete)."""
    spec = _as_spec(model)
    require_app(spec)
    inputs = app_values(spec, values)
    out_dir = Path(out_dir)
    results = run(app_run_spec(spec, inputs), out_dir=out_dir, progress=progress, backend=backend,
                  max_wall_time=max_wall_time, save_arrays=False, snapshots=False)
    try:
        record = _run_record(spec, inputs, results, out_dir / APP_IMAGE_FOLDER)
    finally:
        results.close(copy_to_host=False)
    record['out_dir'] = str(out_dir)
    (out_dir / APP_RESULT_FILE).write_text(json.dumps(json_safe(record), indent=1), encoding='utf-8')
    return record


def _run_record(spec, inputs, results, image_dir):
    """App record of one finished api.run (status other than 'completed' or 'partial': no outputs, the run's
    message under errors['run'])."""
    summary = results.summary()
    record = {'title': app_title(spec), 'status': results.status, 'message': summary.get('message') or '',
              'inputs': dict(inputs), 'values': {}, 'images': {}, 'errors': {}}
    if results.status not in ('completed', 'partial') or results.session is None:
        record['errors']['run'] = (f"the run ended {results.status}"
                                   + (f": {record['message']}" if record['message'] else '') + ' (see log.txt)')
        return record
    collected = collect_app_outputs(results.session, image_dir)
    record.update(values=collected['values'], images=collected['images'], errors=collected['errors'])
    return record


def app_page(model, path, points=DEFAULT_GRID_POINTS, out_dir=None, progress=None, backend=None,
             max_wall_time=None) -> dict:
    """Run the app of model over its input grid (points per input over [min, max]; at most model.app.MAX_GRID_RUNS
    runs) and write the self-contained HTML page at path (viz.app_page): sliders over the grid, the value outputs and
    images of each run. out_dir: the run directories (run_<k>, k in grid order; default <path stem>_runs beside the
    page). max_wall_time limits each run; progress: callable(text) told each run's inputs before it starts. Returns {'path', 'runs': [app records of run_app], 'n_failed'}."""
    spec = _as_spec(model)
    app = require_app(spec)
    axes, grid = app_grid(spec, points)
    path = Path(path)
    out_dir = Path(out_dir) if out_dir is not None else path.with_name(f'{path.stem}_runs')
    records = []
    for index, values in enumerate(grid):
        if progress is not None:
            progress(f"app run {index + 1}/{len(grid)}: "
                     + ', '.join(f'{name} = {value:.6g}' for name, value in values.items()))
        records.append(run_app(spec, out_dir / f'run_{index}', values, backend=backend, max_wall_time=max_wall_time))
    defaults = app_defaults(spec)
    page = {'title': app_title(spec), 'description': app.description,
            'inputs': [{'parameter': item.parameter, 'label': input_label(item), 'unit': item.unit,
                        'description': item.description, 'values': axes[item.parameter],
                        'start': _nearest(axes[item.parameter], defaults[item.parameter])} for item in app.inputs],
            'outputs': [{'name': output.name, 'kind': output.kind, 'label': output_label(output), 'unit': output.unit}
                        for output in app.outputs],
            'runs': [_page_run(record) for record in records]}
    written = write_app_page(path, page)
    n_failed = sum(1 for record in records if record['errors'])
    return {'path': written, 'runs': records, 'n_failed': n_failed}


def _nearest(values, target):
    return min(range(len(values)), key=lambda index: abs(values[index] - target)) if math.isfinite(target) else 0


def _page_run(record):
    """One run of the page data: its values, errors and images as base64 PNG text."""
    images = {name: base64.b64encode(Path(entry['path']).read_bytes()).decode('ascii')
              for name, entry in record['images'].items()}
    return {'status': record['status'], 'message': record['message'], 'values': record['values'], 'images': images,
            'errors': record['errors']}
