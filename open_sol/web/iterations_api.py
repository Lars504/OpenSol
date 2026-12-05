"""Iterations routes of the browser GUI (the Results tab 'Iterations'): the worker's core.iteration_log of the running
or last build / run job as plot groups (app_state.results_iterations: titles, legends, readings), every curve packed
into one float64 array per reply.

  GET  /api/iterations   {available, message, intro, running, run, version, generation, groups: [group], data,
                         series_style (results_iterations.SERIES_STYLE: OSPlot series keys per curve role)}:
                         data = one float64 array reference holding every curve; a group's curves name their slices
                         [offset, count] of it. group = {key, title, method, quantity, plotted, y_label, x_label, x_unit, log_y,
                         tolerance, tolerance_text, status, reading, version, latest {name, x, y}, previous {name, x,
                         y} | null, per_solve {title, x_label, y_label, tip, x, y} | null}. available false (with
                         message) without a run of the current model or before any solver reported.
SSE (worker_pump): iterations {run, version, current} at most every WorkerJobs ITERATIONS_PERIOD_S while the log
changes; the page reads this route then, one request in flight, only while the tab is shown (and once per run to show
the tab)."""
import numpy as np

from ..app_state.results_iterations import (ITERATIONS_EMPTY, ITERATIONS_INTRO, ITERATIONS_NONE, ITERATIONS_STALE,
                                            ITERATIONS_WAITING, SERIES_STYLE, iteration_groups)

LIVE_POINTS = 1000   # points per curve in a reply (the log keeps more; a plot is at most ~1000 px wide)


def register(app):
    app.route('GET', '/api/iterations', lambda app_, req: _get_iterations(app_), exact=True)
    if 'iterations.js' not in app.static_scripts:
        app.static_scripts.append('iterations.js')


def _get_iterations(app) -> dict:
    with app.doc_lock:
        pump = app.pump
        bridge = app.results_bridge()
        spec = bridge.results_spec if bridge.results_spec is not None else app.document.spec.copy()
        current, generation, running = pump.iterations_current, app.document_generation, pump.busy
        snapshot = pump.iteration_snapshot(LIVE_POINTS)
    reply = {'available': False, 'message': '', 'intro': ITERATIONS_INTRO, 'running': running,
             'run': snapshot['run'], 'version': snapshot['version'], 'generation': generation, 'groups': [],
             'data': None, 'series_style': SERIES_STYLE}
    if not current:
        reply['message'] = ITERATIONS_STALE
        return reply
    if snapshot['run'] == 0:
        reply['message'] = ITERATIONS_NONE
        return reply
    groups = iteration_groups(snapshot, spec, app.registry)
    if not groups:
        reply['message'] = ITERATIONS_WAITING if running else ITERATIONS_EMPTY
        return reply
    packed = []
    size = 0

    def slot(values):
        nonlocal size
        packed.append(np.asarray(values, dtype=np.float64))
        size += len(values)
        return [size - len(values), len(values)]

    for group in groups:
        for name in ('latest', 'previous', 'per_solve'):
            curve = group[name]
            if curve is not None:
                curve['x'], curve['y'] = slot(curve['x']), slot(curve['y'])
    reply.update(available=True, groups=groups,
                 data=app.arrays.put(np.concatenate(packed) if packed else np.zeros(0)))   # an array reference
    return reply
