"""Element mesh store and model estimates for the browser (the mesh form's estimate texts; the shared
app_state.mesh_store.ElementMeshStore that gui.mesh_preview wraps for Qt).

Routes (register):
  GET  /api/estimates          estimates_json(document): every mesh's estimate (and its colour), the memory estimate
                               against the budgets (bars, per mesh / physics / owner), the memory verdict and the
                               'Override memory warning' state, the run-time estimates. Plain JSON (no arrays);
                               every number shown comes as text (mesh `texts`, `*_text`: format_quantity /
                               format_bytes), mesh.js formats nothing.
  POST /api/mesh/build         {mesh: name ('' / missing = the default mesh)}: the mesh form's Build mesh (a preview
                               on the worker, logged) -> {refusal: '' when started}
  GET  /api/mesh/status        ?mesh=: the mesh form's Build mesh status line -> {mesh, element, pending, text}
  POST /api/mesh/memory_override {on: bool} -> {on}: solver_defaults.memory_check 'warning' (on) / 'error', one
                               undoable 'all' edit (the mesh form's 'Override memory warning' tick box).
  GET  /api/mesh/adapted       the last mesh refinement run's refined meshes (summary 'convergence' of the last study):
                               {level, level_text ('' without), meshes [the names the canvas field view draws for
                               'Show mesh' (scene_api)], can_keep (gui.results_convergence: Keep adapted mesh)}
  POST /api/mesh/keep_adapted  {} -> {names}: 'Keep adapted mesh' (document.keep_adapted_meshes, one undoable edit;
                               400 when the last run has none or a refined mesh is gone)
The store (app.mesh_store, also drawn by scene_api's mesh view) is driven like gui.mesh_preview: its worker calls are
pump calls (callbacks under doc_lock, dropped after a document replace), built / build_failed / study_finished /
study_failed of current jobs reach it through app.on_event hooks (which take doc_lock), its auto-preview timer is a
threading.Timer that runs under doc_lock. Its signals go out as SSE: mesh_store {mesh} (drawings / preview state
changed), notice {text} (a preview finished / failed), log {level, message} (Build mesh results and stage times).
Element counts reach the document only through the store (set_element_counts), as in the Qt GUI.
"""
import threading

from ..app_state.results_study import adapted_mesh_estimates, last_level
from ..app_state.document import EstimateFailure
from ..app_state.form_text import format_quantity
from ..app_state.mesh_store import AUTO_PREVIEW_DELAY_S, ELEMENT_NAMES, ElementMeshStore
from ..app_state.mesh_texts import mesh_color
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds, item_text
from ..model.meshing import awaits_built_mesh, backend_memory, memory_by_owner, memory_owner_text
from ..model.schema import FREE_MESH_KINDS, memory_check_level, solver_backend
from .jsonify import to_jsonable

_KIND_TEXTS = {TENSOR_MESH: 'rectangular cells', TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra'}
_LARGEST_OWNERS = 12          # memory owners listed per device / host table
_LARGEST_TIME_ITEMS = 5


def register(app):
    with app.doc_lock:
        timer = _AutoPreviewTimer(app)
        app.mesh_store = store = ElementMeshStore(app.document, app.pump, timer)
        timer.store = store
        app.document.replaced.connect(store.on_document_replaced)
        store.changed.connect(lambda name: app.broadcast('mesh_store', {'mesh': name}))
        store.message.connect(lambda text: app.broadcast('notice', {'text': text}))
        store.log.connect(lambda level, text: app.broadcast('log', {'level': level, 'message': text}))
    app.on_event('built', lambda data, job: _on_current(app, data, store.on_built, True))
    app.on_event('build_failed', lambda data, job: _on_current(app, data, store.on_build_failed, False))
    app.on_event('study_finished', lambda data, job: _on_current(
        app, data, lambda: store.on_study_finished(data.get('summary')), True))
    app.on_event('study_failed', lambda data, job: _on_current(app, data, store.on_study_failed, True))
    app.route('GET', '/api/estimates', _get_estimates)
    app.route('POST', '/api/mesh/build', _post_build)
    app.route('GET', '/api/mesh/status', _get_status)
    app.route('POST', '/api/mesh/memory_override', _post_memory_override)
    app.route('GET', '/api/mesh/adapted', _get_adapted, exact=True)
    app.route('POST', '/api/mesh/keep_adapted', _post_keep_adapted, exact=True)
    if 'mesh.js' not in app.static_scripts:   # index.html also lists it statically
        app.static_scripts.append('mesh.js')


class _AutoPreviewTimer:
    """The store's auto-preview timer (QTimer single shot of gui.mesh_preview): start() restarts the wait, the store's
    run_auto_previews runs under doc_lock on the timer thread."""

    def __init__(self, app):
        self._app = app
        self._timer = None
        self.store = None

    def start(self):
        self.stop()
        self._timer = threading.Timer(AUTO_PREVIEW_DELAY_S, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def stop(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _fire(self):
        with self._app.doc_lock:
            self.store.run_auto_previews()


def _on_current(app, data, handler, reads_session):
    """Hook thread: a worker event of the current document's job reaches the store under doc_lock (gui.mesh_preview:
    bridge.event_is_current). `current` is the broadcast's; the hook runs later, so a New / Open in between is checked
    again under doc_lock: handlers that read the session (reads_session: on_built / on_study_finished /
    on_study_failed act on the pump's results_spec) skip while it is a replaced document's (WorkerJobs.results_stale;
    a session the new document built since is its own, so acting on it is right). on_build_failed reads no session:
    its kept counts are keyed by mesh inputs (set_element_counts applies them only to a mesh with those inputs)."""
    if isinstance(data, dict) and data.get('current') is False:
        return
    with app.doc_lock:
        if reads_session and app.pump.results_stale:
            return
        handler()


def _mesh_name(document, name):
    name = name or document.default_mesh_name()
    if name is None:
        raise ValueError('the model has no mesh')
    document.spec.mesh_by_name(name)   # KeyError (400) for an unknown mesh
    return name


def _post_build(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    with app.doc_lock:
        name = _mesh_name(app.document, body.get('mesh'))
        return {'mesh': name, 'refusal': app.mesh_store.request_preview(name, log=True)}


def _get_status(app, req):
    with app.doc_lock:
        document = app.document
        name = _mesh_name(document, (req.query or {}).get('mesh'))
        estimate = document.mesh_estimate(name)[0]
        element = estimate is not None and estimate.kind in FREE_MESH_KINDS
        store = app.mesh_store
        reply = {'mesh': name, 'element': element, 'pending': element and store.pending(name),
                 'text': store.form_status(name, estimate.kind) if element else ''}
    return to_jsonable(reply, app.arrays)


# ---- estimates ----
def _get_estimates(app, _req):
    """Through to_jsonable (route replies are dumped with allow_nan=False): a non-finite estimate becomes null instead
    of failing the whole reply."""
    with app.doc_lock:
        reply = estimates_json(app.document)
    return to_jsonable(reply, app.arrays)


def estimates_json(document) -> dict:
    """Plain-JSON view of document.model_estimates() and the per-mesh estimates (CPU only, under doc_lock): the same
    numbers and wording as the mesh form's estimate texts."""
    spec = document.spec
    backend = solver_backend(spec)
    estimates = document.model_estimates()
    used = [mesh_spec.name for mesh_spec in spec.used_meshes()]
    meshes = [_mesh_json(document, index, mesh_spec, mesh_spec.name in used)
              for index, mesh_spec in enumerate(spec.meshes)]
    memory = estimates.memory
    verdict = document.memory_verdict()
    level = memory_check_level(spec)
    overridden = level != 'error'
    result = {
        'backend': backend,
        'several_meshes': len(used) > 1,
        'meshes': meshes,
        'budgets': {'gpu': document.memory_budget, 'host': document.host_memory_budget,
                    'gpu_text': format_bytes(document.memory_budget) if document.memory_budget else '',
                    'host_text': format_bytes(document.host_memory_budget) if document.host_memory_budget else ''},
        'memory': None if memory is None else _memory_json(spec, memory, document.memory_budget,
                                                           document.host_memory_budget, backend),
        'memory_error': _error_text(estimates.memory_error or estimates.first_mesh_error()),
        'fit_error': _error_text(estimates.fit_error),
        'memory_by_mesh': [{'mesh': name, **_part_json(spec, part, backend)}
                           for name, part in estimates.memory_parts.items()] if len(used) > 1 else [],
        'memory_by_physics': [{'physics': name, **_part_json(spec, part, backend)}
                              for name, part in estimates.physics_parts.items()],
        'plain_roles': sorted(estimates.plain_roles),
        'verdict': None if verdict is None else {
            'mesh': verdict.mesh, 'gpu_over': verdict.gpu_over, 'host_over': verdict.host_over,
            'over': verdict.over, 'pending': list(verdict.pending)},
        'memory_check': level,
        # mesh_form._memory_override_offered: on the verdict's mesh while over a budget or overridden
        'override': {'on': overridden, 'offered': verdict is not None and (verdict.over or overridden),
                     'mesh': verdict.mesh if verdict is not None else ''},
        'time': {'study': _time_json(*document.time_estimate()),
                 'run': _time_json(*document.run_time_estimate()),
                 'overheads': {stage: _time_json(estimate, '')
                               for stage, estimate in document.study_time_overheads().items()}},
    }
    return result


def _error_text(error):
    return None if error is None else str(error)


def _mesh_json(document, index, mesh_spec, used) -> dict:
    """One mesh's estimate (mesh_form._update_mesh_estimate's numbers)."""
    name = mesh_spec.name
    estimate, error = document.mesh_estimate(name)
    entry = {'name': name, 'index': index, 'color': mesh_color(document.spec, name), 'used': used,
             'error': error or None, 'kind': None, 'kind_text': '',
             'element': False, 'size_text': '', 'counts_built': False, 'awaits_built': False,
             'texts': {'nodes': '', 'smallest': '', 'largest': '', 'time_step': ''}}
    if estimate is None:
        return entry
    kind = estimate.kind
    entry.update(kind=kind, kind_text=_KIND_TEXTS.get(kind, kind), element=kind in FREE_MESH_KINDS, dx_min=float(estimate.dx_min),
                 dx_max=float(estimate.dx_max), dt=None if estimate.dt is None else float(estimate.dt),
                 note=estimate.note or '', three_d=estimate.dz_cells is not None or kind == TETRAHEDRON_MESH,
                 wavelength_min=(None if getattr(estimate, 'wavelength_min', None) is None
                                 else float(estimate.wavelength_min)))
    if kind in FREE_MESH_KINDS:
        sizing = estimate.sizing
        built = bool(estimate.counts_built)
        entry.update(n_elements=int(estimate.n_elements), n_nodes=int(estimate.n_nodes),
                     n_edges=int(estimate.n_edges), counts_built=built, awaits_built=bool(awaits_built_mesh(estimate)),
                     h_min=float(sizing.h_min), h_max=float(sizing.h_max), growth=float(sizing.growth),
                     size_text=f"{'' if built else '~'}{int(estimate.n_elements):,} {ELEMENT_NAMES[kind]}")
    else:
        three_d = estimate.dz_cells is not None
        entry.update(nx=int(estimate.nx), ny=int(estimate.ny), nz=int(estimate.nz) if three_d else None,
                     n_elements=int(estimate.n_cells), n_cells=int(estimate.n_cells), uniform=bool(estimate.uniform),
                     npml_sides={face: int(count) for face, count in estimate.npml_sides.items()},
                     size_text=f"{estimate.nx} × {estimate.ny}{f' × {estimate.nz}' if three_d else ''} cells")
    # the Meshes table's cells (mesh.js shows them as given)
    free = entry['element']
    entry['texts'] = {'nodes': f"{entry['n_nodes']:,}" if free else '',
                      'smallest': format_quantity(entry['h_min'] if free else entry['dx_min'], 'm', 3),
                      'largest': format_quantity(entry['h_max'] if free else entry['dx_max'], 'm', 3),
                      'time_step': '' if entry['dt'] is None else format_quantity(entry['dt'], 's', 3)}
    return entry


def _memory_json(spec, memory, gpu_budget, host_budget, backend) -> dict:
    """Totals, bars against the budgets (validate.memory_verdict's judgement: backend_memory, so the cpu backend holds
    everything in processor memory) and the largest owners (solver jobs, physics arrays) of device and host memory."""
    held = backend_memory(spec, memory)
    bars = []
    if backend != 'cpu':
        bars.append(_bar('Graphics card (peak)', held.device_peak, gpu_budget))
    if held.host or backend == 'cpu':
        bars.append(_bar('Processor memory', held.host, host_budget))
    return {
        'device_peak': int(held.device_peak) if backend != 'cpu' else 0,
        'host': int(held.host),
        'gpu_steady': int(memory.gpu_steady), 'gpu_build_peak': int(memory.gpu_build_peak),
        'gpu_run': int(memory.gpu_run), 'external_peak': int(memory.external_peak),
        'external_peak_text': format_bytes(memory.external_peak),
        'peak_in_build': bool(memory.peak_in_build) if backend != 'cpu' else False,
        'run_peak_phase': memory.run_peak_phase if backend != 'cpu' else '',
        'bars': bars,
        'device_owners': _owners_json(held.peak_items()) if backend != 'cpu' else [],
        'host_owners': _owners_json(held.host_items),
    }


def _bar(label, size, budget) -> dict:
    size = int(size)
    return {'label': label, 'bytes': size, 'budget': int(budget) if budget else None,
            'fraction': size / budget if budget else None, 'over': bool(budget) and size > budget,
            'text': (f'{format_bytes(size)} of {format_bytes(budget)} ({100.0 * size / budget:.0f}%)' if budget
                     else f'{format_bytes(size)} (budget not known yet)')}


def _owners_json(items) -> list:
    return [{'owner': memory_owner_text(owner), 'bytes': int(size), 'text': format_bytes(size),
             'items': [{'label': label, 'bytes': int(item_size), 'text': format_bytes(item_size)}
                       for label, item_size in held[:8]]}
            for owner, size, held in memory_by_owner(items)[:_LARGEST_OWNERS]]


def _part_json(spec, part, backend) -> dict:
    held = backend_memory(spec, part)
    device = int(held.device_peak) if backend != 'cpu' else 0
    return {'device_peak': device, 'host': int(held.host), 'device_text': format_bytes(device) if device else '',
            'host_text': format_bytes(held.host)}


def _time_json(estimate, message) -> dict:
    """mesh_form._time_estimate_text's content as numbers + its text; failed: the estimate raised (an error)."""
    if estimate is None:
        failed = isinstance(message, EstimateFailure)
        if failed:
            text = f'not estimated: {message}'
        elif not message:
            text = 'not available (see the Validation tab)'
        else:
            text = ('not estimated; measure this computer once with "python -m open_sol profile" (about 30 '
                    'seconds)')
        return {'available': False, 'failed': failed, 'text': text, 'message': str(message or '')}
    text = f'about {format_seconds(estimate.seconds_guess)}'
    if estimate.has_guess:
        text += (f' (between {format_seconds(estimate.seconds_low)} and {format_seconds(estimate.seconds_high)}: '
                 'some iteration counts are guesses)')
    text += estimate.outdated_text()
    if estimate.not_estimated:
        text += f"; without {', '.join(estimate.not_estimated)}"
    return {'available': True, 'failed': False, 'text': text, 'seconds_low': float(estimate.seconds_low),
            'seconds_guess': float(estimate.seconds_guess), 'seconds_high': float(estimate.seconds_high),
            'has_guess': bool(estimate.has_guess), 'not_estimated': list(estimate.not_estimated),
            'largest': [{'label': item.label, 'seconds': float(estimate.item_seconds(item)),
                         'seconds_text': format_seconds(estimate.item_seconds(item)), 'text': item_text(item),
                         'role': item.role}
                        for item in estimate.largest_items(_LARGEST_TIME_ITEMS)]}



# ---- override ----
def _post_memory_override(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    on = body.get('on')
    if not isinstance(on, bool):
        raise ValueError('memory_override: {"on": true | false} expected')
    level = 'warning' if on else 'error'
    with app.doc_lock:
        app.document.mutate('all', lambda spec: setattr(spec.solver_defaults, 'memory_check', level),
                            'Set solver default memory_check')
        return {'on': memory_check_level(app.document.spec) != 'error'}


# ---- mesh refinement: the last level's refined meshes ----
def _convergence_report(app):
    """(summary 'convergence' of the last study or None, results spec, registry), read under doc_lock."""
    with app.doc_lock:   # the snapshot: none after a New / Open (no old refinement meshes)
        bridge = app.results_bridge()
        return (bridge.last_study_summary or {}).get('convergence') or None, bridge.results_spec, app.document.registry


def _get_adapted(app, _req):
    report, results_spec, registry = _convergence_report(app)
    level = last_level(report)
    estimates, level_text = adapted_mesh_estimates(results_spec, report, registry)
    return to_jsonable({'level': level, 'level_text': level_text, 'meshes': sorted(estimates),
                        'can_keep': bool(report and level > 0 and report.get('adapted_meshes'))}, app.arrays)


def _post_keep_adapted(app, _req):
    """gui.results_convergence._keep_adapted_meshes."""
    report = _convergence_report(app)[0]
    if report is None:
        raise ValueError('Keep adapted mesh: the last run was no mesh refinement study')
    with app.doc_lock:
        try:
            names = app.document.keep_adapted_meshes(report.get('adapted_meshes') or [])
        except KeyError as exc:
            raise ValueError(f'Keep adapted mesh: {exc}') from None
    return {'names': list(names)}
