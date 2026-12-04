"""Mesh preview and model estimates for the browser (ports gui.mesh_preview's Build mesh and the mesh form's estimate
texts; Qt-free).

Routes (register):
  GET  /api/estimates          estimates_json(document): every mesh's estimate, the memory estimate against the
                               budgets (bars, per mesh / physics / owner), the memory verdict and the 'Override memory
                               warning' state, the run-time estimates. Plain JSON (no arrays).
  POST /api/mesh/preview       {mesh: name ('' / missing = the default mesh), axis: 'x'|'y'|'z' (3D cut / tensor
                               plane, default 'z'), position: float [m] (3D cut, default the window middle)} ->
                               {mesh, kind, source, n_elements, n_nodes, n_edges, segments_id, ring_segments_id,
                               n_segments, n_ring_segments, window, extent, thinned, quality, seconds, reused,
                               counts_applied} (element meshes: float32 (2k, 2) segment end points, rows 2i / 2i + 1 =
                               one segment, ring = absorbing ring / shell) or {mesh, kind, source, n_elements, nx,
                               ny, nz, x_lines_id, y_lines_id, window, extent, plane_axes} (tensor meshes: float32 grid
                               line coordinates of the two in-plane axes). Element meshes are meshed on the worker
                               (needs no session; the worker keeps the mesh, so a later Build reuses it) and their
                               counts go to document.set_element_counts exactly as gui.mesh_preview; an 'issues' event
                               follows.
Built counts (no route): on built (not during a run job: its study still runs and would hold the worker call; its
study_finished / study_failed follows) / build_failed / study_finished / study_failed (app.on_event, current jobs
only) the counts of the element meshes the worker keeps (a build, a failed build that meshed, a preview) go to set_element_counts
(mesh_preview._on_built / _on_build_failed), whether or not a browser is connected.
  POST /api/mesh/memory_override {on: bool} -> {on}: solver_defaults.memory_check 'warning' (on) / 'error', one
                               undoable 'all' edit (the mesh form's 'Override memory warning' tick box).
"""
import time
from functools import partial

import numpy as np

from ..app_state.document import EstimateFailure
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds, item_text
from ..model.geometry import resolve_geometry
from ..model.meshing import (awaits_built_mesh, backend_memory, built_mesh_counts, element_mesh,
                             kept_element_mesh_counts, memory_by_owner, memory_owner_text)
from ..model.schema import FREE_MESH_KINDS, memory_check_level, solver_backend
from ..viz.common import tetrahedron_mesh_cut, tetrahedron_mesh_data, triangle_mesh_lines

_ELEMENT_NAMES = {TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra'}
_KIND_TEXTS = {TENSOR_MESH: 'rectangular cells', TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra'}
_PLANE_AXES = {'z': ('x', 'y'), 'y': ('x', 'z'), 'x': ('y', 'z')}   # cut axis -> in-plane (u, v) axes
_EDGES_OF_AXIS = {'x': 'x_edges', 'y': 'y_edges', 'z': 'z_edges'}
_LARGEST_OWNERS = 12          # memory owners listed per device / host table
_LARGEST_TIME_ITEMS = 5
_BUILT_EVENTS = ('built', 'build_failed', 'study_finished', 'study_failed')   # the worker may keep new meshes


def register(app):
    app.route('GET', '/api/estimates', _get_estimates)
    app.route('POST', '/api/mesh/preview', _post_preview)
    for event_type in _BUILT_EVENTS:
        app.on_event(event_type, partial(_apply_kept_counts, app, event_type))
    app.route('POST', '/api/mesh/memory_override', _post_memory_override)
    if 'mesh.js' not in app.static_scripts:   # index.html also lists it statically
        app.static_scripts.append('mesh.js')


# ---- estimates ----
def _get_estimates(app, _req):
    with app.doc_lock:
        return estimates_json(app.document)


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
    entry = {'name': name, 'index': index, 'used': used, 'error': error or None, 'kind': None, 'kind_text': '',
             'element': False, 'size_text': '', 'counts_built': False, 'awaits_built': False}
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
                     size_text=f"{'' if built else '~'}{int(estimate.n_elements):,} {_ELEMENT_NAMES[kind]}")
    else:
        three_d = estimate.dz_cells is not None
        entry.update(nx=int(estimate.nx), ny=int(estimate.ny), nz=int(estimate.nz) if three_d else None,
                     n_elements=int(estimate.n_cells), n_cells=int(estimate.n_cells), uniform=bool(estimate.uniform),
                     npml_sides={face: int(count) for face, count in estimate.npml_sides.items()},
                     size_text=f"{estimate.nx} × {estimate.ny}{f' × {estimate.nz}' if three_d else ''} cells")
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
             'items': [{'label': label, 'bytes': int(item_size)} for label, item_size in held[:8]]}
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


# ---- preview ----
def _post_preview(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    axis = body.get('axis') or 'z'
    if axis not in _PLANE_AXES:
        raise ValueError(f"axis must be one of x, y, z, got {axis!r}")
    position = body.get('position')
    with app.doc_lock:
        document = app.document
        generation = app.document_generation   # new / open replaces the model, not the ModelDocument object
        name = body.get('mesh') or document.default_mesh_name()
        if name is None:
            raise ValueError('the model has no mesh')
        document.spec.mesh_by_name(name)   # KeyError (400) for an unknown mesh
        estimate, problem = document.mesh_estimate(name)
        if estimate is None:
            raise ValueError(f"Mesh '{name}' cannot be estimated: {problem}")
        if estimate.kind not in FREE_MESH_KINDS:
            return _tensor_preview(app, name, estimate, axis)
        key, problem = document.element_mesh_key(name)
        if key is None:
            raise ValueError(f"Mesh '{name}' cannot be meshed: {problem}")
        spec, parameters, kind = document.spec.copy(), dict(document.parameters()), estimate.kind
    try:
        result = app.worker_call(_mesh_on_worker, spec, parameters, name, kind, axis, position, needs_session=False)
    except Exception as exc:
        if type(exc).__name__ != 'WorkerCallError':   # server.WorkerCallError (not imported: no cycle)
            raise
        first = str(exc).splitlines()[0] if str(exc) else 'failed'
        app.broadcast('log', {'level': 'error', 'message': f"Build mesh '{name}' failed: {exc}"})
        raise ValueError(f"Mesh '{name}' failed: {first}") from exc
    counts = result.pop('counts')
    with app.doc_lock:
        applied = app.document_generation == generation   # a replaced model's mesh is not this one's
        if applied:
            document.set_element_counts(name, key, counts)   # before 'issues': views read the new estimate
            applied = document.element_mesh_key(name)[0] == key
    app.broadcast('issues', {})
    segments, ring = result.pop('segments'), result.pop('ring_segments')
    stage_text = ', '.join(f'{stage} {format_seconds(seconds)}' for stage, seconds in result.pop('stage_seconds'))
    text = (f"Mesh '{name}': {result['n_elements']:,} {_ELEMENT_NAMES[kind]}, {result['n_nodes']:,} nodes"
            + (' (reused: made earlier from the same mesh settings and geometry)' if result['reused'] else ''))
    app.broadcast('log', {'level': 'info', 'message': f'{text} ({stage_text})'})
    return {'mesh': name, 'kind': kind, 'element': True, 'source': 'preview', 'key': key, 'counts_applied': applied, 'text': text,
            'segments_id': app.store_array(segments), 'n_segments': int(len(segments) // 2),
            'ring_segments_id': app.store_array(ring), 'n_ring_segments': int(len(ring) // 2), **result}


def _mesh_on_worker(spec, parameters, name, kind, axis, position) -> dict:
    """Worker thread: mesh `name` (element_mesh: the worker keeps it for the next build) and its drawing segments;
    host numpy only."""
    start = time.perf_counter()
    shapes = resolve_geometry(spec, parameters)
    resolved = time.perf_counter()
    mesh, reused = element_mesh(spec, parameters, None, name, shapes=shapes)
    meshed = time.perf_counter()
    counts = built_mesh_counts(mesh)
    if kind == TETRAHEDRON_MESH:
        data = tetrahedron_mesh_data(mesh)
        index = 'xyz'.index(axis)
        low, high = data.window[index], data.window[index + 3]
        cut = 0.5 * (low + high) if position is None else float(position)
        plane_axes = _PLANE_AXES[axis]
        segments, ring = tetrahedron_mesh_cut(data, axis, cut, plane_axes)
        u, v = ('xyz'.index(plane_axes[0]), 'xyz'.index(plane_axes[1]))
        drawing = {'n_elements': data.n_elements, 'n_nodes': data.n_points, 'n_edges': int(data.n_edges),
                   'window': [data.window[u], data.window[v], data.window[u + 3], data.window[v + 3]],
                   'extent': [data.extent[2 * u], data.extent[2 * u + 1], data.extent[2 * v], data.extent[2 * v + 1]],
                   'extent_3d': list(data.extent), 'axis': axis, 'position': cut, 'plane_axes': list(plane_axes),
                   'thinned': False, 'quality': {'smallest': data.smallest_quality, 'n_poor': data.n_poor}}
    else:
        lines = triangle_mesh_lines(mesh)
        segments, ring = lines.segments, lines.ring_segments
        drawing = {'n_elements': lines.n_elements, 'n_nodes': lines.n_points, 'n_edges': lines.n_edges,
                   'window': list(lines.window), 'extent': list(lines.extent), 'plane_axes': ['x', 'y'],
                   'thinned': bool(lines.thinned), 'quality': _plain(lines.quality)}
    drawn = time.perf_counter()
    return {'segments': np.ascontiguousarray(segments, dtype=np.float32).reshape(-1, 2),
            'ring_segments': np.ascontiguousarray(ring, dtype=np.float32).reshape(-1, 2),
            'counts': counts, 'reused': bool(reused), 'seconds': meshed - start,
            'stage_seconds': [('geometry', resolved - start), ('mesh', meshed - resolved),
                              ('display data', drawn - meshed)], **drawing}


def _plain(value):
    """JSON-safe copy of a small dict of numbers (MeshQuality.as_dict); non-finite floats -> None."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _tensor_preview(app, name, estimate, axis) -> dict:
    """Grid lines of a tensor mesh from its estimate (CPU, under doc_lock): the two in-plane axes of the cut axis
    (2D: x, y)."""
    three_d = estimate.dz_cells is not None
    if not three_d:
        axis = 'z'
    u, v = _PLANE_AXES[axis]
    lines = [np.asarray(getattr(estimate, _EDGES_OF_AXIS[name_])) for name_ in (u, v)]
    if any(line is None or line.ndim != 1 for line in lines):
        raise ValueError(f"Mesh '{name}': no grid lines along {u} / {v}")

    def window_of(edges, axis_name):
        low = int(estimate.npml_sides.get(f'{axis_name}_lo', 0))
        high = int(estimate.npml_sides.get(f'{axis_name}_hi', 0))
        return float(edges[low]), float(edges[len(edges) - 1 - high])

    (u0, u1), (v0, v1) = window_of(lines[0], u), window_of(lines[1], v)
    return {'mesh': name, 'kind': TENSOR_MESH, 'element': False, 'source': 'estimate', 'n_elements': int(estimate.n_cells),
            'nx': int(estimate.nx), 'ny': int(estimate.ny), 'nz': int(estimate.nz) if three_d else None,
            'x_lines_id': app.store_array(lines[0].astype(np.float32)),
            'y_lines_id': app.store_array(lines[1].astype(np.float32)),
            'n_x_lines': int(len(lines[0])), 'n_y_lines': int(len(lines[1])),
            'window': [u0, v0, u1, v1],
            'extent': [float(lines[0][0]), float(lines[0][-1]), float(lines[1][0]), float(lines[1][-1])],
            'plane_axes': [u, v], 'axis': axis if three_d else None, 'thinned': False,
            'text': f"Mesh '{name}': {int(estimate.n_cells):,} cells"}


# ---- built meshes / override ----
def _apply_kept_counts(app, event_type, data, job):
    """app.on_event hook (hook thread, no lock held): counts of the worker's kept element meshes ->
    set_element_counts (gui.mesh_preview._on_built / _on_build_failed: the document's estimate and memory issue then
    are those of the built meshes); events of a replaced document's job (current False) are skipped, and so is a run
    job's built (the worker call would wait for its study; its study_finished / study_failed applies them)."""
    if isinstance(data, dict) and data.get('current') is False:
        return
    if event_type == 'built' and job == 'run':
        return
    with app.doc_lock:
        document = app.document
        generation = app.document_generation
    kept = app.worker_call(kept_element_mesh_counts, needs_session=False)
    with app.doc_lock:
        if app.document_generation != generation:
            return
        for name, (key, counts) in kept.items():
            document.set_element_counts(name, key, counts)   # emits issues_invalidated -> 'issues' when it applies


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
