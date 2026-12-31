"""Element meshes for display, shared by both GUIs (Qt `gui.mesh_preview` wraps it in Qt signals and a QTimer, the
browser server `web.mesh_api` drives it from the worker pump): the worker session's built triangle / tetrahedron
meshes and mesher previews ('Build mesh', automatic previews of the mesh view), kept as host data
(viz.common.TriangleMeshLines, or TetrahedronMeshData the canvas cuts by its shown plane) with a key of the inputs they
were made from, so a view shows a mesh only while the model would still give it. Their element counts go to the
document (set_element_counts), whose memory estimate is then that of the built mesh.

One thread at a time (the document's: Qt GUI thread, the server under its lock). The front end gives a `bridge` with
WorkerBridge's call / call_without_session / results_spec (gui.worker_bridge or web.worker_pump: callbacks on the
document's thread, dropped once the document is replaced), an auto-preview timer (start() restarts a single shot of
AUTO_PREVIEW_DELAY_S that calls run_auto_previews; stop()), and forwards the worker events of current jobs to on_built,
on_build_failed, on_study_finished and on_study_failed and the document's `replaced` to on_document_replaced."""
import math
import time
from dataclasses import dataclass

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import ledger_time_text
from ..fem.dissection import CountedPairs
from ..model.estimates import count_factor_pairs
from ..model.geometry import resolve_geometry
from ..model.meshing import (awaits_built_mesh, built_mesh_counts, element_mesh_key, element_window_size,
                             kept_element_mesh_counts)
from ..model.schema import FREE_MESH_KINDS
from ..viz.common import tetrahedron_mesh_data, triangle_mesh_lines
from .signals import Signal

AUTO_PREVIEW_MAX_ELEMENTS = 200_000   # the mesh view meshes triangle estimates up to this size by itself; larger: Build
AUTO_PREVIEW_MAX_TETRAHEDRA = 50_000  # ... tetrahedron estimates (gmsh -3 is slower)
AUTO_PREVIEW_DELAY_S = 0.4            # quiet time after the last edit before an automatic preview starts
KEPT_PREVIEWS = 3                     # previews kept per mesh name (the model's and a few sweep values': host data)
ELEMENT_NAMES = {TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra'}


@dataclass(frozen=True, eq=False)
class MeshDrawing:
    """One element mesh ready to draw: its host data and the key of the inputs it was made from."""
    mesh_name: str
    key: str
    lines: object               # viz.common.TriangleMeshLines (triangles) | TetrahedronMeshData (tetrahedra)
    source: str                 # 'built' (the worker session's mesh) | 'preview' (Build mesh / automatic preview)
    seconds: float | None = None   # mesher wall time of a preview
    kind: str = TRIANGLE_MESH
    counts: dict | None = None  # meshing.built_mesh_counts (the document's memory estimate uses them)


def mesh_data(mesh, kind):
    return tetrahedron_mesh_data(mesh) if kind == TETRAHEDRON_MESH else triangle_mesh_lines(mesh)


def built_mesh_drawings(session) -> dict:
    """{mesh name: (key, kind, drawing data, built_mesh_counts)} of the session's element meshes (worker thread, host
    data only)."""
    from ..model.meshing import tetrahedron_sizing, triangle_sizing

    drawings, shapes = {}, None
    for name, domain in session.domains.items():
        kind = domain.grid_kind
        if kind not in FREE_MESH_KINDS:
            continue
        if shapes is None:
            shapes = resolve_geometry(session.spec, session.parameters)
        sizing = (tetrahedron_sizing if kind == TETRAHEDRON_MESH else triangle_sizing)(
            session.spec, session.spec.mesh_by_name(name), session.parameters, session.registry, shapes)
        size = element_window_size(session.spec, session.parameters, kind)
        drawings[name] = (element_mesh_key(sizing, size, shapes), kind, mesh_data(domain.mesh, kind),
                          built_mesh_counts(domain.mesh, shapes))
    return drawings


def has_element_mesh(spec) -> bool:
    return spec is not None and any(mesh_spec.kind in FREE_MESH_KINDS for mesh_spec in spec.used_meshes())


class ElementMeshStore:
    """Built and previewed triangle / tetrahedron meshes per mesh name: the canvas draws them (mesh view, 'Show
    mesh'), the mesh form starts previews and shows their state. Built meshes are fetched after every Built /
    StudyFinished (on_built / on_study_finished)."""

    changed = Signal(str)       # mesh name whose drawings or preview state changed
    message = Signal(str)       # status text (preview finished / failed)
    log = Signal(str, str)      # level, Messages line (a Build mesh preview's result and stage times)

    def __init__(self, document, bridge, auto_timer):
        self._document = document
        self._bridge = bridge
        self._auto_timer = auto_timer
        self._built = {}              # mesh name -> MeshDrawing of the worker session
        self._previews = {}           # mesh name -> {key: MeshDrawing} of the last finished previews (KEPT_PREVIEWS)
        self._pending = {}            # mesh name -> key of the preview running now
        self._failures = {}           # mesh name -> (key, message) of the last failed preview
        self._log_requests = {}       # mesh name -> key of the preview Build mesh asked to log
        self._counts_asked = set()    # keys _request_kept_counts asked the worker for
        self._auto_requests = {}      # mesh name -> estimates (None: the document) to mesh once edits pause

    # ---- queries (estimates: document.SweepValueEstimates of the canvas sweep sliders, None = the document) ----
    def _source(self, estimates):
        return self._document if estimates is None else estimates

    def current_key(self, mesh_name, estimates=None) -> tuple:
        """(key or None, problem text) of the element mesh mesh_name (element_mesh_key of the document or
        estimates)."""
        return self._source(estimates).element_mesh_key(mesh_name)

    def drawing(self, mesh_name, estimates=None):
        """The built mesh when the document (or estimates) still gives it, else such a preview; None otherwise."""
        key = self.current_key(mesh_name, estimates)[0]
        if key is None:
            return None
        built = self._built.get(mesh_name)
        if built is not None and built.key == key:
            return built
        return self._previews.get(mesh_name, {}).get(key)

    def built_drawing(self, mesh_name):
        """The worker session's mesh mesh_name (the mesh its fields live on), whatever the document says now."""
        return self._built.get(mesh_name)

    def outdated(self, mesh_name) -> bool:
        """True when a built or previewed mesh exists that the document no longer gives."""
        return self.drawing(mesh_name) is None and (mesh_name in self._built or bool(self._previews.get(mesh_name)))

    def pending(self, mesh_name, estimates=None) -> bool:
        """A preview of mesh_name runs (estimates given: one of their inputs)."""
        if estimates is None:
            return mesh_name in self._pending
        key = self.current_key(mesh_name, estimates)[0]
        return key is not None and self._pending.get(mesh_name) == key

    def failure(self, mesh_name, estimates=None) -> str:
        """Message of the last preview failure of the current inputs, '' otherwise."""
        key, text = self._failures.get(mesh_name, (None, ''))
        return text if key is not None and key == self.current_key(mesh_name, estimates)[0] else ''

    def form_status(self, mesh_name, kind) -> str:
        """Status line of an element mesh form's Build mesh group (the document's inputs)."""
        noun = ELEMENT_NAMES[kind]
        auto_limit = AUTO_PREVIEW_MAX_TETRAHEDRA if kind == TETRAHEDRON_MESH else AUTO_PREVIEW_MAX_ELEMENTS
        drawing = self.drawing(mesh_name)
        failure = self.failure(mesh_name)
        if self.pending(mesh_name):
            return 'Meshing…'
        if failure:
            return f'Meshing failed: {failure}'
        if drawing is not None:
            data = drawing.lines
            source = 'built with the model' if drawing.source == 'built' else 'Build mesh'
            if drawing.kind == TETRAHEDRON_MESH:
                quality_text = (f', smallest radius ratio {data.smallest_quality:.2g}'
                                + (f' ({data.n_poor:,} poor elements)' if data.n_poor else ''))
            else:
                angle = data.quality.get('min_angle')
                quality_text = (f', smallest angle {float(angle):.1f}°'
                                if isinstance(angle, (int, float)) and math.isfinite(angle) else '')
            return f'{data.n_elements:,} {noun}, {data.n_points:,} nodes{quality_text} ({source}).'
        if self.outdated(mesh_name):
            return f'The {noun} made earlier no longer match this mesh and model: build the mesh again.'
        return (f'Not meshed yet: the mesh view meshes it when shown (up to {auto_limit:,} estimated elements), else '
                'press Build mesh.')

    # ---- previews ----
    def request_preview(self, mesh_name, log=False, estimates=None) -> str:
        """Mesh the element mesh mesh_name of the document (or estimates: a sweep value) on the worker (no session
        needed; the worker keeps the mesh for the next build, meshing.element_mesh); log True (the Build mesh button)
        also logs its stage times like a build. Returns a refusal text, '' when started (or already running for these
        inputs)."""
        source = self._source(estimates)
        at_text = f' at {estimates.label}' if estimates is not None else ''
        key, problem = self.current_key(mesh_name, estimates)
        if key is None:
            return f"Mesh '{mesh_name}'{at_text} cannot be meshed: {problem}"
        if log:
            self._log_requests[mesh_name] = key
        if self._pending.get(mesh_name) == key:
            return ''
        spec, parameters = source.spec.copy(), dict(source.parameters())
        kind = spec.mesh_by_name(mesh_name).kind
        estimate = source.mesh_estimate(mesh_name)[0]   # a mesh that cannot fit in the RAM is refused, not started

        def run():
            from ..model.meshing import element_mesh
            start = time.perf_counter()
            shapes = resolve_geometry(spec, parameters)
            resolved = time.perf_counter()
            mesh, reused = element_mesh(spec, parameters, None, mesh_name, shapes=shapes, estimate=estimate)
            meshed = time.perf_counter()
            data = mesh_data(mesh, kind)
            seconds = [['geometry', resolved - start], ['mesh', meshed - resolved],
                       ['display data', time.perf_counter() - meshed]]
            counts = built_mesh_counts(mesh, shapes)
            count_factor_pairs(spec, mesh_name, counts)
            return data, meshed - start, seconds, reused, counts

        def done(result):   # callbacks of a replaced document are dropped by the bridge
            data, seconds, stage_seconds, reused, counts = result
            self._finish_preview(mesh_name, key)
            previews = self._previews.setdefault(mesh_name, {})
            previews.pop(key, None)
            previews[key] = MeshDrawing(mesh_name, key, data, 'preview', seconds, kind, counts)
            while len(previews) > KEPT_PREVIEWS:   # the oldest inputs first (dicts keep insertion order)
                del previews[next(iter(previews))]
            self._keep_counts(mesh_name, key, counts)   # before changed: views read the new estimate
            self.changed.emit(mesh_name)
            text = (f"Mesh '{mesh_name}'{at_text}: {data.n_elements:,} {ELEMENT_NAMES[kind]}, {data.n_points:,} nodes"
                    + (' (reused: made earlier from the same mesh settings and geometry)' if reused else ''))
            self.message.emit(f'{text} ({seconds:.2g} s)')
            if self._take_log_request(mesh_name, key):
                self.log.emit('info', text)
                self.log.emit('info', ledger_time_text({'seconds': stage_seconds},
                                                       title=f"Build mesh '{mesh_name}'{at_text} time by stage"))

        def failed(error):
            message = getattr(error, 'message', error)   # web pump: TaskFailed; Qt bridge: the message
            self._finish_preview(mesh_name, key)
            self._failures[mesh_name] = (key, str(message).splitlines()[0] if message else 'failed')
            self.changed.emit(mesh_name)
            self.message.emit(f"Mesh '{mesh_name}'{at_text} failed: {self._failures[mesh_name][1]}")
            if self._take_log_request(mesh_name, key):
                self.log.emit('error', f"Build mesh '{mesh_name}'{at_text} failed: {message or 'failed'}")

        self._pending[mesh_name] = key
        self._failures.pop(mesh_name, None)
        self._bridge.call_without_session(run, on_result=done, on_error=failed)
        self.changed.emit(mesh_name)
        return ''

    def request_auto_preview(self, mesh_name, estimates=None) -> bool:
        """Mesh view without current elements: preview mesh_name (of the document or estimates) once edits pause (each
        call restarts the wait). False when its estimate exceeds AUTO_PREVIEW_MAX_ELEMENTS (tetrahedra:
        AUTO_PREVIEW_MAX_TETRAHEDRA; a larger mesh made before still gives its counts: _request_kept_counts) or the
        last preview of these inputs failed."""
        estimate = self._source(estimates).mesh_estimate(mesh_name)[0]
        if estimate is None or estimate.kind not in FREE_MESH_KINDS or self.failure(mesh_name, estimates):
            return False
        if self._too_large(estimate):
            if awaits_built_mesh(estimate) and self.current_key(mesh_name, estimates)[0] not in self._counts_asked:
                self._auto_requests[mesh_name] = estimates
                self._auto_timer.start()
            return False
        self._auto_requests[mesh_name] = estimates   # the last asked-for inputs of each mesh
        self._auto_timer.start()
        return True

    @staticmethod
    def _too_large(estimate) -> bool:
        """An estimate above the size the mesh view meshes by itself."""
        return estimate.n_elements > (AUTO_PREVIEW_MAX_TETRAHEDRA if estimate.kind == TETRAHEDRON_MESH
                                      else AUTO_PREVIEW_MAX_ELEMENTS)

    def _keep_counts(self, mesh_name, key, counts):
        """Counts of a mesh the worker holds, for the document: with the factor entries counted by now. More of them (an
        element order changed since) are counted on the worker once an estimate asks, never on the document's thread."""
        dissection = counts['dissection']

        def ask(element, order, part, periodic):
            def done(_count):
                self._keep_counts(mesh_name, key, counts)
                self.changed.emit(mesh_name)

            def failed(error):
                message = str(getattr(error, 'message', error))
                self.message.emit(f"Factor entries of mesh '{mesh_name}' not counted: "
                                  f"{message.splitlines()[0] if message else ''}")
            self._bridge.call_without_session(lambda: dissection.count(element, order, part, periodic), on_result=done,
                                              on_error=failed)
        self._document.set_element_counts(mesh_name, key, {**counts, 'dissection': CountedPairs(dissection, ask)})

    def _request_kept_counts(self, mesh_name, estimates=None):
        """Read the counts of a mesh the worker or the gmsh cache on disk holds (no mesher run) into the document, asked
        once per inputs."""
        source = self._source(estimates)
        key, _problem = self.current_key(mesh_name, estimates)
        if key is None or key in self._counts_asked or self._pending.get(mesh_name) == key:
            return
        self._counts_asked.add(key)
        spec, parameters = source.spec.copy(), dict(source.parameters())

        def run():
            from ..fem.gmsh3d import MeshNotCached
            from ..model.meshing import element_mesh
            try:
                shapes = resolve_geometry(spec, parameters)
                mesh, _ = element_mesh(spec, parameters, None, mesh_name, shapes=shapes, cached_only=True)
            except MeshNotCached:
                return None
            counts = built_mesh_counts(mesh, shapes)
            count_factor_pairs(spec, mesh_name, counts)
            return counts

        def done(counts):
            if counts is not None:
                self._keep_counts(mesh_name, key, counts)
                self.changed.emit(mesh_name)

        def failed(error):
            message = str(getattr(error, 'message', error))
            self.message.emit(f"Mesh '{mesh_name}' made earlier not read: {message.splitlines()[0] if message else ''}")
        self._bridge.call_without_session(run, on_result=done, on_error=failed)

    def run_auto_previews(self):
        """The auto-preview timer fired: start the asked-for previews whose inputs have no drawing yet; a running
        preview of older inputs goes first (its finish redraws the mesh view, which asks again)."""
        requests, self._auto_requests = sorted(self._auto_requests.items()), {}
        for name, estimates in requests:
            estimate = self._source(estimates).mesh_estimate(name)[0]
            if estimate is not None and self._too_large(estimate):
                self._request_kept_counts(name, estimates)
                continue
            if (self.drawing(name, estimates) is None and not self.pending(name)
                    and not self.failure(name, estimates)):
                self.request_preview(name, estimates=estimates)

    def _finish_preview(self, mesh_name, key):
        if self._pending.get(mesh_name) == key:
            del self._pending[mesh_name]

    def _take_log_request(self, mesh_name, key) -> bool:
        """True (once) when Build mesh asked for the preview of these inputs to be logged."""
        if self._log_requests.get(mesh_name) != key:
            return False
        del self._log_requests[mesh_name]
        return True

    # ---- built meshes (worker events of current jobs) ----
    def on_built(self):
        if has_element_mesh(self._bridge.results_spec):
            self._fetch_built()
        else:
            self._clear_built()

    def on_study_finished(self, summary):
        """A run ends on its last session (sweep value, refinement level): its meshes replace the built ones."""
        if not (summary or {}).get('session_live', True) or not has_element_mesh(self._bridge.results_spec):
            self._clear_built()
            return
        self._fetch_built()

    def on_study_failed(self):
        if self._bridge.results_spec is None:
            self._clear_built()

    def on_build_failed(self):
        """No session, but the worker keeps the element meshes a failed build made (e.g. one refused for memory on
        their counts): their counts make the document's estimate and memory issue those of the built meshes."""
        self._clear_built()

        def done(kept):
            for name, (key, counts) in kept.items():
                self._keep_counts(name, key, counts)
        def failed(error):   # the estimate keeps its own counts: say why the built ones are not used
            message = str(getattr(error, 'message', error))
            first = message.splitlines()[0] if message else ''
            self.message.emit(f'Element counts of the failed build not read: {first}')
        self._bridge.call_without_session(kept_element_mesh_counts, on_result=done, on_error=failed)

    def _fetch_built(self):
        def done(drawings):
            names = set(self._built) | set(drawings)
            self._built = {name: MeshDrawing(name, key, data, 'built', kind=kind, counts=counts)
                           for name, (key, kind, data, counts) in drawings.items()}
            for name, drawing in self._built.items():
                self._keep_counts(name, drawing.key, drawing.counts)
            for name in sorted(names):
                self.changed.emit(name)

        def failed(error):   # a sweep rebuilt meanwhile: StudyFinished fetches again
            message = str(getattr(error, 'message', error))
            if 'session changed' not in message:
                self.message.emit(f'Built element meshes not shown: {message.splitlines()[0] if message else ""}')
        self._bridge.call(built_mesh_drawings, on_result=done, on_error=failed)

    def _clear_built(self):
        names = sorted(self._built)
        self._built = {}
        for name in names:
            self.changed.emit(name)

    def on_document_replaced(self):
        names = sorted(set(self._built) | set(self._previews) | set(self._pending) | set(self._failures))
        self._built, self._previews, self._pending, self._failures, self._log_requests = {}, {}, {}, {}, {}
        self._auto_requests, self._counts_asked = {}, set()
        self._auto_timer.stop()
        for name in names:
            self.changed.emit(name)
