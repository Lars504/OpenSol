"""Model canvas of the browser: the geometry, mesh and field views of the document, every rule from app_state
(canvas_model: evaluation, views, drawing data; canvas_texts: legend, banner, mesh badge, titles, readouts;
canvas_field: colour scale, view image, colour bar ticks; canvas_sweep: sweep sliders; canvas_scene: colours, glyphs,
highlight, hit tests). canvas.js only draws, pans / zooms and keeps the view choices.

Routes (view query of every GET: mode=geometry|mesh|field, view=xy|xz|yz, layer=<z_lo>,<z_hi> (absent: all layers),
cut_x= / cut_y= [m] (side views), last_side=xz|yz (the top view's cut line), sweep=<JSON {parameter: value index}>,
stretch=1 (side views: 'Stretch z', aspect unlocked), field_mesh=1 (field view: 'Show mesh')):
  GET  /api/scene            the evaluated view: outlines (one `lines` table), faces, glyphs, materials, absorbing ring,
                             mesh drawing (mesh view; field view with field_mesh: the field's mesh, a mesh refinement
                             run's last level), legend / banner / badge / title texts, 3D view controls (field view:
                             field_cuts {view: [axis, position | null]} a view choice requests), sweep slider rows and
                             status (a running sweep's value wins), fit keys, stretched, scale bar lengths,
                             edit colours / draw_allowed / edit_hint, node_view of the current node
                             (canvas_model.selection_view) and view_nodes {mode: tree node path selecting it}
  GET  /api/scene/selection  highlight of the current node (faces / objects / points, domain fill mask; an interface
                             selection's outline segments + read-side band in 2D top views) and the editable ROI
                             {name, kind, geometry [m] (canvas_edit.roi_geometry)} with roi_hint
  GET  /api/scene/hover      ?node=<JSON path> | entities=<JSON list>&fill=1: the hover highlight of a settings / tree
                             entry (same entity fields as /selection, drawn dashed)
                             both: optional ?u0=&u1=&v0=&v1= [m] &nu=&nv=: the fill mask of this view at its pixels
  GET  /api/scene/material_view (view query) ?u0=..&nv=: {preview | null}, the scene's material image of this view at
                             its pixels (canvas_model.zoomed_preview; null: side views, 1D: the scene's own stays)
  GET  /api/scene/readout    ?x=&y= hover readout (position, field value / mesh cell / material)
  POST /api/scene/toggle     {path, entity}: a selecting node's entity toggled (a canvas click)
  POST /api/scene/field      {results.js's GET /api/results/field query, colormap, symmetric, color_range, sweep_value}:
                             the field the canvas field view shows (the Field tab's, read by app.read_results_field)
                             -> {available, key, note} | {available: false, message}; SSE scene_field {key}. The
                             geometry under it: sweep_value, else a kept sweep value's, else a finished sweep's
                             session value (its study summary's parameters), else the model's. The body is kept with
                             the field (`app.scene_field.query()`: animation_api reads the frames of its animations)
  POST /api/scene/field_style {colormap: name | null, symmetric: bool | null, color_range: [low, high] | null}: the
                             Results panel's colours of the shown field changed (color_range: a replay's fixed limits),
                             no re-read -> {key}; SSE scene_field_style {key}
  GET  /api/scene/field_image ?u0=&u1=&v0=&v1= [m] (the visible range) &nu=&nv= (the plot's backing-store pixels
                             over it) &low=&high=&log=1 (the Figure colour limits): the view image of the shown field
                             (canvas_field.view_window / view_image: the ONE image of the canvas, fit and zoom alike)
                             as uint8 colour indices (255 = not finite) over `window` [m] (null: nothing visible) +
                             lookup table, levels, colour bar ticks, the field's `extent` and the title of this image
                             (its reduction); `field_image_reply` builds it (animation_api's frame images too)
  GET  /api/scene/mesh_view  (view query) ?u0=&u1=&v0=&v1= [m] &nu=&nv= (the plot's CSS pixels): the scene mesh's lines
                             in this view (canvas_model.mesh_view: lines at least MESH_LINE_MIN_PX apart, a density
                             shade for the closer ones; the scene's `mesh.viewed` says whether to ask); &quality=<measure>
                             (mesh view, a name of the scene's `mesh.quality_measures`): adds `quality`
                             (app_state.mesh_quality: this view's element fills as `polygons` float32 (k, 4, 2)
                             normalised like the segments + uint8 `levels`, the smaller elements as a worst-per-block
                             `image` uint8 levels (255 = none) over `extent`, `worst` outlines (w, 4, 2) normalised,
                             `lut` (QUALITY_LEVELS, 3) uint8, `legend`: title / summary / explanation / colour bar
                             ticks / histogram texts)
  GET  /api/scene/figure_style the Figure style (app_settings 'canvas_plot_style', the Figure box edits it): {style:
                             every PlotStyle field, scale_bar: the bar's style and layout constants (_scale_bar_style)}
  POST /api/scene/figure_view {axes: {name: {texts: [lowest, highest, tick step] as typed in the shown unit, extent:
                             [low, high] m of the whole model}}, scale [m per shown unit], unit, colorbar_step: as typed
                             | null, levels: {low, high, log} of the drawn colour bar | null} -> {style}: stored in
                             'canvas_plot_style' (axis_view, colorbar_step; the other axes keep theirs), or 400 with
                             app_state.figure_view's message
  POST /api/scene/build_mesh (view query) {}: Build mesh of the view's active mesh at its shown sweep values
                             (mesh_api's ElementMeshStore) -> {refusal}
Edit routes (tools, ROI commit, clicks, draw tools): scene_edit; Export plot and the 3D preview: scene_export (both
registered from here). SSE added: scene_field {key}, scene_field_style {key}, scene_sweep {running: [parameter, value]
| null} (a running sweep's value: on_event sweep_step, cleared by study_finished / study_failed and a document
replace).

Thread rule (app_state sub file "Read always"): request threads run only spec / schema / expressions / numpy geometry /
estimates. The document is read under `app.doc_lock`; the evaluation runs on a private spec copy outside it and is
cached per (document generation, revision, estimate inputs, mesh, sweep value, view, shown field plane and extent)."""
import copy
import html
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from ..app_state import canvas_texts
from ..app_state.canvas_edit import (DRAW_COLOR, PROFILE_COLOR, ROI_COLOR, default_profile_line, roi_geometry,
                                     roi_target)
from ..app_state.results_field import results_case_values
from ..app_state.results_study import adapted_mesh_estimates
from ..app_state.canvas_field import (color_indices, color_scale, colorbar_ticks, colormap_lut, dark_field,
                                      field_readout, field_title, shown_colormap, shown_unit, shown_zero, view_image,
                                      view_window)
from ..app_state.figure_view import axis_view_entry, colorbar_step
from ..app_state.canvas_model import (ELEMENT_EDGE_ALPHA, ELEMENT_RING_ALPHA, INFO_BOX_MAX_FRACTION, MIN_FRAME_FRACTION,
                                      SCALE_BAR_TOLERANCE,
                                      VIEW_AXES,
                                      VIEW_CUT_AXIS, VIEWS, TetrahedronCutCache, absorbing_layer, adapted_cells,
                                      cut_control, cut_position, element_mesh_lines, element_window_extent,
                                      evaluate, evaluation_inputs, fit_box, fit_state, mesh_view,
                                      highlighted_interface, interface_highlight, layer_choices, mapped_mesh_polylines,
                                      scale_bar_lengths, section_glyph, selection_view, shown_axes, shows_interface,
                                      view_node,
                                      split_markers, tensor_mesh_lines, tetrahedron_cut_plane, zoomed_preview)
from ..app_state.canvas_scene import (ABSORBING_FILL_RGBA, CUT_LINE_COLOR, GRID_LINE_RGBA, HIGHLIGHT_FILL_ALPHA,
                                      LABEL_FILL_RGBA, LAYER_SHADE_RGBA,
                                      FACE_LABEL_COLOR, HIGHLIGHT_COLOR, HOVER_COLOR, channel_glyph_type,
                                      enabled_features, field_cells, face_texts, glyph_color, glyph_geometry,
                                      glyph_symbol, highlight_request, material_color)
from ..app_state.canvas_sweep import (BUILD_MESH_TIP, MODEL_VALUES_TIP, RESULTS_SLIDER_TIP, SLIDER_TIP,
                                      model_values_enabled,
                                      shown_sweep_value, slider_rows, sweep_axes, sweep_status, valid_choice,
                                      value_estimates)
from ..app_state.document import mesh_of_node
from ..app_state.mesh_texts import field_mesh_name
from ..app_state.mesh_quality import (WORST_COLOR, MeshQualityCache, measures_for, quality_legend, quality_lut,
                                      quality_view, tensor_quality)
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.analytic import built_parameters
from ..model.expressions import error_message
from ..model.geometry import GEOMETRY_KINDS, drawn_object, expand_entities, is_array_copy
from ..model.schema import known_physics
from ..model.spec import PART_SEPARATOR
from ..viz.curve_figure import SCALE_BAR_GAP, SCALE_BAR_MARGIN, SCALE_BAR_PAD
from . import results_api   # FieldRefused; results_api never imports this module

_CACHED_MODELS = 8
_MODES = ('geometry', 'mesh', 'field')
# POST /api/scene/field refusal: a New / Open while the field was read (the read is the replaced model's)
_REPLACED_TEXT = 'The model was replaced while the field was read: it is not shown.'


def register(app):
    app.scene_field = _FieldState()      # the field the canvas field view shows (one per process)
    app.scene_cache = _ModelCache()
    app.scene_running = _RunningSweep()  # a running sweep's value
    app.scene_adapted = _AdaptedMeshes()
    app.tetrahedron_cuts = TetrahedronCutCache()
    app.mesh_quality = MeshQualityCache()   # per-element quality of the mesh view's drawings (Colour by quality)
    app.route('GET', '/api/scene', _get_scene, exact=True)
    app.route('GET', '/api/scene/selection', _get_selection, exact=True)
    app.route('GET', '/api/scene/material_view', _get_material_view, exact=True)
    app.route('GET', '/api/scene/hover', _get_hover, exact=True)
    app.route('GET', '/api/scene/readout', _get_readout, exact=True)
    app.route('POST', '/api/scene/toggle', _post_toggle, exact=True)
    app.route('POST', '/api/scene/field', _post_field, exact=True)
    app.route('POST', '/api/scene/field_style', _post_field_style, exact=True)
    app.route('GET', '/api/scene/field_image', _get_field_image, exact=True)
    app.route('GET', '/api/scene/mesh_view', _get_mesh_view, exact=True)
    app.route('POST', '/api/scene/build_mesh', _post_build_mesh, exact=True)
    app.route('GET', '/api/scene/figure_style', _get_figure_style, exact=True)
    app.route('POST', '/api/scene/figure_view', _post_figure_view, exact=True)
    with app.doc_lock:
        app.document.replaced.connect(app.scene_field.clear)
        app.document.replaced.connect(lambda *args: _set_running(app, None))
    app.on_event('sweep_step', lambda data, job: _on_sweep_step(app, data))
    app.on_event('study_finished', lambda data, job: _set_running(app, None))
    app.on_event('study_failed', lambda data, job: _set_running(app, None))
    app.static_scripts.append('canvas.js')
    from . import scene_draw, scene_edit, scene_export   # they use this module's evaluation (imported once complete)
    scene_edit.register(app)
    scene_draw.register(app)
    scene_export.register(app)
    from . import scene_transform   # canvas edits of existing geometry (edit_tools.js)
    scene_transform.register(app)


def _on_sweep_step(app, data):
    """A running sweep's step: the canvas shows that value until the study ends."""
    if data.get('current') is False:
        return
    _set_running(app, (str(data['parameter']), float(data['value'])))


def _set_running(app, running):
    """Set the running sweep value; SSE scene_sweep when it changed (sent by the hook itself: after the state)."""
    if app.scene_running.set(running):
        app.broadcast('scene_sweep', {'running': None if running is None else list(running)})


# ---- canvas state kept by the server ----
@dataclass(frozen=True)
class FieldStyle:
    """The Results panel's colours of the shown field."""
    colormap: str | None = None           # the override, None = the field's own
    symmetric: bool | None = None         # None = FieldInfo.signed
    color_range: tuple | None = None      # (low, high) replacing the field's own limits (a replay's fixed limits)


def _field_style(body) -> FieldStyle:
    """FieldStyle of a POST body {colormap, symmetric, color_range}; ValueError (400) for bad values."""
    colormap = body.get('colormap') or None
    if colormap is not None:
        colormap_lut(colormap)   # an unknown name raises before anything is read
    symmetric = body.get('symmetric')
    if symmetric is not None and not isinstance(symmetric, bool):
        raise ValueError(f'symmetric must be true, false or null, got {symmetric!r}')
    color_range = body.get('color_range')
    if color_range is not None:
        if not (isinstance(color_range, list) and len(color_range) == 2):
            raise ValueError(f'color_range must be [low, high] or null, got {color_range!r}')
        color_range = tuple(_finite(value, 'color_range') for value in color_range)
    return FieldStyle(colormap, symmetric, color_range)


class _FieldState:
    """The shown field (a CPU FieldData read on the worker), its cells and colours, and the results query it was read
    by; replaced as a whole under its lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.key = 0                  # bumped per shown field (canvas.js refetches the image on a new key)
        self.field = None
        self.cells = None             # canvas_scene.field_cells of the field: view images, hover, colour limits
        self.style = FieldStyle()
        self.sweep_value = None       # ((parameter, value), ...) of the shown results (a finished sweep's or a run of a
                                      # parameter study), None = the model
        self._query = None            # the POST /api/scene/field body (a results field query: animation_api's reads)

    def set(self, field, cells, style, sweep_value=None, query=None):
        """Show `field` with its `cells` (field_cells(field), computed by the caller outside doc_lock); `query` is the
        results field query it was read by (copied)."""
        query = None if query is None else copy.deepcopy(query)
        with self.lock:
            self.key += 1
            self.field, self.cells, self.style, self.sweep_value = field, cells, style, sweep_value
            self._query = query
            return self.key

    def set_style(self, style):
        """New colours of the shown field (same key: no re-read, no re-evaluation)."""
        with self.lock:
            self.style = style
            return self.key

    def clear(self, *args):
        with self.lock:
            self.key += 1
            self.field, self.cells, self.style, self.sweep_value = None, None, FieldStyle(), None
            self._query = None

    def snapshot(self):
        """(key, field, cells, style, sweep value)."""
        with self.lock:
            return self.key, self.field, self.cells, self.style, self.sweep_value

    def query(self):
        """(key, a copy of the results query the shown field was read by: the POST /api/scene/field body | None);
        compare the key with snapshot()'s, a field posted in between has another."""
        with self.lock:
            return self.key, None if self._query is None else copy.deepcopy(self._query)


class _RunningSweep:
    def __init__(self):
        self._lock = threading.Lock()
        self._value = None

    def get(self):
        with self._lock:
            return self._value

    def set(self, value) -> bool:
        with self._lock:
            changed, self._value = value != self._value, value
            return changed


class _AdaptedMeshes:
    """({mesh name: estimate}, level text) of the last study's mesh refinement level (results_study
    .adapted_mesh_estimates), computed once per (study summary, results spec) objects."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._value = ({}, '')

    def get(self, study, results_spec, registry):
        key = (id(study), id(results_spec))
        with self._lock:
            if key == self._key:
                return self._value
        value = adapted_mesh_estimates(results_spec, (study or {}).get('convergence') or None, registry)
        with self._lock:
            self._key, self._value = key, value
            self._refs = (study, results_spec)   # keep the objects alive: ids stay unique while cached
        return value


class _ModelCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._models = OrderedDict()

    def get(self, key):
        with self._lock:
            model = self._models.get(key)
            if model is not None:
                self._models.move_to_end(key)
            return model

    def put(self, key, model):
        with self._lock:
            self._models[key] = model
            while len(self._models) > _CACHED_MODELS:
                self._models.popitem(last=False)


@dataclass
class _View:
    """canvas.js' view choices."""
    mode: str
    view: str
    layer: tuple | None
    cuts: dict
    last_side: str | None
    choice: dict
    stretch: bool = False         # side views: 'Stretch z'
    field_mesh: bool = False      # field view: 'Show mesh'


def _view_query(req) -> _View:
    query = req.query or {}
    mode = query.get('mode') or 'geometry'
    if mode not in _MODES:
        raise ValueError(f'mode must be one of {", ".join(_MODES)}, got {mode!r}')
    view = query.get('view') or 'xy'
    if view not in VIEW_AXES:
        raise ValueError(f'view must be one of {", ".join(VIEW_AXES)}, got {view!r}')
    layer = None
    if query.get('layer'):
        parts = query['layer'].split(',')
        if len(parts) != 2:
            raise ValueError(f"layer must be '<z_lo>,<z_hi>', got {query['layer']!r}")
        layer = tuple(_finite(part, 'layer') for part in parts)
    cuts = {axis: _finite(query[f'cut_{axis}'], f'cut_{axis}') for axis in ('x', 'y') if query.get(f'cut_{axis}')}
    last_side = query.get('last_side') or None
    if last_side is not None and last_side not in ('xz', 'yz'):
        raise ValueError(f'last_side must be xz or yz, got {last_side!r}')
    choice = {}
    if query.get('sweep'):
        choice = json.loads(query['sweep'])
        if not isinstance(choice, dict) or not all(isinstance(index, int) for index in choice.values()):
            raise ValueError('sweep must be a JSON object {parameter: value index}')
    return _View(mode, view, layer, cuts, last_side, choice, query.get('stretch') in ('1', 'true'),
                 query.get('field_mesh') in ('1', 'true'))


def _finite(text, name):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {text!r}')
    return value


def _float_query(req, key, required=True):
    text = (req.query or {}).get(key)
    if text is None or text == '':
        if required:
            raise ValueError(f'missing query parameter {key!r}')
        return None
    return _finite(text, key)


# ---- evaluation ----
@dataclass(eq=False)
class _Shown:
    """One evaluated canvas view and what was read with it under doc_lock."""
    model: object
    view: _View
    spec: object                 # the model's private spec copy
    registry: object
    node: tuple
    node_view: str | None        # canvas_model.selection_view: the view the selected tree node asks for
    field_key: int
    has_field: bool              # a field is shown (in any mode: the Results node switches to it)
    field: object                # FieldData shown in the field view (None otherwise)
    cells: object                # canvas_scene.NativeCells of the field (None otherwise)
    colormap: str | None
    axes: tuple                  # sweep_axes
    choice: dict                 # valid sweep choice
    parameters: dict             # the document's parameters (slider labels)
    sweep_status: object         # canvas_sweep.SweepStatus or None without sweep sliders
    drawing: object              # mesh_store.MeshDrawing of the mesh view (None: none)
    element_status: str          # mesh view status line of an element mesh not drawn yet
    running: tuple | None = None  # a running sweep's (parameter, value)
    field_drawing: object = None  # field view 'Show mesh': the worker session's elements of the field's mesh
    adapted: object = None        # the results' mesh refinement level estimate of the shown mesh (None: the model's)
    level_text: str = ''          # 'mesh refinement level k' of `adapted`
    generation: int = 0           # app.document_generation (canvas.js drops its view choices on a new document)
    results_values: tuple | None = None   # field view: ((parameter, value), ...) of the shown sweep results or run


def _shown(app, view) -> _Shown:
    """Evaluate the document in the canvas view: inputs read under doc_lock (spec copied), evaluated outside it,
    cached (EvaluatedModel caches preview masks: the same cached model serves concurrent requests)."""
    field_key, field, cells, style, results_values = app.scene_field.snapshot()
    running = app.scene_running.get()
    has_field = field is not None
    if view.mode != 'field':
        field = cells = None
    field_mesh = view.mode == 'field' and view.field_mesh and field is not None
    store = getattr(app, 'mesh_store', None)
    with app.doc_lock:
        document = app.document
        spec = document.spec
        node = tuple(document.current_node or ())
        wanted_view = selection_view(document)   # the view the selected tree node asks for (None: keep the shown one)
        mesh_name = None
        if field is not None:
            name = field_mesh_name(field, spec)
            mesh_name = name if any(mesh_spec.name == name for mesh_spec in spec.meshes) else None
        mesh_name = mesh_name or mesh_of_node(spec, node) or document.default_mesh_name()
        axes = sweep_axes(spec)
        choice = valid_choice(view.choice, axes)
        sweep_value = shown_sweep_value(axes, choice, view.mode, running, results_values)
        estimates = value_estimates(document, sweep_value)
        # the evaluation reads the shown field's plane (view, cut, layer) and display extent only: a new frame of the
        # same plane (live fields, replay) reuses the model
        field_inputs = None if field is None else (None if field.plane is None else tuple(field.plane), cells.extent)
        key = (app.document_generation, document.revision, document.estimate_inputs_version, mesh_name, sweep_value,
               view.mode == 'field', field_inputs, view.view, view.layer, tuple(sorted(view.cuts.items())))
        cached = app.scene_cache.get(key)
        inputs = None if cached is not None else evaluation_inputs(document, mesh_name, sweep_value, estimates,
                                                                   copy_spec=True)
        status = sweep_status(document, estimates, mesh_name, store, running) if axes else None
        source = document if estimates is None else estimates
        mesh = source.mesh_estimate(mesh_name)[0] if mesh_name is not None else None
        drawing, element_status, field_drawing = None, '', None
        if field_mesh and store is not None:
            field_drawing = store.built_drawing(mesh_name)
        if ((view.mode == 'mesh' or field_mesh) and mesh is not None
                and mesh.kind in (TRIANGLE_MESH, TETRAHEDRON_MESH)):
            drawing = store.drawing(mesh_name, estimates) if store is not None else None
            if drawing is None and view.mode == 'mesh':   # may ask the store for an automatic preview (its timer)
                element_status = canvas_texts.element_mesh_status(store, mesh_name, estimates, view.mode, mesh.kind)
        parameters = dict(document.parameters())
        registry = document.registry
        bridge = app.results_bridge()   # none after a New / Open: no old refinement meshes
        study, results_spec = bridge.last_study_summary, bridge.results_spec
        generation = app.document_generation
    adapted_meshes, level_text = app.scene_adapted.get(study, results_spec, registry)
    adapted = adapted_meshes.get(mesh_name)
    if cached is None:
        model = evaluate(inputs, view.mode, view.view, view.layer, view.cuts, field,
                         None if cells is None else cells.extent)
        cached = (model, inputs.spec)
        app.scene_cache.put(key, cached)
    model, spec = cached
    return _Shown(model, view, spec, registry, node, wanted_view, field_key, has_field, field, cells,
                  style.colormap, axes, choice, parameters, status, drawing, element_status, running, field_drawing,
                  adapted, level_text if adapted is not None else '', generation,
                  results_values if field is not None else None)


# ---- JSON ----
def _css_rgba(rgba):
    red, green, blue, alpha = rgba
    return f'rgba({red},{green},{blue},{alpha / 255:.3g})'


# the canvas' drawing style (app_state.canvas_scene / canvas_model)
_STYLE = {'cut_line': CUT_LINE_COLOR, 'layer_shade': _css_rgba(LAYER_SHADE_RGBA),
          'absorbing_fill': _css_rgba(ABSORBING_FILL_RGBA), 'highlight_fill_alpha': HIGHLIGHT_FILL_ALPHA,
          'grid_line_alpha': GRID_LINE_RGBA[3] / 255, 'grid_line_rgb': list(GRID_LINE_RGBA[:3]),
          'label_fill': _css_rgba(LABEL_FILL_RGBA), 'min_frame_fraction': MIN_FRAME_FRACTION,
          'info_max_fraction': INFO_BOX_MAX_FRACTION}


class _Polylines:
    """All polylines of one response in one float64 (N, 2) array + int32 starts (P + 1): an item refers to the
    contiguous run [first, first + count) of polyline indices."""

    def __init__(self):
        self._lines = []

    def add(self, polylines) -> list:
        first = len(self._lines)
        for polyline in polylines:
            array = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
            if len(array):
                self._lines.append(array)
        return [first, len(self._lines) - first]

    def json(self, app):
        points = np.concatenate(self._lines) if self._lines else np.zeros((0, 2))
        starts = np.zeros(len(self._lines) + 1, dtype=np.int32)
        starts[1:] = np.cumsum([len(line) for line in self._lines])
        return {'points': _array_ref(app, points), 'starts': _array_ref(app, starts)}


def _array_ref(app, array):
    array = np.ascontiguousarray(array)
    return {'$array': app.store_array(array), 'shape': list(array.shape), 'dtype': array.dtype.name}


def _scene_json(app, shown):
    """The /api/scene payload (arrays stored per response: the ArrayStore keeps views, no copies)."""
    model, view, spec = shown.model, shown.view, shown.spec
    mode = view.mode
    field = shown.field
    valid = model.size_x is not None
    u_axis, v_axis = shown_axes(model, mode, field)
    base = {'generation': shown.generation, 'revision': model.revision, 'valid': valid, 'mode': mode, 'node_view': shown.node_view,
            # the tree node each view button / Study > Show ... selects (the view follows the tree's selection)
            'view_nodes': {name: list(view_node(name, model.mesh_name)) for name in ('geometry', 'mesh', 'field')},
            'banner': canvas_texts.banner_lines('', model.problems), 'title': '',
            'dimensions': spec.dimensions if spec is not None else None, 'scale': model.scale, 'unit': model.unit,
            'axes': [u_axis, v_axis], 'mesh_name': model.mesh_name, 'highlight_color': HIGHLIGHT_COLOR,
            'face_label_color': FACE_LABEL_COLOR, 'field_key': shown.field_key if field is not None else None,
            'dark': mode == 'field' and dark_field(field, shown.colormap),
            'has_field': shown.has_field, 'scale_bar': [list(entry) for entry in scale_bar_lengths(1.0)],
            'sweep': _sweep_json(shown), 'badge': None, 'legend': [], 'view': _view_json(model, mode),
            'hover_color': HOVER_COLOR, 'edit_colors': {'roi': ROI_COLOR, 'draw': DRAW_COLOR, 'profile': PROFILE_COLOR},
            'style': _STYLE,
            'edit_hint': canvas_texts.SIDE_VIEW_EDIT_HINT, 'draw_allowed': valid and model.view == 'xy',
            'stretched': False, 'field_cuts': None,
            'field_name': None if field is None else f'{field.physics}.{field.component}'}
    legend = base['legend']
    if spec is not None:
        base['badge'] = canvas_texts.mesh_badge(spec, shown.registry, model, mode, shown.node, shown.adapted,
                                                shown.level_text)
    if mode == 'field':
        legend.append(html.escape(canvas_texts.FIELD_VIEW_HINT if field is not None else canvas_texts.NO_FIELD_TEXT))
        if field is not None:
            base['title'] = field_title(field, spec, shown.level_text, zero=shown_zero(field, _celsius(app)))
    if not valid:
        return base
    lines = _Polylines()
    plane_key, detail, boxes = fit_state(model, mode, None if shown.cells is None else shown.cells.extent,
                                         view.stretch)
    base['stretched'] = bool(plane_key[3])
    if mode == 'field' and model.size_z is not None:   # the cut each view choice requests
        base['field_cuts'] = {name: (['z', None] if name not in VIEW_CUT_AXIS else
                                     [VIEW_CUT_AXIS[name], float(cut_position(model, VIEW_CUT_AXIS[name], view.cuts))])
                              for name in VIEW_AXES}
    base['fit'] = {'plane': json.dumps(plane_key, default=str), 'detail': json.dumps(detail, default=str),
                   'sweep': json.dumps(model.sweep_value), 'box': fit_box(boxes)}
    base.update({'extent': list(model.plane_extent()), 'size': list(model.plane_size()), 'scene_axes':
                 list(model.scene_axes), 'coordinates': spec.domain.coordinates})
    base['domain'] = lines.add(model.domain_outline())
    base['objects'] = _objects_json(model, mode, lines)
    base['faces'] = _faces_json(model, spec, shown.registry, lines)
    base['selections'] = [{'name': selection.name, 'kind': selection.kind, 'side': selection.side,
                           'entities': _expanded(spec, selection.entities)} for selection in spec.selections]
    base['features'] = []
    base['preview'] = None
    base['absorbing'] = None
    if mode == 'geometry':
        base['title'] = canvas_texts.geometry_title(spec, model)
        base['features'] = _features_json(model, spec, shown.registry, lines, base['banner'])
        base['materials'], base['preview'] = _materials_json(app, model, spec)
        legend_entry = canvas_texts.materials_legend(model.preview)
        if legend_entry is not None:
            legend.append(canvas_texts.materials_legend_html(legend_entry))
        rings, kind = absorbing_layer(model)
        text = canvas_texts.absorbing_text(model, kind)
        base['absorbing'] = {'rings': [list(ring) for ring in rings]} if rings else None
        if text:
            legend.append(html.escape(text))
    if mode == 'mesh':
        base['title'] = canvas_texts.mesh_title(spec, model)
    found = _shown_mesh_source(app, shown)
    if found is not None:
        source, polylines, mesh_lines = found
        base['mesh'] = _mesh_json(shown, source, polylines, lines)
        # 'Show mesh' over the field: one legend line
        legend.extend(html.escape(line) for line in (mesh_lines if mode == 'mesh' else mesh_lines[:1]))
    if mode != 'field' and model.size_z is not None:
        text = canvas_texts.view_links_text(model, view.last_side)
        if text:
            legend.append(html.escape(text))
        cut = canvas_texts.cut_line(model, view.last_side, view.cuts)
        base['cut_line'] = None if cut is None else {'axis': cut[0], 'position': cut[1], 'high': cut[2]}
        base['layer_shade'] = (list(model.layer) if model.view != 'xy' and model.layer is not None else None)
    if (u_axis, v_axis) != tuple(model.scene_axes):   # a 3D side cut of an earlier build on a now-2D model
        legend.append(html.escape(canvas_texts.SIDE_CUT_LEGEND))
        base['outlines_hidden'] = True
    base['lines'] = lines.json(app)
    return base


def _get_figure_style(app, req):
    """The canvas Figure style as drawn: every PlotStyle field (defaults filled in) and the scale bar's derived style."""
    style = app.app_settings.plot_style('canvas_plot_style')
    return {'style': style.to_dict(), 'scale_bar': _scale_bar_style(style)}


def _post_figure_view(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    scale, unit = _finite(body.get('scale'), 'scale'), str(body.get('unit') or 'm')
    if not scale > 0.0:
        raise ValueError(f'scale must be above 0, got {scale}')
    changes = {}
    if body.get('axes'):
        axes = {str(name): axis_view_entry(str(name), entry['texts'], scale, unit,
                                           tuple(_finite(value, 'extent') for value in entry['extent']))
                for name, entry in body['axes'].items()}
        kept = {**app.app_settings.plot_style('canvas_plot_style').axis_view, **axes}
        changes['axis_view'] = {name: entry for name, entry in kept.items() if any(part is not None for part in entry)}
    if body.get('colorbar_step') is not None:
        levels = body.get('levels') or {'low': 0.0, 'high': 0.0, 'log': False}
        changes['colorbar_step'] = colorbar_step(body['colorbar_step'], float(levels['low']), float(levels['high']),
                                                 bool(levels['log']), str(levels.get('unit') or ''))
    return {'style': app.app_settings.set('canvas_plot_style', changes)}


def _scale_bar_style(style):
    """The canvas_plot_style's scale bar (sizes in pt) and the layout constants of viz.curve_figure.scale_bar_layout /
    scale_bar_origin, which canvas.js mirrors."""
    return {'location': style.scale_bar_location,
            'fraction': 0.01 * style.scale_bar_length, 'width': style.scale_bar_width, 'bar_color': style.bar_color(),
            'font_size': style.scale_bar_font_size, 'bold': bool(style.scale_bar_bold),
            'text_color': style.scale_bar_text_color, 'box': bool(style.scale_bar_box), 'background': style.background,
            'font_family': style.font_family, 'tolerance': SCALE_BAR_TOLERANCE, 'margin': SCALE_BAR_MARGIN,
            'pad': SCALE_BAR_PAD, 'gap': SCALE_BAR_GAP}


def _view_json(model, mode):
    """3D view row: views, the shown one, Layer selector (top view) or the cut box (side views, a field's z cut)."""
    if model.size_z is None:
        return None
    control = cut_control(model, mode)
    return {'views': [list(entry) for entry in VIEWS], 'view': model.view,
            'layers': [[label, None if layer is None else list(layer)] for label, layer in layer_choices(model)],
            'layer': None if model.layer is None else list(model.layer), 'field_cut': model.field_cut,
            'cut': control}


def _sweep_json(shown):
    """Sweep slider rows, Model values and Build mesh state, the size / memory line (None without a sweep)."""
    if not shown.axes:
        return None
    results_values = shown.results_values
    rows = slider_rows(shown.axes, shown.choice, shown.parameters, shown.running, results_values)
    values_of = dict(shown.axes)
    shown_names = dict(results_values or ())   # their slider picks the shown results' sweep value
    status = shown.sweep_status
    return {'running': None if shown.running is None else list(shown.running),
            'rows': [{'parameter': row.parameter, 'count': row.count, 'index': row.index, 'text': row.text,
                      'enabled': row.enabled, 'values': list(values_of[row.parameter]),
                      'results': row.parameter in shown_names,
                      'tip': (RESULTS_SLIDER_TIP if row.parameter in shown_names else SLIDER_TIP).format(
                          parameter=row.parameter)} for row in rows],
            'choice': shown.choice,
            'model_values': results_values is None and model_values_enabled(shown.choice, shown.running),
            'model_values_tip': MODEL_VALUES_TIP, 'build_mesh_tip': BUILD_MESH_TIP,
            'status': None if status is None else {'text': status.text, 'over': status.over,
                                                   'build_mesh': status.build_mesh,
                                                   'build_mesh_enabled': status.build_mesh_enabled}}


def _expanded(spec, entities):
    try:
        return expand_entities(spec, entities)
    except (ValueError, TypeError):
        return []


def _objects_json(model, mode, lines):
    objects = []
    for name, shape in model.shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        hidden = name in model.hidden
        entry = {'name': name, 'kind': shape.kind, 'entity_kind': kind.entity_kind, 'composite': kind.composite,
                 'consumed': name in model.consumed, 'hidden': hidden, 'array_copy': is_array_copy(name),
                 'lines': lines.add(model.outlines.get(name, []))}
        if kind.composite and mode == 'geometry' and not hidden and PART_SEPARATOR not in name:
            try:
                entry['label'] = [float(value) for value in model.label_point(name)]   # (u, v) of its name
            except (ValueError, KeyError):
                pass
        objects.append(entry)
    return objects


def _faces_json(model, spec, registry, lines):
    """Outer faces of the shown plane: polyline, texts and the edge they label (0..3 = lo u, hi u, lo v, hi v of the
    plane; None on a mapped domain: centred, unrotated)."""
    texts = face_texts(spec, registry)
    result = []
    for face, segment in model.face_segments().items():
        anchor = segment.mean(axis=0) if len(segment) == 2 else segment[len(segment) // 2]
        side = model.plane_faces.index(face) if model.domain_map is None and face in model.plane_faces else None
        result.append({'name': face, 'lines': lines.add([segment]), 'texts': texts.get(face, []),
                       'anchor': [float(anchor[0]), float(anchor[1])], 'side': side})
    return result


def _features_json(model, spec, registry, lines, problems):
    """Glyphs of the enabled features (canvas_scene.glyph_geometry; side views: canvas_model.section_glyph)."""
    result = []
    for physics, physics_type in known_physics(spec, registry):
        for feature, feature_type, entities in enabled_features(spec, physics, physics_type):
            color = glyph_color(feature_type)
            glyph_type = channel_glyph_type(registry, physics, feature, feature_type)
            entry = {'physics': physics.name, 'name': feature.name, 'color': color, 'glyphs': []}
            for entity in entities:
                shape = model.shapes.get(entity)
                if shape is None or entity in model.hidden:
                    continue
                try:
                    glyph = (glyph_geometry(model, glyph_type, shape) if model.view == 'xy'
                             else section_glyph(model, glyph_type, shape))
                except (ValueError, KeyError) as exc:
                    problems.append(f'Feature {feature.name!r} on {entity!r}: {error_message(exc)}')
                    continue
                if glyph is not None:
                    entry['glyphs'].append({'object': entity, 'lines': lines.add(glyph['polylines']),
                                            'points': [[float(p[0]), float(p[1])] for p in glyph['points']],
                                            'style': glyph['style'], 'line_width': glyph['width'],
                                            'symbol': glyph_symbol(glyph_type), 'anchor': list(glyph['anchor'])})
            result.append(entry)
    return result


def _materials_json(app, model, spec):
    """([{name, color, entities, shown}], preview {index, extent, names, colors} or None): colour by position among
    the preview's material names, image value 0 = no material."""
    names = [] if model.preview is None else list(model.preview[1])
    colors = {name: material_color(index) for index, name in enumerate(names)}
    materials = [{'name': material.name, 'color': colors.get(material.name), 'shown': material.name in colors,
                  'entities': _expanded(spec, material.selection)} for material in spec.materials]
    if model.preview is None:
        return materials, None
    index_image, _, extent = model.preview
    dtype = np.uint8 if len(names) < 255 else np.uint16
    return materials, {'index': _array_ref(app, index_image.astype(dtype)),
                       'extent': [float(value) for value in extent], 'names': names,
                       'colors': [colors[name] for name in names]}


# ---- mesh view ----
def _shows_mesh(shown):
    """'mesh' (mesh view), 'field' (field view 'Show mesh' over the field, not over a side cut of an earlier 3D build)
    or None: which mesh drawing the view has."""
    model, view, field = shown.model, shown.view, shown.field
    if model.size_x is None:
        return None
    if view.mode == 'mesh':
        return 'mesh'
    if (view.mode == 'field' and field is not None and view.field_mesh
            and tuple(shown_axes(model, 'field', field)) == tuple(model.scene_axes)):
        return 'field'
    return None


def _field_mesh_source(app, shown):
    """Field view 'Show mesh': the worker session's elements of the field's mesh, else the tensor cells of the results'
    last mesh refinement level (legend prefixed by it), else the model's mesh."""
    if shown.field_drawing is not None:
        return _mesh_source(app, shown, shown.field_drawing)
    adapted = shown.adapted
    if adapted is not None and adapted.kind == TENSOR_MESH:
        model = replace(shown.model, mesh=adapted, cells=adapted_cells(adapted))
        source, polylines, texts = _mesh_source(app, replace(shown, model=model))
        return source, polylines, [f'{shown.level_text.capitalize()}: {text}' for text in texts]
    return _mesh_source(app, shown)


def _mesh_source(app, shown, drawing=None):
    """(canvas_model.MeshLines or None, polylines [m] of a polar / spherical mesh or None, legend lines (plain)) of the
    shown mesh; drawing: a MeshDrawing to draw instead of the shown one (the field's built mesh)."""
    model = shown.model
    mesh = model.mesh
    if drawing is not None or (mesh is not None and mesh.kind in (TRIANGLE_MESH, TETRAHEDRON_MESH)):
        drawing = drawing if drawing is not None else shown.drawing
        if drawing is None:
            return None, None, [canvas_texts.element_estimate_text(mesh), shown.element_status]
        if drawing.kind == TETRAHEDRON_MESH:
            axis, position = tetrahedron_cut_plane(model, shown.view.mode, shown.field)
            segments, shell = app.tetrahedron_cuts.cut(drawing.lines, axis, position, model.scene_axes)
            sets = ((shell, ELEMENT_RING_ALPHA), (segments, ELEMENT_EDGE_ALPHA))
            texts = canvas_texts.tetrahedron_cut_texts(drawing, axis, position)
        else:
            sets = ((drawing.lines.ring_segments, ELEMENT_RING_ALPHA), (drawing.lines.segments, ELEMENT_EDGE_ALPHA))
            texts = canvas_texts.triangle_drawing_texts(drawing)
        return element_mesh_lines(sets, element_window_extent(drawing, model.scene_axes)), None, texts
    if mesh is not None and model.domain_map is not None:
        polylines, r_step, angle_step = mapped_mesh_polylines(model)
        return None, polylines, canvas_texts.mapped_mesh_texts(mesh, model.domain_map, r_step, angle_step)
    source = tensor_mesh_lines(model)
    if source is None:
        return None, None, [canvas_texts.MESH_UNAVAILABLE_TEXT]
    return source, None, canvas_texts.tensor_mesh_texts(model, mesh)


def _shown_mesh_source(app, shown):
    """_mesh_source of what the view draws (_shows_mesh), None without a mesh drawing."""
    kind = _shows_mesh(shown)
    if kind is None:
        return None
    return _mesh_source(app, shown) if kind == 'mesh' else _field_mesh_source(app, shown)


def _mesh_frame(model):
    """{origin, length} [m]: mesh segments travel normalised, (p - origin) / length, as float32."""
    u0, u1, v0, v1 = model.plane_extent()
    return {'origin': [0.5 * (u0 + u1), 0.5 * (v0 + v1)], 'length': max(u1 - u0, v1 - v0, 1e-300)}


def _mesh_json(shown, source, polylines, lines):
    """The scene's mesh drawing: {frame, window: [u0, u1, v0, v1] dashed | null, polylines: run (polar / spherical
    meshes) | null, viewed: GET /api/scene/mesh_view draws the lines per view, quality_measures: [{name, label, tip}]
    the mesh view can colour by (mesh_quality.measures_for its kind; [] elsewhere)}."""
    kind = _quality_kind(shown, source)
    return {'frame': _mesh_frame(shown.model), 'viewed': source is not None,
            'window': None if source is None else [float(value) for value in source.window],
            'polylines': None if polylines is None else lines.add(polylines),
            'quality_measures': [{'name': measure.name, 'label': measure.label, 'tip': measure.explanation}
                                 for measure in (measures_for(kind) if kind is not None else ())]}


def _quality_kind(shown, source):
    """Mesh kind the mesh view colours by quality (a drawn element mesh, a tensor grid), None otherwise."""
    if shown.view.mode != 'mesh' or source is None:
        return None
    if source.u_edges is not None:
        return TENSOR_MESH
    return shown.drawing.kind if shown.drawing is not None else None


def _quality_json(app, shown, source, name, view_range, pixels, frame):
    """The mesh view's `quality` block (mesh_quality.quality_view / quality_legend) of measure `name`."""
    kind = _quality_kind(shown, source)
    if kind is None:
        raise ValueError('Colour by quality needs the mesh view of a drawn triangle, tetrahedron or tensor mesh')
    if kind == TENSOR_MESH:
        quality = tensor_quality(name, source.u_edges, source.v_edges)
    else:
        cut = None
        if kind == TETRAHEDRON_MESH:
            axis, position = tetrahedron_cut_plane(shown.model, shown.view.mode, shown.field)
            cut = (axis, position, tuple(shown.model.scene_axes))
        quality = app.mesh_quality.elements(shown.drawing.lines, kind, name, cut)
    drawn = quality_view(quality, view_range, pixels)
    origin, length = np.asarray(frame['origin']), frame['length']

    def normalised(polygons):
        return _array_ref(app, ((polygons - origin) / length).astype(np.float32))
    return {'measure': name, 'polygons': normalised(drawn.polygons), 'levels': _array_ref(app, drawn.levels),
            'image': None if drawn.image is None else _array_ref(app, drawn.image),
            'extent': None if drawn.image_extent is None else [float(value) for value in drawn.image_extent],
            'worst': normalised(drawn.worst), 'worst_color': WORST_COLOR, 'lut': _array_ref(app, quality_lut()),
            'legend': quality_legend(quality)}


def _get_mesh_view(app, req):
    """The view's mesh lines (canvas_model.mesh_view: lines at least MESH_LINE_MIN_PX apart, a shade for the rest) at
    the query's view (u0..v1 [m], nu / nv: the plot's CSS pixels) -> {frame, sets: [{segments (float32 (2k, 2)
    normalised: (p - origin) / length), alpha}], shade: {image uint8 alpha (n_u, n_v), extent} | null, quality:
    _quality_json | null (asked by ?quality=<measure>)}."""
    view_range, pixels = _view_pixels(req)
    shown = _shown(app, _view_query(req))
    found = _shown_mesh_source(app, shown)
    frame = _mesh_frame(shown.model)
    result = {'frame': frame, 'sets': [], 'shade': None, 'quality': None}
    if found is None or found[0] is None:
        return result
    measure = (req.query or {}).get('quality')
    if measure:
        result['quality'] = _quality_json(app, shown, found[0], measure, view_range, pixels, frame)
    drawn = mesh_view(found[0], view_range, pixels)
    origin, length = np.asarray(frame['origin']), frame['length']
    for segments, alpha in drawn.sets:
        normalised = ((segments - origin) / length).astype(np.float32)
        result['sets'].append({'segments': _array_ref(app, normalised), 'alpha': alpha})
    if drawn.shade is not None:
        result['shade'] = {'image': _array_ref(app, drawn.shade),
                           'extent': [float(value) for value in drawn.shade_extent]}
    return result


# ---- selection highlight ----
def _selection_inputs(app):
    """Under doc_lock: (node, group, highlight entities, fill domains, wanted selection kind) of the canvas
    (canvas_scene.highlight_request)."""
    with app.doc_lock:
        document = app.document
        node = tuple(document.current_node or ())
        try:
            wanted = document.selection_kind(node) if node else None
        except (KeyError, ValueError):
            wanted = None
        entities, fill = highlight_request(document)
        return node, list(document.geometry_group), entities, fill, wanted


def _zoomed_model(req, shown):
    """canvas_model.zoomed_preview of the query's view (u0..v1, nu, nv); None without one or where it does not apply."""
    if shown.model.size_x is None or not (req.query or {}).get('u0'):
        return None
    return zoomed_preview(shown.model, shown.spec, *_view_pixels(req))


def _get_material_view(app, req):
    """{preview: {index, extent, names, colors} | null}: the material image of the viewed part at screen pixels."""
    shown = _shown(app, _view_query(req))
    zoomed = _zoomed_model(req, shown)
    return {'revision': shown.model.revision,
            'preview': None if zoomed is None else _materials_json(app, zoomed, shown.spec)[1]}


def _selection_json(app, shown, zoomed=None):
    """Highlight of the current node: an interface selection's outline segments and read side band (2D top views), else
    the entities (_entities_json); the editable ROI of a geometry node (roi_target)."""
    model = shown.model
    node, group, entities, fill, wanted = _selection_inputs(app)
    result = {'revision': model.revision, 'node': list(node), 'group': group, 'wanted_kind': wanted,
              'entities': entities, 'faces': [], 'objects': [], 'points': [], 'all': False, 'mask': None,
              'interface': None, 'roi': None, 'roi_hint': ''}
    if model.size_x is None:
        return result
    shape, result['roi_hint'] = roi_target(shown.spec, node, model, shown.view.mode)
    if shape is not None:
        result['roi'] = {'name': shape.name, 'kind': shape.kind, 'geometry': roi_geometry(shape, 1.0)}
    if not entities:
        return result
    interface = highlighted_interface(shown.spec, node, entities)
    if shows_interface(model, interface):
        segments, band = interface_highlight(model, shown.spec, interface)
        result['interface'] = {'segments': _array_ref(app, np.asarray(segments, dtype=np.float64).reshape(-1, 2))}
        if band is not None and band.any():
            result['mask'] = _array_ref(app, band.astype(np.uint8))
            result['mask_extent'] = [float(value) for value in model.preview[2]]
        return result
    result.update(_entities_json(app, shown, entities, fill, zoomed))
    return result


def _get_hover(app, req):
    """?node=<JSON path> (its highlight_request) | entities=<JSON list>&fill=1: hover highlight of a settings / tree
    entry (drawn dashed in HOVER_COLOR)."""
    query = req.query or {}
    shown = _shown(app, _view_query(req))
    if query.get('node'):
        path = json.loads(query['node'])
        if not isinstance(path, list):
            raise ValueError('node must be a JSON list (a tree path)')
        with app.doc_lock:
            entities, fill = highlight_request(app.document, tuple(str(part) for part in path))
    else:
        entities = json.loads(query.get('entities') or '[]')
        if not isinstance(entities, list) or not all(isinstance(entity, str) for entity in entities):
            raise ValueError('entities must be a JSON list of names')
        fill = query.get('fill') in ('1', 'true')
    result = {'revision': shown.model.revision, 'entities': list(entities), 'faces': [], 'objects': [], 'points': [],
              'all': False, 'mask': None}
    if shown.model.size_x is not None and entities:
        result.update(_entities_json(app, shown, entities, fill, _zoomed_model(req, shown)))
    return result


def _entities_json(app, shown, entities, fill, zoomed=None):
    """Faces / objects / points of `entities`, 'all', and the translucent domain fill as a uint8 mask on the preview
    grid of `zoomed` (_zoomed_model; None: the whole plane's)."""
    model = shown.model
    fill_model = model if zoomed is None else zoomed
    result = {'faces': [], 'objects': [], 'points': [], 'all': False, 'mask': None}
    expanded = _expanded(shown.spec, entities)
    faces = model.face_segments()
    mask = None
    for entity in expanded:
        if entity not in model.shapes:   # a part of a composite that no list names yet: the object itself
            entity = drawn_object(entity)
        if entity in faces:
            result['faces'].append(entity)
            continue
        if entity == 'all':
            result['all'] = True
            pixels = fill_model.domain_pixels()
            if pixels is not None:
                mask = pixels.copy() if mask is None else (mask | pixels)
            continue
        shape = model.shapes.get(entity)
        if shape is None or entity in model.hidden:
            continue
        entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
        if entity_kind == 'point':
            _, markers = split_markers(model.outlines.get(entity, []))
            result['points'].extend([float(marker[0]), float(marker[1])] for marker in markers)
            continue
        result['objects'].append(entity)
        if entity_kind == 'domain' and fill:
            object_mask = fill_model.preview_mask(entity)
            if object_mask is not None:
                mask = object_mask.copy() if mask is None else (mask | object_mask)
    if mask is not None and mask.any():
        result['mask'] = _array_ref(app, mask.astype(np.uint8))
        result['mask_extent'] = [float(value) for value in fill_model.preview[2]]
    return result


# ---- routes ----
def _get_scene(app, req):
    return _scene_json(app, _shown(app, _view_query(req)))


def _get_selection(app, req):
    shown = _shown(app, _view_query(req))
    return _selection_json(app, shown, _zoomed_model(req, shown))


def _get_readout(app, req):
    """?x=&y= [m]: the canvas' hover line (position, then the field value, mesh cell or material under it)."""
    x, y = _float_query(req, 'x'), _float_query(req, 'y')
    shown = _shown(app, _view_query(req))
    model, mode = shown.model, shown.view.mode
    u_axis, v_axis = shown_axes(model, mode, shown.field)
    text = canvas_texts.position_text(u_axis, v_axis, x, y, model.scale, model.unit)
    detail = ''
    if mode == 'field' and shown.cells is not None:
        cells = shown.cells
        detail = field_readout(shown.field, cells.values, cells.extent, cells, x, y,
                               shown_zero(shown.field, _celsius(app)))
    elif mode == 'mesh' and model.cells is not None:
        detail = canvas_texts.mesh_readout(model, x, y)
    elif mode == 'geometry' and model.preview is not None:
        detail = canvas_texts.material_readout(model, x, y)
    return {'text': f'{text}   {detail}' if detail else text}


def _post_toggle(app, req):
    """{path, entity}: toggle the entity in the node's selection (one undoable edit)."""
    body = req.json or {}
    path, entity = body.get('path'), body.get('entity')
    if not isinstance(path, list) or not path or not isinstance(entity, str) or not entity:
        raise ValueError("toggle needs {path: [...], entity: '<name>'}")
    with app.doc_lock:
        app.document.toggle_selection_entity(tuple(str(part) for part in path), entity)
        return {'ok': True, 'selection': list(app.document.selection_of(tuple(path)))}


# ---- field view ----
def _post_field(app, req):
    """{the GET /api/results/field query of the field results.js shows (physics, component, plane, snapshot, kept,
    unfold, live, dft, ...), colormap, symmetric, color_range (FieldStyle), sweep_value:
    [[parameter, value], ...] | null}:
    read that field as the Field tab does (app.read_results_field: its reads and refusals) and show it in the canvas
    field view, its geometry at the sweep value or the run of the results."""
    body = req.json if isinstance(req.json, dict) else {}
    style = _field_style(body)   # bad values refused before the worker read
    with app.doc_lock:   # a New / Open during the read clears the shown field: this read is then not shown
        generation = app.document_generation
    try:   # the Field tab's read (session / snapshot / kept / live / DFT rules, unfold) on the worker
        field, note = app.read_results_field(body)
    except results_api.FieldRefused as refused:
        return {'available': False, 'message': str(refused)}
    sweep_value = body.get('sweep_value')
    if sweep_value is not None:
        if not (isinstance(sweep_value, list) and all(
                isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str) for pair in sweep_value)):
            raise ValueError(f'sweep_value must be [[parameter, value], ...], got {sweep_value!r}')
        sweep_value = tuple((name, float(value)) for name, value in sweep_value)
    else:
        kept = body.get('kept')
        bridge = app.results_bridge()   # none after a New / Open: no old sweep value
        study, results_spec = bridge.last_study_summary, bridge.results_spec
        # a kept sweep value's snapshots: that value; the session of a finished sweep: its last value, which the study
        # summary's parameters record (results_field.results_case_values; a running sweep's value wins anyway)
        session_parameters = None if results_spec is None else built_parameters(results_spec, study)
        sweep_value = results_case_values(study, None if kept in (None, '') else int(kept), session_parameters)
    cells = field_cells(field)
    with app.doc_lock:   # checked and set under the lock: document.replaced (scene_field.clear) runs under it
        if app.document_generation != generation:
            return {'available': False, 'message': _REPLACED_TEXT}
        key = app.scene_field.set(field, cells, style, sweep_value, body)
        app.broadcast('scene_field', {'key': key})   # never blocks; before any later replace's events
    return {'available': True, 'key': key, 'note': note}


def _post_field_style(app, req):
    """{colormap, symmetric, color_range}: the Results panel's colours of the shown field (no re-read)."""
    body = req.json if isinstance(req.json, dict) else {}
    key = app.scene_field.set_style(_field_style(body))
    app.broadcast('scene_field_style', {'key': key})
    return {'key': key}


def _celsius(app):
    return app.app_settings.plot_style('canvas_plot_style').temperature_unit == 'C'


def _color_query(app, req, field, cells, style):
    """canvas_field.ColorScale of the shown field (every one of its cells counts) in its FieldStyle with the client's
    Figure colour limits (low / high / log)."""
    return color_scale(field, cells.values, None, color_range=style.color_range, symmetric=style.symmetric,
                       fixed_low=_float_query(req, 'low', required=False),
                       fixed_high=_float_query(req, 'high', required=False),
                       color_log=(req.query or {}).get('log') in ('1', 'true'), celsius=_celsius(app))


def _field_image_title(app, field, reduction, zero):
    """The scene reply's field title of this field (its mesh's refinement level text included) with the reduction of
    the view image: canvas.js shows the image's own, so title and image are one frame of a live run. Reads mesh names
    only: no spec copy."""
    with app.doc_lock:
        bridge = app.results_bridge()
        registry = app.document.registry
    adapted_meshes, level_text = app.scene_adapted.get(bridge.last_study_summary, bridge.results_spec, registry)
    with app.doc_lock:
        spec = app.document.spec
        shown = level_text if field_mesh_name(field, spec) in adapted_meshes else ''
        return field_title(field, spec, shown, reduction, zero)


def _view_pixels(req):
    """((u0, u1, v0, v1) [m], (nu, nv)) of a view query: the visible range and the view's pixels over it."""
    view_range = tuple(_float_query(req, name) for name in ('u0', 'u1', 'v0', 'v1'))
    pixels = tuple(_float_query(req, name) for name in ('nu', 'nv'))
    if not (1.0 <= pixels[0] <= 65536.0 and 1.0 <= pixels[1] <= 65536.0):
        raise ValueError(f'nu / nv (view pixels) must be within 1 .. 65536, got {pixels}')
    return view_range, pixels


def _get_field_image(app, req):
    key, field, cells, style, _ = app.scene_field.snapshot()
    if field is None:
        return {'key': key, 'available': False, 'message': canvas_texts.NO_FIELD_TEXT}
    return field_image_reply(app, req, key, field, cells, style)


def field_image_reply(app, req, key, field, cells, style, color_range=None):
    """The GET /api/scene/field_image reply of a field shown in the canvas field view (key: the scene_field key the
    image belongs to) for the view query of req (u0..v1, nu, nv, low / high / log): field (its title, info, axes) on
    cells (canvas_scene.NativeCells: what the image is reduced from) in style (FieldStyle: colormap, symmetric), with
    color_range (low, high) replacing the style's when given (animation_api: an animation's fixed range over every
    frame). One reply rule for the shown field and animation frames, so the canvas draws both alike."""
    if color_range is not None:
        style = replace(style, color_range=(float(color_range[0]), float(color_range[1])))
    view_range, pixels = _view_pixels(req)
    scale = _color_query(app, req, field, cells, style)
    window = view_window(cells, view_range, pixels)
    image, reduction = None, getattr(field, 'reduction', None)
    if window is not None:
        values, reduction = view_image(field, cells, window)
        image = _array_ref(app, color_indices(values, scale))
    name = shown_colormap(field, style.colormap)
    return {'key': key, 'available': True, 'image': image,
            'window': None if window is None else [float(v) for v in window.extent],
            'extent': [float(v) for v in cells.extent],
            'lut': _array_ref(app, colormap_lut(name)), 'colormap': name, 'low': scale.low, 'high': scale.high,
            'log': scale.log, 'auto_low': scale.auto_low, 'auto_high': scale.auto_high,
            'auto_texts': [f'{value - scale.zero:.4g}' for value in (scale.auto_low, scale.auto_high)],   # placeholders
            'limits_invalid': scale.limits_invalid, 'unit': shown_unit(field, scale.zero),
            'temperature': bool(field.info.temperature),
            'ticks': colorbar_ticks(scale.low, scale.high, scale.log, zero=scale.zero,
                                    step=app.app_settings.plot_style('canvas_plot_style').colorbar_step),
            'title': _field_image_title(app, field, reduction, scale.zero), 'axes': list(field.axes),
            'field': f'{field.physics}.{field.component}', 'plane': None if field.plane is None else list(field.plane),
            'profile_default': [list(point) for point in default_profile_line(cells.extent)]}


def _post_build_mesh(app, req):
    """Build mesh at the shown sweep values of the canvas view in the query: its active mesh (the shown field's in the
    field view) -> {refusal: '' when started}."""
    store = getattr(app, 'mesh_store', None)
    if store is None:
        raise ValueError('no mesh store (mesh_api not registered)')
    model = _shown(app, _view_query(req)).model
    if model.mesh_name is None:
        raise ValueError('the model has no mesh')
    with app.doc_lock:
        estimates = value_estimates(app.document, model.sweep_value)
        return {'refusal': store.request_preview(model.mesh_name, log=True, estimates=estimates)}
