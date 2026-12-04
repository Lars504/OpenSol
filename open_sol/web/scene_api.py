"""Model scene of the browser canvas (the geometry view of gui.canvas.ModelCanvas without Qt): GET /api/scene (the
evaluated top view: outlines, material preview, absorbing ring, faces, feature glyphs, what each selection / material /
feature uses), GET /api/scene/selection (highlight of the current node), GET /api/scene/hit (the click hit tests) and
POST /api/scene/toggle (a selecting node's entity, as a canvas click). Colours, cell frame, layers, face texts, glyph
geometry, highlight request and hit tests come from `app_state.canvas_scene`, which the Qt canvas imports too.

Thread rule (gui sub file): request threads run only spec / schema / expressions / numpy geometry / estimates. The
document is read under `app.doc_lock`; the evaluation runs on a private copy of the spec outside it and is cached per
(document, revision, active mesh, layer)."""
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..app_state.canvas_scene import (FACE_LABEL_COLOR, HIGHLIGHT_COLOR, HIT_TOLERANCE_PX, NEAREST_TOLERANCE_PX,
                                      CellFrame, absent_from_layer, channel_glyph_type, face_texts, glyph_color,
                                      glyph_geometry, glyph_symbol, highlight_request, hit_entity, hit_object,
                                      layer_bounds, material_color, nearest_outline, node_feature_type)
from ..app_state.document import mesh_of_node
from ..core.constants import FACES, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.expressions import error_message
from ..model.geometry import (GEOMETRY_KINDS, bounding_box, consumed_objects, domain_map, domain_size_z,
                              expand_entities, is_array_copy, material_preview, outline, preview_pixel_centers,
                              rasterize, rasterize_window, resolve_geometry)
from ..model.schema import known_physics
from ..model.spec import ModelSpec
from ..viz.common import length_unit

_MATERIAL_PREVIEW_CELLS = 400    # as gui.canvas._MATERIAL_PREVIEW_CELLS
_CACHED_SCENES = 8


# ---- evaluated scene ----
@dataclass(eq=False)
class _Scene:
    """CPU evaluation of one document revision in the top (xy) view; 3D models at one layer slab (gui.canvas
    _EvaluatedModel with view 'xy')."""
    revision: int
    spec: ModelSpec
    registry: object
    mesh_name: str | None = None
    size_x: float | None = None          # None: the domain failed (problems say why)
    size_y: float | None = None
    size_z: float | None = None          # 3D only
    scale: float = 1e-6
    unit: str = 'µm'
    shapes: dict = field(default_factory=dict)
    consumed: set = field(default_factory=set)
    outlines: dict = field(default_factory=dict)     # name -> [(N, 2) float64 polylines [m]]
    hidden: set = field(default_factory=set)         # 3D: objects absent from the shown layer
    layers: list = field(default_factory=list)       # 3D: [(z_lo, z_hi)]
    layer: tuple | None = None                       # 3D: the shown layer
    problems: list = field(default_factory=list)
    mesh: object = None
    cells: CellFrame | None = None
    preview: tuple | None = None                     # material_preview result
    domain_map: object = None                        # mapped (polar / spherical / 1D) domains only
    _masks: dict = field(default_factory=dict)
    _pixel_centres: tuple | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)   # _masks of concurrent requests

    @property
    def layer_z(self):
        return None if self.layer is None else 0.5 * (self.layer[0] + self.layer[1])

    def plane_extent(self):
        if self.domain_map is not None:
            return tuple(float(value) for value in self.domain_map.extent())
        return 0.0, self.size_x, 0.0, self.size_y

    def face_segments(self) -> dict:
        """{outer face: (N, 2) polyline [m]}; rays joined by an angle_wrap are no faces."""
        if self.domain_map is not None:
            polylines = dict(self.domain_map.face_polylines())
            for face in self.domain_map.wrapped_faces():
                polylines.pop(face, None)
            return {face: np.asarray(polyline, dtype=np.float64) for face, polyline in polylines.items()}
        u, v = self.size_x, self.size_y
        return {'x_lo': np.array([[0.0, 0.0], [0.0, v]]), 'x_hi': np.array([[u, 0.0], [u, v]]),
                'y_lo': np.array([[0.0, 0.0], [u, 0.0]]), 'y_hi': np.array([[0.0, v], [u, v]])}

    def inside_domain(self, u, v):
        if self.domain_map is not None:
            return bool(self.domain_map.contains(u, v))
        return 0.0 <= u <= self.size_x and 0.0 <= v <= self.size_y

    def entity_kind(self, name):
        return GEOMETRY_KINDS[self.shapes[name].kind].entity_kind

    def objects(self, entity_kind, include_consumed=True):
        """Pickable objects of an entity kind (array copies never; 3D: only those in the shown layer)."""
        return [name for name in self.shapes if self.entity_kind(name) == entity_kind
                and (include_consumed or name not in self.consumed) and name not in self.hidden
                and not is_array_copy(name)]

    def contains(self, name, u, v):
        if self.layer_z is None:
            return bool(rasterize(name, self.shapes, np.array([[u]]), np.array([[v]]), np)[0, 0])
        _, cropped = rasterize_window(name, self.shapes, np.array([u]), np.array([v]), np, self.layer_z)
        return bool(cropped.any())

    def near_boundary(self, name, u, v, tolerance):
        probes = ((u, v), (u - tolerance, v), (u + tolerance, v), (u, v - tolerance), (u, v + tolerance))
        if self.layer_z is not None:
            inside = np.array([self.contains(name, pu, pv) for pu, pv in probes])
        else:
            inside = rasterize(name, self.shapes, np.array([[p[0] for p in probes]]),
                               np.array([[p[1] for p in probes]]), np)[0]
        return bool(inside.any() and not inside.all())

    def pixel_centres(self):
        if self._pixel_centres is None:
            index_image, _, extent = self.preview
            self._pixel_centres = preview_pixel_centers(extent, index_image.shape)
        return self._pixel_centres

    def preview_mask(self, name):
        """Bool mask of a domain object on the material-preview grid (None without a preview / on failure)."""
        if self.preview is None:
            return None
        with self.lock:
            if name not in self._masks:
                try:
                    window, cropped = rasterize_window(name, self.shapes, *self.pixel_centres(), np, self.layer_z)
                    mask = np.zeros(self.preview[0].shape, dtype=bool)
                    mask[window] = cropped
                    self._masks[name] = mask
                except (ValueError, KeyError):
                    self._masks[name] = None
            return self._masks[name]


def _evaluate(revision, spec, registry, parameters, evaluation_errors, mesh_name, mesh_result, z):
    """_Scene of a private spec copy (gui.canvas.ModelCanvas._evaluate in the top view); z: the 3D layer holding it
    (None: the layer at mid-height)."""
    scene = _Scene(revision=revision, spec=spec, registry=registry, mesh_name=mesh_name)
    scene.problems.extend(f'Parameter {name!r}: {message}' for name, message in evaluation_errors.items())
    try:
        window_map = domain_map(spec, parameters)
    except ValueError as exc:
        scene.problems.append(f'Domain: {exc}')
        return scene
    if window_map.mapped:
        scene.domain_map = window_map
        x0, x1, y0, y1 = window_map.extent()
        scene.size_x, scene.size_y = float(x1 - x0), float(y1 - y0)
    else:
        scene.size_x, scene.size_y = float(window_map.size_x), float(window_map.size_y)
    scene.scale, scene.unit = length_unit(max(scene.size_x, scene.size_y))
    geometry_errors = {}
    scene.shapes = resolve_geometry(spec, parameters, errors=geometry_errors)
    scene.problems.extend(f'Geometry {name!r}: {message}' for name, message in geometry_errors.items())
    scene.consumed = consumed_objects(spec) | {name for name in scene.shapes if is_array_copy(name)}
    mesh, mesh_error = mesh_result
    if mesh_error:
        scene.problems.append(f"Mesh '{mesh_name}': {mesh_error}" if len(spec.meshes) > 1 else f'Mesh: {mesh_error}')
    if mesh is not None:
        scene.mesh = mesh
        scene.cells = (CellFrame.from_estimate(mesh) if mesh.kind == TENSOR_MESH and mesh.domain_map is None else None)
    try:
        scene.size_z = domain_size_z(spec, parameters)
    except ValueError as exc:
        scene.problems.append(f'Domain size_z: {exc}')
    if scene.size_z is not None:
        scene.layers = layer_bounds(scene.shapes, scene.size_z)
        height = 0.5 * scene.size_z if z is None else float(z)
        scene.layer = next((bounds for bounds in scene.layers if bounds[0] <= height <= bounds[1]), None)
        if scene.layer is not None:
            scene.hidden = {name for name in scene.shapes
                            if absent_from_layer(name, scene.shapes, scene.layer, scene.size_z, scene.outlines)}
    for name in scene.shapes:
        if name in scene.hidden:
            scene.outlines[name] = []
        elif name not in scene.outlines:
            scene.outlines[name] = outline(name, scene.shapes, z=scene.layer_z)
    try:
        scene.preview = material_preview(spec, parameters, max_cells=_MATERIAL_PREVIEW_CELLS, shapes=scene.shapes,
                                         z=scene.layer_z)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        scene.problems.append(f'Material preview: {error_message(exc)}')
    return scene


_cache = OrderedDict()            # (id(document), revision, mesh name, z) -> _Scene
_cache_lock = threading.Lock()


def _scene(app, z=None):
    """Cached _Scene of the document's current revision (inputs read under doc_lock, evaluated outside it)."""
    with app.doc_lock:
        document = app.document
        node = tuple(document.current_node or ())
        mesh_name = mesh_of_node(document.spec, node) if node else None
        mesh_name = mesh_name or document.default_mesh_name()
        key = (id(document), document.revision, mesh_name, z)
        with _cache_lock:
            cached = _cache.get(key)
            if cached is not None:
                _cache.move_to_end(key)
                return cached
        spec = document.spec.copy()        # edits mutate the document's spec in place: evaluate a private copy
        inputs = (document.revision, spec, document.registry, document.parameters(), document.evaluation_errors(),
                  mesh_name, document.mesh_estimate(mesh_name) if mesh_name is not None else (None, None))
    scene = _evaluate(*inputs, z)
    with _cache_lock:
        _cache[key] = scene
        while len(_cache) > _CACHED_SCENES:
            _cache.popitem(last=False)
    return scene


# ---- JSON ----
class _Polylines:
    """All polylines of one response in one float64 (N, 2) array + int32 starts (P + 1): an item refers to the
    contiguous run [first, first + count) of polyline indices."""

    def __init__(self):
        self._lines = []

    def empty_run(self) -> list:
        return [len(self._lines), 0]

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


def _scene_json(app, scene):
    """The /api/scene payload (arrays stored per response: the ArrayStore keeps views, no copies)."""
    spec = scene.spec
    base = {'revision': scene.revision, 'valid': scene.size_x is not None, 'problems': list(scene.problems),
            'title': str(spec.title), 'dimensions': spec.dimensions, 'scale': scene.scale, 'unit': scene.unit,
            'mesh_name': scene.mesh_name, 'highlight_color': HIGHLIGHT_COLOR, 'face_label_color': FACE_LABEL_COLOR}
    if scene.size_x is None:
        return base
    lines = _Polylines()
    base.update({'extent': list(scene.plane_extent()), 'size': [scene.size_x, scene.size_y],
                 'size_z': scene.size_z, 'layers': [list(layer) for layer in scene.layers],
                 'layer': None if scene.layer is None else list(scene.layer),
                 'coordinates': spec.domain.coordinates})
    # domain outline (polar: arcs only when the rays are joined)
    if scene.domain_map is not None and scene.domain_map.wrapped_faces():
        domain = list(scene.face_segments().values())
    elif scene.domain_map is not None:
        domain = [scene.domain_map.outline()]
    else:
        domain = [np.array([[0.0, 0.0], [scene.size_x, 0.0], [scene.size_x, scene.size_y], [0.0, scene.size_y],
                            [0.0, 0.0]])]
    base['domain'] = lines.add(domain)
    base['objects'] = _objects_json(scene, lines)
    base['faces'] = _faces_json(scene, lines)
    base['features'] = _features_json(scene, lines, base['problems'])
    base['materials'], base['preview'] = _materials_json(app, scene)
    base['selections'] = [{'name': selection.name, 'kind': selection.kind, 'side': selection.side,
                           'entities': _expanded(spec, selection.entities)} for selection in spec.selections]
    base['absorbing'] = _absorbing_json(scene)
    base['lines'] = lines.json(app)
    return base


def _expanded(spec, entities):
    try:
        return expand_entities(spec, entities)
    except (ValueError, TypeError):
        return []


def _objects_json(scene, lines):
    objects = []
    for name, shape in scene.shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        entry = {'name': name, 'kind': shape.kind, 'entity_kind': kind.entity_kind, 'composite': kind.composite,
                 'consumed': name in scene.consumed, 'hidden': name in scene.hidden,
                 'array_copy': is_array_copy(name), 'lines': lines.add(scene.outlines.get(name, []))}
        if kind.entity_kind == 'point':
            entry['point'] = [float(shape.values['x']), float(shape.values['y'])]
        if name not in scene.hidden and kind.entity_kind in ('domain', 'sheet'):
            try:
                x0, y0, x1, y1 = bounding_box(name, scene.shapes)
                entry['box'] = [float(x0), float(y0), float(x1), float(y1)]
            except (ValueError, KeyError):
                pass
        objects.append(entry)
    return objects


def _faces_json(scene, lines):
    """Outer faces of the top view: polyline, texts and the side they label (0..3 = lo x, hi x, lo y, hi y on a
    Cartesian plane; None on a mapped domain: centred, unrotated)."""
    texts = face_texts(scene.spec, scene.registry)
    result = []
    for face, segment in scene.face_segments().items():
        anchor = segment.mean(axis=0) if len(segment) == 2 else segment[len(segment) // 2]
        result.append({'name': face, 'lines': lines.add([segment]), 'texts': texts.get(face, []),
                       'anchor': [float(anchor[0]), float(anchor[1])],
                       'side': FACES.index(face) if scene.domain_map is None and face in FACES else None})
    return result


def _glyph(scene, feature_type, shape, lines):
    """canvas_scene.glyph_geometry as JSON: {object, lines (run), points, style, line_width, symbol, anchor}."""
    glyph = glyph_geometry(scene, feature_type, shape)
    return {'object': shape.name, 'lines': lines.add(glyph['polylines']), 'points': [list(p) for p in glyph['points']],
            'style': glyph['style'], 'line_width': glyph['width'], 'symbol': glyph_symbol(feature_type),
            'anchor': list(glyph['anchor'])}


def _features_json(scene, lines, problems):
    """Every physics feature: what it selects (entities, named selections expanded) and its glyphs (enabled ones)."""
    spec = scene.spec
    result = []
    for physics, physics_type in known_physics(spec, scene.registry):
        try:
            mesh_name = spec.mesh_of(physics).name
        except KeyError:
            mesh_name = None
        for feature in physics.features:
            try:
                feature_type = physics_type.feature_type(feature.type)
            except KeyError:
                continue
            entities = _expanded(spec, feature.selection)
            entry = {'physics': physics.name, 'physics_type': physics.type, 'name': feature.name,
                     'type': feature.type, 'label': feature_type.label, 'category': feature_type.category,
                     'selection_kind': feature_type.selection_kind, 'enabled': bool(feature.enabled),
                     'entities': entities, 'mesh': mesh_name,
                     'color': glyph_color(feature_type), 'glyphs': []}
            if feature.enabled:
                glyph_type = channel_glyph_type(scene.registry, physics, feature, feature_type)
                for entity in entities:
                    shape = scene.shapes.get(entity)
                    if shape is None or entity in scene.hidden:
                        continue
                    try:
                        entry['glyphs'].append(_glyph(scene, glyph_type, shape, lines))
                    except (ValueError, KeyError) as exc:
                        problems.append(f'Feature {feature.name!r} on {entity!r}: {error_message(exc)}')
            result.append(entry)
    return result


def _materials_json(app, scene):
    """([{name, color, entities, shown}], preview {index, extent, colors} or None): colour by position among the
    preview's material names (gui.canvas._draw_materials), image value 0 = no material."""
    names = [] if scene.preview is None else list(scene.preview[1])
    colors = {name: material_color(index) for index, name in enumerate(names)}
    materials = [{'name': material.name, 'color': colors.get(material.name), 'shown': material.name in colors,
                  'entities': _expanded(scene.spec, material.selection)} for material in scene.spec.materials]
    if scene.preview is None:
        return materials, None
    index_image, _, extent = scene.preview
    dtype = np.uint8 if len(names) < 255 else np.uint16
    return materials, {'index': _array_ref(app, index_image.astype(dtype)),
                       'extent': [float(value) for value in extent], 'names': names,
                       'colors': [colors[name] for name in names],
                       'uncovered': bool((index_image == 0).any())}


def _absorbing_json(scene):
    """Grey absorbing ring: {inner, outer: [u0, u1, v0, v1] [m], text} or None (gui.canvas._draw_pml)."""
    mesh = scene.mesh
    if mesh is None:
        return None
    if mesh.kind == TRIANGLE_MESH:
        inner, outer = (0.0, scene.size_x, 0.0, scene.size_y), tuple(float(v) for v in mesh.extent[:4])
        text = f'Absorbing layer (grey ring): {mesh.sizing.pml_layers} element layers'
    elif mesh.kind == TETRAHEDRON_MESH:
        inner, outer = (0.0, scene.size_x, 0.0, scene.size_y), tuple(float(v) for v in mesh.extent[:4])
        text = 'Absorbing shell (grey ring)'
    elif scene.cells is not None:
        cells = scene.cells
        inner = tuple(float(value) for value in cells.window_extent())
        outer = (float(cells.x_edges[0]), float(cells.x_edges[-1]), float(cells.y_edges[0]),
                 float(cells.y_edges[-1]))
        sides = {face: count for face, count in mesh.npml_sides.items() if count}
        text = ('Absorbing layer (grey ring): ' + ', '.join(f'{face} {count}' for face, count in sides.items())
                + ' cells') if sides else ''
    else:
        return None
    if outer == inner:
        return None
    return {'inner': list(inner), 'outer': list(outer), 'text': text}


# ---- selection highlight ----
def _selection_inputs(app):
    """Under doc_lock: (node, group, highlight entities, fill domains, wanted selection kind, the node's FeatureType
    or None) as the Qt canvas reads them (canvas_scene.highlight_request, node_feature_type)."""
    with app.doc_lock:
        document = app.document
        node = tuple(document.current_node or ())
        try:
            wanted = document.selection_kind(node) if node else None
        except (KeyError, ValueError):
            wanted = None
        entities, fill = highlight_request(document)
        return node, list(document.geometry_group), entities, fill, wanted, node_feature_type(document, node)


def _selection_json(app, scene):
    """Highlight of the current node: faces / objects / points it selects, 'all', and the translucent domain fill as a
    uint8 mask on the preview grid (gui.canvas._draw_entities). Interface bands are not drawn (outlines only)."""
    node, group, entities, fill, wanted, _ = _selection_inputs(app)
    result = {'revision': scene.revision, 'node': list(node), 'group': group, 'wanted_kind': wanted,
              'entities': entities, 'faces': [], 'objects': [], 'points': [], 'all': False, 'mask': None}
    if scene.size_x is None or not entities:
        return result
    expanded = _expanded(scene.spec, entities)
    faces = scene.face_segments()
    mask = None
    for entity in expanded:
        if entity in faces:
            result['faces'].append(entity)
            continue
        if entity == 'all':
            result['all'] = True
            if scene.preview is not None:
                if scene.domain_map is not None:
                    pixel_u, pixel_v = scene.pixel_centres()
                    mask = np.asarray(scene.domain_map.contains(pixel_u[:, None], pixel_v[None, :]), dtype=bool)
                else:
                    mask = np.ones(scene.preview[0].shape, dtype=bool)
            continue
        shape = scene.shapes.get(entity)
        if shape is None or entity in scene.hidden:
            continue
        entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
        if entity_kind == 'point':
            result['points'].append([float(shape.values['x']), float(shape.values['y'])])
            continue
        result['objects'].append(entity)
        if entity_kind == 'domain' and fill:
            object_mask = scene.preview_mask(entity)
            if object_mask is not None:
                mask = object_mask.copy() if mask is None else (mask | object_mask)
    if mask is not None and mask.any():
        result['mask'] = _array_ref(app, mask.astype(np.uint8))
        result['mask_extent'] = [float(value) for value in scene.preview[2]]
    return result


# ---- hit tests (app_state.canvas_scene) ----
def _objects_at(scene, x, y, pixel):
    """Every pickable object under (x, y): points / lines within the nearest tolerance, domain objects whose outline
    passes within the hit tolerance or that contain the point; topmost (last in spec order) first."""
    found = []
    for name in reversed(scene.objects('point') + scene.objects('line')):
        if nearest_outline(scene, x, y, [name], NEAREST_TOLERANCE_PX * pixel) is not None:
            found.append(name)
    for name in reversed(scene.objects('domain')):
        if (nearest_outline(scene, x, y, [name], HIT_TOLERANCE_PX * pixel) is not None
                or scene.contains(name, x, y)):
            found.append(name)
    return found


def _float_query(req, key, required=True):
    text = req.query.get(key)
    if text is None or text == '':
        if required:
            raise ValueError(f'missing query parameter {key!r}')
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'query parameter {key!r} must be finite, got {text!r}')
    return value


# ---- routes ----
def _get_scene(app, req):
    return _scene_json(app, _scene(app, _float_query(req, 'z', required=False)))


def _get_selection(app, req):
    return _selection_json(app, _scene(app, _float_query(req, 'z', required=False)))


def _get_hit(app, req):
    """?x=&y= [m] and px = metres per screen pixel (the tolerances are pixels, as in the Qt canvas); z: 3D layer.
    -> {object: what a plain click selects, objects: everything under the point, entity: what a click toggles in the
    current node's selection (wanted_kind; None: no eligible one), inside}."""
    x, y, pixel = _float_query(req, 'x'), _float_query(req, 'y'), _float_query(req, 'px')
    if not pixel > 0.0:
        raise ValueError(f'px (metres per pixel) must be > 0, got {pixel:g}')
    scene = _scene(app, _float_query(req, 'z', required=False))
    if scene.size_x is None:
        return {'revision': scene.revision, 'object': None, 'objects': [], 'entity': None, 'wanted_kind': None,
                'inside': False}
    _, _, _, _, wanted, feature_type = _selection_inputs(app)
    entity = hit_entity(scene, x, y, wanted, feature_type, pixel) if wanted is not None else None
    return {'revision': scene.revision, 'object': hit_object(scene, x, y, pixel),
            'objects': _objects_at(scene, x, y, pixel), 'entity': entity, 'wanted_kind': wanted,
            'inside': scene.inside_domain(x, y)}


def _post_toggle(app, req):
    """{path, entity}: toggle the entity in the node's selection (one undoable edit, as a Qt canvas click)."""
    body = req.json or {}
    path, entity = body.get('path'), body.get('entity')
    if not isinstance(path, list) or not path or not isinstance(entity, str) or not entity:
        raise ValueError("toggle needs {path: [...], entity: '<name>'}")
    with app.doc_lock:
        app.document.toggle_selection_entity(tuple(str(part) for part in path), entity)
        return {'ok': True, 'selection': list(app.document.selection_of(tuple(path)))}


def register(app):
    app.route('GET', '/api/scene', _get_scene, exact=True)
    app.route('GET', '/api/scene/selection', _get_selection, exact=True)
    app.route('GET', '/api/scene/hit', _get_hit, exact=True)
    app.route('POST', '/api/scene/toggle', _post_toggle, exact=True)
    app.static_scripts.append('canvas.js')
