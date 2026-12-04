"""Model scene of the browser canvas (the geometry view of gui.canvas.ModelCanvas without Qt): GET /api/scene (the
evaluated top view: outlines, material preview, absorbing ring, faces, feature glyphs, what each selection / material /
feature uses), GET /api/scene/selection (highlight of the current node), GET /api/scene/hit (the canvas_interaction
hit tests) and POST /api/scene/toggle (a selecting node's entity, as a canvas click).

Thread rule (gui sub file): request threads run only spec / schema / expressions / numpy geometry / estimates. The
document is read under `app.doc_lock`; the evaluation runs on a private copy of the spec outside it and is cached per
(document, revision, active mesh, layer)."""
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..app_state.document import harmonic_channel_polarizations, mesh_of_node
from ..core.constants import FACES, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.domain import containing_cell
from ..model.expressions import error_message
from ..model.geometry import (GEOMETRY_KINDS, bounding_box, consumed_objects, domain_map, domain_size_z,
                              expand_entities, is_array_copy, line_orientation, material_preview, outline, point_z,
                              preview_pixel_centers, rasterize, rasterize_window, resolve_geometry, z_extent)
from ..model.schema import fill_defaults, known_physics
from ..model.spec import ModelSpec, outer_faces
from ..viz.common import length_unit

# Copies of gui.canvas (web may not import gui, which imports Qt): change both together
MATERIAL_COLORS = ('#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5',
                   '#bc80bd', '#ccebc5', '#ffed6f', '#d9d9d9')
CATEGORY_COLORS = {'source': '#d62728', 'probe': '#2ca02c', 'monitor': '#ff7f0e',
                   'boundary_condition': '#1f77b4', 'domain_condition': '#9467bd'}
CATEGORY_SYMBOLS = {'source': 'star', 'probe': 'circle'}     # else a diamond
GLYPH_DEFAULT_COLOR = '#555555'
HIGHLIGHT_COLOR = '#ffa000'
FACE_LABEL_COLOR = '#204a87'
_MATERIAL_PREVIEW_CELLS = 400
# Copies of gui.canvas_interaction: hit tolerances in screen pixels
_HIT_TOLERANCE_PX = 6          # face / outline (boundary selections, outline picking)
_NEAREST_TOLERANCE_PX = 12     # point / line objects
_CACHED_SCENES = 8


# ---- evaluated scene ----
@dataclass(eq=False)
class _Cells:
    """Full-grid cell edges / centres [m] and window cell ranges of a tensor MeshEstimate (gui.canvas._CellFrame)."""
    x_edges: np.ndarray
    y_edges: np.ndarray
    x_window: tuple
    y_window: tuple

    @classmethod
    def from_estimate(cls, mesh):
        x_edges = np.asarray(mesh.x_edges, dtype=np.float64)
        y_edges = np.asarray(mesh.y_edges, dtype=np.float64)
        sides = mesh.npml_sides
        return cls(x_edges, y_edges, (sides['x_lo'], x_edges.size - sides['x_hi'] - 2),
                   (sides['y_lo'], y_edges.size - sides['y_hi'] - 2))

    def cell_x(self, x):
        return containing_cell(x, self.x_edges, *self.x_window)

    def cell_y(self, y):
        return containing_cell(y, self.y_edges, *self.y_window)

    def center_x(self, i):
        return 0.5 * float(self.x_edges[i] + self.x_edges[i + 1])

    def center_y(self, j):
        return 0.5 * float(self.y_edges[j] + self.y_edges[j + 1])

    def window_extent(self):
        return (float(self.x_edges[self.x_window[0]]), float(self.x_edges[self.x_window[1] + 1]),
                float(self.y_edges[self.y_window[0]]), float(self.y_edges[self.y_window[1] + 1]))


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
    cells: _Cells | None = None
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


def _layer_bounds(shapes, size_z):
    """gui.canvas._layer_bounds: [(z_lo, z_hi)] slabs between the objects' z breakpoints inside [0, size_z]."""
    breakpoints = {0.0, float(size_z)}
    for name, shape in shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        if kind.entity_kind == 'domain' and not kind.composite:
            breakpoints.update(float(z) for z in z_extent(name, shapes) if math.isfinite(z) and 0.0 < z < size_z)
    edges = sorted(breakpoints)
    return [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if hi - lo > 1e-9 * size_z]


def _absent_from_layer(name, shapes, layer, size_z, outlines):
    """gui.canvas._absent_from_layer: True when the object has nothing in the layer slab; fills outlines."""
    shape = shapes[name]
    kind = GEOMETRY_KINDS[shape.kind]
    if kind.composite:
        return False
    if kind.entity_kind in ('point', 'line'):
        height = point_z(shape.values, size_z)
        return not (layer[0] <= height < layer[1] or (height == layer[1] == size_z))
    if kind.entity_kind == 'sheet' and shape.values['normal'] == 'z':
        height = shape.values['position']
        outlines[name] = outline(name, shapes)
        return not (layer[0] <= height < layer[1] or (height == layer[1] == size_z))
    drawn = outlines[name] = outline(name, shapes, z=0.5 * (layer[0] + layer[1]))
    return not drawn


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
        scene.cells = (_Cells.from_estimate(mesh) if mesh.kind == TENSOR_MESH and mesh.domain_map is None else None)
    try:
        scene.size_z = domain_size_z(spec, parameters)
    except ValueError as exc:
        scene.problems.append(f'Domain size_z: {exc}')
    if scene.size_z is not None:
        scene.layers = _layer_bounds(scene.shapes, scene.size_z)
        height = 0.5 * scene.size_z if z is None else float(z)
        scene.layer = next((bounds for bounds in scene.layers if bounds[0] <= height <= bounds[1]), None)
        if scene.layer is not None:
            scene.hidden = {name for name in scene.shapes
                            if _absent_from_layer(name, scene.shapes, scene.layer, scene.size_z, scene.outlines)}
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


def _face_texts(spec, registry):
    """gui.canvas.ModelCanvas._face_texts: {face: ['physics: condition', ...]}."""
    faces = outer_faces(spec)
    texts = {face: [] for face in faces}
    for physics, physics_type in known_physics(spec, registry):
        settings = fill_defaults(physics_type.settings, physics.settings if isinstance(physics.settings, dict) else {})
        settings_by_name = {param.name: param for param in physics_type.settings}
        claimed = set()
        for face in faces:
            bc_param = settings_by_name.get(f'bc_{face}')
            if bc_param is not None:
                value = settings.get(f'bc_{face}')
                label = dict(bc_param.choice_labels).get(value, value) if isinstance(value, str) else value
                texts[face].append(f'{physics.name}: {label}')
                claimed.add(face)
        for feature, feature_type, entities in _enabled_features(spec, physics, physics_type):
            if feature_type.selection_kind != 'boundary':
                continue
            for face in faces:
                if face in entities:
                    texts[face].append(f'{physics.name}: {feature.name} ({feature_type.label})')
                    claimed.add(face)
        if any(feature_type.selection_kind == 'boundary' for feature_type in physics_type.features):
            for face in faces:
                if face not in claimed:
                    texts[face].append(f'{physics.name}: default')
    return texts


def _faces_json(scene, lines):
    """Outer faces of the top view: polyline, texts and the side they label (0..3 = lo x, hi x, lo y, hi y on a
    Cartesian plane; None on a mapped domain: centred, unrotated)."""
    texts = _face_texts(scene.spec, scene.registry)
    result = []
    for face, segment in scene.face_segments().items():
        anchor = segment.mean(axis=0) if len(segment) == 2 else segment[len(segment) // 2]
        result.append({'name': face, 'lines': lines.add([segment]), 'texts': texts.get(face, []),
                       'anchor': [float(anchor[0]), float(anchor[1])],
                       'side': FACES.index(face) if scene.domain_map is None and face in FACES else None})
    return result


def _enabled_features(spec, physics, physics_type):
    for feature in physics.features:
        if not feature.enabled:
            continue
        try:
            feature_type = physics_type.feature_type(feature.type)
            entities = expand_entities(spec, feature.selection)
        except (KeyError, ValueError, TypeError):
            continue
        yield feature, feature_type, entities


def _channel_glyph_type(registry, physics, feature, feature_type):
    params = feature.params if isinstance(feature.params, dict) else {}
    polarization = harmonic_channel_polarizations(physics).get(params.get('channel'))
    if polarization is None:
        return feature_type
    try:
        return registry.physics_type(f'em_fdfd_{polarization}').feature_type(feature_type.name)
    except KeyError:
        return feature_type


def _line_glyph(scene, values, on_hi_face):
    """gui.canvas.ModelCanvas._line_glyph: the line's cell span through its cell centre or hi face."""
    cells = scene.cells
    raw = np.array([[values['x0'], values['y0']], [values['x1'], values['y1']]], dtype=np.float64)
    orientation = line_orientation(values, scene.size_x, scene.size_y)
    if cells is None or orientation is None:
        return raw
    if orientation == 'horizontal':
        lo, hi = sorted((values['x0'], values['x1']))
        j = cells.cell_y(0.5 * (values['y0'] + values['y1']))
        y = cells.y_edges[j + 1] if on_hi_face else cells.center_y(j)
        return np.array([[cells.x_edges[cells.cell_x(lo)], y], [cells.x_edges[cells.cell_x(hi) + 1], y]])
    lo, hi = sorted((values['y0'], values['y1']))
    i = cells.cell_x(0.5 * (values['x0'] + values['x1']))
    x = cells.x_edges[i + 1] if on_hi_face else cells.center_x(i)
    return np.array([[x, cells.y_edges[cells.cell_y(lo)]], [x, cells.y_edges[cells.cell_y(hi) + 1]]])


def _cell_box(scene, values):
    x0, y0, x1, y1 = values['x0'], values['y0'], values['x1'], values['y1']
    cells = scene.cells
    if cells is not None:
        x0, x1 = cells.x_edges[cells.cell_x(x0)], cells.x_edges[cells.cell_x(x1) + 1]
        y0, y1 = cells.y_edges[cells.cell_y(y0)], cells.y_edges[cells.cell_y(y1) + 1]
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def _glyph(scene, feature_type, shape, lines):
    """gui.canvas.ModelCanvas._draw_glyph: {lines, points, style, symbol, anchor} on the cells the solver uses."""
    values = shape.values
    entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
    glyph = {'object': shape.name, 'lines': lines.empty_run(), 'points': [], 'style': 'dash',
             'symbol': CATEGORY_SYMBOLS.get(feature_type.category, 'diamond')}
    if entity_kind == 'point':
        x, y = float(values['x']), float(values['y'])
        if scene.cells is not None:
            x, y = scene.cells.center_x(scene.cells.cell_x(x)), scene.cells.center_y(scene.cells.cell_y(y))
        glyph['points'] = [[x, y]]
        glyph['anchor'] = [x, y]
    elif entity_kind == 'line':
        is_monitor = feature_type.category == 'monitor'
        segment = _line_glyph(scene, values, is_monitor or feature_type.acts_on_hi_face)
        glyph['lines'] = lines.add([segment])
        glyph['style'] = 'solid' if is_monitor else 'dash'
        glyph['line_width'] = 3
        glyph['anchor'] = [float(segment[0, 0]), float(segment[0, 1])]
    else:
        if shape.kind == 'rectangle' and feature_type.category in ('source', 'monitor'):
            glyph['lines'] = lines.add([_cell_box(scene, values)])
            glyph['style'] = 'dashdot'
        else:
            glyph['lines'] = lines.add(scene.outlines.get(shape.name, []))
        x0, _, _, y1 = bounding_box(shape.name, scene.shapes)
        glyph['anchor'] = [float(x0), float(y1)]
    return glyph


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
                     'color': CATEGORY_COLORS.get(feature_type.category, GLYPH_DEFAULT_COLOR), 'glyphs': []}
            if feature.enabled:
                glyph_type = _channel_glyph_type(scene.registry, physics, feature, feature_type)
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
    colors = {name: MATERIAL_COLORS[index % len(MATERIAL_COLORS)] for index, name in enumerate(names)}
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
        inner = cells.window_extent()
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
def _feature_type_of(document, node):
    if not node or node[0] != 'feature' or len(node) != 3:
        return None
    try:
        physics = document.spec.physics_by_name(node[1])
        return document.registry.physics_type(physics.type).feature_type(physics.feature(node[2]).type)
    except KeyError:
        return None


def _selection_inputs(app):
    """Under doc_lock: (node, group, highlight entities, fill domains, wanted selection kind, hit rules of the
    node's feature type) as gui.canvas._highlight_request / canvas_interaction._select_at read them."""
    with app.doc_lock:
        document = app.document
        node = tuple(document.current_node or ())
        group = list(document.geometry_group)
        try:
            wanted = document.selection_kind(node) if node else None
        except (KeyError, ValueError):
            wanted = None
        if group:
            entities, fill = group, True
        elif not node:
            entities, fill = [], False
        elif node[0] == 'geometry' and len(node) == 2:
            entities, fill = [node[1]], True
        elif wanted is None:
            entities, fill = [], False
        else:
            entities, fill = list(document.selection_of(node)), wanted == 'domain'
        feature_type = _feature_type_of(document, node)
        rules = None if feature_type is None else {
            'object_kinds': tuple(feature_type.object_kinds or ()),
            'allow_outer_faces': bool(feature_type.allow_outer_faces),
            'allow_interior': bool(feature_type.allow_interior)}
    return node, group, entities, fill, wanted, rules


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


# ---- hit tests (gui.canvas_interaction) ----
def _polyline_distance(x, y, polyline):
    if len(polyline) == 1:
        return math.hypot(x - polyline[0, 0], y - polyline[0, 1])
    starts, ends = polyline[:-1], polyline[1:]
    segment = ends - starts
    offset = np.array([x, y]) - starts
    length_squared = np.maximum(np.einsum('ij,ij->i', segment, segment), 1e-300)
    fraction = np.clip(np.einsum('ij,ij->i', offset, segment) / length_squared, 0.0, 1.0)
    closest = starts + fraction[:, None] * segment
    return float(np.min(np.hypot(closest[:, 0] - x, closest[:, 1] - y)))


def _nearest_outline(scene, x, y, names, tolerance):
    best_name, best_distance = None, tolerance
    for name in names:
        polylines = scene.outlines.get(name, [])
        if polylines:
            distance = min(_polyline_distance(x, y, np.asarray(polyline)) for polyline in polylines)
        elif GEOMETRY_KINDS[scene.shapes[name].kind].composite and scene.near_boundary(name, x, y, tolerance):
            distance = tolerance
        else:
            continue
        if distance <= best_distance:
            best_name, best_distance = name, distance
    return best_name


def _hit_entity(scene, x, y, kind, rules, pixel):
    """canvas_interaction._hit_entity: entity of selection kind `kind` under (x, y) [m] the node's feature type
    accepts (rules None: any), else None."""
    object_kinds = rules['object_kinds'] if rules is not None else ()

    def eligible(names):
        return [name for name in names if not object_kinds or scene.shapes[name].kind in object_kinds]

    if kind == 'boundary':
        tolerance = _HIT_TOLERANCE_PX * pixel
        if rules is None or rules['allow_outer_faces']:
            distances = {face: _polyline_distance(x, y, segment) for face, segment in scene.face_segments().items()}
            if distances:
                face = min(distances, key=distances.get)
                if distances[face] <= tolerance:
                    return face
        if rules is not None and not rules['allow_interior']:
            return None
        return _nearest_outline(scene, x, y, eligible(scene.objects('domain', include_consumed=False)), tolerance)
    if kind == 'domain':
        if not scene.inside_domain(x, y):
            return None
        for name in reversed(eligible(scene.objects('domain', include_consumed=False))):
            if scene.contains(name, x, y):
                return name
        return None if object_kinds else 'all'
    if kind in ('point', 'line'):
        return _nearest_outline(scene, x, y, eligible(scene.objects(kind)), _NEAREST_TOLERANCE_PX * pixel)
    if kind == 'interface':
        return _nearest_outline(scene, x, y, eligible(scene.objects('domain', include_consumed=False)),
                                _HIT_TOLERANCE_PX * pixel)
    raise ValueError(f'unknown selection kind {kind!r}')


def _hit_object(scene, x, y, pixel):
    """canvas_interaction._hit_object: nearest point / line, else nearest outline, else last containing object."""
    name = _nearest_outline(scene, x, y, scene.objects('point') + scene.objects('line'), _NEAREST_TOLERANCE_PX * pixel)
    if name is None:
        name = _nearest_outline(scene, x, y, scene.objects('domain'), _HIT_TOLERANCE_PX * pixel)
    if name is None:
        name = next((candidate for candidate in reversed(scene.objects('domain'))
                     if scene.contains(candidate, x, y)), None)
    return name


def _objects_at(scene, x, y, pixel):
    """Every pickable object under (x, y): points / lines within the nearest tolerance, domain objects whose outline
    passes within the hit tolerance or that contain the point; topmost (last in spec order) first."""
    found = []
    for name in reversed(scene.objects('point') + scene.objects('line')):
        if _nearest_outline(scene, x, y, [name], _NEAREST_TOLERANCE_PX * pixel) is not None:
            found.append(name)
    for name in reversed(scene.objects('domain')):
        if (_nearest_outline(scene, x, y, [name], _HIT_TOLERANCE_PX * pixel) is not None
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
    _, _, _, _, wanted, rules = _selection_inputs(app)
    entity = _hit_entity(scene, x, y, wanted, rules, pixel) if wanted is not None else None
    return {'revision': scene.revision, 'object': _hit_object(scene, x, y, pixel),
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
