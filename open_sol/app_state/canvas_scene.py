"""Model-canvas rules (`web.scene_api` / `results_api`): canvas colours, the tensor cell frame of a mesh estimate, the
cells of a shown field (`field_cells`, the source of the canvas' view images) and the uniform display grid of the
Results field image (native cells reduced per pixel by viz.display_reduce) with its reduction, 3D layer slabs,
outer-face texts, feature glyph geometry, the highlight request of a node and the click hit tests. numpy only; a `model`
argument is a canvas_model.EvaluatedModel."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.domain import containing_cell
from ..core.mesh import has_uniform_spacing
from ..model.field_data import display_data
from ..model.geometry import (GEOMETRY_KINDS, bounding_box, expand_entities, line_orientation, outline, point_z,
                              z_extent)
from ..model.schema import fill_defaults, known_physics
from ..viz.display_reduce import axis_plan, default_reduction, display_plans, plans_reduction, reduce_to_pixels
from ..model.spec import outer_faces
from ..viz.common import containing_cells, edges_from_centers
from .document import harmonic_channel_polarizations

# ---- colours (preview_3d and the browser draw with the same ones) ----
MATERIAL_COLORS = ('#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5',
                   '#bc80bd', '#ccebc5', '#ffed6f', '#d9d9d9')
CATEGORY_COLORS = {'source': '#d62728', 'probe': '#2ca02c', 'monitor': '#ff7f0e',
                   'boundary_condition': '#1f77b4', 'domain_condition': '#9467bd'}
GLYPH_DEFAULT_COLOR = '#555555'          # feature categories without a CATEGORY_COLORS entry
GLYPH_SYMBOLS = {'source': 'star', 'probe': 'circle'}   # point glyph per category, else 'diamond'
HIGHLIGHT_COLOR = '#ffa000'
HOVER_COLOR = '#00a8d8'                  # hovered settings selection entry / model tree node (dashed)
FACE_LABEL_COLOR = '#204a87'
# drawing style of both canvases (RGBA 0..255; scene_api sends it as the scene's `style`)
CUT_LINE_COLOR = '#7a3db8'                     # a side view's cut line in the top view
LAYER_SHADE_RGBA = (0, 80, 200, 30)            # side views: the shown layer's band
ABSORBING_FILL_RGBA = (110, 110, 110, 55)      # the absorbing ring / layers
HIGHLIGHT_FILL_ALPHA = 80                      # selection / hover mask fill
GRID_LINE_RGBA = (0, 0, 0, 80)                 # tensor / mapped mesh lines (the dark web theme: white, same alpha)
LABEL_FILL_RGBA = (255, 255, 255, 170)         # label boxes (pg.TextItem fill)

DISPLAY_PIXELS_MAX = 4_000_000   # field display grids and canvas view images: at most this many pixels

# ---- hit tests: tolerances in screen pixels ----
HIT_TOLERANCE_PX = 6          # click distance to a face / outline (boundary selections, outline picking)
NEAREST_TOLERANCE_PX = 12     # click distance to a point / line object


def material_color(index):
    """Colour of the material at position `index` of material_preview's names."""
    return MATERIAL_COLORS[index % len(MATERIAL_COLORS)]


def glyph_color(feature_type):
    return CATEGORY_COLORS.get(feature_type.category, GLYPH_DEFAULT_COLOR)


def glyph_symbol(feature_type):
    """'star' | 'circle' | 'diamond': the marker of a point glyph."""
    return GLYPH_SYMBOLS.get(feature_type.category, 'diamond')


# ---- cells ----
@dataclass(eq=False)
class CellFrame:
    """Full-grid cell edges / centres [m] (physical frame) and the window cell ranges of a MeshEstimate; the z
    fields (graded z included) only in 3D."""
    x_edges: np.ndarray
    y_edges: np.ndarray
    x_centers: np.ndarray
    y_centers: np.ndarray
    x_window: tuple          # (first, last) physical cell index along x
    y_window: tuple
    z_edges: np.ndarray | None = None
    z_centers: np.ndarray | None = None
    z_window: tuple | None = None

    @classmethod
    def from_estimate(cls, mesh):
        x_edges = np.asarray(mesh.x_edges, dtype=np.float64)    # same edges as Domain.cell_edges at build time
        y_edges = np.asarray(mesh.y_edges, dtype=np.float64)
        sides = mesh.npml_sides
        frame = cls(x_edges, y_edges, 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1]),
                    (sides['x_lo'], x_edges.size - sides['x_hi'] - 2), (sides['y_lo'], y_edges.size - sides['y_hi'] - 2))
        if mesh.z_edges is not None:
            z_edges = np.asarray(mesh.z_edges, dtype=np.float64)
            frame.z_edges, frame.z_centers = z_edges, 0.5 * (z_edges[1:] + z_edges[:-1])
            frame.z_window = (sides.get('z_lo', 0), z_edges.size - sides.get('z_hi', 0) - 2)
        return frame

    def edges(self, axis):
        return getattr(self, f'{axis}_edges')

    def centers(self, axis):
        return getattr(self, f'{axis}_centers')

    def window(self, axis):
        return getattr(self, f'{axis}_window')

    def cell(self, axis, coordinate):
        return containing_cell(coordinate, self.edges(axis), *self.window(axis))

    def cell_x(self, x):
        return self.cell('x', x)

    def cell_y(self, y):
        return self.cell('y', y)

    def window_extent(self, axes=('x', 'y')):
        """(u0, u1, v0, v1) [m] of the window along the scene axes (u, v)."""
        (u_edges, (u_first, u_last)), (v_edges, (v_first, v_last)) = ((self.edges(axis), self.window(axis))
                                                                        for axis in axes)
        return u_edges[u_first], u_edges[u_last + 1], v_edges[v_first], v_edges[v_last + 1]


# ---- field cells and display grid ----
def _field_cells(field_data, shape):
    """(extent, x_edges, y_edges, (x_uniform, y_uniform)) of a field's cells [m]: native non-uniform centres along
    either axis -> cell edges from viz.common.edges_from_centers within the extent (graded); uniform centres span centre +- half a spacing
    (downsampled DFT maps sit on their sample centres, not spread over the box edges); no centres: uniform cells over
    the extent."""
    extent = tuple(float(value) for value in field_data.extent)
    x_centers, y_centers = field_data.x_centers, field_data.y_centers
    if x_centers is not None and y_centers is not None:
        x_centers = np.asarray(x_centers, dtype=np.float64)
        y_centers = np.asarray(y_centers, dtype=np.float64)
        if (x_centers.size, y_centers.size) != tuple(shape):
            raise ValueError(f'field centres ({x_centers.size}, {y_centers.size}) do not match values {tuple(shape)}')
        x_uniform = x_centers.size < 3 or has_uniform_spacing(np.diff(x_centers))
        y_uniform = y_centers.size < 3 or has_uniform_spacing(np.diff(y_centers))
        if not (x_uniform and y_uniform):
            x0, x1, y0, y1 = extent
            return (extent, edges_from_centers(x_centers, x0, x1), edges_from_centers(y_centers, y0, y1),
                    (x_uniform, y_uniform))
        extent = (*_centred_span(x_centers, extent[:2]), *_centred_span(y_centers, extent[2:]))
    x0, x1, y0, y1 = extent
    return extent, np.linspace(x0, x1, shape[0] + 1), np.linspace(y0, y1, shape[1] + 1), (True, True)


def _centred_span(centers, span):
    """(lo, hi) of uniform cell centres: first - half spacing, last + half spacing; span with fewer than 2 centres."""
    if centers.size < 2:
        return tuple(span)
    half = 0.5 * (centers[-1] - centers[0]) / (centers.size - 1)
    return float(centers[0] - half), float(centers[-1] + half)


@dataclass
class NativeCells:
    """The cells a shown FieldData lives on (field_cells): values (nx, ny) (float64 kept, else float32), centres and
    edges [m] (graded: viz.common.edges_from_centers, outer edges = the extent; the field's own centres), extent (x0,
    x1, y0, y1) [m] of the cells, per axis whether its cells are uniform, and the display reduction
    (viz.display_reduce mode; signed: peak keeps the sign of the largest magnitude)."""
    values: np.ndarray
    x_centers: np.ndarray
    y_centers: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    mode: str
    signed: bool
    extent: tuple = None
    x_uniform: bool = True
    y_uniform: bool = True

    def cell_indices(self, x, y):
        """(ix, iy) of the cells containing x, y [m] (arrays or scalars): viz.common.containing_cells, the rule of
        line_profile and probes (an edge reads the upper cell), clamped to the cells."""
        return containing_cells(x, self.x_edges), containing_cells(y, self.y_edges)

    def plans(self, x0, x1, y0, y1, n_x, n_y):
        """(x, y) display_reduce AxisPlans of n_x x n_y uniform pixels over (x0, x1, y0, y1) [m]."""
        return axis_plan(self.x_edges, n_x, (x0, x1)), axis_plan(self.y_edges, n_y, (y0, y1))

    def resample(self, x0, x1, y0, y1, n_x, n_y):
        """n_x x n_y uniform pixels over (x0, x1, y0, y1) [m], each the display_reduce reduction of the native cells
        it overlaps (a pixel inside one cell: that cell)."""
        return reduce_to_pixels(self.values, *self.plans(x0, x1, y0, y1, n_x, n_y), self.mode, self.signed)


def field_cells(field_data) -> NativeCells:
    """NativeCells of a FieldData (2D values; float64 stays float64: DFT maps ~1e-35 would underflow float32, others
    float32), the field's default_reduction: what the canvases reduce their view images from (canvas_field
    .view_window), read the hover value and the colour limits of. A FieldData of cell samples gives its display
    image's cells (model.field_data.display_data)."""
    field_data = display_data(field_data)
    values = np.asarray(field_data.values)
    values = values.astype(np.float64 if values.dtype == np.float64 else np.float32, copy=False)
    if values.ndim != 2:
        raise ValueError(f'field values must be 2D (nx, ny), got shape {values.shape}')
    extent, x_edges, y_edges, uniform = _field_cells(field_data, values.shape)
    cells = NativeCells(values, 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1]), x_edges,
                        y_edges, default_reduction(field_data.info), bool(field_data.info.signed), extent, *uniform)
    if not all(uniform):   # the field's own centres (edges_from_centers keeps them exactly only for midpoint centres)
        cells.x_centers = np.asarray(field_data.x_centers, dtype=np.float64)
        cells.y_centers = np.asarray(field_data.y_centers, dtype=np.float64)
    return cells


def display_grid(field_data):
    """(values on a uniform display grid of at most DISPLAY_PIXELS_MAX cells, extent [m], NativeCells or None) of a
    FieldData (the Results Field tab's image; the canvases show view images: canvas_field.view_window): the field's
    own cells when uniform and within DISPLAY_PIXELS_MAX (NativeCells None), else the display_reduce reduction of its
    field_cells (graded cells without resampling; the field's default_reduction: a one-cell peak survives) with the
    cells kept for hover, colour limits and profiles."""
    cells = field_cells(field_data)
    graded = not (cells.x_uniform and cells.y_uniform)
    if not graded and cells.values.size <= DISPLAY_PIXELS_MAX:
        return cells.values, cells.extent, None
    u_plan, v_plan = display_plans(cells.x_edges, cells.y_edges, DISPLAY_PIXELS_MAX)
    return reduce_to_pixels(cells.values, u_plan, v_plan, cells.mode, cells.signed), cells.extent, cells


def display_reduction(field_data):
    """DisplayReduction of the image display_grid shows of field_data: the field's own (FieldData.reduction, e.g. the
    worker's) followed by display_grid's; None when no pixel shows more than one cell."""
    field_data = display_data(field_data)
    own = getattr(field_data, 'reduction', None)
    shape = np.shape(field_data.values)
    if len(shape) != 2:
        raise ValueError(f'field values must be 2D (nx, ny), got shape {shape}')
    _extent, x_edges, y_edges, uniform = _field_cells(field_data, shape)
    if all(uniform) and math.prod(shape) <= DISPLAY_PIXELS_MAX:
        return own
    grid = plans_reduction(*display_plans(x_edges, y_edges, DISPLAY_PIXELS_MAX), default_reduction(field_data.info))
    return grid if own is None else own.then(grid)


# ---- 3D layers ----
def layer_bounds(shapes, size_z):
    """[(z_lo, z_hi)] layer slabs of a 3D model between its objects' z breakpoints (prism / box / cylinder ends,
    sphere poles) inside [0, size_z]."""
    breakpoints = {0.0, float(size_z)}
    for name, shape in shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        if kind.entity_kind == 'domain' and not kind.composite:
            breakpoints.update(float(z) for z in z_extent(name, shapes) if math.isfinite(z) and 0.0 < z < size_z)
    edges = sorted(breakpoints)
    return [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if hi - lo > 1e-9 * size_z]


def absent_from_layer(name, shapes, layer, size_z, outlines):
    """True when a primitive, point, line or sheet has nothing in the layer slab (composites always show); a domain
    primitive's or sheet's outline at the layer's mid-height goes into outlines (the top view draws it, not computed
    twice)."""
    shape = shapes[name]
    kind = GEOMETRY_KINDS[shape.kind]
    if kind.composite:
        return False
    if kind.entity_kind in ('point', 'line'):
        height = point_z(shape.values, size_z)
        return not (layer[0] <= height < layer[1] or (height == layer[1] == size_z))
    if kind.entity_kind == 'sheet' and shape.values['normal'] == 'z':   # a horizontal sheet: in its layer only
        height = shape.values['position']
        outlines[name] = outline(name, shapes)
        return not (layer[0] <= height < layer[1] or (height == layer[1] == size_z))
    drawn = outlines[name] = outline(name, shapes, z=0.5 * (layer[0] + layer[1]))
    return not drawn


# ---- features and faces ----
def enabled_features(spec, physics, physics_type):
    """Yield (feature, feature_type, entities) of the physics' enabled features; unresolvable ones are skipped."""
    for feature in physics.features:
        if not feature.enabled:
            continue
        try:
            feature_type = physics_type.feature_type(feature.type)
            entities = expand_entities(spec, feature.selection)
        except (KeyError, ValueError, TypeError):
            continue
        yield feature, feature_type, entities


def face_texts(spec, registry):
    """{face: ['physics: condition', ...]} from bc_<face> settings and boundary features on outer faces (3D: z faces
    too)."""
    faces = outer_faces(spec)
    texts = {face: [] for face in faces}
    for physics, physics_type in known_physics(spec, registry):
        settings = fill_defaults(physics_type.settings, physics.settings if isinstance(physics.settings, dict)
                                 else {})
        settings_by_name = {param.name: param for param in physics_type.settings}
        claimed = set()
        for face in faces:
            bc_param = settings_by_name.get(f'bc_{face}')
            if bc_param is not None:   # the settings form's drop-down text
                value = settings.get(f'bc_{face}')
                label = dict(bc_param.choice_labels).get(value, value) if isinstance(value, str) else value
                texts[face].append(f'{physics.name}: {label}')
                claimed.add(face)
        for feature, feature_type, entities in enabled_features(spec, physics, physics_type):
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


def channel_glyph_type(registry, physics, feature, feature_type):
    """em_fdfd_nonlinear channel features: the em_fdfd_ez / _hz FeatureType of the channel's polarisation (its
    acts_on_hi_face places the glyph); any other feature: feature_type."""
    params = feature.params if isinstance(feature.params, dict) else {}
    polarization = harmonic_channel_polarizations(physics).get(params.get('channel'))
    if polarization is None:
        return feature_type
    try:
        return registry.physics_type(f'em_fdfd_{polarization}').feature_type(feature_type.name)
    except KeyError:
        return feature_type


# ---- glyph geometry (top view) ----
def line_glyph(model, values, on_hi_face):
    """(2, 2) segment [m] of a line feature: its cell span through the line cell's centre, or that cell's hi
    face (monitors, hi-face sources); the raw segment without a mesh or when not axis-aligned. model: cells,
    size_x, size_y."""
    cells = model.cells
    raw = np.array([[values['x0'], values['y0']], [values['x1'], values['y1']]], dtype=np.float64)
    orientation = line_orientation(values, model.size_x, model.size_y)
    if cells is None or orientation is None:
        return raw
    if orientation == 'horizontal':
        lo, hi = sorted((values['x0'], values['x1']))
        j = cells.cell_y(0.5 * (values['y0'] + values['y1']))
        y = cells.y_edges[j + 1] if on_hi_face else cells.y_centers[j]
        return np.array([[cells.x_edges[cells.cell_x(lo)], y], [cells.x_edges[cells.cell_x(hi) + 1], y]])
    lo, hi = sorted((values['y0'], values['y1']))
    i = cells.cell_x(0.5 * (values['x0'] + values['x1']))
    x = cells.x_edges[i + 1] if on_hi_face else cells.x_centers[i]
    return np.array([[x, cells.y_edges[cells.cell_y(lo)]], [x, cells.y_edges[cells.cell_y(hi) + 1]]])


def cell_box(model, values):
    """Closed outline [m] of a rectangle as the cell-edge box [cell(x0), cell(x1)+1) x [cell(y0), cell(y1)+1)."""
    x0, y0, x1, y1 = values['x0'], values['y0'], values['x1'], values['y1']
    cells = model.cells
    if cells is not None:
        x0, x1 = cells.x_edges[cells.cell_x(x0)], cells.x_edges[cells.cell_x(x1) + 1]
        y0, y1 = cells.y_edges[cells.cell_y(y0)], cells.y_edges[cells.cell_y(y1) + 1]
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def glyph_geometry(model, feature_type, shape) -> dict:
    """Top-view glyph of one feature on one object, on the cells the solver uses (half-open spans / boxes): {points:
    [(x, y)] markers, polylines: [(N, 2)] [m], style 'solid' | 'dash' | 'dashdot', width [px], anchor (x, y) of the
    label (its lower left corner)}. model: cells, shapes, outlines, size_x, size_y."""
    values = shape.values
    entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
    glyph = {'points': [], 'polylines': [], 'style': 'dash', 'width': 2}
    if entity_kind == 'point':
        x, y = values['x'], values['y']
        cells = model.cells
        if cells is not None:
            x, y = cells.x_centers[cells.cell_x(x)], cells.y_centers[cells.cell_y(y)]
        glyph['points'] = [(float(x), float(y))]
        glyph['anchor'] = (float(x), float(y))
    elif entity_kind == 'line':
        is_monitor = feature_type.category == 'monitor'
        segment = line_glyph(model, values, is_monitor or feature_type.acts_on_hi_face)
        glyph.update(polylines=[segment], style='solid' if is_monitor else 'dash', width=3,
                     anchor=(float(segment[0, 0]), float(segment[0, 1])))
    else:
        if shape.kind == 'rectangle' and feature_type.category in ('source', 'monitor'):
            glyph.update(polylines=[cell_box(model, values)], style='dashdot')
        else:
            glyph['polylines'] = list(model.outlines.get(shape.name, []))
        x0, _, _, y1 = bounding_box(shape.name, model.shapes)
        glyph['anchor'] = (float(x0), float(y1))
    return glyph


# ---- highlight ----
def highlight_request(document, node=None):
    """(entities, fill domain objects) of `node` (None: the current node, or every shift-click selected object): its
    selection, or the geometry object itself."""
    if node is None and document.geometry_group:
        return list(document.geometry_group), True
    node = document.current_node if node is None else node
    if not node:
        return [], False
    if node[0] == 'geometry' and len(node) == 2:
        return [node[1]], True
    try:
        kind = document.selection_kind(node)
        if kind is None:
            return [], False
        return list(document.selection_of(node)), kind == 'domain'
    except (KeyError, ValueError, TypeError):
        return [], False


def node_feature_type(document, node):
    """FeatureType of a ('feature', physics, name) node, else None (its object kinds / face rules limit hits)."""
    if not node or node[0] != 'feature' or len(node) != 3:
        return None
    try:
        physics = document.spec.physics_by_name(node[1])
        return document.registry.physics_type(physics.type).feature_type(physics.feature(node[2]).type)
    except KeyError:
        return None


# ---- hit tests (pixel: metres per screen pixel at the current zoom) ----
def polyline_distance(x, y, polyline):
    """Shortest distance from (x, y) to an (N, 2) polyline (a single vertex is a point)."""
    polyline = np.asarray(polyline)
    if len(polyline) == 1:
        return math.hypot(x - polyline[0, 0], y - polyline[0, 1])
    starts, ends = polyline[:-1], polyline[1:]
    segment = ends - starts
    offset = np.array([x, y]) - starts
    length_squared = np.maximum(np.einsum('ij,ij->i', segment, segment), 1e-300)
    fraction = np.clip(np.einsum('ij,ij->i', offset, segment) / length_squared, 0.0, 1.0)
    closest = starts + fraction[:, None] * segment
    return float(np.min(np.hypot(closest[:, 0] - x, closest[:, 1] - y)))


def nearest_outline(model, x, y, names, tolerance):
    """Object whose outline passes within tolerance [m] of (x, y), nearest (later on ties); composites by probing.
    model: outlines, shapes, near_boundary."""
    best_name, best_distance = None, tolerance
    for name in names:
        polylines = model.outlines.get(name, [])
        if polylines:
            distance = min(polyline_distance(x, y, polyline) for polyline in polylines)
        elif GEOMETRY_KINDS[model.shapes[name].kind].composite and model.near_boundary(name, x, y, tolerance):
            distance = tolerance
        else:
            continue
        if distance <= best_distance:
            best_name, best_distance = name, distance
    return best_name


def hit_entity(model, x, y, kind, feature_type, pixel):
    """Entity of selection kind `kind` under (x, y) [m] that feature_type accepts (None: any), or None. model:
    shapes, objects, face_segments, inside_domain, contains (+ nearest_outline's)."""
    object_kinds = feature_type.object_kinds if feature_type is not None else ()

    def eligible(names):
        return [name for name in names if not object_kinds or model.shapes[name].kind in object_kinds]

    if kind == 'boundary':
        tolerance = HIT_TOLERANCE_PX * pixel
        if feature_type is not None and 'line' in feature_type.surface_kinds and model.size_z is None:
            line = nearest_outline(model, x, y, model.objects('line'), tolerance)
            if line is not None:   # before the face it lies on
                return line
        if feature_type is None or feature_type.allow_outer_faces:
            distances = {face: polyline_distance(x, y, segment) for face, segment in model.face_segments().items()}
            if distances:
                face = min(distances, key=distances.get)
                if distances[face] <= tolerance:
                    return face
        if feature_type is not None and not feature_type.allow_interior:
            return None
        return nearest_outline(model, x, y, eligible(model.objects('domain', include_consumed=False)), tolerance)
    if kind == 'domain':
        if not model.inside_domain(x, y):
            return None
        for name in reversed(eligible(model.objects('domain', include_consumed=False))):
            if model.contains(name, x, y):
                return name
        return None if object_kinds else 'all'
    if kind in ('point', 'line'):
        return nearest_outline(model, x, y, eligible(model.objects(kind)), NEAREST_TOLERANCE_PX * pixel)
    if kind == 'interface':   # outlines of unconsumed domain objects (geometry.interface_entities): no faces, no 'all'
        return nearest_outline(model, x, y, eligible(model.objects('domain', include_consumed=False)),
                               HIT_TOLERANCE_PX * pixel)
    raise ValueError(f'unknown selection kind {kind!r}')


def hit_object(model, x, y, pixel):
    """Geometry object under (x, y) [m]: nearest point/line, else nearest outline, else last containing object."""
    name = nearest_outline(model, x, y, model.objects('point') + model.objects('line'), NEAREST_TOLERANCE_PX * pixel)
    if name is None:
        name = nearest_outline(model, x, y, model.objects('domain'), HIT_TOLERANCE_PX * pixel)
    if name is None:
        name = next((candidate for candidate in reversed(model.objects('domain'))
                     if model.contains(candidate, x, y)), None)
    return name
