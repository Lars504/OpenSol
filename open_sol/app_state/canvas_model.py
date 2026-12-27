"""Evaluated model of the model canvas, shared by both GUIs (Qt `gui.canvas.ModelCanvas`, browser `web.scene_api`):
the CPU evaluation of the document (or of its sweep-value estimates) for one view (3D: Top layer, Front / Side cut, a
field's cut plane), the view rules (cut positions and steps, layer choices, node views) and the drawing data of the
geometry and mesh views (absorbing rings, mesh lines per view with their density shade, polar mesh lines, element mesh
cut planes, fit boxes) as
plain numbers / numpy arrays; texts: `canvas_texts`. Qt-free: the front ends only draw what these return."""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.constants import FACES, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.expressions import error_message
from ..model.geometry import (GEOMETRY_KINDS, bounding_box, consumed_objects, domain_map, domain_object_rasterizer,
                              domain_size_z, is_array_copy, material_preview, material_selections, outline,
                              paint_material_index, preview_pixel_centers, rasterize,
                              rasterize_window, resolve_geometry, section_mask, vertical_section, z_extent)
from ..model.interface_sampling import interface_objects, interface_selection, object_outline
from ..viz.common import length_unit, tetrahedron_mesh_cut
from .canvas_field import VIEW_MARGIN
from .canvas_scene import GRID_LINE_RGBA, CellFrame, absent_from_layer, layer_bounds
from .document import COMPUTED_RESULTS_NODE, MESHES_NODE
from .mesh_texts import several_meshes

# tree node (first path element) -> the view selecting it shows; ('geometry',) / ('mesh',) match their objects /
# ('mesh', name) nodes too. Only these switch the canvas view (both GUIs); every other node keeps the shown view.
NODE_VIEWS = {('geometry',): 'geometry', MESHES_NODE: 'mesh', ('mesh',): 'mesh', COMPUTED_RESULTS_NODE: 'field'}
MODES = ('geometry', 'mesh', 'field')

# 3D views: Top = the xy layers, Front / Side = vertical cuts at y = const / x = const (scene axes (u, v))
VIEWS = (('xy', 'Top (xy)'), ('xz', 'Front (xz at y)'), ('yz', 'Side (yz at x)'))
VIEW_AXES = {'xy': ('x', 'y'), 'xz': ('x', 'z'), 'yz': ('y', 'z')}
VIEW_CUT_AXIS = {'xz': 'y', 'yz': 'x'}            # side view -> axis its cut plane is normal to
VIEW_NAMES = {'xz': 'Front', 'yz': 'Side'}
VIEW_FACES = {'xy': FACES, 'xz': ('x_lo', 'x_hi', 'z_lo', 'z_hi'),   # outer faces on the (lo u, hi u, lo v, hi v)
              'yz': ('y_lo', 'y_hi', 'z_lo', 'z_hi')}                 # edges of the view
MATERIAL_PREVIEW_CELLS = 400
ZOOMED_PREVIEW_PIXELS_MAX = 2_000_000   # zoomed_preview: pixels of the viewed part's material image
INTERFACE_OUTLINE_SAMPLES = 2000   # interface selection outlines: sample spacing = plane size / this
INTERFACE_BAND_PX = 6              # width of the shaded read side of an interface selection [preview pixels]
GRID_LINES_MAX = 300               # polar / spherical mesh lines drawn per axis (thinned; tensor / element meshes
                                   # shade lines closer than MESH_LINE_MIN_PX instead: mesh_view)
MESH_LINE_MIN_PX = 3.0             # mesh lines closer than this [screen px] are drawn as a shade (mesh_view)
MESH_SHADE_PX = 2                  # shade pixel [screen px]
MESH_SHADE_ALPHA_MAX = 0.85        # darkest shade (a field under 'Show mesh' stays visible)
ELEMENT_RING_ALPHA, ELEMENT_EDGE_ALPHA = 45, 90   # element edges (0..255): absorbing ring / tetra shell, the rest
MIN_FRAME_FRACTION = 0.5          # fitted view frame: each side at least this fraction of the largest it can be
INFO_BOX_MAX_FRACTION = 0.3       # text box below the plot: its text's height (placed at a fit / resize, so text
#                                   never moves the plot in between) up to this fraction of the area, scrolled beyond
SCALE_BAR_TOLERANCE = 0.05         # scale bar: a vertical bar too where the y scale differs from x by more than this
OUTSIDE_DOMAIN_TEXT = ('Geometry larger than the simulated region: only the part inside is simulated (Select domain '
                       'on the canvas picks the region).')


def node_view(node_path):
    """'geometry' | 'mesh' | 'field' for the tree nodes that switch the canvas view (NODE_VIEWS), else None."""
    return NODE_VIEWS.get(tuple(node_path[:1])) if node_path else None


def selection_view(document):
    """The view the document's current node asks the canvas for: node_view, None when a canvas click selected it
    (the canvas keeps its view: an object picked in the field view) or for a node without a view. The field view
    needs a field: until one is shown, the canvas keeps its view and switches when it arrives."""
    return None if document.selected_on_canvas else node_view(document.current_node)


def view_node(mode, mesh_name=None):
    """Tree node whose selection shows view `mode` (the canvas view buttons, Study > Show geometry / mesh / results):
    Geometry, the mesh `mesh_name` (None: the Meshes group), Results."""
    if mode == 'geometry':
        return ('geometry',)
    if mode == 'mesh':
        return ('mesh', mesh_name) if mesh_name else MESHES_NODE
    if mode == 'field':
        return COMPUTED_RESULTS_NODE
    raise ValueError(f'unknown canvas view {mode!r}; valid: {", ".join(MODES)}')


def field_view(field_data):
    """Canvas view of a FieldData's cut: 'xz' for a y cut, 'yz' for an x cut, else 'xy' (z cuts, 2D, no field)."""
    plane = getattr(field_data, 'plane', None)
    axis = None if plane is None else plane[0]
    return next((view for view, cut_axis in VIEW_CUT_AXIS.items() if cut_axis == axis), 'xy')


def face_segments(size_u, size_v, faces=FACES):
    """{outer face: (2, 2) end points [m]} of a size_u x size_v view; faces = names of its (lo u, hi u, lo v, hi v)
    edges (VIEW_FACES)."""
    lo_u, hi_u, lo_v, hi_v = faces
    return {lo_u: np.array([[0.0, 0.0], [0.0, size_v]]), hi_u: np.array([[size_u, 0.0], [size_u, size_v]]),
            lo_v: np.array([[0.0, 0.0], [size_u, 0.0]]), hi_v: np.array([[0.0, size_v], [size_u, size_v]])}


def split_markers(polylines):
    """(polylines of >= 2 vertices, [vertex (2,)] of the one-vertex ones: points, line crossings of a side view)."""
    curves = [polyline for polyline in polylines if len(polyline) > 1]
    return curves, [polyline[0] for polyline in polylines if len(polyline) == 1]


def side_band(mask, side, width=INTERFACE_BAND_PX):
    """Pixels on `side` ('inside' | 'outside') of a bool preview mask within `width` 4-neighbour steps of its edge."""
    region = mask if side == 'inside' else ~mask
    near = ~region
    for _ in range(width):
        grown = near.copy()
        grown[1:, :] |= near[:-1, :]
        grown[:-1, :] |= near[1:, :]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    return region & near


# ---- evaluated model ----
@dataclass(eq=False)
class EvaluatedModel:
    """CPU evaluation of the document at one revision (SI units); size_x is None when the domain size failed."""
    revision: int
    sweep_value: tuple | None = None                 # ((parameter, value), ...) it was evaluated at (canvas sliders)
    size_x: float | None = None
    size_y: float | None = None
    scale: float = 1e-6                 # metres per scene unit
    unit: str = 'µm'
    shapes: dict = field(default_factory=dict)       # name -> ResolvedShape, spec order
    consumed: set = field(default_factory=set)
    outlines: dict = field(default_factory=dict)     # name -> list of (N, 2) polylines [m]
    problems: list = field(default_factory=list)
    mesh_name: str | None = None                     # the active mesh (the canvas' active mesh name)
    mesh: object | None = None                       # its MeshEstimate / TriangleMeshEstimate
    cells: CellFrame | None = None
    preview: tuple | None = None                     # material_preview(...) result
    size_z: float | None = None                      # 3D models: evaluated size_z [m]; None in 2D
    layers: list = field(default_factory=list)       # 3D: [(z_lo, z_hi)] layer slabs between object z breakpoints
    layer: tuple | None = None                       # 3D: the shown layer (one of layers), None = all (footprints)
    hidden: set = field(default_factory=set)         # 3D: objects absent from the shown layer / cut (no outline, no hits)
    view: str = 'xy'                                 # 3D: 'xy' (layers), 'xz' (cut y = cut), 'yz' (cut x = cut)
    cut: float | None = None                         # side views: cut-plane position [m] along cut_axis; field top
                                                     # view: the shown field's z cut
    field_cut: bool = False                          # the layer is the shown field's (the edited one is kept)
    _preview_masks: dict = field(default_factory=dict)
    _label_points: dict = field(default_factory=dict)   # label_point per composite name
    _preview_centres: tuple | None = None             # 1D (u, v) pixel centres of the preview
    domain_map: object = None                         # 2D polar / spherical domains: geometry.DomainMap, else None
    _zoomed: tuple | None = None                      # (key, EvaluatedModel) of the last zoomed_preview

    def plane_extent(self):
        """(u0, u1, v0, v1) [m] of the shown plane: (0, width, 0, height), a polar / spherical sector's box."""
        if self.domain_map is not None:
            return tuple(float(value) for value in self.domain_map.extent())
        size_u, size_v = self.plane_size()
        return 0.0, size_u, 0.0, size_v

    def face_segments(self):
        """{outer face: (N, 2) polyline [m]} of the shown plane's faces (arcs / rays on a polar sector; rays joined by
        an angle_wrap are no faces: not drawn, picked or highlighted)."""
        if self.domain_map is not None:
            polylines = dict(self.domain_map.face_polylines())
            for face in self.domain_map.wrapped_faces():
                polylines.pop(face, None)
            return {face: np.asarray(polyline, dtype=np.float64) for face, polyline in polylines.items()}
        return face_segments(*self.plane_size(), self.plane_faces)

    def domain_outline(self):
        """Polylines [m] of the shown plane's domain outline (a polar sector with joined rays: its arcs only)."""
        if self.domain_map is not None and self.domain_map.wrapped_faces():
            return list(self.face_segments().values())
        if self.domain_map is not None:
            return [np.asarray(self.domain_map.outline(), dtype=np.float64)]
        size_u, size_v = self.plane_size()
        return [np.array([[0.0, 0.0], [size_u, 0.0], [size_u, size_v], [0.0, size_v], [0.0, 0.0]])]

    def inside_domain(self, u, v):
        """True when the scene point (u, v) [m] lies in the shown plane's domain."""
        if self.domain_map is not None:
            return bool(self.domain_map.contains(u, v))
        size_u, size_v = self.plane_size()
        return 0.0 <= u <= size_u and 0.0 <= v <= size_v

    @property
    def layer_z(self):
        """Mid-height [m] of the shown layer, None when no layer is selected (2D or all layers)."""
        return None if self.layer is None else 0.5 * (self.layer[0] + self.layer[1])

    @property
    def scene_axes(self):
        """Model axes ('x', 'y', 'z') along the scene's (u, v): ('x', 'y') in the top view."""
        return VIEW_AXES[self.view]

    @property
    def cut_axis(self):
        """Side views: the axis the cut plane is normal to ('y' for xz, 'x' for yz); None in the top view."""
        return VIEW_CUT_AXIS.get(self.view)

    @property
    def plane_faces(self):
        """Outer faces on the view's (lo u, hi u, lo v, hi v) edges."""
        return VIEW_FACES[self.view]

    def plane_size(self):
        """(width, height) [m] of the shown plane: (size_x, size_y), (size_x, size_z) or (size_y, size_z)."""
        sizes = {'x': self.size_x, 'y': self.size_y, 'z': self.size_z}
        return tuple(sizes[axis] for axis in self.scene_axes)

    def axis_size(self, axis):
        return {'x': self.size_x, 'y': self.size_y, 'z': self.size_z}[axis]

    def scene_point(self, u, v):
        """(x, y, z) [m] of the scene point (u, v) [m]; z is the shown layer's mid-height (or None) in the top view."""
        if self.view == 'xy':
            return u, v, self.layer_z
        return (u, self.cut, v) if self.view == 'xz' else (self.cut, u, v)

    def plane_box(self, name):
        """(u0, v0, u1, v1) [m] of a domain object in the shown plane (side views: z clamped to the domain)."""
        x0, y0, x1, y1 = bounding_box(name, self.shapes)
        if self.view == 'xy':
            return x0, y0, x1, y1
        z_lo, z_hi = z_extent(name, self.shapes)
        z_lo, z_hi = max(z_lo, 0.0), min(z_hi, self.size_z)
        return (x0, z_lo, x1, z_hi) if self.view == 'xz' else (y0, z_lo, y1, z_hi)

    def entity_kind(self, name):
        return GEOMETRY_KINDS[self.shapes[name].kind].entity_kind

    def objects(self, entity_kind, include_consumed=True):
        """Pickable objects of an entity kind (array copies never: no spec object, their array is picked)."""
        return [name for name in self.shapes if self.entity_kind(name) == entity_kind
                and (include_consumed or name not in self.consumed) and name not in self.hidden
                and not is_array_copy(name)]

    def contains(self, name, u, v):
        """True when scene point (u, v) [m] is inside the domain object (top view: its cross-section at the shown layer,
        its xy footprint on all layers)."""
        if self.view == 'xy' and self.layer_z is None:
            return bool(rasterize(name, self.shapes, np.array([[u]]), np.array([[v]]), np)[0, 0])
        x, y, z = self.scene_point(u, v)
        _, cropped = rasterize_window(name, self.shapes, np.array([x]), np.array([y]), np, z)
        return bool(cropped.any())

    def near_boundary(self, name, u, v, tolerance):
        """True when the object's inside/outside changes within `tolerance` of (u, v) (composites have no outline)."""
        if self.view != 'xy' or self.layer_z is not None:
            inside = np.array([self.contains(name, probe_u, probe_v) for probe_u, probe_v in
                               ((u, v), (u - tolerance, v), (u + tolerance, v), (u, v - tolerance), (u, v + tolerance))])
            return bool(inside.any() and not inside.all())
        probes_x = np.array([[u, u - tolerance, u + tolerance, u, u]])
        probes_y = np.array([[v, v, v, v - tolerance, v + tolerance]])
        inside = rasterize(name, self.shapes, probes_x, probes_y, np)[0]
        return bool(inside.any() and not inside.all())

    def preview_centres(self):
        """1D (u, v) pixel centres [m] of the material preview (None without one)."""
        if self.preview is None:
            return None
        if self._preview_centres is None:
            index_image, _, extent = self.preview
            self._preview_centres = preview_pixel_centers(extent, index_image.shape)
        return self._preview_centres

    def preview_mask(self, name):
        """Bool mask of a domain object on the material-preview grid (None without a preview)."""
        if self.preview is None:
            return None
        if name not in self._preview_masks:
            index_image = self.preview[0]
            centres = self.preview_centres()
            try:
                if self.view != 'xy':
                    self._preview_masks[name] = section_mask(name, self.shapes, (self.cut_axis, self.cut), *centres)
                    return self._preview_masks[name]
                window, cropped = rasterize_window(name, self.shapes, *centres, np, self.layer_z)
                mask = np.zeros(index_image.shape, dtype=bool)
                mask[window] = cropped
                self._preview_masks[name] = mask
            except (ValueError, KeyError):
                self._preview_masks[name] = None
        return self._preview_masks[name]

    def label_point(self, name):
        """(u, v) [m] of a composite object's name label: its box centre when that is inside it, else the preview pixel
        inside it farthest from its edge (a shell's label sits on the shell, not in its hole over what the hole
        holds); the box centre without a preview mask or when the object misses the preview."""
        if name not in self._label_points:
            self._label_points[name] = self._label_point(name)
        return self._label_points[name]

    def _label_point(self, name):
        u0, v0, u1, v1 = self.plane_box(name)
        centre = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        mask = self.preview_mask(name)
        if mask is None or not mask.any():
            return centre
        pixel_u, pixel_v = self.preview_centres()
        i = min(max(int(np.searchsorted(pixel_u, centre[0])), 0), len(pixel_u) - 1)
        j = min(max(int(np.searchsorted(pixel_v, centre[1])), 0), len(pixel_v) - 1)
        if mask[i, j]:
            return centre
        from scipy.ndimage import distance_transform_edt
        inside = np.pad(mask, 1)   # the preview's border counts as an edge
        i, j = np.unravel_index(int(np.argmax(distance_transform_edt(inside)[1:-1, 1:-1])), mask.shape)
        return float(pixel_u[i]), float(pixel_v[j])

    def domain_pixels(self):
        """Bool mask of the preview pixels inside the domain (a polar sector's pixels; all on a Cartesian plane)."""
        if self.preview is None:
            return None
        if self.domain_map is None:
            return np.ones(self.preview[0].shape, dtype=bool)
        pixel_u, pixel_v = self.preview_centres()
        return np.asarray(self.domain_map.contains(pixel_u[:, None], pixel_v[None, :]), dtype=bool)


# ---- evaluation ----
@dataclass(eq=False)
class EvaluationInputs:
    """What the evaluation reads from the document (or its sweep-value estimates): read on the document's thread (the
    server: under its lock, spec copied), then evaluated anywhere."""
    revision: int
    spec: object
    registry: object
    parameters: dict
    evaluation_errors: dict
    mesh_name: str | None
    mesh_result: tuple                   # (estimate or None, problem text)
    sweep_value: tuple | None = None     # ((parameter, value), ...) shown, None = the document's parameters
    sweep_problem: str = ''              # the sweep value cannot be set (the model values are shown)


def evaluation_inputs(document, mesh_name, sweep_value=None, estimates=None, copy_spec=False):
    """EvaluationInputs of the document, or of `estimates` (document.SweepValueEstimates of `sweep_value`; None while
    the values cannot be set: the model values with a problem line). copy_spec: a private spec copy (the server
    evaluates outside its lock; the document's spec is mutated in place by edits)."""
    source = document if estimates is None else estimates
    spec = source.spec
    return EvaluationInputs(
        revision=document.revision, spec=spec.copy() if copy_spec else spec, registry=document.registry,
        parameters=source.parameters(), evaluation_errors=source.evaluation_errors(), mesh_name=mesh_name,
        mesh_result=source.mesh_estimate(mesh_name) if mesh_name is not None else (None, None),
        sweep_value=sweep_value,
        sweep_problem=('The sweep value cannot be set in this model: the model values are shown.'
                       if sweep_value is not None and estimates is None else ''))


def evaluate(inputs, mode='geometry', view='xy', layer=None, cuts=None, field_data=None, display_extent=None):
    """EvaluatedModel of the inputs in one view: mode 'field' takes the view and cut of field_data's plane (its z cut
    picks the layer holding it); else `view` ('xy' | 'xz' | 'yz', 3D), `layer` ((z_lo, z_hi) of the top view, kept
    while it still exists; None = all layers) and `cuts` ({'x' | 'y': position [m]} of the side views; missing or
    outside: mid-domain). display_extent: the shown field's extent, scaling the view when the domain fails. Problems
    go to model.problems (the banner). The caller keeps model.layer as its layer unless model.field_cut, and 'xy' as
    its view when model.size_z is None."""
    model = EvaluatedModel(revision=inputs.revision, sweep_value=inputs.sweep_value, mesh_name=inputs.mesh_name)
    if inputs.sweep_problem:
        model.problems.append(inputs.sweep_problem)
    spec, parameters = inputs.spec, inputs.parameters
    model.problems.extend(f'Parameter {name!r}: {message}' for name, message in inputs.evaluation_errors.items())
    try:
        window_map = domain_map(spec, parameters)
    except ValueError as exc:            # ExpressionError included
        model.problems.append(f'Domain: {exc}')
        if display_extent is not None:
            x0, x1, y0, y1 = display_extent
            model.scale, model.unit = length_unit(max(x1 - x0, y1 - y0))
        return model
    if window_map.mapped:   # the canvas draws the sector in the drawing plane: sizes of its box [m]
        model.domain_map = window_map
        x0, x1, y0, y1 = window_map.extent()
        size_x, size_y = float(x1 - x0), float(y1 - y0)
    else:
        size_x, size_y = float(window_map.size_x), float(window_map.size_y)
    model.size_x, model.size_y = size_x, size_y
    model.scale, model.unit = length_unit(max(size_x, size_y))
    geometry_errors = {}
    model.shapes = resolve_geometry(spec, parameters, errors=geometry_errors, masks=True)
    model.problems.extend(f'Geometry {name!r}: {message}' for name, message in geometry_errors.items())
    model.consumed = consumed_objects(spec) | {name for name in model.shapes if is_array_copy(name)}
    if not window_map.mapped and _reaches_outside(model):
        model.problems.append(OUTSIDE_DOMAIN_TEXT)
    mesh, mesh_error = inputs.mesh_result
    if mesh_error:
        model.problems.append(f"Mesh '{model.mesh_name}': {mesh_error}" if several_meshes(spec)
                              else f'Mesh: {mesh_error}')
    if mesh is not None:
        model.mesh = mesh
        # a polar / spherical mesh has logical (r, angle) cells, a triangle mesh none: no rectilinear cell frame
        # (snapping, readout)
        model.cells = (CellFrame.from_estimate(mesh) if mesh.kind == TENSOR_MESH and mesh.domain_map is None
                       else None)
    _evaluate_layers(model, spec, parameters, mode, view, layer, field_data)
    cut = None
    if model.view == 'xy':
        for name in model.shapes:
            if name in model.hidden:
                model.outlines[name] = []
            elif name not in model.outlines:   # absent_from_layer drew the layer's primitives already
                model.outlines[name] = outline(name, model.shapes, z=model.layer_z)
    else:
        model.cut = (float(field_data.plane[1]) if mode == 'field'
                     else cut_position(model, model.cut_axis, cuts or {}))
        _evaluate_section(model)
        cut = (model.cut_axis, model.cut)
    try:
        model.preview = material_preview(spec, parameters, max_cells=MATERIAL_PREVIEW_CELLS, shapes=model.shapes,
                                         z=model.layer_z if cut is None else None, cut=cut)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        model.problems.append(f'Material preview: {error_message(exc)}')
    return model


def _reaches_outside(model) -> bool:
    """True when a top-level domain object reaches beyond the Cartesian x-y window (0..size_x, 0..size_y)."""
    tolerance = 1e-9 * max(model.size_x, model.size_y)
    for name, shape in model.shapes.items():
        if name in model.consumed or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            continue
        x0, y0, x1, y1 = bounding_box(name, model.shapes)
        if x0 < -tolerance or y0 < -tolerance or x1 > model.size_x + tolerance or y1 > model.size_y + tolerance:
            return True
    return False


def _evaluate_layers(model, spec, parameters, mode, view, layer, field_data):
    """3D: size_z, the layer slabs, the shown layer (kept while it still exists; a field's z cut: the layer holding
    it), the view and, in the top view, the objects absent from the layer."""
    try:
        model.size_z = domain_size_z(spec, parameters)
    except ValueError as exc:
        model.problems.append(f'Domain size_z: {exc}')
    if model.size_z is None:
        return
    model.layers = layer_bounds(model.shapes, model.size_z)
    model.layer = tuple(layer) if layer is not None and tuple(layer) in model.layers else None
    model.view = field_view(field_data) if mode == 'field' else view
    plane = getattr(field_data, 'plane', None)
    if mode == 'field' and model.view == 'xy' and plane is not None:
        model.field_cut = True
        model.cut = float(plane[1])
        model.layer = layer_at(model.layers, model.cut)
    if model.layer is not None and model.view == 'xy':
        model.hidden = {name for name in model.shapes
                        if absent_from_layer(name, model.shapes, model.layer, model.size_z, model.outlines)}


def _evaluate_section(model):
    """Side views: every object's section outline at model.cut and the objects the cut misses (composites have no
    outline and always show)."""
    tolerance = cut_tolerance(model)
    for name, shape in model.shapes.items():
        model.outlines[name] = vertical_section(name, model.shapes, (model.cut_axis, model.cut), model.size_z,
                                                tolerance)
        if not model.outlines[name] and not GEOMETRY_KINDS[shape.kind].composite:
            model.hidden.add(name)


# ---- view rules ----
def cut_position(model, axis, cuts):
    """Cut position [m] along axis 'x' / 'y': the chosen one (cuts[axis]) while inside the domain, else mid-domain."""
    size_axis = model.size_x if axis == 'x' else model.size_y
    chosen = cuts.get(axis)
    return chosen if chosen is not None and 0.0 <= chosen <= size_axis else 0.5 * size_axis


def cut_tolerance(model, axis=None):
    """Half the width [m] of the mesh cell holding the cut along axis (default the side view's; points / lines in it
    show in the side view), else half a preview pixel."""
    axis = axis or model.cut_axis
    if model.cells is not None and model.cells.edges(axis) is not None:
        edges = model.cells.edges(axis)
        index = model.cells.cell(axis, model.cut)
        return 0.5 * float(edges[index + 1] - edges[index])
    return 0.5 * model.axis_size(axis) / MATERIAL_PREVIEW_CELLS


def spin_axis(model, mode):
    """Axis of the cut-position box: the side view's cut axis, 'z' for a field's cut in the top view, else None."""
    if model.view != 'xy':
        return model.cut_axis
    return 'z' if mode == 'field' and model.cut is not None else None


def cut_control(model, mode):
    """3D view row's cut box: {axis, position, low, high, step} [m] (step: one mesh cell), None without one."""
    axis = spin_axis(model, mode)
    if axis is None or model.size_z is None:
        return None
    return {'axis': axis, 'position': float(model.cut), 'low': 0.0, 'high': float(model.axis_size(axis)),
            'step': 2.0 * cut_tolerance(model, axis)}


def layer_choices(model):
    """[(label, (z_lo, z_hi) or None)] of the Layer selector: 'All layers' + one per layer slab."""
    scale, unit = length_unit(model.size_z) if model.size_z is not None else (1.0, 'm')
    return ([('All layers (footprints, full-height drawing)', None)]
            + [(f'z {lo / scale:.4g} to {hi / scale:.4g} {unit}', (lo, hi)) for lo, hi in model.layers])


def layer_at(layers, z):
    """The layer slab (z_lo, z_hi) holding height z [m] by the containing-cell rule (a breakpoint belongs to the upper
    layer, the domain top to the last one), None outside every layer."""
    for index, (low, high) in enumerate(layers):
        if low <= z < high or (z == high and index == len(layers) - 1):
            return low, high
    return None


def picked_layer(model, z):
    """Side views: the layer slab holding height z [m] (a double click makes it the Top view's layer), None when z is
    in none or that layer is shown already."""
    layer = layer_at(model.layers, z)
    return None if layer is None or layer == model.layer else layer


def shown_axes(model, mode, field_data):
    """Scene (u, v) axis names: the shown field's axes in the field view (a 3D side cut left on screen after the model
    became 2D keeps its own), else the evaluated view's."""
    if mode == 'field' and field_data is not None:
        return tuple(field_data.axes)
    return model.scene_axes


def view_is_stale(model, mode, view, active_mesh, sweep_value, field_data):
    """True when the model was evaluated for another mesh than the active one or another sweep value, or (3D) for
    another view than the mode shows (the field view: the view and cut of the shown field's plane)."""
    if model.mesh_name != active_mesh or model.sweep_value != sweep_value:
        return True
    if model.size_z is None:
        return False
    if mode != 'field':   # a field top view's model holds the field's layer, not the edited one
        return model.view != view or (model.view == 'xy' and model.cut is not None)
    plane = getattr(field_data, 'plane', None)
    return model.view != field_view(field_data) or (plane is not None and model.cut != float(plane[1]))


# ---- drawing data (geometry / mesh views) ----
def section_glyph(model, feature_type, shape):
    """Side views: glyph of one feature on the object's section like canvas_scene.glyph_geometry ({polylines,
    points, style, width, anchor}): points and line crossings as markers, lines in the cut as segments, no cell
    snapping; None when the cut misses the object."""
    curves, markers = split_markers(model.outlines.get(shape.name, []))
    entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
    if entity_kind == 'domain':
        u0, _, _, v1 = model.plane_box(shape.name)
        anchor = (u0, v1)
    elif curves or markers:
        anchor = tuple(curves[0][0]) if curves else tuple(markers[0])
    else:
        return None
    solid = entity_kind == 'line' and feature_type.category == 'monitor'
    return {'polylines': curves, 'points': [tuple(marker) for marker in markers],
            'style': 'solid' if solid else 'dash', 'width': 3 if entity_kind == 'line' else 2,
            'anchor': tuple(float(value) for value in anchor)}


def outer_rings(inner, outer):
    """Rectangles (u0, u1, v0, v1) [m] of the outer box beyond the inner one (u strips full height, v strips the inner
    width): an absorbing ring / shell."""
    inner_u0, inner_u1, inner_v0, inner_v1 = inner
    outer_u0, outer_u1, outer_v0, outer_v1 = outer
    return [ring for ring, present in (((outer_u0, inner_u0, outer_v0, outer_v1), outer_u0 < inner_u0),
                                       ((inner_u1, outer_u1, outer_v0, outer_v1), outer_u1 > inner_u1),
                                       ((inner_u0, inner_u1, outer_v0, inner_v0), outer_v0 < inner_v0),
                                       ((inner_u0, inner_u1, inner_v1, outer_v1), outer_v1 > inner_v1)) if present]


def tetrahedra_plane_extent(model):
    """(u0, u1, v0, v1) [m] of a tetrahedron mesh estimate's box (window + PML shell) in the shown plane."""
    extent = model.mesh.extent   # (x0, x1, y0, y1, z0, z1)
    u_index, v_index = ('xyz'.index(axis) for axis in model.scene_axes)
    return extent[2 * u_index], extent[2 * u_index + 1], extent[2 * v_index], extent[2 * v_index + 1]


def absorbing_layer(model):
    """(rings: [(u0, u1, v0, v1)] [m], kind 'cells' | 'triangles' | 'tetrahedra' | None) of the grey absorbing ring of
    the shown plane from the mesh estimate (gui: _draw_pml); ([], None) without one."""
    mesh = model.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH:
        rings = outer_rings((0.0, model.size_x, 0.0, model.size_y), tuple(float(value) for value in mesh.extent))
        return rings, 'triangles' if rings else None
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
        size_u, size_v = model.plane_size()
        rings = outer_rings((0.0, size_u, 0.0, size_v), tetrahedra_plane_extent(model))
        return rings, 'tetrahedra' if rings else None
    cells = model.cells
    if cells is None or (model.view != 'xy' and cells.z_edges is None):
        return [], None
    u_edges, v_edges = (cells.edges(axis) for axis in model.scene_axes)
    rings = outer_rings(cells.window_extent(model.scene_axes), (u_edges[0], u_edges[-1], v_edges[0], v_edges[-1]))
    return rings, 'cells'


@dataclass(frozen=True, eq=False)
class MeshLines:
    """The lines of a shown mesh (mesh view, the field view's Show mesh), drawn per view by mesh_view: a tensor grid
    (u_edges, v_edges [m], lines over their whole span at GRID_LINE_RGBA's alpha) or element edge sets ((segments
    (2k, 2) [m], alpha 0..255), ...); window: the physical window (u0, u1, v0, v1) [m] (drawn dashed)."""
    window: tuple
    u_edges: np.ndarray | None = None
    v_edges: np.ndarray | None = None
    sets: tuple = ()


@dataclass(frozen=True, eq=False)
class MeshView:
    """What a canvas draws of MeshLines in one view: sets ((segments (2k, 2) [m], alpha 0..255), ...) of the lines at
    least MESH_LINE_MIN_PX apart (visible ones only), and the shade of the rest: uint8 alpha (n_u, n_v) of the line
    colour over shade_extent (u0, u1, v0, v1) [m] (None: nothing shaded)."""
    sets: tuple
    shade: np.ndarray | None
    shade_extent: tuple | None


def tensor_mesh_lines(model, cells=None):
    """MeshLines of the shown plane's tensor cells over the full grid (PML included; side views: the graded z cells),
    every edge (mesh_view draws the ones far enough apart, a shade for the rest); None when the view has no cells
    (cells: another level's, default the model's)."""
    cells = model.cells if cells is None else cells
    if cells is None or (model.view != 'xy' and cells.z_edges is None):
        return None
    u_axis, v_axis = model.scene_axes
    return MeshLines(tuple(float(value) for value in cells.window_extent(model.scene_axes)),
                     u_edges=np.asarray(cells.edges(u_axis), dtype=np.float64),
                     v_edges=np.asarray(cells.edges(v_axis), dtype=np.float64))


def element_mesh_lines(sets, window):
    """MeshLines of element edge sets ((segments (2k, 2) [m], alpha 0..255), ...: drawn in order) with the dashed
    window (u0, u1, v0, v1) [m]."""
    return MeshLines(tuple(float(value) for value in window),
                     sets=tuple((np.asarray(segments, dtype=np.float64).reshape(-1, 2), int(alpha))
                                for segments, alpha in sets))


def mesh_view(lines, view_range, view_pixels) -> MeshView:
    """MeshView of MeshLines in a view (view_range (u_lo, u_hi, v_lo, v_hi) [m], view_pixels (n_u, n_v): the view's
    screen pixels over it, the unit of a 1-pixel line): lines closer than MESH_LINE_MIN_PX (tensor cells narrower,
    element edges shorter) become a shade of MESH_SHADE_PX pixels whose alpha is that of their lines laid over each
    other: 1 - prod (1 - alpha_line) ** (lines per pixel), at most MESH_SHADE_ALPHA_MAX; the visible range is padded
    by canvas_field.VIEW_MARGIN, as field view images. The ONE rule of both canvases (no thinning)."""
    u_lo, u_hi, v_lo, v_hi = (float(value) for value in view_range)
    n_u, n_v = view_pixels
    if not (n_u >= 1 and n_v >= 1):
        raise ValueError(f'view pixels {view_pixels} must be >= 1 per axis')
    if not (u_hi > u_lo and v_hi > v_lo):   # zoomed in past float resolution
        return MeshView((), None, None)
    pixel = ((u_hi - u_lo) / n_u, (v_hi - v_lo) / n_v)   # [m] per screen pixel
    margin_u, margin_v = VIEW_MARGIN * (u_hi - u_lo), VIEW_MARGIN * (v_hi - v_lo)
    padded = (u_lo - margin_u, u_hi + margin_u, v_lo - margin_v, v_hi + margin_v)
    if lines.u_edges is not None:
        return _tensor_view(lines, padded, pixel)
    return _element_view(lines, padded, pixel)


def _shade_axis(low, high, pixel):
    """(edges of the shade pixels [m], count) over [low, high] at MESH_SHADE_PX screen pixels of `pixel` [m]."""
    count = max(1, math.ceil((high - low) / (MESH_SHADE_PX * pixel)))
    return np.linspace(low, high, count + 1), count


def _shade_alpha(log_transmission):
    """uint8 shade alpha of summed log transmissions (sum of lines per pixel x log(1 - alpha_line))."""
    alpha = np.minimum(MESH_SHADE_ALPHA_MAX, -np.expm1(log_transmission))
    return np.rint(alpha * 255.0).astype(np.uint8)


def _tensor_view(lines, padded, pixel):
    """mesh_view of a tensor grid: per axis, cells narrower than MESH_LINE_MIN_PX shade (fine cells per screen pixel,
    separable), the edges of wider ones are lines across the grid."""
    u_edges, v_edges = lines.u_edges, lines.v_edges
    full = (u_edges[0], u_edges[-1], v_edges[0], v_edges[-1])
    window = (max(full[0], padded[0]), min(full[1], padded[1]), max(full[2], padded[2]), min(full[3], padded[3]))
    if not (window[0] < window[1] and window[2] < window[3]):
        return MeshView((), None, None)
    log_line = math.log1p(-GRID_LINE_RGBA[3] / 255.0)
    shade_axes, line_axes = [], []
    axes = ((u_edges, window[0], window[1], pixel[0]), (v_edges, window[2], window[3], pixel[1]))
    for edges, low, high, step in axes:
        fine = np.diff(edges) < MESH_LINE_MIN_PX * step
        wide_edge = ~np.r_[fine[0], fine[:-1] | fine[1:], fine[-1]]   # no fine cell on either side
        inside = (edges >= low) & (edges <= high)
        line_axes.append(edges[wide_edge & inside])
        shade_edges, count = _shade_axis(low, high, step)
        if fine.any():   # fine cells per shade pixel: the fine-cell count interpolated along the edges
            fine_count = np.interp(shade_edges, edges, np.r_[0.0, np.cumsum(fine)])
            shade_axes.append(np.diff(fine_count) / MESH_SHADE_PX)   # fine edges per screen pixel
        else:
            shade_axes.append(np.zeros(count))
    segments = []
    (u_lines, v_lines) = line_axes
    if u_lines.size:   # lines of constant u over the whole v span of the grid
        segments.append(np.column_stack([np.repeat(u_lines, 2), np.tile(full[2:], u_lines.size)]))
    if v_lines.size:
        segments.append(np.column_stack([np.tile(full[:2], v_lines.size), np.repeat(v_lines, 2)]))
    sets = ((np.concatenate(segments), GRID_LINE_RGBA[3]),) if segments else ()
    density_u, density_v = shade_axes
    if not (density_u.any() or density_v.any()):
        return MeshView(sets, None, None)
    shade = _shade_alpha((density_u[:, None] + density_v[None, :]) * log_line)
    return MeshView(sets, shade, window)


def _element_view(lines, padded, pixel):
    """mesh_view of element edge sets: edges at least MESH_LINE_MIN_PX long that cross the view are lines, shorter
    ones shade (their length sampled about once per shade pixel into the pixels it crosses)."""
    u0, u1, v0, v1 = padded
    shade_u, count_u = _shade_axis(u0, u1, pixel[0])
    shade_v, count_v = _shade_axis(v0, v1, pixel[1])
    log_transmission = None
    sets = []
    for segments, alpha in lines.sets:
        if not len(segments):
            continue
        start, end = segments[0::2], segments[1::2]
        low, high = np.minimum(start, end), np.maximum(start, end)
        visible = (high[:, 0] >= u0) & (low[:, 0] <= u1) & (high[:, 1] >= v0) & (low[:, 1] <= v1)
        start, end = start[visible], end[visible]
        delta = (end - start) / np.asarray(pixel)
        length = np.hypot(delta[:, 0], delta[:, 1])   # [screen px]
        long = length >= MESH_LINE_MIN_PX
        if long.any():
            pairs = np.empty((2 * int(long.sum()), 2))
            pairs[0::2], pairs[1::2] = start[long], end[long]
            sets.append((pairs, alpha))
        short = ~long
        if not short.any():
            continue
        start, end, length = start[short], end[short], length[short]
        samples = np.maximum(1, np.ceil(length / MESH_SHADE_PX)).astype(np.int64)
        owner = np.repeat(np.arange(samples.size), samples)
        first = np.cumsum(samples) - samples
        fraction = (np.arange(owner.size) - first[owner] + 0.5) / samples[owner]
        points = start[owner] + fraction[:, None] * (end - start)[owner]
        iu = np.floor((points[:, 0] - u0) / (u1 - u0) * count_u).astype(np.int64)
        iv = np.floor((points[:, 1] - v0) / (v1 - v0) * count_v).astype(np.int64)
        kept = (iu >= 0) & (iu < count_u) & (iv >= 0) & (iv < count_v)
        weight = (length / samples)[owner[kept]] / MESH_SHADE_PX ** 2   # line length per screen pixel of the block
        density = np.bincount(iu[kept] * count_v + iv[kept], weights=weight, minlength=count_u * count_v)
        term = density.reshape(count_u, count_v) * math.log1p(-alpha / 255.0)
        log_transmission = term if log_transmission is None else log_transmission + term
    if log_transmission is None or not log_transmission.any():
        return MeshView(tuple(sets), None, None)
    return MeshView(tuple(sets), _shade_alpha(log_transmission), (u0, u1, v0, v1))


def mapped_mesh_polylines(model):
    """Polar / spherical mesh: (polylines [m] of the arcs (r edges) and rays (angle edges) of the logical grid, r_step,
    angle_step)."""
    mesh, window_map = model.mesh, model.domain_map
    r_edges, angle_edges = mesh.window_edges('x'), mesh.window_edges('y')
    r_step = max(1, math.ceil(r_edges.size / GRID_LINES_MAX))
    angle_step = max(1, math.ceil(angle_edges.size / GRID_LINES_MAX))
    r_lines = np.unique(np.append(r_edges[::r_step], r_edges[-1]))
    angle_lines = np.unique(np.append(angle_edges[::angle_step], angle_edges[-1]))
    arc_angles = np.linspace(0.0, window_map.size_y, 2 + int(64 * window_map.size_y / math.pi))
    polylines = [np.column_stack(window_map.to_physical(np.full_like(arc_angles, radius), arc_angles))
                 for radius in r_lines]
    polylines += [np.column_stack(window_map.to_physical(np.array([0.0, window_map.size_x]), np.full(2, angle)))
                  for angle in angle_lines]
    return polylines, r_step, angle_step


def tetrahedron_cut_plane(model, mode, field_data):
    """(normal axis, position [m]) of the plane tetrahedra are cut by: the shown field's cut in the field view, else
    the shown layer's mid-height (all layers: the domain's) or the side view's cut."""
    if mode == 'field' and field_data is not None and field_data.plane is not None:
        return field_data.plane[0], float(field_data.plane[1])
    if model.view == 'xy':
        return 'z', float(model.layer_z if model.layer_z is not None else 0.5 * model.size_z)
    return model.cut_axis, float(model.cut)


class TetrahedronCutCache:
    """The last tetrahedron_mesh_cut (a drawing is cut again only when its data, plane or scene axes change). Safe to
    share between threads (the server's request threads): a call returns the cut of its own arguments."""

    def __init__(self):
        self._entry = None

    def cut(self, data, axis, position, scene_axes):
        """(segments, shell_segments) (2k, 2) [m] of the tetrahedra's cross-sections with the plane."""
        key = (id(data), axis, position, tuple(scene_axes))
        entry = self._entry   # one read: another thread may replace the entry meanwhile
        if entry is None or entry[0] != key or entry[1] is not data:
            entry = self._entry = (key, data, tetrahedron_mesh_cut(data, axis, position, scene_axes))
        return entry[2]


def element_window_extent(drawing, scene_axes):
    """(u0, u1, v0, v1) [m] of a MeshDrawing's physical window in the shown plane."""
    data = drawing.lines
    if drawing.kind == TETRAHEDRON_MESH:
        u_index, v_index = ('xyz'.index(name) for name in scene_axes)
        return data.window[u_index], data.window[3 + u_index], data.window[v_index], data.window[3 + v_index]
    x0, y0, x1, y1 = data.window
    return x0, x1, y0, y1


def fit_state(model, mode, field_extent, stretch_z):
    """(plane_key, mode_detail, boxes) of a fit decision (gui: _reset_view_if_needed): plane_key changes (view plane,
    domain size, scale, stretch) refit; mode_detail (None in the field view: (PML cell counts, element ring extent))
    refits when it changes on the fitted plane; boxes = [(u0, u1, v0, v1)] [m] to fit (plane, ring, full grid outside
    the field view, the field)."""
    field_mode = mode == 'field'
    plane_extent = model.plane_extent() if model.size_x is not None else None
    stretched = model.view != 'xy' and bool(stretch_z)
    ring_extent = None   # element meshes: the absorbing ring's / shell's outer edge
    if not field_mode and model.mesh is not None and model.mesh.kind == TRIANGLE_MESH:
        ring_extent = tuple(float(value) for value in model.mesh.extent)
    elif not field_mode and model.mesh is not None and model.mesh.kind == TETRAHEDRON_MESH:
        ring_extent = tuple(float(value) for value in tetrahedra_plane_extent(model))
    plane_key = (model.view, plane_extent, model.scale, stretched)
    pml_cells = tuple(sorted(model.mesh.npml_sides.items())) if model.mesh is not None else None
    mode_detail = None if field_mode else (pml_cells, ring_extent)
    boxes = []
    if plane_extent is not None:
        boxes.append(plane_extent)
    if ring_extent is not None:
        boxes.append(ring_extent)
    cells = model.cells
    if not field_mode and cells is not None and (model.view == 'xy' or cells.z_edges is not None):
        u_edges, v_edges = (cells.edges(axis) for axis in model.scene_axes)
        boxes.append((float(u_edges[0]), float(u_edges[-1]), float(v_edges[0]), float(v_edges[-1])))
    if field_extent is not None:
        boxes.append(tuple(float(value) for value in field_extent))
    return plane_key, mode_detail, boxes


def fit_box(boxes):
    """(u0, u1, v0, v1) [m] spanning every box, None without one."""
    if not boxes:
        return None
    return (min(box[0] for box in boxes), max(box[1] for box in boxes), min(box[2] for box in boxes),
            max(box[3] for box in boxes))


# ---- scale bar ----
def round_length(longest):
    """Longest length of the form 1, 2 or 5 x 10^k that is at most `longest` (> 0)."""
    longest = float(longest)
    decade = 10.0 ** math.floor(math.log10(longest))
    return next((factor for factor in (5.0, 2.0, 1.0) if factor * decade <= longest), 1.0) * decade


def length_text(length_m):
    """'2 µm' of a length [m], in the unit viz.common.length_unit picks for it."""
    scale, unit = length_unit(length_m * (1.0 + 1e-9))   # a rounded-down 1 µm stays '1 µm', not '1000 nm'
    return f'{length_m / scale:.6g} {unit}'


def scale_bar_lengths(scale, low=1e-12, high=1e3):
    """[(length in scene units, text)] of every round_length between low and high [m], ascending: the browser picks
    the longest within its view fraction (a table, so the rounding and texts stay here)."""
    lengths = []
    for exponent in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1):
        for factor in (1.0, 2.0, 5.0):
            length = round_length(factor * 10.0 ** exponent * (1.0 + 1e-12))
            lengths.append((length / scale, length_text(length)))
    return lengths


# ---- readouts ----
def mesh_cell_at(model, u, v):
    """(i, j, width, height [m], region 'window' | 'absorbing layer') of the tensor cell under scene point (u, v) [m],
    None outside the grid or without cells."""
    cells = model.cells
    if cells is None:
        return None
    u_axis, v_axis = model.scene_axes
    if v_axis == 'z' and cells.z_edges is None:
        return None
    u_edges, v_edges = cells.edges(u_axis), cells.edges(v_axis)
    i = int(np.searchsorted(u_edges, u, side='right')) - 1
    j = int(np.searchsorted(v_edges, v, side='right')) - 1
    if not (0 <= i < u_edges.size - 1 and 0 <= j < v_edges.size - 1):
        return None
    (u_first, u_last), (v_first, v_last) = cells.window(u_axis), cells.window(v_axis)
    region = 'window' if u_first <= i <= u_last and v_first <= j <= v_last else 'absorbing layer'
    return i, j, float(u_edges[i + 1] - u_edges[i]), float(v_edges[j + 1] - v_edges[j]), region


def material_at(model, u, v):
    """Material name under scene point (u, v) [m] on the material preview, '' for none (no material), None outside
    the preview or without one."""
    zoomed = model._zoomed   # the finer image of the viewed part first
    for preview in (None if zoomed is None else zoomed[1].preview, model.preview):
        if preview is None:
            continue
        index_image, names, (u0, u1, v0, v1) = preview
        if u0 <= u < u1 and v0 <= v < v1:
            n_u, n_v = index_image.shape
            index = int(index_image[int((u - u0) / (u1 - u0) * n_u), int((v - v0) / (v1 - v0) * n_v)])
            return names[index - 1] if index > 0 else ''
    return None


def zoomed_preview(model, spec, view_range, view_pixels):
    """Copy of a top-view model whose preview (so its preview_mask / domain_pixels too) covers the visible range
    (u_lo, u_hi, v_lo, v_hi) [m] + VIEW_MARGIN at the view's pixel size: narrow guides of a large layout show their
    true edges. None for side views, 1D models, no preview or nothing visible. The last one is kept on the model."""
    if model.preview is None or model.view != 'xy' or 1 in model.preview[0].shape:
        return None
    key = (tuple(view_range), tuple(view_pixels))
    if model._zoomed is not None and model._zoomed[0] == key:
        return model._zoomed[1]
    u0, u1, v0, v1 = model.plane_extent()
    u_lo, u_hi, v_lo, v_hi = view_range
    axes = []
    for lo, hi, low, high, pixels in ((u_lo, u_hi, u0, u1, view_pixels[0]), (v_lo, v_hi, v0, v1, view_pixels[1])):
        if not hi > lo:
            return None
        pixel, margin = (hi - lo) / pixels, VIEW_MARGIN * (hi - lo)
        lo, hi = max(low, lo - margin), min(high, hi + margin)
        if not hi > lo:
            return None
        axes.append((lo, hi, (hi - lo) / pixel))
    shrink = min(1.0, math.sqrt(ZOOMED_PREVIEW_PIXELS_MAX / (axes[0][2] * axes[1][2])))
    shape = tuple(max(1, math.ceil(count * shrink)) for _, _, count in axes)
    extent = axes[0][:2] + axes[1][:2]
    u_centres, v_centres = preview_pixel_centers(extent, shape)
    index_image = paint_material_index(material_selections(spec), domain_object_rasterizer(
        model.shapes, u_centres, v_centres, np, model.layer_z), shape, np)
    if model.domain_map is not None:
        index_image[~model.domain_map.contains(u_centres[:, None], v_centres[None, :])] = 0
    zoomed = replace(model, preview=(index_image, model.preview[1], extent), _preview_masks={}, _label_points={},
                     _preview_centres=None, _zoomed=None)
    model._zoomed = (key, zoomed)
    return zoomed



# ---- interface selections ----
def highlighted_interface(spec, node, entities):
    """The 'interface' SelectionSpec a node highlights: the selected named selection itself, or a derived value over
    exactly one (interface_sampling.interface_selection of its entities); else None."""
    if node and node[0] == 'selection' and len(node) == 2:
        selection = next((item for item in spec.selections if item.name == node[1]), None)
        return selection if selection is not None and selection.kind == 'interface' else None
    return interface_selection(spec, entities)


def shows_interface(model, interface):
    """True when the highlight of an interface selection is its interface band (2D top views), not its outlines."""
    return interface is not None and model.view == 'xy' and model.size_z is None


def interface_highlight(model, spec, selection):
    """An interface selection as interface sampling reads it (2D top views): (segments (n, 2, 2) [m] along its
    objects' outlines (composites: the result's boundary; window-edge parts skipped), band: bool preview mask of the
    side it reads or None)."""
    try:
        objects = interface_objects(spec, selection)
    except (ValueError, TypeError):
        return np.zeros((0, 2, 2)), None
    u0, u1, v0, v1 = model.plane_extent()
    spacing = max(u1 - u0, v1 - v0) / INTERFACE_OUTLINE_SAMPLES
    if model.domain_map is not None:
        def inside(points):
            return np.asarray(model.domain_map.contains(points[:, 0], points[:, 1]), dtype=bool)
    else:
        def inside(points):
            return (points[:, 0] > u0) & (points[:, 0] < u1) & (points[:, 1] > v0) & (points[:, 1] < v1)
    segments, band = [], None
    for name in objects:
        shape = model.shapes.get(name)
        if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            continue
        try:
            points, normals, lengths = object_outline(name, model.shapes, spacing, inside)
        except (ValueError, KeyError):
            continue
        half_tangents = np.column_stack([-normals[:, 1], normals[:, 0]]) * (0.5 * lengths)[:, None]
        segments.append(np.stack([points - half_tangents, points + half_tangents], axis=1))   # (n, 2 ends, 2)
        object_mask = model.preview_mask(name)
        if object_mask is not None:
            band_part = side_band(object_mask, selection.side)
            band = band_part if band is None else band | band_part
    if band is not None and model.domain_map is not None:   # the sector's pixels only
        band &= model.domain_pixels()
    return (np.concatenate(segments) if segments else np.zeros((0, 2, 2))), band


# ---- results meshes ----
def adapted_cells(adapted):
    """CellFrame of an adapted tensor mesh estimate (None: a mapped domain or another mesh kind: no cells)."""
    if adapted is None or adapted.kind != TENSOR_MESH or adapted.domain_map is not None:
        return None
    return CellFrame.from_estimate(adapted)


# ---- 3D preview ----
# a model the 3D preview cannot draw (ExpressionError is a ValueError): shown as text in the picture, not raised
PREVIEW_SCENE_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)


def preview_cut_planes(chosen, centres):
    """Cut planes [(axis, position [m])] of the 3D preview's field: the chosen plane on its axis, the middle window
    cell centre on the others (centres: {axis: window cell centres [m]} of the build summary)."""
    return [chosen if axis == chosen[0] else (axis, centres_axis[len(centres_axis) // 2])
            for axis in 'xyz' for centres_axis in (list(centres.get(axis) or []),)
            if centres_axis or axis == chosen[0]]


STRETCH_HEIGHT_FRACTION = 0.5   # 3D preview 'Stretch z': the box height becomes at least this fraction of its width


def preview_z_stretch(size, stretched):
    """Height scale of the 3D preview's box: 1, or with 'Stretch z' enough to make it STRETCH_HEIGHT_FRACTION of its
    width (size: (x, y, z) [m])."""
    if not stretched:
        return 1.0
    size_x, size_y, size_z = size
    return max(1.0, STRETCH_HEIGHT_FRACTION * max(size_x, size_y) / size_z)
