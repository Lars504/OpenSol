"""Fabrication layouts of a model (CPU, host numpy): per layer (a material, the region it paints with the paint order
applied, or a top-level object as drawn) the exact plane region of the geometry as boundary loops, or the closed
triangle shells of a solid, for the fab file writers of io.fab_export (GDSII, DXF, SVG, Gerber, STL).

Composites and the paint order are polygon booleans (model.polygon_booleans) of the outlines sampled within the
chord tolerance; mirror planes unfold the run's half into the whole device. A finished density design (the layout entry
of a design_region result) is a layer of its own: its outline at the threshold (core.design_layout), cut to the drawn
region of the feature; a finished shape_region gives its polygon itself, cut likewise. Solids: a 2D model's region is
extruded to a thickness; a 3D model is cut into z slices between the ends of its z-extruded objects (untapered z
prisms, boxes, z cylinders), each slice's region extruded exactly, identical neighbouring slices joined. Spheres,
tapered and x / y extruded prisms are closed shells as drawn (no paint order, no clipping): unions of them are their
shells together, an intersection or difference of them is refused (a 3D boolean)."""
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..core.design_layout import design_outline
from ..core.mirror import mirror_faces
from .geometry import (CAD_KIND, GEOMETRY_KINDS, PRISM_KINDS, UNION_KINDS, _prism_faces, _section,
                       domain_entities, domain_map, domain_size, domain_size_z, expand_entities, is_plain,
                       material_paint_order, material_selections, outline, plane_axes, primitive_names,
                       resolve_geometry, z_extent)
from .polygon_booleans import as_ring, boolean, box_ring, ear_clipped, extrusion, loops, reflected, ring_area

LAYER_MODES = ('material', 'object')
DEFAULT_TOLERANCE = 1e-9     # [m] chord tolerance of curved outlines when a caller gives none
_MIN_ARC_SEGMENTS = 16
_MAX_ARC_SEGMENTS = 65536
_MIRROR_AXES = ((0, 'x_lo', 'x_hi'), (1, 'y_lo', 'y_hi'))
_EXTRUDED_KINDS = ('box', 'cylinder_z')   # 3D kinds whose section is one plane shape over a z interval
_AXIS_INDEX = {'x': 0, 'y': 1, 'z': 2}
_DESIGN_MARGIN_CELLS = 2.0   # a design outline runs this many cells past its cells before the drawn region cuts it


@dataclass(frozen=True, eq=False)
class LayoutLayer:
    """One layer: name (a material or an object), the region as loops (plane layouts) or triangles (solid ones)."""
    name: str
    loops: tuple = ()                    # float64 (n, 2) rings [m]: outer loops counter-clockwise, holes clockwise
    triangles: np.ndarray | None = None  # float64 (t, 3, 3) [m], counter-clockwise seen from outside


@dataclass(frozen=True, eq=False)
class Layout:
    """Layers of a plane_layout / solid_layout: materials in paint order (lowest priority first) or objects in spec
    order, layers left empty omitted; notes = what was skipped or exported as drawn (shown to the user)."""
    layers: tuple
    notes: tuple
    solid: bool


class _Unexported(Exception):
    """An object the layout cannot represent (a cad_solid): skipped with a note."""


def arc_segments(radius, tolerance) -> int:
    """Segments of a full circle of radius whose chords stay within tolerance of it: a multiple of 4 (vertices on the
    axes, so mirror unfolding keeps them), 16 .. 65536."""
    if not radius > 0.0 or not tolerance < radius:
        return _MIN_ARC_SEGMENTS
    segments = math.pi / math.acos(1.0 - tolerance / radius)
    return int(min(max(4 * math.ceil(segments / 4.0), _MIN_ARC_SEGMENTS), _MAX_ARC_SEGMENTS))


class _Geometry:
    """Resolved geometry, domain, mirror faces and options of one layout; notes collected once each, in order."""

    def __init__(self, spec, parameters, tolerance, unfold, clip, solid):
        if spec.dimensions == 1:
            raise ValueError('a 1D model has no layout: its geometry is the x axis')
        if not (tolerance is not None and tolerance > 0.0):
            raise ValueError(f'tolerance must be > 0 m, got {tolerance!r}')
        self.spec = spec
        self.tolerance = float(tolerance)
        self.shapes = resolve_geometry(spec, parameters)
        self.three_d = spec.dimensions == 3
        self.size_x, self.size_y = domain_size(spec, parameters)
        self.size_z = domain_size_z(spec, parameters) if self.three_d else None
        domain = domain_map(spec, parameters)
        self.faces = mirror_faces(spec) if unfold else {}
        if not solid:   # a plane cut of a z-mirrored device equals the run's cut: z faces play no part
            self.faces = {face: value for face, value in self.faces.items() if not face.startswith('z')}
        if self.faces and domain.mapped:
            raise ValueError(f'mirror planes of a {domain.kind} domain are not unfolded: export with unfold off')
        for lo, hi in (('x_lo', 'x_hi'), ('y_lo', 'y_hi'), ('z_lo', 'z_hi')):
            if lo in self.faces and hi in self.faces:
                raise ValueError(f'mirror planes on {lo} and {hi} make an endless mirrored row: export with unfold '
                                 'off')
        if domain.mapped:
            self.window = as_ring(domain.outline(arc_segments(domain.radius_max, self.tolerance)))
        else:
            self.window = box_ring(0.0, 0.0, self.size_x, self.size_y)
        self.clip = bool(clip)
        self.ring_cache = {}
        self._notes = {}

    def note(self, text):
        self._notes.setdefault(text, None)

    def notes(self) -> tuple:
        return tuple(self._notes)


# ---- public entry points ----
def plane_layout(spec, parameters, layers='material', z=None, tolerance=DEFAULT_TOLERANCE, background=False,
                 unfold=True, clip=False, designs=()) -> Layout:
    """Layout of loops: the model's plane (2D) or its cut at height z [m] (3D, required). layers 'material' (each
    material's painted region, a later material winning where they overlap; the background material, selection
    'all' = the window, only with background) or 'object' (each top-level domain object as drawn). tolerance [m]:
    chord error of curved outlines; unfold: mirror planes add the mirror image of the run's half; clip: cut to the
    simulated window; designs ((physics, feature, layout) ...): finished designs of design / shape regions (layout =
    that entry of their result) as further layers '<physics>.<feature>', the solid part of the drawn region of the
    feature; material layers then leave that region out (what the design writes there replaces them) unless the layout
    entry says overlay (a mask over the material: the domains of a poling design). ValueError for a 1D model, a
    missing / stray z, a bad option or a design that does not fit the model."""
    geo = _Geometry(spec, parameters, tolerance, unfold, clip, solid=False)
    if geo.three_d:
        if z is None:
            raise ValueError('a 3D model is cut at a height: give z [m]')
        z = float(z)
        if not 0.0 <= z <= geo.size_z:
            raise ValueError(f'z = {z:g} m lies outside the domain (0 .. {geo.size_z:g} m)')
    elif z is not None:
        raise ValueError('z cuts 3D models only: this model is 2D')
    leaf_rings = _section_leaf(geo, z)
    design_entities = [_design_entities(geo, physics, feature) for physics, feature, _ in designs]
    replaced = [entity for entities, (_, _, design) in zip(design_entities, designs) if not design.get('overlay')
                for entity in entities] if layers == 'material' else []
    regions = [(name, _layer_region(geo, own, higher + replaced, leaf_rings))
               for name, own, higher in _layer_sources(geo, layers, background)]
    regions += [(f'{physics}.{feature}', _design_region(geo, f'{physics}.{feature}', design, entities, leaf_rings))
                for (physics, feature, design), entities in zip(designs, design_entities)]
    result = []
    for name, region in regions:
        if region.empty:
            geo.note(f"layer '{name}' is empty: nothing exported for it")
            continue
        result.append(LayoutLayer(name, loops=tuple(loops(region))))
    return Layout(tuple(result), geo.notes(), solid=False)


def solid_layout(spec, parameters, layers='material', thickness=None, tolerance=DEFAULT_TOLERANCE, background=False,
                 unfold=True, clip=False) -> Layout:
    """Layout of closed triangle shells: a 2D model's plane regions extruded from z = 0 to thickness [m] (required), a
    3D model's objects in z slices (module header); layers, tolerance, background, unfold and clip as plane_layout
    (clip: also the z range of a 3D model). ValueError for a 1D model, a missing / stray thickness, a bad option, or
    an intersection / difference of spheres, tapered or x / y extruded prisms."""
    geo = _Geometry(spec, parameters, tolerance, unfold, clip, solid=True)
    if not geo.three_d:
        if thickness is None or not float(thickness) > 0.0:
            raise ValueError('a 2D model is extruded into a solid: give thickness > 0 [m]')
    elif thickness is not None:
        raise ValueError('thickness extrudes 2D models only: this model is 3D')
    result = []
    for name, own, higher in _layer_sources(geo, layers, background):
        if geo.three_d:
            parts = _solid_layer_triangles(geo, name, own, higher)
        else:
            region = _layer_region(geo, own, higher, _section_leaf(geo, None))
            parts = [extrusion(region, 0.0, float(thickness))]
        triangles = _non_degenerate(np.concatenate(parts) if parts else np.zeros((0, 3, 3)))
        if not len(triangles):
            geo.note(f"layer '{name}' is empty: nothing exported for it")
            continue
        result.append(LayoutLayer(name, triangles=triangles))
    return Layout(tuple(result), geo.notes(), solid=True)


# ---- layers ----
def _layer_sources(geo, mode, background) -> list:
    """[(layer name, own entities, entities painted over it)]: 'all' = the window; objects only top-level resolved
    domain objects."""
    spec, shapes = geo.spec, geo.shapes
    if mode == 'object':
        return [(name, [name], []) for name in domain_entities(spec)[1:] if name in shapes]
    if mode != 'material':
        raise ValueError(f"layers must be one of {', '.join(LAYER_MODES)}, got {mode!r}")
    selections = material_selections(spec)
    for index, entities in enumerate(selections):
        if entities is None:
            geo.note(f"material '{spec.materials[index].name}': its selection does not expand: not exported")
    order = material_paint_order(selections)
    sources = []
    for position, index in enumerate(order):
        name = spec.materials[index].name
        later = [selections[other] for other in order[position + 1:]]
        if any('all' in entities for entities in later):
            geo.note(f"material '{name}' is painted over by a later background material (selection 'all')")
            continue
        entities = selections[index]
        if 'all' in entities and not background:
            geo.note(f"material '{name}' fills the background (selection 'all'): not exported (background off)")
            continue
        own = ['all'] if 'all' in entities else _domain_objects(geo, name, entities)
        higher = [entity for entities in later for entity in _domain_objects(geo, None, entities)]
        sources.append((name, own, higher))
    return sources


def _domain_objects(geo, material, entities) -> list:
    """The resolved domain objects among entities (a material's other names noted when material is given)."""
    known = []
    for entity in entities:
        shape = geo.shapes.get(entity)
        if shape is not None and GEOMETRY_KINDS[shape.kind].entity_kind == 'domain':
            known.append(entity)
        elif material is not None:
            geo.note(f"material '{material}': '{entity}' is no resolved domain object: not exported")
    return known


def _layer_region(geo, own, higher, leaf_rings, window_present=True, unfold=True):
    """Trapezoids of the own entities minus the higher ones (leaf_rings(shape) -> rings of a primitive), clipped and
    (unfold) unfolded on the x / y mirror faces (_finished)."""
    cache = {}

    def rings(entity, subtracted):
        if entity == 'all':
            return [geo.window] if window_present else []
        try:
            return _object_rings(geo, entity, leaf_rings, cache)
        except _Unexported as exc:
            geo.note(f"object '{entity}' {exc}: " + ('not subtracted from the layers below it' if subtracted
                                                    else 'not exported'))
            return []

    positive = [rings(entity, False) for entity in own]
    negative = [rings(entity, True) for entity in higher]
    return _finished(geo, boolean(positive, negative), geo.faces if unfold else {})


def _design_entities(geo, physics, feature) -> list:
    """The domain objects ('all': the window) of a design / shape region feature; ValueError without any."""
    if geo.spec.domain.coordinates != 'cartesian':
        raise ValueError('designs are exported from cartesian models only')
    entities = expand_entities(geo.spec, geo.spec.physics_by_name(physics).feature(feature).selection)
    if 'all' in entities:
        return ['all']
    known = _domain_objects(geo, None, entities)
    if not known:
        raise ValueError(f"design '{physics}.{feature}': its selection names no domain object of this model")
    return known


def _design_region(geo, name, design, entities, leaf_rings):
    """Trapezoids of the solid part of a finished design (its layout entry: a density image, or the outline of a shape
    region) inside the drawn region of its feature, finished like a material layer; ValueError for a mask in another
    plane than xy."""
    if design.get('plane', 'xy') != 'xy':
        raise ValueError(f"design '{name}' is a mask in the {design['plane']} plane (em_eme_3d), and the layout export "
                         "draws the xy plane: take it from the layout entry of the feature's result")
    x_edges, y_edges = (np.asarray(design[key], dtype=np.float64) for key in ('x_edges', 'y_edges'))
    cell = max(float(np.diff(x_edges).max()), float(np.diff(y_edges).max()))
    margin = _DESIGN_MARGIN_CELLS * cell
    cache = {}
    try:
        drawn = boolean([[geo.window] if entity == 'all' else _object_rings(geo, entity, leaf_rings, cache)
                         for entity in entities])
    except _Unexported as exc:
        raise ValueError(f"design '{name}': an object of its region {exc}, so the design cannot be cut to it") from exc
    if drawn.empty:   # a cut that misses the design
        return drawn
    window = boolean([loops(drawn), [geo.window]], mode='all')
    if not window.empty:
        x0, y0, x1, y1 = window.bounds()
        if (x0 < x_edges[0] - margin or y0 < y_edges[0] - margin or x1 > x_edges[-1] + margin
                or y1 > y_edges[-1] + margin):
            raise ValueError(f"design '{name}' covers ({x_edges[0]:g}, {y_edges[0]:g}) to ({x_edges[-1]:g}, "
                             f'{y_edges[-1]:g}) m but its region in this model ({x0:g}, {y0:g}) to ({x1:g}, {y1:g}) '
                             'm: the design belongs to another geometry (export with the model of that run)')
    if 'outline' in design:
        rings = [design['outline']]
    else:
        rings = design_outline(x_edges, y_edges, design['density'], design['threshold'], margin=margin)
    outline_rings = [ring for ring in (as_ring(points) for points in rings) if len(ring) >= 3]
    if not outline_rings:
        return boolean([[]])
    region = boolean([outline_rings, loops(drawn)], mode='all')
    return region if region.empty else _finished(geo, region, geo.faces)


def _object_rings(geo, name, leaf_rings, cache) -> list:
    """Boundary loops of object name: a primitive's leaf_rings, a composite's boolean of its inputs (cached)."""
    if name in cache:
        return cache[name]
    shape = geo.shapes[name]
    values = shape.values
    if not GEOMETRY_KINDS[shape.kind].composite:
        rings = leaf_rings(shape)
    elif shape.kind == 'difference':
        rings = loops(boolean([_object_rings(geo, values['base'], leaf_rings, cache)],
                              [_object_rings(geo, item, leaf_rings, cache) for item in values['subtract']]))
    elif shape.kind in UNION_KINDS + ('intersection',):
        rings = loops(boolean([_object_rings(geo, item, leaf_rings, cache) for item in values['inputs']],
                              mode='all' if shape.kind == 'intersection' else 'any'))
    else:
        raise ValueError(f"fab layout: unsupported composite kind {shape.kind!r} of '{name}'")
    cache[name] = rings
    return rings


def object_region(shapes, name, tolerance, z=None) -> list:
    """Loops of the plane region of object `name` of resolved shapes (3D: its cut at height z [m], None: its
    footprint), curves sampled within tolerance [m]."""
    geo = SimpleNamespace(shapes=shapes, tolerance=float(tolerance), ring_cache={})
    return _object_rings(geo, name, _section_leaf(geo, z), {})


def _section_leaf(geo, z):
    """leaf_rings of the plane (2D, z None) or of the cut at height z (3D): a primitive's section parts' outlines."""
    def leaf_rings(shape):
        if shape.kind == CAD_KIND:
            raise _Unexported('is a cad_solid (its shape lives in the CAD file)')
        parts = [shape] if z is None else _section(shape, z)[1]
        part_rings = [_plain_rings(geo, part) for part in parts]
        if len(part_rings) == 1:
            return part_rings[0]
        return loops(boolean(part_rings)) if part_rings else []
    return leaf_rings


def _plain_rings(geo, shape) -> list:
    """Rings of a plain shape's xy outline, curves sampled within the tolerance (cached per shape name and values)."""
    key = (shape.name, shape.kind, repr(sorted(shape.values.items())))
    rings = geo.ring_cache.get(key)
    if rings is None:
        polylines = outline(shape.name, {shape.name: shape}, _segments(shape, geo.tolerance))
        rings = [ring for ring in (as_ring(polyline) for polyline in polylines) if len(ring) >= 3]
        geo.ring_cache[key] = rings
    return rings


def _segments(shape, tolerance) -> int:
    """Segments of a full turn of the shape's curved outline (arc_segments of its largest radius)."""
    values = shape.values
    if shape.kind in ('circle', 'cylinder_z', 'sphere', 'rounded_rectangle'):
        return arc_segments(values['r'], tolerance)
    if shape.kind == 'ellipse':
        return arc_segments(max(values['a'], values['b']), tolerance)
    if values.get('corner_points'):   # a polygon with rounded corners
        return arc_segments(max(values['corner_radii']), tolerance)
    return _MIN_ARC_SEGMENTS


def _finished(geo, region, faces):
    """region cut to the window (clip), then on each of the mirror faces (x / y) cut to the run's side and joined with
    its mirror image."""
    if geo.clip and not region.empty:
        region = boolean([loops(region), [geo.window]], mode='all')
    for axis, lo, hi in _MIRROR_AXES:
        face = lo if lo in faces else hi if hi in faces else None
        if face is None or region.empty:
            continue
        plane = 0.0 if face == lo else (geo.size_x, geo.size_y)[axis]
        x0, y0, x1, y1 = region.bounds()
        margin = (x1 - x0) + (y1 - y0) + abs(plane) + 1.0
        bounds = [x0 - margin, y0 - margin, x1 + margin, y1 + margin]
        bounds[axis if face == lo else axis + 2] = plane
        half = loops(boolean([loops(region), [box_ring(*bounds)]], mode='all'))
        region = boolean([half, reflected(half, axis, plane)])
    return region


# ---- solids of 3D models ----
def _extruded_leaf(shape) -> bool:
    """True for a primitive whose xy section is its plane shape over one z interval."""
    return shape.kind in _EXTRUDED_KINDS or (shape.kind in PRISM_KINDS and is_plain(shape))


def _sliceable(geo, entity) -> bool:
    return entity == 'all' or all(_extruded_leaf(geo.shapes[leaf]) for leaf in primitive_names(entity, geo.shapes))


def _solid_layer_triangles(geo, name, own, higher) -> list:
    """Triangle arrays of a 3D layer: its sliceable entities in exact slices (minus the sliceable higher ones), the
    others as drawn shells (mirrored copies on mirror faces)."""
    sliced_own = [entity for entity in own if _sliceable(geo, entity)]
    drawn = [entity for entity in own if entity not in sliced_own]
    sliced_higher = []
    for entity in higher:
        if _sliceable(geo, entity):
            sliced_higher.append(entity)
        elif sliced_own:
            geo.note(f"layer '{name}': object '{entity}' painted over it is no z-extruded shape: not subtracted")
    parts = _sliced_triangles(geo, sliced_own, sliced_higher, unfold=True) if sliced_own else []
    if drawn:
        geo.note(f"layer '{name}': {', '.join(repr(entity) for entity in drawn)} exported as drawn closed shells (no "
                 'paint order or clipping; on mirror planes a mirrored copy is added, none for a shell symmetric '
                 'about the plane)')
        shells = [(entity, triangles) for entity in drawn for triangles in _object_triangles(geo, entity)
                  if len(triangles)]
        parts += [triangles for _, triangles in _mirrored(geo, shells)]
    return parts


def _sliced_triangles(geo, own, higher, unfold) -> list:
    """Extruded slices of own minus higher (all sliceable): slice boundaries at every leaf end (open ends: the domain
    faces), each slice's region at its mid-height, identical touching slices joined; unfold: x / y mirror faces in
    the region, a z mirror face mirrors the slices."""
    leaves = {leaf for entity in own + higher if entity != 'all' for leaf in primitive_names(entity, geo.shapes)}
    intervals = {}
    for leaf in leaves:
        lo, hi = z_extent(leaf, geo.shapes)
        intervals[leaf] = (0.0 if lo == -math.inf else lo, geo.size_z if hi == math.inf else hi)
    heights = sorted({0.0, geo.size_z}.union(*intervals.values()))
    slices = []
    for z_lo, z_hi in zip(heights[:-1], heights[1:]):
        middle = 0.5 * (z_lo + z_hi)
        if geo.clip and not 0.0 <= middle <= geo.size_z:
            continue

        def leaf_rings(shape, middle=middle):
            lo, hi = intervals[shape.name]
            return _plain_rings(geo, shape) if lo <= middle < hi else []

        region = _layer_region(geo, own, higher, leaf_rings, window_present=0.0 <= middle < geo.size_z,
                               unfold=unfold)
        slices.append((z_lo, z_hi, region))
    if unfold:
        slices = _z_unfolded(geo, slices)
    merged = []   # [z_lo, z_hi, region, signature]
    for z_lo, z_hi, region in slices:
        signature = _signature(region)
        if merged and merged[-1][1] == z_lo and merged[-1][3] == signature:
            merged[-1][1] = z_hi
        else:
            merged.append([z_lo, z_hi, region, signature])
    return [extrusion(region, z_lo, z_hi) for z_lo, z_hi, region, _ in merged if not region.empty]


def _signature(region):
    """Comparable key of a region's geometry: its sorted loop vertices (None when empty)."""
    if region.empty:
        return None
    rings = loops(region)
    vertices = np.concatenate(rings)
    vertices = vertices[np.lexsort((vertices[:, 1], vertices[:, 0]))]
    return len(rings), vertices.tobytes()


def _z_unfolded(geo, slices) -> list:
    """slices (z_lo, z_hi, region) on a z mirror face: those on the run's side plus their mirror images, by z."""
    face = 'z_lo' if 'z_lo' in geo.faces else 'z_hi' if 'z_hi' in geo.faces else None
    if face is None:
        return slices
    plane = 0.0 if face == 'z_lo' else geo.size_z
    kept = [item for item in slices if (item[0] >= plane if face == 'z_lo' else item[1] <= plane)]
    mirrored = [(2.0 * plane - z_hi, 2.0 * plane - z_lo, region) for z_lo, z_hi, region in kept]
    return sorted(kept + mirrored, key=lambda item: item[0])


def _object_triangles(geo, name) -> list:
    """Closed shells of object name as drawn (no unfolding): sliceable parts in slices, spheres, tapered and x / y
    extruded prisms from their faces, unions their inputs'; ValueError for another composite of non-sliceable parts."""
    shape = geo.shapes[name]
    if _sliceable(geo, name):
        return _sliced_triangles(geo, [name], [], unfold=False)
    if shape.kind in UNION_KINDS:
        return [triangles for item in shape.values['inputs'] for triangles in _object_triangles(geo, item)]
    if GEOMETRY_KINDS[shape.kind].composite:
        raise ValueError(f"object '{name}': a {shape.kind} involving a sphere, a tapered or an x / y extruded prism "
                         'is a 3D boolean, which solid exports do not compute; build it from z-extruded shapes, '
                         'boxes and z cylinders, or export a cut at a height')
    if shape.kind == CAD_KIND:
        geo.note(f"object '{name}' is a cad_solid (its shape lives in the CAD file): not exported")
        return []
    if shape.kind == 'sphere':
        # half the tolerance per direction: a facet's centre is off the sphere by both sagittas
        return [_sphere_triangles(shape.values, arc_segments(shape.values['r'], 0.5 * geo.tolerance))]
    return [_prism_triangles(geo, shape)]


def _prism_triangles(geo, shape) -> np.ndarray:
    """Closed shell of a tapered or x / y extruded prism: ear-clipped caps, side quads split in two, outward."""
    axis = shape.values.get('axis') or 'z'
    first, second = (_AXIS_INDEX[plane_axis] for plane_axis in plane_axes(axis))
    faces, _ = _prism_faces(shape, (geo.size_x, geo.size_y, geo.size_z), _segments(shape, geo.tolerance),
                            clamped=False)
    if not faces:
        return np.zeros((0, 3, 3))
    bottom, top, sides = faces[0], faces[1], np.array(faces[2:])
    right_handed = axis != 'y'   # (x, z, y) is a left-handed frame
    top_caps = top[ear_clipped(top[:, [first, second]])]                    # counter-clockwise in the shape's plane
    bottom_caps = bottom[ear_clipped(bottom[:, [first, second]])][:, ::-1]
    if not right_handed:
        top_caps, bottom_caps = top_caps[:, ::-1], bottom_caps[:, ::-1]
    walls = np.concatenate([sides[:, [0, 1, 2]], sides[:, [0, 2, 3]]])
    if (ring_area(bottom[:, [first, second]]) > 0.0) != right_handed:
        walls = walls[:, ::-1]
    return np.concatenate([bottom_caps, top_caps, walls])


def _sphere_triangles(values, n_segments) -> np.ndarray:
    """Outward triangles of a closed lat-long sphere (n_segments around, half as many rows: equal polar and azimuth
    steps; the poles and the seam are shared vertices, so the shell is closed exactly)."""
    n_around = max(8, int(n_segments))
    n_rows = max(4, n_around // 2)
    polar = np.linspace(0.0, math.pi, n_rows + 1)[1:-1, None]
    azimuth = (2.0 * math.pi / n_around) * np.arange(n_around)[None, :]
    centre = np.array([values['cx'], values['cy'], values['cz']])
    radius = values['r']
    rings = np.stack([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth),
                      np.cos(polar) * np.ones_like(azimuth)], axis=-1).reshape(-1, 3)
    points = centre + radius * np.vstack([[0.0, 0.0, 1.0], rings, [0.0, 0.0, -1.0]])
    ring = 1 + n_around * np.arange(n_rows - 1)[:, None] + np.arange(n_around)[None, :]   # (rows - 1, around)
    following = np.roll(ring, -1, axis=1)
    south = len(points) - 1
    corners = np.concatenate([
        np.column_stack([np.zeros(n_around, dtype=np.int64), ring[0], following[0]]),
        np.stack([ring[:-1], ring[1:], following[1:]], axis=-1).reshape(-1, 3),
        np.stack([ring[:-1], following[1:], following[:-1]], axis=-1).reshape(-1, 3),
        np.column_stack([np.full(n_around, south), following[-1], ring[-1]])])
    triangles = points[corners]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    inward = np.einsum('ij,ij->i', normals, triangles.mean(axis=1) - centre) < 0.0
    triangles[inward] = triangles[inward][:, ::-1]
    return triangles


def _mirrored(geo, shells) -> list:
    """shells [(entity, triangles)] plus, per mirror face, the mirror image (winding reversed) of each shell on the
    run's side of the face; a shell symmetric about the face is its own image; ValueError for one crossing it
    otherwise (the run sees only its half: a drawn shell cannot be cut)."""
    planes = {'x_lo': (0, 0.0), 'x_hi': (0, geo.size_x), 'y_lo': (1, 0.0), 'y_hi': (1, geo.size_y),
              'z_lo': (2, 0.0), 'z_hi': (2, geo.size_z)}
    slack = geo.tolerance
    for face in geo.faces:
        axis, plane = planes[face]
        sign = 1.0 if face.endswith('_lo') else -1.0   # run side: sign * (coordinate - plane) >= 0
        images = []
        for entity, triangles in shells:
            distance = sign * (triangles[..., axis] - plane)
            if distance.min() >= -slack:
                image = triangles[:, ::-1].copy()
                image[..., axis] = 2.0 * plane - image[..., axis]
                images.append((entity, image))
            elif distance.max() <= slack:
                geo.note(f"object '{entity}' lies beyond the mirror plane {face}, outside the simulated region: not "
                         'mirrored')
            elif not _symmetric(triangles, axis, plane, geo.tolerance):
                raise ValueError(f"object '{entity}' crosses the mirror plane {face} and is no z-extruded shape, so "
                                 'its mirrored device cannot be cut from it: export with unfold off, or move it to '
                                 'one side of the plane or centre it on the plane')
        shells = shells + images
    return shells


def _symmetric(triangles, axis, plane, tolerance) -> bool:
    """True when the shell's vertex set maps onto itself (on a tolerance grid) when mirrored across the plane."""
    points = triangles.reshape(-1, 3)
    image = points.copy()
    image[:, axis] = 2.0 * plane - image[:, axis]

    def grid(values):
        return np.unique(np.round(values / tolerance).astype(np.int64), axis=0)

    return np.array_equal(grid(points), grid(image))


def _non_degenerate(triangles) -> np.ndarray:
    """triangles without the zero-area ones (sphere poles, repeated corner points)."""
    if not len(triangles):
        return triangles
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return triangles[np.any(normals != 0.0, axis=1)]
