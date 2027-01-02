"""Model geometry of an imported fab Layout (io.fab_import; CPU, host numpy): every plane layer's region as polygon
objects (an outer loop with holes: a difference of polygons) painted by one material per layer, z-extruded over the
layer's stack interval in a 3D model, there also with tilted walls (tapered prisms, holes tapering the other way);
every solid layer (STL triangles) cut into z slices of polygon prisms, exactly when its faces are horizontal or
vertical (a stack of z-extruded shapes, as solid exports write), else in the given number of steps. A new model is
sized around the layout (margin on every side); into a given model the shapes are added at their own coordinates plus
offset, after its materials (so they paint over them). Models from a reusable process stack: model.process_stack."""
import math
import re

import numpy as np

from .expressions import error_message, is_identifier
from .geometry import domain_size, domain_size_z
from .polygon_booleans import boolean, loops, ring_area
from .polygon_offset import check_taper, offset_region, tidied_rings
from .reference_parameters import model_parameters
from .spec import DomainSpec, GeometrySpec, MaterialSpec, ModelSpec, RESERVED_ENTITY_NAMES

SLICES_HINT = 'give slices'   # the advice of messages that need the slices= option (a GUI puts its own words there)
OFFSET_HINT = 'give offset'   # ... the offset= option
OUTSIDE_NOTE = (f'the imported shapes reach outside the simulated region (x / y from 0 to its size): {OFFSET_HINT} to '
                'move them')   # the GUI leaves it out of Messages: its canvas notes geometry outside the region
DEFAULT_MARGIN = 0.1   # new models: margin on every side, a fraction of the layout's largest extent
_VERTICAL = 1e-9       # |normal z| / |normal| of a wall face (float32 STL coordinates keep walls exact)


def layer_material_name(layer) -> str:
    """The default material name of a layer: its name as an identifier ('1/0' -> 'L1_0')."""
    name = re.sub(r'\W+', '_', str(layer), flags=re.ASCII).strip('_')
    if not name or not name[0].isalpha():
        name = 'L' + name
    return name if is_identifier(name) and name not in RESERVED_ENTITY_NAMES else f'{name}_layer'


def layout_model(layout, base=None, materials=None, stack=None, offset=None, margin=None, slices=None,
                 title='Imported layout', sidewalls=None) -> tuple:
    """(ModelSpec, records [{layer, material, objects}], notes) of the layout's layers as geometry objects and
    materials. base: the ModelSpec to add to (a copy is changed; None: a new model sized around the layout);
    materials {layer: material name, or None to leave the layer out} (default layer_material_name); stack {layer: (z0,
    z1) [m]} gives plane layers their z interval in a 3D model (every plane layer needs one there; with no base a
    stack or a solid layer makes the new model 3D); offset (dx, dy[, dz]) [m] moves the layout (default: a new model
    puts its lower corner at the margin, a given model keeps the coordinates); margin [m] (new models; default
    DEFAULT_MARGIN of the largest extent); slices = z steps of solid layers that are no stack of z-extruded shapes;
    sidewalls {layer: angle [deg]} tilts the walls of plane layers in a 3D model (geometry's sidewall_angle: 0 =
    vertical, positive = narrower toward the top, the shapes as drawn at the bottom).
    ValueError for a layout the model cannot take."""
    materials = dict(materials or {})
    stack = {name: (float(z0), float(z1)) for name, (z0, z1) in (stack or {}).items()}
    sidewalls = {name: float(angle) for name, angle in (sidewalls or {}).items() if angle}
    unknown = sorted((set(materials) | set(stack) | set(sidewalls)) - {layer.name for layer in layout.layers})
    if unknown:
        raise ValueError(f"no imported layer {', '.join(map(repr, unknown))}; layers: "
                         f"{', '.join(repr(layer.name) for layer in layout.layers)}")
    notes = list(layout.notes)
    layers = []
    for layer in layout.layers:
        name = materials.get(layer.name, layer_material_name(layer.name))
        if name is None or name == '':   # the caller's choice: no note
            continue
        if not is_identifier(name) or name in RESERVED_ENTITY_NAMES:
            raise ValueError(f"material name {name!r} of layer '{layer.name}' is not a valid name (letters, digits "
                             'and _, not starting with a digit)')
        layers.append((layer, name))
    if not layers:
        raise ValueError('every layer is left out: nothing to import')
    three_d = (base.domain.size_z is not None) if base is not None else (
        bool(stack) or any(layer.triangles is not None for layer, _ in layers))
    for layer, _ in layers:
        if layer.triangles is not None and not three_d:
            raise ValueError(f"layer '{layer.name}' is a solid (STL): import it into a 3D model")
        if layer.triangles is None and three_d and layer.name not in stack:
            raise ValueError(f"plane layer '{layer.name}' needs its z interval in a 3D model: give stack "
                             f"{{'{layer.name}': (z0, z1)}} (command line: --stack {layer.name}=Z0:Z1)")
        if layer.triangles is not None and layer.name in stack:
            raise ValueError(f"layer '{layer.name}' is a solid: it has its own z extent (no stack entry)")
        if layer.name in stack and not stack[layer.name][1] > stack[layer.name][0]:
            raise ValueError(f"stack of layer '{layer.name}' must have z1 > z0, got {stack[layer.name]}")
    if not three_d and stack:
        raise ValueError('stack gives z intervals in a 3D model: this model is 2D')
    if not three_d and sidewalls:
        raise ValueError('sidewalls tilt the walls of a 3D model: this model is 2D')

    # shapes in layout coordinates: [(layer, material, [(loops, z0, z1)])]
    shaped = []
    for layer, name in layers:
        if layer.triangles is None:
            z0, z1 = stack.get(layer.name, (None, None))
            rings = list(layer.loops)
            if layer.name in sidewalls:
                rings = _tilted_rings(layer.name, rings, sidewalls[layer.name], z1 - z0)
            shaped.append((layer, name, [(rings, z0, z1)]))
        elif layer.name in sidewalls:
            raise ValueError(f"layer '{layer.name}' is a solid: it has its own walls (no sidewall angle)")
        else:
            shaped.append((layer, name, _mesh_slices(layer.name, layer.triangles, slices)))
    points = np.concatenate([ring for _, _, parts in shaped for part in parts for ring in part[0]])
    lower, upper = points.min(axis=0), points.max(axis=0)
    z_values = [z for _, _, parts in shaped for _, z0, z1 in parts for z in (z0, z1) if z is not None]
    if offset is None:
        if base is None:
            pad = _margin(margin, upper - lower, z_values)
            shift = np.append(pad - lower, pad - min(z_values) if three_d else 0.0)
        else:
            shift = np.zeros(3)
    else:
        shift = np.zeros(3)
        shift[:len(offset)] = [float(value) for value in offset]
        if len(offset) not in (2, 3) or (len(offset) == 3 and not three_d):
            raise ValueError(f'offset must be (dx, dy) in 2D or (dx, dy, dz) in 3D, got {tuple(offset)!r}')
    spec = base.copy() if base is not None else ModelSpec(title=title)
    if base is None:
        pad = _margin(margin, upper - lower, z_values)
        size = upper - lower + 2.0 * pad if offset is None else upper + shift[:2] + pad
        spec.domain = DomainSpec(size_x=float(size[0]), size_y=float(size[1]),
                                 size_z=(float(max(z_values) + shift[2] + pad) if three_d else None))
        if np.any(lower + shift[:2] < 0.0) or (three_d and min(z_values) + shift[2] < 0.0):
            notes.append('the offset moves shapes below 0, outside the simulated region (it starts at 0): those '
                         'parts are not simulated')
    else:
        notes += _outside_domain(spec, lower + shift[:2], upper + shift[:2],
                                 (min(z_values) + shift[2], max(z_values) + shift[2]) if three_d else None)
    taken = {item.name for item in spec.geometry} | {item.name for item in spec.selections} | set(RESERVED_ENTITY_NAMES)
    records = []
    for layer, name, parts in shaped:
        tops = []
        for rings, z0, z1 in parts:
            moved = [ring + shift[:2] for ring in rings]
            z_params = {} if z0 is None else {'z0': float(z0 + shift[2]), 'z1': float(z1 + shift[2])}
            tops += _region_objects(spec, name, moved, z_params, taken, sidewalls.get(layer.name, 0.0))
        material = next((item for item in spec.materials if item.name == name), None)
        if material is None:
            spec.materials.append(MaterialSpec(name, selection=tops))
        else:
            material.selection = list(material.selection) + tops
            notes.append(f"layer '{layer.name}' added to the existing material '{name}' ({len(tops)} objects)")
        records.append({'layer': layer.name, 'material': name, 'objects': len(tops)})
    return spec, records, notes


def check_sidewall_angle(layer, angle) -> None:
    """ValueError naming the layer unless angle [deg] lies strictly between -90 and 90."""
    if not (math.isfinite(angle) and abs(angle) < 90.0):
        raise ValueError(f"layer '{layer}': the sidewall angle must lie strictly between -90 and 90 deg (0 = "
                         f'vertical walls), got {angle:g}')


def _tilted_rings(layer, rings, angle, height) -> list:
    """The layer's rings fit for tapered prisms of this height [m]; ValueError when their walls would close details."""
    check_sidewall_angle(layer, angle)
    rings = tidied_rings(rings)
    retreat = height * math.tan(math.radians(angle))
    try:
        check_taper(rings, retreat, offset_region(rings, -retreat))
    except ValueError as exc:
        raise ValueError(f"layer '{layer}': walls tilted by {angle:g} deg over {height:g} m do not fit its shapes: "
                         f'{error_message(exc)}. Lower the angle, or import with a process stack file that gives the '
                         "layer 'steps'") from exc
    return rings


def _margin(margin, extent, z_values) -> float:
    if margin is not None:
        if not margin >= 0.0:
            raise ValueError(f'margin must be >= 0 m, got {margin!r}')
        return float(margin)
    spans = list(extent) + ([max(z_values) - min(z_values)] if z_values else [])
    return DEFAULT_MARGIN * max(spans)


def _outside_domain(spec, lower, upper, z_span) -> list:
    """A note when the moved layout leaves the given model's domain (Cartesian sizes only)."""
    try:
        values = model_parameters(spec)
        size_x, size_y = domain_size(spec, values)
        size_z = domain_size_z(spec, values) if z_span is not None else None
    except ValueError:
        return []
    outside = lower[0] < 0.0 or lower[1] < 0.0 or upper[0] > size_x or upper[1] > size_y or (
        z_span is not None and (z_span[0] < 0.0 or z_span[1] > size_z))
    return [OUTSIDE_NOTE] if outside and spec.domain.coordinates == 'cartesian' else []


def _region_objects(spec, material, rings, z_params, taken, sidewall_angle=0.0) -> list:
    """Add polygon objects (and a difference per outer loop with holes) of a region's loops to spec.geometry; the
    names of the top-level objects. sidewall_angle [deg] tilts the walls (needs z_params): the polygon of a hole takes
    the opposite angle, so the hole widens where the outer loop narrows."""
    tops = []

    def polygon(ring, label, angle):
        name = _unique(label, taken)
        points = [[float(x), float(y)] for x, y in ring.tolist()]
        tilt = {'sidewall_angle': float(angle)} if angle else {}
        spec.geometry.append(GeometrySpec(name, 'polygon', {'points': points, **z_params, **tilt}))
        return name

    for index, holes in nested_loops(rings):
        label = f'{material}_{len(tops) + 1}'
        if not holes:
            tops.append(polygon(rings[index], label, sidewall_angle))
            continue
        outer = polygon(rings[index], f'{label}_outer', sidewall_angle)
        cut = [polygon(rings[hole][::-1], f'{label}_hole{count + 1}', -sidewall_angle)
               for count, hole in enumerate(holes)]
        name = _unique(label, taken)
        spec.geometry.append(GeometrySpec(name, 'difference', {'base': outer, 'subtract': cut}))
        tops.append(name)
    return tops


def nested_loops(rings) -> list:
    """[(index of an outer loop, [indices of its holes])] of a region's loops, smallest outer loop first."""
    areas = np.array([ring_area(ring) for ring in rings])
    boxes = np.array([np.r_[ring.min(axis=0), ring.max(axis=0)] for ring in rings]).reshape(-1, 4)
    outers = np.flatnonzero(areas > 0.0)
    outers = outers[np.argsort(areas[outers], kind='stable')]   # smallest first
    holes = {int(index): [] for index in outers}
    for index in np.flatnonzero(areas < 0.0):
        holes[_container(rings, outers, areas, boxes, int(index))].append(int(index))
    return list(holes.items())


def _container(rings, outers, areas, boxes, hole) -> int:
    """The smallest outer loop (outers: smallest first) around the hole: larger than it, its box around the hole's,
    holding a point inside the hole (an island inside the hole holds such a point too, but is smaller)."""
    box = boxes[hole]
    candidates = outers[(areas[outers] > -areas[hole]) & np.all(boxes[outers, :2] <= box[:2], axis=1)
                        & np.all(boxes[outers, 2:] >= box[2:], axis=1)]
    if len(candidates):
        point = _inner_point(rings[hole])
        for index in candidates:
            if _contains(rings[index], point):
                return int(index)
    raise RuntimeError('layout import: a hole lies inside no outer loop')


def _inner_point(ring) -> np.ndarray:
    """A point strictly inside a ring: the middle of its first two crossings with a line between two vertex heights."""
    heights = np.unique(ring[:, 1])
    middle = max(len(heights) // 2 - 1, 0)
    y = 0.5 * (heights[middle] + heights[middle + 1])
    following = np.roll(ring, -1, axis=0)
    crosses = (ring[:, 1] < y) != (following[:, 1] < y)
    a, b = ring[crosses], following[crosses]
    xs = np.sort(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
    return np.array([0.5 * (xs[0] + xs[1]), y])


def _contains(ring, point) -> bool:
    following = np.roll(ring, -1, axis=0)
    crosses = (ring[:, 1] > point[1]) != (following[:, 1] > point[1])
    a, b = ring[crosses], following[crosses]
    xs = a[:, 0] + (point[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(xs > point[0]) % 2)


def _unique(label, taken) -> str:
    name, count = label, 1
    while name in taken:
        count += 1
        name = f'{label}_{count}'
    taken.add(name)
    return name


# ---- solids ----
def _mesh_slices(name, triangles, slices) -> list:
    """[(loops, z0, z1)] of a closed triangle mesh: between consecutive vertex heights when every face is horizontal
    or vertical (exact: every distinct vertex height bounds a slice, so no thin layer is lost), else `slices` equal z
    steps (each the section at its mid-height); identical neighbouring slices joined."""
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 0.0
    faces, normals, lengths = faces[keep], normals[keep], lengths[keep]
    span = np.ptp(vertices[faces][:, :, 2], axis=1)
    prismatic = bool(np.all((span == 0.0) | (np.abs(normals[:, 2]) <= _VERTICAL * lengths)))
    z = vertices[:, 2]
    if prismatic:
        heights = np.unique(z)
    elif slices is None:
        raise ValueError(f"layer '{name}': the solid has slanted or curved faces, so it is no stack of z-extruded "
                         f'shapes: {SLICES_HINT} to approximate it by a staircase of z steps')
    else:
        if int(slices) < 1:
            raise ValueError(f'slices must be >= 1, got {slices!r}')
        heights = np.linspace(z.min(), z.max(), int(slices) + 1)
    parts, previous = [], None
    for z0, z1 in zip(heights[:-1], heights[1:]):
        region = _section(name, vertices, faces, normals, 0.5 * (z0 + z1))
        if not region:
            previous = None
            continue
        signature = tuple((len(ring), ring.tobytes()) for ring in region)
        if previous == signature:
            parts[-1] = (parts[-1][0], parts[-1][1], float(z1))
        else:
            parts.append((region, float(z0), float(z1)))
        previous = signature
    if not parts:
        raise ValueError(f"layer '{name}': the solid has no volume")
    return parts


def _section(name, vertices, faces, normals, height) -> list:
    """Loops of the section of a closed mesh at height (nonzero winding: overlapping shells unite)."""
    above = vertices[:, 2] > height
    flags = above[faces]
    crossing = (flags.sum(axis=1) == 1) | (flags.sum(axis=1) == 2)
    faces, normals, flags = faces[crossing], normals[crossing], flags[crossing]
    if not len(faces):
        return []
    ends = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        ends.append(flags[:, first] != flags[:, second])
    edge_pairs = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)   # (t, 3, 2)
    mask = np.stack(ends, axis=1)                                                             # two per face
    pairs = np.sort(edge_pairs[mask].reshape(-1, 2, 2), axis=2)   # (t, 2 edges, 2 vertices) lower index first
    a, b = vertices[pairs[..., 0]], vertices[pairs[..., 1]]
    t = ((height - a[..., 2]) / (b[..., 2] - a[..., 2]))[..., None]
    points = a[..., :2] + t * (b[..., :2] - a[..., :2])        # same edge -> same point
    start, end = points[:, 0], points[:, 1]
    # outward normal n: the solid lies left of (-n_y, n_x), so outer loops run counter-clockwise
    backwards = np.einsum('ij,ij->i', end - start, np.column_stack([-normals[:, 1], normals[:, 0]])) < 0.0
    start, end = np.where(backwards[:, None], end, start), np.where(backwards[:, None], start, end)
    moving = np.any(start != end, axis=1)
    rings = _chained(name, start[moving], end[moving])
    return loops(boolean([rings], nonzero=[0])) if rings else []


def _chained(name, starts, ends) -> list:
    """Closed rings of directed segments joined end to start (exact points)."""
    following = {}
    for index, key in enumerate(map(tuple, starts.tolist())):
        following.setdefault(key, []).append(index)
    used = np.zeros(len(starts), dtype=bool)
    end_keys = list(map(tuple, ends.tolist()))
    rings = []
    for first in range(len(starts)):
        if used[first]:
            continue
        ring, index = [], first
        while not used[index]:
            used[index] = True
            ring.append(starts[index])
            candidates = [item for item in following.get(end_keys[index], ()) if not used[item]]
            if not candidates:
                if end_keys[index] != tuple(starts[first].tolist()):
                    raise ValueError(f"layer '{name}': the STL mesh is not closed (its section has an open line)")
                break
            index = candidates[0]
        if len(ring) >= 3:
            rings.append(np.array(ring))
    return rings
