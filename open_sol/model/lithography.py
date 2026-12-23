"""What a mask prints (host numpy): drawn plane regions as a lithography step leaves them, as polygons again, so every
mesher, material and physics takes the result like a drawn shape. The `printed` geometry kind and the `blur` of a
process stack layer use it.

Model (one blur length, constant threshold): the image I is the mask (1 inside, 0 outside) convolved with a normalised
2D Gaussian of standard deviation `blur`; the shape prints where I >= threshold (core.blurred_mask, exact for polygons),
then every edge moves outward by `bias` (etch offset, negative inward, mitred: polygon_offset). What follows from it:
- a straight edge far from others stays in place at threshold 0.5; else it moves outward by -blur ndtri(threshold);
- a right-angled corner retreats to 0.545 blur in x and y on its diagonal (0.77 blur in all; ndtr(0.545) = sqrt(1/2)),
  a reentrant one fills as much;
- the peak image of a line of width w is c = erf(w / (2 sqrt(2) blur)): it vanishes for c < threshold, and its end pulls
  back by blur ndtri(threshold / c) (0 for wide lines at 0.5); a gap closes in the same way.
polygon_offset.offset_region alone (the `bias` of stacks) moves every edge alike and keeps corners sharp; the
rounded_rectangle kind draws quarter circles. No optics: no coherence, no side lobes, no mask correction."""
from functools import lru_cache

import numpy as np

from ..core.blurred_mask import image_outline
from .geometry import CAD_KIND, GEOMETRY_KINDS, ResolvedShape, composite_inputs, is_plain
from .polygon_booleans import boolean, loops
from .polygon_offset import offset_region, tidied_rings

_CURVE_TOLERANCE = 1e-3   # blur lengths: chord error of curved mask shapes


def printed_region(rings, blur, threshold=0.5, bias=0.0, tolerance=None) -> list:
    """Loops of what the region of rings (loops() output) prints; [] when nothing does. blur [m] >= 0 (0: no blur, the
    threshold plays no part), threshold 0 .. 1, bias [m]; tolerance [m]: chord error of the outline (None: blur /
    50)."""
    if not rings:
        return []
    if blur < 0.0:
        raise ValueError(f'the blur length must not be negative, got {blur:g} m')
    if blur == 0.0:
        return offset_region(rings, bias)
    data = tuple(np.ascontiguousarray(ring, dtype=np.float64).tobytes() for ring in rings)
    return list(_printed(data, float(blur), float(threshold), float(bias),
                         None if tolerance is None else float(tolerance)))


@lru_cache(maxsize=32)
def _printed(data, blur, threshold, bias, tolerance) -> tuple:
    outline = image_outline([np.frombuffer(ring).reshape(-1, 2) for ring in data], blur, threshold, tolerance)
    if not outline:
        return ()
    outline = _aligned(outline, blur)
    region = _aligned(offset_region(outline, bias) if bias else
                      tidied_rings(loops(boolean([outline], nonzero=[0]))), blur)
    for ring in region:
        ring.flags.writeable = False   # shared by every caller
    return tuple(region)


def _aligned(rings, blur) -> list:
    """Copies of the rings where coordinates that agree to round-off (1e-9 blur) have one value: the polygon booleans
    of a later offset refuse edges that miss an axis by round-off, as the chord across a symmetric tip does."""
    if not rings:
        return []
    points = np.concatenate(rings)
    limit = max(1e-9 * blur, 1e-14 * float(np.abs(points).max()))
    for column in points.T:
        values, index = np.unique(column, return_inverse=True)
        first = np.append(True, np.diff(values) > limit)
        column[:] = values[first][np.cumsum(first) - 1][index]
    return tidied_rings(np.split(points, np.cumsum([len(ring) for ring in rings])[:-1]))


def printed_shapes(name, values, shapes) -> dict:
    """{name: ResolvedShape} of the polygons a `printed` object of resolved values makes from its resolved inputs
    (shapes), '<name>[1]' ... (names no object can have: geometry.is_array_copy); a loop with holes is a difference
    '<name>[k]' of '<name>[k]outer' and '<name>[k]hole1' .... Sets values to those of the union of them, with 'blur' and
    the box of the mask shapes as 'mask_box'. ValueError when nothing prints or an input has no single plane shape."""
    from .fab_layout import object_region
    from .layout_import import nested_loops

    lower, upper = _heights(values['inputs'], shapes)
    blur = values['blur']
    parts = [object_region(shapes, item, _CURVE_TOLERANCE * blur) for item in values['inputs']]
    rings = loops(boolean(parts))
    region = printed_region(rings, blur, values['threshold'], values['bias'], values['tolerance'])
    if not region:
        raise ValueError(f"nothing prints: the shapes are too small for a blur of {blur:g} m, threshold "
                         f"{values['threshold']:g} and etch offset {values['bias']:g} m")
    corners = np.concatenate(rings)
    ends = {'z0': lower, 'z1': upper, 'axis': 'z', 'sidewall_angle': 0.0}
    added, tops = {}, []

    def polygon(label, ring):
        added[label] = ResolvedShape(label, 'polygon', {'points': [tuple(point) for point in ring.tolist()], **ends})
        return label

    for outer, holes in nested_loops(region):
        label = f'{name}[{len(tops) + 1}]'
        if holes:
            base = polygon(f'{label}outer', region[outer])
            cut = [polygon(f'{label}hole{count + 1}', region[hole][::-1]) for count, hole in enumerate(holes)]
            added[label] = ResolvedShape(label, 'difference', {'base': base, 'subtract': cut})
        else:
            polygon(label, region[outer])
        tops.append(label)
    values.clear()
    values.update(inputs=tops, blur=blur, mask_box=(*corners.min(axis=0).tolist(), *corners.max(axis=0).tolist()))
    return added


def _heights(names, shapes) -> tuple:
    """(z0, z1) of the prisms under the resolved objects `names` (None: open end); ValueError unless they are upright
    and end at the same heights, where the plane shape is one."""
    extents = [_extent(item, shapes) for item in names]
    if any(extent != extents[0] for extent in extents):
        raise ValueError(_LAYERS)
    return tuple(None if np.isinf(end) else end for end in extents[0])


_LAYERS = ('one lithography step makes one layer: the shapes need the same lower and upper end (z0, z1); print each '
           'layer with an object of its own')


def _extent(name, shapes) -> tuple:
    shape = shapes[name]
    values = shape.values
    kind = GEOMETRY_KINDS[shape.kind]
    if not kind.composite:
        if shape.kind in ('sphere', CAD_KIND) or not is_plain(shape):
            raise ValueError(f"{name!r} is no upright shape with vertical walls: a mask is a plane drawing (for tilted "
                             'walls use a process stack with blur and sidewall_angle)')
        lower, upper = values.get('z0'), values.get('z1')
        return -np.inf if lower is None else lower, np.inf if upper is None else upper
    extents = [_extent(item, shapes) for item in composite_inputs(kind, values)]
    if shape.kind == 'intersection':
        return max(lower for lower, _ in extents), min(upper for _, upper in extents)
    first = extents[0]
    fits = (all(lower <= first[0] and upper >= first[1] for lower, upper in extents) if shape.kind == 'difference'
            else all(extent == first for extent in extents))
    if not fits:
        raise ValueError(_LAYERS)
    return first
