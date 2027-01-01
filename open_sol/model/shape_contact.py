"""Do drawn objects touch or overlap? Tests the shapes themselves, every copy of an array on its own: `contact` for two
lists of objects, `contact_of` with the window of a validation context, `array_overlap` / `varied_overlap` for the
copies of one array. Host numpy, no mesh."""
# Bounding boxes only pick the pairs worth a look. Boxes, upright rectangles and lines along an axis are compared as
# such; other shapes by the exact booleans of their outlines (fab_layout.object_region, polygon_booleans,
# polygon_spacing). 3D: in slabs between the z ends of the objects. There a section is constant (prisms) or grows or
# shrinks all the way (spheres, tapers: the two ends bound it, in composites too, _bound), so slabs are halved until the
# bounds are apart or two sections at one height meet. What has no bound (tilted profiles along x / y) is cut at _CUTS
# heights and called 'unknown' where the cuts find nothing; a cad_solid, tilted sheet or line is known by its box only.
# Contact.note says so and belongs in the message.
import math
from dataclasses import dataclass

import numpy as np

from .fab_layout import object_region
from .geometry import (CAD_KIND, GEOMETRY_KINDS, PRISM_KINDS, SHEET_KIND, UNION_KINDS, bounding_box, composite_inputs,
                       primitive_names, z_extent)
from .polygon_booleans import boolean, box_ring, loops, ring_area
from .polygon_spacing import region_spots

_SLACK = 1e-9            # x the largest coordinate: round-off of positions
_CHORDS = 1e-5           # x the largest side of the objects looked at: curves are polygons this close to them
_PAIRS = 4_000_000       # box pairs compared at once (memory)
_HALVINGS = 6            # of a slab with spheres or tapers
_CUTS = 16               # heights per slab of shapes without a bound
_COPY_PAIRS = 400        # pairs of copies of a varied array tested by their shapes
_BOXY = ('rectangle', 'box')


@dataclass(frozen=True)
class Contact:
    """How two groups of objects meet: kind 'overlap' (a common interior), 'touch' (common points only) or 'unknown'
    (their frames meet, the shapes could not be tested to the end; note says why)."""
    kind: str
    note: str = ''

    @property
    def text(self) -> str:
        """'their objects overlap' | 'their objects touch' | 'their objects may ...: <why>'."""
        return (f'their objects {self.kind}' if self.kind != 'unknown' else
                f'their objects may touch or overlap: {self.note}')


def contact_of(vctx, first, second, shapes=None):
    """`contact` of two entity lists of a model in validation, inside its window; names without a resolved shape (outer
    faces, 'all', failed objects) are left out. shapes: in place of those of vctx."""
    size = vctx.domain_size
    plane = None if size is None or vctx.spec.domain.coordinates != 'cartesian' else (0.0, 0.0, *map(float, size))
    levels = (0.0, math.inf if vctx.size_z is None else float(vctx.size_z)) if vctx.spec.is_3d else None
    return contact(first, second, vctx.shapes if shapes is None else shapes, plane, levels)


def contact(first, second, shapes, window=None, levels=None):
    """Contact of the objects named in first with those in second, None when they are apart. shapes: resolved geometry;
    window (x0, y0, x1, y1) [m]: only what lies inside counts; levels (z0, z1) [m] of a 3D model, None in 2D."""
    sides = [_units(names, shapes, levels is not None) for names in (first, second)]
    if not all(names for names, _ in sides):
        return None
    boxes = [_clipped(box, window, levels) for _, box in sides]
    finite = np.concatenate([box[np.isfinite(box)] for box in boxes])
    slack = _SLACK * float(np.abs(finite).max(initial=0.0))
    pairs = _meeting_pairs(*boxes, slack)
    if not len(pairs):
        return None
    flags = [np.array([_box_state(shapes[name]) for name in names]) for names, _ in sides]   # exact | frame | shape
    one, two = pairs.T
    plain = (flags[0][one] == 'exact') & (flags[1][two] == 'exact')
    found = set()
    if plain.any():
        a, b = boxes[0][one[plain]], boxes[1][two[plain]]
        inside = ((a[:, :3] < b[:, 3:] - slack) & (b[:, :3] < a[:, 3:] - slack)).all(axis=1)
        if inside.any():
            return Contact('overlap')
        found.add('touch')
    flat = [(box[:, 3:] - box[:, :3] <= slack).any(axis=1) for box in boxes]
    frame = ~plain & ((flags[0][one] == 'frame') | (flags[1][two] == 'frame') | flat[0][one] | flat[1][two])
    note = ''
    if frame.any():
        index = int(np.argmax(frame))
        names = (sides[0][0][one[index]], sides[1][0][two[index]])
        note = f"only the frames around '{names[0]}' and '{names[1]}' were compared"
        found.add('unknown')
    rest = ~plain & ~frame
    if rest.any():
        chosen = [np.unique(index[rest]) for index in (one, two)]
        kind, cuts = _shape_contact([[names[k] for k in keep] for (names, _), keep in zip(sides, chosen)],
                                    [box[keep] for box, keep in zip(boxes, chosen)], shapes, window,
                                    levels is not None, slack)
        if kind == 'overlap':
            return Contact('overlap')
        note = note or cuts
        found.add(kind)
    return next((Contact(kind, note if kind == 'unknown' else '') for kind in ('unknown', 'touch') if kind in found),
                None)


def _units(names, shapes, three_d) -> tuple:
    """([name], (n, 6) boxes x0, y0, z0, x1, y1, z1) of the objects, arrays and unions taken apart; objects with a part
    that failed are left out (the geometry checks report them)."""
    units, boxes = [], []
    pending = [name for name in dict.fromkeys(names) if name in shapes][::-1]
    while pending:
        name = pending.pop()
        shape = shapes[name]
        if shape.kind in UNION_KINDS:
            pending += [item for item in composite_inputs(GEOMETRY_KINDS[shape.kind], shape.values)[::-1]
                        if item in shapes]
            continue
        try:
            x0, y0, x1, y1 = bounding_box(name, shapes)
            z0, z1 = z_extent(name, shapes) if three_d else (-math.inf, math.inf)
        except (KeyError, ValueError, TypeError):
            continue
        units.append(name)
        boxes.append((x0, y0, z0, x1, y1, z1))
    return units, np.array(boxes, dtype=np.float64).reshape(-1, 6)


def _clipped(boxes, window, levels) -> np.ndarray:
    low = np.array([*(window[:2] if window else (-math.inf,) * 2), levels[0] if levels else -math.inf])
    high = np.array([*(window[2:] if window else (math.inf,) * 2), levels[1] if levels else math.inf])
    return np.concatenate([np.maximum(boxes[:, :3], low), np.minimum(boxes[:, 3:], high)], axis=1)


def _box_state(shape) -> str:
    """'exact': the shape is its bounding box; 'frame': nothing but its box is known here; 'shape': see its outline."""
    values = shape.values
    if shape.kind in _BOXY and not values.get('sidewall_angle'):
        return 'exact'
    if shape.kind == 'point' or (shape.kind == 'line' and (values['x0'] == values['x1']
                                                          or values['y0'] == values['y1'])):
        return 'exact'
    return 'shape' if GEOMETRY_KINDS[shape.kind].entity_kind == 'domain' and shape.kind != CAD_KIND else (
        'exact' if shape.kind == SHEET_KIND and _upright_sheet(shape) else 'frame')


def _upright_sheet(shape) -> bool:
    """A rectangular sheet whose sides run along two axes."""
    from .geometry import _sheet_points
    corners = _sheet_points(shape.values)
    sides = np.diff(corners, axis=0)
    return len(corners) == 4 and bool((np.count_nonzero(
        np.abs(sides) > _SLACK * np.abs(corners).max(), axis=1) == 1).all())


def _meeting_pairs(first, second, slack) -> np.ndarray:
    """(n, 2) indices of the boxes of first and second that share a point (empty ones, outside the window, none)."""
    present = [np.nonzero((box[:, :3] <= box[:, 3:]).all(axis=1))[0] for box in (first, second)]
    a, b = first[present[0]], second[present[1]]
    if not len(a) or not len(b):
        return np.zeros((0, 2), dtype=np.int64)
    order = np.argsort(b[:, 0], kind='stable')
    b = b[order]
    widest = float((b[:, 3] - b[:, 0]).max())
    begin = np.searchsorted(b[:, 0], a[:, 0] - widest - 2.0 * slack)
    counts = np.searchsorted(b[:, 0], a[:, 3] + slack, side='right') - begin
    found, start, totals = [], 0, np.cumsum(counts)
    while start < len(a):
        done = totals[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(totals, done + _PAIRS, side='right')))
        block = counts[start:stop]
        one = np.repeat(np.arange(start, stop), block)
        two = np.arange(len(one)) - np.repeat(np.cumsum(block) - block, block) + np.repeat(begin[start:stop], block)
        meet = ((a[one, :3] <= b[two, 3:] + slack) & (b[two, :3] <= a[one, 3:] + slack)).all(axis=1)
        found.append(np.stack([present[0][one[meet]], present[1][order[two[meet]]]], axis=1))
        start = stop
    return np.concatenate(found)


# ---- shapes by their outlines ----
def _shape_contact(names, boxes, shapes, window, three_d, slack) -> tuple:
    """(kind or None, why it is 'unknown') of two groups of plain domain shapes, differences and intersections."""
    plane = np.concatenate(boxes)[:, [0, 1, 3, 4]]
    tolerance = _CHORDS * float((plane[:, 2:] - plane[:, :2]).max())
    frame = None if window is None else [box_ring(*window)]

    def regions(height=None):
        """Loops of both groups at a height (None: 2D)."""
        result = []
        for members, box in zip(names, boxes):
            rings = [object_region(shapes, name, tolerance, height) for name, (_, _, z0, _, _, z1) in zip(members, box)
                     if height is None or z0 <= height <= z1]
            result.append(_combined(rings, frame))
        return result

    def bounds(ends):
        """Loops that hold every section of each group between two heights."""
        rings = [[_bound(name, shapes, ends, tolerance, cache, True) for name in members] for members in names]
        return [_combined(parts, frame) for parts in rings]
    cache = {}
    if not three_d:
        return _region_contact(*regions(), tolerance, slack), ''
    behaviour = [_section_behaviour(name, shapes) for members in names for name in members]
    bounded = all(known for known, _ in behaviour)
    heights = np.concatenate([np.concatenate([box[:, [2, 5]].ravel() for box in boxes]),
                              [height for _, inner in behaviour for height in inner]])
    low, high = float(np.concatenate(boxes)[:, 2].min()), float(np.concatenate(boxes)[:, 5].max())
    heights = np.unique(heights[(heights >= low) & (heights <= high)])
    if not np.isfinite(heights).all():
        raise ValueError('contact of open prisms needs the z range of the window')
    heights = heights[np.concatenate([[True], np.diff(heights) > 2.0 * slack])]
    found, last = set(), None
    for z0, z1 in zip(heights, heights[1:]):
        inset = max(1e-6 * (z1 - z0), 4.0 * float(np.spacing(np.float32(max(abs(z0), abs(z1))))))   # half-open ends
        if 2.0 * inset >= z1 - z0:
            return 'unknown', f'a layer of {z1 - z0:.3g} m is too thin to cut'
        ends = (z0 + inset, z1 - inset)
        below, above = regions(ends[0]), regions(ends[1])
        if last is not None and any(_region_contact(one, two, tolerance, slack) for one, two in (
                (last[0], below[1]), (below[0], last[1]))):
            found.add('touch')   # one ends where the other begins
        last = above
        found.add(_slab_contact(regions, bounds, ends, below, above, tolerance, slack, _HALVINGS) if bounded else
                  _cut_contact(regions, ends, below, above, tolerance, slack))
        if 'overlap' in found:
            return 'overlap', ''
    kind = next((kind for kind in ('unknown', 'touch') if kind in found), None)
    return kind, '' if kind != 'unknown' else 'their heights and slopes were tested in horizontal cuts only'


def _combined(rings, frame) -> list:
    """Loops of the union of ring lists, cut to those of frame (None: uncut)."""
    region = loops(boolean(rings)) if any(rings) else []
    return loops(boolean([region, frame], mode='all')) if frame and region else region


def _bound(name, shapes, ends, tolerance, cache, outer) -> list:
    """Loops that hold (outer) every section of an object between the heights `ends`, or lie in every one of them: the
    larger or the smaller end section of each primitive, combined as the composite says."""
    shape = shapes[name]
    kind = GEOMETRY_KINDS[shape.kind]
    if not kind.composite:
        sections = []
        for height in ends:
            if (name, height) not in cache:
                cache[name, height] = object_region(shapes, name, tolerance, height)
            sections.append(cache[name, height])
        return _merged(sections, 'any' if outer else 'all')
    if shape.kind == 'difference':
        base = _bound(shape.values['base'], shapes, ends, tolerance, cache, outer)
        removed = [_bound(item, shapes, ends, tolerance, cache, not outer) for item in shape.values['subtract']]
        return loops(boolean([base], [rings for rings in removed if rings])) if base else []
    return _merged([_bound(item, shapes, ends, tolerance, cache, outer) for item in composite_inputs(kind, shape.values)],
                   'all' if shape.kind == 'intersection' else 'any')


def _merged(regions, mode) -> list:
    """Loops of the union ('any') or intersection ('all') of regions, some of them empty."""
    filled = [region for region in regions if region]
    return loops(boolean(filled, mode=mode)) if filled and (mode == 'any' or len(filled) == len(regions)) else []


def _slab_contact(regions, bounds, ends, below, above, tolerance, slack, halvings):
    """The contact within a slab where the section of every primitive only grows or only shrinks: none when the bounds
    are apart, one where two sections of one height meet, else that of the halves."""
    at_height = {_region_contact(*pair, tolerance, slack) for pair in (below, above)}
    if 'overlap' in at_height:
        return 'overlap'
    if _region_contact(*bounds(ends), tolerance, slack) is None:
        return None
    if 'touch' in at_height:
        if halvings == _HALVINGS and _region_contact(*regions(0.5 * sum(ends)), tolerance, slack) == 'overlap':
            return 'overlap'
        return 'touch'
    if not halvings:
        return 'unknown'
    middle = 0.5 * sum(ends)
    section = regions(middle)
    parts = [_slab_contact(regions, bounds, (ends[0], middle), below, section, tolerance, slack, halvings - 1)]
    if parts[0] != 'overlap':
        parts.append(_slab_contact(regions, bounds, (middle, ends[1]), section, above, tolerance, slack,
                                   halvings - 1))
    return next((kind for kind in ('overlap', 'unknown', 'touch') if kind in parts), None)


def _cut_contact(regions, ends, below, above, tolerance, slack):
    """'overlap' where a cut finds one, else 'unknown' (None when one of the groups has nothing in any cut)."""
    sections = [below, above, *(regions(height) for height in np.linspace(*ends, _CUTS)[1:-1])]
    if any(_region_contact(*section, tolerance, slack) == 'overlap' for section in sections):
        return 'overlap'
    return 'unknown' if all(any(section[side] for section in sections) for side in (0, 1)) else None


def _region_contact(first, second, tolerance, slack):
    """'overlap', 'touch' or None of two plane regions (loops). Closer than the chords of curved sides tell: touch."""
    if not first or not second:
        return None
    for ring in loops(boolean([first, second], mode='all')):
        if abs(ring_area(ring)) > 2.0 * tolerance * float(np.abs(np.diff(ring, axis=0, append=ring[:1])).sum()):
            return 'overlap'
    return 'touch' if region_spots(first, second, 2.0 * tolerance + slack, slack) else None


def _section_behaviour(name, shapes) -> tuple:
    """(whether the sections of all primitives of an object are constant, or only grow or only shrink, between the
    heights given second, [those heights])."""
    parts = primitive_names(name, shapes)
    states = [_primitive_sections(shapes[part]) for part in parts]
    ends = [height for part in parts for height in z_extent(part, shapes) if math.isfinite(height)]
    return (all(state != 'other' for state, _ in states),
            [*ends, *(height for _, inner in states for height in inner)])


def _primitive_sections(shape) -> tuple:
    """('constant' | 'nested' | 'other', [heights where a nested section is widest]) of a 3D primitive."""
    values = shape.values
    if shape.kind == 'sphere':
        return 'nested', [values['cz']]
    if shape.kind not in PRISM_KINDS:
        return 'constant', []
    if (values.get('axis') or 'z') == 'z':
        return 'nested' if values.get('sidewall_angle') else 'constant', []
    if values.get('sidewall_angle'):
        return 'other', []
    if shape.kind == 'rectangle':
        return 'constant', []
    if shape.kind == 'circle' or (shape.kind == 'ellipse' and not values['angle']):
        return 'nested', [values['cy']]
    if shape.kind == 'rounded_rectangle':
        return 'nested', [values['y0'] + values['r'], values['y1'] - values['r']]
    return 'other', []


# ---- copies of one array ----
def array_overlap(name, resolved):
    """Warning text when copies of resolved array `name` overlap, so that they merge into one region, else None."""
    values = resolved[name].values
    copies, base = values['inputs'], values['inputs'][0]
    counts = [values['nx'], values['ny'], values['nz']]
    x0, y0, x1, y1 = bounding_box(base, resolved)
    z_lo, z_hi = z_extent(base, resolved)
    steps = (values['pitch_x'], values['pitch_y'], values.get('pitch_z'))
    reach = [min(count - 1, math.ceil(width / pitch) - 1) if count > 1 and math.isfinite(width) else 0
             for width, pitch, count in zip((x1 - x0, y1 - y0, z_hi - z_lo), steps, counts)]
    if not any(reach):
        return None

    def copy(i, j, k):
        return copies[i + counts[0] * (j + counts[1] * k)]
    three_d = counts[2] > 1 or _is_solid(base, resolved)
    texts, unsure = [], ''
    offsets = [(i, j - reach[1], k - reach[2])
               for i, j, k in np.ndindex(reach[0] + 1, 2 * reach[1] + 1, 2 * reach[2] + 1)]
    for i, j, k in sorted((offset for offset in offsets if offset > (0, 0, 0)),   # of each pair of copies one sign
                          key=lambda offset: sum(map(abs, offset))):
        start = (0, max(-j, 0), max(-k, 0))
        other = (i, start[1] + j, start[2] + k)
        met = contact([copy(*start)], [copy(*other)], resolved,
                      levels=_open_levels(base, resolved) if three_d else None)
        if met is not None and met.kind != 'touch':
            along = ' and '.join(f'{axis} (pitch_{axis} {pitch:.4g} m)'
                                 for axis, pitch, offset in zip('xyz', steps, (i, j, k)) if offset)
            if met.kind == 'overlap':
                texts.append(along)
                break
            unsure = unsure or f'{along}: {met.note}'
    if not texts and not unsure:
        return None
    return (f"copies of '{base}' {'overlap' if texts else 'may overlap'} along {texts[0] if texts else unsure}: "
            'overlapping copies merge into one region; raise the pitch if they should stay apart')


def _is_solid(name, resolved) -> bool:
    """Whether a shape has a height: a 3D primitive, or a prism with an axis or z ends."""
    return any(shape.kind not in PRISM_KINDS or any(shape.values.get(key) is not None for key in ('z0', 'z1'))
               for shape in (resolved[part] for part in primitive_names(name, resolved)))


def _open_levels(name, resolved) -> tuple:
    """A z range for shapes judged without a window: beyond every finite end, by the width of the object."""
    ends = [height for part in primitive_names(name, resolved) for height in z_extent(part, resolved)
            if math.isfinite(height)]
    x0, _, x1, _ = bounding_box(name, resolved)
    return min(ends, default=0.0) - (x1 - x0), max(ends, default=0.0) + (x1 - x0)


def varied_overlap(name, resolved):
    """Warning text when copies of resolved array of varying copies `name` overlap, so that they merge into one region,
    else None; above _COPY_PAIRS pairs of copies whose boxes meet, the rest is named as not tested."""
    copies = resolved[name].values['inputs']
    boxes = np.array([(*bounding_box(item, resolved)[:2], z_extent(item, resolved)[0],
                       *bounding_box(item, resolved)[2:], z_extent(item, resolved)[1]) for item in copies])
    slack = _SLACK * float(np.abs(boxes[np.isfinite(boxes)]).max())
    pairs = _meeting_pairs(boxes, boxes, -slack)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    three_d = any(_is_solid(item, resolved) for item in copies[:1])
    found, unsure = [], ''
    for one, two in pairs[:_COPY_PAIRS].tolist():
        met = contact([copies[one]], [copies[two]], resolved,
                      levels=_open_levels(copies[one], resolved) if three_d else None)
        if met is not None and met.kind == 'overlap':
            found.append(f"'{copies[one]}' and '{copies[two]}'")
        elif met is not None and met.kind == 'unknown':
            unsure = unsure or f"'{copies[one]}' and '{copies[two]}': {met.note}"
    untested = len(pairs) - _COPY_PAIRS
    if not found and not unsure:
        return None if untested <= 0 else (
            f'{untested} pairs of neighbouring copies were not tested for an overlap: overlapping copies merge into '
            'one region')
    counted = f'{len(found)}{" or more" if untested > 0 else ""} pair{"s" if len(found) > 1 else ""} of copies overlap'
    return (f"{counted}: {'; '.join(found[:3])}{'; ...' if len(found) > 3 else ''}" if found else
            f'copies may overlap, {unsure}') + (': overlapping copies merge into one region; raise the pitch if they '
                                                'should stay apart')
