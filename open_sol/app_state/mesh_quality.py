"""Mesh quality colouring of the mesh view ('Colour by quality'): the quality measures offered per mesh kind
(triangles: smallest angle, radius ratio; tetrahedra: radius ratio over the shown cut; tensor grids: cell aspect ratio,
neighbour size ratio), their per-element values (fem.quality / the mesh data's stored ratios, computed once per mesh
and cached by MeshQualityCache), the colour scale (score 0 = worst .. 1 = best on QUALITY_COLORMAP), what one view
draws (quality_view: element polygons at least QUALITY_FILL_MIN_PX across as fills, the smaller ones as a
worst-per-block image, as canvas_model.mesh_view's lines vs shade; tensor grids: a worst-per-block image), the worst
elements to outline and the legend (title, summary, explanation, colour bar ticks, histogram). Qt-free, numpy only:
the browser canvas draws it (web.scene_api GET /api/scene/mesh_view ?quality=)."""
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..fem.mesh3d import POOR_RADIUS_RATIO
from ..fem.quality import (QUALITY_ANGLE, neighbour_width_ratios, triangle_radius_ratios,
                           triangle_smallest_angles)
from .canvas_field import VIEW_MARGIN, colormap_lut
from .canvas_model import MESH_SHADE_PX

QUALITY_COLORMAP = 'RdYlBu'    # score 0 (worst) red .. 1 (best) blue: red reads as bad, and is no red-green pair
QUALITY_LEVELS = 32            # colour levels (one fill path per level in the browser)
QUALITY_FILL_MIN_PX = 3.0      # elements whose box is at least this wide or high [screen px] are filled polygons;
                               # smaller ones go into the worst-per-block image (MESH_SHADE_PX blocks)
QUALITY_BINS = 12              # histogram bars over the score range
WORST_SHOWN = 12               # poor elements outlined (none poor: the single worst)
NO_LEVEL = 255                 # image blocks without an element
WORST_COLOR = '#ff00ff'        # outline and ring of the worst elements (no colour of QUALITY_COLORMAP)
IDEAL_SCORE = 1.0 - 1e-9       # a worst score at least this: every element is ideal (rounding), nothing outlined


@dataclass(frozen=True)
class QualityMeasure:
    """One measure: best / worst values (beyond worst: the worst colour), log colour scale, the poor threshold (values
    on the worst side of it count as poor) and its texts."""
    name: str
    label: str
    kind: str
    best: float
    worst: float
    log: bool
    poor: float
    unit: str
    noun: str
    explanation: str

    def score(self, values):
        """Float32 score per value: 0 at (or beyond) worst, 1 at best."""
        values = np.asarray(values, dtype=np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            if self.log:
                scaled = (np.log(values) - math.log(self.worst)) / (math.log(self.best) - math.log(self.worst))
            else:
                scaled = (values - self.worst) / (self.best - self.worst)
        return np.clip(np.nan_to_num(scaled, nan=0.0), 0.0, 1.0).astype(np.float32)

    def value_at(self, score):
        """Value of a score (the inverse of score inside [0, 1])."""
        if self.log:
            return math.exp(math.log(self.worst) + score * (math.log(self.best) - math.log(self.worst)))
        return self.worst + score * (self.best - self.worst)

    def text(self, value):
        if not math.isfinite(value):
            return 'flat' if self.best > self.worst else 'infinite'
        return f'{value:.1f}°' if self.unit == '°' else f'{value:.3g}'

    def is_poor(self, values):
        values = np.asarray(values)
        return values < self.poor if self.best > self.worst else values > self.poor


_TRIANGLE_RATIO_TEXT = ('Radius ratio: twice the radius of the circle inside a triangle over the radius of the circle '
                        'through its corners. It is 1 for an equilateral triangle and near 0 for a flat one. Flat '
                        'triangles make the results less accurate and iterative solvers slower.')
MEASURES = (
    QualityMeasure('smallest_angle', 'Smallest angle', TRIANGLE_MESH, 60.0, 0.0, False, QUALITY_ANGLE, '°',
                   'smallest angle',
                   'Very thin triangles (small angles) make the equations harder to solve accurately and slow '
                   f'iterative solvers down. Above about {QUALITY_ANGLE:g}° is good; 60° is an equilateral triangle.'),
    QualityMeasure('radius_ratio', 'Radius ratio', TRIANGLE_MESH, 1.0, 0.0, False, 0.5, '', 'radius ratio',
                   _TRIANGLE_RATIO_TEXT),
    QualityMeasure('radius_ratio', 'Radius ratio', TETRAHEDRON_MESH, 1.0, 0.0, False, POOR_RADIUS_RATIO, '',
                   'radius ratio',
                   'Radius ratio: three times the radius of the sphere inside a tetrahedron over the radius of the '
                   'sphere through its corners. It is 1 for a regular tetrahedron and near 0 for a flat "sliver". '
                   'Slivers make the equations ill-conditioned: less accurate results and slower iterative solvers. '
                   'Colours show the elements the shown cut passes through.'),
    QualityMeasure('aspect_ratio', 'Cell aspect ratio', TENSOR_MESH, 1.0, 10.0, True, 5.0, '', 'aspect ratio',
                   'Aspect ratio: the longer side of a cell over its shorter side. Long thin cells resolve the field '
                   'finely in one direction only; above about 5 they can cost accuracy and slow solvers down.'),
    QualityMeasure('size_ratio', 'Neighbour size ratio', TENSOR_MESH, 1.0, 2.0, False, 1.3, '', 'size ratio',
                   'Size ratio: how much wider a cell is than its neighbour along either axis. Gentle grading (below '
                   'about 1.3) keeps the results accurate; sudden jumps in cell size reflect waves and add error.'),
)
_NOUNS = {TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra', TENSOR_MESH: 'cells'}


def measures_for(kind) -> list:
    """[QualityMeasure] offered for a mesh kind (first = default); [] for none (polar / spherical grids)."""
    return [measure for measure in MEASURES if measure.kind == kind]


def measure_named(kind, name) -> QualityMeasure:
    for measure in measures_for(kind):
        if measure.name == name:
            return measure
    raise ValueError(f"no quality measure {name!r} for {kind} meshes "
                     f"(choices: {', '.join(measure.name for measure in measures_for(kind)) or 'none'})")


def quality_lut():
    """(QUALITY_LEVELS, 3) uint8 colours of the score levels (level = round(score * (QUALITY_LEVELS - 1)))."""
    return colormap_lut(QUALITY_COLORMAP, QUALITY_LEVELS)


def score_levels(score):
    return np.rint(np.asarray(score, dtype=np.float32) * (QUALITY_LEVELS - 1)).astype(np.uint8)


# ---- sources: element polygons (triangles, a tetrahedron cut) and tensor grids ----
@dataclass(frozen=True, eq=False)
class ElementQuality:
    """Quality of drawn element polygons: values / score / box (u0, u1, v0, v1 [m]) / interior flag per polygon,
    corners(indices) -> (k, 4, 2) [m] (a triangle repeats its last corner) and the histogram's values (the interior
    elements of the whole mesh)."""
    measure: QualityMeasure
    values: np.ndarray
    score: np.ndarray
    boxes: np.ndarray
    interior: np.ndarray
    corners: object
    mesh_values: np.ndarray
    cut: tuple | None = None   # (axis, position) of a tetrahedron cut


@dataclass(frozen=True, eq=False)
class TensorQuality:
    """Quality of a tensor grid's cells in the shown plane (separable: widths du / dv and their neighbour ratios)."""
    measure: QualityMeasure
    u_edges: np.ndarray
    v_edges: np.ndarray
    du: np.ndarray
    dv: np.ndarray
    ru: np.ndarray
    rv: np.ndarray


def tensor_quality(name, u_edges, v_edges) -> TensorQuality:
    """TensorQuality of the cells between u_edges / v_edges [m] (canvas_model.tensor_mesh_lines)."""
    u_edges, v_edges = (np.asarray(edges, dtype=np.float64) for edges in (u_edges, v_edges))
    du, dv = np.diff(u_edges), np.diff(v_edges)
    return TensorQuality(measure_named(TENSOR_MESH, name), u_edges, v_edges, du, dv, neighbour_width_ratios(du),
                         neighbour_width_ratios(dv))


def _boxes(corners):
    """(k, 4) u0, u1, v0, v1 of corner stacks (k, c, 2)."""
    return np.column_stack([corners[:, :, 0].min(axis=1), corners[:, :, 0].max(axis=1),
                            corners[:, :, 1].min(axis=1), corners[:, :, 1].max(axis=1)])


def _triangle_quality(lines, measure):
    """ElementQuality of a viz.common.TriangleMeshLines (its points / triangles / ring)."""
    if lines.points is None or lines.triangles is None:
        raise ValueError('Colour by quality: this triangle drawing holds no elements (made by an older mesh preview)')
    points, triangles = lines.points, np.asarray(lines.triangles, dtype=np.int64)
    values = (triangle_smallest_angles if measure.name == 'smallest_angle' else triangle_radius_ratios)(points,
                                                                                                      triangles)
    interior = ~np.asarray(lines.ring, dtype=bool)
    order = np.array([0, 1, 2, 2])

    def corners(indices):
        return points[triangles[indices]][:, order]
    return ElementQuality(measure, values, measure.score(values), _boxes(points[triangles]), interior, corners,
                          values[interior])


_TET_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
_AXIS_INDEX = {'x': 0, 'y': 1, 'z': 2}
_PLANE_NUDGE = 1e-9   # as viz.common.tetrahedron_mesh_cut: nodes this close to the plane count as above it


def tetrahedron_cut_polygons(data, axis, position, plane_axes):
    """(polygons (k, 4, 2) [m] in the plane's (u, v) = plane_axes, element index (k,)) of the cross-sections of a
    viz.common.TetrahedronMeshData with the plane normal to axis at position: a triangle (its last corner repeated) or
    a quadrilateral per element the plane crosses, corners in angular order (convex)."""
    normal = _AXIS_INDEX[axis]
    in_plane = [_AXIS_INDEX[name] for name in plane_axes]
    sides = np.asarray(data.extent[1::2]) - np.asarray(data.extent[0::2])
    offset = data.points[:, normal] - float(position)
    nudge = _PLANE_NUDGE * float(sides.max())
    offset = np.where(np.abs(offset) < nudge, nudge, offset)
    above = offset[data.tets] > 0.0
    count = above.sum(axis=1)
    element = np.flatnonzero((count > 0) & (count < 4))
    if not element.size:
        return np.zeros((0, 4, 2)), element
    tets = data.tets[element]
    node_a, node_b = tets[:, _TET_EDGES[:, 0]], tets[:, _TET_EDGES[:, 1]]   # (k, 6)
    crossing = above[element][:, _TET_EDGES[:, 0]] != above[element][:, _TET_EDGES[:, 1]]
    points = data.points[:, in_plane]
    with np.errstate(invalid='ignore', divide='ignore'):   # edges not crossing: NaN corners, never used
        fraction = offset[node_a] / (offset[node_a] - offset[node_b])
        corners = points[node_a] + fraction[:, :, None] * (points[node_b] - points[node_a])   # (k, 6, 2)
    centre = (np.where(crossing[:, :, None], corners, 0.0).sum(axis=1)
              / np.maximum(crossing.sum(axis=1), 1)[:, None])
    angle = np.arctan2(corners[:, :, 1] - centre[:, None, 1], corners[:, :, 0] - centre[:, None, 0])
    order = np.argsort(np.where(crossing, angle, np.inf), axis=1)[:, :4]
    polygon = np.take_along_axis(corners, order[:, :, None], axis=1)
    triangle = crossing.sum(axis=1) == 3   # three crossings: repeat the third corner
    polygon[triangle, 3] = polygon[triangle, 2]
    return polygon, element


def _tetrahedron_quality(data, measure, cut):
    axis, position, plane_axes = cut
    if data.radius_ratio is None:
        raise ValueError('Colour by quality: this tetrahedron drawing holds no radius ratios')
    polygons, element = tetrahedron_cut_polygons(data, axis, position, plane_axes)
    values = data.radius_ratio[element]

    def corners(indices):
        return polygons[indices]
    return ElementQuality(measure, values, measure.score(values), _boxes(polygons), ~data.shell[element], corners,
                          data.radius_ratio[~data.shell], (axis, float(position)))


class MeshQualityCache:
    """ElementQuality of the last few (mesh drawing data, measure, cut) keys, each computed once (the data object is
    kept with its entry, so an id is never reused while cached). Shared by the server's request threads."""

    def __init__(self, kept=4):
        self._kept = kept
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def elements(self, data, kind, name, cut=None) -> ElementQuality:
        """ElementQuality of a MeshDrawing's lines (kind TRIANGLE_MESH | TETRAHEDRON_MESH); cut (axis, position,
        plane_axes) for tetrahedra."""
        measure = measure_named(kind, name)
        key = (id(data), kind, name, None if cut is None else (cut[0], float(cut[1]), tuple(cut[2])))
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[0] is data:
                self._entries.move_to_end(key)
                return entry[1]
        if kind == TETRAHEDRON_MESH:
            if cut is None:
                raise ValueError('tetrahedron quality needs the cut plane (axis, position, plane_axes)')
            quality = _tetrahedron_quality(data, measure, cut)
        else:
            quality = _triangle_quality(data, measure)
        with self._lock:
            self._entries[key] = (data, quality)
            while len(self._entries) > self._kept:
                self._entries.popitem(last=False)
        return quality


# ---- one view ----
@dataclass(frozen=True, eq=False)
class QualityView:
    """What one view draws: polygons (k, 4, 2) [m] with their colour levels (uint8, k), the worst-per-block image
    (uint8 levels (n_u, n_v), NO_LEVEL = nothing) over image_extent (u0, u1, v0, v1) [m] or None, and the outlines of
    the worst elements (w, 4, 2) [m]."""
    polygons: np.ndarray
    levels: np.ndarray
    image: np.ndarray | None
    image_extent: tuple | None
    worst: np.ndarray


def _padded(view_range, view_pixels):
    u_lo, u_hi, v_lo, v_hi = (float(value) for value in view_range)
    n_u, n_v = view_pixels
    if not (n_u >= 1 and n_v >= 1):
        raise ValueError(f'view pixels {view_pixels} must be >= 1 per axis')
    pixel = ((u_hi - u_lo) / n_u, (v_hi - v_lo) / n_v)
    margin_u, margin_v = VIEW_MARGIN * (u_hi - u_lo), VIEW_MARGIN * (v_hi - v_lo)
    return (u_lo - margin_u, u_hi + margin_u, v_lo - margin_v, v_hi + margin_v), pixel


def _blocks(low, high, pixel):
    """(block edges [m], count) of MESH_SHADE_PX-pixel blocks over [low, high] (canvas_model's shade blocks)."""
    count = max(1, math.ceil((high - low) / (MESH_SHADE_PX * pixel)))
    return np.linspace(low, high, count + 1), count


def quality_view(source, view_range, view_pixels) -> QualityView:
    """QualityView of an ElementQuality / TensorQuality in a view (view_range (u_lo, u_hi, v_lo, v_hi) [m],
    view_pixels (n_u, n_v): the view's screen pixels over it), padded by VIEW_MARGIN as the mesh view lines."""
    u_lo, u_hi, v_lo, v_hi = (float(value) for value in view_range)
    empty = np.zeros((0, 4, 2))
    if not (u_hi > u_lo and v_hi > v_lo):
        return QualityView(empty, np.zeros(0, np.uint8), None, None, empty)
    padded, pixel = _padded(view_range, view_pixels)
    if isinstance(source, TensorQuality):
        image, extent = _tensor_image(source, padded, pixel)
        return QualityView(empty, np.zeros(0, np.uint8), image, extent, _tensor_worst(source))
    return _element_view(source, padded, pixel)


def _element_view(source, padded, pixel):
    u0, u1, v0, v1 = padded
    boxes = source.boxes
    visible = np.flatnonzero((boxes[:, 1] >= u0) & (boxes[:, 0] <= u1) & (boxes[:, 3] >= v0) & (boxes[:, 2] <= v1))
    boxes = boxes[visible]
    large = ((boxes[:, 1] - boxes[:, 0]) >= QUALITY_FILL_MIN_PX * pixel[0]) | (
        (boxes[:, 3] - boxes[:, 2]) >= QUALITY_FILL_MIN_PX * pixel[1])
    filled = visible[large]
    levels = score_levels(source.score)
    image, extent = None, None
    small = visible[~large]
    if small.size:
        edges_u, count_u = _blocks(u0, u1, pixel[0])
        edges_v, count_v = _blocks(v0, v1, pixel[1])
        box = source.boxes[small]
        first_u = np.clip(np.floor((box[:, 0] - u0) / (u1 - u0) * count_u), 0, count_u - 1).astype(np.int64)
        last_u = np.clip(np.floor((box[:, 1] - u0) / (u1 - u0) * count_u), 0, count_u - 1).astype(np.int64)
        first_v = np.clip(np.floor((box[:, 2] - v0) / (v1 - v0) * count_v), 0, count_v - 1).astype(np.int64)
        last_v = np.clip(np.floor((box[:, 3] - v0) / (v1 - v0) * count_v), 0, count_v - 1).astype(np.int64)
        reach = int(math.ceil(QUALITY_FILL_MIN_PX / MESH_SHADE_PX)) + 1   # blocks a small box can touch per axis
        blocks, owners = [], []
        for step_u in range(reach):
            for step_v in range(reach):
                inside = np.flatnonzero((first_u + step_u <= last_u) & (first_v + step_v <= last_v))
                blocks.append((first_u[inside] + step_u) * count_v + first_v[inside] + step_v)
                owners.append(small[inside])
        blocks, owners = np.concatenate(blocks), np.concatenate(owners)
        order = np.lexsort((source.score[owners], blocks))   # per block the worst (lowest score) first
        blocks, owners = blocks[order], owners[order]
        first = np.r_[True, blocks[1:] != blocks[:-1]]
        image = np.full(count_u * count_v, NO_LEVEL, dtype=np.uint8)
        image[blocks[first]] = levels[owners[first]]
        image = image.reshape(count_u, count_v)
        extent = (u0, u1, v0, v1)
    return QualityView(source.corners(filled), levels[filled], image, extent, _element_worst(source))


def _element_worst(source):
    """Corners (w, 4, 2) of the poor interior polygons, worst first, at most WORST_SHOWN (none poor: the worst)."""
    interior = np.flatnonzero(source.interior)
    if not interior.size:
        return np.zeros((0, 4, 2))
    order = interior[np.argsort(source.score[interior], kind='stable')]
    if source.score[order[0]] >= IDEAL_SCORE:
        return np.zeros((0, 4, 2))
    poor = order[source.measure.is_poor(source.values[order])][:WORST_SHOWN]
    return source.corners(poor if poor.size else order[:1])


def _range_reduce(ufunc, values, low, high):
    """ufunc over values[low[k] .. high[k]] (inclusive, low <= high, non-decreasing) per k."""
    extended = np.append(values, values[-1])
    indices = np.empty(2 * len(low), dtype=np.int64)
    indices[0::2], indices[1::2] = low, high + 1
    return ufunc.reduceat(extended, indices)[0::2]


def _axis_blocks(edges, low, high, pixel):
    """(first cell, last cell, inside) of each block over [low, high] along one axis of a tensor grid."""
    block_edges, _count = _blocks(low, high, pixel)
    start, stop = block_edges[:-1], block_edges[1:]
    inside = (stop > edges[0]) & (start < edges[-1])
    last = len(edges) - 2
    first = np.clip(np.searchsorted(edges, start, side='right') - 1, 0, last)
    final = np.clip(np.searchsorted(edges, stop, side='left') - 1, 0, last)
    return first, np.maximum(final, first), inside


def _tensor_image(source, padded, pixel):
    u0, u1, v0, v1 = padded
    first_u, last_u, inside_u = _axis_blocks(source.u_edges, u0, u1, pixel[0])
    first_v, last_v, inside_v = _axis_blocks(source.v_edges, v0, v1, pixel[1])
    if source.measure.name == 'aspect_ratio':
        max_u, min_u = (_range_reduce(f, source.du, first_u, last_u) for f in (np.maximum, np.minimum))
        max_v, min_v = (_range_reduce(f, source.dv, first_v, last_v) for f in (np.maximum, np.minimum))
        worst = np.maximum(max_u[:, None] / min_v[None, :], max_v[None, :] / min_u[:, None])
    else:
        worst = np.maximum(_range_reduce(np.maximum, source.ru, first_u, last_u)[:, None],
                           _range_reduce(np.maximum, source.rv, first_v, last_v)[None, :])
    image = score_levels(source.measure.score(worst))
    image[~(inside_u[:, None] & inside_v[None, :])] = NO_LEVEL
    return image, padded


def _tensor_worst(source):
    """The worst cell's outline (1, 4, 2) [m]; none (0, 4, 2) when every cell is ideal."""
    if source.measure.score(np.array([_tensor_summary_values(source)[1]]))[0] >= IDEAL_SCORE:
        return np.zeros((0, 4, 2))
    du, dv = source.du, source.dv
    if source.measure.name == 'aspect_ratio':
        if du.max() / dv.min() >= dv.max() / du.min():
            i, j = int(du.argmax()), int(dv.argmin())
        else:
            i, j = int(du.argmin()), int(dv.argmax())
    else:
        i, j = int(source.ru.argmax()), int(source.rv.argmax())
    u0, u1, v0, v1 = source.u_edges[i], source.u_edges[i + 1], source.v_edges[j], source.v_edges[j + 1]
    return np.array([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]])


# ---- legend ----
def _tensor_counts_within(source, value):
    """Cells whose measure is at most value (tensor measures grow worse)."""
    if source.measure.name == 'aspect_ratio':
        if not value >= 1.0:
            return 0
        a, b = np.log(source.du), np.sort(np.log(source.dv))
        reach = math.log(value) * (1 + 1e-12)
        return int((np.searchsorted(b, a + reach, side='right') - np.searchsorted(b, a - reach, side='left')).sum())
    return int(np.count_nonzero(source.ru <= value)) * int(np.count_nonzero(source.rv <= value))


def _tensor_summary_values(source):
    """(cell count, worst value, poor count) of a tensor grid."""
    total = source.du.size * source.dv.size
    if source.measure.name == 'aspect_ratio':
        worst = max(source.du.max() / source.dv.min(), source.dv.max() / source.du.min())
    else:
        worst = max(source.ru.max(), source.rv.max())
    return total, float(worst), total - _tensor_counts_within(source, source.measure.poor)


def quality_legend(source) -> dict:
    """{title, summary, explanation, ticks: [[score, text]] of the colour bar (0 worst .. 1 best), histogram: {counts,
    levels (colour level per bar), tips, low, high}} of a quality source: plain texts for the canvas legend."""
    measure = source.measure
    edges = np.linspace(0.0, 1.0, QUALITY_BINS + 1)
    if isinstance(source, TensorQuality):
        noun = _NOUNS[TENSOR_MESH]
        total, worst, poor = _tensor_summary_values(source)
        at_least = [total] + [_tensor_counts_within(source, measure.value_at(score)) for score in edges[1:-1]]
        counts = [at_least[k] - (at_least[k + 1] if k + 1 < QUALITY_BINS else 0) for k in range(QUALITY_BINS)]
        scope = f'all {total:,} {noun} of the shown plane'
        circled = 'the worst cell is outlined'
    else:
        noun = _NOUNS[measure.kind]
        values = source.mesh_values
        total = int(values.size)
        score = measure.score(values)
        counts = np.histogram(score, bins=edges)[0].tolist()
        best_first = measure.best > measure.worst
        worst = float(values.min() if best_first else values.max()) if total else math.nan
        poor = int(np.count_nonzero(measure.is_poor(values)))
        scope = f'all {total:,} {noun} inside the window'
        in_cut = ' in the shown cut' if source.cut is not None else ''
        circled = (f'the poor ones{in_cut} are circled (at most {WORST_SHOWN})' if poor
                   else f'the worst one{in_cut} is circled')
    side = 'below' if measure.best > measure.worst else 'above'
    if total and measure.score(np.array([worst]))[0] >= IDEAL_SCORE:
        summary = f'{measure.label} of {scope}: every one {measure.text(measure.best)}, the best value.'
    else:
        summary = (f'{measure.label} of {scope}: worst {measure.text(worst)}; {poor:,} {side} '
                   f'{measure.text(measure.poor)}; {circled}.')
    ticks = [[float(score), measure.text(measure.value_at(score))] for score in np.linspace(0.0, 1.0, 5)]
    tips = []
    for k in range(QUALITY_BINS):
        low, high = measure.text(measure.value_at(edges[k])), measure.text(measure.value_at(edges[k + 1]))
        span = f'{side} {high}' if k == 0 else f'{low} to {high}'
        tips.append(f'{counts[k]:,} {noun} with {measure.noun} {span}')
    centres = 0.5 * (edges[:-1] + edges[1:])
    return {'title': f'Mesh quality: {measure.label.lower()}', 'summary': summary,
            'explanation': measure.explanation, 'ticks': ticks,
            'histogram': {'counts': [int(count) for count in counts], 'levels': score_levels(centres).tolist(),
                          'tips': tips, 'low': f'worst ({measure.text(measure.worst)})',
                          'high': f'best ({measure.text(measure.best)})'}}
