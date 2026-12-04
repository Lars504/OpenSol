"""Display reduction of 2D fields onto uniform display pixels, the one rule of Session.display_field (on the worker's
backend: reduced before the host copy), the canvas display grid and detail images (app_state.canvas_scene) and the
triangle-mesh rasters: the pixel-count rule `display_shape`, per-axis pixel -> cell plans (`axis_plan`, graded cells
without resampling), the separable block reduction `reduce_to_pixels` (numpy / cupy through the values' array
module), the node reduction of element-mesh rasters (`point_bins`, `reduce_points_into`) and the `DisplayReduction`
record a reduced FieldData carries."""
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.backend import array_module_of
from .common import containing_cells

# 'peak': the block maximum; on a signed field (FieldInfo.signed) the value of largest magnitude with its sign, so a
# one-cell hot spot, null or thin layer survives any reduction. 'mean': the area mean of the native cells (overlap
# fractions of partly covered cells). 'nearest': the cell under each pixel centre (the old rule, for comparison).
REDUCTION_MODES = ('peak', 'mean', 'nearest')
UNSIGNED_REDUCTION = 'peak'
SIGNED_REDUCTION = 'peak'   # 'mean' smooths a wave pattern a pixel cannot resolve to ~0 instead of its envelope
# axis plans: pixels spanning up to _EXACT_WIDTHS cells are grouped by count, wider ones by the next 2^(k / steps)
# (at most ~19 % repeated cells gathered, a few groups per octave)
_EXACT_WIDTHS = 8
_BUCKET_STEPS = 4
_REDUCED = 1.0 + 1e-6   # more native cells per pixel than this along an axis: the values are a reduction


def default_reduction(info):
    """Reduction mode of a field by its FieldInfo: SIGNED_REDUCTION for signed fields, else UNSIGNED_REDUCTION."""
    return SIGNED_REDUCTION if info.signed else UNSIGNED_REDUCTION


def _checked_mode(mode):
    if mode not in REDUCTION_MODES:
        raise ValueError(f'display reduction must be one of {REDUCTION_MODES}, got {mode!r}')
    return mode


@dataclass(frozen=True)
class DisplayReduction:
    """How display values came from the native field: mode (REDUCTION_MODES) and native items per pixel, per axis
    (u, v) for tensor cells, one number for element meshes (`unit` 'nodes' / 'elements'); exact False when
    per_pixel is a bound (graded cells: finest cells per pixel; element meshes: the fullest pixel)."""
    mode: str
    per_pixel: tuple
    unit: str = 'cells'
    exact: bool = True

    def __post_init__(self):
        _checked_mode(self.mode)
        if self.unit not in ('cells', 'nodes', 'elements'):
            raise ValueError(f"DisplayReduction unit must be 'cells', 'nodes' or 'elements', got {self.unit!r}")
        # 9 significant digits: a pixel of exactly 4 cells reads 4.0, not the 4.000000000000038 of its float span
        object.__setattr__(self, 'per_pixel', tuple(float(f'{float(count):.9g}') for count in self.per_pixel))

    def then(self, outer):
        """This reduction followed by `outer` (a further reduction of these pixels; None: this one)."""
        if outer is None:
            return self
        if outer.unit == self.unit and len(outer.per_pixel) == len(self.per_pixel):
            per_pixel = tuple(a * b for a, b in zip(self.per_pixel, outer.per_pixel))
            return DisplayReduction(outer.mode, per_pixel, self.unit, self.exact and outer.exact)
        return DisplayReduction(outer.mode, tuple(count * math.prod(outer.per_pixel) for count in self.per_pixel),
                                self.unit, False)

    def record(self):
        """JSON-able dict (results.npz metadata, field exports); DisplayReduction(**record) reads it back."""
        return {'mode': self.mode, 'per_pixel': list(self.per_pixel), 'unit': self.unit, 'exact': self.exact}


# ---- pixel grid ----
def display_shape(u_edges, v_edges, max_pixels):
    """(n_u, n_v) pixels of the uniform display grid over cells with these edges [m]: per axis one pixel per finest
    cell (a uniform axis: its cells; never fewer than the cells), both shrunk by one factor to at most max_pixels."""
    if max_pixels < 1:
        raise ValueError(f'max_pixels must be >= 1, got {max_pixels}')
    counts = []
    for edges in (u_edges, v_edges):
        edges = np.asarray(edges, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError(f'cell edges need at least 2 values, got shape {edges.shape}')
        finest = float(np.diff(edges).min())
        if not finest > 0.0:
            raise ValueError('cell edges must increase strictly')
        counts.append(max(edges.size - 1, math.ceil((edges[-1] - edges[0]) / finest * (1.0 - 1e-9))))
    n_u, n_v = counts
    if n_u * n_v <= max_pixels:
        return n_u, n_v
    shrink = math.sqrt(max_pixels / (n_u * n_v))
    n_u, n_v = max(1, int(n_u * shrink)), max(1, int(n_v * shrink))
    while n_u * n_v > max_pixels:   # float rounding guard
        if n_u >= n_v:
            n_u -= 1
        else:
            n_v -= 1
    return n_u, n_v


@dataclass(frozen=True, eq=False)
class AxisPlan:
    """Uniform pixels over [low, high] [m] of one axis and the native cells each overlaps (an edge reads the upper
    cell, viz.common.containing_cells; a cell a pixel covers in part still counts). groups: (pixels or None = all in
    order, cells (n_g, width) int64 with each row's last cell repeated, weights (n_g, width) overlap fractions of the
    pixel, 0 on repeats); nearest: the cell under each pixel centre; cells_per_pixel: pixel length / finest
    overlapped cell; identity: one pixel per cell, in order."""
    n_pixels: int
    n_cells: int
    nearest: np.ndarray
    groups: tuple
    cells_per_pixel: float
    uniform: bool
    identity: bool
    device: dict = field(default_factory=dict)   # array module -> (nearest, groups) on it

    def on(self, xp):
        """(nearest, groups) as xp arrays (converted once per module)."""
        if xp is np:
            return self.nearest, self.groups
        if xp not in self.device:
            self.device[xp] = (xp.asarray(self.nearest), tuple(
                (None if pixels is None else xp.asarray(pixels), xp.asarray(cells), xp.asarray(weights))
                for pixels, cells, weights in self.groups))
        return self.device[xp]


def axis_plan(edges, n_pixels, span=None) -> AxisPlan:
    """AxisPlan of n_pixels uniform pixels over span (low, high) [m] (None: the whole edges range) of cells with these
    float64 edges [m]."""
    edges = np.asarray(edges, dtype=np.float64)
    n_cells = edges.size - 1
    if n_cells < 1:
        raise ValueError(f'an axis needs at least one cell, got {edges.size} edges')
    if n_pixels < 1:
        raise ValueError(f'n_pixels must be >= 1, got {n_pixels}')
    low, high = (float(edges[0]), float(edges[-1])) if span is None else (float(span[0]), float(span[1]))
    if not high > low:
        raise ValueError(f'pixel span ({low}, {high}) is empty')
    pixel = (high - low) / n_pixels
    pixel_edges = low + np.arange(n_pixels + 1) * pixel
    pixel_edges[-1] = high
    widths = np.diff(edges)
    snap = 1e-9 * float(widths.min())
    first = containing_cells(pixel_edges[:-1], edges)
    stop = np.clip(np.searchsorted(edges, pixel_edges[1:] - snap, side='left'), first + 1, n_cells)
    counts = stop - first
    nearest = containing_cells(0.5 * (pixel_edges[:-1] + pixel_edges[1:]), edges)
    steps = np.ceil(_BUCKET_STEPS * np.log2(np.maximum(counts, 1)) - 1e-9)
    buckets = np.where(counts <= _EXACT_WIDTHS, counts, np.ceil(2.0 ** (steps / _BUCKET_STEPS)).astype(np.int64))
    groups = []
    for width in np.unique(buckets):
        pixels = np.flatnonzero(buckets == width)
        offsets = first[pixels, None] + np.arange(int(width))
        last = stop[pixels, None] - 1
        cells = np.minimum(offsets, last)
        overlap = (np.minimum(edges[cells + 1], pixel_edges[pixels + 1, None])
                   - np.maximum(edges[cells], pixel_edges[pixels, None]))
        weights = np.where(offsets <= last, np.clip(overlap, 0.0, None) / pixel, 0.0)
        groups.append((None if pixels.size == n_pixels else pixels, cells, weights))
    covered = widths[first.min():stop.max()]
    identity = bool(n_pixels == n_cells and (counts == 1).all() and (first == np.arange(n_cells)).all())
    return AxisPlan(n_pixels, n_cells, nearest, tuple(groups), pixel / float(covered.min()),
                    _uniform(covered), identity)


def display_plans(u_edges, v_edges, max_pixels):
    """(u AxisPlan, v AxisPlan) of the display_shape grid over the whole cell range."""
    n_u, n_v = display_shape(u_edges, v_edges, max_pixels)
    return axis_plan(u_edges, n_u), axis_plan(v_edges, n_v)


def reduction_temporaries(u_edges, v_edges, max_pixels):
    """Upper bound of the elements reduce_to_pixels holds at once besides its input, for cells with these edges
    reduced to display_shape(u_edges, v_edges, max_pixels) by 'peak' on a signed field (the worst default; 'nearest'
    holds one pixel image; 'mean' 3-4 x the input, only on request): the first pass (the axis that shrinks more)
    keeps F = its pixels x the other axis' cells in 5 arrays (max, min, the gathered offset, the two scatter
    targets), the second the two first-pass results + 5 arrays of the n_u x n_v pixels; 0 when both plans are
    identities. F <= sqrt(cells x pixels): with cells >> pixels the total stays below ~5 x sqrt(cells x pixels)."""
    n_cells = (len(u_edges) - 1, len(v_edges) - 1)
    n_pixels = display_shape(u_edges, v_edges, max_pixels)
    widths = [np.diff(np.asarray(edges, dtype=np.float64)) for edges in (u_edges, v_edges)]
    if n_pixels == n_cells and all(_uniform(axis_widths) for axis_widths in widths):
        return 0
    first = 0 if n_cells[0] / n_pixels[0] >= n_cells[1] / n_pixels[1] else 1
    first_out = n_pixels[first] * n_cells[1 - first]
    return max(5 * first_out, 2 * first_out + 5 * n_pixels[0] * n_pixels[1])


def _uniform(widths):
    """Whether these cell widths are one width (to 1e-6 relative): AxisPlan.uniform."""
    return bool(np.ptp(widths) <= 1e-6 * widths.max())


def plans_reduction(u_plan, v_plan, mode):
    """DisplayReduction of values reduced through these plans, None when no pixel spans more than a cell along
    either axis (finer pixels only repeat cells)."""
    return pixel_reduction(mode, (u_plan.cells_per_pixel, v_plan.cells_per_pixel), 'cells',
                           u_plan.uniform and v_plan.uniform)


def pixel_reduction(mode, per_pixel, unit='cells', exact=True):
    """DisplayReduction(mode, per_pixel, unit, exact), None when no count exceeds one native item per pixel."""
    if max(per_pixel) <= _REDUCED:
        return None
    return DisplayReduction(mode, tuple(per_pixel), unit, exact)


# ---- reduction ----
def reduce_to_pixels(values, u_plan, v_plan, mode, signed):
    """(u_plan.n_pixels, v_plan.n_pixels) display values of 2D cell values (numpy or cupy; float dtype kept) by mode
    (REDUCTION_MODES; 'peak' with signed: the value of largest magnitude, its sign kept). NaN cells are ignored; a
    pixel whose cells are all NaN is NaN; one pixel per cell along both axes returns values itself. Separable: along
    the axis that shrinks more first, each pixel's cell range gathered one offset at a time (no ufunc.reduceat: cupy
    has only add.reduceat), so the work is O(cells)."""
    _checked_mode(mode)
    xp = array_module_of(values)
    if values.ndim != 2:
        raise ValueError(f'values must be 2D, got shape {values.shape}')
    if values.dtype.kind != 'f':
        raise TypeError(f'display reduction needs real floating values, got {values.dtype}')
    plans = (u_plan, v_plan)
    shape = values.shape
    if (u_plan.n_cells, v_plan.n_cells) != shape:
        raise ValueError(f'values {shape} do not match the plans of ({u_plan.n_cells}, {v_plan.n_cells}) cells')
    if u_plan.identity and v_plan.identity:
        return values
    if mode == 'nearest':
        for axis, plan in enumerate(plans):
            if not plan.identity:
                values = xp.take(values, plan.on(xp)[0], axis=axis)
        return values
    order = (0, 1) if shape[0] / u_plan.n_pixels >= shape[1] / v_plan.n_pixels else (1, 0)
    if mode == 'mean':
        missing = xp.isnan(values)
        parts = [xp.where(missing, 0, values), (~missing).astype(values.dtype)]
        for axis in order:
            parts = _weighted_sums(parts, plans[axis], axis, xp)
        total, weight = parts
        with np.errstate(invalid='ignore', divide='ignore'):
            return xp.where(weight > 0, total / xp.where(weight > 0, weight, 1), xp.nan).astype(values.dtype)
    high, low = _extremes(values, plans[order[0]], order[0], xp, True, signed)
    high = _extremes(high, plans[order[1]], order[1], xp, True, False)[0]
    if not signed:
        return high
    # max and min reduced apart, picked once on the pixels (cheaper than picking after each axis)
    low = _extremes(low, plans[order[1]], order[1], xp, False, True)[1]
    return xp.where(high >= -low, high, low)   # ties keep the positive value; all NaN: False, and low is NaN


def _scattered(out, axis, pixels, part, xp):
    """out with `part` written at `pixels` along axis (out None: a new array of the pixel count)."""
    index = (slice(None),) * axis + (pixels,)
    out[index] = part
    return out


def _new_output(values, plan, axis, xp):
    shape = list(values.shape)
    shape[axis] = plan.n_pixels
    return xp.empty(shape, dtype=values.dtype)


def _extremes(values, plan, axis, xp, want_high, want_low):
    """(max or None, min or None) along axis over each pixel's cells (fmax / fmin: NaN ignored)."""
    if plan.identity:
        return (values if want_high else None), (values if want_low else None)
    _, groups = plan.on(xp)
    out_high = out_low = None
    for pixels, cells, _ in groups:
        high = low = None
        for offset in range(cells.shape[1]):
            part = xp.take(values, cells[:, offset], axis=axis)   # a new array: accumulated in place
            if offset == 0:
                high = part if want_high else None
                low = (part.copy() if want_high else part) if want_low else None
                continue
            if want_high:
                xp.fmax(high, part, out=high)
            if want_low:
                xp.fmin(low, part, out=low)
            part = None   # freed before the next gather: 2 outputs + 3 group arrays at most (reduction_temporaries)
        if pixels is None:
            out_high, out_low = high, low
            continue
        if want_high:
            out_high = _scattered(out_high if out_high is not None else _new_output(values, plan, axis, xp), axis,
                                  pixels, high, xp)
        if want_low:
            out_low = _scattered(out_low if out_low is not None else _new_output(values, plan, axis, xp), axis,
                                 pixels, low, xp)
    return out_high, out_low


def _weighted_sums(arrays, plan, axis, xp):
    """Per array the overlap-weighted sum along axis over each pixel's cells (same plan for every array)."""
    if plan.identity:
        return arrays
    _, groups = plan.on(xp)
    outputs = [None] * len(arrays)
    for pixels, cells, weights in groups:
        sums = [None] * len(arrays)
        for offset in range(cells.shape[1]):
            weight = weights[:, offset].astype(arrays[0].dtype)
            weight = weight[:, None] if axis == 0 else weight[None, :]
            for index, array in enumerate(arrays):
                term = xp.take(array, cells[:, offset], axis=axis) * weight
                sums[index] = term if sums[index] is None else xp.add(sums[index], term, out=sums[index])
                term = None   # freed before the next gather
        for index, total in enumerate(sums):
            if pixels is None:
                outputs[index] = total
            else:
                outputs[index] = _scattered(outputs[index] if outputs[index] is not None
                                            else _new_output(arrays[index], plan, axis, xp), axis, pixels, total, xp)
    return outputs


# ---- element-mesh rasters ----
@dataclass(frozen=True, eq=False)
class PointBins:
    """Points binned into the pixels of a uniform raster (host numpy): order = indices of the points inside the
    raster sorted by pixel, starts = first position in order of each occupied pixel, pixels = flat pixel index of
    each occupied pixel, most = points in the fullest pixel."""
    order: np.ndarray
    starts: np.ndarray
    pixels: np.ndarray
    most: int


def point_bins(points, extent, shape) -> PointBins:
    """PointBins of (n, 2) points [m] in the shape (n_u, n_v) pixels over extent (u0, u1, v0, v1) [m]; points outside
    the extent are left out (a point on the upper edge reads the last pixel)."""
    points = np.asarray(points, dtype=np.float64)
    u0, u1, v0, v1 = (float(value) for value in extent)
    n_u, n_v = shape
    inside = np.flatnonzero((points[:, 0] >= u0) & (points[:, 0] <= u1) & (points[:, 1] >= v0)
                            & (points[:, 1] <= v1))
    iu = np.minimum(((points[inside, 0] - u0) * (n_u / (u1 - u0))).astype(np.int64), n_u - 1)
    iv = np.minimum(((points[inside, 1] - v0) * (n_v / (v1 - v0))).astype(np.int64), n_v - 1)
    flat = iu * n_v + iv
    sort = np.argsort(flat, kind='stable')
    flat = flat[sort]
    if flat.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return PointBins(empty, empty, empty, 0)
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
    return PointBins(inside[sort], starts, flat[starts], int(np.diff(np.r_[starts, flat.size]).max()))


def reduce_points_into(base, point_values, bins, mode, signed, point_areas=None, pixel_area=None):
    """Host raster `base` (the field at the pixel centres) combined per pixel with the values of the points binned
    there (point_values per point of point_bins): 'peak' the max (signed: largest magnitude, sign kept) of the centre
    and the points, 'nearest' base unchanged, 'mean' the area mean (point_areas: the area [m^2] each point stands for,
    counted whole in the pixel it lies in; the rest of the pixel_area [m^2], if any, is the centre sample's, so a
    pixel inside one coarse cell keeps its value and a pixel over many small cells is their area mean; ValueError
    without both); NaN ignored. Returns a new array."""
    _checked_mode(mode)
    if mode == 'mean' and (point_areas is None or pixel_area is None):
        raise ValueError("display reduction 'mean' of points needs point_areas and pixel_area (an area mean)")
    out = np.array(base, copy=True)
    if mode == 'nearest' or bins.pixels.size == 0:
        return out
    flat = out.reshape(-1)
    values = np.asarray(point_values)[bins.order].astype(out.dtype, copy=False)
    centre = flat[bins.pixels]
    if mode == 'mean':
        areas = np.asarray(point_areas, dtype=np.float64)[bins.order]
        present = ~np.isnan(values)
        total = np.add.reduceat(np.where(present, values * areas, 0.0), bins.starts)
        weight = np.add.reduceat(np.where(present, areas, 0.0), bins.starts)
        centre_present = ~np.isnan(centre)
        centre_area = np.where(centre_present, np.clip(float(pixel_area) - np.add.reduceat(areas, bins.starts), 0.0,
                                                       None), 0.0)
        total = total + centre_area * np.where(centre_present, centre, 0.0)
        weight = weight + centre_area
        with np.errstate(invalid='ignore', divide='ignore'):
            flat[bins.pixels] = np.where(weight > 0.0, total / np.where(weight > 0.0, weight, 1.0), centre)
        return out
    high = np.fmax(np.fmax.reduceat(values, bins.starts), centre)
    if not signed:
        flat[bins.pixels] = high
        return out
    low = np.fmin(np.fmin.reduceat(values, bins.starts), centre)
    flat[bins.pixels] = np.where(high >= -low, high, low)
    return out
