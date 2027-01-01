"""Field image of the model canvas (`web.scene_api`): the colour scale of a shown FieldData (symmetric limits, a
replay's fixed range, the user's colour limits, log scale), its image values, the view image (`view_window`: the visible
window at the view's pixel size, the one rule of the base image and of every zoom), the title (with the display
reduction), the hover readout and the colour bar tick texts. numpy only; the field's cells are
`canvas_scene.field_cells`."""
import math
from dataclasses import dataclass

import numpy as np

from ..viz.common import CELSIUS, ZERO_CELSIUS, color_limits, time_unit
from ..viz.visualization import DARK_CMAPS
from ..model.field_data import DISPLAY_REDUCTIONS, display_data
from ..viz.display_reduce import plans_reduction, reduce_to_pixels
from .canvas_scene import DISPLAY_PIXELS_MAX, display_reduction
from .form_text import display_label
from .mesh_texts import field_mesh_name, several_meshes
from .plot_style_form import MAX_FIXED_TICKS
from .results_plots import tick_places

VIEW_MARGIN = 0.125            # view images: the visible range padded by this fraction of the view per side
COLORBAR_TICKS = 6             # about this many colour bar ticks
_SUPERSCRIPT_DIGITS = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')


def finest_cell(centers, lo, hi):
    """Smallest centre spacing among the cells overlapping [lo, hi] [m] (inf for a single cell)."""
    first = max(0, int(np.searchsorted(centers, lo)) - 1)
    last = min(centers.size - 1, int(np.searchsorted(centers, hi)))
    spacing = np.diff(centers[first:last + 1])
    return float(spacing.min()) if spacing.size else math.inf


@dataclass
class ColorScale:
    """Colour levels of a shown field: low / high on the colour scale (log10 values with log_floor set), the field's
    own limits (auto_low / auto_high: the Figure box shows them), whether the user's limits were refused, and the field
    value its labels count from (shown_zero; everything else here is in the field's own unit)."""
    low: float
    high: float
    log_floor: float | None
    auto_low: float
    auto_high: float
    limits_invalid: bool = False
    zero: float = 0.0

    @property
    def log(self):
        return self.log_floor is not None


def shown_zero(field_data, celsius):
    """Field value that reads 0 on screen: 273.15 K for an absolute temperature shown in degrees C, else 0."""
    return ZERO_CELSIUS if celsius and field_data.info.temperature else 0.0


def shown_unit(field_data, zero=0.0):
    """Unit of the values shown from `zero` (shown_zero); '' without one."""
    unit = CELSIUS if zero else field_data.info.shown_unit
    return '' if unit == '1' else unit


def is_symmetric(field_data, symmetric=None):
    """Symmetric colour limits about 0: the override, else the field's FieldInfo.signed."""
    return field_data.info.signed if symmetric is None else bool(symmetric)


def color_scale(field_data, values, native, color_range=None, symmetric=None, fixed_low=None, fixed_high=None,
                color_log=False, celsius=False):
    """ColorScale of a field shown as `values` (display_grid; native: its NativeCells, every native cell counts):
    limits of color_range (a replay's [min, max] over every frame) instead of the field's own when given, symmetric
    about 0 per is_symmetric; fixed_low / fixed_high (the user's colour limits) replace either end while low < high
    (else limits_invalid); color_log: log scale when high > 0, starting at the smallest positive value, at least a
    decade below the highest. celsius: an absolute temperature is labelled, and fixed_low / fixed_high are given, in
    degrees C (a log scale stays in K)."""
    limit_values = native.values if native is not None else values
    low, high = color_limits(limit_values if color_range is None else color_range,
                             is_symmetric(field_data, symmetric))
    auto_low, auto_high = low, high
    zero = shown_zero(field_data, celsius and not color_log)
    chosen_low = low if fixed_low is None else float(fixed_low) + zero
    chosen_high = high if fixed_high is None else float(fixed_high) + zero
    invalid = False
    if chosen_low < chosen_high:
        low, high = chosen_low, chosen_high
    elif fixed_low is not None or fixed_high is not None:
        invalid = True
    log_floor = None
    if color_log and high > 0.0:
        if low <= 0.0:   # start at the field's smallest positive value, at least a decade below the highest
            field_values = np.asarray(limit_values, dtype=np.float64)
            positive = field_values[np.isfinite(field_values) & (field_values > 0.0)]
            low = float(positive.min()) if positive.size else high * 1e-6
            low = min(low, high * 0.1)
        log_floor = low
        low, high = math.log10(low), math.log10(high)
    return ColorScale(low, high, log_floor, auto_low, auto_high, invalid, zero)


def color_values(values, log_floor):
    """Image values of field values on the colour scale: as they are, or log10 with values below the log floor (zero,
    negative) at the floor."""
    if log_floor is None:
        return values
    return np.log10(np.maximum(np.asarray(values, dtype=np.float64), log_floor))


def color_indices(values, scale):
    """uint8 colour indices 0..254 of values over [scale.low, scale.high] (log scale applied); 255 = not finite (drawn
    transparent): the browser's image, coloured by a 255-entry lookup table."""
    shown = color_values(values, scale.log_floor)
    finite = np.isfinite(shown)
    # float64 (a user's limits need not be float32 numbers), in place on one copy: a 4 M pixel image per request
    scaled = np.array(shown, dtype=np.float64)
    span = scale.high - scale.low
    with np.errstate(invalid='ignore', over='ignore'):
        scaled -= scale.low
        scaled *= 254.0 / span if span > 0.0 else 0.0
        np.clip(scaled, 0.0, 254.0, out=scaled)
        np.rint(scaled, out=scaled)
        indices = scaled.astype(np.uint8)   # NaN casts to anything: set below
    indices[~finite] = 255
    return indices


def colormap_lut(name, entries=255):
    """(entries, 3) uint8 RGB lookup table of a matplotlib colormap; ValueError for an unknown name."""
    import matplotlib
    try:
        colormap = matplotlib.colormaps[name]
    except KeyError:
        raise ValueError(f'unknown colormap {name!r}') from None
    rgba = colormap(np.linspace(0.0, 1.0, entries))
    return np.ascontiguousarray(np.rint(rgba[:, :3] * 255.0).astype(np.uint8))


def shown_colormap(field_data, colormap=None):
    """Colormap name of the shown field: the override, else FieldInfo.cmap."""
    return colormap or field_data.info.cmap


def dark_field(field_data, colormap=None):
    """True when the shown field's colormap is dark (outlines are then drawn light)."""
    return field_data is not None and shown_colormap(field_data, colormap) in DARK_CMAPS


@dataclass(frozen=True)
class FieldWindow:
    """A canvas view image of a field: extent (x0, x1, y0, y1) [m] and shape (n_x, n_y) of its uniform pixels."""
    extent: tuple
    shape: tuple


def view_window(cells, view_range, view_pixels):
    """FieldWindow of the canvas image of a field's NativeCells (canvas_scene.field_cells) in a view: the visible range
    (view_range (u_lo, u_hi, v_lo, v_hi) [m]) padded by VIEW_MARGIN of the view per side and clipped to the cells, at
    the view's pixel size (view_pixels (n_u, n_v): the view's backing-store pixels over view_range), never finer than
    the cells: along a uniform axis whose cells are wider than a pixel the window snaps to its cells (one image pixel
    per cell), along a graded one a pixel stays at least half the finest visible cell; at most DISPLAY_PIXELS_MAX
    pixels. None when nothing of the field is visible. The ONE size rule of both canvases (base image and zoom)."""
    u_lo, u_hi, v_lo, v_hi = (float(value) for value in view_range)
    n_u, n_v = view_pixels
    if not (n_u >= 1 and n_v >= 1):
        raise ValueError(f'view pixels {view_pixels} must be >= 1 per axis')
    if not (u_hi > u_lo and v_hi > v_lo):   # zoomed in past float resolution
        return None
    x0, x1, y0, y1 = cells.extent
    axes = []
    for edges, centers, uniform, lo, hi, low, high, pixels in (
            (cells.x_edges, cells.x_centers, cells.x_uniform, u_lo, u_hi, x0, x1, n_u),
            (cells.y_edges, cells.y_centers, cells.y_uniform, v_lo, v_hi, y0, y1, n_v)):
        screen = (hi - lo) / pixels
        margin = VIEW_MARGIN * (hi - lo)
        lo, hi = max(low, lo - margin), min(high, hi + margin)
        if not lo < hi:
            return None
        axes.append(_axis_window(edges, centers, uniform, lo, hi, screen))
    (lo_x, hi_x, n_x), (lo_y, hi_y, n_y) = axes
    if n_x * n_y > DISPLAY_PIXELS_MAX:
        shrink = math.sqrt(DISPLAY_PIXELS_MAX / (n_x * n_y))
        n_x, n_y = max(1, int(n_x * shrink)), max(1, int(n_y * shrink))
    return FieldWindow((lo_x, hi_x, lo_y, hi_y), (n_x, n_y))


def _axis_window(edges, centers, uniform, lo, hi, screen):
    """(lo, hi, pixels) of one axis of view_window over [lo, hi] [m] at screen [m] per view pixel."""
    if uniform:
        cell = float(edges[-1] - edges[0]) / (edges.size - 1)
        if screen < cell:   # one pixel per cell, the window on cell edges
            last_cell = edges.size - 2
            first = min(last_cell, max(0, int(np.searchsorted(edges, lo, side='right')) - 1))
            last = min(last_cell, max(first, int(np.searchsorted(edges, hi, side='left')) - 1))
            return float(edges[first]), float(edges[last + 1]), last - first + 1
        pixel = screen
    else:
        pixel = max(screen, 0.5 * finest_cell(centers, lo, hi))
    return lo, hi, max(1, math.ceil((hi - lo) / pixel * (1.0 - 1e-9)))


def view_image(field_data, cells, window):
    """(values (n_x, n_y), DisplayReduction or None) of a FieldWindow: the cells reduced per pixel by
    viz.display_reduce (the cells' mode; a pixel inside one cell: that cell); the reduction is the field's own
    (FieldData.reduction, e.g. the worker's) followed by this image's (field_title shows it)."""
    x0, x1, y0, y1 = window.extent
    u_plan, v_plan = cells.plans(x0, x1, y0, y1, *window.shape)
    values = reduce_to_pixels(cells.values, u_plan, v_plan, cells.mode, cells.signed)
    own = display_data(field_data).reduction   # the cells are its display image's (field_cells)
    reduction = plans_reduction(u_plan, v_plan, cells.mode)
    return values, (reduction if own is None else own.then(reduction))


def time_text(seconds):
    """'1.5 ns' of a time [s] (4 significant digits in the unit of viz.common.time_unit; zero is '0 fs', e.g. a
    stationary study's snapshot '1/1: t = 0 fs'): the ONE time text of the field moments shown (canvas / Results titles,
    snapshot labels, replay rates, the probes' iteration axis)."""
    seconds = float(seconds)
    scale, unit = time_unit(abs(seconds) or 1e-15)
    return f'{seconds / scale:.4g} {unit}'


def moment_text(label, time):
    """GUI text of a field's or snapshot's moment: its label (display_label) unless it is a time label (starts with
    't = ': each renderer writes its own number format, e.g. heat's 't = 2e-06 s') or missing, then
    't = <time_text(time)>' ('t = 2 µs'; a non-finite time keeps the label)."""
    timed = not label or str(label).startswith('t = ')
    if timed and math.isfinite(float(time)):
        return f't = {time_text(time)}'
    return display_label(label) or ''


def field_moment(field_data):
    """moment_text of a shown field's time label; '' / None without one."""
    label = field_data.time_label
    return moment_text(label, field_data.time) if label else label


def reduction_text(reduction):
    """'1 px ≈ 3×3 cells (peak)' of a viz.display_reduce DisplayReduction ('≤' when per_pixel is a bound: graded
    cells, element-mesh nodes); '' for None."""
    if reduction is None:
        return ''
    counts = '×'.join(_count_text(count) for count in reduction.per_pixel)
    return f"1 px {'≈' if reduction.exact else '≤'} {counts} {reduction.unit} ({reduction.mode})"


def _count_text(count):
    """'3' / '2.5': whole counts (within 5 %) and counts from 10 up without decimals."""
    return f'{count:.0f}' if count >= 10.0 or abs(count - round(count)) < 0.05 else f'{count:.1f}'


_DISPLAY_GRID = object()   # field_title's default reduction: the one of canvas_scene.display_grid's image


def field_title(field_data, spec, level_text='', reduction=_DISPLAY_GRID, zero=0.0):
    """'physics: label (unit)  |  time  |  mesh  |  level  |  reduction' title of a shown field (plain text); spec:
    the document's (names the mesh when it has several); level_text: the results' mesh refinement level ('' without);
    reduction: the DisplayReduction of the shown image (a canvas view image's: view_image; default: the display grid's,
    canvas_scene.display_reduction), its reduction_text shown when a pixel shows several cells; zero: shown_zero."""
    info = field_data.info
    unit = shown_unit(field_data, zero)
    unit = f' ({unit})' if unit else ''
    moment = field_moment(field_data)
    moment = f'  |  {moment}' if moment else ''
    mesh_name = field_mesh_name(field_data, spec) if several_meshes(spec) else ''
    mesh_text = f"  |  mesh '{mesh_name}'" if mesh_name else ''
    # mesh refinement: the session's state and last-level snapshots (kept earlier levels are labelled 'level k: ')
    level = (f'  |  {level_text}' if level_text and not str(field_data.time_label or '').startswith('level ')
             else '')
    reduced = reduction_text(display_reduction(field_data) if reduction is _DISPLAY_GRID else reduction)
    reduced = f'  |  {reduced}' if reduced else ''
    return f'{field_data.physics}: {info.label}{unit}{moment}{mesh_text}{level}{reduced}'


def field_readout(field_data, values, extent, native, x, y, zero=0.0):
    """'label = value unit' of the field under (x, y) [m] (native cells: the containing cell), '' outside; a shown
    display image (model.field_data.display_data: peak / mean pixels, no cell values) adds its reduction_text; zero:
    shown_zero."""
    x0, x1, y0, y1 = extent
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return ''
    if native is not None:   # the native cell under the cursor
        ix, iy = native.cell_indices(x, y)
        value = native.values[int(ix), int(iy)]
    else:
        n_x, n_y = values.shape
        value = values[min(int((x - x0) / (x1 - x0) * n_x), n_x - 1), min(int((y - y0) / (y1 - y0) * n_y), n_y - 1)]
    info = field_data.info
    unit = shown_unit(field_data, zero)
    unit = f' {unit}' if unit else ''
    reduction = display_data(field_data).reduction
    reduced = f'  ({reduction_text(reduction)})' if reduction is not None and reduction.mode in DISPLAY_REDUCTIONS else ''
    return f'{info.label} = {float(value) - zero:.4g}{unit}{reduced}'


# ---- colour bar ticks ----
def uniform_tick_strings(values, scale, spacing):
    """Colour-bar tick labels in one format: all fixed-point, or all scientific with the largest tick's exponent."""
    scaled = [value * scale for value in values]
    largest = max((abs(value) for value in scaled), default=0.0)
    step = abs(spacing * scale)
    if largest == 0.0 or step == 0.0:
        return [f'{value:g}' for value in scaled]
    if 1e-3 <= largest < 1e4:
        exponent = 0
    else:
        exponent = math.floor(math.log10(largest))
    unit = 10.0 ** exponent
    places = tick_places(step / unit)
    suffix = f'e{exponent}' if exponent else ''
    # a float-noise zero tick reads '0', not '-0.0e-5'
    return ['0' if abs(value) < 1e-6 * step else f'{value / unit:.{places}f}{suffix}' for value in scaled]


def log_tick_strings(values, scale):
    """Log-axis labels (values = log10 view coordinates) always as 10ⁿ or m·10ⁿ (never 0.01 beside 10⁻⁶)."""
    labels, shift = [], math.log10(scale)
    for exponent in values:   # split in log space: 10 ** exponent over/underflows past 1e308 / 1e-324
        total = float(exponent) + shift
        power = math.floor(total)
        mantissa = round(10.0 ** (total - power))
        if mantissa >= 10:
            mantissa, power = 1, power + 1
        superscript = str(abs(power)).translate(_SUPERSCRIPT_DIGITS)
        decade = '10' + ('⁻' if power < 0 else '') + superscript
        labels.append(decade if mantissa == 1 else f'{mantissa}·{decade}')
    return labels


def _nice_step(span, count):
    raw = span / max(count, 1)
    power = 10.0 ** math.floor(math.log10(raw))
    return next(factor for factor in (1.0, 2.0, 5.0, 10.0) if factor * power >= raw) * power


def colorbar_ticks(low, high, log=False, count=COLORBAR_TICKS, step=0.0, zero=0.0):
    """[(position on the colour scale, text)] of about `count` round ticks over [low, high] (log: log10 values, ticks
    at whole decades when there are enough of them), texts by uniform_tick_strings / log_tick_strings. Linear: at
    multiples of step when given (automatic above MAX_FIXED_TICKS of them), labelled from zero (shown_zero)."""
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return []
    if log:
        step = _nice_step(high - low, count)
        step, zero = max(1.0, round(step)) if high - low >= 2.0 else step, 0.0
    elif not (step > 0.0 and high - low <= MAX_FIXED_TICKS * step):
        step = _nice_step(high - low, count)
    first = math.ceil((low - zero) / step - 1e-9)
    positions = [index * step for index in range(first, math.floor((high - zero) / step + 1e-9) + 1)]
    texts = log_tick_strings(positions, 1.0) if log else uniform_tick_strings(positions, 1.0, step)
    return [(position + zero, text) for position, text in zip(positions, texts)]
