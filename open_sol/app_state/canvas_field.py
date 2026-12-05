"""Field image of the model canvas, shared by both GUIs (Qt `gui.canvas_field_image`, browser `web.scene_api`): the
colour scale of a shown FieldData (symmetric limits, a replay's fixed range, the user's colour limits, log scale), its
image values, the zoomed detail image of the native cells, the title (with the display reduction), the hover readout
and the colour bar tick texts. numpy only; the display grid itself is `canvas_scene.display_grid`."""
import math
from dataclasses import dataclass

import numpy as np

from ..viz.common import color_limits, time_unit
from ..viz.visualization import DARK_CMAPS
from .canvas_scene import DISPLAY_PIXELS_MAX, display_reduction
from .form_text import display_label
from .mesh_texts import field_mesh_name, several_meshes

DETAIL_MARGIN = 0.25           # detail image: the visible range padded by this fraction of the view per side
DETAIL_DELAY_MS = 60           # zoom / pan settle time before the detail image is resampled (front ends wait this)
COLORBAR_TICKS = 6             # about this many colour bar ticks (browser; Qt's axis picks its own)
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
    own limits (auto_low / auto_high: the Figure box shows them) and whether the user's limits were refused."""
    low: float
    high: float
    log_floor: float | None
    auto_low: float
    auto_high: float
    limits_invalid: bool = False

    @property
    def log(self):
        return self.log_floor is not None


def is_symmetric(field_data, symmetric=None):
    """Symmetric colour limits about 0: the override, else the field's FieldInfo.signed."""
    return field_data.info.signed if symmetric is None else bool(symmetric)


def color_scale(field_data, values, native, color_range=None, symmetric=None, fixed_low=None, fixed_high=None,
                color_log=False):
    """ColorScale of a field shown as `values` (display_grid; native: its NativeCells, every native cell counts):
    limits of color_range (a replay's [min, max] over every frame) instead of the field's own when given, symmetric
    about 0 per is_symmetric; fixed_low / fixed_high (the user's colour limits) replace either end while low < high
    (else limits_invalid); color_log: log scale when high > 0, starting at the smallest positive value, at least a
    decade below the highest."""
    limit_values = native.values if native is not None else values
    low, high = color_limits(limit_values if color_range is None else color_range,
                             is_symmetric(field_data, symmetric))
    auto_low, auto_high = low, high
    chosen_low = low if fixed_low is None else float(fixed_low)
    chosen_high = high if fixed_high is None else float(fixed_high)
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
    return ColorScale(low, high, log_floor, auto_low, auto_high, invalid)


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


def detail_window(values, extent, native, view_range, screen_pixel):
    """Field shown with NativeCells (native; values / extent: its display grid): (lo_x, hi_x, lo_y, hi_y, n_x, n_y)
    of the native cells reduced (NativeCells.resample) onto the visible range (view_range (u_lo, u_hi, v_lo, v_hi)
    [m], padded by DETAIL_MARGIN) at the coarser of half the finest visible cell and a screen pixel (screen_pixel (x, y) [m] per
    physical pixel), at most DISPLAY_PIXELS_MAX; None (no detail image) where the whole-window image already resolves
    the visible cells or nothing of the field is visible."""
    if native is None:
        return None
    x0, x1, y0, y1 = extent
    u_lo, u_hi, v_lo, v_hi = view_range
    lo_x, hi_x, lo_y, hi_y = max(x0, u_lo), min(x1, u_hi), max(y0, v_lo), min(y1, v_hi)
    if lo_x >= hi_x or lo_y >= hi_y:
        return None
    screen_x, screen_y = screen_pixel
    base_x, base_y = (x1 - x0) / values.shape[0], (y1 - y0) / values.shape[1]
    pixel_x = min(base_x, max(0.5 * finest_cell(native.x_centers, lo_x, hi_x), screen_x))
    pixel_y = min(base_y, max(0.5 * finest_cell(native.y_centers, lo_y, hi_y), screen_y))
    if pixel_x >= base_x and pixel_y >= base_y:   # the whole-window image resolves this range already
        return None
    margin_x, margin_y = DETAIL_MARGIN * (u_hi - u_lo), DETAIL_MARGIN * (v_hi - v_lo)
    lo_x, hi_x = max(x0, lo_x - margin_x), min(x1, hi_x + margin_x)
    lo_y, hi_y = max(y0, lo_y - margin_y), min(y1, hi_y + margin_y)
    n_x, n_y = max(1, math.ceil((hi_x - lo_x) / pixel_x)), max(1, math.ceil((hi_y - lo_y) / pixel_y))
    shrink = math.sqrt(min(1.0, DISPLAY_PIXELS_MAX / (n_x * n_y)))
    return lo_x, hi_x, lo_y, hi_y, max(1, int(n_x * shrink)), max(1, int(n_y * shrink))


def time_text(seconds):
    """'1.5 ns' of a time [s] (4 significant digits in the unit of viz.common.time_unit; zero is '0 fs', main's Qt
    text, e.g. a stationary study's snapshot '1/1: t = 0 fs'): the ONE time text of the GUIs' field moments (canvas /
    Results titles, snapshot labels, replay rates, the probes' iteration axis)."""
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
    """'1 px ≈ 3×3 cells (peak)' of a model.display_reduce DisplayReduction ('≤' when per_pixel is a bound: graded
    cells, element-mesh nodes); '' for None."""
    if reduction is None:
        return ''
    counts = '×'.join(_count_text(count) for count in reduction.per_pixel)
    return f"1 px {'≈' if reduction.exact else '≤'} {counts} {reduction.unit} ({reduction.mode})"


def _count_text(count):
    """'3' / '2.5': whole counts (within 5 %) and counts from 10 up without decimals."""
    return f'{count:.0f}' if count >= 10.0 or abs(count - round(count)) < 0.05 else f'{count:.1f}'


def field_title(field_data, spec, level_text=''):
    """'physics: label (unit)  |  time  |  mesh  |  level  |  reduction' title of a shown field (plain text); spec:
    the document's (names the mesh when it has several); level_text: the results' mesh refinement level ('' without);
    reduction: the reduction_text of the shown image (canvas_scene.display_reduction) when a pixel shows several
    cells."""
    info = field_data.info
    unit = f' ({info.unit})' if info.unit and info.unit != '1' else ''
    moment = field_moment(field_data)
    moment = f'  |  {moment}' if moment else ''
    mesh_name = field_mesh_name(field_data, spec) if several_meshes(spec) else ''
    mesh_text = f"  |  mesh '{mesh_name}'" if mesh_name else ''
    # mesh refinement: the session's state and last-level snapshots (kept earlier levels are labelled 'level k: ')
    level = (f'  |  {level_text}' if level_text and not str(field_data.time_label or '').startswith('level ')
             else '')
    reduced = reduction_text(display_reduction(field_data))
    reduced = f'  |  {reduced}' if reduced else ''
    return f'{field_data.physics}: {info.label}{unit}{moment}{mesh_text}{level}{reduced}'


def field_readout(field_data, values, extent, native, x, y):
    """'label = value unit' of the field under (x, y) [m] (native cells: the containing cell), '' outside."""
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
    unit = f' {info.unit}' if info.unit and info.unit != '1' else ''
    return f'{info.label} = {float(value):.4g}{unit}'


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
    places = max(0, math.ceil(-math.log10(step / unit) - 1e-9))
    suffix = f'e{exponent}' if exponent else ''
    # a float-noise zero tick reads '0', not '-0.0e-5'
    return ['0' if abs(value) < 1e-6 * step else f'{value / unit:.{places}f}{suffix}' for value in scaled]


def log_tick_strings(values, scale):
    """Log-axis labels (values = log10 view coordinates) always as 10ⁿ or m·10ⁿ; pyqtgraph's own mixes 0.01 with
    10⁻⁶."""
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


def colorbar_ticks(low, high, log=False, count=COLORBAR_TICKS):
    """[(position on the colour scale, text)] of about `count` round ticks over [low, high] (log: log10 values, ticks
    at whole decades when there are enough of them), texts by uniform_tick_strings / log_tick_strings."""
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return []
    step = _nice_step(high - low, count)
    if log:
        step = max(1.0, round(step)) if high - low >= 2.0 else step
    first = math.ceil(low / step - 1e-9)
    positions = [index * step for index in range(first, math.floor(high / step + 1e-9) + 1)]
    texts = log_tick_strings(positions, 1.0) if log else uniform_tick_strings(positions, 1.0, step)
    return list(zip(positions, texts))
