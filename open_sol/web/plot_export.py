"""Export plot of the browser's curve plots (static/plot.js): POST /api/plot/export writes the figure as the screen
drew it (WYSIWYG) through viz.curve_figure.save_curve_figure.

Request {view_state: plot.viewState(), series: [{name, x, y}] (the data of the view_state series; matched by
position when the names line up, else by unique name; x / y binary as plot.js OSPlot.encodeArray {$base64, dtype}
(little-endian float64 / float32), a stored array reference {'$array': id} or a JSON list), path, format ('pdf' | 'svg' | 'eps' | 'png'; '' = the path's
suffix), style: optional PlotStyle fields over the ones the screen used}; reply {ok, path}. Unknown keys, a
missing series, a right-axis series or a bad path raise ValueError (400).
GET /api/plot/controls: the settings box tables and PlotStyle defaults (app_state.plot_style_form.controls_definitions;
plot.js OSPlot.load)."""
import base64
import binascii
import math
import os

import numpy as np

from ..app_state.canvas_field import color_scale, color_values, colorbar_ticks, colormap_lut
from ..app_state.plot_style_form import MAX_FIXED_TICKS, controls_definitions
from ..app_state.results_plots import axis_tick_strings
from ..viz.curve_figure import (LEGEND_LOCATIONS, SCALE_BAR_LOCATIONS, TICK_DIRECTIONS, AxesData, AxisTicks,
                                ColorbarData, CurveData, ImageLayer, PlotStyle, SceneData, save_curve_figure)
from .jsonify import ARRAY_KEY

CSS_PX_PER_INCH = 96.0                 # plot.js sizes are CSS px
PX_PER_PT = CSS_PX_PER_INCH / 72.0     # plot.js widths / marker sizes are px, CurveData's pt
FORMATS = ('pdf', 'svg', 'eps', 'png')
# plot.js dash -> matplotlib line style ('' = no line), plot.js symbol -> matplotlib marker
_LINE_STYLES = {'solid': '-', 'dash': '--', 'dot': ':', 'dashdot': '-.',
                'dashdotdot': (0, (3.7, 1.6, 0.6, 1.6, 0.6, 1.6)), 'none': ''}
_MARKERS = {'': '', 'o': 'o', 's': 's', 't': 'v', 't1': '^', 't2': '>', 't3': '<', 'd': 'd', '+': 'P', 'x': 'X',
            'star': '*'}
_BASE64_DTYPES = {'float64': '<f8', 'float32': '<f4'}
_REQUEST_KEYS = {'view_state', 'series', 'path', 'format', 'style'}
_VIEW_KEYS = {'xrange', 'yrange', 'y2range', 'xlog', 'ylog', 'series', 'labels', 'scales', 'ticks', 'size', 'legend',
              'style'}
_VIEW_SERIES_KEYS = {'name', 'label', 'color', 'width', 'dash', 'marker', 'markerSize', 'axis', 'visible'}
_DATA_KEYS = {'name', 'x', 'y'}
_TICK_KEYS = {'major', 'major_labels', 'minor', 'minor_labels', 'step', 'minor_steps'}
_AXIS_PART_KEYS = {'labels': {'x', 'y', 'y2', 'title'}, 'scales': {'x', 'y', 'y2'}, 'ticks': {'x', 'y', 'y2'}}
_STYLE_DEFAULTS = PlotStyle().to_dict()


def register(app):
    app.route('POST', '/api/plot/export', export)
    app.route('GET', '/api/plot/controls', controls)


def controls(app, req):
    """The settings box definitions and PlotStyle defaults (app_state.plot_style_form; plot.js OSPlot.load)."""
    return controls_definitions()


def export(app, req):
    body = req.json
    _check_keys(body, _REQUEST_KEYS, 'request', required={'view_state', 'series', 'path'})
    view = body['view_state']
    _check_keys(view, _VIEW_KEYS, 'view_state', required=_VIEW_KEYS - {'y2range'})
    path = export_path(body['path'], body.get('format') or '')
    labels, scales, ticks = view['labels'], view['scales'], view['ticks']
    for what, part in (('labels', labels), ('scales', scales), ('ticks', ticks)):
        _check_keys(part, _AXIS_PART_KEYS[what], f'view_state.{what}')
    style = _style(view['style'], body.get('style') or {}, view['legend'], labels.get('title', ''))
    curves = _curves(view['series'], body['series'], app.arrays)
    axes = AxesData(x_label=str(labels.get('x', '')), y_label=str(labels.get('y', '')),
                    x_log=_bool(view['xlog'], 'xlog'), y_log=_bool(view['ylog'], 'ylog'),
                    x_range=_range(view['xrange'], 'xrange'), y_range=_range(view['yrange'], 'yrange'),
                    x_scale=_positive(scales.get('x', 1.0), 'scales.x'),
                    y_scale=_positive(scales.get('y', 1.0), 'scales.y'),
                    x_ticks=drawn_axis_ticks(ticks.get('x'), 'x', scales.get('x', 1.0), view['xlog']),
                    y_ticks=drawn_axis_ticks(ticks.get('y'), 'y', scales.get('y', 1.0), view['ylog']))
    size = view['size']
    _check_keys(size, {'width', 'height'}, 'view_state.size', required={'width', 'height'})
    width, height = _positive(size['width'], 'size.width'), _positive(size['height'], 'size.height')
    try:
        save_curve_figure(path, curves, axes, style, (width / CSS_PX_PER_INCH, height / CSS_PX_PER_INCH))
    except OSError as exc:   # the user's path: unwritable folder, full disk
        raise ValueError(f'cannot write {path}: {exc}') from exc
    return {'ok': True, 'path': path}


def _check_keys(data, allowed, what, required=()):
    if not isinstance(data, dict):
        raise ValueError(f'{what} must be an object')
    unknown = set(data) - set(allowed)
    if unknown:
        raise ValueError(f'unknown {what} keys: {sorted(unknown)}')
    missing = set(required) - set(data)
    if missing:
        raise ValueError(f'{what} misses {sorted(missing)}')


def export_path(path, file_format):
    """Absolute path of an export file (user folder expanded; the format's suffix added when it has none); the suffix
    must be the format's (one of FORMATS) and the folder must exist (ValueError otherwise). Also scene_export's."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError('path must be a file path')
    path = os.path.abspath(os.path.expanduser(path.strip()))
    suffix = os.path.splitext(path)[1].lower().lstrip('.')
    if not file_format:
        file_format = suffix
    if file_format not in FORMATS:
        raise ValueError(f'format must be one of {FORMATS}, not {file_format!r}')
    if not suffix:
        path = f'{path}.{file_format}'
    elif suffix != file_format:
        raise ValueError(f'the path ends in .{suffix} but the format is {file_format}')
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise ValueError(f'folder {folder} does not exist')
    return path


def _style(screen_style, overrides, legend, title):
    """PlotStyle of its defaults <- the fields the screen drew with <- the request's; a 'best' legend goes where the
    screen put it (plot.js picks the corner), a hidden one stays hidden; the plot title unless the style has one."""
    values = {}
    for what, source in (('view_state.style', screen_style), ('style', overrides)):
        _check_keys(source, _STYLE_DEFAULTS, what)
        for key, value in source.items():
            default = _STYLE_DEFAULTS[key]
            accepted = (float, int) if isinstance(default, float) else type(default)
            if isinstance(value, bool) != isinstance(default, bool) or not isinstance(value, accepted):
                raise ValueError(f'{what}.{key} must be a {type(default).__name__}, not {value!r}')
            values[key] = type(default)(value)
    style = PlotStyle(**values)
    for key, choices in (('tick_direction', TICK_DIRECTIONS), ('legend_location', LEGEND_LOCATIONS),
                         ('scale_bar_location', SCALE_BAR_LOCATIONS)):
        if getattr(style, key) not in choices:
            raise ValueError(f'style.{key} must be one of {choices}')
    if legend == 'none':
        style.legend_location = 'none'
    elif style.legend_location == 'best':
        style.legend_location = legend
    if not style.title and title:
        style.title = str(title)
    return style


def _curves(view_series, data_series, arrays):
    """CurveData of the visible view_state series with their data (widths px -> pt; legend text = label, else
    the name)."""
    if not isinstance(view_series, list) or not isinstance(data_series, list):
        raise ValueError('view_state.series and series must be lists')
    for entry in view_series:
        _check_keys(entry, _VIEW_SERIES_KEYS, 'view_state series', required=_VIEW_SERIES_KEYS - {'label'})
    for entry in data_series:
        _check_keys(entry, _DATA_KEYS, 'series', required=_DATA_KEYS)
    names = [entry['name'] for entry in view_series]
    data_names = [entry['name'] for entry in data_series]
    by_position = names == data_names
    if not by_position and len(set(data_names)) != len(data_names):
        raise ValueError('series names differ from view_state.series and are not unique: send them in its order')
    data_by_name = {entry['name']: entry for entry in data_series}
    curves = []
    for index, entry in enumerate(view_series):
        if not entry['visible']:
            continue
        name = entry['name']
        if entry['axis'] != 'left':
            raise ValueError(f'series {name!r} is on the right axis: the export draws one y axis (hide it first)')
        data = data_series[index] if by_position else data_by_name.get(name)
        if data is None:
            raise ValueError(f'no data for the visible series {name!r}')
        x, y = _array(data['x'], name, 'x', arrays), _array(data['y'], name, 'y', arrays)
        if x.shape != y.shape:
            raise ValueError(f'series {name!r}: x has {x.size} values, y {y.size}')
        if entry['dash'] not in _LINE_STYLES or entry['marker'] not in _MARKERS:
            raise ValueError(f'series {name!r}: unknown dash {entry["dash"]!r} or marker {entry["marker"]!r}')
        if not x.size:
            continue
        label = entry.get('label', name)
        curves.append(CurveData(x=x, y=y, label=str(label) if label else None, color=str(entry['color']),
                                line_style=_LINE_STYLES[entry['dash']], marker=_MARKERS[entry['marker']],
                                marker_color=str(entry['color']) if entry['marker'] else '',
                                line_width=_positive(entry['width'], f'{name} width') / PX_PER_PT,
                                marker_size=_positive(entry['markerSize'], f'{name} markerSize') / PX_PER_PT))
    return curves


def _array(values, name, axis, arrays):
    """1-D float64 array of series data: {$base64, dtype} bytes, a stored {'$array': id} or a JSON list (null = NaN:
    JSON.stringify writes NaN as null)."""
    if isinstance(values, dict):
        if '$base64' in values:
            dtype = _BASE64_DTYPES.get(values.get('dtype'))
            if dtype is None or set(values) != {'$base64', 'dtype'}:
                raise ValueError(f'series {name!r} {axis}: binary data needs {{$base64, dtype: float64 | float32}}')
            try:
                raw = base64.b64decode(values['$base64'], validate=True)
            except (binascii.Error, TypeError) as exc:
                raise ValueError(f'series {name!r} {axis}: not base64 ({exc})') from exc
            if len(raw) % np.dtype(dtype).itemsize:
                raise ValueError(f'series {name!r} {axis}: {len(raw)} bytes are no whole number of {dtype}')
            return np.frombuffer(raw, dtype=dtype).astype(np.float64)
        if ARRAY_KEY in values:
            stored = arrays.get(str(values[ARRAY_KEY]))
            if stored is None:
                raise ValueError(f'series {name!r} {axis}: array {values[ARRAY_KEY]} is no longer held (redraw)')
            return np.asarray(stored, dtype=np.float64).reshape(-1)
        raise ValueError(f'series {name!r} {axis}: unknown data object (keys {sorted(values)})')
    if not isinstance(values, list):
        raise ValueError(f'series {name!r} {axis} must be a list or binary data')
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        try:
            return np.asarray([math.nan if value is None else float(value) for value in values], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'series {name!r} {axis}: {exc}') from exc


def drawn_axis_ticks(data, axis, scale, log):
    """AxisTicks of a drawn axis (plot.js `tickJson`; also scene_export's, for the canvas axes) with the Python tick
    texts (results_plots.axis_tick_strings, each tick at the step of its level: `step` for the major ticks,
    `minor_steps` per minor tick) where plot.js drew a label; a drawn label that differs from the Python rule raises
    (plot.js mirrors that rule)."""
    if data is None:
        return None
    _check_keys(data, _TICK_KEYS, f'view_state.ticks.{axis}', required=_TICK_KEYS)
    if (len(data['major']) != len(data['major_labels']) or len(data['minor']) != len(data['minor_labels'])
            or len(data['minor']) != len(data['minor_steps'])):
        raise ValueError(f'view_state.ticks.{axis}: tick, label and step counts differ')
    levels = []
    for values, drawn, steps in ((data['major'], data['major_labels'], [data['step']] * len(data['major'])),
                                 (data['minor'], data['minor_labels'], data['minor_steps'])):
        values = [float(value) for value in values]
        labels = []
        for value, label, step in zip(values, map(str, drawn), steps):
            if not label:
                labels.append('')
                continue
            view_value = math.log10(value) if log else value
            text = axis_tick_strings([view_value], 1.0 if log else float(scale), float(step), log)[0]
            if label != text:
                raise ValueError(f'view_state.ticks.{axis}: plot.js drew {label!r} at {value!r}, the Python tick rule '
                                 f'gives {text!r} (static/plot.js and app_state.results_plots.axis_tick_strings '
                                 'must agree)')
            labels.append(text)
        levels.append((tuple(values), tuple(labels)))
    (major, major_labels), (minor, minor_labels) = levels
    return AxisTicks(major=major, major_labels=major_labels, minor=minor, minor_labels=minor_labels)


def _range(value, what):
    if not (isinstance(value, list) and len(value) == 2):
        raise ValueError(f'view_state.{what} must be [min, max]')
    low, high = float(value[0]), float(value[1])
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f'view_state.{what} {value} is not a finite increasing range')
    return low, high


def _positive(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f'{what} must be a positive number, not {value!r}')
    return float(value)


def _bool(value, what):
    if not isinstance(value, bool):
        raise ValueError(f'view_state.{what} must be true or false')
    return value


# ---- field map figure (results.js Field tab: Export figure) ----
FIELD_FIGURE_SIZE = (640.0, 480.0)   # CSS px when the browser sends no view size


def field_colorbar(cmap, scale, step=0.0):
    """ColorbarData of a field shown in the colormap cmap over a canvas_field.ColorScale, with the canvas' ticks
    (linear values; a log scale: spaced in log10; step: PlotStyle.colorbar_step)."""
    lut = colormap_lut(cmap).astype(np.float64) / 255.0
    ticks = colorbar_ticks(scale.low, scale.high, scale.log, step=step, zero=scale.zero)
    positions = tuple(10.0 ** position if scale.log else position for position, _ in ticks)
    low, high = (10.0 ** scale.low, 10.0 ** scale.high) if scale.log else (scale.low, scale.high)
    return ColorbarData(lut=np.column_stack((lut, np.ones(len(lut)))), low=float(low), high=float(high), log=scale.log,
                        ticks=AxisTicks(major=positions, major_labels=tuple(text for _, text in ticks)))


def _limited(entry, low, high):
    """(low, high) [m] (None: no extent) of a drawn field's axis with the limits of its PlotStyle.axis_view entry; limits beyond the field
    (typed for another model) are not used, as on the canvas."""
    if not low < high:   # a 1D field has no second axis
        return None
    bottom = low if not entry or entry[0] is None else entry[0]
    top = high if not entry or entry[1] is None else entry[1]
    return (bottom, top) if bottom < top and bottom < high and top > low else (low, high)


def _stepped_ticks(value_range, entry, scale):
    """AxisTicks at the tick step [m] of a PlotStyle.axis_view entry, None (automatic) without one or with more than
    MAX_FIXED_TICKS of them."""
    step = entry[2] if entry and value_range else None
    if not step:
        return None
    low, high = value_range
    if high - low > MAX_FIXED_TICKS * step:
        return None
    first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
    major = tuple(index * step for index in range(first, last + 1))
    return AxisTicks(major=major, major_labels=tuple(axis_tick_strings(major, scale, step)))


def _save_line_figure(app, path, line, info, title, view, fixed_low, fixed_high, log):
    """save_field_figure of a field on one row of cells (viz.common.FieldLine): the colour limits and the log scale are
    those of the value axis."""
    from ..viz.common import CELSIUS, ZERO_CELSIUS, length_unit
    style = app.app_settings.plot_style('canvas_plot_style')
    metres, unit = length_unit(line.ends[1] - line.ends[0]) if line.unit == 'm' else (1.0, line.unit)
    values, value_unit = np.asarray(line.values, dtype=np.float64), info.shown_unit
    if info.temperature and style.temperature_unit == 'C' and not log:
        values, value_unit = values - ZERO_CELSIUS, CELSIUS
    if log:
        values = np.where(values > 0.0, values, np.nan)
    shown = values[np.isfinite(values)]
    value_range = None
    if shown.size and (fixed_low is not None or fixed_high is not None):
        value_range = (float(shown.min()) if fixed_low is None or log and fixed_low <= 0.0 else fixed_low,
                       float(shown.max()) if fixed_high is None else fixed_high)
        if not value_range[0] < value_range[1]:
            raise ValueError(f'the limits of the values must rise, got {value_range}')
    along = _limited(style.axis_view.get(line.axis), *line.ends)
    axes = AxesData(x_label=f'{line.axis} ({unit})',
                    y_label=f'{info.label} ({value_unit})' if value_unit not in ('', '1') else info.label,
                    y_log=bool(log and shown.size), x_range=along, y_range=value_range, x_scale=1.0 / metres,
                    x_ticks=_stepped_ticks(along, style.axis_view.get(line.axis), 1.0 / metres))
    if not style.title:
        style.title = title
    size = [_positive(view.get(key, default), f'view.{key}') / CSS_PX_PER_INCH
            for key, default in zip(('width', 'height'), FIELD_FIGURE_SIZE)]
    try:
        save_curve_figure(path, [CurveData(line.centres, values, None, '#2166AC')], axes, style, tuple(size))
    except OSError as exc:
        raise ValueError(f'cannot write {path}: {exc}') from exc


def save_field_figure(app, path, field, title, cmap, levels, view, fixed_low=None, fixed_high=None, color_log=False):
    """Write a field map in the colours of the canvas: its display image coloured by cmap over levels [low, high] (the
    field's own or a replay's fixed limits) with the Figure box's colour limits and log scale on top (canvas_field
    .color_scale, as the canvas), the colour bar, equal aspect, the shown view range (view: {xrange, yrange, width,
    height} in m / CSS px; missing: the style's axis limits, else the whole field) and the canvas plot style
    (app_settings 'canvas_plot_style': tick steps, temperature unit). On one row of cells: the curve of the values."""
    from ..app_state.canvas_scene import display_grid
    from ..viz.common import field_line, length_unit
    line = field_line(field)
    if line is not None:
        _save_line_figure(app, path, line, field.info, title, view, fixed_low, fixed_high, color_log)
        return
    values, extent, native = display_grid(field)
    if not levels[1] > levels[0]:
        raise ValueError(f'colour limits must rise, got {levels}')
    style = app.app_settings.plot_style('canvas_plot_style')
    scale = color_scale(field, values, native, color_range=levels, symmetric=False, fixed_low=fixed_low,
                        fixed_high=fixed_high, color_log=color_log, celsius=style.temperature_unit == 'C')
    colorbar = field_colorbar(cmap, scale, style.colorbar_step)
    lut, low, high = colorbar.lut, scale.low, scale.high
    scaled = np.clip((color_values(np.asarray(values, dtype=np.float64), scale.log_floor) - low) / (high - low), 0.0,
                     1.0)
    index = np.round(np.nan_to_num(scaled) * (len(lut) - 1)).astype(np.intp)
    rgba = lut[index.T]                       # rows from the lowest v up: [v, u, 4]
    rgba[~np.isfinite(np.asarray(values).T)] = 0.0
    x0, x1, y0, y1 = extent
    metres, unit = length_unit(max(abs(x1 - x0), abs(y1 - y0)) or 1e-6)
    u_name, v_name = (str(axis) for axis in field.axes)
    x_range, y_range = (_range(view[key], key) if view.get(key) is not None else
                        _limited(style.axis_view.get(name), min(ends), max(ends))
                        for key, name, ends in (('xrange', u_name, (x0, x1)), ('yrange', v_name, (y0, y1))))
    axes = AxesData(x_label=f'{u_name} ({unit})', y_label=f'{v_name} ({unit})',
                    x_range=x_range, y_range=y_range, x_scale=1.0 / metres, y_scale=1.0 / metres,
                    x_ticks=_stepped_ticks(x_range, style.axis_view.get(u_name), 1.0 / metres),
                    y_ticks=_stepped_ticks(y_range, style.axis_view.get(v_name), 1.0 / metres))
    if not style.title:
        style.title = title
    width = _positive(view.get('width', FIELD_FIGURE_SIZE[0]), 'view.width')
    height = _positive(view.get('height', FIELD_FIGURE_SIZE[1]), 'view.height')
    scene = SceneData(images=(ImageLayer(rgba=rgba, extent=(x0, x1, y0, y1)),),
                      colorbar=colorbar, equal_aspect=True)
    try:
        save_curve_figure(path, [], axes, style, (width / CSS_PX_PER_INCH, height / CSS_PX_PER_INCH), scene)
    except OSError as exc:
        raise ValueError(f'cannot write {path}: {exc}') from exc
