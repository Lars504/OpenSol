"""PNG report figures of fields and feature-result dicts (pyplot-free Figures); ASCII text, never prints."""
import math
import re
from pathlib import Path

import numpy as np

from ..core.wavelengths import wavelength_label
from .common import color_limits, length_unit, nearly_uniform, normalised_db, plane_text, time_unit
from .visualization import (_STYLE, WAVELENGTH_UNIT, _ascii_unit, _blank, _contour_color, _draw_far_field_panel,
                            _draw_flux_panel, _draw_map, _draw_timeseries, _extent_length_unit, _new_figure, _with_unit,
                            dft_map_edges, field_data_axes, field_data_edges)

# result kind -> figure size (inches); xy: one unit panel (+3 inches per further panel); table: minimum (rows add height)
_RESULT_FIGURE_SIZES = {'timeseries': (10, 4), 'flux_spectrum': (9, 4), 'dft_fields': _STYLE['figsize_single'],
                        'far_field': (8, 6.5), 'xy': (9, 4), 'table': (10, 1.5)}
_MAX_FAR_FIELD_CURVES = 6
_MAX_TABLE_FIGURE_ROWS = 30
_MOST_INSIDE = 6              # curves: the legend of more goes beside the panel, not over it
# ASCII SI prefixes by power of ten; only units in _PREFIXABLE_UNITS get one (kg, rad, ppm, K, dB, ... keep scale 1)
_SI_PREFIXES = {-24: 'y', -21: 'z', -18: 'a', -15: 'f', -12: 'p', -9: 'n', -6: 'u', -3: 'm', 0: '', 3: 'k', 6: 'M',
                9: 'G', 12: 'T', 15: 'P', 18: 'E', 21: 'Z', 24: 'Y'}
_PREFIXABLE_UNITS = frozenset({'Hz', 'W', 'V', 'A', 'J', 'N', 'Pa', 'F', 'S', 'C', 'T', 'Wb', 'H', 'eV', 'Ohm', 'ohm'})
_UNLABELLED = re.compile(r'_child\d+|')   # matplotlib's default label of an unlabelled line (or none)


VECTOR_STYLES = ('streamlines', 'arrows')
STREAMLINE_SIDE = 120   # uniform resampling samples along the longer side for streamplot (field_viewer._uniform_flow)
ARROW_SIDE = 28         # arrows along the longer side


def _draw_vectors(ax, vectors, extent, scale, style, color):
    """In-plane vectors (field_viewer.ViewerVectors over the map's extent [m]) as matplotlib streamlines (line width
    with the local magnitude, arrows along them) or quiver arrows (length with the magnitude, the largest one cell
    long) over the map axes in the length unit scale; the vectors are first resampled on a uniform grid by the
    field viewer's flow rule (`_uniform_flow`: cell means of the source samples, NaN = no flow), so the page's flow
    arrows and the figure follow the same field."""
    from .field_viewer import _uniform_flow
    if style not in VECTOR_STYLES:
        raise ValueError(f'vector style must be one of {VECTOR_STYLES}, got {style!r}')
    u0, u1, v0, v1 = (float(edge) for edge in extent)
    side = STREAMLINE_SIDE if style == 'streamlines' else ARROW_SIDE
    width, height = u1 - u0, v1 - v0
    if not (width > 0.0 and height > 0.0):
        raise ValueError(f'vectors need a map extent with area, got {extent}')
    short = max(2, int(round(side * min(width, height) / max(width, height))))
    shape = (side, short) if width >= height else (short, side)
    grid = _uniform_flow(vectors, (u0, u1, v0, v1), shape)
    gu, gv = shape
    u = (u0 + (np.arange(gu) + 0.5) * width / gu) / scale
    v = (v0 + (np.arange(gv) + 0.5) * height / gv) / scale
    x_part, y_part = grid[..., 0].T, grid[..., 1].T   # (gv, gu): rows along v for matplotlib
    magnitude = np.hypot(x_part, y_part)
    finite = np.isfinite(magnitude)
    peak = float(np.max(magnitude[finite])) if finite.any() else 0.0
    if peak <= 0.0:
        return False
    if style == 'streamlines':
        x_masked = np.ma.masked_invalid(x_part)
        y_masked = np.ma.masked_invalid(y_part)
        widths = 0.4 + 1.6 * np.nan_to_num(magnitude / peak)
        ax.streamplot(u, v, x_masked, y_masked, density=1.4, color=color, linewidth=widths, arrowsize=0.8,
                      broken_streamlines=True)
    else:
        cell = max(width / gu, height / gv) / scale
        ax.quiver(u, v, np.where(finite, x_part, np.nan), np.where(finite, y_part, np.nan), color=color,
                  angles='xy', scale_units='xy', scale=peak / cell, width=0.003, pivot='middle')
    ax.set_xlim(u0 / scale, u1 / scale)
    ax.set_ylim(v0 / scale, v1 / scale)
    return True


def save_field_figure(field_data, path, title='', show_mesh=False, contours=0, vectors=None,
                      vector_style='streamlines', vector_label=''):
    """PNG of a FieldData styled by its FieldInfo (as plot_field_array); non-uniform native cells (x_centers /
    y_centers) draw over their exact cell edges, a triangle-mesh field (triangulation) by tripcolor with `contours`
    lines; show_mesh: the default title names the field's mesh (models with several meshes). vectors: an in-plane
    field_viewer.ViewerVectors over the same extent drawn as `vector_style` ('streamlines' or 'arrows', see
    _draw_vectors), vector_label naming it in the title. Creates the parent directory; returns str(path)."""
    info = field_data.info
    axes = field_data_axes(field_data)
    extent = tuple(float(edge) for edge in field_data.extent)
    mesh = getattr(field_data, 'mesh', '')
    named = f'mesh {mesh}' if show_mesh and mesh else ''
    further = (_time_text(field_data.time_label), named, _plane_text(field_data),
               f'mode shape at {info.normalised}' if info.normalised else '',
               'nearly uniform: no contour lines' if contours and nearly_uniform(*color_limits(
                   field_data.values, info.signed)) and getattr(field_data, 'triangulation', None) is not None else '')
    parts = [info.label] + [text for text in further if text]
    if np.ndim(field_data.values) == 2 and np.shape(field_data.values)[1] == 1:   # a 1D model: a curve, not a sliver
        return _save_field_curve(field_data, path, title or '  |  '.join(parts))
    fig, (value_scale, unit) = _new_figure(_STYLE['figsize_single']), (1.0, _figure_unit(info))
    limits = color_limits(field_data.values, info.signed)
    if unit == 'm' and 0.0 < np.abs(limits).max() < 1e-3:                      # a film in nm
        value_scale, unit = _ascii_unit(length_unit(float(np.abs(limits).max())))
    _draw_map(fig.subplots(), field_data.values, extent, _ascii_unit(_extent_length_unit(extent)), info.cmap,
              limits, _with_unit(info.label, unit), title or '  |  '.join(parts),
              *field_data_edges(field_data), triangulation=getattr(field_data, 'triangulation', None),
              contours=contours, axes=axes, value_scale=value_scale)
    if vectors is not None:
        ax = fig.axes[0]
        drawn = _draw_vectors(ax, vectors, extent, _extent_length_unit(extent)[0], vector_style,
                              _contour_color(info.cmap))
        if drawn and vector_label:
            ax.set_title(f'{ax.get_title()}  |  {vector_style} of {vector_label}')
    return _save_png(fig, path)


def _figure_unit(info):
    """Unit beside a colour bar; of a mode shape 'm, scaled' (the title has room for the scale, a short bar has not)."""
    if not info.normalised:
        return info.unit
    return f'{info.unit}, scaled' if info.unit not in ('', '1') else 'scaled'


def _plane_text(field_data):
    """'z = 110 nm' of a 3D cut, noted where it shows only zeros; '' in 2D."""
    if getattr(field_data, 'plane', None) is None:
        return ''
    empty = not np.any(np.nan_to_num(field_data.values))
    return plane_text(field_data.plane) + (' (0 everywhere on this cut)' if empty else '')


def _time_text(label):
    """A time label 't = 1.35e-05 s' as 't = 13.5 us'; any other as it is."""
    found = re.fullmatch(r't = (\S+) s', label or '')
    if not found or not float(found[1]) > 0.0:
        return label
    scale, unit = _ascii_unit(time_unit(float(found[1])))
    return f't = {float(found[1]) / scale:.6g} {unit}'


def _save_field_curve(field_data, path, title):
    """Image of a field with one row of cells: its values over the first axis."""
    info = field_data.info
    values = np.asarray(field_data.values, dtype=np.float64)[:, 0]
    x0, x1 = (float(edge) for edge in field_data.extent[:2])
    centres = getattr(field_data, 'x_centers', None)
    if centres is None:
        centres = x0 + (np.arange(len(values)) + 0.5) * (x1 - x0) / len(values)
    scale, unit = _ascii_unit(length_unit(x1 - x0))
    value_scale, value_unit = _ascii_unit(length_unit(float(np.nanmax(np.abs(values))))) \
        if _figure_unit(info) == 'm' and np.any(np.abs(values) > 0.0) else (1.0, _figure_unit(info))
    fig = _new_figure((9, 4))
    ax = fig.add_subplot()
    ax.plot(np.asarray(centres) / scale, values / value_scale, '-', linewidth=1.4, color='#2166AC')
    ax.set_xlim(x0 / scale, x1 / scale)
    ax.set_xlabel(f'x ({unit})')
    ax.set_ylabel(_with_unit(info.label, value_unit))
    ax.set_title(title)
    ax.ticklabel_format(axis='y', useOffset=False)
    ax.grid(True, alpha=0.2)
    return _save_png(fig, path)


def save_result_figure(result, path, title='', freq_index=None, curves=(), picture='thickness'):
    """Image (format of the path's suffix, PNG as a rule) of a feature-result dict: timeseries, flux spectrum,
    far-field polar plot, DFT intensity map (freq_index picks a frequency of 'intensity_all'), xy curves, table (a
    frame_shape table, extras figure 'frame': its line drawing, viz.frame_figure), film_view (film_figure: `picture`
    of film_pictures) or the frequency table of a mode_shapes result (the shapes animate in viz.mode_player); curves
    [(label, abscissa in the result's units, values, series)] are drawn dashed (far field: normalised, curve k in the
    colour of far_field_wavelengths(result)[k % n]; a table draws none: plot analytic.table_xy of it instead). Creates
    the parent directory; returns str(path)."""
    if not isinstance(result, dict):
        raise TypeError(f'result must be a dict, got {type(result).__name__}')
    kind = result.get('kind')
    if kind == 'film_view':
        from .film_figure import save_film_figure
        from .film_scene import FilmScene
        return save_film_figure(FilmScene.from_arrays(result['scene']), path, picture, title)
    if kind == 'mode_shapes':
        result, kind = _mode_shapes_table(result), 'table'
        title = title or 'Mode shapes'
    if kind not in _RESULT_FIGURE_SIZES:
        raise ValueError(f"cannot plot result kind {kind!r}; supported kinds: film_view, "
                         f"{', '.join(_RESULT_FIGURE_SIZES)}")
    if freq_index is not None and kind != 'dft_fields':
        raise ValueError(f'freq_index applies to dft_fields results only, not to {kind}')
    if kind == 'table' and result.get('figure') == 'frame':   # frame_shape: the line drawing, not its node table
        from .frame_figure import draw_frame_figure
        fig = _new_figure(_STYLE['figsize_single'])
        draw_frame_figure(fig, result, title)
        return _save_png(fig, path)
    fig = _new_figure(_figure_size(result, kind))
    if kind == 'timeseries':
        ax, values, y_scale = fig.add_subplot(), np.asarray(result['values']), 1.0
        if np.issubdtype(values.dtype, np.floating):
            y_scale, unit = _axis_scale(values, result.get('unit', ''))
            result = {**result, 'values': values / y_scale, 'unit': unit}
        t_scale = _draw_timeseries(ax, result, title or f"Probe {result.get('component', '')}", ascii_text=True)
        if t_scale is not None:   # 1.0 on the 1-based iteration axis: curves of `iteration`
            _draw_curves(ax, curves, t_scale, '#2166AC', y_scale)
    elif kind == 'flux_spectrum':
        ax = fig.add_subplot()
        wavelength_scale = _draw_flux_panel(ax, [result], title or 'Flux spectrum')
        _draw_curves(ax, curves, wavelength_scale, _STYLE['flux_color'])
    elif kind == 'far_field':
        ax = fig.add_subplot(projection='polar')
        wavelength_lines = _draw_far_field(ax, result, title)
        for position, (label, angles, values, series) in enumerate(curves):   # far_field_wavelengths order
            color = wavelength_lines[position % len(wavelength_lines)].get_color()
            _draw_curves(ax, [(label, angles, normalised_db(values)[0], series)], 1.0, color)
    elif kind == 'xy':
        _draw_xy(fig, result, title, curves)
    elif kind == 'table':
        _draw_table(fig.add_subplot(), result, title)
    else:
        _draw_dft_fields(fig.add_subplot(), result, title, freq_index)
    return _save_png(fig, path)


def save_line_profile_figure(distance, values, label, unit, path, title='', curves=()):
    """PNG of a field profile along a line (distance [m]), legend label as in the GUI, with analytic curves [(label,
    distance [m], values)] dashed in its colour as 'label (analytic)'. Creates the parent directory; returns str(path)."""
    distance = np.asarray(distance, dtype=np.float64)
    fig = _new_figure((9, 4))
    ax = fig.add_subplot()
    scale, unit_text = _ascii_unit(length_unit(float(np.max(distance)) if distance.size else 1e-6))
    (line,) = ax.plot(distance / scale, np.asarray(values, dtype=np.float64), '-', linewidth=1.2, label=label)
    for curve_label, curve_distance, curve_values in curves:
        ax.plot(np.asarray(curve_distance) / scale, curve_values, '--', linewidth=1.2, color=line.get_color(),
                label=f'{curve_label} (analytic)')
    ax.set_xlabel(f'Distance along the line ({unit_text})')
    ax.set_ylabel(_with_unit(label, unit))
    ax.set_title(title)
    _legend(ax)
    ax.grid(True, alpha=0.2)
    return _save_png(fig, path)


def xy_series_groups(result):
    """[(unit, series names, y label)] of an xy result, one per distinct series unit in series order; the first is
    labelled y_label, the others by the leading '_'-separated words their names share (else 'Value'). Result keys
    y_labels {unit: label} go before both; series_apart: names that get a group of their own beside others of their
    unit (far smaller values)."""
    labels = result.get('y_labels') or {}
    series_units, apart = result.get('series_units') or {}, result.get('series_apart') or ()
    names_by_unit = {}
    for name in result['series']:
        names_by_unit.setdefault((series_units.get(name, ''), name if name in apart else ''), []).append(name)
    groups = []
    for index, ((unit, _), names) in enumerate(names_by_unit.items()):
        label = labels.get(unit) or (result.get('y_label') if index == 0 else '') or _shared_leading_words(
            names) or 'Value'
        groups.append((unit, names, label))
    return groups


def table_cell_text(value):
    """Display text of a table cell: None -> '', bools 'true' / 'false', floats '%.6g', anything else str()."""
    if value is None:
        return ''
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, (float, np.floating)):
        return f'{float(value):.6g}'
    return str(value)


def table_row_texts(result, n_rows=None):
    """[[cell text]] of the first n_rows (None: all) rows of a 'table' result; '> ' before a cell its 'lower_bounds'
    {column: rows} names."""
    texts = [[table_cell_text(value) for value in row] for row in result['rows'][:n_rows]]
    columns = list(result['columns'])
    for name, rows in (result.get('lower_bounds') or {}).items():
        for row in rows:
            if row < len(texts):
                texts[row][columns.index(name)] = '> ' + texts[row][columns.index(name)]
    return texts


def in_shown_units(result):
    """A 'table' result with every column of lengths in um, nm, .. (wavelengths in nm), for the eye: exports keep
    metres."""
    units = [str(unit) for unit in result.get('units') or ()]
    scales = {}
    for index, (name, unit) in enumerate(zip(result['columns'], units)):
        values = [row[index] for row in result['rows']]
        if unit == 'm' and all(value is None or isinstance(value, (int, float, np.number)) for value in values):
            scales[index], units[index] = _axis_scale(
                np.array([math.nan if value is None else value for value in values], dtype=np.float64), unit, name)
    if not scales:
        return result
    return {**result, 'units': units, 'rows': [
        [value / scales[index] if index in scales and value is not None else value for index, value in enumerate(row)]
        for row in result['rows']]}


# ---- result panels (timeseries, flux and map panels: visualization's shared _draw_* helpers) ----
def far_field_wavelengths(result):
    """The wavelengths [m] a far-field figure draws (at most 6, evenly chosen), in drawing order."""
    wavelengths = np.atleast_1d(np.asarray(result['wavelength'], dtype=np.float64))
    return wavelengths[_far_field_indices(wavelengths.size)]


def _far_field_indices(n_wavelengths):
    n_curves = min(_MAX_FAR_FIELD_CURVES, n_wavelengths)
    return np.linspace(0, n_wavelengths - 1, n_curves).round().astype(int)


def _draw_far_field(ax, result, title):
    """Polar plot (angle counter-clockwise from +x) of the far-field power of the result 'quantity' normalised per
    wavelength, for the far_field_wavelengths -> their lines in that order."""
    from ..physics.em.results import FAR_FIELD_QUANTITY
    angles = np.asarray(result['angles'], dtype=np.float64)
    wavelengths = np.atleast_1d(np.asarray(result['wavelength'], dtype=np.float64))
    power = np.asarray(result['power'], dtype=np.float64).reshape(wavelengths.size, angles.size)
    if wavelengths.size == 0 or angles.size == 0:
        raise ValueError(f'the far-field result has {wavelengths.size} wavelengths and {angles.size} angles')
    indices = _far_field_indices(wavelengths.size)
    quantity = result.get('quantity', FAR_FIELD_QUANTITY['ez'])
    _draw_far_field_panel(ax, angles, power[indices], [wavelength_label(wavelengths[index]) for index in indices],
                          title or f'Far-field power {quantity}, normalised per wavelength')
    return ax.get_lines()[:indices.size]


def _draw_dft_fields(ax, result, title, freq_index):
    """DFT intensity map of the result 'quantity' on the DFT box cells over 'extent', with the wavelength in the
    title."""
    from ..physics.em.results import DFT_QUANTITY
    intensity, index = _dft_intensity(result, freq_index)
    extent = tuple(float(edge) for edge in result['extent'])
    heading = title or 'DFT field intensity'
    if index is not None:
        heading = f"{heading}  |  {wavelength_label(float(np.atleast_1d(result['wavelength'])[index]))}"
    _draw_map(ax, intensity, extent, _ascii_unit(_extent_length_unit(extent)), _STYLE['intensity_cmap'],
              color_limits(intensity, signed=False), f"{result.get('quantity', DFT_QUANTITY['ez'])} (a.u.)", heading,
              *dft_map_edges(result))


def _draw_xy(fig, result, title, curves=()):
    """One panel per distinct series unit (xy_series_groups), each series of that unit vs x with a legend; NaN values
    leave gaps; axes get an SI prefix (_axis_scale: wavelengths in nm); result keys log_x / log_y (derived curve
    plots) make the axes logarithmic; series_x {name: own abscissa} draws a series over its own x (sweep overlays).
    Curves go dashed onto the panel, scale and colour of their series (series '' or unknown: the first series).
    series_labels {name: text} are the words of the legend. xy_layout says what is drawn where."""
    layout = xy_layout(result)
    if not layout['panels']:
        ax = fig.add_subplot()
        _blank(ax, 'no series')
        ax.set_title(title or result.get('y_label', ''))
        return
    x_scale, marker = layout['x_scale'], 'o' if layout['points'] else ''
    axes = fig.subplots(len(layout['panels']), 1, sharex=True, squeeze=False)[:, 0]
    series_places = {}   # series name -> (axes, line colour, value scale)
    for ax, panel in zip(axes, layout['panels']):
        for name, words, x, values, dashes in panel['series']:
            (line,) = ax.plot(x / x_scale, values / panel['scale'], linestyle=dashes, marker=marker, markersize=3,
                              linewidth=1.2, label=words)
            series_places[name] = (ax, line.get_color(), panel['scale'])
        ax.set_ylabel(panel['label'])
        ax.grid(True, alpha=0.2)
        if layout['log_x']:
            ax.set_xscale('log')
        if layout['log_y']:
            ax.set_yscale('log')
    first_place = series_places[layout['panels'][0]['series'][0][0]]
    for label, abscissa, values, series in curves:
        ax, color, y_scale = series_places.get(series, first_place)
        _draw_curves(ax, [(label, abscissa, values, series)], x_scale, color, y_scale)
    for ax in axes:
        _legend(ax)
    axes[-1].set_xlabel(layout['x_text'])
    axes[0].set_title(title or result.get('y_label', ''))


def xy_layout(result):
    """How an 'xy' result is drawn, by its figure and by its web page (viz.curve_viewer): {x_scale, x_unit, x_label,
    x_text (label with unit), log_x, log_y, points (few enough samples for markers), panels: one per xy_series_groups
    [{label (with unit), unit, scale, series: [(name, its words, x, values, line style)]}]}. Arrays in the result's own
    units: shown is value / scale. A complex series becomes its real and its imaginary part (real_series)."""
    result = real_series(result)
    x = np.asarray(result['x'], dtype=np.float64)
    x_label = result.get('x_label') or 'x'
    x_scale, x_unit = _axis_scale(x, result.get('x_unit', ''), x_label)
    own_x = {name: np.asarray(values, dtype=np.float64) for name, values in (result.get('series_x') or {}).items()}
    words, panels = result.get('series_labels') or {}, []
    for unit, names, label in xy_series_groups(result):
        values = {name: np.asarray(result['series'][name], dtype=np.float64) for name in names}
        scale, shown_unit = _axis_scale(np.concatenate(list(values.values())), unit, label)
        panels.append({'label': _with_unit(label, shown_unit), 'unit': shown_unit, 'scale': scale, 'series': [
            (name, words.get(name, name), own_x.get(name, x), values[name], dashes)
            for name, dashes in zip(names, _dashes(values, own_x))]})
    return {'x_scale': x_scale, 'x_unit': x_unit, 'x_label': x_label, 'x_text': _with_unit(x_label, x_unit),
            'log_x': bool(result.get('log_x')), 'log_y': bool(result.get('log_y')), 'points': x.size <= 60,
            'panels': panels}


def real_series(result):
    """An 'xy' result whose complex series are two real ones each, '<name> (real part)' and '<name> (imaginary part)';
    the same dict without a complex series."""
    if not any(np.iscomplexobj(values) for values in result['series'].values()):
        return result
    keyed = ('series', 'series_units', 'series_x', 'series_labels')
    out = {**result, **{key: dict(result.get(key) or {}) for key in keyed}, 'series': {}}
    for name, values in result['series'].items():
        if not np.iscomplexobj(values):
            out['series'][name] = values
            continue
        for part, part_values in (('real part', np.real(values)), ('imaginary part', np.imag(values))):
            part_name = f'{name} ({part})'
            out['series'][part_name] = part_values
            for key in keyed[1:]:
                if name in out[key]:
                    out[key][part_name] = f'{out[key][name]} ({part})' if key == 'series_labels' else out[key][name]
    return out


def _dashes(curves, own_x):
    """Line styles of the curves {name: values} of a panel: one that lies on an earlier one is dashed, so that both
    are seen, on two or more dotted."""
    finite = np.concatenate([values[np.isfinite(values)] for values in curves.values()])
    near, styles, drawn = 0.01 * float(np.ptp(finite)) if finite.size else 0.0, [], []
    for name, values in curves.items():
        if name in own_x:
            styles.append('-')
            continue
        with np.errstate(invalid='ignore'):
            hidden = sum(bool(np.all(np.nan_to_num(np.abs(values - other)) <= near)) for other in drawn)
        styles.append(('-', (0, (4, 3)))[hidden] if hidden < 2 else (0, (1, 2 + hidden)))
        drawn.append(values)
    return styles


def _draw_curves(ax, curves, abscissa_scale, color, value_scale=1.0):
    """Analytic curves [(label, abscissa, values, series)] dashed in color over axes scaled by abscissa_scale /
    value_scale."""
    for label, abscissa, values, _series in curves:
        ax.plot(np.asarray(abscissa, dtype=np.float64) / abscissa_scale,
                np.asarray(values, dtype=np.float64) / value_scale, '--', linewidth=1.2, color=color,
                label=f'{label} (analytic)')
    if curves:
        _legend(ax)


def _legend(ax):
    """Legend of every labelled line given explicitly (matplotlib's automatic legend drops labels starting with '_',
    a valid curve / series name); unlabelled lines carry matplotlib's '_child<n>' and stay out."""
    lines = [line for line in ax.get_lines() if not _UNLABELLED.fullmatch(str(line.get_label()))]
    if lines:
        beside = {'loc': 'upper left', 'bbox_to_anchor': (1.0, 1.0)} if len(lines) > _MOST_INSIDE else {}
        ax.legend(handles=lines, labels=[line.get_label() for line in lines],
                  fontsize=9 if len(lines) <= 4 else 7, **beside)


def _draw_table(ax, result, title):
    """matplotlib table of the first 30 rows under 'column (unit)' headers; the title notes a cut."""
    result = in_shown_units(result)
    columns = [str(column) for column in result['columns']]
    units = [str(unit) for unit in result.get('units') or [''] * len(columns)]
    rows = list(result['rows'])
    ax.axis('off')
    heading = title or 'Table'
    if len(rows) > _MAX_TABLE_FIGURE_ROWS:
        heading = f'{heading}  |  first {_MAX_TABLE_FIGURE_ROWS} of {len(rows)} rows'
    ax.set_title(heading)
    if not columns or not rows:
        _blank(ax, f"no rows (columns: {', '.join(columns) or 'none'})")
        return
    texts = table_row_texts(result, _MAX_TABLE_FIGURE_ROWS)
    headers = [_with_unit(column, unit) for column, unit in zip(columns, units)]
    if _on_its_side(result):
        table = ax.table(cellText=[list(row) for row in zip(headers, *texts)], loc='upper center', cellLoc='left')
    else:
        table = ax.table(cellText=texts, colLabels=headers, loc='upper center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(list(range(len(columns))))
    table.scale(1.0, 1.3)


def _on_its_side(result):
    """Whether a table with many columns and few rows is drawn with its columns as lines."""
    return len(result['columns']) > 8 and 0 < len(result['rows']) <= 6


# ---- helpers ----
def _mode_shapes_table(result):
    """'table' of a mode_shapes result: one row per mode (resonance_number, frequency [Hz], q_factor)."""
    rows = [[int(number), float(frequency), float(q_factor)] for number, frequency, q_factor
            in zip(result['resonance_number'], result['frequency'], result['q_factor'])]
    return {'kind': 'table', 'columns': ['resonance_number', 'frequency', 'q_factor'], 'units': ['1', 'Hz', '1'],
            'rows': rows}


def _figure_size(result, kind):
    """Figure size (inches) of a result: _RESULT_FIGURE_SIZES, grown by the xy unit panels or the table rows shown."""
    width, height = _RESULT_FIGURE_SIZES[kind]
    if kind == 'xy':
        return width, height + 3.0 * max(0, len(xy_series_groups(result)) - 1)
    if kind == 'table':
        lines = len(result['columns']) - 1 if _on_its_side(result) else len(result['rows'])
        return width, max(height, 1.2 + 0.3 * (min(lines, _MAX_TABLE_FIGURE_ROWS) + 1))
    return width, height


def _axis_scale(values, unit, label=''):
    """(scale, ASCII unit) of an axis from the largest finite |value|: wavelengths (label 'Wavelength...', unit m) in
    nm, m / s by length_unit / time_unit, the SI units of _PREFIXABLE_UNITS (Hz, W, V, ...) an SI prefix; the rest 1."""
    if unit == 'm' and str(label).strip().lower().startswith('wavelength'):
        return WAVELENGTH_UNIT
    finite_magnitudes = np.abs(values[np.isfinite(values)])
    largest = float(finite_magnitudes.max()) if finite_magnitudes.size else 0.0
    if largest <= 0.0:
        return 1.0, unit
    if unit == 'm':
        return _ascii_unit(length_unit(largest))
    if unit == 's':
        return _ascii_unit(time_unit(largest))
    if unit not in _PREFIXABLE_UNITS:
        return 1.0, unit
    exponent = min(24, max(-24, 3 * math.floor(math.log10(largest) / 3)))
    return 10.0 ** exponent, f'{_SI_PREFIXES[exponent]}{unit}'


def _shared_leading_words(names):
    """Leading '_'-separated words shared by every name, joined by spaces ('' when none)."""
    shared_words = []
    for words in zip(*(str(name).split('_') for name in names)):
        if len(set(words)) != 1:
            break
        shared_words.append(words[0])
    return ' '.join(shared_words)


def _dft_intensity(result, freq_index):
    """(intensity (mx, my), frequency index or None) of a dft_fields result: the fetched 'intensity', else
    'intensity_all'[freq_index] (default: the frequency with the largest maximum)."""
    if 'intensity' in result and freq_index in (None, result.get('freq_index')):
        return np.asarray(result['intensity']), result.get('freq_index')
    if 'intensity_all' in result:
        stack = np.asarray(result['intensity_all'])
        if freq_index is None:
            freq_index = int(np.argmax(stack.max(axis=(1, 2))))
        elif not 0 <= freq_index < stack.shape[0]:
            raise IndexError(f'freq_index {freq_index} out of range for {stack.shape[0]} DFT frequencies')
        return stack[freq_index], int(freq_index)
    requested = '' if freq_index is None else f' at freq_index {freq_index}'
    raise ValueError(f'this dft_fields result holds no intensity{requested}: fetch one frequency with freq_index '
                     f'or pass a result holding intensity_all (n_f, mx, my)')


def _save_png(fig, path):
    """tight_layout and save at the report dpi on a white background (parent directories created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=_STYLE['dpi'], bbox_inches='tight', facecolor='white')
    return str(path)
