"""Model canvas Export plot and the 3D preview of the browser (gui.plot_controls' scene export of the canvas,
gui.preview_3d.Preview3DPanel), both drawn with matplotlib (Agg) on the server.

Routes (registered by scene_api):
  POST /api/scene/export       {path, format, size {width, height} [CSS px], range {x: [u0, u1], y: [v0, v1]} [m],
                               scale [m per shown unit], labels {x, y, title}, ticks {x, y} (AxisTicks fields in m;
                               null: with the scale bar), equal_aspect, scale_bar: {x: [m, text], y: [m, text] |
                               null, content: [x0, x1, y0, y1] [m] of the drawn images (the bar's corner) | null} |
                               null, colorbar: bool (+ the field_image colour query low / high / log), items}
                               -> {ok, path}: the canvas as drawn (WYSIWYG, as gui.plot_controls.PlotPanel.export):
                               items in drawing order, coordinates [m]: {type: 'lines', points [[x, y] | null (a
                               break)], color, width [px], dash: solid | dash | dashdot} | {type: 'marker', x, y,
                               symbol: circle | star | plus | diamond, size [px], fill, stroke, width [px]} | {type:
                               'text', x, y, text, color, ha, va, angle [deg], size [px], background (CSS colour,
                               optional)} | {type: 'image', png: data URL, extent [x0, x1, y0, y1]} | {type: 'rect',
                               extent, color}; colours CSS (#rgb, #rrggbb, #rrggbbaa, rgb(), rgba()). Style: the
                               'canvas_plot_style' settings.
  GET  /api/scene/preview3d    ?elev=&azim= [deg] &zoom= (> 1 magnifies: mplot3d's right-drag zoom) &width=&height= [px]
                               &stretch=1&planes=1: the 3D preview picture
                               (model.scene_3d via viz.scene_figure; highlight: the current node's selection; planes:
                               the canvas' shown field on the x / y / z cuts, read on the worker) -> {available,
                               note, image: uint8 PNG bytes array ref, view [elev, azim]}; a 2D model: {available
                               false, note}
  POST /api/scene/preview3d_export {path, elev, azim, zoom, width, height, stretch, planes} -> {ok, path} (png /
                               pdf / svg, 200 dpi as the Qt panel)
Scenes and cut planes are cached per document state / shown field; one render at a time (_RENDER_LOCK)."""
import base64
import io
import threading
from dataclasses import replace

import numpy as np

from ..app_state.canvas_field import colorbar_ticks, colormap_lut, shown_colormap
from ..app_state.canvas_model import PREVIEW_SCENE_ERRORS, preview_cut_planes, preview_z_stretch
from ..app_state.canvas_scene import CATEGORY_COLORS, HIGHLIGHT_COLOR, MATERIAL_COLORS, highlight_request
from ..app_state.canvas_texts import (CUT_PLANES_BUSY_TEXT, CUT_PLANES_NO_FIELD_TEXT, PREVIEW_2D_TEXT,
                                      PREVIEW_EXPORT_TYPES,
                                      cut_planes_failed_text, cut_planes_title, preview_note)
from ..model.expressions import error_message
from ..model.scene_3d import build_scene
from ..viz.curve_figure import (AxesData, AxisTicks, ColorbarData, CurveData, ImageLayer, SceneData, ScaleBarData,
                                TextLabel, save_curve_figure)
from ..viz.scene_figure import DEFAULT_VIEW, PLANE_CELLS, draw_scene_3d, new_scene_axes
from . import scene_api
from .plot_export import CSS_PX_PER_INCH, PX_PER_PT, drawn_axis_ticks, export_path

_RENDER_LOCK = threading.Lock()   # matplotlib figures rendered one at a time
_PREVIEW_FORMATS = tuple(suffix[1:] for _, suffix in PREVIEW_EXPORT_TYPES)
_PREVIEW_EXPORT_DPI = 200
_PREVIEW_MAX_PX = 4096
_PREVIEW_ZOOM = (0.02, 50.0)   # zoom range of the 3D preview (mplot3d: the axis limits / zoom about their centres)
_LINE_STYLES = {'solid': '-', 'dash': (0, (7, 4)), 'dashdot': (0, (9, 3, 2, 3))}   # canvas.js DASHES (px)
_MARKERS = {'circle': 'o', 'star': '*', 'plus': '+', 'diamond': 'D'}
_ITEM_TYPES = ('lines', 'marker', 'text', 'image', 'rect')


def register(app):
    app.preview3d_cache = _PreviewCache()
    app.route('POST', '/api/scene/export', _post_export, exact=True)
    app.route('GET', '/api/scene/preview3d', _get_preview3d, exact=True)
    app.route('POST', '/api/scene/preview3d_export', _post_preview3d_export, exact=True)


# ---- CSS values ----
def _css_color(text):
    """(r, g, b, a) floats 0..1 of a CSS colour canvas.js draws with; ValueError otherwise."""
    if not isinstance(text, str):
        raise ValueError(f'colour must be a CSS colour string, got {text!r}')
    value = text.strip().lower()
    if value.startswith('#') and len(value) in (4, 7, 9):
        digits = value[1:]
        if len(digits) == 3:
            digits = ''.join(2 * digit for digit in digits)
        channels = [int(digits[index:index + 2], 16) / 255.0 for index in range(0, len(digits), 2)]
        return tuple(channels) + ((1.0,) if len(channels) == 3 else ())
    if value.startswith(('rgb(', 'rgba(')) and value.endswith(')'):
        parts = [part.strip() for part in value[value.index('(') + 1:-1].split(',')]
        if len(parts) in (3, 4):
            rgb = [float(part) / 255.0 for part in parts[:3]]
            return tuple(rgb) + (float(parts[3]) if len(parts) == 4 else 1.0,)
    raise ValueError(f'unsupported colour {text!r} (#rgb, #rrggbb, #rrggbbaa, rgb() or rgba())')


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f'{what} must be a finite number, got {value!r}')
    return float(value)


def _extent(value, what):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f'{what} must be [x0, x1, y0, y1]')
    return tuple(_number(entry, what) for entry in value)


def _png_rgba(data_url):
    """(rows from the lowest y up, columns, 4) floats 0..1 of a PNG data URL (a canvas.js offscreen image)."""
    prefix = 'data:image/png;base64,'
    if not isinstance(data_url, str) or not data_url.startswith(prefix):
        raise ValueError('image png must be a PNG data URL')
    from matplotlib.image import imread
    rgba = np.asarray(imread(io.BytesIO(base64.b64decode(data_url[len(prefix):])), format='png'), dtype=np.float64)
    if rgba.ndim != 3 or rgba.shape[2] not in (3, 4):
        raise ValueError(f'image png: expected an RGB(A) image, got shape {rgba.shape}')
    if rgba.shape[2] == 3:
        rgba = np.concatenate((rgba, np.ones(rgba.shape[:2] + (1,))), axis=2)
    return rgba[::-1]


# ---- canvas Export plot ----
def _scene_items(items):
    """(curves, images, texts) of canvas.js' drawing list, z order = list order."""
    if not isinstance(items, list):
        raise ValueError('items must be a list')
    curves, images, texts = [], [], []
    for rank, item in enumerate(items):
        zorder = 1.0 + rank
        kind = item.get('type') if isinstance(item, dict) else None
        if kind not in _ITEM_TYPES:
            raise ValueError(f'items[{rank}].type must be one of {", ".join(_ITEM_TYPES)}, got {kind!r}')
        if kind == 'lines':
            points = np.array([[np.nan, np.nan] if point is None else point for point in item['points']],
                              dtype=np.float64).reshape(-1, 2)
            dash = item.get('dash') or 'solid'
            if dash not in _LINE_STYLES:
                raise ValueError(f'items[{rank}].dash must be one of {", ".join(_LINE_STYLES)}, got {dash!r}')
            if len(points):
                curves.append(CurveData(x=points[:, 0], y=points[:, 1], label=None, color=_css_color(item['color']),
                                        line_style=_LINE_STYLES[dash],
                                        line_width=_number(item['width'], 'width') / PX_PER_PT, zorder=zorder))
        elif kind == 'marker':
            symbol = item.get('symbol')
            if symbol not in _MARKERS:
                raise ValueError(f'items[{rank}].symbol must be one of {", ".join(_MARKERS)}, got {symbol!r}')
            fill = _css_color(item['fill']) if item.get('fill') else 'none'
            stroke = _css_color(item['stroke']) if item.get('stroke') else 'none'
            curves.append(CurveData(x=np.array([_number(item['x'], 'x')]), y=np.array([_number(item['y'], 'y')]),
                                    label=None, color=stroke if stroke != 'none' else fill, line_style='',
                                    marker=_MARKERS[symbol], marker_color=fill, marker_edge_color=stroke,
                                    marker_size=_number(item['size'], 'size') / PX_PER_PT,
                                    line_width=_number(item.get('width', 1.0), 'width') / PX_PER_PT, zorder=zorder))
        elif kind == 'text':
            texts.append(TextLabel(x=_number(item['x'], 'x'), y=_number(item['y'], 'y'), text=str(item['text']),
                                   color=_css_color(item['color']), ha=item.get('ha') or 'center',
                                   va=item.get('va') or 'center', angle=_number(item.get('angle', 0.0), 'angle'),
                                   size=_number(item.get('size', 12.0), 'size') / PX_PER_PT, zorder=zorder,
                                   background=_css_color(item['background']) if item.get('background') else ''))
        elif kind == 'image':
            images.append(ImageLayer(rgba=_png_rgba(item['png']), extent=_extent(item['extent'], 'extent'),
                                     zorder=zorder))
        else:   # rect: a one-pixel image (gui.plot_controls._scene_layers' QGraphicsRectItem)
            images.append(ImageLayer(rgba=np.array([[_css_color(item['color'])]], dtype=np.float64),
                                     extent=_extent(item['extent'], 'extent'), zorder=zorder))
    return curves, images, texts


def _colorbar(app, req):
    """ColorbarData of the shown field with the client's colour limits (the field_image query), linear values."""
    _, field, cells, style, _ = app.scene_field.snapshot()
    if field is None:
        raise ValueError('colorbar: no field is shown')
    scale = scene_api._color_query(req, field, cells, style)
    lut = colormap_lut(shown_colormap(field, style.colormap)).astype(np.float64) / 255.0
    lut = np.column_stack((lut, np.ones(len(lut))))
    ticks = colorbar_ticks(scale.low, scale.high, scale.log)
    positions = [10.0 ** position if scale.log else position for position, _ in ticks]
    low, high = (10.0 ** scale.low, 10.0 ** scale.high) if scale.log else (scale.low, scale.high)
    return ColorbarData(lut=lut, low=low, high=high, log=scale.log,
                        ticks=AxisTicks(major=tuple(positions), major_labels=tuple(text for _, text in ticks)))


def _post_export(app, req):
    body = req.json if isinstance(req.json, dict) else None
    if body is None:
        raise ValueError('expected a JSON object body')
    path = export_path(body.get('path'), body.get('format') or '')
    size = body.get('size') or {}
    width, height = _number(size.get('width'), 'size.width'), _number(size.get('height'), 'size.height')
    if not (width > 0 and height > 0):
        raise ValueError('size must be positive')
    scale = _number(body.get('scale'), 'scale')
    if not scale > 0:
        raise ValueError('scale must be > 0')
    value_range = body.get('range') or {}
    x_range = tuple(_number(value, 'range.x') for value in value_range.get('x') or ())
    y_range = tuple(_number(value, 'range.y') for value in value_range.get('y') or ())
    if len(x_range) != 2 or len(y_range) != 2 or not (x_range[0] < x_range[1] and y_range[0] < y_range[1]):
        raise ValueError('range must be {x: [u0, u1], y: [v0, v1]} rising')
    labels, ticks = body.get('labels') or {}, body.get('ticks') or {}
    curves, images, texts = _scene_items(body.get('items'))
    bar = body.get('scale_bar')
    scale_bar = None
    if bar is not None:
        x_bar, y_bar = bar.get('x'), bar.get('y')
        content = bar.get('content')
        scale_bar = ScaleBarData(x_length=_number(x_bar[0], 'scale_bar.x'), x_text=str(x_bar[1]),
                                 y_length=_number(y_bar[0], 'scale_bar.y') if y_bar else 0.0,
                                 y_text=str(y_bar[1]) if y_bar else '',
                                 content=None if content is None else _extent(content, 'scale_bar.content'))
    scene = SceneData(images=tuple(images), texts=tuple(texts), equal_aspect=bool(body.get('equal_aspect')),
                      colorbar=_colorbar(app, req) if body.get('colorbar') else None, scale_bar=scale_bar)
    style = app.app_settings.plot_style('canvas_plot_style')
    if not style.title and labels.get('title'):
        style = replace(style, title=str(labels['title']))
    axes = AxesData(x_label=str(labels.get('x', '')), y_label=str(labels.get('y', '')), x_range=x_range,
                    y_range=y_range, x_scale=1.0 / scale, y_scale=1.0 / scale,
                    x_ticks=drawn_axis_ticks(ticks.get('x'), 'x', 1.0 / scale, False),
                    y_ticks=drawn_axis_ticks(ticks.get('y'), 'y', 1.0 / scale, False))
    try:
        with _RENDER_LOCK:
            save_curve_figure(path, curves, axes, style, (width / CSS_PX_PER_INCH, height / CSS_PX_PER_INCH),
                              scene=scene)
    except OSError as exc:   # the user's path: unwritable folder, full disk
        raise ValueError(f'cannot write {path}: {exc}') from exc
    return {'ok': True, 'path': path}


# ---- 3D preview ----
class _PreviewCache:
    """The last built scene (per document generation, revision and highlight) and cut planes (per shown field)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.scene_key = None
        self.scene = None
        self.planes_key = None
        self.planes = None   # ([FieldData], note)


def _preview_inputs(app):
    """Under doc_lock: (key, spec copy, parameters, registry, highlight entities) of the 3D preview, None for 2D."""
    with app.doc_lock:
        document = app.document
        if document.spec.domain.size_z is None:
            return None
        entities, _fill = highlight_request(document)
        key = (app.document_generation, document.revision, tuple(entities))
        return key, document.spec.copy(), dict(document.parameters()), document.registry, list(entities)


def _preview_scene(app):
    """(scene or None, note) of the document (cached)."""
    inputs = _preview_inputs(app)
    if inputs is None:
        return None, PREVIEW_2D_TEXT
    key, spec, parameters, registry, entities = inputs
    cache = app.preview3d_cache
    with cache.lock:
        if cache.scene_key == key:
            return cache.scene, ''
    try:
        scene = build_scene(spec, parameters, registry, highlight=entities)
    except PREVIEW_SCENE_ERRORS as exc:
        return None, f'Cannot draw the model: {error_message(exc)}'
    with cache.lock:
        cache.scene_key, cache.scene = key, scene
    return scene, ''


def _preview_planes(app):
    """([FieldData] of the shown field on the x / y / z cuts, title, note, FieldStyle): read on the worker, cached per
    shown field (gui.results.fetch_cut_planes; colours: the Results panel's, gui.results.cut_plane_colors); labelled
    and titled by canvas_texts.cut_planes_title."""
    field_key, field, _, style, _ = app.scene_field.snapshot()
    with app.doc_lock:   # the snapshot: none of an old model's session after a New / Open
        generation, bridge = app.document_generation, app.results_bridge()
    results_spec, build, busy = bridge.results_spec, bridge.last_build_summary, bridge.busy
    if field is None or field.plane is None or results_spec is None or build is None:
        return [], '', CUT_PLANES_NO_FIELD_TEXT, style
    if busy:
        return [], '', CUT_PLANES_BUSY_TEXT, style
    cache = app.preview3d_cache
    key = (generation, field_key, build)   # the build object itself: an id() is reused once it is freed
    with cache.lock:
        if (cache.planes_key is not None and cache.planes_key[:2] == key[:2]
                and cache.planes_key[2] is build):
            planes, note = cache.planes
            return (*_titled_planes(app, planes), note, style)
    centres = {axis: list(getattr(build, f'{axis}_centers', ()) or ()) for axis in 'xyz'}
    planes_wanted = preview_cut_planes(tuple(field.plane), centres)

    def read(session, physics=field.physics, component=field.component):
        return [session.display_field(component, physics, max_pixels=PLANE_CELLS, plane=plane)
                for plane in planes_wanted]

    try:
        planes, note = app.worker_call(read), ''
    except Exception as exc:   # noqa: BLE001 - any worker failure is the note (gui.preview_3d._on_planes_failed)
        planes, note = [], cut_planes_failed_text(error_message(exc))
    with cache.lock:
        cache.planes_key, cache.planes = key, (planes, note)
    return (*_titled_planes(app, planes), note, style)


def _titled_planes(app, planes):
    """(planes, title) of read cut planes as the canvas names their field now (canvas_texts.cut_planes_title)."""
    with app.doc_lock:
        summary = app.results_bridge().last_study_summary
        return cut_planes_title(planes, summary, app.document.spec)


def _preview_query(values):
    """(elev, azim, zoom, width, height, stretch, planes) of a preview request (query strings or JSON values)."""
    def number(key, default):
        value = values.get(key)
        if value is None or value == '':
            return default
        return _number(float(value), key)

    def flag(key):
        return values.get(key) in ('1', 'true', True)

    width, height = int(number('width', 600)), int(number('height', 480))
    if not (16 <= width <= _PREVIEW_MAX_PX and 16 <= height <= _PREVIEW_MAX_PX):
        raise ValueError(f'width / height must be 16..{_PREVIEW_MAX_PX} px, got {width} x {height}')
    zoom = number('zoom', 1.0)
    if not _PREVIEW_ZOOM[0] <= zoom <= _PREVIEW_ZOOM[1]:
        raise ValueError(f'zoom must be {_PREVIEW_ZOOM[0]:g}..{_PREVIEW_ZOOM[1]:g}, got {zoom:g}')
    return (number('elev', DEFAULT_VIEW[0]), number('azim', DEFAULT_VIEW[1]), zoom, width, height, flag('stretch'),
            flag('planes'))


def _preview_parts(app, stretch, planes_on):
    """(scene or None, note, draw options) of the 3D preview; the cut planes are read here (outside _RENDER_LOCK)."""
    scene, note = _preview_scene(app)
    if scene is None:
        return None, note, None
    planes, title, planes_note, style = _preview_planes(app) if planes_on else ([], '', '', None)
    options = {'title': title, 'material_colors': MATERIAL_COLORS, 'category_colors': CATEGORY_COLORS,
               'highlight_color': HIGHLIGHT_COLOR, 'z_stretch': preview_z_stretch(scene.size, stretch),
               'field_planes': planes, 'cmap': style.colormap if planes else None,
               'symmetric': style.symmetric if planes else None}
    return scene, preview_note(scene.problems, planes_note if planes_on else ''), options


def _preview_figure(scene, options, elev, azim, zoom, width, height, dpi=100):
    """matplotlib Figure of the 3D preview at the view (elev, azim), the axis limits shrunk by `zoom` about their
    centres (mplot3d's right-drag zoom); call under _RENDER_LOCK."""
    from matplotlib.figure import Figure
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    axes = new_scene_axes(figure)
    options = dict(options)
    title = options.pop('title', '')
    draw_scene_3d(scene, axes, view=(elev, azim), **options)
    if title:   # the canvas field title rule (canvas_texts.cut_planes_title), not draw_scene_3d's own
        axes.set_title(title, fontsize='medium')
    if zoom != 1.0:
        for get, set_limits in ((axes.get_xlim3d, axes.set_xlim3d), (axes.get_ylim3d, axes.set_ylim3d),
                                (axes.get_zlim3d, axes.set_zlim3d)):
            low, high = get()
            centre, half = 0.5 * (low + high), 0.5 * (high - low) / zoom
            set_limits(centre - half, centre + half)
    return figure


def _get_preview3d(app, req):
    elev, azim, zoom, width, height, stretch, planes_on = _preview_query(req.query or {})
    scene, note, options = _preview_parts(app, stretch, planes_on)
    if scene is None:
        return {'available': False, 'note': note}
    buffer = io.BytesIO()
    with _RENDER_LOCK:
        _preview_figure(scene, options, elev, azim, zoom, width, height).savefig(buffer, format='png')
    png = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    return {'available': True, 'note': note, 'image': scene_api._array_ref(app, png), 'view': [elev, azim]}


def _post_preview3d_export(app, req):
    body = req.json if isinstance(req.json, dict) else None
    if body is None:
        raise ValueError('expected a JSON object body')
    path = export_path(body.get('path'), body.get('format') or '')
    if path.rsplit('.', 1)[-1] not in _PREVIEW_FORMATS:
        raise ValueError(f'the 3D preview exports {", ".join(_PREVIEW_FORMATS)} files')
    elev, azim, zoom, width, height, stretch, planes_on = _preview_query(body)
    scene, note, options = _preview_parts(app, stretch, planes_on)
    if scene is None:
        raise ValueError(f'Nothing to export: {note}')
    try:
        with _RENDER_LOCK:
            _preview_figure(scene, options, elev, azim, zoom, width, height).savefig(path, dpi=_PREVIEW_EXPORT_DPI)
    except OSError as exc:
        raise ValueError(f'cannot write {path}: {exc}') from exc
    return {'ok': True, 'path': path}
