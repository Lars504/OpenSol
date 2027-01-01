"""Self-tests of the canvases' per-view rules (app_state, no model run): the field view image window
(canvas_field.view_window / view_image: viewport-sized, snapped to uniform cells, graded pixel bound, pixel cap) and
the mesh view (canvas_model.mesh_view: lines at least MESH_LINE_MIN_PX apart, a density shade for closer ones) plus the
3D preview cut-plane title (canvas_texts.cut_planes_title); registered by study.register."""
import math

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_SPIKE = 5.0


def _field(values, size, signed=False, centres=None):
    from ..core.renderer import FieldInfo
    from .field_data import FieldData
    extent = (0.0, size, 0.0, size)
    info = FieldInfo('T', 'Temperature', 'K', signed=signed)
    if centres is None:
        return FieldData('heat', 'T', values, extent, info, 0.0, None)
    return FieldData('heat', 'T', values, extent, info, 0.0, None, x_centers=centres, y_centers=centres)


def _window_checks(add):
    """view_window / view_image on a 2000^2 uniform field and a graded one."""
    from ..app_state.canvas_field import view_image, view_window
    from ..app_state.canvas_scene import DISPLAY_PIXELS_MAX, field_cells
    size, n = 1e-3, 2000
    values = np.zeros((n, n), dtype=np.float32)
    values[1301, 707] = _SPIKE
    field = _field(values, size)
    cells = field_cells(field)
    fit = view_window(cells, (0.0, size, 0.0, size), (900, 700))
    image, reduction = view_image(field, cells, fit)
    add('fit_viewport_sized', fit.shape == (900, 700) and fit.extent == (0.0, size, 0.0, size)
        and image.shape == (900, 700) and float(image.max()) == _SPIKE and reduction is not None
        and reduction.mode == 'peak', {'shape': list(fit.shape), 'per_pixel': None if reduction is None
                                       else list(reduction.per_pixel)})
    cell = size / n   # zoom: 10 cells over 900 pixels -> one image pixel per cell, on cell edges
    u0, v0 = 1300 * cell, 700 * cell
    zoom = view_window(cells, (u0, u0 + 10 * cell, v0, v0 + 10 * cell), (900, 900))
    image, reduction = view_image(field, cells, zoom)
    first_u, first_v = round(zoom.extent[0] / cell), round(zoom.extent[2] / cell)
    on_edges = all(abs(edge / cell - round(edge / cell)) < 1e-6 for edge in zoom.extent)
    add('zoom_snaps_to_cells', on_edges and zoom.shape == (round(zoom.extent[1] / cell) - first_u,
                                                           round(zoom.extent[3] / cell) - first_v)
        and 10 <= zoom.shape[0] <= 16 and reduction is None
        and np.array_equal(image, values[first_u:first_u + zoom.shape[0], first_v:first_v + zoom.shape[1]]),
        {'extent_cells': [edge / cell for edge in zoom.extent], 'shape': list(zoom.shape)})
    add('degenerate_view_none', view_window(cells, (u0, u0, v0, v0 + cell), (900, 900)) is None
        and view_window(cells, (2 * size, 3 * size, 0.0, size), (900, 900)) is None)
    try:
        view_window(cells, (0.0, size, 0.0, size), (0, 10))
        refused = False
    except ValueError:
        refused = True
    add('zero_pixels_refused', refused)
    capped = view_window(cells, (0.0, size, 0.0, size), (4000, 4000))
    add('pixel_cap', capped.shape[0] * capped.shape[1] <= DISPLAY_PIXELS_MAX, list(capped.shape))
    widths = np.exp(np.log(20.0) * np.sin(np.linspace(0.0, 3.0 * np.pi, 3000)) ** 2)
    edges = np.r_[0.0, np.cumsum(widths)] / np.sum(widths) * size
    centres = 0.5 * (edges[1:] + edges[:-1])
    graded = np.zeros((3000, 3000), dtype=np.float32)
    graded[2111, 777] = -_SPIKE
    field = _field(graded, size, signed=True, centres=centres)
    cells = field_cells(field)
    window = view_window(cells, (0.0, size, 0.0, size), (900, 700))
    image, reduction = view_image(field, cells, window)
    finest = float(np.min(np.diff(edges)))
    add('graded_fit', window.shape == (900, 700) and float(image.min()) == -_SPIKE and reduction is not None
        and not reduction.exact, {'shape': list(window.shape)})
    deep = view_window(cells, (0.0, 4 * finest, 0.0, 4 * finest), (900, 900))
    bound = math.ceil(4 * finest * (1 + 2 * 0.125) / (0.5 * finest)) + 1
    add('graded_pixel_bound', max(deep.shape) <= bound, {'shape': list(deep.shape), 'bound': bound})


def _mesh_checks(add):
    """mesh_view of a dense / sparse tensor grid and short / long element edges."""
    from ..app_state.canvas_model import (MESH_LINE_MIN_PX, MESH_SHADE_ALPHA_MAX, MeshLines, element_mesh_lines,
                                          mesh_view)
    from ..app_state.canvas_scene import GRID_LINE_RGBA
    line_alpha = GRID_LINE_RGBA[3] / 255.0

    def shade_of(lines_per_px):
        return min(MESH_SHADE_ALPHA_MAX, 1.0 - (1.0 - line_alpha) ** lines_per_px) * 255.0

    dense = np.linspace(0.0, 1.0, 1001)    # 1000 cells over 500 px: 2 lines per pixel and axis
    lines = MeshLines((0.0, 1.0, 0.0, 1.0), u_edges=dense, v_edges=dense)
    view = mesh_view(lines, (0.0, 1.0, 0.0, 1.0), (500, 500))
    inner = None if view.shade is None else view.shade[5:-5, 5:-5]
    add('dense_grid_shades', not view.sets and inner is not None
        and np.all(np.abs(inner.astype(np.float64) - shade_of(4.0)) <= 1.0),
        None if inner is None else [int(inner.min()), int(inner.max()), shade_of(4.0)])
    view_far = mesh_view(lines, (-1.0, 2.0, -1.0, 2.0), (500, 500))   # 6 lines per pixel and axis: darker
    add('denser_is_darker', view_far.shade is not None and int(view_far.shade[view_far.shade.shape[0] // 2,
                                                                              view_far.shade.shape[1] // 2])
        > int(inner[inner.shape[0] // 2, inner.shape[1] // 2]))
    zoomed = mesh_view(lines, (0.4, 0.41, 0.4, 0.41), (500, 500))   # 10 cells over 500 px: lines, no shade
    count = 0 if not zoomed.sets else len(zoomed.sets[0][0]) // 2
    add('zoomed_grid_lines', zoomed.shade is None and 2 * 11 <= count <= 2 * 16, count)
    sparse = MeshLines((0.0, 1.0, 0.0, 1.0), u_edges=np.linspace(0.0, 1.0, 11), v_edges=np.linspace(0.0, 1.0, 11))
    view = mesh_view(sparse, (0.0, 1.0, 0.0, 1.0), (500, 500))
    add('sparse_grid_lines', view.shade is None and len(view.sets) == 1 and len(view.sets[0][0]) == 2 * 22)
    rng = np.random.default_rng(20261205)
    starts = rng.uniform(0.1, 0.9, (20000, 2))
    short = np.empty((40000, 2))
    short[0::2], short[1::2] = starts, starts + 0.1 * MESH_LINE_MIN_PX / 500.0
    long = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.5], [0.9, 0.5]])
    view = mesh_view(element_mesh_lines(((short, 90), (long, 45)), (0.0, 1.0, 0.0, 1.0)), (0.0, 1.0, 0.0, 1.0),
                     (500, 500))
    add('element_short_shade_long_lines', view.shade is not None and int(view.shade.max()) > 0
        and len(view.sets) == 1 and view.sets[0][1] == 45 and len(view.sets[0][0]) == 4,
        {'sets': [len(pairs) for pairs, _ in view.sets]})


def _title_checks(add):
    """cut_planes_title: the canvas title rule with the snapshot slider's moment, a non-time label kept."""
    import dataclasses

    from ..app_state.canvas_texts import cut_planes_title
    from .spec import ModelSpec
    plane = dataclasses.replace(_field(np.ones((4, 4), dtype=np.float32), 1e-3), time=2e-6, time_label='t = 2e-06 s')
    summary = {'snapshot_times': [2e-6], 'snapshot_labels': ['t = 2e-06 s']}
    planes, title = cut_planes_title([plane, plane], summary, ModelSpec())
    kept, kept_title = cut_planes_title([dataclasses.replace(plane, time_label='f = 5e+06 Hz')], summary, ModelSpec())
    add('cut_planes_title', len(planes) == 2 and title == 'heat: Temperature (K)  |  t = 2 µs'
        and kept_title == 'heat: Temperature (K)  |  f = 5e+06 Hz' and cut_planes_title([], summary, None) == ([], ''),
        [title, kept_title])


def _figure_checks(add):
    """Colour bar ticks at a typed step and in degrees C; the typed limits and steps of the axes, refused ones named."""
    import dataclasses

    from ..app_state.canvas_field import color_scale, colorbar_ticks, field_readout, field_title
    from ..app_state.figure_view import axis_view_entry, colorbar_step
    from .spec import ModelSpec
    values = np.linspace(293.15, 343.15, 16).reshape(4, 4)
    field = _field(values, 1e-3)
    field = dataclasses.replace(field, info=dataclasses.replace(field.info, temperature=True))
    scale = color_scale(field, values, None, fixed_low=30.0, celsius=True)
    ticks = colorbar_ticks(scale.low, scale.high, step=12.5, zero=scale.zero)
    add('celsius_scale', abs(scale.low - 303.15) < 1e-9 and [text for _, text in ticks] == ['37.5', '50.0', '62.5']
        and abs(ticks[0][0] - 310.65) < 1e-9, ticks)
    log = color_scale(field, values, None, fixed_low=300.0, color_log=True, celsius=True)
    add('log_scale_in_kelvin', log.zero == 0.0 and abs(10.0 ** log.low - 300.0) < 1e-9)
    add('too_many_ticks_automatic', len(colorbar_ticks(0.0, 1.0, step=1e-3)) < 12)
    add('celsius_texts', field_title(field, ModelSpec(), zero=scale.zero).startswith('heat: Temperature (°C)')
        and field_readout(field, values, (0.0, 1e-3, 0.0, 1e-3), None, 1e-5, 1e-5, scale.zero) == 'Temperature = 20 °C')
    extent = (0.0, 0.03)
    entry = axis_view_entry('x', ['5', '', '2.5'], 1e-3, 'mm', extent)
    add('axis_entry', entry[1] is None and np.allclose([entry[0], entry[2]], [5e-3, 2.5e-3]), entry)
    for name, texts, words in (('above', ['20', '10', ''], 'must be below'), ('outside', ['40', '50', ''], 'nothing to show'),
                               ('ticks', ['', '', '1e-5'], 'ticks'), ('negative', ['', '', '-1'], 'above 0'),
                               ('text', ['a', '', ''], 'not a number')):
        try:
            accepted = axis_view_entry('x', texts, 1e-3, 'mm', extent)
        except ValueError as exc:
            add(f'refused_{name}', words in str(exc) and str(exc).startswith('x: '), str(exc))
        else:
            add(f'refused_{name}', False, accepted)
    add('colorbar_step', colorbar_step('', 0.0, 1.0, False, 'K') == 0.0 and colorbar_step('0.25', 0.0, 1.0, False, 'K') == 0.25)


def _check_canvas_view(_results_by_name):
    """Failed sub-checks of the canvas view rules (error = their count, tolerance 0)."""
    checks = SubChecks()
    _window_checks(checks.add)
    _mesh_checks(checks.add)
    _title_checks(checks.add)
    _figure_checks(checks.add)
    return checks.result()


CANVAS_VIEW_SELFTEST_CASES = (
    SelfTestCase(
        name='canvas_view',
        label='Canvas view rules: viewport-sized field images and mesh density shading',
        description='CPU checks of the app_state canvas rules (no model run): a 2000^2 uniform field at a 900 x 700 '
                    'fit gets a 900 x 700 peak image showing a one-cell spike; a 10-cell zoom snaps to cell edges '
                    'with one pixel per cell equal to the cells; a degenerate or off-field view gives no window and '
                    '0 pixels raise; a 4000^2-pixel view stays within DISPLAY_PIXELS_MAX; a graded 3000^2 field shows '
                    'its negative spike and a deep zoom keeps pixels at least half the finest visible cell; a 1000-'
                    'cell grid at 2 lines per pixel shades with alpha 1 - (1 - a)^4 (+-1/255, no lines), denser is '
                    'darker, a zoom to 10 cells draws lines and no shade, 10 cells over 500 px draw 22 lines; '
                    'element edges shorter than MESH_LINE_MIN_PX shade and long ones stay lines in their set; the 3D '
                    'preview cut-plane title is the canvas field title with the snapshot moment, a non-time label '
                    'kept; a typed tick step and degrees C on the colour bar, title and readout; typed axis '
                    'limits and steps, and the refused ones. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_canvas_view,
        max_wall_time=60.0),
)
