"""Self-tests of the display reduction (viz.display_reduce) and its users: the block reduction rules on uniform and
graded cells (peak, signed peak, area mean, NaN, nearest = the old sampling, shapes, detail windows, element-mesh
nodes with an area mean), its temporaries and device purity (tracemalloc, a fake array module), the analysis /
display split of FieldData, 3D scene planes, the canvas display grid and title (app_state.canvas_scene /
canvas_field), the results.npz round trip of a sampled snapshot with its display image (and without, as older
files), Session.display_field / stored_field of a CPU run (the worker and snapshot paths), a polar window's
spike and its saved cells, and the classes drawn in the picture of a model; registered by study.register."""
import math
from dataclasses import replace

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_FACTORS = (1.5, 2.0, 2.5, 3.0, 3.7, 4.0, 5.0, 8.0, 16.0, 33.3)   # native cells per pixel tried
_SPIKE = 5.0


def _graded_edges(n_cells, rng, ratio=20.0):
    """Random graded edges [m]: cell widths spread over a factor `ratio`, in clusters (a refined band look)."""
    widths = np.exp(np.log(ratio) * np.sin(np.linspace(0.0, 3.0 * np.pi, n_cells)) ** 2) * rng.uniform(0.8, 1.2,
                                                                                                         n_cells)
    return np.r_[0.0, np.cumsum(widths)] * 1e-8


def _brute_reduction(values, u_edges, v_edges, n_u, n_v, mode, signed):
    """Reference reduction by loops: every cell overlapping a pixel (overlap > 0), its overlap area as mean weight."""
    out = np.full((n_u, n_v), np.nan)
    u_pixels = np.linspace(u_edges[0], u_edges[-1], n_u + 1)
    v_pixels = np.linspace(v_edges[0], v_edges[-1], n_v + 1)

    def overlaps(edges, low, high):
        cells = [c for c in range(edges.size - 1) if edges[c + 1] > low and edges[c] < high]
        return cells, [min(edges[c + 1], high) - max(edges[c], low) for c in cells]
    for i in range(n_u):
        u_cells, u_weights = overlaps(u_edges, u_pixels[i], u_pixels[i + 1])
        for j in range(n_v):
            v_cells, v_weights = overlaps(v_edges, v_pixels[j], v_pixels[j + 1])
            block = values[np.ix_(u_cells, v_cells)]
            weights = np.outer(u_weights, v_weights)
            present = ~np.isnan(block)
            if not present.any():
                continue
            if mode == 'mean':
                out[i, j] = (block[present] * weights[present]).sum() / weights[present].sum()
            elif signed:
                kept = block[present]
                out[i, j] = kept.max() if kept.max() >= -kept.min() else kept.min()
            else:
                out[i, j] = block[present].max()
    return out


def _old_nearest(edges, n_pixels):
    """The removed sampling rule (field_access_tensor._nearest_cells, canvas_scene._decimate_uniform on uniform
    cells): the cell containing each pixel centre."""
    centres = edges[0] + (np.arange(n_pixels) + 0.5) * ((edges[-1] - edges[0]) / n_pixels)
    return np.clip(np.searchsorted(edges, centres, side='right') - 1, 0, edges.size - 2)


def _main_samples(u_edges, v_edges, max_pixels):
    """(u cells, v cells) of the stored-snapshot sample rule as main (a0667f8) wrote it, restated: square pixels of
    max(finest cell, sqrt(area / max_pixels)), the cell containing each pixel centre (searchsorted 'right' - 1, no
    snap). Every saved run's sampled snapshots hold these cells: the rule must not drift."""
    width, height = float(u_edges[-1] - u_edges[0]), float(v_edges[-1] - v_edges[0])
    pixel = max(float(min(np.diff(u_edges).min(), np.diff(v_edges).min())), math.sqrt(width * height / max_pixels))
    n_u, n_v = max(1, int(width / pixel)), max(1, int(height / pixel))
    if n_u * n_v > max_pixels:
        n_u = max(1, max_pixels // n_v)
    cells = []
    for edges, count in ((u_edges, n_u), (v_edges, n_v)):
        centres = edges[0] + (np.arange(count) + 0.5) * (float(edges[-1] - edges[0]) / count)
        cells.append(np.clip(np.searchsorted(edges, centres, side='right') - 1, 0, len(edges) - 2))
    return cells


def _spike_checks(add, rng):
    """A one-cell spike (unsigned, and a negative one among positive noise on a signed field) is the shown peak
    at every reduction factor, on uniform and graded cells, wherever it sits."""
    from ..viz.display_reduce import axis_plan, reduce_to_pixels
    worst = {}
    for kind in ('uniform', 'graded'):
        n_cells = 97
        edges = (np.arange(n_cells + 1) * 1e-8 if kind == 'uniform' else _graded_edges(n_cells, rng))
        for factor in _FACTORS:
            n_pixels = max(1, int(n_cells / factor))
            plan = axis_plan(edges, n_pixels)
            misses = 0
            for _ in range(12):
                i, j = rng.integers(0, n_cells, 2)
                values = np.zeros((n_cells, n_cells), dtype=np.float32)
                values[i, j] = _SPIKE
                misses += int(reduce_to_pixels(values, plan, plan, 'peak', False).max() != _SPIKE)
                noise = rng.uniform(0.0, 1.0, (n_cells, n_cells)).astype(np.float32)
                noise[i, j] = -_SPIKE
                shown = reduce_to_pixels(noise, plan, plan, 'peak', True)
                misses += int(shown.min() != -_SPIKE)
                misses += int(np.nanmax(reduce_to_pixels(values, plan, plan, 'mean', False)) > _SPIKE)
            worst[f'{kind}_{factor:g}'] = misses
    add('spike_survives', all(count == 0 for count in worst.values()), worst)


def _rule_checks(add, rng):
    """Signed ties, area means against loops on graded cells, NaN, dtypes, nearest = the old rule, shapes, one-cell and
    empty axes, detail sub-windows."""
    from ..viz.display_reduce import (DisplayReduction, axis_plan, display_plans, display_shape, plans_reduction,
                                      reduce_to_pixels)
    block = np.array([[3.0, -4.0], [1.0, 2.0]], dtype=np.float32)
    plan = axis_plan(np.array([0.0, 1.0, 2.0]), 1)
    tie = np.array([[4.0, -4.0], [1.0, 2.0]], dtype=np.float32)
    add('signed_abs_max', float(reduce_to_pixels(block, plan, plan, 'peak', True)[0, 0]) == -4.0
        and float(reduce_to_pixels(tie, plan, plan, 'peak', True)[0, 0]) == 4.0
        and float(reduce_to_pixels(block, plan, plan, 'peak', False)[0, 0]) == 3.0)
    errors = []
    for trial in range(12):
        n_u, n_v = rng.integers(1, 30, 2)
        u_edges, v_edges = _graded_edges(int(n_u), rng), _graded_edges(int(n_v), rng, ratio=4.0)
        values = rng.normal(size=(n_u, n_v))
        values[rng.random(values.shape) < 0.15] = np.nan
        p_u, p_v = (int(count) for count in rng.integers(1, 25, 2))
        plans = axis_plan(u_edges, p_u), axis_plan(v_edges, p_v)
        for mode, signed in (('mean', False), ('peak', False), ('peak', True)):
            got = reduce_to_pixels(values, *plans, mode, signed)
            expected = _brute_reduction(values, u_edges, v_edges, p_u, p_v, mode, signed)
            same_nan = np.array_equal(np.isnan(got), np.isnan(expected))
            errors.append(float(np.nanmax(np.abs(got - expected), initial=0.0)) if same_nan else math.inf)
    add('graded_matches_loops', max(errors) <= 1e-12, max(errors))
    nan_block = np.full((4, 4), np.nan, dtype=np.float32)
    nan_block[0, 0] = 2.0
    half = axis_plan(np.arange(5.0), 2)
    shown = {mode: reduce_to_pixels(nan_block, half, half, mode, True) for mode in ('peak', 'mean')}
    add('nan_ignored', all(float(values[0, 0]) == 2.0 and np.isnan(values[1:, :]).all() and np.isnan(values[0, 1])
                           for values in shown.values()))
    doubles = rng.normal(size=(40, 40)) * 1e-35
    quarter = axis_plan(np.arange(41.0), 10)
    add('float64_kept', all(reduce_to_pixels(doubles, quarter, quarter, mode, True).dtype == np.float64
                            for mode in ('peak', 'mean', 'nearest'))
        and reduce_to_pixels(doubles.astype(np.float32), quarter, quarter, 'peak', True).dtype == np.float32)
    nearest_ok = []
    for edges in (np.arange(301.0) * 1e-8, _graded_edges(300, rng)):
        values = rng.normal(size=(300, 300)).astype(np.float32)
        for n_pixels in (7, 64, 150, 299):
            plan = axis_plan(edges, n_pixels)
            old = values[np.ix_(_old_nearest(edges, n_pixels), _old_nearest(edges, n_pixels))]
            nearest_ok.append(np.array_equal(reduce_to_pixels(values, plan, plan, 'nearest', False), old))
    add('nearest_is_old_rule', all(nearest_ok), nearest_ok)
    uniform = np.arange(2001.0) * 1e-8
    shapes = {'within': display_shape(uniform[:301], uniform[:201], 10**6),
              'over': display_shape(uniform, uniform[:1001], 250_000),
              'graded': display_shape(_graded_edges(300, rng), uniform[:301], 10**7)}
    add('display_shape', shapes['within'] == (300, 200) and shapes['over'][0] * shapes['over'][1] <= 250_000
        and abs(shapes['over'][0] / shapes['over'][1] - 2.0) < 0.01 and shapes['graded'][0] > 300
        and shapes['graded'][1] == 300, {key: list(value) for key, value in shapes.items()})
    plans = display_plans(uniform[:301], uniform[:201], 10**6)
    values = rng.normal(size=(300, 200)).astype(np.float32)
    add('identity_unreduced', reduce_to_pixels(values, *plans, 'peak', True) is values
        and plans_reduction(*plans, 'peak') is None)
    plans = display_plans(uniform[:401], uniform[:401], 10_000)
    reduction = plans_reduction(*plans, 'peak')
    add('reduction_record', reduction == DisplayReduction('peak', (4.0, 4.0), 'cells', True)
        and DisplayReduction(**reduction.record()) == reduction, reduction and reduction.record())
    one = axis_plan(np.array([0.0, 1e-6]), 5)
    column = rng.normal(size=(1, 30)).astype(np.float32)
    add('one_cell_axis', reduce_to_pixels(column, one, axis_plan(np.arange(31.0), 30), 'peak', True).shape == (5, 30))
    add('empty_axis_raises', _raises(lambda: axis_plan(np.array([0.0]), 3)))
    values = np.zeros((200, 200), dtype=np.float32)
    values[120, 51] = _SPIKE
    edges = np.arange(201.0) * 1e-8
    window = reduce_to_pixels(values, axis_plan(edges, 9, (1.0e-6, 1.3e-6)), axis_plan(edges, 4, (0.4e-6, 0.7e-6)),
                              'peak', False)
    outside = reduce_to_pixels(values, axis_plan(edges, 9, (1.3e-6, 2.0e-6)), axis_plan(edges, 4, (0.0, 2.0e-6)),
                               'peak', False)
    add('detail_window', window.shape == (9, 4) and window.max() == _SPIKE and outside.max() == 0.0)


def _point_checks(add):
    """Element-mesh rasters: a spike node shows in its pixel (peak, signed), the centre samples stay elsewhere; the
    'mean' weighs each point by its area and the centre sample by the rest of the pixel."""
    from ..viz.display_reduce import point_bins, reduce_points_into
    base = np.zeros((4, 4), dtype=np.float32)
    points = np.array([[0.1, 0.1], [0.12, 0.13], [0.6, 0.9], [2.0, 2.0]])   # the last one outside the raster
    point_values = np.array([1.0, -3.0, 2.0, 9.0])
    bins = point_bins(points, (0.0, 1.0, 0.0, 1.0), (4, 4))
    peak = reduce_points_into(base, point_values, bins, 'peak', True)
    plain = reduce_points_into(base, point_values, bins, 'peak', False)
    add('element_nodes', bins.most == 2 and float(peak[0, 0]) == -3.0 and float(plain[0, 0]) == 1.0
        and float(peak[2, 3]) == 2.0 and float(peak.sum()) == -1.0
        and np.array_equal(reduce_points_into(base, np.ones(4), bins, 'nearest', False), base))
    small = reduce_points_into(base, point_values, bins, 'mean', False, np.full(4, 0.02), 0.0625)
    large = reduce_points_into(base, point_values, bins, 'mean', False, np.full(4, 0.05), 0.0625)
    add('element_mean_area_weighted', abs(float(small[0, 0]) + 0.64) < 1e-6 and abs(float(large[0, 0]) + 1.0) < 1e-6
        and abs(float(small[2, 3]) - 0.64) < 1e-6
        and _raises(lambda: reduce_points_into(base, point_values, bins, 'mean', False)),
        [float(small[0, 0]), float(large[0, 0]), float(small[2, 3])])


def _split_checks(add):
    """Analysis reads refuse a peak / mean image, display reads take the display image; a blank field is NaN in
    both."""
    from ..core.renderer import FieldInfo
    from ..viz.display_reduce import DisplayReduction
    from .field_data import FieldData, analysis_data, blank_field, display_data
    info = FieldInfo('T', 'T', 'K')
    extent = (0.0, 1.0, 0.0, 1.0)
    samples = FieldData('heat', 'T', np.ones((5, 4), dtype=np.float32), extent, info, 0.0, None,
                        native_shape=(15, 10), reduction=DisplayReduction('nearest', (3.0, 2.5)))
    shown = FieldData('heat', 'T', np.full((5, 4), 2.0, dtype=np.float32), extent, info, 0.0, None,
                      native_shape=(15, 10), reduction=DisplayReduction('peak', (3.0, 2.5)))
    stored = FieldData('heat', 'T', samples.values, extent, info, 0.0, None, native_shape=(15, 10),
                       reduction=samples.reduction, display=shown)
    mean = FieldData('heat', 'T', shown.values, extent, info, 0.0, None,
                     reduction=DisplayReduction('mean', (2.0, 2.0)))
    analysed = analysis_data(stored, 'self-test')
    blank = blank_field(stored)
    add('analysis_display_split', display_data(stored) is shown and display_data(samples) is samples
        and analysed.display is None and analysed.values is stored.values
        and _raises(lambda: analysis_data(shown, 'self-test')) and _raises(lambda: analysis_data(mean, 'self-test'))
        and np.isnan(blank.values).all() and np.isnan(blank.display.values).all())


def _scene_plane_checks(add, rng):
    """viz.scene_figure: a 3D cut plane above plane_cells reduces by peak (a one-cell spike shows, a signed field keeps
    its sign), within plane_cells it is drawn cell by cell."""
    from ..core.renderer import FieldInfo
    from ..viz.scene_figure import _plane_quads
    from .field_data import FieldData
    results = {}
    for signed in (False, True):
        values = rng.uniform(0.0, 1.0, (300, 170)).astype(np.float32)
        values[211, 37] = -_SPIKE if signed else _SPIKE
        plane = FieldData('em', 'ez', values, (0.0, 3e-6, 0.0, 1.7e-6), FieldInfo('ez', 'E z', 'V/m', signed=signed),
                          0.0, None, plane=('z', 1e-6), axes=('x', 'y'))
        quads, shown = _plane_quads(plane, 1e-6, 4096)
        results[signed] = (int(quads.shape[0]), float(shown.min() if signed else shown.max()))
    small = FieldData('heat', 'T', values[:40, :30], (0.0, 4e-7, 0.0, 3e-7), FieldInfo('T', 'T', 'K'), 0.0, None,
                      plane=('z', 1e-6), axes=('x', 'y'))
    _, kept = _plane_quads(small, 1e-6, 4096)
    add('scene_plane_peak', results[False][0] <= 4096 and results[False][1] == _SPIKE
        and results[True][0] <= 4096 and results[True][1] == -_SPIKE
        and np.array_equal(kept, values[:40, :30].astype(np.float64).ravel()), results)


def _temporary_checks(add, rng):
    """reduce_to_pixels allocates no more than reduction_temporaries (tracemalloc of the numpy allocations, the plans
    made first) on uniform and graded planes, signed peak (the bound's case)."""
    import tracemalloc

    from ..viz.display_reduce import display_plans, reduce_to_pixels, reduction_temporaries
    ratios = {}
    for name, u_edges, v_edges in (('uniform', np.arange(1201.0) * 1e-8, np.arange(801.0) * 1e-8),
                                   ('graded', _graded_edges(900, rng), _graded_edges(500, rng, ratio=4.0)),
                                   ('graded_finer_pixels', _graded_edges(120, rng), _graded_edges(90, rng))):
        values = rng.normal(size=(u_edges.size - 1, v_edges.size - 1)).astype(np.float32)
        plans = display_plans(u_edges, v_edges, 20_000)
        bound = reduction_temporaries(u_edges, v_edges, 20_000) * values.itemsize
        tracemalloc.start()
        try:
            reduce_to_pixels(values, *plans, 'peak', True)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        ratios[name] = round(peak / bound, 3) if bound else math.inf
    add('temporaries_bounded', all(ratio <= 1.0 for ratio in ratios.values()), ratios)


class _HostRead(Exception):
    """A fake device array was read on the host (_fake_xp_checks)."""


class _FakeArray:
    """A 'device' array of _FakeXp: arithmetic, comparisons and indexing stay fake; any host read raises _HostRead."""

    def __init__(self, data):
        self.data = data

    shape = property(lambda self: self.data.shape)
    ndim = property(lambda self: self.data.ndim)
    dtype = property(lambda self: self.data.dtype)
    size = property(lambda self: self.data.size)

    def _host(self, *_args, **_kwargs):
        raise _HostRead('a fake device array was read on the host')

    __array__ = __float__ = __int__ = __bool__ = __index__ = __iter__ = tolist = item = get = _host

    def __getitem__(self, index):
        return _FakeArray(self.data[_unwrapped(index)])

    def __setitem__(self, index, value):
        self.data[_unwrapped(index)] = _unwrapped(value)

    def astype(self, dtype, copy=True):
        return _FakeArray(self.data.astype(dtype, copy=copy))

    def copy(self):
        return _FakeArray(self.data.copy())

    def __neg__(self):
        return _FakeArray(-self.data)

    def __invert__(self):
        return _FakeArray(~self.data)


def _unwrapped(value):
    if isinstance(value, _FakeArray):
        return value.data
    if isinstance(value, (tuple, list)):
        return type(value)(_unwrapped(item) for item in value)
    return value


def _fake_operator(name):
    def operation(self, other):
        return _FakeArray(getattr(self.data, name)(_unwrapped(other)))
    return operation


for _operator in ('__add__', '__radd__', '__sub__', '__rsub__', '__mul__', '__rmul__', '__truediv__', '__rtruediv__',
                  '__gt__', '__ge__', '__lt__', '__le__', '__eq__', '__ne__', '__and__', '__or__'):
    setattr(_FakeArray, _operator, _fake_operator(_operator))


class _FakeXp:
    """numpy behind a recording facade (cupy's role in display_reduce, without a GPU): every call is logged by name,
    its array arguments unwrapped and its array results wrapped."""
    ndarray = _FakeArray
    nan = np.nan

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        function = getattr(np, name)

        def call(*args, **kwargs):
            self.calls.append(name)
            result = function(*_unwrapped(args), **{key: _unwrapped(value) for key, value in kwargs.items()})
            if isinstance(kwargs.get('out'), _FakeArray):
                return kwargs['out']
            return _FakeArray(result) if isinstance(result, np.ndarray) else result
        return call


def _fake_xp_checks(add, rng):
    """reduce_to_pixels on a fake array module (_FakeXp standing in for cupy): every mode on uniform and graded planes
    with NaN gives the numpy result with no host read of a device array (no implicit numpy conversion, no
    float() / bool() sync), and a second reduction through the same plans converts nothing (asarray on the first
    only)."""
    from ..viz import display_reduce
    from ..viz.display_reduce import display_plans, reduce_to_pixels
    xp = _FakeXp()
    original = display_reduce.array_module_of
    display_reduce.array_module_of = lambda array: xp if isinstance(array, _FakeArray) else original(array)
    report = {}
    try:
        for name, u_edges, v_edges in (('uniform', np.arange(301.0) * 1e-8, np.arange(201.0) * 1e-8),
                                       ('graded', _graded_edges(300, rng), _graded_edges(200, rng, ratio=4.0))):
            values = rng.normal(size=(u_edges.size - 1, v_edges.size - 1)).astype(np.float32)
            values[rng.random(values.shape) < 0.05] = np.nan
            plans = display_plans(u_edges, v_edges, 2_000)
            for mode, signed in (('peak', True), ('peak', False), ('mean', False), ('nearest', False)):
                try:
                    got = reduce_to_pixels(_FakeArray(values), *plans, mode, signed)
                    expected = reduce_to_pixels(values, *plans, mode, signed)
                    report[f'{name}_{mode}_{signed}'] = (isinstance(got, _FakeArray)
                                                         and np.array_equal(got.data, expected, equal_nan=True))
                except _HostRead as exc:
                    report[f'{name}_{mode}_{signed}'] = str(exc)
            start = len(xp.calls)
            reduce_to_pixels(_FakeArray(values), *plans, 'peak', True)
            report[f'{name}_second_conversions'] = xp.calls[start:].count('asarray')
    finally:
        display_reduce.array_module_of = original
    add('fake_xp_no_host_reads', all(value is True for key, value in report.items() if 'second' not in key)
        and all(value == 0 for key, value in report.items() if 'second' in key), report)


def _canvas_checks(add, rng):
    """app_state display grid of a large uniform and a graded field: the spike shown, native cells kept for readout
    and detail, extent unchanged, the reduction in the field title; a field within the grid budget shows as it is."""
    from ..app_state import canvas_scene
    from ..app_state.canvas_field import field_title
    from ..core.renderer import FieldInfo
    from .field_data import FieldData
    from .spec import ModelSpec
    info = FieldInfo('T', 'Temperature', 'K')
    values = np.zeros((3000, 1500), dtype=np.float32)
    values[2111, 777] = _SPIKE
    field = FieldData('heat', 'T', values, (0.0, 3e-5, 0.0, 1.5e-5), info, 0.0, None)
    shown, extent, native = canvas_scene.display_grid(field)
    title = field_title(field, ModelSpec())
    add('canvas_uniform', shown.size <= canvas_scene.DISPLAY_PIXELS_MAX and shown.max() == _SPIKE
        and extent == field.extent and native is not None and native.values is values
        and title.endswith('|  1 px ≈ 1.1×1.1 cells (peak)'), {'shape': list(shown.shape), 'title': title})
    edges = _graded_edges(400, rng)
    centres = 0.5 * (edges[1:] + edges[:-1])
    graded = np.zeros((400, 400), dtype=np.float32)
    graded[201, 13] = -_SPIKE
    field = FieldData('em', 'ez', graded, (0.0, edges[-1], 0.0, edges[-1]), FieldInfo('ez', 'E z', 'V/m', signed=True),
                      0.0, None, x_centers=centres, y_centers=centres)
    shown, extent, native = canvas_scene.display_grid(field)
    add('canvas_graded', shown.min() == -_SPIKE and np.allclose(extent, field.extent, rtol=1e-12, atol=0.0)
        and native is not None and np.array_equal(native.x_centers, centres)
        and float(native.values[native.cell_indices(centres[201], centres[13])]) == -_SPIKE,
        {'shape': list(shown.shape), 'title': field_title(field, ModelSpec())})
    small = FieldData('heat', 'T', values[:300, :300], (0.0, 3e-6, 0.0, 3e-6), info, 0.0, None)
    shown, _, native = canvas_scene.display_grid(small)
    add('canvas_within_budget', shown is small.values and native is None
        and '1 px' not in field_title(small, ModelSpec()))


def _round_trip_checks(add):
    """A sampled snapshot keeps its values, reduction and display image through results.npz; the same file without
    the display entries (as saved before display images) loads with none."""
    import json
    import tempfile
    from pathlib import Path

    from ..core.renderer import FieldInfo
    from ..io.results_io import ResultsData, load_results, save_results
    from ..viz.display_reduce import DisplayReduction
    from .field_data import FieldData
    from .session import Snapshot
    from .spec import DomainSpec, FeatureSpec, ModelSpec, PhysicsSpec
    reduction = DisplayReduction('nearest', (3.0, 2.5), 'cells', False)
    shown_reduction = DisplayReduction('peak', (3.0, 2.5), 'cells', False)
    values = np.arange(20, dtype=np.float32).reshape(5, 4)
    info, extent = FieldInfo('T', 'T', 'K'), (0.0, 1.0, 0.0, 1.0)
    display = FieldData('heat', 'T', values + 0.5, extent, info, 0.0, None, native_shape=(15, 10),
                        reduction=shown_reduction)
    field = FieldData('heat', 'T', values, extent, info, 0.0, None, native_shape=(15, 10), reduction=reduction,
                      display=display)
    # a feature that keeps a copy of a file it read: the saved model names the copy, the spec at hand does not change
    reader = FeatureSpec('left', 'earlier_vortices', [], {'start_from': '../earlier'})
    spec = ModelSpec(title='kept file', domain=DomainSpec(size_x=1.0, size_y=1.0), geometry=[],
                     physics=[PhysicsSpec('film', 'superfluid_film', features=[reader])])
    kept = {'kind': 'table', 'columns': ['number'], 'units': ['1'], 'rows': [[1]], 'export_file': 'left.start.json',
            'export_text': '{}', 'export_param': 'start_from'}
    data = ResultsData(summary={'status': 'completed'}, snapshots=[Snapshot(time=0.0, fields={'heat.T': field})],
                       spec=spec, results={'film.left': kept})
    with tempfile.TemporaryDirectory() as directory:
        save_results(directory, data)
        add('saved_model_names_the_copy', load_results(directory).spec.physics[0].features[0].params['start_from']
            == 'left.start.json' and (Path(directory) / 'left.start.json').is_file()
            and reader.params['start_from'] == '../earlier')
        loaded = load_results(directory).snapshots[0].fields['heat.T']
        path = Path(directory) / 'results.npz'
        with np.load(path, allow_pickle=False) as npz:
            arrays = {name: npz[name] for name in npz.files if not name.endswith('/display')}
        metadata = json.loads(str(arrays['metadata']))
        for snapshot in metadata['snapshots']:
            for entries in snapshot['fields'].values():
                del entries['display']
        arrays['metadata'] = np.array(json.dumps(metadata))
        np.savez(path, **arrays)
        old = load_results(directory).snapshots[0].fields['heat.T']
    add('npz_round_trip', loaded.reduction == reduction and loaded.native_shape == (15, 10)
        and np.array_equal(loaded.values, values) and loaded.display is not None
        and np.array_equal(loaded.display.values, values + 0.5) and loaded.display.reduction == shown_reduction
        and loaded.display.native_shape == (15, 10) and loaded.display.extent == extent,
        None if loaded.reduction is None else loaded.reduction.record())
    add('npz_old_file', old.display is None and old.reduction == reduction and np.array_equal(old.values, values))


def _raises(call):
    try:
        call()
    except ValueError:
        return True
    return False


def _check_display_reduction(_results_by_name):
    """Failed sub-checks of the reduction rules (error = their count, tolerance 0)."""
    rng = np.random.default_rng(20261204)
    checks = SubChecks()
    _spike_checks(checks.add, rng)
    _rule_checks(checks.add, rng)
    _point_checks(checks.add)
    _split_checks(checks.add)
    _scene_plane_checks(checks.add, rng)
    _temporary_checks(checks.add, rng)
    _fake_xp_checks(checks.add, rng)
    _canvas_checks(checks.add, rng)
    _round_trip_checks(checks.add)
    return checks.result()


def _check_session_display(_results_by_name):
    """Session.display_field of the heated_slab template run on the CPU: peak / nearest / mean against the native
    window values (error = failed sub-checks, tolerance 0)."""
    from ..viz.display_reduce import axis_plan, reduce_to_pixels
    from .field_data import analysis_data, display_data
    from .study import RunControl, StudyFailed, release_session, run_study
    from .templates import make_template
    spec = make_template('heated_slab')
    spec.title = 'Self-test: display reduction of a live session'
    spec.solver_defaults.backend = 'cpu'
    events = []
    session = run_study(spec, events.append, RunControl(live_results=False))
    checks = SubChecks()
    try:
        failed = [event.message for event in events if isinstance(event, StudyFailed)]
        if failed:
            raise RuntimeError(f'study failed: {failed[-1]}')
        native = session.field('T', 'heat')
        values = np.asarray(native.values)
        meshes = session.mesh_arrays()
        edges = [meshes[native.mesh][f'{axis}_edges'] for axis in ('x', 'y')]   # window edges, Domain coordinates
        shown = {mode: session.display_field('T', 'heat', max_pixels=100, reduction=mode)
                 for mode in (None, 'nearest', 'mean')}
        n_u, n_v = shown[None].values.shape
        reduction = shown[None].reduction
        checks.add('shape_and_record', n_u * n_v <= 100 and shown[None].native_shape == values.shape
                   and reduction is not None and reduction.mode == 'peak' and reduction.exact
                   and abs(reduction.per_pixel[0] - values.shape[0] / n_u) < 1e-6
                   and shown[None].extent == native.extent,
                   {'shape': [n_u, n_v], 'reduction': None if reduction is None else reduction.record()})
        checks.add('peak_is_native_max', float(shown[None].values.max()) == float(values.max())
                   and float(shown[None].values.min()) >= float(values.min()))
        plans = axis_plan(edges[0], n_u), axis_plan(edges[1], n_v)
        old = values[np.ix_(_old_nearest(edges[0], n_u), _old_nearest(edges[1], n_v))]
        checks.add('nearest_is_old_rule', np.array_equal(shown['nearest'].values, old))
        expected_mean = reduce_to_pixels(values.astype(np.float64), *plans, 'mean', False)
        checks.add_error('mean_matches_host', float(np.max(np.abs(shown['mean'].values - expected_mean)
                                                            / np.max(np.abs(values)))), 1e-6)
        whole = session.display_field('T', 'heat', max_pixels=10**7)
        checks.add('unreduced_within_budget', whole.reduction is None and whole.native_shape is None
                   and np.array_equal(whole.values, values))
        stored = session.stored_field('T', 'heat', max_pixels=100)
        u_cells, v_cells = (_main_samples(edges[0], edges[1], 100)[axis] for axis in (0, 1))
        checks.add('stored_samples_are_main_rule', np.array_equal(stored.values, values[np.ix_(u_cells, v_cells)])
                   and stored.reduction is not None and stored.reduction.mode == 'nearest'
                   and analysis_data(stored, 'self-test') is not None,
                   None if stored.reduction is None else stored.reduction.record())
        checks.add('stored_display_is_peak', stored.display is not None
                   and np.array_equal(stored.display.values, shown[None].values)
                   and stored.display.reduction == shown[None].reduction and display_data(stored) is stored.display
                   and _raises(lambda: analysis_data(stored.display, 'self-test')))
        cells = session.stored_field('T', 'heat', max_pixels=100, cells=True)
        checks.add('stored_cells_unreduced', cells.display is None and cells.reduction is None
                   and np.array_equal(cells.values, values))
    finally:
        release_session(None, session)
    return checks.result()


def _saved_cells_checks(add, session):
    """results.npz holds the (r, angle) cells of a polar snapshot, no picture; loading gives the same cells and draws
    the same pictures. A field of one value takes one number."""
    import tempfile
    from pathlib import Path

    from ..io.results_io import ResultsData, load_results, save_results
    from .field_data import FieldData
    snapshot = session.snapshots[-1]
    kept = snapshot.fields['heat.T']
    even = FieldData('heat', 'even', np.full((300, 200), 0.1, dtype=np.float32), (0.0, 1.0, 0.0, 1.0), kept.info, 0.0,
                     None)
    snapshots = [replace(snapshot, fields={'heat.T': kept, 'heat.even': even})]
    with tempfile.TemporaryDirectory() as directory:
        save_results(directory, ResultsData(summary={'status': 'completed'}, snapshots=snapshots))
        fields = load_results(directory).snapshots[0].fields
        with np.load(Path(directory) / 'results.npz', allow_pickle=False) as npz:
            sizes = {name: npz[name].size for name in npz.files if name.startswith('snapshot/')}
    loaded = fields['heat.T']
    cells = session.field('T', 'heat', native=True).values
    add('polar_saved_cells', np.array_equal(loaded.native_cells().values, cells)
        and np.array_equal(loaded.values, kept.values, equal_nan=True)
        and np.array_equal(loaded.display.values, kept.display.values, equal_nan=True)
        and sizes['snapshot/0/heat.T/cells'] == cells.size < kept.values.size, sizes)
    add('one_value_is_one_number', sizes['snapshot/0/heat.even/values'] == 1
        and np.array_equal(fields['heat.even'].values, even.values), sizes)


def _check_polar_display(_results_by_name):
    """A one-cell spike on a polar window survives the display image (the cells binned per pixel by their
    drawing-plane centres), the stored snapshot keeps the containing-cell samples with that image as display
    (error = failed sub-checks, tolerance 0)."""
    from .selftests_conformal_polar import _polar_heat_spec
    from .study import RunControl, StudyFailed, release_session, run_study
    spec = _polar_heat_spec('held')
    spec.title = 'Self-test: polar display reduction'
    events = []
    session = run_study(spec, events.append, RunControl(live_results=False))
    checks = SubChecks()
    rng = np.random.default_rng(20261205)
    try:
        failed = [event.message for event in events if isinstance(event, StudyFailed)]
        if failed:
            raise RuntimeError(f'study failed: {failed[-1]}')
        access = session.access
        renderer = access.view.renderer('heat')
        shape = session.field('T', 'heat', native=True).values.shape
        misses, plain_misses = {}, {}
        for max_pixels in (150, 600, 2400):
            misses[max_pixels] = plain_misses[max_pixels] = 0
            for _ in range(20):
                values = np.zeros(shape, dtype=np.float32)
                values[tuple(rng.integers(0, count) for count in shape)] = _SPIKE
                stored = access._mapped_field_data('heat', 'T', renderer, values, max_pixels, None, 'peak',
                                                   samples=True)
                plain = access._mapped_field_data('heat', 'T', renderer, values, max_pixels)
                shown = stored.display if stored.display is not None else stored
                misses[max_pixels] += int(np.nanmax(shown.values) != _SPIKE)
                plain_misses[max_pixels] += int(np.nanmax(plain.values) != _SPIKE)
                if not np.array_equal(stored.values, plain.values, equal_nan=True):
                    misses[max_pixels] += 1   # the stored values are the containing-cell samples
        checks.add('polar_spike_survives', all(count == 0 for count in misses.values()),
                   {'peak_misses': misses, 'containing_cell_misses (no check)': plain_misses})
        shown = session.display_field('T', 'heat', max_pixels=150)
        stored = session.stored_field('T', 'heat', max_pixels=150)
        checks.add('polar_records', shown.reduction is not None and shown.reduction.mode == 'peak'
                   and stored.reduction is not None and stored.reduction.mode == 'nearest'
                   and stored.display is not None and np.array_equal(stored.display.values, shown.values,
                                                                     equal_nan=True),
                   None if shown.reduction is None else shown.reduction.record())
        _saved_cells_checks(checks.add, session)
    finally:
        release_session(None, session)
    return checks.result()


def _check_setup_picture_classes(_results_by_name):
    """Read from the code, no model: EM physics on a 2D tensor mesh against drawn_em_classes, and the source / monitor
    classes named in their add_* methods against those the Visualizer names in its drawing methods."""
    import ast
    import importlib
    import inspect

    from ..core.solver_base import PhysicsSolver
    from ..physics.em.solvers.fdtd_2d_base import _YeeEngine2DBase
    from ..physics.em.solvers.fem_em_base import TriangleEMPhysics
    from ..physics.eme.solver import EMEBase
    from ..viz.visualization import Visualizer, drawn_em_classes
    checks = SubChecks()

    def subclasses(cls):
        return {cls}.union(*(subclasses(child) for child in cls.__subclasses__()))
    packages = tuple(f'open_sol.physics.{name}.' for name in ('em', 'eme', 'nlfd'))
    not_drawn = subclasses(TriangleEMPhysics) | subclasses(_YeeEngine2DBase) | {EMEBase}   # triangles, engines, a base
    physics_classes = {cls for cls in subclasses(PhysicsSolver) if f'{cls.__module__}.'.startswith(packages)
                       and not cls.__name__.endswith('3D')} - not_drawn
    checks.add('the EM physics on 2D tensor meshes are drawn_em_classes', physics_classes == set(drawn_em_classes()),
               sorted(cls.__name__ for cls in physics_classes ^ set(drawn_em_classes())))
    words = ('Source', 'Phasor', 'Current', 'Beam', 'Wave', 'Monitor', 'Probe', 'Objective', 'Spectrum', 'Far', 'Trap',
             'Bead')
    held = []
    for cls in {base for cls in physics_classes for base in cls.__mro__ if base.__module__.startswith('open_sol')}:
        module = importlib.import_module(cls.__module__)
        tree = next(node for node in ast.walk(ast.parse(inspect.getsource(module)))
                    if isinstance(node, ast.ClassDef) and node.name == cls.__name__)
        for method in tree.body:
            if isinstance(method, ast.FunctionDef) and method.name.lstrip('_').startswith('add_'):
                for node in ast.walk(method):
                    if isinstance(node, ast.Name):
                        held.append(getattr(module, node.id, None))
                    elif isinstance(node, ast.ImportFrom):
                        source = importlib.import_module('.' * node.level + node.module, module.__package__)
                        held.extend(getattr(source, alias.name) for alias in node.names)
    held = {cls for cls in held if inspect.isclass(cls) and cls.__name__.endswith(words)}
    drawn = {name for method in (Visualizer._annotate_sources, Visualizer._annotate_monitors, Visualizer._draw_sphere)
             for name in (*method.__code__.co_varnames, *method.__code__.co_cellvars)}
    missing = [cls.__name__ for cls in held if drawn.isdisjoint(base.__name__ for base in cls.__mro__)]
    checks.add('the add_* methods name at least 50 classes', len(held) >= 50, len(held))
    checks.add('each source and monitor class, or a base of it, has a branch in the Visualizer', not missing, missing)
    return checks.result()


DISPLAY_SELFTEST_CASES = (
    SelfTestCase(
        name='setup_picture_classes',
        label='Picture of the model: every light source and monitor has its drawing',
        description='No model and no solve: the EM physics classes on 2D tensor meshes equal '
                    'viz.visualization.drawn_em_classes, and every source and monitor class named in their add_* '
                    'methods, or a base class of it, is named in the drawing methods of the Visualizer (with a '
                    'drawing, or as one without a place on the grid). error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_setup_picture_classes,
        backends=('cpu',),
        max_wall_time=30.0),
    SelfTestCase(
        name='display_reduction',
        label='Display reduction: peak-preserving pixels of large and graded fields',
        description='CPU checks of viz.display_reduce (no model run): a one-cell spike (and a negative one among '
                    'positive noise on a signed field) is the shown extreme at 1.5 to 33 native cells per pixel on '
                    'uniform and graded cells; signed peak keeps the larger magnitude (+ on ties); peak, signed peak '
                    'and the overlap-area mean equal loop references on random graded cells with NaN (1e-12); an '
                    'all-NaN pixel is NaN; float64 stays float64; nearest equals the removed pixel-centre sampling; '
                    'display_shape keeps a uniform field within budget and its aspect above it; a sub-window (detail '
                    'image) shows only its own cells; element-mesh nodes reduce into their pixels; the app_state '
                    'display grid shows the spike of a 4.5 M-cell uniform and a graded field with the native cells '
                    'kept and the reduction in the title; the element-mesh mean is area weighted; analysis_data '
                    'refuses a peak / mean image and display_data takes FieldData.display; a 3D scene plane above '
                    'plane_cells shows a one-cell spike (viz.scene_figure); reduce_to_pixels allocates within '
                    'reduction_temporaries (tracemalloc) and runs on a fake array module with no host read and no '
                    'second plan conversion; a sampled snapshot keeps values, reduction and display image through '
                    'results.npz and a file without display entries loads. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=no_runs,
        check=_check_display_reduction,
        max_wall_time=60.0),
    SelfTestCase(
        name='display_field_session',
        label='Display reduction: Session.display_field of a CPU run',
        description='The heated_slab template (stationary heat, 100 x 10 cells) run on the CPU inside the check; '
                    'display_field at 100 pixels: shape and DisplayReduction record (peak, cells per pixel), the '
                    'shown maximum equals the native maximum, nearest equals the removed pixel-centre sampling of '
                    'the native cells, mean equals display_reduce on the host copy (1e-6 relative, float32), and '
                    'a budget above the window returns the native cells unreduced; Session.stored_field at 100 '
                    'pixels holds the cell under each pixel centre exactly as main sampled snapshots (a restated '
                    'reference of that rule) with the peak display_field image as FieldData.display (analysis_data '
                    'refuses that image), and with cells the native cells and no display image. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_session_display,
        backends=('cpu',),
        max_wall_time=120.0),
    SelfTestCase(
        name='display_field_polar',
        label='Display reduction: a one-cell spike on a polar window',
        description='The conformal polar heat model (60 x 80 logical cells) run on the CPU inside the check; a '
                    'one-cell spike at 20 random cells is the maximum of the display image at 150, 600 and 2400 '
                    'pixels (cells binned per pixel by their drawing-plane centres, reduce_points_into peak) while '
                    'the stored values stay the containing-cell samples; display_field and stored_field record peak '
                    'and nearest, the stored display image equals display_field; results.npz holds the cells '
                    'of the snapshot and gives the same pictures back, a field of one value takes one number. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_polar_display,
        backends=('cpu',),
        max_wall_time=120.0),
)
