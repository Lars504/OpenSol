"""Self-tests of the display reduction (viz.display_reduce) and its users: the block reduction rules on uniform and
graded cells (peak, signed peak, area mean, NaN, nearest = the old sampling, shapes, detail windows, element-mesh
nodes), the canvas display grid and title (app_state.canvas_scene / canvas_field), the results.npz round trip of a
reduced snapshot, and Session.display_field of a CPU run (the worker path); registered by study.register."""
import math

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
    """Element-mesh rasters: a spike node shows in its pixel (peak, signed), the centre samples stay elsewhere."""
    from ..viz.display_reduce import point_bins, reduce_points_into
    base = np.zeros((4, 4), dtype=np.float32)
    points = np.array([[0.1, 0.1], [0.12, 0.13], [0.6, 0.9], [2.0, 2.0]])   # the last one outside the raster
    bins = point_bins(points, (0.0, 1.0, 0.0, 1.0), (4, 4))
    peak = reduce_points_into(base, np.array([1.0, -3.0, 2.0, 9.0]), bins, 'peak', True)
    plain = reduce_points_into(base, np.array([1.0, -3.0, 2.0, 9.0]), bins, 'peak', False)
    mean = reduce_points_into(base, np.array([1.0, -3.0, 2.0, 9.0]), bins, 'mean', False)
    add('element_nodes', bins.most == 2 and float(peak[0, 0]) == -3.0 and float(plain[0, 0]) == 1.0
        and float(peak[2, 3]) == 2.0 and float(peak.sum()) == -1.0 and abs(float(mean[0, 0]) + 2.0 / 3.0) < 1e-6
        and np.array_equal(reduce_points_into(base, np.ones(4), bins, 'nearest', False), base))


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
    """A reduced snapshot keeps its reduction through results.npz."""
    import tempfile

    from ..core.renderer import FieldInfo
    from ..io.results_io import ResultsData, load_results, save_results
    from ..viz.display_reduce import DisplayReduction
    from .field_data import FieldData
    from .session import Snapshot
    reduction = DisplayReduction('peak', (3.0, 2.5), 'cells', False)
    field = FieldData('heat', 'T', np.ones((5, 4), dtype=np.float32), (0.0, 1.0, 0.0, 1.0), FieldInfo('T', 'T', 'K'),
                      0.0, None, native_shape=(15, 10), reduction=reduction)
    data = ResultsData(summary={'status': 'completed'}, snapshots=[Snapshot(time=0.0, fields={'heat.T': field})])
    with tempfile.TemporaryDirectory() as directory:
        save_results(directory, data)
        loaded = load_results(directory).snapshots[0].fields['heat.T']
    add('npz_round_trip', loaded.reduction == reduction and loaded.native_shape == (15, 10),
        None if loaded.reduction is None else loaded.reduction.record())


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
    _canvas_checks(checks.add, rng)
    _round_trip_checks(checks.add)
    return checks.result()


def _check_session_display(_results_by_name):
    """Session.display_field of the heated_slab template run on the CPU: peak / nearest / mean against the native
    window values (error = failed sub-checks, tolerance 0)."""
    from ..viz.display_reduce import axis_plan, reduce_to_pixels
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
    finally:
        release_session(None, session)
    return checks.result()


DISPLAY_SELFTEST_CASES = (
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
                    'kept and the reduction in the title; a reduced snapshot keeps its reduction through '
                    'results.npz. error = number of failed sub-checks, tolerance 0.',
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
                    'a budget above the window returns the native cells unreduced. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_session_display,
        backends=('cpu',),
        max_wall_time=120.0),
)
