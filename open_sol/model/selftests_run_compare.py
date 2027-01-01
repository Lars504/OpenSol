"""CPU self-test of the Compare runs rules (app_state.run_compare, the browser's Compare runs view) on synthetic runs:
the model diff lists exactly the settings that differ, cost ratios and bars, derived differences, curves keep a run's
colour slot when it lacks the curve, and field differences (same cells: direct; other cells: a common grid) with
their max |difference| and rms; registered by study.register."""
import math

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs


def _field(nu, nv, value, extent=(0.0, 1.0, 0.0, 0.5), slope=1.0):
    """A uniform-cell FieldData of value + slope * x (nu x nv cells over extent)."""
    import numpy as np
    from ..core.renderer import FieldInfo
    from .field_data import FieldData
    u = extent[0] + (np.arange(nu) + 0.5) * (extent[1] - extent[0]) / nu
    values = (value + slope * u[:, None] + np.zeros((1, nv))).astype(np.float32)
    return FieldData(physics='heat', component='T', values=values, extent=extent,
                     info=FieldInfo(name='T', label='Temperature', unit='K'), time=0.0, time_label=None)


def _model_checks(add):
    import copy
    from ..app_state import run_compare
    from ..physics.heat.selftests import heated_slab_spec
    from .schema import get_registry
    registry = get_registry()
    first = heated_slab_spec()
    same = run_compare.model_differences([first, copy.deepcopy(first)], registry)
    add('same_models_no_rows', same == [], same)
    second = copy.deepcopy(first)
    second.title = 'Another title'
    second.solver_defaults.backend = 'cpu' if first.solver_defaults.backend != 'cpu' else 'gpu'
    rows = [(group['section'], row['item'], row['setting'], row['texts'])
            for group in run_compare.model_differences([first, second, None], registry) for row in group['rows']]
    add('changed_rows_only', [row[:3] for row in rows] == [('Model', 'Model', 'Title'),
                                                           ('Solvers', 'All solvers', 'Run on')], rows)
    add('no_model_column', all(row[3][2] == run_compare.NO_VALUE for row in rows), rows)


def _summary_checks(add):
    from ..app_state import run_compare
    summaries = [{'status': 'completed', 'wall_time': 2.0, 'derived': {'Q': 2.0},
                  'derived_curves': {'c': {'x': [0.0, 1.0], 'y': [1.0, 2.0], 'label': 'c', 'x_label': 't'}}},
                 {'status': 'completed', 'wall_time': 1.0, 'derived': {'Q': 2.2}},
                 None]
    total = next(row for row in run_compare.cost_rows(summaries) if row['label'] == 'Total')
    add('cost_ratio', total['ratios'] == [run_compare.REFERENCE_TEXT, '×0.5', ''], total['ratios'])
    add('cost_fractions', total['fractions'] == [1.0, 0.5, None], total['fractions'])
    on_card = {'build': {'gpu_peak_bytes': 30, 'gpu_estimate': {'gpu_external': 0}},
               'run_memory': {'measured_bytes': 50}, 'external_memory': {'measured_bytes': 7},
               'run_times': {'backend': 'gpu', 'passes': []}}
    builds = [{'reused_build': False}] * 2
    peaks = [run_compare.card_peak(summary) for summary in (
        on_card, {**on_card, 'external_memory': None}, {**on_card, 'run_memory': None},
        {**on_card, 'run_times': {'backend': 'gpu', 'passes': builds}})]
    add('card_peak', peaks == [57.0, 50.0, None, None], peaks)
    cells = run_compare.derived_rows(summaries)[0]['cells']
    add('derived_relative', cells[1]['relative'] == '+10 %' and cells[2]['value'] == run_compare.NO_VALUE,
        [cell['relative'] for cell in cells])
    labels = run_compare.run_labels(['a', 'a', 'b'])
    add('unique_labels', len(set(labels)) == 3, labels)
    plots, notes = run_compare.compare_curves('derived_curve:c', labels, summaries)
    series = plots[0][1]['series'] if plots else {}
    add('curve_slot_kept', list(series) == labels and all(math.isnan(v) for v in series[labels[1]]) and len(notes) == 2,
        {'series': list(series), 'notes': notes})


def _field_checks(add):
    import numpy as np
    from ..app_state import run_compare
    reference = _field(20, 4, 3.0)
    direct = run_compare.field_difference(reference, _field(20, 4, 3.25))
    add('same_cells_direct', direct['same_cells'] and abs(direct['max_abs'] - 0.25) < 1e-6
        and abs(direct['rms'] - 0.25) < 1e-6 and direct['field'].values.shape == (20, 4), direct['note'])
    coarse = run_compare.field_difference(_field(20, 4, 3.0, slope=0.0), _field(10, 2, 3.25, slope=0.0))
    values = None if coarse['field'] is None else np.asarray(coarse['field'].values)
    add('other_cells_common_grid', coarse['field'] is not None and not coarse['same_cells']
        and values.size <= run_compare.COMMON_GRID_PIXELS and abs(coarse['max_abs'] - 0.25) < 1e-5
        and 'common' in coarse['note'], coarse['note'])
    text = run_compare.difference_text(direct, 'K')
    add('difference_text', 'K' in text and '%' in text, text)
    apart = run_compare.field_difference(reference, _field(5, 5, 3.0, extent=(2.0, 3.0, 2.0, 3.0)))
    add('no_overlap', apart['field'] is None, apart['note'])
    shared = run_compare.shared_range([reference, _field(10, 2, 3.25)])
    add('shared_range', shared is not None and shared[0] < 3.1 and shared[1] > 4.19, shared)


def _check_run_compare(_results_by_name):
    """Failed sub-checks (error = their count, tolerance 0)."""
    checks = SubChecks()
    _model_checks(checks.add)
    _summary_checks(checks.add)
    _field_checks(checks.add)
    return checks.result()


RUN_COMPARE_SELFTEST_CASES = (
    SelfTestCase(
        name='run_compare',
        label='Compare runs: model diff, cost, derived values, curves and field differences',
        description='CPU checks of app_state.run_compare on synthetic runs (no model run): two copies of the '
                    'heated slab differ in nothing, a changed title and solver backend give exactly those '
                    'two rows (a run without model.json shows no value); cost ratios (x0.5) and bar fractions, '
                    'derived relative difference (+10 %), unique labels, a run without a curve keeps its series '
                    'slot (all NaN) with a note; field differences: same cells direct (fields + x, max |d| = rms '
                    '= 0.25), constant fields on other cells through a common grid (0.25, 1e-5), no overlap gives '
                    'none, one shared range. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_run_compare,
        backends=('cpu',),
        max_wall_time=60.0),
)
