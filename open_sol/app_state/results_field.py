"""Field tab and Derived values rules (web.results_api): cut-plane choices, which snapshot holds the chosen field and
cut, kept sweep values, replay colour limits and rate, export messages, and the Derived values table (a stored value
shown only while its definition is unchanged; the export table). numpy only."""
import math

import numpy as np

from ..model.across_sweep import across_sweep
from ..model.result_views import count_text
from ..model.study import parameter_set_spec
from .canvas_field import moment_text, time_text
from .results_text import evaluation_mesh

COLORMAPS = ('viridis', 'inferno', 'magma', 'plasma', 'cividis', 'turbo', 'RdBu_r', 'coolwarm', 'seismic', 'gray',
             'YlOrBr')   # Field tab colormap choices besides the field's own
PLANE_AXIS_LABELS = {'x': 'Side (yz at x)', 'y': 'Front (xz at y)', 'z': 'Horizontal (xy at z)'}   # cut axis choice
NO_SNAPSHOTS = 'No snapshots'
CURRENT_SWEEP_VALUE = 'Current results (last value)'
CURRENT_RUN = 'Current results (last run)'
DERIVED_EXPORT_COLUMNS = ('name', 'expression', 'operation', 'value', 'unit', 'reference', 'relative_error',
                          'tolerance')
DERIVED_HEADERS = ('Name', 'Expression', 'Operation', 'Value', 'Unit', 'Reference', 'Relative error', 'Tolerance')
PLANE_AXIS_TIP = ('3D models: direction of the cut through the field.\n\n'
                  '- Horizontal (z): the layout seen from above, at one height.\n'
                  '- Front (y) and Side (x): vertical cuts through the layer stack.\n\n'
                  'Snapshots show the stored cut nearest the one chosen here (the mid-height horizontal cut is always '
                  'stored; vertical cuts only when listed in the stored cut planes of the study); live frames always '
                  'show the mid-height cut. Line curves without their own height use the horizontal cut chosen here, '
                  'or mid-height while a vertical cut is shown.')
PLANE_POSITION_TIP = '3D models: position of the cut through the field (a cell centre)'
UNFOLD_TIP = ('Show the whole structure: the field is mirrored across every mirror boundary of the domain, with the '
              'sign each field component takes under that mirror, and an axisymmetric field across its rotation axis '
              '(heat, electric currents, electrostatics, semiconductors, solids, acoustics, magnetics).\n\n'
              'Exports and line profiles then use the unfolded field too.')
SHOW_MESH_TIP = ("Draw the cell lines of the mesh the shown field lives on (its physics' mesh, as the model defines it "
                 'now) over the field.\n\nTriangle meshes: the triangles the results were computed on. After mesh '
                 "refinement: the mesh of the last level.")
SWEEP_VALUE_TIP = ('Sweeps that keep the fields of every value: the sweep value whose stored snapshots the slider '
                   'shows.\n\nThe first entry is the current results (the last value); the others are read from the '
                   'kept snapshots.')
RUN_TIP = ('Parameter studies: the run whose stored snapshots are shown, with its own geometry and mesh.\n\nThe first '
           'entry is the current results (the last run). Of many runs only evenly chosen ones keep their fields, as the '
           'log says.')
PLAY_TIP = ('Replay the stored snapshots of the selected field in order, one frame per tick.\n\n'
            "Snapshots are evenly spaced in simulated time (the study's output interval), "
            'so the replay runs in linear time; only the last frame (the final state) can follow a shorter or, once '
            'the stored snapshots reach 1 GB, a longer gap.')
FIXED_LIMITS_TIP = ('On: one colour scale over all replay frames, so field strengths compare between frames.\n\n'
                    'Off: each frame scales to its own range, so weak fields (early or late in the run) stay visible.')
EXPORT_VOLUME_TIP = ('3D models: save the selected field of the current state in every cell of the model (not only '
                     'the cut shown) as a NumPy archive (.npz) with the cell centres along x, y and z.\n\n'
                     'Large models need a lot of memory: above 1 GiB of values the export is refused; export cut '
                     'planes instead, or use the scripting interface with a larger limit.')
EXPORT_TABLE_TIP = ('Save the table (values of the last Evaluate, references, relative errors and tolerances) with '
                    'the model title and the parameter values of the run, as CSV by default.')


# ---- cut planes ----
def plane_centres(summary):
    """{axis: window cell centres [m]} of a 3D BuildSummary (empty lists in 2D)."""
    return {axis: [float(value) for value in getattr(summary, f'{axis}_centers', ()) or ()] for axis in 'xyz'}


def plane_choices(centres, axis):
    """[(text, position)] of the cut positions on axis ('x = 1.25 µm', 4 significant digits in one length unit)."""
    from ..viz.common import length_unit
    values = centres.get(axis) or []
    if not values:
        return []
    scale, unit = length_unit(max(abs(value) for value in values) or 1e-6)
    return [(f'{axis} = {position / scale:.4g} {unit}', float(position)) for position in values]


def nearest_index(values, position):
    """Index of the value nearest position (None: the middle one)."""
    if position is None:
        return len(values) // 2
    return min(range(len(values)), key=lambda index: abs(values[index] - position))


# ---- snapshots ----
def snapshot_solution(summary, physics, index, kept_value) -> bool:
    """True when snapshot `index` of the live session ('all': every snapshot) keeps a solution of physics (summary
    snapshot_solutions): any field and cut renders from it. Never for a kept sweep value (kept_value True)."""
    summary = summary or {}
    if kept_value or summary.get('session_live') is False:
        return False
    solutions = summary.get('snapshot_solutions') or []
    if index == 'all':
        times = summary.get('snapshot_times') or []
        return bool(solutions) and len(solutions) == len(times) and all(physics in names for names in solutions)
    return 0 <= index < len(solutions) and physics in solutions[index]


def stored_snapshot_problem(summary, physics, component, index, kept_value):
    """'' when snapshots store physics.component or snapshot `index` ('all': every one) keeps its physics' solution,
    else the message saying it is not stored."""
    key = f'{physics}.{component}'
    stored = (summary or {}).get('stored_fields') or []
    if key in stored or snapshot_solution(summary, physics, index, kept_value):
        return ''
    return (f"{key} is not stored in snapshots (stored: {', '.join(stored) or 'none'}); add it to the study's stored "
            'fields.')


def snapshot_plane(summary, plane, physics, index, kept_value):
    """Cut plane snapshots are read on: the chosen plane in 2D (None) or on z; a vertical cut only when the study
    stores a cut on that axis (summary stored_cuts) or the snapshot keeps a solution of physics, else None."""
    if plane is None or plane[0] == 'z':
        return plane
    if physics is not None and snapshot_solution(summary, physics, index, kept_value):
        return plane
    stored = (summary or {}).get('stored_cuts') or []
    return plane if any(axis == plane[0] for axis, _ in stored) else None


def unstored_cut_message(axis):
    """Message of a vertical cut snapshots do not hold."""
    return (f"Snapshots hold no {axis} cut: add one to the study's stored cut planes and run again; the current "
            'results (live state) can be cut anywhere.')


def snapshot_label(times, labels, index, summary, physics, component, plane, kept_value):
    """Snapshot line '3/10: t = 1.2 ns' (or the snapshot's label) with ' (field not stored)' / the unstored vertical
    cut note; NO_SNAPSHOTS without snapshots."""
    if not times:
        return NO_SNAPSHOTS
    note = ''
    if physics is not None:
        stored = (summary or {}).get('stored_fields') or []
        if not snapshot_solution(summary, physics, index, kept_value) and f'{physics}.{component}' not in stored:
            note = ' (field not stored)'
        elif plane is not None and snapshot_plane(summary, plane, physics, index, kept_value) is None:
            note = ' (this vertical cut is not stored: add it to the stored cut planes)'
    return f'{index + 1}/{len(times)}: {snapshot_moment(times, labels, index)}{note}'


def snapshot_moment(times, labels, index):
    """'t = 1.2 ns' or the snapshot's own label (display text) of snapshot `index`: what its slider label and the
    title of its field name (canvas_field.moment_text)."""
    return moment_text(labels[index] if index < len(labels) else None, times[index])


def labelled_field(field_data, summary, index, kept=None):
    """field_data as the Field tab shows it: its time_label the moment of its snapshot (snapshot_moment), so the
    canvas and Results titles name what the snapshot slider names. index: the snapshot (None: the session state, the
    snapshot holding the live state, snapshot_start); kept: a kept sweep value's Snapshots (None: the session's). The
    field itself without snapshots (a Build, a live frame), when its label already says it, or when its own label is
    not a time label (a frequency-domain field's 'λ = 1000 nm' / 'f = 5e+06 Hz, solve 7', a mode's own λ, a stationary
    field's 'solve 1': the titles name it as before the snapshot rule, even when the snapshot is unlabelled or labels
    it another way), and a field without a label of its own on an unlabelled snapshot (a stationary or
    frequency-domain field: its title names no moment; the snapshot slider still says 't = 0 fs'). Its exports carry the
    shown label too."""
    own = field_data.time_label
    if own and not str(own).startswith('t = '):
        return field_data
    if kept is not None:
        times, labels, live = kept_snapshot_list(kept)
    else:
        times = (summary or {}).get('snapshot_times') or []
        labels, live = (summary or {}).get('snapshot_labels') or [], (summary or {}).get('live_snapshot')
    if index is None:
        if not times:
            return field_data
        index = snapshot_start(times, live)
    if not 0 <= index < len(times):
        return field_data
    if not own and not (labels[index] if index < len(labels) else None):
        return field_data
    moment = snapshot_moment(times, labels, index)
    if moment_text(field_data.time_label, field_data.time) == moment:
        return field_data
    return field_data.relabelled(moment)


def run_labelled(field_data, summary, index):
    """field_data of a kept run of a parameter study with the run's name before its moment ('foam_20mm, t = 5 s'), so
    that titles and exported figures say which run they show; of a sweep value: as it is."""
    study = (summary or {}).get('parameter_study')
    if not study:
        return field_data
    moment = moment_text(field_data.time_label, field_data.time) if field_data.time_label else ''
    return field_data.relabelled(', '.join(part for part in (study['table']['label'][index], moment) if part))


def snapshot_start(times, live):
    """Slider position of a new snapshot list: `live` (the snapshot holding the live state) when valid, else the
    last."""
    last = max(0, len(times) - 1)
    return live if live is not None and 0 <= live <= last else last


def kept_cases(summary):
    """[(label, index or None)] of the Field tab's choice of a sweep value or of a run of a parameter study: the session
    first, then every case whose snapshots were kept; one entry (hidden) without any."""
    summary = summary or {}
    study, kept = summary.get('parameter_study'), _case_snapshots(summary)
    choices = [(CURRENT_RUN if study else CURRENT_SWEEP_VALUE, None)]
    if study:
        from ..model.parameter_study import run_label
        return choices + [(run_label(study, index), index) for index, snapshots in enumerate(kept) if snapshots]
    sweep = summary.get('sweep') or {}
    values = [float(value) for value in sweep.get('values') or []]
    for index, (value, snapshots) in enumerate(zip(values, kept)):
        if snapshots:
            again = f' (value {index + 1})' if values.count(value) > 1 else ''   # a sweep that turns back
            choices.append((f"{sweep['parameter']} = {value:.6g}{again}", index))
    return choices


def kept_case_texts(summary):
    """(caption, caption of the Viewer's slider, tooltip) of that choice."""
    summary = summary or {}
    if summary.get('parameter_study'):
        return 'Run', 'Run:', RUN_TIP
    parameter = (summary.get('sweep') or {}).get('parameter')
    return 'Sweep value', f'Sweep {parameter}:' if parameter else '', SWEEP_VALUE_TIP


def last_case(summary):
    """Index of the sweep value or run whose state the session holds, None without one (also after a failed or
    cancelled last one)."""
    summary = summary or {}
    study = summary.get('parameter_study')
    index = study['run_index'] if study else summary.get('sweep_index')
    kept = _case_snapshots(summary)
    return index if summary.get('snapshot_times') and index is not None and index < len(kept) else None


def _case_snapshots(summary):
    """Per sweep value or run of a parameter study its kept host Snapshots, [] without any."""
    return (summary or {}).get('run_snapshots') or ((summary or {}).get('sweep') or {}).get('snapshots') or []


def kept_snapshots(summary, case):
    """Kept host Snapshots of a sweep value or run (None: the session's, so None)."""
    kept = _case_snapshots(summary)
    return None if case is None or case >= len(kept) else kept[case]


def kept_snapshot_list(kept):
    """(times, labels, live index) of a kept sweep value's snapshots (live: the last flagged live, else None)."""
    flagged = [index for index, snapshot in enumerate(kept) if snapshot.live]
    return ([snapshot.time for snapshot in kept], [snapshot.label for snapshot in kept],
            flagged[-1] if flagged else None)


def results_case_values(summary, case, session_parameters):
    """((parameter, value), ...) of the shown results of a sweep or parameter study: those of the chosen kept value or
    run, else the session's (the last value's or run's; None until the session parameters are known); None for any
    other study."""
    summary = summary or {}
    study, sweep = summary.get('parameter_study'), summary.get('sweep') or {}
    if study:
        columns = study['table']['parameters']
        index = study['run_index'] if case is None else case
        if all(index < len(column) for column in columns.values()):   # not the run a cancel stopped
            return tuple((name, float(column[index])) for name, column in columns.items())
        names = list(columns)
    else:
        parameter, values = sweep.get('parameter'), sweep.get('values') or []
        if parameter is None:
            return None
        if case is not None and case < len(values):
            return ((parameter, float(values[case])),)
        names = [parameter]
    if session_parameters is not None and all(name in session_parameters for name in names):
        return tuple((name, float(session_parameters[name])) for name in names)
    return None


# ---- replay ----
def frames_range(frames):
    """[min, max] of the finite values over every FieldData in frames (colour limits of a replay), None if none."""
    lows, highs = [], []
    for frame in frames:
        values = frame.values
        finite = np.isfinite(values)
        if not finite.all():   # NaN (blank) or infinite cells: a copy of the finite ones
            values = values[finite]
        if values.size:
            lows.append(float(values.min()))
            highs.append(float(values.max()))
    return np.array([min(lows), max(highs)]) if lows else None


def replay_rate_text(times, fps):
    """'= <simulated time> per s' of a replay: median snapshot spacing x fps ('' without a time axis)."""
    spacings = np.diff(np.asarray(times, dtype=np.float64))
    spacings = spacings[spacings > 0.0]
    return '' if not spacings.size else f'= {time_text(float(np.median(spacings)) * fps)} per s'


def replay_frames_text(count, key):
    return f"Replay: {count_text(count, 'frame')} of {key}."


# ---- exports ----
def field_export_text(field_data, path):
    """Message after a field export: a display resampling (snapshot, live frame) is named in it."""
    if field_data.native_shape is None:
        return f'Field data written to {path}'
    n_window_x, n_window_y = field_data.native_shape
    return (f'Field data written to {path}: the displayed field, resampled from the {n_window_x} × {n_window_y} '
            'simulation cells (noted in the file). For the values on the simulation cells show the current state '
            '(not a snapshot or live frame) and export again.')


def volume_export_text(volume, path):
    shape = ' × '.join(str(count) for count in volume.values.shape)
    return f'Volume data ({shape} cells) written to {path}'


# ---- derived values ----
def derived_definition(derived, curves):
    """What a DerivedValueSpec's value depends on (expression, selection, operation, source, at, window, wavelength,
    fit, degree, point, by, over_time, exceeded_size / _fraction, level; a derived-curve source adds that curve's
    expression and inputs, curves = {name: DerivedCurveSpec}): a stored value is shown only while it is unchanged
    (reference / tolerance are judged at display)."""
    from ..model.analytic import is_curve_source
    curve = curves.get(derived.source) if is_curve_source(derived.source) else None
    curve_definition = None
    if curve is not None:   # input order matters: the first array input gives the abscissa
        curve_definition = (str(curve.expression),
                            tuple((str(alias), str(key)) for alias, key in curve.inputs.items()))
    return (str(derived.expression), tuple(derived.selection), str(derived.operation), derived.source,
            _optional_text(derived.at), tuple(str(bound) for bound in derived.window or ()),
            _optional_text(derived.wavelength), str(derived.fit), str(derived.degree), str(derived.point),
            str(derived.by), curve_definition, str(derived.over_time), _optional_text(derived.exceeded_size),
            _optional_text(derived.exceeded_fraction), _optional_text(derived.level))


def _optional_text(value):
    return None if value is None else str(value)


def curves_by_name(spec):
    """{name: DerivedCurveSpec} of a spec (derived-value curve sources)."""
    return {curve.name: curve for curve in spec.derived_curves}


def derived_rows(spec, registry, stored_values, parameters, units, operation_label=str):
    """[(texts, tips, numbers)] per derived value of spec (the document's current definitions): the eight table texts,
    {column: tooltip} and the export row (name, expression, operation, value, unit, reference, relative error,
    tolerance; None where unknown). stored_values: {name: (definition, value, error text or None)} of the last evaluation;
    parameters: the session's (references), None = no session; units: model.derived_units of the values;
    operation_label: the operation key's text."""
    from ..app_state.mesh_texts import several_meshes
    from ..model.result_views import derived_expression_text, derived_reference_check, operation_text
    curves = curves_by_name(spec)
    rows = []
    for derived in spec.derived_values:
        definition = derived_definition(derived, curves)
        stored = stored_values.get(derived.name)
        value, value_tip = math.nan, ''
        if stored is None or stored[0] != definition:   # never evaluated, or edited since
            value_text = ''
            value_tip = 'Not evaluated for this definition: press Evaluate.'
        elif not math.isfinite(float(stored[1])):
            value_text = 'failed'
            value_tip = stored[2] or 'Not a finite number. Any failure is logged as a warning in the Messages tab.'
        else:
            value = float(stored[1])
            value_text = f'{value:.6g}'
        reference, reference_problem, error, verdict = derived_reference_check(derived, value, parameters)
        reference_text, reference_tip, error_text = '', '', ''
        tolerance_text = '' if derived.tolerance is None else f'{float(derived.tolerance):.3g}'
        if reference_problem is not None:
            reference_text, reference_tip = 'failed', reference_problem
        elif reference is not None:
            reference_text = f'{reference:.6g}'
            error_text = f'{error:.3g}' if math.isfinite(error) else ''
            if verdict is not None:   # the headless self-test gate
                tolerance_text += f': {verdict}'
        if reference is None:
            reference = math.nan
        expression_text = derived_expression_text(derived)
        texts = (derived.name, expression_text, operation_text(derived, operation_label), value_text,
                 units.get(derived.name, ''), reference_text, error_text, tolerance_text)
        value, reference, error = (float(number) if math.isfinite(number) else None
                                   for number in (value, reference, error))
        numbers = (derived.name, expression_text, operation_text(derived), value, units.get(derived.name, ''),
                   reference, error,
                   None if derived.tolerance is None else float(derived.tolerance))
        mesh_tip = ''
        if derived.source is None and several_meshes(spec):
            mesh_name = evaluation_mesh(spec, registry, derived.expression)
            mesh_tip = (f"Evaluated on mesh '{mesh_name}' (the mesh of the first physics the expression names); "
                        'fields of other meshes are interpolated onto it.')
        rows.append((texts, {1: mesh_tip, 3: value_tip, 5: reference_tip}, numbers))
    return rows


def derived_export_table(rows):
    """'table' result of the Derived values rows (derived_rows); ValueError with the user's message when there is
    none or none was evaluated for the current definitions."""
    if not rows:
        raise ValueError('No derived values to export: add one under Result settings.')
    if not any(numbers[3] is not None for _texts, _tips, numbers in rows):
        raise ValueError('No derived value evaluated for the current definitions: press Evaluate first.')
    return {'kind': 'table', 'columns': list(DERIVED_EXPORT_COLUMNS),
            'rows': [list(numbers) for _texts, _tips, numbers in rows]}


def evaluate_derived_with_definitions(session, derived_specs, curves):
    """Worker: {name: (derived_definition, value, error text or None)} of DerivedValueSpec copies
    (result_views.evaluate_derived_values); NaN for a failing one."""
    from ..model.result_views import evaluate_derived_values
    by_name = {curve.name: curve for curve in curves}
    values = evaluate_derived_values(session, derived_specs, curves)
    return {derived.name: (derived_definition(derived, by_name), *values[derived.name]) for derived in derived_specs}


def across_values_of(summary) -> dict:
    """{name: value} of the derived values across the sweep of a study summary, those of the last run of a parameter study
    with a sweep in every run (the run whose state the session holds)."""
    report = (summary or {}).get('parameter_study') or {}
    if 'sweeps' in report:
        return {name: column[report['run_index']] for name, column in report['table']['derived'].items()}
    return ((summary or {}).get('across_sweep') or {}).get('derived') or {}


def evaluate_across_sweep(spec, run_spec, summary):
    """{name: (derived_definition, value, error text or None)} of the derived values of spec (the document's) across the
    points of the finished sweep of run_spec (of the last run of a parameter study), {} without any. They
    read the values of the points as the run computed them: a value of the points that was edited since then gives an error."""
    summary, values, curves = summary or {}, spec.across_values(), curves_by_name(spec)
    sweep, report = summary.get('sweep'), summary.get('parameter_study') or {}
    if run_spec is not None and 'sweeps' in report:
        last = report['run_index']
        sweep = next((kept for kept in report['sweeps'] if kept['run'] == last), None)
        run_spec = parameter_set_spec(run_spec, {name: column[last]
                                                 for name, column in report['table']['parameters'].items()})
    if not values or not sweep or run_spec is None:
        return {}
    run_curves = curves_by_name(run_spec)
    computed = {derived.name: derived_definition(derived, run_curves) for derived in run_spec.run_values()}
    edited = [derived.name for derived in spec.run_values()
              if computed.get(derived.name) != derived_definition(derived, curves)]
    if edited:
        problem = f"The points of the sweep were computed before {', '.join(edited)} was edited: Compute again."
        return {derived.name: (derived_definition(derived, curves), math.nan, problem) for derived in values}
    swept = run_spec.copy()   # its parameters, the document's definitions
    swept.derived_values, swept.derived_curves = spec.derived_values, spec.derived_curves
    record, texts = across_sweep(swept, sweep)
    return {derived.name: (derived_definition(derived, curves), record['derived'][derived.name],
                           '; '.join(text for text in texts if f"'{derived.name}'" in text) or None) for derived in values}


def raw_result_problem(key_text, result):
    """Why a raw result cannot be exported ('' when it can)."""
    if not isinstance(result, dict):
        return 'No result to export yet: compute first.'
    if result.get('decimation_stride', 1) > 1:
        return (f'{key_text} is a live preview (min / max per display bin), not the result: export after the run.')
    return ''


# ---- field map drawing data ----
FIELD_DEFAULT_COLORMAP = 'Field default'   # colormap choice of the field's own FieldInfo.cmap


def colormap_table(name):
    """(256, 3) uint8 lookup table of a matplotlib colormap name; ValueError for an unknown one."""
    from matplotlib import colormaps
    if name not in colormaps:
        raise ValueError(f'unknown colormap {name!r} (e.g. {", ".join(COLORMAPS)})')
    table = colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3]
    return np.ascontiguousarray(np.round(table * 255.0).astype(np.uint8))


def field_color_levels(values, signed, color_range=None):
    """{'plain': [low, high], 'symmetric': [low, high], 'default_symmetric', 'ticks': {'plain' | 'symmetric': [(value,
    text)]}} colour limits of a shown field (viz.common.color_limits over every native cell value, or over
    color_range: the fixed limits of a replay) with their colour bar ticks (canvas_field.colorbar_ticks); the view
    picks one by its Symmetric limits box (default FieldInfo.signed)."""
    from ..viz.common import color_limits
    from .canvas_field import colorbar_ticks
    source = values if color_range is None else np.asarray(color_range, dtype=np.float64)
    if source is None:
        raise ValueError('field_color_levels needs values or color_range')
    levels = {kind: [float(limit) for limit in color_limits(source, kind == 'symmetric')]
              for kind in ('plain', 'symmetric')}
    return {**levels, 'default_symmetric': bool(signed),
            'ticks': {kind: [[float(value), text] for value, text in colorbar_ticks(*limits)]
                      for kind, limits in levels.items()}}
