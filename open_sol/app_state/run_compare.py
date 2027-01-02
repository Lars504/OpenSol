"""Compare runs rules (the browser's Compare runs view: web.compare_api, static/compare.js): what differs between the
runs' models (labelled rows, only where they differ) and their solver choices, what each run cost (times, memory, solver
work, mesh size, each with its ratio to the reference run), what it gave (derived values with their difference to the
reference, the same curve of every run in one plot, a field of every run on ONE colour scale and its difference to the
reference, on a common grid when the cells differ). The first run is the reference. Inputs are summary dicts as
io.results_io.load_summary / loaded_summary return them, ModelSpecs, result dicts and FieldDatas; every text is made
here (the browser formats no number). numpy only."""
import dataclasses
import json
import math
import numbers

import numpy as np

from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds
from ..model.analytic import result_curves
from ..model.geometry import GEOMETRY_KINDS
from ..model.result_views import curve_xy
from ..model.schema import MESH_PARAMS, PRECISIONS, SOLVER_ROLES, fill_defaults
from .form_text import NO_VALUE, display_number, format_quantity, param_label, value_text
from .node_forms import (CONFORMAL_BOUNDARIES, DOMAIN_PARAMS, SOLVER_BACKEND, SOLVER_PRECISION,
                         SUBPIXEL_SMOOTHING)
from .results_plots import COMPARED_DASHES
from .study_form import SWEEP_FORM_PARAMS

NOT_IN_RUN = 'not in this run'
REFERENCE_TEXT = 'reference'
CURVE_RESULT_KINDS = ('timeseries', 'flux_spectrum', 'xy', 'table', 'line_profile', 'far_field')
RESULT_KIND_TEXTS = {'timeseries': 'probe', 'flux_spectrum': 'spectrum', 'xy': 'curve', 'table': 'table',
                     'line_profile': 'line profile', 'far_field': 'far field'}
COMMON_GRID_PIXELS = 1_000_000   # most pixels of the common grid a difference map is resampled onto
EMPTY_TEXT = ('Add two or more runs to compare them.\n\n'
              'A run is a folder written by Save run (File menu) or by "python -m open_sol run". Use Add run folder… '
              'to pick one (a folder holding several run folders adds them all), or Add this run for the results '
              'shown in the Results panel. The first run is the reference: the others are compared with it.')
DIFFERENCES_EMPTY = 'The models of these runs are the same (apart from the text and the solver details below).'
SECTION_TIPS = {
    'differs': 'The model settings that are not the same in every run, with the value in each run. Settings that '
               'are the same everywhere are not listed.',
    'solvers': 'How each physics solved its equations in each run, as recorded in the run. Highlighted rows differ '
               'between the runs.',
    'cost': 'What each run took: time, memory, solver work and mesh size. The last column of each run is the ratio '
            'to the reference run (the first one); the bars compare the runs of one row.',
    'derived': 'Numbers computed from each run\'s results, with the difference to the reference run (the first '
               'one) and, where the model gives an exact value, the error against it.',
    'curves': 'The same result of every run drawn in one plot, one colour per run (the colours of the run list); a '
              'result with several series draws each in its own line style, the same for every run.',
    'fields': 'One field of every run side by side on one shared colour scale, and below each its difference to the '
              'reference run (run minus reference).',
}
SECTION_TITLES = {'differs': 'What differs', 'solvers': 'How the solvers ran', 'cost': 'What it cost',
                  'derived': 'What it gave: derived values', 'curves': 'What it gave: curves',
                  'fields': 'What it gave: fields'}
NONE_TEXTS = {   # a section (or the run list) with nothing to show
    'solvers': 'No run records its solvers.',
    'cost': 'No run records its cost.',
    'derived': 'No run holds derived values.',
    'curves': 'None of these runs holds a curve (a sweep, a derived curve or a line result).',
    'fields': 'None of these runs saved a field.',
    'one_run': 'Add another run to compare it with this reference.',
}
DIFFERENCE_CAPTION = 'Difference to the reference (run − reference), one symmetric colour scale'
RESAMPLED_NOTE = 'Fields on unequal or triangle cells are drawn on uniform display cells.'
INFO_SEPARATOR = ' · '


def added_runs_text(added, already):
    """'Added 2 runs.' / 'Added 1 run (3 already in the list).' of a picked run folder."""
    text = f"Added {added} run{'' if added == 1 else 's'}"
    return f'{text} ({already} already in the list).' if already else f'{text}.'


def run_info_text(title, status, problem):
    """The run list's line beside a run's name: its problem, else 'model title · status'."""
    return problem or INFO_SEPARATOR.join(text for text in (title, status) if text)


def read_problem_text(file_name, exc_text):
    """A run whose model.json / results.npz cannot be read: 'Its results.npz is not readable: <reason>'."""
    return f'Its {file_name} is not readable: {exc_text}'


def field_caption(title):
    """Caption of the side-by-side row: '<field title>: every run on one colour scale'."""
    return f'{title}: every run on one colour scale'


def difference_heading(label, reference_label):
    """Heading of one difference map: 'run − reference'."""
    return f'{label} − {reference_label}'


# ---- labels ----
def run_labels(names):
    """Unique legend labels of runs named `names` (a repeated name gets ' (2)', ' (3)', ...)."""
    labels, seen = [], {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        labels.append(name if seen[name] == 1 else f'{name} ({seen[name]})')
    return labels


def _human(name):
    """'max_iterations' -> 'Max iterations' (labels of keys without a Param)."""
    text = str(name).replace('_', ' ').strip()
    return text[:1].upper() + text[1:]


def _lookup(lookup, name):
    try:
        return lookup(name)
    except KeyError:
        return None


def _text(value, param=None):
    """Display text of a raw model value (a Param's choice label when it has one)."""
    if param is not None and param.choice_labels and isinstance(value, str):
        return dict(param.choice_labels).get(value, value)
    if value is None:
        return 'none'
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (str, numbers.Real)) for item in value):
            return ', '.join(_text(item) for item in value) or 'none'
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str) if value else 'none'
    return value_text(value)


# ---- what differs: the models ----
class _Flat:
    """One model flattened to labelled items and settings: items {item key: (section, item label)}, settings
    {(item key, setting key): (setting label, text)}, both in model order."""

    def __init__(self):
        self.items, self.settings = {}, {}

    def item(self, key, section, label):
        self.items[key] = (section, label)
        return key

    def set(self, item, name, label, text):
        self.settings[(item, name)] = (label, text)

    def params(self, item, params, values):
        """Every Param value of `values` (missing ones at their default; unknown keys kept by name)."""
        by_name = {param.name: param for param in params}
        for name, value in fill_defaults(params, values or {}).items():
            param = by_name.get(name)
            self.set(item, name, param_label(param) if param is not None else _human(name), _text(value, param))

    def fields(self, item, obj, skip=(), labels=None):
        """Every dataclass field of obj but `skip` (labels: {field: label}, else the field name in words)."""
        labels = labels or {}
        for entry in dataclasses.fields(obj):
            if entry.name not in skip:
                self.set(item, entry.name, labels.get(entry.name, _human(entry.name)), _text(getattr(obj, entry.name)))


def _flatten(spec, registry, parameters):
    """_Flat of a ModelSpec: model, parameters (expression and computed value), domain, geometry, selections,
    materials, physics and features, couplings, meshes, solvers and solver defaults, study, result settings."""
    from .tree import tree_nodes
    labels = {node.path: node.label for node in tree_nodes(spec, registry)}
    flat = _Flat()
    model = flat.item(('model',), 'Model', 'Model')
    flat.set(model, 'title', 'Title', spec.title or '')
    for parameter in spec.parameters:
        item = flat.item(('parameter', parameter.name), 'Parameters', parameter.name)
        flat.set(item, 'value', 'Value', _parameter_text(parameter.expression, (parameters or {}).get(parameter.name)))
    domain = flat.item(('domain',), 'Geometry', 'Domain')
    flat.params(domain, DOMAIN_PARAMS, {param.name: getattr(spec.domain, param.name) for param in DOMAIN_PARAMS})
    for obj in spec.geometry:
        item = flat.item(('geometry', obj.name), 'Geometry', labels.get(('geometry', obj.name), obj.name))
        kind = GEOMETRY_KINDS.get(obj.kind)
        flat.set(item, 'kind', 'Kind', kind.label if kind is not None else obj.kind)
        flat.params(item, kind.params if kind is not None else (), obj.params)
    for selection in spec.selections:
        item = flat.item(('selection', selection.name), 'Selections',
                         labels.get(('selection', selection.name), selection.name))
        flat.fields(item, selection, skip=('name',))
    properties = {}
    for physics in spec.physics:
        physics_type = _lookup(registry.physics_type, physics.type)
        for param in physics_type.material_properties if physics_type is not None else ():
            properties.setdefault(param.name, param)
    for material in spec.materials:
        item = flat.item(('material', material.name), 'Materials',
                         labels.get(('material', material.name), material.name))
        flat.set(item, 'library', 'Library material', _text(material.library))
        for name, value in material.properties.items():
            param = properties.get(name)
            flat.set(item, f'property.{name}', param_label(param) if param is not None else name, _text(value, param))
        flat.set(item, 'selection', 'Selection', _text(material.selection))
        flat.set(item, 'dispersion', 'Dispersion', _text(material.dispersion))
    for physics in spec.physics:
        physics_type = _lookup(registry.physics_type, physics.type)
        item = flat.item(('physics', physics.name), 'Physics', labels.get(('physics', physics.name), physics.name))
        flat.set(item, 'type', 'Type', physics_type.label if physics_type is not None else physics.type)
        flat.set(item, 'mesh', 'Mesh', physics.mesh or spec.meshes[0].name)
        flat.set(item, 'every', 'Step every', _text(physics.every))
        flat.params(item, physics_type.settings if physics_type is not None else (), physics.settings)
        for role, solver in physics.solvers.items():
            flat.set(item, f'solver.{role}', f'Solver: {SOLVER_ROLES.get(role, role).lower()}', solver or 'Automatic')
        for feature in physics.features:
            feature_type = (None if physics_type is None else _lookup(physics_type.feature_type, feature.type))
            path = ('feature', physics.name, feature.name)
            feature_item = flat.item(path, 'Physics', f'{physics.name} › {labels.get(path, feature.name)}')
            flat.set(feature_item, 'enabled', 'Enabled', _text(feature.enabled))
            flat.set(feature_item, 'selection', 'Selection', _text(feature.selection))
            flat.params(feature_item, feature_type.params if feature_type is not None else (), feature.params)
    for coupling in spec.couplings:
        coupling_type = _lookup(registry.coupling_type, coupling.type)
        item = flat.item(('coupling', coupling.name), 'Couplings',
                         labels.get(('coupling', coupling.name), coupling.name))
        flat.fields(item, coupling, skip=('name', 'params'), labels={'every': 'Transfer every'})
        flat.params(item, coupling_type.params if coupling_type is not None else (), coupling.params)
    mesh_labels = {param.name: param_label(param) for param in MESH_PARAMS}
    for mesh in spec.meshes:
        item = flat.item(('mesh', mesh.name), 'Meshes', f'Mesh {mesh.name}')
        flat.fields(item, mesh, skip=('name',), labels=mesh_labels)
    for solver in spec.solvers:
        solver_type = _lookup(registry.solver_type, solver.type)
        item = flat.item(('solver', solver.name), 'Solvers', labels.get(('solver', solver.name), solver.name))
        flat.set(item, 'type', 'Type', solver_type.label if solver_type is not None else solver.type)
        flat.params(item, solver_type.params if solver_type is not None else (), solver.settings)
    defaults = flat.item(('solver_defaults',), 'Solvers', 'All solvers')
    default_params = (SOLVER_BACKEND, SOLVER_PRECISION, SUBPIXEL_SMOOTHING, CONFORMAL_BOUNDARIES)
    flat.params(defaults, default_params, {param.name: getattr(spec.solver_defaults, param.name)
                                           for param in default_params})
    flat.set(defaults, 'memory_check', 'Memory check', _text(spec.solver_defaults.memory_check))
    flat.set(defaults, 'model_check', 'Model check', _text(spec.solver_defaults.model_check))
    study_type = _lookup(registry.study_type, spec.study.type)
    study = flat.item(('study',), 'Study', 'Study')
    flat.set(study, 'type', 'Type', study_type.label if study_type is not None else spec.study.type)
    flat.params(study, study_type.params if study_type is not None else (), spec.study.settings)
    flat.fields(study, spec.study, skip=('type', 'settings', 'sweep'))
    sweep = spec.study.sweep
    if sweep is not None:
        item = flat.item(('sweep',), 'Study', 'Sweep')
        flat.set(item, 'parameter', 'Parameter', sweep.parameter)
        sweep_labels = {param.name: param_label(param) for param in SWEEP_FORM_PARAMS}
        flat.fields(item, sweep, skip=('parameter',), labels=sweep_labels)
    for kind, items in (('derived', spec.derived_values), ('curve', spec.analytic_curves),
                        ('derived_curve', spec.derived_curves)):
        for entry in items:
            item = flat.item((kind, entry.name), 'Result settings', labels.get((kind, entry.name), entry.name))
            flat.fields(item, entry, skip=('name',))
    return flat


def _parameter_text(expression, value):
    """'2*mm = 0.002' (an expression and its computed value), or the number alone."""
    text = _text(expression)
    if value is None or not isinstance(value, numbers.Real):
        return text
    try:
        if float(expression) == float(value):   # a plain number (also one written as text, e.g. by --set)
            return text
    except (TypeError, ValueError):
        pass
    return f'{text} = {display_number(float(value))}'


def model_differences(specs, registry, parameters=None):
    """[{section, rows: [{item, setting, texts: [one per run], missing: [bool]}]}] of the settings that are not the
    same in every run (specs: ModelSpec or None when a run has no model.json; parameters: per run the computed
    parameter values or None; such a run shows NO_VALUE and makes no difference). An item missing from some runs is
    one 'In the model' row. Sections in model order."""
    flats = [None if spec is None else _flatten(spec, registry, (parameters or [None] * len(specs))[index])
             for index, spec in enumerate(specs)]
    known = [flat for flat in flats if flat is not None]
    item_keys = list(dict.fromkeys(key for flat in known for key in flat.items))
    sections = {}
    for item_key in item_keys:
        section, label = next(flat.items[item_key] for flat in known if item_key in flat.items)
        present = [flat is not None and item_key in flat.items for flat in flats]
        if sum(present) < len(known):   # some run with a model lacks it (runs without a model never count)
            sections.setdefault(section, []).append({
                'item': label, 'setting': 'In the model',
                'texts': ['yes' if here else ('no model saved' if flat is None else 'no')
                          for here, flat in zip(present, flats)],
                'missing': [not here for here in present]})
            continue
        setting_keys = list(dict.fromkeys(key for flat in known for key in flat.settings if key[0] == item_key))
        for setting_key in setting_keys:
            entries = [None if flat is None else flat.settings.get(setting_key) for flat in flats]
            texts = [NO_VALUE if entry is None else entry[1] for entry in entries]
            if len({text for text, flat in zip(texts, flats) if flat is not None}) < 2:
                continue   # the same in every run with a model
            setting = next(entry[0] for entry in entries if entry is not None)
            sections.setdefault(section, []).append({'item': label, 'setting': setting, 'texts': texts,
                                                     'missing': [entry is None for entry in entries]})
    return [{'section': name, 'rows': rows} for name, rows in sections.items()]


# ---- what differs: the solvers as run ----
_BACKEND_TEXTS = {'cpu': 'Processor', 'gpu': 'Graphics card'}


def solver_rows(summaries, registry):
    """[{item, setting, texts, differs}] of each physics' solver roles as the runs recorded them (summary
    'solvers'): method, solver node, where it ran, precision, then every setting (Param labels); a role missing from
    a run reads NOT_IN_RUN."""
    roles = list(dict.fromkeys((physics, role) for summary in summaries
                               for physics, record in ((summary or {}).get('solvers') or {}).items()
                               for role in (record.get('roles') or {})))
    rows = []
    for physics, role in roles:
        records = [(((summary or {}).get('solvers') or {}).get(physics) or {}).get('roles', {}).get(role)
                   for summary in summaries]
        types = [None if record is None else _lookup(registry.solver_type, str(record.get('type'))) for record in records]
        item = f'{physics}: {SOLVER_ROLES.get(role, role).lower()}'
        entries = [('Method', [None if record is None else (solver_type.label if solver_type is not None
                                                            else str(record.get('type')))
                               for record, solver_type in zip(records, types)]),
                   ('Solver node', [None if record is None else (record.get('solver') or 'Automatic')
                                    for record in records]),
                   ('Runs on', [None if record is None else _BACKEND_TEXTS.get(record.get('backend'),
                                                                                 str(record.get('backend')))
                                for record in records]),
                   ('Precision', [None if record is None else PRECISIONS.get(record.get('precision'),
                                                                              str(record.get('precision')))
                                  for record in records])]
        setting_names = list(dict.fromkeys(name for record in records if record is not None
                                           for name in (record.get('settings') or {}) if name != 'precision'))
        for name in setting_names:
            params = {param.name: param for solver_type in types if solver_type is not None
                      for param in solver_type.params}
            param = params.get(name)
            entries.append((param_label(param) if param is not None else _human(name),
                            [None if record is None else _text((record.get('settings') or {}).get(name), param)
                             for record in records], name == 'tolerance'))
        for setting, values, *always in entries:
            texts = [NOT_IN_RUN if value is None else value for value in values]
            differs = len(set(texts)) > 1
            if not always or always[0] or differs:
                rows.append({'item': item, 'setting': setting, 'texts': texts, 'differs': differs})
    return rows


# ---- what it cost ----
COUNTER_LABELS = {'solves': 'Solves', 'cg_iterations': 'Iterations (conjugate gradients)',
                  'gmres_iterations': 'Iterations (GMRES, the iterative solver)',
                  'unconverged_solves': 'Solves stopped before the tolerance', 'factorizations': 'Matrix factorisations',
                  'solve_seconds': 'Time in solves', 'factorize_seconds': 'Time in factorisations',
                  'factor_seconds': 'Time in factorisations', 'recycled_solves': 'Solves reusing earlier work',
                  'reused_orderings': 'Reused orderings', 'host_factor_bytes': 'Factor memory (processor)',
                  'back_end': 'Direct solver library'}


def _quantity_text(kind, value):
    if value is None:
        return NO_VALUE
    if kind == 'time':
        return format_seconds(value)
    if kind == 'memory':
        return format_bytes(value)
    if isinstance(value, numbers.Integral) or (isinstance(value, float) and value.is_integer() and abs(value) < 1e15):
        return f'{int(value):,}'
    return display_number(float(value))


def ratio_text(value, reference):
    """'×1.85' of value / reference ('' when either is missing or the reference is 0)."""
    if value is None or reference is None or not reference or not math.isfinite(value / reference):
        return ''
    ratio = value / reference
    return f'×{ratio:.3g}'


def _number(value):
    return float(value) if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value) \
        else None


def _cost_row(group, label, kind, values, tip=''):
    """One cost row: texts, ratios to the first run, bar fractions of the row's largest value."""
    numbers_ = [_number(value) for value in values]
    largest = max((abs(value) for value in numbers_ if value is not None), default=0.0)
    return {'group': group, 'label': label, 'kind': kind, 'tip': tip,
            'texts': [_quantity_text(kind, value) for value in numbers_],
            'ratios': [REFERENCE_TEXT if index == 0 and value is not None else
                       ('' if index == 0 else ratio_text(value, numbers_[0]))
                       for index, value in enumerate(numbers_)],
            'fractions': [None if value is None or not largest else abs(value) / largest for value in numbers_]}


def _backend(summary):
    timed = ((summary or {}).get('run_times') or {}).get('backend')
    if timed:
        return timed
    backends = {record.get('backend') for physics in ((summary or {}).get('solvers') or {}).values()
                for record in (physics.get('roles') or {}).values()}
    return 'gpu' if 'gpu' in backends else 'cpu'


def card_memory(summary) -> tuple:
    """(arrays, direct-solver factors) bytes of a run on the graphics card, each at its peak over build and study:
    the arrays as measured, the factors (outside the array pool) as cuDSS reports them; their sum is the peak of the
    run, or a little above it where the two peak at different times. (None, None) where one of them is not known: no
    memory record (processor run, failed or stopped study, no estimate), or a study that built the model several times,
    whose record is that of its last build alone."""
    summary = summary or {}
    build = summary.get('build') or {}
    build_peak = _number(build.get('gpu_peak_bytes'))
    study_peak = _number((summary.get('run_memory') or {}).get('measured_bytes'))
    if summary.get('external_memory') is not None:
        factors = _number(summary['external_memory'].get('measured_bytes'))
    else:   # None with an estimate of the factors: there were none
        factors = None if (build.get('gpu_estimate') or {}).get('gpu_external') is None else 0.0
    passes = (summary.get('run_times') or {}).get('passes')
    if None in (build_peak, study_peak, factors, passes) or sum(not entry['reused_build'] for entry in passes) > 1:
        return None, None
    return max(build_peak, study_peak), factors


def card_peak(summary):
    """Peak bytes a run held on the graphics card, build, study and direct-solver factors (card_memory); None: not
    known."""
    arrays, factors = card_memory(summary)
    return None if arrays is None else arrays + factors


def _array_peak(summary):
    """Peak bytes of the arrays: card_memory on the graphics card; on the processor the build's mark (the study adds
    unmeasured)."""
    if _backend(summary) == 'gpu':
        return card_memory(summary)[0]
    return _number(((summary or {}).get('build') or {}).get('gpu_peak_bytes'))


def cost_rows(summaries):
    """[{group, label, kind, tip, texts, ratios, fractions}] of what each run cost: status, total / build / study
    time, study steps, measured memory, mesh sizes and the solver counters (rows where every run has nothing are
    left out)."""
    summaries = [summary or {} for summary in summaries]
    rows = [{'group': 'Run', 'label': 'Status', 'kind': 'text', 'tip': 'How the run ended.',
             'texts': [str(summary.get('status') or NO_VALUE) for summary in summaries],
             'ratios': [''] * len(summaries), 'fractions': [None] * len(summaries)}]
    rows.append(_cost_row('Time', 'Total', 'time', [summary.get('wall_time') for summary in summaries],
                          'From the start of the build to the end of the study.'))
    rows.append(_cost_row('Time', 'Build', 'time', [summary.get('build_seconds_total') for summary in summaries],
                          'Checking the model, making the mesh and setting up the equations.'))
    rows.append(_cost_row('Time', 'Study', 'time', [summary.get('study_seconds') for summary in summaries],
                          'Solving: the time steps, iterations or frequencies of the study.'))
    units = {str(summary.get('tick_unit') or '') for summary in summaries} - {''}
    if any(summary.get('ticks') for summary in summaries):
        unit = units.pop() if len(units) == 1 else 'step'
        units_text = unit[:-1] + 'ies' if unit.endswith('y') else unit + 's'   # frequency -> frequencies
        rows.append(_cost_row('Time', f'Study {units_text}', 'count', [summary.get('ticks') for summary in summaries],
                              'How many steps the study took (time steps, iterations, frequencies or sweep values).'))
    where = {_backend(summary) for summary in summaries}
    place = ' (graphics card)' if where == {'gpu'} else ' (processor)' if where == {'cpu'} else ''
    rows.append(_cost_row('Memory', f'Arrays at their peak{place}', 'memory',
                          [_array_peak(summary) for summary in summaries],
                          'The largest memory the fields and matrices held at one time, as measured. On the '
                          'processor only the build is measured.'))
    rows.append(_cost_row('Memory', 'Direct-solver factors (graphics card)', 'memory',
                          [card_memory(summary)[1] for summary in summaries],
                          'Memory of the factorised matrices outside the arrays, as the solver library reports it.'))
    rows.append(_cost_row('Memory', 'Graphics card at its peak', 'memory',
                          [card_peak(summary) for summary in summaries],
                          'Arrays and direct-solver factors together, of the build and the study. Not known for a '
                          'study that built the model several times.'))
    mesh_names = list(dict.fromkeys(str(mesh.get('name')) for summary in summaries
                                    for mesh in summary.get('meshes') or [] if isinstance(mesh, dict)))
    for name in mesh_names:
        records = [next((mesh for mesh in summary.get('meshes') or [] if mesh.get('name') == name), None)
                   for summary in summaries]
        element = any(record is not None and record.get('elements') is not None for record in records)
        noun = 'elements' if element else 'cells'
        label = f'Mesh {name}: {noun}' if len(mesh_names) > 1 or name != 'mesh' else f'Mesh {noun}'
        rows.append(_cost_row('Mesh', label, 'count',
                              [None if record is None else record.get('elements' if element else 'cells')
                               for record in records],
                              'Number of mesh cells or elements: the size of the problem each run solved.'))
    keys = list(dict.fromkeys((physics, role, name) for summary in summaries
                              for physics, record in (summary.get('solvers') or {}).items()
                              for role, role_record in (record.get('roles') or {}).items()
                              for name in (role_record.get('counters') or {})))
    for physics, role, name in keys:
        values = [((((summary.get('solvers') or {}).get(physics) or {}).get('roles') or {}).get(role) or {})
                  .get('counters', {}).get(name) for summary in summaries]
        label = f'{physics} {SOLVER_ROLES.get(role, role).lower()}: {COUNTER_LABELS.get(name, _human(name))}'
        if any(isinstance(value, str) for value in values):
            if len({str(value) for value in values}) > 1 or name == 'back_end':
                rows.append({'group': 'Solver work', 'label': label, 'kind': 'text', 'tip': '',
                             'texts': [NO_VALUE if value is None else str(value) for value in values],
                             'ratios': [''] * len(values), 'fractions': [None] * len(values)})
            continue
        if not any(_number(value) for value in values):
            continue
        kind = 'time' if name.endswith('_seconds') else 'memory' if name.endswith('_bytes') else 'count'
        rows.append(_cost_row('Solver work', label, kind, values))
    return [row for row in rows if row['kind'] == 'text' or any(text != NO_VALUE for text in row['texts'])]


# ---- what it gave: derived values ----
def _signed_text(value):
    return f'{value:+.4g}'


def derived_rows(summaries):
    """[{name, cells: [{value, delta, relative, sub, error}]}] of every derived value of the runs: its value, the
    difference to the reference run (absolute and relative) and the relative error against the exact value when the
    model gives one (summary derived_error); NO_VALUE where a run has none."""
    summaries = [summary or {} for summary in summaries]
    across = [summary.get('across_sweep') or {} for summary in summaries]   # values of a whole sweep
    found = [{**(summary.get('derived') or {}), **(record.get('derived') or {})}
             for summary, record in zip(summaries, across)]
    errors = [{**(summary.get('derived_error') or {}), **(record.get('error') or {})}
              for summary, record in zip(summaries, across)]
    names = list(dict.fromkeys(name for derived in found for name in derived))
    rows = []
    for name in names:
        values = [_number(derived.get(name)) for derived in found]
        reference = values[0]
        cells = []
        for index, (error_of, value) in enumerate(zip(errors, values)):
            error = _number(error_of.get(name))
            cell = {'value': NO_VALUE if value is None else display_number(value), 'delta': '', 'relative': '',
                    'error': '' if error is None else f'relative error against the exact value {error:.2g}'}
            if index and value is not None and reference is not None:
                difference = value - reference
                cell['delta'] = f'Δ {_signed_text(difference)}'
                if reference:
                    cell['relative'] = f'{100.0 * difference / abs(reference):+.3g} %'
            cell['sub'] = INFO_SEPARATOR.join(text for text in (cell['delta'], cell['relative']) if text)
            cells.append(cell)
        rows.append({'name': name, 'cells': cells})
    return rows


# ---- what it gave: curves ----
def curve_choices(summaries):
    """[{id, label}] of the curves the runs can be overlaid in: derived values against a swept parameter, derived
    curves, derived values along the study, and every 1D feature result (CURVE_RESULT_KINDS: read from the arrays
    when drawn)."""
    summaries = [summary or {} for summary in summaries]
    choices = []
    for summary in summaries:
        sweep = summary.get('sweep') or {}
        for name in (sweep.get('derived') or {}):
            choices.append({'id': f'sweep:{name}', 'label': f"{name} against {sweep.get('parameter')} (sweep)"})
        for name, record in (summary.get('derived_curves') or {}).items():
            choices.append({'id': f'derived_curve:{name}',
                            'label': f"Derived curve: {(record or {}).get('label') or name}"})
        for name in ((summary.get('derived_series') or {}).get('series') or {}):
            choices.append({'id': f'derived_series:{name}', 'label': f'{name} along the study'})
        for key, digest in (summary.get('results') or {}).items():
            kind = (digest or {}).get('kind')
            if kind in CURVE_RESULT_KINDS and not (digest or {}).get('error'):
                choices.append({'id': f'result:{key}', 'label': f'{key} ({RESULT_KIND_TEXTS[kind]})'})
    return list({choice['id']: choice for choice in choices}.values())


def curve_needs_results(choice_id):
    """The feature result key a curve choice reads from the arrays, else None (summary data only)."""
    kind, _, name = str(choice_id).partition(':')
    return name if kind == 'result' else None


def _series_name(label, series, single):
    return label if single else f'{label}: {series}'


def compare_curves(choice_id, labels, summaries, results=None):
    """([(plot name, xy)], [notes]) of one curve choice with one series per run (named by its label; a multi-series
    result '<label>: <series>'), in run order so a run keeps its colour: a run without the curve gets an all-NaN
    series (drawn nowhere) and a note. results: per run the feature result dict of a 'result:' choice (or None)."""
    kind, _, name = str(choice_id).partition(':')
    summaries = [summary or {} for summary in summaries]
    notes, per_run = [], []
    for index, (label, summary) in enumerate(zip(labels, summaries)):
        plots = {}
        if kind == 'sweep':
            sweep = summary.get('sweep') or {}
            if name in (sweep.get('derived') or {}):
                plots[''] = curve_xy([(name, sweep['values'], sweep['derived'][name], '')], str(sweep['parameter']),
                                     '', name)
        elif kind == 'derived_curve':
            record = (summary.get('derived_curves') or {}).get(name)
            if record and record.get('x') is not None:
                plots[''] = curve_xy([(record.get('label') or name, record['x'], record['y'], record.get('unit', ''))],
                                     record.get('x_label') or 'x', record.get('x_unit') or '',
                                     record.get('label') or name)
        elif kind == 'derived_series':
            record = summary.get('derived_series') or {}
            values = (record.get('series') or {}).get(name)
            if values is not None:
                plots[''] = curve_xy([(name, record['x'], values, '')], record.get('x_label') or 'x',
                                     record.get('x_unit') or '', name)
        elif kind == 'result':
            result = None if results is None else results[index]
            if isinstance(result, dict):
                plots = result_curves(result)
        else:
            raise ValueError(f"curve choice must start with sweep:, derived_curve:, derived_series: or result:, got "
                             f"{choice_id!r}")
        if not plots:
            notes.append(f'{label} has no {name}.')
        per_run.append(plots)
    plot_names = list(dict.fromkeys(plot for plots in per_run for plot in plots))
    out = []
    for plot in plot_names:
        template = next(plots[plot] for plots in per_run if plot in plots)
        axis = (template.get('x_label'), template.get('x_unit'))
        series_names = list(dict.fromkeys(series for plots in per_run for series in (plots.get(plot) or {})
                                          .get('series', {})))
        single = len(series_names) == 1
        curves = []
        for label, plots in zip(labels, per_run):
            xy = plots.get(plot)
            if xy is not None and (xy.get('x_label'), xy.get('x_unit')) != axis:
                notes.append(f"{label}: {plot or name} is against {xy.get('x_label')}, not {axis[0]}: not drawn.")
                xy = None
            for series in series_names:
                unit = (template.get('series_units') or {}).get(series, '')
                if xy is None or series not in xy['series']:
                    curves.append((_series_name(label, series, single), [math.nan], [math.nan], unit))
                    continue
                x = ((xy.get('series_x') or {}).get(series))
                curves.append((_series_name(label, series, single), xy['x'] if x is None else x, xy['series'][series],
                               (xy.get('series_units') or {}).get(series, unit)))
        combined = curve_xy(curves, axis[0] or 'x', axis[1] or '', template.get('y_label') or name)
        for key in ('log_x', 'log_y'):
            if key in template:
                combined[key] = template[key]
        out.append((plot or name, combined))
    return out, list(dict.fromkeys(notes))


def _series_per_run(xy, run_count):
    """Series each run has in a compare_curves plot: the series come run by run, each run with every series of the
    plot. ValueError when the plot does not split into run_count equal shares (two runs' series that read the same
    name)."""
    per_run, rest = divmod(len(xy['series']), run_count)
    if rest or not per_run:
        raise ValueError(f"a compare curve plot of {len(xy['series'])} series does not split into {run_count} runs: "
                         'two of its series have the same name')
    return per_run


def curve_series_run(xy, run_count, position):
    """Run index of series `position` of a compare_curves plot (its colour is the run list's)."""
    return position // _series_per_run(xy, run_count)


def curve_series_dash(xy, run_count, position):
    """Line style of series `position` of a compare_curves plot: a run's first series solid, its further ones
    COMPARED_DASHES in turn, so the same series has the same style in every run (the colour says which run)."""
    index = position % _series_per_run(xy, run_count)
    return 'solid' if index == 0 else COMPARED_DASHES[(index - 1) % len(COMPARED_DASHES)]


# ---- what it gave: fields ----
def field_choices(summaries):
    """[{key, text, runs: count}] of the saved fields of the runs (summary 'fields'), those every run has first."""
    summaries = [summary or {} for summary in summaries]
    keys = list(dict.fromkeys(key for summary in summaries for key, digest in (summary.get('fields') or {}).items()
                              if isinstance(digest, dict) and not digest.get('error')))
    choices = []
    for key in keys:
        digest = next(summary['fields'][key] for summary in summaries if key in (summary.get('fields') or {}))
        count = sum(key in (summary.get('fields') or {}) for summary in summaries)
        unit = digest.get('unit') or ''
        unit_text = f' ({unit})' if unit and unit != '1' else ''
        text = f"{digest.get('physics')}: {digest.get('label') or digest.get('component')}{unit_text}"
        if count < len(summaries):
            text += f' – in {count} of {len(summaries)} runs'
        choices.append({'key': key, 'text': text, 'runs': count})
    return sorted(choices, key=lambda choice: -choice['runs'])


def shared_range(fields):
    """[min, max] of the finite values of every FieldData (None entries skipped): the one colour scale of the
    side-by-side images; None when none has a finite value."""
    from .results_field import frames_range
    shown = [field for field in fields if field is not None]
    return None if not shown else frames_range(shown)


def same_cells(first, second):
    """True when two NativeCells are the same cells (shapes and edges equal to 1e-9 of the extent)."""
    if first.values.shape != second.values.shape:
        return False
    span = max(first.extent[1] - first.extent[0], first.extent[3] - first.extent[2], 1e-300)
    return (np.allclose(first.x_edges, second.x_edges, rtol=0.0, atol=1e-9 * span)
            and np.allclose(first.y_edges, second.y_edges, rtol=0.0, atol=1e-9 * span))


def _linear_weights(centres, positions):
    """(lower index, upper index, upper weight) of linear interpolation between cell centres (clamped at the outer
    centres: the outer half cells keep their cell's value)."""
    centres = np.asarray(centres, dtype=np.float64)
    if centres.size == 1:
        zeros = np.zeros(positions.size, dtype=np.int64)
        return zeros, zeros, np.zeros(positions.size)
    upper = np.clip(np.searchsorted(centres, positions, side='right'), 1, centres.size - 1)
    lower = upper - 1
    width = centres[upper] - centres[lower]
    weight = np.clip((positions - centres[lower]) / np.where(width > 0, width, 1.0), 0.0, 1.0)
    return lower, upper, weight


def sample_cells(cells, u, v):
    """Values of NativeCells at the pixel centres u (nu,) x v (nv,) [m]: bilinear between cell centres (NaN cells
    stay NaN around them), float64 (nu, nv)."""
    values = np.asarray(cells.values, dtype=np.float64)
    iu0, iu1, wu = _linear_weights(cells.x_centers, u)
    iv0, iv1, wv = _linear_weights(cells.y_centers, v)
    wu, wv = wu[:, None], wv[None, :]
    return ((1.0 - wu) * ((1.0 - wv) * values[np.ix_(iu0, iv0)] + wv * values[np.ix_(iu0, iv1)])
            + wu * ((1.0 - wv) * values[np.ix_(iu1, iv0)] + wv * values[np.ix_(iu1, iv1)]))


def common_grid(cells_list, max_pixels=COMMON_GRID_PIXELS):
    """(u centres, v centres, extent) of a uniform grid over the overlap of the cells' extents at the finest cell
    width any of them has there (at most max_pixels pixels); None when they do not overlap."""
    u0 = max(cells.extent[0] for cells in cells_list)
    u1 = min(cells.extent[1] for cells in cells_list)
    v0 = max(cells.extent[2] for cells in cells_list)
    v1 = min(cells.extent[3] for cells in cells_list)
    if not (u1 > u0 and v1 > v0):
        return None
    du = min(float(np.min(np.diff(cells.x_edges))) for cells in cells_list)
    dv = min(float(np.min(np.diff(cells.y_edges))) for cells in cells_list)
    nu, nv = max(1, math.ceil((u1 - u0) / du - 1e-9)), max(1, math.ceil((v1 - v0) / dv - 1e-9))
    if nu * nv > max_pixels:
        scale = math.sqrt(max_pixels / (nu * nv))
        nu, nv = max(1, int(nu * scale)), max(1, int(nv * scale))
    u = u0 + (np.arange(nu) + 0.5) * (u1 - u0) / nu
    v = v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv
    return u, v, (u0, u1, v0, v1)


def field_difference(reference, other):
    """Difference map other - reference of two FieldDatas: {field: FieldData of the difference (signed, 'RdBu_r'),
    same_cells, max_abs, rms, range (the reference's finite value range), note}. Identical cells: the difference of
    the cell values; else both resampled (bilinear between cell centres) onto common_grid over the overlap (note
    says so). field None and the note when the fields do not overlap or are cut normal to different axes; cuts at
    different positions along the same axis are compared and the note names both positions."""
    from ..model.field_data import display_data
    from .canvas_scene import field_cells
    if ((reference.plane is None) != (other.plane is None) or tuple(reference.axes) != tuple(other.axes)
            or (reference.plane is not None and reference.plane[0] != other.plane[0])):
        return {'field': None, 'note': 'Not compared: the fields are cut on different planes.'}
    first, second = field_cells(reference), field_cells(other)
    cut_note = _cut_position_note(reference.plane, other.plane, first.extent)
    finite = np.asarray(first.values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    value_range = float(finite.max() - finite.min()) if finite.size else math.nan
    if same_cells(first, second):
        difference = np.asarray(second.values, dtype=np.float64) - np.asarray(first.values, dtype=np.float64)
        base = display_data(other)
        diff_field = dataclasses.replace(
            base, values=difference.astype(np.float32), display=None, reduction=None, triangulation=None,
            active_triangles=None, elements=None,
            x_centers=None if first.x_uniform and first.y_uniform else first.x_centers,
            y_centers=None if first.x_uniform and first.y_uniform else first.y_centers, extent=tuple(first.extent))
        note = ('Both triangle-mesh fields are sampled at the same points (one pixel grid): the difference of those '
                'samples.' if reference.triangulation is not None or other.triangulation is not None
                else 'Same cells in both runs: the difference of the cell values.')
        same = True
    else:
        grid = common_grid([first, second])
        if grid is None:
            return {'field': None, 'note': 'Not compared: the fields do not overlap.'}
        u, v, extent = grid
        difference = sample_cells(second, u, v) - sample_cells(first, u, v)
        diff_field = dataclasses.replace(
            display_data(other), values=difference.astype(np.float32), extent=extent, x_centers=None, y_centers=None,
            native_shape=None, display=None, reduction=None, triangulation=None, active_triangles=None, elements=None,
            mapped_centres=None)
        note = (f'Different cells: both runs resampled onto a common {u.size} x {v.size} grid over the region they '
                'share (linear between cell centres).')
        same = False
    info = dataclasses.replace(diff_field.info, label=f'{reference.info.label}, run − reference', signed=True,
                               cmap='RdBu_r')
    diff_field = dataclasses.replace(diff_field, info=info)
    values = difference[np.isfinite(difference)]
    max_abs = float(np.max(np.abs(values))) if values.size else math.nan
    rms = float(np.sqrt(np.mean(values * values))) if values.size else math.nan
    return {'field': diff_field, 'same_cells': same, 'max_abs': max_abs, 'rms': rms, 'range': value_range,
            'note': note + cut_note}


def _cut_position_note(reference_plane, other_plane, extent):
    """'' when two 3D cuts (normal axis, cell-centre position) lie at the same position (to 1e-9 of the in-plane
    extent) or the fields are 2D; else a note naming both positions: a saved 3D field is the cut through the cell
    centre nearest mid-height, so runs of another height or cell count are cut elsewhere (up to half a cell apart for
    the same domain) and the difference also holds the change between the two planes."""
    if reference_plane is None:
        return ''
    span = max(extent[1] - extent[0], extent[3] - extent[2], 1e-300)
    axis, position, other = reference_plane[0], float(reference_plane[1]), float(other_plane[1])
    if abs(position - other) <= 1e-9 * span:
        return ''
    return (f' The runs are cut at different positions ({axis} = {format_quantity(position, "m", 6)} in the '
            f'reference, {format_quantity(other, "m", 6)} in this run): the difference also holds the change between '
            'the two planes.')


def difference_text(difference, unit):
    """'Largest difference 1.2e-3 K (0.15 % of the reference's range), rms 3.4e-4 K (0.04 %)' of field_difference."""
    unit_text = f' {unit}' if unit and unit != '1' else ''
    max_abs, rms, value_range = difference['max_abs'], difference['rms'], difference['range']
    if not math.isfinite(max_abs):
        return 'No finite values to compare.'

    def share(value):
        return (f' ({100.0 * value / value_range:.3g} % of the reference\'s range)'
                if value_range and math.isfinite(value_range) else '')
    return (f'Largest difference {max_abs:.3g}{unit_text}{share(max_abs)}, '
            f'root mean square {rms:.3g}{unit_text}{share(rms)}')
