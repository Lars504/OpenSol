"""Short views of the API reference (describe(topic, brief=True), and what the command shows of a long text): one line
per part of a topic, params by name with unit and default, and without a topic every topic in one line."""
from collections import Counter

from . import describe as reference_text
from .describe_circuits import TOPIC as CIRCUITS_TOPIC
from .describe_circuits import circuits_blocks
from .describe_search import chapter_notes, first_sentence, note_name, scalar_outputs

_MAX_LINE_CHARS, _MAX_OVERVIEW_CHARS = 200, 115   # of a line in a topic's short view / in the list of all topics


def brief_text(topic, view, n_chars) -> str:
    """The short view of one topic (describe_topics()): view is its part of the reference, n_chars the length of its
    whole text."""
    (section, content), = view.items()
    blocks = _CHAPTERS[section](content) if section in _CHAPTERS else _type_blocks(section, content)
    return short_text(topic, blocks, n_chars)


def overview_text(registry) -> str:
    """Every topic in one line."""
    return reference_text._markdown(_overview_blocks(registry))


def short_text(topic, blocks, n_chars, owner=None) -> str:
    """Text of blocks that stand for one of n_chars; its first line says how to get that, or a part of it (owner: the
    topic its parts have, default this one)."""
    return reference_text._markdown([[f'Short view of {_size(n_chars)}. Whole: python -m open_sol describe {topic} '
                                      f'--full. One part: describe {owner or topic}.<name>.']] + blocks)


def clipped_text(topic, heading, lines, n_chars, owner=None) -> str:
    """The short view of bullets under a heading, a text of n_chars: a line of each."""
    return short_text(topic, [heading, [_clipped(line) for line in lines]], n_chars, owner)


def _size(n_chars):
    return f'{max(1, round(n_chars / 1000))} kB'


# What to begin with, then wishes that one would otherwise write a script for -> the part of the model file (or the
# command) that does it, with the words for describe
BEGIN = (
    '1. describe examples WORDS: a model near yours; copy the file and change the copy.',
    '2. python -m open_sol check MODEL.json: errors, sizes and time, before anything runs.',
    '3. python -m open_sol run MODEL.json --html: results, and a web page of them.',
    '4. python -m open_sol show MODEL_out: the results again; show MODEL.json: the outline of a model.')
WISHES = (
    ('one parameter over a range, or the peak of a curve over it', 'study.sweep', 'spec.SweepSpec'),
    ('one number or a curve of the whole sweep: threshold, slope, fill factor', "derived_values, source 'sweep'",
     'spec.DerivedValueSpec.source'),
    ('several parameters at once, or named cases to compare; tolerances', 'study.parameter_study',
     'spec.ParameterStudySpec'),
    ('pass or fail limits', 'study.parameter_study.limits', 'spec.ResultLimitSpec'),
    ('time steps of different length', 'study.settings.stages', 'time_dependent.stages'),
    ('a switching time or a level of a waveform as a parameter', '"PWL(0 0 {t_on} 1)"',
     'expressions.parameters_in_waveforms'),
    ('a number out of the fields, its peak over the whole run', 'derived_values, over_time', 'spec.DerivedValueSpec'),
    ('the time until a value is reached', 'derived_values, rises_to', 'spec.DerivedValueSpec.level'),
    ('a run that starts from the steady state', 'heat initial_state', 'heat.initial_state'),
    ('a check against a formula or measured values', 'reference, tolerance; analytic_curves',
     'spec.AnalyticCurveSpec'),
    ('a curve computed from results', 'derived_curves', 'spec.DerivedCurveSpec'),
    ('the best shape or material layout', 'study type optimization', 'optimization'),
    ('the best values of a few parameters', 'Python: optimize_parameters', 'results.python_api.optimize_parameters'),
    ('parameters fitted to measured values, or tuned until a result has the value wanted',
     'study.estimation, that value as the target', 'spec.EstimationSpec'),
    ('an optical data link or a circuit of guides, rings and couplers', 'a circuit file', 'circuits'),
    ('an interactive page with menus and sliders', 'app, then python -m open_sol app MODEL.json --html',
     'spec.AppSpec'))


def _overview_blocks(registry):
    reference = reference_text._checked_reference(registry, {'shared_features', 'physics_types', 'coupling_types',
                                                             'study_types'})
    chapters = {'goals': 'what to combine for a goal (vortices in a helium film)',
                'spec': 'every field of the model file', 'expressions': 'functions, constants and names of expressions',
                'geometry': 'object kinds', 'materials': 'library materials and property names',
                'mesh': 'mesh settings; of one kind: mesh.tensor, mesh.triangles, mesh.tetrahedra',
                'solvers': 'solver types and roles', 'examples': 'model files to start from',
                'circuits': 'photonic circuit files: lasers, modulators, rings, receivers; eye diagrams, error rates',
                'results': 'command line, reports, Python API, result columns', 'selftests': 'every self-test case'}
    blocks = [['# open_sol topics'],
              ['One line per topic; describe <topic> gives its text (a long one: its parts, --full: all), describe '
               '<physics>.<feature>[.<parameter>] one part, describe WORDS searches all of it.'],
              ['## Begin'], list(BEGIN),
              ['## I want ... / use ... (describe ...)'],
              [f'- {wish}: {means} ({topic})' for wish, means, topic in WISHES],
              ['## Chapters'], [f'- `{topic}` - {text}' for topic, text in chapters.items()]]
    for section, title in (('physics_types', 'Physics types'), ('coupling_types', 'Coupling types'),
                           ('study_types', 'Study types'), ('shared_features', 'Features of every physics type')):
        blocks += [[f'## {title}'], [_clipped(_item_line(item), _MAX_OVERVIEW_CHARS)
                                      for item in reference[section].values()]]
    from .describe_tools import package_lines   # read from the source texts, for this list only
    return blocks + [['## Python packages on plain numbers (for scripts; describe <package or name>)'],
                     [_clipped(line, _MAX_OVERVIEW_CHARS) for line in package_lines()]]


def _type_blocks(section, content):
    """A physics, coupling or study type or a feature: its full heading and facts, then one line per part."""
    (name, item), = content.items()
    if 'name' not in item:   # feature topic: {'features': {feature name: entry}}
        (feature_name, feature), = item['features'].items()
        return _feature_blocks(name, feature)
    if section == 'shared_features':
        return _feature_blocks('<any physics>', item)
    if section == 'coupling_types':
        heading, _, facts, _ = reference_text._coupling_blocks({**item, 'params': []}, {})
        return [heading, [first_sentence(item['description'])], facts, _params('Params', item['params'])]
    if section == 'study_types':
        heading, _, facts, _ = reference_text._study_blocks({**item, 'params': []}, {})
        return [heading, [first_sentence(item['description'])], facts, _params('Params', item['params'])]
    heading, _, facts = reference_text._physics_blocks({**item, 'features': {}}, {})[:3]
    outputs = scalar_outputs(item['scalar_outputs'])
    fields = {entry['name']: entry for entry in item['output_fields'] + item['state_fields']}
    return [heading, [first_sentence(item['description'])], facts[:-1], _params('Settings', item['settings']),
            [f"Material properties: {_names_with_units(item['material_properties'])}"],
            [f'Fields: {_names_with_units(fields.values())}'],
            [_clipped('Scalar outputs: ' + (item['scalar_outputs'] or 'none')) if not outputs
             else f"Scalar outputs: {', '.join(outputs)}"],
            [f"Source slots: {reference_text._names_text([slot['name'] for slot in item['source_slots']])}"],
            ['Features (parameters):', *(_item_line(feature, names=True) for feature in item['features'].values())]]


def _feature_blocks(owner, item):
    heading, _, facts, _ = reference_text._feature_blocks(owner, {**item, 'params': []}, {})
    keys = [f"- Result keys: {', '.join(key['key'] for key in item['result_keys'])}"] if 'result_keys' in item else []
    return [heading, [first_sentence(item['description'])], facts[:1] + keys, _params('Params', item['params'])]


def _item_line(item, names=False):
    """'- `name` - label: first sentence (parameter names)' in at most _MAX_LINE_CHARS before the names."""
    params = f" ({', '.join(param['name'] for param in item['params'])})" if names and item['params'] else ''
    return _clipped(f"- `{item['name']}` - {item['label']}: {first_sentence(item['description'])}") + params


def _clipped(line, max_chars=_MAX_LINE_CHARS):
    return line if len(line) <= max_chars else line[:max_chars].rsplit(' ', 1)[0] + ' ...'


def _params(title, params):
    """'- `name` [unit] = default - label' per param; required ones say so."""
    lines = []
    for param in params:
        default = param['default']
        value = (f' = {reference_text._choice_text(default)}' if default is not None
                 else '' if param['optional'] else ' (required)')
        lines.append(_clipped(f"- `{param['name']}`{_unit(param)}{value}{' - ' if param['label'] else ''}"
                              f"{param['label']}"))
    return [f'{title}:', *lines] if lines else [f'{title}: none']


def _unit(item):
    return f" [{item['unit']}]" if item['unit'] else ''


def _names_with_units(items):
    return ', '.join(f"{item['name']}{_unit(item)}" for item in items) or 'none'


def _goals_blocks(section):
    return [['## Goals'], [section['about']],
            *([f"### `{table['name']}` - {table['label']}", '',
               *(f"- `{goal['name']}` - {goal['label']}" for goal in table['goals'].values())]
              for table in section['tables'].values())]


def _spec_blocks(section):
    return [['## Model spec'], [section['about']],
            [f"- `{item['name']}` ({item['where']}): {', '.join(entry['name'] for entry in item['fields'])}"
             for item in section['dataclasses']],
            _notes('spec', section)]


def _notes(topic, section):
    """One line per heading of a chapter's notes: the name that shows it, the heading and the size of its text."""
    return ['Notes:', *(f'- `{note_name(heading)}` - {heading} ({_size(sum(map(len, lines)))})'
                        for heading, lines in chapter_notes(topic, section).items())]


def _expressions_blocks(section):
    return [['## Expressions'], [section['about']],
            ['Functions: ' + ', '.join(item['name'] for item in section['functions'])],
            ['Constants: ' + ', '.join(item['name'] for item in section['constants'])], _notes('expressions', section)]


def _geometry_blocks(section):
    return [['## Geometry'], [section['about']], [_item_line(item, names=True) for item in section['kinds'].values()],
            _notes('geometry', section)]


def _materials_blocks(section):
    return [['## Materials'], [section['about']],
            [_clipped(f"  - `{item['name']}`: {item['variant']}" if item['variant_of'] else
                      f"- `{item['name']}`: {first_sentence(item['description'])}")
             for item in section['library'].values()], _notes('materials', section)]


def _mesh_blocks(section):
    if 'kind' in section:   # topic mesh.<kind>
        return [*reference_text._mesh_kind_head(section), ['Notes:', *(_clipped(f'- {line}')
                                                                       for line in section['notes'])],
                _params('Mesh settings', section['params']),
                ['Lists:', *(_clipped(f"- `{entry['name']}`: {entry['help']}") for entry in section['fields'])]]
    return [['## Mesh'], [section['about']], _params('Mesh settings', section['params']),
            _notes('mesh', section)]


def _solvers_blocks(section):
    return [['## Solvers'], [section['about']], [_item_line(item, names=True) for item in section['types'].values()],
            _notes('solvers', section)]


def _results_blocks(section):
    return [['## Results, reports and files'], [section['about']], _notes('results', section),
            ['Result kinds (keys):', *(f"- `{kind}`: {', '.join(key['key'] for key in item['keys'])}"
                                       for kind, item in section['result_kinds'].items())]]


def _selftests_blocks(cases):
    families = Counter(case['name'].partition('_')[0] for case in cases)
    return [['## Registered selftest cases'],
            [f"{len(cases)} cases. describe selftests.<start of a name> shows those that start so, e.g. selftests."
             f"{next(iter(families), '')}; the names: python -m open_sol selftest --list."],
            ['Cases by the first word of their names: '
             + ', '.join(f'{family} {count}' for family, count in families.items())]]


_CHAPTERS = {'goals': _goals_blocks, 'spec': _spec_blocks, 'expressions': _expressions_blocks,
             'geometry': _geometry_blocks,
             'materials': _materials_blocks, 'mesh': _mesh_blocks, 'solvers': _solvers_blocks,
             CIRCUITS_TOPIC: lambda content: circuits_blocks(content, short=True),
             'results': _results_blocks, 'selftests': _selftests_blocks}
