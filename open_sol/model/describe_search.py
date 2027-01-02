"""Looking things up in the API reference without its exact topic name: a bare or partial name ('flux_monitor',
'heat.convection.h'), a name spelled otherwise, or words ('vortex trap light'), ranked over names, labels, help texts,
result columns and example models; and the Python tools of the package beside them (describe_tools)."""
import json
import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cache
from itertools import chain

from . import describe as reference_text
from .describe_circuits import SUBJECT_WORDS, TOPIC as CIRCUITS_TOPIC, circuit_uses, component_names
from .describe_goals import EXAMPLES_DIR, START_EXAMPLES, goal_lines, step_text, table_blocks
from .describe_solvers import role_lines
from .everyday_subjects import SUBJECTS
from .spec import CIRCUIT_FORMAT

MAX_HITS = 10            # entries a search or a list of owners shows (the record's n_hits counts all)
MAX_SUGGESTIONS = 5
MAX_TOOLS = 4            # Python tools shown under the hits of a search
_MAX_SAME_OWNER = 2      # of them features of the type asked for, when only another type has the feature
_MAX_ALSO, _MAX_ALSO_NAMED = 3, 12   # further topics of the same name printed per hit of a search / of a name
_MIN_SENTENCE_CHARS = 30
_MATCH_CHARS = 170       # length of the matching text printed per hit
_MIN_LISTED_OUTPUTS = 8  # fewer 'name:' in a scalar_outputs help are prose, not a list
_NAME_CUTOFF = 0.72      # least similarity of a suggested name
_WORD_CUTOFF = 0.75      # least similarity of a word taken for a mistyped one
# What people say -> words the texts use, only for words no text has (selftest api_reference_current checks both sides)
SYNONYMS = {
    'airflow': ('fan', 'flow'), 'amg': ('multigrid',), 'analyze': ('analysis',), 'antenna': ('dipole',),
    'au': ('gold',), 'blackbody': ('emissivity',), 'boiling': ('evaporation', 'latent'),
    'celsius': ('kelvin',), 'chimney': ('buoyancy',), 'decibel': ('db',), 'droplet': ('capillary',),
    'fiber': ('fibre',), 'fillet': ('rounded',), 'heatsink': ('fin',), 'homotopy': ('continuation',),
    'ilu': ('preconditioner',), 'kriging': ('surrogate',), 'learning': ('surrogate',), 'lookup': ('table',),
    'microresonator': ('resonator',), 'microring': ('ring',), 'muffler': ('duct',),
    'neural': ('surrogate',), 'opo': ('parametric',), 'rollin': ('superfluid',), 'snell': ('refraction', 'fresnel'),
    'sic': ('carbide',), 'solidification': ('melting', 'latent'), 'sonar': ('acoustic',),
    'spdc': ('parametric',), 'stiction': ('adhesion',), 'ultrasound': ('acoustic',), 'vapor': ('vapour',),
    'verdet': ('faraday',)}
# Words the texts have, but in another sense beside a certain word: {that word: {word: (what the texts say then)}}. They
# count only in a query with both, so 'carrier lifetime' and 'detection limit' stay as they are (same selftest), and
# less than the word itself (_SENSE_SHARE).
_STAY, _DETECT = ('trap', 'held', 'motion'), ('splitting', 'coupling', 'response')
SENSES = {'vortex': {**dict.fromkeys(('dwell', 'residence', 'lifetime'), _STAY),
                     **dict.fromkeys(('detect', 'detection', 'detector', 'readout', 'sensing', 'sensor'), _DETECT)}}
_SENSE_SHARE = 0.35
# What people ask for whole -> the topic that does it, listed first: their words are mostly names of other things (a
# solver's tolerance, a material's yield stress). Any order, number or ending of the words.
PURPOSES = {phrase: 'spec.ParameterStudySpec' for phrase in (
    'tolerances', 'tolerance analysis', 'tolerance study', 'fabrication tolerance', 'fabrication error',
    'manufacturing error', 'uncertainty', 'uncertainty analysis',
    'uncertainty quantification', 'statistics', 'statistical analysis', 'error bars', 'variability',
    'manufacturing tolerance', 'fabrication variation', 'manufacturing variation', 'process variation',
    'monte carlo', 'monte carlo analysis', 'yield', 'yield analysis', 'process corners', 'corner analysis',
    'worst case', 'random samples', 'sampling', 'sweep two parameters', 'sweep several parameters',
    'parameter grid')}
PURPOSES |= dict.fromkeys(('photonic circuit', 'optical circuit', 'photonic circuit file', 'circuit simulation',
                           'optical link', 'data link', 'optical transmitter', 'transmitter', 'eye diagram', 'eye',
                           'bit error rate', 'bit error', 'ber', 'link budget', 'power budget', 'optical transceiver',
                           'transceiver', 'wavelength multiplexing', 'wavelength division multiplexing', 'wdm',
                           'optical interconnect', 'optical communication'), CIRCUITS_TOPIC)
PURPOSES |= dict.fromkeys(('receiver', 'optical receiver'), f'{CIRCUITS_TOPIC}.receiver')
PURPOSES |= dict.fromkeys(('ring modulator', 'microring modulator'), f'{CIRCUITS_TOPIC}.ring_modulator')
PURPOSES |= dict.fromkeys(('mach zehnder', 'mach zehnder modulator'), f'{CIRCUITS_TOPIC}.mach_zehnder_modulator')
PURPOSES |= dict.fromkeys(('report page', 'result page', 'web page of results', 'html report'),
                          'results.command_line.run')   # run MODEL.json --html
PURPOSES |= dict.fromkeys(('run cases in parallel', 'parallel cases', 'parallel sweep', 'parallel parameter study',
                           'run sweep in parallel', 'faster parameter study', 'faster sweep', 'speed up a sweep',
                           'speed up a parameter study', 'use all cores', 'several cores', 'multiprocessing', 'jobs',
                           'cases side by side', 'cases at the same time'), 'results.command_line.run')   # --jobs
PURPOSES |= dict.fromkeys(('start from steady state', 'start from a stationary result', 'start from a stationary state',
                           'start from stationary study', 'start from steady solution', 'steady initial state',
                           'start transient from steady state', 'start time dependent from stationary'),
                          'heat.initial_state')
PURPOSES |= dict.fromkeys(('time until a value is reached', 'time to reach a value', 'time to reach a temperature',
                           'time to reach a level', 'time until temperature reached', 'how long until',
                           'stop when temperature reached', 'stop when a value is reached', 'threshold crossing time'),
                          'spec.DerivedValueSpec.level')
PURPOSES |= dict.fromkeys(('threshold voltage', 'extract threshold voltage', 'compare sweep points', 'curve over a sweep',
                           'value across a sweep', 'number of the whole sweep', 'result of a sweep',
                           'slope over a sweep', 'derivative over a sweep', 'gradient over a sweep', 'fit over a sweep',
                           'fit a sweep', 'where a sweep reaches a value', 'fill factor', 'open circuit voltage',
                           'ideality factor', 'subthreshold slope', 'subthreshold swing', 'transconductance',
                           'sweep in a parameter study', 'sweep within a parameter study', 'sweep for several designs',
                           'nested sweep'), 'spec.DerivedValueSpec.source')
PURPOSES |= dict.fromkeys(('temperature dependent heat transfer coefficient', 'heat transfer coefficient',
                           'temperature dependent convection'), 'heat.convection')
PURPOSES |= dict.fromkeys(('tune a parameter to reach a target', 'tune to a target', 'tune a parameter', 'tuning loop',
                           'reach a target', 'reach a target value', 'match a target value', 'goal seek',
                           'find the parameter that gives a value', 'solve for a parameter'),
                          'spec.EstimationSpec')   # the value wanted in place of a measured one
PURPOSES |= dict.fromkeys(('design search', 'parameter search', 'best parameters', 'find the best parameters',
                           'best design parameters', 'optimize parameters', 'optimize a few parameters',
                           'optimize without gradients', 'gradient free optimization', 'bayesian optimization'),
                          'results.python_api.optimize_parameters')
PURPOSES |= dict.fromkeys(('transmission loss', 'sound transmission loss', 'sound transmission', 'sound insulation',
                           'sound reduction index', 'sound absorption', 'sound through a wall',
                           'sound through a panel', 'oblique incidence sound', 'sound at oblique incidence',
                           'sound at an angle', 'incident plane sound wave', 'incident sound',
                           'incident sound wave', 'diffuse field sound', 'soundproof wall',
                           'acoustic metamaterial'), 'pressure_acoustics.sound_port')
# Words beside a one-word name of everyday_subjects.SUBJECTS that leave it the whole query
_DEVICE_WORDS = frozenset('analysis calculate calculation design device model modeling modelling problem simple simulate '
                          'simulation system'.split())
# Weight of an entry with Entry.subjects in a search that names none of them, and its highest score over the best other
# hit: with the bonus of _search for a sentence (up to 1.5) it stays behind that one.
_OFF_SUBJECT, _OFF_SUBJECT_TOP = 0.3, 0.6
_STOP_WORDS = frozenset('a an and are as at be between by can do does for from get give how i in into is it make me my '
                        'of on one or set show that the there this to two use using want what when where which with'
                        .split())
# entry kind -> rank weight: what one writes into a model before its parts, then examples
_KIND_WEIGHTS = {'physics type': 1.25, 'feature': 1.2, 'feature of every physics type': 1.2, 'coupling type': 1.2,
                 'study type': 1.2, 'goal': 1.0, 'solver type': 1.0, 'geometry kind': 1.0,
                 'library material': 1.0, 'chapter': 1.1,
                 'example': 0.85, 'setting': 0.85, 'material property': 0.85, 'parameter': 0.8,
                 'result column': 0.7, 'circuit component': 1.2, 'mesh setting': 1.0}
_DEFAULT_KIND_WEIGHT = 0.8
_NAMED_KINDS = ('physics type', 'feature', 'coupling type', 'study type', 'library material')
_MODEL_KINDS = ('example',)
_MODEL_WORDS = frozenset(('example', 'examples'))   # among the words searched: only example models
# kind -> a word its entries answer to, so that 'studies eigenfrequency' or 'physics superfluid' finds them
_KIND_WORDS = {'physics type': 'physics', 'feature': 'feature', 'feature of every physics type': 'feature',
               'coupling type': 'coupling', 'study type': 'study'}
_NAME_WEIGHT, _LABEL_WEIGHT, _FIRST_SENTENCE_WEIGHT, _OWNER_WEIGHT, _TEXT_WEIGHT = 5.0, 4.0, 2.5, 1.5, 1.2
# white space after a full stop or semicolon, not after one of an abbreviation; the dot of 'Results.load' has none
_SENTENCE_END = re.compile(r'(?<=[a-z0-9)\]]{2}[.;])' + ''.join(
    rf'(?<!\b{word}\.)' for word in reference_text.ABBREVIATIONS) + r'\s+(?=\S)')
_BLANKED = str.maketrans({code: ' ' for code in range(128) if not chr(code).isalnum()})   # texts are ASCII
_JOINED = {code: blank for code, blank in _BLANKED.items() if code != ord('-')} | {ord('-'): None}
_NOTE_PART = re.compile(   # 'run(spec', 'Results.field(name', 'check MODEL.json [', 'build {nx', 'sweep null or'
    r'(Results|(?:Results\.)?[a-z][\w-]*)(?=\(|: status| [\[{(]| [A-Z]{2}| null )')
_CAMEL = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')
_SUFFIXES = ('izations', 'isations', 'ization', 'isation', 'ations', 'ation', 'ating', 'ators', 'ator', 'ated', 'ates',
             'ate', 'ities', 'ity', 'ically', 'ical', 'ics', 'ic', 'ings', 'ing', 'izes', 'ized', 'ize',
             'ised', 'ise', 'ions', 'ion', 'ives', 'ive', 'ally', 'als', 'al', 'ly', 'ers', 'er', 'ors', 'or', 'ed',
             'es', 'e', 's')   # longest first
_IRREGULAR = {'errors': 'error', 'vortices': 'vortex', 'vertices': 'vertex', 'matrices': 'matrix', 'indices': 'index',
              'axes': 'axis', 'tetrahedra': 'tetrahedron', 'modes': 'mode', 'modal': 'mode'}


@dataclass(eq=False)
class Entry:
    """One documented thing: topic (what describe() takes, '<physics>.<feature>.<param>' for a part of a topic), kind
    in words, own name, label, help text, words of its owner; lines (a param: its dict, rendered on demand) and data
    show it, None for a topic of its own."""
    topic: str
    kind: str
    name: str
    label: str
    text: str
    owner: str = ''
    lines: list | dict | None = None
    data: object = None
    aliases: tuple = ()       # further names it answers to
    subjects: tuple = ()      # words of which a search should have one, else it ranks low (_OFF_SUBJECT); (): none
    words: dict = field(default_factory=dict)   # stem -> weight of the best place it stands in, filled by _Index


# ---- entries ----
def _entries(reference):
    """Every Entry of a reference dict (all sections; selftests are left out: listing them imports every case)."""
    found = []
    for topic, title in (('goals', 'Goals'), ('spec', 'Model spec'), ('expressions', 'Expressions'),
                         ('geometry', 'Geometry'),
                         ('materials', 'Materials'), ('mesh', 'Mesh'), ('solvers', 'Solvers'),
                         ('results', 'Results, reports and files')):
        found.append(Entry(topic, 'chapter', topic, title, reference[topic]['about']))
    _add_goals(found, reference['goals'])
    _add_model_entries(found, reference)
    for feature in reference['shared_features'].values():
        _add_type(found, feature['name'], 'feature of every physics type', feature, '')
    for name, physics in reference['physics_types'].items():
        _add_physics(found, physics)
        roles = reference['solvers']['physics_roles'].get(name, {})
        found.append(Entry(f'{name}.solvers', 'solver roles', 'solvers', 'Solver roles', '', '',
                           role_lines(name, roles, reference['solvers']['notes']), roles))
    for section, kind in (('coupling_types', 'coupling type'), ('study_types', 'study type')):
        for item in reference[section].values():
            _add_type(found, item['name'], kind, item, '')
    _add_circuits(found, reference[CIRCUITS_TOPIC])
    _add_result_entries(found, reference['results'])
    _add_examples(found)
    return found


def _add_goals(found, section):
    """The tables of the chapter 'goals' and each goal in them."""
    for table in section['tables'].values():
        topic = f"goals.{table['name']}"
        found.append(Entry(topic, 'goals', table['name'], table['label'], table['about'], 'goals',
                           reference_text._markdown(table_blocks(table)).split('\n')[:-1], table,
                           subjects=table['subjects']))
        for goal in table['goals'].values():
            steps = '; then '.join(map(step_text, goal['steps']))
            found.append(Entry(f"{topic}.{goal['name']}", 'goal', goal['name'], goal['label'],
                               f"{steps}. {goal['text']}".replace('`', ''), f"goals {table['label']}", goal_lines(goal),
                               goal, subjects=table['subjects']))


def _add_model_entries(found, reference):
    """Entries of the chapters about the model file: spec, expressions, geometry, materials, mesh, solvers."""
    spec, mesh_params = reference['spec'], {param['name'] for param in reference['mesh']['params']}
    for item in spec['dataclasses']:
        about = item['about']
        fields = ', '.join(entry['name'] for entry in item['fields'])
        lines = [f"#### `{item['name']}` - {item['where']}", '', *([about, ''] if about else []),
                 *(line for entry in item['fields'] for line in reference_text._spec_field_lines(entry))]
        found.append(Entry(f"spec.{item['name']}", 'part of the model file', item['name'],
                           about.partition('.')[0] or item['where'],
                           f'{about} Fields: {fields}.'.lstrip(), lines=lines, data=item))
        for entry in item['fields']:
            if item['name'] == 'MeshSpec' and entry['name'] in mesh_params:   # documented as mesh.<name>
                continue
            found.append(Entry(f"spec.{item['name']}.{entry['name']}", 'field of the model file', entry['name'], '',
                               entry['help'], item['name'], reference_text._spec_field_lines(entry), entry,
                               (f"{item['name'].removesuffix('Spec')}.{entry['name']}",)))   # study.sweep
    expressions = reference['expressions']
    for item in expressions['functions']:
        found.append(Entry(f"expressions.{item['name']}", 'expression function', item['name'], '',
                           item['description'], 'expressions', [f"- {item['description']}"], item))
    for item in expressions['constants']:
        line = f"- `{item['name']}` = {reference_text._value_text(item['value'])}: {item['description']}"
        found.append(Entry(f"expressions.{item['name']}", 'expression constant', item['name'], '',
                           item['description'], 'expressions', [line], item))
    for name, item in reference['geometry']['kinds'].items():
        _add_part(found, reference_text._geometry_blocks, reference['geometry'], 'kinds', name, 'geometry',
                  'geometry kind', item['label'], item['description'], item)
        _add_params(found, f'geometry.{name}', item['params'], f"geometry {name} {item['label']}")
    materials = {**reference['materials'], 'property_vocabulary': {}, 'dispersion_models': {}}
    labels = {param['name']: f"{param['name']} {param['label']}" for physics in reference['physics_types'].values()
              for param in physics['material_properties']} | {'eps_r': 'eps_r relative permittivity refractive index'}
    for name, item in materials['library'].items():
        _add_part(found, reference_text._materials_blocks, materials, 'library', name, 'materials',
                  'library material', '', item['description'], item, ' '.join(
                      labels.get(prop, prop) for prop in [*item['properties'], *item['tables']])
                  + (' refractive index permittivity' if item['dispersion'] else ''))
    poles = {**reference['materials'], 'library': {}, 'property_vocabulary': {}}
    for model, params in reference['materials']['dispersion_models'].items():
        fields = ', '.join(param['name'] for param in params)
        _add_part(found, reference_text._materials_blocks, poles, 'dispersion_models', model, 'materials',
                  'dispersion model', 'Item of MaterialSpec.dispersion', f'Fields of a "{model}" item: {fields}.',
                  params)
        _add_params(found, f'materials.{model}', params, f'materials dispersion pole model {model}')
    for kind, item in reference['mesh']['kinds'].items():
        found.append(Entry(f'mesh.{kind}', 'mesh kind', kind, item['label'], '', 'mesh'))
    _add_params(found, 'mesh', reference['mesh']['params'], 'mesh', 'mesh setting')
    for entry in found[-len(mesh_params):]:
        entry.aliases = (f'MeshSpec.{entry.name}', f'spec.MeshSpec.{entry.name}')
    for name, item in reference['solvers']['types'].items():
        solvers = {**reference['solvers'], 'physics_roles': {}}
        _add_part(found, reference_text._solvers_blocks, solvers, 'types', name, 'solvers', 'solver type',
                  item['label'], item['description'], item)
        _add_params(found, f'solvers.{name}', item['params'], f"solver {name} {item['label']}", 'solver setting')
    for topic in ('expressions', 'spec', 'geometry', 'materials', 'mesh', 'solvers'):
        _add_notes(found, topic, reference[topic])


def _add_part(found, render, section, key, name, topic, kind, label, text, data, owner=''):
    """A part of a chapter with a heading of its own: its lines are cut out of the chapter rendered with it alone."""
    blocks = render({**section, 'about': '', 'notes': [], key: {name: data}})
    start = next(index for index, block in enumerate(blocks) if f'`{name}`' in (block or [''])[0]
                 and block[0].startswith('#'))
    end = next((index for index in range(start + 1, len(blocks)) if (blocks[index] or [''])[0].startswith('#')),
               len(blocks))
    lines = reference_text._markdown(blocks[start:end]).split('\n')[:-1]
    found.append(Entry(f'{topic}.{name}', kind, name, label, text, f'{topic} {owner}', lines, data))


def chapter_notes(topic, section):
    """{heading: lines} of the notes of a chapter."""
    if topic == 'expressions':
        return {'Syntax': section['syntax'], 'Names': section['availability'],
                'Parameters in waveforms': section['text_parameters']}
    notes = section['notes']
    return notes if isinstance(notes, dict) else {f'{topic.capitalize()} notes': notes}


def note_name(heading):
    """The name of a heading of notes: 'Command line' -> command_line."""
    return re.sub(r'[^a-z0-9]+', '_', heading.partition('(')[0].lower()).strip('_')


def _add_notes(found, topic, section):
    """The notes of a chapter: each heading a part of it ('results.command_line'); of 'results' also each line that
    starts with the name of a command, key or function ('results.python_api.run', also Results.field); its other
    bullets are found by words only."""
    for heading, lines in chapter_notes(topic, section).items():
        name = note_name(heading)
        found.append(Entry(f'{topic}.{name}', 'notes', name, heading, '', topic,
                           [f'### {heading}', '', *reference_text._bullets(lines)],
                           {'heading': heading, 'lines': lines}))
        part = None
        for line in lines:
            start = _NOTE_PART.match(line) if topic == 'results' else None
            if start is not None:
                own = start.group(1).rpartition('.')[2]
                aliases = (start.group(1),) if own != start.group(1) else ()
                text = '' if own == 'describe' else line   # else the searches it gives as examples find themselves
                part = Entry(f'{topic}.{name}.{own}', 'part of the notes', own, heading, text, topic, [f'- {line}'],
                             {'heading': heading, 'lines': [line]}, aliases)
                found.append(part)
                continue
            if part is not None and line.startswith('  - '):   # a sub-bullet belongs to the line it stands under
                part.lines.append(line)
                part.data['lines'].append(line)
            else:
                part = None
            if not line.startswith('describe'):
                found.append(Entry(f'{topic}.{name}', 'notes', '', heading, line, topic))


def _add_circuits(found, section):
    """The chapter of photonic circuits with its notes, its components and their parameters, settings and measures."""
    first = len(found)
    found.append(Entry(CIRCUITS_TOPIC, 'chapter', CIRCUITS_TOPIC, 'Photonic circuits', section['about']))
    for entry in section['components'].values():
        topic = f"{CIRCUITS_TOPIC}.{entry['name']}"
        found.append(Entry(topic, 'circuit component', entry['name'], entry['label'],
                           f"{entry['description']} {' '.join(entry['equations'])}", 'photonic circuit component'))
        _add_params(found, topic, entry['params'], f"photonic circuit {entry['name']} {entry['label']}")
    for name, params in section['settings'].items():
        _add_params(found, f'{CIRCUITS_TOPIC}.{name}', params, f'photonic circuit {name} analysis', 'setting')
    for item in section['measures']:
        unit = f" [{item['unit']}]" if item['unit'] else ''
        found.append(Entry(f"{CIRCUITS_TOPIC}.measures.{item['name']}", 'measure of a circuit', item['name'], '',
                           item['meaning'], f"photonic circuit variation {item['analysis']}",
                           [f"- `{item['name']}`{unit} ({item['analysis']}): {item['meaning']}"], item))
    _add_notes(found, CIRCUITS_TOPIC, section)
    for entry in found[first:]:
        entry.subjects = SUBJECT_WORDS


def _add_type(found, topic, kind, item, owner):
    """A type or feature with its params."""
    found.append(Entry(topic, kind, item['name'], item['label'], item['description'], owner))
    _add_params(found, topic, item['params'], f"{owner} {item['name']} {item['label']}")


def _add_params(found, owner_topic, params, owner, kind='parameter'):
    for param in params:
        choices = f" Choices: {', '.join(map(str, param['choices']))}." if param['choices'] else ''
        found.append(Entry(f"{owner_topic}.{param['name']}", kind, param['name'], param['label'],
                           param['help'] + choices, owner, param, param))   # lines: rendered on demand


def _add_physics(found, physics):
    name, owner = physics['name'], f"{physics['name']} {physics['label']}"
    found.append(Entry(name, 'physics type', name, physics['label'], physics['description']))
    _add_params(found, name, physics['settings'], owner, 'setting')
    _add_params(found, name, physics['material_properties'], owner, 'material property')
    for info in {item['name']: item for item in physics['state_fields'] + physics['output_fields']}.values():
        found.append(Entry(f"{name}.{info['name']}", 'field', info['name'], info['label'], '', owner,
                           [reference_text._field_line(info)], info))
    if physics['scalar_outputs']:
        found.append(Entry(f'{name}.scalar_outputs', 'scalar outputs', 'scalar_outputs', 'Scalar outputs',
                           physics['scalar_outputs'], owner, [physics['scalar_outputs']], physics['scalar_outputs']))
    for output, meaning in scalar_outputs(physics['scalar_outputs']).items():
        found.append(Entry(f'{name}.{output}', 'scalar output', output, '', meaning, owner,
                           [f'- `{output}`: {meaning}'], {'name': output, 'meaning': meaning}))
    for feature in physics['features'].values():
        _add_type(found, f"{name}.{feature['name']}", 'feature', feature, owner)


def scalar_outputs(text):
    """{name: meaning} of a physics type's scalar_outputs help that is a list 'name: meaning; name: meaning; ...';
    {} for one in prose."""
    starts = list(re.finditer(r'(?:^|(?<=[;:.,] ))([a-z]\w*)(?=:\s)', text or ''))
    if len(starts) < _MIN_LISTED_OUTPUTS:
        return {}
    return {start.group(1): re.sub(r'\.\s[^.]*:$', '', text[start.end() + 2:end].strip()).strip(' ;.')
            for start, end in zip(starts, [later.start() for later in starts[1:]] + [len(text or '')])}


def _add_result_entries(found, results):
    for kind, item in results['result_kinds'].items():
        made_by = reference_text._names_text(item['produced_by'])
        lines = [f'#### Result kind `{kind}`', '', f'Produced by: {made_by}', '',
                 *(f"- `{column['key']}`: {column['meaning']}" for column in item['keys'])]
        found.append(Entry(f'results.{kind}', 'result kind', kind, '', '',
                           ' '.join(column['key'] for column in item['keys']), lines, item))
        for column in item['keys']:
            found.append(Entry(f"results.{kind}.{column['key']}", 'result column', column['key'], '',
                               column['meaning'], f'result {kind}',
                               [f"- `{column['key']}`: {column['meaning']}", '', f'Produced by: {made_by}'], column))
    _add_notes(found, 'results', results)


def _add_examples(found):
    """The model files under examples/ (read as JSON only); none in an installed package."""
    for path in sorted(EXAMPLES_DIR.rglob('*.json')):
        folders = path.relative_to(EXAMPLES_DIR).parts[:-1]
        if any(folder.endswith('_out') or folder.startswith('.') for folder in folders):   # run directories
            continue
        model = json.loads(path.read_text(encoding='utf-8'))
        topic = '/'.join(('examples', *folders, path.name))
        title, text = (_ascii(model.get(key) or '') for key in ('title', 'description'))
        if model.get('format') == CIRCUIT_FORMAT:
            uses = circuit_uses(model)
            varied = ' --variation' if model.get('variation') else ''
            use = f'python -m open_sol circuit {topic}{varied} --html runs it.'
        else:
            uses = reference_text._model_uses({'study': {'type': 'time_dependent'}, **model})
            use = f'python -m open_sol show {topic} prints its outline.'
        lines = [f'### Example `{topic}` - {title}', '', *text.split('\n'), '', f'Uses {uses}.', '',
                 f'Copy the file and change the copy; {use}']
        found.append(Entry(topic, 'example', path.stem, title, f'{text} Uses {uses}.', ' '.join(folders), lines,
                           {'title': title, 'description': text, 'uses': uses, 'file': topic},
                           aliases=(topic.removesuffix('.json'), topic.removeprefix('examples/'), path.name)))


def _ascii(text):
    """Text of a model file in ASCII, as all of describe's: what has no ASCII form is dropped or replaced."""
    for character, plain in (('\u00b0', ' deg'), ('\u00b5', 'u'), ('\u03bc', 'u'), ('\u2013', '-'), ('\u2014', '-'),
                             ('\u00d7', 'x'), ('\u00b7', ' ')):
        text = text.replace(character, plain)
    return text.encode('ascii', 'replace').decode('ascii')


# ---- words ----
@cache
def _stem(word):
    """Word without its ending, so that trap / traps / trapping or optics / optical meet (>= 4 letters stay)."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if len(word) <= 3 or word.endswith(('ss', 'us', 'is')):
        return word
    if word.endswith('ies') and len(word) > 5:
        return word[:-3] + 'y'
    shortest = 3 if word.endswith(('s', 'ing', 'ed')) else 4
    stem = next((word[:-len(ending)] for ending in _SUFFIXES
                 if word.endswith(ending) and len(word) - len(ending) >= shortest), word)
    if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in 'sl':   # trapp(ing) -> trap
        stem = stem[:-1]
    return stem[:-1] if len(stem) > 4 and stem.endswith('e') else stem


def _words(text):
    """Lower-case words of a text or name in no order; a hyphenated word gives its parts and the joined form."""
    text = text.lower()
    words = set(text.translate(_BLANKED).split())
    return words | set(text.translate(_JOINED).split()) if '-' in text else words


def _name_words(name):
    """Words of a name: 'StudySpec' gives study, spec and studyspec."""
    return _words(name) | _words(_CAMEL.sub(' ', name)) if name.lower() != name else _words(name)


class _Index:
    """Words of every entry (Entry.words: stem -> weight of the best place it stands in), the entries per stem and the
    entries per name (each trailing part of the topic, spelling normalized)."""

    def __init__(self, entries):
        self.entries = entries
        self.by_stem, self.by_name, self.by_label, self.vocabulary = {}, {}, {}, {}
        self._stems_of = {}   # text -> its stems (names, labels, owners and shared help texts repeat)
        for entry in entries:
            whole = self._stems(entry.text)
            words = entry.words
            if whole:   # the shorter the text the more a word of it says
                words.update(dict.fromkeys(whole, _TEXT_WEIGHT * min(1.0, (40.0 / len(whole)) ** 0.25)))
            owner = f"{entry.owner} {_KIND_WORDS.get(entry.kind, '')}"
            for text, weight in ((owner, _OWNER_WEIGHT), (first_sentence(entry.text), _FIRST_SENTENCE_WEIGHT),
                                 (entry.label, _LABEL_WEIGHT)):
                for stem in self._stems(text):
                    if words.get(stem, 0.0) < weight:
                        words[stem] = weight
            words.update(dict.fromkeys(self._stems(entry.name, _name_words), _NAME_WEIGHT))
            for stem in words:
                self.by_stem.setdefault(stem, []).append(entry)
            for name in _names_of(entry):
                self.by_name.setdefault(normalized(name), []).append(entry)
            if entry.name and entry.label:
                self.by_label.setdefault(_label_name(entry), []).append(entry)
        of_circuits = {}                      # 'absorbed_share' names one where nothing of a model has that name
        for entry in entries:
            if entry.topic.startswith(f'{CIRCUITS_TOPIC}.') and '_' in entry.name and entry.name not in self.by_name:
                of_circuits.setdefault(entry.name, []).append(entry)
        self.by_name.update(of_circuits)

    def _stems(self, text, words_of=_words):
        stems = self._stems_of.get(text)
        if stems is None:
            words = {word: _stem(word) for word in sorted(words_of(text))}
            self.vocabulary.update(words)
            stems = self._stems_of[text] = tuple(dict.fromkeys(words.values()))
        return stems


def _names_of(entry):
    """Spellings that name an entry: its topic, every trailing part of it, and '<first>.<last>' of a longer one."""
    if not entry.name:
        return ()
    if entry.kind == 'example':
        return (entry.topic, entry.name, *entry.aliases)
    parts = entry.topic.split('.')
    if parts[0] == CIRCUITS_TOPIC:   # 'laser' and 'length' stay words to search for, 'ring_modulator' names one
        return ([entry.topic, *(['.'.join(parts[1:])] if len(parts) > 2 else [])]
                + ([entry.name] if entry.kind == 'circuit component' and '_' in entry.name else []))
    tails = ['.'.join(parts[start:]) for start in range(len(parts))] + list(entry.aliases)
    return tails + [f'{parts[0]}.{parts[-1]}'] if len(parts) > 2 else tails


def _label_name(entry):
    """The label written as a name: 'Sound speed (longitudinal)' -> sound_speed."""
    return normalized(entry.label.partition('(')[0])


def normalized(name):
    """A name with case, hyphens and spaces forgiven."""
    return re.sub(r'[\s_-]+', '_', name.strip().lower())


def first_sentence(text):
    """text up to its first full stop or semicolon beyond a few words ('Eigenfrequency study.' alone says little)."""
    end = _SENTENCE_END.search(text, _MIN_SENTENCE_CHARS)
    return text[:end.start()].rstrip(';') if end else text


# ---- looking up ----
def look_up(query, registry, brief=False, index=None, search=False):
    """_look_up_model with the Python tools of the package (describe_tools) beside what the model features give, whose
    answers stay as they are: a name written as code that only a tool has shows the tool ('answer' 'tool', 'entry' its
    record); else the record's 'tools' lists, as hits do, the tools of that name or with all the words, and the text
    ends with them. 'answer' 'search' without hits when only tools have the words."""
    from .describe_tools import is_code_name, tool_text   # it builds on this module
    words = [word for word in re.split(r'[\s,;]+', query.strip().strip('?')) if word]
    named = {word: _tools_named(word) for word in words} if words and not search else {}
    if named and all(is_code_name(word) and tools for word, tools in named.items()):
        if index is None:
            index = _Index(_entries(reference_text._checked_reference(registry, _SECTIONS)))
        if not any(_named(index, word) for word in named):
            found = list(dict.fromkeys(tool for tools in named.values() for tool, _ in tools))
            short = brief if len(found) == 1 or brief is not None else True
            record = _record(query, 'tool', '', len(found), [_hit([tool]) for tool in found])
            record['entry'] = found[0].data if len(found) == 1 else [tool.data for tool in found]
            return record, '\n'.join(tool_text(tool.name, tool, short) for tool in found)
    same_name = named[words[0]] if len(words) == 1 and named else []
    with_tools = _MODEL_WORDS.isdisjoint(word.lower() for word in words)   # else only models are asked for
    try:
        record, text = _look_up_model(query, registry, brief, index, search)
    except reference_text.UnknownTopicError as exc:
        if exc.record is None or not with_tools:
            raise
        tools = same_name or ([] if len(words) == 1 and is_code_name(words[0]) else _tools_with(words))
        if not tools:
            tools = _tools_like(words)
            if not tools:
                raise
            exc.record['tools'] = shown = [_hit([tool]) for tool in tools]
            raise reference_text.UnknownTopicError(f"{exc}\n\n{_tools_block('Python tools close to it:', shown)}",
                                                   exc.record) from None
        shown = [_hit([tool], sentence) for tool, sentence in tools]
        record = {**_record(query, 'search', 'No model feature fits; Python tools do.', 0, []), 'tools': shown}
        return record, _tools_block(f'No model feature fits `{query}`, but Python tools of the package do:', shown)
    if with_tools and record['answer'] in ('search', 'names', 'entry'):
        tools = same_name if record['answer'] != 'search' else _tools_with(words)
        if record['answer'] == 'search':
            tools = list({tool: sentence for tool, sentence in [*same_name, *tools]}.items())
        record['tools'] = shown = [_hit([tool], sentence) for tool, sentence in tools[:MAX_TOOLS]]
        if shown:
            text += '\n' + _tools_block('Python tools of the package (for scripts, no model file):', shown)
    return record, text


def _look_up_model(query, registry, brief=False, index=None, search=False):
    """Record of a query that is no topic: {'query', 'answer': 'entry' (hits[0] is what the name means, its dict in
    'entry'), 'names' (several things have the name), 'topics' (each word names something: 'entry' is {word: what it
    names}) or 'search' (words), 'note', 'n_hits', 'hits': [{'topic', 'also' (topics of the same name and label),
    'kind', 'label', 'text' (the sentence that matches)}], 'entry'}, and its markdown text; brief: as describe's;
    index: a ready _Index of the registry's entries; search: names are words to search for too. A word of _MODEL_WORDS
    among the words is not looked for: it asks for the example files that have the others.
    UnknownTopicError (with the record, 'answer' 'unknown', hits = the closest) when a name or word is not found."""
    words = [word for word in re.split(r'[\s,;]+', query.strip().strip('?')) if word]
    if len(words) == 1 and words[0].startswith('selftests.') and not search:
        return _selftest_cases(query, words[0].partition('.')[2], registry, brief)
    if index is None:
        index = _Index(_entries(reference_text._checked_reference(registry, _SECTIONS)))
    if len(words) == 1 and not search:
        named = _named(index, words[0])
        purpose = _purpose_entry(index, words)
        if named and (purpose is None or purpose in named):   # 'statistics': a setting too, listed behind the purpose
            return _name_answer(index, query, named, registry, brief)
    if len(words) == 2 and not search:   # 'mesh triangles' in any order and number is the topic mesh.triangles
        both = {_stem(word.lower()) for word in words}
        kind = [entry for entry in index.entries if entry.kind == 'mesh kind' and both == {'mesh', _stem(entry.name)}]
        if kind:
            return _name_answer(index, query, kind, registry, brief)
    asked = [word for word in words if word.lower().translate(_BLANKED).strip() not in _MODEL_WORDS]
    if len(asked) < len(words):
        return _look_up_models(index, query, asked, registry, brief)
    are_topics, offer = (False, '') if search or len(words) == 1 else _named_words(index, words, registry)
    if are_topics:
        return _show_each(index, query, words, registry, brief)
    unknown = [] if search else _unknown_names(index, words, registry)
    if unknown:
        return _show_each(index, query, [word for word in words if word not in unknown], registry, brief, unknown)
    is_name = len(words) == 1 and not search and re.search(r'[._/-]', words[0])
    stems, notes, is_guess, all_words = _query_stems(index, words)
    notes += [offer] if offer else []
    hits = _search(index, stems)
    purpose = None if is_name else _purpose_entry(index, asked)
    if purpose is not None:
        told = dict(hits).get(purpose) or first_sentence(purpose.text)
        hits = [(purpose, told), *(hit for hit in hits if hit[0] is not purpose)]
        notes, is_guess = [note for note in notes if not is_guess], False   # none of its words is mistyped
    subject = None if is_name or purpose is not None else _subject(index, asked)
    if subject is not None:
        name, near, said = subject
        rest = [] if is_guess else [hit for hit in hits if hit[0] not in near and _has_all(hit[0], stems)]
        listed = [*([entry] for entry in near), *_groups([entry for entry, _ in rest])][:MAX_HITS]
        shown = [_hit(group, dict(rest).get(group[0]), stems) for group in listed]
        note = ' '.join([f'Nearest to `{name}`.', *([said] if said else [])])
        return _record(query, 'search', note, len(shown), shown), _text([note], shown, _READ_MORE)
    if is_name or is_guess or not hits:
        return _refuse(index, query, query, stems, hits, notes, registry)
    groups = _groups([entry for entry, _ in hits])
    n_whole = sum(any(_has_all(entry, stems) for entry in entries) for entries in groups)
    if not n_whole:
        notes.append('No entry has all the words.')
    sentences = dict(hits)
    shown = [_hit(group, sentences.get(group[0]), stems) for group in groups[:MAX_HITS]]
    record = _record(query, 'search', ' '.join(notes), n_whole or len(groups), shown)
    head = (f'Search for `{query}`: ' + (f"{n_whole} {'entry has' if n_whole == 1 else 'entries have'} "
                                         f'{all_words}; ' if n_whole else '')
            + f'the best {len(shown)}:')
    return record, _text([' '.join([*notes, head])], shown, _READ_MORE)


def _phrase_stems(text) -> set:
    return {_stem(word) for word in text.lower().translate(_BLANKED).split() if word not in _STOP_WORDS}


def _subject(index, words):
    """(name, entries of its topics, what to say) of the row of SUBJECTS the words speak of, the one with the longest
    name; None without one. A name of one word counts as the whole query, or where no text has the word."""
    asked = _phrase_stems(' '.join(words))
    alone = asked - _phrase_stems(' '.join(_DEVICE_WORDS))
    found = [(len(stems), name, topics, said) for names, topics, said in SUBJECTS for name in names
             if (stems := _phrase_stems(name)) <= asked
             and (len(stems) > 1 or stems == alone or stems.isdisjoint(index.by_stem))]
    if not found:
        return None
    _, name, topics, said = max(found, key=lambda item: item[0])
    by_topic = {entry.topic: entry for entry in index.entries}
    near = [by_topic[topic] for topic in topics if topic in by_topic]   # an installed package has no examples
    return (name, near, said) if near else None


def _purpose_entry(index, words):
    """The entry of PURPOSES the words ask for as a whole, None without one."""
    asked = _phrase_stems(' '.join(words))
    topic = next((topic for phrase, topic in PURPOSES.items() if _phrase_stems(phrase) == asked), None)
    return None if topic is None else next(
        (entry for entry in index.entries if entry.topic == topic), None)   # an index of the models only has none


def _tools_named(word):
    """[(tool, None)] of a name of the tools, in the letter case typed or written as code."""
    from .describe_tools import is_code_name, tool_index
    word = word.removesuffix('()')
    found = tool_index().by_name.get(normalized(word), [])
    last = word.rpartition('.')[2]
    if any(tool.topic == word for tool in found):
        found = [tool for tool in found if tool.topic == word]
    if not is_code_name(word) or any(tool.name == last for tool in found):
        found = [tool for tool in found if tool.name == last]
    return [(tool, None) for tool in dict.fromkeys(found)]


def _tools_with(words):
    """[(tool, matching sentence)] of the MAX_TOOLS best tools that have every word; [] where a word is in no text."""
    from .describe_tools import CONSTANT_KIND, tool_index
    index = tool_index()
    stems, _, is_guess, _ = _query_stems(index, words)
    typed = {word for word in ' '.join(words).lower().translate(_BLANKED).split() if word not in _STOP_WORDS}
    stems = [known for group in stems if (known := [stem for stem in group if stem in index.by_stem])]   # SYNONYMS
    if is_guess or not typed or len(stems) < len({_stem(word) for word in typed}):
        return []
    return [(tool, sentence) for tool, sentence in _search(index, stems)
            if tool.kind != CONSTANT_KIND and _has_all(tool, stems)][:MAX_TOOLS]


def _tools_like(words):
    """Tools whose name is a letter or two away from the one word asked for."""
    from .describe_tools import tool_index
    if len(words) != 1:
        return []
    tools, best = _closest_names(tool_index(), words[0])
    return tools[:MAX_TOOLS] if best >= 0.85 else []


def _tools_block(head, shown):
    return _text([head], shown, 'Read one: python -m open_sol describe <name>.')


_SECTIONS = {CIRCUITS_TOPIC, 'goals', 'spec', 'expressions', 'geometry', 'materials', 'mesh', 'solvers',
             'shared_features', 'physics_types', 'coupling_types', 'study_types', 'results'}
_READ_MORE = 'Read one: python -m open_sol describe <topic>; fewer hits: add words, e.g. a physics type.'


def _named_words(index, words, registry):
    """(whether to show what each word names instead of searching for them, else what to say about it). Shown where
    every word is a topic or a name and one of them can only be a name (it has a _ or a dot); a chapter (materials,
    results) and words like heat are also ordinary words, so they do not decide it."""
    topics = set(reference_text.describe_topics(registry))
    words = list(dict.fromkeys(words))
    if len(words) < 2 or not all(word in topics or _is_name(word) and _named(index, word) for word in words):
        return False, ''
    chapters = {*reference_text._LEADING_TOPICS, 'results', reference_text._SELFTESTS_TOPIC}
    if any(map(_is_name, words)) and chapters.isdisjoint(words):
        return True, ''
    return False, f"Each word is a topic of its own too: {'; '.join(f'describe {word}' for word in words)}."


def _unknown_names(index, words, registry) -> list:
    """The words that name nothing in a query that lists topics and names, one of them at least written as a name (with
    a _ or a dot): each unknown one is written so too or, beside two or more known ones, stands in no text. []: nothing
    is unknown, or the words are ones to search for."""
    topics = set(reference_text.describe_topics(registry))
    words = list(dict.fromkeys(words))
    known = [word for word in words if word in topics or _is_name(word) and _named(index, word)]
    unknown = [word for word in words if word not in known]
    if not any(map(_is_name, known)):   # 'heat fluid_flow': ordinary words to search for
        return []
    if unknown and all(not _tools_named(word) and (
            _is_name(word) or len(known) > 1 and _stem(word.lower()) not in index.by_stem) for word in unknown):
        return unknown
    return []


def _is_name(word):
    return re.search(r'[._]', word) is not None


def _show_each(index, query, words, registry, brief, unknown=()):
    """(record, text) of several names: what describe gives for each, then the unknown ones with the closest names;
    brief None: all of them short where the whole texts together are longer than SHORT_VIEW_CHARS."""
    words, topics = list(dict.fromkeys(words)), set(reference_text.describe_topics(registry))

    def answers(short):
        for word in words:
            named = [entry for entry in index.by_name.get(normalized(word), ()) if entry.topic == word][:1]
            yield _name_answer(index, word, named if word in topics else _named(index, word), registry, short)

    found = list(answers(bool(brief)))
    if brief is None and sum(len(text) for _, text in found) > reference_text.SHORT_VIEW_CHARS:
        found = list(answers(True))
    counted = f"{len(words)} topic{'s, one after the other' if len(words) > 1 else ''}"
    note = f'{counted}. To search the texts for these words: python -m open_sol describe --search {query}'
    for word in reversed(unknown):
        close = ', '.join(f'`{entry.topic}`' for entry in _closest_names(index, word)[0][:3])
        note = f"Unknown: `{word}`{f' (close to it: {close})' if close else ''}. {note}"
    record = _record(query, 'topics', note, len(words), [hit for answer, _ in found for hit in answer['hits']])
    record['entry'] = {word: answer['entry'] for word, (answer, _) in zip(words, found)}
    legend = f'{reference_text._LEGEND_LINE}\n\n'
    texts = [text if position == 0 else text.replace(legend, '') for position, (_, text) in enumerate(found)]
    return record, '\n'.join([f'{note}\n', *texts])


def _selftest_cases(query, start, registry, brief):
    """(record, text) of the self-test cases whose names start with start."""
    cases = [case for case in reference_text._topic_view(reference_text._checked_reference(
        registry, {'results', reference_text._SELFTESTS_TOPIC}), reference_text._SELFTESTS_TOPIC)['selftests']
        if case['name'].startswith(start)]
    if not cases:
        raise reference_text.UnknownTopicError(f'unknown describe topic {query!r}: no self-test case starts with '
                                               f'{start!r}; the names: python -m open_sol selftest --list')
    record = _record(query, 'entry', '', len(cases), [
        {'topic': f"selftests.{case['name']}", 'also': [], 'kind': 'self-test case', 'label': case['label'], 'text': ''}
        for case in cases])
    record['entry'] = cases
    return record, _text_of_lines(query, reference_text._selftests_blocks(cases)[1], [], brief,
                                  reference_text._SELFTESTS_TOPIC)


def _text_of_lines(topic, lines, heading, brief, owner=None):
    """Text of heading and bullets, or with brief (None: where it is a long one) of the bullets clipped to a line."""
    text = reference_text._markdown([heading, lines])
    if brief or (brief is None and len(text) > reference_text.SHORT_VIEW_CHARS):
        from .describe_brief import clipped_text   # it renders with this module
        return clipped_text(topic, heading, lines, len(text), owner)
    return text


def _look_up_models(index, query, asked, registry, brief):
    """look_up of a query that asks for models: the example files with the words asked; brief: all that have every word,
    a line each. No model with any of the words: the search of everything. Without words: START_EXAMPLES and the number
    of models per folder."""
    models = [entry for entry in index.entries if entry.kind in _MODEL_KINDS]
    notes = [] if models else [_NO_EXAMPLES]
    if _STOP_WORDS.issuperset(' '.join(asked).lower().translate(_BLANKED).split()):
        return _models_overview(query, models, notes)
    words = ' '.join(asked)
    subject = _subject(index, asked)
    near = [] if subject is None else [entry for entry in subject[1] if entry.kind in _MODEL_KINDS]
    stems, word_notes, is_guess, all_words = _query_stems(index, asked)
    hits = _search(index, stems, _MODEL_KINDS)
    whole = [entry for entry, _ in hits if _has_all(entry, stems)]
    if near:
        name, entries, said = subject
        more = [] if is_guess else [entry for entry in whole if entry not in near]
        shown = [_hit([entry], None, stems) for entry in [*near, *more][:None if brief else MAX_HITS]]
        parts = ', '.join(f'`{entry.topic}`' for entry in entries if entry.kind not in _MODEL_KINDS)
        note = ' '.join([f'Examples nearest to `{name}`.', *([said] if said else []),
                         *([f'To build it: {parts}.'] if parts else [])])
        return _record(query, 'search', note, len(near) + len(more), shown), _text(
            [note], [{**hit, 'text': ''} for hit in shown] if brief else shown, _USE_EXAMPLE)
    if stems and not hits and not is_guess:   # the words are known: what else has them
        record, text = _look_up_model(words, registry, brief, index, search=True)
        note = ' '.join([*notes, f'No example has {all_words}; what else does:'])
        return {**record, 'query': query, 'note': f"{note} {record['note']}".rstrip()}, f'{note}\n\n{text}'
    notes += word_notes
    if whole:
        notes.append(f"{_counted(whole)} {'has' if len(whole) == 1 else 'have'} {all_words}.")
    elif stems and not is_guess:
        notes.append(f'No example has {all_words}.')
        others = len(_groups([entry for entry in index.entries if _has_all(entry, stems)]))
        if others:
            notes.append("The same without 'examples' searches everything: python -m open_sol describe "
                         f"{words} ({others} {'hit' if others == 1 else 'hits'} with {all_words}).")
    if is_guess or not hits:
        return _refuse(index, query, words, stems, hits, notes, registry, _MODEL_KINDS)
    found = whole or [entry for entry, _ in hits]
    shown = found if brief and whole else found[:MAX_HITS]
    sentences = dict(hits)
    listed = [_hit([entry], sentences.get(entry), stems) for entry in shown]
    record = _record(query, 'search', ' '.join(notes), len(found), listed)
    if brief:
        listed = [{**hit, 'text': ''} for hit in listed]
    which = ('The nearest' if not whole else 'All' if len(shown) == len(whole)
             else f'The best {len(shown)} of {len(whole)}')
    rest = (f'All {len(whole)}, one line each: python -m open_sol describe examples {words} --brief; fewer: add '
            'words. ' if whole and len(shown) < len(whole) else '')
    return record, _text([' '.join([f'Search for `{words}` in the example files.', *notes, f'{which}:'])], listed,
                         rest + _USE_EXAMPLE)


def _models_overview(query, models, notes):
    """(record, text) of a query for models without a word to search: START_EXAMPLES, then how many there are per
    folder, each folder's topic a query that lists them."""
    folders, by_topic = {}, {entry.topic: entry for entry in models}
    for entry in models:
        folder = entry.topic.split('/')[1]
        folders[folder] = folders.get(folder, 0) + 1
    start = [_hit([by_topic[topic]]) for name in START_EXAMPLES if (topic := f'examples/{name}.json') in by_topic]
    listed = [{'topic': f'examples {folder}', 'also': [], 'kind': 'example folder',
               'label': f"{count} {'file' if count == 1 else 'files'}", 'text': ''}
              for folder, count in folders.items()]
    notes = [f'{_counted(models)} to start from.', *notes]
    text = _text([' '.join(notes)], [], '') if not models else '\n'.join([
        _text([' '.join([*notes, 'Start here (typical first models, solved in seconds):'])], start, _USE_EXAMPLE),
        _text(['All by folder:'], listed, 'Search them with words, a folder name is one too: python -m open_sol '
                                          'describe examples superfluid vortex.')])
    return _record(query, 'search', ' '.join(notes), len(models), start + listed), text


_NO_EXAMPLES = 'No example files here: a checkout of the repository has them in examples/.'
_USE_EXAMPLE = ('Use an example: it is a model file, copy it and change the copy. Read one: python -m open_sol '
                'describe <topic>.')


def _counted(models):
    """'17 examples' of model entries."""
    return f"{len(models)} example{'' if len(models) == 1 else 's'}"


def _has_all(entry, stems):
    return all(any(stem in entry.words for stem in group) for group in stems)


def _named(index, name):
    """Entries of a name, the shortest topic first; the same letter case only where names differ by it (T, t)."""
    found = index.by_name.get(normalized(name), [])
    last = name.rpartition('.')[2]
    same_case = [entry for entry in found if entry.name == last]
    return sorted(dict.fromkeys(same_case or found), key=lambda entry: len(entry.topic))


_MAX_READ_TOGETHER = 3   # entries of one name shown whole


def _name_answer(index, query, named, registry, brief):
    """(record, text) of a query that names something: the entry itself when it is one thing, else the owners."""
    topics = list(dict.fromkeys(entry.topic for entry in named))
    if 1 < len(topics) <= _MAX_READ_TOGETHER and any(normalized(topic) == normalized(query) for topic in topics):
        # the query is the topic of one of them, so "read one" would lead back here
        parts = [_name_answer(index, topic, [entry for entry in named if entry.topic == topic], registry, brief)
                 for topic in topics]
        record = _record(query, 'entry', '', len(named), [hit for part, _ in parts for hit in part['hits']])
        record['entry'] = [part['entry'] for part, _ in parts]
        return record, '\n'.join(text.rstrip('\n') + '\n' for _, text in parts)
    if len(topics) > 1:
        labelled = [entry for entry in index.by_label.get(normalized(query), ()) if entry not in named]
        groups = _groups(named + labelled)
        shown = [_hit(group) for group in groups[:MAX_HITS]]
        record = _record(query, 'names', '', len(groups), shown)
        more = f", the label of {len({entry.topic for entry in labelled})} others" if labelled else ''
        more += '' if len(groups) <= MAX_HITS else f' ({MAX_HITS} of {len(groups)} meanings listed)'
        return record, _text([f'`{query}` is the name of {len(topics)} entries{more}:'], shown, _READ_MORE,
                             _MAX_ALSO_NAMED)
    first = named[0]
    record = _record(query, 'entry', '', len(named), [_hit([entry]) for entry in named])
    head = '; '.join(f'`{entry.topic}`, {_kind_of(entry)}' for entry in named)
    if first.data is None:   # a topic of its own
        record['entry'] = reference_text.describe(first.topic, as_dict=True, registry=registry)
        return record, f'{query} = {head}:\n\n' + reference_text.describe(first.topic, registry=registry, brief=brief)
    record['entry'] = first.data if len(named) == 1 else [entry.data for entry in named]
    if first.kind == 'notes':
        return record, _text_of_lines(first.topic, first.lines[2:], first.lines[:1], brief)
    lines = [line for entry in named for line in _entry_lines(entry)]
    owner = first.topic.rpartition('.')[0]
    if first.topic.startswith(f'{CIRCUITS_TOPIC}.') and owner.rpartition('.')[2] not in component_names():
        owner = CIRCUITS_TOPIC                                # settings and measures stand in the chapter itself
    if first.kind == 'example' or not owner:
        return record, '\n'.join([f'{query} = {head}:', '', *lines]) + '\n'
    return record, '\n'.join([f'{query} = {head}:', '', *lines, '',
                              f'All of `{owner}`: python -m open_sol describe {owner}']) + '\n'


def _entry_lines(entry):
    if isinstance(entry.lines, dict):   # a param, rendered here only
        return reference_text._param_lines([entry.lines], {}, entry.kind == 'material property')
    return entry.lines


def _refuse(index, query, name, stems, hits, notes, registry, kinds=()):
    """UnknownTopicError with the names closest to name (of these kinds only), then the best hits of the words."""
    entries, best = _closest_names(index, name)
    if kinds:
        entries = [entry for entry in entries if entry.kind in kinds]
        best = best if entries else 0.0
    same_owner = dict(_same_owner(index, query, registry))
    entries = [*same_owner, *(entry for entry in entries if entry not in same_owner)]
    sentences = {}
    if best < 0.9:   # no name is just a letter or two away: what the words find too
        listed = {entry.topic for entry in entries}
        entries += [entry for entry, _ in hits if entry.topic not in listed and entry.name]
        sentences = dict(hits)
    sentences.update(same_owner)
    groups = _groups(entries)
    shown = [_hit(group, sentences.get(group[0]), stems if sentences else ()) for group in groups[:MAX_SUGGESTIONS]]
    is_name = re.search(r'[._/-]', query) and not kinds
    note = ' '.join([f'unknown describe topic {query!r}.', *(() if is_name else notes)])
    record = _record(query, 'unknown', note, len(groups), shown)
    head = f'{note} Did you mean:' if shown else f'{note} Nothing is close to it.'
    text = _text([head], shown, 'Search the texts with words (python -m open_sol describe vortex trap light); '
                                'every topic, one line each: python -m open_sol describe --brief.')
    raise reference_text.UnknownTopicError(text.rstrip('\n'), record)


def _same_owner(index, query, registry) -> list:
    """'<physics type>.<feature>' with a feature that only other types have: the features of this type of the same
    category with the same words, as the best (entry, sentence) of a search."""
    owner, _, last = normalized(query).rpartition('.')
    known = {physics.name: physics for physics in registry.physics_types()}
    wanted = {feature.category for physics in known.values() for feature in physics.features if feature.name == last}
    if owner not in known or not wanted:
        return []
    words = dict.fromkeys(_stem(word) for word in _words(last))
    own = {f'{owner}.{feature.name}' for feature in known[owner].features if feature.category in wanted}
    return [(entry, sentence) for entry, sentence in _search(index, [[word] for word in words if word in index.by_stem])
            if entry.topic in own and words.keys() <= entry.words.keys()][:_MAX_SAME_OWNER]


def _closest_names(index, query):
    """(entries whose name resembles the query, best first; the best similarity): by letters, or the same words in
    another order or number."""
    wanted = normalized(query)
    wanted_words = _sorted_words(wanted)
    scores = {}
    spelled, sorted_words = SequenceMatcher(b=wanted, autojunk=False), SequenceMatcher(b=wanted_words, autojunk=False)
    depth = wanted.count('.')
    for name in index.by_name:
        if name.count('.') != depth:
            continue
        score = max(_similarity(spelled, name), 0.98 * _similarity(sorted_words, _sorted_words(name)))
        if score >= _NAME_CUTOFF:
            scores[name] = score
    owner, _, last = wanted.rpartition('.')
    if owner and last in index.by_name:   # the name is right, its owner is not
        scores[last] = 0.85
    found = dict.fromkeys(index.by_label.get(last, ()) if not owner else (), 0.95)   # the label, not the name
    owners = tuple(f'{entry.topic}.' for entry in index.by_name.get(owner, ()))
    if owners:   # the owner is right: its parts by name or label
        part = SequenceMatcher(b=last, autojunk=False)
        for entry in index.entries:
            if entry.topic.startswith(owners) and entry.name:
                score = 0.95 * max(_similarity(part, normalized(entry.name)), _similarity(part, _label_name(entry)))
                if score:
                    found[entry] = score
    for name, score in scores.items():
        for entry in index.by_name[name]:
            weight = score + 0.02 * _KIND_WEIGHTS.get(entry.kind, _DEFAULT_KIND_WEIGHT)
            if owner and name == last:
                weight += 0.1 * SequenceMatcher(None, normalized(entry.topic).rpartition('.')[0], owner).ratio()
                if owners and entry.kind == 'feature':   # both are right, one by one: another type has this feature
                    weight += 0.05
            found[entry] = max(weight, found.get(entry, 0.0))
    best = max(found.values(), default=0.0)
    near = [entry for entry in found if found[entry] > best - (0.1 if best > 0.9 else 0.15)]
    return sorted(near, key=lambda entry: (-round(found[entry], 3), len(entry.topic))), best


def _sorted_words(name):
    return '_'.join(sorted(_stem(word) for word in _words(name)))


def _similarity(matcher, name):
    matcher.set_seq1(name)
    if matcher.real_quick_ratio() < _NAME_CUTOFF or matcher.quick_ratio() < _NAME_CUTOFF:
        return 0.0
    return matcher.ratio()


# ---- word search ----
def _query_stems(index, words):
    """[stems that satisfy a query word (its own, the one joined with its neighbour, SYNONYMS, SENSES)] per word, notes on
    words not found, whether a word was taken for a mistyped one, and what to call the ones searched ('the word')."""
    typed = ' '.join(words).lower().translate(_BLANKED).split()
    asked = list(dict.fromkeys(word for word in typed if word not in _STOP_WORDS)) or typed
    alternatives, notes, missing, is_guess = [], [], [], False
    senses = _senses({_stem(word) for word in asked})
    for position, word in enumerate(asked):
        stems = [_stem(word)] if _stem(word) in index.by_stem else []
        for pair in (asked[position - 1:position + 1], asked[position:position + 2]):
            if len(pair) == 2 and _stem(''.join(pair)) in index.by_stem:
                stems.append(_stem(''.join(pair)))
        table = {**SYNONYMS, **senses}
        others = table.get(word, table.get(word.removesuffix('s'), ()))
        if others:
            notes.append(f"For {word!r} the texts say {' / '.join(others)}.")
            stems += [_stem(other) for other in others]
        if not stems:
            meant = _closest_word(index, word)
            if meant is None:
                missing.append(word)
                continue
            notes.append(f'No text has the word {word!r}; {meant!r} is close to it.')
            stems, is_guess = [index.vocabulary[meant]], True
        if stems not in alternatives:
            alternatives.append(stems)
    if missing:
        notes.append(f"No text has: {', '.join(missing)}.")
    return alternatives, notes, is_guess, ('all the' if len(alternatives) > 1 else 'the') + (
        ' other' if missing else '') + (' words' if len(alternatives) > 1 else ' word')


def _senses(stems) -> dict:
    """{word: (what the texts say)} of SENSES in a query with these stems."""
    return {word: others for beside, senses in SENSES.items() if beside in stems for word, others in senses.items()}


def _closest_word(index, word):
    """The known word nearest to a mistyped one: of names first where two are equally near; None without one."""
    if len(word) < 4:
        return None
    matcher = SequenceMatcher(b=word, autojunk=False)
    scored = []
    for known, stem in index.vocabulary.items():
        if len(known) < 4 or known.isdigit():
            continue
        matcher.set_seq1(known)
        if matcher.real_quick_ratio() >= _WORD_CUTOFF and matcher.quick_ratio() >= _WORD_CUTOFF:
            ratio = matcher.ratio()
            if ratio >= _WORD_CUTOFF:
                scored.append((ratio + 0.05 * (known[0] == word[0]) + 0.005 * math.log(len(index.by_stem[stem])),
                               known))
    return max(scored)[1] if scored else None


def _search(index, stems, kinds=()):
    """[(entry, matching sentence)] of the entries (of these kinds only) holding any of the query stems, best first.
    Where none has every word, the rare words count more, so that a common one in a name does not push out a rare one in
    a text: among models what an entry's words are worth by their rarity (among these kinds) decides alone."""
    holders = {stem: [entry for entry in index.by_stem[stem] if not kinds or entry.kind in kinds]
               for group in stems for stem in group}
    stems = [known for group in stems if (known := [stem for stem in group if holders[stem]])]
    if not stems:
        return []
    count = sum(entry.kind in kinds for entry in index.entries) if kinds else len(index.entries)
    senses = {_stem(word): {_stem(other) for other in others}
              for word, others in _senses({group[0] for group in stems}).items()}
    shares = [{stem: _SENSE_SHARE if stem in senses.get(group[0], ()) else 1.0 for stem in group} for group in stems]
    rarity = {stem: math.log(1.0 + count / len(holders[stem])) for group in stems for stem in group}
    weights = [min(rarity[stem] for stem, share in group.items() if share == 1.0) for group in shares]
    total = sum(weights)
    scores, candidates = [], dict.fromkeys(entry for group in stems for stem in group for entry in holders[stem])
    asked_stems = {group[0] for group in stems}
    off_subject = {entry for entry in candidates
                   if entry.subjects and asked_stems.isdisjoint(map(_stem, entry.subjects))}
    any_whole = any(_has_all(entry, stems) for entry in candidates if entry not in off_subject)
    by_rarity = bool(kinds) and not any_whole
    for entry in candidates:
        found = score = 0.0
        for group, weight in zip(shares, weights):
            place = max(share * entry.words.get(stem, 0.0) for stem, share in group.items())
            if place:
                found += weight
                score += weight * place
        names = set(index._stems(entry.name, _name_words))
        if names:   # a name made of just the words asked for beats a longer one
            asked = sum(any(name in group for group in stems) for name in names)
            score *= 0.8 + 0.4 * asked / len(names)
        # a missing word costs most, less where the whole name was asked for ('refractive index of silicon': silicon)
        exponent = 1.0 if names and asked == len(names) and entry.kind in _NAMED_KINDS else 2.0
        exponent += 0.0 if any_whole else 1.0
        score *= (found / total) ** exponent * _KIND_WEIGHTS.get(entry.kind, _DEFAULT_KIND_WEIGHT)
        if entry in off_subject:
            score *= _OFF_SUBJECT
        score *= 1.0 - 0.002 * len(entry.topic)   # of equals the plainest: em_fdtd_ez before em_fdfd_nonlinear
        scores.append((round(found / total, 6) if by_rarity else 0.0, score, entry))
    if off_subject:
        top = max((score for _, score, entry in scores if entry not in off_subject), default=math.inf)
        scores = [(held, min(score, _OFF_SUBJECT_TOP * top) if entry in off_subject else score, entry)
                  for held, score, entry in scores]
    scores.sort(key=lambda item: (-item[0], -item[1]))
    ranked = []
    for position, (held, score, entry) in enumerate(scores):
        if position < 80:   # words together in one sentence, for those that can still reach the list
            sentence, share = _best_sentence(index, entry, stems, weights, total)
            ranked.append((held, score * (1.0 + 0.5 * share), entry, sentence))
        else:
            ranked.append((held, score * 0.5, entry, None))
    ranked.sort(key=lambda item: (-item[0], -item[1]))
    return [(entry, sentence) for _, _, entry, sentence in ranked]


def _best_sentence(index, entry, stems, weights, total):
    """(sentence to show of the entry's text, largest share of the words asked for one sentence holds): the first
    sentence unless a later one has words that neither it nor the name and label have."""
    def share(present):
        return sum(weight for group, weight in zip(stems, weights) if any(stem in present for stem in group)) / total

    shown = first_sentence(entry.text)
    heading = {*index._stems(entry.name, _name_words), *index._stems(entry.label)}
    first = {_stem(word) for word in _words(shown)}
    shown_share, best_share = share(heading | first), share(first)
    for sentence in _SENTENCE_END.split(entry.text):
        present = {_stem(word) for word in _words(sentence)}
        best_share = max(best_share, share(present))
        if share(heading | present) > shown_share + 1e-9:
            shown, shown_share = sentence, share(heading | present)
    return shown, best_share


# ---- self-test ----
_CHECKED_SENTENCE = 'Every cell incl. the walls (Appl. Phys. Lett. 87) by open_sol.Results.load(DIR) from summary.json.'
_CHECKED_LOOKUPS = (   # query, answer, topic among the first three hits
    ('heat.convection.h', 'entry', 'heat.convection.h'),
    ('retardation-length', 'names', 'superfluid_film.retardation_length'),
    ('superfluid_film_3d.film_profile', 'unknown', 'superfluid_film_axisymmetric.film_profile'),
    ('superfluid_film_axisymmetric.vortex_cluster', 'unknown', 'superfluid_film_axisymmetric.vortex'),
    ('superfluid_film_3d.vortex_count', 'unknown', 'superfluid_film.vortex_count'),
    ('flux_montor', 'unknown', 'em_fdfd_ez.flux_monitor'), ('monitor_flux', 'unknown', 'em_fdfd_ez.flux_monitor'),
    ('vortex trap light', 'search', 'superfluid_film.trap_table'), ('blackbody', 'search', 'heat.radiation.emissivity'),
    ('studies eigenfrequency', 'search', 'eigenfrequency'),
    ('examples duffing', 'search', 'solid_mechanics.duffing_response'),   # in no example here: what else has it
    ('vortex_motion trap_table', 'topics', 'superfluid_film.trap_table'),
    ('heat superfluid_film.film', 'topics', 'heat'), ('heat fluid_flow', 'search', 'heat_fluid'),
    ('mesh triangles', 'entry', 'mesh.triangles'),
    ('Results.field', 'entry', 'results.python_api.field'),
    ('goals.time_held', 'entry', 'goals.helium_vortices.time_held'),
    ('solid_mechanics_3d.solvers', 'entry', 'solid_mechanics_3d.solvers'),
    ('tolerance analysis', 'search', 'spec.ParameterStudySpec'), ('yield', 'search', 'spec.ParameterStudySpec'),
    ('fabrication errors', 'search', 'spec.ParameterStudySpec'), ('statistics', 'search', 'spec.ParameterStudySpec'),
    ('uncertainty', 'search', 'spec.ParameterStudySpec'), ('corners', 'names', 'spec.ParameterStudySpec.corners'),
    ('named cases', 'search', 'spec.ParameterStudySpec'),
    ('compare designs', 'search', 'spec.ParameterStudySpec.corners'),
    ('several parameters at once', 'search', 'spec.ParameterStudySpec'),
    ('pass or fail limit', 'search', 'spec.ParameterStudySpec.limits'),
    ('steps of different length', 'search', 'time_dependent.stages'),
    ('report page', 'search', 'results.command_line.run'),
    ('use all cores', 'search', 'results.command_line.run'),
    ('start from a stationary result', 'search', 'heat.initial_state'),
    ('start transient from steady state', 'search', 'heat.initial_state'),
    ('time until a value is reached', 'search', 'spec.DerivedValueSpec.level'),
    ('how long until', 'search', 'spec.DerivedValueSpec.level'),
    ('stop when temperature reached', 'search', 'spec.DerivedValueSpec.level'),
    ('temperature dependent heat transfer coefficient', 'search', 'heat.convection'),
    ('tune a parameter to reach a target', 'search', 'spec.EstimationSpec'),
    ('design search', 'search', 'results.python_api.optimize_parameters'),
    ('transmission loss', 'search', 'pressure_acoustics.sound_port'),
    ('results.python_api.parameter_study', 'entry', 'results.python_api.parameter_study'),
    ('parameters in a waveform', 'search', 'expressions.parameters_in_waveforms'),
    ('materials.lorentz', 'entry', 'materials.lorentz'), ('nk_fit', 'entry', 'materials.nk_fit'),
    ('heat.convection no_such_name', 'topics', 'heat.convection'),
    ('second harmonic ring', 'search', 'goals.nonlinear_optics.shg_ring'),
    ('heating of a ring', 'search', 'goals.nonlinear_optics.ring_heating'),
    ('ring_modulator', 'entry', 'circuits.ring_modulator'), ('ring modulator', 'search', 'circuits.ring_modulator'),
    ('bit error rate', 'search', 'circuits'), ('eye diagram', 'search', 'circuits'),
    ('receiver', 'search', 'circuits.receiver'), ('thermal_start', 'entry', 'circuits.common.thermal_start'),
    ('wavelength multiplexing', 'search', 'circuits'),
    ('dwell time', 'search', 'charged_particle_tracing.dwell_time'),
    ('vortex dwell time', 'search', 'goals.helium_vortices.time_held'),
    ('vortex lifetime', 'search', 'goals.helium_vortices.time_held'),
    ('carrier lifetime', 'search', 'drift_diffusion.lifetime'),
    ('residence time', 'search', 'particles_electrostatics_space_charge'),
    ('vortex readout', 'search', 'goals.helium_vortices.light_spot'),
    ('detection limit', 'search', 'noise_equivalent_input.measurement'),
    ('sound insulation', 'search', 'pressure_acoustics.sound_port'),
    ('oblique incidence sound', 'search', 'pressure_acoustics.sound_port'))
_CHECKED_TOOLS = (    # query, answer, tool among the first two of them
    ('KerrResonator', 'tool', 'open_sol.circuit.KerrResonator'),
    ('KerrResonator.steady_state', 'tool', 'open_sol.circuit.KerrResonator.steady_state'),
    ('kerr resonator', 'search', 'open_sol.circuit.KerrResonator'),
    ('KerResonator', 'unknown', 'open_sol.circuit.KerrResonator'),
    ('open_sol.circuit', 'tool', 'open_sol.circuit'))
_CHECKED_MODELS = ('fluid/analytic_superfluid_disk_thickness', 'fluid/superfluid_vortex_count')   # of 'superfluid'


def lookup_problems(registry) -> list:
    """What selftest api_reference_current finds wrong here: a look-up of _CHECKED_LOOKUPS that misses its topic, a
    SYNONYMS word the reference has by now, an equivalent it lacks, a word of SENSES it lacks (example models left out
    of all three), a topic of SUBJECTS that is none, a sentence cut at a dot inside it, a Python tool not found."""
    from .describe_brief import WISHES          # they build on this module
    from .describe_tools import tool_problems
    entries = _entries(reference_text._checked_reference(registry, _SECTIONS))
    index = _Index([entry for entry in entries if entry.kind != 'example'])
    problems = [f'SYNONYMS: the texts have {word!r} now, delete it' for word in SYNONYMS
                if _stem(word) in index.by_stem]
    problems += [f'SYNONYMS: no text has {other!r} (for {word!r})' for word, others in SYNONYMS.items()
                 for other in others if _stem(other) not in index.by_stem]
    problems += [f'SENSES: no text has {word!r}' for beside, senses in SENSES.items()
                 for word in dict.fromkeys((beside, *senses, *chain.from_iterable(senses.values())))
                 if _stem(word) not in index.by_stem]
    if (shown := first_sentence(f'{_CHECKED_SENTENCE} More text.')) != _CHECKED_SENTENCE:
        problems.append(f'first sentence cut: {shown!r}')
    topics = {entry.topic for entry in entries}
    has_examples = any(entry.kind in _MODEL_KINDS for entry in entries)
    problems += [f'everyday_subjects: {names[0]!r} names {topic}, which is no topic' for names, nearest, _ in SUBJECTS
                 for topic in nearest if topic not in topics and (has_examples or not topic.startswith('examples/'))]
    problems += [f'the list of describe names {topic}, which is no topic' for _, _, topic in WISHES
                 if topic not in topics]
    for query, answer, topic in _CHECKED_LOOKUPS:
        try:
            record, _ = look_up(query, registry, index=index)
        except reference_text.UnknownTopicError as exc:
            record = exc.record
        found = [name for hit in record['hits'][:3] for name in (hit['topic'], *hit['also'])]
        if record['answer'] != answer or topic not in found:
            problems.append(f"describe {query}: answer {record['answer']} with {', '.join(found[:3]) or 'nothing'}, "
                            f'expected {answer} with {topic}')
    problems += tool_problems()
    for query, answer, topic in _CHECKED_TOOLS:
        try:
            record, _ = look_up(query, registry, index=index)
        except reference_text.UnknownTopicError as exc:
            record = exc.record
        found = [hit['topic'] for hit in (record['hits'] if answer == 'tool' else record['tools'])[:2]]
        if record['answer'] != answer or topic not in found:
            problems.append(f"describe {query}: answer {record['answer']} with the tools {', '.join(found) or 'none'}, "
                            f'expected {answer} with {topic}')
    return [*problems, *_model_lookup_problems(registry, [entry for entry in entries if entry.kind in _MODEL_KINDS]),
            *(_subject_problems(registry, entries) if has_examples else [])]


def _subject_problems(registry, entries) -> list:
    """The names of SUBJECTS that do not lead to the first topic of their row; the first name of each by whole look-ups,
    alone and in a search for examples."""
    index, problems = _Index(entries), []
    for names, topics, _ in SUBJECTS:
        for query, kinds in ((names[0], ''), (f'examples {names[0]}', 'examples/')):
            best = look_up(query, registry, index=index)[0]['hits'][0]['topic']
            expected = next((topic for topic in topics if topic.startswith(kinds)), best)
            if best != expected:
                problems.append(f'describe {query}: first {best}, expected {expected}')
        for name in names[1:]:
            _, near, _ = _subject(index, name.split()) or ('', (), '')
            if not near or near[0].topic != topics[0]:
                problems.append(f'everyday_subjects: {name!r} does not lead to {topics[0]}')
    return problems


def _model_lookup_problems(registry, models) -> list:
    """In a repository checkout (no example: nothing to look up): each word for models finds the superfluid examples;
    brief lists all it counts; without words the list is START_EXAMPLES, then the folders; of two words no example has
    together the rarer counts; the path of an example is its name."""
    if not models:
        return []
    index, problems = _Index(models), []
    for query in ('examples superfluid', 'Superfluid example'):
        record, _ = look_up(query, registry, index=index)
        _, brief_text = look_up(query, registry, brief=True, index=index)
        missed = [name for name in _CHECKED_MODELS if f'- `examples/{name}.json`' not in brief_text]
        if missed or brief_text.count('\n- `') != record['n_hits']:
            problems.append(f"describe {query} --brief: not the {record['n_hits']} models it counts, or without "
                            f"{', '.join(missed) or 'some'}")
    record, _ = look_up('examples', registry, index=index)
    topics = [hit['topic'] for hit in record['hits']]
    if (record['n_hits'] != len(models) or topics[:len(START_EXAMPLES)]
            != [f'examples/{name}.json' for name in START_EXAMPLES] or 'examples fluid' not in topics):
        problems.append(f"describe examples: {record['n_hits']} models of {len(models)}, or without the first models "
                        'or the folders')
    best = look_up('examples phononic waveguide', registry, index=index)[0]['hits'][0]
    if 'honon' not in best['label'] + best['topic'] + best['text']:
        problems.append(f"describe examples phononic waveguide: first {best['topic']}, not one with the rarer word")
    if look_up(models[0].topic, registry, index=index)[0]['answer'] != 'entry':
        problems.append(f'describe {models[0].topic} does not show the example')
    return problems


# ---- records and text ----
def _groups(entries):
    """Entries of the same kind, name and label (one feature of several physics types), or notes under one heading, as
    one hit; first come first."""
    groups = {}
    for entry in entries:
        own = entry.topic if entry.kind == 'notes' else entry.name
        groups.setdefault((entry.kind, own, entry.label), []).append(entry)
    return list(groups.values())


def _hit(group, sentence=None, stems=()):
    """One hit of a _groups group: its first entry with the sentence found (default the first of its text)."""
    entry = group[0]
    return {'topic': entry.topic,
            'also': list(dict.fromkeys(other.topic for other in group if other.topic != entry.topic)),
            'kind': entry.kind, 'label': entry.label, 'text': _clipped(sentence or first_sentence(entry.text), stems)}


def _clipped(text, stems):
    """text on one line, of a long one the _MATCH_CHARS that hold the most of the query stems."""
    text = ' '.join(text.split()).rstrip(';')
    if len(text) <= _MATCH_CHARS:
        return text
    places = [(word.start(), position) for word in re.finditer(r'[A-Za-z0-9]+', text)
              for position, group in enumerate(stems) if _stem(word.group().lower()) in group]

    def held(start):
        return len({position for place, position in places if start <= place < start + _MATCH_CHARS - 10})

    start = max([0, *(max(place - 40, 0) for place, _ in places)], key=held)
    if start:
        start = text.index(' ', start) + 1
    clip = text[start:start + _MATCH_CHARS]
    if start + _MATCH_CHARS < len(text):
        clip = clip.rsplit(' ', 1)[0] + ' ...'
    return ('... ' if start else '') + clip


def _record(query, answer, note, n_hits, hits):
    return {'query': query, 'answer': answer, 'note': note, 'n_hits': n_hits, 'hits': hits, 'entry': None, 'tools': []}


def _kind_of(entry):
    return f'{entry.kind}{f" - {entry.label}" if entry.label else ""}'


def _text(head, hits, foot, max_also=_MAX_ALSO):
    """Markdown text of a hit list: '- `topic` (kind) - label', further topics of the same name, the matching text."""
    lines = [*head, '']
    for hit in hits:
        also = ''
        if hit['also']:
            more = len(hit['also']) - max_also
            also = f"; also {', '.join(hit['also'][:max_also])}{f' and {more} more' if more > 0 else ''}"
        label = f": {hit['label']}" if hit['label'] else ''
        lines.append(f"- `{hit['topic']}` ({hit['kind']}{label}){also}")
        if hit['text']:
            lines.append(f"  {hit['text']}")
    return '\n'.join([*lines, *([''] if hits else []), foot]) + '\n'
