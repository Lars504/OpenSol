"""The chapter 'goals' of the API reference: which physics type, study and features belong together for a goal ('how
long does a vortex stay'), one table per family of goals, every name checked against the registry."""
# A definition module registers its GoalTable (model.schema); this module checks, shows and lists it for the search.
# Names in `backticks` in the texts are checked like the steps: against the registry and the descriptions of the parts
# the goal uses, so a renamed feature, setting or column fails the self-tests describe_topics and api_reference_current.
import json
import re
from itertools import chain
from pathlib import Path

from .schema import FREQUENCY_DOMAIN_STUDY, MODE_ANALYSIS_STUDY, STATIONARY_STUDY
from .templates import template_entries, template_model

ABOUT = ('What to combine for a goal: physics type, study and features, then what to read. describe goals.<name> shows '
         'one goal, describe <physics>.<feature> a feature. Not every goal has a table: describe WORDS searches all.')
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / 'examples'   # repository checkout only (examples/README.md)
_QUOTED, _NAME = re.compile(r'`([^`]*)`'), re.compile(r'[A-Za-z_]\w*')


def goals_section(registry) -> dict:
    """{'about', 'tables': {name: {'name', 'label', 'about', 'subjects', 'goals': {name: {'name', 'label', 'steps':
    [{'physics', 'studies', 'parts'}], 'text', 'examples', 'templates'}}}}} of the registered GoalTables."""
    return {'about': ABOUT, 'tables': {table.name: {
        'name': table.name, 'label': table.label, 'about': table.about, 'subjects': list(table.subjects),
        'goals': {goal.name: {'name': goal.name, 'label': goal.label, 'text': goal.text,
                              'steps': [{'physics': list(step.physics), 'studies': list(step.studies),
                                         'parts': list(step.parts)} for step in goal.steps],
                              'examples': [f'examples/{example}.json' for example in goal.examples],
                              'templates': list(goal.templates)}
                  for goal in table.goals}} for table in registry.goal_tables()}}


# ---- text ----
def goals_blocks(section) -> list:
    """Markdown blocks of the chapter."""
    return [['## Goals'], [section['about']],
            *(block for table in section['tables'].values() for block in table_blocks(table))]


def table_blocks(table) -> list:
    """A table: its heading, what it is about, then each goal as a list item."""
    return [[f"### `{table['name']}` - {table['label']}"], [table['about']],
            [line for goal in table['goals'].values() for line in goal_lines(goal)]]


def goal_lines(goal) -> list:
    """'- `name` - label', then the steps, the text, the templates and the examples as sub-items."""
    then = ('  - ', '  - then ')
    return [f"- `{goal['name']}` - {goal['label']}",
            *(f'{then[position > 0]}{step_text(step)}' for position, step in enumerate(goal['steps'])),
            f"  - {goal['text']}",
            *([f"  - Templates: {', '.join(f'`{key}`' for key in goal['templates'])} (python -m open_sol template KEY "
               'FILE writes the model)'] if goal['templates'] else []),
            *([f"  - Examples: {', '.join(goal['examples'])}"] if goal['examples'] else [])]


def step_text(step) -> str:
    """'`superfluid_film`, study `eigenfrequency`: `vortex_splitting`'."""
    physics, studies, parts = (tuple(f'`{name}`' for name in step[key]) for key in ('physics', 'studies', 'parts'))
    return f"{' + '.join(physics)}, study {' or '.join(studies)}: {', '.join(parts)}"


# ---- checks ----
def goal_problems(registry) -> list:
    """What the tables name that the registry (or the examples folder, where there is one) does not have."""
    known = _all_names(registry)
    return [problem for table in registry.goal_tables()
            for problem in chain(_text_problems(f'goals.{table.name}', table.about, known),
                                 *(_goal_problems(f'goals.{table.name}.{goal.name}', goal, registry)
                                   for goal in table.goals))]


def _all_names(registry) -> set:
    """Every type and feature name."""
    physics_types = registry.physics_types()
    return {item.name for item in chain(physics_types, registry.study_types(), registry.coupling_types(),
                                        *(_features(physics_type).values() for physics_type in physics_types))}


def _features(physics_type) -> dict:
    return {feature.name: feature for feature in (*physics_type.features, *physics_type.automatic_results)}


def _goal_problems(owner, goal, registry) -> list:
    physics_types = {item.name: item for item in registry.physics_types()}
    studies = {item.name for item in registry.study_types()}
    couplings = {item.name: item for item in registry.coupling_types()}
    problems, words = [], set()
    for step in goal.steps:
        problems += [f'{owner}: no physics type {name!r}' for name in step.physics if name not in physics_types]
        problems += [f'{owner}: no study type {name!r}' for name in step.studies if name not in studies]
        used = [physics_types[name] for name in step.physics if name in physics_types]
        problems += [f'{owner}: {item.name} does not run in {study} studies' for item in used for study in step.studies
                     if study in studies and not _runs_in(item, study, used)]
        words.update(step.physics, step.studies, step.parts)
        for item in used:
            words.update(_param_words(item.settings), (info.name for info in (*item.state_fields, *item.output_fields)))
        for name in step.parts:
            parts = [features[name] for features in map(_features, used) if name in features]
            parts += [couplings[name]] if name in couplings else []
            if not parts:
                problems.append(f"{owner}: {' / '.join(step.physics)} have no feature {name!r}, nor is it a coupling")
            for part in parts:
                words.update(_NAME.findall(part.description), _param_words(part.params))
    problems += _text_problems(owner, goal.text, words)
    templates = {entry.key: entry for entry in template_entries(registry)}
    for key in goal.templates:
        if key not in templates:
            problems.append(f'{owner}: no template {key!r}')
            continue
        model = template_model(templates[key])
        if not _fits_a_step({item.type for item in model.physics}, model.study.type, goal):
            problems.append(f'{owner}: the template {key!r} has the physics and study of none of its steps')
    if EXAMPLES_DIR.is_dir():
        for example in goal.examples:
            path = EXAMPLES_DIR / f'{example}.json'
            if not path.is_file():
                problems.append(f'{owner}: no example {path.name}')
                continue
            model = json.loads(path.read_text(encoding='utf-8'))
            types = {item['type'] for item in model['physics']}
            if not _fits_a_step(types, model['study']['type'], goal):
                problems.append(f'{owner}: the example {path.name} has the physics and study of none of its steps')
    return problems


def _fits_a_step(types, study, goal) -> bool:
    """Whether a model with these physics types and this study is one of the goal's steps."""
    return any(types >= set(step.physics) and study in step.studies for step in goal.steps)


def _runs_in(physics_type, study, used) -> bool:
    """Whether the type runs in the study beside the others of its step: in a frequency_domain or mode_analysis study
    also one without a frequency that has a steady state (solved before the light: heat beside em_fdfd_ez, em_modes)."""
    return study in physics_type.supported_studies or (
        study in (FREQUENCY_DOMAIN_STUDY, MODE_ANALYSIS_STUDY) and STATIONARY_STUDY in physics_type.supported_studies
        and any(study in other.supported_studies for other in used))


def _param_words(params) -> set:
    """Names of params, their choices and the words of their help."""
    return {word for param in params
            for word in (param.name, *map(str, param.choices), *_NAME.findall(param.help))}


def _text_problems(owner, text, words) -> list:
    """The names in backticks that are not among words."""
    return [f'{owner}: its text names {name!r}, which nothing it uses has'
            for quoted in _QUOTED.findall(text) for name in _NAME.findall(quoted) if name not in words]
