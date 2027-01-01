"""App layout (AppSpec.layout) and input controls (AppInputSpec.widget / choices): the one parse of the layout JSON
into a tree of LayoutNodes, which the app page draws (layout_plain -> viz.app_page), its problems (model.app.app_issues
reports them as Issues at ('app',) with the item's location in the text), the default area of unplaced inputs /
outputs, and the control of each input with its checks. Light (model.spec only).

Layout JSON: a list of items, each an object with exactly one kind key:
  {"input": "<parameter>"}, {"output": "<output name>"}, {"text": "plain text"}, {"markdown": "**text**"},
  {"group": "<title>", "items": [...]}, {"section": "<title>", "items": [...], "collapsed": false},
  {"tabs": [{"title": "<tab title>", "items": [...]}, ...]}, {"row": [...]}, {"column": [...]},
  {"grid": [...], "columns": 2}; items of a grid (outputs, text, markdown only) may add "span": <columns covered>."""
import math
import numbers
from dataclasses import dataclass, field

from .spec import AppInputSpec, AppOutputSpec

LEAF_KINDS = ('input', 'output', 'text', 'markdown')
CONTAINER_KINDS = ('group', 'section', 'tabs', 'row', 'column', 'grid')
LAYOUT_KINDS = LEAF_KINDS + CONTAINER_KINDS
TAB = 'tab'                       # kind of the parsed children of a 'tabs' node (JSON: {"title", "items"})
GRID_ITEM_KINDS = ('output', 'text', 'markdown')
WIDGET_KINDS = ('slider', 'number', 'combo', 'checkbox')   # AppInputSpec.widget ('' = automatic)
DEFAULT_GRID_COLUMNS = 2
MAX_GRID_COLUMNS = 12
MAX_LAYOUT_DEPTH = 8              # nested containers (a tab counts as one level)
MAX_SLIDER_STEPS = 10000
DEFAULT_INPUTS_TITLE = 'More inputs'      # default area: the inputs the layout does not place
DEFAULT_OUTPUTS_TITLE = 'More outputs'    # and the outputs
DEFAULT_AREA = 'default area'             # LayoutNode.where of the default area's nodes
_EXTRA_KEYS = {'input': ('span',), 'output': ('span',), 'text': ('span',), 'markdown': ('span',),
               'group': ('items',), 'section': ('items', 'collapsed'), 'tabs': (), 'row': (), 'column': (),
               'grid': ('columns',)}
_TAB_KEYS = ('title', 'items')
_STEP_TOLERANCE = 1e-6            # slider: (max - min) / step this close to a whole number
_CHOICE_TOLERANCE = 1e-9          # relative: a value equal to a combo choice

LAYOUT_HELP = (
    'AppSpec.layout null = the flat app (inputs, values table and images on the HTML page). A layout is a list of '
    'items, each an object with exactly one kind key: {"input": "<parameter>"}, {"output": "<output name>"}, '
    '{"text": "<plain text>"}, {"markdown": "<Markdown>"}, {"group": "<title>", "items": [...]} (a titled box), '
    '{"section": "<title>", "items": [...], "collapsed": false} (a collapsible box), '
    '{"tabs": [{"title": "<title>", "items": [...]}, ...]}, {"row": [...]} (side by side), '
    '{"column": [...]} (stacked), {"grid": [...], "columns": 2} (an output grid).',
    f'Rules (errors at node app, the message naming the item as app.layout[i].items[j] ...): every input and output '
    f'is placed at most once; the ones not placed go to a default area at the end ({DEFAULT_INPUTS_TITLE!r}, '
    f'{DEFAULT_OUTPUTS_TITLE!r}; an info issue lists them); containers and tabs hold at least one item; a grid holds '
    f'outputs, text and markdown only, with columns 1..{MAX_GRID_COLUMNS} (default {DEFAULT_GRID_COLUMNS}) and an '
    f'optional "span" per item (1..columns; span is refused outside a grid); a section and a tab need a title; '
    f'nesting deeper than {MAX_LAYOUT_DEPTH} containers is refused.',
    'Markdown blocks are rendered as safe HTML (source escaped first; links only http(s) / mailto); text blocks are '
    'shown as typed.',
    "Input controls (AppInputSpec.widget, '' = automatic: 'combo' with choices, else 'number'): 'number' (optional "
    "min / max), 'slider' (needs min, max and step, (max - min) / step a whole number <= "
    f"{MAX_SLIDER_STEPS}), 'combo' (needs choices; the value must be one of them), 'checkbox' (the value is 0 or 1; "
    "min / max / step null or 0 / 1 / 1). A 0..1 input is never made a checkbox automatically. On the HTML page "
    "'number' and 'slider' are both sliders over the --points grid (a page holds precomputed runs only); combo and "
    'checkbox inputs run each of their values.',
)


@dataclass(eq=False)
class LayoutNode:
    """One parsed layout item (LAYOUT_KINDS or TAB)."""
    kind: str
    where: str                    # its location in the model ('app.layout[0].items[1]'; DEFAULT_AREA)
    name: str = ''                # input: the parameter; output: the output name
    title: str = ''               # group / section / tab
    text: str = ''                # text / markdown source
    span: int = 1                 # grid columns covered (items of a grid)
    columns: int = 0              # grid
    collapsed: bool = False       # section: starts closed
    children: list = field(default_factory=list)   # LayoutNodes (tabs: TAB nodes)


@dataclass(eq=False)
class AppLayout:
    """Parsed AppSpec.layout: the model's items, then the default area of what it does not place."""
    items: list                   # root LayoutNodes as the model gives them
    default_items: list           # group DEFAULT_INPUTS_TITLE / DEFAULT_OUTPUTS_TITLE of the unplaced ones
    unplaced_inputs: tuple        # parameters, AppSpec order
    unplaced_outputs: tuple       # output names, AppSpec order

    def all_items(self) -> list:
        """What a renderer draws, in order."""
        return self.items + self.default_items


def walk(items):
    """Every node of a tree, depth first in order."""
    for node in items:
        yield node
        yield from walk(node.children)


def _plain_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _whole(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


# ---- parsing ----
class _Parser:
    """One pass over the layout JSON: nodes, problems [(level, text)] and the placed inputs / outputs."""

    def __init__(self, inputs, outputs):
        self.names = {'input': inputs, 'output': outputs}
        self.placed = {}          # (kind, name) -> where
        self.problems = []

    def error(self, where, text):
        self.problems.append(('error', f'{where}: {text}'))

    def items(self, value, where, parent, depth, columns=0) -> list:
        if not isinstance(value, list):
            self.error(where, f'expected a list of layout items, got {type(value).__name__}')
            return []
        if not value:
            self.error(where, f'empty {parent}: give at least one item')
            return []
        nodes = (self.node(item, f'{where}[{index}]', parent, depth, columns) for index, item in enumerate(value))
        return [node for node in nodes if node is not None]

    def node(self, item, where, parent, depth, columns):
        if not isinstance(item, dict):
            self.error(where, f'expected an object with one of the keys {", ".join(LAYOUT_KINDS)}, got '
                              f'{type(item).__name__}')
            return None
        kinds = [key for key in item if key in LAYOUT_KINDS]
        if len(kinds) != 1:
            found = ', '.join(kinds) or ', '.join(map(str, item)) or 'nothing'
            self.error(where, f'give exactly one of the keys {", ".join(LAYOUT_KINDS)} (found {found})')
            return None
        kind = kinds[0]
        unknown = sorted(str(key) for key in item if key != kind and key not in _EXTRA_KEYS[kind])
        if unknown:
            allowed = ', '.join((kind,) + _EXTRA_KEYS[kind])
            self.error(where, f'unknown keys {unknown} for a {kind} item; allowed: {allowed}')
        if parent == 'grid' and kind not in GRID_ITEM_KINDS:
            self.error(where, f'a grid holds {", ".join(GRID_ITEM_KINDS)} items only, not a {kind} (put it beside '
                              'the grid, or the grid into a column)')
            return None
        if kind in CONTAINER_KINDS and depth >= MAX_LAYOUT_DEPTH:
            self.error(where, f'containers nest deeper than {MAX_LAYOUT_DEPTH} levels')
            return None
        node = LayoutNode(kind, where)
        if 'span' in item:
            span = item['span']
            if parent != 'grid':
                self.error(where, 'span applies only to items of a grid')
            elif not _whole(span) or not 1 <= span <= columns:
                self.error(where, f'span must be a whole number in 1..{columns} (the grid columns), got {span!r}')
            else:
                node.span = int(span)
        value = item[kind]
        if kind in ('input', 'output'):
            names = self.names[kind]
            if not isinstance(value, str) or value not in names:
                known = ', '.join(names) or 'none'
                self.error(where, f'no app {kind} {value!r}; {kind}s: {known}')
                return None
            if (kind, value) in self.placed:
                self.error(where, f'{kind} {value!r} is already placed at {self.placed[kind, value]}')
                return None
            self.placed[kind, value] = where
            node.name = value
        elif kind in ('text', 'markdown'):
            if not isinstance(value, str) or not value.strip():
                self.error(where, f'{kind}: give non-empty text, got {value!r}')
                return None
            node.text = value
        elif kind in ('group', 'section'):
            if not isinstance(value, str):
                self.error(where, f'the {kind} title must be text, got {type(value).__name__}')
            elif kind == 'section' and not value.strip():
                self.error(where, 'a section needs a title (its header opens and closes it)')
            else:
                node.title = value
            if 'items' not in item:
                self.error(where, f'a {kind} needs items (a list)')
            else:
                node.children = self.items(item['items'], f'{where}.items', kind, depth + 1)
            if kind == 'section':
                collapsed = item.get('collapsed', False)
                if not isinstance(collapsed, bool):
                    self.error(where, f'collapsed must be true or false, got {collapsed!r}')
                else:
                    node.collapsed = collapsed
        elif kind == 'tabs':
            if not isinstance(value, list) or not value:
                self.error(where, 'tabs: give a non-empty list of tabs {"title": ..., "items": [...]}')
                return None
            tabs = (self.tab(tab, f'{where}.tabs[{index}]', depth + 1) for index, tab in enumerate(value))
            node.children = [tab for tab in tabs if tab is not None]
        elif kind in ('row', 'column'):
            node.children = self.items(value, f'{where}.{kind}', kind, depth + 1)
        else:   # grid
            columns = item.get('columns', DEFAULT_GRID_COLUMNS)
            if not _whole(columns) or not 1 <= columns <= MAX_GRID_COLUMNS:
                self.error(where, f'grid columns must be a whole number in 1..{MAX_GRID_COLUMNS}, got {columns!r}')
                columns = MAX_GRID_COLUMNS   # no span errors that only follow from it
            node.columns = int(columns)
            node.children = self.items(value, f'{where}.grid', 'grid', depth + 1, node.columns)
        return node

    def tab(self, tab, where, depth):
        if not isinstance(tab, dict):
            self.error(where, f'expected a tab {{"title": ..., "items": [...]}}, got {type(tab).__name__}')
            return None
        unknown = sorted(str(key) for key in tab if key not in _TAB_KEYS)
        if unknown:
            self.error(where, f"unknown keys {unknown} for a tab; allowed: {', '.join(_TAB_KEYS)}")
        title = tab.get('title')
        if not isinstance(title, str) or not title.strip():
            self.error(where, f'a tab needs a title (non-empty text), got {title!r}')
            title = ''
        if 'items' not in tab:
            self.error(where, 'a tab needs items (a list)')
            return None
        return LayoutNode(TAB, where, title=title,
                          children=self.items(tab['items'], f'{where}.items', 'tab', depth + 1))


def _names(app):
    inputs = [item.parameter for item in app.inputs if isinstance(item, AppInputSpec)]
    outputs = [item.name for item in app.outputs if isinstance(item, AppOutputSpec)]
    return inputs, outputs


def _parse(app):
    """(AppLayout, problems [(level, text)]) of app.layout (not None)."""
    inputs, outputs = _names(app)
    parser = _Parser(inputs, outputs)
    items = parser.items(app.layout, 'app.layout', 'layout', 0)
    unplaced_inputs = tuple(name for name in inputs if ('input', name) not in parser.placed)
    unplaced_outputs = tuple(name for name in outputs if ('output', name) not in parser.placed)
    default_items = []
    if unplaced_inputs:
        default_items.append(LayoutNode('group', DEFAULT_AREA, title=DEFAULT_INPUTS_TITLE, children=[
            LayoutNode('input', DEFAULT_AREA, name=name) for name in unplaced_inputs]))
    if unplaced_outputs:
        default_items.append(LayoutNode('group', DEFAULT_AREA, title=DEFAULT_OUTPUTS_TITLE, children=[
            LayoutNode('output', DEFAULT_AREA, name=name) for name in unplaced_outputs]))
    for kind, names in (('inputs', unplaced_inputs), ('outputs', unplaced_outputs)):
        if names:
            parser.problems.append(('info', f"app.layout: {kind} not placed by the layout go to the default area: "
                                            f"{', '.join(names)}"))
    return AppLayout(items, default_items, unplaced_inputs, unplaced_outputs), parser.problems


def layout_problems(app) -> list:
    """[(level, text)] of app.layout ([] without one); text starts with the item's location."""
    if app.layout is None:
        return []
    return _parse(app)[1]


def app_layout(app):
    """The parsed AppLayout of app.layout (None without one); ValueError listing every error."""
    if app.layout is None:
        return None
    layout, problems = _parse(app)
    errors = [text for level, text in problems if level == 'error']
    if errors:
        raise ValueError('invalid app layout:\n' + '\n'.join(errors))
    return layout


# ---- page form ----
def layout_plain(layout, markdown) -> list:
    """Page form (viz.app_page) of layout.all_items(): [{'kind', 'name', 'title', 'text', 'span', 'columns',
    'collapsed', 'children'}] plus 'html' = markdown(text) for markdown nodes (markdown: callable text -> safe HTML,
    app_state.markdown_html)."""
    def plain(node):
        entry = {'kind': node.kind, 'name': node.name, 'title': node.title, 'text': node.text, 'span': node.span,
                 'columns': node.columns, 'collapsed': node.collapsed,
                 'children': [plain(child) for child in node.children]}
        if node.kind == 'markdown':
            entry['html'] = markdown(node.text)
        return entry
    return [plain(node) for node in layout.all_items()]


# ---- input controls ----
def input_widget(app_input) -> str:
    """Control kind of an input: AppInputSpec.widget, else 'combo' with choices, else 'number'."""
    if app_input.widget:
        return app_input.widget
    return 'combo' if app_input.choices else 'number'


def widget_problems(app_input, default) -> list:
    """[(level, text)] of an input's control against its bounds and default (the evaluated parameter; None when it
    does not evaluate)."""
    problems = []

    def error(text):
        problems.append(('error', text))
    widget = app_input.widget
    if not isinstance(widget, str) or (widget and widget not in WIDGET_KINDS):
        error(f"widget must be one of {', '.join(WIDGET_KINDS)} or '' (automatic), got {widget!r}")
        return problems
    kind = input_widget(app_input)
    choices, labels = app_input.choices, app_input.choice_labels
    if not isinstance(choices, list) or not isinstance(labels, list):
        error('choices and choice_labels must be lists')
        return problems
    if choices and kind != 'combo':
        error(f"choices apply to the combo widget only (widget {kind!r})")
    if labels and not choices:
        error('choice_labels need choices')
    if labels and choices and len(labels) != len(choices):
        error(f'{len(labels)} choice_labels for {len(choices)} choices')
    if labels and not all(isinstance(label, str) for label in labels):
        error('choice_labels must be text')
    bounds = {key: float(getattr(app_input, key)) for key in ('min', 'max', 'step')
              if _plain_number(getattr(app_input, key))}
    low, high = bounds.get('min', -math.inf), bounds.get('max', math.inf)
    if kind == 'combo':
        if not choices:
            error('a combo widget needs choices (a list of numbers)')
        elif not all(_plain_number(choice) for choice in choices):
            error(f'choices must be finite numbers, got {choices!r}')
        else:
            values = [float(choice) for choice in choices]
            if len(set(values)) != len(values):
                error(f'choices repeat a value: {values}')
            outside = [value for value in values if not low <= value <= high]
            if outside:
                error(f"choices {', '.join(f'{value:g}' for value in outside)} lie outside [min, max]")
            if default is not None and _choice_index(values, default) is None:
                error(f'the default {default:g} (the parameter value) is none of the choices')
    elif kind == 'checkbox':
        for key, wanted in (('min', 0.0), ('max', 1.0), ('step', 1.0)):
            value = getattr(app_input, key)
            if value is not None and not (_plain_number(value) and float(value) == wanted):
                error(f'a checkbox takes {key} null or {wanted:g}, got {value!r}')
        if default is not None and default not in (0.0, 1.0):
            error(f'a checkbox needs the default 0 or 1 (the parameter value), got {default:g}')
    elif kind == 'slider':
        missing = [key for key in ('min', 'max', 'step') if key not in bounds]
        if missing:
            error(f"a slider needs {', '.join(missing)} (numbers)")
        elif bounds['step'] > 0.0 and bounds['min'] < bounds['max']:
            steps = (bounds['max'] - bounds['min']) / bounds['step']
            if abs(steps - round(steps)) > _STEP_TOLERANCE * max(1.0, steps):
                error(f"slider: (max - min) / step = {steps:g} must be a whole number")
            elif round(steps) > MAX_SLIDER_STEPS:
                error(f'slider: {round(steps)} steps, more than {MAX_SLIDER_STEPS}')
            elif default is not None and low <= default <= high:
                position = (default - bounds['min']) / bounds['step']
                if abs(position - round(position)) > _STEP_TOLERANCE * max(1.0, steps):
                    problems.append(('warning', f'the default {default:g} is not on a slider step: the slider '
                                                'starts at the nearest step'))
    return problems


def _choice_index(values, value):
    """Index of the choice equal to value (relative _CHOICE_TOLERANCE), else None."""
    for index, choice in enumerate(values):
        if math.isclose(choice, value, rel_tol=_CHOICE_TOLERANCE, abs_tol=0.0) or choice == value:
            return index
    return None


def check_input(app_input, default):
    """ValueError listing the widget errors of an input (default: the value of its parameter)."""
    errors = [text for level, text in widget_problems(app_input, default) if level == 'error']
    if errors:
        raise ValueError(f'app input {app_input.parameter}: ' + '; '.join(errors))


def discrete_values(app_input):
    """The values a combo / checkbox input takes (list of floats), None for slider / number inputs."""
    kind = input_widget(app_input)
    if kind == 'combo':
        return [float(choice) for choice in app_input.choices]
    if kind == 'checkbox':
        return [0.0, 1.0]
    return None


def snap_choice(app_input, value):
    """value checked against a combo / checkbox input (the exact choice returned); other inputs unchanged.
    ValueError when it is none of the values."""
    values = discrete_values(app_input)
    if values is None:
        return value
    index = _choice_index(values, value)
    if index is None:
        raise ValueError(f"app input {app_input.parameter} = {value:g} is none of its values "
                         f"{', '.join(f'{item:g}' for item in values)}")
    return values[index]
