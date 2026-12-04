"""Qt-free views of the document for the browser: the model tree and its context menus (app_state.tree, the Qt
tree's data; routes /api/tree/*), issues mapped to tree nodes, the template list, example file paths and the generic
parameter setter of `set`."""
import json
from dataclasses import fields, is_dataclass
from pathlib import Path

from ..app_state.document import ESTIMATION_NODE, issue_node_path, parent_node
from ..app_state.examples import EXAMPLES_DIR
from ..app_state.tree import (issues_by_node, node_actions, run_node_action, tooltip_paragraphs, tree_mesh_estimates,
                              tree_nodes, worst_issue_level)
from ..model.templates import template_entries
from .jsonify import to_jsonable

# node kind -> ModelSpec lookup method of its named items (features live in their physics)
_LOOKUPS = {'parameter': 'parameter', 'geometry': 'geometry_object', 'selection': 'selection',
            'material': 'material', 'physics': 'physics_by_name', 'coupling': 'coupling', 'mesh': 'mesh_by_name',
            'solver': 'solver', 'derived': 'derived_value', 'curve': 'analytic_curve',
            'derived_curve': 'derived_curve'}
# node kind -> ModelDocument.mutate section of a `set` on it (renames go through `rename`, never `set`)
_SET_SECTIONS = {'parameter': 'parameters', 'geometry': 'geometry', 'selection': 'selections',
                 'material': 'materials', 'physics': 'physics', 'feature': 'physics', 'coupling': 'couplings',
                 'mesh': 'mesh', 'solver': 'solvers', 'derived': 'results', 'curve': 'results',
                 'derived_curve': 'results', 'study': 'study', 'estimation': 'study'}
_MODEL_TEXT_KEYS = ('title', 'description')   # ('model',) edits of these are section 'model', the rest 'all'
_GROUP_KINDS = {'parameters': 'parameters', 'geometry': 'group', 'selections': 'group', 'materials': 'group',
                'couplings': 'group', 'meshes': 'group', 'solvers': 'group', 'results': 'group',
                'derived_values': 'group', 'analytic_curves': 'group', 'derived_curves': 'group'}


# ---- tree (app_state.tree: the Qt tree's nodes and menus) ----
def tree(document, registry, results_available=False):
    """(nested nodes, node path set): one root ('model',); each node {path (list of strings), label, kind, disabled,
    detail (the node's own tooltip text), tooltip (plain text: detail, then one paragraph per issue shown there),
    color (mesh swatch '#rrggbb' or ''), level (worst issue level shown there or null), children}. Call under
    doc_lock (mesh labels read the document's cached estimates)."""
    nodes = tree_nodes(document.spec, registry, results_available, tree_mesh_estimates(document))
    node_paths = {node.path for node in nodes}
    node_issues = issues_by_node(document.issues(), node_paths)
    by_path = {}
    roots = []
    for node in nodes:
        issues = node_issues.get(node.path, ())
        item = {'path': list(node.path), 'label': node.label, 'kind': _node_kind(node.path),
                'disabled': not node.enabled, 'detail': node.description,
                'tooltip': '\n\n'.join(text for text in tooltip_paragraphs(node, issues) if text),
                'color': node.color, 'level': worst_issue_level(issues), 'children': []}
        by_path[node.path] = item
        (by_path[node.parent]['children'] if node.parent is not None else roots).append(item)
    return roots, node_paths


def _node_kind(path) -> str:
    """'model', 'parameters', 'group' (section and result group nodes), else the path head ('physics', 'feature',
    'derived_plot', 'computed_results', ...)."""
    return _GROUP_KINDS.get(path[0], path[0]) if len(path) == 1 else path[0]


def issues_json(issues, node_paths) -> list:
    """[{path, severity, message, missing_package}]: path = the tree node showing the issue (its nearest ancestor
    in node_paths, as app_state.tree.issues_by_node)."""
    result = []
    for issue in issues:
        path = issue_node_path(issue)
        while path not in node_paths:
            path = parent_node(path)
        result.append({'path': list(path), 'severity': issue.level, 'message': issue.message,
                       'missing_package': issue.missing_package})
    return result


def register(app):
    """GET /api/tree/actions?path=<JSON list> -> {path, actions: app_state.tree.node_actions} (the context menu of
    that node; [] = none); POST /api/tree/action {op, args} runs one entry's op (rename_node: args carries
    new_name) -> {ok: true, result} | 400 {ok: false, error} for a refused edit."""
    def actions(app, req):
        try:
            path = json.loads(req.query.get('path') or '')
        except json.JSONDecodeError:
            raise ValueError(f"path must be a JSON list of strings, got {req.query.get('path')!r}") from None
        if not isinstance(path, list) or not path or not all(isinstance(part, str) for part in path):
            raise ValueError(f'a node path is a non-empty list of strings, got {path!r}')
        with app.doc_lock:
            return to_jsonable({'path': path, 'actions': node_actions(app.document, path)}, app.arrays)

    def action(app, req):
        body = req.json
        if not isinstance(body, dict) or not isinstance(body.get('op'), str) or not isinstance(body.get('args', {}),
                                                                                                dict):
            raise ValueError('expected a JSON object {"op": ..., "args": {...}}')
        with app.doc_lock:
            result = run_node_action(app.document, body['op'], body.get('args'))
        return {'ok': True, 'result': to_jsonable(result, app.arrays)}

    app.route('GET', '/api/tree/actions', actions)
    app.route('POST', '/api/tree/action', action)


# ---- selected node ----
def node_dict(spec_dict, path):
    """The spec dict of the item at node `path` (from ModelDocument.spec_dict(): read only), None for group nodes
    (('geometry',), ('meshes',), derived plots, 'Results', ...). ('model',): the top-level entries that are no item
    lists (title, description, domain, ...); ('parameters',): {'parameters': [...]} (a table node)."""
    path = tuple(path)
    if path == ('model',):
        return {key: value for key, value in spec_dict.items() if not isinstance(value, list)}
    if path == ('parameters',):
        return {'parameters': spec_dict['parameters']}
    if path == ('study',):
        return spec_dict['study']
    if path == ESTIMATION_NODE:
        return spec_dict['study'].get('estimation')
    if len(path) == 3 and path[0] == 'feature':
        physics = _named(spec_dict['physics'], path[1])
        return None if physics is None else _named(physics['features'], path[2])
    if len(path) == 2 and path[0] in _LIST_KEYS:
        return _named(spec_dict[_LIST_KEYS[path[0]]], path[1])
    return None


def _named(items, name):
    return next((item for item in items if item.get('name') == name), None)


# ModelSpec list field (spec_dict key) of each named node kind
_LIST_KEYS = {'parameter': 'parameters', 'geometry': 'geometry', 'selection': 'selections', 'material': 'materials',
              'physics': 'physics', 'coupling': 'couplings', 'mesh': 'meshes', 'solver': 'solvers',
              'derived': 'derived_values', 'curve': 'analytic_curves', 'derived_curve': 'derived_curves'}


# ---- `set` command ----
def set_value(document, path, key, value) -> bool:
    """One undoable edit: key (dotted: 'domain.size_x', 'settings.wavelength', 'params.r', list items by index) of
    the spec object at node `path` set to the JSON value; False when nothing changed. KeyError / ValueError for
    unknown nodes / keys (user errors)."""
    if not isinstance(path, (list, tuple)) or not path:
        raise ValueError(f'a node path is a non-empty list of strings, got {path!r}')
    path = tuple(str(part) for part in path)
    parts = str(key).split('.')
    if not key or not all(parts):
        raise ValueError(f'invalid key {key!r}')
    if len(parts) == 1 and parts[0] == 'name' and path != ('model',):
        raise ValueError("names change through the 'rename' command (it renames the references too)")
    if path == ('model',):
        section = 'model' if parts[0] in _MODEL_TEXT_KEYS else 'all'
    else:
        section = _SET_SECTIONS.get(path[0]) if path else None
        if section is None:
            raise KeyError(f'node {list(path)} has no settings to set')

    def assign(spec):
        owner = _node_object(spec, path)
        for part in parts[:-1]:
            owner = _child(owner, part)
        _assign(owner, parts[-1], value)
    return document.mutate(section, assign, label=f'Set {key}')


def _node_object(spec, path):
    if path == ('model',):
        return spec
    if path == ('study',):
        return spec.study
    if path == ESTIMATION_NODE:
        if spec.study.estimation is None:
            raise KeyError('the study has no parameter estimation')
        return spec.study.estimation
    if len(path) == 3 and path[0] == 'feature':
        return spec.physics_by_name(path[1]).feature(path[2])
    if len(path) == 2 and path[0] in _LOOKUPS:
        return getattr(spec, _LOOKUPS[path[0]])(path[1])
    raise KeyError(f'node {list(path)} has no settings to set')


def _child(owner, part):
    if isinstance(owner, dict):
        if part not in owner:
            raise KeyError(f'no entry {part!r}; present: {", ".join(map(str, owner)) or "none"}')
        return owner[part]
    if isinstance(owner, list):
        return owner[_index(owner, part)]
    if is_dataclass(owner):
        if part not in {item.name for item in fields(owner)}:
            raise KeyError(f'{type(owner).__name__} has no field {part!r}')
        child = getattr(owner, part)
        if child is None:
            raise KeyError(f'{type(owner).__name__}.{part} is not set')
        return child
    raise KeyError(f'{part!r}: {type(owner).__name__} values have no entries')


def _assign(owner, part, value):
    if isinstance(owner, dict):
        owner[part] = value
    elif isinstance(owner, list):
        owner[_index(owner, part)] = value
    elif is_dataclass(owner):
        names = [item.name for item in fields(owner)]
        if part not in names:
            raise KeyError(f'{type(owner).__name__} has no field {part!r}; valid: {", ".join(names)}')
        current = getattr(owner, part)
        if is_dataclass(current):
            raise ValueError(f'{type(owner).__name__}.{part} is a group of settings: set its fields one by one')
        setattr(owner, part, value)
    else:
        raise KeyError(f'{part!r}: {type(owner).__name__} values have no entries')


def _index(items, part):
    try:
        index = int(part)
    except ValueError:
        raise KeyError(f'{part!r} is no list index') from None
    if not -len(items) <= index < len(items):
        raise KeyError(f'list index {index} out of range ({len(items)} items)')
    return index


# ---- templates; example files (the examples list: settings_api GET /api/examples) ----
def templates(registry) -> list:
    return [{'key': entry.key, 'label': entry.label, 'summary': entry.summary or entry.description,
             'builtin': entry.builtin} for entry in template_entries(registry)]


def example_path(relative) -> Path:
    """Absolute path of an examples/ model file (`relative`: an entry's `file` of GET /api/examples, POSIX below
    EXAMPLES_DIR); ValueError for a path leaving the examples folder."""
    path = (EXAMPLES_DIR / str(relative)).resolve()
    if not path.is_relative_to(EXAMPLES_DIR.resolve()) or path.suffix != '.json':
        raise ValueError(f'{relative!r} is not a model file of the examples folder')
    return path
