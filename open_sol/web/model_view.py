"""Qt-free views of the document for the browser: the model tree (gui.model_tree._tree_nodes order, plainer labels),
issues mapped to tree nodes, the template list, example file paths and the generic parameter setter of `set`."""
from dataclasses import fields, is_dataclass
from pathlib import Path

from ..app_state.document import (ANALYTIC_CURVES_NODE, COMPUTED_RESULTS_NODE, DERIVED_CURVES_NODE,
                                  DERIVED_VALUES_NODE, ESTIMATION_NODE, MESHES_NODE, derived_plot_names,
                                  issue_node_path, parent_node)
from ..model.geometry import GEOMETRY_KINDS, consumed_objects
from ..model.templates import template_entries
from ..app_state.examples import EXAMPLES_DIR

_SELECTION_KIND_TEXTS = {'domain': 'domain', 'boundary': 'boundary', 'point': 'point', 'line': 'line',
                         'interface': 'interface'}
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


# ---- tree ----
def tree(spec, registry, results_available=False) -> list:
    """Nested nodes [{path, label, kind, enabled, children}] (one root, ('model',)); paths are lists of strings."""
    flat = _flat_nodes(spec, registry, results_available)
    by_path = {}
    roots = []
    for path, parent, label, kind, enabled in flat:
        node = {'path': list(path), 'label': label, 'kind': kind, 'enabled': enabled, 'children': []}
        by_path[path] = node
        (by_path[parent]['children'] if parent is not None else roots).append(node)
    return roots


def tree_paths(spec, registry, results_available=False) -> set:
    return {path for path, *_ in _flat_nodes(spec, registry, results_available)}


def issues_json(issues, node_paths) -> list:
    """[{path, severity, message, missing_package}]: path = the tree node showing the issue (its nearest ancestor
    in node_paths, as gui.model_tree._issues_by_node)."""
    result = []
    for issue in issues:
        path = issue_node_path(issue)
        while path not in node_paths:
            path = parent_node(path)
        result.append({'path': list(path), 'severity': issue.level, 'message': issue.message,
                       'missing_package': issue.missing_package})
    return result


def _type_label(lookup, name):
    try:
        return lookup(name).label
    except KeyError:
        return f'unknown type {name!r}'


def _flat_nodes(spec, registry, results_available):
    """[(path, parent, label, kind, enabled)], parents first."""
    root = ('model',)
    nodes = [(root, None, spec.title or 'Untitled', 'model', True),
             (('parameters',), root, f'Parameters ({len(spec.parameters)})', 'parameters', True),
             (('geometry',), root, 'Geometry', 'group', True)]
    consumed = consumed_objects(spec)
    for obj in spec.geometry:
        kind = GEOMETRY_KINDS.get(obj.kind)
        kind_label = kind.label if kind is not None else f'unknown kind {obj.kind!r}'
        used = ', part of a combination' if obj.name in consumed else ''
        nodes.append((('geometry', obj.name), ('geometry',), f'{obj.name} ({kind_label}{used})', 'geometry', True))
    nodes.append((('selections',), root, 'Selections', 'group', True))
    for selection in spec.selections:
        nodes.append((('selection', selection.name), ('selections',),
                      f'{selection.name} ({_SELECTION_KIND_TEXTS.get(selection.kind, selection.kind)})',
                      'selection', True))
    nodes.append((('materials',), root, 'Materials', 'group', True))
    for material in spec.materials:
        label = f'{material.name} ({material.library})' if material.library else material.name
        nodes.append((('material', material.name), ('materials',), label, 'material', True))
    for physics in spec.physics:
        physics_path = ('physics', physics.name)
        nodes.append((physics_path, root, f'{physics.name} ({_type_label(registry.physics_type, physics.type)})',
                      'physics', True))
        try:
            physics_type = registry.physics_type(physics.type)
        except KeyError:
            physics_type = None
        for feature in physics.features:
            label = (_type_label(physics_type.feature_type, feature.type) if physics_type is not None
                     else f'unknown type {feature.type!r}')
            nodes.append((('feature', physics.name, feature.name), physics_path, f'{feature.name} ({label})',
                          'feature', bool(feature.enabled)))
    nodes.append((('couplings',), root, 'Couplings', 'group', True))
    for coupling in spec.couplings:
        nodes.append((('coupling', coupling.name), ('couplings',),
                      f'{coupling.name} ({_type_label(registry.coupling_type, coupling.type)}: '
                      f'{coupling.source} → {coupling.target})', 'coupling', bool(coupling.enabled)))
    nodes.append((MESHES_NODE, root, f'Meshes ({len(spec.meshes)})', 'group', True))
    for mesh in spec.meshes:
        used = bool(spec.physics_on(mesh.name)) or (not spec.physics and spec.meshes[0] is mesh)
        nodes.append((('mesh', mesh.name), MESHES_NODE, f'{mesh.name} ({mesh.kind})' + ('' if used else ' (unused)'),
                      'mesh', used))
    nodes.append((('solvers',), root, 'Solvers', 'group', True))
    for solver in spec.solvers:
        nodes.append((('solver', solver.name), ('solvers',),
                      f'{solver.name} ({_type_label(registry.solver_type, solver.type)})', 'solver', True))
    sweep = ' + sweep' if spec.study.sweep is not None else ''
    refinement = ' + mesh refinement' if spec.study.adaptation is not None else ''
    nodes.append((('study',), root, f'Study ({_type_label(registry.study_type, spec.study.type)}{sweep}{refinement})',
                  'study', True))
    if spec.study.estimation is not None:
        nodes.append((ESTIMATION_NODE, ('study',), 'Parameter estimation', 'estimation', True))
    nodes.append((('results',), root, 'Result settings', 'group', True))
    nodes.append((DERIVED_VALUES_NODE, ('results',), f'Derived values ({len(spec.derived_values)})', 'group', True))
    for derived in spec.derived_values:
        nodes.append((('derived', derived.name), DERIVED_VALUES_NODE, f'{derived.name} ({derived.operation})',
                      'derived', True))
    nodes.append((ANALYTIC_CURVES_NODE, ('results',), f'Analytic curves ({len(spec.analytic_curves)})', 'group',
                  True))
    for curve in spec.analytic_curves:
        nodes.append((('curve', curve.name), ANALYTIC_CURVES_NODE, f'{curve.name} (on {curve.target})', 'curve',
                      True))
    nodes.append((DERIVED_CURVES_NODE, ('results',), f'Derived curves ({len(spec.derived_curves)})', 'group', True))
    for plot in derived_plot_names(spec):
        plot_path = ('derived_plot', plot)
        nodes.append((plot_path, DERIVED_CURVES_NODE, plot, 'derived_plot', True))
        for curve in spec.derived_curves:
            if (curve.plot or curve.name) == plot:
                legend = f' ({curve.label})' if curve.label and curve.label != curve.name else ''
                nodes.append((('derived_curve', curve.name), plot_path, f'{curve.name}{legend}', 'derived_curve',
                              True))
    if results_available:
        nodes.append((COMPUTED_RESULTS_NODE, root, 'Results', 'computed_results', True))
    return nodes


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
