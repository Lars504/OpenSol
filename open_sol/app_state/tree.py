"""Model tree and its context menus as data, Qt-free and shared by both GUIs: the nodes in display order (labels,
mesh-size texts, plain-text tooltips, mesh colours, disabled state), issue placement on them, and per node the menu
entries (`node_actions`) run by `run_node_action`. gui.model_tree builds its QTreeWidget and QMenus from it,
web.model_view sends the same data as JSON."""
from dataclasses import dataclass

from ..core.constants import TENSOR_MESH
from ..materials import REGISTRY as MATERIAL_LIBRARY
from ..model.expressions import ExpressionError, error_message
from ..model.geometry import GEOMETRY_KINDS, consumed_objects
from ..model.schema import (FEATURE_CATEGORIES, ISSUE_LEVELS, MESH_KINDS, PHYSICS_GROUPS, SOLVER_ROLES,
                            coupling_type_accepts, feature_precision_note, fill_defaults, physics_type_misfit,
                            solver_backend, with_default_precision)
from ..solvers.roles import BACKENDS
from .document import (ANALYTIC_CURVES_NODE, COMPUTED_RESULTS_NODE, DERIVED_CURVES_NODE, DERIVED_VALUES_NODE,
                       ESTIMATION_NODE, MESHES_NODE, derived_plot_names, issue_node_path, parent_node, sibling_names,
                       solver_fits, solver_users)
from .estimation import (ESTIMATION_TIP, estimation_blocker, estimation_overview_text, estimation_toggle,
                         estimation_tree_label)
from .form_text import SELECTION_KIND_LABELS
from .mesh_texts import (MESH_KIND_LABELS, coupling_mesh_text, mesh_color, mesh_kind_problem, mesh_kind_shown,
                         mesh_summary_text, physics_mesh_name, several_meshes)

# derived-value operation -> GUI text (settings drop-downs, model tree, Derived values table; gui.forms re-exports it)
DERIVED_OPERATION_LABELS = (('mean', 'Mean'), ('max', 'Maximum'), ('min', 'Minimum'), ('integral', 'Integral'),
                            ('last', 'Last sample'), ('at', 'Value at a position'),
                            ('argmax', 'Position of the maximum'), ('fwhm', 'Width at half maximum'),
                            ('polyfit', 'Polynomial fit'), ('exp_fit', 'Exponential fit'),
                            ('lorentz_fit', 'Lorentzian fit'), ('two_exp_fit', 'Two-exponential fit'),
                            ('two_wave_fit', 'Two-wave fit (complex)'), ('richardson', 'Richardson extrapolation'),
                            ('multi_lorentz_fit', 'Several Lorentzian peaks'),
                            ('pole_fit', 'Resonance poles (complex)'),
                            ('mode_volume', 'Mode volume'), ('expression', 'Expression of other values'))
_CATEGORY_LABELS = {'source': 'Sources', 'probe': 'Probes', 'monitor': 'Monitors',
                    'boundary_condition': 'Boundary conditions', 'domain_condition': 'Domain conditions'}
_ADD_SELECTION_LABELS = (('domain', 'Domain selection'), ('boundary', 'Boundary selection'),
                         ('point', 'Point selection'), ('line', 'Line selection'),
                         ('interface', 'Interface selection'))
_SELECTION_KIND_TEXTS = dict(SELECTION_KIND_LABELS)   # the settings form's Kind texts
# tooltips of the result-settings Add entries (tree menus and the settings panel's buttons)
RESULT_SETTINGS_TIPS = {
    'derived_value': 'One number computed from the results after the run, e.g. the mean temperature over a region or '
                     'the value of a spectrum at one wavelength, shown in the Derived values tab',
    'analytic_curve': 'Analytic formula drawn dashed over a result curve, the sweep plot or a line profile',
    'derived_curve': 'Curve computed from result curves after the run, e.g. a ratio of two spectra, drawn in a plot of '
                     'its own in the Derived curves tab',
    'derived_curve_to_plot': 'Curve computed from result curves after the run, drawn together with the curves of this '
                             'plot in the Derived curves tab',
}
# kind -> (Add button / menu text, ModelDocument method name) of the three result-setting adders (tree menus, panel)
RESULT_SETTING_ADDERS = {'derived_value': ('Add derived value', 'add_derived_value'),
                         'analytic_curve': ('Add analytic curve', 'add_analytic_curve'),
                         'derived_curve': ('Add derived curve', 'add_derived_curve')}
_MESHES_TIP = ('The meshes of the model: each physics runs on one of them (its Mesh setting). One mesh is enough for '
               'most models; a second one lets a slowly varying physics such as heat use coarser cells than a wave '
               'physics. Fields and heat sources are carried between meshes automatically.')
_ONE_MESH_TIP = 'The model needs at least one mesh.'
NOT_AVAILABLE_LABEL = 'Not available in this model'
# run_node_action ops: ModelDocument methods (args = their keyword arguments) ...
_DOCUMENT_OPS = frozenset({'add_parameter', 'add_geometry', 'combine_geometry', 'delete_geometry', 'add_selection',
                           'add_material', 'add_physics', 'add_feature', 'add_coupling', 'add_solver', 'add_mesh',
                           'set_physics_mesh', 'delete_mesh', 'add_derived_value', 'add_analytic_curve',
                           'add_derived_curve', 'delete_node', 'duplicate_node', 'rename_node', 'set_enabled',
                           'move_node'})
# ... and functions of this module (document first)
RENAME_OP = 'rename_node'   # the front end asks for the name (args['new_name']) before running it


def derived_operation_text(operation):
    """GUI text of a derived-value operation (DERIVED_OPERATION_LABELS; an unknown one as stored)."""
    return dict(DERIVED_OPERATION_LABELS).get(operation, str(operation))


# ---- tree nodes ----
@dataclass(frozen=True)
class TreeNode:
    path: tuple
    parent: tuple | None
    label: str
    enabled: bool = True     # False: drawn greyed / italic (disabled feature or coupling, unused mesh)
    description: str = ''    # tooltip text of the node itself (plain text, '\n\n' between paragraphs, '- ' items)
    color: str = ''          # mesh colour swatch (mesh nodes; physics nodes of a model with several meshes)


def worst_issue_level(issues):
    """Most severe level among issues ('error' > 'warning' > 'info'), or None."""
    levels = {issue.level for issue in issues}
    return next((level for level in ISSUE_LEVELS if level in levels), None)


def issues_by_node(issues, node_paths) -> dict:
    """Node path -> issues; an issue whose path has no tree node attaches to its nearest ancestor that has one
    (document.parent_node; ('model',) always has one)."""
    by_node = {}
    for issue in issues:
        path = issue_node_path(issue)
        while path not in node_paths:
            path = parent_node(path)
        by_node.setdefault(path, []).append(issue)
    return by_node


def tooltip_paragraphs(node, issues) -> tuple:
    """Tooltip texts of a tree node: its description, then one per issue ('Error: ...'); empty ones included."""
    return (node.description, *(f'{issue.level.capitalize()}: {issue.message}' for issue in issues))


def enabled_flag(spec, path):
    """enabled of a feature / coupling node; None for nodes without the flag (or unresolved ones)."""
    try:
        if path[0] == 'feature':
            return bool(spec.physics_by_name(path[1]).feature(path[2]).enabled)
        if path[0] == 'coupling':
            return bool(spec.coupling(path[1]).enabled)
    except KeyError:
        return None
    return None


def tree_mesh_estimates(document) -> dict:
    """{mesh name: the document's (cached) estimate or None} for the mesh labels."""
    return {mesh.name: document.mesh_estimate(mesh.name)[0] for mesh in document.spec.meshes}


def _type_or_none(lookup, name):
    try:
        return lookup(name)
    except KeyError:
        return None


def gui_text(type_info):
    """GUI tooltip text of a registered type: its summary, else its description ('' for None)."""
    return (type_info.summary or type_info.description) if type_info is not None else ''


def feature_gui_text(feature_type):
    """gui_text of a feature type plus, as its own paragraph, the time stepping precisions it is limited to."""
    if feature_type is None:
        return ''
    return '\n\n'.join(text for text in (gui_text(feature_type), feature_precision_note(feature_type)) if text)


def _mesh_description(spec, mesh, estimate):
    """Mesh node tooltip: its kind and size, the physics using it, then the refinements, per-axis options and outer
    grading of a graded / automatic mesh."""
    users = ', '.join(physics.name for physics in spec.physics_on(mesh.name))
    default = ' It is the default mesh: new physics run on it.' if spec.meshes and spec.meshes[0] is mesh else ''
    summary = mesh_summary_text(mesh, estimate)
    text = (f'{summary[:1].upper()}{summary[1:]}.\n\nUsed by: {users or "no physics (not built)"}.{default}\n\n'
            'Cell sizes of the grid.')
    if mesh.size_points:   # every mode (adaptive refinement of a triangle mesh writes them)
        text += f' {len(mesh.size_points):,} size points from mesh refinement.'
    if mesh.mode == 'uniform':
        return text
    parts = []
    if mesh.refinements:
        parts.append(f"{len(mesh.refinements)} refinement{'s' if len(mesh.refinements) != 1 else ''}")
    for axis_spec in mesh.axes:
        cells = ('cells listed' if axis_spec.edges else 'segments' if axis_spec.segments
                 else f"{len(axis_spec.bands)} band{'s' if len(axis_spec.bands) != 1 else ''}")
        parts.append(f'axis {axis_spec.axis}: {cells}')
    if mesh.outer_dx is not None:
        parts.append('outer cells growing to the outer cell size')
    joined = '; '.join(parts)
    return f'{text} {joined[:1].upper()}{joined[1:]}.' if parts else text


def tree_nodes(spec, registry, results_available=False, mesh_estimates=None) -> list:
    """Every TreeNode of the spec in display order (parents before children), then 'Results' when results_available;
    mesh_estimates: {mesh name: estimate or None} for the mesh labels (tree_mesh_estimates)."""
    mesh_estimates = mesh_estimates or {}
    multi_mesh = several_meshes(spec)
    root = ('model',)
    nodes = [TreeNode(root, None, spec.title or 'Untitled'),
             TreeNode(('parameters',), root, f'Parameters ({len(spec.parameters)})'),
             TreeNode(('geometry',), root, 'Geometry')]
    consumed = consumed_objects(spec)
    for obj in spec.geometry:
        kind = GEOMETRY_KINDS.get(obj.kind)
        kind_label = kind.label if kind is not None else f'unknown kind {obj.kind!r}'
        used = ', part of a combination' if obj.name in consumed else ''
        nodes.append(TreeNode(('geometry', obj.name), ('geometry',), f'{obj.name} ({kind_label}{used})'))

    nodes.append(TreeNode(('selections',), root, 'Selections'))
    for selection in spec.selections:
        nodes.append(TreeNode(('selection', selection.name), ('selections',),
                              f'{selection.name} ({_SELECTION_KIND_TEXTS.get(selection.kind, selection.kind)})'))

    nodes.append(TreeNode(('materials',), root, 'Materials'))
    for material in spec.materials:
        label = f'{material.name} ({material.library})' if material.library else material.name
        nodes.append(TreeNode(('material', material.name), ('materials',), label))

    for physics in spec.physics:
        physics_type = _type_or_none(registry.physics_type, physics.type)
        type_label = physics_type.label if physics_type is not None else f'unknown type {physics.type!r}'
        physics_path = ('physics', physics.name)
        mesh_name = physics_mesh_name(spec, physics)
        mesh_text = f"Mesh: '{mesh_name}'" if mesh_name else f'Mesh: unknown ({physics.mesh!r})'
        nodes.append(TreeNode(physics_path, root,
                              f'{physics.name} ({type_label})' + (f' [{mesh_name or physics.mesh}]' if multi_mesh
                                                                   else ''),
                              description='\n\n'.join(text for text in (gui_text(physics_type), mesh_text) if text),
                              color=mesh_color(spec, mesh_name) if multi_mesh else ''))
        for feature in physics.features:
            feature_type = (_type_or_none(physics_type.feature_type, feature.type)
                            if physics_type is not None else None)
            feature_label = feature_type.label if feature_type is not None else f'unknown type {feature.type!r}'
            nodes.append(TreeNode(('feature', physics.name, feature.name), physics_path,
                                  f'{feature.name} ({feature_label})', enabled=bool(feature.enabled),
                                  description=feature_gui_text(feature_type)))

    nodes.append(TreeNode(('couplings',), root, 'Couplings'))
    for coupling in spec.couplings:
        coupling_type = _type_or_none(registry.coupling_type, coupling.type)
        type_label = coupling_type.label if coupling_type is not None else f'unknown type {coupling.type!r}'
        meshes_text = coupling_mesh_text(spec, registry, coupling) if multi_mesh else ''
        nodes.append(TreeNode(('coupling', coupling.name), ('couplings',),
                              f'{coupling.name} ({type_label}: {coupling.source} → {coupling.target})',
                              enabled=bool(coupling.enabled),
                              description='\n\n'.join(text for text in (gui_text(coupling_type),
                                                                        f'Meshes: {meshes_text}' if meshes_text
                                                                        else '') if text)))

    nodes.append(TreeNode(MESHES_NODE, root, f'Meshes ({len(spec.meshes)})', description=_MESHES_TIP))
    for mesh in spec.meshes:
        estimate = mesh_estimates.get(mesh.name)
        used = bool(spec.physics_on(mesh.name)) or (not spec.physics and spec.meshes[0] is mesh)
        nodes.append(TreeNode(('mesh', mesh.name), MESHES_NODE,
                              f'{mesh.name} – {mesh_summary_text(mesh, estimate)}' + ('' if used else ' (unused)'),
                              enabled=used, description=_mesh_description(spec, mesh, estimate),
                              color=mesh_color(spec, mesh.name)))
    backend = solver_backend(spec)
    nodes.append(TreeNode(('solvers',), root, f'Solvers ({BACKENDS.get(backend, backend)})',
                          description='How the equations of each physics are solved. Without solver nodes every '
                                      'physics uses its automatic choice; add one to change the method or its '
                                      'precision.'))
    for solver in spec.solvers:
        solver_type = _type_or_none(registry.solver_type, solver.type)
        type_label = solver_type.label if solver_type is not None else f'unknown type {solver.type!r}'
        users = ', '.join(f'{physics} ({SOLVER_ROLES.get(role, role).lower()})'
                          for physics, role in solver_users(spec, solver.name))
        nodes.append(TreeNode(('solver', solver.name), ('solvers',), f'{solver.name} ({type_label})',
                              description='\n\n'.join(text for text in (gui_text(solver_type),
                                                                        f'Used by: {users or "nothing yet"}')
                                                      if text)))
    study_type = _type_or_none(registry.study_type, spec.study.type)
    study_label = study_type.label if study_type is not None else f'unknown type {spec.study.type!r}'
    sweep = ' + sweep' if spec.study.sweep is not None else ''
    refinement = ' + mesh refinement' if spec.study.adaptation is not None else ''
    nodes.append(TreeNode(('study',), root, f'Study ({study_label}{sweep}{refinement})',
                          description=gui_text(study_type)))
    if spec.study.estimation is not None:
        nodes.append(TreeNode(ESTIMATION_NODE, ('study',), estimation_tree_label(spec.study.estimation),
                              description=f'{estimation_overview_text(spec.study.estimation)}\n\n{ESTIMATION_TIP}'))
    nodes.append(TreeNode(('results',), root, 'Result settings',
                          description='Derived values, analytic and derived curves: what is computed from and drawn '
                                      'over the results of every run.'))
    nodes.append(TreeNode(DERIVED_VALUES_NODE, ('results',), f'Derived values ({len(spec.derived_values)})',
                          description='Numbers computed from the fields after every run, e.g. a mean temperature.'))
    for derived in spec.derived_values:
        over = '' if derived.source is None else f' of {derived.source}'
        reference = ', with reference' if derived.reference is not None else ''
        nodes.append(TreeNode(('derived', derived.name), DERIVED_VALUES_NODE,
                              f'{derived.name} ({derived_operation_text(derived.operation)}{over}{reference})'))
    nodes.append(TreeNode(ANALYTIC_CURVES_NODE, ('results',), f'Analytic curves ({len(spec.analytic_curves)})',
                          description='Formulas drawn dashed over a result curve, the sweep plot or a line profile.'))
    for curve in spec.analytic_curves:
        nodes.append(TreeNode(('curve', curve.name), ANALYTIC_CURVES_NODE, f'{curve.name} (on {curve.target})',
                              description=f'Analytic curve: {curve.expression}'))
    nodes.append(TreeNode(DERIVED_CURVES_NODE, ('results',), f'Derived curves ({len(spec.derived_curves)})',
                          description='Curves computed from result curves after every run, one sub-node per plot '
                                      '(the tab of the Derived curves results view).'))
    for plot in derived_plot_names(spec):
        plot_path = ('derived_plot', plot)
        nodes.append(TreeNode(plot_path, DERIVED_CURVES_NODE, plot,
                              description=f'Plot {plot}: the derived curves drawn together in it. Rename it to '
                                          'rename the plot of all of them.'))
        for curve in spec.derived_curves:
            if (curve.plot or curve.name) == plot:
                legend = f' ({curve.label})' if curve.label and curve.label != curve.name else ''
                nodes.append(TreeNode(('derived_curve', curve.name), plot_path, f'{curve.name}{legend}',
                                      description=f'Derived curve: {curve.expression}'))
    if results_available:
        nodes.append(TreeNode(COMPUTED_RESULTS_NODE, root, 'Results',
                              description='The fields, probes and spectra of the last build or run: opens the '
                                          'Results panel and shows the field on the canvas.'))
    return nodes


def select_geometry_range(document, name, anchor, add=False):
    """Tree Shift+click on object `name`: select the objects between the range anchor (the last plain / Ctrl-clicked
    object while it is selected, else the last selected object) and `name` in tree order, `name` current; add=True
    (Ctrl+Shift) keeps the objects already selected. Without a usable anchor `name` is selected alone. Returns the
    anchor of the next range."""
    selected = document.selected_geometry()
    anchor = anchor if anchor in selected else (selected[-1] if selected else None)
    order = [obj.name for obj in document.spec.geometry]
    if anchor not in order:
        document.select(('geometry', name))
        return name
    start, end = sorted((order.index(anchor), order.index(name)))
    names = [*selected, *order[start:end + 1]] if add else order[start:end + 1]
    document.select_geometry(names, name)
    return anchor


# ---- Add menus: candidates (also the Couplings / Solvers settings panels) ----
def coupling_candidates(spec, registry) -> list:
    """[(CouplingType, [(source, target), ...])] of the registered coupling types that fit two distinct physics of
    the spec (shared by the Add coupling menu and the Couplings settings panel)."""
    present = [(physics.name, physics.type) for physics in spec.physics]
    candidates = []
    for coupling_type in registry.coupling_types():
        pairs = [(source, target) for source, source_type in present for target, target_type in present
                 if source != target and coupling_type_accepts(coupling_type, 'source', source_type)
                 and coupling_type_accepts(coupling_type, 'target', target_type)]
        if pairs:
            candidates.append((coupling_type, pairs))
    return candidates


def solver_candidates(spec, registry) -> list:
    """[(role, SolverType, reason)] per registered type and role it fills: reason '' when some physics of the spec can
    use it for that role in this study (Add solver menu and Solvers settings panel), else why not."""
    candidates = []
    for solver_type in registry.solver_types():
        values = fill_defaults(solver_type.params, with_default_precision(spec, solver_type, {}))   # as add_solver
        for role in solver_type.roles:
            reasons = [reason for _physics, _role, reason in solver_fits(spec, registry, solver_type, values, (role,))]
            if not reasons:
                reason = f'no physics in this model needs {SOLVER_ROLES[role].lower()}'
            else:
                reason = '' if '' in reasons else reasons[0]
            candidates.append((role, solver_type, reason))
    return candidates


# ---- context menus ----
SEPARATOR = {'separator': True}


def _action(label, op=None, args=None, enabled=True, reason='', prefix='', checked=None, color=''):
    """One menu entry: op / args run through run_node_action (op None: nothing, e.g. a disabled misfit); reason = the
    tooltip (what it does, or why it is disabled); prefix starts a refused edit's message; checked: None = not
    checkable; color: a mesh swatch."""
    return {'label': label, 'op': op, 'args': dict(args or {}), 'enabled': bool(enabled), 'reason': reason,
            'prefix': prefix, 'checked': checked, 'color': color, 'children': []}


def _submenu(label, children):
    entry = _action(label)
    entry['children'] = list(children)
    return entry


def _misfit_entries(entries) -> list:
    """Disabled (text, reason) entries under 'Not available in this model' after a separator; [] without entries."""
    if not entries:
        return []
    return [SEPARATOR, _submenu(NOT_AVAILABLE_LABEL, [_action(text, enabled=False, reason=reason)
                                                      for text, reason in entries])]


def node_actions(document, path) -> list:
    """Context menu of tree node `path` as data (both GUIs draw it): a list of entries {label, op, args, enabled,
    reason, prefix, checked, color, children} (children non-empty: a submenu; op RENAME_OP: the front end asks for
    args['new_name'] first) and SEPARATOR dicts {separator: True} (collapse leading, trailing and repeated ones, as
    QMenu does); [] = no menu. A right click on an object of document.geometry_group acts on the whole group."""
    spec, registry = document.spec, document.registry
    path = tuple(path)
    head = path[0]
    entries = []
    if head == 'model':
        entries += [_action('Add parameter', 'add_parameter'), _geometry_menu(spec), _selection_menu(),
                    _material_menu(), _physics_menu(spec, registry), _coupling_menu(spec, registry),
                    *_result_settings_actions()]
    elif head == 'parameters':
        entries.append(_action('Add parameter', 'add_parameter'))
    elif head == 'geometry' and len(path) == 2 and path[1] in document.geometry_group:
        return _geometry_group_actions(spec, list(document.geometry_group))
    elif head == 'geometry':
        entries.append(_geometry_menu(spec))
    elif head in ('selections', 'selection'):
        entries.append(_selection_menu())
    elif head in ('materials', 'material'):
        entries.append(_material_menu())
    elif head == 'physics':
        entries += [*_feature_menu(spec, registry, path[1]), _physics_mesh_menu(spec, path[1]),
                    _physics_menu(spec, registry)]
    elif head == 'feature':
        entries += _feature_menu(spec, registry, path[1])
    elif head in ('couplings', 'coupling'):
        entries.append(_coupling_menu(spec, registry))
    elif head == 'meshes':
        entries.append(_mesh_menu(spec))
    elif head == 'mesh':
        return [_mesh_menu(spec), *_named_node_actions(spec, path, delete=False),
                *_mesh_delete_actions(spec, path[1])]
    elif head in ('solvers', 'solver'):
        entries.append(_solver_menu(spec, registry))
    elif head in ('study', 'estimation'):
        entries.append(_estimation_action(spec))
    elif head == 'derived_curve':   # a curve: new curves join its plot
        plot = next((curve.plot or curve.name for curve in spec.derived_curves if curve.name == path[1]), '')
        entries.append(_action('Add derived curve to this plot', 'add_derived_curve', {'plot': plot},
                               reason=RESULT_SETTINGS_TIPS['derived_curve_to_plot']))
    elif head in ('derived_values', 'derived'):
        entries += _result_settings_actions(('derived_value',))
    elif head in ('analytic_curves', 'curve'):
        entries += _result_settings_actions(('analytic_curve',))
    elif head in ('results', 'derived_curves'):
        entries += _result_settings_actions(None if head == 'results' else ('derived_curve',))
    elif head == 'derived_plot':
        return [_action('Add derived curve to this plot', 'add_derived_curve', {'plot': path[1]},
                        reason=RESULT_SETTINGS_TIPS['derived_curve_to_plot']),
                _action('Rename plot', RENAME_OP, {'path': path})]
    if len(path) > 1:
        entries += _named_node_actions(spec, path)
    return entries


def set_estimation(document, enabled):
    """Switch StudySpec.estimation on (a new one, its node selected) or off; ValueError with the blocker."""
    if document.mutate('study', estimation_toggle(enabled), label='Parameter estimation') and enabled:
        document.select(ESTIMATION_NODE)


_MODULE_OPS = {'set_estimation': set_estimation}


def delete_current(document):
    """Edit > Delete node (Delete in the model tree or the canvas): every shift-click selected object, else the
    current named node (the estimation node switches the estimation off). ValueError '<what>: <reason>' (or the
    reason alone) when it is refused; nothing changes then."""
    group = document.geometry_group
    if group:
        _labelled(f'Delete {", ".join(group)}', document.delete_geometry, group)
        return
    path = tuple(document.current_node or ())
    if path == ESTIMATION_NODE:
        _labelled('Parameter estimation', set_estimation, document, False)
        return
    if len(path) < 2:
        raise ValueError('Select a named model node to delete')
    if path[0] == 'derived_plot':   # not a spec item: its curves are deleted one by one
        raise ValueError(f"Plot '{path[1]}' is deleted with its last derived curve: delete the curves")
    _labelled(f'Delete {path[-1]}', document.delete_node, path)


def _labelled(label, operation, *args):
    """operation(*args); a user error comes back as ValueError('<label>: <message>') (gui.helpers.run_user_operation's
    text)."""
    try:
        operation(*args)
    except (ValueError, KeyError, ExpressionError) as exc:
        raise ValueError(f'{label}: {error_message(exc)}') from exc


def run_node_action(document, op, args=None):
    """Run a node_actions entry's op with its args (a 'path' arg may be a JSON list); returns the document method's
    result (a new name for adders). ValueError for an op no menu offers; the document's errors propagate."""
    args = dict(args or {})
    if 'path' in args:
        args['path'] = tuple(str(part) for part in args['path'])
    if op in _MODULE_OPS:
        return _MODULE_OPS[op](document, **args)
    if op not in _DOCUMENT_OPS:
        raise ValueError(f'unknown node action {op!r}')
    return getattr(document, op)(**args)


def _estimation_action(spec):
    """'Add parameter estimation' (disabled with validation's blocker as reason) or 'Remove parameter estimation'."""
    if spec.study.estimation is not None:
        return _action('Remove parameter estimation', 'set_estimation', {'enabled': False},
                       reason='Run the study once, without fitting (Undo brings the estimation back)',
                       prefix='Parameter estimation')
    blocker = estimation_blocker(spec)
    return _action('Add parameter estimation', 'set_estimation', {'enabled': True}, enabled=not blocker,
                   reason=blocker or ESTIMATION_TIP, prefix='Parameter estimation')


def _result_settings_actions(kinds=None):
    """'Add derived value' / 'Add analytic curve' / 'Add derived curve' (kinds: a subset), with their tooltips."""
    return [_action(RESULT_SETTING_ADDERS[kind][0], RESULT_SETTING_ADDERS[kind][1],
                    reason=RESULT_SETTINGS_TIPS[kind]) for kind in kinds or tuple(RESULT_SETTING_ADDERS)]


def _geometry_menu(spec):
    model_dimensions = 3 if spec.is_3d else 2   # box / cylinder_z / sphere only in 3D models
    kinds = [kind for kind in GEOMETRY_KINDS.values() if model_dimensions in kind.dimensions]
    return _submenu('Add geometry', [
        *(_action(kind.label, 'add_geometry', {'kind': kind.name}, reason=kind.summary)
          for kind in kinds if not kind.composite),
        SEPARATOR,
        *(_action(kind.label, 'add_geometry', {'kind': kind.name}, reason=kind.summary)
          for kind in kinds if kind.composite)])


def _geometry_group_actions(spec, names):
    """Actions on the shift-click selected objects: combine them (domain objects not yet in a composite) or delete
    them."""
    consumed = consumed_objects(spec)
    objects = {obj.name: obj for obj in spec.geometry}
    problem = next((f'{name} is not a domain object' for name in names
                    if name in objects and GEOMETRY_KINDS[objects[name].kind].entity_kind != 'domain'),
                   next((f'{name} is already part of a combination' for name in names if name in consumed), ''))
    label = ', '.join(names)
    entries = [_action(text, 'combine_geometry', {'kind': kind, 'names': list(names)}, enabled=not problem,
                       reason=problem or GEOMETRY_KINDS[kind].summary,
                       prefix=f'{GEOMETRY_KINDS[kind].label} of {label}')
               for kind, text in (('union', 'Union'), ('intersection', 'Intersection'),
                                  ('difference', f'Difference ({names[0]} minus the others)'))]
    return [*entries, SEPARATOR, _action(f'Delete {len(names)} objects', 'delete_geometry', {'names': list(names)},
                                         prefix=f'Delete {label}')]


def _selection_menu():
    return _submenu('Add selection', [_action(label, 'add_selection', {'kind': kind})
                                      for kind, label in _ADD_SELECTION_LABELS])


def _material_menu():
    library = [_action(name, 'add_material', {'library': name}, reason=MATERIAL_LIBRARY[name].summary)
               for name in sorted(MATERIAL_LIBRARY)]
    return _submenu('Add material', [_action('Blank material', 'add_material', {'library': None}),
                                     _submenu('From library', library)])


def _physics_menu(spec, registry):
    """One submenu per PHYSICS_GROUPS entry holding the types that fit the model (dimensions, 2D space); the others
    are disabled under 'Not available in this model' with the reason."""
    fitting, misfits = {}, []
    for physics_type in registry.physics_types():
        reason = physics_type_misfit(physics_type, spec, registry)
        if reason:
            misfits.append((physics_type, reason))
        else:
            fitting.setdefault(physics_type.group, []).append(physics_type)
    children = [_submenu(group_label, [_action(physics_type.label, 'add_physics', {'type_name': physics_type.name},
                                               reason=gui_text(physics_type))
                                       for physics_type in fitting[group]])
                for group, group_label in (*PHYSICS_GROUPS, ('', 'Other')) if group in fitting]
    if not fitting:
        children.append(_action('(no physics type fits this model)', enabled=False))
    children += _misfit_entries([(physics_type.label, reason) for physics_type, reason in misfits])
    return _submenu('Add physics', children)


def _feature_menu(spec, registry, physics_name) -> list:
    """['Add feature' submenu] (one submenu per feature category when there are several); [] for an unknown physics
    or type."""
    physics_spec = _type_or_none(spec.physics_by_name, physics_name)
    physics_type = (_type_or_none(registry.physics_type, physics_spec.type) if physics_spec is not None else None)
    if physics_type is None:
        return []
    by_category = {}
    for feature_type in physics_type.features:
        by_category.setdefault(feature_type.category, []).append(feature_type)
    categories = [category for category in FEATURE_CATEGORIES if category in by_category]
    children = []
    for category in categories:
        actions = [_action(feature_type.label, 'add_feature', {'physics': physics_name, 'type_name': feature_type.name},
                           reason=feature_gui_text(feature_type)) for feature_type in by_category[category]]
        if len(categories) > 1:
            children.append(_submenu(_CATEGORY_LABELS.get(category, category), actions))
        else:
            children += actions
    if not categories:
        children.append(_action('(this physics has no features)', enabled=False))
    return [_submenu('Add feature', children)]


def _coupling_menu(spec, registry):
    """Coupling types valid for the physics present; one candidate pair -> direct action, several -> submenu."""
    children = []
    candidates = coupling_candidates(spec, registry)
    for coupling_type, pairs in candidates:
        tip = gui_text(coupling_type)
        if len(pairs) == 1:
            source, target = pairs[0]
            children.append(_action(f'{coupling_type.label} ({source} → {target})', 'add_coupling',
                                    {'type_name': coupling_type.name, 'source': source, 'target': target},
                                    reason=tip))
            continue
        children.append(_submenu(coupling_type.label, [
            _action(f'{source} → {target}', 'add_coupling',
                    {'type_name': coupling_type.name, 'source': source, 'target': target}, reason=tip)
            for source, target in pairs]))
    if not candidates:
        children.append(_action('(no coupling fits the physics present)', enabled=False))
    return _submenu('Add coupling', children)


def _solver_menu(spec, registry):
    """One submenu per solver role holding the types some physics of the model can use for it in this study; the
    others are disabled under 'Not available in this model' with the reason."""
    candidates = solver_candidates(spec, registry)
    children = []
    for role, role_label in SOLVER_ROLES.items():
        fitting = [solver_type for candidate_role, solver_type, reason in candidates
                   if candidate_role == role and not reason]
        if fitting:
            children.append(_submenu(role_label, [_action(solver_type.label, 'add_solver',
                                                           {'type_name': solver_type.name},
                                                           reason=gui_text(solver_type))
                                                   for solver_type in fitting]))
    misfits = [(role, solver_type, reason) for role, solver_type, reason in candidates if reason]
    if len(misfits) == len(candidates):
        children.append(_action('(no solver fits the physics present)', enabled=False))
    children += _misfit_entries([(f'{solver_type.label} ({SOLVER_ROLES[role].lower()})', reason)
                                 for role, solver_type, reason in misfits])
    return _submenu('Add solver', children)


def _mesh_menu(spec):
    """'Add mesh' submenu: one entry per mesh kind of the model's dimension (triangles 2D, tetrahedra 3D; disabled
    on non-Cartesian grids)."""
    children = []
    for kind in MESH_KINDS:
        if not mesh_kind_shown(spec, kind):
            continue
        problem = mesh_kind_problem(spec, kind)
        children.append(_action(MESH_KIND_LABELS.get(kind, kind), 'add_mesh', {'kind': kind}, enabled=not problem,
                                reason=problem or 'A new mesh, automatic sizes. Choose it as the Mesh of a physics to '
                                                  'use it.', prefix='Add mesh'))
    return _submenu('Add mesh', children)


def _physics_mesh_menu(spec, physics_name):
    """'Mesh' submenu of a physics: the model's meshes (the current one checked) and 'New mesh for this physics'."""
    current = physics_mesh_name(spec, physics_name)
    children = [_action(mesh.name, 'set_physics_mesh', {'physics_name': physics_name, 'mesh_name': mesh.name},
                        prefix=f'Set {physics_name} mesh', checked=mesh.name == current,
                        color=mesh_color(spec, mesh.name))
                for mesh in spec.meshes]
    children += [SEPARATOR, _action('New mesh for this physics', 'add_mesh',
                                    {'kind': TENSOR_MESH, 'physics': physics_name},
                                    reason='Add an automatic mesh sized for this physics alone and move the physics '
                                           'onto it.', prefix=f'New mesh for {physics_name}')]
    return _submenu(f"Mesh ({current or 'unknown'})", children)


def _mesh_delete_actions(spec, mesh_name) -> list:
    """Delete of a mesh: plain when no physics uses it, else 'Delete and move its physics to <default>'."""
    users = [physics.name for physics in spec.physics_on(mesh_name)]
    if not users:
        several = len(spec.meshes) > 1
        return [SEPARATOR, _action('Delete', 'delete_mesh', {'name': mesh_name}, enabled=several,
                                   reason='' if several else _ONE_MESH_TIP, prefix=f'Delete {mesh_name}')]
    remaining = [mesh.name for mesh in spec.meshes if mesh.name != mesh_name]
    if not remaining:
        return [SEPARATOR, _action('Delete', enabled=False, reason=_ONE_MESH_TIP)]
    return [SEPARATOR, _action(f"Delete and move {', '.join(users)} to '{remaining[0]}'", 'delete_mesh',
                               {'name': mesh_name, 'move_physics': True}, prefix=f'Delete {mesh_name}',
                               reason=f"Used by {', '.join(users)}: they move to the default mesh '{remaining[0]}'.")]


def _named_node_actions(spec, path, delete=True) -> list:
    """Enabled toggle, rename, duplicate, move up / down and (delete) delete of a named node."""
    entries = [SEPARATOR]
    enabled = enabled_flag(spec, path)
    name = path[-1]
    if enabled is not None:
        entries.append(_action('Enabled', 'set_enabled', {'path': path, 'flag': not enabled}, checked=enabled,
                               prefix=f"{'Disable' if enabled else 'Enable'} {name}"))
    siblings = sibling_names(spec, path)
    index = siblings.index(name) if name in siblings else -1
    entries += [_action('Rename', RENAME_OP, {'path': path}),
                _action('Duplicate', 'duplicate_node', {'path': path}, prefix=f'Duplicate {name}'),
                _action('Move up', 'move_node', {'path': path, 'delta': -1}, enabled=index > 0,
                        prefix=f'Move {name}'),
                _action('Move down', 'move_node', {'path': path, 'delta': 1},
                        enabled=0 <= index < len(siblings) - 1, prefix=f'Move {name}')]
    if delete:
        entries += [SEPARATOR, _action('Delete', 'delete_node', {'path': path}, prefix=f'Delete {name}')]
    return entries
