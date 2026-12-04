"""SettingsPanel: the editor form of the document's current model-tree node (GUI thread, CPU only).
Edits go through ModelDocument.mutate / node operations; refused edits are reported through status_message. The mesh,
material and result settings forms are mixins (mesh_form, material_form, result_settings_form; estimation_form)."""
import html
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets

from ..app_state.node_forms import (COUPLING_EVERY_TIP as _COUPLING_EVERY_TIP, COUPLING_ROLE_TIPS as _COUPLING_ROLE_TIPS,
                                    DOMAIN_PARAMS as _DOMAIN_PARAMS, ENABLED_TIP as _ENABLED_TIP,
                                    MAX_EVERY as _MAX_EVERY, NEW_MESH_ENTRY as _NEW_MESH_ENTRY, NEW_MESH_LABEL,
                                    NEW_MESH_TIP, PHYSICS_EVERY_TIP as _PHYSICS_EVERY_TIP,
                                    PHYSICS_MESH_TIP as _PHYSICS_MESH_TIP, SELECTION_KIND_TIP as _SELECTION_KIND_TIP,
                                    SELECTION_SIDE_LABELS, SELECTION_SIDE_TIP as _SELECTION_SIDE_TIP,
                                    axis_params as _axis_params, coupling_params, domain_edit, domain_values,
                                    feature_params as _feature_params, node_title as _node_title,
                                    shown_physics_settings, COUPLINGS_INTRO as _COUPLINGS_INTRO,
                                    NO_SOLVER_TO_CHOOSE, PARAMETER_COLUMN_TIPS as _PARAMETER_COLUMN_TIPS,
                                    SOLVE_FLOW_TIP, SOLVER_COMBO_TIP, SOLVER_DEFAULT_PARAMS, SOLVER_ROLE_TIP,
                                    SOLVER_USED_BY_TIP, SOLVERS_INTRO as _SOLVERS_INTRO, assigned_solver,
                                    parameter_edit, remove_parameters_edit, selection_hint as _selection_hint,
                                    selection_kind_edit, solver_default_edit, solver_default_values,
                                    solver_entries, solver_in_use_text, solver_roles_in_study, solver_used_by_text)
from ..app_state.study_form import (ADAPTATION_MAX_LEVELS, ADAPTATION_METHOD_LABELS as _ADAPTATION_METHOD_LABELS,
                                    ADAPTATION_OFF_HINT, ADAPTATION_ROWS as _ADAPTATION_ROWS,
                                    ADAPTATION_TIP as _ADAPTATION_TIP, DEFAULT_DELTA_S as _DEFAULT_DELTA_S,
                                    MAX_SPIN_INT as _MAX_SPIN_INT, STORED_CUTS as _STORED_CUTS, STORED_FIELDS_HINT,
                                    STUDY_TYPE_TIP, SWEEP_FORM_PARAMS as _SWEEP_FORM_PARAMS, SWEEP_KEEP_FIELDS_LABEL,
                                    SWEEP_KEEP_FIELDS_TIP, SWEEP_REUSE_BUILD_LABEL, SWEEP_REUSE_BUILD_TIP,
                                    adaptation_attribute_edit, adaptation_blocker as _adaptation_blocker,
                                    adaptation_meshes_shown, adaptation_target_entries, adaptation_toggle,
                                    stored_cuts_hint, stored_cuts_shown, stored_field_entries,
                                    study_adaptation as _study_adaptation, study_type_edit,
                                    sweep_attribute_edit, sweep_form_values as _sweep_form_values, sweep_off_hint,
                                    sweep_preview as _sweep_preview, sweep_row_enabled, sweep_toggle)
from ..core.constants import TENSOR_MESH
from ..model.expressions import (CONSTANT_DESCRIPTIONS, FUNCTION_DESCRIPTIONS, ExpressionError, error_message)
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS, Z_PARAM_NAMES, plane_axes
from ..model.schema import (ADAPTATION_METHODS, SELECTION_KINDS,
                            SOLVER_ROLES, coupling_type_accepts,
                            feature_precision_note, fill_defaults, instance_space,
                            solver_backend, solver_grid)
from .forms import (ERROR_COLOR, SELECTION_KIND_LABELS, CheckList, CommitLineEdit, ExpressionEdit,
                    FormContext, IntSpinBox, MarkdownTextEdit, NameEdit, NumberEdit, ParamForm, SelectionPicker, StoredCutsEdit,
                    ValueComboBox, display_number, error_label, growing_form, hint_label,
                    param_row_label, rich_tooltip, tip_label, value_text,
                    wrapped_label)
from .canvas import DRAGGABLE_KINDS
from .document import ESTIMATION_NODE, MESHES_NODE, issue_node_path
from .estimation_form import EstimationFormMixin
from .helpers import (coupling_mesh_text, mesh_color, mesh_summary_text, mesh_swatch_html, physics_mesh_name,
                      several_meshes)
from .model_tree import coupling_candidates, solver_candidates
from .solve_flow_view import show_solve_flow
from .material_form import MaterialFormMixin
from .mesh_form import MeshFormMixin
from .result_settings_form import ResultsFormMixin
from .settings_widgets import (_LEVEL_COLORS, _button_row, _collapsible_group, _form_layout, _group,
                               _on_click, _remove_button, _slot)

# forms built from spec lists: rebuilt on every external edit
_LIST_BACKED_NODES = (('model',), ('parameters',), ('couplings',), MESHES_NODE, ('solvers',), ESTIMATION_NODE)


class SettingsPanel(EstimationFormMixin, MeshFormMixin, MaterialFormMixin, ResultsFormMixin, QtWidgets.QWidget):
    """Form of document.current_node, refreshed in place after edits; a node selection, an 'all' change or a
    structural own edit triggers one deferred rebuild."""

    status_message = QtCore.Signal(str)   # message of a refused edit (status bar / Messages log)
    show_results_requested = QtCore.Signal()   # 'Show results' of the Results node's form
    hover_entities = QtCore.Signal(object, bool)   # (entities, fill domains) of a hovered selection entry, [] = none

    def __init__(self, document, registry, parent=None):
        super().__init__(parent)
        self._document = document
        self._registry = registry
        self._node_path = None
        self._contexts = []
        self._refreshers = []
        self._issues_label = None
        self._pending_rebuild = False
        self._pending_refresh = False
        self._timer_armed = False
        self._expanded_material_groups = set()   # physics type names whose '(not in the model)' group was opened
        self._expanded_details = set()           # type keys whose 'Technical details' group was opened
        self._mesh_store = None                  # mesh_preview.ElementMeshStore (element mesh forms: Build mesh)

        self._header = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        header_font = self._header.font()
        header_font.setBold(True)
        self._header.setFont(header_font)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._header)
        layout.addWidget(self._scroll, 1)
        self.setMinimumWidth(320)

        document.changed.connect(self._on_document_changed)
        # a new memory budget or a built element mesh: the estimates, the node's issues and the override follow
        document.issues_invalidated.connect(partial(self._schedule, False))
        document.node_selected.connect(self._on_node_selected)
        self._schedule(rebuild=True)

    # ---- public ----
    def set_mesh_store(self, store):
        """Element mesh previews (mesh_preview.ElementMeshStore): the element mesh forms' Build mesh group."""
        self._mesh_store = store
        store.changed.connect(self._on_mesh_store_changed)

    def _on_mesh_store_changed(self, mesh_name):
        if self._node_path == ('mesh', mesh_name):
            self._schedule(rebuild=False)

    def rebuild(self):
        """Recreate the form of document.current_node (old editors are signal-blocked before deletion)."""
        path = self._current_path()
        scroll_bar = self._scroll.verticalScrollBar()
        scroll_value = scroll_bar.value() if path == self._node_path else 0
        self.hover_entities.emit([], False)   # the old form's pickers are signal-blocked before they could
        self._discard_form()
        self._node_path = path
        self._contexts, self._refreshers, self._issues_label = [], [], None
        self._header.setText(_node_title(path))
        form = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(form)
        fills_height = False
        if path is None or not self._document.node_exists(path):
            layout.addWidget(hint_label('Select a node in the model tree.'))
        else:
            fills_height = bool(self._build_node(path, layout))
            self._issues_label = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
            layout.addWidget(self._issues_label)
            self._update_issues()
        if not fills_height:
            layout.addStretch(1)
        for picker in form.findChildren(SelectionPicker):
            picker.entities_hovered.connect(self.hover_entities)
        self._scroll.setWidget(form)
        if scroll_value:
            QtCore.QTimer.singleShot(0, lambda: scroll_bar.setValue(scroll_value))

    def refresh(self):
        """Update checks, visibility, evaluated values and issues of the current form without recreating it."""
        path = self._current_path()
        if path is None or path != self._node_path or not self._document.node_exists(path):
            self.rebuild()
            return
        for ctx in self._contexts:
            ctx.update_from_document()
        try:
            for refresher in self._refreshers:
                refresher()
        except KeyError:   # a node the form addresses by name is gone
            self.rebuild()
            return
        self._update_issues()

    # ---- scheduling ----
    def _on_document_changed(self, section, origin):
        """Refresh in place (refresh() rebuilds when the node changed); rebuild on 'all' or, for an external edit,
        on the model / parameters forms, which list spec contents."""
        path = self._current_path()
        self._schedule(rebuild=section == 'all' or (origin is not self and path in _LIST_BACKED_NODES)
                       or (bool(path) and path[0] == 'derived_plot')   # its curve list follows every edit
                       or (origin is not self and bool(path) and path[0] == 'mesh'))   # its Used by list

    def _on_node_selected(self, _path):
        self._schedule(rebuild=True)

    def _schedule(self, rebuild):
        """Coalesce rebuild / refresh requests into one deferred call (never rebuild inside a signal handler)."""
        if rebuild:
            self._pending_rebuild = True
        else:
            self._pending_refresh = True
        if not self._timer_armed:
            self._timer_armed = True
            QtCore.QTimer.singleShot(0, self._run_pending)

    def _run_pending(self):
        rebuild, refresh = self._pending_rebuild, self._pending_refresh
        self._timer_armed = self._pending_rebuild = self._pending_refresh = False
        if rebuild:
            self.rebuild()
        elif refresh:
            self.refresh()

    def _current_path(self):
        current = self._document.current_node
        return tuple(current) if current is not None else None

    def _discard_form(self):
        """Block every signal of the current form, then detach and delete it later (blocking first: detaching
        reparents it, and the focus-out of a half-typed editor would otherwise commit onto the changed model)."""
        old_form = self._scroll.widget()
        if old_form is None:
            return
        old_form.blockSignals(True)
        for child in old_form.findChildren(QtCore.QObject):
            child.blockSignals(True)
        self._scroll.takeWidget()
        old_form.hide()
        old_form.deleteLater()

    def _update_issues(self):
        if self._issues_label is None:
            return
        issues = [issue for issue in self._document.issues() if issue_node_path(issue) == self._node_path]
        self._issues_label.setVisible(bool(issues))
        self._issues_label.setText('<br>'.join(
            f'<span style="color:{_LEVEL_COLORS.get(issue.level, ERROR_COLOR)}">'
            f'<b>{html.escape(issue.level.capitalize())}:</b></span> {html.escape(issue.message)}'
            for issue in issues))

    # ---- edit plumbing ----
    def _report(self, message):
        self.status_message.emit(message)

    def _commit(self, section, apply, label, rebuild=False):
        """One undoable document.mutate(origin=self); a refused edit is reported and the form rebuilt."""
        try:
            changed = self._document.mutate(section, apply, label=label, origin=self)
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report(f'{label}: {error_message(exc)}')
            self._schedule(rebuild=True)
            return False
        if changed and rebuild:
            self._schedule(rebuild=True)
        return changed

    def _document_op(self, operation, label):
        """Run a document node operation; True, or False after reporting a refused edit."""
        try:
            operation()
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report(f'{label}: {error_message(exc)}')
            self._schedule(rebuild=True)
            return False
        return True

    def _context(self, **options):
        """FormContext refreshed with the form (options: expression_names, exclude_names)."""
        ctx = FormContext(self._document, **options)
        self._contexts.append(ctx)
        return ctx

    def _add_name_row(self, form, path):
        name_edit = NameEdit(path[-1])
        name_edit.value_committed.connect(_slot(self._rename, path))
        form.addRow('Name', name_edit)

    def _rename(self, path, new_name):
        if new_name == path[-1]:
            return
        if not self._document_op(lambda: self._document.rename_node(path, new_name), f'Rename {path[-1]}'):
            return
        new_path = path[:-1] + (new_name,)
        if self._current_path() != new_path and self._document.node_exists(new_path):
            self._document.select(new_path)

    def _set_enabled(self, path, checked):
        self._document_op(lambda: self._document.set_enabled(path, bool(checked)), f'Enable {path[-1]}')

    def _enabled_checkbox(self, path, enabled_of):
        """'Enabled' checkbox of a feature / coupling; enabled_of() reads the stored flag (also on refresh)."""
        checkbox = QtWidgets.QCheckBox('Enabled')
        checkbox.setToolTip(rich_tooltip(_ENABLED_TIP))
        checkbox.setChecked(enabled_of() is True)
        checkbox.clicked.connect(_slot(self._set_enabled, path))
        self._refreshers.append(lambda: checkbox.setChecked(enabled_of() is True))
        return checkbox

    def _expression_edit(self, param, value, ctx, on_commit, placeholder=''):
        """ExpressionEdit committing to on_commit(value), its check re-run on every refresh; placeholder: its grey text
        while empty (else the Param's own)."""
        editor = ExpressionEdit(param, value, ctx)
        if placeholder:
            editor.setPlaceholderText(placeholder)
        editor.value_committed.connect(on_commit)
        self._refreshers.append(editor.refresh_check)
        return editor

    def _add_unknown_keys(self, layout, params, values, what, section, mapping_of):
        """Group of stored keys that `params` does not declare, each with a Remove button; mapping_of(spec) looks
        the owning dict up by name inside the mutate."""
        known = {param.name for param in params}
        unknown_keys = [key for key in values if key not in known] if isinstance(values, dict) else []
        if not unknown_keys:
            return
        box = QtWidgets.QGroupBox(f'Unknown {what}s')
        box_form = growing_form(box)
        box_form.addRow(hint_label(f'{what.capitalize()}s this type does not know, for example from an older model '
                                   'file. Remove them: until then the model check reports an error.'))
        for key in unknown_keys:
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            value_label = wrapped_label(value_text(values[key]), QtCore.Qt.TextFormat.PlainText)
            row_layout.addWidget(value_label, 1)
            row_layout.addWidget(_remove_button(partial(self._remove_stored_key, section, mapping_of, key, what)))
            box_form.addRow(str(key), row)
        layout.addWidget(box)

    def _remove_stored_key(self, section, mapping_of, key, what):
        def apply(spec):
            mapping_of(spec).pop(key, None)
        self._commit(section, apply, f'Remove {what} {key}', rebuild=True)

    def _add_param_group(self, layout, title, params, ctx, section, mapping_of, label_prefix, what=None,
                         rebuild_keys=(), disabled_choices=None):
        """Titled ParamForm over the dict mapping_of(spec) (looked up by name on each commit / refresh); with
        `what`, also the group of stored keys `params` does not declare; an edit of a rebuild_keys param rebuilds;
        disabled_choices {param name: {choice: reason}} greys choices out."""
        values = mapping_of(self._document.spec)
        if params:
            key_labels = {param.name: param.label or param.name for param in params}   # Undo texts: the form labels
            param_form = ParamForm(params, values, ctx, partial(self._set_item, section, mapping_of, label_prefix,
                                                                rebuild_keys=rebuild_keys, key_labels=key_labels),
                                   disabled_choices=disabled_choices)
            layout.addWidget(_group(title, param_form))
            self._refreshers.append(lambda: param_form.refresh(mapping_of(self._document.spec)))
        if what is not None:
            self._add_unknown_keys(layout, params, values, what, section, mapping_of)

    def _type_adder_row(self, title_text, type_info, operation):
        """Row of a coupling / solver type to add: the title, an Add button running the document operation (Undo text
        'Add <type label>') and the type's summary (else description) below."""
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QGridLayout(row)
        row_layout.setContentsMargins(0, 6, 0, 0)
        title = QtWidgets.QLabel(title_text)
        title.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        add_button = QtWidgets.QPushButton('Add')
        _on_click(add_button, partial(self._document_op, operation, f'Add {type_info.label}'))
        row_layout.addWidget(title, 0, 0)
        row_layout.addWidget(add_button, 0, 1, QtCore.Qt.AlignmentFlag.AlignTop)
        summary = type_info.summary or type_info.description
        if summary:
            row_layout.addWidget(hint_label(summary), 1, 0, 1, 2)
        row_layout.setColumnStretch(0, 1)
        return row

    def _add_summary(self, layout, type_info):
        """Grey GUI summary of a physics / feature / coupling / study type (its description when it has none)."""
        text = type_info.summary or type_info.description
        if text:
            layout.addWidget(hint_label(text))

    def _add_technical_details(self, layout, details_key, type_info):
        """Collapsed 'Technical details' group with the full description (only when a summary is shown instead);
        its open state is remembered per details_key for the session."""
        if not (type_info.summary and type_info.description):
            return
        group_widget, body = _collapsible_group('Technical details', details_key in self._expanded_details,
                                                _slot(self._set_details_expanded, details_key))
        details = hint_label(type_info.description)
        details.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        QtWidgets.QVBoxLayout(body).addWidget(details)
        layout.addWidget(group_widget)

    def _set_details_expanded(self, details_key, expanded):
        if expanded:
            self._expanded_details.add(details_key)
        else:
            self._expanded_details.discard(details_key)

    def _set_item(self, section, mapping_of, label_prefix, key, value, rebuild_keys=(), key_labels=None):
        """Store value under key; the Undo text names the form label of key (key_labels), else the key."""
        def apply(spec):
            mapping_of(spec)[key] = value
        key_text = (key_labels or {}).get(key, key)
        self._commit(section, apply, f'Set {label_prefix}: {key_text}', rebuild=key in rebuild_keys)

    # ---- builders: (path, layout) -> True when the form fills the height itself ----
    def _build_node(self, path, layout):
        builders = {
            'model': self._build_model, 'parameters': self._build_parameters, 'geometry': self._build_geometry,
            'selections': self._build_selections_root, 'selection': self._build_selection,
            'materials': self._build_materials_root, 'material': self._build_material,
            'physics': self._build_physics, 'feature': self._build_feature,
            'couplings': self._build_couplings_root, 'coupling': self._build_coupling,
            'meshes': self._build_meshes_root, 'mesh': self._build_mesh,
            'solvers': self._build_solvers_root, 'solver': self._build_solver,
            'study': self._build_study, 'estimation': self._build_estimation, 'results': self._build_results_root,
            'derived_values': self._build_derived_values_root, 'derived': self._build_derived,
            'analytic_curves': self._build_analytic_curves_root, 'curve': self._build_curve,
            'derived_curve': self._build_derived_curve, 'derived_curves': self._build_derived_curves_root,
            'derived_plot': self._build_derived_plot,
            'computed_results': self._build_computed_results,
        }
        builder = builders.get(path[0])
        if builder is None:
            layout.addWidget(hint_label(f'No settings for {path}.'))
            return False
        return builder(path, layout)

    def _build_model(self, path, layout):
        spec = self._document.spec
        form = _form_layout(layout)
        title_edit = CommitLineEdit(str(spec.title))
        title_edit.value_committed.connect(self._set_title)
        form.addRow(tip_label('Title', 'Free-text name of the model. It does not affect the simulation.'), title_edit)
        description_edit = MarkdownTextEdit(spec.description or '', 'What the model shows and how to read its results')
        description_edit.setToolTip('Free text saved with the model, shown formatted as Markdown (headings, **bold**, '
                                    'lists, tables). Double-click to edit. It does not affect the simulation.')
        description_edit.value_committed.connect(self._set_description)
        form.addRow('Description', description_edit)
        counts = ((len(spec.parameters), 'parameter'), (len(spec.geometry), 'geometry object'),
                  (len(spec.selections), 'selection'), (len(spec.materials), 'material'),
                  (len(spec.physics), 'physics'), (len(spec.couplings), 'coupling'),
                  (len(spec.derived_values), 'derived value'))
        layout.addWidget(hint_label(', '.join(f"{count} {noun}{'' if count == 1 or noun == 'physics' else 's'}"
                                              for count, noun in counts)))

    def _build_parameters(self, path, layout):
        spec = self._document.spec
        table = QtWidgets.QTableWidget(len(spec.parameters), 4)
        table.setHorizontalHeaderLabels(['Name', 'Expression', 'Value', 'Description'])
        for column, tip in enumerate(_PARAMETER_COLUMN_TIPS):
            table.horizontalHeaderItem(column).setToolTip(rich_tooltip(tip))
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        for row, parameter in enumerate(spec.parameters):
            name_item = QtWidgets.QTableWidgetItem(str(parameter.name))
            name_item.setData(QtCore.Qt.ItemDataRole.UserRole, parameter.name)
            table.setItem(row, 0, name_item)
            table.setItem(row, 1, QtWidgets.QTableWidgetItem(value_text(parameter.expression)))
            value_item = QtWidgets.QTableWidgetItem()
            value_item.setFlags(value_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, 2, value_item)
            table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(parameter.description)))
        self._update_parameter_values(table)
        table.resizeColumnsToContents()
        table.itemChanged.connect(_slot(self._on_parameter_item_changed, table))
        self._refreshers.append(partial(self._update_parameter_values, table))
        layout.addWidget(table, 1)

        add_button = QtWidgets.QPushButton('Add parameter')
        _on_click(add_button, lambda: self._document_op(self._document.add_parameter, 'Add parameter'))
        remove_button = QtWidgets.QPushButton('Remove selected')
        _on_click(remove_button, partial(self._remove_parameters, table))
        layout.addLayout(_button_row(add_button, remove_button))
        expression_hint = hint_label(
            'Double-click a cell to edit it.\n\n'
            'A value can be a number or an expression of other parameters, units such as nm or fs, physical '
            'constants and functions such as sine or square root. Hover over this text for the full list.')
        expression_hint.setToolTip(rich_tooltip(
            'Constants and units:\n' + '\n'.join(f'- {name}: {meaning}'
                                                 for name, meaning in CONSTANT_DESCRIPTIONS.items()),
            'Functions:\n' + '\n'.join(f'- {FUNCTION_DESCRIPTIONS[name]}' for name in sorted(FUNCTION_DESCRIPTIONS)),
            'Complex numbers: write the imaginary unit as 1j (for example 2 + 3j). Steps inside an expression may be '
            'complex, but the value itself must be real: take re(...), im(...), abs(...) or arg(...) of it.'))
        layout.addWidget(expression_hint)
        return True

    def _build_geometry(self, path, layout):
        if len(path) == 1:
            self._build_domain(layout)
        else:
            self._build_geometry_object(path, layout)

    def _build_domain(self, layout):
        ctx = self._context()
        size_form = ParamForm(_DOMAIN_PARAMS, self._domain_values(), ctx, self._set_domain_size)
        layout.addWidget(_group('Domain size', size_form))
        self._refreshers.append(lambda: size_form.refresh(self._domain_values()))
        layout.addWidget(hint_label('Add geometry objects by drawing them on the canvas, or right-click Geometry in '
                                    'the model tree.'))

    def _build_geometry_object(self, path, layout):
        name = path[1]
        spec = self._document.spec
        geometry_object = spec.geometry_object(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        kind = GEOMETRY_KINDS.get(geometry_object.kind)
        form.addRow('Kind', QtWidgets.QLabel(kind.label if kind is not None else str(geometry_object.kind)))
        if kind is None:
            layout.addWidget(error_label(f'Unknown geometry kind {geometry_object.kind!r}; valid: '
                                         + ', '.join(GEOMETRY_KINDS)))
            return
        non_domain = {other.name for other in spec.geometry
                      if other.kind not in GEOMETRY_KINDS or GEOMETRY_KINDS[other.kind].entity_kind != 'domain'}
        object_params = geometry_object.params if isinstance(geometry_object.params, dict) else {}
        shown_params = tuple(param for param in kind.params   # 2D models: z params only while set (to clear them)
                             if spec.is_3d or param.name not in Z_PARAM_NAMES
                             or object_params.get(param.name) is not None)
        axis = object_params.get('axis') if spec.is_3d and geometry_object.kind in PRISM_KINDS else None
        self._add_param_group(layout, 'Parameters', _axis_params(shown_params, axis),
                              self._context(exclude_names={name} | non_domain), 'geometry',
                              lambda spec: spec.geometry_object(name).params, name, rebuild_keys=('axis',))
        if axis in ('x', 'y'):
            first, second = plane_axes(axis)
            layout.addWidget(hint_label(f'Extruded along {axis}: the shape is drawn in the {first}-{second} plane '
                                        '(the labels above name those axes). Edit it here; the canvas shows it but '
                                        'cannot drag it.'))
        elif geometry_object.kind in DRAGGABLE_KINDS:   # not composites, not the 3D box / cylinder / sphere
            layout.addWidget(hint_label('You can also drag the object on the canvas while it is selected here. '
                                        'Objects placed with expressions cannot be dragged.'))

    def _build_selections_root(self, path, layout):
        layout.addWidget(hint_label('A selection is a named group of areas, edges, points or lines. Sources, '
                                    'materials and results can all use the same selection, so a change in one place '
                                    'updates them all.'))
        buttons = []
        for kind in SELECTION_KINDS:
            button = QtWidgets.QPushButton(f'Add {kind} selection')
            _on_click(button, partial(self._add_selection, kind))
            buttons.append(button)
        layout.addLayout(_button_row(*buttons))

    def _build_selection(self, path, layout):
        name = path[1]
        spec = self._document.spec
        selection = spec.selection(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        kind_texts = dict(SELECTION_KIND_LABELS)
        kind_combo = ValueComboBox([(kind, kind_texts.get(kind, kind)) for kind in SELECTION_KINDS], selection.kind,
                                   _SELECTION_KIND_TIP)
        kind_combo.value_committed.connect(_slot(self._set_selection_kind, name))
        form.addRow(tip_label('Kind', _SELECTION_KIND_TIP), kind_combo)
        if selection.kind not in SELECTION_KINDS:
            layout.addWidget(error_label(f'Unknown selection kind {selection.kind!r}; choose one above.'))
            return
        if selection.kind == 'interface':
            side_combo = ValueComboBox(list(SELECTION_SIDE_LABELS), selection.side, _SELECTION_SIDE_TIP)
            side_combo.value_committed.connect(_slot(self._set_selection_side, name))
            form.addRow(tip_label('Side', _SELECTION_SIDE_TIP), side_combo)
        picker = SelectionPicker(spec, selection.kind, selection.entities,
                                 _slot(self._set_selection_entities, name), exclude=(name,))
        layout.addWidget(_group('Entities', picker))
        self._refreshers.append(lambda: picker.set_selected(self._document.spec.selection(name).entities))

    def _build_physics(self, path, layout):
        name = path[1]
        physics = self._document.spec.physics_by_name(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            physics_type = self._registry.physics_type(physics.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(physics.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(physics_type.label))
        form.addRow(tip_label('Mesh', _PHYSICS_MESH_TIP), self._physics_mesh_row(name))
        every = IntSpinBox(1, _MAX_EVERY, physics.every, help_text=_PHYSICS_EVERY_TIP)
        every.value_committed.connect(_slot(self._set_physics_every, name))
        self._refreshers.append(lambda: every.refresh_value(self._document.spec.physics_by_name(name).every))
        form.addRow(tip_label('Step every [time steps]', _PHYSICS_EVERY_TIP), every)
        self._add_summary(layout, physics_type)
        study_labels = [self._study_label(study_name) for study_name in physics_type.supported_studies]
        layout.addWidget(hint_label('Works with the study types: ' + (', '.join(study_labels) or 'none') + '.'))
        self._add_param_group(layout, 'Settings', self._shown_physics_settings(physics, physics_type),
                              self._context(), 'physics', lambda spec: spec.physics_by_name(name).settings, name,
                              what='setting')
        self._add_solver_group(layout, name, physics_type)
        self._add_technical_details(layout, f'physics:{physics_type.name}', physics_type)

    def _shown_physics_settings(self, physics, physics_type):
        """node_forms.shown_physics_settings of the current spec."""
        return shown_physics_settings(self._document.spec, physics, physics_type)

    def _physics_mesh_row(self, physics_name):
        """Mesh combo of a physics (the model's meshes, then 'New mesh for this physics') beside a swatch in the
        chosen mesh's colour; both follow edits made elsewhere."""
        spec = self._document.spec
        entries = [(mesh.name,
                    f'{mesh.name}  ({mesh_summary_text(mesh, self._document.mesh_estimate(mesh.name)[0])})')
                   for mesh in spec.meshes]
        entries.append((_NEW_MESH_ENTRY, NEW_MESH_LABEL))
        tips = {_NEW_MESH_ENTRY: NEW_MESH_TIP}
        combo = ValueComboBox(entries, self._physics_mesh_value(physics_name), _PHYSICS_MESH_TIP, item_tips=tips)
        combo.value_committed.connect(_slot(self._set_physics_mesh, physics_name))
        swatch = QtWidgets.QLabel()
        swatch.setTextFormat(QtCore.Qt.TextFormat.RichText)

        def refresh():
            value = self._physics_mesh_value(physics_name)
            combo.set_value(value)
            swatch.setText(mesh_swatch_html(mesh_color(self._document.spec, value)))
        refresh()
        self._refreshers.append(refresh)
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(swatch)
        row_layout.addWidget(combo, 1)
        return row

    def _physics_mesh_value(self, physics_name):
        """Name of the mesh the physics runs on; its stored (unknown) name when that does not resolve."""
        spec = self._document.spec
        return physics_mesh_name(spec, physics_name) or spec.physics_by_name(physics_name).mesh

    def _set_physics_mesh(self, physics_name, value):
        if value == _NEW_MESH_ENTRY:
            self._document_op(lambda: self._document.add_mesh(TENSOR_MESH, physics_name),
                              f'New mesh for {physics_name}')
            return
        if self._document_op(lambda: self._document.set_physics_mesh(physics_name, value), f'Set {physics_name} mesh'):
            self._schedule(rebuild=True)   # triangle-only settings follow the mesh kind

    def _add_solver_group(self, layout, physics_name, physics_type):
        """'Solver' group: one combo per role the physics uses in the current study (Automatic, then the solver nodes
        filling that role; misfits disabled with the reason); none for a type without solver roles."""
        if not physics_type.solver_roles:
            return
        spec = self._document.spec
        box = QtWidgets.QGroupBox('Solver')
        form = growing_form(box)
        for role, solver_role in solver_roles_in_study(spec, physics_type):
            entries, tips, disabled = solver_entries(self._registry, spec, physics_type, role, solver_role,
                                                     solver_grid(spec, spec.physics_by_name(physics_name)))
            combo = ValueComboBox(entries, self._assigned_solver(physics_name, role),
                                  SOLVER_COMBO_TIP.format(role=SOLVER_ROLES[role].lower()), item_tips=tips,
                                  disabled=disabled)
            combo.value_committed.connect(partial(self._set_physics_solver, physics_name, role))
            self._refreshers.append(lambda combo=combo, role=role:
                                    combo.set_value(self._assigned_solver(physics_name, role)))
            form.addRow(tip_label(SOLVER_ROLES[role], SOLVER_ROLE_TIP.format(role=SOLVER_ROLES[role].lower())),
                        combo)
        if form.rowCount() == 0:
            form.addRow(hint_label(NO_SOLVER_TO_CHOOSE))
        layout.addWidget(box)

    def _assigned_solver(self, physics_name, role):
        """Solver node assigned to a role of a physics (None = Automatic)."""
        return assigned_solver(self._document.spec, physics_name, role)

    def _set_physics_solver(self, physics_name, role, solver_name):
        self._document_op(lambda: self._document.set_physics_solver(physics_name, role, solver_name),
                          f'Set {physics_name} solver')

    def _study_label(self, study_name):
        """Label of a registered study type, else its name."""
        try:
            return self._registry.study_type(study_name).label
        except KeyError:
            return str(study_name)

    def _build_feature(self, path, layout):
        physics_name, feature_name = path[1], path[2]
        spec = self._document.spec
        physics = spec.physics_by_name(physics_name)
        feature = physics.feature(feature_name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            physics_type = self._registry.physics_type(physics.type)
            feature_type = physics_type.feature_type(feature.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(feature.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        space = instance_space(physics_type, fill_defaults(physics_type.settings, physics.settings), spec.is_3d)
        form.addRow('Type', QtWidgets.QLabel(f"{feature_type.label}  ({feature_type.category.replace('_', ' ')})"))
        form.addRow('', self._enabled_checkbox(
            path, lambda: self._document.spec.physics_by_name(physics_name).feature(feature_name).enabled))
        self._add_summary(layout, feature_type)
        if feature_precision_note(feature_type):
            layout.addWidget(hint_label(feature_precision_note(feature_type)))
        self._add_param_group(layout, 'Parameters', _feature_params(physics, feature_type, space), self._context(),
                              'physics',
                              lambda spec: spec.physics_by_name(physics_name).feature(feature_name).params,
                              feature_name, what='parameter')
        if feature_type.selection_kind is not None:
            picker = SelectionPicker(spec, feature_type.selection_kind, feature.selection,
                                     _slot(self._set_feature_selection, physics_name, feature_name),
                                     allow_outer_faces=feature_type.allow_outer_faces,
                                     allow_interior=feature_type.allow_interior,
                                     object_kinds=feature_type.object_kinds,
                                     max_entities=feature_type.max_entities)
            layout.addWidget(_group('Selection', hint_label(_selection_hint(feature_type)), picker))
            self._refreshers.append(lambda: picker.set_selected(
                self._document.spec.physics_by_name(physics_name).feature(feature_name).selection))
        self._add_technical_details(layout, f'feature:{physics.type}:{feature_type.name}', feature_type)

    def _build_couplings_root(self, path, layout):
        """Intro, then one row (label, summary, Add button) per coupling type and physics pair that fits the model."""
        spec = self._document.spec
        layout.addWidget(hint_label(_COUPLINGS_INTRO))
        candidates = coupling_candidates(spec, self._registry)
        for coupling_type, pairs in candidates:
            for source, target in pairs:
                layout.addWidget(self._type_adder_row(
                    f'{coupling_type.label}  ({source} → {target})', coupling_type,
                    partial(self._document.add_coupling, coupling_type.name, source, target)))
        if candidates:
            return
        if not spec.physics:
            layout.addWidget(hint_label('A coupling needs two physics, such as a wave physics and a heat physics. Add '
                                        'them first: right-click Model in the model tree and choose Add physics.'))
        elif len(spec.physics) == 1:
            layout.addWidget(hint_label('A coupling needs two physics, such as a wave physics and a heat physics. Add '
                                        'a second physics first: right-click Model in the model tree and choose Add '
                                        'physics.'))
        else:
            layout.addWidget(hint_label('None of the couplings fits the physics in this model.'))

    def _build_coupling(self, path, layout):
        name = path[1]
        spec = self._document.spec
        coupling = spec.coupling(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            coupling_type = self._registry.coupling_type(coupling.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(coupling.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(coupling_type.label))
        for role, row_label in (('source', 'Source'), ('target', 'Target')):
            combo = ValueComboBox(self._physics_entries(spec, coupling_type, role), getattr(coupling, role),
                                  _COUPLING_ROLE_TIPS[role])
            combo.value_committed.connect(_slot(self._set_coupling_attribute, name, role))
            self._refreshers.append(lambda combo=combo, role=role:   # entries stay (a physics change rebuilds)
                                    combo.set_value(getattr(self._document.spec.coupling(name), role)))
            form.addRow(tip_label(row_label, _COUPLING_ROLE_TIPS[role]), combo)
        if several_meshes(spec):
            meshes_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)

            def refresh_meshes():
                current = self._document.spec
                meshes_label.setText(coupling_mesh_text(current, self._registry, current.coupling(name)) or '–')
            refresh_meshes()
            self._refreshers.append(refresh_meshes)
            form.addRow(tip_label('Meshes', 'Meshes of the source and the target physics. Across two meshes the '
                                             'coupling carries its field (interpolated) or its source density '
                                             '(conservative: the total is kept) from one mesh to the other.'),
                        meshes_label)
        every = IntSpinBox(0, _MAX_EVERY, coupling.every, special_text='Automatic', help_text=_COUPLING_EVERY_TIP)
        every.value_committed.connect(_slot(self._set_coupling_attribute, name, 'every'))
        self._refreshers.append(lambda: every.refresh_value(self._document.spec.coupling(name).every))
        form.addRow(tip_label('Transfer every [time steps]', _COUPLING_EVERY_TIP), every)
        form.addRow('', self._enabled_checkbox(path, lambda: self._document.spec.coupling(name).enabled))
        self._add_summary(layout, coupling_type)
        self._add_param_group(layout, 'Parameters', self._coupling_params(spec, coupling, coupling_type),
                              self._context(expression_names=('value',)), 'couplings',
                              lambda spec: spec.coupling(name).params, name, what='parameter')
        self._add_technical_details(layout, f'coupling:{coupling_type.name}', coupling_type)

    def _physics_type_named(self, spec, physics_name):
        """Registered PhysicsType of the physics called physics_name, or None."""
        try:
            return self._registry.physics_type(spec.physics_by_name(physics_name).type)
        except KeyError:
            return None

    def _coupling_params(self, spec, coupling, coupling_type):
        return coupling_params(self._registry, spec, coupling, coupling_type)

    def _physics_entries(self, spec, coupling_type, role):
        """(name, label) of the physics in the spec whose type the coupling type accepts in `role`."""
        entries = []
        for physics in spec.physics:
            if not coupling_type_accepts(coupling_type, role, physics.type):
                continue
            try:
                type_label = self._registry.physics_type(physics.type).label
            except KeyError:
                type_label = str(physics.type)
            entries.append((physics.name, f'{physics.name}  ({type_label})'))
        return entries

    def _build_solvers_root(self, path, layout):
        """solver_defaults (backend), the solver each physics role uses now, and one Add row per fitting type."""
        spec = self._document.spec
        layout.addWidget(hint_label(_SOLVERS_INTRO))
        defaults_form = ParamForm(SOLVER_DEFAULT_PARAMS, solver_default_values(spec), self._context(),
                                  self._set_solver_default)
        layout.addWidget(_group('Defaults', defaults_form))
        self._refreshers.append(lambda: defaults_form.refresh(solver_default_values(self._document.spec)))
        layout.addWidget(_group('In use', hint_label(solver_in_use_text(self._registry, spec))))
        flow_button = QtWidgets.QPushButton('Show solve flow…')
        flow_button.setToolTip(rich_tooltip(SOLVE_FLOW_TIP))
        _on_click(flow_button, lambda: show_solve_flow(self._document, self))
        flow_row = QtWidgets.QHBoxLayout()
        flow_row.addWidget(flow_button)
        flow_row.addStretch(1)
        layout.addLayout(flow_row)
        add_box = QtWidgets.QGroupBox('Add a solver')
        add_layout = QtWidgets.QVBoxLayout(add_box)
        fitting = [(role, solver_type) for role, solver_type, reason in solver_candidates(spec, self._registry)
                   if not reason]
        for role, solver_type in fitting:
            add_layout.addWidget(self._type_adder_row(
                f'{solver_type.label}  ({SOLVER_ROLES[role].lower()})', solver_type,
                partial(self._document.add_solver, solver_type.name)))
        if not fitting:
            add_layout.addWidget(hint_label('No solver type fits the physics of this model in the current study.'))
        layout.addWidget(add_box)

    def _build_solver(self, path, layout):
        name = path[1]
        solver = self._document.spec.solver(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            solver_type = self._registry.solver_type(solver.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(solver.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(solver_type.label))
        used_by = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        used_by.setToolTip(rich_tooltip(SOLVER_USED_BY_TIP))

        def show_users():
            used_by.setText(solver_used_by_text(self._document.spec, name))
        show_users()
        self._refreshers.append(show_users)
        form.addRow('Used by', used_by)
        self._add_summary(layout, solver_type)
        backend = solver_backend(self._document.spec)
        unavailable = (solver_type.unavailable_choices(backend)
                       if solver_type.unavailable_choices is not None and backend in ('gpu', 'cpu') else None)
        self._add_param_group(layout, 'Settings', solver_type.params, self._context(), 'solvers',
                              lambda spec: spec.solver(name).settings, name, what='setting',
                              disabled_choices=unavailable)
        self._add_technical_details(layout, f'solver:{solver_type.name}', solver_type)

    def _build_study(self, path, layout):
        spec = self._document.spec
        study = spec.study
        form = _form_layout(layout)
        study_types = self._registry.study_types()
        type_combo = ValueComboBox([(study_type.name, study_type.label) for study_type in study_types], study.type, STUDY_TYPE_TIP,
                                   item_tips={study_type.name: study_type.summary or study_type.description
                                              for study_type in study_types})
        type_combo.value_committed.connect(self._set_study_type)
        form.addRow('Study type', type_combo)
        try:
            study_type = self._registry.study_type(study.type)
        except KeyError as exc:
            study_type = None
            layout.addWidget(error_label(error_message(exc)))
        else:
            self._add_summary(layout, study_type)
            self._add_param_group(layout, 'Settings', study_type.params, self._context(), 'study',
                                  lambda spec: spec.study.settings, 'study', what='setting')
        self._add_stored_fields(layout, spec)
        if stored_cuts_shown(spec):   # 2D: shown only while set, to clear them
            self._add_stored_cuts(layout, spec)
        self._add_sweep(layout, spec)
        self._add_adaptation(layout, spec)
        self._add_estimation_group(layout, spec)
        if study_type is not None:
            self._add_technical_details(layout, f'study:{study_type.name}', study_type)

    def _add_stored_fields(self, layout, spec):
        stored = CheckList(stored_field_entries(spec, self._registry), spec.study.stored_fields)
        stored.value_committed.connect(self._set_stored_fields)
        self._refreshers.append(lambda: stored.set_value(self._document.spec.study.stored_fields))
        layout.addWidget(_group('Stored fields', hint_label(STORED_FIELDS_HINT), stored))

    def _add_stored_cuts(self, layout, spec):
        cuts_editor = StoredCutsEdit(_STORED_CUTS, spec.study.stored_cuts, self._context())
        cuts_editor.value_committed.connect(self._set_stored_cuts)
        self._refreshers.append(lambda: (cuts_editor.set_value(self._document.spec.study.stored_cuts),
                                         cuts_editor.refresh_check()))
        box = QtWidgets.QGroupBox('Stored cut planes')
        form = growing_form(box)
        form.addRow(hint_label(stored_cuts_hint(spec)))
        form.addRow(param_row_label(_STORED_CUTS), cuts_editor)
        layout.addWidget(box)

    def _add_sweep(self, layout, spec):
        sweep = spec.study.sweep
        box = QtWidgets.QGroupBox('Parameter sweep')
        box.setCheckable(True)
        box.setChecked(sweep is not None)
        box.clicked.connect(self._set_sweep_enabled)
        form = growing_form(box)
        if sweep is None:
            hint, enabled = sweep_off_hint(spec)   # the estimation group's refresher rebuilds the form on a change
            form.addRow(hint_label(hint))
            box.setEnabled(enabled)
        else:
            parameter_combo = ValueComboBox([(parameter.name, parameter.name) for parameter in spec.parameters],
                                            sweep.parameter)
            parameter_combo.value_committed.connect(_slot(self._set_sweep_attribute, 'parameter'))
            form.addRow('Parameter', parameter_combo)
            ctx = self._context()
            range_form = ParamForm(_SWEEP_FORM_PARAMS, _sweep_form_values(sweep), ctx, self._set_sweep_attribute)
            form.addRow(range_form)
            preview = hint_label('')
            form.addRow(preview)

            def refresh_range():
                current = self._document.spec.study.sweep
                if current is None:
                    return
                for param in _SWEEP_FORM_PARAMS:
                    if param.name != 'spacing':
                        range_form.set_row_enabled(param.name, sweep_row_enabled(current, param.name))
                range_form.refresh(_sweep_form_values(current))
                preview.setText(_sweep_preview(current, ctx.parameters))
            refresh_range()
            self._refreshers.append(refresh_range)
            keep_check = QtWidgets.QCheckBox(SWEEP_KEEP_FIELDS_LABEL)
            keep_check.setChecked(bool(sweep.keep_fields))
            keep_check.setToolTip(rich_tooltip(SWEEP_KEEP_FIELDS_TIP))
            keep_check.clicked.connect(_slot(self._set_sweep_attribute, 'keep_fields'))
            form.addRow('', keep_check)
            reuse_check = QtWidgets.QCheckBox(SWEEP_REUSE_BUILD_LABEL)
            reuse_check.setChecked(bool(sweep.reuse_build))
            reuse_check.setToolTip(rich_tooltip(SWEEP_REUSE_BUILD_TIP))
            reuse_check.clicked.connect(_slot(self._set_sweep_attribute, 'reuse_build'))
            form.addRow('', reuse_check)
        layout.addWidget(box)

    def _add_adaptation(self, layout, spec):
        """'Mesh refinement' group of StudySpec.adaptation (S7.7): off, disabled where validation would refuse it (a
        refresher follows study-setting edits); on, one row per AdaptationSpec field."""
        adaptation = spec.study.adaptation
        box = QtWidgets.QGroupBox('Mesh refinement')
        box.setCheckable(True)
        box.setChecked(adaptation is not None)
        box.setToolTip(rich_tooltip(_ADAPTATION_TIP))
        box.clicked.connect(self._set_adaptation_enabled)
        form = growing_form(box)
        layout.addWidget(box)
        if adaptation is None:
            hint = hint_label('')

            def refresh_blocker():
                blocker = _adaptation_blocker(self._document.spec, self._registry)
                hint.setText(ADAPTATION_OFF_HINT + (f' {blocker}' if blocker else ''))
                box.setEnabled(not blocker)
            refresh_blocker()
            self._refreshers.append(refresh_blocker)
            form.addRow(hint)
            return

        def row_label(attribute):
            text, tip = _ADAPTATION_ROWS[attribute]
            label = QtWidgets.QLabel(text)
            label.setToolTip(rich_tooltip(tip))
            return label

        def tip(attribute):
            return _ADAPTATION_ROWS[attribute][1]

        method_combo = ValueComboBox([(method, _ADAPTATION_METHOD_LABELS.get(method, method))
                                      for method in ADAPTATION_METHODS], adaptation.method, tip('method'))
        target_combo = ValueComboBox(adaptation_target_entries(spec, adaptation), adaptation.target, tip('target'))
        tolerance_edit = NumberEdit(adaptation.tolerance, tip('tolerance'))
        levels_spin = IntSpinBox(1, ADAPTATION_MAX_LEVELS, adaptation.max_levels, help_text=tip('max_levels'))
        growth_edit = NumberEdit(adaptation.growth, tip('growth'))
        cells_spin = IntSpinBox(0, _MAX_SPIN_INT, adaptation.max_cells, special_text='No limit',
                                help_text=tip('max_cells'))
        cells_spin.setSingleStep(10_000)
        for attribute, editor in (('method', method_combo), ('target', target_combo), ('tolerance', tolerance_edit),
                                  ('max_levels', levels_spin), ('growth', growth_edit)):
            editor.value_committed.connect(_slot(self._set_adaptation_attribute, attribute))
            form.addRow(row_label(attribute), editor)
        used_meshes = adaptation_meshes_shown(spec, adaptation)
        meshes_list = None
        if used_meshes is not None:   # one mesh: shown only while set, to clear it
            meshes_list = CheckList([(name, name, '') for name in used_meshes], adaptation.meshes, tip('meshes'))
            meshes_list.value_committed.connect(_slot(self._set_adaptation_attribute, 'meshes'))
            form.addRow(row_label('meshes'), meshes_list)
        cells_spin.value_committed.connect(_slot(self._set_adaptation_attribute, 'max_cells'))
        form.addRow(row_label('max_cells'), cells_spin)
        delta_check = QtWidgets.QCheckBox(_ADAPTATION_ROWS['delta_s'][0])
        delta_check.setToolTip(rich_tooltip(tip('delta_s')))
        delta_check.setChecked(adaptation.delta_s is not None)
        delta_edit = NumberEdit(_DEFAULT_DELTA_S if adaptation.delta_s is None else adaptation.delta_s, tip('delta_s'))
        delta_edit.setEnabled(adaptation.delta_s is not None)
        delta_check.clicked.connect(lambda checked: self._set_adaptation_attribute(
            'delta_s', _DEFAULT_DELTA_S if checked else None))   # the edit is disabled (and shows it) while off
        delta_edit.value_committed.connect(_slot(self._set_adaptation_attribute, 'delta_s'))
        form.addRow(delta_check, delta_edit)
        checks = {}
        for attribute in ('anisotropic', 'keep_levels'):
            check = QtWidgets.QCheckBox(_ADAPTATION_ROWS[attribute][0])
            check.setToolTip(rich_tooltip(tip(attribute)))
            check.setChecked(getattr(adaptation, attribute) is True)
            check.clicked.connect(_slot(self._set_adaptation_attribute, attribute))
            check.setVisible(attribute != 'anisotropic' or adaptation.method == 'adaptive')   # uniform ignores it
            form.addRow('', check)
            checks[attribute] = check

        def refresh():
            current = _study_adaptation(self._document.spec)
            method_combo.set_value(current.method)
            target_combo.set_value(current.target)
            target_combo.refresh_check()
            for editor, value in ((tolerance_edit, current.tolerance), (growth_edit, current.growth)):
                editor.set_value(value)
                editor.refresh_check()
            levels_spin.refresh_value(current.max_levels)
            cells_spin.refresh_value(current.max_cells)
            delta_check.setChecked(current.delta_s is not None)
            if current.delta_s is not None:
                delta_edit.set_value(current.delta_s)
                delta_edit.refresh_check()
            if meshes_list is not None:
                meshes_list.set_value(current.meshes)
            for attribute, check in checks.items():
                check.setChecked(getattr(current, attribute) is True)
        self._refreshers.append(refresh)

    # ---- current values (read by name) ----
    def _domain_values(self):
        return domain_values(self._document.spec)

    # ---- edits (each looks its node up by name inside the mutate fn) ----
    def _set_title(self, text):
        self._commit('model', lambda spec: setattr(spec, 'title', text), 'Set title')

    def _set_description(self, text):
        self._commit('model', lambda spec: setattr(spec, 'description', text), 'Set description')

    def _update_parameter_values(self, table):
        values = self._document.parameters()
        errors = self._document.evaluation_errors()
        normal_brush = table.palette().brush(QtGui.QPalette.ColorRole.Text)
        error_brush = QtGui.QBrush(QtGui.QColor(ERROR_COLOR))
        table.blockSignals(True)
        try:
            for row in range(table.rowCount()):
                name = table.item(row, 0).data(QtCore.Qt.ItemDataRole.UserRole)
                value_item = table.item(row, 2)
                if name in values:
                    value_item.setText(display_number(values[name]))
                    value_item.setForeground(normal_brush)
                    value_item.setToolTip('')
                else:
                    value_item.setText('error')
                    value_item.setForeground(error_brush)
                    value_item.setToolTip(str(errors.get(name, 'not evaluated')))
        finally:
            table.blockSignals(False)

    def _on_parameter_item_changed(self, table, item):
        name_item = table.item(item.row(), 0)
        if name_item is None or item.column() not in (0, 1, 3):
            return
        name = name_item.data(QtCore.Qt.ItemDataRole.UserRole)
        try:
            edit = parameter_edit(self._registry, name, {0: 'name', 1: 'expression', 3: 'description'}[item.column()],
                                  item.text())
        except ValueError as exc:
            self._report(str(exc))
            self._schedule(rebuild=True)
            return
        if edit is not None:
            section, apply, label = edit
            self._commit(section, apply, label, rebuild=section == 'all')

    def _remove_parameters(self, table):
        rows = {index.row() for index in table.selectionModel().selectedRows()}
        try:
            apply = remove_parameters_edit(table.item(row, 0).data(QtCore.Qt.ItemDataRole.UserRole) for row in rows)
        except ValueError as exc:
            self._report(str(exc))
            return
        self._commit('parameters', apply, 'Remove parameters', rebuild=True)

    def _set_domain_size(self, attribute, value):
        section, apply, label = domain_edit(attribute, value)
        self._commit(section, apply, label, rebuild=section == 'all')   # 'all': outer faces, forms and menus change

    def _add_selection(self, kind):
        self._document_op(lambda: self._document.add_selection(kind), f'Add {kind} selection')

    def _set_selection_kind(self, selection_name, kind):
        self._commit('selections', selection_kind_edit(selection_name, kind), f'Set {selection_name} kind',
                     rebuild=True)

    def _set_selection_side(self, selection_name, side):
        self._commit('selections', lambda spec: setattr(spec.selection(selection_name), 'side', side),
                     f'Set {selection_name} side')

    def _set_selection_entities(self, selection_name, entities):
        self._commit('selections', lambda spec: setattr(spec.selection(selection_name), 'entities', entities),
                     f'Select entities of {selection_name}')

    def _set_physics_every(self, physics_name, every):
        self._commit('physics', lambda spec: setattr(spec.physics_by_name(physics_name), 'every', every),
                     f'Set {physics_name} every')

    def _set_feature_selection(self, physics_name, feature_name, entities):
        def apply(spec):
            spec.physics_by_name(physics_name).feature(feature_name).selection = entities
        self._commit('physics', apply, f'Select entities of {feature_name}')

    def _set_coupling_attribute(self, coupling_name, attribute, value):
        """Set source / target / every; a new endpoint rebuilds (the field and input drop-downs follow it)."""
        self._commit('couplings', lambda spec: setattr(spec.coupling(coupling_name), attribute, value),
                     f'Set {coupling_name} {attribute}', rebuild=attribute in ('source', 'target'))

    def _set_solver_default(self, attribute, value):
        self._commit(*solver_default_edit(attribute, value))

    def _set_study_type(self, type_name):
        self._commit('study', study_type_edit(self._registry, type_name), 'Set study type', rebuild=True)

    def _set_stored_fields(self, keys):
        self._commit('study', lambda spec: setattr(spec.study, 'stored_fields', keys), 'Set stored fields')

    def _set_stored_cuts(self, cuts):
        self._commit('study', lambda spec: setattr(spec.study, 'stored_cuts', cuts), 'Set stored cut planes')

    def _set_sweep_enabled(self, checked):
        self._commit('study', sweep_toggle(checked), 'Parameter sweep', rebuild=True)

    def _set_sweep_attribute(self, attribute, value):
        self._commit('study', sweep_attribute_edit(attribute, value), f'Set sweep {attribute}')

    def _set_adaptation_enabled(self, checked):
        self._commit('study', adaptation_toggle(self._registry, checked), 'Mesh refinement', rebuild=True)

    def _set_adaptation_attribute(self, attribute, value):
        apply, label = adaptation_attribute_edit(attribute, value)
        # the method shows / hides 'Refine x and y separately', the scattering-parameter stop the 'None' target
        self._commit('study', apply, label, rebuild=attribute in ('method', 'delta_s'))
