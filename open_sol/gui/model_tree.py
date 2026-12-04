"""Model tree: the spec's nodes (8.1 paths) with issue icons, context menus that call document node operations and
in-place rename; a deferred rebuild runs only when the structural signature changed. The nodes, tooltips and menu
contents are app_state.tree's (shared with the browser GUI); this module draws them."""
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets

from ..app_state.mesh_texts import MESH_KIND_LABELS  # noqa: F401 (re-exported: mesh_form)
from ..app_state.tree import (RENAME_OP, issues_by_node, node_actions, run_node_action, set_estimation,
                              tooltip_paragraphs, tree_mesh_estimates, tree_nodes, worst_issue_level)
from ..app_state.tree import (RESULT_SETTING_ADDERS, RESULT_SETTINGS_TIPS,  # noqa: F401 (re-exported)
                              coupling_candidates, solver_candidates)
from .document import ESTIMATION_NODE
from .forms import rich_tooltip
from .helpers import mesh_swatch_icon, run_user_operation

ISSUE_LEVEL_PIXMAPS = {
    'error': QtWidgets.QStyle.StandardPixmap.SP_MessageBoxCritical,
    'warning': QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
    'info': QtWidgets.QStyle.StandardPixmap.SP_MessageBoxInformation,
}
_PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole
_PATH_SEPARATOR = '\x1f'          # never part of an identifier, so node paths round-trip through item data


def encode_node_path(path) -> str:
    """Node path tuple -> text stored in Qt item data."""
    return _PATH_SEPARATOR.join(str(part) for part in path)


def decode_node_path(text):
    """Inverse of encode_node_path; None for missing item data."""
    return None if text is None else tuple(str(text).split(_PATH_SEPARATOR))


def _tooltip(node, issues) -> str:
    """Rich tooltip: the node's GUI text, then one paragraph per issue."""
    return rich_tooltip(*tooltip_paragraphs(node, issues))


class _RenameDelegate(QtWidgets.QStyledItemDelegate):
    """In-place rename: the editor starts from the bare node name; a changed name goes to on_rename(path, name)."""

    def __init__(self, on_rename, parent):
        super().__init__(parent)
        self._on_rename = on_rename

    def setEditorData(self, editor, index):
        path = decode_node_path(index.data(_PATH_ROLE))
        editor.setText(path[-1] if path else '')
        editor.selectAll()

    def setModelData(self, editor, model, index):
        path = decode_node_path(index.data(_PATH_ROLE))
        new_name = editor.text().strip()
        if path is not None and len(path) > 1 and new_name and new_name != path[-1]:
            # deferred: the rename rebuilds the tree, which must not happen while the editor commits
            QtCore.QTimer.singleShot(0, partial(self._on_rename, path, new_name))


class ModelTree(QtWidgets.QTreeWidget):
    """Tree of the model's nodes; selecting an item selects the node in the document."""
    status_message = QtCore.Signal(str)
    node_hovered = QtCore.Signal(object)   # node path under the mouse (the canvas hover highlight), None = none

    def __init__(self, document, registry, parent=None):
        super().__init__(parent)
        self.document = document
        self.registry = registry
        self._items = {}                 # node path -> QTreeWidgetItem of the current build
        self._signature = None
        self._collapsed_paths = set()
        self._refresh_pending = False
        self._results_available = False  # show the 'Results' node of the last build / run
        self._hovered_path = None
        self._range_anchor = None        # object a Shift+click range starts from (last plain / Ctrl-clicked object)

        self.setMouseTracking(True)
        self.setHeaderHidden(True)
        self.setColumnCount(1)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed)
        self.setItemDelegate(_RenameDelegate(self._rename_node, self))
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.currentItemChanged.connect(self._on_current_item_changed)
        self.itemExpanded.connect(self._on_item_expanded)
        self.itemCollapsed.connect(self._on_item_collapsed)
        document.changed.connect(self._on_document_changed)
        document.issues_invalidated.connect(self._schedule_refresh)
        document.node_selected.connect(self._on_node_selected)
        document.geometry_group_changed.connect(lambda _names: self._on_node_selected(self.document.current_node))
        self._refresh()

    # ---- public ----
    def delete_current(self):
        """Delete the document's current node (named nodes only), or every shift-click selected object."""
        group = self.document.geometry_group
        if group:
            self._run_operation(partial(self.document.delete_geometry, group), f'Delete {", ".join(group)}')
            return
        path = tuple(self.document.current_node or ())
        if path == ESTIMATION_NODE:
            self._set_estimation(False)
            return
        if len(path) < 2:
            self.status_message.emit('Select a named model node to delete')
            return
        if path[0] == 'derived_plot':   # not a spec item: its curves are deleted one by one
            self.status_message.emit(f"Plot '{path[1]}' is deleted with its last derived curve: delete the curves")
            return
        self._run_operation(partial(self.document.delete_node, path), f'Delete {path[-1]}')

    def set_results_available(self, available):
        """Show / hide the 'Results' node (results of the last build / run exist)."""
        if bool(available) != self._results_available:
            self._results_available = bool(available)
            self._schedule_refresh()

    # ---- deferred refresh ----
    def _on_document_changed(self, section, origin):
        self._schedule_refresh()

    def _schedule_refresh(self):
        if not self._refresh_pending:
            self._refresh_pending = True
            QtCore.QTimer.singleShot(0, self._refresh)

    def _refresh(self):
        self._refresh_pending = False
        spec = self.document.spec
        nodes = tree_nodes(spec, self.registry, self._results_available, tree_mesh_estimates(self.document))
        node_issues = issues_by_node(self.document.issues(), {node.path for node in nodes})
        signature = tuple((node.path, node.label, node.enabled, node.color,
                           worst_issue_level(node_issues.get(node.path, ()))) for node in nodes)
        if signature != self._signature:
            self._rebuild(nodes, node_issues)
            self._signature = signature
        else:
            for node in nodes:
                item = self._items.get(node.path)
                tooltip = _tooltip(node, node_issues.get(node.path, ()))
                if item is not None and item.toolTip(0) != tooltip:
                    item.setToolTip(0, tooltip)   # only on change: dataChanged would reset an open rename editor
        self._sync_current_item()

    def _rebuild(self, nodes, node_issues):
        self._set_hovered_path(None)     # its item is gone; the next mouse move finds the new one
        scroll_position = self.verticalScrollBar().value()
        item_flags = QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled
        disabled_brush = self.palette().brush(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text)
        self.blockSignals(True)
        try:
            self.clear()
            self._items = {}
            for node in nodes:
                item = QtWidgets.QTreeWidgetItem([node.label])
                parent_item = self._items.get(node.parent) if node.parent is not None else None
                if parent_item is None:
                    self.addTopLevelItem(item)
                else:
                    parent_item.addChild(item)
                named = len(node.path) > 1
                item.setFlags(item_flags | QtCore.Qt.ItemFlag.ItemIsEditable if named else item_flags)
                item.setData(0, _PATH_ROLE, encode_node_path(node.path))
                issues = node_issues.get(node.path, ())
                level = worst_issue_level(issues)
                issue_icon = self.style().standardIcon(ISSUE_LEVEL_PIXMAPS[level]) if level is not None else None
                if node.color:   # mesh swatch, the issue level drawn into its corner
                    item.setIcon(0, mesh_swatch_icon(node.color, overlay=issue_icon))
                elif issue_icon is not None:
                    item.setIcon(0, issue_icon)
                item.setToolTip(0, _tooltip(node, issues))
                if node.path == ('model',) or not node.enabled:
                    font = item.font(0)
                    font.setBold(node.path == ('model',))
                    font.setItalic(not node.enabled)
                    item.setFont(0, font)
                if not node.enabled:
                    item.setForeground(0, disabled_brush)
                self._items.setdefault(node.path, item)
            for path, item in self._items.items():
                item.setExpanded(path not in self._collapsed_paths)
        finally:
            self.blockSignals(False)
        self.verticalScrollBar().setValue(scroll_position)

    def _sync_current_item(self):
        """Make the item of document.current_node current and select the shift-click selected objects' items, without
        re-selecting in the document (the view is SingleSelection: only the group is selected programmatically)."""
        item = self._items.get(tuple(self.document.current_node or ()))
        group_items = [self._items[('geometry', name)] for name in self.document.geometry_group
                       if ('geometry', name) in self._items]
        self.blockSignals(True)
        try:
            if item is None:
                self.clearSelection()
                return
            if item is not self.currentItem():
                self.setCurrentItem(item)
                self.scrollToItem(item)
            wanted = {id(other): other for other in [item, *group_items]}
            if {id(other) for other in self.selectedItems()} != set(wanted):
                self.clearSelection()
                for other in wanted.values():
                    other.setSelected(True)
        finally:
            self.blockSignals(False)

    # ---- selection / expansion ----
    def mousePressEvent(self, event):
        """Ctrl+click on an object toggles it in the selected objects, Shift+click selects the objects from the anchor
        (last plain / Ctrl-clicked object) to it (Ctrl+Shift: adds them); a right click on a selected object keeps
        the selection (its context menu acts on all); a plain click selects one node alone."""
        item = self.itemAt(event.position().toPoint())
        path = decode_node_path(item.data(0, _PATH_ROLE)) if item is not None else None
        is_object = path is not None and len(path) == 2 and path[0] == 'geometry'
        shift = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        control = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
        left = event.button() == QtCore.Qt.MouseButton.LeftButton
        if is_object and left and shift:
            self._select_object_range(path[1], add=control)
            return
        if is_object and left and control:
            self._range_anchor = path[1]
            self.document.toggle_geometry_group(path[1])
            return
        if is_object and event.button() == QtCore.Qt.MouseButton.RightButton and path[1] in self.document.geometry_group:
            return                       # customContextMenuRequested still follows
        if is_object and left:
            self._range_anchor = path[1]
        super().mousePressEvent(event)
        if left and path == tuple(self.document.current_node or ()) and self.document.geometry_group:
            self.document.select(path)   # a click on the current item changes no current item: drop the group here

    def _select_object_range(self, name, add=False):
        """Select the objects between the range anchor (else the current object) and `name` in tree order, `name`
        current; add=True keeps the objects already selected."""
        selected = self.document.selected_geometry()
        anchor = self._range_anchor if self._range_anchor in selected else (selected[-1] if selected else None)
        order = [obj.name for obj in self.document.spec.geometry]
        if anchor not in order:
            self._range_anchor = name
            self.document.select(('geometry', name))
            return
        self._range_anchor = anchor
        start, end = sorted((order.index(anchor), order.index(name)))
        names = [*selected, *order[start:end + 1]] if add else order[start:end + 1]
        self.document.select_geometry(names, name)

    def _on_current_item_changed(self, current, previous):
        if current is None:
            return
        path = decode_node_path(current.data(0, _PATH_ROLE))
        if path is not None and path != tuple(self.document.current_node or ()):
            self.document.select(path)

    def _on_node_selected(self, path):
        if self._refresh_pending:
            return                       # the pending refresh syncs the current item
        if tuple(path) in self._items:
            self._sync_current_item()
        else:
            self._schedule_refresh()

    # ---- hover ----
    def mouseMoveEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        self._set_hovered_path(decode_node_path(item.data(0, _PATH_ROLE)) if item is not None else None)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._set_hovered_path(None)
        super().leaveEvent(event)

    def _set_hovered_path(self, path):
        if path != self._hovered_path:
            self._hovered_path = path
            self.node_hovered.emit(path)

    def _on_item_expanded(self, item):
        self._collapsed_paths.discard(decode_node_path(item.data(0, _PATH_ROLE)))

    def _on_item_collapsed(self, item):
        self._collapsed_paths.add(decode_node_path(item.data(0, _PATH_ROLE)))

    # ---- operations ----
    def _run_operation(self, operation, label=''):
        """Run one document node operation; user errors go to status_message ('<label>: <message>' with a label)."""
        run_user_operation(operation, self.status_message.emit, label)

    def _rename_node(self, path, new_name):
        self._run_operation(partial(self.document.rename_node, path, new_name), f'Rename {path[-1]}')

    def _start_rename(self, path):
        item = self._items.get(path)
        if item is not None:
            self.setCurrentItem(item)
            self.editItem(item, 0)

    # ---- context menus (contents: app_state.tree.node_actions) ----
    def _show_context_menu(self, position):
        item = self.itemAt(position)
        path = decode_node_path(item.data(0, _PATH_ROLE)) if item is not None else ('model',)
        menu = self._context_menu(path)
        if not menu.isEmpty():
            menu.exec(self.viewport().mapToGlobal(position))
        menu.deleteLater()

    def _context_menu(self, path):
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        self._fill_menu(menu, node_actions(self.document, path))
        return menu

    def _fill_menu(self, menu, entries):
        """QMenu entries of node_actions data: separators, submenus (non-empty children) and actions."""
        for entry in entries:
            if entry.get('separator'):
                menu.addSeparator()
                continue
            if entry['children']:
                submenu = menu.addMenu(entry['label'])
                submenu.setToolTipsVisible(True)
                self._fill_menu(submenu, entry['children'])
                continue
            action = menu.addAction(entry['label'])
            if entry['reason']:
                action.setToolTip(rich_tooltip(entry['reason']))
            action.setEnabled(entry['enabled'])
            if entry['checked'] is not None:
                action.setCheckable(True)
                action.setChecked(entry['checked'])
            if entry['color']:
                action.setIcon(mesh_swatch_icon(entry['color']))
            action.triggered.connect(lambda _checked=False, entry=entry: self._run_entry(entry))

    def _run_entry(self, entry):
        """Run a menu entry: rename starts the in-place editor (deferred: the menu is still open), the rest goes to
        run_node_action with the entry's prefix on a refused edit."""
        op, args = entry['op'], entry['args']
        if op is None:
            return
        if op == RENAME_OP:
            QtCore.QTimer.singleShot(0, partial(self._start_rename, tuple(args['path'])))
            return
        self._run_operation(partial(run_node_action, self.document, op, args), entry['prefix'])

    def _set_estimation(self, enabled):
        """Switch StudySpec.estimation on (its node selected) or off; refusals go to status_message."""
        self._run_operation(partial(set_estimation, self.document, enabled), 'Parameter estimation')
