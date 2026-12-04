"""Mesh nodes (ModelSpec.meshes): the Meshes overview and the mesh form (a SettingsPanel mixin) with its size,
refinement and axis editors, memory override, element mesh build and estimate texts (GUI thread, CPU only)."""
import html
import math
from functools import partial

from PySide6 import QtCore, QtWidgets

from ..app_state.mesh_form import (
    ADD_REFINEMENT_BLOCKER, AUTOMATIC_REFINEMENT_TIP as _AUTOMATIC_REFINEMENT_TIP, AXIS_CELLS_TIP as _AXIS_CELLS_TIP,
    AXIS_CELL_MODES as _AXIS_CELL_MODES, AXIS_EDGES as _AXIS_EDGES, AXIS_MAX_RATIO as _AXIS_MAX_RATIO, BANDS_TIP,
    BANDS_UNUSED_TIP, BAND_PARAMS as _BAND_PARAMS, EDIT_AUTOMATIC_SIZES_TIP as _EDIT_AUTOMATIC_SIZES_TIP,
    MEMORY_OVERRIDE as _MEMORY_OVERRIDE, MESHES_INTRO as _MESHES_INTRO, MESH_AXES_TITLE, MESH_REBUILDING_FIELDS,
    MESH_SIZE_POINTS_TIP, MESH_UNUSED_TEXT, MESH_USERS_TIP as _MESH_USERS_TIP, REFINEMENTS_TITLE,
    REFINEMENT_AXIS_DX as _REFINEMENT_AXIS_DX, REFINEMENT_AXIS_TIP as _REFINEMENT_AXIS_TIP,
    REFINEMENT_DX as _REFINEMENT_DX, REFINEMENT_MARGIN as _REFINEMENT_MARGIN,
    REFINEMENT_OBJECT_TIP as _REFINEMENT_OBJECT_TIP, REFINEMENT_WHERE_ENTRIES as _REFINEMENT_WHERE_ENTRIES,
    REFINEMENT_WHERE_TIP as _REFINEMENT_WHERE_TIP, RESET_AUTOMATIC_SIZES_TIP as _RESET_AUTOMATIC_SIZES_TIP,
    SEGMENT_PARAMS as _SEGMENT_PARAMS, SEGMENT_PROFILE_ENTRIES, SEGMENT_PROFILE_TIP as _SEGMENT_PROFILE_TIP,
    add_mesh_axis_edit, add_mesh_band_edit, add_mesh_segment_edit, add_refinement_edit, automatic_sizes_state,
    axis_cell_mode as _axis_cell_mode, element_build_texts, memory_override_edit, memory_override_offered,
    memory_override_value, mesh_adders, mesh_axes_hint, mesh_axes_shown, mesh_axis_adders, mesh_axis_cells_edit,
    mesh_axis_edit, mesh_axis_item_edit, mesh_badge_text, mesh_estimate_text, mesh_form_numbers, mesh_form_params,
    mesh_methods_lines, mesh_user_entries, mesh_users, mesh_users_edit, mesh_value_edit, mesh_values,
    meshes_overview_rows, refined_mode, refinement_axes, refinement_edit, refinement_rows, remove_mesh_axis_edit,
    remove_mesh_axis_item_edit, remove_refinement_edit, reset_automatic_offered, size_points_text,
    whole_model_estimate_text)
from ..app_state.node_forms import MESH_MODE_LABEL, set_mesh_mode
from ..core.constants import TETRAHEDRON_MESH
from ..model.expressions import ExpressionError, error_message
from ..model.schema import FREE_MESH_KINDS
from .forms import (CheckList, ParamForm, ValueComboBox, growing_form, hint_label, make_param_editor, mark_invalid,
                    param_row_label, rich_tooltip, set_param_help, tip_label, wrapped_label)
from .helpers import mesh_badge_html, mesh_swatch_html
from .mesh_preview import AUTO_PREVIEW_MAX_ELEMENTS, AUTO_PREVIEW_MAX_TETRAHEDRA
from .settings_widgets import _LEVEL_COLORS, _button_row, _form_layout, _group, _on_click, _remove_button, _slot


class MeshFormMixin:
    """SettingsPanel part of MESHES_NODE and the ('mesh', name) forms (uses the panel's _document, _node_path,
    _commit, _document_op, _refreshers, _context, _report, _mesh_store, _expression_edit, _add_name_row,
    _physics_type_named and _set_solver_default)."""

    def _form_mesh(self, spec):
        """MeshSpec of the shown mesh form, looked up by the form's node name (KeyError when it is gone)."""
        return spec.mesh_by_name(self._node_path[1])

    def _build_meshes_root(self, path, layout):
        """Intro, one line per mesh (swatch, kind, size, the physics on it), Add mesh buttons and the model's memory
        estimate (each mesh node shows its own part, the over-budget issue and its override)."""
        layout.addWidget(hint_label(_MESHES_INTRO))
        overview = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        layout.addWidget(_group('Meshes', overview))
        buttons = []
        for kind, label, problem in mesh_adders(self._document.spec):
            button = QtWidgets.QPushButton(label)
            button.setEnabled(not problem)
            if problem:
                button.setToolTip(problem)
            _on_click(button, partial(self._document_op, partial(self._document.add_mesh, kind), 'Add mesh'))
            buttons.append(button)
        layout.addLayout(_button_row(*buttons))
        memory_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        layout.addWidget(_group('Estimate (whole model)', memory_label))

        def refresh():
            overview.setText(self._meshes_overview_html())
            memory_label.setText(whole_model_estimate_text(self._document))
        refresh()
        self._refreshers.append(refresh)

    def _meshes_overview_html(self):
        """One rich-text line per mesh: swatch, name, kind and size, the physics on it (the first: default)."""
        return '<br>'.join(
            f'{mesh_swatch_html(color)} <b>{html.escape(name)}</b>{" (default)" if default else ""}: '
            f'{html.escape(size)}; used by {html.escape(users) if users else f"<i>{MESH_UNUSED_TEXT}</i>"}'
            for name, color, default, size, users in meshes_overview_rows(self._document))

    def _build_mesh(self, path, layout):
        spec = self._document.spec
        mesh_spec = spec.mesh_by_name(path[1])
        badge = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        layout.addWidget(badge)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        users = CheckList(mesh_user_entries(self._registry, spec), mesh_users(spec, mesh_spec.name), _MESH_USERS_TIP)
        users.value_committed.connect(self._set_mesh_users)
        form.addRow(tip_label('Used by', _MESH_USERS_TIP), users)

        def refresh_users():
            current = self._document.spec
            mesh_name = self._form_mesh(current).name
            users.set_value(mesh_users(current, mesh_name))
            badge.setText(mesh_badge_html(current, mesh_name, mesh_badge_text(current, mesh_name)))
        refresh_users()
        self._refreshers.append(refresh_users)
        ctx = self._context()
        mesh_form = ParamForm(mesh_form_params(spec, mesh_spec), self._mesh_values(), ctx, self._set_mesh_value)
        layout.addWidget(_group('Mesh', mesh_form))

        def refresh_mesh_form():
            self._show_mesh_numbers(mesh_form)
            mesh_form.refresh(self._mesh_values())
        refresh_mesh_form()
        self._refreshers.append(refresh_mesh_form)
        if mesh_spec.mode == 'auto':   # a mode edit rebuilds the form
            layout.addWidget(self._automatic_sizes_group())
        size_points_label = wrapped_label()   # MeshSpec.size_points, read only (adaptive refinement writes them)
        size_points_label.setToolTip(rich_tooltip(MESH_SIZE_POINTS_TIP))
        layout.addWidget(size_points_label)

        def refresh_size_points():
            text = size_points_text(self._form_mesh(self._document.spec))
            size_points_label.setText(text)
            size_points_label.setVisible(bool(text))
        refresh_size_points()
        self._refreshers.append(refresh_size_points)
        graded_boxes = [self._refinements_group(spec, mesh_spec, ctx)]
        if mesh_axes_shown(mesh_spec):   # elsewhere shown only to remove them
            graded_boxes.append(self._mesh_axes_group(spec, mesh_spec, ctx))
        for graded_box in graded_boxes:
            layout.addWidget(graded_box)
            self._refreshers.append(partial(
                lambda box: box.setEnabled(refined_mode(self._form_mesh(self._document.spec))),
                graded_box))
        methods_label = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        methods_group = _group('Methods on this mesh', methods_label)
        layout.addWidget(methods_group)

        def refresh_methods():
            text = self._mesh_methods_html(self._form_mesh(self._document.spec))
            methods_label.setText(text)
            methods_group.setVisible(bool(text))
        refresh_methods()
        self._refreshers.append(refresh_methods)
        # top-down as it is used: Build mesh (element meshes), the estimate it makes final, then the over-budget
        # override, right above the node's issues
        if mesh_spec.kind in FREE_MESH_KINDS and self._mesh_store is not None:
            layout.addWidget(self._element_build_group(mesh_spec.kind))
        estimate_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        override_form = ParamForm((_MEMORY_OVERRIDE,), self._memory_override_values(), self._context(),
                                  self._set_memory_override)
        layout.addWidget(_group('Estimate', estimate_label, override_form))

        def refresh_estimate():
            self._update_mesh_estimate(estimate_label)
            override_form.refresh(self._memory_override_values())
            override_form.setVisible(self._memory_override_offered())
        refresh_estimate()
        self._refreshers.append(refresh_estimate)

    def _memory_override_values(self):
        return {'memory_override': memory_override_value(self._document.spec)}

    def _set_memory_override(self, _name, overridden):
        """The mesh form's tick box: solver_defaults.memory_check 'warning' (ticked) / 'error'."""
        self._commit(*memory_override_edit(overridden))

    def _memory_override_offered(self) -> bool:
        return memory_override_offered(self._document, self._form_mesh(self._document.spec).name)

    def _mesh_methods_html(self, mesh_spec):
        """'Methods on this mesh' rich text (warnings in the warning colour); '' when no physics has a mesh method."""
        lines = []
        for physics_name, type_label, text, problems in mesh_methods_lines(self._document, mesh_spec):
            lines.append(f'<b>{html.escape(physics_name)}</b> ({html.escape(type_label)}): {html.escape(text)}')
            lines.extend(f'<span style="color:{_LEVEL_COLORS["warning"]}"><b>Warning:</b></span> '
                         f'{html.escape(problem)}' for problem in problems)
        return '<br>'.join(lines)

    def _show_mesh_numbers(self, mesh_form):
        """Placeholders, empty-value readbacks and enabled rows of the mesh form (mesh_form_numbers)."""
        placeholders, empty_values, enabled = mesh_form_numbers(self._document, self._form_mesh(self._document.spec))
        for name, text in placeholders.items():
            mesh_form.set_placeholder(name, text)
        for name, value in empty_values.items():
            mesh_form.set_empty_value(name, value)
        for name, flag in enabled.items():
            mesh_form.set_row_enabled(name, flag)

    def _automatic_sizes_group(self):
        """'Automatic sizes' of an auto-mode mesh form: the base and object sizes its rule chose (read only) and Edit
        these sizes (Graded, or Uniform for lattice Boltzmann flow, with them filled in)."""
        sizes_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        button = QtWidgets.QPushButton('Edit these sizes')
        button.setToolTip(rich_tooltip(_EDIT_AUTOMATIC_SIZES_TIP))
        box = QtWidgets.QGroupBox('Automatic sizes')
        box_layout = QtWidgets.QVBoxLayout(box)
        box_layout.addWidget(sizes_label)
        box_layout.addLayout(_button_row(button))

        def state():
            return automatic_sizes_state(self._document, self._form_mesh(self._document.spec).name)

        def refresh():
            text, enabled, _mode = state()
            button.setEnabled(enabled)
            sizes_label.setText(text)

        def edit():
            self._set_mesh_mode(state()[2])
        _on_click(button, edit)
        refresh()
        self._refreshers.append(refresh)
        return box

    def _element_build_group(self, kind):
        """'Triangles' / 'Tetrahedra' group of an element mesh form: Build mesh (the mesher alone, on the worker;
        the industry-standard build-all step) and the state of the elements the canvas shows (tetrahedra: cut by its
        shown plane)."""
        title, tip, noun = element_build_texts(kind)
        auto_limit = AUTO_PREVIEW_MAX_TETRAHEDRA if kind == TETRAHEDRON_MESH else AUTO_PREVIEW_MAX_ELEMENTS
        button = QtWidgets.QPushButton('Build mesh')
        button.setToolTip(rich_tooltip(tip))
        status = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        box = QtWidgets.QGroupBox(title)
        box_layout = QtWidgets.QVBoxLayout(box)
        box_layout.addLayout(_button_row(button))
        box_layout.addWidget(status)

        def build():
            refusal = self._mesh_store.request_preview(self._form_mesh(self._document.spec).name, log=True)
            if refusal:
                self._report(refusal)

        def refresh():
            store, mesh_name = self._mesh_store, self._form_mesh(self._document.spec).name
            drawing = store.drawing(mesh_name)
            button.setEnabled(not store.pending(mesh_name))
            failure = store.failure(mesh_name)
            if store.pending(mesh_name):
                text = 'Meshing…'
            elif failure:
                text = f'Meshing failed: {failure}'
            elif drawing is not None:
                data = drawing.lines
                source = 'built with the model' if drawing.source == 'built' else 'Build mesh'
                if drawing.kind == TETRAHEDRON_MESH:
                    quality_text = (f', smallest radius ratio {data.smallest_quality:.2g}'
                                    + (f' ({data.n_poor:,} poor elements)' if data.n_poor else ''))
                else:
                    angle = data.quality.get('min_angle')
                    quality_text = (f', smallest angle {float(angle):.1f}°'
                                    if isinstance(angle, (int, float)) and math.isfinite(angle) else '')
                text = f'{data.n_elements:,} {noun}, {data.n_points:,} nodes{quality_text} ({source}).'
            elif store.outdated(mesh_name):
                text = f'The {noun} made earlier no longer match this mesh and model: build the mesh again.'
            else:
                text = (f'Not meshed yet: the mesh view meshes it when shown (up to {auto_limit:,} estimated '
                        'elements), else press Build mesh.')
            status.setText(text)
        _on_click(button, build)
        refresh()
        self._refreshers.append(refresh)
        return box

    def _set_mesh_users(self, checked):
        """Move newly ticked physics onto the form's mesh and unticked ones to the default mesh (one edit)."""
        self._commit('physics', mesh_users_edit(self._node_path[1], checked), 'Set the physics of a mesh',
                     rebuild=True)

    def _refinements_group(self, spec, mesh_spec, ctx):
        box = QtWidgets.QGroupBox(REFINEMENTS_TITLE)
        grid = QtWidgets.QGridLayout(box)
        grid.addWidget(tip_label('Object', _REFINEMENT_OBJECT_TIP), 0, 0)
        for column, param in enumerate((_REFINEMENT_DX, _REFINEMENT_MARGIN), start=1):
            grid.addWidget(param_row_label(param), 0, column)
        object_entries = [(geometry_object.name, geometry_object.name) for geometry_object in spec.geometry]
        for index, refinement, per_axis, where_shown in refinement_rows(spec, mesh_spec):
            # main row, then the per-axis sizes (tensor meshes, or while set), then where (gmsh tetrahedra, or while set)
            row = 3 * index + 1
            object_name = refinement.object
            if per_axis:
                grid.addWidget(tip_label('Per axis', _REFINEMENT_AXIS_TIP), row + 1, 0,
                               QtCore.Qt.AlignmentFlag.AlignRight)
                grid.addWidget(self._refinement_axis_row(spec, index, refinement, ctx), row + 1, 1, 1, 2)
            if where_shown:
                grid.addWidget(tip_label('Refine', _REFINEMENT_WHERE_TIP), row + 2, 0,
                               QtCore.Qt.AlignmentFlag.AlignRight)
                where_combo = ValueComboBox(_REFINEMENT_WHERE_ENTRIES, refinement.where, _REFINEMENT_WHERE_TIP)
                where_combo.value_committed.connect(_slot(self._set_refinement, index, object_name, 'where'))
                grid.addWidget(where_combo, row + 2, 1, 1, 2)
            combo = ValueComboBox(object_entries, object_name, _REFINEMENT_OBJECT_TIP)
            combo.value_committed.connect(_slot(self._set_refinement, index, object_name, 'object'))
            grid.addWidget(combo, row, 0)
            for column, (param, attribute) in enumerate(((_REFINEMENT_DX, 'dx'), (_REFINEMENT_MARGIN, 'margin')),
                                                        start=1):
                editor = self._expression_edit(
                    param, getattr(refinement, attribute), ctx,
                    _slot(self._set_refinement, index, object_name, attribute),
                    'three times the cell size' if attribute == 'margin' else '')
                grid.addWidget(editor, row, column)
            grid.addWidget(_remove_button(partial(self._remove_refinement, index, object_name)), row, 3)
            if refinement.automatic:
                grid.addWidget(tip_label('automatic', _AUTOMATIC_REFINEMENT_TIP), row, 4)
        add_button = QtWidgets.QPushButton('Add refinement')
        add_button.setEnabled(bool(spec.geometry))
        add_button.setToolTip('' if spec.geometry else ADD_REFINEMENT_BLOCKER)
        _on_click(add_button, self._add_refinement)
        grid.addWidget(add_button, 3 * len(mesh_spec.refinements) + 1, 0, 1, 4)
        if reset_automatic_offered(mesh_spec):
            reset_button = QtWidgets.QPushButton('Reset to automatic sizes')
            reset_button.setToolTip(rich_tooltip(_RESET_AUTOMATIC_SIZES_TIP))
            _on_click(reset_button, partial(self._set_mesh_mode, 'auto'))
            grid.addWidget(reset_button, 3 * len(mesh_spec.refinements) + 2, 0, 1, 4)
        box.setEnabled(refined_mode(mesh_spec))
        return box

    def _refinement_axis_row(self, spec, index, refinement, ctx):
        """Row widget of one refinement's dx_x / dx_y (/ dx_z in 3D or while set) editors."""
        row_widget = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        for axis in refinement_axes(spec, refinement):
            param = _REFINEMENT_AXIS_DX[axis]
            value = getattr(refinement, param.name)
            axis_label = QtWidgets.QLabel(axis)
            set_param_help(axis_label, param)
            row_layout.addWidget(axis_label)
            editor = self._expression_edit(param, value, ctx,
                                           _slot(self._set_refinement, index, refinement.object, param.name),
                                           'cell size')
            row_layout.addWidget(editor, 1)
        return row_widget

    def _mesh_axes_group(self, spec, mesh_spec, ctx):
        """MeshSpec.axes: one box per entry (growth ratio, cells mode, bands, edges / segments), Add buttons (tensor
        meshes and builtin tetrahedra only)."""
        box = QtWidgets.QGroupBox(MESH_AXES_TITLE)
        box_layout = QtWidgets.QVBoxLayout(box)
        box_layout.addWidget(hint_label(mesh_axes_hint(mesh_spec)))
        for index, axis_spec in enumerate(mesh_spec.axes):
            box_layout.addWidget(self._mesh_axis_box(index, axis_spec, ctx))
        buttons = []
        for axis in mesh_axis_adders(spec, mesh_spec):
            button = QtWidgets.QPushButton(f'Add {axis} options')
            _on_click(button, partial(self._add_mesh_axis, axis))
            buttons.append(button)
        box_layout.addLayout(_button_row(*buttons))
        box.setEnabled(refined_mode(mesh_spec))
        return box

    def _mesh_axis_box(self, index, axis_spec, ctx):
        axis = axis_spec.axis
        box = QtWidgets.QGroupBox(f'Axis {axis}')
        box_layout = QtWidgets.QVBoxLayout(box)
        form = growing_form()
        box_layout.addLayout(form)
        ratio_editor = self._expression_edit(_AXIS_MAX_RATIO, axis_spec.max_ratio, ctx,
                                             _slot(self._set_mesh_axis, index, axis, 'max_ratio'),
                                             'the mesh maximum growth ratio')
        form.addRow(param_row_label(_AXIS_MAX_RATIO), ratio_editor)
        mode = _axis_cell_mode(axis_spec)
        mode_combo = ValueComboBox(_AXIS_CELL_MODES, mode, _AXIS_CELLS_TIP)
        mode_combo.value_committed.connect(_slot(self._set_mesh_axis_cells, index, axis))
        form.addRow(tip_label('Cells', _AXIS_CELLS_TIP), mode_combo)
        if mode == 'edges':
            edges_editor = make_param_editor(
                _AXIS_EDGES, axis_spec.edges, ctx,
                lambda _name, value: self._set_mesh_axis(index, axis, 'edges', value, rebuild=not value))
            self._refreshers.append(edges_editor.refresh_check)
            form.addRow(param_row_label(_AXIS_EDGES), edges_editor)
        elif mode == 'segments':
            box_layout.addWidget(self._mesh_segments_widget(index, axis, axis_spec.segments, ctx))
        bands = self._mesh_bands_widget(index, axis, axis_spec.bands, ctx)
        bands.setEnabled(mode == 'graded')
        if mode != 'graded':
            bands.setToolTip(BANDS_UNUSED_TIP)
        box_layout.addWidget(bands)
        remove_button = QtWidgets.QPushButton(f'Remove {axis} options')
        _on_click(remove_button, partial(self._remove_mesh_axis, index, axis))
        box_layout.addWidget(remove_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        return box

    def _mesh_bands_widget(self, index, axis, bands, ctx):
        widget = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(tip_label('Refined bands', BANDS_TIP), 0, 0, 1, 4)
        for column, param in enumerate(_BAND_PARAMS):
            grid.addWidget(param_row_label(param), 1, column)
        for band_index, band in enumerate(bands):
            row = band_index + 2
            for column, param in enumerate(_BAND_PARAMS):
                editor = self._expression_edit(param, getattr(band, param.name), ctx,
                                               _slot(self._set_mesh_axis_item, index, axis, 'bands', band_index,
                                                     param.name))
                grid.addWidget(editor, row, column)
            grid.addWidget(_remove_button(partial(self._remove_mesh_axis_item, index, axis, 'bands', band_index)),
                           row, len(_BAND_PARAMS))
        add_button = QtWidgets.QPushButton('Add band')
        _on_click(add_button, partial(self._add_mesh_band, index, axis))
        grid.addWidget(add_button, len(bands) + 2, 0, 1, len(_BAND_PARAMS) + 1)
        return widget

    def _mesh_segments_widget(self, index, axis, segments, ctx):
        widget = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        end_param, cells_param, ratio_param = _SEGMENT_PARAMS
        headers = (param_row_label(end_param), param_row_label(cells_param), tip_label('Spacing',
                   _SEGMENT_PROFILE_TIP), param_row_label(ratio_param))
        for column, header in enumerate(headers):
            grid.addWidget(header, 0, column)
        profile_entries = SEGMENT_PROFILE_ENTRIES
        for segment_index, segment in enumerate(segments):
            row = segment_index + 1
            for column, param in ((0, end_param), (1, cells_param), (3, ratio_param)):
                editor = self._expression_edit(
                    param, getattr(segment, param.name), ctx,
                    _slot(self._set_mesh_axis_item, index, axis, 'segments', segment_index, param.name),
                    'axis end' if param is end_param else '')
                grid.addWidget(editor, row, column)
            profile_combo = ValueComboBox(profile_entries, segment.profile, _SEGMENT_PROFILE_TIP)
            profile_combo.value_committed.connect(
                _slot(self._set_mesh_axis_item, index, axis, 'segments', segment_index, 'profile'))
            grid.addWidget(profile_combo, row, 2)
            grid.addWidget(_remove_button(partial(self._remove_mesh_axis_item, index, axis, 'segments',
                                                  segment_index)), row, 4)
        add_button = QtWidgets.QPushButton('Add segment')
        _on_click(add_button, partial(self._add_mesh_segment, index, axis))
        grid.addWidget(add_button, len(segments) + 1, 0, 1, 5)
        return widget

    def _update_mesh_estimate(self, label):
        """Estimate of the form's mesh: size, its memory part and the whole model's, sizes, absorbing layer, step."""
        text, error = mesh_estimate_text(self._document, self._form_mesh(self._document.spec).name)
        label.setText(error or text)
        mark_invalid(label, error or None)

    def _mesh_values(self):
        return mesh_values(self._form_mesh(self._document.spec))

    def _set_mesh_value(self, attribute, value):
        """Set a MESH_PARAMS field of the form's mesh; a kind or mesher change rebuilds (its groups depend on them:
        tensor_graded)."""
        if attribute == 'mode':
            self._set_mesh_mode(value)
            return
        self._commit(*mesh_value_edit(self._node_path[1], attribute, value),
                     rebuild=attribute in MESH_REBUILDING_FIELDS)

    def _set_mesh_mode(self, mode):
        """node_forms.set_mesh_mode of the form's mesh: a refused edit is reported and the form rebuilt, a changed one
        rebuilds, automatic sizes that could not be filled in are reported."""
        try:
            changed, note = set_mesh_mode(self._document, self._form_mesh(self._document.spec).name, mode, origin=self)
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report(f'{MESH_MODE_LABEL}: {error_message(exc)}')
            self._schedule(rebuild=True)
            return
        if changed:
            self._schedule(rebuild=True)
        if note:
            self._report(note)

    def _set_refinement(self, index, object_name, attribute, value):
        self._commit('mesh', refinement_edit(self._node_path[1], index, object_name, attribute, value),
                     f'Set refinement {index + 1} {attribute}', rebuild=attribute == 'object')

    def _remove_refinement(self, index, object_name):
        self._commit('mesh', remove_refinement_edit(self._node_path[1], index, object_name),
                     f'Remove refinement {index + 1}', rebuild=True)

    def _add_refinement(self):
        self._commit('mesh', add_refinement_edit(self._node_path[1], self._document.parameters()), 'Add refinement',
                     rebuild=True)

    def _add_mesh_axis(self, axis):
        self._commit('mesh', add_mesh_axis_edit(self._node_path[1], axis), f'Add {axis} axis options', rebuild=True)

    def _remove_mesh_axis(self, index, axis):
        self._commit('mesh', remove_mesh_axis_edit(self._node_path[1], index, axis), f'Remove {axis} axis options',
                     rebuild=True)

    def _set_mesh_axis(self, index, axis, attribute, value, rebuild=False):
        self._commit('mesh', mesh_axis_edit(self._node_path[1], index, axis, attribute, value),
                     f'Set axis {axis} {attribute}', rebuild=rebuild)

    def _set_mesh_axis_cells(self, index, axis, mode):
        """Switch an axis between graded cells, listed edges (the current window cells, if few) and one segment."""
        self._commit('mesh', mesh_axis_cells_edit(self._document, self._node_path[1], index, axis, mode),
                     f'Set axis {axis} cells', rebuild=True)

    def _add_mesh_band(self, index, axis):
        self._commit('mesh', add_mesh_band_edit(self._node_path[1], index, axis, self._document.parameters()),
                     f'Add band to axis {axis}', rebuild=True)

    def _add_mesh_segment(self, index, axis):
        """Append a segment; an open-ended last segment first gets an end halfway to the axis end."""
        self._commit('mesh', add_mesh_segment_edit(self._node_path[1], index, axis, self._document.parameters()),
                     f'Add segment to axis {axis}', rebuild=True)

    def _set_mesh_axis_item(self, index, axis, list_name, item_index, attribute, value):
        self._commit('mesh', mesh_axis_item_edit(self._node_path[1], index, axis, list_name, item_index, attribute,
                                                 value),
                     f'Set axis {axis} {list_name[:-1]} {item_index + 1} {attribute}')

    def _remove_mesh_axis_item(self, index, axis, list_name, item_index):
        """Remove a band / segment; when the last segment goes, the new last one ends at the axis end."""
        self._commit('mesh', remove_mesh_axis_item_edit(self._node_path[1], index, axis, list_name, item_index),
                     f'Remove {list_name[:-1]} {item_index + 1} of axis {axis}', rebuild=True)
