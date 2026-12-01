"""Mesh nodes (ModelSpec.meshes): the Meshes overview and the mesh form (a SettingsPanel mixin) with its size,
refinement and axis editors, memory override, element mesh build and estimate texts (GUI thread, CPU only)."""
import html
import math
from dataclasses import replace
from functools import partial

from PySide6 import QtCore, QtWidgets

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.mesh import SEGMENT_PROFILES
from ..core.time_estimate import format_seconds
from ..model.expressions import ExpressionError, evaluate_scalar
from ..model.schema import (FREE_MESH_KINDS, MESH_KIND_DEFAULTS, MESH_KINDS, MESH_PARAMS, Param, fill_defaults,
                            memory_check_level, solver_backend, with_default_precision)
from ..model.meshing import PHYSICS_BASE_DIVISOR, PHYSICS_OBJECT_DIVISOR, line_block_hint, mesh_values
from ..model.spec import MeshAxisSpec, MeshBandSpec, MeshSegmentSpec, RefinementSpec
from .forms import (CheckList, ParamForm, ValueComboBox, face_cell_counts_text, format_quantity, growing_form,
                    hint_label, make_param_editor, mark_invalid, param_row_label, rich_tooltip, set_param_help,
                    tip_label, wrapped_label)
from .document import EstimateFailure, solver_fits
from .helpers import (memory_estimate_text, mesh_badge_html, mesh_color, mesh_kind_problem, mesh_kind_shown,
                      mesh_summary_text, mesh_swatch_html, physics_mesh_name, several_meshes)
from .mesh_preview import AUTO_PREVIEW_MAX_ELEMENTS, AUTO_PREVIEW_MAX_TETRAHEDRA
from .model_tree import MESH_KIND_LABELS
from .settings_widgets import (_LEVEL_COLORS, _button_row, _form_label_of, _form_layout, _group, _on_click,
                               _remove_button, _slot)

_REFINED_MESH_MODES = ('nonuniform', 'auto')   # mesh modes that apply the explicit refinements (model/meshing)
_MESH_USERS_TIP = ('Physics that run on this mesh. Tick a physics to move it here; untick it to move it back to the '
                   'default (first) mesh.')
_MESHES_INTRO = ('Each physics runs on one mesh, chosen by its Mesh setting. One mesh serves most models; a second mesh '
                 'lets a physics with slowly varying fields, such as heat, use larger cells than a wave physics, which '
                 'needs cells much smaller than the wavelength. Couplings carry fields and heat sources between meshes '
                 '(heat sources keep their total power). The first mesh is the default: new physics run on it.')
_REFINEMENT_DX = Param('dx', 'float', 5e-9, label='Cell size', unit='m', min=0.0, min_exclusive=True,
                       help='Target cell size in and around the object',
                       tip='Cell size wanted in this object and its margin; used only where finer than the main cell '
                           'size.\n\n'
                           'Every grid row and column crossing that region is refined across the whole simulated '
                           'region.')
_REFINEMENT_MARGIN = Param('margin', 'float', None, label='Margin', unit='m', min=0.0, optional=True,
                           help='Refined distance around the object; empty = 3 x cell size',
                           tip="Distance around the object that is refined too.\n\n"
                               "Empty: three times the refinement 'Cell size'.")
_REFINEMENT_OBJECT_TIP = 'Geometry object whose region gets finer cells.'
_MESH_AXES = ('x', 'y', 'z')
_REFINEMENT_AXIS_DX = {
    axis: Param(f'dx_{axis}', 'float', None, label=f'Cell size along {axis}', unit='m', min=0.0, min_exclusive=True,
                optional=True, help=f'Cell size along {axis} in and around the object; empty = the refinement cell size',
                tip=f"Cell size along {axis} only. Empty: the refinement 'Cell size'.\n\n"
                    f'A size not finer than the main cell size leaves the {axis} cells alone, so a waveguide '
                    'crossing the whole domain can refine only across its width.')
    for axis in _MESH_AXES}
_REFINEMENT_AXIS_TIP = ('Cell sizes of this refinement along each axis. Empty boxes use its cell size; a size not finer '
                        'than the main cell size leaves that axis unrefined.')
_REFINEMENT_WHERE_ENTRIES = (('inside', 'Inside the object'), ('edges', 'Along its edges'),
                             ('surface', 'At its surface'))
_REFINEMENT_WHERE_TIP = ("Where the cell size applies (Gmsh tetrahedra only).\n\n"
                         "- Inside the object: the whole object.\n"
                         "- Along its edges: the edges of boxes and the rims of cylinders (spheres have none).\n"
                         "- At its surface: only near its surface, growing coarser to both sides; for a combined "
                         "object its own surface, so a hole stays coarse.\n\n"
                         "Objects Gmsh does not follow (ellipses, polygons, tapered shapes) get no finer cells "
                         "this way.")
_AUTOMATIC_REFINEMENT_TIP = ("Filled in from the automatic sizes when the mesh left Automatic mode. 'Reset to automatic "
                             "sizes' (or choosing Automatic again) recalculates it, also after you changed it.")
_RESET_AUTOMATIC_SIZES_TIP = ('Switch back to Automatic mode: the cell size and the refinements marked automatic are '
                              'recalculated from the model; your own refinements stay.')
_EDIT_AUTOMATIC_SIZES_TIP = ('Switch to Graded mode (Uniform for lattice Boltzmann flow) with these sizes filled into '
                             "the cell size and the refinements, so you can change them. The filled-in refinements are marked automatic: 'Reset to automatic "
                             "sizes' or choosing Automatic again recalculates them.")
_AUTO_RULE_TEXTS = {
    'wavelength': ('From the shortest wavelength: the cell size in the background material, finer inside objects '
                   'whose material has a higher refractive index (metals: by their skin depth).'),
    'physics': (f'From the geometry: the longest domain side divided by {PHYSICS_BASE_DIVISOR:g}, and inside each '
                f'object the physics use its smallest side divided by {PHYSICS_OBJECT_DIVISOR:g}.'),
    'uniform_flow': 'Uniform cells for the lattice Boltzmann flow, sized by the smallest object.'}
_AXIS_MAX_RATIO = Param('max_ratio', 'float', None, label='Maximum growth ratio', unit='1', min=1.0,
                        min_exclusive=True, optional=True,
                        help="Largest size ratio of neighbouring cells along this axis; empty = the mesh's",
                        tip="Largest size ratio between neighbouring cells along this axis. Empty: the mesh "
                            "'Maximum growth ratio'.")
_AXIS_CELL_MODES = (('graded', 'Graded'), ('edges', 'Cell edges listed'), ('segments', 'Segments'))
_AXIS_CELLS_TIP = ('How the cells along this axis are made.\n\n'
                   '- Graded: from the cell sizes, refinements and bands, growing smoothly in between.\n'
                   '- Cell edges listed: every cell edge given by position; nothing else changes them.\n'
                   '- Segments: pieces of the axis, each with a number of cells spaced evenly, growing steadily or '
                   'clustered toward both ends.')
_AXIS_EDGES = Param('edges', 'float_list', (), label='Cell edges', unit='m',
                    help='Increasing cell edge positions from 0 to the domain size along this axis (0 and the end are '
                         'added when missing)',
                    tip='Positions of the cell edges along this axis, increasing, separated by commas. 0 and the '
                        'domain end are added when missing.')
_BAND_PARAMS = (
    Param('lo', 'float', 0.0, label='From', unit='m', help='Start of the refined band along this axis',
          tip='Start of the band along this axis, measured from the domain edge.'),
    Param('hi', 'float', 0.0, label='To', unit='m', help='End of the refined band along this axis',
          tip='End of the band along this axis, measured from the domain edge.'),
    Param('dx', 'float', 5e-9, label='Cell size', unit='m', min=0.0, min_exclusive=True,
          help='Cell size inside the band',
          tip='Cell size wanted between From and To along this axis; the cells grow smoothly outside it.'),
)
_SEGMENT_PROFILE_LABELS = {'uniform': 'Even', 'geometric': 'Growing', 'tanh': 'Clustered at both ends'}
_SEGMENT_PROFILE_TIP = ('How the cells of the segment are spaced.\n\n'
                        '- Even: all cells equal.\n'
                        "- Growing: each cell a fixed factor larger than the previous one; 'Ratio' = last cell / first "
                        'cell (below 1 shrinks).\n'
                        "- Clustered at both ends: small cells at both ends, large in the middle; 'Ratio' = middle cell "
                        '/ end cell.')
_SEGMENT_PARAMS = (
    Param('end', 'float', None, label='End', unit='m', optional=True,
          help='Where the segment ends along this axis; empty = the axis end (last segment only)',
          tip='Where this segment ends, measured from the domain edge; it starts where the previous one ends. Only '
              'the last segment may be left empty: it then ends at the domain edge.'),
    Param('cells', 'int', 10, label='Cells', unit='1', min=1, help='Number of cells of the segment',
          tip='Number of cells in this segment.'),
    Param('ratio', 'float', 1.0, label='Ratio', unit='1', min=0.0, min_exclusive=True,
          help='Growing: last / first cell; clustered: middle / end cell; ignored when even',
          tip="Size ratio of the segment's cells: last / first for Growing, middle / end for Clustered at both ends. "
              'Not used for Even.'),
)
_EDGE_LIST_MAX_CELLS = 500   # switching an axis to listed edges copies the current cells up to this many
# the mesh form's tick box of solver_defaults.memory_check: ticked = 'warning', clear = 'error'
_MEMORY_OVERRIDE = Param(
    'memory_override', 'bool', False, label='Override memory warning',
    help="Ticked: solver_defaults.memory_check 'warning' (describe SolverDefaultsSpec.memory_check), else 'error'",
    tip='The check estimates the memory a model needs before it is built and refuses a model that would not fit.\n\n'
        'Ticked, the model is built and run anyway and the error becomes a warning: for a model whose estimate is '
        'known to be too high. The solvers still stop cleanly when the graphics card really runs out of memory.\n\n'
        'The estimate of a triangle or tetrahedron mesh from its sizes is only approximate: Build mesh makes it '
        'that of the real mesh.')


def _time_estimate_text(estimate, message=''):
    """Mesh-node line of the estimated run time on this computer (a range when it rests on guessed iteration counts),
    or why there is none (the error of an estimate that raised: validation never runs the time estimate)."""
    if estimate is None:
        if isinstance(message, EstimateFailure):
            return f'Run time: not estimated: {message}'
        if not message:
            return 'Run time: not available (see the Validation tab)'
        return ('Run time: not estimated; measure this computer once with "python -m open_sol profile" '
                '(about 30 seconds)')
    text = f'Run time on this computer: about {format_seconds(estimate.seconds_guess)}'
    if estimate.has_guess:
        text += (f' (between {format_seconds(estimate.seconds_low)} and {format_seconds(estimate.seconds_high)}: '
                 'some iteration counts are guesses)')
    text += estimate.outdated_text()
    if estimate.not_estimated:
        text += f"; without {', '.join(estimate.not_estimated)}"
    return text


def _refinement_at(mesh_spec, index, object_name):
    """Refinement `index` of a MeshSpec, still refining `object_name` (KeyError otherwise)."""
    refinements = mesh_spec.refinements
    if not 0 <= index < len(refinements) or refinements[index].object != object_name:
        raise KeyError(f"refinement {index + 1} ({object_name}) changed; select the node again")
    return refinements[index]


def _mesh_axis_at(mesh_spec, index, axis):
    """MeshSpec.axes entry `index`, still for `axis` (KeyError otherwise)."""
    entries = mesh_spec.axes
    if not 0 <= index < len(entries) or entries[index].axis != axis:
        raise KeyError(f"axis options {index + 1} ({axis}) changed; select the node again")
    return entries[index]


def _mesh_axis_item(mesh_spec, index, axis, list_name, item_index):
    """Band / segment `item_index` of the axis entry (list_name 'bands' / 'segments'; KeyError when gone)."""
    items = getattr(_mesh_axis_at(mesh_spec, index, axis), list_name)
    if not 0 <= item_index < len(items):
        raise KeyError(f'{list_name[:-1]} {item_index + 1} of axis {axis} no longer exists')
    return items[item_index]


def _axis_cell_mode(axis_spec):
    """'edges', 'segments' or 'graded' (neither list set) of a MeshAxisSpec."""
    return 'edges' if axis_spec.edges else 'segments' if axis_spec.segments else 'graded'


def _tensor_graded(mesh_spec):
    """True when the mesh is graded by the tensor rules (per-axis refinement sizes, per-axis options): rectangular
    cells, builtin and swept tetrahedra (model meshing.graded_window_edges; swept: only z, the layers)."""
    return mesh_spec.kind not in FREE_MESH_KINDS or (mesh_spec.kind == TETRAHEDRON_MESH and (
        mesh_spec.mesher == 'builtin' or mesh_spec.sweep_axis == 'z'))


def _window_axis_edges(estimate, axis):
    """Float64 window cell edges (physical frame, 0 .. length) of a MeshEstimate along axis (builtin tetrahedra: the
    sizing's axis edges without the shell); None without one (or for a triangle / gmsh tetrahedron mesh)."""
    if estimate is not None and estimate.kind == TETRAHEDRON_MESH and estimate.sizing.axis_edges:
        sizing = estimate.sizing
        edges = sizing.axis_edges['xyz'.index(axis)]
        n_lo, n_hi = (round(sizing.pml_widths[f'{axis}_{side}'] / sizing.h_max) for side in ('lo', 'hi'))
        return edges[n_lo:len(edges) - n_hi]
    if estimate is not None and estimate.kind == TETRAHEDRON_MESH and axis == 'z' and len(estimate.sizing.layer_edges):
        sizing = estimate.sizing   # swept prism layers: the z layer planes without the shell
        n_lo, n_hi = (round(sizing.pml_widths[f'z_{side}'] / sizing.h_max) for side in ('lo', 'hi'))
        return sizing.layer_edges[n_lo:len(sizing.layer_edges) - n_hi]   # a float64 array (meshing.layer_edges)
    if estimate is None or estimate.kind != TENSOR_MESH:
        return None
    edges = {'x': estimate.x_edges, 'y': estimate.y_edges, 'z': estimate.z_edges}[axis]
    if edges is None:
        return None
    lo, hi = int(estimate.npml_sides.get(f'{axis}_lo', 0)), int(estimate.npml_sides.get(f'{axis}_hi', 0))
    return edges[lo:len(edges) - hi]


def _rounded(value):
    """value rounded to 6 significant digits (readable editor text for generated defaults)."""
    return float(f'{value:.6g}')


def _default_axis_edges(current_edges, length):
    """Interior edges of a newly listed axis: the current window edges (up to _EDGE_LIST_MAX_CELLS cells, rounded),
    else 20 even cells; 0 and length are added by the mesher."""
    if current_edges is None or len(current_edges) - 1 > _EDGE_LIST_MAX_CELLS:
        return [_rounded(length * k / 20) for k in range(1, 20)]
    interior = []
    for edge in current_edges[1:-1]:
        edge = _rounded(float(edge))
        if 0.0 < edge < length and (not interior or edge > interior[-1]):
            interior.append(edge)
    return interior


def _axis_length(spec, axis, parameters):
    """Evaluated domain size along axis (ValueError for z in a 2D model; ExpressionError on bad input)."""
    size = getattr(spec.domain, f'size_{axis}')
    if size is None:
        raise ValueError(f'axis {axis} needs a 3D model (set the domain depth)')
    return evaluate_scalar(size, parameters)


def _rounded_size(size):
    """A filled-in automatic size [m] at 4 significant digits (readable in the editors)."""
    return float(f'{size:.4g}')


def _smallest_automatic_size(estimate):
    """Finest size [m] an auto-mode estimate applies: its base size or its finest refinement."""
    return min([estimate.auto_dx] + [size for _object_name, size in estimate.auto_refinements])


def _automatic_sizes_text(estimate):
    """Lines of the 'Automatic sizes' group: the base size, each refined object's size and how much finer, the rule."""
    size_name = 'Maximum element size' if estimate.kind != TENSOR_MESH else 'Cell size'
    lines = [f"{size_name} {format_quantity(estimate.auto_dx, 'm')}"]
    for object_name, size in estimate.auto_refinements:
        lines.append(f"    {object_name}: {format_quantity(size, 'm')}  ({estimate.auto_dx / size:.3g} × finer)")
    if not estimate.auto_refinements and estimate.auto_rule != 'uniform_flow':
        lines.append('    no object is refined')
    lines.append(_AUTO_RULE_TEXTS.get(estimate.auto_rule, ''))
    lines.append('These sizes follow the model: they change with the geometry, materials and wavelength.')
    return '\n'.join(line for line in lines if line)


def _base_cell_size(mesh_spec, parameters):
    """Evaluated 'Cell size' of a MeshSpec, else four times the default refinement size."""
    if mesh_spec.dx is None:   # auto mode without a smallest cell size
        return _REFINEMENT_DX.default * 4
    try:
        return evaluate_scalar(mesh_spec.dx, parameters)
    except ExpressionError:
        return _REFINEMENT_DX.default * 4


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
        spec = self._document.spec
        for kind in MESH_KINDS:
            if not mesh_kind_shown(spec, kind):
                continue
            button = QtWidgets.QPushButton(f'Add mesh: {MESH_KIND_LABELS.get(kind, kind).lower()}')
            problem = mesh_kind_problem(spec, kind)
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
            memory_label.setText(memory_estimate_text(
                self._document.memory_estimate(), self._document.memory_budget, self._document.host_memory_budget,
                solver_backend(self._document.spec)) + '\n' + _time_estimate_text(*self._document.time_estimate()))
        refresh()
        self._refreshers.append(refresh)

    def _meshes_overview_html(self):
        """One rich-text line per mesh: swatch, name, kind and size, the physics on it (the first: default)."""
        spec = self._document.spec
        lines = []
        for index, mesh_spec in enumerate(spec.meshes):
            users = ', '.join(physics.name for physics in spec.physics_on(mesh_spec.name))
            estimate = self._document.mesh_estimate(mesh_spec.name)[0]
            default = ' (default)' if index == 0 else ''
            lines.append(f'{mesh_swatch_html(mesh_color(spec, mesh_spec.name))} '
                         f'<b>{html.escape(mesh_spec.name)}</b>{default}: '
                         f'{html.escape(mesh_summary_text(mesh_spec, estimate))}; used by '
                         f'{html.escape(users) if users else "<i>no physics (not built)</i>"}')
        return '<br>'.join(lines)

    def _build_mesh(self, path, layout):
        spec = self._document.spec
        mesh_spec = spec.mesh_by_name(path[1])
        badge = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        layout.addWidget(badge)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        users = CheckList(self._mesh_user_entries(spec),
                          [physics.name for physics in spec.physics_on(mesh_spec.name)], _MESH_USERS_TIP)
        users.value_committed.connect(self._set_mesh_users)
        form.addRow(tip_label('Used by', _MESH_USERS_TIP), users)

        def refresh_users():
            current = self._document.spec
            mesh_name = self._form_mesh(current).name
            users.set_value([physics.name for physics in current.physics_on(mesh_name)])
            default = current.meshes[0].name == mesh_name
            on_mesh = [physics.name for physics in current.physics_on(mesh_name)]
            badge.setText(mesh_badge_html(current, mesh_name, ('default mesh; ' if default else '')
                                          + (f"used by {', '.join(on_mesh)}" if on_mesh else 'unused: not built')))
        refresh_users()
        self._refreshers.append(refresh_users)
        ctx = self._context()
        kinds = tuple(kind for kind in MESH_KINDS if mesh_kind_shown(spec, kind) or kind == mesh_spec.kind)
        mesh_params = tuple(replace(param, choices=kinds, choice_labels=tuple(entry for entry in param.choice_labels
                                                                              if entry[0] in kinds))
                            if param.name == 'kind' else param for param in MESH_PARAMS)
        mesh_form = ParamForm(mesh_params, self._mesh_values(), ctx, self._set_mesh_value)
        mesh_form.set_placeholder('outer_dx', 'off')
        mesh_form.set_placeholder('h_min', 'maximum size / 100')   # its number: _show_mesh_numbers
        layout.addWidget(_group('Mesh', mesh_form))

        def refresh_mesh_form():
            self._show_mesh_numbers(mesh_form)
            mesh_form.refresh(self._mesh_values())
        refresh_mesh_form()
        self._refreshers.append(refresh_mesh_form)
        if mesh_spec.mode == 'auto':   # a mode edit rebuilds the form
            layout.addWidget(self._automatic_sizes_group())
        size_points_label = wrapped_label()   # MeshSpec.size_points, read only (adaptive refinement writes them)
        size_points_label.setToolTip(rich_tooltip(
            'Element sizes the adaptive mesh refinement placed at the nodes of the elements it refined (kept with '
            'the mesh, e.g. by Keep adapted mesh). Each one makes the triangles near that point at most that size.'))
        layout.addWidget(size_points_label)

        def refresh_size_points():
            count = len(self._form_mesh(self._document.spec).size_points)
            size_points_label.setText(f'Size points: {count:,} from mesh refinement')
            size_points_label.setVisible(count > 0)
        refresh_size_points()
        self._refreshers.append(refresh_size_points)
        graded_boxes = [self._refinements_group(spec, mesh_spec, ctx)]
        if _tensor_graded(mesh_spec) or mesh_spec.axes:   # elsewhere shown only to remove them
            graded_boxes.append(self._mesh_axes_group(spec, mesh_spec, ctx))
        for graded_box in graded_boxes:
            layout.addWidget(graded_box)
            self._refreshers.append(partial(
                lambda box: box.setEnabled(self._form_mesh(self._document.spec).mode in _REFINED_MESH_MODES),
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
        return {'memory_override': memory_check_level(self._document.spec) != 'error'}

    def _set_memory_override(self, _name, overridden):
        """The mesh form's tick box: solver_defaults.memory_check 'warning' (ticked) / 'error'."""
        self._set_solver_default('memory_check', 'warning' if overridden else 'error')

    def _memory_override_offered(self) -> bool:
        """True on the form of the mesh the memory budget issue is reported at (document.memory_verdict), while the
        estimate is over a budget or the override is on (so it can be taken back)."""
        verdict = self._document.memory_verdict()
        if verdict is None or verdict.mesh != self._form_mesh(self._document.spec).name:
            return False
        return verdict.over or memory_check_level(self._document.spec) != 'error'

    def _mesh_methods_html(self, mesh_spec):
        """'Methods on this mesh' rich text: per physics on the mesh whose type has a mesh_method, how it solves on this
        mesh kind, then what that method cannot handle here (warning colour); '' when none has one."""
        spec = self._document.spec
        parameters = self._document.parameters()
        lines = []
        for physics in spec.physics_on(mesh_spec.name):
            try:
                physics_type = self._registry.physics_type(physics.type)
            except KeyError:   # reported by validation
                continue
            if physics_type.mesh_method is None:
                continue
            settings = fill_defaults(physics_type.settings, physics.settings if isinstance(physics.settings, dict)
                                     else {})
            text, problems = physics_type.mesh_method(spec, physics, settings, mesh_spec.kind, parameters)
            lines.append(f'<b>{html.escape(physics.name)}</b> ({html.escape(physics_type.label)}): '
                         f'{html.escape(text)}')
            lines.extend(f'<span style="color:{_LEVEL_COLORS["warning"]}"><b>Warning:</b></span> '
                         f'{html.escape(problem)}' for problem in problems)
        return '<br>'.join(lines)

    def _show_mesh_numbers(self, mesh_form):
        """Numbers of the mesh form's derived and empty fields: the defaults and resolved values as placeholders, an
        empty auto cell size / minimum element size as '= value'; the wavelength rows greyed out outside auto mode
        (points per wavelength also under a rule without a wavelength or while the cell size is set)."""
        document = self._document
        mesh_spec = self._form_mesh(document.spec)
        estimate, _error = document.mesh_estimate(mesh_spec.name)
        try:
            resolved = mesh_values(mesh_spec, document.parameters())
        except (ValueError, KeyError, TypeError, ExpressionError):   # reported by the editors / validation
            resolved = {}
        auto = mesh_spec.mode == 'auto'
        # auto: dx is the smallest cell size, empty = the rule alone (read back as its finest size)
        auto_sizes = auto and estimate is not None and estimate.auto_dx is not None
        mesh_form.set_placeholder('dx', 'from the automatic rule' if auto else 'required')
        mesh_form.set_empty_value('dx', _smallest_automatic_size(estimate) if auto_sizes else None)
        # the physics-controlled / uniform-flow rules resolve no wavelength (a wavelength_min value switches to it)
        by_wavelength = estimate is None or estimate.auto_rule in ('', 'wavelength')
        mesh_form.set_row_enabled('wavelength_min', auto)
        mesh_form.set_row_enabled('points_per_wavelength', auto and by_wavelength and mesh_spec.dx is None)
        kind_defaults = MESH_KIND_DEFAULTS.get(mesh_spec.kind, MESH_KIND_DEFAULTS[TENSOR_MESH])
        for name in ('max_ratio', 'points_per_wavelength'):
            mesh_form.set_placeholder(name, f'{kind_defaults[name]:g}  (default)')
        max_ratio = resolved.get('max_ratio')
        mesh_form.set_placeholder('outer_ratio', 'the maximum growth ratio' if max_ratio is None
                                  else f'{max_ratio:g}  (the maximum growth ratio)')
        wavelength = estimate.wavelength_min if auto and estimate is not None else None
        if wavelength is not None:
            wavelength_text = f"{format_quantity(wavelength, 'm')}  (from the physics '{estimate.wavelength_source}')"
        elif auto and not by_wavelength:
            wavelength_text = 'none: no wave physics on this mesh (a value sizes the cells by it)'
        else:
            wavelength_text = 'from the physics'
        mesh_form.set_placeholder('wavelength_min', wavelength_text)
        # an empty minimum element size reads back '= maximum size / 100' (the sizing rule): the maximum from the
        # estimate, else (estimate failed, e.g. too many elements) the cell size itself outside auto mode
        maximum_size = None
        if estimate is not None and estimate.kind in FREE_MESH_KINDS:
            maximum_size = estimate.sizing.h_max
        elif mesh_spec.kind in FREE_MESH_KINDS and not auto:
            maximum_size = resolved.get('dx')
        mesh_form.set_empty_value('h_min', None if maximum_size is None else maximum_size / 100.0)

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

        def current_estimate():
            return self._document.mesh_estimate(self._form_mesh(self._document.spec).name)

        def refresh():
            estimate, error = current_estimate()
            button.setEnabled(estimate is not None and estimate.auto_dx is not None)
            if error:
                sizes_label.setText(f'Not available: {error}')
            elif estimate is None or estimate.auto_dx is None:
                sizes_label.setText('Not available: no mesh estimate.')
            else:
                sizes_label.setText(_automatic_sizes_text(estimate))

        def edit():
            estimate, _error = current_estimate()
            uniform = estimate is not None and estimate.auto_rule == 'uniform_flow'
            self._set_mesh_mode('uniform' if uniform else 'nonuniform')
        _on_click(button, edit)
        refresh()
        self._refreshers.append(refresh)
        return box

    def _element_build_group(self, kind):
        """'Triangles' / 'Tetrahedra' group of an element mesh form: Build mesh (the mesher alone, on the worker;
        the industry-standard build-all step) and the state of the elements the canvas shows (tetrahedra: cut by its
        shown plane)."""
        noun = 'tetrahedra' if kind == TETRAHEDRON_MESH else 'triangles'
        auto_limit = AUTO_PREVIEW_MAX_TETRAHEDRA if kind == TETRAHEDRON_MESH else AUTO_PREVIEW_MAX_ELEMENTS
        button = QtWidgets.QPushButton('Build mesh')
        button.setToolTip(rich_tooltip(
            f'Make the {noun} of this mesh now and show them in the mesh view, without building the model'
            + (' (cut by the shown layer or cut plane).' if kind == TETRAHEDRON_MESH else '.')
            + f'\n\nBuilding the model makes the same {noun} (the mesher gives the same mesh for the same model).'))
        status = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        box = QtWidgets.QGroupBox(noun.capitalize())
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

    def _mesh_user_entries(self, spec):
        """(physics name, 'name (type label)', tooltip naming its current mesh) of every physics of the model."""
        entries = []
        for physics in spec.physics:
            physics_type = self._physics_type_named(spec, physics.name)
            type_label = physics_type.label if physics_type is not None else str(physics.type)
            current = physics_mesh_name(spec, physics) or physics.mesh
            entries.append((physics.name, f'{physics.name}  ({type_label})', f"Now on mesh '{current}'."))
        return entries

    def _set_mesh_users(self, checked):
        """Move newly ticked physics onto the form's mesh and unticked ones to the default mesh (one edit)."""
        def apply(spec):
            mesh_name = self._form_mesh(spec).name
            default = spec.meshes[0].name
            on_mesh = {physics.name for physics in spec.physics_on(mesh_name)}
            for physics in spec.physics:
                if physics.name in checked and physics.name not in on_mesh:
                    physics.mesh = '' if mesh_name == default else mesh_name
                elif physics.name not in checked and physics.name in on_mesh:
                    if mesh_name == default:
                        raise ValueError(f"'{physics.name}' is on the default mesh: choose another mesh in its Mesh "
                                         'setting to move it')
                    physics.mesh = ''
        self._commit('physics', apply, 'Set the physics of a mesh', rebuild=True)

    def _refinements_group(self, spec, mesh_spec, ctx):
        box = QtWidgets.QGroupBox('Refinements (graded and automatic modes)')
        grid = QtWidgets.QGridLayout(box)
        grid.addWidget(tip_label('Object', _REFINEMENT_OBJECT_TIP), 0, 0)
        for column, param in enumerate((_REFINEMENT_DX, _REFINEMENT_MARGIN), start=1):
            grid.addWidget(param_row_label(param), 0, column)
        object_entries = [(geometry_object.name, geometry_object.name) for geometry_object in spec.geometry]
        gmsh_tetrahedra = mesh_spec.kind == TETRAHEDRON_MESH and mesh_spec.mesher == 'gmsh'
        for index, refinement in enumerate(mesh_spec.refinements):
            # main row, then the per-axis sizes (tensor meshes, or while set), then where (gmsh tetrahedra, or while set)
            row = 3 * index + 1
            object_name = refinement.object
            if _tensor_graded(mesh_spec) or any(getattr(refinement, param.name) is not None
                                                for param in _REFINEMENT_AXIS_DX.values()):
                grid.addWidget(tip_label('Per axis', _REFINEMENT_AXIS_TIP), row + 1, 0,
                               QtCore.Qt.AlignmentFlag.AlignRight)
                grid.addWidget(self._refinement_axis_row(spec, index, refinement, ctx), row + 1, 1, 1, 2)
            if gmsh_tetrahedra or refinement.where != 'inside':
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
        add_button.setToolTip('' if spec.geometry else 'Add a geometry object first')
        _on_click(add_button, self._add_refinement)
        grid.addWidget(add_button, 3 * len(mesh_spec.refinements) + 1, 0, 1, 4)
        if mesh_spec.mode != 'auto' and any(refinement.automatic for refinement in mesh_spec.refinements):
            reset_button = QtWidgets.QPushButton('Reset to automatic sizes')
            reset_button.setToolTip(rich_tooltip(_RESET_AUTOMATIC_SIZES_TIP))
            _on_click(reset_button, partial(self._set_mesh_mode, 'auto'))
            grid.addWidget(reset_button, 3 * len(mesh_spec.refinements) + 2, 0, 1, 4)
        box.setEnabled(mesh_spec.mode in _REFINED_MESH_MODES)
        return box

    def _refinement_axis_row(self, spec, index, refinement, ctx):
        """Row widget of one refinement's dx_x / dx_y (/ dx_z in 3D or while set) editors."""
        row_widget = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        for axis in _MESH_AXES:
            param = _REFINEMENT_AXIS_DX[axis]
            value = getattr(refinement, param.name)
            if axis == 'z' and not spec.is_3d and value is None:
                continue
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
        box = QtWidgets.QGroupBox('Per-axis options (graded and automatic modes)')
        box_layout = QtWidgets.QVBoxLayout(box)
        box_layout.addWidget(hint_label('Options for one axis: its own growth ratio, finer bands between two '
                                        'coordinates, or cells given directly.'
                                        + (' Rectangular cells and built-in tetrahedra only: remove them on this '
                                           'mesh.' if not _tensor_graded(mesh_spec) else '')))
        for index, axis_spec in enumerate(mesh_spec.axes):
            box_layout.addWidget(self._mesh_axis_box(index, axis_spec, ctx))
        present = {axis_spec.axis for axis_spec in mesh_spec.axes}
        buttons = []
        for axis in (_MESH_AXES if spec.is_3d else _MESH_AXES[:2]):
            if axis not in present and _tensor_graded(mesh_spec):
                button = QtWidgets.QPushButton(f'Add {axis} options')
                _on_click(button, partial(self._add_mesh_axis, axis))
                buttons.append(button)
        box_layout.addLayout(_button_row(*buttons))
        box.setEnabled(mesh_spec.mode in _REFINED_MESH_MODES)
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
            bands.setToolTip('Bands are not used while the cells of this axis are given directly.')
        box_layout.addWidget(bands)
        remove_button = QtWidgets.QPushButton(f'Remove {axis} options')
        _on_click(remove_button, partial(self._remove_mesh_axis, index, axis))
        box_layout.addWidget(remove_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        return box

    def _mesh_bands_widget(self, index, axis, bands, ctx):
        widget = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(tip_label('Refined bands', 'Bands between two coordinates of this axis with a finer cell '
                                                   'size; only this axis is refined there.'), 0, 0, 1, 4)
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
        profile_entries = [(profile, _SEGMENT_PROFILE_LABELS.get(profile, profile)) for profile in SEGMENT_PROFILES]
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

    def _line_block_fits(self):
        """True when a line-block solver could take a job of a physics in this model and study."""
        try:
            solver_type = self._registry.solver_type('line_block')
        except KeyError:
            return False
        values = fill_defaults(solver_type.params, with_default_precision(self._document.spec, solver_type, {}))
        return any(not reason for _physics, _role, reason
                   in solver_fits(self._document.spec, self._registry, solver_type, values))

    def _update_mesh_estimate(self, label):
        """Estimate of the form's mesh: size, its memory part and the whole model's, sizes, absorbing layer, step."""
        document = self._document
        mesh_name = self._form_mesh(document.spec).name
        estimate, error = document.mesh_estimate(mesh_name)
        if error:
            label.setText(f'Mesh estimate failed: {error}')
            mark_invalid(label, error)
            return
        mark_invalid(label, None)
        if estimate is None:
            label.setText('No mesh estimate.')
            return
        backend = solver_backend(document.spec)
        used = mesh_name in {mesh_spec.name for mesh_spec in document.spec.used_meshes()}
        memory_lines = ([memory_estimate_text(document.mesh_memory_estimate(mesh_name), document.memory_budget,
                                               document.host_memory_budget, backend,
                                               scope='This mesh and its physics:')]
                        if used and several_meshes(document.spec) else [])
        memory_lines.append(memory_estimate_text(document.memory_estimate(), document.memory_budget,
                                                  document.host_memory_budget, backend,
                                                  scope='Whole model:' if several_meshes(document.spec)
                                                  else 'Estimated'))
        memory_lines.append(_time_estimate_text(*document.time_estimate()))
        if not used:
            memory_lines.insert(0, 'Not built: no physics runs on this mesh.')
        if estimate.kind == TRIANGLE_MESH:
            sizing = estimate.sizing
            lines = [f'{estimate.n_elements:,} triangles, {estimate.n_nodes:,} nodes (the built mesh)'
                     if estimate.counts_built else
                     f'About {estimate.n_elements:,} triangles, {estimate.n_nodes:,} nodes (estimate from the sizes)',
                     *memory_lines,
                     f"Element size {format_quantity(sizing.h_min, 'm')} (minimum) to "
                     f"{format_quantity(sizing.h_max, 'm')} (maximum), growth rate {sizing.growth:g}",
                     'The memory estimate is that of these triangles.' if estimate.counts_built else
                     'The triangles themselves are made by Build mesh or when the model is built; the memory '
                     'estimate then uses their real number.']
        elif estimate.kind == TETRAHEDRON_MESH:
            sizing = estimate.sizing
            swept = bool(sizing.sweep_axis)
            builtin = sizing.mesher == 'builtin' and not swept
            counted = ('the built mesh' if estimate.counts_built else
                       'exact: grid boxes split into 6' if builtin else
                       f'estimate: triangles x 3 x {len(sizing.layer_edges) - 1} z layers' if swept
                       else 'estimate from the sizes')
            # builtin: its finest grid cell (h_min unused); swept: the thinnest layer or smallest triangle
            smallest = estimate.dx_min if builtin or swept else sizing.h_min
            lines = [f"{'' if estimate.counts_built else 'About '}{estimate.n_elements:,} tetrahedra, "
                     f'{estimate.n_nodes:,} nodes, {estimate.n_edges:,} edges ({counted})', *memory_lines,
                     f"Element size {format_quantity(smallest, 'm')} (minimum) to "
                     f"{format_quantity(sizing.h_max, 'm')} (maximum), growth rate {sizing.growth:g}",
                     'The memory estimate is that of these tetrahedra.' if estimate.counts_built else
                     'The tetrahedra themselves are made by Build mesh or when the model is built; the memory '
                     'estimate then uses their real number.']
        else:
            z_text = f' × {estimate.nz}' if estimate.dz_cells is not None else ''   # 3D
            lines = [f'Grid {estimate.nx} × {estimate.ny}{z_text} = {estimate.n_cells:,} cells', *memory_lines,
                     f"Cell size {format_quantity(estimate.dx_min, 'm')} to {format_quantity(estimate.dx_max, 'm')} "
                     f"({'uniform' if estimate.uniform else 'graded'})",
                     f'Absorbing layer: {face_cell_counts_text(estimate.npml_sides)} cells',
                     f"Time step {format_quantity(estimate.dt, 's')}" if estimate.dt is not None
                     else 'No time step (no physics on this mesh runs in time)']
        if estimate.wavelength_min is not None:   # auto mode
            origin = ("from the 'Shortest wavelength' setting" if estimate.wavelength_source == 'mesh'
                      else f"from the physics '{estimate.wavelength_source}'")
            lines.append(f"Shortest wavelength {format_quantity(estimate.wavelength_min, 'm')} ({origin})")
        if estimate.note:   # why the grid differs from the requested mode
            lines.append(estimate.note)
        if estimate.custom_axes:
            lines.append(f"Cells given directly along {', '.join(estimate.custom_axes)}")
        hint = line_block_hint(estimate)
        if hint and self._line_block_fits():
            lines.append(hint)
        label.setText('\n'.join(lines))

    def _mesh_values(self):
        mesh = self._form_mesh(self._document.spec)
        return {param.name: getattr(mesh, param.name) for param in MESH_PARAMS}

    def _set_mesh_value(self, attribute, value):
        """Set a MESH_PARAMS field of the form's mesh; a kind or mesher change rebuilds (its groups depend on them:
        _tensor_graded)."""
        if attribute == 'mode':
            self._set_mesh_mode(value)
            return
        self._commit('mesh', lambda spec: setattr(self._form_mesh(spec), attribute, value),
                     f'Set mesh: {_form_label_of(MESH_PARAMS, attribute)}',
                     rebuild=attribute in ('kind', 'mesher', 'sweep_axis'))

    def _set_mesh_mode(self, mode):
        """Set the mesh mode: entering auto keeps the cell size (auto's smallest cell size) and drops the automatic
        refinements; leaving auto to graded fills in its sizes (refinements marked automatic), to uniform keeps a set
        cell size, else fills in the smallest automatic size."""
        form_mesh = self._form_mesh(self._document.spec)
        estimate, error = self._document.mesh_estimate(form_mesh.name)
        auto_dx = None if estimate is None else estimate.auto_dx
        leaving_auto = form_mesh.mode == 'auto' and mode != 'auto'
        keeps_dx = mode == 'uniform' and form_mesh.dx is not None   # auto's smallest size = the uniform size
        fills_in = leaving_auto and not keeps_dx

        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            own_refinements = [refinement for refinement in mesh_spec.refinements if not refinement.automatic]
            if mode == 'auto':
                mesh_spec.refinements = own_refinements
            elif fills_in and auto_dx is not None:
                if mode == 'nonuniform':   # uniform meshes ignore refinements
                    mesh_spec.dx = _rounded_size(auto_dx)
                    mesh_spec.refinements = [RefinementSpec(object_name, _rounded_size(size), automatic=True)
                                             for object_name, size in estimate.auto_refinements] + own_refinements
                else:
                    mesh_spec.dx = _rounded_size(_smallest_automatic_size(estimate))
            mesh_spec.mode = mode
        changed = self._commit('mesh', apply, f"Set mesh: {_form_label_of(MESH_PARAMS, 'mode')}", rebuild=True)
        if changed and fills_in and auto_dx is None:
            self._report(f'Automatic sizes not filled in: {error or "no mesh estimate"}')

    def _set_refinement(self, index, object_name, attribute, value):
        def apply(spec):
            setattr(_refinement_at(self._form_mesh(spec), index, object_name), attribute, value)
        self._commit('mesh', apply, f'Set refinement {index + 1} {attribute}', rebuild=attribute == 'object')

    def _remove_refinement(self, index, object_name):
        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            _refinement_at(mesh_spec, index, object_name)
            del mesh_spec.refinements[index]
        self._commit('mesh', apply, f'Remove refinement {index + 1}', rebuild=True)

    def _add_refinement(self):
        parameters = self._document.parameters()

        def apply(spec):
            if not spec.geometry:
                raise ValueError('add a geometry object first')
            mesh_spec = self._form_mesh(spec)
            mesh_spec.refinements.append(RefinementSpec(object=spec.geometry[0].name,
                                                        dx=_base_cell_size(mesh_spec, parameters) / 4))
        self._commit('mesh', apply, 'Add refinement', rebuild=True)

    def _add_mesh_axis(self, axis):
        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            if any(axis_spec.axis == axis for axis_spec in mesh_spec.axes):
                raise ValueError(f'axis {axis} has options already')
            mesh_spec.axes.append(MeshAxisSpec(axis=axis))
        self._commit('mesh', apply, f'Add {axis} axis options', rebuild=True)

    def _remove_mesh_axis(self, index, axis):
        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            _mesh_axis_at(mesh_spec, index, axis)
            del mesh_spec.axes[index]
        self._commit('mesh', apply, f'Remove {axis} axis options', rebuild=True)

    def _set_mesh_axis(self, index, axis, attribute, value, rebuild=False):
        def apply(spec):
            setattr(_mesh_axis_at(self._form_mesh(spec), index, axis), attribute, value)
        self._commit('mesh', apply, f'Set axis {axis} {attribute}', rebuild=rebuild)

    def _set_mesh_axis_cells(self, index, axis, mode):
        """Switch an axis between graded cells, listed edges (the current window cells, if few) and one segment."""
        estimate, _error = self._document.mesh_estimate(self._form_mesh(self._document.spec).name)
        parameters = self._document.parameters()

        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            axis_spec = _mesh_axis_at(mesh_spec, index, axis)
            length = _axis_length(spec, axis, parameters)
            current_edges = _window_axis_edges(estimate, axis)
            axis_spec.edges = _default_axis_edges(current_edges, length) if mode == 'edges' else []
            n_cells = (len(current_edges) - 1 if current_edges is not None
                       else max(1, round(length / _base_cell_size(mesh_spec, parameters))))
            axis_spec.segments = [MeshSegmentSpec(cells=n_cells)] if mode == 'segments' else []
        self._commit('mesh', apply, f'Set axis {axis} cells', rebuild=True)

    def _add_mesh_band(self, index, axis):
        parameters = self._document.parameters()

        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            length = _axis_length(spec, axis, parameters)
            _mesh_axis_at(mesh_spec, index, axis).bands.append(
                MeshBandSpec(lo=_rounded(0.4 * length), hi=_rounded(0.6 * length),
                             dx=_rounded(_base_cell_size(mesh_spec, parameters) / 4)))
        self._commit('mesh', apply, f'Add band to axis {axis}', rebuild=True)

    def _add_mesh_segment(self, index, axis):
        """Append a segment; an open-ended last segment first gets an end halfway to the axis end."""
        parameters = self._document.parameters()

        def apply(spec):
            segments = _mesh_axis_at(self._form_mesh(spec), index, axis).segments
            if segments and segments[-1].end is None:
                start = segments[-2].end if len(segments) > 1 else 0.0
                if start is None:
                    raise ValueError(f'set the end of segment {len(segments) - 1} first')
                start = evaluate_scalar(start, parameters)
                segments[-1].end = _rounded(0.5 * (start + _axis_length(spec, axis, parameters)))
            segments.append(MeshSegmentSpec(cells=10))
        self._commit('mesh', apply, f'Add segment to axis {axis}', rebuild=True)

    def _set_mesh_axis_item(self, index, axis, list_name, item_index, attribute, value):
        def apply(spec):
            setattr(_mesh_axis_item(self._form_mesh(spec), index, axis, list_name, item_index), attribute, value)
        self._commit('mesh', apply, f'Set axis {axis} {list_name[:-1]} {item_index + 1} {attribute}')

    def _remove_mesh_axis_item(self, index, axis, list_name, item_index):
        """Remove a band / segment; when the last segment goes, the new last one ends at the axis end."""
        def apply(spec):
            mesh_spec = self._form_mesh(spec)
            _mesh_axis_item(mesh_spec, index, axis, list_name, item_index)
            items = getattr(_mesh_axis_at(mesh_spec, index, axis), list_name)
            del items[item_index]
            if list_name == 'segments' and items and item_index == len(items):
                items[-1].end = None
        self._commit('mesh', apply, f'Remove {list_name[:-1]} {item_index + 1} of axis {axis}', rebuild=True)
