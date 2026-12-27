"""Texts of the model canvas, shared by both GUIs (Qt `gui.canvas.ModelCanvas`, browser `web.scene_api`): titles,
banner, legend lines of the geometry / mesh views, the mesh badge, the cursor readouts and the element-mesh status.
Plain text unless the name says html (the Qt canvas escapes plain lines into its rich-text legend; the browser sets
them as text). Qt-free; the wording of the Qt canvas is the reference."""
import html
import math

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..viz.common import length_unit
from .canvas_field import field_title
from .canvas_model import MESH_LINE_MIN_PX, VIEW_CUT_AXIS, VIEW_NAMES
from .form_text import face_cell_counts_text, format_quantity
from .mesh_texts import (coupling_mesh_text, field_mesh_name, mesh_badge_html, mesh_color, mesh_summary_text,
                         several_meshes)
from .results_field import labelled_field
from .results_study import convergence_report, results_level_text

BANNER_PROBLEMS_MAX = 4
SIDE_VIEW_EDIT_HINT = 'Front / Side views select and highlight only: draw and move shapes in the Top (xy) view.'
FIELD_VIEW_HINT = 'Hover for values; Results panel: colormap, snapshots, line profile, show mesh.'
NO_FIELD_TEXT = 'No field to show yet: build / compute, then pick a field in the Results panel.'
SIDE_CUT_LEGEND = 'The field is a side cut of the earlier 3D model: no outlines (build / compute again).'

# tooltips of the canvas controls (plain text; Qt wraps them with forms.rich_tooltip)
VIEW_TIP = ('3D models: Top shows one layer of the stack (or every footprint) and is where shapes are drawn and '
            'moved. Front and Side show the vertical cut through the model at the chosen y or x: select and highlight '
            'there; z faces can be clicked. Showing a result field, it chooses the cut plane of the Results panel.')
LAYER_TIP = ('3D models: the layer of the stack shown and edited. Objects drawn while a layer is chosen get its bottom '
             'and top height; "All layers" shows every object\'s footprint and draws full-height objects.')
CUT_TIP = ('Position of the cut shown (a result field in the Top view: its height z). The arrows step one mesh cell; '
           'a vertical cut is the dashed line of the Top view, which can be dragged.')
STRETCH_TIP = ('Scale the height to fill the view, so thin layers become visible. The z axis is then not to scale '
               'with the horizontal axis.')
# 3D preview
PREVIEW_TIP = ('Perspective picture of the model: drag with the left mouse button to turn it, with the right one to '
               'zoom.\n\nView only: objects are drawn and edited on the canvas. Dashed outlines are objects cut out of '
               '(or intersected with) another in a combination.')
PREVIEW_STRETCH_TIP = ('Draw the height larger, so thin layers become visible. The height is then not to scale with '
                       'the width.')
PREVIEW_PLANES_TIP = (
    'Show the field chosen in Results on three cuts through the model in one colour scale: the cut plane chosen '
    'there, and the middle of the model across the other two directions.\n\n'
    '- The objects are then drawn as outlines only.\n'
    '- Colours follow the colormap and symmetric-limits choice of Results.\n'
    '- The planes show the current results (after a build or a computation), not the edited model.')
PREVIEW_RESET_TIP = 'Back to the starting viewing direction and zoom.'
PREVIEW_EXPORT_TIP = 'Save the picture as shown (PNG, PDF or SVG).'
PREVIEW_NOTHING_TEXT = 'Nothing to export: the 3D preview shows no model'
CANVAS_NOTHING_TEXT = 'Nothing to export: the canvas shows no model'   # Export plot of an invalid model
PREVIEW_EXPORT_TYPES = (('PNG image', '.png'), ('PDF document', '.pdf'), ('SVG image', '.svg'))   # Export image


# ---- titles ----
def view_title(model):
    """' (front view, y = 1.5 µm)' title suffix of a side view, '' in the top view."""
    if model.view == 'xy':
        return ''
    cut_text = f'{model.cut_axis} = {model.cut / model.scale:.4g} {model.unit}'
    return f' ({VIEW_NAMES[model.view].lower()} view, {cut_text})'


def sweep_title(model):
    """' at w = 1.2e-06' title suffix of the shown sweep values, '' at the model values."""
    if model.sweep_value is None:
        return ''
    return ' at ' + ', '.join(f'{name} = {value:.6g}' for name, value in model.sweep_value)


def geometry_title(spec, model):
    return f'{spec.title} — geometry{view_title(model)}{sweep_title(model)}'


def mesh_title(spec, model):
    mesh_text = f" '{model.mesh_name}'" if several_meshes(spec) else ''
    return f'Mesh{mesh_text}{view_title(model)}{sweep_title(model)}'


# ---- banner and legend ----
def banner_lines(edit_message, problems):
    """Banner lines: the last edit message, then up to BANNER_PROBLEMS_MAX evaluation problems and a count of the
    rest."""
    lines = [edit_message] if edit_message else []
    lines.extend(problems[:BANNER_PROBLEMS_MAX])
    if len(problems) > BANNER_PROBLEMS_MAX:
        lines.append(f'… and {len(problems) - BANNER_PROBLEMS_MAX} more problems (see the Validation tab)')
    return lines


def materials_legend(preview):
    """Material legend of a material_preview: None without one, a text without materials, else {names, colors,
    uncovered} (colour = position among the preview's names)."""
    from .canvas_scene import material_color
    if preview is None:
        return None
    index_image, names, _ = preview
    if not names:
        return 'No materials (empty cells are vacuum-like).'
    return {'names': list(names), 'colors': [material_color(index) for index in range(len(names))],
            'uncovered': bool((index_image == 0).any())}


def materials_legend_html(legend):
    """Rich-text line of materials_legend (swatches + names), or the escaped text."""
    if isinstance(legend, str):
        return html.escape(legend)
    swatches = ' '.join(f'<span style="background-color:{color}">&nbsp;&nbsp;&nbsp;</span> {html.escape(name)}'
                        for name, color in zip(legend['names'], legend['colors']))
    uncovered = ' · white: no material' if legend['uncovered'] else ''
    return f'Materials: {swatches}{uncovered}'


def absorbing_text(model, kind):
    """Legend line of canvas_model.absorbing_layer's ring kind ('' without a ring or absorbing cells)."""
    if kind == 'triangles':
        return f'Absorbing layer (grey ring): {model.mesh.sizing.pml_layers} element layers'
    if kind == 'tetrahedra':
        return 'Absorbing layer (grey shell): meshed with tetrahedra like the window'
    if kind == 'cells' and any(model.mesh.npml_sides.values()):
        return 'Absorbing layer (grey ring): ' + face_cell_counts_text(model.mesh.npml_sides) + ' cells'
    return ''


def view_links_text(model, last_side_view):
    """3D legend line of the cross-links: the top view's dashed cut line of the last side view, a side view's shaded
    Top-view layer ('' in the top view before a side view was shown)."""
    if model.view == 'xy':
        if last_side_view is None:
            return ''
        return f'Dashed purple line: the cut of the {VIEW_NAMES[last_side_view]} view (drag it to move the cut).'
    return (f'{VIEW_NAMES[model.view]} view: the objects cut by the plane {model.cut_axis} = '
            f'{model.cut / model.scale:.4g} {model.unit}. {SIDE_VIEW_EDIT_HINT} Double-click a layer to make it '
            "the Top view's layer (shaded blue).")


def cut_line(model, last_side_view, cuts):
    """Top view: (axis 'x' | 'y', position [m], high [m]) of the last side view's draggable cut line, None without."""
    from .canvas_model import cut_position
    if model.view != 'xy' or last_side_view is None or model.size_z is None:
        return None
    axis = VIEW_CUT_AXIS[last_side_view]
    return axis, cut_position(model, axis, cuts), model.size_x if axis == 'x' else model.size_y


# ---- mesh view texts ----
# the mesh views' drawing rule (canvas_model.mesh_view), a legend line of every drawn tensor / element mesh
MESH_SHADE_TEXT = (f'Lines closer than {MESH_LINE_MIN_PX:g} screen pixels show as a grey shade (darker: more lines per '
                   'pixel); zoom in to see them one by one.')


def tensor_mesh_texts(model, mesh):
    """Legend lines of a tensor mesh (the Mesh node's estimate wording): sizes, z cells (3D), the drawing rule."""
    u_axis, v_axis = model.scene_axes
    # MeshEstimate.dt is the Courant step of a physics stepping on the grid; None says nothing of the others (a
    # transient heat study's own dt): no time step text then
    dt_text = '' if mesh.dt is None else f"; Courant time step {format_quantity(float(mesh.dt), 's')}"
    z_count = f' × {mesh.nz}' if mesh.dz_cells is not None else ''
    lines = [f'{mesh.nx} × {mesh.ny}{z_count} = {int(mesh.n_cells):,} cells (absorbing layer included), '
             f'{"uniform" if mesh.uniform else "graded"}; cell size '
             f"{format_quantity(float(mesh.dx_min), 'm')} to {format_quantity(float(mesh.dx_max), 'm')}{dt_text}"]
    if mesh.dz_cells is not None:   # 3D: the top view draws the xy plan, Front / Side the z cells
        drawn = ('Front / Side views draw them' if model.view == 'xy' else
                 f'drawn: the {u_axis} and z cell edges of the cut {model.cut_axis} = '
                 f'{model.cut / model.scale:.4g} {model.unit}')
        lines.append(f'z: {mesh.nz} cells (absorbing layer included), cell size '
                     f"{format_quantity(float(mesh.dz_cells.min()), 'm')} to "
                     f"{format_quantity(float(mesh.dz_cells.max()), 'm')}; {drawn}")
    lines.append(MESH_SHADE_TEXT)
    return lines


def mapped_mesh_texts(mesh, window_map, r_step, angle_step):
    lines = [f'{mesh.nx} (r) × {mesh.ny} (angle) = {int(mesh.n_cells):,} {window_map.kind} cells; cell size '
             f"{format_quantity(float(mesh.dx_min), 'm')} to {format_quantity(float(mesh.dx_max), 'm')} "
             '(radial and along the arcs)']
    if mesh.npml_sides.get('x_hi'):
        lines.append(f"Absorbing layer: {mesh.npml_sides['x_hi']} of these rings, outside the outer arc (not drawn).")
    if r_step > 1 or angle_step > 1:
        lines.append(f'Grid lines thinned: every {r_step}th arc, every {angle_step}th ray.')
    return lines


MESH_UNAVAILABLE_TEXT = 'Mesh unavailable (see the message above).'


def element_estimate_text(mesh):
    """First legend line of a triangle / tetrahedron mesh estimate not drawn yet."""
    sizes = f"size {format_quantity(float(mesh.dx_min), 'm')} to {format_quantity(float(mesh.dx_max), 'm')}"
    if mesh.kind == TETRAHEDRON_MESH:
        how = ('x-y triangles stacked in z layers, each prism split into 3' if mesh.sizing.sweep_axis
               else 'cubes of the maximum size, each split into 6' if mesh.sizing.mesher == 'builtin' else 'gmsh')
        return f'Tetrahedron mesh estimate: about {int(mesh.n_elements):,} elements, {sizes} ({how}).'
    return f'Triangle mesh estimate: about {int(mesh.n_elements):,} elements, {sizes}.'


def element_mesh_status(store, name, estimates, mode, kind) -> str:
    """The mesh view's status line of an element mesh not drawn yet (store: mesh_store.ElementMeshStore or None):
    meshing (pending, or an automatic preview the mesh view asks for now), failed, outdated or above the automatic
    preview size; estimates: the shown sweep values' (None: the document)."""
    from .mesh_store import AUTO_PREVIEW_MAX_ELEMENTS, AUTO_PREVIEW_MAX_TETRAHEDRA
    noun, appear, max_auto = (('tetrahedra', ' (cut by the shown plane)', AUTO_PREVIEW_MAX_TETRAHEDRA)
                              if kind == TETRAHEDRON_MESH else ('triangles', '', AUTO_PREVIEW_MAX_ELEMENTS))
    failure = store.failure(name, estimates) if store is not None else ''
    auto_preview = store is not None and mode == 'mesh' and store.request_auto_preview(name, estimates)
    if store is not None and (store.pending(name, estimates) or auto_preview):
        return f'Meshing… the {noun} appear here{appear} when the mesher is done.'
    if failure:
        return f'Meshing failed: {failure}'
    if estimates is not None:
        return (f'Above {max_auto:,} estimated elements the mesh view does not mesh by itself: press Build mesh '
                f'beside the sweep sliders to see the {noun} of this sweep value.')
    if store is not None and store.outdated(name):
        return (f'The {noun} made earlier no longer match the model: press Build mesh on the mesh form (or build '
                'the model) to see the current ones.')
    return (f'Above {max_auto:,} estimated elements the mesh view does not mesh by itself: press Build mesh on the '
            f'mesh form (or build the model) to see the {noun}.')


def drawing_source_text(drawing):
    """Where a MeshDrawing comes from: 'built with the model' or 'Build mesh preview, 0.3 s'."""
    if drawing.source == 'built':
        return 'built with the model'
    return f'Build mesh preview, {drawing.seconds:.2g} s' if drawing.seconds is not None else 'Build mesh preview'


def triangle_drawing_texts(drawing):
    """Legend lines of a drawn triangle MeshDrawing: counts, smallest angle, poor triangles, thinning."""
    mesh_lines = drawing.lines
    quality = mesh_lines.quality
    angle = quality.get('min_angle')
    angle_text = (f'; smallest angle {float(angle):.1f}° (outside the absorbing ring)'
                  if isinstance(angle, (int, float)) and math.isfinite(angle) else '')
    lines = [f'{mesh_lines.n_elements:,} triangles, {mesh_lines.n_points:,} nodes ({drawing_source_text(drawing)})'
             f'{angle_text}']
    below = int(quality.get('below_quality_angle') or 0)
    if below > 0:
        lines.append(f'{below:,} triangles have a smallest angle below the quality limit (small input angles '
                     'of the geometry, or the mesher stopped at the minimum element size).')
    if mesh_lines.thinned:
        lines.append(f'Only region outlines and boundaries are drawn: {mesh_lines.n_edges:,} edges are too many '
                     'to draw.')
    lines.append(MESH_SHADE_TEXT)
    return lines


def tetrahedron_cut_texts(drawing, axis, position):
    """Legend lines of a drawn tetrahedron MeshDrawing cut at axis = position [m]."""
    data = drawing.lines
    lines = [f'{data.n_elements:,} tetrahedra, {data.n_points:,} nodes ({drawing_source_text(drawing)}), cut at '
             f"{axis} = {format_quantity(position, 'm')}; smallest radius ratio {data.smallest_quality:.2g}"]
    if data.n_poor:
        lines.append(f'{data.n_poor:,} tetrahedra are slivers (radius ratio below 0.1 and an obtuse dihedral angle).')
    lines.append(MESH_SHADE_TEXT)
    return lines


# ---- mesh badge ----
def mesh_badge(spec, registry, model, mode, current_node, adapted=None, level_text=''):
    """Badge naming the active mesh in its colour: always in the mesh view, in the geometry / field views when the
    model has several meshes; a selected coupling adds its mesh transfer. None when hidden, else {color, html: [rich
    text lines]} (adapted: the field view's mesh refinement estimate of the mesh, level_text its level)."""
    several = several_meshes(spec)
    if model.mesh_name is None or not (mode == 'mesh' or several):
        return None
    mesh_spec = next((mesh_spec for mesh_spec in spec.meshes if mesh_spec.name == model.mesh_name), None)
    users = [physics.name for physics in spec.physics_on(model.mesh_name)]
    adapted = adapted if mode == 'field' else None
    summary = mesh_summary_text(mesh_spec, model.mesh if adapted is None else adapted) if mesh_spec is not None else ''
    detail = '; '.join(part for part in (summary, f"used by {', '.join(users)}" if users else 'unused') if part)
    if mode == 'field':
        where = 'this mesh' if adapted is None else f'this mesh, refined ({level_text})'
        detail = f'the field lives on {where}; {detail}'
    elif mode == 'geometry':
        detail = f'absorbing layer and cell snapping of this mesh; {detail}'
    lines = [mesh_badge_html(spec, model.mesh_name, detail)]
    path = tuple(current_node or ())
    if mode != 'field' and len(path) == 2 and path[0] == 'coupling' and several:
        try:
            transfer = coupling_mesh_text(spec, registry, spec.coupling(path[1]))
        except KeyError:
            transfer = ''
        if transfer:
            lines.append(f'Coupling {html.escape(path[1])}: {html.escape(transfer)}')
    return {'color': mesh_color(spec, model.mesh_name), 'html': lines}


# ---- readouts ----
def position_text(u_axis, v_axis, u, v, scale, unit):
    """'x = 1.25 µm, y = 0.5 µm' of a scene point (u, v) [m]."""
    return f'{u_axis} = {u / scale:.4g} {unit}, {v_axis} = {v / scale:.4g} {unit}'


def mesh_readout(model, u, v):
    """Cell indices, region and widths under scene point (u, v) [m] of the shown plane ('' outside the grid)."""
    from .canvas_model import mesh_cell_at
    cell = mesh_cell_at(model, u, v)
    if cell is None:
        return ''
    i, j, width, height, region = cell
    u_axis, v_axis = model.scene_axes
    cell_scale, cell_unit = length_unit(max(width, height))
    index_text = f'({i}, {j})' if model.view == 'xy' else f'({u_axis} {i}, {v_axis} {j})'
    return f'cell {index_text} {region}: {width / cell_scale:.4g} × {height / cell_scale:.4g} {cell_unit}'


def material_readout(model, u, v):
    """'material: <name>' / 'material: none' under scene point (u, v) [m], '' outside the preview."""
    from .canvas_model import material_at
    name = material_at(model, u, v)
    if name is None:
        return ''
    return f'material: {name}' if name else 'material: none'


def element_kind_noun(kind):
    return 'tetrahedra' if kind == TETRAHEDRON_MESH else 'triangles' if kind == TRIANGLE_MESH else 'cells'


PROFILE_NEEDS_FIELD_TEXT = 'The line profile needs a field: show a result first.'
# a tool asked for outside its view (canvas_edit.tool_refusal): the view follows the model tree's selection
DRAW_NEEDS_GEOMETRY_TEXT = 'Drawing works in the geometry view: select Geometry in the model tree.'
PROFILE_NEEDS_FIELD_VIEW_TEXT = 'The line profile works in the field view: select Results in the model tree.'

# ---- 3D preview ----
PREVIEW_2D_TEXT = "The 3D preview shows 3D models: set 'Depth (z, 3D only)' in the domain settings."
PREVIEW_PROBLEMS_SHOWN = 3
CUT_PLANES_NO_FIELD_TEXT = 'Field cut planes: build (and run) the 3D model, then choose the field in Results.'
CUT_PLANES_BUSY_TEXT = 'Field cut planes: drawn again when the running job has finished.'


def preview_note(problems, planes_note=''):
    """Note under the 3D preview: the first PREVIEW_PROBLEMS_SHOWN objects not drawn, then why no field cut planes
    are drawn ('' while they are or the box is off)."""
    shown = list(problems[:PREVIEW_PROBLEMS_SHOWN]) + (['…'] if len(problems) > PREVIEW_PROBLEMS_SHOWN else [])
    notes = (['Not drawn: ' + '; '.join(shown)] if shown else []) + ([planes_note] if planes_note else [])
    return '\n'.join(notes)


def cut_planes_title(field_planes, summary, spec):
    """(planes, title) of the 3D preview's field cut planes (session state): each relabelled as the Field tab shows
    the state (results_field.labelled_field, snapshot None) and the title by the canvas field title rule
    (canvas_field.field_title with the results' refinement level; no pixel reduction: the planes are drawn as
    quads), so preview, canvas and Results name the same moment; ([], '') without planes. summary: the last
    StudyFinished.summary (None: none)."""
    planes = [labelled_field(plane, summary, None) for plane in field_planes]
    if not planes:
        return [], ''
    level = results_level_text(convergence_report(summary), field_mesh_name(planes[0], spec))
    return planes, field_title(planes[0], spec, level, reduction=None)


def cut_planes_failed_text(message):
    """Note of a failed field cut plane read: its first line."""
    text = str(message).strip()
    return f"Field cut planes not drawn: {text.splitlines()[0] if text else 'unknown error'}"
