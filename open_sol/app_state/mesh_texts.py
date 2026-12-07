"""Mesh colours and texts naming the mesh of a physics, coupling or mesh node (which mesh a physics uses must always be
clear) and the memory line of an estimate: Qt-free, shared by both GUIs (gui.helpers re-exports them; the model tree,
mesh form, canvas, results). The *_html texts are rich text both GUIs show as HTML (names escaped)."""
import html

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import format_bytes
from ..model.schema import MESH_PARAMS

# one fixed colour per model mesh (its index in ModelSpec.meshes): tree swatches, canvas badge, results labels
MESH_COLORS = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2')
UNKNOWN_MESH_COLOR = '#808080'
MESH_KIND_LABELS = dict(next(param.choice_labels for param in MESH_PARAMS if param.name == 'kind'))
_MESH_MODE_TEXTS = {mode: label.lower() for mode, label in
                    next(param.choice_labels for param in MESH_PARAMS if param.name == 'mode')}
_MESH_KIND_TEXTS = {TENSOR_MESH: 'rectangular cells', TRIANGLE_MESH: 'triangles', TETRAHEDRON_MESH: 'tetrahedra'}


def several_meshes(spec) -> bool:
    """True when the model has more than one mesh (labels then name the mesh everywhere)."""
    return len(spec.meshes) > 1


def mesh_color_index(spec, mesh_name):
    """Index into MESH_COLORS of a model mesh (its index in spec.meshes, wrapped); None for an unknown name."""
    names = [mesh_spec.name for mesh_spec in spec.meshes]
    if mesh_name not in names:
        return None
    return names.index(mesh_name) % len(MESH_COLORS)


def mesh_color(spec, mesh_name) -> str:
    """Fixed colour of a model mesh: MESH_COLORS by its index in spec.meshes; grey for an unknown name."""
    index = mesh_color_index(spec, mesh_name)
    return UNKNOWN_MESH_COLOR if index is None else MESH_COLORS[index]


def mesh_kind_text(mesh_spec) -> str:
    """'rectangular cells, automatic' / 'triangles, uniform' ... of a MeshSpec (kind, mode)."""
    kind = _MESH_KIND_TEXTS.get(mesh_spec.kind, str(mesh_spec.kind))
    return f'{kind}, {_MESH_MODE_TEXTS.get(mesh_spec.mode, str(mesh_spec.mode))}'


def mesh_kind_shown(spec, kind) -> bool:
    """Whether the GUI offers mesh `kind` in this model at all: triangles only in 2D, tetrahedra only in 3D."""
    if kind == TRIANGLE_MESH:
        return spec.dimensions == 2
    if kind == TETRAHEDRON_MESH:
        return spec.dimensions == 3
    return True


def mesh_kind_problem(spec, kind) -> str:
    """'' when a mesh of `kind` fits the model, else why not (the disabled Add mesh entries' tooltip)."""
    cartesian = spec.domain.coordinates == 'cartesian'
    if kind == TRIANGLE_MESH and not (spec.dimensions == 2 and cartesian):
        return 'Triangle meshes work in 2D models with a rectangular (x, y) grid only.'
    if kind == TETRAHEDRON_MESH and not (spec.dimensions == 3 and cartesian):
        return 'Tetrahedron meshes work in 3D models with a rectangular (x, y, z) grid only.'
    return ''


def mesh_size_text(estimate) -> str:
    """'412 × 210 cells' (3D: × nz) of a tensor estimate, '~18,340 elements' of a triangle / tetrahedron one (no '~'
    with the built mesh's counts); '' for None."""
    if estimate is None:
        return ''
    if estimate.kind != TENSOR_MESH:
        return f"{'' if estimate.counts_built else '~'}{int(estimate.n_elements):,} elements"
    z_count = f' × {estimate.nz}' if estimate.dz_cells is not None else ''
    return f'{estimate.nx} × {estimate.ny}{z_count} cells'


def mesh_summary_text(mesh_spec, estimate) -> str:
    """'rectangular cells, automatic, 412 × 210 cells' (no size without an estimate)."""
    return ', '.join(text for text in (mesh_kind_text(mesh_spec), mesh_size_text(estimate)) if text)


def physics_mesh_name(spec, physics) -> str:
    """Name of the mesh a physics runs on; '' when the physics or its mesh is unknown (validation reports it)."""
    try:
        return spec.mesh_of(physics).name
    except KeyError:
        return ''


def coupling_mesh_text(spec, registry, coupling) -> str:
    """Text like 'em_mesh' → 'heat_mesh' (conservative transfer) of a coupling across meshes, both on mesh 'mesh'
    when it stays on one; '' when a physics or mesh is unknown."""
    source, target = physics_mesh_name(spec, coupling.source), physics_mesh_name(spec, coupling.target)
    if not source or not target:
        return ''
    if source == target:
        return f"both on mesh '{source}'"
    try:
        coupling_type = registry.coupling_type(coupling.type)
    except KeyError:
        return f"'{source}' → '{target}'"
    transfer = coupling_type.mesh_transfer
    kind = ('interpolate transfer' if transfer == 'field' else f'{coupling_type.value_kind} transfer'
            if transfer == 'value' else 'needs both physics on one mesh')
    return f"'{source}' → '{target}' ({kind})"


def memory_estimate_text(estimate, budget, host_budget=None, backend='gpu', scope='Estimated'):
    """Line of the estimated graphics card (and processor) memory, with the share of each budget if known; backend
    'cpu': one processor total (the device arrays live in host memory too); scope starts the line."""
    if estimate is None:
        return f"{scope.rstrip(':')} memory: not available (see the Validation tab)"
    if backend == 'cpu':
        total = estimate.gpu_peak + estimate.host
        text = f'{scope} processor memory {format_bytes(total)} at the peak (the model runs on the processor)'
        if host_budget:
            text += f' ({100.0 * total / host_budget:.0f}% of the {format_bytes(host_budget)} available)'
        return text
    text = f'{scope} graphics card memory {format_bytes(estimate.device_peak)} at the peak'
    if budget:
        text += f' ({100.0 * estimate.device_peak / budget:.0f}% of the {format_bytes(budget)} limit)'
    if estimate.external_peak:
        text += f', of which {format_bytes(estimate.external_peak)} for the direct solver'
    if estimate.host:
        text += f', processor memory {format_bytes(estimate.host)}'
        if host_budget:
            text += f' ({100.0 * estimate.host / host_budget:.0f}% of the {format_bytes(host_budget)} available)'
    return text


def mesh_swatch_html(color) -> str:
    """Rich-text colour swatch of a mesh (legends, labels)."""
    return f'<span style="background-color:{color}">&nbsp;&nbsp;&nbsp;</span>'


def mesh_badge_html(spec, mesh_name, detail='') -> str:
    """Rich-text badge: swatch + "Mesh 'name'" in the mesh colour, then the escaped detail text."""
    color = mesh_color(spec, mesh_name)
    tail = f' – {html.escape(detail)}' if detail else ''
    return (f'{mesh_swatch_html(color)} <b style="color:{color}">Mesh &#39;{html.escape(str(mesh_name))}&#39;</b>'
            f'{tail}')


def field_mesh_name(field_data, spec) -> str:
    """Mesh a FieldData lives on: its own `mesh` (stage P3), else its physics' mesh in spec (the built spec)."""
    return getattr(field_data, 'mesh', '') or physics_mesh_name(spec, field_data.physics)
