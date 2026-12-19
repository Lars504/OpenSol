"""Open boundaries of the potential types on element meshes: the 'infinite_elements' and 'periodic_condition' features
of electrostatics / electric_currents (triangles and tetrahedra; infinite_elements also a 'cartesian' frame of planar
rectangular cells, solver.PotentialPhysics.set_infinite_elements), electric_currents_ac and electric_currents_transient,
over the shared factories of
model.definition_infinite / model.definition_periodic (Params, shared validation, create-time periodic application)
with the potential texts, validation, memory items and solve-method text, plus the host numpy helpers the solvers call
(periodic dof pairs, the stretch-commutes-with-the-cut check, dofs / nodes inside the layer, the DC layer-content
check). Rectangular cells take no periodic_condition (a polar domain's angle_wrap covers sectors / periodic angles).
The solvers import the helpers inside their methods (this module imports the model layer)."""
# Infinite elements: the layer's outer surface (and the elements beyond it) is ground at infinity, V = 0 (a grounded
# enclosure at a finite pole distance): a voltage reference. Planar 2D: a net line charge / current has a potential
# growing like ln r, so with the outer surface at infinity (pole_distance 0) a non-zero net charge or current has no
# solution (validation refuses charge / current drives that do not sum to 0, volume sources and boundary fluxes, and
# warns for voltage electrodes, whose net charge to infinity converges only like 1 / ln). Periodic: V_dst = sign V_src
# tied on the window faces (fem.periodic_constraints); an antiperiodic cut is a voltage reference (no constant mode).
import math
from dataclasses import replace

import numpy as np

from ...core.constants import FACES, FACES_3D, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import is_axisymmetric
from ...model.definition_infinite import INFINITE_ELEMENTS_FEATURE, infinite_elements_feature_type, tensor_layer_memory
from ...model.definition_periodic import PERIODIC_FEATURE, enabled_periodic, periodic_faces, periodic_feature_type
from ...model.geometry import expand_entities
from ...model.schema import Issue

GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_COMMUTE_RTOL = 1e-6   # x max(window extent, |mapped point|): a stretched dof's image must land on its partner's image


# ---- solver helpers (host numpy) ----
def layer_only(element_ids, layer, others) -> np.ndarray:
    """Sorted int64 ids (nodes or dofs; element_ids (n_elements, k)) of the `layer` elements that no `others` element
    holds (bool masks over the mesh): the inside of the infinite-element layer, its outer surface included."""
    return np.setdiff1d(np.unique(element_ids[layer]), np.unique(element_ids[others]))


def periodic_face_pairs(condition, points, face_dofs, window, label) -> tuple:
    """(destination, source) int64 full-numbering dof ids of a model.definition_periodic.PeriodicCondition:
    face_dofs(face) -> the dofs on that window face, points (n_dofs, d) the dof positions, window (lo..., hi...) [m];
    matched within fem.periodic_constraints.MATCH_TOLERANCE x the longest window side (unmatched points raise)."""
    from ...fem.periodic_constraints import MATCH_TOLERANCE, lagrange_pairs
    dimensions = len(window) // 2
    allowed = FACES_3D if dimensions == 3 else FACES
    bad = [face for face in condition.faces if face not in allowed]
    if bad:
        raise ValueError(f"{label}: periodic condition {condition.name!r} needs faces of {allowed}, got "
                         f"{', '.join(bad)}")
    source = face_dofs(condition.source_face)
    destination = np.unique(np.concatenate([face_dofs(face) for face in condition.destination_faces]))
    extent = max(window[dimensions + axis] - window[axis] for axis in range(dimensions))
    return lagrange_pairs(points, source, destination, condition.symmetry, MATCH_TOLERANCE * extent,
                          f'{label} periodic condition {condition.name!r}')


def check_stretch_periodic(mapping, points, pairs, window, label) -> None:
    """ValueError unless the infinite-element stretch repeats across every periodic cut: for each (condition,
    destination, source) of `pairs`, the mapped source dofs (off the outer surface) taken through the condition's
    symmetry land on the mapped destination dofs (a translation needs a cartesian layer that does not stretch the
    periodic faces; a rotation a radial layer centred on the rotation centre)."""
    if mapping is None or not pairs:
        return
    dimensions = len(window) // 2
    extent = max(window[dimensions + axis] - window[axis] for axis in range(dimensions))
    for condition, destination, source in pairs:
        keep = ~(mapping.on_outer_surface(points[source]) | mapping.on_outer_surface(points[destination]))
        if not keep.any():
            continue
        mapped_source = mapping.jacobian(points[source[keep]])[0]
        mapped_destination = mapping.jacobian(points[destination[keep]])[0]
        image = condition.symmetry.points(mapped_source)
        scale = np.maximum(extent, np.abs(mapped_destination).max(axis=1))
        miss = np.abs(image - mapped_destination).max(axis=1) > _COMMUTE_RTOL * scale
        if miss.any():
            where = np.round(points[destination[keep]][int(np.argmax(miss))], 12).tolist()
            raise ValueError(f'{label}: the infinite-element layer is not stretched alike on both sides of the '
                             f'periodic condition {condition.name!r} (first mismatch at {where} m): a translation needs '
                             "a 'cartesian' layer that does not stretch the periodic faces, a rotation a radial layer "
                             'centred on the rotation centre')


def check_layer_contents(solver) -> None:
    """ValueError when a held region / tied electrode (its elements, outline edges / interface faces) or an outline
    condition (voltage, current_density / surface_charge on an object perimeter) of a FEMPotentialMixin solver lies
    inside its infinite-element layer (solver.infinite; nodes of layer elements no modelled element holds, the outer
    surface included): the layer is source-free open space at the far-field value. Volume sources and electrolyte
    losses there raise in the fem system."""
    mapping = solver.infinite
    layer_nodes = solver._layer_nodes
    if mapping is None or not layer_nodes.size:
        return
    label = f"{solver.spec.label} '{solver.name}'"
    for region in solver.held_regions:
        if region.elements is not None and (region.elements & mapping.layer).any():
            raise ValueError(f"{label}: held region '{region.name}' has elements in the infinite-element layer "
                             '(source-free open space): keep electrodes inside the modelled region')
        outline = solver._region_outline(region)
        if outline is not None and np.isin(solver._entity_nodes(outline), layer_nodes).any():
            raise ValueError(f"{label}: held region '{region.name}' has outline nodes in the infinite-element layer: "
                             'keep electrodes inside the modelled region')
    for entities, condition, _ in solver._outline_conditions():
        if len(entities) and np.isin(solver._entity_nodes(entities), layer_nodes).any():
            raise ValueError(f'{label}: an object boundary condition ({condition.kind}) lies in the infinite-element '
                             'layer (source-free open space): keep it inside the modelled region')


# ---- feature texts ----
_KIND_TEXTS = {   # kind -> (type name, potential reference, flux quantity, held unit words)
    'currents': ('electric_currents', 'grounded', 'current', 'a grounding electrode in soil'),
    'electrostatics': ('electrostatics', 'grounded', 'charge', 'an isolated conductor in free space'),
    'ac': ('electric_currents_ac', 'grounded', 'current', 'an electrode in a lossy medium'),
    'transient': ('electric_currents_transient', 'grounded', 'current', 'an electrode switched in a lossy medium'),
}
_FIELDS_IN_LAYER = {
    'currents': 'E, J and q_joule read 0 in the layer (V there is the potential at the stretched point)',
    'electrostatics': 'E and D read 0 in the layer (V there is the potential at the stretched point)',
    'ac': ('E, J, q_joule and w_e read 0 in the layer (V there is the potential at the stretched point); '
           'joule_loss and electric_energy include the exterior (the mapped layer integrals), so the terminal powers '
           'still sum to joule_loss; the current to infinity joins the terminal current balance'),
    'transient': ('sigma_dc and eps_dc are stretched alike (a homogeneous exterior relaxes with its own eps0 eps / '
                  'sigma); E, J, J_cond, J_disp, q_joule and w_e read 0 in the layer (V there is the potential at the '
                  'stretched point); joule_loss, electric_energy and the energies include the exterior (quadratic '
                  'forms of the stretched operators), the current to infinity (conduction + displacement) joins the '
                  'terminal current balance, and a heat coupling takes no loss from the layer'),
}


TENSOR_KINDS = ('currents', 'electrostatics')   # kinds whose rectangular-cell solver (PotentialPhysics) takes the layer
_TENSOR_TEXT = (
    "; on planar Cartesian rectangular cells a 'cartesian' frame only (the window minus one inner box of cells, each "
    'reached side stretched through the cell lengths along it and the face areas across it; cell values act as '
    'nodes, the outermost half cell ending at the outer face held at V = 0; any diagonal sigma_dc / eps_dc in the '
    'layer; no conformal boundaries or motional EMF beside it)')


def _infinite_description(kind) -> str:
    type_name, _, quantity, example = _KIND_TEXTS[kind]
    refused = {'ac': 'grounds and terminals', 'transient': 'grounds, terminals and current sources'}.get(
        kind, 'voltages, terminals, electrodes, sources, boundary fluxes and electrolytes')
    return (
        'Infinite-element domain: the selected domain objects form a layer around the modelled region (a frame of '
        "rectangles / boxes for 'cartesian', a ring / spherical or cylindrical shell for the others, e.g. a difference "
        'of two circles / spheres) whose coordinates are stretched onto the unbounded exterior, so the open-space '
        f'potential (e.g. {example}) is modelled in a small window. Map: depth s into the layer from its inner surface '
        "-> s' = s P / (P - s), P = pole_distance (0 = the layer thickness: the outer surface at infinity; a larger P "
        'puts it at the finite distance w P / (P - w)); slope 1 at the inner surface. The outer surface and the '
        'elements beyond it (the corners of a ring inscribed in the window) are held at V = 0: ground at infinity (a '
        'grounded enclosure for a finite pole), so the layer is a voltage reference; held fluxes and terminal matrices '
        "count it as the reference. 'cartesian' stretches each axis beyond the inner box (sides the layer does not "
        "reach, e.g. symmetry or periodic faces, stay unstretched); 'cylindrical': planar 2D radial about (center_x, "
        "center_y), axisymmetric r and z separately, 3D about the line through the centre along `axis` plus the end "
        "caps; 'spherical': 3D radial, axisymmetric radial in the (r, z) plane about a centre on the axis (planar 2D: "
        'an error). center_z and axis are read in 3D only. Weak form: det F F^-1 C F^-T (x r\' / r axisymmetric) at a '
        f'rule 2 degrees higher. The layer is source-free: {refused} sharing objects with it are validation errors '
        f'(build errors inside it). {_FIELDS_IN_LAYER[kind]}. Planar 2D with pole_distance 0: a net line {quantity} '
        'has a potential growing like ln r and no solution with ground at infinity, so non-balanced '
        f'{quantity} drives, volume sources and boundary fluxes are refused and voltage electrodes warned (their net '
        f'{quantity} to infinity converges only like 1 / ln of the size): give pole_distance >= the thickness (a '
        'grounded ring at a finite distance) or balance them. Beside a periodic condition the stretch must repeat '
        "across the cut (build error otherwise: a translation with a 'cartesian' layer off the periodic faces, a "
        f'rotation with a radial layer about the rotation centre). One per physics; {type_name} on triangles and '
        f'tetrahedra{_TENSOR_TEXT if kind in TENSOR_KINDS else " only"}.')


_INFINITE_SUMMARY = ('Turns the selected outer layer of the model into open space reaching to infinity, grounded '
                     'there, so the electric field can spread out freely and the drawn region can be kept small.')
_PERIODIC_SUMMARY = ('Repeats the potential of one domain edge on another, unchanged or reversed: model one cell of a '
                     'row of electrodes or one sector of a ring.')


def _periodic_description(kind) -> str:
    totals = {'ac': 'terminal currents, impedances, joule_loss and electric_energy are those of the drawn window',
              'transient': 'terminal series, joule_loss and the energies are those of the drawn window'}.get(
        kind, 'held currents / charges and terminal matrices are those of the drawn window')
    tied = ('a current / floating / circuit terminal tied to a held class raises at build'
            if kind in ('ac', 'transient') else 'a floating / charge / current-driven electrode may not lie on a '
            'periodic face nor reach an antiperiodic cut (validation errors)')
    return (
        'Periodic or antiperiodic continuation across a pair of outer faces: V on the selected (destination) face '
        'equals +- V at the image point on the source face (dof elimination, no extra unknowns). Translation: the '
        "opposite faces of a cell (meshed with matching sides). Rotation: a sector of a full turn (sector_angle "
        "dividing 360) about a centre: 90 deg about the window's lower corner maps y_lo onto x_lo (a square window, "
        'the two faces meshed alike), 180 deg about a face midpoint maps that face onto itself. Mesh points that find '
        'no image raise. An antiperiodic cut fixes the potential level (a voltage reference); a held value on a cut '
        f'propagates to its image (an antiperiodic image of a non-zero voltage raises). Totals: {totals} (one cell / '
        'sector; force totals of a body on a sector cut count the copies); cells only feeds those. '
        f'{tied}. Tetrahedra: every element touching a periodic face must join the solve (electric_currents: a '
        'conductor there; an insulator at the cut is a build error). Not on rectangular cells (a polar domain with '
        'angle_wrap covers sectors there); axisymmetric: a translation along z only.')


_PERIODICITY_HELP = 'periodic: V_dst = V_src; antiperiodic: V_dst = -V_src (fixes the potential level).'
_PERIODICITY_TIP = ('- Periodic: the potential repeats unchanged.\n- Antiperiodic: the potential repeats with the '
                    'opposite sign, as in a row of electrodes driven + and - in turn.')
_CELLS_HELP = ('Copies of the window in the full device; results stay those of the drawn window (multiply them by '
               'it); force totals of a body on a sector cut use the sector count.')
_CELLS_TIP = 'How many cells the full device has; the results are those of the one drawn cell.'


# ---- feature validation ----
_LAYER_REFUSED = {   # kind -> features that may not share objects with the layer
    'currents': ('voltage', 'terminal', 'current_density', 'current_source'),
    'electrostatics': ('voltage', 'terminal', 'surface_charge', 'charge_density', 'electrolyte'),
    'ac': ('ground', 'terminal'),
    'transient': ('ground', 'terminal', 'current_source'),
}
_SOURCES = {'currents': ('current_density', 'current_source'), 'electrostatics': ('surface_charge', 'charge_density'),
            'ac': (), 'transient': ('current_source',)}
_TARGETS = {'currents': 'current', 'electrostatics': 'charge', 'ac': 'current', 'transient': 'current'}


def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _drive(feature) -> str:
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('drive', 'voltage') or 'voltage'


def _infinite_issues(kind):
    """validate hook of the infinite_elements feature of `kind` ('currents', 'electrostatics', 'ac', 'transient'):
    features sharing objects with the layer, and the planar 2D net charge / current rule at pole_distance 0 (transient:
    per waveform, since targets with different waveforms balance at no time but the zeros)."""
    refused, sources, target = _LAYER_REFUSED[kind], _SOURCES[kind], _TARGETS[kind]

    def issues_of(vctx, physics_spec, feature_spec, values, path):
        layer = _entities(vctx.spec, feature_spec.selection) - {'all'}
        physics_type = vctx.registry.physics_type(physics_spec.type)
        issues = []
        for feature in physics_spec.features:
            if not feature.enabled or feature is feature_spec or feature.type not in refused:
                continue
            shared = sorted(layer & _entities(vctx.spec, feature.selection))
            if shared:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' shares {', '.join(shared)} with "
                                                   'the infinite-element layer, which is source-free open space: keep '
                                                   'it inside the layer'))
        settings = vctx.values(physics_type.settings, physics_spec.settings) or {}
        if vctx.spec.dimensions != 2 or is_axisymmetric(settings) or float(values.get('pole_distance') or 0.0) > 0.0:
            return issues
        net, voltage_features, nets = 0j, [], {}
        for feature in physics_spec.features:
            if not feature.enabled:
                continue
            if feature.type in sources:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' beside a planar 2D layer with the "
                                                   f'outer surface at infinity: a net line {target} has no solution '
                                                   '(its potential grows like ln r); set pole_distance >= the layer '
                                                   'thickness (a grounded ring at a finite distance)'))
            elif feature.type == 'terminal' or (kind != 'ac' and feature.type == 'voltage'):
                drive = _drive(feature)
                if drive in ('voltage', 'circuit'):
                    voltage_features.append(feature.name)
                elif drive == target:
                    resolved = vctx.values(physics_type.feature_type(feature.type).params, feature.params) or {}
                    amplitude = float(resolved.get(target) or 0.0)
                    if kind == 'transient':   # level(t) = value x waveform(t): balance per waveform
                        waveform = str(resolved.get('waveform') or '').strip()
                        nets[waveform] = nets.get(waveform, 0.0) + amplitude
                        continue
                    net += amplitude * complex(math.cos(math.radians(float(resolved.get('phase') or 0.0))),
                                               math.sin(math.radians(float(resolved.get('phase') or 0.0))))
        unbalanced = sorted(waveform or 'constant' for waveform, value in nets.items() if value != 0.0)
        if unbalanced:
            issues.append(Issue('error', path, 'the current-driven terminals feed a net current into a planar 2D '
                                               'model whose layer reaches infinity (pole_distance 0): a net line '
                                               'current has no solution there (ln r); the targets of each waveform '
                                               f"must sum to 0 (unbalanced: {', '.join(unbalanced)}), or set "
                                               'pole_distance >= the layer thickness'))
        if abs(net) > 0.0:
            issues.append(Issue('error', path, f'the {target}-driven electrodes feed a net {target} of {abs(net):.6g} '
                                               'into a planar 2D model whose layer reaches infinity (pole_distance '
                                               f'0): a net line {target} has no solution there (ln r); balance the '
                                               'targets or set pole_distance >= the layer thickness'))
        if voltage_features:
            issues.append(Issue('warning', path, f"planar 2D with the outer surface at infinity: the net {target} "
                                                 f"that {', '.join(voltage_features)} send to infinity converges only "
                                                 'like 1 / ln of the size (a line charge potential grows like ln r): '
                                                 'keep the electrodes balanced against each other, or set '
                                                 'pole_distance >= the layer thickness for a grounded ring at a '
                                                 'finite distance'))
        return issues
    return issues_of


# ---- apply, memory ----
def _apply_infinite(ctx, solver, feature_spec, values, selection):
    """solver.set_infinite_elements(layer mask, geometry_type, centre (2D: x, y; 3D: x, y, z), axis=, pole_distance=)
    on triangles, tetrahedra and rectangular cells alike."""
    centre = (values['center_x'], values['center_y'])
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        centre += (values['center_z'],)
    return solver.set_infinite_elements(ctx.domain_mask(selection.entities), values['geometry_type'], centre,
                                        axis=values['axis'], pole_distance=values['pole_distance'])


_LOCAL_DOFS = {TRIANGLE_MESH: 6, TETRAHEDRON_MESH: 10}   # P2 dofs per element: the upper figure of the layer terms
_DIMENSIONS = {TRIANGLE_MESH: 2, TETRAHEDRON_MESH: 3}


def _infinite_memory(kind):
    """Host: the layer masks (layer, inner, outside: bool per element), the layer node / held dof ids (int64 per
    element as a bound); electric_currents_ac also the complex diagonal tensor the stretch reads (complex128 d x d per
    element, at each host build) and the two real layer matrices of the totals (float64 CSR, P2 entries per layer
    element: an upper figure); electric_currents_transient the two real diagonal tensors (sigma and eps0 eps, float64
    d x d per element, at each host build; its totals read the stretched operators themselves)."""
    def estimate(values, n_selected_cells, mesh):
        if getattr(mesh, 'kind', None) == TENSOR_MESH:
            return tensor_layer_memory(mesh)
        elements = int(getattr(mesh, 'n_elements', 0))
        items = [('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
                 ('infinite-element layer node and held dof ids (int64)', 2 * INT64_BYTES * elements)]
        if kind == 'transient':
            d = _DIMENSIONS.get(getattr(mesh, 'kind', TRIANGLE_MESH), 2)
            items.append(('infinite-element conductivity / permittivity tensors (float64, d x d per element)',
                          2 * FLOAT64_BYTES * d * d * elements))
        if kind == 'ac':
            mesh_kind = getattr(mesh, 'kind', TRIANGLE_MESH)
            d = _DIMENSIONS.get(mesh_kind, 2)
            local = _LOCAL_DOFS.get(mesh_kind, 6)
            layer = min(int(n_selected_cells), elements) if n_selected_cells else elements
            items += [('infinite-element admittivity tensor (complex128, d x d per element)',
                       2 * FLOAT64_BYTES * d * d * elements),
                      ('infinite-element layer conductance / permittivity matrices (float64 CSR)',
                       2 * FLOAT64_CSR_ENTRY_BYTES * local * local * layer)]
        return MemoryEstimate.from_items(host_items=tuple(items))
    return estimate


def infinite_elements_feature(kind):
    """The 'infinite_elements' FeatureType of a potential kind ('currents', 'electrostatics', 'ac' or 'transient'), on
    triangles and tetrahedra (TENSOR_KINDS also on rectangular cells): the shared Params with the 3D centre and axis
    (read in 3D only), default 'cylindrical'."""
    feature = infinite_elements_feature_type(
        three_d=True, summary=_INFINITE_SUMMARY, description=_infinite_description(kind), apply=_apply_infinite,
        validate=_infinite_issues(kind), memory_estimate=_infinite_memory(kind),
        grids=(TENSOR_MESH, *GRIDS) if kind in TENSOR_KINDS else GRIDS)
    params = tuple(replace(param, default='cylindrical') if param.name == 'geometry_type' else param
                   for param in feature.params)
    return replace(feature, params=params)


def periodic_feature(kind):
    """The 'periodic_condition' FeatureType of a potential kind ('currents', 'electrostatics', 'ac' or 'transient') on
    triangles and tetrahedra (3D Params: centre_z and axis read in 3D only); applied at create
    (apply_periodic_conditions)."""
    return periodic_feature_type(
        True, summary=_PERIODIC_SUMMARY, description=_periodic_description(kind), periodicity_help=_PERIODICITY_HELP,
        periodicity_tip=_PERIODICITY_TIP, cells_help=_CELLS_HELP, cells_tip=_CELLS_TIP, grids=GRIDS)


# ---- validation and estimate reads ----
def antiperiodic_cut(vctx, physics_spec) -> bool:
    """An enabled antiperiodic periodic_condition: it fixes the potential level (a voltage reference)."""
    return 'antiperiodic' in periodic_faces(vctx, physics_spec).values()


def has_open_boundaries(physics_spec) -> tuple:
    """(infinite elements enabled, periodic conditions enabled) of a physics (raw spec reads)."""
    infinite = any(feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE for feature in physics_spec.features)
    return infinite, bool(enabled_periodic(physics_spec))


def open_boundary_solve_text(physics_spec) -> str:
    """Sentences for the solve method of a physics with infinite elements / periodic conditions ('' without)."""
    infinite, periodic = has_open_boundaries(physics_spec)
    text = ''
    if infinite:
        text += (' The outer layer is stretched onto the open space around the model: its matrix entries use the '
                 'stretched coordinates and its outer edge is held at 0 V, the ground at infinity.')
    if periodic:
        text += (' Each node of a periodic face is tied to its image on the other face, so the matrix solves one '
                 'value for both.')
    return text


__all__ = ('GRIDS', 'INFINITE_ELEMENTS_FEATURE', 'PERIODIC_FEATURE', 'antiperiodic_cut', 'check_layer_contents',
           'check_stretch_periodic', 'has_open_boundaries', 'infinite_elements_feature', 'layer_only',
           'open_boundary_solve_text', 'periodic_face_pairs', 'periodic_feature')
