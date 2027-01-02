"""Terminal features of electric_currents / electrostatics (model layer, no cupy; definition.py wires them in): the
drive choice of the voltage / terminal features (voltage | floating | charge in electrostatics, voltage | floating |
current in electric currents: solver.HELD_DRIVES; a non-voltage region is built by add_drive_region on every mesh kind
and its target follows reused sweep builds through set_drive_target, never set_held_voltage), the
'capacitance_matrix' / 'conductance_matrix' FeatureTypes (terminal_matrix.py on the solver; the tables and the SPICE
export of definition_matrices), their validation and their memory / run-time counts."""
import math

from ...core import time_estimate as te
from ...core.circuit_export import REFERENCE_PIN
from ...core.constants import FACES_3D, FREE_MESH_KINDS, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.model_check import model_check_of
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, apply_matrix_marker, enabled_feature_entities,
                                         held_outline, mesh_kind_of, uses_time)
from ...model.definition_periodic import enabled_periodic, periodic_faces
from ...model.expressions import evaluate_scalar
from ...model.geometry import bounding_box, expand_entities, z_extent
from ...model.schema import SURFACE_KINDS, FeatureType, Issue, Param, feature_path, refusal_issue
from ...model.shape_contact import contact_of
from .definition_matrices import MATRIX_SOLVE_PHASE, matrix_tables, node_subckt_export, subckt_pin_issues
from .solver import HELD_DRIVES, HeldRegion
from .solver_fem import FEMHeldRegion
from .solver_fem3d import FEMHeldRegion3D
from .terminal_matrix import MATRIX_QUANTITIES, terminal_matrix_transient_bytes, terminal_matrix_unit
from .terminal_network import mutual_from_maxwell

HELD_FEATURES = frozenset({'voltage', 'terminal'})   # the features of a held region (one terminal each)
DRIVE_PARAM = 'drive'
TARGET_PARAMS = {'electrostatics': 'charge', 'currents': 'current'}   # kind -> Param of the flux target
MATRIX_FEATURES = {'electrostatics': 'capacitance_matrix', 'currents': 'conductance_matrix'}
MATRIX_CONVENTIONS = ('maxwell', 'mutual')
_ELECTROLYTE_FEATURE = 'electrolyte'   # = definition._ELECTROLYTE_FEATURE (definition imports this module)
_OPPOSITE = {'x_lo': 'x_hi', 'x_hi': 'x_lo', 'y_lo': 'y_hi', 'y_hi': 'y_lo', 'z_lo': 'z_hi', 'z_hi': 'z_lo'}
# tied electrodes on element meshes (B1 counts, electrodes.ElectrodeTies + the reduction a tie costs the system):
# bytes per full-mesh dof, per active dof (+ 2D per-assembly restriction), per free dof and per stored nonzero
_TIE_FULL_BYTES, _TIE_ACTIVE_2D_BYTES, _TIE_FREE_BYTES, _TIE_ENTRY_BYTES = 16, 16, 24, 28


# ---- raw feature reads (validation, estimates: no resolved values) ----
def drive_of(feature) -> str:
    """Drive of a voltage / terminal FeatureSpec from its raw params ('voltage' when unset)."""
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get(DRIVE_PARAM, 'voltage') or 'voltage'


def anchors(feature) -> bool:
    """True for an enabled voltage / terminal feature with drive voltage: it fixes the potential level (a floating /
    charge / current-driven one does not)."""
    return feature.enabled and feature.type in HELD_FEATURES and drive_of(feature) == 'voltage'


def drive_features(physics_spec) -> list:
    """Enabled voltage / terminal FeatureSpecs with a non-voltage drive (one drive unit / tied electrode each)."""
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type in HELD_FEATURES and drive_of(feature) != 'voltage']


def matrix_terminal_count(physics_spec, kind) -> int:
    """Terminals (enabled voltage / terminal features, every drive) of one result of the kind's enabled matrix
    feature; 0 without one."""
    if not any(feature.enabled and feature.type == MATRIX_FEATURES[kind] for feature in physics_spec.features):
        return 0
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type in HELD_FEATURES)


def _nonlinear_electrolyte(physics_spec) -> bool:
    return any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE and isinstance(feature.params, dict)
               and feature.params.get('model', 'linear') == 'nonlinear' for feature in physics_spec.features)


def _biased_electrolyte(physics_spec) -> bool:
    """An enabled linear electrolyte whose bulk_potential may be non-zero (an expression counts)."""
    return any(feature.enabled and feature.type == _ELECTROLYTE_FEATURE and isinstance(feature.params, dict)
               and feature.params.get('model', 'linear') != 'nonlinear'
               and feature.params.get('bulk_potential', 0.0) not in (0, 0.0, None)
               for feature in physics_spec.features)


def design_refusal(feature):
    """Why an enabled feature leaves the linear steady solve the diffusion adjoint covers (definition._design_refusal),
    None when this module has no objection."""
    if feature.type in HELD_FEATURES and drive_of(feature) != 'voltage':
        return (f'drive {drive_of(feature)} solves its potential (unit solves on rectangular cells, tied nodes on '
                'elements)')
    if feature.type in MATRIX_FEATURES.values():
        return 'a terminal matrix is solved on the operator the design changes'
    return None


# ---- params ----
_DRIVE_HELP = {
    'electrostatics': (
        "voltage: the region is held at 'voltage' (times its waveform; a Stern layer allowed). floating: an "
        'isolated ideal conductor with net charge 0 (a shield, an uncharged electrode). charge: an ideal conductor '
        "carrying the total free charge 'charge'. floating / charge: the potential is solved, reported as the "
        "result's voltage and the scalar output voltage_<feature>, the charge as usual"),
    'currents': (
        "voltage: the region is held at 'voltage'. floating: an isolated ideal electrode with net current 0 (a "
        "probe contact, a floating metal). current: an ideal electrode feeding the total current 'current' into "
        'the domain. floating / current: the potential is solved, reported as the result\'s voltage and the scalar '
        'output voltage_<feature>, the current as usual'),
}
_DRIVE_COMMON_HELP = (
    '. Non-voltage drives need a voltage reference elsewhere (a voltage-driven feature, an electrolyte, an '
    'azimuthal order != 0, infinite elements; validation error without), take no waveform or Stern layer, refuse a '
    'nonlinear electrolyte and an optimization study, and must not touch a voltage-driven region (a shared node or '
    'cell is a short: element meshes refuse it at build, validation warns). Rectangular cells: one unit solve per '
    'such electrode after every matrix change, then two solves at the electrode potentials (exact fields); '
    'triangles / tetrahedra: the electrode nodes are tied into one unknown (one exact solve, no extra cost).')
_DRIVE_TIPS = {
    'electrostatics': ('How the electrode is driven:\n\n- Voltage: held at the voltage you give.\n- Floating: an '
                       'uncharged conductor; its voltage is found by the solve.\n- Charge: a conductor carrying the '
                       'charge you give; its voltage is found by the solve.\n\nFloating and charge need a voltage '
                       'somewhere else in the model.'),
    'currents': ('How the electrode is driven:\n\n- Voltage: held at the voltage you give.\n- Floating: a contact '
                 'that draws no net current; its voltage is found by the solve.\n- Current: feeds the current you '
                 'give; its voltage is found by the solve.\n\nFloating and current need a voltage somewhere else in '
                 'the model.'),
}
_DRIVE_LABELS = {
    'electrostatics': (('voltage', 'Voltage'), ('floating', 'Floating (uncharged)'), ('charge', 'Given charge')),
    'currents': (('voltage', 'Voltage'), ('floating', 'Floating (no net current)'), ('current', 'Given current')),
}
_TARGET_UNITS = {'electrostatics': ('C', 'C/m', 'charge'), 'currents': ('A', 'A/m', 'current')}


def drive_param(kind) -> Param:
    """The 'drive' choice of the voltage / terminal features of `kind` (HELD_DRIVES[kind])."""
    return Param(DRIVE_PARAM, 'choice', 'voltage', label='Drive', choices=HELD_DRIVES[kind],
                 choice_labels=_DRIVE_LABELS[kind], help=_DRIVE_HELP[kind] + _DRIVE_COMMON_HELP,
                 tip=_DRIVE_TIPS[kind])


TIME_DRIVE_TEXT = (' May use time t (time_dependent studies: taken at the start of each step), e.g. where(t > 0, '
                   '1500, 600).')


def target_param(kind) -> Param:
    """The flux target of drive charge (electrostatics) / current (electric currents): follows reused sweeps."""
    total, per_length, quantity = _TARGET_UNITS[kind]
    name = TARGET_PARAMS[kind]
    into = 'free charge on the electrode' if kind == 'electrostatics' else 'current fed into the domain'
    return Param(name, 'float', 1e-12 if kind == 'electrostatics' else 1e-3, label=name.capitalize(),
                 unit=per_length, space_units=(('axisymmetric', total), ('3d', total)),
                 follows_parameters=True, time_dependent=kind == 'currents', visible_if=((DRIVE_PARAM, (name,)),),
                 help=f'Total {into} (drive {name} only; same sign as the result {quantity}: > 0 leaves the '
                      f'electrode into the domain): planar 2D per m of depth ({per_length}), axisymmetric the whole '
                      f'ring and 3D the whole electrode ({total}), a 1D slab per m^2 ({total}/m^2); under model '
                      'mirror planes that of the unfolded electrode (x 2 per plane it touches). Follows reuse_build '
                      '(the matrix is kept: a new load, or on rectangular cells a new small solve of the electrode '
                      'potentials).' + (TIME_DRIVE_TEXT if kind == 'currents' else ''),
                 tip=(f'Total {quantity} of the electrode' + (' (planar models: per metre of depth).'
                                                             if kind == 'electrostatics' else
                                                             ' fed into the model (planar models: per metre of '
                                                             'depth).')))


# ---- apply (worker thread) ----
def drive_value(ctx, value) -> float:
    """A drive value (number, or expression of time t / a threshold switch) at the build."""
    return evaluate_scalar(value, {**ctx.parameters, 't': float(ctx.sim.runner.value_time)})


def follow_drive(ctx, solver, feature_spec, values, name, setter) -> None:
    """setter(value) on every change of the drive value `name`: along time t (follow_time), else of a reused sweep
    build's parameter or a threshold switch (follow_parameters)."""
    label = f"feature '{feature_spec.name}'"
    if uses_time(values[name]):
        ctx.follow_time(values[name], setter, solver, f'{label} {name}')
    else:
        ctx.follow_parameters(feature_spec.params, values, (name,), setter, solver, label)


def apply_drive_region(ctx, solver, kind, feature_spec, values, selection, terminal):
    """A floating / charge / current-driven voltage (terminal False: outer faces + object perimeters / outline edges /
    interface faces) or terminal feature (terminal True: the selected cells / elements) as one ideal conductor
    (add_drive_region on every grid kind); its target follows a reused sweep build (set_drive_target). Returns the
    region."""
    drive = values[DRIVE_PARAM]
    target = drive_value(ctx, values[TARGET_PARAMS[kind]]) if drive == TARGET_PARAMS[kind] else 0.0
    name = feature_spec.name
    faces = () if terminal else tuple(selection.outer_faces)
    entities = selection.entities if terminal else selection.objects
    grid = ctx.domain.grid_kind
    if grid == TRIANGLE_MESH or grid == TETRAHEDRON_MESH:
        if terminal:
            held_class = FEMHeldRegion if grid == TRIANGLE_MESH else FEMHeldRegion3D
            region = solver.add_drive_region(held_class(name, 0.0, faces, drive=drive, target=target),
                                             mask=ctx.domain_mask(entities))
        elif grid == TRIANGLE_MESH:
            edges = ctx.boundary_edges(entities) if entities else None
            region = solver.add_drive_region(FEMHeldRegion(name, 0.0, faces, edges=edges, drive=drive, target=target))
        else:
            surfaces = ctx.boundary_faces(entities) if entities else None
            region = solver.add_drive_region(FEMHeldRegion3D(name, 0.0, faces, surfaces=surfaces, drive=drive,
                                                             target=target))
    else:
        mask = None
        if entities:
            mask = ctx.domain_mask(entities) if terminal else ctx.perimeter_mask(entities)
        region = solver.add_drive_region(HeldRegion(name, 0.0, faces, None, drive=drive, target=target), mask,
                                         **(held_outline(solver, entities) if entities else {}))
    if drive == TARGET_PARAMS[kind]:
        follow_drive(ctx, solver, feature_spec, values, drive, lambda value: solver.set_drive_target(region, value))
    return region


def held_voltage(solver, region) -> float:
    """Voltage column of a held result: the set voltage (amplitude of a waveform) of a voltage drive, the solved
    potential of the others."""
    return region.voltage if region.drive == 'voltage' else solver.voltage(region)


# ---- validation (CPU) ----
def with_drive_validation(kind, validate=None):
    """validate of a voltage / terminal feature: `validate` (the kind's own rules, None: none) plus the drive rules
    (drive_issues)."""
    def validate_held(vctx, physics_spec, feature_spec, values):
        issues = [] if validate is None else list(validate(vctx, physics_spec, feature_spec, values))
        return issues + drive_issues(vctx, physics_spec, feature_spec, values, kind)
    return validate_held


def drive_issues(vctx, physics_spec, feature_spec, values, kind) -> list:
    """Errors of a non-voltage drive: a waveform or Stern layer, a nonlinear electrolyte, an outer face on a periodic
    cut, an object reaching an antiperiodic cut; warnings: contact with a voltage-driven region (_contact_issues)."""
    drive = values.get(DRIVE_PARAM, 'voltage')
    if drive == 'voltage':
        return []
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if values.get('waveform', 'none') not in (None, 'none'):
        issues.append(Issue('error', path, f"drive {drive} takes no waveform (its potential is solved): set waveform "
                                           "none or drive voltage"))
    if (values.get('stern_thickness') or 0.0) > 0.0:
        issues.append(Issue('error', path, f'drive {drive} takes no Stern layer (its potential is solved): set '
                                           'stern_thickness 0 or drive voltage'))
    if _nonlinear_electrolyte(physics_spec):
        issues.append(Issue('error', path, f"drive {drive} cannot be combined with a nonlinear electrolyte (the "
                                           "electrode potential comes from linear solves): use the linear model or "
                                           'drive voltage'))
    try:
        entities = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, TypeError):   # reported by the selection checks
        return issues
    faces, boxes = _faces_and_boxes(vctx, entities)
    cuts = periodic_faces(vctx, physics_spec)
    window = _window(vctx)
    for face in faces:
        if face in cuts:
            issues.append(Issue('error', path, f'outer face {face} is a {cuts[face]} cut: an electrode with drive '
                                               f'{drive} cannot lie on it (select the electrode faces elsewhere)'))
    if window is not None:
        reached = [face for face, kind_of_cut in cuts.items() if kind_of_cut == 'antiperiodic'
                   and any(_box_reaches(box, face, window) for box in boxes)]
        if reached:
            issues.append(Issue('error', path, f"an object of this drive-{drive} electrode reaches the antiperiodic "
                                               f"cut {', '.join(reached)}: its image there carries the opposite "
                                               'potential, so the tied electrode would be held at 0; keep it off '
                                               'the cut'))
    return issues + _contact_issues(vctx, physics_spec, feature_spec, entities, faces, boxes, window, drive, path)


def _contact_issues(vctx, physics_spec, feature_spec, entities, faces, boxes, window, drive, path) -> list:
    """Warning per enabled voltage-driven held feature this electrode may touch: outer faces meeting at an edge or
    corner (element meshes: a shared node), objects that touch or overlap (shape_contact), or an object reaching the
    other's outer face."""
    element_mesh = mesh_kind_of(vctx, physics_spec) in FREE_MESH_KINDS
    issues = []
    for other, other_entities in enabled_feature_entities(vctx, physics_spec, HELD_FEATURES):
        if other is feature_spec or other.name == feature_spec.name or drive_of(other) != 'voltage':
            continue
        other_faces, other_boxes = _faces_and_boxes(vctx, other_entities)
        reasons = []
        if element_mesh and any(face != other_face and _OPPOSITE[face] != other_face
                                for face in faces for other_face in other_faces):
            reasons.append('their outer faces meet at an edge or corner')
        met = contact_of(vctx, entities, other_entities)
        if met is not None:
            reasons.append(met.text)
        if window is not None and (any(_box_reaches(box, face, window) for box in boxes for face in other_faces)
                                   or any(_box_reaches(box, face, window) for box in other_boxes for face in faces)):
            reasons.append("an object reaches the other's outer face")
        if reasons:
            sure = len(reasons) > 1 or met is None or met.kind != 'unknown'
            issues.append(Issue('warning', path, f"the drive-{drive} electrode {'touches' if sure else 'may touch'} "
                                                 f"voltage '{other.name}' ({'; '.join(reasons)}): a shared node or "
                                                 'cell shorts them (triangle and tetrahedron meshes refuse it at '
                                                 'build, rectangular cells hold both at their own potentials one cell '
                                                 'apart); keep a gap'))
    return issues


def surface_gap_issues(vctx, physics_spec) -> list:
    """A line / sheet electrode (FeatureType.surface_kinds) without a gap to a region held at another voltage, per pair
    of voltage-driven features: in an outer face the other one holds as a whole, one of them would be dropped (refusal);
    touching it or its objects, the charge there grows without limit under refinement (warning)."""
    held = [(feature, entities, *_faces_and_boxes(vctx, entities),
             [name for name in entities if name in vctx.shapes and vctx.shapes[name].kind in SURFACE_KINDS])
            for feature, entities in enabled_feature_entities(vctx, physics_spec, HELD_FEATURES)
            if drive_of(feature) == 'voltage']
    window = _window(vctx)
    if window is None or not any(surfaces for *_, surfaces in held):
        return []
    issues = []
    for index, first in enumerate(held):
        for second in held[index + 1:]:
            if first[0].params.get('voltage') == second[0].params.get('voltage'):
                continue
            pair = f"'{first[0].name}' and '{second[0].name}' hold different voltages"
            covered = [(face, name) for one, other in ((first, second), (second, first)) for face in other[2]
                       for name in one[4] if _lies_in(vctx, name, face, window)]
            if covered:
                face, name = covered[0]
                issues.append(refusal_issue(
                    vctx.spec, feature_path(physics_spec, second[0]),
                    f"{pair}, but the {vctx.shapes[name].kind} '{name}' lies in the outer face {face}, which the other "
                    'holds as a whole: draw the other one as a part of the face too, with a gap between them',
                    'the later one holds the whole face'))
                continue
            reached = any(_box_reaches(box, face, window) for one, other in ((first, second), (second, first))
                          if first[4] or second[4] for box in one[3] for face in other[2])
            met = contact_of(vctx, first[1], second[1]) if first[4] or second[4] else None
            if reached or (met is not None and met.kind == 'touch'):
                issues.append(Issue('warning', feature_path(physics_spec, second[0]),
                                    f'{pair} and touch: without a gap the charge or current between them grows without '
                                    'limit as the mesh is refined. Leave a gap'))
    return issues


def _lies_in(vctx, name, face, window) -> bool:
    """Whether the line / sheet `name` lies in the plane of an outer face."""
    _, boxes = _faces_and_boxes(vctx, [name])
    axis = 'xyz'.index(face[0])
    plane = window[axis][1 if face.endswith('hi') else 0]
    return bool(boxes) and all(abs(end - plane) <= 1e-9 * (window[axis][1] - window[axis][0])
                               for end in boxes[0][axis])


def _faces_and_boxes(vctx, entities):
    """(outer faces, [(lo, hi) per axis] of each object) of expanded entities; 'all' and objects whose extent does
    not resolve are left out (the geometry checks report them)."""
    faces = [name for name in entities if name in FACES_3D]
    boxes = []
    for name in entities:
        if name not in vctx.shapes:
            continue
        try:
            x0, y0, x1, y1 = bounding_box(name, vctx.shapes)
            box = [(x0, x1), (y0, y1)]
            if vctx.spec.is_3d:
                box.append(tuple(z_extent(name, vctx.shapes)))
        except (KeyError, ValueError, TypeError):
            continue
        boxes.append(box)
    return faces, boxes


def _box_reaches(box, face, window) -> bool:
    """True when a box reaches (or crosses) the window plane of an outer face."""
    axis = 'xyz'.index(face[0])
    if axis >= len(box) or axis >= len(window):
        return False
    low, high = window[axis]
    return box[axis][0] <= low if face.endswith('lo') else box[axis][1] >= high


def _window(vctx):
    """[(0, size) per axis] of a Cartesian 2D / 3D spec domain (geometry coordinates), None otherwise or when a size
    does not resolve."""
    domain = vctx.spec.domain
    if domain.coordinates != 'cartesian' or domain.size_y is None:
        return None
    sizes = [domain.size_x, domain.size_y] + ([] if domain.size_z is None else [domain.size_z])
    try:
        return [(0.0, float(evaluate_scalar(size, vctx.parameters))) for size in sizes]
    except Exception:   # noqa: BLE001 - the domain checks report an unresolved size
        return None


def _validate_matrix(kind):
    feature_type = MATRIX_FEATURES[kind]

    def validate_matrix(vctx, physics_spec, feature_spec, values):
        """One per physics and at least one terminal (errors); no nonlinear electrolyte; no outer face selected by two
        voltage-driven features (it would count for both); terminal names the subcircuit cannot take (warnings)."""
        path = feature_path(physics_spec, feature_spec)
        issues = []
        matrices = [feature.name for feature in physics_spec.features
                    if feature.enabled and feature.type == feature_type]
        if matrices and matrices[0] != feature_spec.name:
            issues.append(Issue('error', path, f"one {feature_type} per physics: '{matrices[0]}' already computes it"))
        terminals = [feature.name for feature in physics_spec.features
                     if feature.enabled and feature.type in HELD_FEATURES]
        if not terminals:
            issues.append(Issue('error', path, f'{feature_type} needs at least one enabled voltage or terminal '
                                               'feature (each is one terminal)'))
        if _nonlinear_electrolyte(physics_spec):
            issues.append(Issue('error', path, f'{feature_type} cannot be computed with a nonlinear electrolyte (the '
                                               'response is not linear in the terminal potentials): use the linear '
                                               'model'))
        owners = {}
        for feature, entities in enabled_feature_entities(vctx, physics_spec, HELD_FEATURES):
            if drive_of(feature) == 'voltage':
                for face in FACES_3D:
                    if face in entities:
                        owners.setdefault(face, []).append(feature.name)
        issues.extend(Issue('error', path, f"outer face {face} is selected by the voltage features "
                                           f"{', '.join(names)}: a terminal matrix would count it for each; select "
                                           'it in one feature')
                      for face, names in owners.items() if len(names) > 1)
        return issues + subckt_pin_issues(path, terminals)
    return validate_matrix


# ---- matrix result ----
def _matrix_result(kind):
    quantity = MATRIX_QUANTITIES[kind]

    def matrix_result(session, solver, marker, feature_spec, options):
        """solver.terminal_matrix() as a table of both conventions (the chosen one first), the full matrices
        (keys <quantity>, mutual_<quantity>), unit, convention and the SPICE subcircuit of the Maxwell matrix."""
        names, maxwell = solver.terminal_matrix()
        unit = terminal_matrix_unit(solver)
        params = feature_spec.params if isinstance(feature_spec.params, dict) else {}
        convention = params.get('convention', 'maxwell')   # a choice: the raw value is the resolved one
        parts = [(maxwell, quantity, unit, None), (mutual_from_maxwell(maxwell), f'mutual_{quantity}', unit, None)]
        result = matrix_tables(names, parts if convention == 'maxwell' else parts[::-1])
        result.update(convention=convention, unit=unit)
        export = _export_scale(solver)
        comment = (f'{feature_spec.name}: Maxwell {quantity} matrix of the terminals of {solver.spec.label} '
                   f"'{solver.name}'; pin {REFERENCE_PIN} = the reference (an electrolyte bulk, infinite elements; "
                   f"none: no branch to it){export['note']}")
        result.update(node_subckt_export(feature_spec.name, names, model_check=model_check_of(solver.domain),
                                         **{quantity: maxwell},
                                         per_length=export['per_length'], length=export['length'], comment=comment))
        return result
    return matrix_result


def _export_scale(solver) -> dict:
    """per_length / length / comment note of the subcircuit of a solver's matrices: planar 2D per m of depth (the DC
    types have no depth setting: the subcircuit is 1 m deep), a 1D slab per m^2 (values of 1 m^2), axisymmetric and
    3D whole-device totals."""
    unit = solver.flux_unit
    if unit == solver.spec.flux_unit:
        return {'per_length': True, 'length': 1.0, 'note': ' (planar 2D: per metre of depth, written for 1 m)'}
    if unit.endswith('^2'):
        return {'per_length': False, 'length': None, 'note': ' (1D slab: per m^2, written for 1 m^2 of area)'}
    return {'per_length': False, 'length': None, 'note': ''}


_MATRIX_TEXTS = {   # kind -> (quantity, unit text, flux, coupling word)
    'electrostatics': ('capacitance', 'F/m planar 2D, F axisymmetric (whole ring) and 3D, F/m^2 on a 1D slab',
                       'charge', 'capacitor'),
    'currents': ('conductance', 'S/m planar 2D, S axisymmetric (whole ring) and 3D, S/m^2 on a 1D slab', 'current',
                 'resistor'),
}


def matrix_feature_type(kind, grids) -> FeatureType:
    """'capacitance_matrix' (electrostatics) / 'conductance_matrix' (electric_currents): solver.terminal_matrix()."""
    quantity, unit_text, flux, element = _MATRIX_TEXTS[kind]
    return FeatureType(
        MATRIX_FEATURES[kind], f'{quantity.capitalize()} matrix', 'monitor', None, result_kind='table',
        params=(Param('convention', 'choice', 'maxwell', label='Convention', choices=MATRIX_CONVENTIONS,
                      choice_labels=(('maxwell', 'Maxwell (short-circuit)'), ('mutual', 'Mutual (circuit elements)')),
                      help=f'Which matrix leads the table (both are in the result): maxwell = q = C v ({flux} q of '
                           f'each terminal per volt of each terminal, the others at 0 V: C_ii > 0, C_ij <= 0); mutual '
                           f'= the {element} network: diagonal = {quantity} of terminal i to the reference (the row '
                           f'sum of the Maxwell matrix), off-diagonal = the {element} between i and j (-C_ij).',
                      tip=f'How the {quantity} table is written:\n\n- Maxwell: what each terminal takes when one '
                          'terminal is at 1 volt and all others at 0.\n- Mutual: the values of the circuit '
                          f'elements between terminals and to the reference.\n\nBoth are in the result.'),),
        summary=f'{quantity.capitalize()} between all voltages and terminals, plus a circuit file of the equivalent '
                f'{element} network.',
        description=(
            f'Terminal {quantity} matrix after the solve: every enabled voltage / terminal feature is one terminal '
            '(any drive: voltage, floating and the flux-driven ones alike, in feature order); the reference is '
            'everything else that holds the potential (an electrolyte bulk, infinite elements, an azimuthal order; '
            f'without one the matrix rows sum to 0). Maxwell matrix C: q = C v, q the {flux} of each terminal into '
            f'the domain (as its table result), v the terminal potentials [{unit_text}]. Mutual convention: diagonal '
            f'= the row sums ({quantity} to the reference), off-diagonal = -C_ij (the {element} between i and j). '
            'Computed on the operator of the last solve with every source off: rectangular cells one unit solve per '
            'terminal (the live solve restored exactly), triangles / tetrahedra one base solve plus one per terminal '
            '(difference columns on the kept factor: a direct linear solver gives them exactly, pcg to its '
            'tolerance); no refactorisation, the solved fields and results unchanged. Rows count the unfolded '
            'structure under model mirror planes (x 2 per plane the terminal touches), so terminals with different '
            'mirror factors make it nonsymmetric. Result: a table of (terminal_i, terminal_j) rows with both '
            f"conventions (the 'convention' one first) plus names, unit, convention and the full matrices (keys "
            f'{quantity}, mutual_{quantity}), and a SPICE subcircuit of the Maxwell matrix (export_file '
            f'<feature>.sub in the run directory, {EXPORT_CLASH_NOTE}; export_text): pins = the terminals then '
            f'{REFERENCE_PIN} (the reference), branch {element}s of the mutual values; planar 2D per metre of depth '
            'written for 1 m (the '
            'type has no depth setting: scale the values by your depth), a 1D slab for 1 m^2, axisymmetric and 3D '
            'whole devices. A nonsymmetric matrix or a negative branch has no subcircuit: export_note says why, the '
            'matrices stay. Errors: a nonlinear electrolyte, an outer face selected by two voltage features, an '
            'optimization study (refused at its design features). One per physics.'),
        apply=apply_matrix_marker, result=_matrix_result(kind), validate=_validate_matrix(kind), grids=grids)


# ---- estimates ----
def terminal_memory_estimate(context, mesh, kind, *, solve_bytes, n_dofs=0, active=0, nnz=0) -> MemoryEstimate:
    """Memory of the drives and the matrix feature: element meshes (n_dofs full-mesh Lagrange dofs, active of them
    in the system, nnz stored entries): the electrode and periodic_condition ties (host) and the matrix columns' solve vectors (host,
    transient); rectangular cells: the float32 unit-solve source of a biased linear electrolyte (drives) and the
    matrix columns' saved solve state (device, MATRIX_SOLVE_PHASE after the run); both: the n x n host matrices. The
    tensor waveform bases (one per drive unit) stay with the physics' fields item."""
    physics_spec = context.physics_spec
    drives = len(drive_features(physics_spec))
    columns = matrix_terminal_count(physics_spec, kind)
    host, run, transient = [], [], []
    if columns:
        host.append((f'terminal matrices ({columns} x {columns} float64: Maxwell, mutual, response)',
                     3 * FLOAT64_BYTES * columns * columns))
    if mesh.kind in FREE_MESH_KINDS:
        periodic = len(enabled_periodic(physics_spec))   # periodic_condition ties: the same classes (one reduction)
        if drives or periodic:
            per_active = _TIE_FREE_BYTES + (_TIE_ACTIVE_2D_BYTES if mesh.kind == TRIANGLE_MESH else 0)
            tied = ', '.join(([f'{drives} floating / {TARGET_PARAMS[kind]} electrodes'] if drives else [])
                             + ([f'{periodic} periodic conditions'] if periodic else []))
            host.append((f'dof ties ({tied}: root maps, reduction, slot map)',
                         _TIE_FULL_BYTES * int(n_dofs) + per_active * int(active) + _TIE_ENTRY_BYTES * int(nnz)))
        if columns:
            host.append(('terminal matrix column vectors (host, transient)',
                         terminal_matrix_transient_bytes(n_dofs, False, solve_bytes)))
    else:
        window = math.prod(mesh.window_axis_cells)
        if drives and _biased_electrolyte(physics_spec):
            run.append(('unit-solve source (float32 window: cancels the electrolyte bulk drive)',
                        FLOAT32_BYTES * window))
        if columns:
            transient.append((MATRIX_SOLVE_PHASE, 'terminal matrix columns (saved solve state, flux temporaries)',
                              terminal_matrix_transient_bytes(window, True, solve_bytes)))
    return MemoryEstimate.from_items(run_items=run, host_items=host, transient_items=transient)


def terminal_time_estimate(context, kind, *, element_mesh, unknowns, entries, stencil_entries, dimensions, held,
                           operator_changes, waveforms):
    """Extra 'linear' solves (no factorisations) of the drives and the matrix feature, priced on the physics' system
    (unknowns, entries per row; stencil_entries: the finite-volume stencil the solver curves assume): rectangular
    cells without waveforms one unit solve per drive per operator change plus one more held solve per change (the
    waveform case is listed as not estimated by the caller); the matrix feature n (rectangular cells) / n + 1
    (elements) solves once after the run. None when there is nothing extra."""
    physics_spec = context.physics_spec
    drives = 0 if element_mesh or waveforms else len(drive_features(physics_spec))
    columns = matrix_terminal_count(physics_spec, kind)
    parts = []
    stepping = context.time_dependent and context.coupled
    if drives:
        solves, solves_kind, _ = (1.0, 'exact', None) if stepping else context.static_solves()
        unit_solves = drives * (solves if operator_changes else 1.0)
        parts.append(te.kept_factor_solves(context, unknowns, entries, stencil_entries, dimensions, held,
                                           unit_solves + solves, solves_kind, stepping))
    if columns:
        parts.append(te.kept_factor_solves(context, unknowns, entries, stencil_entries, dimensions, held,
                                           float(columns + (1 if element_mesh else 0)), 'exact', False))
    return te.combine(parts) if parts else None


def drive_solve_text(drives, waveforms, element_mesh) -> str:
    """Solve-method sentence of the drives (empty without): how their potentials are found."""
    if not drives:
        return ''
    if element_mesh:
        return (f' Each of the {drives} floating or flux-driven electrodes is one unknown (its nodes are tied '
                'together), so the same solve also gives its potential.')
    if waveforms:
        return (f' Each of the {drives} floating or flux-driven electrodes adds one basis field (at 1 volt); at each '
                'step a small system of their charges gives their voltages.')
    return (f' One extra solve per floating or flux-driven electrode ({drives}, each at 1 volt alone) tells how its '
            'charge answers its voltage; the solve with the electrodes at their potentials, a small correction and a '
            'last solve then give the exact fields.')
