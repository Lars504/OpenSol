"""Physics-neutral 'periodic_condition' feature of the element-mesh types (periodic and sector / rotational symmetry):
its PeriodicCondition (source face, destination faces, sign, fem.periodic_constraints.SymmetryMap, copies of the window
in the full model), the FeatureType factory with the type's texts and validation hooks, the shared validation, the
create-time application (apply_periodic_conditions over periodic_conditions) and the mesh hook (periodic_mesh_axes: a translation asks the
mesher for matching opposite sides) and the geometric contact of objects with a cut for a type's rules (cut_contact,
image_mismatch: shapes, not bounding boxes). A solver takes the condition by add_periodic_condition(condition); a
type's own module (physics/magnetic/periodic.py) supplies texts and rules. Imports like model.definition_helpers."""
# Selection = the destination face(s), param source_face the source; u_dst = sign u_src for the type's potential u. A
# translation maps a face onto the opposite one (shift = the window extent); a rotation by sector_angle (360 / angle
# copies, an integer >= 2) counter-clockwise about +axis through the centre (default the window's lower corner) maps the
# source face onto the destination face: 90 deg about the lower corner maps y_lo onto x_lo (a square window), 180 deg
# about a face midpoint maps that face onto itself. The full model is the window repeated `copies` times.
import math
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.mirror import mirror_faces
from ..fem.periodic_constraints import TRANSFORMS, SymmetryMap
from .definition_helpers import mesh_kind_of
from .expressions import evaluate_scalar
from .geometry import (CAD_KIND, GEOMETRY_KINDS, POLYGON_KINDS, UNION_KINDS, axis_parallel_faces, bounding_box,
                       contains_points_3d, expand_entities, plane_axes, z_extent)
from .schema import FeatureType, Issue, Param, feature_path, resolve_values

PERIODIC_FEATURE = 'periodic_condition'
PERIODICITIES = ('periodic', 'antiperiodic')
_PERIODICITY_LABELS = {'periodic': 'Periodic (same field)', 'antiperiodic': 'Antiperiodic (reversed field)'}
_OPPOSITE = {'x_lo': 'x_hi', 'x_hi': 'x_lo', 'y_lo': 'y_hi', 'y_hi': 'y_lo', 'z_lo': 'z_hi', 'z_hi': 'z_lo'}
_ANGLE_RTOL = 1e-9      # 360 / sector_angle this close to an integer counts as that integer
_BOX_RTOL = 1e-9        # x the longest window side: the source face's image must cover the destination face


@dataclass(frozen=True)
class PeriodicCondition:
    """One periodic / sector condition: the feature name, source face, destination face(s), sign (+1 periodic, -1
    antiperiodic), SymmetryMap source -> destination and copies (windows in the full model: the totals' factor)."""
    name: str
    source_face: str
    destination_faces: tuple
    sign: float
    symmetry: SymmetryMap
    copies: int

    @property
    def faces(self) -> tuple:
        """Source and destination faces, once each."""
        return tuple(dict.fromkeys((self.source_face, *self.destination_faces)))


def periodic_condition(name, destination_faces, values, window) -> PeriodicCondition:
    """PeriodicCondition of resolved feature values on the window (x0, y0, x1, y1) or (x0, y0, z0, x1, y1, z1) [m];
    ValueError naming the problem (unknown or misplaced faces, a sector angle that does not divide 360, an odd sector
    count with antiperiodicity, a source face whose image does not cover the destination face)."""
    dimensions = len(window) // 2
    faces = FACES_3D if dimensions == 3 else FACES
    lo = np.asarray(window[:dimensions], dtype=np.float64)
    hi = np.asarray(window[dimensions:], dtype=np.float64)
    extent = hi - lo
    source = values['source_face']
    destination = tuple(sorted(set(destination_faces)))
    bad = [face for face in (source, *destination) if face not in faces]
    if bad or not destination:
        raise ValueError(f"select one outer face ({', '.join(faces)}) as the destination and give the source face; got "
                         f"source {source!r}, destination {', '.join(destination) or 'none'}")
    if len(destination) != 1:
        raise ValueError(f"select one destination face, got {', '.join(destination)}")
    sign = 1.0 if values['periodicity'] == 'periodic' else -1.0
    if values['transform'] == 'translation':
        if destination[0] != _OPPOSITE[source]:
            raise ValueError(f'a translation maps the source face {source} onto the opposite face {_OPPOSITE[source]}: '
                             f'select that face, not {destination[0]}')
        axis = 'xyz'.index(source[0])
        shift = np.zeros(dimensions)
        shift[axis] = extent[axis] if source.endswith('lo') else -extent[axis]
        symmetry = SymmetryMap('translation', shift=tuple(float(value) for value in shift))
        copies = int(values['cells'])
        if copies < 1:
            raise ValueError(f'cells must be >= 1, got {copies}')
    else:
        angle = float(values['sector_angle'])
        if not 0.0 < angle <= 180.0:
            raise ValueError(f'sector_angle must be in (0, 180] deg, got {angle:g}')
        turns = 360.0 / angle
        copies = int(round(turns))
        if abs(turns - copies) > _ANGLE_RTOL * turns:
            raise ValueError(f'sector_angle {angle:g} deg does not divide 360 deg: the sectors would not close the '
                             'full turn')
        if sign < 0.0 and copies % 2:
            raise ValueError(f'an antiperiodic sector flips the field sign per sector, so the {copies} sectors of '
                             f'{angle:g} deg would not return to the start after a full turn: use an even count')
        rotation_axis = 'xyz'.index(values.get('axis') or 'z') if dimensions == 3 else 2
        if dimensions == 3 and 'xyz'[rotation_axis] in (source[0], destination[0][0]):
            raise ValueError(f"a rotation about {'xyz'[rotation_axis]} maps faces parallel to that axis; {source} / "
                             f'{destination[0]} are normal to it')
        centre = tuple(float(lo[index]) if values.get(f'centre_{letter}') is None
                       else float(values[f'centre_{letter}']) for index, letter in enumerate('xyz'[:dimensions]))
        symmetry = SymmetryMap('rotation', angle=math.radians(angle), centre=centre, axis=rotation_axis)
    image = symmetry.points(_face_corners(source, lo, hi))
    target = _face_corners(destination[0], lo, hi)
    tolerance = _BOX_RTOL * float(extent.max())
    if (np.abs(image.min(axis=0) - target.min(axis=0)).max() > tolerance
            or np.abs(image.max(axis=0) - target.max(axis=0)).max() > tolerance):
        raise ValueError(f'the {values["transform"]} does not map the source face {source} onto the destination face '
                         f'{destination[0]} (image box {np.round(image.min(axis=0), 12).tolist()} .. '
                         f'{np.round(image.max(axis=0), 12).tolist()}): a quarter turn about the lower corner needs '
                         'a square window section, a half turn maps a face onto itself about its midpoint')
    return PeriodicCondition(str(name), source, destination, sign, symmetry, copies)


def _face_corners(face, lo, hi) -> np.ndarray:
    """(2^(d-1), d) corners of an outer face of the box [lo, hi]."""
    axis = 'xyz'.index(face[0])
    ranges = [(lo[index], hi[index]) for index in range(lo.size)]
    ranges[axis] = (lo[axis],) if face.endswith('lo') else (hi[axis],)
    grids = np.meshgrid(*ranges, indexing='ij')
    return np.stack([grid.ravel() for grid in grids], axis=1)


def periodic_params(three_d, *, periodicity_help, periodicity_tip, cells_help, cells_tip,
                    periodicities=PERIODICITIES) -> tuple:
    """Params of the feature (2D: centre_x / _y; 3D: centre_x / _y / _z and axis); the periodicity and cells texts
    name the type's potential and totals; periodicities: the allowed subset of PERIODICITIES (first = default)."""
    periodicities = tuple(periodicities)
    if (not periodicities or not set(periodicities) <= set(PERIODICITIES)
            or len(set(periodicities)) != len(periodicities)):
        raise ValueError(f"periodicities must be a non-empty subset of {', '.join(PERIODICITIES)} without repeats, "
                         f'got {periodicities!r}')
    rotation = (('transform', ('rotation',)),)
    centres = tuple(
        Param(f'centre_{letter}', 'float', None, label=f'Rotation centre {letter}', unit='m', optional=True,
              visible_if=rotation, help=f'{letter} of a point on the rotation axis; empty: the window\'s lower corner.',
              tip=f'{letter} of the point the sector turns about.\n\nEmpty: the lower corner of the domain.')
        for letter in ('xyz' if three_d else 'xy'))
    axis = (Param('axis', 'choice', 'z', label='Rotation axis', choices=('x', 'y', 'z'), visible_if=rotation,
                  help='Rotation axis direction (counter-clockwise seen from its + end).',
                  tip='Direction of the axis the sector turns about.'),) if three_d else ()
    return (
        Param('source_face', 'choice', 'x_lo', label='Source boundary', choices=FACES_3D if three_d else FACES,
              help='Outer face whose potential the selected (destination) face repeats.',
              tip='The face the field is copied from; the selected face receives the copy.'),
        Param('periodicity', 'choice', periodicities[0], label='Periodicity', choices=periodicities,
              choice_labels=tuple((choice, _PERIODICITY_LABELS[choice]) for choice in periodicities),
              help=periodicity_help, tip=periodicity_tip),
        Param('transform', 'choice', 'translation', label='Transformation', choices=TRANSFORMS,
              choice_labels=(('translation', 'Translation (repeating cells)'),
                             ('rotation', 'Rotation (sector of a full turn)')),
              help='translation: the source face shifted by the window extent onto the opposite face; rotation: '
                   'turned by sector_angle about the centre onto the destination face.',
              tip='- Translation: the domain is one cell of a row of equal cells.\n- Rotation: the domain is one '
                  'sector of a machine or ring.'),
        Param('cells', 'int', 1, label='Cells in the full model', unit='1', min=1,
              visible_if=(('transform', ('translation',)),), help=cells_help, tip=cells_tip),
        Param('sector_angle', 'float', 90.0, label='Sector angle', unit='deg', min=0.0, min_exclusive=True, max=180.0,
              visible_if=rotation,
              help='Divides 360 (the totals count 360 / angle sectors; antiperiodic: an even count). 90 deg about the '
                   'lower corner maps y_lo onto x_lo; 180 deg about a face midpoint maps that face onto itself.',
              tip='Angle of the drawn sector; 360 divided by it must be a whole number.'),
        *centres, *axis)


def periodic_feature_type(three_d=False, *, summary, description, periodicity_help, periodicity_tip, cells_help,
                          cells_tip, periodicities=PERIODICITIES, grids=None, condition_issues=None,
                          feature_issue=None) -> FeatureType:
    """The 'periodic_condition' FeatureType of a triangle (2D) or tetrahedron (3D) type (grids: its mesh kinds,
    default the one of the dimension), applied at create (apply_periodic_conditions), so its own apply is None.
    Texts: periodic_params. Hooks of the validation (after the shared rules on the condition, in this order):
    condition_issues(vctx, physics_spec, condition, path) -> [Issue] (the type's rules on the PeriodicCondition);
    feature_issue(vctx, physics_spec, feature, path) -> Issue | None per other enabled feature of the physics (a
    feature the condition refuses; None: the shared face-clash rule checks it)."""
    if grids is None:
        grids = (TETRAHEDRON_MESH,) if three_d else (TRIANGLE_MESH,)
    params = periodic_params(three_d, periodicity_help=periodicity_help, periodicity_tip=periodicity_tip,
                             cells_help=cells_help, cells_tip=cells_tip, periodicities=periodicities)
    return FeatureType(
        PERIODIC_FEATURE, 'Periodic condition', 'boundary_condition', 'boundary', params=params,
        allow_interior=False, max_entities=1, summary=summary, description=description,
        validate=partial(_validate, condition_issues=condition_issues, feature_issue=feature_issue),
        grids=tuple(grids))


def enabled_periodic(physics_spec) -> list:
    """The physics' enabled periodic_condition FeatureSpecs."""
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == PERIODIC_FEATURE]


def _entities(spec, feature):
    try:
        return expand_entities(spec, feature.selection)
    except (ValueError, KeyError, TypeError):   # bad selection: reported by the selection checks
        return None


def spec_window(vctx):
    """Window (lo..., hi...) [m] of the spec domain (origin 0), None when a size does not resolve."""
    domain = vctx.spec.domain
    sizes = [domain.size_x, domain.size_y] + ([] if domain.size_z is None else [domain.size_z])
    try:
        values = [float(evaluate_scalar(size, vctx.parameters)) for size in sizes]
    except Exception:   # noqa: BLE001 - the domain checks report an unresolved size
        return None
    return (*([0.0] * len(values)), *values)


def _validate(vctx, physics_spec, feature_spec, values, condition_issues=None, feature_issue=None):
    """The condition itself (periodic_condition), axisymmetric rules, the type's hooks, its faces against other face
    conditions, mirror planes and periodic features of the physics."""
    path = feature_path(physics_spec, feature_spec)
    entities = _entities(vctx.spec, feature_spec)
    window = spec_window(vctx)
    if entities is None or window is None:
        return []
    try:
        condition = periodic_condition(feature_spec.name, entities, values, window)
    except ValueError as exc:
        return [Issue('error', path, f'{PERIODIC_FEATURE}: {exc}')]
    issues = []
    faces = set(condition.faces)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if settings.get('geometry') == 'axisymmetric' and (condition.symmetry.kind == 'rotation'
                                                       or faces & {'x_lo', 'x_hi'}):
        issues.append(Issue('error', path, 'an axisymmetric model takes a periodic condition only as a translation '
                                           'along z (y_lo onto y_hi)'))
    if condition_issues is not None:
        issues.extend(condition_issues(vctx, physics_spec, condition, path))
    physics_type = vctx.registry.physics_type(physics_spec.type)
    for feature in physics_spec.features:
        if not feature.enabled or feature is feature_spec:
            continue
        refused = None if feature_issue is None else feature_issue(vctx, physics_spec, feature, path)
        if refused is not None:
            issues.append(refused)
            continue
        try:
            category = physics_type.feature_type(feature.type).category
        except KeyError:
            continue
        if category != 'boundary_condition':
            continue
        other = (_entities(vctx.spec, feature) or []) if feature.type != PERIODIC_FEATURE else []
        if feature.type == PERIODIC_FEATURE:
            try:
                other = list(periodic_condition(feature.name, _entities(vctx.spec, feature) or [],
                                                resolve_values(physics_type.feature_type(PERIODIC_FEATURE).params,
                                                               feature.params, vctx.parameters), window).faces)
            except ValueError:
                other = []
            if other and condition.symmetry.kind == 'rotation':
                issues.append(Issue('error', path, 'a rotational sector condition is the only periodic condition '
                                                   f"of its physics; '{feature.name}' is another"))
        clash = sorted(faces & set(other))
        if clash:
            issues.append(Issue('error', path, f"{', '.join(clash)} also carries '{feature.name}' ({feature.type}): a "
                                               'periodic face takes no other face condition'))
    planes = mirror_faces(vctx.spec)
    clash = sorted(faces & set(planes))
    if clash:
        issues.append(Issue('error', path, f"{', '.join(clash)} is a model mirror plane (another physics' symmetry "
                                           'face): a periodic cut cannot be one'))
    elif planes and condition.symmetry.kind == 'rotation':
        issues.append(Issue('error', path, f"a rotational sector cannot join the model mirror planes "
                                           f"{', '.join(sorted(planes))} (the images would not tile the full turn)"))
    return issues


def validation_conditions(vctx, physics_spec) -> list:
    """PeriodicCondition of every enabled periodic feature of the physics that resolves on the spec window
    (validation: a type's rules on the conditions; the feature's own validation reports the others)."""
    window = spec_window(vctx)
    if window is None:
        return []
    physics_type = vctx.registry.physics_type(physics_spec.type)
    conditions = []
    for feature in enabled_periodic(physics_spec):
        try:
            values = resolve_values(physics_type.feature_type(PERIODIC_FEATURE).params, feature.params,
                                    vctx.parameters)
            conditions.append(periodic_condition(feature.name, _entities(vctx.spec, feature) or [], values, window))
        except (ValueError, KeyError, TypeError):
            continue
    return conditions


# ---- contact of objects with a cut (validation; the build judges by the mesh faces / edges on the cut) ----
_PLANE_RTOL = 1e-9        # x the longest window side: a shape this close to the cut plane reaches it
_SAMPLES = {2: 1024, 3: 64}   # sample points per direction of the cut inside an object's box, by dimension
_SAMPLE_SHIFT = 0.5 * (math.sqrt(5.0) - 1.0)   # position inside each sample interval: off the edges of drawn shapes


def _cut_plane(face, window) -> tuple:
    """(axis index, position [m], +1 / -1 direction into the window, tolerance [m]) of a window face."""
    dimensions = len(window) // 2
    axis, low = 'xyz'.index(face[0]), face.endswith('lo')
    return (axis, window[axis if low else dimensions + axis], 1.0 if low else -1.0,
            _PLANE_RTOL * max(window[dimensions:]))


def _extents(name, shapes, dimensions) -> tuple:
    """((lo, hi) per axis) of the object's bounding box."""
    x0, y0, x1, y1 = bounding_box(name, shapes)
    return ((x0, x1), (y0, y1)) if dimensions == 2 else ((x0, x1), (y0, y1), z_extent(name, shapes))


def _cut_samples(name, shapes, face, window):
    """Points (m, d) on the cut plane over the part of the object's box inside the window; None when that is empty."""
    axis, position, _, tolerance = _cut_plane(face, window)
    dimensions = len(window) // 2
    fractions = (np.arange(_SAMPLES[dimensions]) + _SAMPLE_SHIFT) / _SAMPLES[dimensions]
    lines = []
    for index, (lo, hi) in enumerate(_extents(name, shapes, dimensions)):
        lo, hi = max(lo, window[index]), min(hi, window[dimensions + index])
        if index == axis:
            lines.append(np.array([position]))
        elif hi - lo <= tolerance:
            return None
        else:
            lines.append(lo + (hi - lo) * fractions)
    return np.stack([values.ravel() for values in np.meshgrid(*lines, indexing='ij')], axis=1)


def _holds(name, shapes, points, face, window) -> np.ndarray:
    """Bool per point (m, d) of the cut plane: the object holds it, taken just inside the window (2 tolerances: flush
    faces and the half-open inclusion rules)."""
    axis, position, inward, tolerance = _cut_plane(face, window)
    coordinates = [points[:, index] for index in range(points.shape[1])] + [np.zeros(len(points))]
    coordinates[axis] = np.full(len(points), position + 2.0 * inward * tolerance)
    return np.asarray(contains_points_3d(name, shapes, *coordinates[:3]), dtype=bool)


def _flat_edge(shape, face, window) -> bool:
    """Whether an untapered polygon (prism) has an edge of its outline on the cut plane, inside the window."""
    axis, position, _, tolerance = _cut_plane(face, window)
    in_plane = plane_axes(shape.values.get('axis') or 'z')
    if shape.kind not in POLYGON_KINDS or shape.values.get('sidewall_angle') or face[0] not in in_plane:
        return False
    vertices = np.asarray(shape.values['points'], dtype=np.float64)
    column = in_plane.index(face[0])
    other = 'xyz'.index(in_plane[1 - column])
    along, on_plane = vertices[:, 1 - column], np.abs(vertices[:, column] - position) <= tolerance
    ends = np.roll(along, -1)
    lo = np.maximum(np.minimum(along, ends), window[other])
    hi = np.minimum(np.maximum(along, ends), window[len(window) // 2 + other])
    return bool((on_plane & np.roll(on_plane, -1) & (hi - lo > tolerance)).any())


def object_contact(name, shapes, face, window):
    """Whether a resolved domain object meets a window face over an area (2D: a length): True, False (clear of it,
    beyond it, or touching along a line / in a point only, e.g. a cylinder tangent to the cut: no mesh face of the
    object lies there), None when undecided (an imported CAD solid, whose box alone is known, or a sliver between the
    sample points)."""
    axis, position, inward, tolerance = _cut_plane(face, window)
    reach = sorted(inward * (value - position) for value in _extents(name, shapes, len(window) // 2)[axis])
    points = _cut_samples(name, shapes, face, window)
    if points is None or reach[0] > tolerance or reach[1] <= tolerance:
        return False
    shape = shapes[name]
    if shape.kind == CAD_KIND:   # never an input of a composite
        return None
    if shape.kind in UNION_KINDS:
        found = {object_contact(item, shapes, face, window) for item in shape.values['inputs']}
        return True if True in found else None if None in found else False
    if GEOMETRY_KINDS[shape.kind].composite:   # intersection, difference: never beyond an input / the base
        inputs = shape.values['inputs'] if shape.kind == 'intersection' else [shape.values['base']]
        if any(object_contact(item, shapes, face, window) is False for item in inputs):
            return False
    elif reach[0] >= -tolerance:   # its box ends on the plane: a flat side or a tangent
        if _flat_edge(shape, face, window):
            return True
        if not any(abs(value - position) <= tolerance
                   for value in axis_parallel_faces(name, shapes).get(face[0], ())):
            return False
    return True if _holds(name, shapes, points, face, window).any() else None


def domain_objects(vctx, entities) -> list:
    """The resolved domain objects among entities (failed ones: reported by the geometry checks)."""
    return [name for name in entities
            if name in vctx.shapes and GEOMETRY_KINDS[vctx.shapes[name].kind].entity_kind == 'domain']


def cut_contact(vctx, entities, face, window):
    """object_contact of the union of the selected objects ('all': True)."""
    if 'all' in entities:
        return True
    found = {object_contact(name, vctx.shapes, face, window) for name in domain_objects(vctx, entities)}
    return True if True in found else None if None in found else False


def image_mismatch(vctx, entities, condition, window):
    """Whether the union of the selected objects fails to continue as its own image across the condition's cut: True
    (a point of the cut lies in it on one side only), False (no such sample point), None when undecided (CAD)."""
    shapes, symmetry = vctx.shapes, condition.symmetry
    source, destination = condition.source_face, condition.destination_faces[0]
    inverse = SymmetryMap(symmetry.kind, shift=tuple(-value for value in symmetry.shift), angle=-symmetry.angle,
                          centre=symmetry.centre, axis=symmetry.axis)
    contacts = {face: {name: object_contact(name, shapes, face, window) for name in domain_objects(vctx, entities)}
                for face in condition.faces}
    reaching = {face: [name for name, contact in found.items() if contact is not False]
                for face, found in contacts.items()}
    if any(shapes[name].kind == CAD_KIND for names in reaching.values() for name in names):
        return None
    for face, image_face, image in ((source, destination, symmetry), (destination, source, inverse)):
        for name in reaching[face]:
            points = _cut_samples(name, shapes, face, window)
            images = image.points(points)
            sides = [np.zeros(len(points), dtype=bool), np.zeros(len(points), dtype=bool)]
            for side, at, where in ((0, points, face), (1, images, image_face)):
                for other in reaching[where]:
                    sides[side] |= _holds(other, shapes, at, where, window)
            if (sides[0] != sides[1]).any():
                return True
    return False


def periodic_faces(vctx, physics_spec) -> dict:
    """{face: 'periodic' / 'antiperiodic'} of the enabled periodic features' faces (validation: a type's face rules);
    faces that do not resolve are skipped."""
    found = {}
    for condition in validation_conditions(vctx, physics_spec):
        for face in condition.faces:
            found[face] = 'periodic' if condition.sign > 0.0 else 'antiperiodic'
    return found


def periodic_conditions(ctx, physics_spec) -> list:
    """PeriodicCondition of every enabled periodic feature of the physics on ctx's element mesh (build time); ValueError
    (naming the feature) on a bad condition. Values resolve over the registered type's Params."""
    features = enabled_periodic(physics_spec)
    if not features:
        return []
    window = tuple(float(value) for value in ctx.domain.mesh.window)
    params = ctx.registry.physics_type(physics_spec.type).feature_type(PERIODIC_FEATURE).params
    conditions = []
    for feature in features:
        try:
            values = resolve_values(params, feature.params, ctx.parameters)
            conditions.append(periodic_condition(feature.name, expand_entities(ctx.spec, feature.selection), values,
                                                 window))
        except ValueError as exc:
            raise ValueError(f"physics '{physics_spec.name}' {PERIODIC_FEATURE} '{feature.name}': {exc}") from exc
    return conditions


def apply_periodic_conditions(ctx, physics_spec, solver) -> None:
    """solver.add_periodic_condition for every enabled periodic feature of the physics (at create, after the mirror
    faces and before anything that reads the copy factor or the ties); ValueError (naming the feature) on a bad
    condition."""
    for condition in periodic_conditions(ctx, physics_spec):
        solver.add_periodic_condition(condition)


# ---- slanted Bloch cells (fem.mesh 'slanted cells'): the setting of the types with periodic_x / periodic_y ----
def periodic_shift_param(limits='', face_setting=False) -> Param:
    """The 'periodic_shift' setting; limits: what the type refuses with it (added to the help); face_setting: the type's
    periodic faces are bc_<face> 'periodic', not periodic_<axis>."""
    return Param(
        'periodic_shift', 'float', 0.0, label='Shift of periodic y', unit='m',
        visible_if=(('bc_y_lo', ('periodic',)),) if face_setting else (('periodic_y', (True,)),),
        help=('Unit cell of a hexagonal or any oblique lattice on the rectangular window Lx x Ly (free meshes, x '
              'and y both periodic): lattice vectors a1 = (Lx, 0) and a2 = (periodic_shift, Ly), the point '
              'x on y_hi joins x - shift on y_lo, wrapped by Lx, with u(r + a) = u(r) exp(-j k.a). 0: a rectangular '
              'lattice; shift and shift + Lx are the same lattice. bloch_kx / bloch_ky stay Cartesian. Hexagonal of '
              'pitch a: size_x = a, size_y = sqrt(3) / 2 a, periodic_shift = a / 2: one primitive cell, so no folded '
              'bands. A hole or inclusion at the cell centre is drawn once; one at the corners is drawn at (0, 0), '
              '(Lx, 0), (shift, Ly) and, where it reaches in, (shift - Lx, Ly) and (shift + Lx, Ly); any other object '
              'that crosses y_hi needs its copy moved by (-shift, -Ly) or by (Lx - shift, -Ly). Hexagonal zone (k_x, '
              'k_y): Gamma (0, 0), M (0, 2 pi / (sqrt(3) a)), K (4 pi / (3 a), 0) or, with the same frequencies, (2 pi '
              '/ (3 a), 2 pi / (sqrt(3) a)), which M meets along the zone edge: path Gamma - M - this K - Gamma. With '
              'a shift, k_x + 2 pi / Lx alone is another state: the reciprocal vectors are '
              '(2 pi / Lx, -2 pi shift / (Lx Ly)) and (0, 2 pi / Ly). ' + limits).strip(),
        tip=('Slides the row of cells above sideways by this length, for a hexagonal or slanted lattice.\n\n0: a '
             'rectangular lattice. Hexagonal with holes at the distance a: window a wide and 0.866 a high, shift '
             'a / 2, one hole in the middle.'))


def periodic_shift_of(settings_values) -> float:
    """The periodic_shift setting [m] of a cell with periodic x and y; else 0."""
    values = settings_values or {}
    shift = values.get('periodic_shift', 0.0)
    return float(shift) if isinstance(shift, (int, float)) and _periodic_in_plane(values) else 0.0


def _periodic_in_plane(values) -> bool:
    """x and y periodic by the settings periodic_<axis> or bc_<face>."""
    return all(values.get(f'periodic_{axis}') or (values.get(f'bc_{axis}_lo') == values.get(f'bc_{axis}_hi')
                                                  == 'periodic') for axis in 'xy')


def shifted_optics_issues(vctx, physics_spec, settings_values, path, study, features) -> list:
    """Errors of a periodic_shift in an optical type, which has the bands of a slanted cell only: another study than
    `study`, or an enabled feature outside `features` (sources, ports and far fields read rectangular periods)."""
    issues = periodic_shift_issues(vctx, physics_spec, settings_values, path)
    if issues or not periodic_shift_of(settings_values):
        return issues
    if vctx.study_type != study:
        issues.append(Issue('error', path, f'periodic_shift is available in the {study} study only (this model runs '
                                           f'{vctx.study_type}): use a rectangular cell without a shift'))
    return issues + [Issue('error', feature_path(physics_spec, feature), f'{feature.type} is not available with a '
                           f"periodic_shift (only {', '.join(features)}): use a rectangular cell without a shift")
                     for feature in physics_spec.features if feature.enabled and feature.type not in features]


def periodic_shift_issues(vctx, physics_spec, settings_values, path) -> list:
    """Errors of a nonzero periodic_shift: not finite, one axis not periodic, or a mesh that cannot follow it."""
    shift = (settings_values or {}).get('periodic_shift', 0.0)
    if not isinstance(shift, (int, float)) or shift == 0.0:
        return []
    if not math.isfinite(shift):
        return [Issue('error', path, f'periodic_shift must be a finite length [m], got {shift!r}')]
    if not _periodic_in_plane(settings_values):
        return [Issue('error', path, f'periodic_shift {shift:.6g} m slants a cell that is periodic along x and y: make '
                                     'both axes periodic, or set it to 0')]
    if mesh_kind_of(vctx, physics_spec) not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return [Issue('error', path, 'periodic_shift needs a mesh of triangles (2D) or tetrahedra (3D): the nodes of a '
                                     'tensor grid do not follow the shifted sides. Change the mesh kind, or use a '
                                     'doubled rectangular cell without a shift')]
    return []


def lattice_images(point, size, periodic, shift) -> list:
    """[(side 'x_lo' ..., image point)] of a point (x, y) [m] on periodic sides of the window size (Lx, Ly): the same
    point of the lattice on the opposite side."""
    tolerance, images = 1e-9 * max(size), []
    for index, axis in enumerate('xy'):
        if axis not in periodic:
            continue
        for side, edge, step in (('lo', 0.0, 1.0), ('hi', float(size[index]), -1.0)):
            if abs(point[index] - edge) > tolerance:
                continue
            image = list(point)
            image[index] = float(size[index]) - edge
            if index == 1 and shift:
                image[0] = (point[0] + step * shift) % float(size[0])
            images.append((f'{axis}_{side}', tuple(image)))
    return images


def closed_axes(physics_spec, dimensions) -> tuple:
    """Bool per axis: an enabled periodic_condition closes the solved domain on itself along it (direct_estimates.
    mesh_factor_entries periodic; a rotation: the axis its source face is normal to); never raises."""
    axes = set()
    for feature in enabled_periodic(physics_spec):
        params = feature.params if isinstance(feature.params, dict) else {}
        axes.add(str(params.get('source_face', 'x_lo'))[:1])
    return tuple(axis in axes for axis in 'xyz'[:dimensions])


def periodic_mesh_axes(settings_values, physics_spec) -> tuple:
    """Axes ('x' / 'y' / 'z') of the enabled translational periodic features (PhysicsType.mesh_periodic_axes: the
    mesher matches those opposite window sides); never raises."""
    axes = set()
    for feature in enabled_periodic(physics_spec):
        params = feature.params if isinstance(feature.params, dict) else {}
        source = params.get('source_face', 'x_lo')
        if params.get('transform', 'translation') == 'translation' and source in _OPPOSITE:
            axes.add(source[0])
    return tuple(axis for axis in 'xyz' if axis in axes)
