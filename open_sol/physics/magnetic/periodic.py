"""Periodic and sector (rotational) symmetry of the magnetic element-mesh types: the 'periodic_condition' feature
(magnetostatics and magnetic_fields_ac on triangles, magnetostatics_3d on tetrahedra), its PeriodicCondition (source
face, destination faces, sign, fem.periodic_constraints.SymmetryMap, copies of the window in the full model), the
validation, the create-time application (apply_periodic_conditions: before the coils, like the mirror faces) and the
mesh hook (periodic_mesh_axes: a translation asks the mesher for matching opposite sides). The solvers tie the dofs
(add_periodic_condition) and count the copies in their totals (mirror_totals.MirrorTotals)."""
# Selection = the destination face(s), param source_face the source; A_dst = sign A_src (3D: phi_m). A translation maps
# a face onto the opposite one (shift = the window extent); a rotation by sector_angle (360 / angle copies, an integer
# >= 2) counter-clockwise about +axis through the centre (default the window's lower corner) maps the source face onto
# the destination face: 90 deg about the lower corner maps y_lo onto x_lo (a square window), 180 deg about a face
# midpoint maps that face onto itself. Totals (energy, losses, coil linkage of a coil on a periodic cut) count every
# copy: the full model is the window repeated `copies` times.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.mirror import mirror_faces
from ...fem.periodic_constraints import TRANSFORMS, SymmetryMap
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values

PERIODIC_FEATURE = 'periodic_condition'
PERIODICITIES = ('periodic', 'antiperiodic')
_OPPOSITE = {'x_lo': 'x_hi', 'x_hi': 'x_lo', 'y_lo': 'y_hi', 'y_hi': 'y_lo', 'z_lo': 'z_hi', 'z_hi': 'z_lo'}
_ANGLE_RTOL = 1e-9      # 360 / sector_angle this close to an integer counts as that integer
_NEDELEC_TYPES = ('magnetic_fields_ac_3d',)   # vector-potential types: Nedelec degree 1 only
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


def _params(three_d) -> tuple:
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
        Param('periodicity', 'choice', 'periodic', label='Periodicity', choices=PERIODICITIES,
              choice_labels=(('periodic', 'Periodic (same field)'), ('antiperiodic', 'Antiperiodic (reversed field)')),
              help='periodic: A_dst = A_src (3D phi_m); antiperiodic: A_dst = -A_src (one pole pitch of a machine).',
              tip='- Periodic: the field repeats unchanged.\n- Antiperiodic: the field repeats reversed, as from one '
                  'magnet pole to the next.'),
        Param('transform', 'choice', 'translation', label='Transformation', choices=TRANSFORMS,
              choice_labels=(('translation', 'Translation (repeating cells)'),
                             ('rotation', 'Rotation (sector of a full turn)')),
              help='translation: the source face shifted by the window extent onto the opposite face; rotation: '
                   'turned by sector_angle about the centre onto the destination face.',
              tip='- Translation: the domain is one cell of a row of equal cells.\n- Rotation: the domain is one '
                  'sector of a machine or ring.'),
        Param('cells', 'int', 1, label='Cells in the full model', unit='1', min=1,
              visible_if=(('transform', ('translation',)),),
              help='Copies of the window the totals count (energy, losses, linkage of a coil on the cut).',
              tip='How many cells the full device has; energy and losses are reported for all of them.'),
        Param('sector_angle', 'float', 90.0, label='Sector angle', unit='deg', min=0.0, min_exclusive=True, max=180.0,
              visible_if=rotation,
              help='Divides 360 (the totals count 360 / angle sectors; antiperiodic: an even count). 90 deg about the '
                   'lower corner maps y_lo onto x_lo; 180 deg about a face midpoint maps that face onto itself.',
              tip='Angle of the drawn sector; 360 divided by it must be a whole number.'),
        *centres, *axis)


_DESCRIPTION = (
    'Periodic or antiperiodic continuation across a pair of outer faces: the potential on the selected (destination) '
    'face equals +- its value at the image point on the source face (dof elimination, no extra unknowns). '
    'Translation: the opposite faces of a cell (meshed with matching sides). Rotation: a sector of a full turn '
    '(sector_angle dividing 360) about a centre: 90 deg about the window\'s lower corner maps y_lo onto x_lo (a square '
    'window, the two faces meshed alike), 180 deg about a face midpoint maps that face onto itself (a mirrored mesh, '
    'mesh mirror_x / mirror_y). Mesh points that find no image raise. Energy, losses and the linkage of a coil '
    'reaching a periodic cut count every copy (cells, or 360 / angle sectors); a coil off the cuts is one copy. A coil '
    'reaching an antiperiodic cut, an external field, a face condition or a mirror plane on the faces, and a rotation '
    'together with a mirror plane are refused.')


def periodic_feature_type(three_d=False) -> FeatureType:
    """The 'periodic_condition' FeatureType of the triangle (2D) or tetrahedron (3D) magnetic types; applied at
    create (apply_periodic_conditions), so its own apply is None."""
    return FeatureType(
        PERIODIC_FEATURE, 'Periodic condition', 'boundary_condition', 'boundary', params=_params(three_d),
        allow_interior=False, max_entities=1,
        summary='Repeats the field of one domain edge on another, unchanged or reversed: model one cell of a row or '
                'one sector of a machine; totals count every copy.',
        description=_DESCRIPTION, validate=_validate,
        grids=(TETRAHEDRON_MESH,) if three_d else (TRIANGLE_MESH,))


def _enabled_periodic(physics_spec):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == PERIODIC_FEATURE]


def _entities(spec, feature):
    try:
        return expand_entities(spec, feature.selection)
    except (ValueError, KeyError, TypeError):   # bad selection: reported by the selection checks
        return None


def _spec_window(vctx):
    """Window (lo..., hi...) [m] of the spec domain (origin 0), None when a size does not resolve."""
    from ...model.expressions import evaluate_scalar
    domain = vctx.spec.domain
    sizes = [domain.size_x, domain.size_y] + ([] if domain.size_z is None else [domain.size_z])
    try:
        values = [float(evaluate_scalar(size, vctx.parameters)) for size in sizes]
    except Exception:   # noqa: BLE001 - the domain checks report an unresolved size
        return None
    return (*([0.0] * len(values)), *values)


def _validate(vctx, physics_spec, feature_spec, values):
    """The condition itself (periodic_condition), its faces against other face conditions, mirror planes and periodic
    features of the physics, an external field, axisymmetric rules."""
    path = feature_path(physics_spec, feature_spec)
    entities = _entities(vctx.spec, feature_spec)
    window = _spec_window(vctx)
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
    if physics_spec.type in _NEDELEC_TYPES and settings.get('discretization', 'quadratic') != 'linear':
        issues.append(Issue('error', path, "a periodic condition on Nedelec (vector potential) elements needs "
                                           "discretization 'linear': degree-2 face dofs of a rotated side map by "
                                           '2 x 2 blocks, not by +-1 ties'))
    physics_type = vctx.registry.physics_type(physics_spec.type)
    for feature in physics_spec.features:
        if not feature.enabled or feature is feature_spec:
            continue
        if feature.type == 'moving_band':
            issues.append(Issue('error', path, f"moving band '{feature.name}' couples the full turn of the air gap "
                                               '(its analytic annulus): a periodic / sector model cannot carry it; '
                                               'model the full machine'))
            continue
        if feature.type == 'external_field':
            issues.append(Issue('error', path, f"external_field '{feature.name}' holds every outer face, also the "
                                               'periodic cut (a uniform field is no periodic image of itself in A); '
                                               'drive the field by coils or magnets'))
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


def periodic_faces(vctx, physics_spec) -> dict:
    """{face: 'periodic' / 'antiperiodic'} of the enabled periodic features' faces (validation: _face_kinds); faces
    that do not resolve are skipped."""
    found = {}
    window = _spec_window(vctx)
    if window is None:
        return found
    physics_type = vctx.registry.physics_type(physics_spec.type)
    for feature in _enabled_periodic(physics_spec):
        try:
            values = resolve_values(physics_type.feature_type(PERIODIC_FEATURE).params, feature.params,
                                    vctx.parameters)
            condition = periodic_condition(feature.name, _entities(vctx.spec, feature) or [], values, window)
        except (ValueError, KeyError, TypeError):
            continue
        for face in condition.faces:
            found[face] = 'periodic' if condition.sign > 0.0 else 'antiperiodic'
    return found


def apply_periodic_conditions(ctx, physics_spec, solver) -> None:
    """solver.add_periodic_condition for every enabled periodic feature of the physics (at create: after the mirror
    faces, before the coils); ValueError (naming the feature) on a bad condition."""
    features = _enabled_periodic(physics_spec)
    if not features:
        return
    window = tuple(float(value) for value in ctx.domain.mesh.window)
    params = _params(len(window) == 6)
    for feature in features:
        try:
            values = resolve_values(params, feature.params, ctx.parameters)
            condition = periodic_condition(feature.name, expand_entities(ctx.spec, feature.selection), values, window)
        except ValueError as exc:
            raise ValueError(f"physics '{physics_spec.name}' {PERIODIC_FEATURE} '{feature.name}': {exc}") from exc
        solver.add_periodic_condition(condition)


def periodic_mesh_axes(settings_values, physics_spec) -> tuple:
    """Axes ('x' / 'y' / 'z') of the enabled translational periodic features (PhysicsType.mesh_periodic_axes: the
    mesher matches those opposite window sides); never raises."""
    axes = set()
    for feature in _enabled_periodic(physics_spec):
        params = feature.params if isinstance(feature.params, dict) else {}
        source = params.get('source_face', 'x_lo')
        if params.get('transform', 'translation') == 'translation' and source in _OPPOSITE:
            axes.add(source[0])
    return tuple(axis for axis in 'xyz' if axis in axes)
