"""Model-layer rules of a piezoelectric solid with mirror planes (theory: piezo_mirror.py): which Symmetry faces the
crystals allow, electrodes on planes with an odd potential, the planes handed to the solver at create. Used by
definition.py, definition3d.py, definition_electromechanical.py and definition_reduced_model.py."""
from ...core.constants import FACES_3D
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...model.definition_helpers import merged_materials
from ...model.geometry import bounding_box, expand_entities, z_extent
from ...model.schema import Issue, feature_path
from .definition_common import plain_value
from .piezo_mirror import CLASS_NAMES, EVEN, ODD, PYROELECTRIC_PROPERTIES, shared_class

_ELECTRODES = ('electrode', 'electrode_domain')
CUTS_HELP = (
    'Planes a crystal allows (constants in the model frame; the potential even: D_n = 0, image electrodes at the same '
    'voltage; odd: 0 V on the plane, image electrodes at the opposite voltage). Wurtzite AlN, GaN, ZnO, AlScN and '
    'poled ceramics (6mm): every plane that contains c or the poling, even; the plane normal to it, odd; so a film '
    'with c along its thickness: the side faces even, the plane at half its height odd. Lithium niobate, tantalate '
    '(3m): only the plane normal to X (and its equivalents at 60 deg about Z), even: Z-cut, Y-cut and rotated Y-cuts '
    'with X along x: x faces; X-cut films: only the plane at half the height, no upright one at any propagation '
    'direction. Quartz (32): only the planes normal to X and its equivalents, odd. GaAs, AlGaAs (-43m): {100} '
    'planes odd, {110} planes even. A crystal turned a few degrees away from such a plane is refused.')
CIRCUIT_HELP = (
    'Mirror planes: the values are those of the full structure. Potential even about every plane (Symmetry): the '
    'images of the electrode are connected with it in parallel. Odd about one: the electrode and its image are the '
    'two terminals of the circuit (balanced; voltage between them, charge per terminal; no other ground needed). A '
    'circuit on one electrode alone of a mirrored pair is not symmetric: draw the full structure.')


def solid_mirror_planes(ctx, physics_spec) -> dict:
    """Faces of the solid's symmetry features for set_mirror_planes; ValueError for a mirror plane of the model without
    one (twin of plane_issues)."""
    own = feature_mirror_faces(ctx.spec, physics_spec)
    missing = [face for face in mirror_faces(ctx.spec) if face not in own]
    if missing:
        raise ValueError(_missing_text(physics_spec, missing))
    return own


def _missing_text(physics_spec, faces) -> str:
    return (f"{', '.join(sorted(faces))}: a mirror plane of the model, but the piezoelectric solid "
            f"'{physics_spec.name}' has no Symmetry feature there, "
            ' which its electric potential needs: add one, or draw the full structure')


def material_text(material) -> str:
    """'material 'film' (aluminum_nitride, euler_deg 0, 0, 0)'."""
    from ...materials import crystal_entry
    from ...materials.crystal_tensors import entry_settings
    text = f"material '{material.name}'"
    try:
        entry = crystal_entry(material.dispersion)
        if entry is not None:
            crystal, euler_deg, _ = entry_settings(entry)
            text += f" ({crystal}, euler_deg {', '.join(f'{float(angle):g}' for angle in euler_deg)})"
    except (ValueError, TypeError, KeyError):   # reported at the material
        pass
    return text


def _solid_materials(vctx) -> list:
    """[(text, plain values of the electric tensors)] of the selected materials."""
    from ...materials.crystal_tensors import FULL_PERMITTIVITY_PROPERTIES, FULL_PIEZO_PROPERTIES
    names = (*FULL_PIEZO_PROPERTIES, *FULL_PERMITTIVITY_PROPERTIES, *PYROELECTRIC_PROPERTIES)
    found = []
    for material, properties, _ in merged_materials(vctx):
        if properties is not None and material.selection:   # a failed merge is reported at the material
            values = {name: plain_value(properties.get(name), vctx.parameters) for name in names}
            found.append((material_text(material),
                          {name: value for name, value in values.items() if value is not None}))
    return found


def plane_classes(vctx, physics_spec) -> dict:
    """{face: EVEN | ODD} of the solid's symmetry faces whose class the materials settle."""
    materials = _solid_materials(vctx)
    classes = {face: shared_class(materials, 'xyz'.index(face[0]))[0]
               for face in feature_mirror_faces(vctx.spec, physics_spec)}
    return {face: sign for face, sign in classes.items() if sign is not None}


def _reached_faces(vctx, feature, faces) -> list:
    """The planes among `faces` an electrode surely reaches: it selects an outer face of another axis or an object
    whose box touches the plane."""
    try:
        entities = expand_entities(vctx.spec, feature.selection)
    except (ValueError, TypeError):   # reported at the feature
        return []
    reached = {face for face in faces for entity in entities if entity in FACES_3D and entity[0] != face[0]}
    size = vctx.domain_size
    sizes = None if size is None else (*size, vctx.size_z) if vctx.spec.is_3d else tuple(size)
    for entity in entities:
        if entity in FACES_3D or sizes is None or None in sizes:
            continue
        try:
            x_low, y_low, x_high, y_high = bounding_box(entity, vctx.shapes)
            box = [(x_low, x_high), (y_low, y_high)] + ([z_extent(entity, vctx.shapes)] if vctx.spec.is_3d else [])
        except (KeyError, ValueError, TypeError):   # an unresolved object: reported there
            continue
        for face in faces:
            axis = 'xyz'.index(face[0])
            (low, high), margin = box[axis], 1e-6 * sizes[axis]
            if low <= margin if face.endswith('lo') else high >= sizes[axis] - margin:
                reached.add(face)
    return sorted(reached)


def circuit_issues(vctx, physics_spec, path, name) -> list:
    """Errors for mirror planes that leave the electrode without a circuit (piezo_mirror.PotentialPlanes.circuit)."""
    classes = plane_classes(vctx, physics_spec)
    issues = []
    if len({face[0] for face in classes}) < len(classes):
        issues.append(Issue('error', path, f"{', '.join(sorted(classes))}: mirror planes on both faces of one axis "
                                           'repeat the structure without end: a circuit on it has no finite charge'))
    odd = [face for face, sign in classes.items() if sign == ODD]
    electrode = next((feature for feature in physics_spec.features if feature.enabled and feature.name == name), None)
    reached = _reached_faces(vctx, electrode, odd) if odd and electrode is not None else []
    if reached:
        issues.append(Issue('error', path, f"electrode '{name}' lies on the mirror plane {', '.join(reached)}, where "
                                           'the potential is odd (0 V): connect the circuit to an electrode off the '
                                           'plane'))
    return issues


def plane_issues(vctx, physics_spec, path, feature_type) -> list:
    """Rules of a piezoelectric solid with mirror planes: errors for a model plane without a Symmetry feature of the
    solid, a crystal (or a pair) without a class, an electrode on a plane with an odd potential that is not at 0 V; an
    info per plane saying its class. feature_type(name) -> FeatureType of the electrodes."""
    own = feature_mirror_faces(vctx.spec, physics_spec)
    missing = [face for face in mirror_faces(vctx.spec) if face not in own]
    issues = [Issue('error', path, _missing_text(physics_spec, missing))] if missing else []
    materials = _solid_materials(vctx) if own else []
    odd = []
    for axis in sorted({face[0] for face in own}):
        faces = sorted(face for face in own if face[0] == axis)
        sign, problem = shared_class(materials, 'xyz'.index(axis))
        if problem:
            issues.append(Issue('error', path, f"{', '.join(faces)}: {problem}"))
            continue
        if sign == ODD:
            odd += faces
        issues.append(Issue('info', path, f"{', '.join(faces)}: mirror plane with an {CLASS_NAMES[sign]} potential: "
                            + ('image electrodes carry the same voltage and charge'
                               if sign == EVEN else 'it is 0 V on the whole plane and image electrodes carry the '
                               'opposite voltage and charge (a balanced drive, 2 V between the two)')
                            + '. Vibrations whose displacement is odd about the plane are not in this model '
                              '(they need the full structure)'))
    for feature in physics_spec.features:
        if not (odd and feature.enabled and feature.type in _ELECTRODES):
            continue
        values = vctx.values(feature_type(feature.type).params, feature.params)
        reached = _reached_faces(vctx, feature, odd)
        if values is None or not reached:
            continue
        if values['connection'] != 'voltage' or plain_value(values['voltage'], vctx.parameters) != 0.0:
            issues.append(Issue('error', feature_path(physics_spec, feature), (
                f"reaches the mirror plane {', '.join(reached)}, where the potential is odd (0 V): it must have "
                'connection voltage at 0 V; end it before the plane or draw the full structure')))
    return issues


def grounded_by_plane(vctx, physics_spec) -> bool:
    """True when a mirror plane with an odd potential is the reference of phi (no voltage electrode needed)."""
    return ODD in plane_classes(vctx, physics_spec).values()
