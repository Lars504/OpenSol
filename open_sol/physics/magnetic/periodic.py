"""Periodic and sector (rotational) symmetry of the magnetic element-mesh types: the magnetic texts and rules of the
shared 'periodic_condition' feature (model.definition_periodic: PeriodicCondition, validation,
apply_periodic_conditions, periodic_mesh_axes, re-exported here) on magnetostatics,
magnetic_fields_ac and magnetic_fields_transient (triangles), magnetostatics_3d, magnetic_fields_ac_3d and
magnetic_fields_transient_3d (tetrahedra), and of magnetic_fields_h_transient / _h_ac (triangles) and
magnetic_fields_h_transient_3d / _h_ac_3d (tetrahedra): h_periodic_feature_type, Whitney edge circulations of H tied
with the edge orientation. The solvers tie the dofs (add_periodic_condition) and count the copies in their totals
(mirror_totals.MirrorTotals; the H solver its own window_mirror_factor)."""
# A_dst = sign A_src (3D: phi_m; H type: H(T x) = sign R H(x)). Totals (energy, losses, coil linkage of a coil on a
# periodic cut, a moving band's torque) count every copy: the full model is the window repeated `copies` times.
from functools import partial

from ...fem.periodic_constraints import IMAGE_RTOL, uniform_image_misfit
from ...model.definition_helpers import enabled_feature_entities, plain_number
from ...model.definition_periodic import (PERIODIC_FEATURE, PERIODICITIES, PeriodicCondition,
                                          apply_periodic_conditions, cut_contact, domain_objects, image_mismatch,
                                          periodic_condition, periodic_faces, periodic_mesh_axes, spec_window,
                                          validation_conditions)
from ...model.definition_periodic import periodic_feature_type as _shared_feature_type
from ...model.schema import Issue, resolve_values

__all__ = ('PERIODIC_FEATURE', 'PERIODICITIES', 'PeriodicCondition', 'apply_periodic_conditions',
           'h_periodic_feature_type', 'periodic_condition', 'periodic_faces', 'periodic_feature_type',
           'periodic_mesh_axes', 'spec_window', 'validation_conditions')

_DESCRIPTION = (
    'Periodic or antiperiodic continuation across a pair of outer faces: the potential on the selected (destination) '
    'face equals +- its value at the image point on the source face (dof elimination, no extra unknowns). '
    'Translation: the opposite faces of a cell (meshed with matching sides). Rotation: a sector of a full turn '
    '(sector_angle dividing 360) about a centre: 90 deg about the window\'s lower corner maps y_lo onto x_lo (a square '
    'window, the two faces meshed alike), 180 deg about a face midpoint maps that face onto itself (a mirrored mesh, '
    'mesh mirror_x / mirror_y). Mesh points that find no image raise. Energy, losses and the linkage of a coil '
    'reaching a periodic cut count every copy (cells, or 360 / angle sectors); a coil off the cuts is one copy. A coil '
    'reaching an antiperiodic cut (3D: any coil or solid conductor reaching a cut), an impedance-boundary conductor '
    'without its periodic image on the other cut (2D AC and transient: any thin layer, gap or impedance boundary), an '
    'external field, a face condition or a mirror plane on the faces, and a rotation together with a mirror plane are '
    'refused. A moving band (transient 2D) turns in a rotational sector: its centre '
    'on the rotation centre, the gap harmonics those of the symmetry; torque counts every sector. A linear moving band '
    '(transient 2D) slides along a translation; its force counts every cell. Transient 3D: a '
    'moving conductor reaching a cut must move alike on both sides (a translation across a translation cut, a '
    'rotation about the sector axis), infinite elements must stretch alike on both sides; Lorentz forces and, at a '
    'prescribed speed, motion power are those of the drawn window (a conductor moving by its equation of motion: of '
    'the whole machine).')
_CONDUCTOR_FEATURES = ('coil', 'solid_conductor')
_SURFACE_FEATURES = ('thin_layer', 'thin_gap', 'impedance_boundary')
_SPLIT_TYPES = ('magnetic_fields_ac', 'magnetic_fields_transient')   # 2D: their surface terms refuse periodic ties
_SUMMARY = ('Repeats the field of one domain edge on another, unchanged or reversed: model one cell of a row or one '
            'sector of a machine; totals count every copy.')


def _feature_issue(vctx, physics_spec, feature, path):
    """An external field (held on every outer face) is refused, on the 2D AC and transient types a surface term too
    (the build: solver_ac_fem._surface_layout and its transient twin); a moving band is one sector of a rotation (its
    own validation, definition_transient._validate_band, checks the sector)."""
    if feature.type == 'external_field':
        return Issue('error', path, f"external_field '{feature.name}' holds every outer face, also the "
                                    'periodic cut (a uniform field is no periodic image of itself in A); '
                                    'drive the field by coils or magnets')
    if feature.type in _SURFACE_FEATURES and physics_spec.type in _SPLIT_TYPES:
        return Issue('error', path, f"{feature.type} '{feature.name}': thin layers, thin gaps and impedance boundaries "
                                    'beside a periodic / sector condition are not supported in 2D; mesh the sheet, gap '
                                    'or conductor, or model the whole device')
    return None


def _condition_issues(vctx, physics_spec, condition, path, three_d=False):
    """Objects on the cuts, judged by their shapes (model.definition_periodic.cut_contact; undecided: a warning, the
    build judges by the mesh): coils and solid conductors, refused in 2D on an antiperiodic cut
    (MirrorTotals._coil_mirror_factor), in 3D on any (there and nedelec_common3d._conductor_mirror_factors); in 3D
    impedance-boundary conductors that do not continue as their own image across the cut
    (nedelec_common3d._check_excluded_periodic)."""
    window = spec_window(vctx)
    if window is None:
        return []
    issues, impedance = [], []
    for feature, entities in enabled_feature_entities(vctx, physics_spec):
        if feature.type == 'impedance_boundary' and three_d:
            impedance += domain_objects(vctx, entities)
        if feature.type not in _CONDUCTOR_FEATURES or not (three_d or condition.sign < 0.0):
            continue
        contacts = {face: cut_contact(vctx, entities, face, window) for face in condition.faces}
        reached = [face for face, contact in contacts.items() if contact]
        undecided = [face for face, contact in contacts.items() if contact is None]
        reason = ('a conductor cannot continue into the next cell or sector in 3D' if three_d else
                  'its continuation across an antiperiodic cut would carry the opposite current')
        if reached:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' reaches the periodic / sector cut "
                                               f"{', '.join(reached)}: {reason}. Draw it inside the window, or choose "
                                               'the cut between the conductors'))
        elif undecided:
            issues.append(Issue('warning', path, f"{feature.type} '{feature.name}' may reach the periodic / sector cut "
                                                 f"{', '.join(undecided)} (its shape does not decide it; the mesh "
                                                 f'does): the build then refuses it, as {reason}'))
    mismatch = image_mismatch(vctx, impedance, condition, window) if impedance else False
    if mismatch is not False:
        names = ', '.join(dict.fromkeys(impedance))
        cuts = f"{condition.source_face} and {', '.join(condition.destination_faces)}"
        text = ("the cut carries no surface impedance where a conductor lies on one side of it only. Draw the periodic "
                'image on the other cut too, or keep the conductor off the cuts')
        issues.append(Issue('error', path, f'impedance_boundary conductors ({names}) are not the same on the cuts '
                                           f'{cuts}: {text}') if mismatch else
                      Issue('warning', path, f'impedance_boundary conductors ({names}) reach the cuts {cuts} with an '
                                             f'imported solid, whose contact only the mesh shows: {text} (the build '
                                             'refuses a mismatch)'))
    return issues


def periodic_feature_type(three_d=False):
    """The 'periodic_condition' FeatureType of the triangle (2D) or tetrahedron (3D) magnetic types; applied at
    create (apply_periodic_conditions: after the mirror faces, before the coils), so its own apply is None."""
    return _shared_feature_type(
        three_d, summary=_SUMMARY, description=_DESCRIPTION,
        periodicity_help='periodic: A_dst = A_src (3D phi_m); antiperiodic: A_dst = -A_src (one pole pitch of a '
                         'machine).',
        periodicity_tip='- Periodic: the field repeats unchanged.\n- Antiperiodic: the field repeats reversed, as '
                        'from one magnet pole to the next.',
        cells_help='Copies of the window the totals count (energy, losses, linkage of a coil on the cut).',
        cells_tip='How many cells the full device has; energy and losses are reported for all of them.',
        condition_issues=partial(_condition_issues, three_d=three_d), feature_issue=_feature_issue)


# ---- magnetic_fields_h_transient (Whitney edge circulations of H) ----
_H_DESCRIPTION = (
    'Periodic or antiperiodic continuation across a pair of outer faces for the H formulation: the field on the '
    'selected (destination) face is +- the image of the field on the source face, H(T x) = sign R H(x) (R the rotation '
    'of the map), so every Whitney edge circulation of the destination face equals sign x the orientation of its '
    'image edge x the circulation of the source edge (dof elimination, no extra unknowns; the faces are no longer '
    'held). Translation: the opposite faces of a cell (meshed with matching sides). Rotation: a sector of a full turn '
    '(sector_angle dividing 360) about a centre: 90 deg about the window\'s lower corner maps y_lo onto x_lo (a square '
    'window, the two faces meshed alike), 180 deg about a face midpoint maps that face onto itself (a mirrored mesh, '
    'mesh mirror_x / mirror_y, a node at the midpoint). Mesh edges that find no image raise. Energies and losses of '
    'the window count every copy (cells, or 360 / angle sectors); a superconductor or conductor reaching a cut joins '
    'its copies (x copies), one off the cuts is one copy. An external_field must be its own image (sign R B0 = B0: '
    'periodic translations take any uniform field, a 180 deg antiperiodic rotation too, everything else only B0 = '
    '0). A component along the cut of a translation that no other face carries (B_y with x periodic) enters by the '
    'jump of E across the cut, so its mean over the cell is B0 f(t); refused at the build when a conducting region '
    'crosses that cut (it would join every copy), when more than one separate conducting body in the cell has no '
    'conductor feature of its own with current 0 (at infinity they are joined to each other but not to their copies, '
    'so the losses would depend on where the cell is cut), or when magnetic_insulation closes the faces the field '
    'crosses. A perfect_magnetic_conductor face along a component is refused too (beside a face that holds it: a net '
    "current through the cell). solver_defaults.model_check 'warning' runs these with a warning. Always refused: "
    'a conductor carrying a transport current (current not 0, or drive circuit: the held line-current '
    'field of the window edge would need the infinite row or ring of its copies; isolated conductors, current 0, are '
    'allowed), a face condition or mirror plane on the faces, a rotation together with a mirror plane or another '
    'periodic condition, axisymmetric anything but a translation along z.')
_H3_DESCRIPTION = (
    'Periodic or antiperiodic continuation across a pair of outer faces for the 3D H formulation: the field on the '
    'selected (destination) face is +- the image of the field on the source face, H(T x) = sign R H(x) (R the rotation '
    'of the map), so every Whitney edge circulation of the destination face equals sign x the orientation of its '
    'image edge x the circulation of the source edge (dof elimination, no extra unknowns). The cut faces are no '
    'longer held; their rim edges on the held faces stay held, so the held faces must be images of each other. '
    'Translation: the opposite faces of a cell (meshed with matching sides; the builtin tetrahedron meshes are). '
    'Rotation: a sector of a full turn (sector_angle dividing 360) about an axis through a centre: 90 deg about z at '
    "the window's lower corner maps y_lo onto x_lo (a square cross-section, the two faces meshed alike), 180 deg about "
    'a face midpoint maps that face onto itself (a mesh mirrored across the midpoint: the builtin Kuhn meshes are not; '
    'edges on the axis of an antiperiodic sector are held at 0). Mesh edges that find no image raise. Energies and '
    'losses of the window count every copy (cells, or 360 / angle sectors); a superconductor or conductor reaching a '
    'cut joins its copies (x copies), one off the cuts is one copy; the magnetic moment and the magnetisations are '
    'those of the drawn copy. An external_field must be its own image (sign R B0 = B0: periodic translations take any '
    'uniform field, a periodic rotation one along its axis, a 180 deg antiperiodic rotation one normal to its axis, '
    'everything else only B0 = 0). A component whose every face along it is a cut (B_z with x and y periodic) enters '
    'by the jump of E across a translation pair that no conducting region crosses, so its mean over the cell is B0 '
    'f(t) (the AC type: its phasor); refused at the build when conductors cross every such pair, when more than one '
    'separate conducting body runs through the cell across the other pair (plates: draw one per cell, else the losses '
    'would depend on where the cell is cut), or when magnetic_insulation closes the faces the field crosses. A '
    'perfect_magnetic_conductor face along a component is refused too (beside a face that holds it: a net current '
    "through the cell). solver_defaults.model_check 'warning' runs these with a warning. Always refused: a conductor "
    'crossing the window with a transport current (current not 0, or drive '
    'circuit: the held line field of its current would need the infinite row or ring of its copies; a closed ring off '
    'the cuts may be driven), a conductor reaching a cut, a face condition or mirror plane on the faces, a rotation '
    'together with a mirror plane or another '
    'periodic condition.')
_H_SUMMARY = ('Repeats the field of one domain edge on another, unchanged or reversed: model one cell of a row of '
              'tapes or one sector of a ring; energies and losses count every copy.')


def _h_condition_issues(vctx, physics_spec, condition, path):
    """A transport current (conductor with drive 'circuit' or a current that is not a plain 0) and an external field
    that is no image of itself under the condition (fem.periodic_constraints.uniform_image_misfit; the AC types: of its
    amplitudes, the component phases change nothing) are errors; closed rings of the 3D types carry their current
    without a held line field (definition_h3d.ring_conductors)."""
    issues = []
    rings = frozenset()
    if physics_spec.type in ('magnetic_fields_h_transient_3d', 'magnetic_fields_h_ac_3d'):
        from .definition_h3d import ring_conductors   # lazy: it imports this module
        rings = ring_conductors(vctx, physics_spec)
    physics_type = vctx.registry.physics_type(physics_spec.type)
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.name in rings:
            continue
        if feature.type == 'conductor' and (params.get('drive', 'current') == 'circuit'
                                            or plain_number(params.get('current', 0.0), vctx.parameters) != 0.0):
            issues.append(Issue('error', path, f"conductor '{feature.name}' carries a transport current beside the "
                                               'periodic condition: the window edge holds the line field of its '
                                               'current, which would need the infinite row (or ring) of its periodic '
                                               'copies. Keep its current 0 (an isolated conductor), or model the '
                                               'whole device'))
        elif feature.type == 'external_field':
            try:
                values = resolve_values(physics_type.feature_type('external_field').params, params, vctx.parameters)
                flux = tuple(float(values[f'B_{axis}']) for axis in 'xyz' if f'B_{axis}' in values)
            except (ValueError, KeyError, TypeError):   # reported by the feature's own validation
                continue
            misfit = uniform_image_misfit(condition.symmetry, condition.sign, flux)
            if misfit > IMAGE_RTOL:
                kind = 'antiperiodic' if condition.sign < 0.0 else 'periodic'
                text = ', '.join(f'{value:g}' for value in flux)
                issues.append(Issue('error', path, f"external_field '{feature.name}' ({text}) T is no {kind} image "
                                                   f'of itself under the {condition.symmetry.kind} (sign x the rotated '
                                                   'field must equal it): a periodic translation takes any uniform '
                                                   'field, a half-turn antiperiodic sector one normal to its axis (in '
                                                   '2D the plane field), a periodic sector one along its axis (3D); '
                                                   'otherwise set the field to 0'))
    return issues


def h_periodic_feature_type(three_d=False):
    """The 'periodic_condition' FeatureType of magnetic_fields_h_transient / _h_ac (triangles) or, three_d,
    magnetic_fields_h_transient_3d / _h_ac_3d (tetrahedra): the shared feature with the H texts and rules
    (_h_condition_issues; an external field is checked there, not refused); applied at create after the mirror faces
    (the solver checks faces, fields and conductors at its build)."""
    return _shared_feature_type(
        three_d, summary=_H_SUMMARY, description=_H3_DESCRIPTION if three_d else _H_DESCRIPTION,
        periodicity_help='periodic: H(T x) = R H(x) (edge circulations tied with their image orientation); '
                         'antiperiodic: H(T x) = -R H(x) (one pole pitch).',
        periodicity_tip='- Periodic: the field repeats unchanged.\n- Antiperiodic: the field repeats reversed, as '
                        'from one magnet pole to the next.',
        cells_help='Copies of the window the totals count (energies, losses; a region reaching the cut joins them).',
        cells_tip='How many cells the full device has; energy and losses are reported for all of them.',
        condition_issues=_h_condition_issues)
