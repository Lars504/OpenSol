"""Periodic and sector (rotational) symmetry of the magnetic element-mesh types: the magnetic texts and rules of the
shared 'periodic_condition' feature (model.definition_periodic: PeriodicCondition, validation,
apply_periodic_conditions, periodic_mesh_axes, re-exported here) on magnetostatics,
magnetic_fields_ac and magnetic_fields_transient (triangles), magnetostatics_3d, magnetic_fields_ac_3d and
magnetic_fields_transient_3d (tetrahedra). The solvers tie the dofs (add_periodic_condition) and count the copies in
their totals (mirror_totals.MirrorTotals)."""
# A_dst = sign A_src (3D: phi_m). Totals (energy, losses, coil linkage of a coil on a periodic cut, a moving band's
# torque) count every copy: the full model is the window repeated `copies` times.
from ...model.definition_periodic import (PERIODIC_FEATURE, PERIODICITIES, PeriodicCondition,
                                          apply_periodic_conditions, periodic_condition, periodic_faces,
                                          periodic_mesh_axes, spec_window, validation_conditions)
from ...model.definition_periodic import periodic_feature_type as _shared_feature_type
from ...model.schema import Issue

__all__ = ('PERIODIC_FEATURE', 'PERIODICITIES', 'PeriodicCondition', 'apply_periodic_conditions', 'periodic_condition',
           'periodic_faces', 'periodic_feature_type', 'periodic_mesh_axes', 'spec_window', 'validation_conditions')

_NEDELEC_TYPES = ('magnetic_fields_ac_3d', 'magnetic_fields_transient_3d')   # vector-potential types: degree 1 only

_DESCRIPTION = (
    'Periodic or antiperiodic continuation across a pair of outer faces: the potential on the selected (destination) '
    'face equals +- its value at the image point on the source face (dof elimination, no extra unknowns). '
    'Translation: the opposite faces of a cell (meshed with matching sides). Rotation: a sector of a full turn '
    '(sector_angle dividing 360) about a centre: 90 deg about the window\'s lower corner maps y_lo onto x_lo (a square '
    'window, the two faces meshed alike), 180 deg about a face midpoint maps that face onto itself (a mirrored mesh, '
    'mesh mirror_x / mirror_y). Mesh points that find no image raise. Energy, losses and the linkage of a coil '
    'reaching a periodic cut count every copy (cells, or 360 / angle sectors); a coil off the cuts is one copy. A coil '
    'reaching an antiperiodic cut, an external field, a face condition or a mirror plane on the faces, and a rotation '
    'together with a mirror plane are refused. A moving band (transient 2D) turns in a rotational sector: its centre '
    'on the rotation centre, the gap harmonics those of the symmetry; torque counts every sector. Transient 3D: a '
    'moving conductor reaching a cut must move alike on both sides (a translation across a translation cut, a '
    'rotation about the sector axis), infinite elements must stretch alike on both sides; Lorentz forces and motion '
    'power are those of the drawn window.')
_SUMMARY = ('Repeats the field of one domain edge on another, unchanged or reversed: model one cell of a row or one '
            'sector of a machine; totals count every copy.')


def _condition_issues(vctx, physics_spec, condition, path):
    """Nedelec (vector potential) elements tie edge dofs by +-1 at degree 1 only."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if physics_spec.type in _NEDELEC_TYPES and settings.get('discretization', 'quadratic') != 'linear':
        return [Issue('error', path, "a periodic condition on Nedelec (vector potential) elements needs "
                                     "discretization 'linear': degree-2 face dofs of a rotated side map by "
                                     '2 x 2 blocks, not by +-1 ties')]
    return []


def _feature_issue(vctx, physics_spec, feature, path):
    """An external field (held on every outer face) is refused; a moving band is one sector of a rotation (its own
    validation, definition_transient._validate_band, checks the sector)."""
    if feature.type == 'external_field':
        return Issue('error', path, f"external_field '{feature.name}' holds every outer face, also the "
                                    'periodic cut (a uniform field is no periodic image of itself in A); '
                                    'drive the field by coils or magnets')
    return None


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
        condition_issues=_condition_issues, feature_issue=_feature_issue)
