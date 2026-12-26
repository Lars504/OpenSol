"""Helium that gathers in the inner corners of the coated solid (corners.py), in the film types on a drawn solid ((r, z)
outlines, 3D): the feature that includes it, its table, and what does not go together with it."""
from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES, STATIONARY_STUDY,
                             FeatureType, Issue, Param, feature_path)
from .definition_common import AXISYMMETRIC_TYPE_NAME, TYPED, enabled
from .definition_nonlinear import SHIFT_FEATURE
from .definition_vortices import FLOW_FEATURES, FLOW_TABLE_FEATURE, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE
from .filling import FACET_TURN

CORNER_FEATURE, CORNER_TABLE_FEATURE = 'corner_helium', 'corner_table'
STUDIES_WITH_CORNERS = (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, *OPTOMECHANICAL_STUDIES)
_NO_FLOW = ('the steady flow of vortices and currents along corners is not known in 3D, and a corner carries as much '
            'of it as a wide strip of film. Draw a round body as an (r, z) outline (axisymmetric film), or remove one '
            'of the two')
_FLOWS = (*FLOW_FEATURES, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE)       # known on outlines
_REFUSED = {
    **dict.fromkeys(_FLOWS, _NO_FLOW),
    SHIFT_FEATURE: 'the frequency shift with the height is written for a film without corners'}

AXISYMMETRIC_SCALARS = SURFACE_SCALARS = {
    'helium_in_corners': 'liquid that gathers in inner corners, beyond the film that reaches into them [m^3] (only '
                         'with the feature corner_helium; not part of film_volume)'}
CORNER_COLUMNS = (('length', 'm'), ('opening_angle', 'deg'), ('radius', 'm'), ('cross_section', 'm^2'),
                  ('volume', 'm^3'), ('equivalent_width', 'm'), ('foot_share', '1'))


def _apply_corners(ctx, solver, feature_spec, values, selection):
    solver.add_corner_helium(feature_spec.name, float(values['smallest_turn']))
    return None


def _corner_table_result(session, solver, runtime, feature_spec, options):
    if solver._profile is None:
        raise ResultNotSolved(f"corner_table '{feature_spec.name}': not solved yet")
    held = solver.corner_helium()
    axes = ('r', 'z') if solver.static_space.kind == 'outline' else ('x', 'y', 'z')
    rows = [] if held is None else held.table()
    return {'kind': 'table', 'columns': [*axes, *(name for name, _ in CORNER_COLUMNS)],
            'units': [*('m' for _ in axes), *(unit for _, unit in CORNER_COLUMNS)],
            'rows': [[*map(float, row['centre']), row['length'], row['opening'], row['radius'], row['cross_section'],
                      row['volume'], row['equivalent_width'], row['foot_share']] for row in rows]}


def validate(vctx, physics_spec, values) -> list:
    """What the helium in corners needs and refuses."""
    present = enabled(physics_spec, CORNER_FEATURE)
    if not present:
        return [Issue('error', feature_path(physics_spec, feature), f"lists the helium in inner corners: add a "
                                                                    f"'{CORNER_FEATURE}' feature")
                for feature in enabled(physics_spec, CORNER_TABLE_FEATURE)]
    path = feature_path(physics_spec, present[0])
    issues = [Issue('error', feature_path(physics_spec, feature), 'the helium in corners is there already: keep one '
                                                                  f"'{CORNER_FEATURE}'") for feature in present[1:]]
    if not values['surface_tension'] or (values['helium_properties'] == TYPED
                                         and not values['helium_surface_tension'] > 0.0):
        issues.append(Issue('error', path, 'surface tension rounds the helium in a corner: switch surface_tension on '
                                           'and give a value > 0'))
    if vctx.study_type in vctx.registry.physics_type(physics_spec.type).supported_studies and (
            vctx.study_type not in STUDIES_WITH_CORNERS):
        issues.append(Issue('error', path, f"works in {', '.join(STUDIES_WITH_CORNERS)} studies (this model runs "
                                           f'{vctx.study_type}): remove or disable it there'))
    issues += [Issue('error', feature_path(physics_spec, feature),
                     f"does not work together with '{present[0].name}' ({CORNER_FEATURE}): {_REFUSED[feature.type]}")
               for feature in enabled(physics_spec, *_REFUSED)
               if physics_spec.type != AXISYMMETRIC_TYPE_NAME or feature.type not in _FLOWS]
    return issues


AXISYMMETRIC_FEATURES = SURFACE_FEATURES = (
    FeatureType(
        CORNER_FEATURE, 'Helium in inner corners', 'domain_condition', None,
        params=(Param('smallest_turn', 'float', FACET_TURN, label='Smallest turn of a corner', unit='deg', min=0.0,
                      min_exclusive=True, max=179.0,
                      help='Coated faces that turn towards each other by this angle or more form an inner corner (a '
                           'right angle: 90). Smaller turns count as parts of one round wall.',
                      tip='Lower it for blunt corners. Keep it above the steps between the flat mesh faces of round '
                          'walls.'),),
        summary='Adds the liquid helium that surface tension collects where two coated faces meet at an inner corner, '
                'for example around the foot of a post. It slows the waves.',
        description='In every inner corner of the coated faces sits helium with a round surface of radius r = sigma / '
                    '(rho (V - mu_0)), joined to the films; on glass 0.12 um for films of 5 nm, 0.9 um at 10 nm, 7 um '
                    'at 20 nm. It takes up helium under a wave (at 10 nm as much as a strip of film some 100 um wide) '
                    'and carries flow along the corner. Film types on a drawn solid; both faces must be coated; a '
                    'corner at a mirror plane counts half. volume is then film + corners, mean_thickness still that of '
                    'the film alone, helium_dose counts the corners in its check of the drawn part. linear_damping '
                    'acts on this helium as on the film; with film_temperature it is as warm as the film beside it, '
                    'does not evaporate and gives no heat to the wall of its own (nor with '
                    'superfluid_heat_evaporation: the faces under it exchange as if bare, too much by the '
                    'area it rounds off, up to 5 % of a face). Its heat leaves through the film at the corner line: '
                    'where the elements there are wider than the film needs for that (always with '
                    'thermal_conductivity 0) the Q of the waves, and with much heat their frequency, depend on the '
                    'mesh, and a warning says so. '
                    'Light (optomechanical_coupling, optical_deformation) pulls on it as on the film beside it: its '
                    'share is in g_om, g0, helium_optical_shift (alone: corner_optical_shift of the coupling table) '
                    'and in the shape at rest. The solved light counts at the round surface, not at the wall: at 1.55 '
                    'um on silica it is weaker there by a third at 5 nm of film and by 80 % or more at 10 nm, so the '
                    'optical mesh must resolve its decay in front of the corner. The light itself does not know this '
                    'helium (a few % of its share). Warning where over 10 % of the round surface lies outside the '
                    'free space of the light model, error above 50 %; warning where the light widens the round '
                    'surface by more than 10 %. A vibrating solid (solid_superfluid_motion) '
                    'carries it along; a strain that opens or closes the corner is left out. Results: corner_table, '
                    'helium_in_corners, corner_share in the resonance_table. Checks: warning where a filling reaches '
                    'over 25 % of a face (or of the radius of the corner line), error above 50 %; warning where '
                    'omega^2 r^3 rho / sigma > 0.3 (the surface no longer follows the wave), error above 3. Errors of '
                    'order film thickness / r and (r / radius of the line)^2. Not with time_dependent '
                    'studies and mode_nonlinearity. Vortices and currents (persistent_current, spread_vortices): on '
                    'outlines only, where the corners flow along with the film and add to splittings, energy and '
                    'angular momentum; warning where they flow faster than half the speed of waves along the corner '
                    '(at 10 nm on glass near 1 m/s), error above it; not with a vibrating solid. Without this feature '
                    'a warning says where corners would matter.',
        apply=_apply_corners, grids=(TRIANGLE_MESH,)),
    FeatureType(
        CORNER_TABLE_FEATURE, 'Corner table', 'monitor', None, result_kind='table',
        summary='The helium in each inner corner: radius, amount, and how much film would do the same.',
        description='One row per corner line: a point on it, length, opening_angle between the faces, radius of the '
                    'liquid surface, cross_section and volume beyond the film that reaches into the corner, '
                    'equivalent_width (film that takes up as much helium at the same change of pressure) and '
                    'foot_share (reach along a face / smallest of the width of that face and the radius of the line: '
                    'above 0.5 the run stops). Means along the line; length and volume of the drawn part, half of a '
                    'corner at a mirror plane.',
        result=_corner_table_result, grids=(TRIANGLE_MESH,)),
)
