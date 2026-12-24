"""Helium that fills holes, slots and gaps, in the film types that have a volume mesh ((r, z) outlines, 3D): the feature that
says which objects are full, the curvature energy of films on bent walls, and what does not go together with them."""
import math

from ...core.constants import TRIANGLE_MESH
from ...model.definition_helpers import enabled_feature_entities
from ...model.expressions import evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import FILM_FEATURE, FILM_TEMPERATURE_FEATURE, FILM_TYPE_NAME, TYPED, enabled
from .definition_nonlinear import SHIFT_FEATURE
from .definition_vortices import FLOW_FEATURES, FLOW_TABLE_FEATURE, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE

FILLED_FEATURE = 'filled_volume'
HELIUM_MATERIAL = 'helium_4'
_UNCOATED = 'uncoated_solid'                # = definition_axisymmetric.UNCOATED_FEATURE, which imports the topics
_NO_FLOW = 'the steady flow of vortices and currents inside filled volumes is not modelled'
_REFUSED = {
    **dict.fromkeys((*FLOW_FEATURES, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE), _NO_FLOW),
    FILM_TEMPERATURE_FEATURE: 'the temperature of the film is an unknown of a thin layer; the heat in a filled volume is not '
                              'modelled',
    SHIFT_FEATURE: 'the frequency shift with the height is written for a film without filled volumes'}

SURFACE_SETTINGS = AXISYMMETRIC_SETTINGS = (
    Param('wall_curvature', 'bool', True, label='Curvature of the walls',
          help='Adds the surface energy of a film on a bent wall: with the wall curvatures kappa (> 0: hollow, the wall of a '
               'hole of radius R has 1 / R) the chemical potential gets -(sigma / rho) sum kappa / (1 - kappa h). The film in '
               'a hole is thicker than on a flat face, on a small sphere thinner, and beyond a limit (radius 100 nm on glass: '
               '12.6 nm on the wall, 4.5 nm on flat faces) no film stays open in a long hole: the run then says that the wall '
               'fills. Needs surface_tension; 3D: round walls need a mesh of geometry order 2, on flat facets the run checks a '
               'long hole of the same curvature instead. Errors: volume and inertia of the film by thickness / radius, the '
               'attraction is that of a flat wall.',
          tip='Surface tension pulls helium into hollows and off bumps.\n\nIt matters in holes and on objects smaller than a '
              'few micrometres.'),
)
SURFACE_SCALARS = AXISYMMETRIC_SCALARS = {
    'bulk_volume': 'helium inside the filled volumes, up to the plane of their mouths [m^3] (0 without one; not part of '
                   'film_volume)',
    'mouth_slope': 'slope of the free surface at the rim of a filled volume [1], mean around the rim, of the steepest '
                   'mouth: above 0.3 the numbers get rough, near 1 the volume empties (0 without one). At the narrow '
                   'ends of a long hole the surface is steeper than this mean',
    'filling_optical_shift': 'optomechanics studies, change of the optical resonance by the helium in the filled volumes, to '
                             'first order in its permittivity [Hz] (first optomechanical_coupling)'}


def _apply_filled(ctx, solver, feature_spec, values, selection):
    solver.add_filled(feature_spec.name, ctx.domain_mask(selection.entities))
    return None


def set_up(ctx, solver, physics_spec, values) -> None:
    """The setting, and where the model holds liquid helium (a warning where no filled_volume selects it)."""
    if physics_spec.type == FILM_TYPE_NAME:
        return
    solver.wall_curvature = bool(values['wall_curvature'])
    libraries = {material.name: material.library for material in ctx.spec.materials}
    solver.helium_regions = [(region.name, region.mask) for region in ctx.material_regions
                             if (libraries.get(region.name) or region.name.lower()) == HELIUM_MATERIAL]


def validate(vctx, physics_spec, values) -> list:
    """Where filled volumes exist, and what they refuse."""
    filled = enabled(physics_spec, FILLED_FEATURE)
    if not filled:
        return []
    path = feature_path(physics_spec, filled[0])
    if physics_spec.type == FILM_TYPE_NAME:
        return [Issue('error', path, 'a flat film has no volume that helium could fill: use the physics type '
                                     'superfluid_film_3d (tetrahedra) or superfluid_film_axisymmetric for holes full of '
                                     'helium')]
    issues = [Issue('error', feature_path(physics_spec, feature),
                    f"does not work together with '{filled[0].name}' ({FILLED_FEATURE}): {_REFUSED[feature.type]}")
              for feature in enabled(physics_spec, *_REFUSED)]
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, 'a time-dependent run knows the thin film only: helium in filled volumes works in '
                                           'stationary, eigenfrequency, frequency response and optomechanics studies'))
    if not values['surface_tension'] or (values['helium_properties'] == TYPED and not values['helium_surface_tension'] > 0.0):
        issues.append(Issue('error', path, 'the free surface of a filled volume is held by surface tension: switch '
                                           'surface_tension on and give a value > 0'))
    taken = [(feature, set(entities)) for feature, entities in enabled_feature_entities(vctx, physics_spec,
                                                                                         (FILM_FEATURE, _UNCOATED))]
    for feature, entities in enabled_feature_entities(vctx, physics_spec, (FILLED_FEATURE,)):
        own = feature_path(physics_spec, feature)
        if 'all' in entities:
            issues.append(Issue('error', own, "selects 'all': select the objects drawn in the holes"))
            continue
        for other, objects in taken:
            both = set(entities) & objects - {'all'}
            if both:
                issues.append(Issue('error', own, f"{', '.join(sorted(both))} is also selected by '{other.name}' "
                                                  f'({other.type}): an object is a solid or full of helium'))
    return issues


AXISYMMETRIC_FEATURES = SURFACE_FEATURES = (
    FeatureType(
        FILLED_FEATURE, 'Filled volume', 'domain_condition', 'domain',
        summary='Marks holes, slots and gaps that are full of liquid helium. Draw the helium as an object that fits exactly '
                'into the hole.',
        description='The selected objects hold superfluid helium up to the faces around them: draw each one exactly as high as '
                    'its hole, flush with the coated faces, with the material vacuum or helium_4. Its faces against solids '
                    'carry no film; its free faces ("mouths") are liquid surfaces that join the films around them into one. '
                    'At rest a mouth is a meniscus, -(sigma / rho) lap z + V = mu_0, and the thickness there is its height '
                    'over the face (it may be negative). In waves the helium inside flows as a potential, div(rho_s grad Phi) = '
                    '0, incompressible (a warning above 1 % error). Painting helium_4 alone does not fill a hole. The drawing '
                    'decides, the run checks: a mouth that is not flush, a volume without one or without film at its rim are '
                    'refused; so is a filled volume that would empty (slope of the surface at the rim rho |mu_0| A / (sigma P) '
                    '> 0.9, area A, rim length P: a round hole of radius 100 nm on glass under films below 3.9 nm). Between '
                    'that and the limit at which an open hole fills both states are stable. mean_thickness x the '
                    'coated area (without mouths) is the helium of the film with the dips in the mouths, which make '
                    'the film itself a little thicker; the filled volume comes on top (bulk_volume); volume is all the '
                    'helium. For light, give '
                    'the object the material helium_4. Mirror planes may cut a filled volume. Not with a film temperature, '
                    'time-dependent runs, mode_nonlinearity, vortices and persistent currents.',
        apply=_apply_filled, grids=(TRIANGLE_MESH,)),
)


def filled_size(spec, physics_spec, parameters) -> float:
    """Expected size of the filled volumes in the drawing (cross-section [m^2], volume in 3D [m^3]), from the boxes
    around their objects; 0 when the geometry does not resolve."""
    filled = enabled(physics_spec, FILLED_FEATURE)
    if not filled:
        return 0.0
    from ...model.geometry import domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    try:
        shapes = resolve_geometry(spec, parameters, errors={})
        width, height = (evaluate_scalar(size, parameters) for size in (spec.domain.size_x, spec.domain.size_y))
        depth = domain_size_z(spec, parameters)
    except (ValueError, KeyError, TypeError):  # reported by validate
        return 0.0
    total = 0.0
    for name, (x0, y0, x1, y1) in domain_object_boxes(spec, shapes, [feature.selection for feature in filled], skip_all=True):
        sides = [min(x1, width) - max(x0, 0.0), min(y1, height) - max(y0, 0.0)]
        if depth is not None:
            z0, z1 = z_extent(name, shapes)
            sides.append(min(z1, depth) - max(z0, 0.0))
        total += math.prod(max(side, 0.0) for side in sides)
    return total
