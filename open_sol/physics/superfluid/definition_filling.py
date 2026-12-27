"""Helium that fills holes, slots and gaps, in the film types that have a volume mesh ((r, z) outlines, 3D): the feature that
says which objects are full, holes that fill and empty by themselves, the curvature energy of films on bent walls, and what
does not go together with them."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import enabled_feature_entities
from ...model.expressions import evaluate_scalar
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import (FILM_FEATURE, FILM_TEMPERATURE_FEATURE, FILM_TYPE_NAME, TYPED, UNCOATED_FEATURE,
                                empty_regions, enabled)
from .definition_nonlinear import SHIFT_FEATURE
from .definition_vortices import FLOW_FEATURES, FLOW_TABLE_FEATURE, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE
from .filling import place_text
from .hole_states import ADDING, HISTORIES, REMOVING, HolePlace, HoleStates

FILLED_FEATURE, HOLE_TABLE_FEATURE = 'filled_volume', 'hole_table'
DRAWN, AUTOMATIC = 'drawn', 'automatic'
HELIUM_MATERIAL = 'helium_4'
_NO_FLOW = 'the steady flow of vortices and currents inside filled volumes is not modelled'
_REFUSED = {
    **dict.fromkeys((*FLOW_FEATURES, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE), _NO_FLOW),
    FILM_TEMPERATURE_FEATURE: 'the temperature of the film is an unknown of a thin layer; the heat in a filled volume is not '
                              'modelled',
    SHIFT_FEATURE: 'the frequency shift with the height is written for a film without filled volumes'}

_SHRUNK = 0.25                  # corners of an element drawn in by this share must lie in the shape that holds its centre

SURFACE_SETTINGS = AXISYMMETRIC_SETTINGS = (
    Param('hole_filling', 'choice', DRAWN, label='Holes full of helium', choices=(DRAWN, AUTOMATIC),
          choice_labels=((DRAWN, 'As drawn'), (AUTOMATIC, 'Fill and empty by themselves')),
          help='drawn: exactly the filled_volume features are full; an open hole on whose wall no film stays, or a full one '
               'that empties, is an error. automatic: draw the solid alone; the run finds the holes and which of them are full '
               'at the amount of helium of each solve. Holes are what a difference cuts out of a coated solid and objects with '
               'the material vacuum, air or helium_4 in it, with flat mouths flush with coated faces; others stay open (a '
               'warning names them). A solve starts from helium_history, never from the previous sweep value. filled_volume '
               'still works: such a hole is always full. Needs surface_tension and wall_curvature. Features that do not work '
               'with filled volumes are refused once a hole fills; a time-dependent run keeps the state it starts with. The '
               'light does not know the state: leave the holes empty there when the amount of helium is swept, the '
               'scalars helium_optical_shift and helium_wavelength_shift add the helium of full holes to first order. '
               'The rates of waves that move the free surface of such a hole are then up to 6 % off (a warning says '
               'how much); paint it helium_4 for one amount of helium that fills it.',
          tip='Which holes are full of liquid helium.\n\n- As drawn: those you select in a filled volume.\n- Fill and empty by '
              'themselves: the amount of helium decides, as in an experiment.'),
    Param('helium_history', 'choice', ADDING, label='How the helium got there', choices=HISTORIES,
          choice_labels=((ADDING, 'Helium added step by step'), (REMOVING, 'Helium removed step by step')),
          visible_if=(('hole_filling', (AUTOMATIC,)),),
          help='Between two amounts of helium an open and a full hole are both stable (radius 100 nm on glass: films of 3.9 to '
               '4.5 nm on flat faces); the way there decides. adding: every hole starts open and fills once no film stays on '
               'its wall or two films meet; one closed at one end fills from there as soon as a meniscus holds. removing: '
               'every hole starts full and empties when its free surface meets the rim too steeply (rho |mu| A / (sigma P) '
               '> 0.9). A hole with inner corners fills as the largest round hole that fits in it; the feature '
               'corner_helium adds the helium in its corners before that. A narrow oval hole has films between the two '
               'limits (e.g. half axes 110 x 50 nm on glass: 3.0 to 3.4 nm) at which only its ends hold helium: there '
               'the run stops with an error, a sweep notes it and goes on. The hole_table lists both limits.',
          tip='Holes fill later than they empty, so the same amount of helium can leave a hole open or full.\n\nChoose whether '
              'helium was added to an empty chip or removed from a full one.'),
    Param('wall_curvature', 'bool', True, label='Curvature of the walls',
          help='Adds the surface energy of a film on a bent wall: with the wall curvatures kappa (> 0: hollow, the wall of a '
               'hole of radius R has 1 / R) the chemical potential gets -(sigma / rho) sum kappa / (1 - kappa h). The film in '
               'a hole is thicker than on a flat face, on a small sphere thinner, and beyond a limit (radius 100 nm on glass: '
               '12.6 nm on the wall, 4.5 nm on flat faces) no film stays open in a long hole: the run then says that the wall '
               'fills. Needs surface_tension; 3D: round walls need a mesh of geometry order 2, on flat facets the run checks a '
               'long hole of the same curvature instead. In (r, z) circles, ellipses and rounded rectangles are bent; '
               'a polygon, spline or r(phi) curve is flat between its corners, and a warning says where that counts. '
               'Along convex edges that are sharp or rounded with a few nm the film thins to about 1.8 nm (glass), '
               'within the distance sqrt(sigma / (rho dmu/dh)), 55 nm at 10 nm: resolve that with the mesh. Errors: '
               'volume and inertia of the film by thickness / radius, the attraction is that of a flat wall.',
          tip='Surface tension pulls helium into hollows and off bumps.\n\nIt matters in holes and on objects smaller than a '
              'few micrometres.'),
)
SURFACE_SCALARS = AXISYMMETRIC_SCALARS = {
    'bulk_volume': 'helium inside the filled volumes, up to the plane of their mouths [m^3] (0 without one; not part of '
                   'film_volume)',
    'mouth_slope': 'slope of the free surface at the rim of a filled volume [1], mean around the rim, of the steepest '
                   'mouth: above 0.3 the numbers get rough, near 1 the volume empties (0 without one). Around '
                   'an oval mouth it is steeper than this mean at the flat long sides, flatter at the narrow ends',
    'filling_optical_shift': 'optomechanics studies, change of the optical resonance by the helium in the filled volumes, to '
                             'first order in its permittivity [Hz] (first optomechanical_coupling)',
    'holes_full': "holes full of helium at rest, drawn filled_volume objects included (hole_filling 'automatic')",
    'holes_open': "holes with a film on their wall (hole_filling 'automatic')"}
HOLE_COLUMNS = (('radius', 'm'), ('area', 'm^2'), ('perimeter', 'm'), ('mouths', '1'), ('volume', 'm^3'), ('full', '1'),
                ('both_states', '1'), ('fills_above', 'm'), ('empties_below', 'm'), ('flat_film', 'm'), ('slope', '1'))


def _apply_filled(ctx, solver, feature_spec, values, selection):
    solver.add_filled(feature_spec.name, ctx.domain_mask(selection.entities))
    return None


def _hole_table_result(session, solver, runtime, feature_spec, options):
    if solver.holes is None:
        raise ValueError(f"hole_table '{feature_spec.name}': needs hole_filling 'automatic'")
    if solver._profile is None:
        raise ResultNotSolved(f"hole_table '{feature_spec.name}': not solved yet")
    axes = ('r', 'z') if solver.static_space.kind == 'outline' else ('x', 'y', 'z')
    return {'kind': 'table', 'columns': ['hole', *axes, *(name for name, _ in HOLE_COLUMNS)],
            'units': ['', *('m' for _ in axes), *(unit for _, unit in HOLE_COLUMNS)],
            'rows': [[row['name'], *map(float, row['centre']), *(row[name] for name, _ in HOLE_COLUMNS)]
                     for row in solver.holes.table(solver)]}


def hole_places(ctx) -> list:
    """[hole_states.HolePlace]: per shape that a difference takes away, all copies in arrays together, the mesh elements it
    takes; per object painted as empty space or helium its elements."""
    places = _cut_places(ctx)
    masks = dict(empty_regions(ctx))
    for material in ctx.spec.materials:
        if material.name not in masks:
            continue
        selection = ctx.selection(material.selection, 'domain')
        for name in () if selection.is_all else selection.objects:
            mask = to_host(ctx.domain_mask([name]) & masks[material.name])
            places.append(HolePlace(name, mask, False, _crossed(ctx, [name], mask)))
    return places


def _cut_places(ctx) -> list:
    from ...model.geometry import bounding_box, z_extent
    shapes, centres = ctx.resolved_geometry, ctx.domain.host_centroids()
    count, solid = centres.shape
    masks, crossed = {}, {}

    def box_of(name):
        x0, y0, x1, y1 = bounding_box(name, shapes)
        if solid == 2:
            return np.array([[x0, y0], [x1, y1]])
        z0, z1 = z_extent(name, shapes)
        return np.array([[x0, y0, z0], [x1, y1, z1]])
    for shape in list(shapes.values()):
        if shape.kind != 'difference':
            continue
        base, outer = shape.values['base'], box_of(shape.values['base'])
        for item in shape.values['subtract']:
            own = box_of(item)
            low, high = np.maximum(own[0], outer[0]), np.minimum(own[1], outer[1])
            near = np.flatnonzero(((centres >= low) & (centres <= high)).all(axis=1))
            near = near[_inside(shapes, (base, item), centres[near])]
            if not near.size:
                middle, points = 0.5 * (low + high), ctx.domain.mesh.points
                if ((low < high) & (middle > points.min(axis=0)) & (middle < points.max(axis=0))).all() and _inside(
                        shapes, (base, item), middle[None])[0]:
                    raise ValueError(f"the mesh has no element inside the hole '{item}' that a difference cuts near "
                                     f'{place_text(middle)}: refine the mesh there, or use the mesher \'gmsh\'')
                continue
            name = item.split('@')[0].split('[')[0]                  # copies of an array: <input>@<copy>, <array>[i,j]
            mask = masks.setdefault(name, np.zeros(count, dtype=bool))
            mask[near] = True
            crossed.setdefault(name, []).append((base, item))
    majority = getattr(ctx.domain.mesh, 'by_entity_majority', lambda values: values)      # as the masks of the objects
    result = []
    for name, mask in masks.items():
        cross = np.zeros(count, dtype=bool)
        for pair in crossed[name]:
            cross |= _crossed(ctx, pair, mask, centres)
        result.append(HolePlace(name, np.asarray(majority(mask), dtype=bool), True, cross))
    return result


def _inside(shapes, names, points) -> np.ndarray:
    """Bool per point: inside every one of the shapes."""
    from ...model.geometry import contains_points_3d, rasterize
    result = np.ones(len(points), dtype=bool)
    for name in names:
        found = (contains_points_3d(name, shapes, *points.T) if points.shape[1] == 3
                 else rasterize(name, shapes, *points.T, np))
        result &= np.asarray(found, dtype=bool)
    return result


def _crossed(ctx, names, mask, centres=None) -> np.ndarray:
    """Bool per mesh element of `mask` whose centre lies in all the shapes and a corner, drawn in by _SHRUNK, does not."""
    mesh, shapes = ctx.domain.mesh, ctx.resolved_geometry
    centres = ctx.domain.host_centroids() if centres is None else centres
    result, chosen = np.zeros(len(mask), dtype=bool), np.flatnonzero(mask)
    if getattr(mesh, 'entities', None) is not None:                  # gmsh cut the model along every shape
        return result
    chosen = chosen[_inside(shapes, names, centres[chosen])]
    cells = mesh.tets if centres.shape[1] == 3 else mesh.triangles
    for corner in range(cells.shape[1]):
        points = mesh.points[cells[chosen, corner]]
        result[chosen[~_inside(shapes, names, points + _SHRUNK * (centres[chosen] - points))]] = True
    return result


def set_up(ctx, solver, physics_spec, values) -> None:
    """The settings, and where the model holds liquid helium (a warning where no filled_volume selects it)."""
    if physics_spec.type == FILM_TYPE_NAME:
        return
    from ...materials import base_entry   # inside the function: the library imports physics.em
    solver.wall_curvature = bool(values['wall_curvature'])
    libraries = {material.name: material.library for material in ctx.spec.materials}
    solver.helium_regions = [(region.name, region.mask) for region in ctx.material_regions
                             if (base_entry(libraries.get(region.name)) or region.name.lower()) == HELIUM_MATERIAL]
    if values['hole_filling'] == AUTOMATIC:
        refused = [f"'{feature.name}' ({feature.type}) does not work with filled holes: {_REFUSED[feature.type]}"
                   for feature in enabled(physics_spec, *_REFUSED)]
        solver.holes = HoleStates(values['helium_history'], hole_places(ctx), refused)


def _hole_issues(physics_spec, values) -> list:
    """What hole_filling needs."""
    path, issues = ('physics', physics_spec.name), []
    if physics_spec.type == FILM_TYPE_NAME:
        return []
    if values['hole_filling'] == DRAWN:
        return [Issue('error', feature_path(physics_spec, feature), "lists the holes that fill by themselves: set "
                                                                    "hole_filling to 'automatic'")
                for feature in enabled(physics_spec, HOLE_TABLE_FEATURE)]
    if not values['wall_curvature'] or not values['surface_tension'] or (
            values['helium_properties'] == TYPED and not values['helium_surface_tension'] > 0.0):
        issues.append(Issue('error', path, "hole_filling 'automatic' needs surface_tension (> 0) and wall_curvature: they decide "
                                           'when a hole fills and when it empties'))
    if values['helium_history'] == REMOVING:
        issues += [Issue('error', feature_path(physics_spec, feature),
                         f"does not work with hole_filling 'automatic' and helium_history 'removing', which starts with every "
                         f'hole full: {_REFUSED[feature.type]}') for feature in enabled(physics_spec, *_REFUSED)]
    return issues


def validate(vctx, physics_spec, values) -> list:
    """Where filled volumes exist, and what they refuse."""
    filled = enabled(physics_spec, FILLED_FEATURE)
    if not filled:
        return _hole_issues(physics_spec, values)
    path = feature_path(physics_spec, filled[0])
    if physics_spec.type == FILM_TYPE_NAME:
        return [Issue('error', path, 'a flat film has no volume that helium could fill: use the physics type '
                                     'superfluid_film_3d (tetrahedra) or superfluid_film_axisymmetric for holes full of '
                                     'helium')]
    issues = _hole_issues(physics_spec, values)
    issues += [Issue('error', feature_path(physics_spec, feature),
                    f"does not work together with '{filled[0].name}' ({FILLED_FEATURE}): {_REFUSED[feature.type]}")
              for feature in enabled(physics_spec, *_REFUSED)]
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, 'a time-dependent run knows the thin film only: helium in filled volumes works in '
                                           'stationary, eigenfrequency, frequency response and optomechanics studies'))
    if not values['surface_tension'] or (values['helium_properties'] == TYPED and not values['helium_surface_tension'] > 0.0):
        issues.append(Issue('error', path, 'the free surface of a filled volume is held by surface tension: switch '
                                           'surface_tension on and give a value > 0'))
    taken = [(feature, set(entities)) for feature, entities in enabled_feature_entities(vctx, physics_spec,
                                                                                         (FILM_FEATURE,
                                                                                          UNCOATED_FEATURE))]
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
                'into the hole, or select the hole that a difference cuts, as <object>.<hole>.',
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
                    'time-dependent runs, mode_nonlinearity, vortices and persistent currents. To let the amount of helium '
                    "decide which holes are full, set hole_filling to 'automatic' instead.",
        apply=_apply_filled, grids=(TRIANGLE_MESH,)),
    FeatureType(
        HOLE_TABLE_FEATURE, 'Hole table', 'monitor', None, result_kind='table',
        summary='The holes that fill and empty by themselves: which are full, and at which film thickness they change.',
        description="One row per hole of hole_filling 'automatic' and per filled_volume: name of the shape, centre, radius 2 A / P, "
                    'area A and perimeter P (length of the rim) of the mouth that empties first, number of mouths, '
                    'volume, '
                    'full (1 or 0), both_states (1: the other state is stable at this amount of helium too), '
                    'fills_above and empties_below (film '
                    'thickness on flat faces at the limits of a long hole with this wall, or, with inner corners, of the largest '
                    'round hole in it, and this mouth; the solve decides, a hole shorter than about three radii fills later; '
                    'nan: no film on the wall; elements of half the radius find them to 0.5 % in 3D), flat_film (such a film now) and '
                    'slope of the free surface at the rim (of an open hole: that it would have). Volumes are those of the drawn '
                    'part.',
        result=_hole_table_result, grids=(TRIANGLE_MESH,)),
)


def filled_size(spec, physics_spec, parameters) -> float:
    """Expected size of the filled volumes in the drawing (cross-section [m^2], volume in 3D [m^3]), from the boxes
    around their objects, with hole_filling 'automatic' also of what differences take away (all of it full: the largest
    case); 0 when the geometry does not resolve."""
    filled = enabled(physics_spec, FILLED_FEATURE)
    automatic = (physics_spec.settings or {}).get('hole_filling') == AUTOMATIC
    if not filled and not automatic:
        return 0.0
    from ...model.geometry import bounding_box, domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    try:
        shapes = resolve_geometry(spec, parameters, errors={})
        width, height = (evaluate_scalar(size, parameters) for size in (spec.domain.size_x, spec.domain.size_y))
        depth = domain_size_z(spec, parameters)
    except (ValueError, KeyError, TypeError):  # reported by validate
        return 0.0
    total = 0.0
    boxes = [(name, box, (0.0, 0.0, width, height), (0.0, depth)) for name, box in domain_object_boxes(
        spec, shapes, [feature.selection for feature in filled], skip_all=True)]
    for shape in shapes.values() if automatic else ():
        if shape.kind == 'difference':
            base = shape.values['base']
            low, high = z_extent(base, shapes) if depth is not None else (0.0, None)
            for item in shape.values['subtract']:
                parts = _array_parts(shapes, item)
                boxes += [(name, bounding_box(name, shapes), bounding_box(base, shapes),
                           (max(low, 0.0), None if depth is None else min(high, depth))) for name in parts]
    for name, box, within, levels in boxes:
        sides = [min(box[2], within[2], width) - max(box[0], within[0], 0.0),
                 min(box[3], within[3], height) - max(box[1], within[1], 0.0)]
        if depth is not None:
            z0, z1 = z_extent(name, shapes)
            sides.append(min(z1, levels[1]) - max(z0, levels[0]))
        total += math.prod(max(side, 0.0) for side in sides)
    return total


def _array_parts(shapes, name) -> list:
    """The copies of an array and the inputs of a union, whose box says little about their size; else the shape itself."""
    from ...model.geometry import UNION_KINDS
    shape = shapes[name]
    return ([part for item in shape.values['inputs'] for part in _array_parts(shapes, item)] if shape.kind in UNION_KINDS
            else [name])
