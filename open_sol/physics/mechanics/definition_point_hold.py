"""Feature point_constraint of the FEM solids (linear and nonlinear, triangles and tetrahedra): displacement components
held at the mesh nodes of point objects (point_hold.py)."""
from ...core.constants import TRIANGLE_MESH
from ...model.schema import FeatureType, Issue, feature_path
from .definition_common import POINT_CONSTRAINT_FEATURE
from .definition_interface_layer import SPLIT_POINT_TEXT, points_on_split
from .point_hold import nearest_solid_node, solid_nodes
from .solver_common import SupportRegion

_POINT_TEXT = (
    'Made for taking a rigid motion away: a body whose loads balance each other needs just enough holds that it can '
    'neither shift nor turn (3D: u_x, u_y, u_z at one point, two components at a second, one at a third; 2D: u_x and '
    'u_y at one, one component at a second; axisymmetric: u_y at one point). Such a point carries no force and changes '
    'no stress. A point that carries a real force has a displacement that depends on the mesh and grows without limit '
    'as it is refined; after a static or time-stepping solve a warning then shows its force beside the loads and the '
    'internal forces (above 0.1 % of them). A point in an axisymmetric model off the axis is a ring. A point on an '
    'interface layer or crack is refused (two displacements); beside it, or where the interface ends inside the solid, '
    'it holds as anywhere else. ')
_SPLIT_REMEDY = ('Move the point into the body that is to be held, at least one element away from the interface, or '
                 'hold a face or a small domain of that body')


def point_nodes(ctx, solver, objects) -> list:
    """The mesh node of every point object: the one the 2D mesher put there, in 3D the nearest of the solid."""
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        return [nearest_solid_node(ctx.domain, ctx.point_position(name), name) for name in objects]
    nodes = [ctx.point_node(name) for name in objects]
    solid = solid_nodes(ctx.domain)
    for name, node in zip(objects, nodes):
        if not solid[node]:
            raise ValueError(f"point '{name}' lies off the solid: no element with stiffness touches it")
    return nodes


def hold_points(ctx, solver, feature_spec, selection, hold):
    """hold(node ids) -> held dof mask, registered for its reaction and the check of its force; (region, mask)."""
    nodes = point_nodes(ctx, solver, selection.objects)
    doubled = solver.doubled_nodes(nodes)
    if doubled.any():
        names = ', '.join(f"'{name}'" for name, twice in zip(selection.objects, doubled) if twice)
        raise ValueError(f"point_constraint '{feature_spec.name}': the mesh node of point {names} {SPLIT_POINT_TEXT}. "
                         f'{_SPLIT_REMEDY}')
    mask = hold(nodes)   # a node with one displacement keeps its number when the interfaces are split
    return solver.register_point_hold(SupportRegion(feature_spec.name, mask)), mask


def point_held(vctx, physics_type, feature, axes) -> list:
    """[(feature name, axis)] a point_constraint holds (definition_common.support_holders); [] while its values do not
    resolve."""
    values = vctx.values(physics_type.feature_type(feature.type).params, feature.params)
    return [] if values is None else [(feature.name, axis) for axis in axes if values.get(f'u_{axis}') is not None]


def _validate(names):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = [Issue('error', path, f"point '{name}' {SPLIT_POINT_TEXT}. {_SPLIT_REMEDY}")
                  for name in points_on_split(vctx, physics_spec, vctx.objects(feature_spec.selection))]
        if all(values.get(name) is None for name in names):
            issues.append(Issue('error', path, f'holds nothing: set at least one of {", ".join(names)} (0 = held in '
                                               'place, empty = free)'))
        return issues
    return validate


def point_constraint_feature(mesh_kind, params, apply, result, support_text) -> FeatureType:
    dimensions = 2 if mesh_kind == TRIANGLE_MESH else 3
    place = ('the mesh node at the point (the mesher puts one there)' if dimensions == 2 else
             'the mesh node of the solid nearest to the point (at most one element edge away)')
    return FeatureType(
        POINT_CONSTRAINT_FEATURE, 'Point constraint', 'boundary_condition', 'point', object_kinds=('point',),
        params=params, result_kind='table',
        summary='Holds the solid at single points, just enough that it cannot shift or turn as a whole.',
        description=f'Prescribed displacement components at {place}; an empty component stays free. {_POINT_TEXT}'
                    f'{support_text}',
        apply=apply, result=result, validate=_validate(tuple(param.name for param in params)), grids=(mesh_kind,))
