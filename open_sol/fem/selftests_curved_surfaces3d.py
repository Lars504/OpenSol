"""Self-tests of the curved surfaces beyond sphere and cylinder (fem.curved3d: elliptic cylinders, elliptic and circular
cone frusta, rounded corners; CPU, specs() empty, check({}) without gmsh): closest-point projections, volume and area
convergence of a tapered elliptic column, the curved walls of a swept mesh. frustum_mesh serves the solid's tests
(physics/mechanics/selftests_curved_solid3d)."""
import math

import numpy as np

from ..core.constants import TETRAHEDRON_MESH
from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks
from ..model.spec import DomainSpec, GeometrySpec, MeshBoundaryLayerSpec, MeshSpec, ModelSpec

# tapered elliptic column along z: semi-axes (a, b) at z = 0 and z = height, turned by _TURN about its axis
_ENDS = ((1.0, 0.6), (0.8, 0.45))
_HEIGHT = 0.7
_TURN = math.radians(25.0)
_LEVELS = ((8, 2, 2), (16, 4, 4))   # (angular cells, rings, layers) of the coarse / fine mesh
_START = 10.0                       # deg: first node ray, so that no side facet is flat on an axis plane
_ROUND_OFF = 1e-10
_STRAIGHT_ORDER = 1.7               # observed orders (asymptotic 2 and 4) and gain: uncalibrated bounds
_CURVED_ORDER = 2.8
_CURVED_GAIN = 20.0
_SEED = 21


def _ellipse_loop(centre, semi_axes, angle):
    """gmsh3d prism loop of an ellipse: four quarter arcs from the end of semi-axis a, counter-clockwise."""
    first = np.array([math.cos(angle), math.sin(angle)])
    second = np.array([-math.sin(angle), math.cos(angle)])
    arms = (semi_axes[0] * first, semi_axes[1] * second, -semi_axes[0] * first, -semi_axes[1] * second)
    return tuple((tuple(float(value) for value in np.add(centre, arm)), tuple(centre)) for arm in arms)


def frustum_surface(axis=2, centre=(0.0, 0.0), ends=_ENDS, start=0.0, height=_HEIGHT):
    """The fem.curved3d.RuledMantle of a tapered elliptic prism turned by _TURN."""
    from .curved3d import solid_surfaces
    from .gmsh3d import Solid
    loops = tuple(_ellipse_loop(centre, semi_axes, _TURN) for semi_axes in ends)
    surface, = solid_surfaces([Solid('column', 'prism', (start, start + height), axis=axis, loops=loops)])
    return surface


def frustum_mesh(level=0, curved=True):
    """The tapered elliptic column: a polar prism mesh of the unit disc, every layer scaled to its ellipse; curved: the
    side's edges on the mantle (the elements about the axis stay straight)."""
    from .curved3d import curved_mesh
    from .mesh3d import build_tetrahedron_mesh
    from .prism_layers import polar_prism_mesh
    cells, rings, layers = _LEVELS[level]
    disc = polar_prism_mesh(np.linspace(0.0, 1.0, rings + 1), cells, np.linspace(0.0, _HEIGHT, layers + 1),
                            start=_START)
    fraction = disc.points[:, 2:] / _HEIGHT
    semi_axes = np.asarray(_ENDS[0]) * (1.0 - fraction) + np.asarray(_ENDS[1]) * fraction
    turn = np.array([[math.cos(_TURN), math.sin(_TURN)], [-math.sin(_TURN), math.cos(_TURN)]])
    points = np.column_stack([(disc.points[:, :2] * semi_axes) @ turn, disc.points[:, 2]])
    mesh = build_tetrahedron_mesh(points, disc.tets)
    return curved_mesh(mesh, [frustum_surface()]) if curved else mesh


def boundary_sides(mesh) -> tuple:
    """(outer boundary faces, bool per face: the outward normal along (b - a) x (c - a) of the ascending nodes)."""
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    corners = mesh.points[mesh.faces[faces]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    inward = mesh.centroids()[mesh.face_elements[faces, 0]] - corners[:, 0]
    return faces, np.einsum('kd,kd->k', normals, inward) < 0.0


def frustum_volume() -> float:
    """pi h (a0 b0 / 3 + a1 b1 / 3 + (a0 b1 + a1 b0) / 6): the integral of pi a(z) b(z)."""
    (a0, b0), (a1, b1) = _ENDS
    return math.pi * _HEIGHT * ((a0 * b0 + a1 * b1) / 3.0 + (a0 * b1 + a1 * b0) / 6.0)


def _side_area() -> float:
    """Area of the ruled side by quadrature of |r_t x r_s| (trapezoidal in t, Gauss-Legendre in the height)."""
    (a0, b0), (a1, b1) = _ENDS
    angle = 2.0 * math.pi * np.arange(400) / 400
    nodes, weights = np.polynomial.legendre.leggauss(12)
    fraction = 0.5 * (nodes[:, None] + 1.0)
    a, b = a0 + fraction * (a1 - a0), b0 + fraction * (b1 - b0)
    cosine, sine = np.cos(angle), np.sin(angle)
    element = np.sqrt((b * _HEIGHT * cosine) ** 2 + (a * _HEIGHT * sine) ** 2
                      + (a * (b1 - b0) * sine ** 2 + b * (a1 - a0) * cosine ** 2) ** 2)
    return float(0.5 * weights @ element.mean(axis=1)) * 2.0 * math.pi


def _check_projection(_):
    """Closest points of ruled mantles against dense samples of the same ellipse, a circle against the cylinder's radial
    projection, kept coordinates, a rounded corner's quadrant, two crossing cylinders, twisted ends."""
    from .curved3d import _FRAME_AXES, SURFACE_RTOL, AnalyticSurface, _intersection_midpoints, solid_surfaces
    from .gmsh3d import Solid
    checks = SubChecks()
    add = checks.add_bound
    rng = np.random.default_rng(_SEED)
    count, centre, start = 40, (0.3, -0.2), 0.1
    angle, factor = rng.uniform(0.0, 2.0 * math.pi, count), rng.uniform(0.7, 1.3, count)
    fraction = rng.uniform(0.0, 1.0, count)
    a, b = (_ENDS[0][side] + fraction * (_ENDS[1][side] - _ENDS[0][side]) for side in (0, 1))
    turn = np.array([[math.cos(_TURN), math.sin(_TURN)], [-math.sin(_TURN), math.cos(_TURN)]])
    dense = np.linspace(0.0, 2.0 * math.pi, 3601)
    outline = np.stack([a[:, None] * np.cos(dense), b[:, None] * np.sin(dense)], axis=-1) @ turn + centre
    plane = np.stack([a * factor * np.cos(angle), b * factor * np.sin(angle)], axis=1) @ turn + centre
    for axis in range(3):
        first, second, along = _FRAME_AXES[axis]
        points = np.empty((count, 3))
        points[:, first], points[:, second] = plane.T
        points[:, along] = start + fraction * _HEIGHT
        surface = frustum_surface(axis, centre, start=start)
        moved = surface.project(points)
        add(f'on_surface_{axis}', float(surface.distance(moved).max()), _ROUND_OFF)
        add(f'all_on_surface_{axis}', float(surface.on_surface(moved).sum()), count, at_least=True)
        add(f'height_kept_{axis}', float(np.abs(moved[:, along] - points[:, along]).max()), 0.0)
        step = np.linalg.norm(moved - points, axis=1)
        nearest = np.linalg.norm(outline - plane[:, None], axis=2).min(axis=1)
        add(f'closest_{axis}', float((step - nearest).max()), _ROUND_OFF)
        add(f'not_beyond_{axis}', float((nearest - step).max()), 1e-3)   # within half a sample spacing
        checks.add(f'inside_{axis}', bool((surface.inside(points) == (factor < 1.0)).all()))
    circle = frustum_surface(ends=((0.8, 0.8), (0.8, 0.8)))
    cylinder = AnalyticSurface('cylinder', np.zeros(3), 0.8, axis=2, length=_HEIGHT)
    points = np.column_stack([plane - centre, fraction * _HEIGHT])
    add('circle_is_radial', float(np.abs(circle.project(points) - cylinder.project(points)).max()), _ROUND_OFF)
    fixed = np.zeros((count, 3), dtype=bool)
    fixed[:, 0] = True
    points[:, 0] = 0.2
    surface = frustum_surface()
    held = surface.project(points, fixed)
    add('kept_coordinate', float(np.abs(held[:, 0] - 0.2).max()), 0.0)
    add('kept_on_surface', float(surface.distance(held).max()), 1e-8)
    # tapered rounded corner: one quarter arc about (0, 0), radius 0.5 -> 0.3, closed by lines
    loops = tuple((((radius, 0.0), (0.0, 0.0)), ((0.0, radius), None), ((-1.0, -1.0), None)) for radius in (0.5, 0.3))
    corner, = solid_surfaces([Solid('corner', 'prism', (0.0, 1.0), loops=loops)])
    middle = 0.4 * math.sqrt(0.5)
    on_corner = corner.on_surface(np.array([[middle, middle, 0.5], [-middle, middle, 0.5], [middle, middle, 1.2]]))
    checks.add('quarter_only', on_corner.tolist() == [True, False, False], on_corner.tolist())
    # an edge on two crossing cylinders of radius 1 along x and z: |y| of the intersection from either equation
    crossing = (AnalyticSurface('cylinder', np.array([-2.0, 0.0, 0.0]), 1.0, axis=0, length=4.0),
                AnalyticSurface('cylinder', np.array([0.0, 0.0, -2.0]), 1.0, axis=2, length=4.0))
    chord = np.array([[0.5, 0.75, 0.5], [0.3, 0.9, 0.35]])
    shared = _intersection_midpoints(chord, crossing, np.ones((2, 2), dtype=bool), np.zeros((2, 3), dtype=bool))
    add('on_both_surfaces', max(float(surface.distance(shared).max()) for surface in crossing), SURFACE_RTOL)
    twisted = (_ellipse_loop((0.0, 0.0), _ENDS[0], 0.0), _ellipse_loop((0.0, 0.0), _ENDS[1], 0.2))
    checks.add_raises('twisted_ends_refused',
                      lambda: solid_surfaces([Solid('twisted', 'prism', (0.0, 1.0), loops=twisted)]))
    return checks.result()


def _check_volume(_):
    """Volume and side area of the tapered elliptic column through the assemblers (sums of load vectors), straight and
    curved at two refinements; the closed surface's vector area; a folded element."""
    from dataclasses import replace

    from .assembly3d import assemble_face_load_3d, assemble_face_normal_load_3d, assemble_lagrange_load_3d
    from .curved3d import check_curved_elements
    from .dofs3d import lagrange_dofs_3d
    checks = SubChecks()
    add = checks.add_bound
    errors = {name: [] for name in ('volume_straight', 'volume_curved', 'area_straight', 'area_curved')}
    exact_volume, exact_area = frustum_volume(), _side_area()
    for level in range(len(_LEVELS)):
        for kind in ('straight', 'curved'):
            mesh = frustum_mesh(level, curved=kind == 'curved')
            dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
            faces, outward = boundary_sides(mesh)
            side = np.ptp(mesh.points[mesh.faces[faces], 2], axis=1) > 0.0
            volume = float(assemble_lagrange_load_3d(dofs).sum())
            area = float(assemble_face_load_3d(dofs, faces[side]).sum())
            errors[f'volume_{kind}'].append(abs(volume / exact_volume - 1.0))
            errors[f'area_{kind}'].append(abs(area / exact_area - 1.0))
            closed = assemble_face_normal_load_3d(dofs, faces, outward).sum(axis=0)
            add(f'closed_surface_{kind}_{level}', float(np.abs(closed).max()) / exact_area, _ROUND_OFF)
            add(f'isoparametric_{kind}_{level}', abs(float(dofs.isoparametric) - float(kind == 'curved')), 0.0)
    for quantity in ('volume', 'area'):
        for kind, order in (('straight', _STRAIGHT_ORDER), ('curved', _CURVED_ORDER)):
            coarse, fine = errors[f'{quantity}_{kind}']
            add(f'{quantity}_{kind}_order', math.log2(coarse / fine), order, at_least=True)
        add(f'{quantity}_gain', errors[f'{quantity}_straight'][1] / errors[f'{quantity}_curved'][1], _CURVED_GAIN,
            at_least=True)
    mesh = frustum_mesh()
    bent = np.flatnonzero(mesh.curved_edges())[0]
    midpoints = mesh.edge_midpoints.copy()
    midpoints[bent] *= np.array([-1.0, -1.0, 1.0])   # through the column
    checks.add_raises('folded_element_refused',
                      lambda: check_curved_elements(replace(mesh, edge_midpoints=midpoints)))
    checks.add_raises('linear_field_refused', lambda: lagrange_dofs_3d(mesh, 1, geometry_order=2))
    return checks.result(errors=errors)


# ---- the swept path: a box with an elliptic column, a rounded bar and a disc cut by the window side x = 0 ----
_UM = 1e-6
_SIZE = (2.0 * _UM, 1.6 * _UM, 0.2 * _UM)
_H = 0.2 * _UM
_COLUMN = {'cx': 1.3 * _UM, 'cy': 0.5 * _UM, 'a': 0.4 * _UM, 'b': 0.2 * _UM, 'angle': 30.0}
_BAR = {'x0': 0.9 * _UM, 'y0': 1.0 * _UM, 'x1': 1.7 * _UM, 'y1': 1.4 * _UM, 'r': 0.15 * _UM}
_DISC = {'cx': 0.0, 'cy': 0.8 * _UM, 'r': 0.45 * _UM}


def _swept_spec(**changes):
    values = dict(name='swept', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_H, mesher='builtin', sweep_axis='z',
                  geometry_order=2)
    values.update(changes)
    spec = ModelSpec(title='Self-test: curved walls of a swept mesh',
                     domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1], size_z=_SIZE[2]))
    spec.geometry = [GeometrySpec('column', 'ellipse', dict(_COLUMN)),
                     GeometrySpec('bar', 'rounded_rectangle', dict(_BAR)), GeometrySpec('disc', 'circle', dict(_DISC))]
    spec.meshes = [MeshSpec(**values)]
    return spec


def _check_swept(_):
    """Object volumes of the curved swept mesh (its straight twin beside), the box volume, flat window sides, the
    refusal on the builtin Kuhn split."""
    from ..model.geometry import resolve_geometry
    from ..model.meshing import tetrahedron_sizing
    from ..model.schema import get_registry
    from ..model.tetrahedral_meshing import element_membership, tetrahedralize
    from .assembly3d import assemble_lagrange_load_3d
    from .dofs3d import lagrange_dofs_3d
    checks = SubChecks()
    add = checks.add_bound
    registry = get_registry()
    spec = _swept_spec()
    mesh = tetrahedralize(spec, {}, registry, 'swept')
    shapes = resolve_geometry(spec, {})
    dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
    height = _SIZE[2]
    sides = (_BAR['x1'] - _BAR['x0']) * (_BAR['y1'] - _BAR['y0'])
    exact = {'column': math.pi * _COLUMN['a'] * _COLUMN['b'] * height,
             'bar': (sides - (4.0 - math.pi) * _BAR['r'] ** 2) * height,
             'disc': 0.5 * math.pi * _DISC['r'] ** 2 * height}
    errors = {}
    for name, volume in exact.items():
        members = element_membership(mesh, name, shapes)
        straight = abs(float(mesh.volumes()[members].sum()) / volume - 1.0)
        curved = abs(float(assemble_lagrange_load_3d(dofs, elements=members).sum()) / volume - 1.0)
        errors[name] = {'straight': straight, 'curved': curved}
        add(f'{name}_volume', curved, 1e-3)
        add(f'{name}_gain', straight / curved, _CURVED_GAIN, at_least=True)
    add('box_volume', abs(float(assemble_lagrange_load_3d(dofs).sum()) / math.prod(_SIZE) - 1.0), _ROUND_OFF)
    midpoints = mesh.edge_midpoints
    off_plane = 0.0
    for face, faces in mesh.face_tags.items():
        axis = 'xyz'.index(face[0])
        plane = 0.0 if face.endswith('_lo') else _SIZE[axis]
        edges = np.unique(mesh.element_edges[mesh.face_elements[faces, 0]])
        on_side = np.abs(mesh.points[mesh.edges[edges], axis] - plane).max(axis=1) <= 1e-12 * _SIZE[0]
        off_plane = max(off_plane, float(np.abs(midpoints[edges[on_side], axis] - plane).max()) / _SIZE[0])
    add('window_sides_flat', off_plane, 1e-12)
    kuhn = _swept_spec(sweep_axis='none')
    checks.add_raises('builtin_split_refused', lambda: tetrahedron_sizing(kuhn, kuhn.meshes[0], {}, registry))
    return checks.result(errors=errors, elements=mesh.n_elements, curved_elements=int(mesh.curved_elements().sum()))


def _check_disc_on_post(_):
    """A disc on an elliptic post, curved: on the polar grid with rings narrower than the bulge of a segment (narrow
    rings bend along: no thin element) and on free triangles (the walls go on above the post as planes between equal
    regions, which must not hold the rim): the volumes are the drawn ones, that of the box is exact. Segments that
    bulge into the window side are refused by check's test of one layer and by the mesher alike, rows of elements
    thinner than the bulge outside the post by the mesher (not left straight)."""
    from ..model.geometry import resolve_geometry
    from ..model.meshing import tetrahedron_sizing
    from ..model.schema import get_registry
    from ..model.swept_meshing import polar_fold_problem
    from ..model.tetrahedral_meshing import element_membership, tetrahedralize
    from .assembly3d import assemble_lagrange_load_3d
    from .dofs3d import lagrange_dofs_3d
    checks, registry = SubChecks(), get_registry()
    radius, height, half = 1.0 * _UM, 0.2 * _UM, 1.2 * _UM
    post = {'a': 0.3 * _UM, 'b': 0.2 * _UM, 'angle': 25.0}

    def model(**mesh):
        spec = ModelSpec(title='Self-test: a curved disc on a post',
                         domain=DomainSpec(size_x=2.0 * half, size_y=2.0 * half, size_z=2.0 * height))
        spec.geometry = [GeometrySpec('disc', 'cylinder_z', {'cx': half, 'cy': half, 'r': radius, 'z0': height,
                                                             'z1': 2.0 * height}),
                         GeometrySpec('post', 'ellipse', {'cx': half, 'cy': half, 'z0': 0.0, 'z1': height, **post})]
        spec.meshes = [MeshSpec(name='swept', kind=TETRAHEDRON_MESH, mode='uniform', mesher='builtin', sweep_axis='z',
                                geometry_order=2, **mesh)]
        return spec
    exact = {'disc': math.pi * radius ** 2 * height, 'post': math.pi * post['a'] * post['b'] * height}
    found = {}
    for kind, mesh_values in (('polar', dict(dx=0.05 * _UM, polar_segments=16)),
                              ('free', dict(dx=0.25 * _UM, curvature_factor=0.4))):
        spec = model(**mesh_values)
        mesh, shapes = tetrahedralize(spec, {}, registry, 'swept'), resolve_geometry(spec, {})
        dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
        for name, volume in exact.items():
            members = element_membership(mesh, name, shapes)
            error = abs(float(assemble_lagrange_load_3d(dofs, elements=members).sum()) / volume - 1.0)
            found[f'{kind}_{name}'] = error
            checks.add_bound(f'{kind}_{name}_volume', error, 1e-3)
        checks.add_bound(f'{kind}_box', abs(float(assemble_lagrange_load_3d(dofs).sum())
                                            / (8.0 * half ** 2 * height) - 1.0), _ROUND_OFF)
    coarse = model(dx=0.25 * _UM, polar_segments=8)
    sizing = tetrahedron_sizing(coarse, coarse.meshes[0], {}, registry)
    checks.add_bound('check_refuses_bulge', float('polar_segments' in polar_fold_problem(
        resolve_geometry(coarse, {}), sizing)), 1.0, at_least=True)
    checks.add_raises('mesher_refuses_bulge', lambda: tetrahedralize(coarse, {}, registry, 'swept'))
    layered = model(dx=0.25 * _UM, boundary_layers=[MeshBoundaryLayerSpec('post', first=0.004 * _UM, layers=2,
                                                                          side='outside')])
    checks.add_raises('thin_outer_rows_refused', lambda: tetrahedralize(layered, {}, registry, 'swept'))
    return checks.result(errors=found)


CURVED_SURFACES_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_curved_surface_projection',
        label='FEM tetrahedra: projection onto elliptic and tapered surfaces',
        description='CPU: 40 points beside a tapered elliptic column (any extrusion axis) move to the closest point of '
                    'the ellipse at their own height (against 3601 samples of it), a circle gives the radial '
                    'projection of a cylinder, a kept coordinate stays exact, a rounded corner covers its quadrant '
                    'only, an edge on two crossing cylinders lands on both, twisted prism ends raise. error = number '
                    'of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_projection,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_curved_surface_volume',
        label='FEM tetrahedra: volume and area of a tapered elliptic column, straight vs curved',
        description=f'CPU: polar prism meshes of {_LEVELS[0][0]} and {_LEVELS[1][0]} angular cells: volume and side '
                    f'area from the quadratic load vectors converge with order >= {_STRAIGHT_ORDER:g} (straight) and '
                    f'>= {_CURVED_ORDER:g} (curved), curved >= {_CURVED_GAIN:g} x closer on the finer mesh '
                    '(uncalibrated bounds); the vector area of the closed surface vanishes (1e-10, the rule integrates '
                    'n dA exactly); a folded element and a linear field on curved elements raise. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_volume,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_curved_swept_mesh',
        label='FEM tetrahedra: curved walls of a swept mesh',
        description='CPU, builtin footprint mesher: geometry_order 2 with sweep_axis z on a box holding a turned '
                    'elliptic column, a rounded bar and a disc cut by the window side: object volumes within 1e-3 and '
                    f'>= {_CURVED_GAIN:g} x closer than the straight elements (uncalibrated), the box volume to 1e-10 '
                    '(no gap between curved neighbours), window sides flat; the builtin Kuhn split raises. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_swept,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_curved_disc_on_post',
        label='FEM tetrahedra: curved disc on an elliptic post, swept',
        description='CPU: geometry_order 2 with sweep_axis z on a disc standing on an elliptic post, on a polar grid '
                    'of 16 segments whose rings are narrower than the bulge of a segment, and on free triangles: '
                    'object volumes within 1e-3 of the drawn ones, the box volume to 1e-10. With 8 segments the wall '
                    'bulges into the window side: refused before the mesh is built (check) and by the mesher; so are '
                    'element rows outside the post that are thinner than the bulge. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_disc_on_post,
        max_wall_time=60.0),
)
