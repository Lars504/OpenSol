"""Self-tests of the sampled curves spline and polar_curve (CPU, specs() empty, check({}) directly): against closed
forms (Catmull-Rom through points on a circle, B-spline joints of a regular polygon, area of a dented disk), rasters /
outlines / bounding box of the sampled polygon, a built-in triangle mesh whose region area is the polygon's, validation
messages, array copies and a 3D prism with a taper."""
import math

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .spec import DomainSpec, GeometrySpec, ModelSpec

_UM = 1e-6
_WINDOW = (2.0 * _UM, 2.0 * _UM)
_CENTRE = (1.0 * _UM, 1.0 * _UM)
_RADIUS = 0.6 * _UM
_THROUGH_POINTS = 24          # points on the circle (Catmull-Rom through them)
_THROUGH_SEGMENTS = 16
# uniform Catmull-Rom on a circle (equal chords: centripetal = uniform) sits inside it by (1 - (18 cos(t / 2) - 2
# cos(3 t / 2)) / 16) R at mid-span, t = 2 pi / 24: 1.1e-4 R; the 384-gon of its samples loses (2 pi / 384)^2 / 6 of
# the area more: about 2e-4 of pi R^2 in all
_CIRCLE_AREA_RTOL = 5e-4
_CIRCLE_RADIAL_RTOL = 2e-4
# smallest curvature radius of the closed cubics on a regular n-gon (t = 2 pi / n, c = cos t), at the joints (sampled
# exactly; mid-span is rounder): uniform Catmull-Rom (1 + c) R / (2 (2 - c)) = 0.951 R at n = 24 (tangent continuous
# only), uniform B-spline (1 + c) R / 2 = 0.933 R at n = 12 (its joints sit at (4 + 2 c) R / 6)
_CURVATURE_RTOL = 1e-6
_B_SPLINE_POINTS = 12         # regular 12-gon control polygon of circumradius R
_B_SPLINE_SEGMENTS = 8
_EXACT_RTOL = 1e-12
_RASTER_PIXELS = 400
_H = 0.1 * _UM                # triangle mesh h_max [m]
_MESH_AREA_RTOL = 1e-9        # mesh region vs the polygon: the same straight boundary
_TAPER_ANGLE = 10.0           # deg


def _circle_points(count, radius=_RADIUS, phase=0.0):
    angles = phase + 2.0 * math.pi * np.arange(count) / count
    return [(float(_CENTRE[0] + radius * math.cos(angle)), float(_CENTRE[1] + radius * math.sin(angle)))
            for angle in angles]


def _spec(objects, size=_WINDOW, size_z=None) -> ModelSpec:
    spec = ModelSpec(title='Self-test: spline geometry', domain=DomainSpec(size_x=size[0], size_y=size[1],
                                                                           size_z=size_z))
    spec.geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in objects]
    return spec


def _shapes(objects, size=_WINDOW, size_z=None):
    from .geometry import resolve_geometry

    return resolve_geometry(_spec(objects, size, size_z), {})


def _shoelace(vertices) -> float:
    vertices = np.asarray(vertices, dtype=np.float64)
    following = np.roll(vertices, -1, axis=0)
    return 0.5 * abs(float(np.sum(vertices[:, 0] * following[:, 1] - following[:, 0] * vertices[:, 1])))


def _through_params():
    return {'points': _circle_points(_THROUGH_POINTS), 'curve': 'through_points', 'segments': _THROUGH_SEGMENTS}


def _b_spline_params():
    return {'points': _circle_points(_B_SPLINE_POINTS), 'curve': 'b_spline', 'segments': _B_SPLINE_SEGMENTS}


# ---- closed forms of the sampled curves ----
def _curve_checks(add):
    shape = _shapes([('blob', 'spline', _through_params())])['blob']
    vertices = np.asarray(shape.values['points'], dtype=np.float64)
    control = np.asarray(_through_params()['points'], dtype=np.float64)
    add('through_vertex_count', len(vertices) == _THROUGH_POINTS * _THROUGH_SEGMENTS, len(vertices))
    add('through_points_exact', np.array_equal(vertices[::_THROUGH_SEGMENTS], control))
    add('control_points_kept', np.array_equal(np.asarray(shape.values['control_points']), control))
    radii = np.hypot(vertices[:, 0] - _CENTRE[0], vertices[:, 1] - _CENTRE[1])
    radial = float(np.max(np.abs(radii / _RADIUS - 1.0)))
    add('through_radial', radial <= _CIRCLE_RADIAL_RTOL, radial, tolerance=_CIRCLE_RADIAL_RTOL)
    area = _shoelace(vertices)
    exact = math.pi * _RADIUS ** 2
    add('through_area', abs(area / exact - 1.0) <= _CIRCLE_AREA_RTOL, area / exact - 1.0,
        tolerance=_CIRCLE_AREA_RTOL)
    cosine = math.cos(2.0 * math.pi / _THROUGH_POINTS)
    expected = (1.0 + cosine) / (2.0 * (2.0 - cosine))
    curvature = shape.values['curvature_radius'] / _RADIUS
    add('through_curvature_radius', abs(curvature / expected - 1.0) <= _CURVATURE_RTOL, curvature, expected=expected)

    shape = _shapes([('blob', 'spline', _b_spline_params())])['blob']
    vertices = np.asarray(shape.values['points'], dtype=np.float64)
    joint_radius = _RADIUS * (4.0 + 2.0 * math.cos(2.0 * math.pi / _B_SPLINE_POINTS)) / 6.0
    joints = np.asarray(_circle_points(_B_SPLINE_POINTS, joint_radius), dtype=np.float64)
    joint_error = float(np.max(np.abs(vertices[::_B_SPLINE_SEGMENTS] - joints))) / _RADIUS
    add('b_spline_joints', joint_error <= _EXACT_RTOL * 10.0, joint_error)
    expected = 0.5 * (1.0 + math.cos(2.0 * math.pi / _B_SPLINE_POINTS))
    curvature = shape.values['curvature_radius'] / _RADIUS
    add('b_spline_curvature_radius', abs(curvature / expected - 1.0) <= _CURVATURE_RTOL, curvature, expected=expected)
    radii = np.hypot(vertices[:, 0] - _CENTRE[0], vertices[:, 1] - _CENTRE[1])
    add('b_spline_inside_control_polygon', float(np.max(radii)) < _RADIUS, float(np.max(radii)) / _RADIUS)


# ---- rasters, outline, bounding box ----
def _raster_checks(add):
    from .geometry import bounding_box, outline, rasterize, rasterize_window

    shapes = _shapes([('blob', 'spline', _through_params())])
    vertices = np.asarray(shapes['blob'].values['points'], dtype=np.float64)
    pixel = _WINDOW[0] / _RASTER_PIXELS
    centres = (np.arange(_RASTER_PIXELS) + 0.37) * pixel
    window, mask = rasterize_window('blob', shapes, centres, centres, np)
    x_grid, y_grid = np.meshgrid(centres[window[0]], centres[window[1]], indexing='ij')
    add('window_equals_point_test', np.array_equal(mask, np.asarray(rasterize('blob', shapes, x_grid, y_grid, np))))
    polygon_area = _shoelace(vertices)
    perimeter = float(np.sum(np.hypot(*(np.roll(vertices, -1, axis=0) - vertices).T)))
    raster_area = float(mask.sum()) * pixel * pixel
    add('raster_area', abs(raster_area - polygon_area) <= perimeter * pixel, raster_area / polygon_area - 1.0,
        bound=perimeter * pixel / polygon_area)
    polylines = outline('blob', shapes)
    add('outline_is_polygon', len(polylines) == 1 and np.array_equal(polylines[0][:-1], vertices)
        and np.array_equal(polylines[0][-1], vertices[0]))
    expected_box = (*vertices.min(axis=0).tolist(), *vertices.max(axis=0).tolist())
    add('bounding_box', tuple(bounding_box('blob', shapes)) == tuple(expected_box), list(bounding_box('blob', shapes)))


# ---- validation, arrays, 3D ----
def _validation_checks(checks):
    from .geometry import SPLINE_MAX_VERTICES

    def resolving(params):
        return lambda: _shapes([('blob', 'spline', params)])

    base = _through_params()
    add_raises = checks.add_raises
    add_raises('refuses_two_points', resolving(dict(base, points=base['points'][:2])))
    add_raises('refuses_line', resolving(dict(base, points=[(0.1 * _UM, 0.1 * _UM), (0.5 * _UM, 0.5 * _UM),
                                                             (0.9 * _UM, 0.9 * _UM)])))
    repeated = list(base['points'])
    repeated.insert(3, repeated[2])
    add_raises('refuses_repeated_point', resolving(dict(base, points=repeated)))
    add_raises('refuses_one_segment', resolving(dict(base, segments=1)))
    add_raises('refuses_unknown_curve', resolving(dict(base, curve='bezier')))
    add_raises('refuses_too_many_vertices', resolving(dict(base, segments=SPLINE_MAX_VERTICES // _THROUGH_POINTS + 1)))


def _array_checks(add):
    pitch = 0.3 * _UM
    params = {'points': _circle_points(5, 0.1 * _UM), 'curve': 'b_spline', 'segments': 4}
    shapes = _shapes([('blob', 'spline', params),
                      ('blobs', 'array', {'base': 'blob', 'nx': 2, 'ny': 1, 'pitch_x': pitch, 'pitch_y': pitch})])
    base, copy = shapes['blob'].values, shapes['blobs[1,0]'].values
    moved = np.asarray(base['points']) + np.array([pitch, 0.0])
    add('array_copy_points', np.allclose(np.asarray(copy['points']), moved, rtol=0.0, atol=_EXACT_RTOL * _UM))
    moved_control = np.asarray(base['control_points']) + np.array([pitch, 0.0])
    add('array_copy_control_points', np.allclose(np.asarray(copy['control_points']), moved_control, rtol=0.0,
                                                 atol=_EXACT_RTOL * _UM))


def _three_d_checks(add):
    from .geometry import contains_points_3d, outline

    size_z = 1.0 * _UM
    z0, z1 = 0.2 * _UM, 0.8 * _UM
    params = dict(_through_params(), z0=z0, z1=z1)
    shapes = _shapes([('post', 'spline', params)], size_z=size_z)
    inside = contains_points_3d('post', shapes, np.array([_CENTRE[0]] * 3), np.array([_CENTRE[1]] * 3),
                                np.array([0.5 * (z0 + z1), z1 + 0.05 * _UM, z0 - 0.05 * _UM]))
    add('prism_inside', np.array_equal(np.asarray(inside, dtype=bool), [True, False, False]),
        np.asarray(inside, dtype=bool).tolist())
    tapered = _shapes([('post', 'spline', dict(params, sidewall_angle=_TAPER_ANGLE))], size_z=size_z)
    base_area = _shoelace(outline('post', tapered, z=z0 + 1e-3 * _UM)[0][:-1])
    top_area = _shoelace(outline('post', tapered, z=z1 - 1e-3 * _UM)[0][:-1])
    offset = (z1 - z0) * math.tan(math.radians(_TAPER_ANGLE))
    expected = math.pi * (_RADIUS - offset) ** 2 / (math.pi * _RADIUS ** 2)
    add('taper_shrinks', abs(top_area / base_area - expected) <= 5e-3, top_area / base_area, expected=expected)


def _polar_curve_checks(checks):
    """r0 (1 + d cos(n phi)) has the area pi r0^2 (1 + d^2 / 2), missed by at most the area reported between curve and
    chords; the reported distance of steep walls against a dense sampling; corners, jumps and a tolerance."""
    from .curve_chords import distance_from_chords
    from .geometry import resolve_geometry

    def values(text, **more):
        params = {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'r': text, 'angle': 20.0, 'segments': 360, **more}
        return resolve_geometry(_spec([('disk', 'polar_curve', params)]),
                                {'r0': _RADIUS, 'd': 0.02, 'n': 12.0})['disk'].values

    def radii(shape):
        return np.hypot(*(np.asarray(shape['points']) - np.array(_CENTRE)).T)

    dented = values('r0*(1 + d*cos(n*phi))')
    missed = abs(_shoelace(dented['points']) - math.pi * _RADIUS ** 2 * (1.0 + 0.5 * 0.02 ** 2))
    checks.add('polar_curve_area', missed <= dented['chord_area'] < 1e-3 * _RADIUS ** 2, missed / _RADIUS ** 2)
    dents = radii(dented).reshape(12, -1)
    checks.add('polar_curve_equal_dents', np.ptp(dents, axis=0).max() <= 1e-9 * _RADIUS, dents.shape)
    circle_error = _RADIUS * (1.0 - math.cos(math.pi / 360))
    checks.add_relative('polar_curve_chord_error', values('r0')['chord_error'], circle_error, 1e-9)
    # steep walls: the reported distance against 2000 points per chord, and far below that of equal steps of phi
    steep = values('r0*(1 + d*tanh(20*cos(n*phi)))', angle=0.0)
    vertices = np.asarray(steep['points']) - np.array(_CENTRE)
    phi = (np.arange(720000) + 0.5) * 2.0 * math.pi / 720000
    curve = (_RADIUS * (1.0 + 0.02 * np.tanh(20.0 * np.cos(12.0 * phi))))[:, None] * np.column_stack(
        [np.cos(phi), np.sin(phi)])

    def largest_distance(ends):
        start = np.searchsorted(np.arctan2(ends[1:, 1], ends[1:, 0]) % (2.0 * math.pi), phi)
        return float(distance_from_chords(curve, ends[start], np.roll(ends, -1, axis=0)[start]).max())

    checks.add_relative('polar_curve_steep_chord_error', steep['chord_error'], largest_distance(vertices), 1e-2)
    equal = largest_distance(curve[(np.arange(360) * 2000)])
    checks.add('polar_curve_steep_gain', steep['chord_error'] < 0.1 * equal, steep['chord_error'] / equal)
    square = values('r0/max(abs(cos(phi)), abs(sin(phi)))')
    checks.add_relative('polar_curve_square', _shoelace(square['points']), 4.0 * _RADIUS ** 2, 1e-9)
    checks.add('polar_curve_square_chords', len(square['points']) == 8, len(square['points']))
    teeth = values('r0*(1 + d*(cos(n*phi) > 0.5))')   # a third of the turn is raised
    expected = math.pi * _RADIUS ** 2 * (1.0 + (1.02 ** 2 - 1.0) / 3.0)
    checks.add_relative('polar_curve_teeth', _shoelace(teeth['points']), expected, 1e-4)
    loose, close = (values('r0*(1 + d*cos(n*phi))', tolerance=limit) for limit in (1e-9, 1e-10))
    checks.add('polar_curve_tolerance', 0.3e-9 < loose['chord_error'] <= 1e-9 and close['chord_error'] <= 1e-10
               and len(loose['points']) < 0.5 * len(close['points']), [len(loose['points']), len(close['points'])])
    checks.add_raises('polar_curve_refuses_too_close', lambda: values('r0*(1 + d*cos(n*phi))', tolerance=1e-15))
    for name, text in (('jump', 'r0*(1 + d*cos(12.5*phi))'), ('zero', 'r0*cos(phi)'), ('not_finite', 'r0*log(phi)'),
                       ('missed_dents', 'r0*(1 + d*cos(360*phi))'), ('unknown_name', 'r0*x')):
        checks.add_raises(f'polar_curve_refuses_{name}', lambda text=text: values(text))


def _chord_tolerance_checks(add):
    """A spline with a tolerance keeps its points and stays within it with fewer chords than equal ones take; validation
    warns of coarse chords in a resonance study only, and its remedy ends the warning."""
    from .schema import EIGENFREQUENCY_STUDY
    from .validate import validate

    points = [(0.4 * _UM, 0.4 * _UM), (1.6 * _UM, 0.45 * _UM), (1.65 * _UM, 0.5 * _UM), (1.0 * _UM, 1.6 * _UM)]
    equal = _shapes([('blob', 'spline', {'points': points, 'segments': 64})])['blob'].values
    placed = _shapes([('blob', 'spline', {'points': points, 'tolerance': equal['chord_error']})])['blob'].values
    add('spline_tolerance', placed['chord_error'] <= equal['chord_error']
        and set(points) <= set(placed['points']) and len(placed['points']) < 0.6 * len(equal['points']),
        len(placed['points']))

    def warnings(segments, study):
        spec = _spec([('disk', 'polar_curve', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'segments': segments,
                                               'r': f'{_RADIUS}*(1 + 0.1*tanh(20*cos(8*phi)))'}),
                      ('hole', 'circle', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'r': 0.6 * _RADIUS}),
                      ('ring', 'difference', {'base': 'disk', 'subtract': ['hole']})])
        spec.study.type = study
        return [issue.message for issue in validate(spec) if 'chords of the curve' in issue.message]

    coarse = warnings(80, EIGENFREQUENCY_STUDY)
    add('resonance_warning', len(coarse) == 1 and "'ring'" in coarse[0] and not warnings(80, 'frequency_domain'), coarse)
    remedy = int(coarse[0].split('segments ')[1].split()[0]) if coarse else 80
    add('resonance_warning_remedy', not warnings(remedy, EIGENFREQUENCY_STUDY), remedy)


def _check_geometry(results_by_name):
    checks = SubChecks()
    add = checks.add
    _curve_checks(add)
    _raster_checks(add)
    _validation_checks(checks)
    _array_checks(add)
    _three_d_checks(add)
    _polar_curve_checks(checks)
    _chord_tolerance_checks(add)
    return checks.result()


# ---- triangle mesh: the region is the sampled polygon ----
def _check_triangle_mesh(results_by_name):
    from .meshing import TriangleSizing
    from .triangle_meshing import triangulate

    checks = SubChecks()
    add = checks.add
    spec = _spec([('blob', 'spline', _through_params())])
    sizing = TriangleSizing(h_max=_H, h_min=_H / 100.0, growth=1.3, curvature_factor=0.3, object_sizes={},
                            pml_widths={face: 0.0 for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}, pml_layers=4,
                            mesher='builtin')
    mesh = triangulate(spec, {}, sizing=sizing)
    polygon_area = _shoelace(_shapes([('blob', 'spline', _through_params())])['blob'].values['points'])
    region = list(mesh.region_names).index('blob') if 'blob' in mesh.region_names else -2
    add('blob_is_region', region >= 0, list(mesh.region_names))
    area = float(np.abs(mesh.areas())[mesh.region == region].sum())
    add('region_area', abs(area / polygon_area - 1.0) <= _MESH_AREA_RTOL, area / polygon_area - 1.0,
        tolerance=_MESH_AREA_RTOL)
    add('no_curves', len(mesh.curves) == 0, len(mesh.curves))
    outline_edges = len(mesh.edge_tags.get('blob', ()))
    add('outline_edges', outline_edges >= _THROUGH_POINTS * _THROUGH_SEGMENTS, outline_edges)
    return checks.result(elements=int(mesh.n_elements))


GEOMETRY_SPLINE_SELFTEST_CASES = (
    SelfTestCase(
        name='geometry_spline',
        label='Splines and r(phi) curves: sampled polygons, rasters, validation, 3D',
        description=(
            f'CPU checks of the spline kind (model.geometry): a through_points spline of {_THROUGH_POINTS} points on '
            f'a circle of radius R ({_THROUGH_SEGMENTS} chords per span) keeps the points as exact vertices, stays '
            f'within {_CIRCLE_RADIAL_RTOL:g} R of the circle with area pi R^2 to {_CIRCLE_AREA_RTOL:g} (uniform '
            'Catmull-Rom mid-span: (18 cos(t / 2) - 2 cos(3 t / 2)) R / 16) and its smallest curvature radius is '
            f'(1 + cos t) R / (2 (2 - cos t)) at the joints; a b_spline of the regular {_B_SPLINE_POINTS}-gon passes '
            'its joints at (P(i-1) + 4 P(i) + P(i+1)) / 6 exactly, smallest curvature radius (1 + cos t) R / 2, inside '
            f'the control polygon (curvature radii to {_CURVATURE_RTOL:g}). rasterize_window equals '
            'the point test, its area the polygon area within perimeter x pixel; outline and bounding box are those '
            'of the sampled polygon. Refused: 2 points, collinear points, a repeated point, segments 1, an unknown '
            'curve, too many vertices. Array copies move points and control points; a 3D prism holds its mid-height '
            f'centre only between z0 and z1 and a {_TAPER_ANGLE:g} deg taper shrinks the area like a cone. A '
            'polar_curve r0 (1 + d cos(n phi)) has the area pi r0^2 (1 + d^2 / 2) but for at most the area between '
            'curve and chords, the same chords in every dent, and a circle leaves its chords by the sagitta; steep '
            'dents leave them by the reported distance, below a tenth of that of equal steps of phi; a square and '
            'teeth with vertical walls are met exactly; a tolerance is kept, on splines too with fewer chords. '
            'Validation warns of coarse chords in a resonance study only. A jump at 2 pi, r <= 0, infinite r, dents '
            'between the chords and unknown names are refused. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_geometry,
        max_wall_time=120.0),
    SelfTestCase(
        name='fem_spline_triangle_mesh',
        label='Spline triangle mesh: the region is the sampled polygon',
        description=(
            'CPU: triangulate (h 0.1 um, built-in mesher, no ring) of a through_points spline on a circle: the '
            f'object is a region whose element area equals the shoelace area of the sampled polygon to '
            f'{_MESH_AREA_RTOL:g} (straight chords, no curves), with at least one outline edge per chord. error = '
            'failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_triangle_mesh,
        max_wall_time=300.0),
)
